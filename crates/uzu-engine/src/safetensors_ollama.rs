#![allow(dead_code)]

use std::{
    collections::HashMap,
    fs, io,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::Arc,
};

use serde::Deserialize;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Context, CpuBuffer, GlobalBufferCpuGpu,
        gpu_types::microfloat::MicrofloatFormat,
    },
    data_type::DataType,
    encodable_block::embedding_table_disk::{
        DEFAULT_HOT_ROW_CACHE_BYTES, HotRowLruCache, PleCacheStats,
    },
    engine::governor::MemoryGovernor,
    utils::file::{MmapRegion, open_random_access},
};

#[derive(Debug, Error)]
pub enum OllamaLoadError<B: Backend> {
    #[error("IO error: {0}")]
    Io(#[from] io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Manifest entry {0:?} not found")]
    MissingEntry(String),
    #[error("Tensor {0:?} not found in blob")]
    MissingTensor(String),
    #[error("Unsupported quant type {0:?}")]
    UnsupportedQuantType(String),
    #[error("Shape/byte mismatch for {key}: {msg}")]
    ShapeMismatch {
        key: String,
        msg: String,
    },
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
}

#[derive(Debug, Deserialize)]
struct ManifestSchema {
    #[serde(default)]
    runner: Option<String>,
    #[serde(default)]
    format: Option<String>,
    layers: Vec<ManifestLayer>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ManifestLayer {
    #[serde(rename = "mediaType")]
    pub media_type: String,
    pub digest: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct BlobSafetensorsHeader {
    #[serde(default, rename = "__metadata__")]
    metadata: HashMap<String, String>,
    #[serde(flatten)]
    tensors: HashMap<String, BlobTensorMeta>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct BlobTensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: (u64, u64),
}

/// Decoded microfloat GPU buffer triple from an Ollama MLX `.safetensors` blob.
pub struct LoadedMicrofloatTensor<B: Backend> {
    pub format: MicrofloatFormat,
    pub group_size: u32,
    pub output_dim: u32,
    pub input_dim: u32,
    pub mixture_dim: Option<u32>,
    pub codes: B::GlobalGpuBuffer,
    pub scales: B::GlobalGpuBuffer,
    pub global_scale: Option<B::GlobalGpuBuffer>,
    pub total_weight_bytes: usize,
}

/// Ollama manifest + `/Users/Shared/ollama/blobs` resolver for multi-blob MLX/safetensors models.
pub struct OllamaManifest {
    pub manifest_path: PathBuf,
    pub blobs_dir: PathBuf,
    pub runner: Option<String>,
    pub format: Option<String>,
    pub total_bytes: u64,
    layers_by_name: HashMap<String, ManifestLayer>,
    ordered_names: Vec<String>,
}

impl OllamaManifest {
    /// Opens an Ollama manifest (`.../manifests/registry.ollama.ai/library/<model>/<tag>`)
    /// resolving blobs relative to `<root>/blobs` where `<root>` is 4 ancestors above the manifest file
    /// (unless `blobs_dir` is passed explicitly).
    pub fn open(
        manifest_path: impl AsRef<Path>,
        blobs_dir: Option<&Path>,
    ) -> io::Result<Self> {
        let manifest_path = manifest_path.as_ref().to_path_buf();
        let raw = fs::read(&manifest_path)?;
        let parsed: ManifestSchema = serde_json::from_slice(&raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let blobs_dir = match blobs_dir {
            Some(p) => p.to_path_buf(),
            None => manifest_path
                .parent()
                .into_iter()
                .flat_map(Path::ancestors)
                .find_map(|ancestor| {
                    let candidate = ancestor.join("blobs");
                    candidate.is_dir().then_some(candidate)
                })
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("cannot find an ancestor directory containing blobs for {}", manifest_path.display()),
                    )
                })?,
        };

        let mut layers_by_name = HashMap::with_capacity(parsed.layers.len());
        let mut ordered_names = Vec::with_capacity(parsed.layers.len());
        let mut total_bytes = 0u64;
        for layer in parsed.layers {
            total_bytes += layer.size;
            if let Some(name) = &layer.name {
                ordered_names.push(name.clone());
                layers_by_name.insert(name.clone(), layer);
            }
        }

        Ok(Self {
            manifest_path,
            blobs_dir,
            runner: parsed.runner,
            format: parsed.format,
            total_bytes,
            layers_by_name,
            ordered_names,
        })
    }

    pub fn layer_count(&self) -> usize {
        self.layers_by_name.len()
    }

    /// Returns model bytes that are loaded into GPU-wired memory.
    ///
    /// Qwen4 PLE shards are mmap-only and bundled DFlash2 blobs are reserved
    /// separately under `ModelRole::SpeculativeDrafter`.
    pub fn wired_weight_bytes(&self) -> u64 {
        self.layers_by_name
            .values()
            .filter(|layer| {
                layer.name.as_deref().is_some_and(|name| {
                    !Self::is_non_weight_metadata(name)
                        && !Self::is_zero_wired_ple_shard(name)
                        && !Self::is_bundled_dflash2_layer(name)
                })
            })
            .map(|layer| layer.size)
            .sum()
    }

    fn is_non_weight_metadata(name: &str) -> bool {
        name.ends_with(".json")
            || name.ends_with(".jinja")
            || name.ends_with(".txt")
            || name.ends_with(".md")
            || name.ends_with(".tiktoken")
            || name.ends_with(".model")
            || name.eq_ignore_ascii_case("license")
    }

    pub fn layer_names(&self) -> &[String] {
        &self.ordered_names
    }

    fn is_zero_wired_ple_shard(name: &str) -> bool {
        name.contains(".ple.ple_embedding.ngram_embedding.shard_")
            && (name.ends_with(".weight") || name.ends_with(".weight.scale") || name.ends_with(".weight.global_scale"))
    }

    fn is_bundled_dflash2_layer(name: &str) -> bool {
        name == "draft/config.json" || name.starts_with("draft.")
    }

    pub fn blob_path_for(
        &self,
        name: &str,
    ) -> Option<PathBuf> {
        let layer = self.layers_by_name.get(name)?;
        Some(self.blobs_dir.join(layer.digest.replace(':', "-")))
    }

    pub fn read_json_bytes(
        &self,
        name: &str,
    ) -> io::Result<Vec<u8>> {
        let path = self
            .blob_path_for(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing manifest entry {name}")))?;
        fs::read(path)
    }

    /// Reads only the `.safetensors` header inside a tensor blob without loading weights into RAM.
    pub fn read_tensor_header(
        &self,
        name: &str,
    ) -> io::Result<(PathBuf, u64, HashMap<String, String>, HashMap<String, BlobTensorMeta>)> {
        let path = self
            .blob_path_for(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing manifest entry {name}")))?;
        let file = fs::File::open(&path)?;
        let mut len_buf = [0u8; 8];
        file.read_exact_at(&mut len_buf, 0)?;
        let hdr_len = u64::from_le_bytes(len_buf);
        let mut hdr_bytes = vec![0u8; hdr_len as usize];
        file.read_exact_at(&mut hdr_bytes, 8)?;
        let hdr: BlobSafetensorsHeader = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok((path, 8 + hdr_len, hdr.metadata, hdr.tensors))
    }

    /// Loads an unquantized tensor (`BF16`/`F32`/`I64`) or quantized MLX microfloat triple (`MXFP8`/`NVFP4`)
    /// directly from its Ollama blob into `B::GlobalGpuBuffer`s.
    pub fn load_microfloat_tensor<B: Backend>(
        &self,
        manifest_key: &str,
        context: &B::Context,
    ) -> Result<LoadedMicrofloatTensor<B>, OllamaLoadError<B>> {
        let (path, data_offset, meta, tensors) = self.read_tensor_header(manifest_key)?;
        let quant_type = meta.get("quant_type").map(String::as_str).unwrap_or("");
        let (format, group_size, packing_divisor) = match quant_type {
            "nvfp4" => (MicrofloatFormat::Nvfp4, 16u32, 2u32),
            "mxfp8" => (MicrofloatFormat::Mxfp8, 32u32, 1u32),
            "mxfp4" => (MicrofloatFormat::Mxfp4, 32u32, 2u32),
            other => return Err(OllamaLoadError::UnsupportedQuantType(other.to_owned())),
        };

        let code_meta = tensors
            .get(manifest_key)
            .ok_or_else(|| OllamaLoadError::MissingTensor(manifest_key.to_owned()))?;
        let scale_key = format!("{manifest_key}.scale");
        let scale_meta = tensors
            .get(&scale_key)
            .ok_or_else(|| OllamaLoadError::MissingTensor(scale_key.clone()))?;

        // Infer logical dimensions (`U32` words pack 4 bytes = 8 FP4 or 4 FP8 elements).
        let (mixture_dim, output_dim, packed_u32_cols) = match code_meta.shape.as_slice() {
            [out_dim, cols] => (None, *out_dim as u32, *cols as u32),
            [mix, out_dim, cols] => (Some(*mix as u32), *out_dim as u32, *cols as u32),
            other => {
                return Err(OllamaLoadError::ShapeMismatch {
                    key: manifest_key.to_owned(),
                    msg: format!("expected 2D/3D codes shape, got {other:?}"),
                });
            },
        };
        if code_meta.dtype != "U32" {
            return Err(OllamaLoadError::ShapeMismatch {
                key: manifest_key.to_owned(),
                msg: format!("expected U32 packed codes, got {}", code_meta.dtype),
            });
        }
        let byte_cols = packed_u32_cols * 4;
        let input_dim = byte_cols * packing_divisor;

        let expected_scale_cols = input_dim / group_size;
        let actual_scale_cols = *scale_meta.shape.last().unwrap_or(&0) as u32;
        if actual_scale_cols != expected_scale_cols {
            return Err(OllamaLoadError::ShapeMismatch {
                key: scale_key,
                msg: format!("expected scale last dim {expected_scale_cols}, got {actual_scale_cols}"),
            });
        }

        let file = fs::File::open(&path)?;
        let code_len = (code_meta.data_offsets.1 - code_meta.data_offsets.0) as usize;
        let mut code_buf = context.create_buffer_cpu_gpu(code_len).map_err(OllamaLoadError::Backend)?;
        file.read_exact_at(code_buf.as_slice_mut::<u8>(), data_offset + code_meta.data_offsets.0)?;
        let codes = code_buf.handoff().map_err(OllamaLoadError::Backend)?;

        let scale_len = (scale_meta.data_offsets.1 - scale_meta.data_offsets.0) as usize;
        let mut scale_buf = context.create_buffer_cpu_gpu(scale_len).map_err(OllamaLoadError::Backend)?;
        file.read_exact_at(scale_buf.as_slice_mut::<u8>(), data_offset + scale_meta.data_offsets.0)?;
        let scales = scale_buf.handoff().map_err(OllamaLoadError::Backend)?;

        let gs_key = format!("{manifest_key}.global_scale");
        let (global_scale, gs_len) = if format == MicrofloatFormat::Nvfp4 {
            let gs_meta = tensors
                .get(&gs_key)
                .ok_or_else(|| OllamaLoadError::MissingTensor(gs_key.clone()))?;
            let gs_bytes = (gs_meta.data_offsets.1 - gs_meta.data_offsets.0) as usize;
            let mut gs_buf = context.create_buffer_cpu_gpu(gs_bytes).map_err(OllamaLoadError::Backend)?;
            file.read_exact_at(gs_buf.as_slice_mut::<u8>(), data_offset + gs_meta.data_offsets.0)?;
            (Some(gs_buf.handoff().map_err(OllamaLoadError::Backend)?), gs_bytes)
        } else {
            (None, 0)
        };

        Ok(LoadedMicrofloatTensor {
            format,
            group_size,
            output_dim,
            input_dim,
            mixture_dim,
            codes,
            scales,
            global_scale,
            total_weight_bytes: code_len + scale_len + gs_len,
        })
    }

    /// Reads raw tensor bytes from a single-tensor or unquantized Ollama blob.
    pub fn read_raw_tensor(
        &self,
        manifest_key: &str,
    ) -> io::Result<(BlobTensorMeta, Vec<u8>)> {
        let (path, data_offset, _, tensors) = self.read_tensor_header(manifest_key)?;
        let meta = tensors
            .get(manifest_key)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {manifest_key}")))?
            .clone();
        let len = (meta.data_offsets.1 - meta.data_offsets.0) as usize;
        let mut out = vec![0u8; len];
        let file = fs::File::open(&path)?;
        file.read_exact_at(&mut out, data_offset + meta.data_offsets.0)?;
        Ok((meta, out))
    }
}

struct MappedPleShard {
    shard_idx: usize,
    num_rows: usize,
    code_row_bytes: usize,
    scale_row_bytes: usize,
    codes_mmap: MmapRegion,
    scales_mmap: MmapRegion,
    global_scale: f32,
}

/// Multi-shard NVMe `mmap(MADV_RANDOM)` + 256 MiB DRAM [`HotRowLruCache`] wrapper over
/// Ollama's `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}` blobs.
pub struct OllamaShardedPleTable {
    shards: Vec<MappedPleShard>,
    hot_cache: Arc<HotRowLruCache>,
    total_mapped_bytes: usize,
}

impl OllamaShardedPleTable {
    pub fn open_qwen4_shards(
        manifest: &OllamaManifest,
        prefix: &str,
        num_shards: usize,
        cache_bytes: usize,
        governor: Option<Arc<MemoryGovernor>>,
    ) -> io::Result<Self> {
        let mut shards = Vec::with_capacity(num_shards);
        let mut total_mapped_bytes = 0usize;

        for s in 0..num_shards {
            let key = format!("{prefix}.shard_{s}.weight");
            let (path, data_offset, _, tensors) = manifest.read_tensor_header(&key)?;
            let code_meta = tensors
                .get(&key)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing {key}")))?;
            let scale_key = format!("{key}.scale");
            let scale_meta = tensors
                .get(&scale_key)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing {scale_key}")))?;
            let gs_key = format!("{key}.global_scale");
            let gs_meta = tensors
                .get(&gs_key)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing {gs_key}")))?;

            let num_rows = code_meta.shape[0];
            let code_len = (code_meta.data_offsets.1 - code_meta.data_offsets.0) as usize;
            let scale_len = (scale_meta.data_offsets.1 - scale_meta.data_offsets.0) as usize;

            let file = open_random_access(&path)?;
            let mut gs_bytes = [0u8; 4];
            file.read_exact_at(&mut gs_bytes, data_offset + gs_meta.data_offsets.0)?;
            let global_scale = f32::from_le_bytes(gs_bytes);

            let codes_mmap = MmapRegion::map_random_access(&file, data_offset + code_meta.data_offsets.0, code_len)?;
            let scales_mmap = MmapRegion::map_random_access(&file, data_offset + scale_meta.data_offsets.0, scale_len)?;
            total_mapped_bytes += code_len + scale_len;

            shards.push(MappedPleShard {
                shard_idx: s,
                num_rows,
                code_row_bytes: code_len / num_rows,
                scale_row_bytes: scale_len / num_rows,
                codes_mmap,
                scales_mmap,
                global_scale,
            });
        }

        let cache_cap = if cache_bytes == 0 {
            DEFAULT_HOT_ROW_CACHE_BYTES
        } else {
            cache_bytes
        };
        Ok(Self {
            shards,
            hot_cache: Arc::new(HotRowLruCache::new(cache_cap, governor)),
            total_mapped_bytes,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn total_mapped_bytes(&self) -> usize {
        self.total_mapped_bytes
    }

    pub fn cache_stats(&self) -> PleCacheStats {
        self.hot_cache.stats()
    }

    /// Reads and caches a single packed `(codes ++ scales ++ global_scale)` record by `(shard_idx, row_idx)`.
    pub fn lookup_packed_row(
        &self,
        shard_idx: usize,
        row_idx: usize,
    ) -> io::Result<(Vec<u8>, f32)> {
        let shard = &self.shards[shard_idx];
        assert!(row_idx < shard.num_rows, "PLE shard row out of range");
        let cache_key = (shard.shard_idx as u64, row_idx as u64);
        let packed_len = shard.code_row_bytes + shard.scale_row_bytes;

        if let Some(hit) = self.hot_cache.get(cache_key) {
            return Ok((hit.to_vec(), shard.global_scale));
        }

        let mut row = vec![0u8; packed_len];
        shard.codes_mmap.read_slice(row_idx * shard.code_row_bytes, &mut row[..shard.code_row_bytes])?;
        shard.scales_mmap.read_slice(row_idx * shard.scale_row_bytes, &mut row[shard.code_row_bytes..])?;
        self.hot_cache.insert(cache_key, &row);
        Ok((row, shard.global_scale))
    }

    pub fn num_rows(&self) -> usize {
        self.shards.iter().map(|s| s.num_rows).sum()
    }

    pub fn hot_cache(&self) -> &Arc<HotRowLruCache> {
        &self.hot_cache
    }

    /// Reads, caches, and dequantizes a global row index into `row_elems` BF16 values (`dst.len() == row_elems * 2`).
    pub fn lookup_global_bf16_row(
        &self,
        global_row: u32,
        row_elems: usize,
        dst: &mut [u8],
    ) -> io::Result<()> {
        assert_eq!(dst.len(), row_elems * 2, "BF16 output slice length mismatch");
        let global_row = global_row as usize;
        let mut row_offset = 0usize;
        let (shard_idx, row_idx) = self
            .shards
            .iter()
            .enumerate()
            .find_map(|(shard_idx, shard)| {
                let shard_end = row_offset.checked_add(shard.num_rows)?;
                if global_row < shard_end {
                    Some((shard_idx, global_row - row_offset))
                } else {
                    row_offset = shard_end;
                    None
                }
            })
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "PLE global row out of range"))?;
        let shard = &self.shards[shard_idx];
        assert_eq!(shard.code_row_bytes * 2, row_elems, "NVFP4 code row width mismatch");
        assert_eq!(shard.scale_row_bytes * 16, row_elems, "NVFP4 scale row width mismatch");

        let (packed, global_scale) = self.lookup_packed_row(shard_idx, row_idx)?;
        let codes = &packed[..shard.code_row_bytes];
        let scales = &packed[shard.code_row_bytes..];

        for g in 0..shard.scale_row_bytes {
            let s = cpu_e4m3_to_f32(scales[g]) * global_scale;
            let c_base = g * 8;
            for b in 0..8 {
                let byte = codes[c_base + b];
                let e0 = half::bf16::from_f32(cpu_fp4_to_f32(byte & 0xF) * s);
                let e1 = half::bf16::from_f32(cpu_fp4_to_f32(byte >> 4) * s);
                let idx0 = g * 16 + b * 2;
                dst[idx0 * 2..idx0 * 2 + 2].copy_from_slice(&e0.to_le_bytes());
                dst[(idx0 + 1) * 2..(idx0 + 1) * 2 + 2].copy_from_slice(&e1.to_le_bytes());
            }
        }
        Ok(())
    }
}

/// CPU exact reference for F8E4M3 (OCP FP8) -> f32.
pub fn cpu_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let mag = bits & 0x7F;
    if mag == 127 {
        return f32::NAN;
    }
    if mag < 8 {
        sign * (mag as f32) / 512.0f32
    } else {
        let exp = ((mag >> 3) as i32) - 7;
        let mant = 1.0f32 + ((mag & 0x7) as f32) / 8.0f32;
        sign * mant * 2.0f32.powi(exp)
    }
}

/// CPU exact reference for OCP MX E8M0 scale -> f32.
pub fn cpu_e8m0_to_f32(bits: u8) -> f32 {
    if bits == 0xFF {
        f32::NAN
    } else {
        f32::from_bits((bits as u32) << 23)
    }
}

/// CPU exact reference for FP4 E2M1 nibble -> f32.
pub fn cpu_fp4_to_f32(nibble: u8) -> f32 {
    const TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = TABLE[(nibble & 0x7) as usize];
    if (nibble & 0x8) != 0 { -mag } else { mag }
}

/// Ensures `BlobTensorMeta::dtype` converts cleanly into `uzu-engine`'s `DataType` when matching.
pub fn parse_blob_dtype(dtype: &str) -> Option<DataType> {
    match dtype {
        "BF16" => Some(DataType::BF16),
        "F16" => Some(DataType::F16),
        "F32" => Some(DataType::F32),
        "U8" => Some(DataType::U8),
        "U32" => Some(DataType::U32),
        "I64" => Some(DataType::I64),
        "F8_E4M3" => Some(DataType::F8E4M3),
        _ => None,
    }
}

#[cfg(all(test, feature = "metal"))]
#[path = "../unit/real_weights_smoke_test.rs"]
mod tests;

#[cfg(test)]
#[path = "../unit/safetensors_ollama_test.rs"]
mod unit_tests;
