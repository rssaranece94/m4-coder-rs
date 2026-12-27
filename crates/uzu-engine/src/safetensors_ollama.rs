#![allow(dead_code)]

use std::{
    collections::HashMap,
    fs,
    io::{self, Read},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Weak,
        atomic::{AtomicU64, Ordering as AtomicOrdering},
    },
    time::Instant,
};

use serde::Deserialize;
use thiserror::Error;

use crate::{
    backends::common::{Backend, Context, CpuBuffer, GlobalBufferCpuGpu, gpu_types::microfloat::MicrofloatFormat},
    data_type::DataType,
    encodable_block::embedding_table_disk::{
        DEFAULT_HOT_ROW_CACHE_BYTES, DiskBackingMode, HotRowLruCache, PleCacheStats, ple_backing_mode,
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

/// Upper bound on the JSON header of a safetensors file / blob.
pub(crate) const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;
/// Upper bound on an Ollama manifest JSON file.
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;

pub(crate) fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn invalid_data_from(error: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error)
}

/// Validates the 8-byte safetensors length prefix against the file length and returns the absolute offset at
/// which tensor data starts (`8 + hdr_len`). Requires `hdr_len <= min(file_len - 8, 100 MiB)`.
pub(crate) fn checked_header_data_start(
    hdr_len: u64,
    file_len: u64,
) -> io::Result<u64> {
    let max_len = file_len
        .checked_sub(8)
        .ok_or_else(|| invalid_data(format!("safetensors file too short ({file_len} bytes)")))?
        .min(MAX_SAFETENSORS_HEADER_BYTES);
    if hdr_len > max_len {
        return Err(invalid_data(format!(
            "safetensors header length {hdr_len} exceeds the limit {max_len} (file is {file_len} bytes)"
        )));
    }
    // `hdr_len <= file_len - 8`, so this cannot overflow.
    Ok(8 + hdr_len)
}

/// Validates a tensor's `data_offsets` and returns `(absolute file offset, byte length)`.
///
/// Checks (all with checked arithmetic) that `end >= start`, that the absolute end (`data_start + end`) lies
/// within `file_len`, and, when `expected_bytes` is known, that the length equals it.
pub(crate) fn validated_range(
    meta_offsets: (u64, u64),
    data_start: u64,
    file_len: u64,
    expected_bytes: Option<usize>,
) -> io::Result<(u64, usize)> {
    let (start, end) = meta_offsets;
    let len =
        end.checked_sub(start).ok_or_else(|| invalid_data(format!("tensor data_offsets end {end} < start {start}")))?;
    let abs_start = data_start
        .checked_add(start)
        .ok_or_else(|| invalid_data(format!("tensor data offset overflow ({data_start} + {start})")))?;
    let abs_end = data_start
        .checked_add(end)
        .ok_or_else(|| invalid_data(format!("tensor data offset overflow ({data_start} + {end})")))?;
    if abs_end > file_len {
        return Err(invalid_data(format!("tensor data range {abs_start}..{abs_end} exceeds file length {file_len}")));
    }
    if let Some(expected) = expected_bytes
        && len != expected as u64
    {
        return Err(invalid_data(format!("tensor data length {len} does not match expected {expected} bytes")));
    }
    let len = usize::try_from(len).map_err(|_| invalid_data(format!("tensor data length {len} too large")))?;
    Ok((abs_start, len))
}

/// Byte size implied by a blob tensor's dtype and shape, with checked multiplication.
/// Returns `Ok(None)` when the dtype is not one we know the element size of.
pub(crate) fn expected_tensor_bytes(
    dtype: &str,
    shape: &[usize],
) -> io::Result<Option<usize>> {
    let Some(data_type) = parse_blob_dtype(dtype) else {
        return Ok(None);
    };
    let mut elements = 1usize;
    for &dim in shape {
        elements =
            elements.checked_mul(dim).ok_or_else(|| invalid_data(format!("tensor shape {shape:?} overflows")))?;
    }
    elements
        .checked_mul(data_type.size_in_bytes())
        .map(Some)
        .ok_or_else(|| invalid_data(format!("tensor shape {shape:?} @ {dtype} overflows")))
}

/// Reads a single-element `global_scale` tensor stored as F32, BF16 or F16 and widens it to `f32`.
pub(crate) fn read_global_scale_f32(
    file: &fs::File,
    header: &BlobHeader,
    key: &str,
    meta: &BlobTensorMeta,
) -> io::Result<f32> {
    let width = match meta.dtype.as_str() {
        "F32" => 4,
        "BF16" | "F16" => 2,
        other => return Err(invalid_data(format!("{key} must be F32, BF16 or F16, got {other}"))),
    };
    let (offset, _) = header.range(meta, Some(width))?;
    let mut bytes = [0u8; 4];
    file.read_exact_at(&mut bytes[..width], offset)?;
    Ok(match meta.dtype.as_str() {
        "F32" => f32::from_le_bytes(bytes),
        "BF16" => half::bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32(),
        _ => half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32(),
    })
}

/// A blob's parsed safetensors header together with the facts needed to validate tensor ranges.
pub(crate) struct BlobHeader {
    pub path: PathBuf,
    pub data_start: u64,
    pub file_len: u64,
    pub metadata: HashMap<String, String>,
    pub tensors: HashMap<String, BlobTensorMeta>,
}

impl BlobHeader {
    /// `(absolute offset, byte length)` of `meta`, requiring the length to equal `expected_bytes` when given.
    pub(crate) fn range(
        &self,
        meta: &BlobTensorMeta,
        expected_bytes: Option<usize>,
    ) -> io::Result<(u64, usize)> {
        validated_range(meta.data_offsets, self.data_start, self.file_len, expected_bytes)
    }

    /// Like [`Self::range`], with the expected length derived from the tensor's own dtype and shape.
    pub(crate) fn range_from_shape(
        &self,
        meta: &BlobTensorMeta,
    ) -> io::Result<(u64, usize)> {
        self.range(meta, expected_tensor_bytes(&meta.dtype, &meta.shape)?)
    }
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

/// Requires `sha256:` followed by exactly 64 lowercase hex characters, so a digest can never be used to
/// escape the blobs directory.
fn validate_blob_digest(digest: &str) -> io::Result<()> {
    let valid = digest
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    if valid {
        Ok(())
    } else {
        Err(invalid_data(format!("invalid layer digest {digest:?}: expected sha256:<64 lowercase hex chars>")))
    }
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
        let manifest_file = fs::File::open(&manifest_path)?;
        if manifest_file.metadata()?.len() > MAX_MANIFEST_BYTES {
            return Err(invalid_data(format!(
                "manifest {} exceeds the {MAX_MANIFEST_BYTES} byte limit",
                manifest_path.display()
            )));
        }
        let mut raw = Vec::new();
        manifest_file.take(MAX_MANIFEST_BYTES + 1).read_to_end(&mut raw)?;
        if raw.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(invalid_data(format!(
                "manifest {} exceeds the {MAX_MANIFEST_BYTES} byte limit",
                manifest_path.display()
            )));
        }
        let parsed: ManifestSchema =
            serde_json::from_slice(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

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
            validate_blob_digest(&layer.digest)?;
            total_bytes =
                total_bytes.checked_add(layer.size).ok_or_else(|| invalid_data("manifest layer sizes overflow u64"))?;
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

    /// Opens the blob for layer `name` and checks that its length equals the manifest's `layer.size`.
    fn open_blob(
        &self,
        name: &str,
    ) -> io::Result<(PathBuf, fs::File, u64)> {
        let path = self
            .blob_path_for(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing manifest entry {name}")))?;
        let size = self.layers_by_name.get(name).map(|layer| layer.size).unwrap_or_default();
        let file = fs::File::open(&path)?;
        let file_len = file.metadata()?.len();
        if file_len != size {
            return Err(invalid_data(format!(
                "blob for {name} is {file_len} bytes but the manifest declares {size} bytes"
            )));
        }
        Ok((path, file, file_len))
    }

    pub fn read_json_bytes(
        &self,
        name: &str,
    ) -> io::Result<Vec<u8>> {
        let (_path, file, file_len) = self.open_blob(name)?;
        let mut out = Vec::new();
        file.take(file_len).read_to_end(&mut out)?;
        Ok(out)
    }

    /// Reads only the `.safetensors` header inside a tensor blob without loading weights into RAM.
    pub fn read_tensor_header(
        &self,
        name: &str,
    ) -> io::Result<(PathBuf, u64, HashMap<String, String>, HashMap<String, BlobTensorMeta>)> {
        let header = self.read_blob_header(name)?;
        Ok((header.path, header.data_start, header.metadata, header.tensors))
    }

    /// Like [`Self::read_tensor_header`], but also keeps the blob length so tensor ranges can be validated.
    pub(crate) fn read_blob_header(
        &self,
        name: &str,
    ) -> io::Result<BlobHeader> {
        let (path, file, file_len) = self.open_blob(name)?;
        let mut len_buf = [0u8; 8];
        file.read_exact_at(&mut len_buf, 0)?;
        let hdr_len = u64::from_le_bytes(len_buf);
        let data_start = checked_header_data_start(hdr_len, file_len)?;
        let mut hdr_bytes = vec![0u8; hdr_len as usize];
        file.read_exact_at(&mut hdr_bytes, 8)?;
        let hdr: BlobSafetensorsHeader = serde_json::from_slice(&hdr_bytes).map_err(invalid_data_from)?;
        Ok(BlobHeader {
            path,
            data_start,
            file_len,
            metadata: hdr.metadata,
            tensors: hdr.tensors,
        })
    }

    /// Loads an unquantized tensor (`BF16`/`F32`/`I64`) or quantized MLX microfloat triple (`MXFP8`/`NVFP4`)
    /// directly from its Ollama blob into `B::GlobalGpuBuffer`s.
    pub fn load_microfloat_tensor<B: Backend>(
        &self,
        manifest_key: &str,
        context: &B::Context,
    ) -> Result<LoadedMicrofloatTensor<B>, OllamaLoadError<B>> {
        let header = self.read_blob_header(manifest_key)?;
        let quant_type = header.metadata.get("quant_type").map(String::as_str).unwrap_or("");
        let (format, group_size, packing_divisor) = match quant_type {
            "nvfp4" => (MicrofloatFormat::Nvfp4, 16u32, 2u32),
            "mxfp8" => (MicrofloatFormat::Mxfp8, 32u32, 1u32),
            "mxfp4" => (MicrofloatFormat::Mxfp4, 32u32, 2u32),
            other => return Err(OllamaLoadError::UnsupportedQuantType(other.to_owned())),
        };

        let code_meta =
            header.tensors.get(manifest_key).ok_or_else(|| OllamaLoadError::MissingTensor(manifest_key.to_owned()))?;
        let scale_key = format!("{manifest_key}.scale");
        let scale_meta =
            header.tensors.get(&scale_key).ok_or_else(|| OllamaLoadError::MissingTensor(scale_key.clone()))?;

        let shape_err = |key: &str, msg: String| OllamaLoadError::ShapeMismatch {
            key: key.to_owned(),
            msg,
        };
        let dim = |value: usize| {
            u32::try_from(value).map_err(|_| shape_err(manifest_key, format!("dimension {value} does not fit in u32")))
        };

        // Infer logical dimensions (`U32` words pack 4 bytes = 8 FP4 or 4 FP8 elements).
        let (mixture_dim, output_dim, packed_u32_cols) = match code_meta.shape.as_slice() {
            [out_dim, cols] => (None, dim(*out_dim)?, dim(*cols)?),
            [mix, out_dim, cols] => (Some(dim(*mix)?), dim(*out_dim)?, dim(*cols)?),
            other => {
                return Err(shape_err(manifest_key, format!("expected 2D/3D codes shape, got {other:?}")));
            },
        };
        if code_meta.dtype != "U32" {
            return Err(shape_err(manifest_key, format!("expected U32 packed codes, got {}", code_meta.dtype)));
        }
        let input_dim = packed_u32_cols
            .checked_mul(4)
            .and_then(|byte_cols| byte_cols.checked_mul(packing_divisor))
            .ok_or_else(|| shape_err(manifest_key, format!("input dimension overflows for {packed_u32_cols} cols")))?;

        let expected_scale_cols = input_dim / group_size;
        let actual_scale_cols = u32::try_from(*scale_meta.shape.last().unwrap_or(&0))
            .map_err(|_| shape_err(&scale_key, "scale last dimension does not fit in u32".to_owned()))?;
        if actual_scale_cols != expected_scale_cols {
            return Err(shape_err(
                &scale_key,
                format!("expected scale last dim {expected_scale_cols}, got {actual_scale_cols}"),
            ));
        }

        let file = fs::File::open(&header.path)?;
        let (code_off, code_len) = header.range_from_shape(code_meta)?;
        let (scale_off, scale_len) = header.range_from_shape(scale_meta)?;
        let gs_key = format!("{manifest_key}.global_scale");
        let gs_range = if format == MicrofloatFormat::Nvfp4 {
            let gs_meta = header.tensors.get(&gs_key).ok_or_else(|| OllamaLoadError::MissingTensor(gs_key.clone()))?;
            let (gs_off, gs_len) = header.range_from_shape(gs_meta)?;
            Some((gs_off, gs_len, gs_meta))
        } else {
            None
        };

        let mut code_buf = context.create_buffer_cpu_gpu(code_len).map_err(OllamaLoadError::Backend)?;
        file.read_exact_at(code_buf.as_slice_mut::<u8>(), code_off)?;
        let codes = code_buf.handoff().map_err(OllamaLoadError::Backend)?;

        let mut scale_buf = context.create_buffer_cpu_gpu(scale_len).map_err(OllamaLoadError::Backend)?;
        file.read_exact_at(scale_buf.as_slice_mut::<u8>(), scale_off)?;
        let scales = scale_buf.handoff().map_err(OllamaLoadError::Backend)?;

        let (global_scale, gs_len) = if let Some((gs_off, gs_bytes, gs_meta)) = gs_range {
            if matches!(gs_meta.dtype.as_str(), "BF16" | "F16") {
                // Kernels read an F32 scale: widen half-precision scales on load.
                let value = read_global_scale_f32(&file, &header, &gs_key, gs_meta)?;
                let mut gs_buf = context.create_buffer_cpu_gpu(4).map_err(OllamaLoadError::Backend)?;
                gs_buf.as_slice_mut::<u8>().copy_from_slice(&value.to_le_bytes());
                (Some(gs_buf.handoff().map_err(OllamaLoadError::Backend)?), 4)
            } else {
                let mut gs_buf = context.create_buffer_cpu_gpu(gs_bytes).map_err(OllamaLoadError::Backend)?;
                file.read_exact_at(gs_buf.as_slice_mut::<u8>(), gs_off)?;
                (Some(gs_buf.handoff().map_err(OllamaLoadError::Backend)?), gs_bytes)
            }
        } else {
            (None, 0)
        };

        let total_weight_bytes = code_len
            .checked_add(scale_len)
            .and_then(|bytes| bytes.checked_add(gs_len))
            .ok_or_else(|| shape_err(manifest_key, "total weight bytes overflow".to_owned()))?;
        Ok(LoadedMicrofloatTensor {
            format,
            group_size,
            output_dim,
            input_dim,
            mixture_dim,
            codes,
            scales,
            global_scale,
            total_weight_bytes,
        })
    }

    /// Reads raw tensor bytes from a single-tensor or unquantized Ollama blob.
    pub fn read_raw_tensor(
        &self,
        manifest_key: &str,
    ) -> io::Result<(BlobTensorMeta, Vec<u8>)> {
        let header = self.read_blob_header(manifest_key)?;
        let meta = header
            .tensors
            .get(manifest_key)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {manifest_key}")))?
            .clone();
        let (offset, len) = header.range_from_shape(&meta)?;
        let mut out = vec![0u8; len];
        let file = fs::File::open(&header.path)?;
        file.read_exact_at(&mut out, offset)?;
        Ok((meta, out))
    }
}

/// High-bit tag separating decoded BF16 rows from packed `(shard_idx, row_idx)` rows inside the
/// single unified [`HotRowLruCache`] so packed + decoded DRAM share one budget and governor reservation.
const DECODED_CACHE_KEY_TAG: u64 = 1u64 << 63;

enum PleShardBacking {
    /// Random-access `pread` on an `open_random_access` fd (`F_NOCACHE` + `F_RDAHEAD=0` on Apple Silicon).
    Pread {
        file: std::fs::File,
        code_off: u64,
        code_len: usize,
        scale_off: u64,
        scale_len: usize,
    },
    /// Opt-in `mmap(..., PROT_READ | MAP_PRIVATE)` + `madvise(MADV_RANDOM)` (`UZU_PLE_BACKING=mmap`).
    Mmap {
        codes: MmapRegion,
        scales: MmapRegion,
    },
}

impl PleShardBacking {
    fn read_codes(
        &self,
        rel_offset: usize,
        dst: &mut [u8],
    ) -> io::Result<()> {
        match self {
            Self::Pread {
                file,
                code_off,
                code_len,
                ..
            } => {
                let end = rel_offset
                    .checked_add(dst.len())
                    .filter(|&end| end <= *code_len)
                    .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
                let _ = end;
                let file_offset = code_off
                    .checked_add(rel_offset as u64)
                    .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
                file.read_exact_at(dst, file_offset)
            },
            Self::Mmap {
                codes,
                ..
            } => codes.read_slice(rel_offset, dst),
        }
    }

    fn read_scales(
        &self,
        rel_offset: usize,
        dst: &mut [u8],
    ) -> io::Result<()> {
        match self {
            Self::Pread {
                file,
                scale_off,
                scale_len,
                ..
            } => {
                let end = rel_offset
                    .checked_add(dst.len())
                    .filter(|&end| end <= *scale_len)
                    .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
                let _ = end;
                let file_offset = scale_off
                    .checked_add(rel_offset as u64)
                    .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
                file.read_exact_at(dst, file_offset)
            },
            Self::Mmap {
                scales,
                ..
            } => scales.read_slice(rel_offset, dst),
        }
    }
}

struct MappedPleShard {
    shard_idx: usize,
    num_rows: usize,
    code_row_bytes: usize,
    scale_row_bytes: usize,
    backing: PleShardBacking,
    global_scale: f32,
}

/// Multi-shard NVMe (`pread` with `F_NOCACHE` by default, or opt-in `mmap(MADV_RANDOM)` via
/// `UZU_PLE_BACKING=mmap`) + single unified 256 MiB DRAM [`HotRowLruCache`] wrapper over
/// Ollama's `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}` blobs.
pub struct OllamaShardedPleTable {
    shards: Vec<MappedPleShard>,
    /// Single unified LRU cache holding both packed `(shard_idx, row_idx)` rows and decoded BF16
    /// `(DECODED_CACHE_KEY_TAG, global_row)` rows under one byte budget and one `ModelRole::PleCache`
    /// reservation in `MemoryGovernor`.
    hot_cache: Arc<HotRowLruCache>,
    total_mapped_bytes: usize,
}

/// Counters for sharded-PLE n-gram lookups (see [`ple_lookup_stats_take`]). `fetch_ns`/`dequant_ns` are summed
/// across worker threads; `wall_ns` is the elapsed time of the row-resolution phase on the calling thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PleLookupStats {
    /// `start_lookup` calls that touched a sharded PLE table.
    pub calls: u64,
    /// Ids requested (including repeats and ids already covered by an ahead lookup).
    pub ids: u64,
    /// Unique rows actually resolved by this lookup.
    pub unique: u64,
    /// Rows served from the decoded BF16 cache (fast path only).
    pub decoded_hits: u64,
    /// Packed-row hot-cache hits.
    pub packed_hits: u64,
    /// Packed rows read from the mmap (cache misses).
    pub mmap_reads: u64,
    /// Time fetching packed rows (cache or mmap), ns.
    pub fetch_ns: u64,
    /// Time dequantizing NVFP4 -> BF16, ns.
    pub dequant_ns: u64,
    /// Elapsed time of the row-resolution phase, ns.
    pub wall_ns: u64,
}

impl PleLookupStats {
    pub fn accumulate(
        &mut self,
        other: &PleLookupStats,
    ) {
        self.calls += other.calls;
        self.ids += other.ids;
        self.unique += other.unique;
        self.decoded_hits += other.decoded_hits;
        self.packed_hits += other.packed_hits;
        self.mmap_reads += other.mmap_reads;
        self.fetch_ns += other.fetch_ns;
        self.dequant_ns += other.dequant_ns;
        self.wall_ns += other.wall_ns;
    }

    fn as_array(&self) -> [u64; 9] {
        [
            self.calls,
            self.ids,
            self.unique,
            self.decoded_hits,
            self.packed_hits,
            self.mmap_reads,
            self.fetch_ns,
            self.dequant_ns,
            self.wall_ns,
        ]
    }
}

static PLE_STATS: [AtomicU64; 9] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Adds `stats` to the process-wide counters.
pub fn ple_lookup_stats_record(stats: &PleLookupStats) {
    for (slot, v) in PLE_STATS.iter().zip(stats.as_array()) {
        slot.fetch_add(v, AtomicOrdering::Relaxed);
    }
}

/// Returns and resets the process-wide sharded-PLE lookup counters.
pub fn ple_lookup_stats_take() -> PleLookupStats {
    let v: Vec<u64> = PLE_STATS.iter().map(|f| f.swap(0, AtomicOrdering::Relaxed)).collect();
    PleLookupStats {
        calls: v[0],
        ids: v[1],
        unique: v[2],
        decoded_hits: v[3],
        packed_hits: v[4],
        mmap_reads: v[5],
        fetch_ns: v[6],
        dequant_ns: v[7],
        wall_ns: v[8],
    }
}

/// Fewest rows worth a worker thread in the fast batch lookup.
const FAST_MIN_ROWS_PER_THREAD: usize = 16;
/// Upper bound on worker threads for the fast batch lookup.
const FAST_MAX_THREADS: usize = 6;

/// Outcome of one PLE pre-warm pass (see [`OllamaShardedPleTable::start_prewarm`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlePrewarmSummary {
    /// Shards whose code and scale mappings were read in.
    pub shards: usize,
    /// Mapped bytes covered (code + scale regions, including page-alignment pads).
    pub bytes: u64,
    /// The table was dropped before every shard was read in.
    pub stopped: bool,
}

impl OllamaShardedPleTable {
    /// Starts a low-priority background thread that reads every shard into the OS page cache, one shard at a time
    /// (see [`MmapRegion::prewarm`]), and logs one `[ple-prewarm]` line when done. The thread holds only a weak
    /// reference between shards, so dropping the table stops it after the shard in progress (it never blocks the
    /// drop; the last shard's read can delay the actual free by that one shard). Lookups may run meanwhile; it only
    /// reads. The returned handle may be dropped to detach the thread.
    pub fn start_prewarm(self: &Arc<Self>) -> io::Result<std::thread::JoinHandle<PlePrewarmSummary>> {
        if !self.is_mmap_backed() {
            eprintln!(
                "[ple-prewarm] skipped: PLE backing is pread (set UZU_PLE_BACKING=mmap to enable mmap pre-warming)"
            );
            return std::thread::Builder::new()
                .name("ple-prewarm".into())
                .spawn(PlePrewarmSummary::default);
        }
        let table = Arc::downgrade(self);
        let total = self.total_mapped_bytes;
        std::thread::Builder::new().name("ple-prewarm".into()).spawn(move || {
            #[cfg(target_vendor = "apple")]
            unsafe {
                let _ = libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0);
            }
            let started = Instant::now();
            let summary = Self::prewarm_shards(&table);
            let secs = started.elapsed().as_secs_f64();
            let gib = summary.bytes as f64 / (1u64 << 30) as f64;
            if summary.stopped {
                eprintln!(
                    "[ple-prewarm] stopped after {} shards ({gib:.2} GiB in {secs:.1} s): the table was dropped",
                    summary.shards
                );
            } else {
                eprintln!(
                    "[ple-prewarm] warmed {} shards, {gib:.2} GiB of {:.2} GiB mapped, in {secs:.1} s ({:.1} GiB/s)",
                    summary.shards,
                    total as f64 / (1u64 << 30) as f64,
                    gib / secs.max(1e-9)
                );
            }
            summary
        })
    }

    /// Reads the shards in order while the table is alive; the strong reference is held for one shard at a time.
    pub(crate) fn prewarm_shards(table: &Weak<Self>) -> PlePrewarmSummary {
        let mut summary = PlePrewarmSummary::default();
        loop {
            let Some(table) = table.upgrade() else {
                summary.stopped = true;
                break;
            };
            let Some(shard) = table.shards.get(summary.shards) else {
                break;
            };
            let bytes = match &shard.backing {
                PleShardBacking::Mmap {
                    codes,
                    scales,
                } => (codes.prewarm() + scales.prewarm()) as u64,
                PleShardBacking::Pread { .. } => 0,
            };
            summary.bytes += bytes;
            summary.shards += 1;
        }
        summary
    }

    pub fn open_qwen4_shards(
        manifest: &OllamaManifest,
        prefix: &str,
        num_shards: usize,
        cache_bytes: usize,
        governor: Option<Arc<MemoryGovernor>>,
    ) -> io::Result<Self> {
        Self::open_qwen4_shards_with_backing(manifest, prefix, num_shards, cache_bytes, governor, ple_backing_mode())
    }

    pub fn open_qwen4_shards_with_backing(
        manifest: &OllamaManifest,
        prefix: &str,
        num_shards: usize,
        cache_bytes: usize,
        governor: Option<Arc<MemoryGovernor>>,
        backing_mode: DiskBackingMode,
    ) -> io::Result<Self> {
        // Every shard needs its own manifest layers, so never reserve more than the manifest can possibly hold.
        let mut shards = Vec::with_capacity(num_shards.min(manifest.layer_count()));
        let mut total_mapped_bytes = 0usize;

        for s in 0..num_shards {
            let key = format!("{prefix}.shard_{s}.weight");
            let header = manifest.read_blob_header(&key)?;
            let code_meta = header
                .tensors
                .get(&key)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing {key}")))?;
            let scale_key = format!("{key}.scale");
            let scale_meta = header
                .tensors
                .get(&scale_key)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing {scale_key}")))?;
            let gs_key = format!("{key}.global_scale");
            let gs_meta = header
                .tensors
                .get(&gs_key)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing {gs_key}")))?;

            let num_rows = *code_meta.shape.first().ok_or_else(|| invalid_data(format!("{key} has an empty shape")))?;
            if num_rows == 0 {
                return Err(invalid_data(format!("{key} has zero rows")));
            }
            let scale_rows = scale_meta.shape.first().copied();
            if scale_rows != Some(num_rows) {
                return Err(invalid_data(format!("{scale_key} has {scale_rows:?} rows but {key} has {num_rows} rows")));
            }
            let (code_off, code_len) = header.range_from_shape(code_meta)?;
            let (scale_off, scale_len) = header.range_from_shape(scale_meta)?;
            if code_len == 0 || scale_len == 0 || code_len % num_rows != 0 || scale_len % num_rows != 0 {
                return Err(invalid_data(format!(
                    "{key}: {code_len} code bytes / {scale_len} scale bytes are not a non-empty multiple of {num_rows} rows"
                )));
            }

            let file = open_random_access(&header.path)?;
            let global_scale = read_global_scale_f32(&file, &header, &gs_key, gs_meta)?;

            let backing = match backing_mode {
                DiskBackingMode::Pread => {
                    let file_len = file.metadata()?.len();
                    for (label, off, len) in [("code", code_off, code_len), ("scale", scale_off, scale_len)] {
                        let end = off
                            .checked_add(len as u64)
                            .ok_or_else(|| invalid_data(format!("{key} {label} range overflow")))?;
                        if end > file_len {
                            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
                        }
                    }
                    PleShardBacking::Pread {
                        file,
                        code_off,
                        code_len,
                        scale_off,
                        scale_len,
                    }
                },
                DiskBackingMode::Mmap => PleShardBacking::Mmap {
                    codes: MmapRegion::map_random_access(&file, code_off, code_len)?,
                    scales: MmapRegion::map_random_access(&file, scale_off, scale_len)?,
                },
            };
            total_mapped_bytes = total_mapped_bytes
                .checked_add(code_len)
                .and_then(|bytes| bytes.checked_add(scale_len))
                .ok_or_else(|| invalid_data("PLE mapped byte count overflow"))?;

            shards.push(MappedPleShard {
                shard_idx: s,
                num_rows,
                code_row_bytes: code_len / num_rows,
                scale_row_bytes: scale_len / num_rows,
                backing,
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

    pub fn is_mmap_backed(&self) -> bool {
        !self.shards.is_empty() && self.shards.iter().all(|s| matches!(s.backing, PleShardBacking::Mmap { .. }))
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
        self.fetch_packed_row(shard_idx, row_idx).map(|(row, scale, _)| (row, scale))
    }

    /// [`Self::lookup_packed_row`] that also reports whether the row came from the hot cache.
    fn fetch_packed_row(
        &self,
        shard_idx: usize,
        row_idx: usize,
    ) -> io::Result<(Vec<u8>, f32, bool)> {
        let shard = self
            .shards
            .get(shard_idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "PLE shard index out of range"))?;
        if row_idx >= shard.num_rows {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "PLE shard row out of range"));
        }
        let cache_key = (shard.shard_idx as u64, row_idx as u64);
        let packed_len = shard
            .code_row_bytes
            .checked_add(shard.scale_row_bytes)
            .ok_or_else(|| invalid_data("PLE packed row length overflow"))?;

        if let Some(hit) = self.hot_cache.get(cache_key) {
            return Ok((hit.to_vec(), shard.global_scale, true));
        }

        let mut row = vec![0u8; packed_len];
        // `row_idx < num_rows` and `num_rows * row_bytes` is the shard byte length, so these cannot overflow.
        shard.backing.read_codes(row_idx * shard.code_row_bytes, &mut row[..shard.code_row_bytes])?;
        shard.backing.read_scales(row_idx * shard.scale_row_bytes, &mut row[shard.code_row_bytes..])?;
        self.hot_cache.insert(cache_key, &row);
        Ok((row, shard.global_scale, false))
    }

    /// Checks the translator's declared `[total_rows, row_elems * 2]` byte table against what the shards
    /// actually hold: total row count and, for every shard, NVFP4 code/scale widths of `row_elems` BF16 values.
    pub fn validate_layout(
        &self,
        total_rows: usize,
        row_elems: usize,
    ) -> io::Result<()> {
        let actual_rows = self
            .shards
            .iter()
            .try_fold(0usize, |rows, shard| rows.checked_add(shard.num_rows))
            .ok_or_else(|| invalid_data("PLE shard row count overflow"))?;
        // Exports may pad shards, so more rows than declared is fine; fewer would make declared rows unreadable.
        if actual_rows < total_rows {
            return Err(invalid_data(format!(
                "PLE shards hold only {actual_rows} rows but the model config declares {total_rows}"
            )));
        }
        for shard in &self.shards {
            if shard.code_row_bytes.checked_mul(2) != Some(row_elems)
                || shard.scale_row_bytes.checked_mul(16) != Some(row_elems)
            {
                return Err(invalid_data(format!(
                    "PLE shard {} rows are {} code + {} scale bytes, which does not match {row_elems} BF16 values",
                    shard.shard_idx, shard.code_row_bytes, shard.scale_row_bytes
                )));
            }
        }
        Ok(())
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
        self.lookup_global_bf16_row_stats(global_row, row_elems, dst).map(|_| ())
    }

    /// [`Self::lookup_global_bf16_row`] that also reports packed-cache hit/miss and phase timings (the returned
    /// stats carry only `packed_hits`, `mmap_reads`, `fetch_ns` and `dequant_ns`).
    pub fn lookup_global_bf16_row_stats(
        &self,
        global_row: u32,
        row_elems: usize,
        dst: &mut [u8],
    ) -> io::Result<PleLookupStats> {
        if row_elems.checked_mul(2) != Some(dst.len()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "BF16 output slice length mismatch"));
        }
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
        if shard.code_row_bytes.checked_mul(2) != Some(row_elems) {
            return Err(invalid_data("NVFP4 code row width mismatch"));
        }
        if shard.scale_row_bytes.checked_mul(16) != Some(row_elems) {
            return Err(invalid_data("NVFP4 scale row width mismatch"));
        }

        let fetch_start = Instant::now();
        let (packed, global_scale, packed_hit) = self.fetch_packed_row(shard_idx, row_idx)?;
        let dequant_start = Instant::now();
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
        let done = Instant::now();
        Ok(PleLookupStats {
            packed_hits: packed_hit as u64,
            mmap_reads: !packed_hit as u64,
            fetch_ns: (dequant_start - fetch_start).as_nanos() as u64,
            dequant_ns: (done - dequant_start).as_nanos() as u64,
            ..PleLookupStats::default()
        })
    }

    /// Test-facing: empties the unified packed+decoded row cache (not the OS page cache). Counters are cumulative
    /// and untouched; a no-op unless called.
    pub(crate) fn clear_row_caches(&self) {
        self.hot_cache.clear();
    }

    /// Opt-in fast batch lookup (`UZU_PLE_FAST_LOOKUP`): returns each requested row as BF16 bytes, in `rows`
    /// order, byte-identical to [`Self::lookup_global_bf16_row`]. Rows already decoded are served from the
    /// shared `hot_cache` (keyed with [`DECODED_CACHE_KEY_TAG`], skipping packed fetch and dequant while
    /// sharing the same DRAM budget and `ModelRole::PleCache` reservation); the rest are resolved in parallel
    /// across up to [`FAST_MAX_THREADS`] scoped threads, each writing its own row buffers, then inserted in the
    /// shared cache. Errors are per row, exactly as the scalar path reports them.
    pub fn lookup_global_bf16_rows_fast(
        &self,
        rows: &[u32],
        row_elems: usize,
    ) -> (Vec<io::Result<Arc<[u8]>>>, PleLookupStats) {
        let wall_start = Instant::now();
        let mut stats = PleLookupStats::default();
        let cache = &self.hot_cache;
        let mut out: Vec<Option<io::Result<Arc<[u8]>>>> = Vec::with_capacity(rows.len());
        let mut misses: Vec<(usize, u32)> = Vec::new();
        for (i, &row) in rows.iter().enumerate() {
            match cache.get((DECODED_CACHE_KEY_TAG, row as u64)) {
                Some(hit) if hit.len() == row_elems * 2 => {
                    stats.decoded_hits += 1;
                    out.push(Some(Ok(hit)));
                },
                _ => {
                    misses.push((i, row));
                    out.push(None);
                },
            }
        }

        let decode = |chunk: &[(usize, u32)]| -> (Vec<(usize, io::Result<Arc<[u8]>>)>, PleLookupStats) {
            let mut local = PleLookupStats::default();
            let results = chunk
                .iter()
                .map(|&(i, row)| {
                    let mut buf = vec![0u8; row_elems * 2];
                    let res = match self.lookup_global_bf16_row_stats(row, row_elems, &mut buf) {
                        Ok(row_stats) => {
                            local.accumulate(&row_stats);
                            Ok(Arc::from(buf))
                        },
                        Err(err) => Err(err),
                    };
                    (i, res)
                })
                .collect();
            (results, local)
        };

        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(FAST_MAX_THREADS)
            .min(misses.len().div_ceil(FAST_MIN_ROWS_PER_THREAD))
            .max(1);
        let batches: Vec<(Vec<(usize, io::Result<Arc<[u8]>>)>, PleLookupStats)> = if threads == 1 {
            vec![decode(&misses)]
        } else {
            let chunk_len = misses.len().div_ceil(threads);
            std::thread::scope(|scope| {
                let handles: Vec<_> = misses.chunks(chunk_len).map(|chunk| scope.spawn(|| decode(chunk))).collect();
                handles.into_iter().map(|h| h.join().expect("PLE lookup worker panicked")).collect()
            })
        };
        for (results, local) in batches {
            stats.accumulate(&local);
            for (i, res) in results {
                if let Ok(bytes) = &res {
                    cache.insert((DECODED_CACHE_KEY_TAG, rows[i] as u64), bytes);
                }
                out[i] = Some(res);
            }
        }
        stats.wall_ns = wall_start.elapsed().as_nanos() as u64;
        (out.into_iter().map(|r| r.expect("every row resolved")).collect(), stats)
    }
}

/// CPU exact reference for F8E4M3 (OCP FP8) -> f32.
pub fn cpu_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 {
        -1.0f32
    } else {
        1.0f32
    };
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
    if (nibble & 0x8) != 0 {
        -mag
    } else {
        mag
    }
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
