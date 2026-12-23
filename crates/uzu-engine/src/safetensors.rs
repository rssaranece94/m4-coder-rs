#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::{
    collections::HashMap,
    os::unix::fs::FileExt as StdFileExt,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use derive_more::Debug;
use serde::Deserialize;
use thiserror::Error;

use crate::{
    backends::common::{Backend, Context, CpuBuffer, GlobalBufferCpuGpu},
    data_type::{DataType, DataTypeRepr},
    safetensors_ollama::{
        OllamaManifest, OllamaShardedPleTable, checked_header_data_start, invalid_data, validated_range,
    },
    utils::{file::File, size_for_shape::checked_size_for_shape, strict_serde::DeserializeStrictOwned},
};

fn size_overflow_error<B: Backend>(
    key: &str,
    shape: &[u32],
    data_type: DataType,
) -> ParameterLoaderError<B> {
    ParameterLoaderError::InvalidTensorRepresentation {
        key: key.to_owned(),
        shape: shape.into(),
        data_type,
        expected_size: usize::MAX,
        global_offset: 0,
        begin: 0,
        end: 0,
    }
}

#[derive(Debug, Error)]
pub enum ParameterLoaderError<B: Backend> {
    #[error("IO error: {0}")]
    IO(#[from] std::io::Error),
    #[error("Unable to deserialize safetensors header JSON: {0}")]
    HeaderDeserialization(#[from] serde_json::Error),
    #[error("Key {0:?} not found")]
    KeyNotFound(String),
    #[error("Unable to deserialize metadata {key:?}: {source}")]
    MetadataDeserializationError {
        key: String,
        #[source]
        source: serde_json::Error,
    },
    #[error(
        "Invalid tensor {key:?}: got {shape:?} @ {data_type:?}, expected {expected_shape:?} @ {expected_data_type:?}"
    )]
    InvalidTensor {
        key: String,
        shape: Box<[u32]>,
        data_type: DataType,
        expected_shape: Box<[u32]>,
        expected_data_type: DataType,
    },
    #[error(
        "Invalid representation for tensor {key:?}: {shape:?} @ {data_type:?} requires {expected_size} bytes, global_offset={global_offset}, begin={begin}, end={end}"
    )]
    InvalidTensorRepresentation {
        key: String,
        shape: Box<[u32]>,
        data_type: DataType,
        expected_size: usize,
        global_offset: u64,
        begin: u64,
        end: u64,
    },
    #[error("Unread tensors: {0:?}")]
    UnreadTensors(Vec<String>),
    #[error("Backend error: {0}")]
    BackendError(#[source] B::Error),
}

#[derive(Deserialize)]
struct Header {
    #[serde(default, rename = "__metadata__")]
    metadata: HashMap<String, String>,
    #[serde(flatten)]
    tensors: HashMap<String, TensorInfo>,
}

#[derive(Deserialize)]
struct TensorInfo {
    dtype: DataType,
    shape: Box<[u32]>,
    data_offsets: (u64, u64),
    #[serde(skip)]
    read: AtomicBool,
}

#[cfg(not(target_arch = "wasm32"))]
pub struct TensorRegion {
    pub path: PathBuf,
    pub range: std::range::Range<u64>,
}

pub struct ParameterLoader<'a, B: Backend> {
    #[cfg(not(target_arch = "wasm32"))]
    path: PathBuf,
    file: File,
    context: &'a B::Context,
    header: Header,
    data_offset: u64,
    file_len: u64,
}

impl<'a, B: Backend> ParameterLoader<'a, B> {
    pub async fn new(
        path: impl AsRef<Path>,
        context: &'a B::Context,
    ) -> Result<Self, ParameterLoaderError<B>> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).await?;
        let mut header_size = [0; 8];
        file.read_exact_at(&mut header_size, 0).await?;
        let header_size = u64::from_le_bytes(header_size);
        let file_len = file.len().await?;
        let data_offset = checked_header_data_start(header_size, file_len)?;
        let mut header = vec![0; header_size as usize];
        file.read_exact_at(&mut header, 8).await?;
        let header: Header = serde_json::from_slice(&header)?;
        Ok(Self {
            #[cfg(not(target_arch = "wasm32"))]
            path,
            file,
            context,
            header,
            data_offset,
            file_len,
        })
    }

    pub fn tree(&self) -> ParameterTree<'_, B> {
        ParameterTree {
            source: ParameterSourceRef::File(self),
            prefix: String::new(),
        }
    }

    pub fn assert_all_tensors_read(&self) -> Result<(), ParameterLoaderError<B>> {
        let mut unread = self
            .header
            .tensors
            .iter()
            .filter(|(_, tensor)| !tensor.read.load(Ordering::Relaxed))
            .map(|(key, _)| key.clone())
            .collect::<Vec<_>>();
        if unread.is_empty() {
            Ok(())
        } else {
            unread.sort();
            Err(ParameterLoaderError::UnreadTensors(unread))
        }
    }
}

#[derive(Clone)]
pub(crate) enum VirtualTensorSource {
    OllamaBlob {
        blob_key: String,
        subtensor_name: String,
        dtype: DataType,
        shape: Box<[u32]>,
        bf16_to_f32: bool,
    },
    /// Reads `(num_chunks * 2)` row-blocks from an Ollama BF16 matrix, keeping either even (`part = 0`: Q)
    /// or odd (`part = 1`: Gate) chunks.
    OllamaDeinterleavedChunks {
        blob_key: String,
        subtensor_name: String,
        dtype: DataType,
        shape: Box<[u32]>,
        num_chunks: u32,
        chunk_rows: u32,
        part: u32,
    },
    /// Reads `[experts, 2 * half_rows, ...]` and swaps the two `half_rows` halves per expert (`[gate, up]` -> `[up, gate]`).
    OllamaExpertHalfSwapped {
        blob_key: String,
        subtensor_name: String,
        dtype: DataType,
        shape: Box<[u32]>,
        experts: u32,
    },
    /// Reads a tensor from an auxiliary `OllamaManifest` (e.g. a standalone DFlash2/MTP drafter manifest).
    OllamaExternalBlob {
        manifest: Arc<OllamaManifest>,
        blob_key: String,
        subtensor_name: String,
        dtype: DataType,
        shape: Box<[u32]>,
        bf16_to_f32: bool,
    },
    /// Reads `[2, kernel_size, model_dim]` BF16 `base_kernel` from an Ollama DFlash2 blob,
    /// extracts `side` (`0 = pre_conv`, `1 = post_conv`), transposes to `[model_dim, kernel_size]`,
    /// and reverses tap order (`dst[c, tap] = src[side, kernel_size - 1 - tap, c]`).
    OllamaDFlashConvKernel {
        manifest: Arc<OllamaManifest>,
        blob_key: String,
        subtensor_name: String,
        shape: Box<[u32]>,
        kernel_size: u32,
        side: u32,
    },
    ShardedPle {
        table: Arc<OllamaShardedPleTable>,
        dtype: DataType,
        shape: Box<[u32]>,
    },
    #[allow(dead_code)]
    InMemory {
        dtype: DataType,
        shape: Box<[u32]>,
        bytes: Arc<[u8]>,
    },
}

struct VirtualTensorEntry {
    source: VirtualTensorSource,
    read: AtomicBool,
}

pub(crate) struct VirtualParameterProvider<'a, B: Backend> {
    manifest: Arc<OllamaManifest>,
    context: &'a B::Context,
    metadata: HashMap<String, String>,
    tensors: HashMap<String, VirtualTensorEntry>,
}

impl<'a, B: Backend> VirtualParameterProvider<'a, B> {
    pub fn new(
        manifest: Arc<OllamaManifest>,
        context: &'a B::Context,
    ) -> Self {
        Self {
            manifest,
            context,
            metadata: HashMap::new(),
            tensors: HashMap::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn read_ollama_blob_into(
        manifest: &OllamaManifest,
        blob_key: &str,
        subtensor_name: &str,
        bf16_to_f32: bool,
        key: &str,
        actual_shape: &[u32],
        actual_dtype: DataType,
        expected_size: usize,
        dst: &mut [u8],
    ) -> Result<(), ParameterLoaderError<B>> {
        let header = manifest.read_blob_header(blob_key)?;
        let meta =
            header.tensors.get(subtensor_name).ok_or_else(|| ParameterLoaderError::KeyNotFound(key.to_owned()))?;
        let (offset, raw_len) = header.range(meta, None)?;
        let file = std::fs::File::open(&header.path)?;
        let representation_error = || ParameterLoaderError::InvalidTensorRepresentation {
            key: key.to_owned(),
            shape: actual_shape.into(),
            data_type: actual_dtype,
            expected_size,
            global_offset: header.data_start,
            begin: meta.data_offsets.0,
            end: meta.data_offsets.1,
        };
        if bf16_to_f32 {
            if raw_len % 2 != 0 || raw_len.checked_mul(2) != Some(expected_size) {
                return Err(representation_error());
            }
            let mut tmp = vec![0u8; raw_len];
            StdFileExt::read_exact_at(&file, &mut tmp, offset)?;
            for (idx, chunk) in tmp.chunks_exact(2).enumerate() {
                let bf_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                let f32_bits = (u32::from(bf_bits) << 16).to_le_bytes();
                dst[idx * 4..idx * 4 + 4].copy_from_slice(&f32_bits);
            }
        } else {
            if raw_len != expected_size {
                return Err(representation_error());
            }
            StdFileExt::read_exact_at(&file, dst, offset)?;
        }
        Ok(())
    }

    pub fn insert_metadata(
        &mut self,
        key: impl Into<String>,
        json: impl Into<String>,
    ) {
        self.metadata.insert(key.into(), json.into());
    }

    pub fn insert_tensor(
        &mut self,
        key: impl Into<String>,
        source: VirtualTensorSource,
    ) {
        self.tensors.insert(
            key.into(),
            VirtualTensorEntry {
                source,
                read: AtomicBool::new(false),
            },
        );
    }

    pub fn tree(&self) -> ParameterTree<'_, B> {
        ParameterTree {
            source: ParameterSourceRef::Virtual(self),
            prefix: String::new(),
        }
    }

    pub fn assert_all_tensors_read(&self) -> Result<(), ParameterLoaderError<B>> {
        let mut unread = self
            .tensors
            .iter()
            .filter(|(_, entry)| !entry.read.load(Ordering::Relaxed))
            .map(|(key, _)| key.clone())
            .collect::<Vec<_>>();
        if unread.is_empty() {
            Ok(())
        } else {
            unread.sort();
            Err(ParameterLoaderError::UnreadTensors(unread))
        }
    }

    fn read_virtual_bytes(
        &self,
        key: &str,
        expected_shape: &[u32],
        expected_dtype: DataType,
        dst: &mut [u8],
    ) -> Result<(), ParameterLoaderError<B>> {
        let entry = self.tensors.get(key).ok_or_else(|| ParameterLoaderError::KeyNotFound(key.to_owned()))?;
        let (actual_shape, actual_dtype) = match &entry.source {
            VirtualTensorSource::OllamaBlob {
                shape,
                dtype,
                ..
            }
            | VirtualTensorSource::OllamaDeinterleavedChunks {
                shape,
                dtype,
                ..
            }
            | VirtualTensorSource::OllamaExpertHalfSwapped {
                shape,
                dtype,
                ..
            }
            | VirtualTensorSource::OllamaExternalBlob {
                shape,
                dtype,
                ..
            }
            | VirtualTensorSource::ShardedPle {
                shape,
                dtype,
                ..
            }
            | VirtualTensorSource::InMemory {
                shape,
                dtype,
                ..
            } => (shape.as_ref(), *dtype),
            VirtualTensorSource::OllamaDFlashConvKernel {
                shape,
                ..
            } => (shape.as_ref(), DataType::BF16),
        };
        if (actual_shape, actual_dtype) != (expected_shape, expected_dtype) {
            return Err(ParameterLoaderError::InvalidTensor {
                key: key.to_owned(),
                shape: actual_shape.into(),
                data_type: actual_dtype,
                expected_shape: expected_shape.into(),
                expected_data_type: expected_dtype,
            });
        }
        let expected_size = checked_size_for_shape(expected_shape, expected_dtype)
            .ok_or_else(|| size_overflow_error(key, expected_shape, expected_dtype))?;
        if dst.len() != expected_size {
            return Err(ParameterLoaderError::InvalidTensorRepresentation {
                key: key.to_owned(),
                shape: actual_shape.into(),
                data_type: actual_dtype,
                expected_size,
                global_offset: 0,
                begin: 0,
                end: dst.len() as u64,
            });
        }
        match &entry.source {
            VirtualTensorSource::OllamaBlob {
                blob_key,
                subtensor_name,
                bf16_to_f32,
                ..
            } => {
                Self::read_ollama_blob_into(
                    &self.manifest,
                    blob_key,
                    subtensor_name,
                    *bf16_to_f32,
                    key,
                    actual_shape,
                    actual_dtype,
                    expected_size,
                    dst,
                )?;
            },
            VirtualTensorSource::OllamaExternalBlob {
                manifest,
                blob_key,
                subtensor_name,
                bf16_to_f32,
                ..
            } => {
                Self::read_ollama_blob_into(
                    manifest,
                    blob_key,
                    subtensor_name,
                    *bf16_to_f32,
                    key,
                    actual_shape,
                    actual_dtype,
                    expected_size,
                    dst,
                )?;
            },
            VirtualTensorSource::OllamaDFlashConvKernel {
                manifest,
                blob_key,
                subtensor_name,
                shape,
                kernel_size,
                side,
            } => {
                let header = manifest.read_blob_header(blob_key)?;
                let meta = header
                    .tensors
                    .get(subtensor_name)
                    .ok_or_else(|| ParameterLoaderError::KeyNotFound(key.to_owned()))?;
                let &[model_dim, shape_ksz] = shape.as_ref() else {
                    return Err(
                        invalid_data(format!("{key}: DFlash conv kernel shape must be 2-D, got {shape:?}")).into()
                    );
                };
                if shape_ksz != *kernel_size || *side > 1 {
                    return Err(invalid_data(format!(
                        "{key}: DFlash conv kernel shape {shape:?} / kernel_size {kernel_size} / side {side} are inconsistent"
                    ))
                    .into());
                }
                let model_dim = model_dim as usize;
                let ksz = *kernel_size as usize;
                let side_bytes = ksz
                    .checked_mul(model_dim)
                    .and_then(|elems| elems.checked_mul(2))
                    .ok_or_else(|| invalid_data(format!("{key}: DFlash conv kernel size overflows")))?;
                let (offset, _raw_len) = header.range(meta, side_bytes.checked_mul(2))?;
                let file = std::fs::File::open(&header.path)?;
                let mut tmp = vec![0u8; side_bytes];
                // `side <= 1` and the validated range covers `2 * side_bytes`, so this stays in bounds.
                StdFileExt::read_exact_at(&file, &mut tmp, offset + (*side as usize * side_bytes) as u64)?;
                for tap in 0..ksz {
                    let rev_tap = ksz - 1 - tap;
                    let src_row = &tmp[rev_tap * model_dim * 2..(rev_tap + 1) * model_dim * 2];
                    for ch in 0..model_dim {
                        let dst_off = (ch * ksz + tap) * 2;
                        dst[dst_off..dst_off + 2].copy_from_slice(&src_row[ch * 2..ch * 2 + 2]);
                    }
                }
            },
            VirtualTensorSource::OllamaDeinterleavedChunks {
                blob_key,
                subtensor_name,
                num_chunks,
                chunk_rows,
                part,
                ..
            } => {
                let header = self.manifest.read_blob_header(blob_key)?;
                let meta = header
                    .tensors
                    .get(subtensor_name)
                    .ok_or_else(|| ParameterLoaderError::KeyNotFound(key.to_owned()))?;
                let num_chunks = *num_chunks as usize;
                if num_chunks == 0 || *part > 1 || expected_size % num_chunks != 0 {
                    return Err(invalid_data(format!(
                        "{key}: cannot split {expected_size} bytes into {num_chunks} chunks (part {part})"
                    ))
                    .into());
                }
                let (offset, _raw_len) = header.range(meta, expected_size.checked_mul(2))?;
                let chunk_bytes = expected_size / num_chunks;
                let file = std::fs::File::open(&header.path)?;
                let _ = chunk_rows;
                for c in 0..num_chunks {
                    let src_idx = c * 2 + *part as usize;
                    StdFileExt::read_exact_at(
                        &file,
                        &mut dst[c * chunk_bytes..(c + 1) * chunk_bytes],
                        offset + (src_idx * chunk_bytes) as u64,
                    )?;
                }
            },
            VirtualTensorSource::OllamaExpertHalfSwapped {
                blob_key,
                subtensor_name,
                experts,
                ..
            } => {
                let header = self.manifest.read_blob_header(blob_key)?;
                let meta = header
                    .tensors
                    .get(subtensor_name)
                    .ok_or_else(|| ParameterLoaderError::KeyNotFound(key.to_owned()))?;
                let experts = *experts as usize;
                if experts == 0 || expected_size % experts != 0 || (expected_size / experts) % 2 != 0 {
                    return Err(invalid_data(format!(
                        "{key}: {expected_size} bytes cannot be split into {experts} experts of two equal halves"
                    ))
                    .into());
                }
                let (base_off, _raw_len) = header.range(meta, Some(expected_size))?;
                let expert_bytes = expected_size / experts;
                let half_bytes = expert_bytes / 2;
                let file = std::fs::File::open(&header.path)?;
                for e in 0..experts {
                    let src_e = base_off + (e * expert_bytes) as u64;
                    let dst_e = e * expert_bytes;
                    // Source layout is [gate (0..half), up (half..2*half)]; target MoE expects [up, gate].
                    StdFileExt::read_exact_at(&file, &mut dst[dst_e..dst_e + half_bytes], src_e + half_bytes as u64)?;
                    StdFileExt::read_exact_at(&file, &mut dst[dst_e + half_bytes..dst_e + expert_bytes], src_e)?;
                }
            },
            VirtualTensorSource::ShardedPle {
                ..
            } => {
                return Err(ParameterLoaderError::KeyNotFound(key.to_owned()));
            },
            VirtualTensorSource::InMemory {
                bytes,
                ..
            } => {
                if bytes.len() != expected_size {
                    return Err(ParameterLoaderError::InvalidTensorRepresentation {
                        key: key.to_owned(),
                        shape: actual_shape.into(),
                        data_type: actual_dtype,
                        expected_size,
                        global_offset: 0,
                        begin: 0,
                        end: bytes.len() as u64,
                    });
                }
                dst.copy_from_slice(bytes);
            },
        }
        entry.read.store(true, Ordering::Relaxed);
        Ok(())
    }
}

enum ParameterSourceRef<'a, B: Backend> {
    File(&'a ParameterLoader<'a, B>),
    Virtual(&'a VirtualParameterProvider<'a, B>),
}

impl<B: Backend> Clone for ParameterSourceRef<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<B: Backend> Copy for ParameterSourceRef<'_, B> {}

pub struct ParameterTree<'a, B: Backend> {
    source: ParameterSourceRef<'a, B>,
    prefix: String,
}

impl<B: Backend> ParameterTree<'_, B> {
    pub fn subtree(
        &self,
        name: &str,
    ) -> Self {
        Self {
            source: self.source,
            prefix: format!("{}{name}.", self.prefix),
        }
    }

    pub fn metadata<T: DeserializeStrictOwned>(
        &self,
        name: &str,
    ) -> Result<T, ParameterLoaderError<B>> {
        let key = format!("{}{name}", self.prefix);
        let json = match self.source {
            ParameterSourceRef::File(loader) => loader.header.metadata.get(&key),
            ParameterSourceRef::Virtual(provider) => provider.metadata.get(&key),
        }
        .ok_or_else(|| ParameterLoaderError::KeyNotFound(key.clone()))?;
        serde_json::from_str(json).map_err(|source| ParameterLoaderError::MetadataDeserializationError {
            key,
            source,
        })
    }

    fn file_tensor<'a>(
        loader: &'a ParameterLoader<'a, B>,
        key: String,
        shape: &[u32],
        dtype: DataType,
    ) -> Result<&'a TensorInfo, ParameterLoaderError<B>> {
        let tensor = loader.header.tensors.get(&key).ok_or_else(|| ParameterLoaderError::KeyNotFound(key.clone()))?;
        if (tensor.shape.as_ref(), tensor.dtype) != (shape, dtype) {
            return Err(ParameterLoaderError::InvalidTensor {
                key,
                shape: tensor.shape.clone(),
                data_type: tensor.dtype,
                expected_shape: shape.into(),
                expected_data_type: dtype,
            });
        }
        let (start, end) = tensor.data_offsets;
        let expected_size = checked_size_for_shape(shape, dtype).unwrap_or(usize::MAX);
        let representation_error = || ParameterLoaderError::InvalidTensorRepresentation {
            key: key.clone(),
            shape: tensor.shape.clone(),
            data_type: tensor.dtype,
            expected_size,
            global_offset: loader.data_offset,
            begin: start,
            end,
        };
        if expected_size == usize::MAX {
            return Err(representation_error());
        }
        validated_range(tensor.data_offsets, loader.data_offset, loader.file_len, Some(expected_size))
            .map_err(|_| representation_error())?;
        Ok(tensor)
    }

    pub fn ignore(
        &self,
        name: &str,
        shape: &[u32],
        dtype: DataType,
    ) -> Result<(), ParameterLoaderError<B>> {
        let key = format!("{}{name}", self.prefix);
        match self.source {
            ParameterSourceRef::File(loader) => {
                let tensor = Self::file_tensor(loader, key, shape, dtype)?;
                tensor.read.store(true, Ordering::Relaxed);
                Ok(())
            },
            ParameterSourceRef::Virtual(provider) => {
                let entry = provider.tensors.get(&key).ok_or_else(|| ParameterLoaderError::KeyNotFound(key.clone()))?;
                entry.read.store(true, Ordering::Relaxed);
                Ok(())
            },
        }
    }

    pub async fn read_buffer(
        &self,
        name: &str,
        shape: &[u32],
        dtype: DataType,
    ) -> Result<B::GlobalGpuBuffer, ParameterLoaderError<B>> {
        let key = format!("{}{name}", self.prefix);
        match self.source {
            ParameterSourceRef::File(loader) => {
                let tensor = Self::file_tensor(loader, key, shape, dtype)?;
                let (start, end) = tensor.data_offsets;
                let mut buffer = loader
                    .context
                    .create_buffer_cpu_gpu((end - start) as usize)
                    .map_err(ParameterLoaderError::BackendError)?;
                loader.file.read_exact_at(buffer.as_slice_mut::<u8>(), loader.data_offset + start).await?;
                tensor.read.store(true, Ordering::Relaxed);
                buffer.handoff().map_err(ParameterLoaderError::BackendError)
            },
            ParameterSourceRef::Virtual(provider) => {
                let expected_size =
                    checked_size_for_shape(shape, dtype).ok_or_else(|| size_overflow_error(&key, shape, dtype))?;
                let mut buffer = provider
                    .context
                    .create_buffer_cpu_gpu(expected_size)
                    .map_err(ParameterLoaderError::BackendError)?;
                provider.read_virtual_bytes(&key, shape, dtype, buffer.as_slice_mut::<u8>())?;
                buffer.handoff().map_err(ParameterLoaderError::BackendError)
            },
        }
    }

    pub async fn read_slice<T: DataTypeRepr>(
        &self,
        name: &str,
        shape: &[u32],
    ) -> Result<Box<[T]>, ParameterLoaderError<B>> {
        let key = format!("{}{name}", self.prefix);
        let expected_size = checked_size_for_shape(shape, T::data_type())
            .ok_or_else(|| size_overflow_error(&key, shape, T::data_type()))?;
        let data = match self.source {
            ParameterSourceRef::File(loader) => {
                // Validate against the header and file length before allocating.
                let tensor = Self::file_tensor(loader, key, shape, T::data_type())?;
                let (start, _end) = tensor.data_offsets;
                let mut data = vec![T::zeroed(); expected_size / size_of::<T>()];
                loader.file.read_exact_at(bytemuck::cast_slice_mut(&mut data), loader.data_offset + start).await?;
                tensor.read.store(true, Ordering::Relaxed);
                data
            },
            ParameterSourceRef::Virtual(provider) => {
                let mut data = vec![T::zeroed(); expected_size / size_of::<T>()];
                provider.read_virtual_bytes(&key, shape, T::data_type(), bytemuck::cast_slice_mut(&mut data))?;
                data
            },
        };
        Ok(data.into_boxed_slice())
    }

    /// Reads a tensor's raw bytes into host memory (any data type, validated against `shape` and `dtype`).
    pub async fn read_bytes(
        &self,
        name: &str,
        shape: &[u32],
        dtype: DataType,
    ) -> Result<Box<[u8]>, ParameterLoaderError<B>> {
        let key = format!("{}{name}", self.prefix);
        let expected_size =
            checked_size_for_shape(shape, dtype).ok_or_else(|| size_overflow_error(&key, shape, dtype))?;
        let mut data = vec![0u8; expected_size];
        match self.source {
            ParameterSourceRef::File(loader) => {
                let tensor = Self::file_tensor(loader, key, shape, dtype)?;
                let (start, _end) = tensor.data_offsets;
                loader.file.read_exact_at(&mut data, loader.data_offset + start).await?;
                tensor.read.store(true, Ordering::Relaxed);
            },
            ParameterSourceRef::Virtual(provider) => {
                provider.read_virtual_bytes(&key, shape, dtype, &mut data)?;
            },
        }
        Ok(data.into_boxed_slice())
    }

    /// Like [`Self::read_buffer`], but just returns a handle to the file location.
    ///
    /// This is used to read the ngram embedding table from disk.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn claim(
        &self,
        name: &str,
        shape: &[u32],
        dtype: DataType,
    ) -> Result<TensorRegion, ParameterLoaderError<B>> {
        let key = format!("{}{name}", self.prefix);
        match self.source {
            ParameterSourceRef::File(loader) => {
                let tensor = Self::file_tensor(loader, key, shape, dtype)?;
                let (start, end) = tensor.data_offsets;
                tensor.read.store(true, Ordering::Relaxed);
                Ok(TensorRegion {
                    path: loader.path.clone(),
                    range: (loader.data_offset + start..loader.data_offset + end).into(),
                })
            },
            ParameterSourceRef::Virtual(provider) => {
                let entry = provider.tensors.get(&key).ok_or_else(|| ParameterLoaderError::KeyNotFound(key.clone()))?;
                let (manifest, blob_key, subtensor_name, actual_shape, actual_dtype) = match &entry.source {
                    VirtualTensorSource::OllamaBlob {
                        blob_key,
                        subtensor_name,
                        shape,
                        dtype,
                        ..
                    } => (&provider.manifest, blob_key, subtensor_name, shape, *dtype),
                    VirtualTensorSource::OllamaExternalBlob {
                        manifest,
                        blob_key,
                        subtensor_name,
                        shape,
                        dtype,
                        ..
                    } => (manifest, blob_key, subtensor_name, shape, *dtype),
                    _ => return Err(ParameterLoaderError::KeyNotFound(key)),
                };
                if (actual_shape.as_ref(), actual_dtype) != (shape, dtype) {
                    return Err(ParameterLoaderError::InvalidTensor {
                        key,
                        shape: actual_shape.clone(),
                        data_type: actual_dtype,
                        expected_shape: shape.into(),
                        expected_data_type: dtype,
                    });
                }
                let header = manifest.read_blob_header(blob_key)?;
                let meta =
                    header.tensors.get(subtensor_name).ok_or_else(|| ParameterLoaderError::KeyNotFound(key.clone()))?;
                let expected_size =
                    checked_size_for_shape(shape, dtype).ok_or_else(|| size_overflow_error(&key, shape, dtype))?;
                let (offset, len) = header.range(meta, Some(expected_size))?;
                entry.read.store(true, Ordering::Relaxed);
                Ok(TensorRegion {
                    path: header.path,
                    range: (offset..offset + len as u64).into(),
                })
            },
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn claim_sharded_ple(
        &self,
        name: &str,
        shape: &[u32],
        dtype: DataType,
    ) -> Result<Option<Arc<OllamaShardedPleTable>>, ParameterLoaderError<B>> {
        let key = format!("{}{name}", self.prefix);
        match self.source {
            ParameterSourceRef::File(_) => Ok(None),
            ParameterSourceRef::Virtual(provider) => {
                let entry = provider.tensors.get(&key).ok_or_else(|| ParameterLoaderError::KeyNotFound(key.clone()))?;
                let VirtualTensorSource::ShardedPle {
                    table,
                    shape: actual_shape,
                    dtype: actual_dtype,
                } = &entry.source
                else {
                    return Ok(None);
                };
                if (actual_shape.as_ref(), *actual_dtype) != (shape, dtype) {
                    return Err(ParameterLoaderError::InvalidTensor {
                        key,
                        shape: actual_shape.clone(),
                        data_type: *actual_dtype,
                        expected_shape: shape.into(),
                        expected_data_type: dtype,
                    });
                }
                entry.read.store(true, Ordering::Relaxed);
                Ok(Some(table.clone()))
            },
        }
    }
}

#[cfg(test)]
#[path = "../unit/safetensors_test.rs"]
mod tests;
