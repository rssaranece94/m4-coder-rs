use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Context, GlobalGpuBuffer, Kernels,
        gpu_types::{
            qkv_norm::{QKVL2Op, QKVNormParams},
            rope::RoPEKind,
        },
        kernel::{
            AttentionPrepareKernel, IndexerCacheUpdateKernel,
            attention::KeyBlocks,
            indexer::{IndexerKernel, IndexerPrecision},
            radix_top_k_small::MAX_K,
        },
    },
    config::{
        normalization::{NormalizationConfig, UpcastMode},
        token_mixer::sparse_attention::SparseAttentionIndexerConfig,
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        mixer::attention::{ATTENTION_SUFFIX_CAPACITY, AttentionNewError, KVCacheState, rope::RoPE},
    },
    safetensors::ParameterTree,
};

pub struct Indexer<B: Backend> {
    pub config: SparseAttentionIndexerConfig,
    norm_params: QKVNormParams,
    query_norm_scales: Option<B::GlobalGpuBuffer>,
    key_norm_scales: Option<B::GlobalGpuBuffer>,
    prepare: Option<[[<B::Kernels as Kernels>::AttentionPrepareKernel; 2]; 2]>,
    kernel: <B::Kernels as Kernels>::IndexerKernel,
}

impl<B: Backend> Indexer<B> {
    pub async fn new(
        config: SparseAttentionIndexerConfig,
        rope: &RoPE<B>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, AttentionNewError<B>> {
        if !<B::Kernels as Kernels>::IndexerKernel::is_supported(context) {
            return Err(AttentionNewError::IndexerNotSupported);
        }
        assert!(
            (1..=ATTENTION_SUFFIX_CAPACITY).contains(&config.compression_ratio)
                && config.token_budget.is_multiple_of(config.compression_ratio)
        );
        assert!((1..=MAX_K).contains(&(config.token_budget / config.compression_ratio)) && rope.dim <= config.head_dim);
        let mut norm_params = QKVNormParams::default();
        let mut load_norm = async |slot: usize, norm: &NormalizationConfig, name: &str| {
            assert!(!norm.subtract_mean && !norm.has_biases, "indexer requires RMS normalization");
            norm_params.op[slot] = QKVL2Op::RmsNorm as u32;
            norm_params.full_layer[slot] = u32::from(norm.upcast_mode == UpcastMode::FullLayer);
            norm_params.epsilon[slot] = norm.epsilon;
            norm_params.scale_offset[slot] = norm.scale_offset.unwrap_or(0.0);
            Ok::<_, AttentionNewError<B>>(if norm.has_scale {
                Some(parameter_tree.subtree(name).read_buffer("scales", &[config.head_dim], DataType::F32).await?)
            } else {
                None
            })
        };
        let query_norm_scales = load_norm(0, &config.query_norm_config, "query_norm").await?;
        let key_norm_scales = load_norm(1, &config.key_norm_config, "key_norm").await?;
        let precision = <B::Kernels as Kernels>::IndexerKernel::default_precision(context, config.head_dim);
        let prepare = if precision == IndexerPrecision::Int8 {
            let make_prepare = |has_queries, has_trie| {
                <B::Kernels as Kernels>::AttentionPrepareKernel::new(
                    context,
                    DataType::BF16,
                    config.head_dim,
                    rope.kind(),
                    Some(rope.dim),
                    1,
                    0,
                    true,
                    has_queries,
                    has_queries && query_norm_scales.is_some(),
                    key_norm_scales.is_some(),
                    false,
                    true,
                    config.compression_ratio,
                    has_trie,
                )
                .map_err(AttentionNewError::Backend)
            };
            Some([
                [make_prepare(false, false)?, make_prepare(false, true)?],
                [make_prepare(true, false)?, make_prepare(true, true)?],
            ])
        } else {
            None
        };
        Ok(Self {
            prepare,
            kernel: <B::Kernels as Kernels>::IndexerKernel::new_with_precision(
                context,
                config.num_heads,
                config.head_dim,
                config.compression_ratio,
                precision,
            )
            .map_err(AttentionNewError::Backend)?,
            config,
            norm_params,
            query_norm_scales,
            key_norm_scales,
        })
    }

    pub fn projection_dim(&self) -> u32 {
        (self.config.num_heads + 1) * self.config.head_dim
    }

    /// `projected` starts at the indexer Q/K heads.
    pub fn encode(
        &self,
        keys: &mut IndexerCache<B>,
        projected: impl BufferRef<Backend = B>,
        projected_row_stride: u32,
        rope: &RoPE<B>,
        topology: &BatchTopology<B>,
        cache: KVCacheState,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<Option<KeyBlocks<B::ScratchBuffer>>, B::Error> {
        let prefix = cache.prefix_len();
        let rope_kind = rope.kind();
        let rope_dim = rope.dim;
        let rope = rope.arguments(topology.kind(), cache);
        let block_budget = self.config.token_budget / self.config.compression_ratio;
        let suffix = topology.size();
        assert!(suffix <= ATTENTION_SUFFIX_CAPACITY);
        let requires_block_ranking = (prefix + suffix) / self.config.compression_ratio > block_budget;
        let query_heads = if requires_block_ranking {
            self.config.num_heads
        } else {
            0
        };
        let block_ids_bytes = if requires_block_ranking {
            (suffix * block_budget) as usize * size_of::<i32>()
        } else {
            0
        };
        let draft_rows_bytes = (suffix * self.config.compression_ratio) as usize * size_of::<i32>();
        let mut query_blocks = command_buffer.allocate_scratch(block_ids_bytes + draft_rows_bytes)?;
        self.kernel.prepare_draft_blocks(
            topology.nodes(),
            suffix,
            prefix,
            (&mut query_blocks).subrange_mut(block_ids_bytes..),
            command_buffer,
        );
        let query_rows = suffix * query_heads;
        let skipped_query_bytes =
            ((self.config.num_heads - query_heads) * self.config.head_dim) as usize * DataType::BF16.size_in_bytes();
        let candidates = if topology.nodes().is_none() {
            (prefix + suffix) / self.config.compression_ratio
        } else {
            prefix / self.config.compression_ratio + suffix
        };

        if self.kernel.precision() == IndexerPrecision::Fp8E4M3 {
            let mut query_fp8 = if requires_block_ranking {
                Some(command_buffer.allocate_scratch(query_rows as usize * self.config.head_dim as usize)?)
            } else {
                None
            };
            self.kernel.prepare_fp8(
                projected.subrange(skipped_query_bytes..),
                query_fp8.as_mut(),
                &mut keys.block_codes,
                Some(rope.inverse_frequencies),
                self.query_norm_scales.as_ref().filter(|_| requires_block_ranking),
                self.key_norm_scales.as_ref(),
                (&query_blocks).subrange(block_ids_bytes..),
                &mut keys.unpooled_keys,
                self.norm_params,
                query_heads,
                rope_kind,
                Some(rope_dim),
                Some(rope.scale),
                Some(rope.position_offset),
                rope.grid,
                0,
                projected_row_stride,
                suffix,
                prefix,
                topology.nodes(),
                keys.unpooled_rope_coordinates.as_mut(),
                DataType::BF16,
                command_buffer,
            );
            if !requires_block_ranking {
                return Ok(None);
            }
            let query_fp8 = query_fp8.expect("block ranking requires query buffer");
            self.kernel.select_blocks_fp8(
                &query_fp8,
                &keys.block_codes,
                suffix,
                prefix,
                ATTENTION_SUFFIX_CAPACITY,
                candidates,
                KeyBlocks {
                    query_blocks: &mut query_blocks,
                    blocks_per_query: block_budget,
                },
                topology.nodes(),
                command_buffer,
            )?;
            return Ok(Some(KeyBlocks {
                query_blocks,
                blocks_per_query: block_budget,
            }));
        }

        let (mut query_codes, mut query_scales) = if requires_block_ranking {
            let codes = command_buffer.allocate_scratch(query_rows as usize * self.config.head_dim as usize)?;
            let scales = command_buffer.allocate_scratch(query_rows as usize * DataType::BF16.size_in_bytes())?;
            (Some(codes), Some(scales))
        } else {
            (None, None)
        };
        let block_scales = keys.block_scales.as_mut().expect("Int8 indexer cache requires block_scales");
        self.prepare.as_ref().expect("Int8 indexer requires AttentionPrepareKernel")
            [usize::from(requires_block_ranking)][usize::from(topology.nodes().is_some())]
        .encode(
            projected.subrange(skipped_query_bytes..),
            query_codes.as_mut(),
            query_scales.as_mut(),
            Some(&mut keys.block_codes),
            Some(block_scales),
            None::<&mut B::ScratchBuffer>,
            None::<&mut B::ScratchBuffer>,
            Some(rope.inverse_frequencies),
            self.query_norm_scales.as_ref().filter(|_| requires_block_ranking),
            self.key_norm_scales.as_ref(),
            None::<&B::GlobalGpuBuffer>,
            Some((&query_blocks).subrange(block_ids_bytes..)),
            Some(&mut keys.unpooled_keys),
            self.norm_params,
            query_heads,
            Some(rope.scale),
            Some(rope.position_offset),
            rope.grid,
            0,
            projected_row_stride,
            suffix,
            query_rows,
            Some(prefix),
            topology.nodes(),
            keys.unpooled_rope_coordinates.as_mut(),
            command_buffer,
        );
        if !requires_block_ranking {
            return Ok(None);
        }
        let (query_codes, query_scales) = query_codes.zip(query_scales).expect("block ranking requires query buffers");
        self.kernel.select_blocks(
            &query_codes,
            &query_scales,
            &keys.block_codes,
            keys.block_scales.as_ref().expect("Int8 indexer cache requires block_scales"),
            suffix,
            prefix,
            ATTENTION_SUFFIX_CAPACITY,
            candidates,
            KeyBlocks {
                query_blocks: &mut query_blocks,
                blocks_per_query: block_budget,
            },
            topology.nodes(),
            command_buffer,
        )?;
        Ok(Some(KeyBlocks {
            query_blocks,
            blocks_per_query: block_budget,
        }))
    }
}

enum IndexerCacheAccept<B: Backend> {
    Int8(<B::Kernels as Kernels>::IndexerCacheUpdateKernel),
    Fp8(<B::Kernels as Kernels>::IndexerKernel),
}

pub struct IndexerCache<B: Backend> {
    pub(crate) unpooled_keys: B::GlobalGpuBuffer,
    pub(crate) block_codes: B::GlobalGpuBuffer,
    pub(crate) block_scales: Option<B::GlobalGpuBuffer>,
    pub(crate) unpooled_rope_coordinates: Option<B::GlobalGpuBuffer>,
    accept: IndexerCacheAccept<B>,
    pub(crate) head_dim: u32,
    pub(crate) compression_ratio: u32,
}

impl<B: Backend> IndexerCache<B> {
    pub fn new(
        config: &SparseAttentionIndexerConfig,
        rope_kind: RoPEKind,
        max_elements: u32,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        let head_dim = config.head_dim as usize;
        let has_rope_coordinates = matches!(rope_kind, RoPEKind::ContiguousGrid | RoPEKind::InterleavedGrid);
        let unpooled_rows = (ATTENTION_SUFFIX_CAPACITY + config.compression_ratio - 1) as usize;
        let block_rows = (max_elements / config.compression_ratio + ATTENTION_SUFFIX_CAPACITY) as usize;
        let precision = <B::Kernels as Kernels>::IndexerKernel::default_precision(context, config.head_dim);
        let (block_scales, accept) = match precision {
            IndexerPrecision::Int8 => (
                Some(context.create_buffer_gpu(block_rows * DataType::BF16.size_in_bytes())?),
                IndexerCacheAccept::Int8(<B::Kernels as Kernels>::IndexerCacheUpdateKernel::new(
                    context,
                    config.head_dim,
                    config.compression_ratio,
                    has_rope_coordinates,
                )?),
            ),
            IndexerPrecision::Fp8E4M3 => (
                None,
                IndexerCacheAccept::Fp8(<B::Kernels as Kernels>::IndexerKernel::new_fp8_cache_updater(
                    context,
                    config.head_dim,
                    config.compression_ratio,
                    has_rope_coordinates,
                )?),
            ),
        };
        Ok(Self {
            unpooled_keys: context.create_buffer_gpu(unpooled_rows * head_dim * DataType::BF16.size_in_bytes())?,
            block_codes: context.create_buffer_gpu(block_rows * head_dim)?,
            block_scales,
            unpooled_rope_coordinates: has_rope_coordinates
                .then(|| context.create_buffer_gpu(unpooled_rows * 3 * size_of::<u32>()))
                .transpose()?,
            accept,
            head_dim: config.head_dim,
            compression_ratio: config.compression_ratio,
        })
    }

    /// Captures the unpooled tail rows `(prefix_len % compression_ratio)` on CPU.
    pub fn snapshot_cpu(
        &self,
        prefix_len: u32,
    ) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
        let unpooled_count = (prefix_len % self.compression_ratio) as usize;
        if unpooled_count == 0 {
            return (Some(Vec::new()), self.unpooled_rope_coordinates.as_ref().map(|_| Vec::new()));
        }
        let key_bytes = unpooled_count * self.head_dim as usize * DataType::BF16.size_in_bytes();
        // Private GPU buffers cannot be copied to CPU synchronously here. Return
        // no snapshot and let rewind snap to a complete compression boundary.
        let Some(key_bytes_host) = self.unpooled_keys.cpu_bytes() else {
            return (None, None);
        };
        if let Some(rope_buffer) = &self.unpooled_rope_coordinates
            && rope_buffer.cpu_bytes().is_none()
        {
            return (None, None);
        }
        let keys = key_bytes_host[..key_bytes].to_vec();
        let rope = self.unpooled_rope_coordinates.as_ref().and_then(|buf| {
            let rope_bytes = unpooled_count * 3 * size_of::<u32>();
            buf.cpu_bytes().map(|bytes| bytes[..rope_bytes].to_vec())
        });
        (Some(keys), rope)
    }

    /// Restores the unpooled tail rows captured by [`Self::snapshot_cpu`].
    pub fn restore_cpu(
        &mut self,
        keys: Option<&[u8]>,
        rope: Option<&[u8]>,
    ) {
        if let Some(keys) = keys
            && !keys.is_empty()
        {
            if let Some(dst) = self.unpooled_keys.cpu_bytes_mut() {
                dst[..keys.len()].copy_from_slice(keys);
            }
        }
        if let (Some(rope), Some(buf)) = (rope, self.unpooled_rope_coordinates.as_mut())
            && !rope.is_empty()
        {
            if let Some(dst) = buf.cpu_bytes_mut() {
                dst[..rope.len()].copy_from_slice(rope);
            }
        }
    }

    /// Snapshots full indexer cache state (`unpooled_keys`, `unpooled_rope`, `block_codes`, `block_scales`)
    /// up to `prefix_len` for persistent disk caching.
    pub fn snapshot_disk_bytes(
        &self,
        prefix_len: u32,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let unpooled_count = (prefix_len % self.compression_ratio) as usize;
        let block_count = (prefix_len / self.compression_ratio) as usize;
        let cached_block_row = ATTENTION_SUFFIX_CAPACITY as usize;
        let unpooled_key_bytes = unpooled_count * self.head_dim as usize * DataType::BF16.size_in_bytes();
        let unpooled_rope_bytes = unpooled_count * 3 * size_of::<u32>();
        let block_code_start = cached_block_row * self.head_dim as usize;
        let block_code_bytes = block_count * self.head_dim as usize;
        let block_scale_start = cached_block_row * DataType::BF16.size_in_bytes();
        let block_scale_bytes = block_count * DataType::BF16.size_in_bytes();

        let unpooled_keys = self
            .unpooled_keys
            .cpu_bytes()
            .map(|b| b[..unpooled_key_bytes.min(b.len())].to_vec())
            .unwrap_or_default();
        let unpooled_rope = self
            .unpooled_rope_coordinates
            .as_ref()
            .and_then(|buf| buf.cpu_bytes().map(|b| b[..unpooled_rope_bytes.min(b.len())].to_vec()))
            .unwrap_or_default();
        let block_codes = self
            .block_codes
            .cpu_bytes()
            .map(|b| {
                let start = block_code_start.min(b.len());
                let end = start.saturating_add(block_code_bytes).min(b.len());
                b[start..end].to_vec()
            })
            .unwrap_or_default();
        let block_scales = self
            .block_scales
            .as_ref()
            .and_then(|buf| {
                buf.cpu_bytes().map(|b| {
                    let start = block_scale_start.min(b.len());
                    let end = start.saturating_add(block_scale_bytes).min(b.len());
                    b[start..end].to_vec()
                })
            })
            .unwrap_or_default();
        (unpooled_keys, unpooled_rope, block_codes, block_scales)
    }

    /// Restores full indexer cache state from disk bytes.
    pub fn restore_disk_bytes(
        &mut self,
        unpooled_keys: &[u8],
        unpooled_rope: &[u8],
        block_codes: &[u8],
        block_scales: &[u8],
    ) {
        let cached_block_row = ATTENTION_SUFFIX_CAPACITY as usize;
        let block_code_start = cached_block_row * self.head_dim as usize;
        let block_scale_start = cached_block_row * DataType::BF16.size_in_bytes();
        if !unpooled_keys.is_empty()
            && let Some(dst) = self.unpooled_keys.cpu_bytes_mut()
        {
            dst[..unpooled_keys.len()].copy_from_slice(unpooled_keys);
        }
        if !unpooled_rope.is_empty()
            && let Some(buf) = &mut self.unpooled_rope_coordinates
            && let Some(dst) = buf.cpu_bytes_mut()
        {
            dst[..unpooled_rope.len()].copy_from_slice(unpooled_rope);
        }
        if !block_codes.is_empty()
            && let Some(dst) = self.block_codes.cpu_bytes_mut()
        {
            let end = block_code_start + block_codes.len();
            assert!(end <= dst.len(), "indexer block_codes restore out of bounds ({end} > {})", dst.len());
            dst[block_code_start..end].copy_from_slice(block_codes);
        }
        if !block_scales.is_empty()
            && let Some(buf) = &mut self.block_scales
            && let Some(dst) = buf.cpu_bytes_mut()
        {
            let end = block_scale_start + block_scales.len();
            assert!(end <= dst.len(), "indexer block_scales restore out of bounds ({end} > {})", dst.len());
            dst[block_scale_start..end].copy_from_slice(block_scales);
        }
    }

    /// Validates/adjusts indexer state when rewinding without a snapshot.
    pub fn rewind(
        &mut self,
        target_prefix_len: u32,
    ) -> u32 {
        // Without a CPU snapshot, a partial compressed block cannot be restored.
        // Rewind to the last complete compression boundary instead of asserting.
        rewind_suffix_to_boundary(target_prefix_len, self.compression_ratio)
    }

    pub fn encode_accept(
        &mut self,
        prefix: u32,
        accepted: &[u32],
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        if !accepted.is_empty() {
            match &self.accept {
                IndexerCacheAccept::Int8(accept) => accept.encode(
                    &mut self.block_codes,
                    self.block_scales.as_mut().expect("Int8 indexer cache requires block_scales"),
                    &mut self.unpooled_keys,
                    accepted,
                    accepted.len() as u32,
                    prefix,
                    ATTENTION_SUFFIX_CAPACITY,
                    self.unpooled_rope_coordinates.as_mut(),
                    command_buffer,
                ),
                IndexerCacheAccept::Fp8(accept) => accept.cache_update_fp8(
                    &mut self.block_codes,
                    &mut self.unpooled_keys,
                    accepted,
                    accepted.len() as u32,
                    prefix,
                    ATTENTION_SUFFIX_CAPACITY,
                    self.unpooled_rope_coordinates.as_mut(),
                    command_buffer,
                ),
            }
        }
    }
}

fn rewind_suffix_to_boundary(
    target_prefix_len: u32,
    compression_ratio: u32,
) -> u32 {
    let snapped_target = target_prefix_len / compression_ratio * compression_ratio;
    target_prefix_len - snapped_target
}

#[cfg(test)]
mod rewind_tests {
    use super::rewind_suffix_to_boundary;
    use uzu_engine_macros::uzu_test;

    #[uzu_test]
    fn rewind_across_compression_boundary_snaps_down_without_panicking() {
        assert_eq!(rewind_suffix_to_boundary(11, 4), 3);
        assert_eq!(rewind_suffix_to_boundary(12, 4), 0);
    }
}
