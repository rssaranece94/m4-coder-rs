pub mod batched;
pub mod paged;
mod policy;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig,
                kv_layout::KVLayout,
                kv_page_layout::{KVQuantFormat, PageBlockedHeadMajorLayout, PagedAttentionConfig},
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::{attention::AttnParams, kv_layout},
            kernel::{AttentionMatrixCombineMetalKernel, AttentionMatrixMetalKernel, AttentionVectorMetalKernel},
        },
    },
    data_type::DataType,
    encodable_block::mixer::attention::ATTENTION_SUFFIX_CAPACITY,
};

pub struct AttentionMetalKernel {
    config: AttentionKernelConfig,
    paged: Option<(PageBlockedHeadMajorLayout, paged::PagedAttentionMetal)>,
    use_mxu: bool,
    tiles: Vec<KernelTile>,
    vector: Vec<[AttentionVectorMetalKernel; 2]>,
    combine: AttentionMatrixCombineMetalKernel,
    sparse: Option<SparseKernels>,
}

struct MaskKernels {
    split: AttentionMatrixMetalKernel,
    output: Option<AttentionMatrixMetalKernel>,
}

struct KernelTile {
    rows: u32,
    simdgroups: u32,
    mask_free_split: Option<AttentionMatrixMetalKernel>,
    masked: MaskKernels,
    trie: MaskKernels,
}

impl KernelTile {
    fn kernels(
        &self,
        is_trie: bool,
    ) -> &MaskKernels {
        if is_trie {
            &self.trie
        } else {
            &self.masked
        }
    }
}

struct SparseKernels {
    rows: u32,
    compression_ratio: u32,
    cores: [AttentionMatrixMetalKernel; 2],
}

impl AttentionMetalKernel {
    fn select_paged_format_for(
        config: &AttentionKernelConfig,
        selection: &str,
    ) -> Result<Option<KVQuantFormat>, MetalError> {
        if config.is_kv_cache_ring || config.sliding_window_size.is_some() {
            return Ok(None);
        }
        match selection {
            "auto" => Ok(match config.head_dim {
                256 => Some(KVQuantFormat::AsymmetricWht {
                    k_bits: 8,
                    v_bits: 4,
                }),
                _ => None,
            }),
            "paged" => match config.head_dim {
                128 | 256 => Ok(Some(KVQuantFormat::AsymmetricWht {
                    k_bits: 8,
                    v_bits: 4,
                })),
                dim => Err(MetalError::CannotCreateFunction(format!(
                    "paged KV is supported for head dimensions 128 and 256, got {dim}"
                ))),
            },
            "paged_nvfp4" => match config.head_dim {
                256 => Ok(Some(KVQuantFormat::Nvfp4Wht)),
                128 => Ok(None),
                dim => Err(MetalError::CannotCreateFunction(format!(
                    "paged KV is supported for head dimensions 128 and 256, got {dim}"
                ))),
            },
            "paged_nvfp4_all" => match config.head_dim {
                128 | 256 => Ok(Some(KVQuantFormat::Nvfp4Wht)),
                dim => Err(MetalError::CannotCreateFunction(format!(
                    "paged KV is supported for head dimensions 128 and 256, got {dim}"
                ))),
            },
            "paged_bf16" => match config.head_dim {
                128 | 256 => Ok(Some(KVQuantFormat::Bf16)),
                dim => Err(MetalError::CannotCreateFunction(format!(
                    "paged KV is supported for head dimensions 128 and 256, got {dim}"
                ))),
            },
            "int8_wht" => Ok(None),
            value => Err(MetalError::CannotCreateFunction(format!(
                "UZU_KV_LAYOUT must be auto, paged, paged_nvfp4, paged_nvfp4_all, paged_bf16, or int8_wht, got {value:?}"
            ))),
        }
    }

    fn new_with_mxu(
        context: &MetalContext,
        config: &AttentionKernelConfig,
        use_mxu: bool,
    ) -> Result<Self, MetalError> {
        let selection = std::env::var("UZU_KV_LAYOUT").unwrap_or_else(|_| "int8_wht".into());
        Self::new_with_kv_layout_selection(context, config, use_mxu, &selection)
    }

    pub fn new_with_kv_layout_selection(
        context: &MetalContext,
        config: &AttentionKernelConfig,
        use_mxu: bool,
        selection: &str,
    ) -> Result<Self, MetalError> {
        let slices = (config.head_dim
            / if use_mxu {
                kv_layout::SLICE_DIMS
            } else {
                128
            })
        .max(1);
        let tile_rows = |simdgroups| {
            simdgroups
                * if use_mxu {
                    kv_layout::TILE_QUERIES
                } else {
                    8
                }
                / slices
        };
        let mut tiles = Vec::new();
        for simdgroups in [1, 2, 4, 6, 8] {
            // Non-MXU: the one-simdgroup tile spills; two simdgroups cover its rows.
            if simdgroups % slices != 0 || (!use_mxu && simdgroups == 1) {
                continue;
            }
            let kernel = |mask_free, is_trie, is_split: bool| {
                AttentionMatrixMetalKernel::new(
                    context,
                    DataType::BF16,
                    config.head_dim,
                    use_mxu,
                    simdgroups,
                    false,
                    config.is_causal,
                    config.is_kv_cache_ring,
                    config.sliding_window_size.is_some(),
                    mask_free,
                    is_trie,
                    is_split,
                    !is_split && config.gate_row_stride.is_some(),
                    (!is_split && config.gate_row_stride.is_some()).then_some(config.per_head_gate),
                    !is_split && config.has_sinks,
                    config.num_groups,
                    None,
                    None,
                )
            };
            // Simd output: bf16 only, no head slicing (costs M2 occupancy).
            let writes_output = use_mxu || (slices == 1 && config.data_type == DataType::BF16);
            let kernels = |is_trie| -> Result<MaskKernels, MetalError> {
                Ok(MaskKernels {
                    split: kernel(false, is_trie, true)?,
                    output: writes_output.then(|| kernel(false, is_trie, false)).transpose()?,
                })
            };
            let plain_causal = use_mxu && !config.is_kv_cache_ring && config.sliding_window_size.is_none();
            tiles.push(KernelTile {
                simdgroups,
                rows: tile_rows(simdgroups),
                masked: kernels(false)?,
                trie: kernels(true)?,
                mask_free_split: plain_causal.then(|| kernel(true, false, true)).transpose()?,
            });
        }
        let mut vector = Vec::new();
        if !use_mxu {
            for (queries, split_kv) in [(1, false), (1, true), (2, true)] {
                let kernel = |is_trie| {
                    AttentionVectorMetalKernel::new(
                        context,
                        if split_kv {
                            DataType::BF16
                        } else {
                            config.data_type
                        },
                        config.head_dim,
                        queries,
                        split_kv,
                        config.is_causal,
                        config.is_kv_cache_ring,
                        config.sliding_window_size.is_some(),
                        is_trie,
                        !split_kv && config.gate_row_stride.is_some(),
                        (!split_kv && config.gate_row_stride.is_some()).then_some(config.per_head_gate),
                        !split_kv && config.has_sinks,
                        config.num_groups,
                    )
                };
                vector.push([kernel(false)?, kernel(true)?]);
            }
        }
        let paged = Self::select_paged_format_for(config, selection)?
            .filter(|_| config.max_context_length.is_some())
            .map(|format| {
                let max_context = config.max_context_length.or(config.sliding_window_size).unwrap_or(4096);
                let provisional =
                    PageBlockedHeadMajorLayout::new(config.head_dim, config.num_kv_heads, 1, format, None);
                let max_pages = max_context
                    .saturating_add(ATTENTION_SUFFIX_CAPACITY)
                    .div_ceil(provisional.unified_page_offsets().tokens_per_page)
                    .max(1);
                let layout =
                    PageBlockedHeadMajorLayout::new(config.head_dim, config.num_kv_heads, max_pages, format, None);
                let paged_config = PagedAttentionConfig {
                    layout,
                    num_q_heads: config.num_q_heads,
                    data_type: config.data_type,
                    is_causal: config.is_causal,
                    sliding_window_size: config.sliding_window_size,
                    scale: config.scale,
                    has_sinks: config.has_sinks,
                };
                let spec = paged::PagedPrepareSpec {
                    has_bf16_sinks: format.uses_bf16_sinks(),
                    has_k_mean: format.uses_k_mean(),
                    has_gate: config.gate_row_stride.is_some(),
                    per_head_gate: config.per_head_gate,
                    ..Default::default()
                };
                paged::PagedAttentionMetal::new_with_prepare_spec(context, paged_config, spec)
                    .map(|kernel| (layout, kernel))
            })
            .transpose()?;

        Ok(Self {
            config: *config,
            paged,
            use_mxu,
            tiles,
            vector,
            combine: AttentionMatrixCombineMetalKernel::new(
                context,
                config.data_type,
                config.head_dim,
                config.gate_row_stride.is_some(),
                config.gate_row_stride.is_some().then_some(config.per_head_gate),
                config.has_sinks,
            )?,
            sparse: config
                .sparse_compression_ratio
                .map(|compression_ratio| {
                    if config.is_kv_cache_ring || config.sliding_window_size.is_some() || !config.is_causal {
                        return Err(MetalError::CannotCreateFunction(
                            "sparse attention is causal without window or ring".to_string(),
                        ));
                    }
                    if compression_ratio == 0 || !compression_ratio.is_multiple_of(kv_layout::LANE_KEYS) {
                        return Err(MetalError::CannotCreateFunction(format!(
                            "sparse blocks of {compression_ratio} keys must fill whole lane groups of {} keys",
                            kv_layout::LANE_KEYS
                        )));
                    }
                    let simdgroups = config.head_dim / kv_layout::SLICE_DIMS;
                    let rows = tile_rows(simdgroups);
                    if config.num_q_heads / config.num_groups > rows {
                        return Err(MetalError::CannotCreateFunction(format!(
                            "sparse attention covers at most {rows} GQA rows"
                        )));
                    }
                    // Non-MXU: a band of 8 rows per 8 GQA rows, a 64-channel head slice per simdgroup.
                    let (simdgroups, rows) = if use_mxu {
                        (simdgroups, rows)
                    } else {
                        let bands = (config.num_q_heads / config.num_groups).div_ceil(8);
                        (simdgroups * bands, 8 * bands)
                    };
                    let kernel = |is_trie| {
                        AttentionMatrixMetalKernel::new(
                            context,
                            DataType::BF16,
                            config.head_dim,
                            use_mxu,
                            simdgroups,
                            true,
                            false,
                            false,
                            false,
                            false,
                            is_trie,
                            true,
                            false,
                            None,
                            false,
                            config.num_groups,
                            Some(compression_ratio),
                            // GQA rows fit in half the tile.
                            Some(use_mxu && config.num_q_heads / config.num_groups <= rows / 2),
                        )
                    };
                    Ok(SparseKernels {
                        rows,
                        compression_ratio,
                        cores: [kernel(false)?, kernel(true)?],
                    })
                })
                .transpose()?,
        })
    }
}

impl AttentionKernel for AttentionMetalKernel {
    type Backend = Metal;
    type Error = MetalError;
    type PagedKVCacheUpdate = paged::PagedKVCacheUpdateV2Metal;

    fn kv_layout(&self) -> KVLayout {
        let layout = if self.use_mxu {
            kv_layout::KVLayout::MxuTiled
        } else {
            kv_layout::KVLayout::RowMajor
        };
        KVLayout::new(self.config.head_dim, self.config.num_groups, kv_layout::TILE_KEYS, layout as u32)
    }

    fn paged_kv_layout(&self) -> Option<PageBlockedHeadMajorLayout> {
        self.paged.as_ref().map(|(layout, _)| *layout)
    }

    fn create_paged_kv_update(
        context: &MetalContext,
        layout: PageBlockedHeadMajorLayout,
    ) -> Result<Option<Self::PagedKVCacheUpdate>, MetalError> {
        paged::PagedKVCacheUpdateV2Metal::new(context, layout).map(Some)
    }

    fn encode_paged_kv_update(
        updater: &Self::PagedKVCacheUpdate,
        kv_pages: impl BufferMut<Backend = Metal>,
        bf16_sinks: Option<impl BufferMut<Backend = Metal>>,
        copies: &[crate::backends::common::gpu_types::kv_cache_update::Copy],
        _layout: PageBlockedHeadMajorLayout,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        updater.encode(kv_pages, bf16_sinks, copies, command_buffer);
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_paged_v2(
        &self,
        qkvg: impl BufferRef<Backend = Metal>,
        q_out: Option<impl BufferMut<Backend = Metal>>,
        kv_pages: Option<impl BufferMut<Backend = Metal>>,
        bf16_sinks: Option<impl BufferMut<Backend = Metal>>,
        k_mean: Option<impl BufferRef<Backend = Metal>>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        rope_grid: Option<crate::backends::common::gpu_types::rope::RoPEGridParams>,
        trie: Option<impl BufferRef<Backend = Metal>>,
        query_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        key_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        value_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        norm_params: crate::backends::common::gpu_types::qkv_norm::QKVNormParams,
        rope_dim: Option<u32>,
        rope_scale: Option<f32>,
        rope_position_offset: Option<u32>,
        kv_token_offset: u32,
        input_row_stride: u32,
        suffix_length: u32,
        append_kv: bool,
        has_queries: bool,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let (_, paged) = self
            .paged
            .as_ref()
            .ok_or_else(|| MetalError::InvalidArgument("prepare_paged_v2 called without paged layout".into()))?;
        paged.encode_prepare_v2(
            qkvg,
            q_out,
            kv_pages,
            bf16_sinks,
            k_mean,
            rope_inverse_frequencies,
            rope_grid,
            trie,
            query_norm_scales,
            key_norm_scales,
            value_norm_scales,
            norm_params,
            rope_dim,
            rope_scale,
            rope_position_offset,
            kv_token_offset,
            input_row_stride,
            suffix_length,
            append_kv,
            has_queries,
            command_buffer,
        );
        Ok(())
    }

    fn configure_paged_prepare(
        &mut self,
        context: &MetalContext,
        rope_kind: crate::backends::common::gpu_types::rope::RoPEKind,
        has_query_norm_scales: bool,
        has_key_norm_scales: bool,
        has_value_norm_scales: bool,
    ) -> Result<(), MetalError> {
        if let Some((_, paged)) = &mut self.paged {
            paged.configure_prepare(context, rope_kind, has_query_norm_scales, has_key_norm_scales, has_value_norm_scales)?;
        }
        Ok(())
    }

    fn protect_paged_boundary_k8v4(
        &mut self,
        context: &MetalContext,
    ) -> Result<(), MetalError> {
        let Some((layout, paged)) = &self.paged else {
            return Ok(());
        };
        if layout.format != KVQuantFormat::Nvfp4Wht {
            return Ok(());
        }
        if std::env::var("UZU_KV_LAYOUT").as_deref() != Ok("paged_nvfp4") {
            return Ok(());
        }
        if std::env::var("UZU_PAGED_NVFP4_BOUNDARY_K8V4").as_deref() == Ok("0") {
            return Ok(());
        }
        let k8v4 = KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 4,
        };
        let max_context = self.config.max_context_length.or(self.config.sliding_window_size).unwrap_or(4096);
        let provisional = PageBlockedHeadMajorLayout::new(self.config.head_dim, self.config.num_kv_heads, 1, k8v4, None);
        let max_pages = max_context
            .saturating_add(ATTENTION_SUFFIX_CAPACITY)
            .div_ceil(provisional.unified_page_offsets().tokens_per_page)
            .max(1);
        let new_layout =
            PageBlockedHeadMajorLayout::new(self.config.head_dim, self.config.num_kv_heads, max_pages, k8v4, None);
        let new_config = PagedAttentionConfig {
            layout: new_layout,
            num_q_heads: self.config.num_q_heads,
            data_type: self.config.data_type,
            is_causal: self.config.is_causal,
            sliding_window_size: self.config.sliding_window_size,
            scale: self.config.scale,
            has_sinks: self.config.has_sinks,
        };
        let mut new_spec = paged.spec();
        new_spec.has_bf16_sinks = false;
        new_spec.has_k_mean = false;
        let new_paged = paged::PagedAttentionMetal::new_with_prepare_spec(context, new_config, new_spec)?;
        self.paged = Some((new_layout, new_paged));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_paged_k_mean_compute(
        &self,
        qkvg: impl BufferRef<Backend = Metal>,
        k_mean: impl BufferMut<Backend = Metal>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        rope_grid: Option<crate::backends::common::gpu_types::rope::RoPEGridParams>,
        key_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        norm_params: crate::backends::common::gpu_types::qkv_norm::QKVNormParams,
        rope_dim: Option<u32>,
        rope_scale: Option<f32>,
        rope_position_offset: Option<u32>,
        input_row_stride: u32,
        suffix_length: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        if let Some((_, paged)) = &self.paged {
            paged.encode_k_mean_compute(
                qkvg,
                k_mean,
                rope_inverse_frequencies,
                rope_grid,
                key_norm_scales,
                norm_params,
                rope_dim,
                rope_scale,
                rope_position_offset,
                input_row_stride,
                suffix_length,
                command_buffer,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_paged(
        &self,
        _config: PagedAttentionConfig,
        _rope_kind: crate::backends::common::gpu_types::rope::RoPEKind,
        append_kv: bool,
        has_queries: bool,
        _has_query_norm_scales: bool,
        _has_key_norm_scales: bool,
        _has_value_norm_scales: bool,
        qkvg: impl BufferRef<Backend = Metal>,
        q_out: Option<impl BufferMut<Backend = Metal>>,
        k_pages: Option<impl BufferMut<Backend = Metal>>,
        _v_pages: Option<impl BufferMut<Backend = Metal>>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        query_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        key_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        value_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        norm_params: crate::backends::common::gpu_types::qkv_norm::QKVNormParams,
        rope_dim: Option<u32>,
        rope_scale: Option<f32>,
        rope_position_offset: Option<u32>,
        kv_token_offset: u32,
        input_row_stride: u32,
        suffix_length: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let (_, paged) = self
            .paged
            .as_ref()
            .ok_or_else(|| MetalError::InvalidArgument("prepare_paged called without paged layout".into()))?;
        paged.encode_prepare_v2(
            qkvg,
            q_out,
            k_pages,
            None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            rope_inverse_frequencies,
            None,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            query_norm_scales,
            key_norm_scales,
            value_norm_scales,
            norm_params,
            rope_dim,
            rope_scale,
            rope_position_offset,
            kv_token_offset,
            input_row_stride,
            suffix_length,
            append_kv,
            has_queries,
            command_buffer,
        );
        Ok(())
    }

    fn new(
        context: &MetalContext,
        config: AttentionKernelConfig,
    ) -> Result<Self, MetalError> {
        Self::new_with_mxu(context, &config, context.supports_mxu && config.data_type == DataType::BF16)
    }

    fn encode(
        &self,
        input: AttentionInput<
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
        >,
        arguments: AttentionArguments<
            '_,
            Metal,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
        >,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<<Metal as Backend>::ScratchBuffer, MetalError> {
        let command_buffer = &mut *command_buffer.debug_group("attention core");
        let AttentionArguments {
            suffix_length,
            trie,
            key_blocks,
            cache,
            gate,
            sinks,
        } = arguments;
        let config = &self.config;
        let (head_dim, num_q_heads, num_groups) = (config.head_dim, config.num_q_heads, config.num_groups);
        let prefix_len = cache.prefix_len();
        let kv_length = prefix_len + suffix_length;

        if let Some((_, paged)) = &self.paged {
            let selected_blocks = key_blocks.map(|blocks| (blocks.query_blocks, blocks.blocks_per_query));
            // For paged v2, `v_codes` carries optional `bf16_sinks` when `format.uses_bf16_sinks()`.
            let bf16_sinks = paged
                .config_uses_bf16_sinks()
                .then_some(input.v_codes);
            return paged.encode(
                input.query_codes,
                input.k_codes,
                bf16_sinks,
                selected_blocks,
                trie,
                sinks,
                gate,
                self.config.gate_row_stride,
                prefix_len,
                suffix_length,
                None,
                command_buffer,
            );
        }

        assert!(
            cache
                .ring_params()
                .is_none_or(|ring| ring.ring_length == prefix_len && ring.ring_offset < prefix_len.max(1)),
            "attention assumes a full ring"
        );
        let gqa_factor = num_q_heads / num_groups;
        assert!(
            !self.use_mxu || input.k_codes.size().max(input.v_codes.size()) as u64 <= u64::from(u32::MAX),
            "the MXU core addresses its K and V cache with 32-bit byte offsets"
        );
        let grouped_rows = gqa_factor * suffix_length;
        let params = AttnParams {
            q_strides: [0, grouped_rows * head_dim, head_dim],
            k_strides: [0, head_dim, num_groups * head_dim],
            v_strides: [0, head_dim, num_groups * head_dim],
            o_strides: [0, head_dim, num_q_heads * head_dim],
            gqa_factor,
            scale: config.scale.unwrap_or(1.0 / (head_dim as f32).sqrt()),
            q_len: suffix_length,
            k_len: kv_length,
            q_off: prefix_len,
            nk: kv_length.div_ceil(kv_layout::TILE_KEYS),
        };
        let sparse = match (key_blocks, &self.sparse) {
            (None, _) => None,
            (Some(key_blocks), Some(sparse)) => {
                Some((key_blocks, &sparse.cores[usize::from(trie.is_some())], sparse.rows, sparse.compression_ratio))
            },
            _ => panic!("key_blocks must match AttentionKernelConfig::sparse_compression_ratio"),
        };
        let direct = sparse.is_none() && !self.use_mxu && kv_length <= kv_layout::TILE_KEYS;
        let vector_queries = if grouped_rows.is_multiple_of(2) {
            2
        } else {
            1
        };
        let tile = (self.use_mxu || (!direct && grouped_rows > 4)).then(|| {
            self.tiles
                .iter()
                .min_by_key(|tile| policy::tile_order(tile.rows, grouped_rows, suffix_length, self.use_mxu))
                .unwrap()
        });
        // Sparse: every query is padded to one tile of rows.
        let padded_rows = if let Some((.., rows, _)) = &sparse {
            rows * suffix_length
        } else {
            tile.map_or(grouped_rows, |tile| grouped_rows.next_multiple_of(tile.rows))
        };
        let split_rows = num_groups * padded_rows;
        let num_splits = if direct {
            1
        } else if let Some((key_blocks, .., compression_ratio)) = &sparse {
            policy::sparse_splits(
                command_buffer.context().gpu_core_count.max(1),
                suffix_length * num_groups,
                key_blocks.blocks_per_query,
                *compression_ratio,
            )
        } else {
            // Exact Metal dispatch grid for `split_count == 1` (`matrix.metal`: `query_tiles * num_kv_heads`).
            let threadgroups =
                tile.map_or(split_rows.div_ceil(4 * vector_queries), |tile| num_groups * (padded_rows / tile.rows));
            let useful_simdgroups =
                tile.map(|tile| (tile.simdgroups * grouped_rows.min(tile.rows)).div_ceil(tile.rows));
            policy::splits(
                &params,
                head_dim,
                split_rows,
                command_buffer.context().gpu_core_count.max(1),
                threadgroups,
                useful_simdgroups,
                self.use_mxu,
                config.sliding_window_size,
            )
        };

        let output_kernel = tile.and_then(|tile| tile.kernels(trie.is_some()).output.as_ref());
        let is_split = !direct && (sparse.is_some() || num_splits > 1 || output_kernel.is_none());
        let rows = split_rows * num_splits;
        let data_type = if direct {
            config.data_type
        } else {
            DataType::BF16
        };
        let mut values = command_buffer.allocate_scratch_for_shape(&[rows, head_dim], data_type)?;
        let mut statistics = if direct {
            None
        } else {
            Some((
                command_buffer.allocate_scratch_for_shape(&[rows], DataType::F32)?,
                command_buffer.allocate_scratch_for_shape(&[rows], DataType::F32)?,
            ))
        };
        let mut output = (!direct)
            .then(|| {
                command_buffer.allocate_scratch_for_shape(&[suffix_length, num_q_heads, head_dim], config.data_type)
            })
            .transpose()?;
        if let Some((key_blocks, core, ..)) = sparse {
            let (maxima, sums) = statistics.as_mut().unwrap();
            core.encode(
                input.query_codes,
                input.query_scales,
                input.k_codes,
                input.k_scales,
                input.v_codes,
                input.v_scales,
                trie,
                cache.ring_params(),
                config.sliding_window_size,
                Some(&mut values),
                Some(maxima),
                Some(sums),
                None::<&mut <Metal as Backend>::ScratchBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                params,
                suffix_length,
                num_splits,
                0,
                num_splits,
                suffix_length,
                Some(key_blocks.query_blocks),
                Some(key_blocks.blocks_per_query),
                command_buffer,
            );
        } else if let Some(tile) = tile {
            let query_tiles = padded_rows / tile.rows;
            let prefix = tile.mask_free_split.as_ref().filter(|_| is_split);
            let prefix_splits = prefix.map_or(0, |_| {
                (0..num_splits)
                    .take_while(|split| ((split + 1) * params.nk / num_splits) * kv_layout::TILE_KEYS <= params.q_off)
                    .count() as u32
            });
            // Start the small masked tail first so it doesn't finish last.
            for (kernel, trie, split_base, split_count) in [
                (
                    output_kernel.filter(|_| !is_split).unwrap_or(&tile.kernels(trie.is_some()).split),
                    trie,
                    prefix_splits,
                    num_splits - prefix_splits,
                ),
                (prefix.unwrap_or(&tile.masked.split), None, 0, prefix_splits),
            ] {
                if split_count == 0 {
                    continue;
                }
                let range = |row_bytes: usize| {
                    let bytes = split_rows as usize * row_bytes;
                    split_base as usize * bytes..(split_base + split_count) as usize * bytes
                };
                let (maxima, sums) = statistics.as_mut().unwrap();
                kernel.encode(
                    input.query_codes,
                    input.query_scales,
                    input.k_codes,
                    input.k_scales,
                    input.v_codes,
                    input.v_scales,
                    trie,
                    cache.ring_params(),
                    config.sliding_window_size,
                    is_split.then_some(
                        (&mut values).subrange_mut(range(head_dim as usize * DataType::BF16.size_in_bytes())),
                    ),
                    is_split.then_some(maxima.subrange_mut(range(DataType::F32.size_in_bytes()))),
                    is_split.then_some(sums.subrange_mut(range(DataType::F32.size_in_bytes()))),
                    output.as_mut().filter(|_| !is_split),
                    gate.filter(|_| !is_split),
                    config.gate_row_stride.filter(|_| !is_split),
                    sinks.filter(|_| !is_split),
                    params,
                    query_tiles,
                    num_splits,
                    split_base,
                    split_count,
                    suffix_length,
                    None::<&<Metal as Backend>::ConstantBuffer>,
                    None,
                    command_buffer,
                );
            }
        } else {
            let variant = if direct {
                0
            } else {
                vector_queries as usize
            };
            let (maxima, sums) = statistics.as_mut().map_or((None, None), |(maxima, sums)| (Some(maxima), Some(sums)));
            self.vector[variant][usize::from(trie.is_some())].encode(
                input.query_codes,
                input.query_scales,
                input.k_codes,
                input.k_scales,
                input.v_codes,
                input.v_scales,
                &mut values,
                maxima,
                sums,
                trie,
                cache.ring_params(),
                config.sliding_window_size,
                gate.filter(|_| direct),
                sinks.filter(|_| direct),
                config.gate_row_stride.filter(|_| direct),
                params,
                split_rows,
                num_splits,
                command_buffer,
            );
        }

        let Some((maxima, sums)) = statistics.filter(|_| is_split) else {
            return Ok(output.unwrap_or(values));
        };
        let mut output = output.unwrap();
        self.combine.encode(
            &values,
            &maxima,
            &sums,
            &mut output,
            gate,
            sinks,
            params,
            grouped_rows,
            padded_rows,
            num_groups,
            num_splits,
            config.gate_row_stride,
            command_buffer,
        );
        Ok(output)
    }
}

#[cfg(test)]
#[path = "../../../../../unit/backends/metal/kernel/attention/mod.rs"]
mod tests;
