#![allow(dead_code)]

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            gpu_types::{qkv_norm::QKVNormParams, rope::RoPEKind},
            kernel::kv_page_layout::{KVQuantFormat, PagedAttentionConfig, QSA_BLOCK_TOKENS},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::{
                PagedApplyGateMetalKernel, PagedKVPrepareMetalKernel, PagedSplitKAttentionMetalKernel,
                PagedSplitKCombineMetalKernel,
            },
        },
    },
    data_type::DataType,
};

fn metal_kv_mode(format: KVQuantFormat) -> Result<u32, MetalError> {
    format.metal_kv_mode().ok_or_else(|| {
        MetalError::CannotCreateFunction(format!("KV format {format:?} is not supported by paged_kv.metal"))
    })
}

/// Metal 4 wrapper for `PagedKVPrepare`, normalizing/RoPEing Q/K/V and packing K/V into 256 KiB head-major pages.
pub struct PagedKVPrepareMetal {
    config: PagedAttentionConfig,
    num_q_heads: u32,
    kernel: PagedKVPrepareMetalKernel,
}

impl PagedKVPrepareMetal {
    pub fn new(
        context: &MetalContext,
        config: PagedAttentionConfig,
        rope_kind: RoPEKind,
        append_kv: bool,
        has_queries: bool,
        has_query_norm_scales: bool,
        has_key_norm_scales: bool,
        has_value_norm_scales: bool,
    ) -> Result<Self, MetalError> {
        Self::new_with_kv_only_input(
            context,
            config,
            rope_kind,
            append_kv,
            has_queries,
            false,
            has_query_norm_scales,
            has_key_norm_scales,
            has_value_norm_scales,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_kv_only_input(
        context: &MetalContext,
        config: PagedAttentionConfig,
        rope_kind: RoPEKind,
        append_kv: bool,
        has_queries: bool,
        kv_only_input: bool,
        has_query_norm_scales: bool,
        has_key_norm_scales: bool,
        has_value_norm_scales: bool,
    ) -> Result<Self, MetalError> {
        let kv_mode = metal_kv_mode(config.layout.format)?;
        let kernel = PagedKVPrepareMetalKernel::new(
            context,
            config.data_type,
            config.layout.head_dim,
            kv_mode,
            rope_kind,
            config.layout.num_kv_heads,
            append_kv,
            has_queries,
            has_query_norm_scales,
            has_key_norm_scales,
            has_value_norm_scales,
        )?;
        Ok(Self {
            config,
            num_q_heads: if kv_only_input {
                0
            } else {
                config.num_q_heads
            },
            kernel,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        qkvg: impl BufferRef<Backend = Metal>,
        q_out: Option<impl BufferMut<Backend = Metal>>,
        k_pages: Option<impl BufferMut<Backend = Metal>>,
        v_pages: Option<impl BufferMut<Backend = Metal>>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        query_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        key_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        value_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        norm_params: QKVNormParams,
        rope_dim: Option<u32>,
        rope_scale: Option<f32>,
        rope_position_offset: Option<u32>,
        kv_token_offset: u32,
        input_row_stride: u32,
        suffix_length: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        let layout = self.config.layout;
        self.kernel.encode(
            qkvg,
            q_out,
            k_pages,
            v_pages,
            rope_inverse_frequencies,
            query_norm_scales,
            key_norm_scales,
            value_norm_scales,
            norm_params,
            self.num_q_heads,
            rope_dim,
            rope_scale,
            rope_position_offset,
            kv_token_offset,
            input_row_stride,
            suffix_length,
            layout.tokens_per_page(),
            layout.max_pages_per_head,
            command_buffer,
        );
    }
}

/// Metal 4 Split-K FlashDecoding wrapper for 256 KiB page-blocked KV caches (`PagedSplitKAttention` + `PagedSplitKCombine`).
pub struct PagedAttentionMetal {
    config: PagedAttentionConfig,
    dense: PagedSplitKAttentionMetalKernel,
    sparse: PagedSplitKAttentionMetalKernel,
    combine: PagedSplitKCombineMetalKernel,
    apply_gate: PagedApplyGateMetalKernel,
}

impl PagedAttentionMetal {
    pub fn new(
        context: &MetalContext,
        config: PagedAttentionConfig,
    ) -> Result<Self, MetalError> {
        let kv_mode = metal_kv_mode(config.layout.format)?;
        let head_dim = config.layout.head_dim;
        let is_sliding_window = config.sliding_window_size.is_some();
        let dense = PagedSplitKAttentionMetalKernel::new(
            context,
            head_dim,
            kv_mode,
            config.is_causal,
            is_sliding_window,
            false,
        )?;
        let sparse = PagedSplitKAttentionMetalKernel::new(context, head_dim, kv_mode, config.is_causal, false, true)?;
        let combine =
            PagedSplitKCombineMetalKernel::new(context, config.data_type, head_dim, kv_mode, config.has_sinks)?;
        let apply_gate = PagedApplyGateMetalKernel::new(context, config.data_type)?;
        Ok(Self {
            config,
            dense,
            sparse,
            combine,
            apply_gate,
        })
    }

    /// Selects a Split-K partition count in `[1, 32]` scaled to both active rows and KV length.
    ///
    /// Short contexts and prefills whose query rows already saturate GPU cores stay in `1..=4`,
    /// avoiding unnecessary FP32 partial scratch. Small decode batches scale up toward `32` as
    /// `kv_len` grows enough to keep at least 128 keys per split.
    pub fn recommended_splits(
        gpu_core_count: u32,
        num_q_heads: u32,
        suffix_length: u32,
        kv_len: u32,
    ) -> u32 {
        const MIN_KEYS_PER_SPLIT: u32 = 128;
        const MAX_SPLITS: u32 = 32;
        const TARGET_TG_PER_CORE: u32 = 4;
        const LONG_KV_FILL_MULTIPLIER: u32 = 8;

        let cores = gpu_core_count.max(1);
        let rows = num_q_heads.saturating_mul(suffix_length).max(1);
        let key_cap = kv_len.max(1).div_ceil(MIN_KEYS_PER_SPLIT).clamp(1, MAX_SPLITS);
        let base_fill = cores.saturating_mul(TARGET_TG_PER_CORE).div_ceil(rows).clamp(1, MAX_SPLITS);

        let desired = if suffix_length > 1 && rows >= cores {
            base_fill.min(key_cap).min(4)
        } else if rows < cores.saturating_mul(TARGET_TG_PER_CORE) {
            let max_fill = cores
                .saturating_mul(TARGET_TG_PER_CORE)
                .saturating_mul(LONG_KV_FILL_MULTIPLIER)
                .div_ceil(rows)
                .clamp(1, MAX_SPLITS);
            key_cap.min(max_fill)
        } else {
            base_fill.min(key_cap)
        };
        desired.clamp(1, MAX_SPLITS)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        q_prepared: impl BufferRef<Backend = Metal>,
        k_pages: impl BufferRef<Backend = Metal>,
        v_pages: impl BufferRef<Backend = Metal>,
        selected_blocks: Option<(impl BufferRef<Backend = Metal>, u32)>,
        sinks: Option<impl BufferRef<Backend = Metal>>,
        prefix_length: u32,
        suffix_length: u32,
        num_splits: Option<u32>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<<Metal as Backend>::ScratchBuffer, MetalError> {
        self.encode_inner(
            q_prepared,
            k_pages,
            v_pages,
            selected_blocks,
            sinks,
            prefix_length,
            suffix_length,
            num_splits,
            command_buffer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gated(
        &self,
        q_prepared: impl BufferRef<Backend = Metal>,
        k_pages: impl BufferRef<Backend = Metal>,
        v_pages: impl BufferRef<Backend = Metal>,
        selected_blocks: Option<(impl BufferRef<Backend = Metal>, u32)>,
        sinks: Option<impl BufferRef<Backend = Metal>>,
        gate: impl BufferRef<Backend = Metal>,
        gate_row_stride: u32,
        per_head_gate: bool,
        prefix_length: u32,
        suffix_length: u32,
        num_splits: Option<u32>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<<Metal as Backend>::ScratchBuffer, MetalError> {
        let mut output = self.encode_inner(
            q_prepared,
            k_pages,
            v_pages,
            selected_blocks,
            sinks,
            prefix_length,
            suffix_length,
            num_splits,
            command_buffer,
        )?;
        self.apply_gate.encode(
            gate,
            &mut output,
            self.config.num_q_heads,
            suffix_length,
            self.config.layout.head_dim,
            gate_row_stride,
            per_head_gate,
            command_buffer,
        );
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inner(
        &self,
        q_prepared: impl BufferRef<Backend = Metal>,
        k_pages: impl BufferRef<Backend = Metal>,
        v_pages: impl BufferRef<Backend = Metal>,
        selected_blocks: Option<(impl BufferRef<Backend = Metal>, u32)>,
        sinks: Option<impl BufferRef<Backend = Metal>>,
        prefix_length: u32,
        suffix_length: u32,
        num_splits: Option<u32>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<<Metal as Backend>::ScratchBuffer, MetalError> {
        let layout = self.config.layout;
        let head_dim = layout.head_dim;
        let num_q_heads = self.config.num_q_heads;
        let effective_kv_len = match &selected_blocks {
            Some((_, blocks_per_query)) => blocks_per_query.saturating_mul(QSA_BLOCK_TOKENS),
            None => {
                let total = prefix_length.saturating_add(suffix_length);
                self.config.sliding_window_size.map_or(total, |window| total.min(window))
            },
        };
        let max_useful_splits = match &selected_blocks {
            Some((_, blocks_per_query)) => (*blocks_per_query).max(1),
            None => effective_kv_len.max(1),
        };
        let splits = num_splits
            .unwrap_or_else(|| {
                Self::recommended_splits(
                    command_buffer.context().gpu_core_count,
                    num_q_heads,
                    suffix_length,
                    effective_kv_len,
                )
                .min(max_useful_splits)
            })
            .max(1);
        let q_rows = num_q_heads * suffix_length;
        let partial_rows = splits * q_rows;
        let attn_scale = self.config.scale.unwrap_or(1.0 / (head_dim as f32).sqrt());

        let mut partial_out = command_buffer.allocate_scratch_for_shape(&[partial_rows, head_dim], DataType::F32)?;
        let mut partial_maxs = command_buffer.allocate_scratch_for_shape(&[partial_rows], DataType::F32)?;
        let mut partial_sums = command_buffer.allocate_scratch_for_shape(&[partial_rows], DataType::F32)?;
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[suffix_length, num_q_heads, head_dim], self.config.data_type)?;

        match selected_blocks {
            Some((blocks_buf, blocks_per_query)) => {
                self.sparse.encode(
                    q_prepared,
                    k_pages,
                    v_pages,
                    Some(blocks_buf),
                    &mut partial_out,
                    &mut partial_maxs,
                    &mut partial_sums,
                    num_q_heads,
                    layout.num_kv_heads,
                    suffix_length,
                    prefix_length,
                    layout.tokens_per_page(),
                    layout.max_pages_per_head,
                    None,
                    Some(blocks_per_query),
                    splits,
                    attn_scale,
                    command_buffer,
                );
            },
            None => {
                self.dense.encode(
                    q_prepared,
                    k_pages,
                    v_pages,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    &mut partial_out,
                    &mut partial_maxs,
                    &mut partial_sums,
                    num_q_heads,
                    layout.num_kv_heads,
                    suffix_length,
                    prefix_length,
                    layout.tokens_per_page(),
                    layout.max_pages_per_head,
                    self.config.sliding_window_size,
                    None,
                    splits,
                    attn_scale,
                    command_buffer,
                );
            },
        }

        self.combine.encode(
            &partial_out,
            &partial_maxs,
            &partial_sums,
            &mut output,
            sinks,
            num_q_heads,
            suffix_length,
            splits,
            command_buffer,
        );

        Ok(output)
    }
}
