#![allow(dead_code)]

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            gpu_types::{
                kv_cache_update::Copy as KVCacheCopy,
                qkv_norm::QKVNormParams,
                rope::{RoPEGridParams, RoPEKind},
            },
            kernel::kv_page_layout::{
                KVQuantFormat, PageBlockedHeadMajorLayout, PagedAttentionConfig, QSA_BLOCK_TOKENS,
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::{
                PagedAttentionDecodeV2MetalKernel, PagedAttentionPrefillV2MetalKernel,
                PagedAttentionSparsePrefillV2MetalKernel, PagedKMeanComputeMetalKernel,
                PagedKVCacheUpdateV2MetalKernel, PagedKVPrepareV2MetalKernel, PagedSplitKCombineV2MetalKernel,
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

impl Default for RoPEKind {
    fn default() -> Self {
        Self::None
    }
}

/// Specialization flags used to pre-compile cached `PagedKVPrepareV2` and `PagedAttentionGqaV2` pipelines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagedPrepareSpec {
    pub rope_kind: RoPEKind,
    pub has_query_norm_scales: bool,
    pub has_key_norm_scales: bool,
    pub has_value_norm_scales: bool,
    pub has_bf16_sinks: bool,
    pub has_k_mean: bool,
    pub has_gate: bool,
    pub per_head_gate: bool,
}

/// Metal 4 wrapper for WAR-safe `PagedKVCacheUpdateV2`.
pub struct PagedKVCacheUpdateV2Metal {
    layout: PageBlockedHeadMajorLayout,
    kernel: PagedKVCacheUpdateV2MetalKernel,
}

impl PagedKVCacheUpdateV2Metal {
    pub fn new(
        context: &MetalContext,
        layout: PageBlockedHeadMajorLayout,
    ) -> Result<Self, MetalError> {
        let kernel = PagedKVCacheUpdateV2MetalKernel::new(
            context,
            layout.num_kv_heads,
            layout.head_dim,
            layout.format.uses_bf16_sinks(),
        )?;
        Ok(Self {
            layout,
            kernel,
        })
    }

    pub fn encode(
        &self,
        kv_pages: impl BufferMut<Backend = Metal>,
        bf16_sinks: Option<impl BufferMut<Backend = Metal>>,
        copies: &[KVCacheCopy],
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        if copies.is_empty() {
            return;
        }
        let meta = self.layout.unified_page_meta();
        self.kernel.encode(
            kv_pages,
            bf16_sinks,
            copies,
            meta,
            copies.len() as u32,
            command_buffer,
        );
    }
}

/// Metal 4 wrapper for `PagedKVPrepareV2` (unified page, trie RoPE + padding guard, mRoPE, K-smoothing, BF16 sinks, Four-Over-Six NVFP4).
pub struct PagedKVPrepareV2Metal {
    config: PagedAttentionConfig,
    num_q_heads: u32,
    kernel: PagedKVPrepareV2MetalKernel,
}

impl PagedKVPrepareV2Metal {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        context: &MetalContext,
        config: PagedAttentionConfig,
        rope_kind: RoPEKind,
        append_kv: bool,
        has_queries: bool,
        kv_only_input: bool,
        has_query_norm_scales: bool,
        has_key_norm_scales: bool,
        has_value_norm_scales: bool,
        is_trie: bool,
        has_rope_grid: bool,
        has_bf16_sinks: bool,
        has_k_mean: bool,
    ) -> Result<Self, MetalError> {
        let kv_mode = metal_kv_mode(config.layout.format)?;
        let kernel = PagedKVPrepareV2MetalKernel::new(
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
            is_trie,
            has_rope_grid,
            has_bf16_sinks,
            has_k_mean,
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
        kv_pages: Option<impl BufferMut<Backend = Metal>>,
        bf16_sinks: Option<impl BufferMut<Backend = Metal>>,
        k_mean: Option<impl BufferRef<Backend = Metal>>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        rope_grid: Option<RoPEGridParams>,
        trie: Option<impl BufferRef<Backend = Metal>>,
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
        let meta = self.config.layout.unified_page_meta();
        self.kernel.encode(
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
            meta,
            self.num_q_heads,
            rope_dim,
            rope_scale,
            rope_position_offset,
            kv_token_offset,
            input_row_stride,
            suffix_length,
            command_buffer,
        );
    }
}

/// Metal 4 wrapper for `PagedKMeanCompute` (per-head post-norm, post-RoPE key mean over tokens `[4..suffix)`).
pub struct PagedKMeanComputeMetal {
    config: PagedAttentionConfig,
    kernel: PagedKMeanComputeMetalKernel,
}

impl PagedKMeanComputeMetal {
    pub fn new(
        context: &MetalContext,
        config: PagedAttentionConfig,
        rope_kind: RoPEKind,
        has_key_norm_scales: bool,
        has_rope_grid: bool,
    ) -> Result<Self, MetalError> {
        let kernel = PagedKMeanComputeMetalKernel::new(
            context,
            config.data_type,
            config.layout.head_dim,
            rope_kind,
            config.layout.num_kv_heads,
            has_key_norm_scales,
            has_rope_grid,
        )?;
        Ok(Self {
            config,
            kernel,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        qkvg: impl BufferRef<Backend = Metal>,
        k_mean: impl BufferMut<Backend = Metal>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        rope_grid: Option<RoPEGridParams>,
        key_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        norm_params: QKVNormParams,
        rope_dim: Option<u32>,
        rope_scale: Option<f32>,
        rope_position_offset: Option<u32>,
        input_row_stride: u32,
        suffix_length: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        self.kernel.encode(
            qkvg,
            k_mean,
            rope_inverse_frequencies,
            rope_grid,
            key_norm_scales,
            norm_params,
            self.config.num_q_heads,
            rope_dim,
            rope_scale,
            rope_position_offset,
            input_row_stride,
            suffix_length,
            command_buffer,
        );
    }
}

/// Metal 4.1 Unified-Page, GQA-Grouped, Fused-Epilogue wrapper (`paged_kv` v2).
///
/// Pre-compiles and caches `prepare_linear`, `prepare_trie`, `prepare_kv_only`, optional
/// `prepare_mrope_grid`, `kv_update`, `direct[is_sparse][is_trie]`, `split[is_sparse][is_trie]`,
/// and `combine[is_trie]` once at model load time.
pub struct PagedAttentionMetal {
    config: PagedAttentionConfig,
    spec: PagedPrepareSpec,
    prepare_linear: PagedKVPrepareV2Metal,
    prepare_trie: PagedKVPrepareV2Metal,
    prepare_kv_only: PagedKVPrepareV2Metal,
    prepare_mrope_grid: Option<PagedKVPrepareV2Metal>,
    prepare_mrope_grid_trie: Option<PagedKVPrepareV2Metal>,
    k_mean_linear: Option<PagedKMeanComputeMetal>,
    k_mean_mrope_grid: Option<PagedKMeanComputeMetal>,
    kv_update: PagedKVCacheUpdateV2Metal,
    /// Decode/short-verify/sparse `[is_sparse * 2 + is_trie]` for `Q_PER_SG = 1`, direct (`!is_split`).
    decode_q1_direct: [PagedAttentionDecodeV2MetalKernel; 4],
    /// Decode/short-verify/sparse `[is_sparse * 2 + is_trie]` for `Q_PER_SG = 1`, split (`is_split`).
    decode_q1_split: [PagedAttentionDecodeV2MetalKernel; 4],
    /// Decode/short-verify/sparse `[is_sparse * 2 + is_trie]` for `Q_PER_SG = 2`, direct (`!is_split`).
    decode_q2_direct: [PagedAttentionDecodeV2MetalKernel; 4],
    /// Decode/short-verify/sparse `[is_sparse * 2 + is_trie]` for `Q_PER_SG = 2`, split (`is_split`).
    decode_q2_split: [PagedAttentionDecodeV2MetalKernel; 4],
    /// Q-tiled Flash prefill/deep-verify `[is_trie]`, direct (`!is_split`).
    prefill_direct: [PagedAttentionPrefillV2MetalKernel; 2],
    /// Q-tiled Flash prefill/deep-verify `[is_trie]`, split (`is_split`).
    prefill_split: [PagedAttentionPrefillV2MetalKernel; 2],
    /// Sparse QSA MMA prefill/deep-verify `[is_trie]`, direct (`!is_split`).
    sparse_prefill_direct: [PagedAttentionSparsePrefillV2MetalKernel; 2],
    /// Sparse QSA MMA prefill/deep-verify `[is_trie]`, split (`is_split`).
    sparse_prefill_split: [PagedAttentionSparsePrefillV2MetalKernel; 2],
    /// `[is_trie]`, reducing BF16 partials in FP32 with fused sinks/WHT/gate.
    combine: [PagedSplitKCombineV2MetalKernel; 2],
}

impl PagedAttentionMetal {
    pub fn new(
        context: &MetalContext,
        config: PagedAttentionConfig,
    ) -> Result<Self, MetalError> {
        let spec = PagedPrepareSpec {
            has_bf16_sinks: config.layout.format.uses_bf16_sinks(),
            has_k_mean: config.layout.format.uses_k_mean(),
            ..Default::default()
        };
        Self::new_with_prepare_spec(context, config, spec)
    }

    pub fn new_with_prepare_spec(
        context: &MetalContext,
        config: PagedAttentionConfig,
        spec: PagedPrepareSpec,
    ) -> Result<Self, MetalError> {
        let kv_mode = metal_kv_mode(config.layout.format)?;
        let head_dim = config.layout.head_dim;
        let (
            prepare_linear,
            prepare_trie,
            prepare_kv_only,
            prepare_mrope_grid,
            prepare_mrope_grid_trie,
            k_mean_linear,
            k_mean_mrope_grid,
        ) = Self::compile_prepare_kernels(context, config, spec)?;
        let kv_update = PagedKVCacheUpdateV2Metal::new(context, config.layout)?;

        let make_decode = |q_per_sg: u32, is_sparse: bool, is_trie: bool, is_split: bool| {
            PagedAttentionDecodeV2MetalKernel::new(
                context,
                head_dim,
                kv_mode,
                q_per_sg,
                config.is_causal,
                is_sparse,
                is_trie,
                is_split,
                !is_split && spec.has_gate,
                !is_split && spec.has_gate && spec.per_head_gate,
                !is_split && config.has_sinks,
                spec.has_bf16_sinks,
            )
        };
        let decode_q1_direct = [
            make_decode(1, false, false, false)?,
            make_decode(1, false, true, false)?,
            make_decode(1, true, false, false)?,
            make_decode(1, true, true, false)?,
        ];
        let decode_q1_split = [
            make_decode(1, false, false, true)?,
            make_decode(1, false, true, true)?,
            make_decode(1, true, false, true)?,
            make_decode(1, true, true, true)?,
        ];
        let decode_q2_direct = [
            make_decode(2, false, false, false)?,
            make_decode(2, false, true, false)?,
            make_decode(2, true, false, false)?,
            make_decode(2, true, true, false)?,
        ];
        let decode_q2_split = [
            make_decode(2, false, false, true)?,
            make_decode(2, false, true, true)?,
            make_decode(2, true, false, true)?,
            make_decode(2, true, true, true)?,
        ];
        let make_prefill = |is_trie: bool, is_split: bool| {
            PagedAttentionPrefillV2MetalKernel::new(
                context,
                head_dim,
                kv_mode,
                config.is_causal,
                is_trie,
                is_split,
                !is_split && spec.has_gate,
                !is_split && spec.has_gate && spec.per_head_gate,
                !is_split && config.has_sinks,
                spec.has_bf16_sinks,
            )
        };
        let prefill_direct = [make_prefill(false, false)?, make_prefill(true, false)?];
        let prefill_split = [make_prefill(false, true)?, make_prefill(true, true)?];
        let make_sparse_prefill = |is_trie: bool, is_split: bool| {
            PagedAttentionSparsePrefillV2MetalKernel::new(
                context,
                head_dim,
                kv_mode,
                config.is_causal,
                is_trie,
                is_split,
                !is_split && spec.has_gate,
                !is_split && spec.has_gate && spec.per_head_gate,
                !is_split && config.has_sinks,
                spec.has_bf16_sinks,
            )
        };
        let sparse_prefill_direct = [make_sparse_prefill(false, false)?, make_sparse_prefill(true, false)?];
        let sparse_prefill_split = [make_sparse_prefill(false, true)?, make_sparse_prefill(true, true)?];
        let make_combine = |is_trie: bool| {
            PagedSplitKCombineV2MetalKernel::new(
                context,
                head_dim,
                kv_mode,
                config.has_sinks,
                spec.has_gate,
                spec.has_gate && spec.per_head_gate,
                is_trie,
            )
        };
        let combine = [make_combine(false)?, make_combine(true)?];

        Ok(Self {
            config,
            spec,
            prepare_linear,
            prepare_trie,
            prepare_kv_only,
            prepare_mrope_grid,
            prepare_mrope_grid_trie,
            k_mean_linear,
            k_mean_mrope_grid,
            kv_update,
            decode_q1_direct,
            decode_q1_split,
            decode_q2_direct,
            decode_q2_split,
            prefill_direct,
            prefill_split,
            sparse_prefill_direct,
            sparse_prefill_split,
            combine,
        })
    }

    fn compile_prepare_kernels(
        context: &MetalContext,
        config: PagedAttentionConfig,
        spec: PagedPrepareSpec,
    ) -> Result<
        (
            PagedKVPrepareV2Metal,
            PagedKVPrepareV2Metal,
            PagedKVPrepareV2Metal,
            Option<PagedKVPrepareV2Metal>,
            Option<PagedKVPrepareV2Metal>,
            Option<PagedKMeanComputeMetal>,
            Option<PagedKMeanComputeMetal>,
        ),
        MetalError,
    > {
        let is_mrope = matches!(spec.rope_kind, RoPEKind::ContiguousGrid | RoPEKind::InterleavedGrid);
        let linear_rope_kind = if is_mrope {
            RoPEKind::Sequential
        } else {
            spec.rope_kind
        };
        let prepare_linear = PagedKVPrepareV2Metal::new(
            context,
            config,
            linear_rope_kind,
            true,
            true,
            false,
            spec.has_query_norm_scales,
            spec.has_key_norm_scales,
            spec.has_value_norm_scales,
            false,
            false,
            spec.has_bf16_sinks,
            spec.has_k_mean,
        )?;
        let prepare_trie = PagedKVPrepareV2Metal::new(
            context,
            config,
            linear_rope_kind,
            true,
            true,
            false,
            spec.has_query_norm_scales,
            spec.has_key_norm_scales,
            spec.has_value_norm_scales,
            true,
            false,
            spec.has_bf16_sinks,
            spec.has_k_mean,
        )?;
        let prepare_kv_only = PagedKVPrepareV2Metal::new(
            context,
            config,
            linear_rope_kind,
            true,
            false,
            true,
            false,
            spec.has_key_norm_scales,
            spec.has_value_norm_scales,
            false,
            false,
            spec.has_bf16_sinks,
            spec.has_k_mean,
        )?;
        let prepare_mrope_grid = is_mrope
            .then(|| {
                PagedKVPrepareV2Metal::new(
                    context,
                    config,
                    spec.rope_kind,
                    true,
                    true,
                    false,
                    spec.has_query_norm_scales,
                    spec.has_key_norm_scales,
                    spec.has_value_norm_scales,
                    false,
                    true,
                    spec.has_bf16_sinks,
                    spec.has_k_mean,
                )
            })
            .transpose()?;
        let prepare_mrope_grid_trie = is_mrope
            .then(|| {
                PagedKVPrepareV2Metal::new(
                    context,
                    config,
                    spec.rope_kind,
                    true,
                    true,
                    false,
                    spec.has_query_norm_scales,
                    spec.has_key_norm_scales,
                    spec.has_value_norm_scales,
                    true,
                    true,
                    spec.has_bf16_sinks,
                    spec.has_k_mean,
                )
            })
            .transpose()?;
        let k_mean_linear = spec
            .has_k_mean
            .then(|| PagedKMeanComputeMetal::new(context, config, linear_rope_kind, spec.has_key_norm_scales, false))
            .transpose()?;
        let k_mean_mrope_grid = (spec.has_k_mean && is_mrope)
            .then(|| PagedKMeanComputeMetal::new(context, config, spec.rope_kind, spec.has_key_norm_scales, true))
            .transpose()?;
        Ok((
            prepare_linear,
            prepare_trie,
            prepare_kv_only,
            prepare_mrope_grid,
            prepare_mrope_grid_trie,
            k_mean_linear,
            k_mean_mrope_grid,
        ))
    }

    /// Re-specializes the cached prepare pipelines once at model load time with the layer's exact
    /// RoPE kind and head-norm scale presence.
    pub fn configure_prepare(
        &mut self,
        context: &MetalContext,
        rope_kind: RoPEKind,
        has_query_norm_scales: bool,
        has_key_norm_scales: bool,
        has_value_norm_scales: bool,
    ) -> Result<(), MetalError> {
        let mut spec = self.spec;
        spec.rope_kind = rope_kind;
        spec.has_query_norm_scales = has_query_norm_scales;
        spec.has_key_norm_scales = has_key_norm_scales;
        spec.has_value_norm_scales = has_value_norm_scales;
        if spec == self.spec {
            return Ok(());
        }
        let (
            prepare_linear,
            prepare_trie,
            prepare_kv_only,
            prepare_mrope_grid,
            prepare_mrope_grid_trie,
            k_mean_linear,
            k_mean_mrope_grid,
        ) = Self::compile_prepare_kernels(context, self.config, spec)?;
        self.spec = spec;
        self.prepare_linear = prepare_linear;
        self.prepare_trie = prepare_trie;
        self.prepare_kv_only = prepare_kv_only;
        self.prepare_mrope_grid = prepare_mrope_grid;
        self.prepare_mrope_grid_trie = prepare_mrope_grid_trie;
        self.k_mean_linear = k_mean_linear;
        self.k_mean_mrope_grid = k_mean_mrope_grid;
        Ok(())
    }

    /// Returns the specialization spec currently cached in this wrapper.
    pub fn spec(&self) -> PagedPrepareSpec {
        self.spec
    }

    /// Dispatches the cached `PagedKMeanCompute` kernel over tokens `[4..suffix_length)`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_k_mean_compute(
        &self,
        qkvg: impl BufferRef<Backend = Metal>,
        k_mean: impl BufferMut<Backend = Metal>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        rope_grid: Option<RoPEGridParams>,
        key_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        norm_params: QKVNormParams,
        rope_dim: Option<u32>,
        rope_scale: Option<f32>,
        rope_position_offset: Option<u32>,
        input_row_stride: u32,
        suffix_length: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        let kernel = if rope_grid.is_some() {
            self.k_mean_mrope_grid.as_ref().expect("k_mean_mrope_grid missing for mRoPE K-mean compute")
        } else if let Some(kernel) = self.k_mean_linear.as_ref() {
            kernel
        } else {
            return;
        };
        kernel.encode(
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

    /// Whether this layer's paged layout allocates and reads the BF16 sink sidecar.
    pub fn config_uses_bf16_sinks(&self) -> bool {
        self.config.layout.format.uses_bf16_sinks()
    }

    /// Dispatches the cached WAR-safe `PagedKVCacheUpdateV2` kernel.
    pub fn encode_kv_update_v2(
        &self,
        kv_pages: impl BufferMut<Backend = Metal>,
        bf16_sinks: Option<impl BufferMut<Backend = Metal>>,
        copies: &[KVCacheCopy],
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        self.kv_update.encode(kv_pages, bf16_sinks, copies, command_buffer);
    }

    /// Dispatches a pre-compiled `PagedKVPrepareV2` pipeline with zero per-call compilation.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_prepare_v2(
        &self,
        qkvg: impl BufferRef<Backend = Metal>,
        q_out: Option<impl BufferMut<Backend = Metal>>,
        kv_pages: Option<impl BufferMut<Backend = Metal>>,
        bf16_sinks: Option<impl BufferMut<Backend = Metal>>,
        k_mean: Option<impl BufferRef<Backend = Metal>>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        rope_grid: Option<RoPEGridParams>,
        trie: Option<impl BufferRef<Backend = Metal>>,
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
        append_kv: bool,
        has_queries: bool,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        let _ = append_kv;
        let kernel = if !has_queries {
            &self.prepare_kv_only
        } else if rope_grid.is_some() {
            if trie.is_some() {
                self.prepare_mrope_grid_trie
                    .as_ref()
                    .expect("prepare_mrope_grid_trie requested without mRoPE RoPEKind")
            } else {
                self.prepare_mrope_grid
                    .as_ref()
                    .expect("prepare_mrope_grid requested without mRoPE RoPEKind")
            }
        } else if trie.is_some() {
            &self.prepare_trie
        } else {
            &self.prepare_linear
        };
        kernel.encode(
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
            command_buffer,
        );
    }

    /// GQA-grouped Split-K policy tuned to saturate M4 Pro GPU cores (matching `policy.rs`):
    /// stays at 1 split whenever query tiles saturate the GPU or context is very short, and
    /// splits across keys with `MIN_KEYS_PER_SPLIT = 32` (sparse QSA) / `64` (dense decode).
    pub fn recommended_splits_v2(
        gpu_core_count: u32,
        num_kv_heads: u32,
        gqa_factor: u32,
        suffix_length: u32,
        effective_kv_len: u32,
        is_sparse_qsa: bool,
    ) -> u32 {
        let max_splits = if !is_sparse_qsa && effective_kv_len >= 16_384 {
            128u32
        } else {
            64u32
        };
        const TARGET_TG_PER_CORE: u32 = 4;

        let cores = gpu_core_count.max(1);
        let q_per_sg = if gqa_factor <= 4 && (is_sparse_qsa || suffix_length == 1) {
            1u32
        } else {
            2u32
        };
        let rows_per_tg = 4 * q_per_sg;
        let q_tiles_per_kv = if is_sparse_qsa {
            gqa_factor.div_ceil(rows_per_tg).saturating_mul(suffix_length)
        } else {
            gqa_factor.saturating_mul(suffix_length).div_ceil(rows_per_tg)
        };
        let base_tgs = num_kv_heads.saturating_mul(q_tiles_per_kv).max(1);
        let min_keys_per_split = if is_sparse_qsa { 32u32 } else { 64u32 };
        let key_cap = effective_kv_len.max(1).div_ceil(min_keys_per_split).clamp(1, max_splits);

        if effective_kv_len <= min_keys_per_split || base_tgs >= cores.saturating_mul(TARGET_TG_PER_CORE) {
            return 1;
        }
        // Saturate 20 M4 Pro cores on long dense decode (mirroring policy.rs simd_decode_splits).
        if !is_sparse_qsa && effective_kv_len >= 16_384 {
            let target_tgs = cores.saturating_mul(TARGET_TG_PER_CORE).saturating_mul(2);
            return target_tgs.div_ceil(base_tgs).min(key_cap).clamp(1, max_splits);
        }
        let fill = cores.saturating_mul(TARGET_TG_PER_CORE).div_ceil(base_tgs).clamp(1, max_splits);
        fill.min(key_cap).max(1)
    }

    fn recommended_prefill_splits_v2(
        gpu_core_count: u32,
        num_kv_heads: u32,
        q_tiles_per_kv: u32,
        effective_kv_len: u32,
    ) -> u32 {
        const PREFILL_SPLIT_MIN_KV: u32 = 16_384;
        const PREFILL_SPLIT_KEYS: u32 = 2_048;
        const MAX_SPLITS: u32 = 32;

        let base_tgs = num_kv_heads.saturating_mul(q_tiles_per_kv).max(1);
        if effective_kv_len < PREFILL_SPLIT_MIN_KV || base_tgs >= gpu_core_count.max(1).saturating_mul(2) {
            return 1;
        }
        effective_kv_len.div_ceil(PREFILL_SPLIT_KEYS).clamp(1, MAX_SPLITS)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        q_prepared: impl BufferRef<Backend = Metal>,
        kv_pages: impl BufferRef<Backend = Metal>,
        bf16_sinks: Option<impl BufferRef<Backend = Metal>>,
        selected_blocks: Option<(impl BufferRef<Backend = Metal>, u32)>,
        trie: Option<impl BufferRef<Backend = Metal>>,
        sinks: Option<impl BufferRef<Backend = Metal>>,
        gate: Option<impl BufferRef<Backend = Metal>>,
        gate_row_stride: Option<u32>,
        prefix_length: u32,
        suffix_length: u32,
        num_splits: Option<u32>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<<Metal as Backend>::ScratchBuffer, MetalError> {
        let layout = self.config.layout;
        let head_dim = layout.head_dim;
        let num_q_heads = self.config.num_q_heads;
        let num_kv_heads = layout.num_kv_heads;
        let gqa_factor = num_q_heads / num_kv_heads;
        let is_sparse = selected_blocks.is_some();
        let is_trie = trie.is_some();
        let use_prefill = !is_sparse && suffix_length >= 16;
        let use_sparse_prefill = is_sparse && suffix_length >= 16 && gqa_factor <= 8;
        let q_per_sg = if gqa_factor <= 4 && (is_sparse || suffix_length == 1) {
            1u32
        } else {
            2u32
        };
        let rows_per_tg = if use_prefill {
            if head_dim == 128 { 64u32 } else { 32u32 }
        } else if use_sparse_prefill {
            8u32
        } else {
            4 * q_per_sg
        };
        let q_tiles_per_kv = if is_sparse {
            gqa_factor.div_ceil(rows_per_tg).saturating_mul(suffix_length)
        } else {
            gqa_factor.saturating_mul(suffix_length).div_ceil(rows_per_tg)
        };
        let effective_kv_len = match &selected_blocks {
            Some((_, blocks_per_query)) => blocks_per_query
                .saturating_mul(QSA_BLOCK_TOKENS)
                .saturating_add(prefix_length % QSA_BLOCK_TOKENS)
                .saturating_add(suffix_length),
            None => prefix_length.saturating_add(suffix_length),
        };
        let max_useful_splits = match &selected_blocks {
            Some((_, blocks_per_query)) if use_sparse_prefill => effective_kv_len.div_ceil(16).max(1),
            Some((_, blocks_per_query)) => blocks_per_query.saturating_add(1).max(1),
            None if use_prefill => effective_kv_len.div_ceil(32).max(1),
            None => effective_kv_len.max(1),
        };
        let splits = num_splits
            .unwrap_or_else(|| {
                let cores = command_buffer.context().gpu_core_count;
                let auto = if use_prefill {
                    Self::recommended_prefill_splits_v2(cores, num_kv_heads, q_tiles_per_kv, effective_kv_len)
                } else if use_sparse_prefill {
                    let base_tgs = num_kv_heads.saturating_mul(suffix_length).max(1);
                    if base_tgs >= cores.saturating_mul(4) || effective_kv_len <= 128 {
                        1
                    } else {
                        cores.saturating_mul(4).div_ceil(base_tgs).min(effective_kv_len.div_ceil(64)).clamp(1, 32)
                    }
                } else {
                    Self::recommended_splits_v2(
                        cores,
                        num_kv_heads,
                        gqa_factor,
                        suffix_length,
                        effective_kv_len,
                        is_sparse,
                    )
                };
                auto.min(max_useful_splits)
            })
            .max(1);
        let attn_scale = self.config.scale.unwrap_or(1.0 / (head_dim as f32).sqrt());
        let meta = layout.unified_page_meta();
        let variant = usize::from(is_sparse) * 2 + usize::from(is_trie);
        let (blocks_buf, blocks_per_query) = match selected_blocks {
            Some((buf, bpq)) => (Some(buf), Some(bpq)),
            None => (None, None),
        };

        let mut output = command_buffer
            .allocate_scratch_for_shape(&[suffix_length, num_q_heads, head_dim], DataType::BF16)?;

        if splits == 1 {
            // 1 dispatch, 0 bytes partial scratch: fused sinks, single inverse WHT, fused gate.
            if use_prefill {
                self.prefill_direct[usize::from(is_trie)].encode(
                    q_prepared,
                    kv_pages,
                    bf16_sinks,
                    trie,
                    gate,
                    sinks,
                    &mut output,
                    None::<&mut <Metal as Backend>::ScratchBuffer>,
                    None::<&mut <Metal as Backend>::ScratchBuffer>,
                    meta,
                    num_q_heads,
                    num_kv_heads,
                    suffix_length,
                    prefix_length,
                    q_tiles_per_kv,
                    1,
                    attn_scale,
                    gate_row_stride,
                    command_buffer,
                );
            } else if use_sparse_prefill {
                let (b_buf, bpq) = match (blocks_buf, blocks_per_query) {
                    (Some(b), Some(p)) => (b, p),
                    _ => unreachable!("use_sparse_prefill requires selected_blocks"),
                };
                self.sparse_prefill_direct[usize::from(is_trie)].encode(
                    q_prepared,
                    kv_pages,
                    bf16_sinks,
                    b_buf,
                    trie,
                    gate,
                    sinks,
                    &mut output,
                    None::<&mut <Metal as Backend>::ScratchBuffer>,
                    None::<&mut <Metal as Backend>::ScratchBuffer>,
                    meta,
                    num_q_heads,
                    num_kv_heads,
                    suffix_length,
                    prefix_length,
                    bpq,
                    1,
                    attn_scale,
                    gate_row_stride,
                    command_buffer,
                );
            } else {
                let decode = if q_per_sg == 1 {
                    &self.decode_q1_direct[variant]
                } else {
                    &self.decode_q2_direct[variant]
                };
                decode.encode(
                    q_prepared,
                    kv_pages,
                    bf16_sinks,
                    blocks_buf,
                    trie,
                    gate,
                    sinks,
                    &mut output,
                    None::<&mut <Metal as Backend>::ScratchBuffer>,
                    None::<&mut <Metal as Backend>::ScratchBuffer>,
                    meta,
                    num_q_heads,
                    num_kv_heads,
                    suffix_length,
                    prefix_length,
                    q_tiles_per_kv,
                    1,
                    attn_scale,
                    blocks_per_query,
                    gate_row_stride,
                    command_buffer,
                );
            }
            return Ok(output);
        }

        // 2 dispatches: BF16 partial_out (half the DRAM traffic of FP32) + fused combine.
        let q_rows = num_q_heads * suffix_length;
        let partial_rows = splits * q_rows;
        let mut partial_out =
            command_buffer.allocate_scratch_for_shape(&[partial_rows, head_dim], DataType::BF16)?;
        let mut partial_maxs = command_buffer.allocate_scratch_for_shape(&[partial_rows], DataType::F32)?;
        let mut partial_sums = command_buffer.allocate_scratch_for_shape(&[partial_rows], DataType::F32)?;

        if use_prefill {
            self.prefill_split[usize::from(is_trie)].encode(
                q_prepared,
                kv_pages,
                bf16_sinks,
                trie,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                &mut partial_out,
                Some(&mut partial_maxs),
                Some(&mut partial_sums),
                meta,
                num_q_heads,
                num_kv_heads,
                suffix_length,
                prefix_length,
                q_tiles_per_kv,
                splits,
                attn_scale,
                None,
                command_buffer,
            );
        } else if use_sparse_prefill {
            let (b_buf, bpq) = match (blocks_buf, blocks_per_query) {
                (Some(b), Some(p)) => (b, p),
                _ => unreachable!("use_sparse_prefill requires selected_blocks"),
            };
            self.sparse_prefill_split[usize::from(is_trie)].encode(
                q_prepared,
                kv_pages,
                bf16_sinks,
                b_buf,
                trie,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                &mut partial_out,
                Some(&mut partial_maxs),
                Some(&mut partial_sums),
                meta,
                num_q_heads,
                num_kv_heads,
                suffix_length,
                prefix_length,
                bpq,
                splits,
                attn_scale,
                None,
                command_buffer,
            );
        } else {
            let decode = if q_per_sg == 1 {
                &self.decode_q1_split[variant]
            } else {
                &self.decode_q2_split[variant]
            };
            decode.encode(
                q_prepared,
                kv_pages,
                bf16_sinks,
                blocks_buf,
                trie,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                &mut partial_out,
                Some(&mut partial_maxs),
                Some(&mut partial_sums),
                meta,
                num_q_heads,
                num_kv_heads,
                suffix_length,
                prefix_length,
                q_tiles_per_kv,
                splits,
                attn_scale,
                blocks_per_query,
                None,
                command_buffer,
            );
        }
        self.combine[usize::from(is_trie)].encode(
            &partial_out,
            &partial_maxs,
            &partial_sums,
            &mut output,
            sinks,
            gate,
            trie,
            num_q_heads,
            suffix_length,
            splits,
            gate_row_stride,
            command_buffer,
        );
        Ok(output)
    }
}
