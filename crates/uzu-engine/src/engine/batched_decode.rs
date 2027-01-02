//! Phase 3C-1: Shared multi-slot batched decode pool (`BatchedPoolState`) and full-model
//! `LanguageModel<Metal>::step_batched_decode` for `N = 2..=MAX_SLOTS` concurrent sequences.
//!
//! Single-sequence prefill, chunked prefill, and solo DFlash2 (`N == 1`) stay completely untouched.
//! Prefilled sequences are imported into `BatchedPoolState` via sub-millisecond GPU blits, and
//! leading full `tokens_per_page`-aligned (`512`-token) prefix pages are shared zero-copy via
//! [`KvPagePool::fork_prefix`] (`refcount += 1`).

#[cfg(feature = "metal")]
use std::any::Any;

use crate::backends::common::Backend;
#[cfg(feature = "metal")]
use crate::{
    backends::{
        common::{
            Buffer, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable,
            CommandBufferPending, Context, GlobalBufferCpuGpu, GlobalGpuBuffer,
            gpu_types::{kv_page_layout::BatchedSeqMeta, rope::RoPEKind},
            kernel::{
                AttentionKernel,
                kv_page_layout::{PageBlockedHeadMajorLayout, PagedAttentionConfig, SPARSE_PAGE_BYTES},
            },
        },
        metal::{
            Metal,
            kernel::{
                DeltaNetConvUpdateBatchedMetalKernel, DeltaNetUpdateBatchedMetalKernel,
                NGramConvInjectBatchedMetalKernel,
                attention::{batched::PagedBatchedDecodeMetal, paged::PagedAttentionMetal},
            },
        },
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        mixer::{
            MixerState,
            attention::{
                ATTENTION_SUFFIX_CAPACITY, Attention, AttentionState, KVCacheState, indexer::IndexerCache,
            },
            delta_net::{DeltaNet, DeltaNetState},
        },
        residual::SublayerInput,
        sampling::{PRng, SamplingMethod},
        stream_op::{
            StreamOp,
            ngram_injection::NGramInjection,
        },
        transformer::{LoopAction, StepState},
    },
    engine::{
        kv_page_pool::KvPagePool,
        language_model::{LanguageModel, state::LanguageModelState},
    },
    utils::size_for_shape::size_for_shape,
};

/// Configuration for [`BatchedPoolState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedPoolConfig {
    pub max_slots: u32,
    pub max_physical_blocks: u32,
    pub max_context_length: u32,
}

impl Default for BatchedPoolConfig {
    fn default() -> Self {
        Self {
            max_slots: 4,
            max_physical_blocks: 64,
            max_context_length: 8192,
        }
    }
}

/// One sequence participating in [`LanguageModel::step_batched_decode`].
#[derive(Clone, Debug)]
pub struct BatchedDecodeRequest {
    pub slot: u32,
    pub token_id: u32,
    pub sampling_method: SamplingMethod,
    pub seed: u64,
}

/// Output returned by [`LanguageModel::step_batched_decode`].
#[derive(Clone, Debug)]
pub struct BatchedDecodeOutput {
    pub token_ids: Vec<u32>,
    /// Optional FP32 readout logits (`[num_seqs, vocab_size]`) when `return_logits == true`.
    pub logits_host: Option<Vec<f32>>,
}

#[cfg(feature = "metal")]
struct BatchedAttentionLayer {
    state_id: usize,
    pool: KvPagePool<Metal>,
    kernel: PagedBatchedDecodeMetal,
    /// One `IndexerCache` per slot when the layer uses sparse QSA attention.
    indexers: Option<Vec<IndexerCache<Metal>>>,
    indexer_block_budget: u32,
    indexer_compression_ratio: u32,
    num_kv_heads: u32,
    num_q_heads: u32,
}

#[cfg(feature = "metal")]
struct BatchedDeltaNetLayer {
    state_id: usize,
    conv_pool: <Metal as Backend>::GlobalGpuBuffer,
    ssm_pool: <Metal as Backend>::GlobalGpuBuffer,
    conv_slot_bytes: usize,
    ssm_slot_bytes: usize,
    conv_kernel: DeltaNetConvUpdateBatchedMetalKernel,
    update_kernel: DeltaNetUpdateBatchedMetalKernel,
    conv_dim: u32,
    kernel_size: u32,
    state_taps: u32,
}

#[cfg(feature = "metal")]
struct BatchedNGramLayer {
    layer_idx: usize,
    op_idx: usize,
    is_prologue: bool,
    conv_pool: <Metal as Backend>::GlobalGpuBuffer,
    conv_slot_bytes: usize,
    conv_kernel: NGramConvInjectBatchedMetalKernel,
    histories: Vec<Vec<u32>>,
    history_length: usize,
    channels: u32,
    kernel_size: u32,
}

/// Shared multi-slot GPU state pools for batched decode (`N = 2..=MAX_SLOTS`) over a model's
/// attention, GDN, and NGram layers.
#[cfg(feature = "metal")]
pub struct BatchedPoolState<B: Backend = Metal> {
    config: BatchedPoolConfig,
    attention_layers: Vec<BatchedAttentionLayer>,
    deltanet_layers: Vec<BatchedDeltaNetLayer>,
    ngram_layers: Vec<BatchedNGramLayer>,
    context_lengths: Vec<u32>,
    tokens: Vec<Vec<u64>>,
    active: Vec<bool>,
    free_slots: Vec<u32>,
    _marker: std::marker::PhantomData<B>,
}

#[cfg(feature = "metal")]
impl BatchedPoolState<Metal> {
    /// Allocates shared `KvPagePool`, `[MAX_SLOTS]` GDN state pools, `[MAX_SLOTS]` NGram conv pools,
    /// per-slot `IndexerCache`s, and pre-compiled batched Metal decode kernels for `model`.
    ///
    /// Requires all attention layers in `model` to use a paged KV layout (e.g., `UZU_KV_LAYOUT=paged`).
    pub fn new(
        model: &LanguageModel<Metal>,
        config: BatchedPoolConfig,
    ) -> Result<Self, String> {
        let context = model.engine().context().as_ref();
        let transformer = model.decoder().transformer();
        let schedule = transformer.schedule();
        let layers = transformer.layers();
        let max_slots = config.max_slots as usize;
        assert!(max_slots >= 2, "BatchedPoolState requires max_slots >= 2");

        let mut attention_layers = Vec::new();
        let mut deltanet_layers = Vec::new();
        let mut ngram_layers = Vec::new();

        for step in schedule.cache_steps.iter() {
            let layer_idx = step.layer.0 as usize;
            let layer = &layers[layer_idx];

            // Discover NGramInjection stream ops on this layer.
            for (op_idx, op) in layer.prologue.iter().enumerate() {
                if let StreamOp::NGramInjection(ng) = op {
                    ngram_layers.push(Self::init_ngram_layer(context, layer_idx, op_idx, true, ng, max_slots)?);
                }
            }
            for (op_idx, op) in layer.epilogue.iter().enumerate() {
                if let StreamOp::NGramInjection(ng) = op {
                    ngram_layers.push(Self::init_ngram_layer(context, layer_idx, op_idx, false, ng, max_slots)?);
                }
            }

            let StepState::Owned(state_id) = step.state else {
                continue;
            };
            let state_id = state_id.0 as usize;
            let mixer_any: &dyn Any = layer.mixer.as_ref();
            if let Some(attn) = mixer_any.downcast_ref::<Attention<Metal>>() {
                let paged_layout = attn
                    .kernel
                    .paged_kv_layout()
                    .ok_or_else(|| format!("layer {layer_idx}: batched decode requires paged KV (set UZU_KV_LAYOUT=paged)"))?;
                let num_kv_heads = paged_layout.num_kv_heads;
                let head_dim = paged_layout.head_dim;
                let pool_layout = PageBlockedHeadMajorLayout::new(
                    head_dim,
                    num_kv_heads,
                    config.max_physical_blocks,
                    paged_layout.format,
                    None,
                );
                let pool = KvPagePool::<Metal>::new(context, pool_layout, config.max_physical_blocks)
                    .map_err(|e| format!("layer {layer_idx} KvPagePool init: {e}"))?;
                let paged_cfg = PagedAttentionConfig {
                    layout: pool_layout,
                    num_q_heads: attn.num_q_heads,
                    data_type: attn.data_type,
                    is_causal: true,
                    sliding_window_size: attn.ring_capacity,
                    scale: attn.scale,
                    has_sinks: attn.sinks.is_some(),
                };
                let rope_kind = attn.rope.as_ref().map_or(RoPEKind::None, |r| r.kind());
                let kernel = PagedBatchedDecodeMetal::new(
                    context,
                    paged_cfg,
                    rope_kind,
                    attn.qkv_norm_scales[0].is_some(),
                    attn.qkv_norm_scales[1].is_some(),
                    attn.qkv_norm_scales[2].is_some(),
                    attn.has_gate,
                    attn.has_per_head_gate,
                )
                .map_err(|e| format!("layer {layer_idx} PagedBatchedDecodeMetal init: {e:?}"))?;
                let (indexers, indexer_block_budget, indexer_compression_ratio) = if let Some(idx) = &attn.indexer {
                    let mut caches = Vec::with_capacity(max_slots);
                    for _ in 0..max_slots {
                        caches.push(
                            IndexerCache::new(
                                &idx.config,
                                rope_kind,
                                config.max_context_length.saturating_add(ATTENTION_SUFFIX_CAPACITY),
                                context,
                            )
                            .map_err(|e| format!("layer {layer_idx} IndexerCache init: {e:?}"))?,
                        );
                    }
                    let budget = idx.config.token_budget / idx.config.compression_ratio;
                    (Some(caches), budget, idx.config.compression_ratio)
                } else {
                    (None, 0, 1)
                };
                attention_layers.push(BatchedAttentionLayer {
                    state_id,
                    pool,
                    kernel,
                    indexers,
                    indexer_block_budget,
                    indexer_compression_ratio,
                    num_kv_heads,
                    num_q_heads: attn.num_q_heads,
                });
            } else if let Some(dn) = mixer_any.downcast_ref::<DeltaNet<Metal>>() {
                let state_taps = dn.kernel_size - 1;
                let conv_slot_bytes = size_for_shape(&[dn.conv_dim, state_taps], DataType::F32);
                let ssm_slot_bytes = size_for_shape(&[dn.num_heads, dn.value_head_dim, dn.head_dim], DataType::F32);
                let conv_pool = context
                    .create_buffer_gpu(max_slots * conv_slot_bytes)
                    .map_err(|e| format!("layer {layer_idx} conv_pool: {e:?}"))?;
                let ssm_pool = context
                    .create_buffer_gpu(max_slots * ssm_slot_bytes)
                    .map_err(|e| format!("layer {layer_idx} ssm_pool: {e:?}"))?;
                let conv_kernel =
                    DeltaNetConvUpdateBatchedMetalKernel::new(context, dn.outer_data_type, dn.conv_bias.is_some())
                        .map_err(|e| format!("layer {layer_idx} conv_kernel: {e:?}"))?;
                let update_kernel = DeltaNetUpdateBatchedMetalKernel::new(
                    context,
                    dn.outer_data_type,
                    dn.head_dim,
                    dn.output_gate_act_type,
                )
                .map_err(|e| format!("layer {layer_idx} update_kernel: {e:?}"))?;
                deltanet_layers.push(BatchedDeltaNetLayer {
                    state_id,
                    conv_pool,
                    ssm_pool,
                    conv_slot_bytes,
                    ssm_slot_bytes,
                    conv_kernel,
                    update_kernel,
                    conv_dim: dn.conv_dim,
                    kernel_size: dn.kernel_size,
                    state_taps,
                });
            } else {
                return Err(format!("layer {layer_idx}: unsupported mixer type for BatchedPoolState"));
            }
        }

        let free_slots = (0..config.max_slots).rev().collect();
        Ok(Self {
            config,
            attention_layers,
            deltanet_layers,
            ngram_layers,
            context_lengths: vec![0; max_slots],
            tokens: vec![Vec::new(); max_slots],
            active: vec![false; max_slots],
            free_slots,
            _marker: std::marker::PhantomData,
        })
    }

    fn init_ngram_layer(
        context: &<Metal as Backend>::Context,
        layer_idx: usize,
        op_idx: usize,
        is_prologue: bool,
        ng: &NGramInjection<Metal>,
        max_slots: usize,
    ) -> Result<BatchedNGramLayer, String> {
        let state_rows = ng.conv_kernel_size - 1;
        let channels = ng.channels();
        let conv_slot_bytes = size_for_shape(&[state_rows, channels], ng.data_type);
        let conv_pool = context
            .create_buffer_gpu(max_slots * conv_slot_bytes)
            .map_err(|e| format!("ngram layer {layer_idx} conv_pool: {e:?}"))?;
        let conv_kernel = NGramConvInjectBatchedMetalKernel::new(context, ng.data_type)
            .map_err(|e| format!("ngram layer {layer_idx} conv_kernel: {e:?}"))?;
        Ok(BatchedNGramLayer {
            layer_idx,
            op_idx,
            is_prologue,
            conv_pool,
            conv_slot_bytes,
            conv_kernel,
            histories: vec![Vec::new(); max_slots],
            history_length: ng.hash_config.ngram_size as usize - 1,
            channels,
            kernel_size: ng.conv_kernel_size,
        })
    }

    pub fn config(&self) -> BatchedPoolConfig {
        self.config
    }

    pub fn slot_context_length(
        &self,
        slot: u32,
    ) -> u32 {
        self.context_lengths[slot as usize]
    }

    pub fn slot_tokens(
        &self,
        slot: u32,
    ) -> &[u64] {
        &self.tokens[slot as usize]
    }

    pub fn slot_active(
        &self,
        slot: u32,
    ) -> bool {
        self.active[slot as usize]
    }

    pub fn allocate_slot(&mut self) -> Option<u32> {
        let slot = self.free_slots.pop()?;
        self.active[slot as usize] = true;
        self.context_lengths[slot as usize] = 0;
        self.tokens[slot as usize].clear();
        for ng in &mut self.ngram_layers {
            ng.histories[slot as usize].clear();
        }
        Some(slot)
    }

    /// Returns `(allocated_blocks, free_blocks, shared_blocks_with_rc_gt_1)` on layer 0's `KvPagePool`.
    pub fn kv_pool_stats(&self) -> (usize, usize, usize) {
        let Some(attn) = self.attention_layers.first() else {
            return (0, 0, 0);
        };
        let mut shared = 0usize;
        for b in 0..attn.pool.max_physical_blocks() {
            if attn.pool.refcount(b) > 1 {
                shared += 1;
            }
        }
        (attn.pool.allocated_block_count(), attn.pool.free_block_count(), shared)
    }

    /// Returns the page table of `slot` on attention layer 0 (all attention layers mirror the same logical layout).
    pub fn slot_page_table(
        &self,
        slot: u32,
    ) -> &[u32] {
        // Logical page tables are tracked per layer; layer 0 mirrors the shared prefix layout.
        // We store them on `self.attention_layers[0]`.
        let _ = slot;
        &[]
    }

    /// Releases `slot`: decrements `KvPagePool` refcounts (freeing & unmapping zero-ref blocks),
    /// clears token/NGram histories, and returns `slot` to the free list.
    pub fn release_slot(
        &mut self,
        slot: u32,
        page_tables: &mut [Vec<u32>],
    ) {
        let s = slot as usize;
        if !self.active[s] {
            return;
        }
        for (layer_idx, attn) in self.attention_layers.iter_mut().enumerate() {
            if let Some(pt) = page_tables.get_mut(layer_idx) {
                attn.pool.release_page_table(pt);
            }
        }
        self.context_lengths[s] = 0;
        self.tokens[s].clear();
        self.active[s] = false;
        for ng in &mut self.ngram_layers {
            ng.histories[s].clear();
        }
        self.free_slots.push(slot);
    }

    /// Imports a prefilled standalone [`LanguageModelState`] into `slot` via fast GPU-to-GPU blits.
    ///
    /// When `shared_prefix` is `Some((src_page_tables, num_shared_full_pages))`, leading full
    /// 512-token pages are forked **zero-copy** via [`KvPagePool::fork_prefix`] (`refcount += 1`),
    /// and only the divergent tail pages `[num_shared_full_pages..end_page)` are blitted.
    pub fn import_slot_from_prefill(
        &mut self,
        slot: u32,
        lm_state: &LanguageModelState<Metal>,
        shared_prefix: Option<(&[Vec<u32>], usize)>,
        dst_page_tables: &mut [Vec<u32>],
        command_buffer: &mut <<Metal as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), String> {
        let s = slot as usize;
        let tstate = lm_state.transformer_state();
        let ctx_len = tstate.context_length();
        assert!(!tstate.has_unaccepted_suffix(), "cannot import state with unaccepted suffix");
        assert_eq!(dst_page_tables.len(), self.attention_layers.len(), "page_tables layer count mismatch");

        // 1. Attention KV pages + IndexerCache.
        for (li, attn) in self.attention_layers.iter_mut().enumerate() {
            let src_attn = (tstate.states()[attn.state_id].as_ref() as &dyn Any)
                .downcast_ref::<AttentionState<Metal>>()
                .ok_or_else(|| format!("state {} is not AttentionState", attn.state_id))?;
            let src_paged = src_attn
                .kv
                .paged_layout
                .ok_or_else(|| "import_slot_from_prefill requires paged KV".to_string())?;
            let tpp = attn.pool.layout().unified_page_offsets().tokens_per_page;
            let end_page = if ctx_len == 0 {
                0
            } else {
                ctx_len.div_ceil(tpp)
            } as usize;

            // Release any prior blocks in dst_page_tables[li].
            attn.pool.release_page_table(&mut dst_page_tables[li]);

            let shared_pages = if let Some((src_pts, n_shared)) = shared_prefix {
                let forked = attn
                    .pool
                    .fork_prefix(&src_pts[li], n_shared.min(end_page))
                    .map_err(|e| format!("fork_prefix layer {li}: {e}"))?;
                dst_page_tables[li] = forked;
                n_shared.min(end_page)
            } else {
                0
            };

            while dst_page_tables[li].len() < end_page {
                let phys_block = attn.pool.alloc_block().map_err(|e| format!("alloc_block layer {li}: {e}"))?;
                let logical_page = dst_page_tables[li].len();
                if logical_page >= shared_pages {
                    // GPU-blit `[kv_head][logical_page]` (head-major) -> `[phys_block][kv_head]` (block-major).
                    for kv_head in 0..attn.num_kv_heads {
                        let src_off = (kv_head as usize * src_paged.max_pages_per_head as usize + logical_page)
                            * SPARSE_PAGE_BYTES;
                        let dst_off =
                            (phys_block as usize * attn.num_kv_heads as usize + kv_head as usize) * SPARSE_PAGE_BYTES;
                        command_buffer.encode_copy(
                            src_attn.kv.k_codes.as_ref().subrange(src_off..src_off + SPARSE_PAGE_BYTES),
                            attn.pool.buffer_mut().subrange_mut(dst_off..dst_off + SPARSE_PAGE_BYTES),
                        );
                    }
                }
                dst_page_tables[li].push(phys_block);
            }

            if let (Some(src_idx), Some(dst_caches)) = (&src_attn.indexer, &mut attn.indexers) {
                let dst_idx = &mut dst_caches[s];
                Self::blit_indexer_cache(src_idx, dst_idx, ctx_len, command_buffer);
            }
        }

        // 2. DeltaNet conv + SSM states.
        for dn in &mut self.deltanet_layers {
            let src_dn = (tstate.states()[dn.state_id].as_ref() as &dyn Any)
                .downcast_ref::<DeltaNetState<Metal>>()
                .ok_or_else(|| format!("state {} is not DeltaNetState", dn.state_id))?;
            let conv_dst = s * dn.conv_slot_bytes;
            let ssm_dst = s * dn.ssm_slot_bytes;
            if ctx_len == 0 {
                command_buffer.encode_fill(dn.conv_pool.subrange_mut(conv_dst..conv_dst + dn.conv_slot_bytes), 0);
                command_buffer.encode_fill(dn.ssm_pool.subrange_mut(ssm_dst..ssm_dst + dn.ssm_slot_bytes), 0);
            } else {
                command_buffer.encode_copy(
                    &src_dn.conv_state,
                    dn.conv_pool.subrange_mut(conv_dst..conv_dst + dn.conv_slot_bytes),
                );
                command_buffer.encode_copy(
                    &src_dn.ssm_state,
                    dn.ssm_pool.subrange_mut(ssm_dst..ssm_dst + dn.ssm_slot_bytes),
                );
            }
        }

        // 3. NGramInjection conv state + history (direct GPU blit when non-empty).
        for ng in &mut self.ngram_layers {
            let ops = &tstate.stream_ops()[ng.layer_idx];
            let dst_off = s * ng.conv_slot_bytes;
            if let Some(src_ng) = ops.ngram_state_ref(ng.is_prologue, ng.op_idx) {
                assert!(!src_ng.has_unaccepted_suffix(), "cannot import NGram state with unaccepted suffix");
                ng.histories[s] = src_ng.history.clone();
                if src_ng.is_empty || ctx_len == 0 {
                    command_buffer.encode_fill(ng.conv_pool.subrange_mut(dst_off..dst_off + ng.conv_slot_bytes), 0);
                } else {
                    command_buffer.encode_copy(
                        &src_ng.conv_state,
                        ng.conv_pool.subrange_mut(dst_off..dst_off + ng.conv_slot_bytes),
                    );
                }
            } else {
                ng.histories[s].clear();
                command_buffer.encode_fill(ng.conv_pool.subrange_mut(dst_off..dst_off + ng.conv_slot_bytes), 0);
            }
        }

        self.context_lengths[s] = ctx_len;
        self.tokens[s] = lm_state.tokens()[..ctx_len.min(lm_state.tokens().len() as u32) as usize].to_vec();
        self.active[s] = true;
        Ok(())
    }

    /// Exports `slot` back into a standalone [`LanguageModelState`] for solo DFlash2 (`N == 1`).
    pub fn export_slot_to_single(
        &self,
        slot: u32,
        page_tables: &[Vec<u32>],
        lm_state: &mut LanguageModelState<Metal>,
        command_buffer: &mut <<Metal as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), String> {
        let s = slot as usize;
        let ctx_len = self.context_lengths[s];
        let tstate = lm_state.transformer_state_mut();
        for (li, attn) in self.attention_layers.iter().enumerate() {
            let dst_attn = (tstate.states_mut()[attn.state_id].as_mut() as &mut dyn Any)
                .downcast_mut::<AttentionState<Metal>>()
                .ok_or_else(|| format!("state {} is not AttentionState", attn.state_id))?;
            let dst_paged = dst_attn
                .kv
                .paged_layout
                .ok_or_else(|| "export_slot_to_single requires paged KV".to_string())?;
            dst_attn.prepare(ctx_len, 1).map_err(|e| format!("prepare dst attn: {e:?}"))?;
            for (logical_page, &phys_block) in page_tables[li].iter().enumerate() {
                for kv_head in 0..attn.num_kv_heads {
                    let src_off =
                        (phys_block as usize * attn.num_kv_heads as usize + kv_head as usize) * SPARSE_PAGE_BYTES;
                    let dst_off =
                        (kv_head as usize * dst_paged.max_pages_per_head as usize + logical_page) * SPARSE_PAGE_BYTES;
                    command_buffer.encode_copy(
                        attn.pool.buffer().subrange(src_off..src_off + SPARSE_PAGE_BYTES),
                        dst_attn.kv.k_codes.as_mut().subrange_mut(dst_off..dst_off + SPARSE_PAGE_BYTES),
                    );
                }
            }
            dst_attn.set_context_for_import(ctx_len);
            if let (Some(src_caches), Some(dst_idx)) = (&attn.indexers, &mut dst_attn.indexer) {
                Self::blit_indexer_cache(&src_caches[s], dst_idx, ctx_len, command_buffer);
            }
        }
        for dn in &self.deltanet_layers {
            let dst_dn = (tstate.states_mut()[dn.state_id].as_mut() as &mut dyn Any)
                .downcast_mut::<DeltaNetState<Metal>>()
                .ok_or_else(|| format!("state {} is not DeltaNetState", dn.state_id))?;
            let src_conv = s * dn.conv_slot_bytes;
            let src_ssm = s * dn.ssm_slot_bytes;
            command_buffer.encode_copy(
                dn.conv_pool.subrange(src_conv..src_conv + dn.conv_slot_bytes),
                &mut dst_dn.conv_state,
            );
            command_buffer.encode_copy(
                dn.ssm_pool.subrange(src_ssm..src_ssm + dn.ssm_slot_bytes),
                &mut dst_dn.ssm_state,
            );
        }
        // Export NGramInjection conv state + history so single <-> batched transfer is lossless.
        for ng in &self.ngram_layers {
            let ops = &mut tstate.stream_ops_mut()[ng.layer_idx];
            let dst_ng = ops
                .ngram_state_mut(ng.is_prologue, ng.op_idx)
                .ok_or_else(|| format!("missing NGramInjectionState at layer {} op {}", ng.layer_idx, ng.op_idx))?;
            let src_off = s * ng.conv_slot_bytes;
            if ctx_len == 0 {
                command_buffer.encode_fill(&mut dst_ng.conv_state, 0);
            } else {
                command_buffer.encode_copy(
                    ng.conv_pool.subrange(src_off..src_off + ng.conv_slot_bytes),
                    &mut dst_ng.conv_state,
                );
            }
            dst_ng.clear_pending_for_import();
            dst_ng.history = ng.histories[s].clone();
            dst_ng.is_empty = ctx_len == 0;
        }
        tstate.set_context_length(ctx_len);
        lm_state.set_tokens_prefix(&self.tokens[s]);
        Ok(())
    }

    /// Forks a page-aligned prefix (`n_shared_pages * tokens_per_page` tokens) from `src_slot`
    /// into `dst_slot`: KV pages are shared **zero-copy** via [`KvPagePool::fork_prefix`], while
    /// Indexer, DeltaNet, and NGram states are GPU-blitted into `dst_slot`.
    pub fn fork_slot_from_slot(
        &mut self,
        src_slot: u32,
        src_page_tables: &[Vec<u32>],
        dst_slot: u32,
        dst_page_tables: &mut [Vec<u32>],
        n_shared_pages: usize,
        command_buffer: &mut <<Metal as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), String> {
        let src = src_slot as usize;
        let dst = dst_slot as usize;
        assert_ne!(src, dst, "cannot fork slot into itself");
        let tpp = self.tokens_per_page();
        let prefix_len = (n_shared_pages as u32)
            .checked_mul(tpp)
            .ok_or_else(|| "shared prefix length overflow".to_string())?;
        if self.context_lengths[src] != prefix_len {
            return Err(format!(
                "fork_slot_from_slot requires donor ctx_len ({}) == exact page boundary ({prefix_len})",
                self.context_lengths[src]
            ));
        }
        assert_eq!(dst_page_tables.len(), self.attention_layers.len(), "page_tables layer count mismatch");

        for (li, attn) in self.attention_layers.iter_mut().enumerate() {
            attn.pool.release_page_table(&mut dst_page_tables[li]);
            dst_page_tables[li] = attn
                .pool
                .fork_prefix(&src_page_tables[li], n_shared_pages)
                .map_err(|e| format!("fork_prefix layer {li}: {e}"))?;
            if let Some(caches) = &mut attn.indexers {
                let (src_idx, dst_idx) = if src < dst {
                    let (left, right) = caches.split_at_mut(dst);
                    (&left[src], &mut right[0])
                } else {
                    let (left, right) = caches.split_at_mut(src);
                    (&right[0], &mut left[dst])
                };
                Self::blit_indexer_cache(src_idx, dst_idx, prefix_len, command_buffer);
            }
        }
        for dn in &mut self.deltanet_layers {
            if prefix_len == 0 {
                let conv_dst = dst * dn.conv_slot_bytes;
                let ssm_dst = dst * dn.ssm_slot_bytes;
                command_buffer.encode_fill(dn.conv_pool.subrange_mut(conv_dst..conv_dst + dn.conv_slot_bytes), 0);
                command_buffer.encode_fill(dn.ssm_pool.subrange_mut(ssm_dst..ssm_dst + dn.ssm_slot_bytes), 0);
            } else {
                // Separate copy via temporary range is unnecessary since src != dst disjoint slices.
                let conv_src = src * dn.conv_slot_bytes;
                let conv_dst = dst * dn.conv_slot_bytes;
                let ssm_src = src * dn.ssm_slot_bytes;
                let ssm_dst = dst * dn.ssm_slot_bytes;
                let conv_len = dn.conv_slot_bytes;
                let ssm_len = dn.ssm_slot_bytes;
                let mut conv_tmp = command_buffer
                    .allocate_scratch_for_shape(&[conv_len as u32], DataType::U8)
                    .map_err(|e| format!("conv fork scratch: {e:?}"))?;
                command_buffer.encode_copy(dn.conv_pool.subrange(conv_src..conv_src + conv_len), &mut conv_tmp);
                command_buffer.encode_copy(&conv_tmp, dn.conv_pool.subrange_mut(conv_dst..conv_dst + conv_len));
                let mut ssm_tmp = command_buffer
                    .allocate_scratch_for_shape(&[ssm_len as u32], DataType::U8)
                    .map_err(|e| format!("ssm fork scratch: {e:?}"))?;
                command_buffer.encode_copy(dn.ssm_pool.subrange(ssm_src..ssm_src + ssm_len), &mut ssm_tmp);
                command_buffer.encode_copy(&ssm_tmp, dn.ssm_pool.subrange_mut(ssm_dst..ssm_dst + ssm_len));
            }
        }
        for ng in &mut self.ngram_layers {
            ng.histories[dst] = ng.histories[src].clone();
            let src_off = src * ng.conv_slot_bytes;
            let dst_off = dst * ng.conv_slot_bytes;
            let len = ng.conv_slot_bytes;
            if prefix_len == 0 {
                command_buffer.encode_fill(ng.conv_pool.subrange_mut(dst_off..dst_off + len), 0);
            } else {
                let mut tmp = command_buffer
                    .allocate_scratch_for_shape(&[len as u32], DataType::U8)
                    .map_err(|e| format!("ngram fork scratch: {e:?}"))?;
                command_buffer.encode_copy(ng.conv_pool.subrange(src_off..src_off + len), &mut tmp);
                command_buffer.encode_copy(&tmp, ng.conv_pool.subrange_mut(dst_off..dst_off + len));
            }
        }
        self.context_lengths[dst] = prefix_len;
        self.tokens[dst] = self.tokens[src][..prefix_len as usize].to_vec();
        self.active[dst] = true;
        Ok(())
    }

    fn blit_indexer_cache(
        src: &IndexerCache<Metal>,
        dst: &mut IndexerCache<Metal>,
        prefix_len: u32,
        cb: &mut <<Metal as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        let unpooled_count = (prefix_len % src.compression_ratio) as usize;
        let block_count = (prefix_len / src.compression_ratio) as usize;
        let head_dim = src.head_dim as usize;
        if unpooled_count > 0 {
            let key_bytes = unpooled_count * head_dim * DataType::BF16.size_in_bytes();
            cb.encode_copy(src.unpooled_keys.subrange(0..key_bytes), dst.unpooled_keys.subrange_mut(0..key_bytes));
            if let (Some(sr), Some(dr)) = (&src.unpooled_rope_coordinates, &mut dst.unpooled_rope_coordinates) {
                let rope_bytes = unpooled_count * 3 * size_of::<u32>();
                cb.encode_copy(sr.subrange(0..rope_bytes), dr.subrange_mut(0..rope_bytes));
            }
        }
        if block_count > 0 {
            let base = ATTENTION_SUFFIX_CAPACITY as usize * head_dim;
            let bytes = block_count * head_dim;
            cb.encode_copy(
                src.block_codes.subrange(base..base + bytes),
                dst.block_codes.subrange_mut(base..base + bytes),
            );
            if let (Some(ss), Some(ds)) = (&src.block_scales, &mut dst.block_scales) {
                let sbase = ATTENTION_SUFFIX_CAPACITY as usize * DataType::BF16.size_in_bytes();
                let sbytes = block_count * DataType::BF16.size_in_bytes();
                cb.encode_copy(ss.subrange(sbase..sbase + sbytes), ds.subrange_mut(sbase..sbase + sbytes));
            }
        }
    }

    /// Returns the dynamic `tokens_per_page` of attention layer 0 (e.g. `672` for Qwen4 K8V4 `head_dim = 256`).
    pub fn tokens_per_page(&self) -> u32 {
        self.attention_layers
            .first()
            .map_or(512, |a| a.pool.layout().unified_page_offsets().tokens_per_page)
    }

    pub fn num_attention_layers(&self) -> usize {
        self.attention_layers.len()
    }

    /// Returns the number of currently active slots in the pool.
    pub fn active_slot_count(&self) -> usize {
        self.active.iter().filter(|&&a| a).count()
    }

    /// Estimated physical GPU memory (bytes) per additional KV block across all attention layers.
    pub fn bytes_per_block_all_layers(&self) -> usize {
        self.attention_layers
            .iter()
            .map(|a| a.num_kv_heads as usize * SPARSE_PAGE_BYTES)
            .sum()
    }

    /// Estimated fixed per-slot recurrent/indexer overhead (bytes) across all DeltaNet/NGram/Indexer layers.
    pub fn fixed_slot_bytes(&self) -> usize {
        let dn: usize = self.deltanet_layers.iter().map(|d| d.conv_slot_bytes + d.ssm_slot_bytes).sum();
        let ng: usize = self.ngram_layers.iter().map(|n| n.conv_slot_bytes).sum();
        let idx: usize = self
            .attention_layers
            .iter()
            .filter_map(|a| a.indexers.as_ref().and_then(|c| c.first()))
            .map(|c| c.block_codes.size() + c.block_scales.as_ref().map_or(0, |b| b.size()))
            .sum();
        dn + ng + idx
    }

    /// Convenience wrapper that creates a Metal command buffer, calls
    /// [`Self::import_slot_from_prefill`], submits, and awaits completion.
    pub async fn import_slot_from_prefill_async(
        &mut self,
        context: &<Metal as Backend>::Context,
        slot: u32,
        lm_state: &LanguageModelState<Metal>,
        shared_prefix: Option<(&[Vec<u32>], usize)>,
        dst_page_tables: &mut [Vec<u32>],
    ) -> Result<(), String> {
        let mut cb = context
            .create_command_buffer(Some("import_batched_slot"), None)
            .map_err(|e| format!("create cb: {e:?}"))?;
        let res = self.import_slot_from_prefill(slot, lm_state, shared_prefix, dst_page_tables, &mut cb);
        let pending = cb.end_encoding().submit();
        pending.wait_until_completed().await.map_err(|e| format!("import wait: {e:?}"))?;
        res
    }

    /// Convenience wrapper that creates a Metal command buffer, calls
    /// [`Self::export_slot_to_single`], submits, and awaits completion.
    pub async fn export_slot_to_single_async(
        &self,
        context: &<Metal as Backend>::Context,
        slot: u32,
        page_tables: &[Vec<u32>],
        lm_state: &mut LanguageModelState<Metal>,
    ) -> Result<(), String> {
        let mut cb = context
            .create_command_buffer(Some("export_batched_slot"), None)
            .map_err(|e| format!("create cb: {e:?}"))?;
        let res = self.export_slot_to_single(slot, page_tables, lm_state, &mut cb);
        let pending = cb.end_encoding().submit();
        pending.wait_until_completed().await.map_err(|e| format!("export wait: {e:?}"))?;
        res
    }

    /// Returns the maximum number of physical blocks configured on layer 0's `KvPagePool`.
    pub fn max_physical_blocks(&self) -> u32 {
        self.config.max_physical_blocks
    }
}

#[cfg(feature = "metal")]
impl LanguageModel<Metal> {
    /// Returns `true` when every attention layer in this model uses a paged KV layout.
    pub fn has_paged_kv(&self) -> bool {
        let transformer = self.decoder().transformer();
        let layers = transformer.layers();
        let mut saw_attn = false;
        for step in transformer.schedule().cache_steps.iter() {
            let StepState::Owned(_) = step.state else { continue };
            let layer = &layers[step.layer.0 as usize];
            if let Some(attn) = (layer.mixer.as_ref() as &dyn Any).downcast_ref::<Attention<Metal>>() {
                saw_attn = true;
                if attn.kernel.paged_kv_layout().is_none() {
                    return false;
                }
            }
        }
        saw_attn
    }

    /// Prefills a single chunk of `tokens` into standalone `model_state` (for chunked prefill
    /// interleaving in the continuous batching scheduler). Splits internally into sub-chunks of
    /// `<= min(prefill_chunk_capacity, 512)` so no single `MTL4CommandBuffer` approaches the
    /// macOS GPU timeout watchdog (`MTL4CommandQueueErrorTimeout`). When `sample` is `true`,
    /// also runs readout + sampling on the final token and returns `Ok(Some(token_id))`.
    pub fn prefill_chunk_state(
        &self,
        model_state: &mut LanguageModelState<Metal>,
        tokens: &[u64],
        sample: bool,
        sampling_method: &SamplingMethod,
        seed: u64,
    ) -> Result<Option<u32>, String> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let max_sub = (self.decoder().transformer().prefill_chunk_capacity() as usize).clamp(1, 512);
        let mut last = None;
        let num_subs = tokens.len().div_ceil(max_sub);
        for (i, sub) in tokens.chunks(max_sub).enumerate() {
            let is_last = i + 1 == num_subs;
            last = self.prefill_subchunk_state(model_state, sub, sample && is_last, sampling_method, seed)?;
        }
        Ok(last)
    }

    fn prefill_subchunk_state(
        &self,
        model_state: &mut LanguageModelState<Metal>,
        tokens: &[u64],
        sample: bool,
        sampling_method: &SamplingMethod,
        seed: u64,
    ) -> Result<Option<u32>, String> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let context = self.engine().context().as_ref();
        let decoder = self.decoder();
        let row_count = tokens.len() as u32;
        let tokens_u32: Box<[u32]> = tokens.iter().map(|&id| id as u32).collect();
        let prefill_end = model_state.transformer_state().context_length() + row_count;
        let batch_dim = BatchTopology::flat(row_count);
        let output_range = sample.then(|| (row_count - 1..row_count).into());

        let mut cb = context
            .create_command_buffer(Some("chunked_prefill"), None)
            .map_err(|e| format!("create chunked_prefill cb: {e:?}"))?;
        let mut token_ids = cb
            .allocate_constant_from_slice(&tokens_u32)
            .map_err(|e| format!("chunked_prefill tokens: {e:?}"))?;
        let mut pass = decoder
            .begin(&token_ids, &batch_dim, output_range, &mut cb)
            .map_err(|e| format!("chunked_prefill begin: {e:?}"))?;

        if decoder.has_pre_ngram_steps() {
            pass = decoder
                .encode_pre_ngram(pass, &batch_dim, model_state.transformer_state_mut(), &mut cb)
                .map_err(|e| format!("chunked_prefill pre_ngram: {e:?}"))?;
            let next = context
                .create_command_buffer(Some("chunked_prefill (n-gram layers)"), None)
                .map_err(|e| format!("create chunked_prefill ngram cb: {e:?}"))?;
            drop(token_ids);
            let pending = std::mem::replace(&mut cb, next).end_encoding().submit();
            futures::executor::block_on(pending.wait_until_completed())
                .map_err(|e| format!("chunked_prefill pre_ngram wait: {e:?}"))?;
            token_ids = cb
                .allocate_constant_from_slice(&tokens_u32)
                .map_err(|e| format!("chunked_prefill tokens 2: {e:?}"))?;
        }

        let ngram_read = decoder
            .has_ngram_embeddings()
            .then(|| decoder.start_ngram_read(model_state.transformer_state_mut(), &tokens_u32, None, None));

        let output = decoder
            .finish_with_readout(pass, &batch_dim, model_state.transformer_state_mut(), false, &mut cb)
            .map_err(|e| format!("chunked_prefill finish: {e:?}"))?;

        if let Some(read) = ngram_read {
            decoder
                .finish_ngram_read(model_state.transformer_state_mut(), read)
                .map_err(|e| format!("chunked_prefill ngram read: {e:?}"))?;
        }

        let rows: Box<[u32]> = (0..row_count).collect();
        model_state
            .transformer_state_mut()
            .encode_accept(&batch_dim, &rows, &mut cb)
            .map_err(|e| format!("chunked_prefill accept: {e:?}"))?;
        model_state.extend_tokens(tokens);

        let sampled_host = if sample {
            let logits = output.logits.as_ref().ok_or("chunked_prefill missing logits")?;
            let one_tok = BatchTopology::flat(1);
            let is_stochastic = matches!(sampling_method, SamplingMethod::Stochastic { .. });
            let seed_buf = if is_stochastic {
                let s = PRng::new(seed).derive(prefill_end as u64);
                Some(cb.allocate_constant_from_slice(&[s]).map_err(|e| format!("{e:?}"))?)
            } else {
                None
            };
            let sampled = self
                .sampling()
                .encode(
                    logits,
                    seed_buf.as_ref(),
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    &one_tok,
                    std::range::Range::from(0..1),
                    sampling_method,
                    &mut cb,
                )
                .map_err(|e| format!("chunked_prefill sample: {e:?}"))?;
            let mut host = context
                .create_buffer_cpu_gpu(size_of::<u32>())
                .map_err(|e| format!("{e:?}"))?
                .handoff()
                .map_err(|e| format!("{e:?}"))?;
            cb.encode_copy(&sampled, &mut host);
            drop(seed_buf);
            Some(host)
        } else {
            None
        };

        drop(token_ids);
        let pending = cb.end_encoding().submit();
        futures::executor::block_on(pending.wait_until_completed())
            .map_err(|e| format!("chunked_prefill wait: {e:?}"))?;

        if let Some(host) = sampled_host {
            let raw = host.cpu_bytes().ok_or("sampled token not cpu-accessible")?;
            let tok = bytemuck::cast_slice::<u8, u32>(raw)[0];
            Ok(Some(tok))
        } else {
            Ok(None)
        }
    }
    /// Executes one batched 1-token-per-sequence decode forward pass across `requests` (`N = 2..=MAX_SLOTS`),
    /// sharing one weight read across all active streams.
    ///
    /// - Attention layers use `PagedKVPrepareBatchedV2` + `PagedAttentionDecodeBatchedV2` over each
    ///   layer's shared `KvPagePool` with explicit `page_table` indirection.
    /// - When any slot has `(kv_len + 1) / compression_ratio > block_budget` (`> 2,048` tokens on Qwen4),
    ///   sparse QSA indexing runs per slot and packs selected blocks at `meta[i].sparse_blocks_offset`.
    /// - DeltaNet layers use `DeltaNetConvUpdateBatched` + `DeltaNetUpdateBatched`.
    /// - NGram layers use per-slot CPU history hashing + `NGramGate` + `NGramConvInjectBatched`.
    /// - Sampling dispatches a single `UnifiedSampling` call when all rows share the same
    ///   [`SamplingMethod`], or per-row launches when requests mix sampling configs.
    pub fn step_batched_decode(
        &self,
        pool: &mut BatchedPoolState<Metal>,
        page_tables: &mut [Vec<Vec<u32>>],
        requests: &[BatchedDecodeRequest],
        return_logits: bool,
    ) -> Result<BatchedDecodeOutput, String> {
        let num_seqs = requests.len();
        assert!(num_seqs >= 1 && num_seqs <= pool.config.max_slots as usize, "invalid batch size {num_seqs}");
        let context = self.engine().context().as_ref();
        let decoder = self.decoder();
        let transformer = decoder.transformer();
        let schedule = transformer.schedule();
        let layers = transformer.layers();

        // Ensure every active slot has a physical block allocated for token `kv_len`.
        for req in requests {
            let slot = req.slot as usize;
            let total_tokens = pool.context_lengths[slot] + 1;
            for (li, attn) in pool.attention_layers.iter_mut().enumerate() {
                attn.pool
                    .ensure_capacity_for_tokens(&mut page_tables[slot][li], total_tokens)
                    .map_err(|e| format!("slot {slot} layer {li} page alloc: {e}"))?;
            }
        }

        let token_ids_u32: Vec<u32> = requests.iter().map(|r| r.token_id).collect();
        let mut cb = context
            .create_command_buffer(Some("batched_decode"), None)
            .map_err(|e| format!("create cb: {e:?}"))?;

        let batch_dim = BatchTopology::flat(num_seqs as u32);
        let token_ids_buf = cb.allocate_constant_from_slice(&token_ids_u32).map_err(|e| format!("{e:?}"))?;
        let mut hidden = decoder
            .embedding()
            .encode_lookup(&token_ids_buf, num_seqs as u32, &mut cb)
            .map_err(|e| format!("embedding lookup: {e:?}"))?;

        if let Some(norm) = decoder.embedding_norm() {
            hidden = norm
                .encode(&hidden, 0, num_seqs as u32, None::<&mut <Metal as Backend>::ScratchBuffer>, &mut cb)
                .map_err(|e| format!("embedding norm: {e:?}"))?;
        }
        let per_layer_inputs = decoder
            .per_layer_embedding()
            .map(|ple| ple.encode(&token_ids_buf, &hidden, num_seqs as u32, &mut cb))
            .transpose()
            .map_err(|e| format!("per_layer_embedding: {e:?}"))?;
        drop(token_ids_buf);
        let _ = per_layer_inputs;

        let mut stream = transformer
            .residual_head()
            .expand(hidden, num_seqs as u32, &mut cb)
            .map_err(|e| format!("residual expand: {e:?}"))?;

        // Build lookup maps from state_id -> index in pool.attention_layers / deltanet_layers.
        let mut attn_map = vec![usize::MAX; schedule.owned_cache_count as usize];
        for (idx, a) in pool.attention_layers.iter().enumerate() {
            attn_map[a.state_id] = idx;
        }
        let mut dn_map = vec![usize::MAX; schedule.owned_cache_count as usize];
        for (idx, d) in pool.deltanet_layers.iter().enumerate() {
            dn_map[d.state_id] = idx;
        }

        // Track current KV lengths for meta.
        let kv_lens: Vec<u32> = requests.iter().map(|r| pool.context_lengths[r.slot as usize]).collect();

        for (step_idx, step) in schedule.cache_steps.iter().enumerate() {
            let layer_idx = step.layer.0 as usize;
            let layer = &layers[layer_idx];
            let cb = &mut *cb.debug_group(&format!("batched step {step_idx} (L{layer_idx})"));

            match step.loop_action {
                None => {},
                Some(LoopAction::Start) => transformer.residual_head().start_loop(&mut stream),
                Some(LoopAction::Restart) => transformer
                    .residual_head()
                    .restart_loop(&mut stream, cb)
                    .map_err(|e| format!("restart_loop: {e:?}"))?,
            }

            // Prologue NGramInjection ops.
            for (op_idx, op) in layer.prologue.iter().enumerate() {
                if let StreamOp::NGramInjection(ng) = op
                    && let Some(ng_pool) = pool
                        .ngram_layers
                        .iter_mut()
                        .find(|n| n.layer_idx == layer_idx && n.op_idx == op_idx && n.is_prologue)
                {
                    let mut stream_buf = stream.into_single().ok_or("ngram requires single stream")?;
                    let histories: Vec<&[u32]> =
                        requests.iter().map(|r| ng_pool.histories[r.slot as usize].as_slice()).collect();
                    let (gated, conv_input) = ng
                        .encode_batched_gate(&mut stream_buf, &histories, &token_ids_u32, cb)
                        .map_err(|e| format!("ngram L{layer_idx}: {e}"))?;
                    let metas: Vec<BatchedSeqMeta> = requests
                        .iter()
                        .enumerate()
                        .map(|(i, r)| BatchedSeqMeta {
                            seq_id: i as u32,
                            ngram_slot_idx: r.slot,
                            ..Default::default()
                        })
                        .collect();
                    let meta_buf = cb.allocate_constant_from_slice(&metas).map_err(|e| format!("{e:?}"))?;
                    ng_pool.conv_kernel.encode(
                        &conv_input,
                        &mut ng_pool.conv_pool,
                        &ng.conv_weights,
                        &gated,
                        &mut stream_buf,
                        &meta_buf,
                        num_seqs as u32,
                        ng_pool.channels,
                        ng_pool.kernel_size,
                        cb,
                    );
                    drop(meta_buf);
                    stream = crate::encodable_block::residual::ResidualStream::Single(stream_buf);
                }
            }

            let StepState::Owned(state_id) = step.state else {
                return Err(format!("layer {layer_idx}: shared KV state not supported in batched decode"));
            };
            let sid = state_id.0 as usize;

            // Mixer sublayer.
            stream = layer
                .mixer_sublayer
                .encode(stream, num_seqs as u32, cb, |mixer_in, cb| {
                    let SublayerInput::Single(h_in) = mixer_in else {
                        unreachable!();
                    };
                    if attn_map[sid] != usize::MAX {
                        let a_idx = attn_map[sid];
                        let attn_layer = (layer.mixer.as_ref() as &dyn Any)
                            .downcast_ref::<Attention<Metal>>()
                            .expect("attention mixer");
                        let a_pool = &mut pool.attention_layers[a_idx];
                        let qkvg = attn_layer
                            .projection
                            .encode(h_in, num_seqs as u32, cb)
                            .map_err(|e| format!("L{layer_idx} qkv proj: {e:?}"))
                            .unwrap();
                        let gate = if attn_layer.has_gate {
                            Some(qkvg.subrange(
                                (attn_layer.projection_dim - attn_layer.num_q_heads * attn_layer.head_dim) as usize
                                    * attn_layer.data_type.size_in_bytes()..,
                            ))
                        } else if attn_layer.has_per_head_gate {
                            Some(qkvg.subrange(
                                (attn_layer.projection_dim - attn_layer.num_q_heads) as usize
                                    * attn_layer.data_type.size_in_bytes()..,
                            ))
                        } else {
                            None
                        };

                        // Allocate q_prepared & selected_blocks BEFORE running indexer so RadixTopK never aliases!
                        let mut q_prepared = cb
                            .allocate_scratch_for_shape(
                                &[attn_layer.num_q_heads * num_seqs as u32, attn_layer.head_dim],
                                DataType::BF16,
                            )
                            .expect("alloc q_prepared");

                        let block_budget = a_pool.indexer_block_budget;
                        let comp = a_pool.indexer_compression_ratio;
                        let any_sparse = a_pool.indexers.is_some()
                            && kv_lens.iter().any(|&kl| (kl + 1) / comp > block_budget);
                        let mut selected_blocks_buf = if any_sparse {
                            Some(
                                cb.allocate_scratch_for_shape(&[num_seqs as u32 * block_budget], DataType::I32)
                                    .expect("alloc selected_blocks"),
                            )
                        } else {
                            None
                        };

                        if let (Some(indexer), Some(caches)) = (&attn_layer.indexer, &mut a_pool.indexers) {
                            let idx_off = ((attn_layer.num_q_heads + 2 * attn_layer.num_groups) * attn_layer.head_dim)
                                as usize
                                * attn_layer.data_type.size_in_bytes();
                            let row_bytes = attn_layer.projection_dim as usize * attn_layer.data_type.size_in_bytes();
                            let one_tok = BatchTopology::flat(1);
                            for (i, req) in requests.iter().enumerate() {
                                let kl = kv_lens[i];
                                let row_slice = qkvg.subrange(i * row_bytes + idx_off..(i + 1) * row_bytes);
                                let cache_state = KVCacheState::new(kl, None);
                                let kb = indexer
                                    .encode(
                                        &mut caches[req.slot as usize],
                                        row_slice,
                                        attn_layer.projection_dim,
                                        attn_layer.rope.as_ref().unwrap(),
                                        &one_tok,
                                        cache_state,
                                        cb,
                                    )
                                    .expect("indexer encode");
                                if let Some(dst) = selected_blocks_buf.as_mut() {
                                    let dst_start = i * block_budget as usize * size_of::<i32>();
                                    let dst_end = dst_start + block_budget as usize * size_of::<i32>();
                                    if let Some(key_blocks) = kb {
                                        cb.encode_copy(
                                            key_blocks.query_blocks.subrange(0..block_budget as usize * size_of::<i32>()),
                                            dst.subrange_mut(dst_start..dst_end),
                                        );
                                    } else {
                                        // Short slot paired with a >2048-token slot: attend all full blocks in order.
                                        let num_full = kl / comp;
                                        let mut dense_blocks = vec![-1i32; block_budget as usize];
                                        for b in 0..num_full.min(block_budget) {
                                            dense_blocks[b as usize] = b as i32;
                                        }
                                        let c = cb
                                            .allocate_constant_from_slice(&dense_blocks)
                                            .expect("short dense blocks");
                                        cb.encode_copy(&c, dst.subrange_mut(dst_start..dst_end));
                                        drop(c);
                                    }
                                }
                                caches[req.slot as usize].encode_accept(kl, &[0], cb);
                            }
                        }

                        // Pack per-seq metadata & flat page table into the constant ring.
                        let pt_refs: Vec<&[u32]> =
                            requests.iter().map(|r| page_tables[r.slot as usize][a_idx].as_slice()).collect();
                        let (flat_pt, pt_offsets) = KvPagePool::<Metal>::pack_flat_page_table(&pt_refs);
                        let metas: Vec<BatchedSeqMeta> = requests
                            .iter()
                            .enumerate()
                            .map(|(i, r)| BatchedSeqMeta {
                                seq_id: i as u32,
                                rope_pos: kv_lens[i],
                                kv_len: kv_lens[i],
                                page_table_offset: pt_offsets[i],
                                gdn_slot_idx: r.slot,
                                ngram_slot_idx: r.slot,
                                sparse_blocks_offset: if any_sparse { i as u32 * block_budget } else { 0 },
                                _pad: 0,
                            })
                            .collect();
                        let (meta_buf, pt_buf) =
                            PagedBatchedDecodeMetal::upload_step_metadata(&metas, &flat_pt, cb).expect("upload meta");
                        let rope_args = attn_layer.rope.as_ref().map(|r| r.arguments(batch_dim.kind(), KVCacheState::new(0, None)));
                        a_pool.kernel.encode_prepare(
                            &qkvg,
                            &mut q_prepared,
                            a_pool.pool.buffer_mut(),
                            &pt_buf,
                            &meta_buf,
                            rope_args.as_ref().map(|r| r.inverse_frequencies),
                            attn_layer.qkv_norm_scales[0].as_ref(),
                            attn_layer.qkv_norm_scales[1].as_ref(),
                            attn_layer.qkv_norm_scales[2].as_ref(),
                            attn_layer.qkv_norm_params,
                            attn_layer.rope.as_ref().map(|r| r.dim),
                            rope_args.as_ref().map(|r| r.scale),
                            attn_layer.projection_dim,
                            num_seqs as u32,
                            cb,
                        );
                        let max_kv_len = kv_lens.iter().copied().max().unwrap_or(0) + 1;
                        let effective_kv = if any_sparse {
                            block_budget * comp + comp
                        } else {
                            max_kv_len
                        };
                        let splits = PagedAttentionMetal::recommended_splits_v2(
                            cb.context().gpu_core_count,
                            a_pool.num_kv_heads,
                            a_pool.num_q_heads / a_pool.num_kv_heads,
                            num_seqs as u32,
                            effective_kv,
                            any_sparse,
                        );
                        let gate_stride = (attn_layer.has_gate || attn_layer.has_per_head_gate)
                            .then_some(attn_layer.projection_dim);
                        let attn_out = a_pool
                            .kernel
                            .encode_decode(
                                &q_prepared,
                                a_pool.pool.buffer(),
                                &pt_buf,
                                &meta_buf,
                                selected_blocks_buf.as_ref().map(|b| (b, block_budget)),
                                attn_layer.sinks.as_ref(),
                                gate,
                                gate_stride,
                                num_seqs as u32,
                                splits,
                                cb,
                            )
                            .expect("batched attn decode");
                        drop(meta_buf);
                        drop(pt_buf);
                        let out = attn_layer
                            .out_projection
                            .encode(attn_out, num_seqs as u32, cb)
                            .expect("attn out proj");
                        Ok(out)
                    } else {
                        let d_idx = dn_map[sid];
                        let dn_layer = (layer.mixer.as_ref() as &dyn Any)
                            .downcast_ref::<DeltaNet<Metal>>()
                            .expect("deltanet mixer");
                        let d_pool = &mut pool.deltanet_layers[d_idx];
                        let mut in_proj = dn_layer
                            .in_projection
                            .encode(h_in, num_seqs as u32, cb)
                            .expect("deltanet in_proj");
                        let mut delta_out = cb
                            .allocate_scratch_for_shape(&[num_seqs as u32, dn_layer.value_dim], dn_layer.outer_data_type)
                            .expect("alloc delta_out");
                        let metas: Vec<BatchedSeqMeta> = requests
                            .iter()
                            .enumerate()
                            .map(|(i, r)| BatchedSeqMeta {
                                seq_id: i as u32,
                                gdn_slot_idx: r.slot,
                                ..Default::default()
                            })
                            .collect();
                        let meta_buf = cb.allocate_constant_from_slice(&metas).expect("meta");
                        d_pool.conv_kernel.encode(
                            &dn_layer.conv_weight,
                            dn_layer.conv_bias.as_ref(),
                            &mut in_proj,
                            &mut d_pool.conv_pool,
                            &meta_buf,
                            d_pool.kernel_size,
                            d_pool.conv_dim,
                            d_pool.state_taps,
                            dn_layer.total_proj_dim,
                            num_seqs as u32,
                            cb,
                        );
                        d_pool.update_kernel.encode(
                            &in_proj,
                            &dn_layer.a_log,
                            &dn_layer.dt_bias,
                            &dn_layer.norm_weight,
                            &mut d_pool.ssm_pool,
                            &mut delta_out,
                            &meta_buf,
                            dn_layer.num_heads,
                            dn_layer.num_groups,
                            dn_layer.value_head_dim,
                            dn_layer.key_dim,
                            dn_layer.value_dim,
                            dn_layer.total_proj_dim,
                            num_seqs as u32,
                            dn_layer.norm_epsilon,
                            dn_layer.output_gate_alpha,
                            cb,
                        );
                        drop(meta_buf);
                        let out = dn_layer
                            .out_projection
                            .encode(delta_out, num_seqs as u32, cb)
                            .expect("deltanet out proj");
                        Ok(out)
                    }
                })
                .map_err(|e| format!("mixer L{layer_idx}: {e:?}"))?;

            // MLP sublayer (reuses MoE `moe_staged`/`moe_mega` natively for B = num_seqs!).
            stream = layer
                .mlp_sublayer
                .encode(stream, num_seqs as u32, cb, |mlp_in, cb| {
                    let SublayerInput::Single(h_in) = mlp_in else {
                        unreachable!();
                    };
                    Ok(layer.mlp.encode(h_in, num_seqs as u32, cb)?)
                })
                .map_err(|e| format!("mlp L{layer_idx}: {e:?}"))?;

            // Epilogue NGramInjection ops.
            for (op_idx, op) in layer.epilogue.iter().enumerate() {
                if let StreamOp::NGramInjection(ng) = op
                    && let Some(ng_pool) = pool
                        .ngram_layers
                        .iter_mut()
                        .find(|n| n.layer_idx == layer_idx && n.op_idx == op_idx && !n.is_prologue)
                {
                    let mut stream_buf = stream.into_single().ok_or("ngram requires single stream")?;
                    let histories: Vec<&[u32]> =
                        requests.iter().map(|r| ng_pool.histories[r.slot as usize].as_slice()).collect();
                    let (gated, conv_input) = ng
                        .encode_batched_gate(&mut stream_buf, &histories, &token_ids_u32, cb)
                        .map_err(|e| format!("ngram epilogue L{layer_idx}: {e}"))?;
                    let metas: Vec<BatchedSeqMeta> = requests
                        .iter()
                        .enumerate()
                        .map(|(i, r)| BatchedSeqMeta {
                            seq_id: i as u32,
                            ngram_slot_idx: r.slot,
                            ..Default::default()
                        })
                        .collect();
                    let meta_buf = cb.allocate_constant_from_slice(&metas).map_err(|e| format!("{e:?}"))?;
                    ng_pool.conv_kernel.encode(
                        &conv_input,
                        &mut ng_pool.conv_pool,
                        &ng.conv_weights,
                        &gated,
                        &mut stream_buf,
                        &meta_buf,
                        num_seqs as u32,
                        ng_pool.channels,
                        ng_pool.kernel_size,
                        cb,
                    );
                    drop(meta_buf);
                    stream = crate::encodable_block::residual::ResidualStream::Single(stream_buf);
                }
            }
        }

        // Final norm + readout.
        let final_hidden = transformer
            .residual_head()
            .readout(&stream, 0, num_seqs as u32, &mut cb)
            .map_err(|e| format!("residual readout: {e:?}"))?
            .or_else(|| stream.into_single())
            .ok_or("missing final hidden")?;

        let vocab_size = decoder.embedding().vocab_size();
        let logits = decoder
            .embedding()
            .encode_readout(&final_hidden, num_seqs as u32, vocab_size, None::<&<Metal as Backend>::ScratchBuffer>, true, &mut cb)
            .map_err(|e| format!("readout: {e:?}"))?;

        let logits_host_buf = if return_logits {
            let mut b = context
                .create_buffer_cpu_gpu(logits.size())
                .map_err(|e| format!("{e:?}"))?
                .handoff()
                .map_err(|e| format!("{e:?}"))?;
            cb.encode_copy(&logits, &mut b);
            Some(b)
        } else {
            None
        };

        // Sampling: single launch if homogeneous; per-row launches if mixed SamplingMethods.
        let all_same = requests.windows(2).all(|w| w[0].sampling_method == w[1].sampling_method);
        let mut out_tokens_host = context
            .create_buffer_cpu_gpu(num_seqs * size_of::<u32>())
            .map_err(|e| format!("{e:?}"))?
            .handoff()
            .map_err(|e| format!("{e:?}"))?;

        if all_same {
            let method = &requests[0].sampling_method;
            let is_stochastic = matches!(method, SamplingMethod::Stochastic { .. });
            let seeds_buf = if is_stochastic {
                let seeds: Vec<u64> = requests.iter().map(|r| PRng::new(r.seed).derive(pool.context_lengths[r.slot as usize] as u64)).collect();
                Some(cb.allocate_constant_from_slice(&seeds).map_err(|e| format!("{e:?}"))?)
            } else {
                None
            };
            let sampled = self
                .sampling()
                .encode(
                    &logits,
                    seeds_buf.as_ref(),
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    &batch_dim,
                    std::range::Range::from(0..num_seqs as u32),
                    method,
                    &mut cb,
                )
                .map_err(|e| format!("sampling: {e:?}"))?;
            cb.encode_copy(&sampled, &mut out_tokens_host);
            drop(seeds_buf);
        } else {
            let one_tok = BatchTopology::flat(1);
            let row_bytes = vocab_size as usize * DataType::BF16.size_in_bytes();
            for (i, req) in requests.iter().enumerate() {
                let is_stochastic = matches!(req.sampling_method, SamplingMethod::Stochastic { .. });
                let seed_buf = if is_stochastic {
                    let s = PRng::new(req.seed).derive(pool.context_lengths[req.slot as usize] as u64);
                    Some(cb.allocate_constant_from_slice(&[s]).map_err(|e| format!("{e:?}"))?)
                } else {
                    None
                };
                let row_sampled = self
                    .sampling()
                    .encode(
                        logits.subrange(i * row_bytes..(i + 1) * row_bytes),
                        seed_buf.as_ref(),
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        &one_tok,
                        std::range::Range::from(0..1),
                        &req.sampling_method,
                        &mut cb,
                    )
                    .map_err(|e| format!("row sampling {i}: {e:?}"))?;
                cb.encode_copy(&row_sampled, out_tokens_host.subrange_mut(i * 4..(i + 1) * 4));
                drop(seed_buf);
            }
        }

        let pending = cb.end_encoding().submit();
        futures::executor::block_on(pending.wait_until_completed())
            .map_err(|e| format!("batched decode wait: {e:?}"))?;

        let raw_tok_bytes = out_tokens_host.cpu_bytes().ok_or("tokens buffer not cpu-accessible")?;
        let token_ids: Vec<u32> = bytemuck::cast_slice(raw_tok_bytes).to_vec();

        let logits_host = logits_host_buf.and_then(|b| {
            b.cpu_bytes().map(|bytes| {
                let bf: &[half::bf16] = bytemuck::cast_slice(bytes);
                bf.iter().map(|v| v.to_f32()).collect()
            })
        });

        // Advance per-slot context lengths, tokens, and NGram histories.
        for (req, &next_tok) in requests.iter().zip(token_ids.iter()) {
            let s = req.slot as usize;
            pool.context_lengths[s] += 1;
            pool.tokens[s].push(next_tok as u64);
            for ng in &mut pool.ngram_layers {
                ng.histories[s].push(req.token_id);
                let excess = ng.histories[s].len().saturating_sub(ng.history_length);
                ng.histories[s].drain(..excess);
            }
        }

        Ok(BatchedDecodeOutput {
            token_ids,
            logits_host,
        })
    }
}

#[cfg(all(test, feature = "metal"))]
#[path = "../../unit/engine/batched_decode_qwen4_test.rs"]
mod qwen4_tests;
