//! Session-level coordinator bridging [`UnifiedRadixCache`], [`TieredCheckpointManager`],
//! and [`TransformerState`] for hybrid Attention + DeltaNet/ShortConv prefix sharing and
//! deterministic rewind/resumption.

use std::{collections::HashMap, sync::Arc, time::Instant};

use crate::{
    backends::common::{
        Backend, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
    },
    encodable_block::{
        dflash::DFlashState,
        mixer::{LayerStateSnapshot, attention::AttentionState},
        stream_op::ngram_injection::NGramSnapshot,
        transformer::TransformerState,
    },
    engine::{
        governor::MemoryGovernor,
        radix_cache::{
            CheckpointAnchorKind, CheckpointError, CheckpointId, CheckpointLayerSpec, CheckpointPolicy, CheckpointTier,
            TieredCheckpointConfig, TieredCheckpointManager, UnifiedRadixCache,
            disk::{
                self, DiskCheckpointHeader, DiskCheckpointWriter, DiskLayerMeta, DiskModelFingerprint, DiskNGramMeta,
                DiskSpeculatorMeta, hash_tokens,
            },
        },
    },
};

/// Metadata and lightweight non-recurrent snapshots associated with a captured hybrid checkpoint.
///
/// Recurrent layer tensors (`DeltaNet` / `ShortConv`) live in [`TieredCheckpointManager`]
/// (Tier 1 hot GPU slots or Tier 2 pageable host RAM), while Attention KV/Indexer metadata,
/// RoPE positions, and `NGramInjection` snapshots live here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridCheckpointRecord {
    pub checkpoint_id: CheckpointId,
    pub token_len: u32,
    pub rope_positions: Vec<u32>,
    pub layer_snapshots: Vec<LayerStateSnapshot>,
    pub stream_op_snapshots: Vec<Option<NGramSnapshot>>,
}

/// Plan and telemetry returned by [`HybridPrefixCoordinator::rewind_or_match`] and
/// [`HybridPrefixCoordinator::rewind_to_anchor_c0`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefixResumePlan {
    /// Total leading tokens matched in the radix tree.
    pub matched_tokens: usize,
    /// Prefix token length of the restored ancestor checkpoint (`0` if none).
    pub restored_checkpoint_len: usize,
    /// Token index at which forward replay must resume (`== restored_checkpoint_len`).
    pub replay_start: usize,
    /// Total physical sparse KV bytes reclaimed during rewind.
    pub reclaimed_sparse_bytes: usize,
    /// Wall-clock microseconds spent restoring/rewinding state.
    pub restore_elapsed_us: u64,
    /// `true` when the exact live-state continuation fast path skipped the GPU copy.
    pub live_fast_path: bool,
}

/// Telemetry emitted after rewinding a live session to pinned `Anchor C0` for episode compaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompactionReport {
    pub pre_compaction_tokens: u32,
    pub anchor_c0_tokens: usize,
    pub reclaimed_sparse_bytes: usize,
    pub rewind_elapsed_us: u64,
}

/// Builds the deterministic `SESSION_STATE.md` summarization prompt used to compact completed
/// coding episodes before rewinding Qwen4 back to `Anchor C0`.
pub fn build_session_state_compaction_prompt(episodes_text: &str) -> String {
    format!(
        "Summarize the completed coding episodes into a concise SESSION_STATE.md block covering:\n\
         - Modified files and key symbols\n\
         - Verified tests and exact results\n\
         - Open bugs, failing assertions, and next actions\n\n\
         Episodes:\n{episodes_text}"
    )
}

enum DiskStagedLayer<B: Backend> {
    Attention(crate::encodable_block::mixer::attention::state::DiskAttentionSnapshot<B>),
    Recurrent {
        conv: B::GlobalGpuBuffer,
        ssm: Option<B::GlobalGpuBuffer>,
    },
    Empty,
}

fn wait_pending_sync<B: Backend>(
    pending: <<B as Backend>::CommandBuffer as CommandBuffer>::Pending,
) -> Result<(), CheckpointError<B>>
where
    <<B as Backend>::CommandBuffer as CommandBuffer>::Pending: Send,
{
    std::thread::spawn(move || futures::executor::block_on(pending.wait_until_completed()))
        .join()
        .expect("radix disk GPU wait thread panicked")
        .map(|_| ())
        .map_err(CheckpointError::Backend)
}

/// Coordinates [`UnifiedRadixCache`], [`TieredCheckpointManager`], and [`TransformerState`]
/// across multi-turn coding sessions with mid-session retries and `Anchor C0` rewinds.
pub struct HybridPrefixCoordinator<B: Backend> {
    radix_cache: UnifiedRadixCache,
    checkpoints: Option<TieredCheckpointManager<B>>,
    policy: CheckpointPolicy,
    records: HashMap<CheckpointId, HybridCheckpointRecord>,
    anchor_c0_id: Option<CheckpointId>,
    last_frontier_id: Option<CheckpointId>,
    /// Checkpoint id that the live `TransformerState` currently matches verbatim.
    /// Set only immediately after capturing a checkpoint with `!state.has_unaccepted_suffix()`;
    /// cleared unconditionally on any mutation, rewind, reset, error, abort, or batch export/import.
    live_state_ckpt_id: Option<CheckpointId>,
    /// `DFlashState::context_length()` observed when `live_state_ckpt_id` was captured.
    live_state_spec_ctx_len: Option<u32>,
    branch_pending: bool,
    next_checkpoint_id: u64,
    tier2_max_bytes: usize,
    max_radix_nodes: usize,
    disk_writer: Option<DiskCheckpointWriter>,
    disk_fingerprint: Option<DiskModelFingerprint>,
    /// Counts actual `find_best_prefix_checkpoint()` directory scans performed.
    disk_scan_count: usize,
}

impl<B: Backend> HybridPrefixCoordinator<B> {
    /// Builds a [`HybridPrefixCoordinator`] by inspecting `state.states()` via
    /// [`MixerState::recurrent_byte_sizes`](crate::encodable_block::mixer::MixerState::recurrent_byte_sizes)
    /// to derive [`CheckpointLayerSpec`]s automatically.
    pub fn from_transformer_state(
        state: &TransformerState<B>,
        policy: CheckpointPolicy,
        config: TieredCheckpointConfig,
        governor: Arc<MemoryGovernor>,
        context: &B::Context,
    ) -> Result<Self, CheckpointError<B>> {
        let layer_specs: Vec<CheckpointLayerSpec> = state
            .states()
            .iter()
            .filter_map(|layer_state| {
                let (conv_bytes, ssm_bytes) = layer_state.recurrent_byte_sizes();
                (conv_bytes > 0).then_some(CheckpointLayerSpec {
                    primary_bytes: conv_bytes,
                    secondary_bytes: (ssm_bytes > 0).then_some(ssm_bytes),
                })
            })
            .collect();

        let tier2_max_bytes = config.tier2_max_bytes;
        let max_radix_nodes = config.max_radix_nodes;
        let governor_model_id = config.governor_model_id.clone();
        let checkpoints = if layer_specs.is_empty() {
            None
        } else {
            Some(TieredCheckpointManager::new(context.clone_arc(), governor, layer_specs, config)?)
        };

        let (disk_writer, disk_fingerprint) = if let Some(dir) = disk::radix_cache_dir() {
            let layer_kinds: Vec<String> = state
                .states()
                .iter()
                .map(|layer_state| {
                    if let Some(attn) = (layer_state.as_ref() as &dyn std::any::Any).downcast_ref::<AttentionState<B>>()
                    {
                        attn.disk_layer_kind()
                    } else {
                        let (conv_bytes, ssm_bytes) = layer_state.recurrent_byte_sizes();
                        if conv_bytes > 0 {
                            format!("recurrent:{conv_bytes}:{ssm_bytes}")
                        } else {
                            "empty".to_string()
                        }
                    }
                })
                .collect();
            let kv_layout = std::env::var("UZU_KV_LAYOUT").unwrap_or_else(|_| "int8_wht".to_string());
            let fp = DiskModelFingerprint {
                model_id: governor_model_id,
                kv_layout,
                num_layers: layer_kinds.len(),
                layer_kinds,
            };
            let writer = DiskCheckpointWriter::new(dir, disk::radix_cache_max_bytes());
            (Some(writer), Some(fp))
        } else {
            (None, None)
        };

        Ok(Self {
            radix_cache: UnifiedRadixCache::default(),
            checkpoints,
            policy,
            records: HashMap::new(),
            anchor_c0_id: None,
            last_frontier_id: None,
            live_state_ckpt_id: None,
            live_state_spec_ctx_len: None,
            branch_pending: false,
            next_checkpoint_id: 1,
            tier2_max_bytes,
            max_radix_nodes,
            disk_writer,
            disk_fingerprint,
            disk_scan_count: 0,
        })
    }

    /// Updates the model identifier stored in persistent disk checkpoint fingerprints.
    pub fn set_disk_model_id(
        &mut self,
        model_id: String,
    ) {
        if let Some(fp) = &mut self.disk_fingerprint {
            fp.model_id = model_id;
        }
    }

    /// Flushes any queued background disk checkpoint writes.
    pub fn flush_disk_writes(&self) {
        if let Some(writer) = &self.disk_writer {
            writer.flush();
        }
    }

    /// Snapshots active KV + recurrent state to staging buffers and enqueues an atomic async disk write.
    /// No-op when `UZU_RADIX_CACHE_DIR` is unset, `tokens.len() < 512`, or an unaccepted suffix exists.
    pub fn persist_state_to_disk(
        &self,
        tokens: &[u64],
        state: &TransformerState<B>,
        context: &B::Context,
    ) -> Result<bool, CheckpointError<B>> {
        self.persist_state_to_disk_with_speculator(tokens, state, None, context)
    }

    /// Same as [`Self::persist_state_to_disk`], also persisting optional `DFlashState` draft KV buffers.
    pub fn persist_state_to_disk_with_speculator(
        &self,
        tokens: &[u64],
        state: &TransformerState<B>,
        speculator: Option<&DFlashState<B>>,
        context: &B::Context,
    ) -> Result<bool, CheckpointError<B>> {
        let Some((pending, staged, spec_staged, stream_ops, token_len, prefix_hash, prefix)) =
            self.begin_persist_state_to_disk(tokens, state, speculator, context)?
        else {
            return Ok(false);
        };
        wait_pending_sync(pending)?;
        self.finish_persist_state_to_disk(staged, spec_staged, stream_ops, token_len, prefix_hash, prefix);
        Ok(true)
    }

    #[allow(clippy::type_complexity)]
    fn begin_persist_state_to_disk(
        &self,
        tokens: &[u64],
        state: &TransformerState<B>,
        speculator: Option<&DFlashState<B>>,
        context: &B::Context,
    ) -> Result<
        Option<(
            <<B as Backend>::CommandBuffer as CommandBuffer>::Pending,
            Vec<DiskStagedLayer<B>>,
            Option<(u32, Vec<String>, Vec<DiskStagedLayer<B>>)>,
            Vec<Option<DiskNGramMeta>>,
            u32,
            u64,
            Vec<u64>,
        )>,
        CheckpointError<B>,
    > {
        let (Some(writer), Some(_)) = (&self.disk_writer, &self.disk_fingerprint) else {
            return Ok(None);
        };
        let token_len = state.context_length();
        if token_len < 512 || state.has_unaccepted_suffix() || tokens.len() < token_len as usize {
            return Ok(None);
        }
        let prefix = tokens[..token_len as usize].to_vec();
        let prefix_hash = hash_tokens(&prefix);
        let target_path = writer.dir().join(format!("{prefix_hash:016x}-{token_len}.radx"));
        if target_path.exists() {
            return Ok(None);
        }

        let mut cb = context
            .create_command_buffer(Some("radix_disk_snapshot"), None)
            .map_err(CheckpointError::Backend)?;
        let mut staged = Vec::with_capacity(state.states().len());
        for layer_state in state.states() {
            if let Some(attn) = (layer_state.as_ref() as &dyn std::any::Any).downcast_ref::<AttentionState<B>>() {
                let snap = attn.encode_disk_snapshot(&mut cb).map_err(CheckpointError::Backend)?;
                staged.push(DiskStagedLayer::Attention(snap));
            } else {
                let (conv_bytes, ssm_bytes) = layer_state.recurrent_byte_sizes();
                if conv_bytes > 0 {
                    let mut conv = context.create_buffer_gpu(conv_bytes).map_err(CheckpointError::Backend)?;
                    let mut ssm = (ssm_bytes > 0)
                        .then(|| context.create_buffer_gpu(ssm_bytes))
                        .transpose()
                        .map_err(CheckpointError::Backend)?;
                    layer_state
                        .snapshot_to_gpu(&mut conv, ssm.as_mut(), &mut cb)
                        .map_err(CheckpointError::Backend)?;
                    staged.push(DiskStagedLayer::Recurrent {
                        conv,
                        ssm,
                    });
                } else {
                    staged.push(DiskStagedLayer::Empty);
                }
            }
        }
        let spec_staged = if let Some(spec) = speculator {
            let mut spec_kinds = Vec::with_capacity(spec.layer_states().len());
            let mut spec_layers = Vec::with_capacity(spec.layer_states().len());
            for layer_state in spec.layer_states() {
                if let Some(attn) = (layer_state.as_ref() as &dyn std::any::Any).downcast_ref::<AttentionState<B>>() {
                    spec_kinds.push(attn.disk_layer_kind());
                    let snap = attn.encode_disk_snapshot(&mut cb).map_err(CheckpointError::Backend)?;
                    spec_layers.push(DiskStagedLayer::Attention(snap));
                } else {
                    spec_kinds.push("empty".to_string());
                    spec_layers.push(DiskStagedLayer::Empty);
                }
            }
            Some((spec.context_length(), spec_kinds, spec_layers))
        } else {
            None
        };
        let stream_ops: Vec<Option<DiskNGramMeta>> = state
            .stream_ops()
            .iter()
            .map(|op| {
                op.snapshot_cpu().ok().flatten().map(|s| DiskNGramMeta {
                    history: s.history,
                    conv_bytes: s.conv_bytes,
                    is_empty: s.is_empty,
                })
            })
            .collect();
        let pending = cb.end_encoding().submit();
        Ok(Some((pending, staged, spec_staged, stream_ops, token_len, prefix_hash, prefix)))
    }

    fn serialize_staged_layers(
        staged: Vec<DiskStagedLayer<B>>,
        payload: &mut Vec<u8>,
    ) -> Vec<DiskLayerMeta> {
        use crate::backends::common::GlobalGpuBuffer;

        let mut layers_meta = Vec::with_capacity(staged.len());
        for item in staged {
            match item {
                DiskStagedLayer::Attention(s) => {
                    let push_opt = |payload: &mut Vec<u8>, opt: Option<B::GlobalGpuBuffer>| -> usize {
                        if let Some(buf) = opt
                            && let Some(bytes) = buf.cpu_bytes()
                        {
                            payload.extend_from_slice(bytes);
                            bytes.len()
                        } else {
                            0
                        }
                    };
                    let k_codes_len = push_opt(payload, s.k_codes);
                    let v_codes_len = push_opt(payload, s.v_codes);
                    let k_scales_len = push_opt(payload, s.k_scales);
                    let v_scales_len = push_opt(payload, s.v_scales);
                    payload.extend_from_slice(&s.bf16_sinks);
                    payload.extend_from_slice(&s.k_mean);
                    payload.extend_from_slice(&s.idx_unpooled_keys);
                    payload.extend_from_slice(&s.idx_unpooled_rope);
                    payload.extend_from_slice(&s.idx_block_codes);
                    payload.extend_from_slice(&s.idx_block_scales);
                    layers_meta.push(DiskLayerMeta::Attention {
                        is_paged: s.is_paged,
                        context_length: s.context_length,
                        rope_position: s.rope_position,
                        k_mean_ready: s.k_mean_ready,
                        paged_tpp: s.paged_tpp,
                        paged_num_kv_heads: s.paged_num_kv_heads,
                        paged_end_page: s.paged_end_page,
                        k_codes_len,
                        v_codes_len,
                        k_scales_len,
                        v_scales_len,
                        bf16_sinks_len: s.bf16_sinks.len(),
                        k_mean_len: s.k_mean.len(),
                        idx_unpooled_keys_len: s.idx_unpooled_keys.len(),
                        idx_unpooled_rope_len: s.idx_unpooled_rope.len(),
                        idx_block_codes_len: s.idx_block_codes.len(),
                        idx_block_scales_len: s.idx_block_scales.len(),
                    });
                },
                DiskStagedLayer::Recurrent {
                    conv,
                    ssm,
                } => {
                    let conv_bytes = conv.cpu_bytes().unwrap_or(&[]);
                    payload.extend_from_slice(conv_bytes);
                    let ssm_len = if let Some(ssm_buf) = ssm.as_ref()
                        && let Some(bytes) = ssm_buf.cpu_bytes()
                    {
                        payload.extend_from_slice(bytes);
                        bytes.len()
                    } else {
                        0
                    };
                    layers_meta.push(DiskLayerMeta::Recurrent {
                        conv_len: conv_bytes.len(),
                        ssm_len,
                    });
                },
                DiskStagedLayer::Empty => layers_meta.push(DiskLayerMeta::Empty),
            }
        }
        layers_meta
    }

    fn finish_persist_state_to_disk(
        &self,
        staged: Vec<DiskStagedLayer<B>>,
        spec_staged: Option<(u32, Vec<String>, Vec<DiskStagedLayer<B>>)>,
        stream_ops: Vec<Option<DiskNGramMeta>>,
        token_len: u32,
        prefix_hash: u64,
        prefix: Vec<u64>,
    ) {
        let (Some(writer), Some(fp)) = (&self.disk_writer, &self.disk_fingerprint) else {
            return;
        };
        let mut payload = Vec::new();
        let layers_meta = Self::serialize_staged_layers(staged, &mut payload);
        let speculator_meta = spec_staged.map(|(context_length, layer_kinds, spec_layers)| DiskSpeculatorMeta {
            context_length,
            layer_kinds,
            layers: Self::serialize_staged_layers(spec_layers, &mut payload),
        });

        let header = DiskCheckpointHeader {
            fingerprint: fp.clone(),
            token_len,
            prefix_hash,
            tokens: prefix,
            layers: layers_meta,
            stream_ops,
            speculator: speculator_meta,
        };
        writer.enqueue(header, payload);
    }

    /// Attempts to load a strictly longer exact-prefix checkpoint from `UZU_RADIX_CACHE_DIR`.
    fn try_load_from_disk(
        &mut self,
        target_tokens: &[u64],
        in_mem_matched: usize,
        state: &mut TransformerState<B>,
        mut speculator: Option<&mut DFlashState<B>>,
        context: &B::Context,
        start: Instant,
    ) -> Result<Option<PrefixResumePlan>, CheckpointError<B>> {
        use crate::backends::common::{CpuBuffer, GlobalBufferCpuGpu};

        let (Some(writer), Some(fp)) = (&self.disk_writer, &self.disk_fingerprint) else {
            return Ok(None);
        };
        if in_mem_matched >= target_tokens.len() || !writer.has_strictly_longer_than(in_mem_matched) {
            return Ok(None);
        }
        self.disk_scan_count = self.disk_scan_count.wrapping_add(1);
        let Some((path, disk_len)) = disk::find_best_prefix_checkpoint(writer.dir(), fp, target_tokens) else {
            return Ok(None);
        };
        if (disk_len as usize) <= in_mem_matched {
            return Ok(None);
        }
        let (header, payload) = match disk::read_checkpoint(&path, fp) {
            Ok(data) => data,
            Err(err) => {
                eprintln!("[radix-disk] ignoring invalid checkpoint {}: {err}", path.display());
                return Ok(None);
            },
        };
        if header.layers.len() != state.states().len() {
            eprintln!(
                "[radix-disk] ignoring layer-count mismatch in {} ({} != {})",
                path.display(),
                header.layers.len(),
                state.states().len()
            );
            return Ok(None);
        }

        let mut cursor = 0usize;
        let mut take = |len: usize| -> Option<&[u8]> {
            let end = cursor.checked_add(len)?;
            let slice = payload.get(cursor..end)?;
            cursor = end;
            Some(slice)
        };

        let mut cb = context
            .create_command_buffer(Some("radix_disk_restore"), None)
            .map_err(CheckpointError::Backend)?;
        let mut staging_keepalive: Vec<B::GlobalGpuBuffer> = Vec::new();
        for (layer_state, meta) in state.states_mut().iter_mut().zip(&header.layers) {
            match meta {
                DiskLayerMeta::Attention {
                    context_length,
                    rope_position,
                    k_mean_ready,
                    paged_end_page,
                    k_codes_len,
                    v_codes_len,
                    k_scales_len,
                    v_scales_len,
                    bf16_sinks_len,
                    k_mean_len,
                    idx_unpooled_keys_len,
                    idx_unpooled_rope_len,
                    idx_block_codes_len,
                    idx_block_scales_len,
                    ..
                } => {
                    let Some(attn) =
                        (layer_state.as_mut() as &mut dyn std::any::Any).downcast_mut::<AttentionState<B>>()
                    else {
                        eprintln!("[radix-disk] layer type mismatch on attention restore");
                        return Ok(None);
                    };
                    let (
                        Some(kc),
                        Some(vc),
                        Some(ks),
                        Some(vs),
                        Some(sinks),
                        Some(kmean),
                        Some(ik),
                        Some(ir),
                        Some(ibc),
                        Some(ibs),
                    ) = (
                        take(*k_codes_len),
                        take(*v_codes_len),
                        take(*k_scales_len),
                        take(*v_scales_len),
                        take(*bf16_sinks_len),
                        take(*k_mean_len),
                        take(*idx_unpooled_keys_len),
                        take(*idx_unpooled_rope_len),
                        take(*idx_block_codes_len),
                        take(*idx_block_scales_len),
                    )
                    else {
                        eprintln!("[radix-disk] truncated payload in {}", path.display());
                        return Ok(None);
                    };
                    attn.encode_disk_restore(
                        *context_length,
                        *rope_position,
                        *k_mean_ready,
                        *paged_end_page,
                        kc,
                        vc,
                        ks,
                        vs,
                        sinks,
                        kmean,
                        ik,
                        ir,
                        ibc,
                        ibs,
                        &mut staging_keepalive,
                        &mut cb,
                    )
                    .map_err(CheckpointError::Backend)?;
                },
                DiskLayerMeta::Recurrent {
                    conv_len,
                    ssm_len,
                } => {
                    let (Some(conv_bytes), Some(ssm_bytes)) = (take(*conv_len), take(*ssm_len)) else {
                        eprintln!("[radix-disk] truncated recurrent payload in {}", path.display());
                        return Ok(None);
                    };
                    let mut conv_buf = context.create_buffer_cpu_gpu(*conv_len).map_err(CheckpointError::Backend)?;
                    conv_buf.copyin(conv_bytes);
                    let conv_buf = conv_buf.handoff().map_err(CheckpointError::Backend)?;
                    let ssm_buf = if *ssm_len > 0 {
                        let mut b = context.create_buffer_cpu_gpu(*ssm_len).map_err(CheckpointError::Backend)?;
                        b.copyin(ssm_bytes);
                        Some(b.handoff().map_err(CheckpointError::Backend)?)
                    } else {
                        None
                    };
                    layer_state
                        .restore_from_gpu(&conv_buf, ssm_buf.as_ref(), false, &mut cb)
                        .map_err(CheckpointError::Backend)?;
                    staging_keepalive.push(conv_buf);
                    if let Some(b) = ssm_buf {
                        staging_keepalive.push(b);
                    }
                },
                DiskLayerMeta::Empty => {},
            }
        }
        let mut restored_spec_ctx: Option<u32> = None;
        if let Some(spec_state) = speculator.as_deref_mut() {
            let mut reset_spec = true;
            if let Some(spec_meta) = &header.speculator {
                let count_ok = spec_meta.layers.len() == spec_state.layer_states().len();
                let kinds_ok = spec_meta.layer_kinds.is_empty()
                    || (spec_meta.layer_kinds.len() == spec_state.layer_states().len()
                        && spec_meta.layer_kinds.iter().zip(spec_state.layer_states()).all(|(expected, ls)| {
                            (ls.as_ref() as &dyn std::any::Any)
                                .downcast_ref::<AttentionState<B>>()
                                .map(AttentionState::disk_layer_kind)
                                .as_deref()
                                == Some(expected.as_str())
                        }));
                if count_ok && kinds_ok {
                    let mut spec_ok = true;
                    for (layer_state, meta) in spec_state.layer_states_mut().iter_mut().zip(&spec_meta.layers) {
                        if let DiskLayerMeta::Attention {
                            context_length,
                            rope_position,
                            k_mean_ready,
                            paged_end_page,
                            k_codes_len,
                            v_codes_len,
                            k_scales_len,
                            v_scales_len,
                            bf16_sinks_len,
                            k_mean_len,
                            idx_unpooled_keys_len,
                            idx_unpooled_rope_len,
                            idx_block_codes_len,
                            idx_block_scales_len,
                            ..
                        } = meta
                        {
                            let Some(attn) =
                                (layer_state.as_mut() as &mut dyn std::any::Any).downcast_mut::<AttentionState<B>>()
                            else {
                                spec_ok = false;
                                break;
                            };
                            let (
                                Some(kc),
                                Some(vc),
                                Some(ks),
                                Some(vs),
                                Some(sinks),
                                Some(kmean),
                                Some(ik),
                                Some(ir),
                                Some(ibc),
                                Some(ibs),
                            ) = (
                                take(*k_codes_len),
                                take(*v_codes_len),
                                take(*k_scales_len),
                                take(*v_scales_len),
                                take(*bf16_sinks_len),
                                take(*k_mean_len),
                                take(*idx_unpooled_keys_len),
                                take(*idx_unpooled_rope_len),
                                take(*idx_block_codes_len),
                                take(*idx_block_scales_len),
                            )
                            else {
                                eprintln!(
                                    "[radix-disk] truncated speculator payload in {}; using empty draft state",
                                    path.display()
                                );
                                spec_ok = false;
                                break;
                            };
                            attn.encode_disk_restore(
                                *context_length,
                                *rope_position,
                                *k_mean_ready,
                                *paged_end_page,
                                kc,
                                vc,
                                ks,
                                vs,
                                sinks,
                                kmean,
                                ik,
                                ir,
                                ibc,
                                ibs,
                                &mut staging_keepalive,
                                &mut cb,
                            )
                            .map_err(CheckpointError::Backend)?;
                        }
                    }
                    if spec_ok {
                        restored_spec_ctx = Some(spec_meta.context_length);
                        reset_spec = false;
                    }
                } else {
                    eprintln!(
                        "[radix-disk] speculator metadata mismatch in {}; falling back to empty draft state",
                        path.display()
                    );
                }
            }
            if reset_spec {
                for layer_state in spec_state.layer_states_mut() {
                    let _ = layer_state.rewind_kv(0, 0, true).map_err(CheckpointError::Backend)?;
                }
                spec_state.set_context_length(0);
            } else if let Some(ctx_len) = restored_spec_ctx {
                spec_state.set_context_length(ctx_len);
            }
        }
        let pending = cb.end_encoding().submit();
        wait_pending_sync(pending)?;
        drop(staging_keepalive);

        if header.stream_ops.len() == state.stream_ops().len() {
            for (op_state, op_meta) in state.stream_ops_mut().iter_mut().zip(&header.stream_ops) {
                let snap = op_meta.as_ref().map(|m| NGramSnapshot {
                    history: m.history.clone(),
                    conv_bytes: m.conv_bytes.clone(),
                    is_empty: m.is_empty,
                });
                let _ = op_state.restore_cpu(snap.as_ref());
            }
        }
        state.set_context_length(header.token_len);
        let ckpt_id = CheckpointId(self.next_checkpoint_id);
        self.next_checkpoint_id += 1;
        let _ = self.radix_cache.insert_prefix(
            &header.tokens,
            Some(CheckpointAnchorKind::PeriodicBoundary),
            Some(ckpt_id),
        );
        self.records.insert(
            ckpt_id,
            HybridCheckpointRecord {
                checkpoint_id: ckpt_id,
                token_len: header.token_len,
                rope_positions: Vec::new(),
                layer_snapshots: Vec::new(),
                stream_op_snapshots: Vec::new(),
            },
        );
        let elapsed_us = start.elapsed().as_micros() as u64;
        eprintln!(
            "[radix-disk] restored {} tok ({:.1} MiB, spec_ctx={:?}) from {} in {:.1} ms",
            header.token_len,
            payload.len() as f64 / (1024.0 * 1024.0),
            restored_spec_ctx,
            path.display(),
            elapsed_us as f64 / 1000.0
        );
        Ok(Some(PrefixResumePlan {
            matched_tokens: header.token_len as usize,
            restored_checkpoint_len: header.token_len as usize,
            replay_start: header.token_len as usize,
            reclaimed_sparse_bytes: 0,
            restore_elapsed_us: elapsed_us,
            live_fast_path: false,
        }))
    }

    /// Returns a reference to the underlying [`UnifiedRadixCache`].
    pub fn radix_cache(&self) -> &UnifiedRadixCache {
        &self.radix_cache
    }

    /// Returns a mutable reference to the underlying [`UnifiedRadixCache`].
    pub fn radix_cache_mut(&mut self) -> &mut UnifiedRadixCache {
        &mut self.radix_cache
    }

    /// Returns the underlying [`TieredCheckpointManager`], or `None` if the model has no recurrent layers.
    pub fn checkpoints(&self) -> Option<&TieredCheckpointManager<B>> {
        self.checkpoints.as_ref()
    }

    /// Returns the active [`CheckpointPolicy`].
    pub fn policy(&self) -> CheckpointPolicy {
        self.policy
    }

    /// Token length of the most recently captured checkpoint, if any.
    pub fn latest_checkpoint_len(&self) -> Option<usize> {
        self.records.values().map(|record| record.token_len as usize).max()
    }

    /// Token length of the most recently captured non-frontier checkpoint (e.g. `C0`,
    /// `BranchJunction`, or `PeriodicBoundary`). Used by periodic spacing so advancing the
    /// per-turn `Frontier` checkpoint does not starve the periodic checkpoint cadence.
    pub fn latest_periodic_checkpoint_len(&self) -> Option<usize> {
        self.records
            .iter()
            .filter(|(id, _)| Some(**id) != self.last_frontier_id)
            .map(|(_, record)| record.token_len as usize)
            .max()
    }

    pub fn branch_pending(&self) -> bool {
        self.branch_pending
    }

    pub fn mark_branch_pending(&mut self) {
        self.branch_pending = true;
    }

    /// Returns the pinned `Anchor C0` [`CheckpointId`], if captured.
    pub fn anchor_c0_id(&self) -> Option<CheckpointId> {
        self.anchor_c0_id
    }

    /// Returns the stored [`HybridCheckpointRecord`] for `id`, if present.
    pub fn record(
        &self,
        id: CheckpointId,
    ) -> Option<&HybridCheckpointRecord> {
        self.records.get(&id)
    }

    /// Blocks until all queued Tier 1 -> Tier 2 async recurrent offloads finish.
    pub fn flush_async_offloads(&self) {
        if let Some(manager) = &self.checkpoints {
            manager.flush_async_offloads();
        }
    }

    /// Evicts LRU unpinned leaves from the radix tree down to `max_nodes` and removes their
    /// associated records and recurrent checkpoints.
    pub fn evict_lru_except_pinned(
        &mut self,
        max_nodes: usize,
    ) -> Vec<CheckpointId> {
        let evicted = self.radix_cache.evict_lru_except_pinned(max_nodes);
        for &ckpt_id in &evicted {
            self.release_checkpoint_resources(ckpt_id);
        }
        evicted
    }

    /// Returns the checkpoint id that the live state is currently verified to match verbatim, if any.
    pub fn live_state_ckpt_id(&self) -> Option<CheckpointId> {
        self.live_state_ckpt_id
    }

    /// Unconditionally invalidates the tracked live-state checkpoint. Call on any prefill/decode
    /// append, rewind, reset, error, disconnect, abort, or solo <-> batched export/import.
    pub fn invalidate_live_state(&mut self) {
        self.live_state_ckpt_id = None;
        self.live_state_spec_ctx_len = None;
    }

    /// Records the `DFlashState::context_length()` matching the most recently captured live checkpoint.
    pub fn set_live_state_speculator_ctx(
        &mut self,
        spec_ctx_len: Option<u32>,
    ) {
        if self.live_state_ckpt_id.is_some() {
            self.live_state_spec_ctx_len = spec_ctx_len;
        }
    }

    /// Number of times `try_load_from_disk()` actually scanned `UZU_RADIX_CACHE_DIR`.
    pub fn disk_scan_count(&self) -> usize {
        self.disk_scan_count
    }

    /// Attaches a disk checkpoint writer and fingerprint (for tests and custom wiring).
    #[cfg(test)]
    pub(crate) fn set_disk_cache_for_test(
        &mut self,
        writer: DiskCheckpointWriter,
        fingerprint: DiskModelFingerprint,
    ) {
        self.disk_writer = Some(writer);
        self.disk_fingerprint = Some(fingerprint);
    }

    /// Drops the record and recurrent checkpoint for `ckpt_id`. A checkpoint that is currently
    /// leased is removed as soon as its lease is released, so nothing leaks.
    fn release_checkpoint_resources(
        &mut self,
        ckpt_id: CheckpointId,
    ) {
        self.records.remove(&ckpt_id);
        if self.anchor_c0_id == Some(ckpt_id) {
            self.anchor_c0_id = None;
        }
        if self.last_frontier_id == Some(ckpt_id) {
            self.last_frontier_id = None;
        }
        if self.live_state_ckpt_id == Some(ckpt_id) {
            self.invalidate_live_state();
        }
        if let Some(manager) = &self.checkpoints {
            manager.remove_deferred(ckpt_id);
        }
    }

    /// Enforces the radix node cap and the Tier 2 host byte budget by evicting the least
    /// recently used unpinned checkpoints, never `protect` (the checkpoint just captured or
    /// restored) and never a pinned `Anchor C0`. Leased checkpoints are freed on lease release.
    fn enforce_cache_limits(
        &mut self,
        protect: Option<CheckpointId>,
    ) {
        // Node cap: free checkpoint-less structure first, then drop the oldest checkpoints.
        let cap = self.max_radix_nodes.max(1);
        while self.radix_cache.stats().total_nodes > cap {
            self.radix_cache.compact_checkpointless_nodes();
            if self.radix_cache.stats().total_nodes <= cap {
                break;
            }
            let victim = self.radix_cache.lru_unpinned_checkpoints().into_iter().find(|id| Some(*id) != protect);
            let Some(victim) = victim else {
                break;
            };
            self.radix_cache.remove_checkpoint(victim);
            self.release_checkpoint_resources(victim);
        }

        let Some(manager) = &self.checkpoints else {
            return;
        };
        let slot_bytes: usize = manager.layer_specs().iter().map(CheckpointLayerSpec::total_bytes).sum();
        let budget = self.tier2_max_bytes;
        // Bytes Tier 2 will hold once in-flight offloads land (promotions in flight still hold theirs).
        let projected = |manager: &TieredCheckpointManager<B>| {
            let stats = manager.stats();
            stats.cold_host_bytes.saturating_add(
                (stats.pending_offloads.saturating_add(stats.promotions_in_flight)).saturating_mul(slot_bytes),
            )
        };
        if projected(manager) <= budget {
            return;
        }
        let candidates = self.radix_cache.lru_unpinned_checkpoints();
        let mut victims = Vec::new();
        for ckpt_id in candidates {
            if projected(manager) <= budget {
                break;
            }
            if Some(ckpt_id) == protect {
                continue;
            }
            // Only checkpoints already in (or on their way to) Tier 2 reduce Tier 2 usage.
            if !matches!(manager.tier_of(ckpt_id), Some(CheckpointTier::ColdHost | CheckpointTier::StagingOffload)) {
                continue;
            }
            if manager.remove_deferred(ckpt_id) {
                victims.push(ckpt_id);
            }
        }
        for ckpt_id in victims {
            self.radix_cache.remove_checkpoint(ckpt_id);
            self.records.remove(&ckpt_id);
        }
    }

    /// Captures the current `state` at `tokens` under `anchor`.
    ///
    /// When `command_buffer` is `Some`, recurrent state is copied GPU-to-GPU via
    /// `MixerState::snapshot_to_gpu` directly into a Tier 1 slot (with zero CPU readback of
    /// recurrent tensors). When `command_buffer` is `None`, `TransformerState::snapshot_cpu`
    /// is used and recurrent layers are staged into [`TieredCheckpointManager`] via
    /// `restore_host_snapshot`.
    ///
    /// Note: if `command_buffer` is `Some` on a model using SWA ring buffers, the caller must
    /// ensure any pending KV writes are already visible before calling this method.
    ///
    /// A second `PinnedAnchorC0` capture returns [`CheckpointError::AnchorExists`] (use
    /// [`Self::reanchor_c0`] to replace it explicitly); a non-C0 capture at exactly the C0 prefix
    /// is a no-op returning the existing C0 id. Also returns
    /// [`CheckpointError::TokenLengthMismatch`] if `tokens` does not match the state's context length.
    /// After a successful capture the radix node cap and Tier 2 byte budget are enforced.
    pub fn capture_checkpoint(
        &mut self,
        tokens: &[u64],
        state: &TransformerState<B>,
        anchor: CheckpointAnchorKind,
        command_buffer: Option<&mut <B::CommandBuffer as CommandBuffer>::Encoding>,
    ) -> Result<CheckpointId, CheckpointError<B>> {
        self.capture_checkpoint_impl(tokens, state, anchor, command_buffer, false)
    }

    fn capture_checkpoint_impl(
        &mut self,
        tokens: &[u64],
        state: &TransformerState<B>,
        anchor: CheckpointAnchorKind,
        command_buffer: Option<&mut <B::CommandBuffer as CommandBuffer>::Encoding>,
        replace_c0: bool,
    ) -> Result<CheckpointId, CheckpointError<B>> {
        let token_len = state.context_length();
        if tokens.len() != token_len as usize {
            return Err(CheckpointError::TokenLengthMismatch {
                tokens: tokens.len(),
                context_length: token_len,
            });
        }
        if !replace_c0 {
            if matches!(anchor, CheckpointAnchorKind::PinnedAnchorC0)
                && let Some(existing) = self.anchor_c0_id
            {
                return Err(CheckpointError::AnchorExists(existing));
            }
            if let Some((existing, Some(CheckpointAnchorKind::PinnedAnchorC0))) = self.radix_cache.checkpoint_at(tokens)
            {
                // A non-C0 capture exactly at the C0 prefix is redundant: keep C0 untouched,
                // capture nothing, and report the existing C0 (a pending branch is satisfied by it).
                if matches!(anchor, CheckpointAnchorKind::BranchJunction) {
                    self.branch_pending = false;
                }
                return Ok(existing);
            }
        }

        let ckpt_id = CheckpointId(self.next_checkpoint_id);
        let (layer_snapshots, stream_op_snapshots) = match command_buffer {
            Some(cb) => self.capture_via_gpu(ckpt_id, token_len, state, anchor, cb)?,
            None => self.capture_via_cpu(ckpt_id, state, anchor)?,
        };

        let rope_positions = layer_snapshots
            .iter()
            .map(|snap| match snap {
                LayerStateSnapshot::Attention {
                    rope_position,
                    ..
                } => *rope_position,
                _ => 0,
            })
            .collect();

        let record = HybridCheckpointRecord {
            checkpoint_id: ckpt_id,
            token_len,
            rope_positions,
            layer_snapshots,
            stream_op_snapshots,
        };

        self.records.insert(ckpt_id, record);
        let (_, displaced) = self.radix_cache.insert_prefix_displacing(tokens, Some(anchor), Some(ckpt_id));
        if let Some(old_id) = displaced {
            self.release_checkpoint_resources(old_id);
        }
        if matches!(anchor, CheckpointAnchorKind::PinnedAnchorC0) {
            if let Some(old_c0) = self.anchor_c0_id.replace(ckpt_id)
                && old_c0 != ckpt_id
            {
                // Explicit re-anchor: the superseded C0 must be fully released and unpinned.
                self.radix_cache.remove_checkpoint(old_c0);
                self.release_checkpoint_resources(old_c0);
                self.anchor_c0_id = Some(ckpt_id);
            }
        }
        if matches!(anchor, CheckpointAnchorKind::BranchJunction) {
            self.branch_pending = false;
        }
        if !state.has_unaccepted_suffix() {
            self.live_state_ckpt_id = Some(ckpt_id);
            self.live_state_spec_ctx_len = None;
        } else {
            self.invalidate_live_state();
        }
        self.next_checkpoint_id = self.next_checkpoint_id.wrapping_add(1);
        self.enforce_cache_limits(Some(ckpt_id));
        Ok(ckpt_id)
    }

    /// Explicitly replaces the pinned `Anchor C0` with a new capture at `tokens`, releasing the
    /// old anchor's record, Tier 1/Tier 2 slot and tree pin.
    pub fn reanchor_c0(
        &mut self,
        tokens: &[u64],
        state: &TransformerState<B>,
        command_buffer: Option<&mut <B::CommandBuffer as CommandBuffer>::Encoding>,
    ) -> Result<CheckpointId, CheckpointError<B>> {
        self.capture_checkpoint_impl(tokens, state, CheckpointAnchorKind::PinnedAnchorC0, command_buffer, true)
    }

    /// Captures or advances the single rolling `Frontier` checkpoint to `tokens`, cleanly
    /// releasing the previous rolling frontier checkpoint so multi-turn solo sessions advance
    /// `cached_tokens` on every turn with O(1) extra checkpoint slots (even at 400K–512K context).
    ///
    /// Returns `Ok(None)` when `tokens` is empty or already has a checkpoint at that exact prefix.
    pub fn advance_frontier_checkpoint(
        &mut self,
        tokens: &[u64],
        state: &TransformerState<B>,
        command_buffer: Option<&mut <B::CommandBuffer as CommandBuffer>::Encoding>,
    ) -> Result<Option<CheckpointId>, CheckpointError<B>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let token_len = state.context_length();
        if tokens.len() != token_len as usize {
            return Err(CheckpointError::TokenLengthMismatch {
                tokens: tokens.len(),
                context_length: token_len,
            });
        }
        if self.radix_cache.checkpoint_at(tokens).is_some() {
            return Ok(None);
        }
        let old_frontier = self.last_frontier_id;
        let new_id = self.capture_checkpoint_impl(tokens, state, CheckpointAnchorKind::Frontier, command_buffer, false)?;
        self.last_frontier_id = Some(new_id);
        if let Some(old_id) = old_frontier
            && old_id != new_id
        {
            self.radix_cache.remove_checkpoint(old_id);
            self.release_checkpoint_resources(old_id);
        }
        Ok(Some(new_id))
    }

    /// Changes the Tier 2 host byte budget; it is enforced from the next capture or restore.
    pub fn set_tier2_max_bytes(
        &mut self,
        bytes: usize,
    ) {
        self.tier2_max_bytes = bytes;
    }

    #[cfg(test)]
    pub(crate) fn records_mut_for_test(&mut self) -> &mut HashMap<CheckpointId, HybridCheckpointRecord> {
        &mut self.records
    }

    /// Matches `target_tokens` in the shared [`UnifiedRadixCache`] and rewinds `slot`'s mutable
    /// transformer + optional `DFlashState` state to the best in-memory or on-disk prefix checkpoint.
    ///
    /// Keeps the boundary between shared prefix metadata (this coordinator) and per-request mutable
    /// state ([`SequenceSlot`](crate::engine::sequence_slot::SequenceSlot)) explicit.
    pub fn rewind_slot_or_match(
        &mut self,
        target_tokens: &[u64],
        slot: &mut crate::engine::sequence_slot::SequenceSlot<B>,
        unmap_freed_sparse: bool,
        context: &B::Context,
    ) -> Result<PrefixResumePlan, CheckpointError<B>> {
        let (transformer, speculator) = slot.transformer_and_speculator_mut();
        self.rewind_or_match_with_speculator(target_tokens, transformer, speculator, unmap_freed_sparse, context)
    }

    /// Matches `target_tokens` in [`UnifiedRadixCache`], restores the nearest ancestor checkpoint
    /// (promoting recurrent buffers from Tier 2 if cold), rewinds Attention KV / Indexer / NGram
    /// state, and returns a [`PrefixResumePlan`].
    pub fn rewind_or_match(
        &mut self,
        target_tokens: &[u64],
        state: &mut TransformerState<B>,
        unmap_freed_sparse: bool,
        context: &B::Context,
    ) -> Result<PrefixResumePlan, CheckpointError<B>> {
        self.rewind_or_match_with_speculator(target_tokens, state, None, unmap_freed_sparse, context)
    }

    /// Same as [`Self::rewind_or_match`], also restoring optional `DFlashState` draft KV buffers
    /// when resuming from a persistent disk checkpoint.
    pub fn rewind_or_match_with_speculator(
        &mut self,
        target_tokens: &[u64],
        state: &mut TransformerState<B>,
        speculator: Option<&mut DFlashState<B>>,
        unmap_freed_sparse: bool,
        context: &B::Context,
    ) -> Result<PrefixResumePlan, CheckpointError<B>> {
        let start = Instant::now();
        let spec_ctx_len = speculator.as_deref().map(DFlashState::context_length);
        // On a cold restart (or when disk holds a strictly longer exact prefix than RAM),
        // restore directly from UZU_RADIX_CACHE_DIR before falling back to in-memory ancestors.
        let initial_match = self.radix_cache.match_prefix(target_tokens);
        if let Some(plan) = self.try_load_from_disk(
            target_tokens,
            initial_match.matched_tokens,
            state,
            speculator,
            context,
            start,
        )? {
            self.invalidate_live_state();
            return Ok(plan);
        }
        loop {
            let radix_match = self.radix_cache.match_prefix(target_tokens);

            let Some(ckpt_id) = radix_match.nearest_checkpoint_id else {
                // A cache match without a checkpoint is still useful: preserve the live
                // recurrent state and let the caller replay from the matched prefix.
                // Clearing to token zero here discarded reusable prefix work.
                self.invalidate_live_state();
                let reclaimed_sparse_bytes = if radix_match.matched_tokens == 0 && state.context_length() > 0 {
                    reset_state_to_empty(state, unmap_freed_sparse)?
                } else {
                    0
                };
                return Ok(PrefixResumePlan {
                    matched_tokens: radix_match.matched_tokens,
                    restored_checkpoint_len: 0,
                    replay_start: radix_match.matched_tokens,
                    reclaimed_sparse_bytes,
                    restore_elapsed_us: start.elapsed().as_micros() as u64,
                    live_fast_path: false,
                });
            };

            let can_use_live_fast_path = self.live_state_ckpt_id == Some(ckpt_id)
                && self.live_state_spec_ctx_len == spec_ctx_len
                && !state.has_unaccepted_suffix()
                && self.records.get(&ckpt_id).is_some_and(|r| state.context_length() == r.token_len);
            if can_use_live_fast_path {
                let ckpt_len = self.records[&ckpt_id].token_len as usize;
                self.enforce_cache_limits(Some(ckpt_id));
                return Ok(PrefixResumePlan {
                    matched_tokens: radix_match.matched_tokens,
                    restored_checkpoint_len: ckpt_len,
                    replay_start: ckpt_len,
                    reclaimed_sparse_bytes: 0,
                    restore_elapsed_us: start.elapsed().as_micros() as u64,
                    live_fast_path: true,
                });
            }

            // Full restore mutates/rewinds `state`; invalidate the tracked live checkpoint id first.
            self.invalidate_live_state();

            match self.restore_checkpoint_internal(
                ckpt_id,
                radix_match.matched_tokens,
                state,
                unmap_freed_sparse,
                context,
                start,
            ) {
                Ok(plan) => {
                    // A promotion may have pushed a victim into Tier 2.
                    self.enforce_cache_limits(Some(ckpt_id));
                    return Ok(plan);
                },
                Err(CheckpointError::NotFound(missing)) if missing == ckpt_id => {
                    // The checkpoint was lost (e.g. failed offload): forget it and retry with the
                    // nearest surviving ancestor (or the no-checkpoint path). State is untouched.
                    eprintln!("uzu: checkpoint {ckpt_id:?} is gone; dropping it and falling back to an ancestor");
                    self.radix_cache.remove_checkpoint(ckpt_id);
                    self.release_checkpoint_resources(ckpt_id);
                },
                Err(CheckpointError::NeedsReset) => {
                    // `restore_checkpoint_internal` already reset `state` to empty; force a clean
                    // re-prefill from token 0 instead of panicking on an overwritten SWA ring.
                    eprintln!(
                        "uzu: checkpoint {ckpt_id:?} requires full state reset (overwritten SWA ring); replaying from 0"
                    );
                    return Ok(PrefixResumePlan {
                        matched_tokens: 0,
                        restored_checkpoint_len: 0,
                        replay_start: 0,
                        reclaimed_sparse_bytes: 0,
                        restore_elapsed_us: start.elapsed().as_micros() as u64,
                        live_fast_path: false,
                    });
                },
                Err(err) => return Err(err),
            }
        }
    }

    /// Restores the pinned `Anchor C0` checkpoint directly from Tier 1 GPU memory and optionally
    /// unmaps freed sparse KV pages.
    pub fn rewind_to_anchor_c0(
        &mut self,
        state: &mut TransformerState<B>,
        unmap_freed_sparse: bool,
        context: &B::Context,
    ) -> Result<PrefixResumePlan, CheckpointError<B>> {
        let start = Instant::now();
        let c0_id = self.anchor_c0_id.ok_or(CheckpointError::NotFound(CheckpointId(0)))?;
        let c0_len = self.records.get(&c0_id).ok_or(CheckpointError::NotFound(c0_id))?.token_len as usize;
        let plan = self.restore_checkpoint_internal(c0_id, c0_len, state, unmap_freed_sparse, context, start)?;
        self.enforce_cache_limits(Some(c0_id));
        Ok(plan)
    }

    fn capture_via_gpu(
        &self,
        ckpt_id: CheckpointId,
        token_len: u32,
        state: &TransformerState<B>,
        anchor: CheckpointAnchorKind,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(Vec<LayerStateSnapshot>, Vec<Option<NGramSnapshot>>), CheckpointError<B>> {
        let mut layer_snapshots = Vec::with_capacity(state.states().len());
        for layer_state in state.states() {
            let (conv_bytes, ssm_bytes) = layer_state.recurrent_byte_sizes();
            if conv_bytes > 0 {
                let is_empty = token_len == 0;
                if ssm_bytes > 0 {
                    layer_snapshots.push(LayerStateSnapshot::DeltaNet {
                        is_empty,
                        conv_bytes: Vec::new(),
                        ssm_bytes: Vec::new(),
                    });
                } else {
                    layer_snapshots.push(LayerStateSnapshot::ShortConv {
                        is_empty,
                        conv_bytes: Vec::new(),
                    });
                }
            } else {
                layer_snapshots.push(layer_state.snapshot_cpu().map_err(CheckpointError::Backend)?);
            }
        }

        let stream_op_snapshots = state
            .stream_ops()
            .iter()
            .map(|ops| ops.snapshot_cpu())
            .collect::<Result<Vec<_>, _>>()
            .map_err(CheckpointError::Backend)?;

        if let Some(manager) = &self.checkpoints {
            manager.save_checkpoint_with_encoder(ckpt_id, Some(anchor), |dest_bufs| {
                let mut rec_idx = 0usize;
                for layer_state in state.states() {
                    let (conv_bytes, _) = layer_state.recurrent_byte_sizes();
                    if conv_bytes > 0 {
                        let (dst_pri, dst_sec) =
                            dest_bufs.get_mut(rec_idx).ok_or(CheckpointError::LayerSpecMismatch)?;
                        let handled = layer_state
                            .snapshot_to_gpu(dst_pri, dst_sec.as_mut(), command_buffer)
                            .map_err(CheckpointError::Backend)?;
                        if !handled {
                            return Err(CheckpointError::LayerSpecMismatch);
                        }
                        rec_idx += 1;
                    }
                }
                if rec_idx != dest_bufs.len() {
                    return Err(CheckpointError::LayerSpecMismatch);
                }
                Ok(())
            })?;
        }

        Ok((layer_snapshots, stream_op_snapshots))
    }

    fn capture_via_cpu(
        &self,
        ckpt_id: CheckpointId,
        state: &TransformerState<B>,
        anchor: CheckpointAnchorKind,
    ) -> Result<(Vec<LayerStateSnapshot>, Vec<Option<NGramSnapshot>>), CheckpointError<B>> {
        let snap = state.snapshot_cpu().map_err(CheckpointError::Backend)?;
        let mut host_layers: Vec<(Vec<u8>, Option<Vec<u8>>)> = Vec::new();
        let mut metadata_layers = Vec::with_capacity(snap.layers.len());

        for (layer_idx, layer_snap) in snap.layers.into_iter().enumerate() {
            match layer_snap {
                LayerStateSnapshot::DeltaNet {
                    is_empty,
                    conv_bytes,
                    ssm_bytes,
                } => {
                    let (expected_conv, expected_ssm) = state.states()[layer_idx].recurrent_byte_sizes();
                    let pri = if is_empty {
                        vec![0u8; expected_conv]
                    } else {
                        conv_bytes
                    };
                    let sec = if is_empty {
                        vec![0u8; expected_ssm]
                    } else {
                        ssm_bytes
                    };
                    host_layers.push((pri, Some(sec)));
                    metadata_layers.push(LayerStateSnapshot::DeltaNet {
                        is_empty,
                        conv_bytes: Vec::new(),
                        ssm_bytes: Vec::new(),
                    });
                },
                LayerStateSnapshot::ShortConv {
                    is_empty,
                    conv_bytes,
                } => {
                    let (expected_conv, _) = state.states()[layer_idx].recurrent_byte_sizes();
                    let pri = if is_empty {
                        vec![0u8; expected_conv]
                    } else {
                        conv_bytes
                    };
                    host_layers.push((pri, None));
                    metadata_layers.push(LayerStateSnapshot::ShortConv {
                        is_empty,
                        conv_bytes: Vec::new(),
                    });
                },
                other => metadata_layers.push(other),
            }
        }

        if let Some(manager) = &self.checkpoints {
            let refs: Vec<(&[u8], Option<&[u8]>)> =
                host_layers.iter().map(|(pri, sec)| (pri.as_slice(), sec.as_deref())).collect();
            manager.restore_host_snapshot(ckpt_id, Some(anchor), &refs)?;
        }

        Ok((metadata_layers, snap.stream_ops))
    }

    fn restore_checkpoint_internal(
        &self,
        ckpt_id: CheckpointId,
        matched_tokens: usize,
        state: &mut TransformerState<B>,
        unmap_freed_sparse: bool,
        context: &B::Context,
        start: Instant,
    ) -> Result<PrefixResumePlan, CheckpointError<B>> {
        let record = self.records.get(&ckpt_id).ok_or(CheckpointError::NotFound(ckpt_id))?;
        if state.states().len() != record.layer_snapshots.len()
            || state.stream_ops().len() != record.stream_op_snapshots.len()
        {
            return Err(CheckpointError::LayerSpecMismatch);
        }

        let needs_gpu_copy = self.checkpoints.is_some()
            && record.layer_snapshots.iter().any(|snap| {
                matches!(
                    snap,
                    LayerStateSnapshot::DeltaNet {
                        is_empty: false,
                        ..
                    } | LayerStateSnapshot::ShortConv {
                        is_empty: false,
                        ..
                    }
                )
            });

        let lease = self.checkpoints.as_ref().map(|manager| manager.get_or_promote(ckpt_id)).transpose()?;

        let mut gpu_cb = if needs_gpu_copy {
            Some(context.create_command_buffer(Some("hybrid_ckpt_restore"), None).map_err(CheckpointError::Backend)?)
        } else {
            None
        };

        // Everything below mutates `state`; any failure past this point may leave it half
        // restored, so it is reset to empty (forcing a full replay) before the error is returned.
        let apply_result = (|| -> Result<usize, CheckpointError<B>> {
            let mut reclaimed_sparse_bytes = 0usize;
            let mut recurrent_idx = 0usize;

            for (layer_state, layer_snap) in state.states_mut().iter_mut().zip(record.layer_snapshots.iter()) {
                match layer_snap {
                    LayerStateSnapshot::Attention {
                        context_length,
                        rope_position,
                        ..
                    } => {
                        if !layer_state.try_restore_cpu(layer_snap).map_err(CheckpointError::Backend)? {
                            return Err(CheckpointError::NeedsReset);
                        }
                        let Some(reclaimed) = layer_state
                            .try_rewind_kv(*context_length, *rope_position, unmap_freed_sparse)
                            .map_err(CheckpointError::Backend)?
                        else {
                            return Err(CheckpointError::NeedsReset);
                        };
                        reclaimed_sparse_bytes += reclaimed;
                    },
                    LayerStateSnapshot::DeltaNet {
                        is_empty,
                        ..
                    }
                    | LayerStateSnapshot::ShortConv {
                        is_empty,
                        ..
                    } => {
                        if let (Some(lease), Some(cb)) = (lease.as_ref(), gpu_cb.as_mut()) {
                            let (src_pri, src_sec) =
                                lease.get(recurrent_idx).ok_or(CheckpointError::LayerSpecMismatch)?;
                            let handled = layer_state
                                .restore_from_gpu(src_pri, src_sec.as_ref(), *is_empty, cb)
                                .map_err(CheckpointError::Backend)?;
                            if !handled {
                                return Err(CheckpointError::LayerSpecMismatch);
                            }
                        } else {
                            layer_state.restore_cpu(layer_snap).map_err(CheckpointError::Backend)?;
                        }
                        recurrent_idx += 1;
                    },
                }
            }

            if let Some(cb) = gpu_cb.take() {
                let pending = cb.end_encoding().submit();
                // This method is synchronous and waits for GPU/offload completion. Async
                // callers must invoke it from `tokio::task::spawn_blocking`.
                futures::executor::block_on(pending.wait_until_completed()).map_err(CheckpointError::Backend)?;
            }

            for (stream_op_states, op_snapshot) in
                state.stream_ops_mut().iter_mut().zip(record.stream_op_snapshots.iter())
            {
                stream_op_states.restore_cpu(op_snapshot.as_ref()).map_err(CheckpointError::Backend)?;
            }

            state.set_context_length(record.token_len);
            Ok(reclaimed_sparse_bytes)
        })();
        drop(lease);

        let reclaimed_sparse_bytes = match apply_result {
            Ok(reclaimed) => reclaimed,
            Err(err) => {
                if let Err(reset_err) = reset_state_to_empty(state, unmap_freed_sparse) {
                    eprintln!("uzu: failed to reset state after partial checkpoint restore: {reset_err}");
                }
                return Err(err);
            },
        };

        let ckpt_len = record.token_len as usize;

        Ok(PrefixResumePlan {
            matched_tokens,
            restored_checkpoint_len: ckpt_len,
            replay_start: ckpt_len,
            reclaimed_sparse_bytes,
            restore_elapsed_us: start.elapsed().as_micros() as u64,
            live_fast_path: false,
        })
    }

    /// Resets `state` to empty (context length `0`, empty recurrent state, and unmapped sparse KV
    /// pages when `unmap_freed_sparse` is true), returning reclaimed sparse bytes.
    pub fn reset_state(
        &self,
        state: &mut TransformerState<B>,
        unmap_freed_sparse: bool,
    ) -> Result<usize, CheckpointError<B>> {
        reset_state_to_empty(state, unmap_freed_sparse)
    }

    /// Rewinds `lm_state` (including DeltaNet/ShortConv recurrent states, Attention KV, sparse KV
    /// physical pages via `MetalSparseBuffer::unmap_range`, and tracked token history) directly
    /// to pinned `Anchor C0`, returning a [`PrefixResumePlan`] and [`CompactionReport`].
    pub fn compact_language_model_to_anchor_c0(
        &mut self,
        lm_state: &mut crate::engine::language_model::state::LanguageModelState<B>,
        context: &B::Context,
    ) -> Result<(PrefixResumePlan, CompactionReport), CheckpointError<B>> {
        let pre_compaction_tokens = lm_state.transformer_state().context_length();
        let plan = self.rewind_to_anchor_c0(lm_state.transformer_state_mut(), true, context)?;
        lm_state.truncate_tokens(plan.restored_checkpoint_len);
        let report = CompactionReport {
            pre_compaction_tokens,
            anchor_c0_tokens: plan.restored_checkpoint_len,
            reclaimed_sparse_bytes: plan.reclaimed_sparse_bytes,
            rewind_elapsed_us: plan.restore_elapsed_us,
        };
        Ok((plan, report))
    }
}

fn reset_state_to_empty<B: Backend>(
    state: &mut TransformerState<B>,
    unmap_freed_sparse: bool,
) -> Result<usize, CheckpointError<B>> {
    let mut reclaimed_bytes = 0usize;
    for layer_state in state.states_mut().iter_mut() {
        let (conv_bytes, ssm_bytes) = layer_state.recurrent_byte_sizes();
        if conv_bytes > 0 {
            let empty_snap = if ssm_bytes > 0 {
                LayerStateSnapshot::DeltaNet {
                    is_empty: true,
                    conv_bytes: Vec::new(),
                    ssm_bytes: Vec::new(),
                }
            } else {
                LayerStateSnapshot::ShortConv {
                    is_empty: true,
                    conv_bytes: Vec::new(),
                }
            };
            layer_state.restore_cpu(&empty_snap).map_err(CheckpointError::Backend)?;
        } else {
            reclaimed_bytes += layer_state.rewind_kv(0, 0, unmap_freed_sparse).map_err(CheckpointError::Backend)?;
        }
    }
    let empty_ngram = NGramSnapshot {
        history: Vec::new(),
        conv_bytes: Vec::new(),
        is_empty: true,
    };
    for stream_op_states in state.stream_ops_mut().iter_mut() {
        // Only layers with an NGramInjectionState accept a snapshot; probe by checking snapshot_cpu.
        if stream_op_states.snapshot_cpu().map_err(CheckpointError::Backend)?.is_some() {
            stream_op_states.restore_cpu(Some(&empty_ngram)).map_err(CheckpointError::Backend)?;
        }
    }
    state.set_context_length(0);
    Ok(reclaimed_bytes)
}
