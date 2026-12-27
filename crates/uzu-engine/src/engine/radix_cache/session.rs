//! Session-level coordinator bridging [`UnifiedRadixCache`], [`TieredCheckpointManager`],
//! and [`TransformerState`] for hybrid Attention + DeltaNet/ShortConv prefix sharing and
//! deterministic rewind/resumption.

use std::{collections::HashMap, sync::Arc, time::Instant};

use crate::{
    backends::common::{
        Backend, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
    },
    encodable_block::{
        mixer::LayerStateSnapshot, stream_op::ngram_injection::NGramSnapshot, transformer::TransformerState,
    },
    engine::{
        governor::MemoryGovernor,
        radix_cache::{
            CheckpointAnchorKind, CheckpointError, CheckpointId, CheckpointLayerSpec, CheckpointPolicy, CheckpointTier,
            TieredCheckpointConfig, TieredCheckpointManager, UnifiedRadixCache,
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

/// Coordinates [`UnifiedRadixCache`], [`TieredCheckpointManager`], and [`TransformerState`]
/// across multi-turn coding sessions with mid-session retries and `Anchor C0` rewinds.
pub struct HybridPrefixCoordinator<B: Backend> {
    radix_cache: UnifiedRadixCache,
    checkpoints: Option<TieredCheckpointManager<B>>,
    policy: CheckpointPolicy,
    records: HashMap<CheckpointId, HybridCheckpointRecord>,
    anchor_c0_id: Option<CheckpointId>,
    branch_pending: bool,
    next_checkpoint_id: u64,
    tier2_max_bytes: usize,
    max_radix_nodes: usize,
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
        let checkpoints = if layer_specs.is_empty() {
            None
        } else {
            Some(TieredCheckpointManager::new(context.clone_arc(), governor, layer_specs, config)?)
        };

        Ok(Self {
            radix_cache: UnifiedRadixCache::default(),
            checkpoints,
            policy,
            records: HashMap::new(),
            anchor_c0_id: None,
            branch_pending: false,
            next_checkpoint_id: 1,
            tier2_max_bytes,
            max_radix_nodes,
        })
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
        let start = Instant::now();
        loop {
            let radix_match = self.radix_cache.match_prefix(target_tokens);

            let Some(ckpt_id) = radix_match.nearest_checkpoint_id else {
                // A cache match without a checkpoint is still useful: preserve the live
                // recurrent state and let the caller replay from the matched prefix.
                // Clearing to token zero here discarded reusable prefix work.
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
                });
            };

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
