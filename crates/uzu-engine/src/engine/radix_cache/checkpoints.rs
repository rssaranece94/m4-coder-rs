//! Two-tier asynchronous FP32 DeltaNet / recurrent state checkpoint manager.
//!
//! - **Tier 1 (Hot GPU Wired Slots):** Pre-allocated [`GlobalGpuBuffer`](crate::backends::common::GlobalGpuBuffer)
//!   pairs per recurrent layer (`hot_gpu_slots`, default `16`), accounted against
//!   [`MemoryGovernor`](crate::engine::governor::MemoryGovernor) under [`ModelRole::DeltaNetCheckpoints`].
//!   [`CheckpointAnchorKind::PinnedAnchorC0`] checkpoints are permanently pinned in Tier 1.
//! - **Tier 2 (Cold Pageable Host RAM):** Pageable `Vec<u8>` snapshots outside the wired GPU cap.
//! - **Async 2-Slot Staging Ring:** Evicted unpinned Tier 1 slots are GPU-copied into a
//!   [`GlobalBufferCpuGpu`](crate::backends::common::GlobalBufferCpuGpu)-backed staging ring
//!   (`staging_ring_slots`, default `2`) and drained to Tier 2 host RAM by a dedicated background
//!   `std::thread` so prefill never stalls on host copies.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    ops::Deref,
    sync::{
        Arc,
        mpsc::{self, Sender},
    },
    thread::{self, JoinHandle},
};

use derive_more::Debug;
use parking_lot::{Condvar, Mutex};
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Buffer, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, CpuBuffer,
        GlobalBufferCpuGpu,
    },
    engine::{
        governor::{MemoryGovernor, MemoryGovernorError, ModelRole},
        radix_cache::tree::{CheckpointAnchorKind, CheckpointId},
    },
};

/// Default number of wired GPU checkpoint slots in Tier 1 (`16 × 61.88 MiB ≈ 0.97 GiB`).
pub const DEFAULT_HOT_GPU_SLOTS: usize = 16;

/// Default number of staging buffers in the GPU -> Host async offload ring.
pub const DEFAULT_STAGING_RING_SLOTS: usize = 2;

/// Default model identifier used when reserving wired GPU checkpoint memory in [`MemoryGovernor`].
pub const DEFAULT_GOVERNOR_MODEL_ID: &str = "deltanet_checkpoints";

/// Per-layer GPU buffer pair `(primary_state, optional_secondary_state)` for a checkpoint slot.
pub type CheckpointGpuBuffers<B> = Vec<(<B as Backend>::GlobalGpuBuffer, Option<<B as Backend>::GlobalGpuBuffer>)>;

/// Storage tier where a checkpoint currently resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckpointTier {
    /// Resident in wired Tier 1 GPU buffers.
    HotGpu,
    /// Evicted from Tier 1 and currently offloading through the staging ring to Tier 2.
    StagingOffload,
    /// Resident in pageable Tier 2 host RAM (`Vec<u8>`).
    ColdHost,
}

/// Byte sizes for one recurrent/DeltaNet layer's checkpoint buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointLayerSpec {
    /// Byte size of the primary state tensor (e.g. FP32 DeltaNet state matrix `S`).
    pub primary_bytes: usize,
    /// Optional byte size of a secondary state tensor (e.g. causal conv1d ring buffer).
    pub secondary_bytes: Option<usize>,
}

impl CheckpointLayerSpec {
    /// Returns the total byte size required for this layer.
    pub fn total_bytes(&self) -> usize {
        self.primary_bytes.saturating_add(self.secondary_bytes.unwrap_or(0))
    }
}

/// Configuration for [`TieredCheckpointManager`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TieredCheckpointConfig {
    /// Number of hot wired GPU checkpoint slots in Tier 1 (default `16`).
    pub hot_gpu_slots: usize,
    /// Number of staging ring slots for async GPU -> Host offload (default `2`).
    pub staging_ring_slots: usize,
    /// Identifier passed to [`MemoryGovernor::try_reserve`] (default `"deltanet_checkpoints"`).
    pub governor_model_id: String,
}

impl Default for TieredCheckpointConfig {
    fn default() -> Self {
        Self {
            hot_gpu_slots: DEFAULT_HOT_GPU_SLOTS,
            staging_ring_slots: DEFAULT_STAGING_RING_SLOTS,
            governor_model_id: DEFAULT_GOVERNOR_MODEL_ID.to_string(),
        }
    }
}

/// Point-in-time telemetry for [`TieredCheckpointManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CheckpointManagerStats {
    pub hot_gpu_slots_total: usize,
    pub hot_gpu_slots_used: usize,
    pub hot_gpu_slots_pinned: usize,
    pub staging_ring_slots_total: usize,
    pub staging_ring_slots_busy: usize,
    pub pending_offloads: usize,
    pub cold_host_snapshots: usize,
    pub cold_host_bytes: usize,
    pub governor_reserved_bytes: usize,
    pub offloads_completed: u64,
    pub promotions_completed: u64,
}

/// Errors returned by [`TieredCheckpointManager`] operations.
#[derive(Debug, Error)]
pub enum CheckpointError<B: Backend> {
    #[error("invalid checkpoint configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("memory governor refused checkpoint reservation: {0}")]
    Governor(#[from] MemoryGovernorError),
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("checkpoint {0:?} not found in Tier 1 or Tier 2")]
    NotFound(CheckpointId),
    #[error("checkpoint {0:?} is currently leased or updating and cannot be modified")]
    SlotBusy(CheckpointId),
    #[error("all {hot_slots} Tier 1 GPU slots are pinned and cannot be evicted")]
    AllHotSlotsPinned {
        hot_slots: usize,
    },
    #[error("layer specification mismatch for checkpoint operation")]
    LayerSpecMismatch,
    #[error("background offload worker exited unexpectedly")]
    WorkerDisconnected,
}

#[derive(Clone)]
struct Tier2Snapshot {
    anchor: Option<CheckpointAnchorKind>,
    pinned: bool,
    layers: Vec<(Vec<u8>, Option<Vec<u8>>)>,
}

impl Tier2Snapshot {
    fn byte_len(&self) -> usize {
        self.layers
            .iter()
            .map(|(pri, sec)| pri.len().saturating_add(sec.as_ref().map_or(0, Vec::len)))
            .sum()
    }
}

struct Tier1Entry<B: Backend> {
    slot_idx: usize,
    buffers: Option<Arc<CheckpointGpuBuffers<B>>>,
    anchor: Option<CheckpointAnchorKind>,
    pinned: bool,
    last_accessed_tick: u64,
    lease_count: usize,
}

struct PoolState<B: Backend> {
    tick: u64,
    tier1_entries: HashMap<CheckpointId, Tier1Entry<B>>,
    free_tier1_slots: Vec<(usize, Arc<CheckpointGpuBuffers<B>>)>,
    staging_slots: Vec<Option<CheckpointGpuBuffers<B>>>,
    free_staging_slots: VecDeque<usize>,
    pending_offloads: HashSet<CheckpointId>,
    cancelled_offloads: HashSet<CheckpointId>,
    tier2_host: HashMap<CheckpointId, Tier2Snapshot>,
    offloads_completed: u64,
    promotions_completed: u64,
}

struct ManagerInner<B: Backend> {
    context: Arc<B::Context>,
    layer_specs: Vec<CheckpointLayerSpec>,
    hot_gpu_slots: usize,
    staging_ring_slots: usize,
    state: Mutex<PoolState<B>>,
    staging_cv: Condvar,
    offload_cv: Condvar,
}

struct OffloadJob<B: Backend> {
    id: CheckpointId,
    anchor: Option<CheckpointAnchorKind>,
    pinned: bool,
    staging_idx: usize,
    buffers: CheckpointGpuBuffers<B>,
}

/// RAII lease granting zero-copy read access to a hot Tier 1 GPU checkpoint slot.
///
/// The underlying Tier 1 slot cannot be evicted or overwritten while this lease is alive.
pub struct HotCheckpointLease<B: Backend> {
    id: CheckpointId,
    tier_before_access: CheckpointTier,
    buffers: Option<Arc<CheckpointGpuBuffers<B>>>,
    inner: Arc<ManagerInner<B>>,
}

impl<B: Backend> HotCheckpointLease<B> {
    /// Returns the checkpoint ID represented by this lease.
    pub fn id(&self) -> CheckpointId {
        self.id
    }

    /// Returns the tier where the checkpoint lived immediately before this access
    /// (`HotGpu` on a cache hit, `ColdHost` when promoted from Tier 2).
    pub fn tier_before_access(&self) -> CheckpointTier {
        self.tier_before_access
    }

    /// Returns a slice of `(primary, optional_secondary)` GPU buffers for all layers.
    pub fn buffers(&self) -> &CheckpointGpuBuffers<B> {
        self.buffers.as_deref().expect("lease buffers valid until Drop")
    }
}

impl<B: Backend> Deref for HotCheckpointLease<B> {
    type Target = CheckpointGpuBuffers<B>;

    fn deref(&self) -> &Self::Target {
        self.buffers()
    }
}

impl<B: Backend> Drop for HotCheckpointLease<B> {
    fn drop(&mut self) {
        let mut state = self.inner.state.lock();
        // Drop our Arc clone while holding the state lock BEFORE decrementing `lease_count`
        // so any thread observing `lease_count == 0` is guaranteed `Arc::strong_count == 1`.
        drop(self.buffers.take());
        if let Some(entry) = state.tier1_entries.get_mut(&self.id) {
            entry.lease_count = entry.lease_count.saturating_sub(1);
        }
        self.inner.offload_cv.notify_all();
    }
}

/// Manages a fixed pool of wired Tier 1 GPU checkpoint slots backed by async-offloaded
/// Tier 2 pageable host RAM snapshots.
pub struct TieredCheckpointManager<B: Backend> {
    inner: Arc<ManagerInner<B>>,
    governor: Arc<MemoryGovernor>,
    governor_model_id: String,
    reserved_bytes: usize,
    worker_tx: Option<Sender<OffloadJob<B>>>,
    worker_handle: Option<JoinHandle<()>>,
}

impl<B: Backend> TieredCheckpointManager<B> {
    /// Allocates Tier 1 GPU slots + 2-slot CPU-GPU staging ring, reserves wired GPU capacity
    /// with [`MemoryGovernor`], and starts the background offload worker thread.
    pub fn new(
        context: Arc<B::Context>,
        governor: Arc<MemoryGovernor>,
        layer_specs: Vec<CheckpointLayerSpec>,
        config: TieredCheckpointConfig,
    ) -> Result<Self, CheckpointError<B>> {
        if config.hot_gpu_slots == 0 {
            return Err(CheckpointError::InvalidConfig("hot_gpu_slots must be >= 1"));
        }
        if config.staging_ring_slots == 0 {
            return Err(CheckpointError::InvalidConfig("staging_ring_slots must be >= 1"));
        }
        if layer_specs.is_empty() || layer_specs.iter().any(|s| s.primary_bytes == 0) {
            return Err(CheckpointError::InvalidConfig(
                "layer_specs must be non-empty with non-zero primary_bytes",
            ));
        }

        let slot_bytes: usize = layer_specs
            .iter()
            .try_fold(0usize, |acc, spec| acc.checked_add(spec.total_bytes()))
            .ok_or(CheckpointError::InvalidConfig("checkpoint byte size overflow"))?;
        let reserved_bytes = slot_bytes
            .checked_mul(config.hot_gpu_slots)
            .ok_or(CheckpointError::InvalidConfig("total hot pool byte size overflow"))?;

        governor.try_reserve(&config.governor_model_id, ModelRole::DeltaNetCheckpoints, reserved_bytes)?;

        // Roll back the governor reservation cleanly if backend buffer allocation fails.
        let alloc_result = (|| -> Result<_, CheckpointError<B>> {
            let mut free_tier1_slots = Vec::with_capacity(config.hot_gpu_slots);
            for slot_idx in 0..config.hot_gpu_slots {
                let bufs = allocate_gpu_slot::<B>(&context, &layer_specs)?;
                free_tier1_slots.push((slot_idx, Arc::new(bufs)));
            }

            let mut staging_slots = Vec::with_capacity(config.staging_ring_slots);
            let mut free_staging_slots = VecDeque::with_capacity(config.staging_ring_slots);
            for stg_idx in 0..config.staging_ring_slots {
                let bufs = allocate_staging_slot::<B>(&context, &layer_specs)?;
                staging_slots.push(Some(bufs));
                free_staging_slots.push_back(stg_idx);
            }

            Ok((free_tier1_slots, staging_slots, free_staging_slots))
        })();

        let (free_tier1_slots, staging_slots, free_staging_slots) = match alloc_result {
            Ok(ok) => ok,
            Err(err) => {
                governor.release(&config.governor_model_id, ModelRole::DeltaNetCheckpoints, reserved_bytes);
                return Err(err);
            },
        };

        let inner = Arc::new(ManagerInner {
            context,
            layer_specs,
            hot_gpu_slots: config.hot_gpu_slots,
            staging_ring_slots: config.staging_ring_slots,
            state: Mutex::new(PoolState {
                tick: 0,
                tier1_entries: HashMap::new(),
                free_tier1_slots,
                staging_slots,
                free_staging_slots,
                pending_offloads: HashSet::new(),
                cancelled_offloads: HashSet::new(),
                tier2_host: HashMap::new(),
                offloads_completed: 0,
                promotions_completed: 0,
            }),
            staging_cv: Condvar::new(),
            offload_cv: Condvar::new(),
        });

        let (worker_tx, worker_rx) = mpsc::channel::<OffloadJob<B>>();
        let worker_inner = Arc::clone(&inner);
        let worker_handle = thread::Builder::new()
            .name("deltanet-ckpt-offload".to_string())
            .spawn(move || offload_worker_loop(worker_inner, worker_rx))
            .map_err(|_| CheckpointError::InvalidConfig("failed to spawn offload worker thread"))?;

        Ok(Self {
            inner,
            governor,
            governor_model_id: config.governor_model_id,
            reserved_bytes,
            worker_tx: Some(worker_tx),
            worker_handle: Some(worker_handle),
        })
    }

    /// Returns the configured layer byte specifications.
    pub fn layer_specs(&self) -> &[CheckpointLayerSpec] {
        &self.inner.layer_specs
    }

    /// Returns the total wired GPU bytes reserved with [`MemoryGovernor`].
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    /// Captures GPU state from `source_buffers` into a hot Tier 1 slot under `id`.
    ///
    /// If Tier 1 is full, the least-recently-used unpinned slot is copied into the 2-slot
    /// staging ring and offloaded asynchronously to Tier 2 host RAM.
    pub fn save_checkpoint(
        &self,
        id: CheckpointId,
        anchor: Option<CheckpointAnchorKind>,
        source_buffers: &[(&B::GlobalGpuBuffer, Option<&B::GlobalGpuBuffer>)],
    ) -> Result<CheckpointTier, CheckpointError<B>> {
        validate_gpu_refs::<B>(&self.inner.layer_specs, source_buffers)?;
        self.save_checkpoint_with_encoder(id, anchor, |dest_mut| {
            gpu_copy_checkpoint::<B>(&self.inner.context, source_buffers, dest_mut, "ckpt_capture")
        })
    }

    /// Acquires a hot Tier 1 slot under `id` (staging/offloading an LRU unpinned victim if
    /// full) and invokes `encode_into_slot` to populate the slot buffers.
    pub fn save_checkpoint_with_encoder<F>(
        &self,
        id: CheckpointId,
        anchor: Option<CheckpointAnchorKind>,
        encode_into_slot: F,
    ) -> Result<CheckpointTier, CheckpointError<B>>
    where
        F: FnOnce(&mut CheckpointGpuBuffers<B>) -> Result<(), CheckpointError<B>>,
    {
        let pinned = matches!(anchor, Some(CheckpointAnchorKind::PinnedAnchorC0));

        // Phase 1: Acquire a destination Tier 1 slot (reusing in-place, popping free, or
        // staging an LRU unpinned victim).
        let (slot_idx, mut dest_arc, eviction_prep) = {
            let mut state = self.inner.state.lock();
            loop {
                if state.pending_offloads.contains(&id) {
                    self.inner.offload_cv.wait(&mut state);
                    continue;
                }

                // If `id` is already hot in Tier 1, overwrite in place.
                if let Some(existing) = state.tier1_entries.get_mut(&id) {
                    if existing.lease_count > 0 {
                        return Err(CheckpointError::SlotBusy(id));
                    }
                    let Some(arc) = existing.buffers.take() else {
                        self.inner.offload_cv.wait(&mut state);
                        continue;
                    };
                    let idx = existing.slot_idx;
                    break (idx, arc, None);
                }

                // Drop any stale Tier 2 entry since `id` is being overwritten.
                state.tier2_host.remove(&id);

                if let Some((idx, arc)) = state.free_tier1_slots.pop() {
                    break (idx, arc, None);
                }

                // Tier 1 full: select LRU unpinned, unleased slot and pair it with a free staging slot.
                let victim_id = find_lru_evictable(&state.tier1_entries)
                    .ok_or(CheckpointError::AllHotSlotsPinned {
                        hot_slots: self.inner.hot_gpu_slots,
                    })?;

                let Some(stg_idx) = state.free_staging_slots.pop_front() else {
                    self.inner.staging_cv.wait(&mut state);
                    continue;
                };
                let stg_bufs = state.staging_slots[stg_idx]
                    .take()
                    .expect("free staging slot must hold buffers");
                let victim = state.tier1_entries.remove(&victim_id).expect("victim present");
                let victim_arc = victim.buffers.expect("victim buffers present");
                state.pending_offloads.insert(victim_id);
                state.cancelled_offloads.remove(&victim_id);

                break (
                    victim.slot_idx,
                    victim_arc,
                    Some((victim_id, victim.anchor, victim.pinned, victim.last_accessed_tick, stg_idx, stg_bufs)),
                );
            }
        };

        // Phase 2: Perform GPU copies outside the state mutex.
        if let Some((victim_id, victim_anchor, victim_pinned, victim_tick, stg_idx, mut stg_bufs)) = eviction_prep {
            let copy_res = {
                let src_refs = buffers_as_refs::<B>(&dest_arc);
                gpu_copy_checkpoint::<B>(&self.inner.context, &src_refs, &mut stg_bufs, "ckpt_stage_offload")
            };
            if let Err(err) = copy_res {
                let mut state = self.inner.state.lock();
                state.pending_offloads.remove(&victim_id);
                state.staging_slots[stg_idx] = Some(stg_bufs);
                state.free_staging_slots.push_back(stg_idx);
                state.tier1_entries.insert(
                    victim_id,
                    Tier1Entry {
                        slot_idx,
                        buffers: Some(dest_arc),
                        anchor: victim_anchor,
                        pinned: victim_pinned,
                        last_accessed_tick: victim_tick,
                        lease_count: 0,
                    },
                );
                self.inner.staging_cv.notify_all();
                self.inner.offload_cv.notify_all();
                return Err(err);
            }

            let job = OffloadJob {
                id: victim_id,
                anchor: victim_anchor,
                pinned: victim_pinned,
                staging_idx: stg_idx,
                buffers: stg_bufs,
            };
            let send_ok = self.worker_tx.as_ref().is_some_and(|tx| tx.send(job).is_ok());
            if !send_ok {
                let mut state = self.inner.state.lock();
                state.pending_offloads.remove(&victim_id);
                state.tier1_entries.insert(
                    victim_id,
                    Tier1Entry {
                        slot_idx,
                        buffers: Some(dest_arc),
                        anchor: victim_anchor,
                        pinned: victim_pinned,
                        last_accessed_tick: victim_tick,
                        lease_count: 0,
                    },
                );
                self.inner.offload_cv.notify_all();
                return Err(CheckpointError::WorkerDisconnected);
            }
        }

        let write_res = {
            let dest_mut = Arc::get_mut(&mut dest_arc).expect("exclusive Tier 1 slot buffers");
            encode_into_slot(dest_mut)
        };
        if let Err(err) = write_res {
            let mut state = self.inner.state.lock();
            if let Some(existing) = state.tier1_entries.get_mut(&id) {
                existing.buffers = Some(dest_arc);
            } else {
                state.free_tier1_slots.push((slot_idx, dest_arc));
            }
            self.inner.offload_cv.notify_all();
            return Err(err);
        }

        // Phase 3: Commit entry in Tier 1.
        {
            let mut state = self.inner.state.lock();
            state.tick = state.tick.wrapping_add(1);
            let now = state.tick;
            if let Some(existing) = state.tier1_entries.get_mut(&id) {
                existing.buffers = Some(dest_arc);
                if anchor.is_some() {
                    existing.anchor = anchor;
                }
                existing.pinned |= pinned;
                existing.last_accessed_tick = now;
            } else {
                state.tier1_entries.insert(
                    id,
                    Tier1Entry {
                        slot_idx,
                        buffers: Some(dest_arc),
                        anchor,
                        pinned,
                        last_accessed_tick: now,
                        lease_count: 0,
                    },
                );
            }
            self.inner.offload_cv.notify_all();
        }

        Ok(CheckpointTier::HotGpu)
    }

    /// Returns a zero-copy Tier 1 lease for `id`, promoting it from Tier 2 pageable host RAM
    /// (via `create_buffer_cpu_gpu` + `handoff`) if currently cold.
    pub fn get_or_promote(
        &self,
        id: CheckpointId,
    ) -> Result<HotCheckpointLease<B>, CheckpointError<B>> {
        enum AcquireOutcome<B: Backend> {
            Hit(Arc<CheckpointGpuBuffers<B>>),
            Promote {
                snapshot: Tier2Snapshot,
                slot_idx: usize,
                dest_arc: Arc<CheckpointGpuBuffers<B>>,
                eviction_prep: Option<(
                    CheckpointId,
                    Option<CheckpointAnchorKind>,
                    bool,
                    u64,
                    usize,
                    CheckpointGpuBuffers<B>,
                )>,
            },
        }

        let outcome: AcquireOutcome<B> = {
            let mut state = self.inner.state.lock();
            loop {
                if state.tier1_entries.contains_key(&id) {
                    if state.tier1_entries.get(&id).and_then(|e| e.buffers.as_ref()).is_none() {
                        self.inner.offload_cv.wait(&mut state);
                        continue;
                    }
                    let next_tick = state.tick.wrapping_add(1);
                    state.tick = next_tick;
                    let entry = state.tier1_entries.get_mut(&id).expect("checked");
                    let arc = Arc::clone(entry.buffers.as_ref().expect("checked"));
                    entry.last_accessed_tick = next_tick;
                    entry.lease_count += 1;
                    break AcquireOutcome::Hit(arc);
                }

                if state.pending_offloads.contains(&id) {
                    self.inner.offload_cv.wait(&mut state);
                    continue;
                }

                if !state.tier2_host.contains_key(&id) {
                    return Err(CheckpointError::NotFound(id));
                }

                // Select/evict a Tier 1 slot before removing `id` from `tier2_host` so waiting
                // on `staging_cv` never leaves `id` missing from both maps.
                if let Some((slot_idx, dest_arc)) = state.free_tier1_slots.pop() {
                    let snapshot = state.tier2_host.remove(&id).expect("snapshot checked above");
                    break AcquireOutcome::Promote {
                        snapshot,
                        slot_idx,
                        dest_arc,
                        eviction_prep: None,
                    };
                }

                let victim_id = find_lru_evictable(&state.tier1_entries)
                    .ok_or(CheckpointError::AllHotSlotsPinned {
                        hot_slots: self.inner.hot_gpu_slots,
                    })?;
                let Some(stg_idx) = state.free_staging_slots.pop_front() else {
                    self.inner.staging_cv.wait(&mut state);
                    continue;
                };
                let stg_bufs = state.staging_slots[stg_idx]
                    .take()
                    .expect("free staging slot must hold buffers");
                let victim = state.tier1_entries.remove(&victim_id).expect("victim present");
                let victim_arc = victim.buffers.expect("victim buffers present");
                state.pending_offloads.insert(victim_id);
                state.cancelled_offloads.remove(&victim_id);

                let snapshot = state.tier2_host.remove(&id).expect("snapshot checked above");
                break AcquireOutcome::Promote {
                    snapshot,
                    slot_idx: victim.slot_idx,
                    dest_arc: victim_arc,
                    eviction_prep: Some((
                        victim_id,
                        victim.anchor,
                        victim.pinned,
                        victim.last_accessed_tick,
                        stg_idx,
                        stg_bufs,
                    )),
                };
            }
        };

        let (snapshot, slot_idx, mut dest_arc, eviction_prep) = match outcome {
            AcquireOutcome::Hit(arc) => {
                return Ok(HotCheckpointLease {
                    id,
                    tier_before_access: CheckpointTier::HotGpu,
                    buffers: Some(arc),
                    inner: Arc::clone(&self.inner),
                });
            },
            AcquireOutcome::Promote {
                snapshot,
                slot_idx,
                dest_arc,
                eviction_prep,
            } => (snapshot, slot_idx, dest_arc, eviction_prep),
        };

        if let Some((victim_id, victim_anchor, victim_pinned, victim_tick, stg_idx, mut stg_bufs)) = eviction_prep {
            let copy_res = {
                let src_refs = buffers_as_refs::<B>(&dest_arc);
                gpu_copy_checkpoint::<B>(&self.inner.context, &src_refs, &mut stg_bufs, "ckpt_promote_stage")
            };
            if let Err(err) = copy_res {
                let mut state = self.inner.state.lock();
                state.pending_offloads.remove(&victim_id);
                state.staging_slots[stg_idx] = Some(stg_bufs);
                state.free_staging_slots.push_back(stg_idx);
                state.tier1_entries.insert(
                    victim_id,
                    Tier1Entry {
                        slot_idx,
                        buffers: Some(dest_arc),
                        anchor: victim_anchor,
                        pinned: victim_pinned,
                        last_accessed_tick: victim_tick,
                        lease_count: 0,
                    },
                );
                state.tier2_host.insert(id, snapshot);
                self.inner.staging_cv.notify_all();
                self.inner.offload_cv.notify_all();
                return Err(err);
            }

            let job = OffloadJob {
                id: victim_id,
                anchor: victim_anchor,
                pinned: victim_pinned,
                staging_idx: stg_idx,
                buffers: stg_bufs,
            };
            let send_ok = self.worker_tx.as_ref().is_some_and(|tx| tx.send(job).is_ok());
            if !send_ok {
                let mut state = self.inner.state.lock();
                state.pending_offloads.remove(&victim_id);
                state.tier1_entries.insert(
                    victim_id,
                    Tier1Entry {
                        slot_idx,
                        buffers: Some(dest_arc),
                        anchor: victim_anchor,
                        pinned: victim_pinned,
                        last_accessed_tick: victim_tick,
                        lease_count: 0,
                    },
                );
                state.tier2_host.insert(id, snapshot);
                self.inner.offload_cv.notify_all();
                return Err(CheckpointError::WorkerDisconnected);
            }
        }

        let upload_res = {
            let dest_mut = Arc::get_mut(&mut dest_arc).expect("exclusive Tier 1 slot buffers");
            upload_host_layers::<B>(&self.inner.context, &snapshot.layers, dest_mut)
        };
        if let Err(err) = upload_res {
            let mut state = self.inner.state.lock();
            state.free_tier1_slots.push((slot_idx, dest_arc));
            state.tier2_host.insert(id, snapshot);
            self.inner.offload_cv.notify_all();
            return Err(err);
        }

        let lease_arc = Arc::clone(&dest_arc);
        {
            let mut state = self.inner.state.lock();
            state.tick = state.tick.wrapping_add(1);
            let now = state.tick;
            state.promotions_completed += 1;
            state.tier1_entries.insert(
                id,
                Tier1Entry {
                    slot_idx,
                    buffers: Some(dest_arc),
                    anchor: snapshot.anchor,
                    pinned: snapshot.pinned,
                    last_accessed_tick: now,
                    lease_count: 1,
                },
            );
            self.inner.offload_cv.notify_all();
        }

        Ok(HotCheckpointLease {
            id,
            tier_before_access: CheckpointTier::ColdHost,
            buffers: Some(lease_arc),
            inner: Arc::clone(&self.inner),
        })
    }

    /// Promotes `id` if cold and GPU-copies its buffers into `dst`.
    ///
    /// Returns the tier where the checkpoint resided prior to restoration.
    pub fn restore_into(
        &self,
        id: CheckpointId,
        dst: &mut [(&mut B::GlobalGpuBuffer, Option<&mut B::GlobalGpuBuffer>)],
    ) -> Result<CheckpointTier, CheckpointError<B>> {
        if dst.len() != self.inner.layer_specs.len() {
            return Err(CheckpointError::LayerSpecMismatch);
        }
        let lease = self.get_or_promote(id)?;
        let tier = lease.tier_before_access();

        let mut cb = self
            .inner
            .context
            .create_command_buffer(Some("ckpt_restore_into"), None)
            .map_err(CheckpointError::Backend)?;
        for ((src_pri, src_sec), (dst_pri, dst_sec)) in lease.buffers().iter().zip(dst.iter_mut()) {
            cb.encode_copy(src_pri, &mut **dst_pri);
            match (src_sec, dst_sec) {
                (Some(s), Some(d)) => cb.encode_copy(s, &mut **d),
                (None, None) => {},
                _ => return Err(CheckpointError::LayerSpecMismatch),
            }
        }
        let pending = cb.end_encoding().submit();
        futures::executor::block_on(pending.wait_until_completed()).map_err(CheckpointError::Backend)?;
        Ok(tier)
    }

    /// Synchronously reads `id`'s state bytes from Tier 1 or Tier 2 for deterministic verification.
    pub fn capture_host_snapshot(
        &self,
        id: CheckpointId,
    ) -> Result<Vec<(Vec<u8>, Option<Vec<u8>>)>, CheckpointError<B>> {
        let maybe_hot: Option<Arc<CheckpointGpuBuffers<B>>> = {
            let mut state = self.inner.state.lock();
            loop {
                if let Some(entry) = state.tier1_entries.get(&id) {
                    let Some(arc) = entry.buffers.as_ref().map(Arc::clone) else {
                        self.inner.offload_cv.wait(&mut state);
                        continue;
                    };
                    break Some(arc);
                }
                if state.pending_offloads.contains(&id) {
                    self.inner.offload_cv.wait(&mut state);
                    continue;
                }
                if let Some(snapshot) = state.tier2_host.get(&id) {
                    return Ok(snapshot.layers.clone());
                }
                return Err(CheckpointError::NotFound(id));
            }
        };

        let hot_arc = maybe_hot.expect("hot arc");
        copyout_checkpoint_buffers::<B>(&self.inner.context, &hot_arc)
    }

    /// Synchronously uploads a host byte snapshot directly into a Tier 1 GPU slot via
    /// `create_buffer_cpu_gpu` + `handoff`.
    pub fn restore_host_snapshot(
        &self,
        id: CheckpointId,
        anchor: Option<CheckpointAnchorKind>,
        layers: &[(&[u8], Option<&[u8]>)],
    ) -> Result<(), CheckpointError<B>> {
        if layers.len() != self.inner.layer_specs.len() {
            return Err(CheckpointError::LayerSpecMismatch);
        }
        let mut gpu_staging = Vec::with_capacity(layers.len());
        for (spec, (pri, sec)) in self.inner.layer_specs.iter().zip(layers.iter()) {
            if pri.len() != spec.primary_bytes {
                return Err(CheckpointError::LayerSpecMismatch);
            }
            let mut pri_cpu_gpu = self
                .inner
                .context
                .create_buffer_cpu_gpu(spec.primary_bytes)
                .map_err(CheckpointError::Backend)?;
            pri_cpu_gpu.copyin(pri);
            let pri_gpu = pri_cpu_gpu.handoff().map_err(CheckpointError::Backend)?;

            let sec_gpu = match (spec.secondary_bytes, sec) {
                (Some(expected), Some(bytes)) => {
                    if bytes.len() != expected {
                        return Err(CheckpointError::LayerSpecMismatch);
                    }
                    let mut sec_cpu_gpu = self
                        .inner
                        .context
                        .create_buffer_cpu_gpu(expected)
                        .map_err(CheckpointError::Backend)?;
                    sec_cpu_gpu.copyin(bytes);
                    Some(sec_cpu_gpu.handoff().map_err(CheckpointError::Backend)?)
                },
                (None, None) => None,
                _ => return Err(CheckpointError::LayerSpecMismatch),
            };
            gpu_staging.push((pri_gpu, sec_gpu));
        }

        let refs = buffers_as_refs::<B>(&gpu_staging);
        self.save_checkpoint(id, anchor, &refs)?;
        Ok(())
    }

    /// Blocks until all queued async offloads finish writing to Tier 2 host RAM and release
    /// their staging ring slots.
    pub fn flush_async_offloads(&self) {
        let mut state = self.inner.state.lock();
        while !state.pending_offloads.is_empty() {
            self.inner.offload_cv.wait(&mut state);
        }
    }

    /// Returns the current storage tier of `id`, if present.
    pub fn tier_of(
        &self,
        id: CheckpointId,
    ) -> Option<CheckpointTier> {
        let state = self.inner.state.lock();
        if state.tier1_entries.contains_key(&id) {
            Some(CheckpointTier::HotGpu)
        } else if state.pending_offloads.contains(&id) {
            Some(CheckpointTier::StagingOffload)
        } else if state.tier2_host.contains_key(&id) {
            Some(CheckpointTier::ColdHost)
        } else {
            None
        }
    }

    /// Pins `id` so it cannot be evicted from Tier 1 (if present).
    pub fn pin(
        &self,
        id: CheckpointId,
    ) -> Result<(), CheckpointError<B>> {
        let mut state = self.inner.state.lock();
        while state.pending_offloads.contains(&id) {
            self.inner.offload_cv.wait(&mut state);
        }
        if let Some(entry) = state.tier1_entries.get_mut(&id) {
            entry.pinned = true;
            return Ok(());
        }
        if let Some(snap) = state.tier2_host.get_mut(&id) {
            snap.pinned = true;
            return Ok(());
        }
        Err(CheckpointError::NotFound(id))
    }

    /// Unpins `id` unless it is a [`CheckpointAnchorKind::PinnedAnchorC0`] anchor.
    pub fn unpin(
        &self,
        id: CheckpointId,
    ) -> Result<(), CheckpointError<B>> {
        let mut state = self.inner.state.lock();
        while state.pending_offloads.contains(&id) {
            self.inner.offload_cv.wait(&mut state);
        }
        if let Some(entry) = state.tier1_entries.get_mut(&id) {
            if !matches!(entry.anchor, Some(CheckpointAnchorKind::PinnedAnchorC0)) {
                entry.pinned = false;
            }
            return Ok(());
        }
        if let Some(snap) = state.tier2_host.get_mut(&id) {
            if !matches!(snap.anchor, Some(CheckpointAnchorKind::PinnedAnchorC0)) {
                snap.pinned = false;
            }
            return Ok(());
        }
        Err(CheckpointError::NotFound(id))
    }

    /// Removes `id` from Tier 1 or Tier 2, cancelling any in-flight offload.
    pub fn remove(
        &self,
        id: CheckpointId,
    ) -> bool {
        let mut state = self.inner.state.lock();
        if let Some(entry) = state.tier1_entries.get(&id) {
            if entry.lease_count > 0 {
                return false;
            }
            let entry = state.tier1_entries.remove(&id).expect("checked");
            if let Some(bufs) = entry.buffers {
                state.free_tier1_slots.push((entry.slot_idx, bufs));
            }
            return true;
        }
        if state.pending_offloads.contains(&id) {
            state.cancelled_offloads.insert(id);
            while state.pending_offloads.contains(&id) {
                self.inner.offload_cv.wait(&mut state);
            }
            return true;
        }
        state.tier2_host.remove(&id).is_some()
    }

    /// Returns a consistent snapshot of Tier 1, staging ring, and Tier 2 telemetry.
    pub fn stats(&self) -> CheckpointManagerStats {
        let state = self.inner.state.lock();
        let cold_host_bytes: usize = state.tier2_host.values().map(Tier2Snapshot::byte_len).sum();
        let hot_gpu_slots_pinned = state.tier1_entries.values().filter(|e| e.pinned).count();
        let staging_busy = self.inner.staging_ring_slots.saturating_sub(state.free_staging_slots.len());
        CheckpointManagerStats {
            hot_gpu_slots_total: self.inner.hot_gpu_slots,
            hot_gpu_slots_used: state.tier1_entries.len(),
            hot_gpu_slots_pinned,
            staging_ring_slots_total: self.inner.staging_ring_slots,
            staging_ring_slots_busy: staging_busy,
            pending_offloads: state.pending_offloads.len(),
            cold_host_snapshots: state.tier2_host.len(),
            cold_host_bytes,
            governor_reserved_bytes: self.reserved_bytes,
            offloads_completed: state.offloads_completed,
            promotions_completed: state.promotions_completed,
        }
    }
}

impl<B: Backend> Drop for TieredCheckpointManager<B> {
    fn drop(&mut self) {
        drop(self.worker_tx.take());
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
        self.governor
            .release(&self.governor_model_id, ModelRole::DeltaNetCheckpoints, self.reserved_bytes);
    }
}

/// Converts owned GPU buffer pairs into borrowed references suitable for [`TieredCheckpointManager::save_checkpoint`].
pub fn buffers_as_refs<B: Backend>(
    buffers: &CheckpointGpuBuffers<B>,
) -> Vec<(&B::GlobalGpuBuffer, Option<&B::GlobalGpuBuffer>)> {
    buffers
        .iter()
        .map(|(pri, sec)| (pri, sec.as_ref()))
        .collect()
}

fn offload_worker_loop<B: Backend>(
    inner: Arc<ManagerInner<B>>,
    rx: mpsc::Receiver<OffloadJob<B>>,
) {
    for job in rx {
        let copy_res = copyout_checkpoint_buffers::<B>(&inner.context, &job.buffers);
        let mut state = inner.state.lock();
        let cancelled = state.cancelled_offloads.remove(&job.id);
        state.pending_offloads.remove(&job.id);

        if !cancelled && let Ok(layers) = copy_res {
            state.tier2_host.insert(
                job.id,
                Tier2Snapshot {
                    anchor: job.anchor,
                    pinned: job.pinned,
                    layers,
                },
            );
            state.offloads_completed += 1;
        }

        state.staging_slots[job.staging_idx] = Some(job.buffers);
        state.free_staging_slots.push_back(job.staging_idx);
        inner.staging_cv.notify_all();
        inner.offload_cv.notify_all();
    }
}

fn find_lru_evictable<B: Backend>(entries: &HashMap<CheckpointId, Tier1Entry<B>>) -> Option<CheckpointId> {
    entries
        .iter()
        .filter(|(_, entry)| !entry.pinned && entry.lease_count == 0 && entry.buffers.is_some())
        .min_by_key(|(id, entry)| (entry.last_accessed_tick, id.0))
        .map(|(id, _)| *id)
}

fn validate_gpu_refs<B: Backend>(
    specs: &[CheckpointLayerSpec],
    refs: &[(&B::GlobalGpuBuffer, Option<&B::GlobalGpuBuffer>)],
) -> Result<(), CheckpointError<B>> {
    if specs.len() != refs.len() {
        return Err(CheckpointError::LayerSpecMismatch);
    }
    for (spec, (pri, sec)) in specs.iter().zip(refs.iter()) {
        if pri.size() != spec.primary_bytes {
            return Err(CheckpointError::LayerSpecMismatch);
        }
        match (spec.secondary_bytes, sec) {
            (Some(expected), Some(buf)) if buf.size() == expected => {},
            (None, None) => {},
            _ => return Err(CheckpointError::LayerSpecMismatch),
        }
    }
    Ok(())
}

fn allocate_gpu_slot<B: Backend>(
    context: &B::Context,
    specs: &[CheckpointLayerSpec],
) -> Result<CheckpointGpuBuffers<B>, CheckpointError<B>> {
    let mut bufs = Vec::with_capacity(specs.len());
    for spec in specs {
        let pri = context.create_buffer_gpu(spec.primary_bytes).map_err(CheckpointError::Backend)?;
        let sec = spec
            .secondary_bytes
            .map(|bytes| context.create_buffer_gpu(bytes).map_err(CheckpointError::Backend))
            .transpose()?;
        bufs.push((pri, sec));
    }
    Ok(bufs)
}

fn allocate_staging_slot<B: Backend>(
    context: &B::Context,
    specs: &[CheckpointLayerSpec],
) -> Result<CheckpointGpuBuffers<B>, CheckpointError<B>> {
    let mut bufs = Vec::with_capacity(specs.len());
    for spec in specs {
        let pri_cpu_gpu = context
            .create_buffer_cpu_gpu(spec.primary_bytes)
            .map_err(CheckpointError::Backend)?;
        let pri = pri_cpu_gpu.handoff().map_err(CheckpointError::Backend)?;
        let sec = spec
            .secondary_bytes
            .map(|bytes| {
                let sec_cpu_gpu = context.create_buffer_cpu_gpu(bytes).map_err(CheckpointError::Backend)?;
                sec_cpu_gpu.handoff().map_err(CheckpointError::Backend)
            })
            .transpose()?;
        bufs.push((pri, sec));
    }
    Ok(bufs)
}

fn gpu_copy_checkpoint<B: Backend>(
    context: &B::Context,
    src: &[(&B::GlobalGpuBuffer, Option<&B::GlobalGpuBuffer>)],
    dst: &mut CheckpointGpuBuffers<B>,
    label: &str,
) -> Result<(), CheckpointError<B>> {
    if src.len() != dst.len() {
        return Err(CheckpointError::LayerSpecMismatch);
    }
    let mut cb = context.create_command_buffer(Some(label), None).map_err(CheckpointError::Backend)?;
    for ((src_pri, src_sec), (dst_pri, dst_sec)) in src.iter().zip(dst.iter_mut()) {
        cb.encode_copy(*src_pri, dst_pri);
        match (src_sec, dst_sec) {
            (Some(s), Some(d)) => cb.encode_copy(*s, d),
            (None, None) => {},
            _ => return Err(CheckpointError::LayerSpecMismatch),
        }
    }
    let pending = cb.end_encoding().submit();
    futures::executor::block_on(pending.wait_until_completed()).map_err(CheckpointError::Backend)?;
    Ok(())
}

fn copyout_checkpoint_buffers<B: Backend>(
    context: &B::Context,
    buffers: &CheckpointGpuBuffers<B>,
) -> Result<Vec<(Vec<u8>, Option<Vec<u8>>)>, CheckpointError<B>> {
    let mut layers = Vec::with_capacity(buffers.len());
    for (pri, sec) in buffers {
        let pri_bytes = futures::executor::block_on(context.copyout::<u8>(pri)).map_err(CheckpointError::Backend)?;
        let sec_bytes = sec
            .as_ref()
            .map(|buf| futures::executor::block_on(context.copyout::<u8>(buf)).map_err(CheckpointError::Backend))
            .transpose()?;
        layers.push((pri_bytes, sec_bytes));
    }
    Ok(layers)
}

fn upload_host_layers<B: Backend>(
    context: &B::Context,
    layers: &[(Vec<u8>, Option<Vec<u8>>)],
    dst: &mut CheckpointGpuBuffers<B>,
) -> Result<(), CheckpointError<B>> {
    if layers.len() != dst.len() {
        return Err(CheckpointError::LayerSpecMismatch);
    }
    let mut staged = Vec::with_capacity(layers.len());
    for (pri_bytes, sec_bytes) in layers {
        let mut pri_cpu_gpu = context
            .create_buffer_cpu_gpu(pri_bytes.len())
            .map_err(CheckpointError::Backend)?;
        pri_cpu_gpu.copyin(pri_bytes);
        let pri_gpu = pri_cpu_gpu.handoff().map_err(CheckpointError::Backend)?;

        let sec_gpu = sec_bytes
            .as_ref()
            .map(|bytes| {
                let mut sec_cpu_gpu = context
                    .create_buffer_cpu_gpu(bytes.len())
                    .map_err(CheckpointError::Backend)?;
                sec_cpu_gpu.copyin(bytes);
                sec_cpu_gpu.handoff().map_err(CheckpointError::Backend)
            })
            .transpose()?;
        staged.push((pri_gpu, sec_gpu));
    }

    let refs = buffers_as_refs::<B>(&staged);
    gpu_copy_checkpoint::<B>(context, &refs, dst, "ckpt_promote_upload")
}
