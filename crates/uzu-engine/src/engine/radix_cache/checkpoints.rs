//! Two-tier asynchronous FP32 DeltaNet / recurrent state checkpoint manager.
//!
//! - **Tier 1 (Hot GPU Wired Slots):** Pre-allocated [`GlobalGpuBuffer`](crate::backends::common::GlobalGpuBuffer)
//!   pairs per recurrent layer (`hot_gpu_slots`, default `4`), accounted against
//!   [`MemoryGovernor`](crate::engine::governor::MemoryGovernor) under [`ModelRole::DeltaNetCheckpoints`].
//!   [`CheckpointAnchorKind::PinnedAnchorC0`] checkpoints are permanently pinned in Tier 1.
//! - **Tier 2 (Cold Pageable Host RAM):** Pageable `Vec<u8>` snapshots outside the wired GPU cap.
//! - **Async Staging Ring:** Evicted unpinned Tier 1 slots are GPU-copied into a
//!   [`GlobalBufferCpuGpu`](crate::backends::common::GlobalBufferCpuGpu)-backed staging ring
//!   (`staging_ring_slots`, default `1`) and drained to Tier 2 host RAM by a dedicated background
//!   `std::thread` so prefill never stalls on host copies.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    ops::Deref,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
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

/// Default number of wired GPU checkpoint slots in Tier 1 (`4 × 61.88 MiB ≈ 0.24 GiB`).
pub const DEFAULT_HOT_GPU_SLOTS: usize = 4;

/// Default number of staging buffers in the GPU -> Host async offload ring (`1 × 61.88 MiB ≈ 0.06 GiB`).
pub const DEFAULT_STAGING_RING_SLOTS: usize = 1;

/// Environment variable overriding [`DEFAULT_HOT_GPU_SLOTS`].
pub const HOT_GPU_SLOTS_ENV: &str = "UZU_HOT_GPU_SLOTS";

/// Default byte budget for Tier 2 (pageable host RAM) checkpoint snapshots (`1 GiB`).
pub const DEFAULT_TIER2_CHECKPOINT_MAX_BYTES: usize = 1024 * 1024 * 1024;

/// Environment variable (megabytes) overriding [`DEFAULT_TIER2_CHECKPOINT_MAX_BYTES`].
pub const TIER2_CHECKPOINT_MAX_MB_ENV: &str = "UZU_TIER2_CHECKPOINT_MAX_MB";

/// Default cap on live radix tree nodes retained by the coordinator.
pub const DEFAULT_MAX_RADIX_NODES: usize = 4096;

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
    /// Number of hot wired GPU checkpoint slots in Tier 1 (default `4`, env `UZU_HOT_GPU_SLOTS`).
    pub hot_gpu_slots: usize,
    /// Number of staging ring slots for async GPU -> Host offload (default `1`).
    pub staging_ring_slots: usize,
    /// Identifier passed to [`MemoryGovernor::try_reserve`] (default `"deltanet_checkpoints"`).
    pub governor_model_id: String,
    /// Byte budget for Tier 2 host snapshots enforced by the coordinator after each capture
    /// (default [`DEFAULT_TIER2_CHECKPOINT_MAX_BYTES`], env `UZU_TIER2_CHECKPOINT_MAX_MB`).
    pub tier2_max_bytes: usize,
    /// Cap on live radix tree nodes enforced by the coordinator after each capture.
    pub max_radix_nodes: usize,
}

impl Default for TieredCheckpointConfig {
    fn default() -> Self {
        Self {
            hot_gpu_slots: hot_gpu_slots_from_env(),
            staging_ring_slots: DEFAULT_STAGING_RING_SLOTS,
            governor_model_id: DEFAULT_GOVERNOR_MODEL_ID.to_string(),
            tier2_max_bytes: tier2_max_bytes_from_env(),
            max_radix_nodes: DEFAULT_MAX_RADIX_NODES,
        }
    }
}

/// Parses a `UZU_HOT_GPU_SLOTS` value into a positive slot count; `None`, blank, `0`, or an
/// unparsable value yields [`DEFAULT_HOT_GPU_SLOTS`].
pub fn parse_hot_gpu_slots(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        None | Some("") => DEFAULT_HOT_GPU_SLOTS,
        Some(raw) => match raw.parse::<usize>() {
            Ok(slots) if slots >= 1 => slots,
            _ => {
                eprintln!(
                    "uzu: ignoring invalid {HOT_GPU_SLOTS_ENV}={raw:?}; using default {DEFAULT_HOT_GPU_SLOTS}"
                );
                DEFAULT_HOT_GPU_SLOTS
            },
        },
    }
}

fn hot_gpu_slots_from_env() -> usize {
    parse_hot_gpu_slots(std::env::var(HOT_GPU_SLOTS_ENV).ok().as_deref())
}

/// Parses a `UZU_TIER2_CHECKPOINT_MAX_MB` value (megabytes) into bytes; `None` or an
/// unparsable value yields [`DEFAULT_TIER2_CHECKPOINT_MAX_BYTES`].
pub fn parse_tier2_max_mb(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        None | Some("") => DEFAULT_TIER2_CHECKPOINT_MAX_BYTES,
        Some(raw) => match raw.parse::<usize>() {
            Ok(mb) => mb.saturating_mul(1024 * 1024),
            Err(_) => {
                eprintln!(
                    "uzu: ignoring invalid {TIER2_CHECKPOINT_MAX_MB_ENV}={raw:?}; using default {} MiB",
                    DEFAULT_TIER2_CHECKPOINT_MAX_BYTES / (1024 * 1024)
                );
                DEFAULT_TIER2_CHECKPOINT_MAX_BYTES
            },
        },
    }
}

fn tier2_max_bytes_from_env() -> usize {
    parse_tier2_max_mb(std::env::var(TIER2_CHECKPOINT_MAX_MB_ENV).ok().as_deref())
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
    /// Async offloads that failed (copy-out error or worker panic); the checkpoint was dropped.
    pub offload_failures: u64,
    /// Promotions whose snapshot has left Tier 2 and is still being uploaded to Tier 1.
    pub promotions_in_flight: usize,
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
    #[error("a pinned Anchor C0 checkpoint ({0:?}) already exists; re-anchor explicitly to replace it")]
    AnchorExists(CheckpointId),
    #[error("token slice length ({tokens}) must match TransformerState context_length ({context_length})")]
    TokenLengthMismatch {
        tokens: usize,
        context_length: u32,
    },
    #[error("checkpoint requires a full state reset and re-prefill (e.g. overwritten SWA ring without snapshot)")]
    NeedsReset,
}

#[derive(Clone)]
struct Tier2Snapshot {
    anchor: Option<CheckpointAnchorKind>,
    pinned: bool,
    layers: Vec<(Vec<u8>, Option<Vec<u8>>)>,
}

impl Tier2Snapshot {
    fn byte_len(&self) -> usize {
        self.layers.iter().map(|(pri, sec)| pri.len().saturating_add(sec.as_ref().map_or(0, Vec::len))).sum()
    }
}

struct Tier1Entry<B: Backend> {
    slot_idx: usize,
    buffers: Option<Arc<CheckpointGpuBuffers<B>>>,
    anchor: Option<CheckpointAnchorKind>,
    pinned: bool,
    last_accessed_tick: u64,
    lease_count: usize,
    /// Removal was requested while leased; the slot is freed when the last lease drops.
    doomed: bool,
}

struct PoolState<B: Backend> {
    tick: u64,
    tier1_entries: HashMap<CheckpointId, Tier1Entry<B>>,
    free_tier1_slots: Vec<(usize, Arc<CheckpointGpuBuffers<B>>)>,
    staging_slots: Vec<Option<CheckpointGpuBuffers<B>>>,
    free_staging_slots: VecDeque<usize>,
    pending_offloads: HashSet<CheckpointId>,
    cancelled_offloads: HashSet<CheckpointId>,
    /// Checkpoints whose Tier 2 snapshot is currently being uploaded into a Tier 1 slot.
    promoting: HashSet<CheckpointId>,
    cancelled_promotions: HashSet<CheckpointId>,
    tier2_host: HashMap<CheckpointId, Tier2Snapshot>,
    offloads_completed: u64,
    promotions_completed: u64,
    offload_failures: u64,
}

/// Deterministic fault/pause injection points for tests.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) enum TestHookPoint {
    /// Offload worker, before copy-out of a job.
    Offload,
    /// `get_or_promote`, after the snapshot left Tier 2 and before the GPU upload.
    Promote,
    /// `capture_host_snapshot`, after Tier 1 access was taken and before copy-out.
    Capture,
    /// `offload_victim`, after the staging copy and before the job is sent to the worker.
    Dispatch,
    /// Offload worker, after finishing a job (outside the panic containment).
    WorkerLoop,
}

#[cfg(test)]
type TestHookFn = Arc<dyn Fn() + Send + Sync>;

#[cfg(test)]
#[derive(Default)]
struct TestHooks {
    offload: Mutex<Option<TestHookFn>>,
    promote: Mutex<Option<TestHookFn>>,
    capture: Mutex<Option<TestHookFn>>,
    dispatch: Mutex<Option<TestHookFn>>,
    worker_loop: Mutex<Option<TestHookFn>>,
    fail_offload_copyout: std::sync::atomic::AtomicBool,
}

struct ManagerInner<B: Backend> {
    #[cfg(test)]
    hooks: TestHooks,
    context: Arc<B::Context>,
    layer_specs: Vec<CheckpointLayerSpec>,
    hot_gpu_slots: usize,
    staging_ring_slots: usize,
    state: Mutex<PoolState<B>>,
    staging_cv: Condvar,
    offload_cv: Condvar,
}

#[cfg(test)]
impl<B: Backend> ManagerInner<B> {
    fn fire(
        &self,
        point: TestHookPoint,
    ) {
        let slot = match point {
            TestHookPoint::Offload => &self.hooks.offload,
            TestHookPoint::Promote => &self.hooks.promote,
            TestHookPoint::Capture => &self.hooks.capture,
            TestHookPoint::Dispatch => &self.hooks.dispatch,
            TestHookPoint::WorkerLoop => &self.hooks.worker_loop,
        };
        let hook = slot.lock().clone();
        if let Some(hook) = hook {
            hook();
        }
    }
}

/// An LRU victim whose Tier 1 slot is being repurposed:
/// `(id, anchor, pinned, last_accessed_tick, staging_idx, staging_buffers)`.
type VictimPrep<B> = (CheckpointId, Option<CheckpointAnchorKind>, bool, u64, usize, CheckpointGpuBuffers<B>);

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
        let mut free_now = false;
        if let Some(entry) = state.tier1_entries.get_mut(&self.id) {
            entry.lease_count = entry.lease_count.saturating_sub(1);
            free_now = entry.doomed && entry.lease_count == 0;
        }
        if free_now && let Some(entry) = state.tier1_entries.remove(&self.id) {
            // Removal was requested while this checkpoint was leased: release the slot now.
            if let Some(bufs) = entry.buffers {
                state.free_tier1_slots.push((entry.slot_idx, bufs));
            }
        }
        self.inner.offload_cv.notify_all();
    }
}

/// RAII checkout of a Tier 1 slot's buffers while they are written outside the state lock.
///
/// If dropped without [`Self::release`] (error return or panic in the encode closure), the
/// slot returns to the free list (an in-place entry is dropped, as its contents are no longer
/// trustworthy) and waiters wake.
struct SlotCheckout<'a, B: Backend> {
    inner: &'a ManagerInner<B>,
    id: CheckpointId,
    slot_idx: usize,
    arc: Option<Arc<CheckpointGpuBuffers<B>>>,
}

impl<B: Backend> SlotCheckout<'_, B> {
    fn buffers_mut(&mut self) -> Option<&mut CheckpointGpuBuffers<B>> {
        self.arc.as_mut().and_then(Arc::get_mut)
    }

    fn release(mut self) -> Option<Arc<CheckpointGpuBuffers<B>>> {
        self.arc.take()
    }
}

impl<B: Backend> Drop for SlotCheckout<'_, B> {
    fn drop(&mut self) {
        let Some(arc) = self.arc.take() else {
            return;
        };
        let mut state = self.inner.state.lock();
        // The write did not complete, so an in-place overwrite may have left the buffers
        // half-written: drop the entry rather than restoring them as a valid checkpoint.
        if state
            .tier1_entries
            .get(&self.id)
            .is_some_and(|entry| entry.buffers.is_none() && entry.slot_idx == self.slot_idx)
        {
            state.tier1_entries.remove(&self.id);
        }
        state.free_tier1_slots.push((self.slot_idx, arc));
        self.inner.staging_cv.notify_all();
        self.inner.offload_cv.notify_all();
    }
}

/// RAII state for an in-flight Tier 2 -> Tier 1 promotion.
///
/// Dropped without completion (error return or panic), it returns the slot to the free list,
/// restores the Tier 2 snapshot (unless the checkpoint was removed meanwhile), clears the
/// in-flight marker and wakes waiters.
struct PromoteGuard<'a, B: Backend> {
    inner: &'a ManagerInner<B>,
    id: CheckpointId,
    snapshot: Option<Tier2Snapshot>,
    slot: Option<(usize, Arc<CheckpointGpuBuffers<B>>)>,
}

impl<B: Backend> Drop for PromoteGuard<'_, B> {
    fn drop(&mut self) {
        if self.slot.is_none() && self.snapshot.is_none() {
            return; // completed (committed or cancelled) by `get_or_promote`
        }
        let mut state = self.inner.state.lock();
        if let Some(slot) = self.slot.take() {
            state.free_tier1_slots.push(slot);
        }
        state.promoting.remove(&self.id);
        let cancelled = state.cancelled_promotions.remove(&self.id);
        if let Some(snapshot) = self.snapshot.take()
            && !cancelled
        {
            state.tier2_host.insert(self.id, snapshot);
        }
        self.inner.staging_cv.notify_all();
        self.inner.offload_cv.notify_all();
    }
}

/// One offload job, doubling as its own unwind/exit guard: it always clears the pending entry,
/// returns the staging slot and notifies waiters, whether the job succeeded, failed, was
/// dropped unprocessed in the channel (worker died), or the worker panicked.
struct OffloadJob<B: Backend> {
    inner: Arc<ManagerInner<B>>,
    id: CheckpointId,
    anchor: Option<CheckpointAnchorKind>,
    pinned: bool,
    staging_idx: usize,
    buffers: Option<CheckpointGpuBuffers<B>>,
}

impl<B: Backend> OffloadJob<B> {
    fn finish(
        &mut self,
        layers: Option<Vec<(Vec<u8>, Option<Vec<u8>>)>>,
    ) {
        let Some(buffers) = self.buffers.take() else {
            return;
        };
        let mut state = self.inner.state.lock();
        let cancelled = state.cancelled_offloads.remove(&self.id);
        state.pending_offloads.remove(&self.id);
        match layers {
            Some(layers) if !cancelled => {
                state.tier2_host.insert(
                    self.id,
                    Tier2Snapshot {
                        anchor: self.anchor,
                        pinned: self.pinned,
                        layers,
                    },
                );
                state.offloads_completed += 1;
            },
            Some(_) => {},
            None if !cancelled => state.offload_failures += 1,
            None => {},
        }
        state.staging_slots[self.staging_idx] = Some(buffers);
        state.free_staging_slots.push_back(self.staging_idx);
        self.inner.staging_cv.notify_all();
        self.inner.offload_cv.notify_all();
    }
}

impl<B: Backend> Drop for OffloadJob<B> {
    fn drop(&mut self) {
        // Reached with buffers still held only if the worker unwound or bailed out early.
        self.finish(None);
    }
}

/// Monotonic counter making each manager's governor model id unique.
static NEXT_MANAGER_INSTANCE: AtomicU64 = AtomicU64::new(0);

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
    /// (hot slots plus staging ring) with [`MemoryGovernor`] under a model id unique to this
    /// manager instance, and starts the background offload worker thread.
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
            return Err(CheckpointError::InvalidConfig("layer_specs must be non-empty with non-zero primary_bytes"));
        }

        let slot_bytes: usize = layer_specs
            .iter()
            .try_fold(0usize, |acc, spec| acc.checked_add(spec.total_bytes()))
            .ok_or(CheckpointError::InvalidConfig("checkpoint byte size overflow"))?;
        let total_slots = config
            .hot_gpu_slots
            .checked_add(config.staging_ring_slots)
            .ok_or(CheckpointError::InvalidConfig("total slot count overflow"))?;
        // Hot Tier 1 slots plus the (wired CPU-GPU) staging ring.
        let reserved_bytes = slot_bytes
            .checked_mul(total_slots)
            .ok_or(CheckpointError::InvalidConfig("total hot pool byte size overflow"))?;

        let governor_model_id =
            format!("{}-{}", config.governor_model_id, NEXT_MANAGER_INSTANCE.fetch_add(1, Ordering::Relaxed));
        let reservation = governor.try_reserve(&governor_model_id, ModelRole::DeltaNetCheckpoints, reserved_bytes)?;

        // The reservation guard rolls back on every early return below (allocation or spawn failure).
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

        let inner = Arc::new(ManagerInner {
            #[cfg(test)]
            hooks: TestHooks::default(),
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
                promoting: HashSet::new(),
                cancelled_promotions: HashSet::new(),
                tier2_host: HashMap::new(),
                offloads_completed: 0,
                promotions_completed: 0,
                offload_failures: 0,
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

        // Ownership of the reservation transfers to the manager only once it is fully built.
        reservation.commit();

        Ok(Self {
            inner,
            governor,
            governor_model_id,
            reserved_bytes,
            worker_tx: Some(worker_tx),
            worker_handle: Some(worker_handle),
        })
    }

    /// Returns the configured layer byte specifications.
    pub fn layer_specs(&self) -> &[CheckpointLayerSpec] {
        &self.inner.layer_specs
    }

    /// Returns the total wired GPU bytes reserved with [`MemoryGovernor`] (hot slots + staging ring).
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    /// Returns the (unique per manager instance) model id used with [`MemoryGovernor`].
    pub fn governor_model_id(&self) -> &str {
        &self.governor_model_id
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

    /// Puts a victim's entry back into Tier 1 and returns its staging slot after a failed offload dispatch.
    fn abort_victim_offload(
        &self,
        victim: (CheckpointId, Option<CheckpointAnchorKind>, bool, u64),
        slot_idx: usize,
        victim_arc: Arc<CheckpointGpuBuffers<B>>,
        staging: (usize, CheckpointGpuBuffers<B>),
    ) {
        let (victim_id, anchor, pinned, tick) = victim;
        let (stg_idx, stg_bufs) = staging;
        let mut state = self.inner.state.lock();
        state.pending_offloads.remove(&victim_id);
        state.staging_slots[stg_idx] = Some(stg_bufs);
        state.free_staging_slots.push_back(stg_idx);
        if state.cancelled_offloads.remove(&victim_id) {
            // `remove(victim)` ran while the offload was pending: honour it instead of re-inserting.
            state.free_tier1_slots.push((slot_idx, victim_arc));
        } else {
            state.tier1_entries.insert(
                victim_id,
                Tier1Entry {
                    slot_idx,
                    buffers: Some(victim_arc),
                    anchor,
                    pinned,
                    last_accessed_tick: tick,
                    lease_count: 0,
                    doomed: false,
                },
            );
        }
        self.inner.staging_cv.notify_all();
        self.inner.offload_cv.notify_all();
    }

    /// GPU-copies the victim into its staging slot and queues the async Tier 2 offload.
    ///
    /// On success the victim's Tier 1 buffers (`victim_arc`) are returned for reuse; on error the
    /// victim entry and staging slot are fully restored.
    fn offload_victim(
        &self,
        prep: VictimPrep<B>,
        slot_idx: usize,
        victim_arc: Arc<CheckpointGpuBuffers<B>>,
        label: &str,
    ) -> Result<Arc<CheckpointGpuBuffers<B>>, CheckpointError<B>> {
        let (victim_id, anchor, pinned, tick, stg_idx, mut stg_bufs) = prep;
        let copy_res = {
            let src_refs = buffers_as_refs::<B>(&victim_arc);
            gpu_copy_checkpoint::<B>(&self.inner.context, &src_refs, &mut stg_bufs, label)
        };
        if let Err(err) = copy_res {
            self.abort_victim_offload((victim_id, anchor, pinned, tick), slot_idx, victim_arc, (stg_idx, stg_bufs));
            return Err(err);
        }

        #[cfg(test)]
        self.inner.fire(TestHookPoint::Dispatch);
        let job = OffloadJob {
            inner: Arc::clone(&self.inner),
            id: victim_id,
            anchor,
            pinned,
            staging_idx: stg_idx,
            buffers: Some(stg_bufs),
        };
        let unsent = match self.worker_tx.as_ref() {
            Some(tx) => tx.send(job).err().map(|err| err.0),
            None => Some(job),
        };
        if let Some(mut job) = unsent {
            // Take the staging buffers back so dropping `job` does not count a failed offload.
            if let Some(stg_bufs) = job.buffers.take() {
                self.abort_victim_offload((victim_id, anchor, pinned, tick), slot_idx, victim_arc, (stg_idx, stg_bufs));
            }
            return Err(CheckpointError::WorkerDisconnected);
        }
        Ok(victim_arc)
    }

    /// Acquires a hot Tier 1 slot under `id` (staging/offloading an LRU unpinned victim if
    /// full) and invokes `encode_into_slot` to populate the slot buffers.
    ///
    /// The slot is checked out under an RAII guard: if `encode_into_slot` returns an error or
    /// panics, the slot is restored (in-place overwrite) or freed and waiters are woken.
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
                if state.pending_offloads.contains(&id) || state.promoting.contains(&id) {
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
                let victim_id = find_lru_evictable(&state.tier1_entries).ok_or(CheckpointError::AllHotSlotsPinned {
                    hot_slots: self.inner.hot_gpu_slots,
                })?;

                let Some(stg_idx) = state.free_staging_slots.pop_front() else {
                    self.inner.staging_cv.wait(&mut state);
                    continue;
                };
                let stg_bufs = state.staging_slots[stg_idx].take().expect("free staging slot must hold buffers");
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
        if let Some(prep) = eviction_prep {
            dest_arc = self.offload_victim(prep, slot_idx, dest_arc, "ckpt_stage_offload")?;
        }

        let mut checkout = SlotCheckout {
            inner: &self.inner,
            id,
            slot_idx,
            arc: Some(dest_arc),
        };
        let write_res = match checkout.buffers_mut() {
            Some(dest_mut) => encode_into_slot(dest_mut),
            None => Err(CheckpointError::SlotBusy(id)),
        };
        write_res?;
        let Some(dest_arc) = checkout.release() else {
            return Err(CheckpointError::SlotBusy(id));
        };

        // Phase 3: Commit entry in Tier 1.
        {
            let mut state = self.inner.state.lock();
            state.tick = state.tick.wrapping_add(1);
            let now = state.tick;
            if let Some(existing) = state.tier1_entries.get_mut(&id) {
                existing.buffers = Some(dest_arc);
                // Never downgrade a pinned C0 anchor via in-place overwrite.
                if anchor.is_some() && !matches!(existing.anchor, Some(CheckpointAnchorKind::PinnedAnchorC0)) {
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
                        doomed: false,
                    },
                );
            }
            self.inner.offload_cv.notify_all();
        }

        Ok(CheckpointTier::HotGpu)
    }

    /// Returns a zero-copy Tier 1 lease for `id`, promoting it from Tier 2 pageable host RAM
    /// (via `create_buffer_cpu_gpu` + `handoff`) if currently cold.
    ///
    /// While a promotion is in flight `id` is tracked in an in-flight set (like pending
    /// offloads), so concurrent readers wait instead of observing `NotFound`.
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
                eviction_prep: Option<VictimPrep<B>>,
            },
        }

        let outcome: AcquireOutcome<B> = {
            let mut state = self.inner.state.lock();
            loop {
                if let Some(entry) = state.tier1_entries.get(&id) {
                    if entry.doomed {
                        return Err(CheckpointError::NotFound(id));
                    }
                    if entry.buffers.is_none() {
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

                if state.pending_offloads.contains(&id) || state.promoting.contains(&id) {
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
                    state.promoting.insert(id);
                    state.cancelled_promotions.remove(&id);
                    break AcquireOutcome::Promote {
                        snapshot,
                        slot_idx,
                        dest_arc,
                        eviction_prep: None,
                    };
                }

                let victim_id = find_lru_evictable(&state.tier1_entries).ok_or(CheckpointError::AllHotSlotsPinned {
                    hot_slots: self.inner.hot_gpu_slots,
                })?;
                let Some(stg_idx) = state.free_staging_slots.pop_front() else {
                    self.inner.staging_cv.wait(&mut state);
                    continue;
                };
                let stg_bufs = state.staging_slots[stg_idx].take().expect("free staging slot must hold buffers");
                let victim = state.tier1_entries.remove(&victim_id).expect("victim present");
                let victim_arc = victim.buffers.expect("victim buffers present");
                state.pending_offloads.insert(victim_id);
                state.cancelled_offloads.remove(&victim_id);

                let snapshot = state.tier2_host.remove(&id).expect("snapshot checked above");
                state.promoting.insert(id);
                state.cancelled_promotions.remove(&id);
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

        // From here on the promotion guard owns the snapshot and (once attached) the slot;
        // every early return or panic restores the snapshot and frees the slot.
        let mut guard = PromoteGuard {
            inner: &self.inner,
            id,
            snapshot: Some(snapshot),
            slot: None,
        };
        if let Some(prep) = eviction_prep {
            dest_arc = self.offload_victim(prep, slot_idx, dest_arc, "ckpt_promote_stage")?;
        }
        guard.slot = Some((slot_idx, dest_arc));

        #[cfg(test)]
        self.inner.fire(TestHookPoint::Promote);
        let upload_res = match (guard.slot.as_mut(), guard.snapshot.as_ref()) {
            (Some((_, dest_arc)), Some(snapshot)) => match Arc::get_mut(dest_arc) {
                Some(dest_mut) => upload_host_layers::<B>(&self.inner.context, &snapshot.layers, dest_mut),
                None => Err(CheckpointError::SlotBusy(id)),
            },
            _ => Err(CheckpointError::NotFound(id)),
        };
        upload_res?;

        let lease_arc = {
            let mut state = self.inner.state.lock();
            let (Some((slot_idx, dest_arc)), Some(snapshot)) = (guard.slot.take(), guard.snapshot.take()) else {
                return Err(CheckpointError::NotFound(id));
            };
            state.promoting.remove(&id);
            let lease_arc = if state.cancelled_promotions.remove(&id) {
                // `remove(id)` ran during the upload: discard the snapshot and free the slot.
                state.free_tier1_slots.push((slot_idx, dest_arc));
                None
            } else {
                let lease_arc = Arc::clone(&dest_arc);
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
                        doomed: false,
                    },
                );
                Some(lease_arc)
            };
            self.inner.staging_cv.notify_all();
            self.inner.offload_cv.notify_all();
            lease_arc
        };
        let Some(lease_arc) = lease_arc else {
            return Err(CheckpointError::NotFound(id));
        };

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
    ///
    /// A Tier 1 read holds a lease for its duration, so the slot cannot be evicted or
    /// overwritten mid-read.
    pub fn capture_host_snapshot(
        &self,
        id: CheckpointId,
    ) -> Result<Vec<(Vec<u8>, Option<Vec<u8>>)>, CheckpointError<B>> {
        let lease: HotCheckpointLease<B> = {
            let mut state = self.inner.state.lock();
            loop {
                if let Some(entry) = state.tier1_entries.get_mut(&id) {
                    if entry.doomed {
                        return Err(CheckpointError::NotFound(id));
                    }
                    let Some(arc) = entry.buffers.as_ref().map(Arc::clone) else {
                        self.inner.offload_cv.wait(&mut state);
                        continue;
                    };
                    entry.lease_count += 1;
                    break HotCheckpointLease {
                        id,
                        tier_before_access: CheckpointTier::HotGpu,
                        buffers: Some(arc),
                        inner: Arc::clone(&self.inner),
                    };
                }
                if state.pending_offloads.contains(&id) || state.promoting.contains(&id) {
                    self.inner.offload_cv.wait(&mut state);
                    continue;
                }
                if let Some(snapshot) = state.tier2_host.get(&id) {
                    return Ok(snapshot.layers.clone());
                }
                return Err(CheckpointError::NotFound(id));
            }
        };

        #[cfg(test)]
        self.inner.fire(TestHookPoint::Capture);
        copyout_checkpoint_buffers::<B>(&self.inner.context, lease.buffers())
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
            let mut pri_cpu_gpu =
                self.inner.context.create_buffer_cpu_gpu(spec.primary_bytes).map_err(CheckpointError::Backend)?;
            pri_cpu_gpu.copyin(pri);
            let pri_gpu = pri_cpu_gpu.handoff().map_err(CheckpointError::Backend)?;

            let sec_gpu = match (spec.secondary_bytes, sec) {
                (Some(expected), Some(bytes)) => {
                    if bytes.len() != expected {
                        return Err(CheckpointError::LayerSpecMismatch);
                    }
                    let mut sec_cpu_gpu =
                        self.inner.context.create_buffer_cpu_gpu(expected).map_err(CheckpointError::Backend)?;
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
        if let Some(entry) = state.tier1_entries.get(&id) {
            (!entry.doomed).then_some(CheckpointTier::HotGpu)
        } else if state.pending_offloads.contains(&id) {
            Some(CheckpointTier::StagingOffload)
        } else if state.promoting.contains(&id) || state.tier2_host.contains_key(&id) {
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
        while state.pending_offloads.contains(&id) || state.promoting.contains(&id) {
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
        while state.pending_offloads.contains(&id) || state.promoting.contains(&id) {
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

    /// Removes `id` from Tier 1 or Tier 2, cancelling any in-flight offload or promotion.
    ///
    /// Returns `false` if `id` is currently leased in Tier 1 (nothing is removed) or unknown.
    /// Use [`Self::remove_deferred`] to schedule removal of a leased checkpoint instead.
    pub fn remove(
        &self,
        id: CheckpointId,
    ) -> bool {
        self.remove_impl(id, false)
    }

    /// Like [`Self::remove`], but a checkpoint that is currently leased is marked for removal
    /// and its slot is freed when the last lease drops instead of being left in place.
    ///
    /// Returns `true` if `id` was removed or scheduled for removal.
    pub fn remove_deferred(
        &self,
        id: CheckpointId,
    ) -> bool {
        self.remove_impl(id, true)
    }

    fn remove_impl(
        &self,
        id: CheckpointId,
        defer_if_leased: bool,
    ) -> bool {
        let mut state = self.inner.state.lock();
        loop {
            if let Some(entry) = state.tier1_entries.get_mut(&id) {
                if entry.lease_count > 0 {
                    if defer_if_leased {
                        entry.doomed = true;
                        return true;
                    }
                    return false;
                }
                if entry.buffers.is_none() {
                    // A writer has the slot checked out; wait for it to finish before removing.
                    self.inner.offload_cv.wait(&mut state);
                    continue;
                }
                let Some(entry) = state.tier1_entries.remove(&id) else {
                    return false;
                };
                if let Some(bufs) = entry.buffers {
                    state.free_tier1_slots.push((entry.slot_idx, bufs));
                }
                return true;
            }
            break;
        }
        if state.pending_offloads.contains(&id) {
            state.cancelled_offloads.insert(id);
            while state.pending_offloads.contains(&id) {
                self.inner.offload_cv.wait(&mut state);
            }
            return true;
        }
        if state.promoting.contains(&id) {
            state.cancelled_promotions.insert(id);
            while state.promoting.contains(&id) {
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
            offload_failures: state.offload_failures,
            promotions_in_flight: state.promoting.len(),
        }
    }

    /// Test seam: installs (or clears) a pause/fault hook at `point`.
    #[cfg(test)]
    pub(crate) fn set_test_hook(
        &self,
        point: TestHookPoint,
        hook: Option<TestHookFn>,
    ) {
        let slot = match point {
            TestHookPoint::Offload => &self.inner.hooks.offload,
            TestHookPoint::Promote => &self.inner.hooks.promote,
            TestHookPoint::Capture => &self.inner.hooks.capture,
            TestHookPoint::Dispatch => &self.inner.hooks.dispatch,
            TestHookPoint::WorkerLoop => &self.inner.hooks.worker_loop,
        };
        *slot.lock() = hook;
    }

    /// Test seam: number of outstanding offload-cancel markers.
    #[cfg(test)]
    pub(crate) fn test_cancel_marker_count(&self) -> usize {
        let state = self.inner.state.lock();
        state.cancelled_offloads.len() + state.cancelled_promotions.len()
    }

    /// Test seam: makes every offload copy-out fail as if the backend returned an error.
    #[cfg(test)]
    pub(crate) fn set_fail_offload_copyout(
        &self,
        fail: bool,
    ) {
        self.inner.hooks.fail_offload_copyout.store(fail, std::sync::atomic::Ordering::SeqCst);
    }

    /// Test seam: stops the offload worker so later offload sends fail.
    #[cfg(test)]
    pub(crate) fn test_disconnect_worker(&mut self) {
        drop(self.worker_tx.take());
        if let Some(handle) = self.worker_handle.take()
            && handle.join().is_err()
        {
            eprintln!("uzu: checkpoint offload worker thread panicked before shutdown");
        }
    }
}

impl<B: Backend> Drop for TieredCheckpointManager<B> {
    fn drop(&mut self) {
        drop(self.worker_tx.take());
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
        self.governor.release(&self.governor_model_id, ModelRole::DeltaNetCheckpoints, self.reserved_bytes);
    }
}

/// Converts owned GPU buffer pairs into borrowed references suitable for [`TieredCheckpointManager::save_checkpoint`].
pub fn buffers_as_refs<B: Backend>(
    buffers: &CheckpointGpuBuffers<B>
) -> Vec<(&B::GlobalGpuBuffer, Option<&B::GlobalGpuBuffer>)> {
    buffers.iter().map(|(pri, sec)| (pri, sec.as_ref())).collect()
}

fn offload_worker_loop<B: Backend>(
    inner: Arc<ManagerInner<B>>,
    rx: mpsc::Receiver<OffloadJob<B>>,
) {
    // Jobs are their own guards: any job left in the channel when this loop exits for any
    // reason (including unwinding) is dropped with the receiver and cleans up after itself.
    for mut guard in rx {
        let Some(buffers) = guard.buffers.as_ref() else {
            continue;
        };
        // A panic while copying out must not kill the worker or strand waiters: contain it,
        // count it as an offload failure, and keep serving later jobs.
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            #[cfg(test)]
            inner.fire(TestHookPoint::Offload);
            #[cfg(test)]
            if inner.hooks.fail_offload_copyout.load(Ordering::SeqCst) {
                return Err(CheckpointError::<B>::WorkerDisconnected);
            }
            copyout_checkpoint_buffers::<B>(&inner.context, buffers)
        }));
        match outcome {
            Ok(Ok(layers)) => guard.finish(Some(layers)),
            Ok(Err(err)) => {
                eprintln!("uzu: checkpoint {:?} offload to Tier 2 failed: {err}; checkpoint dropped", guard.id);
                guard.finish(None);
            },
            Err(_) => {
                eprintln!("uzu: checkpoint {:?} offload worker panicked; checkpoint dropped", guard.id);
                guard.finish(None);
            },
        }
        #[cfg(test)]
        inner.fire(TestHookPoint::WorkerLoop);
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
        let pri_cpu_gpu = context.create_buffer_cpu_gpu(spec.primary_bytes).map_err(CheckpointError::Backend)?;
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
        let mut pri_cpu_gpu = context.create_buffer_cpu_gpu(pri_bytes.len()).map_err(CheckpointError::Backend)?;
        pri_cpu_gpu.copyin(pri_bytes);
        let pri_gpu = pri_cpu_gpu.handoff().map_err(CheckpointError::Backend)?;

        let sec_gpu = sec_bytes
            .as_ref()
            .map(|bytes| {
                let mut sec_cpu_gpu = context.create_buffer_cpu_gpu(bytes.len()).map_err(CheckpointError::Backend)?;
                sec_cpu_gpu.copyin(bytes);
                sec_cpu_gpu.handoff().map_err(CheckpointError::Backend)
            })
            .transpose()?;
        staged.push((pri_gpu, sec_gpu));
    }

    let refs = buffers_as_refs::<B>(&staged);
    gpu_copy_checkpoint::<B>(context, &refs, dst, "ckpt_promote_upload")
}
