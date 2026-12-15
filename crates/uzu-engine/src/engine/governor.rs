//! Process-wide GPU memory governance and workload priority arbitration.
//!
//! [`MemoryGovernor`] coordinates logical reservations across co-resident models
//! (for example, a main coding LLM and an auxiliary sidecar) against the
//! backend's live memory allocations and configured wired/watermark budgets.
//! [`GpuPriorityArbiter`] ensures interactive coder dispatches never wait on
//! background sidecar work while allowing sidecar tasks to run when idle.

use std::{
    collections::HashMap,
    future::Future,
    pin::pin,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use parking_lot::{Condvar, Mutex};
use thiserror::Error;
use tokio::sync::Notify;

const GIB: usize = 1024 * 1024 * 1024;
const MIB: usize = 1024 * 1024;
const DEFAULT_WIRED_LIMIT_BYTES: usize = 42 * GIB;
const DEFAULT_HIGH_WATERMARK_BYTES: usize = 41_339_060_224;
const DEFAULT_CRITICAL_WATERMARK_BYTES: usize = 42_949_672_960;
const CONSERVATIVE_WIRED_LIMIT_BYTES: usize = 35 * GIB + GIB / 2;
const WIRED_LIMIT_ENV: &str = "UZU_WIRED_LIMIT_MB";

/// Probe callback returning the backend's current allocated byte count.
pub type BackendMemoryProbe = Arc<dyn Fn() -> Option<usize> + Send + Sync>;

/// Memory budget configuration for [`MemoryGovernor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryGovernorConfig {
    /// Hard upper bound on GPU/wired memory usage in bytes.
    pub wired_limit_bytes: usize,
    /// Soft threshold at which compaction/eviction pressure begins.
    pub high_watermark_bytes: usize,
    /// Critical threshold above which non-essential growth (`KvCache`, `Sidecar`) is refused.
    pub critical_watermark_bytes: usize,
}

impl MemoryGovernorConfig {
    /// Returns the default 48 GiB Apple Silicon (M4 Pro) wired memory budget.
    pub fn m4_pro_48gb() -> Self {
        Self {
            wired_limit_bytes: DEFAULT_WIRED_LIMIT_BYTES,
            high_watermark_bytes: DEFAULT_HIGH_WATERMARK_BYTES,
            critical_watermark_bytes: DEFAULT_CRITICAL_WATERMARK_BYTES,
        }
    }

    /// Derives watermarks proportionally from a given wired limit in bytes.
    pub fn with_wired_limit_bytes(wired_limit_bytes: usize) -> Self {
        if wired_limit_bytes == DEFAULT_WIRED_LIMIT_BYTES {
            return Self::m4_pro_48gb();
        }
        // Preserve the 42 GiB profile ratios: 11/12 (~38.5 GiB) and 20/21 (~40.0 GiB).
        let high_watermark_bytes = ((wired_limit_bytes as u128 * 11) / 12) as usize;
        let critical_watermark_bytes = ((wired_limit_bytes as u128 * 20) / 21) as usize;
        Self {
            wired_limit_bytes,
            high_watermark_bytes,
            critical_watermark_bytes,
        }
    }

    /// Reads `iogpu.wired_limit_mb` from the host, using `UZU_WIRED_LIMIT_MB`
    /// as an explicit override and a conservative 35.5 GiB budget when the
    /// host reports zero.
    pub fn from_host_or_default() -> Self {
        if let Ok(value) = std::env::var(WIRED_LIMIT_ENV) {
            match value.parse::<usize>() {
                Ok(limit_mb) => {
                    return Self::from_iogpu_wired_limit_mb(limit_mb);
                },
                Err(error) => {
                    eprintln!(
                        "[memory] Ignoring invalid {WIRED_LIMIT_ENV}={value:?}: {error}; probing \
                         iogpu.wired_limit_mb"
                    );
                },
            }
        }

        Self::from_iogpu_wired_limit_mb(read_iogpu_wired_limit_mb().unwrap_or(0))
    }

    fn from_iogpu_wired_limit_mb(limit_mb: usize) -> Self {
        if limit_mb == 0 {
            eprintln!(
                "[memory] WARNING: iogpu.wired_limit_mb is 0 (macOS reboot default). \
                 Run `sudo sysctl iogpu.wired_limit_mb=43008` to enable the full 42 GiB budget. \
                 Using the conservative 35.5 GiB limit for this process; set \
                 {WIRED_LIMIT_ENV}=43008 to override explicitly for benchmarking."
            );
            return Self::with_wired_limit_bytes(CONSERVATIVE_WIRED_LIMIT_BYTES);
        }

        Self::with_wired_limit_bytes(limit_mb.saturating_mul(MIB))
    }
}

impl Default for MemoryGovernorConfig {
    fn default() -> Self {
        Self::m4_pro_48gb()
    }
}

#[cfg(target_os = "macos")]
fn read_iogpu_wired_limit_mb() -> Option<usize> {
    use std::ffi::CStr;

    let name = CStr::from_bytes_with_nul(b"iogpu.wired_limit_mb\0").ok()?;
    let mut buf = [0u8; 8];
    let mut len = buf.len();
    // SAFETY: `name` is NUL-terminated and `buf` is writable for `len` bytes.
    let rc = unsafe {
        libc::sysctlbyname(name.as_ptr(), buf.as_mut_ptr().cast::<libc::c_void>(), &mut len, std::ptr::null_mut(), 0)
    };
    if rc != 0 {
        return None;
    }
    match len {
        4 => {
            let value = i32::from_ne_bytes(buf[..4].try_into().ok()?);
            usize::try_from(value).ok()
        },
        8 => {
            let value = i64::from_ne_bytes(buf);
            usize::try_from(value).ok()
        },
        _ => None,
    }
}

#[cfg(not(target_os = "macos"))]
fn read_iogpu_wired_limit_mb() -> Option<usize> {
    None
}

/// Current memory pressure tier observed by [`MemoryGovernor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryPressureLevel {
    /// Usage is below `high_watermark_bytes`.
    Normal,
    /// Usage has reached `high_watermark_bytes`; compaction should be triggered.
    HighWatermark,
    /// Usage has reached `critical_watermark_bytes`; discretionary growth is refused.
    Critical,
}

/// Logical allocation role used to enforce pressure-aware admission policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelRole {
    MainCoder,
    Sidecar,
    AneWeights,
    SpeculativeDrafter,
    DeltaNetCheckpoints,
    PleCache,
    ScratchArena,
    KvCache,
}

/// Scheduling priority class for GPU command submissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuWorkloadPriority {
    InteractiveCoder,
    BackgroundSidecar,
}

/// Errors returned when [`MemoryGovernor::try_reserve`] denies an allocation request.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MemoryGovernorError {
    #[error(
        "memory reservation of {requested_bytes} bytes would project {projected_bytes} bytes above wired limit \
         {wired_limit_bytes} bytes"
    )]
    WouldExceedWiredCap {
        requested_bytes: usize,
        projected_bytes: usize,
        wired_limit_bytes: usize,
    },
    #[error(
        "memory reservation of {requested_bytes} bytes (projected {projected_bytes} bytes) refused above critical \
         watermark {critical_watermark_bytes} bytes"
    )]
    CriticalPressureRefused {
        requested_bytes: usize,
        projected_bytes: usize,
        critical_watermark_bytes: usize,
    },
}

/// Point-in-time view of logical reservations, backend allocations, and pressure state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemorySnapshot {
    pub logical_reserved_bytes: usize,
    pub backend_allocated_bytes: usize,
    pub effective_used_bytes: usize,
    pub wired_limit_bytes: usize,
    pub high_watermark_bytes: usize,
    pub critical_watermark_bytes: usize,
    pub pressure: MemoryPressureLevel,
    pub per_model_bytes: HashMap<String, usize>,
}

/// RAII ownership of a logical memory reservation.
///
/// Dropping the guard releases the reservation unless [`Self::commit`] has been
/// called to transfer ownership to a longer-lived allocation.
pub struct MemoryReservationGuard {
    governor: Arc<MemoryGovernor>,
    model_id: String,
    role: ModelRole,
    bytes: usize,
    pressure: MemoryPressureLevel,
    active: bool,
}

impl std::fmt::Debug for MemoryReservationGuard {
    fn fmt(
        &self,
        formatter: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        formatter
            .debug_struct("MemoryReservationGuard")
            .field("model_id", &self.model_id)
            .field("role", &self.role)
            .field("bytes", &self.bytes)
            .field("pressure", &self.pressure)
            .field("active", &self.active)
            .finish()
    }
}

impl MemoryReservationGuard {
    /// Returns the pressure level observed when the reservation was admitted.
    pub fn pressure(&self) -> MemoryPressureLevel {
        self.pressure
    }

    /// Transfers ownership of the reservation to the caller and disables automatic release.
    pub fn commit(mut self) -> MemoryPressureLevel {
        self.active = false;
        self.pressure
    }
}

impl Drop for MemoryReservationGuard {
    fn drop(&mut self) {
        if self.active {
            self.governor.release(&self.model_id, self.role, self.bytes);
        }
    }
}

#[derive(Default)]
struct GovernorState {
    logical_reserved_bytes: usize,
    per_model_roles: HashMap<String, HashMap<ModelRole, usize>>,
}

/// Coordinates memory reservations and GPU scheduling priority across loaded models.
pub struct MemoryGovernor {
    config: MemoryGovernorConfig,
    state: Mutex<GovernorState>,
    backend_probe: Mutex<Option<BackendMemoryProbe>>,
    arbiter: GpuPriorityArbiter,
}

impl MemoryGovernor {
    /// Creates a new governor wrapped in an [`Arc`] with the supplied budget configuration.
    pub fn new(config: MemoryGovernorConfig) -> Arc<Self> {
        Arc::new(Self {
            config,
            state: Mutex::new(GovernorState::default()),
            backend_probe: Mutex::new(None),
            arbiter: GpuPriorityArbiter::new(),
        })
    }

    /// Attaches or replaces the probe used to query live backend GPU allocations.
    pub fn attach_backend_probe(
        &self,
        probe: BackendMemoryProbe,
    ) {
        *self.backend_probe.lock() = Some(probe);
    }

    /// Returns the governor's configured thresholds.
    pub fn config(&self) -> MemoryGovernorConfig {
        self.config
    }

    /// Attempts to reserve `bytes` for `model_id` under `role`.
    ///
    /// Growth is rejected with [`MemoryGovernorError::WouldExceedWiredCap`] if the
    /// projected usage exceeds `wired_limit_bytes`, and with
    /// [`MemoryGovernorError::CriticalPressureRefused`] for [`ModelRole::KvCache`],
    /// [`ModelRole::Sidecar`], or [`ModelRole::AneWeights`] when projected usage
    /// exceeds `critical_watermark_bytes`.
    pub fn try_reserve(
        self: &Arc<Self>,
        model_id: &str,
        role: ModelRole,
        bytes: usize,
    ) -> Result<MemoryReservationGuard, MemoryGovernorError> {
        let backend_allocated_bytes = self.probe_backend_allocated_bytes();
        let mut state = self.state.lock();

        let current_effective = state.logical_reserved_bytes.max(backend_allocated_bytes);
        let projected_bytes = current_effective.saturating_add(bytes);

        if bytes > 0 {
            if projected_bytes > self.config.wired_limit_bytes {
                return Err(MemoryGovernorError::WouldExceedWiredCap {
                    requested_bytes: bytes,
                    projected_bytes,
                    wired_limit_bytes: self.config.wired_limit_bytes,
                });
            }
            if matches!(role, ModelRole::KvCache | ModelRole::Sidecar | ModelRole::AneWeights)
                && projected_bytes > self.config.critical_watermark_bytes
            {
                return Err(MemoryGovernorError::CriticalPressureRefused {
                    requested_bytes: bytes,
                    projected_bytes,
                    critical_watermark_bytes: self.config.critical_watermark_bytes,
                });
            }

            state.logical_reserved_bytes = state.logical_reserved_bytes.saturating_add(bytes);
            let roles = state.per_model_roles.entry(model_id.to_owned()).or_default();
            let entry = roles.entry(role).or_insert(0);
            *entry = entry.saturating_add(bytes);
        }

        Ok(MemoryReservationGuard {
            governor: Arc::clone(self),
            model_id: model_id.to_owned(),
            role,
            bytes,
            pressure: self.pressure_for(projected_bytes),
            active: true,
        })
    }

    /// Releases up to `bytes` previously reserved for `model_id` and `role`.
    pub fn release(
        &self,
        model_id: &str,
        role: ModelRole,
        bytes: usize,
    ) {
        if bytes == 0 {
            return;
        }
        let mut state = self.state.lock();
        let Some(roles) = state.per_model_roles.get_mut(model_id) else {
            return;
        };
        let Some(current) = roles.get_mut(&role) else {
            return;
        };
        let released = (*current).min(bytes);
        *current -= released;
        if *current == 0 {
            roles.remove(&role);
        }
        if roles.is_empty() {
            state.per_model_roles.remove(model_id);
        }
        state.logical_reserved_bytes = state.logical_reserved_bytes.saturating_sub(released);
    }

    /// Releases all reservations associated with `model_id`.
    pub fn release_model(
        &self,
        model_id: &str,
    ) {
        let mut state = self.state.lock();
        let Some(roles) = state.per_model_roles.remove(model_id) else {
            return;
        };
        let total: usize = roles.values().copied().fold(0usize, usize::saturating_add);
        state.logical_reserved_bytes = state.logical_reserved_bytes.saturating_sub(total);
    }

    /// Captures a consistent snapshot of current memory usage and pressure.
    pub fn snapshot(&self) -> MemorySnapshot {
        let backend_allocated_bytes = self.probe_backend_allocated_bytes();
        let state = self.state.lock();
        let logical_reserved_bytes = state.logical_reserved_bytes;
        let effective_used_bytes = logical_reserved_bytes.max(backend_allocated_bytes);
        let pressure = self.pressure_for(effective_used_bytes);
        let per_model_bytes = state
            .per_model_roles
            .iter()
            .map(|(model_id, roles)| {
                let sum = roles.values().copied().fold(0usize, usize::saturating_add);
                (model_id.clone(), sum)
            })
            .collect();

        MemorySnapshot {
            logical_reserved_bytes,
            backend_allocated_bytes,
            effective_used_bytes,
            wired_limit_bytes: self.config.wired_limit_bytes,
            high_watermark_bytes: self.config.high_watermark_bytes,
            critical_watermark_bytes: self.config.critical_watermark_bytes,
            pressure,
            per_model_bytes,
        }
    }

    /// Returns total logical bytes currently reserved under `role` across all models.
    pub fn role_reserved_bytes(
        &self,
        role: ModelRole,
    ) -> usize {
        self.state
            .lock()
            .per_model_roles
            .values()
            .filter_map(|roles| roles.get(&role).copied())
            .fold(0usize, usize::saturating_add)
    }

    /// Returns `true` when effective memory usage has reached the high watermark.
    pub fn needs_compaction(&self) -> bool {
        self.snapshot().pressure >= MemoryPressureLevel::HighWatermark
    }

    /// Returns the GPU priority arbiter shared by models governed by this instance.
    pub fn arbiter(&self) -> &GpuPriorityArbiter {
        &self.arbiter
    }

    fn probe_backend_allocated_bytes(&self) -> usize {
        let probe = self.backend_probe.lock().clone();
        probe.and_then(|callback| callback()).unwrap_or(0)
    }

    fn pressure_for(
        &self,
        used_bytes: usize,
    ) -> MemoryPressureLevel {
        if used_bytes >= self.config.critical_watermark_bytes {
            MemoryPressureLevel::Critical
        } else if used_bytes >= self.config.high_watermark_bytes {
            MemoryPressureLevel::HighWatermark
        } else {
            MemoryPressureLevel::Normal
        }
    }
}

struct ArbiterInner {
    active_coder_count: AtomicUsize,
    waiting_sidecar_count: AtomicUsize,
    active_sidecar_gpu_count: AtomicUsize,
    active_ane_sidecar_count: AtomicUsize,
    gate: Mutex<()>,
    condvar: Condvar,
    notify: Notify,
}

/// Priority arbiter giving [`GpuWorkloadPriority::InteractiveCoder`] immediate
/// admission while gating [`GpuWorkloadPriority::BackgroundSidecar`] until no
/// coder work is active.
#[derive(Clone)]
pub struct GpuPriorityArbiter {
    inner: Arc<ArbiterInner>,
}

impl GpuPriorityArbiter {
    /// Creates a new idle priority arbiter.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(ArbiterInner {
                active_coder_count: AtomicUsize::new(0),
                waiting_sidecar_count: AtomicUsize::new(0),
                active_sidecar_gpu_count: AtomicUsize::new(0),
                active_ane_sidecar_count: AtomicUsize::new(0),
                gate: Mutex::new(()),
                condvar: Condvar::new(),
                notify: Notify::new(),
            }),
        }
    }

    /// Immediately acquires a coder GPU guard, incrementing `active_coder_count`.
    pub fn acquire_coder(&self) -> CoderGpuGuard {
        self.inner.active_coder_count.fetch_add(1, Ordering::SeqCst);
        CoderGpuGuard {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Attempts to acquire a sidecar GPU guard without waiting if no coder is active.
    pub fn try_acquire_sidecar(&self) -> Option<SidecarGpuGuard> {
        if self.inner.active_coder_count.load(Ordering::SeqCst) == 0 {
            self.inner.active_sidecar_gpu_count.fetch_add(1, Ordering::SeqCst);
            Some(SidecarGpuGuard {
                inner: Arc::clone(&self.inner),
            })
        } else {
            None
        }
    }

    /// Blocks the current thread until no coder is active, then returns a sidecar guard.
    pub fn acquire_sidecar_blocking(&self) -> SidecarGpuGuard {
        let _waiting = WaitingSidecarGuard::enter(&self.inner);
        let mut guard = self.inner.gate.lock();
        while self.inner.active_coder_count.load(Ordering::SeqCst) > 0 {
            self.inner.condvar.wait(&mut guard);
        }
        self.inner.active_sidecar_gpu_count.fetch_add(1, Ordering::SeqCst);
        SidecarGpuGuard {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Asynchronously waits until no coder is active, then returns a sidecar guard.
    pub fn acquire_sidecar_async(&self) -> impl Future<Output = SidecarGpuGuard> + Send + '_ {
        let inner = Arc::clone(&self.inner);
        async move {
            let _waiting = WaitingSidecarGuard::enter(&inner);
            loop {
                let mut notified = pin!(inner.notify.notified());
                // Register in Notify's waiter queue before checking `active_coder_count`
                // so a concurrent final coder drop cannot race between the check and `.await`.
                notified.as_mut().enable();
                if inner.active_coder_count.load(Ordering::SeqCst) == 0 {
                    inner.active_sidecar_gpu_count.fetch_add(1, Ordering::SeqCst);
                    return SidecarGpuGuard {
                        inner: Arc::clone(&inner),
                    };
                }
                notified.await;
            }
        }
    }

    /// Acquires a sidecar execution lane without waiting for interactive coder work.
    ///
    /// The server uses this for independent model sessions: the per-session mutex
    /// serializes requests for one model, while Metal safely accepts command buffers
    /// from both model streams on the shared context queue.
    pub fn acquire_sidecar_concurrent(&self) -> SidecarGpuGuard {
        self.inner.active_sidecar_gpu_count.fetch_add(1, Ordering::SeqCst);
        SidecarGpuGuard {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Returns the number of currently held [`CoderGpuGuard`] instances.
    pub fn active_coder_count(&self) -> usize {
        self.inner.active_coder_count.load(Ordering::SeqCst)
    }

    /// Returns the number of sidecar callers currently waiting for active coders to finish.
    pub fn waiting_sidecar_count(&self) -> usize {
        self.inner.waiting_sidecar_count.load(Ordering::SeqCst)
    }

    /// Returns the number of currently held [`SidecarGpuGuard`] instances.
    pub fn active_sidecar_gpu_count(&self) -> usize {
        self.inner.active_sidecar_gpu_count.load(Ordering::SeqCst)
    }

    /// Acquires a non-blocking ANE coprocessor guard so LFM3 batched prefill executes
    /// concurrently with [`CoderGpuGuard`] without waiting for the GPU lock.
    pub fn acquire_sidecar_ane(&self) -> SidecarAneGuard {
        self.inner.active_ane_sidecar_count.fetch_add(1, Ordering::SeqCst);
        SidecarAneGuard {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Returns the number of concurrently running ANE sidecar prefills.
    pub fn active_ane_sidecar_count(&self) -> usize {
        self.inner.active_ane_sidecar_count.load(Ordering::SeqCst)
    }
}

impl Default for GpuPriorityArbiter {
    fn default() -> Self {
        Self::new()
    }
}

struct WaitingSidecarGuard<'a>(&'a ArbiterInner);

impl<'a> WaitingSidecarGuard<'a> {
    fn enter(inner: &'a ArbiterInner) -> Self {
        inner.waiting_sidecar_count.fetch_add(1, Ordering::SeqCst);
        Self(inner)
    }
}

impl Drop for WaitingSidecarGuard<'_> {
    fn drop(&mut self) {
        self.0.waiting_sidecar_count.fetch_sub(1, Ordering::SeqCst);
    }
}

/// RAII guard representing an active interactive coder GPU workload.
pub struct CoderGpuGuard {
    inner: Arc<ArbiterInner>,
}

impl Drop for CoderGpuGuard {
    fn drop(&mut self) {
        let prev = self.inner.active_coder_count.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 {
            // Hold `gate` around `condvar.notify_all()` so blocking waiters cannot miss the
            // transition between inspecting `active_coder_count` and sleeping in `condvar.wait`.
            let _guard = self.inner.gate.lock();
            self.inner.condvar.notify_all();
            self.inner.notify.notify_waiters();
        }
    }
}

/// RAII guard representing an active background sidecar GPU workload.
pub struct SidecarGpuGuard {
    inner: Arc<ArbiterInner>,
}

impl Drop for SidecarGpuGuard {
    fn drop(&mut self) {
        self.inner.active_sidecar_gpu_count.fetch_sub(1, Ordering::SeqCst);
    }
}

/// RAII guard representing an active LFM3 ANE coprocessor prefill running concurrently with GPU decode.
pub struct SidecarAneGuard {
    inner: Arc<ArbiterInner>,
}

impl Drop for SidecarAneGuard {
    fn drop(&mut self) {
        self.inner.active_ane_sidecar_count.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/engine/governor_test.rs"]
mod tests;
