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
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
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
const WIRED_LIMIT_ENV: &str = "UZU_WIRED_LIMIT_MB";
const IOGPU_WIRED_LIMIT_SYSCTL: &str = "iogpu.wired_limit_mb";
/// Largest share of physical RAM the wired limit may take (matches 42 GiB of 48 GiB).
pub const MAX_WIRED_FRACTION_OF_RAM: f64 = 0.875;
/// Estimate of the macOS default GPU wired cap (used when `iogpu.wired_limit_mb` is 0).
pub const DEFAULT_GPU_WIRED_FRACTION_OF_RAM: f64 = 0.75;
/// RAM assumed when `hw.memsize` cannot be read (e.g. non-macOS): the 48 GiB reference host.
const FALLBACK_RAM_BYTES: u64 = 48 * GIB as u64;

static WARNED_SYSCTL_ZERO: AtomicBool = AtomicBool::new(false);
static WARNED_RAM_UNKNOWN: AtomicBool = AtomicBool::new(false);
static WARNED_SYSCTL_CLAMP: AtomicBool = AtomicBool::new(false);
static WARNED_ENV_CLAMP: AtomicBool = AtomicBool::new(false);
static WARNED_LIMIT_CLAMP: AtomicBool = AtomicBool::new(false);
static WARNED_LIMIT_ZERO: AtomicBool = AtomicBool::new(false);

fn warn_once(
    flag: &AtomicBool,
    message: impl FnOnce() -> String,
) {
    if !flag.swap(true, Ordering::Relaxed) {
        eprintln!("{}", message());
    }
}

static WARNED_PER_ENGINE: AtomicBool = AtomicBool::new(false);
/// Env kill switch: `1`/`true` makes [`Engine`](super::Engine) governors use isolated accounting.
pub(crate) const PER_ENGINE_GOVERNOR_ENV: &str = "UZU_GOVERNOR_PER_ENGINE";

/// Pure parser for [`PER_ENGINE_GOVERNOR_ENV`]: only `1` or `true` (case-insensitive, trimmed) enable it.
pub(crate) fn per_engine_governor_from_env_value(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("true")
    })
}

/// Reads [`PER_ENGINE_GOVERNOR_ENV`]; logs once when per-engine mode is active.
pub(crate) fn per_engine_governor_requested() -> bool {
    let enabled = per_engine_governor_from_env_value(std::env::var(PER_ENGINE_GOVERNOR_ENV).ok().as_deref());
    if enabled {
        warn_once(&WARNED_PER_ENGINE, || {
            format!(
                "uzu: {PER_ENGINE_GOVERNOR_ENV} set; each Engine uses an isolated memory governor (no process-wide accounting)"
            )
        });
    }
    enabled
}

fn fmt_gib(bytes: usize) -> String {
    let text = format!("{:.2}", bytes as f64 / GIB as f64);
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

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

    /// Maximum wired limit allowed for `ram_bytes` of physical RAM
    /// (`MAX_WIRED_FRACTION_OF_RAM`).
    pub fn max_wired_limit_bytes_for_ram(ram_bytes: u64) -> usize {
        (ram_bytes as f64 * MAX_WIRED_FRACTION_OF_RAM) as usize
    }

    /// Estimated macOS default GPU wired cap for `ram_bytes` of RAM
    /// (`DEFAULT_GPU_WIRED_FRACTION_OF_RAM`).
    pub fn default_gpu_wired_limit_bytes_for_ram(ram_bytes: u64) -> usize {
        (ram_bytes as f64 * DEFAULT_GPU_WIRED_FRACTION_OF_RAM) as usize
    }

    /// Derives watermarks proportionally from a given wired limit in bytes.
    ///
    /// Reads `hw.memsize` via sysctl (side effect), clamps the limit to
    /// `MAX_WIRED_FRACTION_OF_RAM` (0.875) x RAM and prints a one-time warning to stderr when
    /// it clamps. If RAM cannot be read the value is used unclamped (with a one-time warning).
    /// For the fixed 48 GiB profile use [`Self::m4_pro_48gb`] instead.
    pub fn with_wired_limit_bytes(wired_limit_bytes: usize) -> Self {
        Self::with_wired_limit_bytes_for_ram(wired_limit_bytes, Self::detect_host_ram_bytes())
    }

    /// Like [`Self::with_wired_limit_bytes`] with an explicit RAM size (`None` = unknown RAM: no clamping, one-time warning).
    pub fn with_wired_limit_bytes_for_ram(
        wired_limit_bytes: usize,
        ram_bytes: Option<u64>,
    ) -> Self {
        let mut wired = wired_limit_bytes;
        if let Some(ram) = ram_bytes.filter(|ram| *ram > 0) {
            let max = Self::max_wired_limit_bytes_for_ram(ram);
            if wired > max {
                warn_once(&WARNED_LIMIT_CLAMP, || Self::wired_clamp_warning(wired, max, ram));
                wired = max;
            }
        } else {
            warn_once(&WARNED_RAM_UNKNOWN, Self::ram_unknown_warning);
        }
        if wired == 0 {
            warn_once(&WARNED_LIMIT_ZERO, Self::zero_wired_warning);
        }
        Self::derive_from_wired(wired)
    }

    /// Derives watermarks from `wired_limit_bytes` without clamping.
    fn derive_from_wired(wired_limit_bytes: usize) -> Self {
        // Preserve the 42 GiB profile ratios: 11/12 (~38.5 GiB) and 20/21 (~40.0 GiB).
        let high_watermark_bytes = ((wired_limit_bytes as u128 * 11) / 12) as usize;
        let critical_watermark_bytes = ((wired_limit_bytes as u128 * 20) / 21) as usize;
        Self {
            wired_limit_bytes,
            high_watermark_bytes,
            critical_watermark_bytes,
        }
    }

    /// Fallible constructor: returns an error instead of clamping when
    /// `high < critical <= wired_limit <= MAX_WIRED_FRACTION_OF_RAM * ram` is violated.
    /// `ram_bytes = None` skips the RAM check.
    pub fn try_with_limits(
        wired_limit_bytes: usize,
        high_watermark_bytes: usize,
        critical_watermark_bytes: usize,
        ram_bytes: Option<u64>,
    ) -> Result<Self, MemoryGovernorConfigError> {
        let config = Self {
            wired_limit_bytes,
            high_watermark_bytes,
            critical_watermark_bytes,
        };
        config.validate(ram_bytes)?;
        Ok(config)
    }

    /// Checks `0 < high < critical <= wired_limit <= MAX_WIRED_FRACTION_OF_RAM * ram`.
    /// `ram_bytes = None` skips the RAM check.
    pub fn validate(
        &self,
        ram_bytes: Option<u64>,
    ) -> Result<(), MemoryGovernorConfigError> {
        if self.wired_limit_bytes == 0 {
            return Err(MemoryGovernorConfigError::ZeroWiredLimit);
        }
        if self.high_watermark_bytes >= self.critical_watermark_bytes {
            return Err(MemoryGovernorConfigError::HighNotBelowCritical {
                high_watermark_bytes: self.high_watermark_bytes,
                critical_watermark_bytes: self.critical_watermark_bytes,
            });
        }
        if self.critical_watermark_bytes > self.wired_limit_bytes {
            return Err(MemoryGovernorConfigError::CriticalAboveWired {
                critical_watermark_bytes: self.critical_watermark_bytes,
                wired_limit_bytes: self.wired_limit_bytes,
            });
        }
        if let Some(ram) = ram_bytes.filter(|ram| *ram > 0) {
            let max = Self::max_wired_limit_bytes_for_ram(ram);
            if self.wired_limit_bytes > max {
                return Err(MemoryGovernorConfigError::WiredAboveRam {
                    wired_limit_bytes: self.wired_limit_bytes,
                    max_wired_bytes: max,
                    ram_bytes: ram,
                });
            }
        }
        Ok(())
    }

    /// Physical RAM in bytes from `sysctl hw.memsize`; `None` when unavailable (e.g. non-macOS).
    pub(crate) fn detect_host_ram_bytes() -> Option<u64> {
        read_hw_memsize()
    }

    /// Reads `iogpu.wired_limit_mb` and physical RAM from the host, using
    /// `UZU_WIRED_LIMIT_MB` as an explicit override. Values are clamped to
    /// `MAX_WIRED_FRACTION_OF_RAM` of RAM; a zero sysctl falls back to an estimate of the
    /// macOS default GPU wired cap (`DEFAULT_GPU_WIRED_FRACTION_OF_RAM` of RAM).
    pub fn from_host_or_default() -> Self {
        let env_mb = match std::env::var(WIRED_LIMIT_ENV) {
            Ok(value) => match value.parse::<u64>() {
                Ok(limit_mb) => Some(limit_mb),
                Err(error) => {
                    eprintln!(
                        "[memory] Ignoring invalid {WIRED_LIMIT_ENV}={value:?}: {error}; probing \
                         iogpu.wired_limit_mb"
                    );
                    None
                },
            },
            Err(_) => None,
        };
        Self::from_host_values(Self::detect_host_ram_bytes(), read_iogpu_wired_limit_mb().map(|mb| mb as u64), env_mb)
    }

    /// Deterministic core of [`Self::from_host_or_default`]. `env_mb` takes precedence over
    /// `iogpu_mb`; `None`/0 selects the default-GPU-cap estimate.
    ///
    /// With known RAM, explicit values above `MAX_WIRED_FRACTION_OF_RAM` x RAM are clamped.
    /// With unknown RAM (`None`), explicit values are NOT clamped and a one-time warning is
    /// printed; the 48 GiB fallback is used only to derive the sysctl=0 default.
    pub(crate) fn from_host_values(
        ram_bytes: Option<u64>,
        iogpu_mb: Option<u64>,
        env_mb: Option<u64>,
    ) -> Self {
        let known_ram = ram_bytes.filter(|ram| *ram > 0);
        if known_ram.is_none() {
            warn_once(&WARNED_RAM_UNKNOWN, Self::ram_unknown_warning);
        }

        let (requested_mb, source, flag) = match (env_mb, iogpu_mb) {
            (Some(mb), _) => (mb, WIRED_LIMIT_ENV, &WARNED_ENV_CLAMP),
            (None, mb) => (mb.unwrap_or(0), IOGPU_WIRED_LIMIT_SYSCTL, &WARNED_SYSCTL_CLAMP),
        };

        if requested_mb == 0 {
            warn_once(&WARNED_SYSCTL_ZERO, || Self::sysctl_zero_warning(known_ram));
            let ram = known_ram.unwrap_or(FALLBACK_RAM_BYTES);
            let max_bytes = Self::max_wired_limit_bytes_for_ram(ram);
            let default_bytes = Self::default_gpu_wired_limit_bytes_for_ram(ram).min(max_bytes);
            return Self::derive_from_wired(default_bytes);
        }

        let requested_bytes = usize::try_from(requested_mb).unwrap_or(usize::MAX).saturating_mul(MIB);
        if let Some(ram) = known_ram {
            let max_bytes = Self::max_wired_limit_bytes_for_ram(ram);
            if requested_bytes > max_bytes {
                warn_once(flag, || Self::requested_clamp_warning(source, requested_mb, ram, max_bytes));
                return Self::derive_from_wired(max_bytes);
            }
        }
        Self::derive_from_wired(requested_bytes)
    }

    pub(crate) fn ram_unknown_warning() -> String {
        format!(
            "[memory] WARNING: could not read hw.memsize; wired limits are NOT clamped to RAM (assuming {} GiB only \
             for the {IOGPU_WIRED_LIMIT_SYSCTL}=0 default).",
            fmt_gib(FALLBACK_RAM_BYTES as usize)
        )
    }

    pub(crate) fn wired_clamp_warning(
        wired: usize,
        max: usize,
        ram: u64,
    ) -> String {
        format!(
            "[memory] WARNING: wired limit {} GiB exceeds {} GiB (87.5% of {} GiB RAM); clamping.",
            fmt_gib(wired),
            fmt_gib(max),
            fmt_gib(ram as usize)
        )
    }

    pub(crate) fn zero_wired_warning() -> String {
        "[memory] WARNING: wired limit is 0; every reservation will be refused.".to_owned()
    }

    pub(crate) fn requested_clamp_warning(
        source: &str,
        requested_mb: u64,
        ram: u64,
        max_bytes: usize,
    ) -> String {
        format!(
            "[memory] WARNING: {source}={requested_mb} MB exceeds 87.5% of physical RAM ({} GiB); clamping to {} MB \
             ({} GiB). Use a value <= {} MB.",
            fmt_gib(ram as usize),
            max_bytes / MIB,
            fmt_gib(max_bytes),
            max_bytes / MIB
        )
    }

    /// Warning shown when `iogpu.wired_limit_mb` is 0, with figures derived from `ram_bytes`.
    pub(crate) fn sysctl_zero_warning(ram_bytes: Option<u64>) -> String {
        let ram = ram_bytes.filter(|ram| *ram > 0).unwrap_or(FALLBACK_RAM_BYTES);
        let max_bytes = Self::max_wired_limit_bytes_for_ram(ram);
        let default_bytes = Self::default_gpu_wired_limit_bytes_for_ram(ram);
        let suggested_mb = max_bytes / MIB;
        let assumed = if ram_bytes.is_some() {
            ""
        } else {
            " (physical RAM unknown; assuming 48 GiB)"
        };
        format!(
            "[memory] WARNING: {IOGPU_WIRED_LIMIT_SYSCTL} is 0 (macOS reboot default). Run `sudo sysctl \
             {IOGPU_WIRED_LIMIT_SYSCTL}={suggested_mb}` to enable the full {} GiB budget (87.5% of {} GiB \
             RAM){assumed}. Using the conservative {} GiB limit (75% of RAM) for this process; set \
             {WIRED_LIMIT_ENV}={suggested_mb} to override explicitly for benchmarking.",
            fmt_gib(max_bytes),
            fmt_gib(ram as usize),
            fmt_gib(default_bytes),
        )
    }
}

/// Invalid memory budget configuration.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MemoryGovernorConfigError {
    #[error("wired limit must be non-zero")]
    ZeroWiredLimit,
    #[error("high watermark {high_watermark_bytes} must be below critical watermark {critical_watermark_bytes}")]
    HighNotBelowCritical {
        high_watermark_bytes: usize,
        critical_watermark_bytes: usize,
    },
    #[error("critical watermark {critical_watermark_bytes} must not exceed wired limit {wired_limit_bytes}")]
    CriticalAboveWired {
        critical_watermark_bytes: usize,
        wired_limit_bytes: usize,
    },
    #[error("wired limit {wired_limit_bytes} exceeds the allowed {max_wired_bytes} bytes for {ram_bytes} bytes of RAM")]
    WiredAboveRam {
        wired_limit_bytes: usize,
        max_wired_bytes: usize,
        ram_bytes: u64,
    },
}

impl Default for MemoryGovernorConfig {
    /// Host-detected budget, equivalent to [`MemoryGovernorConfig::from_host_or_default`].
    ///
    /// Reads `hw.memsize`, `iogpu.wired_limit_mb` and `UZU_WIRED_LIMIT_MB` (side effects:
    /// sysctl calls and one-time warnings on stderr) and clamps the wired limit to
    /// `MAX_WIRED_FRACTION_OF_RAM` (0.875) x RAM. This is safer on smaller Macs than a fixed
    /// 48 GiB profile. Use [`MemoryGovernorConfig::m4_pro_48gb`] for the fixed preset.
    fn default() -> Self {
        Self::from_host_or_default()
    }
}

#[cfg(target_os = "macos")]
fn read_sysctl_u64(name: &[u8]) -> Option<u64> {
    use std::ffi::CStr;

    let name = CStr::from_bytes_with_nul(name).ok()?;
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
        4 => u64::try_from(i32::from_ne_bytes(buf[..4].try_into().ok()?)).ok(),
        8 => u64::try_from(i64::from_ne_bytes(buf)).ok(),
        _ => None,
    }
}

#[cfg(target_os = "macos")]
fn read_iogpu_wired_limit_mb() -> Option<usize> {
    usize::try_from(read_sysctl_u64(b"iogpu.wired_limit_mb\0")?).ok()
}

#[cfg(target_os = "macos")]
fn read_hw_memsize() -> Option<u64> {
    read_sysctl_u64(b"hw.memsize\0").filter(|bytes| *bytes > 0)
}

#[cfg(not(target_os = "macos"))]
fn read_iogpu_wired_limit_mb() -> Option<usize> {
    None
}

#[cfg(not(target_os = "macos"))]
fn read_hw_memsize() -> Option<u64> {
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
    /// Bytes reserved through this governor only.
    pub logical_reserved_bytes: usize,
    /// Logical bytes counted for admission: the process-wide total for a
    /// process-shared governor, otherwise equal to `logical_reserved_bytes`.
    pub process_reserved_bytes: usize,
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

/// Process-scope total of logical bytes reserved by every process-shared governor.
///
/// Lock order (everywhere): this lock first, then a governor's `state` lock.
/// Never take this lock while holding a `state` lock. The backend probe is
/// always called before either lock is taken.
static PROCESS_RESERVED: Mutex<usize> = Mutex::new(0);

#[derive(Default)]
struct GovernorState {
    logical_reserved_bytes: usize,
    per_model_roles: HashMap<String, HashMap<ModelRole, usize>>,
}

impl Drop for MemoryGovernor {
    /// Safety net: a governor only drops once no guard holds its `Arc`, so anything still
    /// reserved is orphaned (e.g. committed and never released). Return it to the process total.
    fn drop(&mut self) {
        if !self.process_shared {
            return;
        }
        let orphaned = self.state.get_mut().logical_reserved_bytes;
        if orphaned > 0 {
            let mut total = PROCESS_RESERVED.lock();
            *total = total.saturating_sub(orphaned);
        }
    }
}

/// Coordinates memory reservations and GPU scheduling priority across loaded models.
pub struct MemoryGovernor {
    config: MemoryGovernorConfig,
    /// When true, reservations are also counted in [`PROCESS_RESERVED`] and admission
    /// is checked against that process-wide total instead of this governor's own.
    process_shared: bool,
    state: Mutex<GovernorState>,
    backend_probe: Mutex<Option<BackendMemoryProbe>>,
    arbiter: GpuPriorityArbiter,
}

impl MemoryGovernor {
    /// Creates a new governor wrapped in an [`Arc`] with the supplied budget configuration.
    pub fn new(config: MemoryGovernorConfig) -> Arc<Self> {
        Self::build(config, false)
    }

    /// Creates a governor whose reservations are counted in a process-wide total
    /// shared by every governor created through this constructor.
    ///
    /// Admission checks `max(process_total, backend_probe) + bytes` against this
    /// governor's own limits, atomically. Config, stats and the
    /// [`GpuPriorityArbiter`] stay per governor. Lock order: process total, then
    /// governor state.
    pub fn new_process_shared(config: MemoryGovernorConfig) -> Arc<Self> {
        Self::build(config, true)
    }

    fn build(
        config: MemoryGovernorConfig,
        process_shared: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            config,
            process_shared,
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
        let mut process_total = self.lock_process_total();
        let mut state = self.state.lock();

        let accounted = process_total.as_deref().copied().unwrap_or(state.logical_reserved_bytes);
        let current_effective = accounted.max(backend_allocated_bytes);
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
            if let Some(total) = process_total.as_deref_mut() {
                *total = total.saturating_add(bytes);
            }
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
        let mut process_total = self.lock_process_total();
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
        if let Some(total) = process_total.as_deref_mut() {
            *total = total.saturating_sub(released);
        }
    }

    /// Releases all reservations associated with `model_id`.
    pub fn release_model(
        &self,
        model_id: &str,
    ) {
        let mut process_total = self.lock_process_total();
        let mut state = self.state.lock();
        let Some(roles) = state.per_model_roles.remove(model_id) else {
            return;
        };
        let total: usize = roles.values().copied().fold(0usize, usize::saturating_add);
        state.logical_reserved_bytes = state.logical_reserved_bytes.saturating_sub(total);
        if let Some(process_total) = process_total.as_deref_mut() {
            *process_total = process_total.saturating_sub(total);
        }
    }

    /// Captures a consistent snapshot of current memory usage and pressure.
    pub fn snapshot(&self) -> MemorySnapshot {
        let backend_allocated_bytes = self.probe_backend_allocated_bytes();
        let process_total = self.lock_process_total();
        let state = self.state.lock();
        let logical_reserved_bytes = state.logical_reserved_bytes;
        let process_reserved_bytes = process_total.as_deref().copied().unwrap_or(logical_reserved_bytes);
        let effective_used_bytes = process_reserved_bytes.max(backend_allocated_bytes);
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
            process_reserved_bytes,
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

    /// Locks the process-wide total when this governor is process-shared.
    /// Must be taken before `self.state` (see [`PROCESS_RESERVED`]).
    fn lock_process_total(&self) -> Option<parking_lot::MutexGuard<'static, usize>> {
        self.process_shared.then(|| PROCESS_RESERVED.lock())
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
    sidecar_prefills_on_ane: AtomicU64,
    sidecar_prefills_on_metal_by_routing: AtomicU64,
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
                sidecar_prefills_on_ane: AtomicU64::new(0),
                sidecar_prefills_on_metal_by_routing: AtomicU64::new(0),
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

    /// Records a sidecar prefill that the routing decision sent to the ANE.
    pub fn record_sidecar_prefill_on_ane(&self) {
        self.inner.sidecar_prefills_on_ane.fetch_add(1, Ordering::Relaxed);
    }

    /// Records an ANE-eligible sidecar prefill that routing sent to Metal instead (GPU idle, auto mode).
    pub fn record_sidecar_prefill_on_metal_by_routing(&self) {
        self.inner.sidecar_prefills_on_metal_by_routing.fetch_add(1, Ordering::Relaxed);
    }

    /// Total sidecar prefills routed to the ANE since process start.
    pub fn sidecar_prefills_on_ane(&self) -> u64 {
        self.inner.sidecar_prefills_on_ane.load(Ordering::Relaxed)
    }

    /// Total ANE-eligible sidecar prefills routed to Metal by the auto routing policy.
    pub fn sidecar_prefills_on_metal_by_routing(&self) -> u64 {
        self.inner.sidecar_prefills_on_metal_by_routing.load(Ordering::Relaxed)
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
