//! Process-wide routing mode for sidecar (LFM3) prefill between the Apple Neural Engine and Metal.
//!
//! ANE prefill is slower than Metal and draws more power, so it is only worthwhile while the GPU is busy
//! with the coder. [`SidecarRoutingMode::Static`] (default) keeps the historical behaviour: use ANE whenever
//! the static eligibility checks pass. [`SidecarRoutingMode::Auto`] additionally requires an active coder.

use std::sync::atomic::{AtomicU8, Ordering};

/// Environment variable selecting the routing mode (`static` | `auto`, case-insensitive).
pub const SIDECAR_ROUTING_ENV: &str = "UZU_SIDECAR_ROUTING";

/// How sidecar prefill picks between ANE and Metal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SidecarRoutingMode {
    /// Use ANE whenever the static eligibility checks pass (historical behaviour).
    #[default]
    Static,
    /// Use ANE only when it is eligible AND a coder request is active; otherwise Metal.
    Auto,
}

/// Device chosen for a sidecar prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillDevice {
    Ane,
    Metal,
}

impl SidecarRoutingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Auto => "auto",
        }
    }
}

/// Pure parser. Returns the mode plus an optional warning to print once. Unset/blank is Static silently;
/// an unknown value is Static with a warning.
pub fn parse_sidecar_routing(raw: Option<&str>) -> (SidecarRoutingMode, Option<String>) {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (SidecarRoutingMode::Static, None);
    };
    if raw.eq_ignore_ascii_case("static") {
        (SidecarRoutingMode::Static, None)
    } else if raw.eq_ignore_ascii_case("auto") {
        (SidecarRoutingMode::Auto, None)
    } else {
        (
            SidecarRoutingMode::Static,
            Some(format!("[ane] ignoring invalid {SIDECAR_ROUTING_ENV}={raw:?} (expected static|auto); using static")),
        )
    }
}

/// Pure routing decision, evaluated after all static ANE eligibility checks.
pub fn choose_sidecar_prefill_device(
    mode: SidecarRoutingMode,
    ane_eligible: bool,
    coder_active: bool,
) -> PrefillDevice {
    match mode {
        SidecarRoutingMode::Static if ane_eligible => PrefillDevice::Ane,
        SidecarRoutingMode::Auto if ane_eligible && coder_active => PrefillDevice::Ane,
        _ => PrefillDevice::Metal,
    }
}

/// Environment variable: `1|true|on|yes` lets `auto` routing also use the ANE while the coder is idle if the Mac is
/// on battery (see [`choose_sidecar_prefill_device_with_battery`]). Default off.
pub const SIDECAR_ANE_ON_BATTERY_ENV: &str = "UZU_SIDECAR_ANE_ON_BATTERY";

/// Environment variable: the shortest prompt (tokens) the battery rule sends to the ANE. Default
/// [`BATTERY_MIN_TOKENS_DEFAULT`]; `0` means no minimum.
pub const SIDECAR_BATTERY_MIN_TOKENS_ENV: &str = "UZU_SIDECAR_BATTERY_MIN_TOKENS";

/// Measured on the M3 Pro on battery (2026-12-22, LFM3 1.7B, ADR-016..018 applied): ANE prefill was slower than
/// Metal at 128..1024 tokens (2.5x..1.1x) and even at 2048 (2.14 s vs 2.20 s).
pub const BATTERY_MIN_TOKENS_DEFAULT: usize = 2048;

/// Opt-in battery rule for `auto` routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatteryRouting {
    pub enabled: bool,
    pub min_tokens: usize,
}

impl Default for BatteryRouting {
    fn default() -> Self {
        Self {
            enabled: false,
            min_tokens: BATTERY_MIN_TOKENS_DEFAULT,
        }
    }
}

/// Pure parser for [`SIDECAR_ANE_ON_BATTERY_ENV`] and [`SIDECAR_BATTERY_MIN_TOKENS_ENV`]. Unset, blank and off values
/// disable the rule silently; an unknown value disables it with a warning; an unparsable minimum keeps the default
/// with a warning.
pub fn parse_battery_routing(
    enabled_raw: Option<&str>,
    min_tokens_raw: Option<&str>,
) -> (BatteryRouting, Vec<String>) {
    let mut cfg = BatteryRouting::default();
    let mut warnings = Vec::new();
    if let Some(raw) = enabled_raw.map(str::trim).filter(|s| !s.is_empty()) {
        match raw.to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => cfg.enabled = true,
            "0" | "false" | "off" | "no" => {},
            _ => warnings.push(format!(
                "[ane] ignoring invalid {SIDECAR_ANE_ON_BATTERY_ENV}={raw:?} (expected 1|0); battery routing stays off"
            )),
        }
    }
    if let Some(raw) = min_tokens_raw.map(str::trim).filter(|s| !s.is_empty()) {
        match raw.parse::<usize>() {
            Ok(v) => cfg.min_tokens = v,
            Err(_) => warnings.push(format!(
                "[ane] ignoring invalid {SIDECAR_BATTERY_MIN_TOKENS_ENV}={raw:?}; using {BATTERY_MIN_TOKENS_DEFAULT}"
            )),
        }
    }
    (cfg, warnings)
}

static BATTERY_OVERRIDE: std::sync::Mutex<Option<BatteryRouting>> = std::sync::Mutex::new(None);

/// Overrides the battery rule read from the environment (`None` returns to the environment value).
pub fn set_battery_routing(cfg: Option<BatteryRouting>) {
    *BATTERY_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()) = cfg;
}

/// Effective battery rule: the [`set_battery_routing`] override if any, else the environment (read once per
/// process; warnings printed once).
pub fn battery_routing() -> BatteryRouting {
    if let Some(cfg) = *BATTERY_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()) {
        return cfg;
    }
    static CFG: std::sync::OnceLock<BatteryRouting> = std::sync::OnceLock::new();
    *CFG.get_or_init(|| {
        let (cfg, warnings) = parse_battery_routing(
            std::env::var(SIDECAR_ANE_ON_BATTERY_ENV).ok().as_deref(),
            std::env::var(SIDECAR_BATTERY_MIN_TOKENS_ENV).ok().as_deref(),
        );
        for warning in warnings {
            eprintln!("{warning}");
        }
        cfg
    })
}

/// Why a sidecar prefill went where it went (for the routing log line).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteReason {
    /// A static ANE eligibility check failed.
    NotEligible,
    /// `static` mode: ANE whenever eligible.
    Static,
    /// `auto` mode with a coder request active.
    CoderActive,
    /// `auto` mode, coder idle, battery rule on and the Mac is on battery.
    OnBattery,
    /// As `OnBattery`, but the prompt is shorter than the battery rule's minimum.
    BelowBatteryMinimum,
    /// `auto` mode, coder idle, on AC (or the battery rule is off).
    GpuIdle,
}

impl RouteReason {
    pub fn describe(self) -> &'static str {
        match self {
            Self::NotEligible => "not eligible",
            Self::Static => "static routing",
            Self::CoderActive => "coder active (auto routing)",
            Self::OnBattery => "on battery (auto routing)",
            Self::BelowBatteryMinimum => "on battery but prompt below the battery minimum (auto routing)",
            Self::GpuIdle => "GPU idle (auto routing)",
        }
    }
}

/// [`choose_sidecar_prefill_device`] plus the opt-in battery rule: in `auto` mode with the coder idle, an eligible
/// prompt of at least `battery.min_tokens` tokens goes to the ANE when `battery.enabled` and `on_battery`. With the
/// rule off the device is always the same as [`choose_sidecar_prefill_device`]'s. Pure.
pub fn choose_sidecar_prefill_device_with_battery(
    mode: SidecarRoutingMode,
    ane_eligible: bool,
    coder_active: bool,
    battery: BatteryRouting,
    on_battery: bool,
    prompt_tokens: usize,
) -> (PrefillDevice, RouteReason) {
    if !ane_eligible {
        return (PrefillDevice::Metal, RouteReason::NotEligible);
    }
    match mode {
        SidecarRoutingMode::Static => (PrefillDevice::Ane, RouteReason::Static),
        SidecarRoutingMode::Auto if coder_active => (PrefillDevice::Ane, RouteReason::CoderActive),
        SidecarRoutingMode::Auto if battery.enabled && on_battery => {
            if prompt_tokens >= battery.min_tokens {
                (PrefillDevice::Ane, RouteReason::OnBattery)
            } else {
                (PrefillDevice::Metal, RouteReason::BelowBatteryMinimum)
            }
        },
        SidecarRoutingMode::Auto => (PrefillDevice::Metal, RouteReason::GpuIdle),
    }
}

const UNSET: u8 = 0;
const STATIC: u8 = 1;
const AUTO: u8 = 2;

static MODE: AtomicU8 = AtomicU8::new(UNSET);

fn encode(mode: SidecarRoutingMode) -> u8 {
    match mode {
        SidecarRoutingMode::Static => STATIC,
        SidecarRoutingMode::Auto => AUTO,
    }
}

/// Sets the process-wide mode, overriding the environment. Call before engines and models are created.
pub fn set_sidecar_routing_mode(mode: SidecarRoutingMode) {
    MODE.store(encode(mode), Ordering::SeqCst);
}

/// Effective process-wide mode. Until [`set_sidecar_routing_mode`] is called it is read once from
/// `UZU_SIDECAR_ROUTING` (an invalid value warns once and uses Static).
pub fn sidecar_routing_mode() -> SidecarRoutingMode {
    match MODE.load(Ordering::SeqCst) {
        AUTO => SidecarRoutingMode::Auto,
        STATIC => SidecarRoutingMode::Static,
        _ => {
            let (mode, warning) = parse_sidecar_routing(std::env::var(SIDECAR_ROUTING_ENV).ok().as_deref());
            // Only the first initialiser prints the warning; an explicit setter always wins.
            match MODE.compare_exchange(UNSET, encode(mode), Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => {
                    if let Some(warning) = warning {
                        eprintln!("{warning}");
                    }
                    mode
                },
                Err(current) => {
                    if current == AUTO {
                        SidecarRoutingMode::Auto
                    } else {
                        SidecarRoutingMode::Static
                    }
                },
            }
        },
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/engine/sidecar_routing_test.rs"]
mod tests;
