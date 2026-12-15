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
