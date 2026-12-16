//! Process-wide switch for adaptive speculative draft depth (`speculators::depth_controller`).
//!
//! When on and a DFlash speculator is loaded, each decode pass picks between plain decode and the configured
//! DFlash tree at reduced or full budget, by expected tokens per second. OFF by default: with it off the decode
//! path is exactly the fixed-shape path. Pattern follows [`super::prompt_lookup_config`]: a pure parser, a
//! process-wide atomic seeded lazily from the environment, and an explicit setter that wins over the environment.

use std::sync::atomic::{AtomicU8, Ordering};

/// `1`/`true` (case-insensitive) enables, `0`/`false`/unset disables.
pub const SPEC_DEPTH_CONTROL_ENV: &str = "UZU_SPEC_DEPTH_CONTROL";

/// Pure parser over the raw environment value (`None` = unset). Unset/blank is off silently; an invalid value is
/// off with one warning.
pub fn parse_spec_depth_control(raw: Option<&str>) -> (bool, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (false, warnings);
    };
    let enabled = if raw == "1" || raw.eq_ignore_ascii_case("true") {
        true
    } else {
        if !(raw == "0" || raw.eq_ignore_ascii_case("false")) {
            warnings.push(format!(
                "[spec-depth] ignoring invalid {SPEC_DEPTH_CONTROL_ENV}={raw:?} (expected 1|true|0|false); disabled"
            ));
        }
        false
    };
    (enabled, warnings)
}

// 0 = unset, 1 = off, 2 = on.
const UNSET: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(UNSET);

/// Sets the process-wide switch, overriding the environment. Call before streams start (they read it once).
pub fn set_spec_depth_control(enabled: bool) {
    STATE.store(
        if enabled {
            ON
        } else {
            OFF
        },
        Ordering::SeqCst,
    );
}

/// Effective switch. Until [`set_spec_depth_control`] is called it is read once from `UZU_SPEC_DEPTH_CONTROL`.
pub fn spec_depth_control_enabled() -> bool {
    match STATE.load(Ordering::SeqCst) {
        ON => return true,
        OFF => return false,
        _ => {},
    }
    let (enabled, warnings) = parse_spec_depth_control(std::env::var(SPEC_DEPTH_CONTROL_ENV).ok().as_deref());
    let wanted = if enabled {
        ON
    } else {
        OFF
    };
    // Only the first initialiser prints the warnings; an explicit setter always wins.
    match STATE.compare_exchange(UNSET, wanted, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => {
            for warning in warnings {
                eprintln!("{warning}");
            }
            enabled
        },
        Err(current) => current == ON,
    }
}

/// One-line description for startup logs.
pub fn describe_spec_depth_control() -> String {
    format!(
        "speculative depth control: {} ({SPEC_DEPTH_CONTROL_ENV})",
        if spec_depth_control_enabled() {
            "on"
        } else {
            "off"
        }
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/engine/spec_depth_config_test.rs"]
mod tests;
