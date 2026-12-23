//! Process-wide switch for the fast sharded-PLE n-gram row lookup (`safetensors_ollama`).
//!
//! When on, sharded-PLE rows are served from a decoded-BF16 LRU and the remaining misses are fetched and
//! dequantized in parallel. OFF by default: with it off the lookup is the original sequential path. Pattern follows
//! [`super::spec_depth_config`]: a pure parser, a process-wide atomic seeded lazily from the environment, and an
//! explicit setter that wins over the environment.

use std::sync::atomic::{AtomicU8, Ordering};

/// `1`/`true`/`on`/`yes` (case-insensitive) enables, `0`/`false`/`off`/`no`/unset disables.
pub const PLE_FAST_LOOKUP_ENV: &str = "UZU_PLE_FAST_LOOKUP";

/// Pure parser over the raw environment value (`None` = unset). Unset/blank is off silently; an invalid value is
/// off with one warning.
pub fn parse_ple_fast_lookup(raw: Option<&str>) -> (bool, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (false, warnings);
    };
    let is = |names: &[&str]| names.iter().any(|n| raw.eq_ignore_ascii_case(n));
    let enabled = if is(&["1", "true", "on", "yes"]) {
        true
    } else {
        if !is(&["0", "false", "off", "no"]) {
            warnings.push(format!(
                "[ple-lookup] ignoring invalid {PLE_FAST_LOOKUP_ENV}={raw:?} (expected 1|true|on|yes|0|false|off|no); disabled"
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

/// Sets the process-wide switch, overriding the environment.
pub fn set_ple_fast_lookup(enabled: bool) {
    STATE.store(
        if enabled {
            ON
        } else {
            OFF
        },
        Ordering::SeqCst,
    );
}

/// Effective switch. Until [`set_ple_fast_lookup`] is called it is read once from `UZU_PLE_FAST_LOOKUP`.
pub fn ple_fast_lookup_enabled() -> bool {
    match STATE.load(Ordering::SeqCst) {
        ON => return true,
        OFF => return false,
        _ => {},
    }
    let (enabled, warnings) = parse_ple_fast_lookup(std::env::var(PLE_FAST_LOOKUP_ENV).ok().as_deref());
    let wanted = if enabled {
        ON
    } else {
        OFF
    };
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

#[cfg(test)]
#[path = "../../unit/engine/ple_lookup_config_test.rs"]
mod tests;
