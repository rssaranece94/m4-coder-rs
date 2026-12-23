//! Process-wide switch for the background pre-warm of the sharded PLE table (`safetensors_ollama`).
//!
//! When on at load, a low-priority thread reads every page of the PLE shards (Qwen4: 10.73 GiB) into the OS page cache,
//! so the first request after a reboot or cache eviction does not pay first-touch file reads (measured once at about
//! 6.7 ms per speculative pass on the M4 Pro). OFF by default: it costs that much I/O and page cache. Checked when a
//! model loads. Pattern follows
//! [`super::spec_depth_config`]: a pure parser, a process-wide atomic seeded lazily from the environment, and an
//! explicit setter that wins over the environment.

use std::sync::atomic::{AtomicU8, Ordering};

/// `1`/`true`/`on`/`yes` (case-insensitive) enables, `0`/`false`/`off`/`no`/unset disables.
pub const PLE_PREWARM_ENV: &str = "UZU_PLE_PREWARM";

/// Pure parser over the raw environment value (`None` = unset). Unset/blank is off silently; an invalid value is
/// off with one warning.
pub fn parse_ple_prewarm(raw: Option<&str>) -> (bool, Vec<String>) {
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
                "[ple-prewarm] ignoring invalid {PLE_PREWARM_ENV}={raw:?} (expected 1|true|on|yes|0|false|off|no); disabled"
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
pub fn set_ple_prewarm(enabled: bool) {
    STATE.store(
        if enabled {
            ON
        } else {
            OFF
        },
        Ordering::SeqCst,
    );
}

/// Effective switch. Until [`set_ple_prewarm`] is called it is read once from `UZU_PLE_PREWARM`.
pub fn ple_prewarm_enabled() -> bool {
    match STATE.load(Ordering::SeqCst) {
        ON => return true,
        OFF => return false,
        _ => {},
    }
    let (enabled, warnings) = parse_ple_prewarm(std::env::var(PLE_PREWARM_ENV).ok().as_deref());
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
#[path = "../../unit/engine/ple_prewarm_config_test.rs"]
mod tests;
