//! Process-wide switch for the fast exact screened LM head (`encodable_block::screened_head`).
//!
//! Read when a model loads (the NVFP4 screen is only built if on) and again at encode time (the screened readout is only
//! used while on). OFF by default. Pattern follows
//! [`super::spec_depth_config`]: a pure parser, a process-wide atomic seeded lazily from the environment, and an
//! explicit setter that wins over the environment.

use std::sync::atomic::{AtomicU8, Ordering};

/// `1`/`true`/`on`/`yes` (case-insensitive) enables, `0`/`false`/`off`/`no`/unset disables.
pub const SCREENED_HEAD_ENV: &str = "UZU_SCREENED_HEAD";

/// Pure parser over the raw environment value (`None` = unset). Unset/blank is off silently; an invalid value is
/// off with one warning.
pub fn parse_screened_head(raw: Option<&str>) -> (bool, Vec<String>) {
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
                "[screened-head] ignoring invalid {SCREENED_HEAD_ENV}={raw:?} (expected 1|true|on|yes|0|false|off|no); disabled"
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
pub fn set_screened_head(enabled: bool) {
    STATE.store(
        if enabled {
            ON
        } else {
            OFF
        },
        Ordering::SeqCst,
    );
}

/// Effective switch. Until [`set_screened_head`] is called it is read once from `UZU_SCREENED_HEAD`.
pub fn screened_head_enabled() -> bool {
    match STATE.load(Ordering::SeqCst) {
        ON => return true,
        OFF => return false,
        _ => {},
    }
    let (enabled, warnings) = parse_screened_head(std::env::var(SCREENED_HEAD_ENV).ok().as_deref());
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
#[path = "../../unit/engine/screened_head_config_test.rs"]
mod tests;
