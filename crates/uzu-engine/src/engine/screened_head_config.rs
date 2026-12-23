//! Process-wide switch for the fast exact screened LM head (`encodable_block::screened_head`).
//!
//! Read when a model loads (the NVFP4 screen is only built if on) and again at encode time (the screened readout is only
//! used while on). OFF by default. Pattern follows
//! [`super::spec_depth_config`]: a pure parser, a process-wide atomic seeded lazily from the environment, and an
//! explicit setter that wins over the environment.
//!
//! `UZU_SCREENED_HEAD_MAX_ROWS` limits how many readout rows may use the screen (default 1). On the M4 Pro an 8-row
//! Qwen4 + DFlash2 verify readout cost 3.66 ms screened against 2.28 ms full: at 8 rows the head is limited by
//! arithmetic, not memory, and the NVFP4 screen alone took 2.58 ms (ADR-020). Single-row readouts still gain.

use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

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

/// Readout rows allowed to use the screen: `1..=8` (default 1). Above 1 the batched shared-list path is used, which
/// is exact but measured slower on 8-row verify passes (ADR-020).
pub const SCREENED_HEAD_MAX_ROWS_ENV: &str = "UZU_SCREENED_HEAD_MAX_ROWS";

/// Default row limit: single-row readouts only.
pub const DEFAULT_SCREENED_HEAD_MAX_ROWS: u32 = 1;

/// Upper bound of the row limit: the shared-list gathered readout is exact for at most 8 rows
/// (`ScreenedHead::MAX_SHARED_ROWS`); larger readouts use the full head whatever the limit.
pub const SCREENED_HEAD_MAX_ROWS_CAP: u32 = 8;

/// Pure parser over the raw environment value (`None` = unset). Unset/blank gives the default silently; a value above
/// the cap is clamped to it with one warning; zero, negative or non-numeric values give the default with one warning.
pub fn parse_screened_head_max_rows(raw: Option<&str>) -> (u32, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (DEFAULT_SCREENED_HEAD_MAX_ROWS, warnings);
    };
    // Parsed as u128 so very large values clamp instead of failing as an overflow.
    let rows = match raw.parse::<u128>() {
        Ok(rows) if (1..=u128::from(SCREENED_HEAD_MAX_ROWS_CAP)).contains(&rows) => rows as u32,
        Ok(rows) if rows > u128::from(SCREENED_HEAD_MAX_ROWS_CAP) => {
            warnings.push(format!(
                "[screened-head] {SCREENED_HEAD_MAX_ROWS_ENV}={raw:?} is above {SCREENED_HEAD_MAX_ROWS_CAP}; using {SCREENED_HEAD_MAX_ROWS_CAP}"
            ));
            SCREENED_HEAD_MAX_ROWS_CAP
        },
        _ => {
            warnings.push(format!(
                "[screened-head] ignoring invalid {SCREENED_HEAD_MAX_ROWS_ENV}={raw:?} (expected 1..={SCREENED_HEAD_MAX_ROWS_CAP}); using {DEFAULT_SCREENED_HEAD_MAX_ROWS}"
            ));
            DEFAULT_SCREENED_HEAD_MAX_ROWS
        },
    };
    (rows, warnings)
}

// 0 = unset, otherwise the limit.
static MAX_ROWS: AtomicU32 = AtomicU32::new(0);

/// Sets the process-wide row limit, overriding the environment. Clamped to `1..=8`.
pub fn set_screened_head_max_rows(rows: u32) {
    MAX_ROWS.store(rows.clamp(1, SCREENED_HEAD_MAX_ROWS_CAP), Ordering::SeqCst);
}

/// Effective row limit. Until [`set_screened_head_max_rows`] is called it is read once from
/// `UZU_SCREENED_HEAD_MAX_ROWS`. Read at encode time, so changing it does not need a reload.
pub fn screened_head_max_rows() -> u32 {
    let current = MAX_ROWS.load(Ordering::SeqCst);
    if current != 0 {
        return current;
    }
    let (rows, warnings) = parse_screened_head_max_rows(std::env::var(SCREENED_HEAD_MAX_ROWS_ENV).ok().as_deref());
    match MAX_ROWS.compare_exchange(0, rows, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => {
            for warning in warnings {
                eprintln!("{warning}");
            }
            rows
        },
        Err(current) => current,
    }
}

/// Whether a readout of `rows` rows is within the row limit `max_rows`. Pure, so the policy is testable without the
/// process-wide state.
pub fn screened_rows_allowed(
    rows: u32,
    max_rows: u32,
) -> bool {
    rows >= 1 && rows <= max_rows
}

#[cfg(test)]
#[path = "../../unit/engine/screened_head_config_test.rs"]
mod tests;
