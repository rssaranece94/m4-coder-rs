//! Process-wide switch for adaptive speculative draft depth (`speculators::depth_controller`).
//!
//! When on and a DFlash speculator is loaded, each decode pass picks between plain decode and the configured
//! DFlash tree at reduced or full budget, by expected tokens per second.
//!
//! On non-MXU GPUs (`!supports_mxu`, Apple M1-M4 ~25 FLOPs/byte ridge), depth control defaults ON only
//! when the speculator's native `tree_budget` exceeds `UZU_M4_SPEC_MAX_TOKENS` (default `8`; `0` = uncapped).
//! Checkpoints already at or below that cap (e.g. Qwen4's `tree_budget = 4`) default OFF to avoid EWMA
//! switching thrash while still honoring explicit `UZU_SPEC_DEPTH_CONTROL=1|0`. On MXU GPUs (`supports_mxu == true`),
//! it stays OFF by default.

use std::sync::atomic::{AtomicU8, Ordering};

/// `1`/`true` (case-insensitive) enables, `0`/`false` disables. Default: ON on `!supports_mxu`, OFF on MXU.
pub const SPEC_DEPTH_CONTROL_ENV: &str = "UZU_SPEC_DEPTH_CONTROL";

/// Maximum verification token budget for the top speculative arm on `!supports_mxu` GPUs.
/// `0` disables the cap (uses the speculator's configured full `tree_budget`). Default: `8`.
pub const M4_SPEC_MAX_TOKENS_ENV: &str = "UZU_M4_SPEC_MAX_TOKENS";
pub const DEFAULT_M4_SPEC_MAX_TOKENS: u32 = 8;

/// Pure parser over raw `UZU_SPEC_DEPTH_CONTROL` with explicit MXU capability and native speculator budget.
/// When unset/blank: OFF on MXU; on `!supports_mxu`, ON only when `m4_max_tokens` is `Some(cap)` and
/// `native_tree_budget > cap`.
pub fn parse_spec_depth_control_for_budget(
    raw: Option<&str>,
    supports_mxu: bool,
    native_tree_budget: u32,
    m4_max_tokens: Option<u32>,
) -> (bool, Vec<String>) {
    let default = !supports_mxu && m4_max_tokens.is_some_and(|cap| native_tree_budget > cap);
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (default, warnings);
    };
    let enabled = if raw == "1" || raw.eq_ignore_ascii_case("true") {
        true
    } else if raw == "0" || raw.eq_ignore_ascii_case("false") {
        false
    } else {
        warnings.push(format!(
            "[spec-depth] ignoring invalid {SPEC_DEPTH_CONTROL_ENV}={raw:?} (expected 1|true|0|false); using {default}"
        ));
        default
    };
    (enabled, warnings)
}

/// Pure parser over the raw `UZU_SPEC_DEPTH_CONTROL` value with explicit MXU capability (without a known budget,
/// assumes default OFF unless explicitly enabled).
pub fn parse_spec_depth_control_for(
    raw: Option<&str>,
    supports_mxu: bool,
) -> (bool, Vec<String>) {
    parse_spec_depth_control_for_budget(raw, supports_mxu, 0, (!supports_mxu).then_some(DEFAULT_M4_SPEC_MAX_TOKENS))
}

/// Pure parser preserving the historical MXU (`supports_mxu = true`, default OFF) contract.
pub fn parse_spec_depth_control(raw: Option<&str>) -> (bool, Vec<String>) {
    parse_spec_depth_control_for(raw, true)
}

/// Pure parser for `UZU_M4_SPEC_MAX_TOKENS`.
/// Returns `Some(cap)` to bound the top speculative arm, or `None` when uncapped (`0` or MXU default).
pub fn parse_m4_spec_max_tokens(
    raw: Option<&str>,
    supports_mxu: bool,
) -> (Option<u32>, Vec<String>) {
    let default = (!supports_mxu).then_some(DEFAULT_M4_SPEC_MAX_TOKENS);
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (default, warnings);
    };
    match raw.parse::<u32>() {
        Ok(0) => (None, warnings),
        Ok(v) => (Some(v), warnings),
        Err(_) => {
            warnings.push(format!(
                "[spec-depth] ignoring invalid {M4_SPEC_MAX_TOKENS_ENV}={raw:?} (expected non-negative u32; 0=uncapped); using {default:?}"
            ));
            (default, warnings)
        },
    }
}

/// Effective verification token cap for `!supports_mxu` GPUs (read from `UZU_M4_SPEC_MAX_TOKENS`).
pub fn m4_spec_max_tokens_for(supports_mxu: bool) -> Option<u32> {
    let raw = std::env::var(M4_SPEC_MAX_TOKENS_ENV).ok();
    let (cap, warnings) = parse_m4_spec_max_tokens(raw.as_deref(), supports_mxu);
    static WARNED: std::sync::Once = std::sync::Once::new();
    if !warnings.is_empty() {
        WARNED.call_once(|| {
            for warning in warnings {
                eprintln!("{warning}");
            }
        });
    }
    cap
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

/// Effective switch for a backend with the given `supports_mxu` capability and speculator `native_tree_budget`.
/// Explicit `set_spec_depth_control` or `UZU_SPEC_DEPTH_CONTROL` always wins; unset defaults ON on `!supports_mxu`
/// only when `native_tree_budget` exceeds the effective `UZU_M4_SPEC_MAX_TOKENS` cap.
pub fn spec_depth_control_enabled_for_budget(
    supports_mxu: bool,
    native_tree_budget: u32,
) -> bool {
    match STATE.load(Ordering::SeqCst) {
        ON => return true,
        OFF => return false,
        _ => {},
    }
    let m4_cap = m4_spec_max_tokens_for(supports_mxu);
    let raw = std::env::var(SPEC_DEPTH_CONTROL_ENV).ok();
    let trimmed = raw.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let (enabled, warnings) = parse_spec_depth_control_for_budget(trimmed, supports_mxu, native_tree_budget, m4_cap);
    if trimmed.is_none() {
        return enabled;
    }
    let wanted = if enabled {
        ON
    } else {
        OFF
    };
    // Only the first explicit initialiser prints warnings; an explicit setter always wins.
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

/// Effective switch for a backend with the given `supports_mxu` capability (no tree budget known).
pub fn spec_depth_control_enabled_for(supports_mxu: bool) -> bool {
    spec_depth_control_enabled_for_budget(supports_mxu, 0)
}

/// Effective switch using the historical MXU default (OFF when unset).
pub fn spec_depth_control_enabled() -> bool {
    spec_depth_control_enabled_for_budget(true, 0)
}

/// One-line description for startup logs.
pub fn describe_spec_depth_control() -> String {
    format!(
        "speculative depth control: {} ({SPEC_DEPTH_CONTROL_ENV}; non-MXU default=auto when tree_budget>{DEFAULT_M4_SPEC_MAX_TOKENS}, {M4_SPEC_MAX_TOKENS_ENV}={DEFAULT_M4_SPEC_MAX_TOKENS})",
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
