//! Process-wide switch for the prompt restore point, plus the pure boundary planner.
//!
//! When on and a prefix coordinator exists, prefill also captures a hybrid-cache checkpoint
//! [`PROMPT_RESTORE_MARGIN`] tokens before the end of the prompt, so a later request that matches this prompt up
//! to (about) its end but differs afterwards (retry/regenerate, an edited last assistant reply, a template that
//! strips reasoning from earlier turns) restores there instead of at the pinned C0 or a periodic checkpoint. The
//! margin covers small differences in how the assistant header renders. OFF by default: with it off prefill is
//! exactly as before. Pattern follows [`super::spec_depth_config`].

use std::sync::atomic::{AtomicU8, Ordering};

/// `1`/`true` (case-insensitive) enables, `0`/`false`/unset disables.
pub const PROMPT_RESTORE_POINT_ENV: &str = "UZU_PROMPT_RESTORE_POINT";

/// Tokens before the prompt end at which the restore point is captured.
pub const PROMPT_RESTORE_MARGIN: usize = 4;

/// Pure parser over the raw environment value (`None` = unset). Unset/blank is off silently; an invalid value is
/// off with one warning.
pub fn parse_prompt_restore_point(raw: Option<&str>) -> (bool, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (false, warnings);
    };
    let enabled = if raw == "1" || raw.eq_ignore_ascii_case("true") {
        true
    } else {
        if !(raw == "0" || raw.eq_ignore_ascii_case("false")) {
            warnings.push(format!(
                "[restore-point] ignoring invalid {PROMPT_RESTORE_POINT_ENV}={raw:?} (expected 1|true|0|false); disabled"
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

/// Sets the process-wide switch, overriding the environment. Call before streams start (they read it per prefill).
pub fn set_prompt_restore_point(enabled: bool) {
    STATE.store(
        if enabled {
            ON
        } else {
            OFF
        },
        Ordering::SeqCst,
    );
}

/// Effective switch. Until [`set_prompt_restore_point`] is called it is read once from `UZU_PROMPT_RESTORE_POINT`.
pub fn prompt_restore_point_enabled() -> bool {
    match STATE.load(Ordering::SeqCst) {
        ON => return true,
        OFF => return false,
        _ => {},
    }
    let (enabled, warnings) = parse_prompt_restore_point(std::env::var(PROMPT_RESTORE_POINT_ENV).ok().as_deref());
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
pub fn describe_prompt_restore_point() -> String {
    format!(
        "prompt restore point: {} ({PROMPT_RESTORE_POINT_ENV})",
        if prompt_restore_point_enabled() {
            "on"
        } else {
            "off"
        }
    )
}

/// Token boundary at which a prefill covering `prefill_start..prompt_end` should capture its restore point, or
/// `None`. The caller checks [`prompt_restore_point_enabled`] and the coordinator.
///
/// The boundary is `prompt_end - PROMPT_RESTORE_MARGIN` and is planned only when
/// - `prompt_end >= anchor_c0_tokens` (short prompts are not worth a checkpoint),
/// - it lies strictly after `prefill_start` (there are tokens to compute before it in this prefill), and
/// - no `existing_checkpoint_lens` entry is within `PROMPT_RESTORE_MARGIN` tokens of it on either side
///   (inclusive): a checkpoint that close already serves the same restore, and one just past it would make this one
///   redundant.
pub fn prompt_restore_boundary(
    prefill_start: usize,
    prompt_end: usize,
    anchor_c0_tokens: usize,
    existing_checkpoint_lens: &[usize],
) -> Option<usize> {
    if prompt_end < anchor_c0_tokens {
        return None;
    }
    let boundary = prompt_end.checked_sub(PROMPT_RESTORE_MARGIN)?;
    if boundary <= prefill_start {
        return None;
    }
    if existing_checkpoint_lens.iter().any(|&len| len.abs_diff(boundary) <= PROMPT_RESTORE_MARGIN) {
        return None;
    }
    Some(boundary)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/engine/restore_point_config_test.rs"]
mod tests;
