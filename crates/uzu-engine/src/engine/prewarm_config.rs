//! Process-wide switch for load-time Metal compute pipeline pre-warming (`UZU_PREWARM_PIPELINES`).
//!
//! Default ON (`1`): compiles lazy GEMV/GEMM/microfloat/MoE/attention/sampling pipelines once
//! at model load using a throwaway state so the first inference request avoids shader compilation
//! stalls. Set `UZU_PREWARM_PIPELINES=0` to restore lazy first-request compilation.

use std::sync::atomic::{AtomicU8, Ordering};

/// `1`/`true` (case-insensitive) enables, `0`/`false` disables. Default: enabled.
pub const PREWARM_PIPELINES_ENV: &str = "UZU_PREWARM_PIPELINES";

/// Pure parser over the raw environment value (`None` = unset -> enabled).
pub fn parse_prewarm_pipelines(raw: Option<&str>) -> (bool, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (true, warnings);
    };
    let enabled = if raw == "1" || raw.eq_ignore_ascii_case("true") {
        true
    } else if raw == "0" || raw.eq_ignore_ascii_case("false") {
        false
    } else {
        warnings.push(format!(
            "[pipeline-prewarm] ignoring invalid {PREWARM_PIPELINES_ENV}={raw:?} (expected 1|true|0|false); enabled"
        ));
        true
    };
    (enabled, warnings)
}

const UNSET: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(UNSET);

/// Sets the process-wide switch, overriding the environment.
pub fn set_prewarm_pipelines(enabled: bool) {
    STATE.store(
        if enabled {
            ON
        } else {
            OFF
        },
        Ordering::SeqCst,
    );
}

/// Effective switch (default ON). Read lazily once from `UZU_PREWARM_PIPELINES`.
pub fn prewarm_pipelines_enabled() -> bool {
    match STATE.load(Ordering::SeqCst) {
        ON => return true,
        OFF => return false,
        _ => {},
    }
    let (enabled, warnings) = parse_prewarm_pipelines(std::env::var(PREWARM_PIPELINES_ENV).ok().as_deref());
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

/// One-line description for startup logs.
pub fn describe_prewarm_pipelines() -> String {
    format!(
        "pipeline pre-warm: {} ({PREWARM_PIPELINES_ENV})",
        if prewarm_pipelines_enabled() {
            "on"
        } else {
            "off"
        }
    )
}

#[cfg(test)]
mod tests {
    use uzu_engine_macros::uzu_test;

    use super::{parse_prewarm_pipelines, prewarm_pipelines_enabled, set_prewarm_pipelines};

    #[uzu_test]
    fn parser_defaults_on_and_handles_overrides() {
        for raw in [None, Some(""), Some("  ")] {
            let (enabled, warnings) = parse_prewarm_pipelines(raw);
            assert!(enabled && warnings.is_empty(), "{raw:?}");
        }
        for on in ["1", "true", "TRUE", " True "] {
            let (enabled, warnings) = parse_prewarm_pipelines(Some(on));
            assert!(enabled && warnings.is_empty(), "{on:?}");
        }
        for off in ["0", "false", "FALSE", " false "] {
            let (enabled, warnings) = parse_prewarm_pipelines(Some(off));
            assert!(!enabled && warnings.is_empty(), "{off:?}");
        }
        let (enabled, warnings) = parse_prewarm_pipelines(Some("bogus"));
        assert!(enabled && warnings.len() == 1);
    }

    #[uzu_test]
    fn setter_overrides_state() {
        let previous = prewarm_pipelines_enabled();
        set_prewarm_pipelines(false);
        assert!(!prewarm_pipelines_enabled());
        set_prewarm_pipelines(true);
        assert!(prewarm_pipelines_enabled());
        set_prewarm_pipelines(previous);
    }
}
