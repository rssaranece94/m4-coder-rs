use uzu_engine_macros::uzu_test;

use super::{parse_ple_prewarm, ple_prewarm_enabled, set_ple_prewarm};

#[uzu_test]
fn parser_defaults_off_and_silent() {
    for raw in [None, Some(""), Some("  ")] {
        let (enabled, warnings) = parse_ple_prewarm(raw);
        assert!(!enabled && warnings.is_empty(), "{raw:?}");
    }
}

#[uzu_test]
fn parser_accepts_truthy_and_falsy_case_insensitively() {
    for on in ["1", "true", "TRUE", " On ", "yes", "YES"] {
        assert!(parse_ple_prewarm(Some(on)).0, "{on}");
    }
    for off in ["0", "false", "False", " off ", "no", "NO"] {
        let (enabled, warnings) = parse_ple_prewarm(Some(off));
        assert!(!enabled && warnings.is_empty(), "{off}");
    }
}

#[uzu_test]
fn parser_warns_on_invalid_and_stays_off() {
    for bad in ["2", "enable", "y"] {
        let (enabled, warnings) = parse_ple_prewarm(Some(bad));
        assert!(!enabled, "{bad}");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("UZU_PLE_PREWARM"));
    }
}

#[uzu_test]
fn setter_wins_over_environment() {
    let previous = ple_prewarm_enabled();
    set_ple_prewarm(true);
    assert!(ple_prewarm_enabled());
    set_ple_prewarm(false);
    assert!(!ple_prewarm_enabled());
    set_ple_prewarm(previous);
}
