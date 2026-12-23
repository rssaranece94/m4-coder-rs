use uzu_engine_macros::uzu_test;

use super::{parse_ple_fast_lookup, ple_fast_lookup_enabled, set_ple_fast_lookup};

#[uzu_test]
fn parser_defaults_off_and_silent() {
    for raw in [None, Some(""), Some("  ")] {
        let (enabled, warnings) = parse_ple_fast_lookup(raw);
        assert!(!enabled && warnings.is_empty(), "{raw:?}");
    }
}

#[uzu_test]
fn parser_accepts_truthy_and_falsy_case_insensitively() {
    for on in ["1", "true", "TRUE", " On ", "yes", "YES"] {
        assert!(parse_ple_fast_lookup(Some(on)).0, "{on}");
    }
    for off in ["0", "false", "False", " off ", "no", "NO"] {
        let (enabled, warnings) = parse_ple_fast_lookup(Some(off));
        assert!(!enabled && warnings.is_empty(), "{off}");
    }
}

#[uzu_test]
fn parser_warns_on_invalid_and_stays_off() {
    for bad in ["2", "enable", "y"] {
        let (enabled, warnings) = parse_ple_fast_lookup(Some(bad));
        assert!(!enabled, "{bad}");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("UZU_PLE_FAST_LOOKUP"));
    }
}

#[uzu_test]
fn setter_wins_over_environment() {
    let previous = ple_fast_lookup_enabled();
    set_ple_fast_lookup(true);
    assert!(ple_fast_lookup_enabled());
    set_ple_fast_lookup(false);
    assert!(!ple_fast_lookup_enabled());
    set_ple_fast_lookup(previous);
}
