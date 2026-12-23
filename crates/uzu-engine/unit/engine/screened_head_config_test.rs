use uzu_engine_macros::uzu_test;

use super::{parse_screened_head, screened_head_enabled, set_screened_head};

#[uzu_test]
fn parser_defaults_off_and_silent() {
    for raw in [None, Some(""), Some("  ")] {
        let (enabled, warnings) = parse_screened_head(raw);
        assert!(!enabled && warnings.is_empty(), "{raw:?}");
    }
}

#[uzu_test]
fn parser_accepts_truthy_and_falsy_case_insensitively() {
    for on in ["1", "true", "TRUE", " On ", "yes", "YES"] {
        assert!(parse_screened_head(Some(on)).0, "{on}");
    }
    for off in ["0", "false", "False", " off ", "no", "NO"] {
        let (enabled, warnings) = parse_screened_head(Some(off));
        assert!(!enabled && warnings.is_empty(), "{off}");
    }
}

#[uzu_test]
fn parser_warns_on_invalid_and_stays_off() {
    for bad in ["2", "enable", "y"] {
        let (enabled, warnings) = parse_screened_head(Some(bad));
        assert!(!enabled, "{bad}");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("UZU_SCREENED_HEAD"));
    }
}

#[uzu_test]
fn setter_wins_over_environment() {
    let previous = screened_head_enabled();
    set_screened_head(true);
    assert!(screened_head_enabled());
    set_screened_head(false);
    assert!(!screened_head_enabled());
    set_screened_head(previous);
}
