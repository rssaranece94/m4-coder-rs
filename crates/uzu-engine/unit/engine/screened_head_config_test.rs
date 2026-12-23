use uzu_engine_macros::uzu_test;

use super::{
    DEFAULT_SCREENED_HEAD_MAX_ROWS, SCREENED_HEAD_MAX_ROWS_CAP, parse_screened_head, parse_screened_head_max_rows,
    screened_head_enabled, screened_head_max_rows, screened_rows_allowed, set_screened_head, set_screened_head_max_rows,
};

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

#[uzu_test]
fn max_rows_parser_defaults_to_one_and_silent() {
    assert_eq!(DEFAULT_SCREENED_HEAD_MAX_ROWS, 1);
    for raw in [None, Some(""), Some("  ")] {
        let (rows, warnings) = parse_screened_head_max_rows(raw);
        assert_eq!(rows, 1, "{raw:?}");
        assert!(warnings.is_empty(), "{raw:?}");
    }
}

#[uzu_test]
fn max_rows_parser_accepts_one_to_eight() {
    for rows in 1..=SCREENED_HEAD_MAX_ROWS_CAP {
        let (parsed, warnings) = parse_screened_head_max_rows(Some(&format!(" {rows} ")));
        assert_eq!(parsed, rows);
        assert!(warnings.is_empty(), "{rows}");
    }
}

#[uzu_test]
fn max_rows_parser_clamps_above_cap_and_rejects_invalid() {
    for big in ["16", "99999999999"] {
        let (rows, warnings) = parse_screened_head_max_rows(Some(big));
        assert_eq!(rows, SCREENED_HEAD_MAX_ROWS_CAP, "{big}");
        assert_eq!(warnings.len(), 1, "{big}");
        assert!(warnings[0].contains("UZU_SCREENED_HEAD_MAX_ROWS"), "{big}");
    }
    for bad in ["0", "-1", "two", "1.5"] {
        let (rows, warnings) = parse_screened_head_max_rows(Some(bad));
        assert_eq!(rows, DEFAULT_SCREENED_HEAD_MAX_ROWS, "{bad}");
        assert_eq!(warnings.len(), 1, "{bad}");
    }
}

#[uzu_test]
fn rows_allowed_respects_the_limit() {
    assert!(screened_rows_allowed(1, 1));
    assert!(!screened_rows_allowed(2, 1));
    assert!(!screened_rows_allowed(8, 1));
    assert!(screened_rows_allowed(8, 8));
    assert!(screened_rows_allowed(3, 4));
    assert!(!screened_rows_allowed(9, 8));
    assert!(!screened_rows_allowed(0, 8));
}

#[uzu_test]
fn max_rows_setter_wins_and_clamps() {
    let previous = screened_head_max_rows();
    set_screened_head_max_rows(8);
    assert_eq!(screened_head_max_rows(), 8);
    set_screened_head_max_rows(0);
    assert_eq!(screened_head_max_rows(), 1);
    set_screened_head_max_rows(100);
    assert_eq!(screened_head_max_rows(), SCREENED_HEAD_MAX_ROWS_CAP);
    set_screened_head_max_rows(previous);
}
