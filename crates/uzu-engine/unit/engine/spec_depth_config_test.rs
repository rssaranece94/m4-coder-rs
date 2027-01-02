use uzu_engine_macros::uzu_test;

use super::{
    DEFAULT_M4_SPEC_MAX_TOKENS, describe_spec_depth_control, parse_m4_spec_max_tokens, parse_spec_depth_control,
    parse_spec_depth_control_for_budget, set_spec_depth_control, spec_depth_control_enabled,
};

#[uzu_test]
fn parser_defaults_off_and_silent() {
    for raw in [None, Some(""), Some("  ")] {
        let (enabled, warnings) = parse_spec_depth_control(raw);
        assert!(!enabled && warnings.is_empty(), "{raw:?}");
    }
}

#[uzu_test]
fn non_mxu_auto_gates_on_tree_budget_vs_cap() {
    let cap = Some(DEFAULT_M4_SPEC_MAX_TOKENS);
    // Qwen4 bundled DFlash2 (tree_budget = 4 <= 8) defaults OFF to avoid EWMA thrashing.
    assert_eq!(parse_spec_depth_control_for_budget(None, false, 4, cap), (false, vec![]));
    assert_eq!(parse_spec_depth_control_for_budget(None, false, 8, cap), (false, vec![]));
    // Oversized trees (tree_budget = 16 > 8) default ON on !supports_mxu.
    assert_eq!(parse_spec_depth_control_for_budget(None, false, 16, cap), (true, vec![]));
    // Uncapped M4 (cap = None) stays OFF by default even for large trees.
    assert_eq!(parse_spec_depth_control_for_budget(None, false, 16, None), (false, vec![]));
    // MXU stays OFF by default even for large trees.
    assert_eq!(parse_spec_depth_control_for_budget(None, true, 16, None), (false, vec![]));
    // Explicit env overrides win in both directions.
    assert_eq!(parse_spec_depth_control_for_budget(Some("1"), false, 4, cap), (true, vec![]));
    assert_eq!(parse_spec_depth_control_for_budget(Some("0"), false, 16, cap), (false, vec![]));
    assert_eq!(parse_spec_depth_control_for_budget(Some("false"), false, 16, cap), (false, vec![]));
    assert_eq!(parse_spec_depth_control_for_budget(Some("1"), true, 4, None), (true, vec![]));
}

#[uzu_test]
fn m4_spec_max_tokens_defaults_and_overrides() {
    assert_eq!(parse_m4_spec_max_tokens(None, false), (Some(DEFAULT_M4_SPEC_MAX_TOKENS), vec![]));
    assert_eq!(parse_m4_spec_max_tokens(None, true), (None, vec![]));
    assert_eq!(parse_m4_spec_max_tokens(Some("0"), false), (None, vec![]));
    assert_eq!(parse_m4_spec_max_tokens(Some("12"), false), (Some(12), vec![]));
    assert_eq!(parse_m4_spec_max_tokens(Some("6"), true), (Some(6), vec![]));
    let (cap, warnings) = parse_m4_spec_max_tokens(Some("bad"), false);
    assert_eq!(cap, Some(DEFAULT_M4_SPEC_MAX_TOKENS));
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("UZU_M4_SPEC_MAX_TOKENS"));
}

#[uzu_test]
fn parser_accepts_flags_case_insensitively() {
    for on in ["1", "true", "TRUE", " True "] {
        assert!(parse_spec_depth_control(Some(on)).0, "{on}");
    }
    for off in ["0", "false", "False", " 0 "] {
        let (enabled, warnings) = parse_spec_depth_control(Some(off));
        assert!(!enabled && warnings.is_empty(), "{off}");
    }
}

#[uzu_test]
fn parser_warns_on_invalid_and_stays_off() {
    for bad in ["yes", "2", "on"] {
        let (enabled, warnings) = parse_spec_depth_control(Some(bad));
        assert!(!enabled, "{bad}");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("UZU_SPEC_DEPTH_CONTROL"));
    }
}

#[uzu_test]
fn setter_wins_and_describe_follows() {
    let previous = spec_depth_control_enabled();
    set_spec_depth_control(true);
    assert!(spec_depth_control_enabled());
    assert!(describe_spec_depth_control().contains("on"));
    set_spec_depth_control(false);
    assert!(!spec_depth_control_enabled());
    assert!(describe_spec_depth_control().contains("off"));
    set_spec_depth_control(previous);
    assert_eq!(spec_depth_control_enabled(), previous);
}
