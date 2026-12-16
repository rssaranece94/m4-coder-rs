use uzu_engine_macros::uzu_test;

use super::{
    PROMPT_RESTORE_MARGIN, describe_prompt_restore_point, parse_prompt_restore_point, prompt_restore_boundary,
    prompt_restore_point_enabled, set_prompt_restore_point,
};

#[uzu_test]
fn parser_defaults_off_and_silent() {
    for raw in [None, Some(""), Some("  ")] {
        let (enabled, warnings) = parse_prompt_restore_point(raw);
        assert!(!enabled && warnings.is_empty(), "{raw:?}");
    }
}

#[uzu_test]
fn parser_accepts_flags_case_insensitively() {
    for on in ["1", "true", "TRUE", " True "] {
        assert!(parse_prompt_restore_point(Some(on)).0, "{on}");
    }
    for off in ["0", "false", "False", " 0 "] {
        let (enabled, warnings) = parse_prompt_restore_point(Some(off));
        assert!(!enabled && warnings.is_empty(), "{off}");
    }
}

#[uzu_test]
fn parser_warns_on_invalid_and_stays_off() {
    for bad in ["yes", "2", "on"] {
        let (enabled, warnings) = parse_prompt_restore_point(Some(bad));
        assert!(!enabled, "{bad}");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("UZU_PROMPT_RESTORE_POINT"));
    }
}

#[uzu_test]
fn setter_wins_and_describe_follows() {
    let previous = prompt_restore_point_enabled();
    set_prompt_restore_point(true);
    assert!(prompt_restore_point_enabled());
    assert!(describe_prompt_restore_point().contains("on"));
    set_prompt_restore_point(false);
    assert!(!prompt_restore_point_enabled());
    assert!(describe_prompt_restore_point().contains("off"));
    set_prompt_restore_point(previous);
}

#[uzu_test]
fn margin_is_four_tokens() {
    assert_eq!(PROMPT_RESTORE_MARGIN, 4);
}

#[uzu_test]
fn boundary_is_prompt_end_minus_margin() {
    assert_eq!(prompt_restore_boundary(0, 10_000, 2_000, &[]), Some(9_996));
    // Mid-conversation prefill that starts at a restored checkpoint.
    assert_eq!(prompt_restore_boundary(9_000, 10_000, 2_000, &[2_000]), Some(9_996));
}

#[uzu_test]
fn short_prompts_are_skipped() {
    assert_eq!(prompt_restore_boundary(0, 1_999, 2_000, &[]), None);
    assert_eq!(prompt_restore_boundary(0, 2_000, 2_000, &[]), Some(1_996));
}

#[uzu_test]
fn boundary_must_be_strictly_inside_the_prefill() {
    // Boundary 9_996 == prefill_start: nothing to compute before it.
    assert_eq!(prompt_restore_boundary(9_996, 10_000, 2_000, &[]), None);
    // Prefill shorter than the margin.
    assert_eq!(prompt_restore_boundary(9_998, 10_000, 2_000, &[]), None);
    assert_eq!(prompt_restore_boundary(9_995, 10_000, 2_000, &[]), Some(9_996));
    // Prompt end below margin never underflows.
    assert_eq!(prompt_restore_boundary(0, 3, 0, &[]), None);
}

#[uzu_test]
fn existing_checkpoint_near_the_boundary_suppresses_it() {
    // Within MARGIN on either side of the boundary (inclusive).
    for existing in [9_992, 9_994, 9_996, 9_998, 10_000] {
        assert_eq!(prompt_restore_boundary(0, 10_000, 2_000, &[existing]), None, "{existing}");
    }
    // Just outside the window.
    for existing in [9_991, 10_001] {
        assert_eq!(prompt_restore_boundary(0, 10_000, 2_000, &[existing]), Some(9_996), "{existing}");
    }
}

#[uzu_test]
fn any_nearby_checkpoint_in_the_list_suppresses_it() {
    assert_eq!(prompt_restore_boundary(0, 10_000, 2_000, &[2_000, 9_997, 20_000]), None);
    assert_eq!(prompt_restore_boundary(0, 10_000, 2_000, &[2_000, 8_000, 20_000]), Some(9_996));
}
