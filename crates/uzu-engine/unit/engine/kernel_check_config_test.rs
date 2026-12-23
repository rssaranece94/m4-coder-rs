use uzu_engine_macros::uzu_test;

use super::{
    DEFAULT_KERNEL_CHOICE_TRIALS, KernelCheckMode, MAX_KERNEL_CHOICE_TRIALS, MIN_KERNEL_CHOICE_TRIALS, forced_choice_in,
    kernel_check_mode, parse_kernel_check_mode, parse_kernel_choice_force, parse_kernel_choice_trials,
    set_kernel_check_mode,
};

#[uzu_test]
fn mode_parser_defaults_off_and_silent() {
    for raw in [None, Some(""), Some("  ")] {
        let (mode, warnings) = parse_kernel_check_mode(raw);
        assert_eq!(mode, KernelCheckMode::Off, "{raw:?}");
        assert!(warnings.is_empty(), "{raw:?}");
    }
}

#[uzu_test]
fn mode_parser_accepts_check_and_race_case_insensitively() {
    for raw in ["1", "true", "On", "YES", " check "] {
        let (mode, warnings) = parse_kernel_check_mode(Some(raw));
        assert_eq!(mode, KernelCheckMode::Check, "{raw}");
        assert!(warnings.is_empty());
    }
    for raw in ["race", "RACE", " Race "] {
        assert_eq!(parse_kernel_check_mode(Some(raw)).0, KernelCheckMode::Race, "{raw}");
    }
    for raw in ["0", "false", "OFF", "no"] {
        let (mode, warnings) = parse_kernel_check_mode(Some(raw));
        assert_eq!(mode, KernelCheckMode::Off, "{raw}");
        assert!(warnings.is_empty());
    }
}

#[uzu_test]
fn mode_parser_warns_on_invalid_and_stays_off() {
    for raw in ["2", "strict", "races"] {
        let (mode, warnings) = parse_kernel_check_mode(Some(raw));
        assert_eq!(mode, KernelCheckMode::Off, "{raw}");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("UZU_KERNEL_CHECK"));
    }
}

#[uzu_test]
fn mode_helpers() {
    assert!(!KernelCheckMode::Off.checks() && !KernelCheckMode::Off.races());
    assert!(KernelCheckMode::Check.checks() && !KernelCheckMode::Check.races());
    assert!(KernelCheckMode::Race.checks() && KernelCheckMode::Race.races());
}

#[uzu_test]
fn setter_wins_over_environment() {
    // Only `Check` is set here: other tests build screens concurrently, and the bit check never narrows an exact
    // screen, whereas a race could drop row counts those tests expect.
    let before = kernel_check_mode();
    set_kernel_check_mode(KernelCheckMode::Check);
    assert_eq!(kernel_check_mode(), KernelCheckMode::Check);
    set_kernel_check_mode(before);
    assert_eq!(kernel_check_mode(), before);
}

#[uzu_test]
fn force_parser_reads_labels_and_last_entry_wins() {
    let (forced, warnings) = parse_kernel_choice_force(Some("screened-head/1=1; screened-head/2=off;screened-head/1=0"));
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(forced_choice_in(&forced, "screened-head/1"), Some(false));
    assert_eq!(forced_choice_in(&forced, "screened-head/2"), Some(false));
    assert_eq!(forced_choice_in(&forced, "screened-head/3"), None);
    assert_eq!(forced.len(), 2);
}

#[uzu_test]
fn force_parser_skips_invalid_entries_with_warnings() {
    let (forced, warnings) = parse_kernel_choice_force(Some("a=1;b;=1;c=maybe;;d=TRUE"));
    assert_eq!(forced, vec![("a".to_string(), true), ("d".to_string(), true)]);
    assert_eq!(warnings.len(), 3, "{warnings:?}");
    assert!(warnings.iter().all(|w| w.contains("UZU_KERNEL_CHOICE_FORCE")));
    assert!(parse_kernel_choice_force(None).0.is_empty());
}

#[uzu_test]
fn trials_parser_defaults_clamps_and_warns() {
    assert_eq!(parse_kernel_choice_trials(None), (DEFAULT_KERNEL_CHOICE_TRIALS, vec![]));
    assert_eq!(parse_kernel_choice_trials(Some(" 48 ")).0, 48);
    let (low, warnings) = parse_kernel_choice_trials(Some("1"));
    assert_eq!(low, MIN_KERNEL_CHOICE_TRIALS);
    assert_eq!(warnings.len(), 1);
    let (high, warnings) = parse_kernel_choice_trials(Some("99999999999999999999"));
    assert_eq!(high, MAX_KERNEL_CHOICE_TRIALS);
    assert_eq!(warnings.len(), 1);
    let (bad, warnings) = parse_kernel_choice_trials(Some("six"));
    assert_eq!(bad, DEFAULT_KERNEL_CHOICE_TRIALS);
    assert_eq!(warnings.len(), 1);
}
