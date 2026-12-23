use std::time::Duration;

use uzu_engine_macros::uzu_test;

use super::{CheckTally, RaceTally, alternative_first, first_mismatch, upper_median};

#[uzu_test]
fn first_mismatch_finds_first_difference_and_length_change() {
    assert_eq!(first_mismatch::<u16>(&[], &[]), None);
    assert_eq!(first_mismatch(&[1u16, 2, 3], &[1, 2, 3]), None);
    assert_eq!(first_mismatch(&[1u16, 2, 3], &[1, 9, 7]), Some(1));
    assert_eq!(first_mismatch(&[1u16, 2], &[1, 2, 3]), Some(2));
    // Bit patterns: -0.0 and 0.0 differ.
    assert_eq!(first_mismatch(&[0.0f32.to_bits()], &[(-0.0f32).to_bits()]), Some(0));
}

#[uzu_test]
fn check_tally_passes_only_with_probes_and_no_difference() {
    let mut tally = CheckTally::new("x");
    assert!(!tally.passed(), "no probe ran");
    assert!(tally.log_line().contains("no probe ran"));
    tally.record_equal();
    tally.record_equal();
    assert!(tally.passed());
    assert_eq!(tally.log_line(), "[kernel-check] x: 2 probes, all equal");
    tally.record_differ("first");
    tally.record_differ("second");
    assert!(!tally.passed());
    assert_eq!((tally.probes, tally.differ), (4, 2));
    assert_eq!(tally.first.as_deref(), Some("first"));
    assert!(tally.log_line().contains("2 of 4 probes differ (first: first) -> kept original"));
}

#[uzu_test]
fn alternative_first_alternates() {
    let order: Vec<bool> = (0..4).map(alternative_first).collect();
    assert_eq!(order, vec![false, true, false, true]);
}

#[uzu_test]
fn upper_median_picks_upper_middle() {
    assert_eq!(upper_median(&[]), None);
    assert_eq!(upper_median(&[3.0]), Some(3.0));
    assert_eq!(upper_median(&[0.9, 1.1]), Some(1.1));
    assert_eq!(upper_median(&[1.0, 0.5, 2.0]), Some(1.0));
    assert_eq!(upper_median(&[0.7, 0.8, 1.2, 0.9]), Some(0.9));
}

fn ms(value: u64) -> Duration {
    Duration::from_micros(value * 1000)
}

#[uzu_test]
fn race_selects_a_clear_win_only() {
    let mut race = RaceTally::new();
    for _ in 0..6 {
        race.push(ms(10), ms(8));
    }
    let outcome = race.decide("fast", 0.98, None);
    assert!(outcome.selected && !outcome.forced);
    assert_eq!(outcome.pairs, 6);
    assert!((outcome.ratio.unwrap() - 0.8).abs() < 1e-9);
    assert!(outcome.log_line().contains("0.800x over 6 pairs -> selected"));

    // Within the 2% margin: kept.
    let mut tie = RaceTally::new();
    for _ in 0..6 {
        tie.push(ms(100), ms(99));
    }
    assert!(!tie.decide("tie", 0.98, None).selected);

    // Half wins, half losses: the upper median is a loss.
    let mut split = RaceTally::new();
    for i in 0..6 {
        split.push(ms(10), if i % 2 == 0 { ms(5) } else { ms(12) });
    }
    let outcome = split.decide("split", 0.98, None);
    assert!(!outcome.selected);
    assert!(outcome.log_line().contains("kept original"));
}

#[uzu_test]
fn race_forced_choice_and_degenerate_times() {
    let mut race = RaceTally::new();
    race.push(ms(10), ms(20));
    let forced = race.decide("f", 0.98, Some(true));
    assert!(forced.selected && forced.forced);
    assert!(forced.log_line().contains("forced by UZU_KERNEL_CHOICE_FORCE -> selected"));
    assert!(!RaceTally::new().decide("f", 0.98, Some(false)).selected);

    let empty = RaceTally::new().decide("none", 0.98, None);
    assert!(!empty.selected && empty.ratio.is_none());
    assert!(empty.log_line().contains("no pair timed"));

    let mut zero = RaceTally::new();
    zero.push(Duration::ZERO, ms(1));
    zero.push(Duration::ZERO, Duration::ZERO);
    zero.push(Duration::ZERO, ms(1));
    assert!(!zero.decide("zero", 0.98, None).selected);
}
