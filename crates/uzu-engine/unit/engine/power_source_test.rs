use uzu_engine_macros::uzu_test;

use super::{PowerSource, classify_power_source_type, current_power_source};

#[uzu_test]
fn classifies_iokit_power_source_names() {
    assert_eq!(classify_power_source_type(Some("Battery Power")), PowerSource::Battery);
    assert_eq!(classify_power_source_type(Some("AC Power")), PowerSource::Ac);
    // A UPS is a desktop on backup power: not the laptop-battery case this rule is for.
    assert_eq!(classify_power_source_type(Some("UPS Power")), PowerSource::Ac);
    assert_eq!(classify_power_source_type(Some("")), PowerSource::Unknown);
    assert_eq!(classify_power_source_type(None), PowerSource::Unknown);
}

#[uzu_test]
fn only_battery_counts_as_on_battery() {
    assert!(PowerSource::Battery.is_battery());
    assert!(!PowerSource::Ac.is_battery());
    assert!(!PowerSource::Unknown.is_battery());
}

/// On a Mac the real query must give a definite answer (a laptop or desktop always reports AC or battery).
#[cfg(target_os = "macos")]
#[uzu_test]
fn real_query_returns_a_definite_source_on_macos() {
    let source = current_power_source();
    eprintln!("[power] current source: {source:?}");
    assert_ne!(source, PowerSource::Unknown);
}
