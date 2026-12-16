use std::sync::Mutex;

use uzu_engine_macros::uzu_test;

use super::{
    DecodeQos, apply_decode_qos_to_current_thread, decode_qos, describe_decode_qos, parse_decode_qos, set_decode_qos,
};

/// The setting is process-wide; serialise the tests that change it.
static GLOBAL: Mutex<()> = Mutex::new(());

struct QosRestore(DecodeQos);

impl Drop for QosRestore {
    fn drop(&mut self) {
        set_decode_qos(self.0);
    }
}

#[uzu_test]
fn parser_defaults_off_and_silent() {
    for raw in [None, Some(""), Some("  "), Some("off"), Some("OFF"), Some(" Off ")] {
        let (qos, warnings) = parse_decode_qos(raw);
        assert_eq!(qos, DecodeQos::Off, "{raw:?}");
        assert!(warnings.is_empty(), "{raw:?}");
    }
}

#[uzu_test]
fn parser_accepts_classes_case_insensitively() {
    for raw in ["interactive", "INTERACTIVE", " Interactive "] {
        let (qos, warnings) = parse_decode_qos(Some(raw));
        assert_eq!(qos, DecodeQos::UserInteractive, "{raw}");
        assert!(warnings.is_empty());
    }
    for raw in ["initiated", "Initiated", " INITIATED "] {
        let (qos, warnings) = parse_decode_qos(Some(raw));
        assert_eq!(qos, DecodeQos::UserInitiated, "{raw}");
        assert!(warnings.is_empty());
    }
}

#[uzu_test]
fn parser_warns_once_on_invalid_and_stays_off() {
    for bad in ["1", "true", "high", "user-interactive"] {
        let (qos, warnings) = parse_decode_qos(Some(bad));
        assert_eq!(qos, DecodeQos::Off, "{bad}");
        assert_eq!(warnings.len(), 1, "{bad}");
        assert!(warnings[0].contains("UZU_DECODE_QOS"));
    }
}

#[uzu_test]
fn setter_wins_and_describe_follows() {
    let _lock = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = QosRestore(decode_qos());
    set_decode_qos(DecodeQos::UserInteractive);
    assert_eq!(decode_qos(), DecodeQos::UserInteractive);
    assert!(describe_decode_qos().contains("user-interactive"));
    set_decode_qos(DecodeQos::UserInitiated);
    assert!(describe_decode_qos().contains("user-initiated"));
    set_decode_qos(DecodeQos::Off);
    assert_eq!(decode_qos(), DecodeQos::Off);
    let description = describe_decode_qos();
    assert!(description.contains("off") && description.contains("UZU_DECODE_QOS"), "{description}");
}

#[cfg(target_vendor = "apple")]
fn current_thread_qos() -> u32 {
    let mut class = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
    let mut relative = 0;
    let status = unsafe { libc::pthread_get_qos_class_np(libc::pthread_self(), &mut class, &mut relative) };
    assert_eq!(status, 0);
    class as u32
}

#[cfg(target_vendor = "apple")]
#[uzu_test]
fn apply_sets_the_current_thread_class() {
    let _lock = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = QosRestore(decode_qos());
    for (qos, expected) in [
        (DecodeQos::UserInteractive, libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE as u32),
        (DecodeQos::UserInitiated, libc::qos_class_t::QOS_CLASS_USER_INITIATED as u32),
    ] {
        set_decode_qos(qos);
        let observed = std::thread::spawn(|| {
            apply_decode_qos_to_current_thread();
            current_thread_qos()
        })
        .join()
        .unwrap();
        assert_eq!(observed, expected, "{qos:?}");
    }
}

#[cfg(target_vendor = "apple")]
#[uzu_test]
fn off_leaves_the_thread_class_unchanged() {
    let _lock = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = QosRestore(decode_qos());
    set_decode_qos(DecodeQos::Off);
    let (before, after) = std::thread::spawn(|| {
        let before = current_thread_qos();
        apply_decode_qos_to_current_thread();
        (before, current_thread_qos())
    })
    .join()
    .unwrap();
    assert_eq!(before, after);
}
