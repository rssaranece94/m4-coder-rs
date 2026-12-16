//! Process-wide opt-in for raising the QoS class of the decode (token-producing) threads on Apple platforms.
//!
//! `UZU_DECODE_QOS=interactive|initiated|off` (default off). When on, the CLI applies the class to its async
//! runtime worker threads and main thread, which is where the decode loop's CPU-side work runs. The class keeps
//! those threads on performance cores and away from the efficiency-core pool under contention. OFF by default:
//! with it off no thread's QoS is touched. No-op on non-Apple targets. Pattern follows
//! [`crate::engine::spec_depth_config`]: a pure parser, a lazily env-seeded atomic, and a setter that wins.

use std::sync::atomic::{AtomicU8, Ordering};

/// `interactive` | `initiated` | `off` (case-insensitive, trimmed).
pub const DECODE_QOS_ENV: &str = "UZU_DECODE_QOS";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeQos {
    Off,
    UserInitiated,
    UserInteractive,
}

/// Pure parser over the raw environment value (`None` = unset). Unset/blank/`off` is off silently; an invalid
/// value is off with one warning.
pub fn parse_decode_qos(raw: Option<&str>) -> (DecodeQos, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (DecodeQos::Off, warnings);
    };
    let qos = if raw.eq_ignore_ascii_case("interactive") {
        DecodeQos::UserInteractive
    } else if raw.eq_ignore_ascii_case("initiated") {
        DecodeQos::UserInitiated
    } else {
        if !raw.eq_ignore_ascii_case("off") {
            warnings.push(format!(
                "[decode-qos] ignoring invalid {DECODE_QOS_ENV}={raw:?} (expected interactive|initiated|off); off"
            ));
        }
        DecodeQos::Off
    };
    (qos, warnings)
}

// 0 = unset, otherwise 1 + discriminant.
const UNSET: u8 = 0;
const OFF: u8 = 1;
const INITIATED: u8 = 2;
const INTERACTIVE: u8 = 3;
static STATE: AtomicU8 = AtomicU8::new(UNSET);

fn encode(qos: DecodeQos) -> u8 {
    match qos {
        DecodeQos::Off => OFF,
        DecodeQos::UserInitiated => INITIATED,
        DecodeQos::UserInteractive => INTERACTIVE,
    }
}

fn decode(state: u8) -> Option<DecodeQos> {
    match state {
        OFF => Some(DecodeQos::Off),
        INITIATED => Some(DecodeQos::UserInitiated),
        INTERACTIVE => Some(DecodeQos::UserInteractive),
        _ => None,
    }
}

/// Sets the process-wide class, overriding the environment. Call before the runtime starts.
pub fn set_decode_qos(qos: DecodeQos) {
    STATE.store(encode(qos), Ordering::SeqCst);
}

/// Effective class. Until [`set_decode_qos`] is called it is read once from `UZU_DECODE_QOS`.
pub fn decode_qos() -> DecodeQos {
    if let Some(qos) = decode(STATE.load(Ordering::SeqCst)) {
        return qos;
    }
    let (qos, warnings) = parse_decode_qos(std::env::var(DECODE_QOS_ENV).ok().as_deref());
    // Only the first initialiser prints the warnings; an explicit setter always wins.
    match STATE.compare_exchange(UNSET, encode(qos), Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => {
            for warning in warnings {
                eprintln!("{warning}");
            }
            qos
        },
        Err(current) => decode(current).unwrap_or(DecodeQos::Off),
    }
}

/// One-line description for startup logs.
pub fn describe_decode_qos() -> String {
    let name = match decode_qos() {
        DecodeQos::Off => "off",
        DecodeQos::UserInitiated => "user-initiated",
        DecodeQos::UserInteractive => "user-interactive",
    };
    format!("decode thread QoS: {name} ({DECODE_QOS_ENV})")
}

/// Applies the configured class to the calling thread. Does nothing when off, and on non-Apple targets.
pub fn apply_decode_qos_to_current_thread() {
    #[cfg(target_vendor = "apple")]
    {
        let class = match decode_qos() {
            DecodeQos::Off => return,
            DecodeQos::UserInitiated => libc::qos_class_t::QOS_CLASS_USER_INITIATED,
            DecodeQos::UserInteractive => libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
        };
        // Best effort: a refusal just leaves the thread at its inherited class.
        unsafe {
            let _ = libc::pthread_set_qos_class_self_np(class, 0);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/utils/thread_qos_test.rs"]
mod tests;
