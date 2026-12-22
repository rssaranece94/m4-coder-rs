//! Which power source the Mac is running on (AC or battery), for the opt-in battery rule of sidecar routing.
//!
//! macOS: asks IOKit (`IOPSCopyPowerSourcesInfo` + `IOPSGetProvidingPowerSourceType`), system frameworks, no
//! crate. The query takes microseconds and is made once per eligible sidecar prefill, so plugging in or unplugging
//! takes effect on the next prompt. Other platforms, desktops on mains, and any failed query report AC or unknown,
//! which never counts as battery.

/// Power source providing power right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerSource {
    /// Mains power (also a desktop on a UPS).
    Ac,
    /// Internal battery.
    Battery,
    /// The query failed or the platform has no power-source API.
    Unknown,
}

impl PowerSource {
    /// True only for the internal battery; `Unknown` is treated like AC.
    pub fn is_battery(self) -> bool {
        self == PowerSource::Battery
    }
}

/// Maps IOKit's providing-source name (`kIOPMACPowerKey` "AC Power", `kIOPMBatteryPowerKey` "Battery Power",
/// `kIOPMUPSPowerKey` "UPS Power") to a [`PowerSource`]. Pure.
pub fn classify_power_source_type(name: Option<&str>) -> PowerSource {
    match name {
        Some("Battery Power") => PowerSource::Battery,
        Some("AC Power") | Some("UPS Power") => PowerSource::Ac,
        _ => PowerSource::Unknown,
    }
}

/// Current power source (see the module docs).
pub fn current_power_source() -> PowerSource {
    classify_power_source_type(platform::providing_source_name().as_deref())
}

#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::{CStr, c_char, c_void};

    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOPSCopyPowerSourcesInfo() -> CFTypeRef;
        fn IOPSGetProvidingPowerSourceType(snapshot: CFTypeRef) -> CFStringRef;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: CFTypeRef);
        fn CFStringGetCString(
            string: CFStringRef,
            buffer: *mut c_char,
            buffer_size: isize,
            encoding: u32,
        ) -> u8;
    }

    /// IOKit's name for the source providing power, or `None` if the query fails.
    pub(super) fn providing_source_name() -> Option<String> {
        // SAFETY: `IOPSCopyPowerSourcesInfo` returns an owned snapshot (or null), released below exactly once.
        // `IOPSGetProvidingPowerSourceType` returns a string owned by the snapshot (Get rule, not released), read
        // into a local buffer before the snapshot is released.
        unsafe {
            let snapshot = IOPSCopyPowerSourcesInfo();
            if snapshot.is_null() {
                return None;
            }
            let source = IOPSGetProvidingPowerSourceType(snapshot);
            let mut buf = [0 as c_char; 64];
            let name = (!source.is_null()
                && CFStringGetCString(source, buf.as_mut_ptr(), buf.len() as isize, K_CF_STRING_ENCODING_UTF8) != 0)
                .then(|| CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned());
            CFRelease(snapshot);
            name
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    pub(super) fn providing_source_name() -> Option<String> {
        None
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/engine/power_source_test.rs"]
mod tests;
