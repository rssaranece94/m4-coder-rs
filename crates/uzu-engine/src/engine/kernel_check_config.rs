//! Process-wide settings of the load-time kernel bit check and race (see [`super::kernel_choice`], ADR-022).
//!
//! - `UZU_KERNEL_CHECK`: `off` (default), `on` (bit check only: a new kernel path serves only if it matches the old
//!   path bit for bit on probe inputs built from the real weights) or `race` (bit check, then a timed race between the
//!   two paths; the new one serves only where it wins).
//! - `UZU_KERNEL_CHOICE_FORCE`: `label=1;label=0;...` overrides the race for those labels (never the bit check).
//! - `UZU_KERNEL_CHOICE_TRIALS`: balanced timing pairs per race, 2..=400 (default 6).
//!
//! Checked when a model loads. Pattern follows [`super::ple_prewarm_config`]: pure parsers, a process-wide value seeded
//! lazily from the environment, and an explicit setter that wins over the environment.

use std::sync::{
    OnceLock,
    atomic::{AtomicU8, AtomicU32, Ordering},
};

pub const KERNEL_CHECK_ENV: &str = "UZU_KERNEL_CHECK";
pub const KERNEL_CHOICE_FORCE_ENV: &str = "UZU_KERNEL_CHOICE_FORCE";
pub const KERNEL_CHOICE_TRIALS_ENV: &str = "UZU_KERNEL_CHOICE_TRIALS";

pub const DEFAULT_KERNEL_CHOICE_TRIALS: u32 = 6;
pub const MIN_KERNEL_CHOICE_TRIALS: u32 = 2;
pub const MAX_KERNEL_CHOICE_TRIALS: u32 = 400;
/// The new path wins a race only if its upper-median time ratio to the old path is below this (a 2% margin, so load
/// noise does not flip a tie to the new path).
pub const KERNEL_CHOICE_CUTOFF: f64 = 0.98;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelCheckMode {
    Off,
    Check,
    Race,
}

impl KernelCheckMode {
    pub fn checks(self) -> bool {
        self != Self::Off
    }

    pub fn races(self) -> bool {
        self == Self::Race
    }
}

/// Pure parser over the raw `UZU_KERNEL_CHECK` value (`None` = unset). Unset/blank is off silently; an invalid value
/// is off with one warning.
pub fn parse_kernel_check_mode(raw: Option<&str>) -> (KernelCheckMode, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (KernelCheckMode::Off, warnings);
    };
    let is = |names: &[&str]| names.iter().any(|n| raw.eq_ignore_ascii_case(n));
    let mode = if is(&["1", "true", "on", "yes", "check"]) {
        KernelCheckMode::Check
    } else if is(&["race"]) {
        KernelCheckMode::Race
    } else {
        if !is(&["0", "false", "off", "no"]) {
            warnings.push(format!(
                "[kernel-check] ignoring invalid {KERNEL_CHECK_ENV}={raw:?} (expected off|on|race); disabled"
            ));
        }
        KernelCheckMode::Off
    };
    (mode, warnings)
}

/// Pure parser over the raw `UZU_KERNEL_CHOICE_FORCE` value: `label=1;label=0` (also `on/off/true/false`). Invalid
/// entries are skipped with a warning; a later entry for the same label wins.
pub fn parse_kernel_choice_force(raw: Option<&str>) -> (Vec<(String, bool)>, Vec<String>) {
    let mut forced: Vec<(String, bool)> = Vec::new();
    let mut warnings = Vec::new();
    for entry in raw.unwrap_or("").split(';').map(str::trim).filter(|e| !e.is_empty()) {
        let parsed = entry.split_once('=').and_then(|(label, value)| {
            let label = label.trim();
            let value = value.trim();
            let is = |names: &[&str]| names.iter().any(|n| value.eq_ignore_ascii_case(n));
            let choice = if is(&["1", "true", "on", "yes"]) {
                Some(true)
            } else if is(&["0", "false", "off", "no"]) {
                Some(false)
            } else {
                None
            };
            choice.filter(|_| !label.is_empty()).map(|choice| (label.to_string(), choice))
        });
        match parsed {
            Some((label, choice)) => {
                forced.retain(|(existing, _)| *existing != label);
                forced.push((label, choice));
            },
            None => warnings.push(format!(
                "[kernel-choice] ignoring invalid {KERNEL_CHOICE_FORCE_ENV} entry {entry:?} (expected label=1|0)"
            )),
        }
    }
    (forced, warnings)
}

/// The forced choice for `label` in a parsed force list, if any.
pub fn forced_choice_in(
    forced: &[(String, bool)],
    label: &str,
) -> Option<bool> {
    forced.iter().find(|(existing, _)| existing == label).map(|(_, choice)| *choice)
}

/// Pure parser over the raw `UZU_KERNEL_CHOICE_TRIALS` value. Unset/blank gives the default silently; out-of-range
/// values clamp with a warning; invalid values give the default with a warning.
pub fn parse_kernel_choice_trials(raw: Option<&str>) -> (u32, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (DEFAULT_KERNEL_CHOICE_TRIALS, warnings);
    };
    let trials = match raw.parse::<u128>() {
        Ok(trials) if (u128::from(MIN_KERNEL_CHOICE_TRIALS)..=u128::from(MAX_KERNEL_CHOICE_TRIALS)).contains(&trials) => {
            trials as u32
        },
        Ok(trials) => {
            let clamped = if trials < u128::from(MIN_KERNEL_CHOICE_TRIALS) {
                MIN_KERNEL_CHOICE_TRIALS
            } else {
                MAX_KERNEL_CHOICE_TRIALS
            };
            warnings.push(format!(
                "[kernel-choice] {KERNEL_CHOICE_TRIALS_ENV}={raw:?} is outside {MIN_KERNEL_CHOICE_TRIALS}..={MAX_KERNEL_CHOICE_TRIALS}; using {clamped}"
            ));
            clamped
        },
        Err(_) => {
            warnings.push(format!(
                "[kernel-choice] ignoring invalid {KERNEL_CHOICE_TRIALS_ENV}={raw:?}; using {DEFAULT_KERNEL_CHOICE_TRIALS}"
            ));
            DEFAULT_KERNEL_CHOICE_TRIALS
        },
    };
    (trials, warnings)
}

// 0 = unset, 1 = off, 2 = check, 3 = race.
const UNSET: u8 = 0;
static MODE: AtomicU8 = AtomicU8::new(UNSET);

fn encode_mode(mode: KernelCheckMode) -> u8 {
    match mode {
        KernelCheckMode::Off => 1,
        KernelCheckMode::Check => 2,
        KernelCheckMode::Race => 3,
    }
}

fn decode_mode(value: u8) -> Option<KernelCheckMode> {
    match value {
        1 => Some(KernelCheckMode::Off),
        2 => Some(KernelCheckMode::Check),
        3 => Some(KernelCheckMode::Race),
        _ => None,
    }
}

/// Sets the process-wide mode, overriding `UZU_KERNEL_CHECK`.
pub fn set_kernel_check_mode(mode: KernelCheckMode) {
    MODE.store(encode_mode(mode), Ordering::SeqCst);
}

/// Effective mode. Until [`set_kernel_check_mode`] is called it is read once from `UZU_KERNEL_CHECK`.
pub fn kernel_check_mode() -> KernelCheckMode {
    if let Some(mode) = decode_mode(MODE.load(Ordering::SeqCst)) {
        return mode;
    }
    let (mode, warnings) = parse_kernel_check_mode(std::env::var(KERNEL_CHECK_ENV).ok().as_deref());
    match MODE.compare_exchange(UNSET, encode_mode(mode), Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => {
            for warning in warnings {
                eprintln!("{warning}");
            }
            mode
        },
        Err(current) => decode_mode(current).unwrap_or(KernelCheckMode::Off),
    }
}

/// The forced choice for `label` from `UZU_KERNEL_CHOICE_FORCE` (parsed once per process).
pub fn forced_choice(label: &str) -> Option<bool> {
    static FORCED: OnceLock<Vec<(String, bool)>> = OnceLock::new();
    let forced = FORCED.get_or_init(|| {
        let (forced, warnings) = parse_kernel_choice_force(std::env::var(KERNEL_CHOICE_FORCE_ENV).ok().as_deref());
        for warning in warnings {
            eprintln!("{warning}");
        }
        forced
    });
    forced_choice_in(forced, label)
}

// 0 = unset.
static TRIALS: AtomicU32 = AtomicU32::new(0);

/// Sets the process-wide number of timing pairs per race (clamped to the valid range), overriding the environment.
pub fn set_kernel_choice_trials(trials: u32) {
    TRIALS.store(trials.clamp(MIN_KERNEL_CHOICE_TRIALS, MAX_KERNEL_CHOICE_TRIALS), Ordering::SeqCst);
}

/// Effective number of timing pairs per race. Until [`set_kernel_choice_trials`] is called it is read once from
/// `UZU_KERNEL_CHOICE_TRIALS`.
pub fn kernel_choice_trials() -> u32 {
    let current = TRIALS.load(Ordering::SeqCst);
    if current != 0 {
        return current;
    }
    let (trials, warnings) = parse_kernel_choice_trials(std::env::var(KERNEL_CHOICE_TRIALS_ENV).ok().as_deref());
    match TRIALS.compare_exchange(0, trials, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => {
            for warning in warnings {
                eprintln!("{warning}");
            }
            trials
        },
        Err(current) => current,
    }
}

#[cfg(test)]
#[path = "../../unit/engine/kernel_check_config_test.rs"]
mod tests;
