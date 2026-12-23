//! Generic pieces of the load-time kernel bit check and race (ADR-022, settings in [`super::kernel_check_config`]).
//!
//! Stage 1, the bit check, is per feature: the feature runs its new kernel path and the old path on probe inputs built
//! from the real weights and compares every output bit for bit. Any difference, or an encoding error, keeps the old
//! path. [`CheckTally`] counts probes and keeps the first difference for the log line.
//!
//! Stage 2, the race, only ever chooses between two paths that already passed stage 1. The feature times both paths in
//! balanced pairs ([`alternative_first`] alternates the order); [`RaceTally`] keeps the per-pair time ratios
//! `alternative / original` and selects the new path only if their upper median is below the cutoff. A forced choice
//! from `UZU_KERNEL_CHOICE_FORCE` skips the timing.
//!
//! Everything here is pure so it can be unit-tested without a GPU; the features own the encoding and the timing.

use std::time::Duration;

/// Index of the first element where `a` and `b` differ, or where the shorter one ends if one is a prefix of the other.
/// Callers compare bit patterns (`bf16::to_bits`, `f32::to_bits`), so `-0.0 != 0.0` and NaNs compare by payload.
pub fn first_mismatch<T: PartialEq>(
    a: &[T],
    b: &[T],
) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y).or_else(|| (a.len() != b.len()).then(|| a.len().min(b.len())))
}

/// Stage-1 result of one check (one label).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckTally {
    pub label: String,
    pub probes: usize,
    pub differ: usize,
    /// Description of the first difference, for the log line.
    pub first: Option<String>,
}

impl CheckTally {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            probes: 0,
            differ: 0,
            first: None,
        }
    }

    pub fn record_equal(&mut self) {
        self.probes += 1;
    }

    pub fn record_differ(
        &mut self,
        detail: impl Into<String>,
    ) {
        self.probes += 1;
        self.differ += 1;
        if self.first.is_none() {
            self.first = Some(detail.into());
        }
    }

    /// Passed only if at least one probe ran and none differed.
    pub fn passed(&self) -> bool {
        self.probes > 0 && self.differ == 0
    }

    pub fn log_line(&self) -> String {
        if self.passed() {
            format!("[kernel-check] {}: {} probes, all equal", self.label, self.probes)
        } else if self.probes == 0 {
            format!("[kernel-check] {}: no probe ran -> kept original", self.label)
        } else {
            format!(
                "[kernel-check] {}: {} of {} probes differ (first: {}) -> kept original",
                self.label,
                self.differ,
                self.probes,
                self.first.as_deref().unwrap_or("?")
            )
        }
    }
}

/// Whether trial `trial` (0-based) runs the alternative first, so both orders occur equally often.
pub fn alternative_first(trial: usize) -> bool {
    trial % 2 == 1
}

/// Upper median: the middle element, or the upper of the two middle elements for an even count, so a 50/50 split
/// does not select the alternative. `None` for an empty slice. NaNs sort last.
pub fn upper_median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    Some(sorted[sorted.len() / 2])
}

/// Stage-2 timing pairs of one race (one label).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RaceTally {
    ratios: Vec<f64>,
}

impl RaceTally {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one pair. A zero original time with a non-zero alternative counts as a loss for the alternative.
    pub fn push(
        &mut self,
        original: Duration,
        alternative: Duration,
    ) {
        let (original, alternative) = (original.as_secs_f64(), alternative.as_secs_f64());
        let ratio = if original > 0.0 {
            alternative / original
        } else if alternative > 0.0 {
            f64::INFINITY
        } else {
            1.0
        };
        self.ratios.push(ratio);
    }

    pub fn pairs(&self) -> usize {
        self.ratios.len()
    }

    /// The decision for `label`: a forced choice wins; otherwise the alternative is selected only if the upper median
    /// ratio is below `cutoff`. No pairs and no forced choice keeps the original.
    pub fn decide(
        &self,
        label: impl Into<String>,
        cutoff: f64,
        forced: Option<bool>,
    ) -> RaceOutcome {
        let ratio = upper_median(&self.ratios);
        let (selected, forced) = match forced {
            Some(choice) => (choice, true),
            None => (ratio.is_some_and(|ratio| ratio < cutoff), false),
        };
        RaceOutcome {
            label: label.into(),
            ratio,
            pairs: self.pairs(),
            selected,
            forced,
        }
    }
}

/// Stage-2 result of one race.
#[derive(Clone, Debug, PartialEq)]
pub struct RaceOutcome {
    pub label: String,
    /// Upper median of `alternative / original`; `None` if no pair was timed.
    pub ratio: Option<f64>,
    pub pairs: usize,
    pub selected: bool,
    pub forced: bool,
}

impl RaceOutcome {
    pub fn log_line(&self) -> String {
        let verdict = if self.selected {
            "selected"
        } else {
            "kept original"
        };
        if self.forced {
            format!("[kernel-choice] {}: forced by UZU_KERNEL_CHOICE_FORCE -> {verdict}", self.label)
        } else {
            match self.ratio {
                Some(ratio) => format!(
                    "[kernel-choice] {}: upper median relative time {ratio:.3}x over {} pairs -> {verdict}",
                    self.label, self.pairs
                ),
                None => format!("[kernel-choice] {}: no pair timed -> {verdict}", self.label),
            }
        }
    }
}

#[cfg(test)]
#[path = "../../unit/engine/kernel_choice_test.rs"]
mod tests;
