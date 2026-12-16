//! Adaptive speculative draft depth, after Ollama's `mlxrunner/speculate_depth.go`.
//!
//! Each decode pass runs one "arm": arm 0 is plain decode (no draft), arms `1..num_arms` are the DFlash tree at
//! growing budget (the top arm is the configured full shape). The controller picks the arm that maximises the
//! expected tokens per second, `committed_tokens_per_pass / seconds_per_pass`, using exponential moving averages of
//! what each arm actually achieved, and re-tries a neighbouring arm now and then so a change in the text (copying
//! versus novel code) is noticed. Pure and deterministic: no clock, no GPU; the caller passes measured durations.

/// Passes (recorded) that run the top arm first: the speculator's first passes are not representative (cold state)
/// and this is exactly the behaviour without the controller.
pub const WARMUP_PASSES: u64 = 8;
/// Probe cadence after a (re)selection: every this many `next_arm` calls one pass tries a neighbouring arm. Short
/// so a bad first selection is corrected quickly.
pub const PROBE_INTERVAL: u32 = 4;
/// Upper bound of the probe backoff. A probe that did not change the selection doubles the interval; at the cap a
/// stable selection pays one probe per 512 passes.
pub const PROBE_INTERVAL_MAX: u32 = 512;
/// EWMA weight of a new sample (committed tokens and cost): about the last 5 passes dominate, like `LookupGate`.
pub const EWMA_ALPHA: f64 = 0.2;
/// A cost sample is clamped to this multiple of the arm's current cost EWMA, so one host stall (a page-in, a
/// scheduler hiccup) moves the estimate by at most `EWMA_ALPHA * (COST_CLAMP - 1)` = 40% and cannot flip the choice.
pub const COST_CLAMP: f64 = 3.0;

#[derive(Debug, Clone, PartialEq)]
pub struct DepthStats {
    /// Recorded passes per arm.
    pub arm_passes: Vec<u64>,
    /// Tokens committed per pass, EWMA (arm 0 is always `Some(1.0)`).
    pub committed_ewma: Vec<Option<f64>>,
    /// Seconds per pass, EWMA; `None` until the arm has been measured.
    pub cost_ewma: Vec<Option<f64>>,
    /// Probe passes issued.
    pub probes: u64,
    /// Times the selected arm changed after warm-up.
    pub switches: u64,
    /// Currently selected arm.
    pub selected: usize,
}

#[derive(Debug, Clone)]
pub struct DepthController {
    num_arms: usize,
    committed: Vec<Option<f64>>,
    cost: Vec<Option<f64>>,
    arm_passes: Vec<u64>,
    recorded: u64,
    selected: usize,
    probe_interval: u32,
    since_probe: u32,
    probe_in_flight: Option<usize>,
    probe_up_next: bool,
    probes: u64,
    switches: u64,
}

fn ewma(
    current: &mut Option<f64>,
    sample: f64,
) {
    *current = Some(match *current {
        Some(previous) => previous + EWMA_ALPHA * (sample - previous),
        None => sample,
    });
}

impl DepthController {
    /// `num_arms` includes arm 0 (plain decode). Below 2 there is nothing to choose: the top arm is always used.
    pub fn new(num_arms: usize) -> Self {
        let mut committed = vec![None; num_arms];
        if let Some(plain) = committed.first_mut() {
            *plain = Some(1.0);
        }
        Self {
            num_arms,
            committed,
            cost: vec![None; num_arms],
            arm_passes: vec![0; num_arms],
            recorded: 0,
            selected: num_arms.saturating_sub(1),
            probe_interval: PROBE_INTERVAL,
            since_probe: 0,
            probe_in_flight: None,
            probe_up_next: true,
            probes: 0,
            switches: 0,
        }
    }

    fn top(&self) -> usize {
        self.num_arms.saturating_sub(1)
    }

    /// The arm with the best expected tokens/s among those with data; ties go to the higher arm (today's shape).
    fn best_arm(&self) -> usize {
        let mut best = (self.top(), f64::NEG_INFINITY);
        for arm in (0..self.num_arms).rev() {
            let (Some(committed), Some(cost)) = (self.committed[arm], self.cost[arm]) else {
                continue;
            };
            let value = committed / cost;
            if value > best.1 {
                best = (arm, value);
            }
        }
        best.0
    }

    /// Re-evaluates the selection; returns whether it changed. A change restarts the probe cadence.
    fn reselect(&mut self) -> bool {
        let best = self.best_arm();
        if best == self.selected {
            return false;
        }
        self.selected = best;
        self.switches += 1;
        self.probe_interval = PROBE_INTERVAL;
        self.since_probe = 0;
        true
    }

    /// The neighbouring arm to try: plain decode first while it has never been timed (it is the floor every other
    /// arm must beat), then the arm above and below the selection in turn.
    fn probe_target(&mut self) -> Option<usize> {
        if self.selected != 0 && self.cost[0].is_none() {
            return Some(0);
        }
        let up = (self.selected < self.top()).then_some(self.selected + 1);
        let down = (self.selected > 0).then(|| self.selected - 1);
        let (first, second) = if self.probe_up_next {
            (up, down)
        } else {
            (down, up)
        };
        let target = first.or(second);
        if first.is_some() && second.is_some() {
            self.probe_up_next = !self.probe_up_next;
        }
        target
    }

    /// The arm for the next pass.
    pub fn next_arm(&mut self) -> usize {
        if self.num_arms < 2 || self.recorded < WARMUP_PASSES {
            return self.top();
        }
        self.reselect();
        self.since_probe += 1;
        if self.since_probe >= self.probe_interval {
            self.since_probe = 0;
            if let Some(target) = self.probe_target() {
                self.probes += 1;
                self.probe_in_flight = Some(target);
                return target;
            }
        }
        self.selected
    }

    /// Reports a finished pass of `arm` that committed `committed_tokens` and took `pass_seconds` (pass to pass
    /// wall time). `steady` = the previous recorded pass ran the same arm, so the time is not a transition (cache
    /// and pipeline refill after switching arms). A transition sample still seeds an arm that was never timed,
    /// otherwise a probed arm could never become selectable.
    pub fn record(
        &mut self,
        arm: usize,
        committed_tokens: usize,
        pass_seconds: f64,
        steady: bool,
    ) {
        if arm >= self.num_arms {
            return;
        }
        self.recorded += 1;
        self.arm_passes[arm] += 1;
        if arm > 0 {
            ewma(&mut self.committed[arm], committed_tokens as f64);
        }
        if pass_seconds.is_finite() && pass_seconds > 0.0 {
            match self.cost[arm] {
                Some(current) if steady => ewma(&mut self.cost[arm], pass_seconds.min(COST_CLAMP * current)),
                Some(_) => {},
                None => self.cost[arm] = Some(pass_seconds),
            }
        }
        if self.recorded < WARMUP_PASSES || self.num_arms < 2 {
            return;
        }
        let switched = self.reselect();
        if self.probe_in_flight == Some(arm) {
            self.probe_in_flight = None;
            if !switched {
                self.probe_interval = (self.probe_interval * 2).min(PROBE_INTERVAL_MAX);
            }
        }
    }

    pub fn stats(&self) -> DepthStats {
        DepthStats {
            arm_passes: self.arm_passes.clone(),
            committed_ewma: self.committed.clone(),
            cost_ewma: self.cost.clone(),
            probes: self.probes,
            switches: self.switches,
            selected: self.selected,
        }
    }

    /// One line for logs.
    pub fn summary(&self) -> String {
        let arms = (0..self.num_arms)
            .map(|arm| {
                let value = match (self.committed[arm], self.cost[arm]) {
                    (Some(committed), Some(cost)) => {
                        format!("{committed:.2} tok/{:.1} ms = {:.1} tok/s", cost * 1e3, committed / cost)
                    },
                    _ => "unmeasured".to_string(),
                };
                format!("arm {arm} x{}: {value}", self.arm_passes[arm])
            })
            .collect::<Vec<_>>()
            .join("; ");
        format!(
            "depth control: selected arm {}, {} probes, {} switches; {arms}",
            self.selected, self.probes, self.switches
        )
    }
}

#[cfg(test)]
#[path = "../../unit/speculators/depth_controller_test.rs"]
mod tests;
