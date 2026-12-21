use uzu_engine_macros::uzu_test;

use super::{COST_CLAMP, DepthController, PROBE_INTERVAL, PROBE_INTERVAL_MAX, WARMUP_PASSES};

/// Seconds per pass / committed tokens per pass of a simulated arm.
type Model = dyn Fn(usize, usize) -> (usize, f64);

/// Runs `passes` decode passes: `next_arm`, then (like the stream, a pass later) `record` with the model's outcome.
/// `model(arm, pass_index)` returns `(committed_tokens, seconds)`. Returns the arm chosen per pass.
fn simulate(
    controller: &mut DepthController,
    passes: usize,
    start_index: usize,
    model: &Model,
) -> Vec<usize> {
    let mut arms = Vec::new();
    let mut previous: Option<usize> = None;
    for i in 0..passes {
        let arm = controller.next_arm();
        let (committed, seconds) = model(arm, start_index + i);
        controller.record(arm, committed, seconds, previous == Some(arm));
        previous = Some(arm);
        arms.push(arm);
    }
    arms
}

/// Tree arms (>0) commit `tree_tokens` at 66 ms, the plain arm commits 1 at 28 ms.
fn two_arm(tree_tokens: usize) -> impl Fn(usize, usize) -> (usize, f64) {
    move |arm, _| {
        if arm == 0 {
            (1, 0.028)
        } else {
            (tree_tokens, 0.066)
        }
    }
}

#[uzu_test]
fn warmup_uses_top_arm() {
    let mut controller = DepthController::new(4);
    let arms = simulate(&mut controller, WARMUP_PASSES as usize, 0, &two_arm(1));
    assert!(arms.iter().all(|&arm| arm == 3), "{arms:?}");
}

#[uzu_test]
fn single_arm_controller_always_returns_top() {
    for num_arms in [0usize, 1] {
        let mut controller = DepthController::new(num_arms);
        for _ in 0..40 {
            assert_eq!(controller.next_arm(), num_arms.saturating_sub(1));
            controller.record(0, 1, 0.03, true);
        }
    }
}

#[uzu_test]
fn low_acceptance_converges_to_plain_decode() {
    let mut controller = DepthController::new(2);
    let arms = simulate(&mut controller, 600, 0, &two_arm(2));
    let tail = &arms[100..];
    let plain = tail.iter().filter(|&&arm| arm == 0).count();
    assert!(plain as f64 >= 0.9 * tail.len() as f64, "plain {plain}/{}", tail.len());
    assert!(controller.stats().switches >= 1);
}

#[uzu_test]
fn low_acceptance_with_many_arms_converges_to_plain() {
    let mut controller = DepthController::new(4);
    let model = |arm: usize, _| {
        if arm == 0 {
            (1, 0.028)
        } else {
            (1 + (arm > 2) as usize, 0.050 + 0.008 * arm as f64)
        }
    };
    let arms = simulate(&mut controller, 800, 0, &model);
    let tail = &arms[200..];
    let plain = tail.iter().filter(|&&arm| arm == 0).count();
    assert!(plain as f64 >= 0.85 * tail.len() as f64, "plain {plain}/{}", tail.len());
}

#[uzu_test]
fn high_acceptance_stays_on_top_arm() {
    let mut controller = DepthController::new(2);
    // 2.8 tokens at 66 ms = 42 tok/s beats plain 35 tok/s. Committed counts are integers, so alternate 3 and 2.
    let model = |arm: usize, i: usize| {
        if arm == 0 {
            (1, 0.028)
        } else {
            (
                if i % 5 < 4 {
                    3
                } else {
                    2
                },
                0.066,
            )
        }
    };
    let arms = simulate(&mut controller, 400, 0, &model);
    let top = arms.iter().filter(|&&arm| arm == 1).count();
    assert!(top as f64 >= 0.9 * arms.len() as f64, "top {top}/{}", arms.len());
}

#[uzu_test]
fn probing_recovers_when_tree_acceptance_improves() {
    let mut controller = DepthController::new(2);
    let arms = simulate(&mut controller, 300, 0, &two_arm(2));
    assert_eq!(*arms.last().unwrap(), 0, "converged to plain first");
    // The tree becomes very good: only probes run it, and their committed samples must pull the selection back.
    let arms = simulate(&mut controller, 3000, 300, &two_arm(4));
    let tail = &arms[2000..];
    let top = tail.iter().filter(|&&arm| arm == 1).count();
    assert!(top as f64 >= 0.9 * tail.len() as f64, "top {top}/{}", tail.len());
}

#[uzu_test]
fn a_host_stall_does_not_flip_the_selection() {
    let mut controller = DepthController::new(2);
    let arms = simulate(&mut controller, 100, 0, &two_arm(4));
    assert_eq!(*arms.last().unwrap(), 1);
    let before = controller.stats().cost_ewma[1].unwrap();
    controller.record(1, 4, 10.0, true);
    let after = controller.stats().cost_ewma[1].unwrap();
    // One clamped sample moves the EWMA by at most alpha * (clamp - 1).
    assert!(after <= before * (1.0 + 0.2 * (COST_CLAMP - 1.0)) + 1e-12, "{before} -> {after}");
    assert_eq!(controller.next_arm(), 1);
}

#[uzu_test]
fn non_steady_samples_do_not_update_cost() {
    let mut controller = DepthController::new(2);
    controller.record(1, 2, 0.066, false); // first sample of an arm seeds its cost
    let seeded = controller.stats().cost_ewma[1].unwrap();
    assert!((seeded - 0.066).abs() < 1e-12);
    controller.record(1, 2, 0.5, false);
    assert_eq!(controller.stats().cost_ewma[1], Some(seeded));
    controller.record(1, 2, 0.5, true);
    assert!(controller.stats().cost_ewma[1].unwrap() > seeded);
    // Committed tokens are tracked regardless.
    let committed = controller.stats().committed_ewma[1].unwrap();
    controller.record(1, 6, 0.5, false);
    assert!(controller.stats().committed_ewma[1].unwrap() > committed);
}

#[uzu_test]
fn invalid_durations_are_ignored() {
    let mut controller = DepthController::new(2);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        controller.record(1, 3, bad, true);
    }
    let stats = controller.stats();
    assert_eq!(stats.cost_ewma[1], None);
    // The passes still happened (and committed tokens count); only their durations are unusable.
    assert_eq!(stats.arm_passes, vec![0, 4]);
}

#[uzu_test]
fn probe_interval_doubles_and_caps() {
    let mut controller = DepthController::new(2);
    // Tree never wins: probes happen at growing intervals and never change the selection (after convergence).
    let arms = simulate(&mut controller, 5000, 0, &two_arm(1));
    let probe_passes: Vec<usize> =
        arms.iter().enumerate().skip(WARMUP_PASSES as usize).filter(|&(_, &arm)| arm == 1).map(|(i, _)| i).collect();
    let gaps: Vec<usize> = probe_passes.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(*gaps.iter().max().unwrap() <= PROBE_INTERVAL_MAX as usize + 1, "{gaps:?}");
    assert!(gaps.iter().any(|&gap| gap >= PROBE_INTERVAL_MAX as usize), "reaches the cap: {gaps:?}");
    // Backoff: later gaps are not shorter than earlier ones once on plain.
    let tail = &gaps[gaps.len() / 2..];
    assert!(tail.iter().all(|&gap| gap >= PROBE_INTERVAL as usize));
    assert!(gaps.last().unwrap() >= &(PROBE_INTERVAL_MAX as usize));
}

#[uzu_test]
fn summary_and_stats_report_counts() {
    let mut controller = DepthController::new(2);
    simulate(&mut controller, 50, 0, &two_arm(2));
    let stats = controller.stats();
    assert_eq!(stats.arm_passes.iter().sum::<u64>(), 50);
    assert!(controller.summary().contains("arm"));
}

/// Whatever phase the probe schedule is in when acceptance improves, the controller returns to the tree arm within
/// two capped probe intervals (one probe may be spent on the stale estimate), not after hundreds of passes.
#[uzu_test]
fn probing_recovers_promptly_at_any_switch_point() {
    const MAX_RECOVERY_PASSES: usize = 160;
    let mut worst = 0;
    for pre in (2000..3100).step_by(7) {
        let mut controller = DepthController::new(2);
        simulate(&mut controller, pre, 0, &two_arm(2));
        assert_eq!(controller.stats().selected, 0, "pre={pre}: plain decode should be selected");
        let mut recovered = None;
        let mut previous: Option<usize> = None;
        for i in 0..2000 {
            let arm = controller.next_arm();
            let (committed, seconds) = two_arm(3)(arm, pre + i);
            controller.record(arm, committed, seconds, previous == Some(arm));
            previous = Some(arm);
            if controller.stats().selected == 1 {
                recovered = Some(i + 1);
                break;
            }
        }
        let passes = recovered.unwrap_or(usize::MAX);
        worst = worst.max(passes);
        assert!(
            passes <= MAX_RECOVERY_PASSES,
            "pre={pre}: took {passes} passes to switch back (max {MAX_RECOVERY_PASSES})"
        );
    }
    assert!(worst > 0);
}
