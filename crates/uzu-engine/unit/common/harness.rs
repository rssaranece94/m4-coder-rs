use libtest_mimic::{Arguments, Conclusion, Trial};

pub enum UzuTest {
    Bench(&'static dyn Fn()),
    Test(&'static UzuTestCase),
}

pub struct UzuTestCase {
    pub name: &'static str,
    pub ignore: bool,
    pub run: fn(),
}

#[cfg(target_os = "ios")]
fn ios_set_current_dir() {
    use objc2_foundation::{NSSearchPathDirectory, NSSearchPathDomainMask, NSSearchPathForDirectoriesInDomains};

    let paths = NSSearchPathForDirectoriesInDomains(NSSearchPathDirectory(9), NSSearchPathDomainMask(1), true);
    if let Some(docs) = paths.firstObject() {
        let _ = std::env::set_current_dir(docs.to_string());
    }
}

/// Thread count for the light (parallel) phase. `--test-threads` wins; otherwise `RUST_TEST_THREADS` is honoured
/// (libtest-mimic ignores it and defaults to one thread per core). Heavy tests always run afterwards on one thread
/// (see [`is_heavy_test_name`]) and also serialize on `GPU_MEM_TEST_LOCK`; set `RUST_TEST_THREADS=1` to run
/// everything serially.
fn effective_test_threads(
    cli: Option<usize>,
    env: Option<&str>,
) -> Option<usize> {
    cli.or_else(|| env.and_then(|value| value.trim().parse::<usize>().ok()).filter(|&threads| threads > 0))
}

/// Heavy tests (real model weights and the speed/bandwidth gates) are timing-sensitive: they run alone, after the
/// parallel batch. Same set as the nextest `real-weights` group in `.config/nextest.toml`
/// (`real_weights|gate3|gate5|gate6|gate7|gate8|gate9`). gate3 asserts a wall-clock checkpoint restore time.
pub(crate) fn is_heavy_test_name(name: &str) -> bool {
    ["real_weights", "gate3", "gate5", "gate6", "gate7", "gate8", "gate9"].iter().any(|marker| name.contains(marker))
}

/// Sums two phase results into one run result (exit code and summary).
fn merge_conclusions(
    a: &Conclusion,
    b: &Conclusion,
) -> Conclusion {
    Conclusion {
        num_filtered_out: a.num_filtered_out + b.num_filtered_out,
        num_passed: a.num_passed + b.num_passed,
        num_failed: a.num_failed + b.num_failed,
        num_ignored: a.num_ignored + b.num_ignored,
        num_measured: a.num_measured + b.num_measured,
    }
}

/// Runs light trials with `args.test_threads`, then heavy trials with one thread, and merges the results.
/// `--list` and runs where one side is empty use a single `libtest_mimic::run`.
fn run_two_phase(
    args: &Arguments,
    trials: Vec<Trial>,
) -> Conclusion {
    let (heavy, light): (Vec<Trial>, Vec<Trial>) =
        trials.into_iter().partition(|trial| is_heavy_test_name(trial.name()));
    if args.list || heavy.is_empty() || light.is_empty() {
        return libtest_mimic::run(args, light.into_iter().chain(heavy).collect());
    }
    let light_conclusion = libtest_mimic::run(args, light);
    println!("\nrunning heavy tests serially (real weights / speed gates)");
    let mut heavy_args = args.clone();
    heavy_args.test_threads = Some(1);
    let heavy_conclusion = libtest_mimic::run(&heavy_args, heavy);
    let total = merge_conclusions(&light_conclusion, &heavy_conclusion);
    println!(
        "\ntotal: {} passed; {} failed; {} ignored; {} measured; {} filtered out",
        total.num_passed, total.num_failed, total.num_ignored, total.num_measured, total.num_filtered_out
    );
    total
}

pub fn uzu_harness(tests: &[&UzuTest]) {
    let benchmarks = std::env::args().any(|arg| arg == "--bench");
    if benchmarks {
        #[cfg(target_os = "ios")]
        ios_set_current_dir();
        let bench_tests: Vec<&dyn Fn()> = tests
            .iter()
            .filter_map(|test| match test {
                UzuTest::Bench(test) => Some(*test),
                UzuTest::Test(_) => None,
            })
            .collect::<Vec<_>>();
        criterion::runner(bench_tests.as_slice());
    } else {
        let trials: Vec<Trial> = tests
            .iter()
            .filter_map(|test| match **test {
                UzuTest::Bench(_) => None,
                UzuTest::Test(case) => Some(
                    Trial::test(case.name, move || {
                        (case.run)();
                        Ok(())
                    })
                    .with_ignored_flag(case.ignore),
                ),
            })
            .collect();
        let mut args = Arguments::from_args();
        args.test_threads =
            effective_test_threads(args.test_threads, std::env::var("RUST_TEST_THREADS").ok().as_deref());
        run_two_phase(&args, trials).exit();
    }
}

#[uzu_engine_macros::uzu_test]
fn harness_test_threads_honours_rust_test_threads_env() {
    assert_eq!(effective_test_threads(None, Some("1")), Some(1));
    assert_eq!(effective_test_threads(None, Some(" 4 ")), Some(4));
    assert_eq!(effective_test_threads(Some(2), Some("1")), Some(2), "--test-threads wins over the env");
    assert_eq!(effective_test_threads(None, None), None);
    assert_eq!(effective_test_threads(None, Some("0")), None);
    assert_eq!(effective_test_threads(None, Some("abc")), None);
}

#[uzu_engine_macros::uzu_test]
fn harness_heavy_name_predicate_matches_nextest_group() {
    for heavy in [
        "safetensors_ollama::tests::gate6b_dflash2_greedy_parity_and_speed",
        "gate5_something",
        "gate7_prompt_lookup_speed",
        "safetensors_ollama::tests::gate8_lookup_deep_verify_parity_and_runs",
        "radix_cache::tests::gate3_20_turn_coding_session_with_retries_and_c0_rewind",
        "tests::real_weights_smoke",
        "x::gate6c_ane_linear_1x1_microtest",
    ] {
        assert!(is_heavy_test_name(heavy), "{heavy}");
    }
    for light in ["engine::moe_load_transient::tests::kill_switch_value_parsing", "gate4_unrelated", "gate_6", ""] {
        assert!(!is_heavy_test_name(light), "{light}");
    }
}

#[uzu_engine_macros::uzu_test]
fn harness_merges_conclusions() {
    let a = Conclusion {
        num_filtered_out: 1,
        num_passed: 10,
        num_failed: 0,
        num_ignored: 2,
        num_measured: 0,
    };
    let b = Conclusion {
        num_filtered_out: 3,
        num_passed: 4,
        num_failed: 1,
        num_ignored: 0,
        num_measured: 5,
    };
    let m = merge_conclusions(&a, &b);
    assert_eq!((m.num_filtered_out, m.num_passed, m.num_failed, m.num_ignored, m.num_measured), (4, 14, 1, 2, 5));
    assert!(m.has_failed());
    assert!(!merge_conclusions(&a, &a).has_failed());
}
