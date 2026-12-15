use libtest_mimic::{Arguments, Trial};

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

/// Thread count for the test run. `--test-threads` wins; otherwise `RUST_TEST_THREADS` is honoured
/// (libtest-mimic ignores it and defaults to one thread per core). `.cargo/config.toml` sets
/// `RUST_TEST_THREADS=1` so GPU-heavy tests (e.g. real-weight 35B model loads) never run concurrently.
fn effective_test_threads(
    cli: Option<usize>,
    env: Option<&str>,
) -> Option<usize> {
    cli.or_else(|| env.and_then(|value| value.trim().parse::<usize>().ok()).filter(|&threads| threads > 0))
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
        libtest_mimic::run(&args, trials).exit();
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
