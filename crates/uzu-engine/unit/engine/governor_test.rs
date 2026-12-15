use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use std::sync::Barrier;

use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use super::{
    GpuPriorityArbiter, MemoryGovernor, MemoryGovernorConfig, MemoryGovernorConfigError, MemoryGovernorError,
    MemoryPressureLevel, ModelRole,
};
use crate::{
    backends::{common::Context, cpu::Cpu},
    engine::Engine,
};

fn test_config() -> MemoryGovernorConfig {
    MemoryGovernorConfig {
        wired_limit_bytes: 1_000,
        high_watermark_bytes: 700,
        critical_watermark_bytes: 900,
    }
}

#[uzu_test]
fn config_defaults_and_host_fallback_are_ordered() {
    let default_cfg = MemoryGovernorConfig::m4_pro_48gb();
    assert_eq!(default_cfg.wired_limit_bytes, 42 * 1024 * 1024 * 1024);
    assert_eq!(default_cfg.high_watermark_bytes, 41_339_060_224);
    assert_eq!(default_cfg.critical_watermark_bytes, 42_949_672_960);
    assert!(default_cfg.high_watermark_bytes < default_cfg.critical_watermark_bytes);
    assert!(default_cfg.critical_watermark_bytes < default_cfg.wired_limit_bytes);

    let host_cfg = MemoryGovernorConfig::from_host_or_default();
    assert!(host_cfg.wired_limit_bytes > 0);
    assert!(host_cfg.high_watermark_bytes < host_cfg.critical_watermark_bytes);
    assert!(host_cfg.critical_watermark_bytes < host_cfg.wired_limit_bytes);
}

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: usize = 1024 * 1024;

fn gib(value: f64) -> usize {
    (value * GIB as f64) as usize
}

fn assert_invariants(
    cfg: MemoryGovernorConfig,
    ram: Option<u64>,
) {
    assert!(cfg.high_watermark_bytes < cfg.critical_watermark_bytes, "{cfg:?}");
    assert!(cfg.critical_watermark_bytes <= cfg.wired_limit_bytes, "{cfg:?}");
    if let Some(ram) = ram {
        assert!(cfg.wired_limit_bytes as u64 <= ram / 8 * 7, "{cfg:?} ram={ram}");
    }
}

#[uzu_test]
fn host_48gb_with_sysctl_43008_matches_m4_pro_preset_exactly() {
    let cfg = MemoryGovernorConfig::from_host_values(Some(48 * GIB), Some(43_008), None);
    assert_eq!(cfg, MemoryGovernorConfig::m4_pro_48gb());
    assert_eq!(cfg.wired_limit_bytes, gib(42.0));
    assert_eq!(cfg.high_watermark_bytes, gib(38.5));
    assert_eq!(cfg.critical_watermark_bytes, gib(40.0));
}

#[uzu_test]
fn sysctl_zero_uses_fraction_of_ram_not_fixed_35_5_gib() {
    // 48 GiB: 0.75 * 48 = 36 GiB (today's fixed value was 35.5 GiB).
    let cfg = MemoryGovernorConfig::from_host_values(Some(48 * GIB), Some(0), None);
    assert_eq!(cfg.wired_limit_bytes, gib(36.0));
    assert_eq!(cfg.high_watermark_bytes, (cfg.wired_limit_bytes as u128 * 11 / 12) as usize);
    assert_eq!(cfg.critical_watermark_bytes, (cfg.wired_limit_bytes as u128 * 20 / 21) as usize);

    // 18 GiB (this machine): 13.5 GiB, never the 35.5 GiB that caused swapping.
    let cfg = MemoryGovernorConfig::from_host_values(Some(18 * GIB), Some(0), None);
    assert_eq!(cfg.wired_limit_bytes, gib(13.5));
    assert_invariants(cfg, Some(18 * GIB));
}

#[uzu_test]
fn limits_table_for_common_host_sizes() {
    for (ram_gib, zero_gib, set_mb, set_gib) in [
        (18u64, 13.5, 43_008u64, 15.75),
        (24, 18.0, 43_008, 21.0),
        (36, 27.0, 43_008, 31.5),
        (48, 36.0, 43_008, 42.0),
        (128, 96.0, 43_008, 42.0),
    ] {
        let ram = ram_gib * GIB;
        let zero = MemoryGovernorConfig::from_host_values(Some(ram), Some(0), None);
        let set = MemoryGovernorConfig::from_host_values(Some(ram), Some(set_mb), None);
        println!(
            "TABLE ram={ram_gib}GiB sysctl0 wired={:.2} high={:.2} crit={:.2} | sysctl{set_mb} wired={:.2} high={:.2} \
             crit={:.2}",
            zero.wired_limit_bytes as f64 / GIB as f64,
            zero.high_watermark_bytes as f64 / GIB as f64,
            zero.critical_watermark_bytes as f64 / GIB as f64,
            set.wired_limit_bytes as f64 / GIB as f64,
            set.high_watermark_bytes as f64 / GIB as f64,
            set.critical_watermark_bytes as f64 / GIB as f64,
        );
        assert_eq!(zero.wired_limit_bytes, gib(zero_gib), "ram={ram_gib}");
        assert_eq!(set.wired_limit_bytes, gib(set_gib), "ram={ram_gib}");
        assert_invariants(zero, Some(ram));
        assert_invariants(set, Some(ram));
    }
}

#[uzu_test]
fn env_override_above_ram_is_clamped_and_overrides_sysctl() {
    let ram = 18 * GIB;
    let cfg = MemoryGovernorConfig::from_host_values(Some(ram), Some(8_192), Some(43_008));
    assert_eq!(cfg.wired_limit_bytes, gib(15.75));
    assert_invariants(cfg, Some(ram));

    // A sane env value below the clamp wins over the sysctl value.
    let cfg = MemoryGovernorConfig::from_host_values(Some(ram), Some(43_008), Some(8_192));
    assert_eq!(cfg.wired_limit_bytes, 8_192 * MIB);
}

#[uzu_test]
fn sysctl_above_ram_is_clamped() {
    let cfg = MemoryGovernorConfig::from_host_values(Some(24 * GIB), Some(1_000_000), None);
    assert_eq!(cfg.wired_limit_bytes, gib(21.0));
    assert_invariants(cfg, Some(24 * GIB));
}

#[uzu_test]
fn unknown_ram_does_not_clamp_explicit_values_but_defaults_use_48gb_fallback() {
    // Explicit sysctl / env values are used as given.
    let explicit = MemoryGovernorConfig::from_host_values(None, Some(43_008), None);
    assert_eq!(explicit, MemoryGovernorConfig::m4_pro_48gb());
    let huge_sysctl = MemoryGovernorConfig::from_host_values(None, Some(100 * 1024), None);
    assert_eq!(huge_sysctl.wired_limit_bytes, 100 * 1024 * MIB);
    let huge_env = MemoryGovernorConfig::from_host_values(None, Some(0), Some(100 * 1024));
    assert_eq!(huge_env.wired_limit_bytes, 100 * 1024 * MIB);

    // The 48 GiB fallback is only used for the sysctl=0 default derivation.
    let zero = MemoryGovernorConfig::from_host_values(None, Some(0), None);
    assert_eq!(zero.wired_limit_bytes, gib(36.0));
    assert_eq!(MemoryGovernorConfig::from_host_values(None, None, None), zero);
    assert_invariants(zero, None);
}

#[uzu_test]
fn constructor_with_unknown_ram_matches_host_values_and_does_not_clamp() {
    let ctor = MemoryGovernorConfig::with_wired_limit_bytes_for_ram(gib(100.0), None);
    let host = MemoryGovernorConfig::from_host_values(None, Some(100 * 1024), None);
    assert_eq!(ctor, host);
    assert_eq!(ctor.wired_limit_bytes, gib(100.0));
}

#[uzu_test]
fn every_warning_message_is_producible_independently() {
    let messages = [
        MemoryGovernorConfig::ram_unknown_warning(),
        MemoryGovernorConfig::wired_clamp_warning(gib(42.0), gib(15.75), 18 * GIB),
        MemoryGovernorConfig::zero_wired_warning(),
        MemoryGovernorConfig::sysctl_zero_warning(Some(18 * GIB)),
        MemoryGovernorConfig::requested_clamp_warning("UZU_WIRED_LIMIT_MB", 43_008, 18 * GIB, gib(15.75)),
    ];
    for (i, a) in messages.iter().enumerate() {
        assert!(a.starts_with("[memory] WARNING:"), "{a}");
        for b in &messages[i + 1..] {
            assert_ne!(a, b);
        }
    }
    assert!(messages[3].contains("16128") && messages[4].contains("16128 MB"));
}

#[uzu_test]
fn default_uses_host_detection_and_is_clamped_to_ram() {
    let cfg = MemoryGovernorConfig::default();
    assert_eq!(cfg, MemoryGovernorConfig::from_host_or_default());
    assert_invariants(cfg, MemoryGovernorConfig::detect_host_ram_bytes());
}

#[uzu_test]
fn with_wired_limit_bytes_for_ram_clamps_to_fraction_of_ram() {
    let cfg = MemoryGovernorConfig::with_wired_limit_bytes_for_ram(gib(42.0), Some(18 * GIB));
    assert_eq!(cfg.wired_limit_bytes, gib(15.75));
    assert_invariants(cfg, Some(18 * GIB));
    let small = MemoryGovernorConfig::with_wired_limit_bytes_for_ram(64 * MIB, Some(18 * GIB));
    assert_eq!(small.wired_limit_bytes, 64 * MIB);
}

#[uzu_test]
fn try_with_limits_validates_ordering_and_ram() {
    let ok = MemoryGovernorConfig::try_with_limits(1_000, 700, 900, None).unwrap();
    assert_eq!(ok, test_config());

    assert_eq!(
        MemoryGovernorConfig::try_with_limits(0, 0, 0, None).unwrap_err(),
        MemoryGovernorConfigError::ZeroWiredLimit
    );
    assert!(matches!(
        MemoryGovernorConfig::try_with_limits(1_000, 900, 900, None).unwrap_err(),
        MemoryGovernorConfigError::HighNotBelowCritical { .. }
    ));
    assert!(matches!(
        MemoryGovernorConfig::try_with_limits(1_000, 700, 1_001, None).unwrap_err(),
        MemoryGovernorConfigError::CriticalAboveWired { .. }
    ));
    // critical == wired is allowed.
    assert!(MemoryGovernorConfig::try_with_limits(1_000, 700, 1_000, None).is_ok());

    let ram = 18 * GIB;
    assert!(matches!(
        MemoryGovernorConfig::try_with_limits(gib(42.0), gib(38.5), gib(40.0), Some(ram)).unwrap_err(),
        MemoryGovernorConfigError::WiredAboveRam { .. }
    ));
    assert!(MemoryGovernorConfig::try_with_limits(gib(13.0), gib(11.0), gib(12.0), Some(ram)).is_ok());
}

#[uzu_test]
fn validate_flags_invalid_struct_literals() {
    let bad = MemoryGovernorConfig {
        wired_limit_bytes: 100,
        high_watermark_bytes: 90,
        critical_watermark_bytes: 80,
    };
    assert!(bad.validate(None).is_err());
    assert!(test_config().validate(None).is_ok());
}

#[uzu_test]
fn warning_text_derives_values_from_ram() {
    let text = MemoryGovernorConfig::sysctl_zero_warning(Some(48 * GIB));
    assert!(text.contains("iogpu.wired_limit_mb=43008"), "{text}");
    assert!(text.contains("42 GiB"), "{text}");
    let text = MemoryGovernorConfig::sysctl_zero_warning(Some(18 * GIB));
    assert!(text.contains("iogpu.wired_limit_mb=16128"), "{text}");
    assert!(text.contains("15.75 GiB"), "{text}");
    assert!(text.contains("13.5 GiB"), "{text}");
    assert!(!text.contains("43008") && !text.contains("42 GiB"), "{text}");
}

#[uzu_test]
fn governor_tracks_pressure_and_enforces_caps_by_role() {
    let gov = MemoryGovernor::new(test_config());

    assert_eq!(
        gov.try_reserve("qwen4-coder", ModelRole::MainCoder, 500).unwrap().commit(),
        MemoryPressureLevel::Normal
    );
    assert!(!gov.needs_compaction());

    assert_eq!(
        gov.try_reserve("lfm3-sidecar", ModelRole::Sidecar, 200).unwrap().commit(),
        MemoryPressureLevel::HighWatermark
    );
    assert!(gov.needs_compaction());

    // KvCache and Sidecar are refused above critical_watermark_bytes (900).
    let err = gov.try_reserve("qwen4-coder", ModelRole::KvCache, 201).unwrap_err();
    assert_eq!(
        err,
        MemoryGovernorError::CriticalPressureRefused {
            requested_bytes: 201,
            projected_bytes: 901,
            critical_watermark_bytes: 900,
        }
    );
    let sidecar_err = gov.try_reserve("lfm3-sidecar", ModelRole::Sidecar, 201).unwrap_err();
    assert!(matches!(sidecar_err, MemoryGovernorError::CriticalPressureRefused { .. }));

    // ScratchArena is allowed above critical watermark as long as <= wired_limit_bytes (1000).
    assert_eq!(
        gov.try_reserve("qwen4-coder", ModelRole::ScratchArena, 250).unwrap().commit(),
        MemoryPressureLevel::Critical
    );

    // Anything exceeding wired_limit_bytes (1000) is refused with WouldExceedWiredCap.
    let cap_err = gov.try_reserve("qwen4-coder", ModelRole::ScratchArena, 51).unwrap_err();
    assert_eq!(
        cap_err,
        MemoryGovernorError::WouldExceedWiredCap {
            requested_bytes: 51,
            projected_bytes: 1_001,
            wired_limit_bytes: 1_000,
        }
    );

    let snap = gov.snapshot();
    assert_eq!(snap.logical_reserved_bytes, 950);
    assert_eq!(snap.effective_used_bytes, 950);
    assert_eq!(snap.pressure, MemoryPressureLevel::Critical);
    assert_eq!(snap.per_model_bytes.get("qwen4-coder"), Some(&750));
    assert_eq!(snap.per_model_bytes.get("lfm3-sidecar"), Some(&200));
}

#[uzu_test]
fn governor_release_and_release_model_reclaim_budget() {
    let gov = MemoryGovernor::new(test_config());

    gov.try_reserve("coder", ModelRole::MainCoder, 400).unwrap().commit();
    gov.try_reserve("coder", ModelRole::KvCache, 300).unwrap().commit();
    gov.try_reserve("sidecar", ModelRole::Sidecar, 150).unwrap().commit();

    // Over-releasing one role clamps to that role's reservation and does not leak into other roles.
    gov.release("coder", ModelRole::KvCache, 999);
    let snap = gov.snapshot();
    assert_eq!(snap.logical_reserved_bytes, 550);
    assert_eq!(snap.per_model_bytes.get("coder"), Some(&400));
    assert_eq!(snap.per_model_bytes.get("sidecar"), Some(&150));
    assert_eq!(snap.pressure, MemoryPressureLevel::Normal);

    gov.release_model("sidecar");
    let snap = gov.snapshot();
    assert_eq!(snap.logical_reserved_bytes, 400);
    assert!(!snap.per_model_bytes.contains_key("sidecar"));
}

#[uzu_test]
fn governor_backend_probe_drives_effective_usage_and_rejection() {
    let gov = MemoryGovernor::new(test_config());
    let backend_bytes = Arc::new(AtomicUsize::new(800));
    let probe_ref = Arc::clone(&backend_bytes);
    gov.attach_backend_probe(Arc::new(move || Some(probe_ref.load(Ordering::Relaxed))));

    let snap = gov.snapshot();
    assert_eq!(snap.logical_reserved_bytes, 0);
    assert_eq!(snap.backend_allocated_bytes, 800);
    assert_eq!(snap.effective_used_bytes, 800);
    assert_eq!(snap.pressure, MemoryPressureLevel::HighWatermark);
    assert!(gov.needs_compaction());

    // 800 + 150 = 950 > 900 critical watermark, so KvCache is refused.
    assert!(matches!(
        gov.try_reserve("coder", ModelRole::KvCache, 150),
        Err(MemoryGovernorError::CriticalPressureRefused { .. })
    ));

    // Lower backend usage and verify reservations succeed again.
    backend_bytes.store(200, Ordering::Relaxed);
    assert_eq!(gov.try_reserve("coder", ModelRole::KvCache, 150).unwrap().commit(), MemoryPressureLevel::Normal);
}

#[uzu_test]
fn reservation_guard_drops_restore_logical_usage() {
    let gov = MemoryGovernor::new(test_config());
    let reservation = gov.try_reserve("temporary", ModelRole::MainCoder, 250).unwrap();
    assert_eq!(gov.snapshot().logical_reserved_bytes, 250);

    drop(reservation);

    assert_eq!(gov.snapshot().logical_reserved_bytes, 0);
}

#[uzu_test]
fn ane_weight_reservation_is_reflected_and_released() {
    let gov = MemoryGovernor::new(test_config());
    let reservation = gov.try_reserve("ane:lfm3", ModelRole::AneWeights, 300).unwrap();

    assert_eq!(gov.role_reserved_bytes(ModelRole::AneWeights), 300);
    assert_eq!(gov.snapshot().logical_reserved_bytes, 300);

    drop(reservation);

    assert_eq!(gov.role_reserved_bytes(ModelRole::AneWeights), 0);
    assert_eq!(gov.snapshot().logical_reserved_bytes, 0);
}

#[uzu_test]
fn arbiter_prioritizes_coder_over_try_and_blocking_sidecar() {
    let arbiter = GpuPriorityArbiter::new();
    assert_eq!(arbiter.active_coder_count(), 0);

    let sidecar_guard = arbiter.try_acquire_sidecar();
    assert!(sidecar_guard.is_some());
    drop(sidecar_guard);

    let coder1 = arbiter.acquire_coder();
    let coder2 = arbiter.acquire_coder();
    assert_eq!(arbiter.active_coder_count(), 2);
    assert!(arbiter.try_acquire_sidecar().is_none());

    let acquired = Arc::new(AtomicBool::new(false));
    let acquired_bg = Arc::clone(&acquired);
    let arbiter_bg = arbiter.clone();
    let handle = std::thread::spawn(move || {
        let _guard = arbiter_bg.acquire_sidecar_blocking();
        acquired_bg.store(true, Ordering::SeqCst);
    });

    // Wait briefly for the background thread to enter the blocking wait.
    for _ in 0..100 {
        if arbiter.waiting_sidecar_count() == 1 {
            break;
        }

        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(!acquired.load(Ordering::SeqCst));

    // Dropping one coder still leaves one active; sidecar must remain blocked.
    drop(coder1);
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(arbiter.active_coder_count(), 1);
    assert!(!acquired.load(Ordering::SeqCst));

    // Dropping the last coder wakes the waiting sidecar.
    drop(coder2);
    handle.join().expect("blocking sidecar thread panicked");
    assert!(acquired.load(Ordering::SeqCst));
    assert_eq!(arbiter.active_coder_count(), 0);
    assert_eq!(arbiter.waiting_sidecar_count(), 0);
}

#[uzu_test]
fn arbiter_tracks_concurrent_sidecar_gpu_guards() {
    let arbiter = GpuPriorityArbiter::new();
    assert_eq!(arbiter.active_sidecar_gpu_count(), 0);

    let first = arbiter.acquire_sidecar_concurrent();
    let second = arbiter.acquire_sidecar_concurrent();
    assert_eq!(arbiter.active_sidecar_gpu_count(), 2);

    drop(first);
    assert_eq!(arbiter.active_sidecar_gpu_count(), 1);

    drop(second);
    assert_eq!(arbiter.active_sidecar_gpu_count(), 0);
}

#[uzu_test]
fn arbiter_async_sidecars_wake_when_last_coder_drops() {
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let arbiter = GpuPriorityArbiter::new();
        let coder = arbiter.acquire_coder();

        let completed = Arc::new(AtomicUsize::new(0));
        let mut tasks = Vec::new();
        for _ in 0..3 {
            let arbiter_clone = arbiter.clone();
            let completed_clone = Arc::clone(&completed);
            tasks.push(tokio::spawn(async move {
                let _guard = arbiter_clone.acquire_sidecar_async().await;
                completed_clone.fetch_add(1, Ordering::SeqCst);
            }));
        }

        // Let the spawned tasks register on `Notify`.
        while arbiter.waiting_sidecar_count() < 3 {
            tokio::task::yield_now().await;
        }
        assert_eq!(completed.load(Ordering::SeqCst), 0);

        drop(coder);
        for task in tasks {
            tokio::time::timeout(Duration::from_secs(2), task)
                .await
                .expect("sidecar async wait timed out")
                .expect("sidecar task panicked");
        }
        assert_eq!(completed.load(Ordering::SeqCst), 3);
        assert_eq!(arbiter.waiting_sidecar_count(), 0);
    });
}

#[uzu_test]
fn engine_initializes_governor_and_exposes_context() {
    let cfg = test_config();
    let engine = block_on(Engine::<Cpu>::with_governor_config(cfg)).expect("cpu engine");
    assert_eq!(engine.governor().config(), cfg);
    assert_eq!(engine.current_memory_usage(), engine.context().current_memory_usage());
}

// ---- process-shared accounting ----
//
// NOTE: these tests assume serial execution (`RUST_TEST_THREADS=1`, the repo default, or
// nextest). They also serialize among themselves via `PROCESS_TEST_LOCK`, but other tests
// that create process-shared governors and hold reservations concurrently could still skew
// the observed totals.
//
// These tests mutate the process-wide reservation total, so they are serialized
// with a test-only mutex and assert on deltas against the total observed at start.

static PROCESS_TEST_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

fn process_total() -> usize {
    MemoryGovernor::new_process_shared(test_config()).snapshot().process_reserved_bytes
}

fn delta_since(base: usize) -> usize {
    let now = process_total();
    now.checked_sub(base).unwrap_or_else(|| {
        panic!(
            "process reserved total fell from {base} to {now}: another test released process-shared \
             reservations concurrently (these tests require serial execution)"
        )
    })
}

/// Config whose wired limit is `base + 1000`, so the tests behave identically
/// regardless of reservations other code holds in the process total.
fn shared_config(base: usize) -> MemoryGovernorConfig {
    MemoryGovernorConfig {
        wired_limit_bytes: base + 1_000,
        high_watermark_bytes: base + 700,
        critical_watermark_bytes: base + 900,
    }
}

#[uzu_test]
fn process_shared_governors_see_each_others_reservations() {
    let _serial = PROCESS_TEST_LOCK.lock();
    let base = process_total();
    let cfg = shared_config(base);
    let g1 = MemoryGovernor::new_process_shared(cfg);
    let g2 = MemoryGovernor::new_process_shared(cfg);

    let guard1 = g1.try_reserve("m1", ModelRole::MainCoder, 800).unwrap();
    assert_eq!(delta_since(base), 800);
    assert_eq!(g2.snapshot().logical_reserved_bytes, 0);
    assert_eq!(g2.snapshot().effective_used_bytes, base + 800);

    let err = g2.try_reserve("m2", ModelRole::MainCoder, 300).unwrap_err();
    assert!(matches!(err, MemoryGovernorError::WouldExceedWiredCap { .. }), "{err:?}");
    assert_eq!(delta_since(base), 800, "refused reserve must not change the total");

    drop(guard1);
    assert_eq!(process_total(), base);
    let guard2 = g2.try_reserve("m2", ModelRole::MainCoder, 300).unwrap();
    assert_eq!(delta_since(base), 300);
    drop(guard2);
    assert_eq!(process_total(), base);
}

#[uzu_test]
fn process_shared_release_model_and_release_decrement_process_total() {
    let _serial = PROCESS_TEST_LOCK.lock();
    let base = process_total();
    let gov = MemoryGovernor::new_process_shared(shared_config(base));
    gov.try_reserve("a", ModelRole::MainCoder, 400).unwrap().commit();
    gov.try_reserve("a", ModelRole::KvCache, 100).unwrap().commit();
    gov.try_reserve("b", ModelRole::Sidecar, 50).unwrap().commit();
    assert_eq!(delta_since(base), 550);

    gov.release("a", ModelRole::KvCache, 999);
    assert_eq!(delta_since(base), 450);
    gov.release_model("a");
    assert_eq!(delta_since(base), 50);
    gov.release_model("a");
    gov.release("zzz", ModelRole::KvCache, 10);
    assert_eq!(delta_since(base), 50);
    gov.release_model("b");
    assert_eq!(process_total(), base);
}

#[uzu_test]
fn process_shared_snapshot_pressure_uses_process_total() {
    let _serial = PROCESS_TEST_LOCK.lock();
    let base = process_total();
    let cfg = shared_config(base);
    let g1 = MemoryGovernor::new_process_shared(cfg);
    let g2 = MemoryGovernor::new_process_shared(cfg);
    let _held = g1.try_reserve("m1", ModelRole::MainCoder, 750).unwrap();
    let snap = g2.snapshot();
    assert_eq!(snap.logical_reserved_bytes, 0);
    assert_eq!(snap.process_reserved_bytes, base + 750);
    assert_eq!(snap.effective_used_bytes, base + 750);
    assert_eq!(snap.pressure, MemoryPressureLevel::HighWatermark);
    assert!(g2.needs_compaction());
}

#[uzu_test]
fn process_shared_concurrent_reserves_never_exceed_limit() {
    const THREADS_PER_GOVERNOR: usize = 8;
    const CHUNK: usize = 100;
    let _serial = PROCESS_TEST_LOCK.lock();
    let base = process_total();
    let cfg = shared_config(base);
    let governors = [MemoryGovernor::new_process_shared(cfg), MemoryGovernor::new_process_shared(cfg)];
    let barrier = Arc::new(Barrier::new(THREADS_PER_GOVERNOR * 2));
    let admitted = Arc::new(AtomicUsize::new(0));

    let handles: Vec<_> = (0..THREADS_PER_GOVERNOR * 2)
        .map(|i| {
            let gov = Arc::clone(&governors[i % 2]);
            let barrier = Arc::clone(&barrier);
            let admitted = Arc::clone(&admitted);
            std::thread::spawn(move || {
                barrier.wait();
                let mut held = Vec::new();
                for _ in 0..4 {
                    if let Ok(guard) = gov.try_reserve(&format!("m{i}"), ModelRole::MainCoder, CHUNK) {
                        admitted.fetch_add(CHUNK, Ordering::SeqCst);
                        held.push(guard);
                    }
                }
                held
            })
        })
        .collect();
    let held: Vec<_> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();

    // 64 attempts of 100 bytes against a 1000-byte budget: exactly 10 fit.
    assert_eq!(admitted.load(Ordering::SeqCst), 1_000);
    assert_eq!(held.len(), 10);
    assert_eq!(delta_since(base), 1_000);
    drop(held);
    assert_eq!(process_total(), base);
}

#[uzu_test]
fn plain_governors_remain_isolated() {
    let _serial = PROCESS_TEST_LOCK.lock();
    let base = process_total();
    let cfg = test_config();
    let g1 = MemoryGovernor::new(cfg);
    let g2 = MemoryGovernor::new(cfg);
    let _a = g1.try_reserve("m1", ModelRole::MainCoder, 800).unwrap();
    let _b = g2.try_reserve("m2", ModelRole::MainCoder, 800).unwrap();
    assert_eq!(g1.snapshot().logical_reserved_bytes, 800);
    assert_eq!(g2.snapshot().logical_reserved_bytes, 800);
    assert_eq!(process_total(), base, "plain governors must not touch the process total");
}

#[uzu_test]
fn engines_share_process_accounting() {
    let _serial = PROCESS_TEST_LOCK.lock();
    let base = process_total();
    let cfg = shared_config(base);
    let e1 = block_on(Engine::<Cpu>::with_governor_config(cfg)).expect("cpu engine 1");
    let e2 = block_on(Engine::<Cpu>::with_governor_config(cfg)).expect("cpu engine 2");
    let guard = e1.governor().try_reserve("big", ModelRole::MainCoder, 800).unwrap();
    assert_eq!(e2.governor().snapshot().process_reserved_bytes, base + 800);
    assert!(matches!(
        e2.governor().try_reserve("big2", ModelRole::MainCoder, 300),
        Err(MemoryGovernorError::WouldExceedWiredCap { .. })
    ));
    drop(guard);
    assert!(e2.governor().try_reserve("big2", ModelRole::MainCoder, 300).is_ok());
}

#[uzu_test]
fn dropping_process_shared_governor_returns_orphaned_reservations() {
    let _serial = PROCESS_TEST_LOCK.lock();
    let base = process_total();
    let gov = MemoryGovernor::new_process_shared(shared_config(base));
    gov.try_reserve("orphan", ModelRole::MainCoder, 300).unwrap().commit();
    assert_eq!(delta_since(base), 300);
    drop(gov);
    assert_eq!(process_total(), base);

    // Isolated governors never touch the process total, including on drop.
    let plain = MemoryGovernor::new(test_config());
    plain.try_reserve("orphan", ModelRole::MainCoder, 300).unwrap().commit();
    drop(plain);
    assert_eq!(process_total(), base);
}

#[uzu_test]
fn process_shared_admission_uses_max_of_process_total_and_probe() {
    let _serial = PROCESS_TEST_LOCK.lock();
    let base = process_total();
    let cfg = shared_config(base);
    let probe_bytes = Arc::new(AtomicUsize::new(0));

    let gov = MemoryGovernor::new_process_shared(cfg);
    let probe_ref = Arc::clone(&probe_bytes);
    gov.attach_backend_probe(Arc::new(move || Some(probe_ref.load(Ordering::Relaxed))));
    let other = MemoryGovernor::new_process_shared(cfg);

    // Case A: probe (base + 800) is larger than the process total (base + 100).
    let _held = other.try_reserve("other", ModelRole::MainCoder, 100).unwrap();
    probe_bytes.store(base + 800, Ordering::Relaxed);
    assert_eq!(gov.snapshot().effective_used_bytes, base + 800);
    assert!(matches!(
        gov.try_reserve("a", ModelRole::MainCoder, 300),
        Err(MemoryGovernorError::WouldExceedWiredCap { projected_bytes, .. }) if projected_bytes == base + 1_100
    ));
    drop(gov.try_reserve("a", ModelRole::MainCoder, 200).expect("800 + 200 fits exactly"));

    // Case B: process total (base + 800) is larger than the probe (base + 100).
    let _more = other.try_reserve("other2", ModelRole::MainCoder, 700).unwrap();
    probe_bytes.store(base + 100, Ordering::Relaxed);
    assert_eq!(gov.snapshot().effective_used_bytes, base + 800);
    assert!(matches!(
        gov.try_reserve("b", ModelRole::MainCoder, 300),
        Err(MemoryGovernorError::WouldExceedWiredCap { projected_bytes, .. }) if projected_bytes == base + 1_100
    ));
    drop(gov.try_reserve("b", ModelRole::MainCoder, 200).expect("800 + 200 fits exactly"));
}

#[uzu_test]
fn per_engine_env_value_parsing() {
    use super::per_engine_governor_from_env_value as parse;
    assert!(!parse(None));
    assert!(!parse(Some("")));
    assert!(!parse(Some("0")));
    assert!(!parse(Some("false")));
    assert!(!parse(Some("yes")));
    assert!(parse(Some("1")));
    assert!(parse(Some("true")));
    assert!(parse(Some(" TRUE ")));
}

#[uzu_test]
fn sidecar_routing_counters_start_at_zero_and_increment_independently() {
    let arbiter = GpuPriorityArbiter::new();
    assert_eq!(arbiter.sidecar_prefills_on_ane(), 0);
    assert_eq!(arbiter.sidecar_prefills_on_metal_by_routing(), 0);
    arbiter.record_sidecar_prefill_on_ane();
    arbiter.record_sidecar_prefill_on_ane();
    arbiter.record_sidecar_prefill_on_metal_by_routing();
    assert_eq!(arbiter.sidecar_prefills_on_ane(), 2);
    assert_eq!(arbiter.sidecar_prefills_on_metal_by_routing(), 1);
    // Clones share the same counters.
    assert_eq!(arbiter.clone().sidecar_prefills_on_ane(), 2);
}
