use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use super::{
    GpuPriorityArbiter, MemoryGovernor, MemoryGovernorConfig, MemoryGovernorError, MemoryPressureLevel, ModelRole,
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

#[uzu_test]
fn host_config_uses_conservative_limit_when_sysctl_is_zero() {
    let cfg = MemoryGovernorConfig::from_iogpu_wired_limit_mb(0);
    assert_eq!(cfg.wired_limit_bytes, 35 * 1024 * 1024 * 1024 + 1024 * 1024 * 1024 / 2);
    assert_eq!(cfg.high_watermark_bytes, (cfg.wired_limit_bytes as u128 * 11 / 12) as usize);
    assert_eq!(cfg.critical_watermark_bytes, (cfg.wired_limit_bytes as u128 * 20 / 21) as usize);
}

#[uzu_test]
fn host_config_uses_explicit_sysctl_limit() {
    let cfg = MemoryGovernorConfig::from_iogpu_wired_limit_mb(43_008);
    assert_eq!(cfg.wired_limit_bytes, 42 * 1024 * 1024 * 1024);
    assert_eq!(cfg.high_watermark_bytes, 41_339_060_224);
    assert_eq!(cfg.critical_watermark_bytes, 42_949_672_960);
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
