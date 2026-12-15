use std::sync::Arc;

use uzu_engine_macros::uzu_test;

use super::{MoeLayerShape, MoeLoadTransientReservation, max_transient_bytes, moe_load_reserve_enabled_from_env_value};
use crate::engine::governor::{MemoryGovernor, MemoryGovernorConfig, MemoryGovernorError, ModelRole};

fn shape(
    model_dim: u32,
    hidden_dim: u32,
    routed: u32,
    shared: u32,
) -> MoeLayerShape {
    MoeLayerShape {
        model_dim,
        hidden_dim,
        num_routed_experts: routed,
        num_shared_experts: shared,
    }
}

fn config(limit: usize) -> MemoryGovernorConfig {
    MemoryGovernorConfig {
        wired_limit_bytes: limit,
        high_watermark_bytes: limit * 7 / 10,
        critical_watermark_bytes: limit * 9 / 10,
    }
}

#[uzu_test]
fn layer_transient_counts_router_and_packed_expert_weights() {
    // router 2*E*model + up N*hidden*model + down N*model*hidden/2, with N = routed + shared.
    let s = shape(2048, 512, 256, 1);
    let router = 2 * 256 * 2048;
    let experts = 257 * 512 * 2048 + 257 * 2048 * 512 / 2;
    assert_eq!(s.repack_transient_bytes(true), router + experts);
    // 1.5 * N * hidden * model: the dominant term.
    assert_eq!(experts, 257 * 512 * 2048 * 3 / 2);
}

#[uzu_test]
fn layer_transient_without_expert_repack_is_router_only() {
    // M4 (no MXU): only the router copy, 2 * E * model_dim BF16.
    let s = shape(2048, 512, 256, 1);
    assert_eq!(s.repack_transient_bytes(false), 2 * 256 * 2048);
    assert_eq!(s.repack_transient_bytes(false), 1 << 20);
    assert!(s.repack_transient_bytes(false) < s.repack_transient_bytes(true));
}

#[uzu_test]
fn layer_transient_has_no_u32_overflow() {
    let s = shape(u32::MAX, u32::MAX, u32::MAX, u32::MAX);
    assert!(s.repack_transient_bytes(true) > u32::MAX as usize);
    assert!(s.repack_transient_bytes(false) > u32::MAX as usize);
}

#[uzu_test]
fn max_transient_is_largest_layer_not_the_sum() {
    let small = shape(256, 64, 8, 0);
    let big = shape(2048, 512, 256, 1);
    let shapes = [small, big, small];
    for repacks in [true, false] {
        assert_eq!(max_transient_bytes(&shapes, repacks), big.repack_transient_bytes(repacks));
        assert!(
            max_transient_bytes(&shapes, repacks)
                < shapes.iter().map(|s| s.repack_transient_bytes(repacks)).sum::<usize>()
        );
        assert_eq!(max_transient_bytes(&[], repacks), 0);
    }
}

fn exercise_reservation(governor: &Arc<MemoryGovernor>) {
    let before = governor.role_reserved_bytes(ModelRole::ScratchArena);
    {
        let held = MoeLoadTransientReservation::reserve_bytes(governor, "m", 400).unwrap();
        assert!(held.is_held());
        assert_eq!(held.bytes(), 400);
        assert_eq!(governor.role_reserved_bytes(ModelRole::ScratchArena), before + 400);
        assert_eq!(governor.snapshot().logical_reserved_bytes, before + 400);
    }
    assert_eq!(governor.role_reserved_bytes(ModelRole::ScratchArena), before);
    assert_eq!(governor.snapshot().logical_reserved_bytes, before);
}

#[uzu_test]
fn reservation_is_held_in_scope_and_released_after() {
    exercise_reservation(&MemoryGovernor::new(config(1_000)));
}

#[uzu_test]
fn reservation_works_with_process_shared_governor() {
    let a = MemoryGovernor::new_process_shared(config(10_000_000_000_000));
    exercise_reservation(&a);
}

#[uzu_test]
fn reservation_is_released_on_error_path() {
    let governor = MemoryGovernor::new(config(1_000));
    let result: Result<(), &str> = (|| {
        let _held = MoeLoadTransientReservation::reserve_bytes(&governor, "m", 400).unwrap();
        assert_eq!(governor.snapshot().logical_reserved_bytes, 400);
        Err("decoder construction failed")
    })();
    assert!(result.is_err());
    assert_eq!(governor.snapshot().logical_reserved_bytes, 0);
}

#[uzu_test]
fn held_reservation_blocks_a_concurrent_load_that_would_oversubscribe() {
    let governor = MemoryGovernor::new(config(1_000));
    let held = MoeLoadTransientReservation::reserve_bytes(&governor, "main", 600).unwrap();
    // The sidecar's weights fit alone (500 < 1000) but not next to the transient.
    let refused = governor.try_reserve("sidecar", ModelRole::Sidecar, 500).unwrap_err();
    assert!(matches!(refused, MemoryGovernorError::WouldExceedWiredCap { .. }), "{refused:?}");
    drop(held);
    governor.try_reserve("sidecar", ModelRole::Sidecar, 500).unwrap();
}

#[uzu_test]
fn insufficient_memory_returns_governor_error_and_holds_nothing() {
    let governor = MemoryGovernor::new(config(1_000));
    let err = MoeLoadTransientReservation::reserve_bytes(&governor, "m", 2_000).unwrap_err();
    assert!(matches!(err, MemoryGovernorError::WouldExceedWiredCap { .. }), "{err:?}");
    assert_eq!(governor.snapshot().logical_reserved_bytes, 0);
}

#[uzu_test]
fn zero_bytes_holds_nothing() {
    let governor = MemoryGovernor::new(config(1_000));
    let held = MoeLoadTransientReservation::reserve_bytes(&governor, "dense", 0).unwrap();
    assert!(!held.is_held());
    assert_eq!(governor.snapshot().logical_reserved_bytes, 0);
}

#[uzu_test]
fn kill_switch_value_parsing() {
    let on = moe_load_reserve_enabled_from_env_value;
    assert!(on(None));
    assert!(on(Some("1")));
    assert!(on(Some("")));
    assert!(on(Some("true")));
    assert!(!on(Some("0")));
    assert!(!on(Some(" 0 ")));
}
