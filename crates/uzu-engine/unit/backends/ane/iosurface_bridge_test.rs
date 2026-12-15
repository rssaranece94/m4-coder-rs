use std::panic::{AssertUnwindSafe, catch_unwind};

use uzu_engine_macros::uzu_test;

use half::{bf16, f16};

use super::{AneError, iosurface_bridge::AneIoSurface};

#[uzu_test]
fn wp6_iosurface_minimum_and_sequence_bounds() {
    let surface = AneIoSurface::new(64).expect("create IOSurface");
    assert!(surface.byte_len() >= 49_152);
    assert!(surface.alloc_size() >= 49_152);

    let rejected = catch_unwind(AssertUnwindSafe(|| {
        let _ = surface.write_from_row_major_f32_token_scaled(&[], 0, 2, 1, &[]);
    }));
    assert!(rejected.is_err(), "active_seq > bucket_seq must be rejected");
}

#[uzu_test]
fn panicking_write_closure_leaves_surface_unlocked() {
    let surface = AneIoSurface::new(64).expect("create IOSurface");
    assert_eq!(surface.lock_depth(), 0);
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _ = surface.write_f16(|_| panic!("closure panics while the surface is locked"));
    }));
    assert!(result.is_err());
    assert_eq!(surface.lock_depth(), 0, "guard must unlock during unwind");
    // The surface stays usable (and the access lock is not wedged) afterwards.
    surface.write_f16(|dst| dst[0] = f16::from_f32(1.5)).expect("write after panic");
    assert_eq!(surface.read_f16(|src| src[0].to_f32()).expect("read after panic"), 1.5);
    assert_eq!(surface.lock_depth(), 0);
}

#[uzu_test]
fn write_from_row_major_f32_rejects_fp16_saturation_and_nan() {
    let surface = AneIoSurface::new_fp16_channel_first(8, 8).expect("create IOSurface");
    let mut src = vec![1.0f32; 8 * 8];
    surface.write_from_row_major_f32(&src, 8, 8, 8).expect("finite input");
    src[3] = 70_000.0; // > f16::MAX saturates to +inf
    assert!(matches!(surface.write_from_row_major_f32(&src, 8, 8, 8), Err(AneError::NonFinite { .. })));
    src[3] = f32::NAN;
    assert!(matches!(surface.write_from_row_major_f32(&src, 8, 8, 8), Err(AneError::NonFinite { .. })));
    src[3] = 1.0;
    let scales = [1.0f32; 8];
    src[5] = 1.0e6;
    assert!(matches!(
        surface.write_from_row_major_f32_token_scaled(&src, 8, 8, 8, &scales),
        Err(AneError::NonFinite { .. })
    ));
}

#[uzu_test]
fn reads_reject_non_finite_ane_output() {
    let surface = AneIoSurface::new_fp16_channel_first(8, 8).expect("create IOSurface");
    surface.write_f16(|dst| dst.fill(f16::from_f32(2.0))).unwrap();
    let mut out = vec![0.0f32; 64];
    surface.read_to_row_major_f32(&mut out, 8, 8, 8).expect("finite read");
    assert!(out.iter().all(|&v| v == 2.0));
    surface.write_f16(|dst| dst[9] = f16::NAN).unwrap();
    assert!(matches!(surface.read_to_row_major_f32(&mut out, 8, 8, 8), Err(AneError::NonFinite { .. })));
    surface.write_f16(|dst| dst[9] = f16::INFINITY).unwrap();
    let mut bf = vec![bf16::ZERO; 64];
    assert!(matches!(surface.read_to_row_major_bf16(&mut bf, 8, 8, 8), Err(AneError::NonFinite { .. })));
    let scales = [1.0f32; 8];
    assert!(matches!(
        surface.read_to_row_major_f32_token_scaled(&mut out, 8, 8, 8, &scales),
        Err(AneError::NonFinite { .. })
    ));
}

#[uzu_test]
fn concurrent_writers_are_serialized() {
    let surface = std::sync::Arc::new(AneIoSurface::new(64).expect("create IOSurface"));
    let handles: Vec<_> = (0..8u16)
        .map(|id| {
            let surface = surface.clone();
            std::thread::spawn(move || {
                for _ in 0..200 {
                    surface
                        .write_f16(|dst| {
                            let v = f16::from_f32(f32::from(id));
                            dst[0] = v;
                            std::thread::yield_now();
                            dst[1] = v;
                            assert_eq!(dst[0], dst[1], "torn write: another writer interleaved");
                        })
                        .unwrap();
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
