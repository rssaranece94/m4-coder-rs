use std::panic::{AssertUnwindSafe, catch_unwind};

use uzu_engine_macros::uzu_test;

use super::iosurface_bridge::AneIoSurface;

#[uzu_test]
fn wp6_iosurface_minimum_and_sequence_bounds() {
    let surface = AneIoSurface::new(64).expect("create IOSurface");
    assert!(surface.byte_len() >= 49_152);
    assert!(surface.alloc_size() >= 49_152);

    let rejected = catch_unwind(AssertUnwindSafe(|| {
        surface.write_from_row_major_f32_token_scaled(&[], 0, 2, 1, &[]);
    }));
    assert!(rejected.is_err(), "active_seq > bucket_seq must be rejected");
}
