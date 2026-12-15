#[cfg(backend = "metal")]
use std::{cell::OnceCell, sync::Arc};

#[cfg(backend = "metal")]
use futures::executor::block_on;

#[cfg(backend = "metal")]
use crate::backends::{
    common::{Backend, Context},
    metal::Metal,
};

#[cfg(backend = "metal")]
pub fn shared_metal_context() -> Arc<<Metal as Backend>::Context> {
    thread_local! {
        static CTX: OnceCell<Arc<<Metal as Backend>::Context>> = const { OnceCell::new() };
    }
    CTX.with(|cell| cell.get_or_init(|| block_on(<Metal as Backend>::Context::new()).expect("Metal context")).clone())
}

/// Serializes tests that load real model weights or take real speed/bandwidth measurements within this process,
/// so they do not overlap each other (shared by `real_weights_smoke_test` and the logits golden test).
/// The harness additionally runs those tests after the parallel batch (see `harness::is_heavy_test_name`).
pub static GPU_MEM_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn type_short_name<T>() -> &'static str {
    std::any::type_name::<T>().rsplit("::").next().unwrap()
}
