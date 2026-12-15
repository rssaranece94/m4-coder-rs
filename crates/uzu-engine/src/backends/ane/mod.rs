//! Isolated dynamic Apple Neural Engine (ANE) backend for LFM3 batched prompt prefill (`B >= 32`).
//!
//! Strict scope invariants:
//! - Never routes Qwen4 MoE or single-token (`B = 1`) decode to ANE.
//! - Dynamically resolves `/System/Library/PrivateFrameworks/AppleNeuralEngine.framework` via
//!   `dlopen` + `objc2` runtime classes (zero link-time private framework dependency).
//! - Automatically falls back to Metal if ANE symbols are unavailable, compilation fails, or
//!   sequence length is below `ANE_PREFILL_MIN_BATCH`.

#[cfg(all(feature = "ane", target_os = "macos"))]
pub mod iosurface_bridge;
#[cfg(all(feature = "ane", target_os = "macos"))]
pub mod lfm3_prefill;
#[cfg(all(feature = "ane", target_os = "macos"))]
pub mod orion_compiler;
#[cfg(all(feature = "ane", target_os = "macos"))]
pub mod runtime;

/// Minimum batch size routed to the ANE coprocessor (strictly `B >= 32`).
pub const ANE_PREFILL_MIN_BATCH: u32 = 32;

/// Bucketed Orion MIL sequence lengths compiled once per template (`S in {64, 256, 512}`).
pub const ANE_SEQ_BUCKETS: [u32; 3] = [64, 256, 512];

#[cfg(all(test, feature = "ane", target_os = "macos"))]
#[path = "../../../unit/backends/ane/iosurface_bridge_test.rs"]
mod tests;

#[derive(Debug, thiserror::Error)]
pub enum AneError {
    #[error("ANE unavailable: {0}")]
    Unavailable(&'static str),
    #[error("ANE IOSurface allocation failed ({bytes} bytes)")]
    IoSurfaceAllocationFailed {
        bytes: usize,
    },
    #[error("ANE MIL compilation failed: {0}")]
    CompileFailed(String),
    #[error("ANE model load failed: {0}")]
    LoadFailed(String),
    #[error("ANE evaluation failed: {0}")]
    EvalFailed(String),
    #[error("ANE weight/tensor shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("ANE I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[cfg(all(feature = "ane", target_os = "macos"))]
pub use lfm3_prefill::{AneLfm3Coprocessor, AneLfm3LayerPrefillState, AneLfm3LayerWeights, AneLfm3PrefillOutput};
#[cfg(all(feature = "ane", target_os = "macos"))]
pub use runtime::{AneDeviceInfo, device_info, is_available};

/// Checks if the dynamic ANE backend is compiled in and available on this host.
#[cfg(not(all(feature = "ane", target_os = "macos")))]
pub fn is_available() -> bool {
    false
}
