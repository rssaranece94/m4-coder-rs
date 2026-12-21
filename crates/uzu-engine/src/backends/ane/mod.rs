//! Isolated dynamic Apple Neural Engine (ANE) backend for LFM3 batched prompt prefill (`B >= 32`).
//!
//! Strict scope invariants:
//! - Never routes Qwen4 MoE or single-token (`B = 1`) decode to ANE.
//! - Dynamically resolves `/System/Library/PrivateFrameworks/AppleNeuralEngine.framework` via
//!   `dlopen` + `objc2` runtime classes (zero link-time private framework dependency).
//! - Automatically falls back to Metal if ANE symbols are unavailable, compilation fails, or
//!   sequence length is below `ANE_PREFILL_MIN_BATCH`.

#[cfg(all(feature = "ane", target_os = "macos"))]
pub(crate) mod accelerate;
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

/// Default maximum prompt length routed to the ANE prefill path (inclusive): the Metal attention suffix
/// capacity. Up to this length the ANE -> Metal K/V import is a single range. Longer prompts use the
/// multi-range import (`ane_import_ranges`), which has no end-to-end GPU parity test on hardware, and ANE
/// prefill (with CPU GQA) is also much slower than Metal at long lengths (user-reported on M4 Pro, 2026-12-15: ~388 tok/s for a
/// 3,345-token ANE prefill vs ~1906 tok/s for a 4,920-token Metal prefill).
/// Prompts above the limit are rejected before any ANE work and the caller falls back to Metal.
/// Override with `UZU_ANE_PREFILL_MAX_TOKENS`.
pub const ANE_PREFILL_MAX_TOKENS: u32 = crate::encodable_block::mixer::attention::ATTENTION_SUFFIX_CAPACITY;

/// Environment variable overriding [`ANE_PREFILL_MAX_TOKENS`].
pub const ANE_PREFILL_MAX_TOKENS_ENV: &str = "UZU_ANE_PREFILL_MAX_TOKENS";

/// Pure parser for the `UZU_ANE_PREFILL_MAX_TOKENS` override. Returns the effective limit plus an optional
/// warning to print once. Unset/blank uses the default silently; unparsable or zero values fall back to the
/// default with a warning; values above the default are honoured with a warning.
pub fn parse_prefill_max_tokens(raw: Option<&str>) -> (u32, Option<String>) {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (ANE_PREFILL_MAX_TOKENS, None);
    };
    match raw.parse::<u32>() {
        Ok(0) | Err(_) => (
            ANE_PREFILL_MAX_TOKENS,
            Some(format!(
                "[ane] ignoring invalid {ANE_PREFILL_MAX_TOKENS_ENV}={raw:?}; using {ANE_PREFILL_MAX_TOKENS}"
            )),
        ),
        Ok(v) if v > ANE_PREFILL_MAX_TOKENS => (
            v,
            Some(format!(
                "[ane] {ANE_PREFILL_MAX_TOKENS_ENV}={v} exceeds the default {ANE_PREFILL_MAX_TOKENS}; multi-range \
                 ANE->Metal K/V import is not parity-verified on hardware and ANE prefill is slower than Metal at \
                 long lengths"
            )),
        ),
        Ok(v) => (v, None),
    }
}

/// Effective ANE prefill token limit (env override parsed once per process; any warning printed once).
pub fn prefill_max_tokens() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let (limit, warning) = parse_prefill_max_tokens(std::env::var(ANE_PREFILL_MAX_TOKENS_ENV).ok().as_deref());
        if let Some(warning) = warning {
            eprintln!("{warning}");
        }
        limit
    })
}

/// Rejects prompts longer than `max` tokens before any ANE work happens.
pub fn check_prefill_len(
    tokens: usize,
    max: u32,
) -> Result<(), AneError> {
    if tokens > max as usize {
        return Err(AneError::PromptTooLong(format!(
            "prompt has {tokens} tokens, above the ANE prefill limit of {max}"
        )));
    }
    Ok(())
}

/// Bucketed Orion MIL sequence lengths compiled once per template (`S in {64, 256, 512}`).
pub const ANE_SEQ_BUCKETS: [u32; 3] = [64, 256, 512];
#[cfg(any(test, target_os = "macos"))]
#[allow(dead_code)]
pub(crate) const ANE_COMPILE_WARNING_COUNT: usize = 100;
#[cfg(any(test, target_os = "macos"))]
#[allow(dead_code)]
pub(crate) const ANE_COMPILE_SAFETY_CAP: usize = 115;

#[cfg(any(test, target_os = "macos"))]
#[allow(dead_code)]
pub(crate) fn validate_compile_budget(current_count: usize) -> Result<(), AneError> {
    if current_count >= ANE_COMPILE_SAFETY_CAP {
        return Err(AneError::CompileBudgetExceeded(format!(
            "refusing compile {}/{}; Apple ANE has an approximately 119-compilation process limit",
            current_count + 1,
            ANE_COMPILE_SAFETY_CAP
        )));
    }
    if current_count >= ANE_COMPILE_WARNING_COUNT {
        eprintln!(
            "[ane] compile budget warning: {} of {} safety-cap compiles used",
            current_count + 1,
            ANE_COMPILE_SAFETY_CAP
        );
    }
    Ok(())
}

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
    #[error("ANE compile budget exceeded: {0}")]
    CompileBudgetExceeded(String),
    #[error("ANE model load failed: {0}")]
    LoadFailed(String),
    #[error("ANE evaluation failed: {0}")]
    EvalFailed(String),
    #[error("ANE weight/tensor shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("ANE I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ANE produced or was given a non-finite value at stage `{stage}`")]
    NonFinite {
        stage: &'static str,
    },
    #[error("ANE IOSurface lock failed: {0}")]
    IoSurfaceLockFailed(String),
    #[error("ANE prefill panicked: {0}")]
    Panicked(String),
    #[error("ANE prefill rejected: {0}")]
    PromptTooLong(String),
}

#[cfg(all(feature = "ane", target_os = "macos"))]
pub use lfm3_prefill::{
    AneLfm3Coprocessor, AneLfm3LayerPrefillState, AneLfm3LayerWeights, AneLfm3PrefillOutput, AnePrefillTimings,
};
#[cfg(all(feature = "ane", target_os = "macos"))]
pub use runtime::{AneDeviceInfo, device_info, is_available};

/// Checks if the dynamic ANE backend is compiled in and available on this host.
#[cfg(not(all(feature = "ane", target_os = "macos")))]
pub fn is_available() -> bool {
    false
}

#[cfg(test)]
mod compile_budget_tests {
    use super::{ANE_COMPILE_SAFETY_CAP, validate_compile_budget};

    #[uzu_engine_macros::uzu_test]
    fn prefill_limit_check_rejects_only_above_max() {
        assert!(
            super::check_prefill_len(super::ANE_PREFILL_MAX_TOKENS as usize, super::ANE_PREFILL_MAX_TOKENS).is_ok()
        );
        assert!(super::check_prefill_len(0, 4096).is_ok());
        assert!(super::check_prefill_len(4096, super::ANE_PREFILL_MAX_TOKENS).is_ok(), "4096 is inclusive");
        let err = super::check_prefill_len(4097, super::ANE_PREFILL_MAX_TOKENS).unwrap_err().to_string();
        assert!(err.contains("prompt has 4097 tokens, above the ANE prefill limit of 4096"), "{err}");
    }

    #[uzu_engine_macros::uzu_test]
    fn prefill_limit_env_parsing() {
        use super::{ANE_PREFILL_MAX_TOKENS as D, parse_prefill_max_tokens as p};
        assert_eq!(D, 4096);
        assert_eq!(D, crate::encodable_block::mixer::attention::ATTENTION_SUFFIX_CAPACITY);
        assert_eq!(p(None), (D, None));
        assert_eq!(p(Some("  ")), (D, None));
        assert_eq!(p(Some("1024")), (1024, None));
        assert_eq!(p(Some(" 4096 ")), (D, None));
        let (v, w) = p(Some("8192"));
        assert_eq!(v, 8192);
        assert!(w.unwrap().contains("not parity-verified"));
        for bad in ["abc", "0", "-5", "1.5"] {
            let (v, w) = p(Some(bad));
            assert_eq!(v, D, "{bad}");
            assert!(w.unwrap().contains("invalid"), "{bad}");
        }
    }

    #[uzu_engine_macros::uzu_test]
    fn compile_budget_rejects_compiles_above_safety_cap() {
        assert!(validate_compile_budget(ANE_COMPILE_SAFETY_CAP - 1).is_ok());
        assert!(validate_compile_budget(ANE_COMPILE_SAFETY_CAP).is_err());
    }
}
