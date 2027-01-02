//! Unified radix prefix cache and two-tier async DeltaNet/recurrent checkpoint manager.
//!
//! Combines a content-hashed compressed radix prefix tree ([`UnifiedRadixCache`]) for
//! hybrid Attention + DeltaNet/ShortConv prefix sharing with a two-tier wired GPU / pageable
//! host checkpoint pool ([`TieredCheckpointManager`]).

pub mod checkpoints;
pub mod disk;
pub mod session;
pub mod tree;

pub use checkpoints::{
    CheckpointError, CheckpointGpuBuffers, CheckpointLayerSpec, CheckpointManagerStats, CheckpointTier,
    DEFAULT_GOVERNOR_MODEL_ID, DEFAULT_HOT_GPU_SLOTS, DEFAULT_MAX_RADIX_NODES, DEFAULT_STAGING_RING_SLOTS,
    DEFAULT_TIER2_CHECKPOINT_MAX_BYTES, HotCheckpointLease, TIER2_CHECKPOINT_MAX_MB_ENV, TieredCheckpointConfig,
    TieredCheckpointManager, buffers_as_refs, parse_tier2_max_mb,
};
pub use session::{
    CompactionReport, HybridCheckpointRecord, HybridPrefixCoordinator, PrefixResumePlan,
    build_session_state_compaction_prompt,
};
pub use tree::{
    CheckpointAnchorKind, CheckpointId, DEFAULT_RADIX_BLOCK_TOKENS, RadixCacheStats, RadixMatch, RadixNode,
    RadixNodeId, UnifiedRadixCache,
};

/// Minimum periodic checkpoint interval in tokens (`8192`).
pub const MIN_PERIODIC_CHECKPOINT_INTERVAL: usize = 8_192;

/// Maximum periodic checkpoint interval in tokens (`16384`).
pub const MAX_PERIODIC_CHECKPOINT_INTERVAL: usize = 16_384;

/// Default token boundary for auto-anchoring `C0` (`512`).
pub const DEFAULT_ANCHOR_C0_TOKENS: usize = 512;

/// Policy governing automatic `C0` anchoring, periodic checkpoint spacing (`8192..=16384`),
/// and branch-junction detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointPolicy {
    /// Token interval between periodic checkpoints, clamped to `8192..=16384`.
    pub periodic_interval_tokens: usize,
    /// Whether to automatically pin an initial `C0` anchor (`PinnedAnchorC0`).
    pub auto_anchor_c0: bool,
    /// Minimum prefix token length at which `C0` is anchored when `auto_anchor_c0` is enabled.
    pub anchor_c0_tokens: usize,
    /// Whether to mark diverging/retry points as `BranchJunction`.
    pub detect_branches: bool,
}

impl Default for CheckpointPolicy {
    fn default() -> Self {
        Self {
            periodic_interval_tokens: MIN_PERIODIC_CHECKPOINT_INTERVAL,
            auto_anchor_c0: true,
            anchor_c0_tokens: DEFAULT_ANCHOR_C0_TOKENS,
            detect_branches: true,
        }
    }
}

impl CheckpointPolicy {
    /// Creates a [`CheckpointPolicy`] with `periodic_interval_tokens` clamped into `8192..=16384`.
    pub fn with_periodic_interval(periodic_interval_tokens: usize) -> Self {
        Self {
            periodic_interval_tokens: periodic_interval_tokens
                .clamp(MIN_PERIODIC_CHECKPOINT_INTERVAL, MAX_PERIODIC_CHECKPOINT_INTERVAL),
            ..Self::default()
        }
    }

    /// Returns `true` when `current_tokens` has advanced by at least `periodic_interval_tokens`
    /// past `last_checkpoint_tokens`.
    pub fn should_capture_periodic(
        &self,
        last_checkpoint_tokens: usize,
        current_tokens: usize,
    ) -> bool {
        current_tokens.saturating_sub(last_checkpoint_tokens) >= self.periodic_interval_tokens
    }

    /// Determines the anchor classification for a checkpoint captured at `current_tokens`.
    pub fn classify_checkpoint(
        &self,
        has_c0: bool,
        last_checkpoint_tokens: usize,
        current_tokens: usize,
        is_branch: bool,
    ) -> Option<CheckpointAnchorKind> {
        if self.auto_anchor_c0 && !has_c0 && current_tokens >= self.anchor_c0_tokens {
            Some(CheckpointAnchorKind::PinnedAnchorC0)
        } else if self.detect_branches && is_branch {
            Some(CheckpointAnchorKind::BranchJunction)
        } else if self.should_capture_periodic(last_checkpoint_tokens, current_tokens) {
            Some(CheckpointAnchorKind::PeriodicBoundary)
        } else {
            None
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../../unit/engine/radix_cache_test.rs"]
mod tests;
