use std::sync::Arc;

use parking_lot::Mutex;
use shoji::traits::State as LlmInstanceState;
use shoji::traits::backend::{SessionCompactionReport, SessionControl, SessionRewindReport};
use uzu_engine::{
    backends::Backend,
    engine::{
        language_model::state::LanguageModelState,
        radix_cache::{HybridPrefixCoordinator, PrefixResumePlan},
    },
};

pub struct UzuChatTokenBackendInstanceState<B: Backend> {
    pub value: Mutex<LanguageModelState<B>>,
    pub coordinator: HybridPrefixCoordinator<B>,
    pub context: Arc<B::Context>,
    pub sampling_seed: u64,
    ane_lfm3_enabled: bool,
}

impl<B: Backend> UzuChatTokenBackendInstanceState<B> {
    pub fn new(
        value: LanguageModelState<B>,
        coordinator: HybridPrefixCoordinator<B>,
        context: Arc<B::Context>,
        sampling_seed: u64,
    ) -> Self {
        Self {
            value: Mutex::new(value),
            coordinator,
            context,
            sampling_seed,
            ane_lfm3_enabled: false,
        }
    }

    pub fn with_ane_lfm3(
        mut self,
        enabled: bool,
    ) -> Self {
        self.ane_lfm3_enabled = enabled;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RewindDecision {
    ResetToZero,
    Reuse {
        replay_start: usize,
        mark_branch_pending: bool,
    },
}

/// Returns true when reusing a tiny cached prefix would force an otherwise ANE-eligible LFM3
/// prompt onto Metal (because `try_ane_lfm3_prefill` requires `context_length == 0`).
pub(crate) fn should_reset_tiny_prefix_for_ane(
    ane_lfm3_enabled: bool,
    matched_prefix: usize,
    full_prompt_len: usize,
    ane_min_batch: usize,
    ane_max_tokens: usize,
) -> bool {
    ane_lfm3_enabled
        && matched_prefix > 0
        && matched_prefix < ane_min_batch
        && full_prompt_len >= ane_min_batch
        && full_prompt_len <= ane_max_tokens
}

fn resolve_rewind_decision(
    ane_lfm3_enabled: bool,
    ane_bounds: Option<(usize, usize)>,
    target_len: usize,
    plan: PrefixResumePlan,
    remaining_context: usize,
) -> Result<RewindDecision, String> {
    let prefix_for_ane = if plan.restored_checkpoint_len > 0 {
        plan.restored_checkpoint_len
    } else {
        plan.matched_tokens
    };
    if let Some((ane_min_batch, ane_max_tokens)) = ane_bounds
        && should_reset_tiny_prefix_for_ane(ane_lfm3_enabled, prefix_for_ane, target_len, ane_min_batch, ane_max_tokens)
    {
        return Ok(RewindDecision::ResetToZero);
    }

    if plan.restored_checkpoint_len == 0 {
        if plan.matched_tokens < remaining_context {
            return Err("no checkpoint exists before the changed prefix".to_string());
        }
        Ok(RewindDecision::Reuse {
            replay_start: remaining_context,
            mark_branch_pending: false,
        })
    } else {
        Ok(RewindDecision::Reuse {
            replay_start: plan.replay_start,
            mark_branch_pending: plan.matched_tokens > plan.restored_checkpoint_len,
        })
    }
}

fn ane_prefill_bounds() -> Option<(usize, usize)> {
    #[cfg(all(feature = "ane", target_os = "macos"))]
    {
        Some((
            uzu_engine::backends::ane::ANE_PREFILL_MIN_BATCH as usize,
            uzu_engine::backends::ane::prefill_max_tokens() as usize,
        ))
    }
    #[cfg(not(all(feature = "ane", target_os = "macos")))]
    {
        None
    }
}

impl<B: Backend> SessionControl for UzuChatTokenBackendInstanceState<B> {
    fn current_token_count(&self) -> usize {
        self.value.lock().transformer_state().context_length() as usize
    }

    fn compact_to_anchor_c0(&mut self) -> Result<SessionCompactionReport, String> {
        let value = self.value.get_mut();
        let (_, report) = self
            .coordinator
            .compact_language_model_to_anchor_c0(value, self.context.as_ref())
            .map_err(|error| error.to_string())?;
        Ok(SessionCompactionReport {
            pre_compaction_tokens: report.pre_compaction_tokens,
            anchor_c0_tokens: report.anchor_c0_tokens,
            reclaimed_sparse_bytes: report.reclaimed_sparse_bytes,
            rewind_elapsed_us: report.rewind_elapsed_us,
        })
    }

    fn rewind_or_match(
        &mut self,
        target_tokens: &[u64],
    ) -> Result<SessionRewindReport, String> {
        let value = self.value.get_mut();
        let (transformer, speculator) = value.transformer_and_speculator_mut();
        let plan = self
            .coordinator
            .rewind_or_match_with_speculator(target_tokens, transformer, speculator, true, self.context.as_ref())
            .map_err(|error| error.to_string())?;
        let remaining_context = value.transformer_state().context_length() as usize;
        match resolve_rewind_decision(
            self.ane_lfm3_enabled,
            ane_prefill_bounds(),
            target_tokens.len(),
            plan,
            remaining_context,
        )? {
            RewindDecision::ResetToZero => {
                let extra_reclaimed = self
                    .coordinator
                    .reset_state(value.transformer_state_mut(), true)
                    .map_err(|error| error.to_string())?;
                value.truncate_tokens(0);
                Ok(SessionRewindReport {
                    matched_tokens: 0,
                    restored_checkpoint_len: 0,
                    replay_start: 0,
                    reclaimed_sparse_bytes: plan.reclaimed_sparse_bytes.saturating_add(extra_reclaimed),
                    restore_elapsed_us: plan.restore_elapsed_us,
                })
            },
            RewindDecision::Reuse {
                replay_start,
                mark_branch_pending,
            } => {
                if mark_branch_pending {
                    self.coordinator.mark_branch_pending();
                }
                if value.tokens().len() < replay_start {
                    value.set_tokens_prefix(&target_tokens[..replay_start]);
                } else {
                    value.truncate_tokens(replay_start);
                }
                Ok(SessionRewindReport {
                    matched_tokens: plan.matched_tokens,
                    restored_checkpoint_len: plan.restored_checkpoint_len,
                    replay_start,
                    reclaimed_sparse_bytes: plan.reclaimed_sparse_bytes,
                    restore_elapsed_us: plan.restore_elapsed_us,
                })
            },
        }
    }
}

impl<B: Backend> LlmInstanceState for UzuChatTokenBackendInstanceState<B> {
    fn session_control(&mut self) -> Option<&mut dyn SessionControl> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use uzu_engine::engine::radix_cache::PrefixResumePlan;

    use super::{RewindDecision, resolve_rewind_decision, should_reset_tiny_prefix_for_ane};

    fn plan(
        matched_tokens: usize,
        restored_checkpoint_len: usize,
    ) -> PrefixResumePlan {
        PrefixResumePlan {
            matched_tokens,
            restored_checkpoint_len,
            replay_start: restored_checkpoint_len,
            reclaimed_sparse_bytes: 0,
            restore_elapsed_us: 0,
        }
    }

    #[test]
    fn tiny_prefix_resets_to_zero_for_ane_eligible_prompt() {
        let bounds = Some((32, 4096));
        assert!(should_reset_tiny_prefix_for_ane(true, 4, 256, 32, 4096));
        assert_eq!(
            resolve_rewind_decision(true, bounds, 256, plan(4, 4), 4).unwrap(),
            RewindDecision::ResetToZero,
        );
        // Exact upper bound (4096) resets so ANE handles the full prompt.
        assert_eq!(
            resolve_rewind_decision(true, bounds, 4096, plan(4, 4), 4).unwrap(),
            RewindDecision::ResetToZero,
        );
        // Over cap (4097) keeps prefix reuse and falls back to Metal.
        assert_eq!(
            resolve_rewind_decision(true, bounds, 4097, plan(4, 4), 4).unwrap(),
            RewindDecision::Reuse {
                replay_start: 4,
                mark_branch_pending: false,
            },
        );
        // Below ANE min batch (24 < 32) keeps prefix reuse.
        assert_eq!(
            resolve_rewind_decision(true, bounds, 24, plan(4, 4), 4).unwrap(),
            RewindDecision::Reuse {
                replay_start: 4,
                mark_branch_pending: false,
            },
        );
        // Large prefix hit (>= 32) keeps prefix cache reuse even on ANE.
        assert_eq!(
            resolve_rewind_decision(true, bounds, 256, plan(32, 32), 32).unwrap(),
            RewindDecision::Reuse {
                replay_start: 32,
                mark_branch_pending: false,
            },
        );
        assert_eq!(
            resolve_rewind_decision(true, bounds, 256, plan(64, 48), 48).unwrap(),
            RewindDecision::Reuse {
                replay_start: 48,
                mark_branch_pending: true,
            },
        );
        // Non-ANE model keeps prefix cache reuse even for a 4-token hit.
        assert!(!should_reset_tiny_prefix_for_ane(false, 4, 256, 32, 4096));
        assert_eq!(
            resolve_rewind_decision(false, bounds, 256, plan(4, 4), 4).unwrap(),
            RewindDecision::Reuse {
                replay_start: 4,
                mark_branch_pending: false,
            },
        );
        // Without ANE bounds (feature disabled / non-macOS), never resets.
        assert_eq!(
            resolve_rewind_decision(true, None, 256, plan(4, 4), 4).unwrap(),
            RewindDecision::Reuse {
                replay_start: 4,
                mark_branch_pending: false,
            },
        );
        // Tiny uncheckpointed prefix match with live context resets to 0 instead of erroring.
        assert_eq!(
            resolve_rewind_decision(true, bounds, 256, plan(4, 0), 100).unwrap(),
            RewindDecision::ResetToZero,
        );
        // Large uncheckpointed mismatch still errors cleanly.
        assert!(resolve_rewind_decision(true, bounds, 256, plan(48, 0), 100).is_err());
    }
}
