use std::sync::Arc;

use parking_lot::Mutex;
use shoji::traits::State as LlmInstanceState;
use shoji::traits::backend::{SessionCompactionReport, SessionControl, SessionRewindReport};
use uzu_engine::{
    backends::Backend,
    engine::{language_model::state::LanguageModelState, radix_cache::HybridPrefixCoordinator},
};

pub struct UzuChatTokenBackendInstanceState<B: Backend> {
    pub value: Mutex<LanguageModelState<B>>,
    pub coordinator: HybridPrefixCoordinator<B>,
    pub context: Arc<B::Context>,
    pub sampling_seed: u64,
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
        }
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
        let mut plan = self
            .coordinator
            .rewind_or_match(target_tokens, value.transformer_state_mut(), true, self.context.as_ref())
            .map_err(|error| error.to_string())?;
        if plan.restored_checkpoint_len == 0 {
            let remaining_context = value.transformer_state().context_length() as usize;
            if plan.matched_tokens < remaining_context {
                return Err("no checkpoint exists before the changed prefix".to_string());
            }
            plan.replay_start = remaining_context;
        } else if plan.matched_tokens > plan.restored_checkpoint_len {
            self.coordinator.mark_branch_pending();
        }
        value.truncate_tokens(plan.replay_start);
        Ok(SessionRewindReport {
            matched_tokens: plan.matched_tokens,
            restored_checkpoint_len: plan.restored_checkpoint_len,
            replay_start: plan.replay_start,
            reclaimed_sparse_bytes: plan.reclaimed_sparse_bytes,
            restore_elapsed_us: plan.restore_elapsed_us,
        })
    }
}

impl<B: Backend> LlmInstanceState for UzuChatTokenBackendInstanceState<B> {
    fn session_control(&mut self) -> Option<&mut dyn SessionControl> {
        Some(self)
    }
}
