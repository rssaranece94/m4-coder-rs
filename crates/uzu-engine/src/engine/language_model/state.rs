use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::Backend,
    encodable_block::{
        dflash::{DFlashSnapshot, DFlashState},
        sampling::PRng,
        transformer::{TransformerSnapshot, TransformerState},
    },
    engine::{
        language_model::LanguageModel,
        sequence_slot::{SequenceSlot, SlotId},
    },
    speculators::prompt_lookup::PromptLookup,
};

/// CPU-side snapshot of a [`LanguageModelState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageModelSnapshot {
    pub tokens: Vec<u64>,
    pub sampling_seed: u64,
    pub transformer: TransformerSnapshot,
    pub speculator: Option<DFlashSnapshot>,
}

pub struct LanguageModelState<B: Backend> {
    pub(super) tokens: Vec<u64>,
    pub(super) prng: PRng,
    pub(super) transformer_state: TransformerState<B>,
    pub(super) speculator_state: Option<DFlashState<B>>,
    pub(super) max_context_length: Option<u32>,
    /// Prompt-lookup index. Lives with the session so it persists across requests (its `sync` handles prefix-cache
    /// rewinds and truncation) instead of being rebuilt on every request. Allocated lazily, only when prompt lookup
    /// is enabled and a speculator exists.
    pub(super) prompt_lookup: Option<PromptLookup>,
}

impl<B: Backend> LanguageModelState<B> {
    pub fn tokens(&self) -> &[u64] {
        &self.tokens
    }

    pub fn truncate_tokens(
        &mut self,
        len: usize,
    ) {
        self.tokens.truncate(len);
    }

    /// Replaces the tracked token history with `prefix` (used when resuming from a disk checkpoint
    /// on a freshly created session whose in-memory token history is still empty).
    pub fn set_tokens_prefix(
        &mut self,
        prefix: &[u64],
    ) {
        self.tokens.clear();
        self.tokens.extend_from_slice(prefix);
    }

    pub(crate) fn extend_tokens(
        &mut self,
        tokens: &[u64],
    ) {
        self.tokens.extend_from_slice(tokens);
    }

    pub fn set_sampling_seed(
        &mut self,
        sampling_seed: u64,
    ) {
        self.prng = PRng::new(sampling_seed);
    }

    pub fn transformer_state(&self) -> &TransformerState<B> {
        &self.transformer_state
    }

    pub fn transformer_state_mut(&mut self) -> &mut TransformerState<B> {
        &mut self.transformer_state
    }

    pub fn speculator_state(&self) -> Option<&DFlashState<B>> {
        self.speculator_state.as_ref()
    }

    pub fn speculator_state_mut(&mut self) -> Option<&mut DFlashState<B>> {
        self.speculator_state.as_mut()
    }

    /// Wraps this state in a [`SequenceSlot`] with the given [`SlotId`].
    pub fn into_sequence_slot(
        self,
        slot_id: SlotId,
    ) -> SequenceSlot<B> {
        SequenceSlot::new(slot_id, self)
    }

    pub fn transformer_and_speculator_mut(&mut self) -> (&mut TransformerState<B>, Option<&mut DFlashState<B>>) {
        (&mut self.transformer_state, self.speculator_state.as_mut())
    }

    /// Captures a CPU-side snapshot of tokens, PRNG seed, transformer state, and optional speculator state.
    pub fn snapshot_cpu(&self) -> Result<LanguageModelSnapshot, B::Error> {
        let transformer = self.transformer_state.snapshot_cpu()?;
        let speculator = self.speculator_state.as_ref().map(|s| s.snapshot_cpu()).transpose()?;
        Ok(LanguageModelSnapshot {
            tokens: self.tokens.clone(),
            sampling_seed: self.prng.seed(),
            transformer,
            speculator,
        })
    }

    /// Restores tokens, PRNG seed, transformer state, and optional speculator state from a CPU-side snapshot.
    pub fn restore_cpu(
        &mut self,
        snapshot: &LanguageModelSnapshot,
    ) -> Result<(), B::Error> {
        self.rewind_to(snapshot, false)?;
        Ok(())
    }

    /// Restores/rewinds state to `snapshot`, optionally unmapping freed sparse KV pages.
    pub fn rewind_to(
        &mut self,
        snapshot: &LanguageModelSnapshot,
        unmap_freed_sparse: bool,
    ) -> Result<usize, B::Error> {
        let mut reclaimed = self.transformer_state.rewind_to(&snapshot.transformer, unmap_freed_sparse)?;
        match (&mut self.speculator_state, &snapshot.speculator) {
            (Some(state), Some(snap)) => {
                reclaimed += state.rewind_to(snap, unmap_freed_sparse)?;
            },
            (None, None) => {},
            _ => panic!("speculator snapshot presence mismatch"),
        }
        self.tokens = snapshot.tokens.clone();
        self.prng = PRng::new(snapshot.sampling_seed);
        Ok(reclaimed)
    }
}

#[derive(Debug, Error)]
pub enum LanguageModelCreateEmptyStateError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Requested context length {requested} exceeds the model limit of {limit}")]
    ContextLengthExceeded {
        requested: u32,
        limit: u32,
    },
}

impl<B: Backend> LanguageModel<B> {
    pub fn create_empty_state(
        &self,
        requested_context_length: Option<u32>,
        sampling_seed: u64,
    ) -> Result<LanguageModelState<B>, LanguageModelCreateEmptyStateError<B>> {
        let model_limit = self.max_context_length();
        if let (Some(requested), Some(limit)) = (requested_context_length, model_limit)
            && requested > limit
        {
            return Err(LanguageModelCreateEmptyStateError::ContextLengthExceeded {
                requested,
                limit,
            });
        }

        let max_context_length = if self.speculator.is_some() {
            requested_context_length.or(model_limit)
        } else {
            requested_context_length
        };
        let tokens = Vec::new();

        let prng = PRng::new(sampling_seed);

        let transformer_state = self
            .decoder
            .create_empty_state(max_context_length, &self.engine.context)
            .map_err(LanguageModelCreateEmptyStateError::Backend)?;

        let speculator_state = self
            .speculator
            .as_ref()
            .zip(max_context_length)
            .map(|(speculator, capacity)| speculator.empty_state(capacity))
            .transpose()
            .map_err(LanguageModelCreateEmptyStateError::Backend)?;

        Ok(LanguageModelState {
            tokens,
            prng,
            transformer_state,
            speculator_state,
            max_context_length,
            prompt_lookup: None,
        })
    }
}
