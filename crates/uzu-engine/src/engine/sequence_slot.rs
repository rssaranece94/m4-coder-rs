//! Per-request mutable execution state separated from read-only model weights and shared
//! [`HybridPrefixCoordinator`](crate::engine::radix_cache::HybridPrefixCoordinator) / radix cache.
//!
//! Each active sequence in continuous batching owns one [`SequenceSlot`] carrying its token
//! history, PRNG, transformer KV/recurrent/NGram state, optional [`DFlashState`] draft KV, prompt
//! lookup index, and logical-to-physical paged KV indirection table (`logical_page_table`).
//!
//! Single-stream callers continue using [`LanguageModelState`] unchanged; [`SequenceSlot`] wraps
//! it with zero-cost delegation via [`Deref`] / [`DerefMut`].

use std::ops::{Deref, DerefMut};

use crate::{
    backends::common::Backend,
    engine::language_model::state::{LanguageModelSnapshot, LanguageModelState},
};

/// Unique slot identifier inside a bounded multi-stream engine pool (`0..MAX_CONCURRENT_SEQS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(pub u32);

/// All per-sequence mutable state for one active request.
///
/// Read-only model weights and the shared prefix radix cache live outside this struct so
/// multiple concurrent slots can share physical 256 KiB KV pages zero-copy (Phase 3B/3C).
pub struct SequenceSlot<B: Backend> {
    slot_id: SlotId,
    state: LanguageModelState<B>,
    /// Logical-to-physical page block indices into the shared `KvPagePool` (empty in legacy dense mode).
    logical_page_table: Vec<u32>,
    /// Index into a contiguous `[MAX_SLOTS]` GDN recurrent state pool (`None` in standalone mode).
    gdn_slot_idx: Option<u32>,
    /// Index into a contiguous `[MAX_SLOTS]` NGram conv/history pool (`None` in standalone mode).
    ngram_slot_idx: Option<u32>,
}

impl<B: Backend> SequenceSlot<B> {
    /// Wraps an existing [`LanguageModelState`] as a [`SequenceSlot`] with the given [`SlotId`].
    pub fn new(
        slot_id: SlotId,
        state: LanguageModelState<B>,
    ) -> Self {
        Self {
            slot_id,
            state,
            logical_page_table: Vec::new(),
            gdn_slot_idx: None,
            ngram_slot_idx: None,
        }
    }

    pub fn slot_id(&self) -> SlotId {
        self.slot_id
    }

    pub fn state(&self) -> &LanguageModelState<B> {
        &self.state
    }

    pub fn state_mut(&mut self) -> &mut LanguageModelState<B> {
        &mut self.state
    }

    pub fn into_state(self) -> LanguageModelState<B> {
        self.state
    }

    pub fn logical_page_table(&self) -> &[u32] {
        &self.logical_page_table
    }

    pub fn logical_page_table_mut(&mut self) -> &mut Vec<u32> {
        &mut self.logical_page_table
    }

    pub fn gdn_slot_idx(&self) -> Option<u32> {
        self.gdn_slot_idx
    }

    pub fn set_gdn_slot_idx(
        &mut self,
        idx: Option<u32>,
    ) {
        self.gdn_slot_idx = idx;
    }

    pub fn ngram_slot_idx(&self) -> Option<u32> {
        self.ngram_slot_idx
    }

    pub fn set_ngram_slot_idx(
        &mut self,
        idx: Option<u32>,
    ) {
        self.ngram_slot_idx = idx;
    }

    pub fn clear_page_table(&mut self) {
        self.logical_page_table.clear();
    }

    pub fn snapshot_cpu(&self) -> Result<LanguageModelSnapshot, B::Error> {
        self.state.snapshot_cpu()
    }

    pub fn restore_cpu(
        &mut self,
        snapshot: &LanguageModelSnapshot,
    ) -> Result<(), B::Error> {
        self.state.restore_cpu(snapshot)
    }

    pub fn rewind_to(
        &mut self,
        snapshot: &LanguageModelSnapshot,
        unmap_freed_sparse: bool,
    ) -> Result<usize, B::Error> {
        self.state.rewind_to(snapshot, unmap_freed_sparse)
    }
}

impl<B: Backend> Deref for SequenceSlot<B> {
    type Target = LanguageModelState<B>;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

impl<B: Backend> DerefMut for SequenceSlot<B> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.state
    }
}
