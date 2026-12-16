use uzu_engine_macros::uzu_test;

use super::draft_accept_chunk_rows;
use crate::encodable_block::mixer::attention::{ATTENTION_PREFILL_CHUNK_SIZE, ATTENTION_SUFFIX_CAPACITY};

#[uzu_test]
fn sliding_window_draft_accepts_are_split_to_the_cache_chunk_size() {
    let rows = draft_accept_chunk_rows([ATTENTION_PREFILL_CHUNK_SIZE; 2].into_iter());
    assert_eq!(rows, ATTENTION_PREFILL_CHUNK_SIZE as usize);

    let accepted: Vec<u32> = (0..1007).collect();
    let chunks: Vec<&[u32]> = accepted.chunks(rows).collect();
    assert!(chunks.iter().all(|chunk| chunk.len() as u32 <= ATTENTION_PREFILL_CHUNK_SIZE));
    assert_eq!(chunks.concat(), accepted, "every row is accepted once, in order");
}

#[uzu_test]
fn full_attention_draft_keeps_the_full_suffix_capacity() {
    assert_eq!(draft_accept_chunk_rows([ATTENTION_SUFFIX_CAPACITY; 3].into_iter()), ATTENTION_SUFFIX_CAPACITY as usize);
    assert_eq!(
        draft_accept_chunk_rows([ATTENTION_SUFFIX_CAPACITY, ATTENTION_PREFILL_CHUNK_SIZE].into_iter()),
        ATTENTION_PREFILL_CHUNK_SIZE as usize
    );
    assert_eq!(draft_accept_chunk_rows(std::iter::empty()), ATTENTION_SUFFIX_CAPACITY as usize);
    assert_eq!(draft_accept_chunk_rows([0].into_iter()), 1);
}
