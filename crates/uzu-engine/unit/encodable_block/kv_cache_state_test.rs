use uzu_engine_macros::uzu_test;

use super::{ATTENTION_PREFILL_CHUNK_SIZE, ATTENTION_SUFFIX_CAPACITY, KVCacheState, max_cache_elements, suffix_capacity};
use crate::{
    backends::cpu::Cpu,
    encodable_block::{
        batch_topology::BatchTopology,
        cell_grid::CellGrid,
        mixer::attention::rope::{RoPE, RoPEAxes},
    },
    tests::helpers::create_context,
};

fn accept(
    state: &mut KVCacheState,
    indices: &[u32],
) -> Vec<(u32, u32)> {
    state.accept(indices, indices.len() as u32).into_iter().map(|copy| (copy.source, copy.destination)).collect()
}

fn accept_all(
    state: &mut KVCacheState,
    batch: BatchTopology<Cpu>,
) {
    state.accept(&(0..batch.size()).collect::<Box<[u32]>>(), batch.position_advance(batch.size()));
}

#[uzu_test]
fn ring_accepts_append_then_wrap() {
    let mut state = KVCacheState::new(0, Some(2));

    assert_eq!(accept(&mut state, &[1]), [(1, 0)]);
    assert_eq!(state.prefix_len(), 1);

    assert!(accept(&mut state, &[0]).is_empty());
    assert_eq!(state.prefix_len(), 2);

    assert_eq!(accept(&mut state, &[0]), [(2, 0)]);
    assert_eq!(state.ring_params().unwrap().ring_offset, 1);
    assert_eq!(state.required_prefix_len(99), 2);
}

#[uzu_test]
fn ring_accept_over_capacity_keeps_last() {
    let mut state = KVCacheState::new(0, Some(2));

    // Only the last `capacity` tokens survive; earlier copies are dead.
    assert_eq!(accept(&mut state, &[0, 1, 2]), [(2, 0)]);
    assert_eq!(state.prefix_len(), 2);
    assert_eq!(state.ring_params().unwrap().ring_offset, 1);

    // Same with a wrapped ring: destinations keep rotating.
    assert_eq!(accept(&mut state, &[0, 1, 2]), [(3, 0), (4, 1)]);
    assert_eq!(state.ring_params().unwrap().ring_offset, 0);
}

#[uzu_test]
fn kv_cache_state_sliding_window_suffix_allocation_tracks_prefill_chunk_and_wraps() {
    let prefix_capacity = 256;
    let suffix_capacity = suffix_capacity(Some(prefix_capacity));
    let allocated_elements = max_cache_elements(prefix_capacity, suffix_capacity);

    assert_eq!(suffix_capacity, ATTENTION_PREFILL_CHUNK_SIZE);
    assert_eq!(allocated_elements, 512);
    assert_eq!(
        allocated_elements,
        prefix_capacity + ATTENTION_PREFILL_CHUNK_SIZE
    );
    assert!(allocated_elements < prefix_capacity + ATTENTION_SUFFIX_CAPACITY);

    let mut state = KVCacheState::new(0, Some(prefix_capacity));
    // Fill the ring with one multi-token prefill chunk, then append another
    // chunk across the wrap boundary. Every write source stays inside the
    // allocated prefix + suffix span.
    let prefill_indices = (0..ATTENTION_PREFILL_CHUNK_SIZE).collect::<Vec<_>>();
    let copies = state.accept(&prefill_indices, ATTENTION_PREFILL_CHUNK_SIZE);
    assert_eq!(state.context_length(), ATTENTION_PREFILL_CHUNK_SIZE);
    assert_eq!(state.prefix_len(), prefix_capacity);
    assert!(state.prefix_len() + ATTENTION_PREFILL_CHUNK_SIZE <= allocated_elements);
    assert!(copies.iter().all(|copy| copy.source < allocated_elements));

    let next_indices = (0..4).collect::<Vec<_>>();
    let copies = state.accept(&next_indices, 4);
    assert_eq!(state.context_length(), prefix_capacity + 4);
    assert_eq!(state.ring_params().unwrap().ring_offset, 4);
    assert!(state.prefix_len() + next_indices.len() as u32 <= allocated_elements);
    assert!(copies.iter().all(|copy| copy.source < allocated_elements && copy.destination < prefix_capacity));
}

#[uzu_test]
fn kv_cache_state_ane_import_ranges_keep_full_context_and_trim_sliding_window_tail() {
    let prompt_length = 2_655;
    assert_eq!(
        super::ane_import_ranges(prompt_length, None),
        [0..prompt_length]
    );
    assert_eq!(
        super::ane_import_ranges(prompt_length, Some(256)),
        [prompt_length - 256..prompt_length]
    );
    assert_eq!(
        super::ane_import_ranges(9_000, None),
        [0..4_096, 4_096..8_192, 8_192..9_000]
    );
}

#[uzu_test]
fn rope_position_after_image() {
    // 7 text tokens, then a 5×3 image in one batch or in two: HF puts the image at 7 and the next token at 7 + 5
    for chunk_bounds in [vec![0, 15], vec![0, 6, 15]] {
        let mut state = KVCacheState::new(0, None);
        accept_all(&mut state, BatchTopology::flat(7));
        for cells in chunk_bounds.windows(2) {
            assert_eq!(state.rope_position(), 7);
            accept_all(&mut state, BatchTopology::image(CellGrid::new(5, 3, 1), cells[0]..cells[1]));
        }
        assert_eq!((state.context_length(), state.rope_position()), (22, 12));
        accept_all(&mut state, BatchTopology::flat(1));
        assert_eq!(state.rope_position(), 13);
    }
}

#[uzu_test]
fn sequential_rope_position_after_image() {
    let context = create_context::<Cpu>();
    let sequential_rope = RoPE::<Cpu>::from_inverse_frequencies(&[1.0; 16], 1.0, 32, 4096, &context).unwrap();
    let mrope = RoPE::<Cpu> {
        axes: RoPEAxes::InterleavedGrid {
            height_pairs: 5,
            width_pairs: 5,
        },
        ..RoPE::<Cpu>::from_inverse_frequencies(&[1.0; 16], 1.0, 32, 4096, &context).unwrap()
    };

    // Test both global attention (ring_capacity = None) and SWA (ring_capacity = Some(10))
    // across single-batch and multi-chunk image prefill.
    for ring_capacity in [None, Some(10)] {
        for chunk_bounds in [vec![0, 15], vec![0, 6, 15]] {
            let mut state = KVCacheState::new(0, ring_capacity);
            accept_all(&mut state, BatchTopology::flat(7));
            assert_eq!(state.context_length(), 7);
            assert_eq!(state.rope_position(), 7);

            let mut expected_context_len = 7u32;
            for cells in chunk_bounds.windows(2) {
                let batch = BatchTopology::image(CellGrid::new(5, 3, 1), cells[0]..cells[1]);
                let seq_args = sequential_rope.arguments(batch.kind(), state);
                assert_eq!(seq_args.position_offset, expected_context_len);
                assert!(seq_args.grid.is_none());

                let mrope_args = mrope.arguments(batch.kind(), state);
                assert_eq!(mrope_args.position_offset, 7);
                assert_eq!(mrope_args.grid.unwrap().first_cell, cells[0]);

                let chunk_len = cells[1] - cells[0];
                accept_all(&mut state, batch);
                expected_context_len += chunk_len;
                assert_eq!(state.context_length(), expected_context_len);
            }

            // Sequential 1D RoPE places post-image text at context_length (22), whereas M-RoPE places it at 12.
            let next_text = BatchTopology::flat(1);
            assert_eq!(sequential_rope.arguments(next_text.kind(), state).position_offset, 22);
            assert_eq!(mrope.arguments(next_text.kind(), state).position_offset, 12);

            accept_all(&mut state, next_text);
            assert_eq!(state.context_length(), 23);
            assert_eq!(state.rope_position(), 13);
        }
    }
}
