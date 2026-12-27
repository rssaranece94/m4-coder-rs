use uzu_engine_macros::uzu_test;

use super::{
    ATTENTION_PREFILL_CHUNK_SIZE, ATTENTION_SUFFIX_CAPACITY, KVCacheState, max_cache_elements, suffix_capacity,
};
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
    assert_eq!(allocated_elements, prefix_capacity + ATTENTION_PREFILL_CHUNK_SIZE);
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
    assert_eq!(super::ane_import_ranges(prompt_length, None), [0..prompt_length]);
    assert_eq!(super::ane_import_ranges(prompt_length, Some(256)), [prompt_length - 256..prompt_length]);
    assert_eq!(super::ane_import_ranges(9_000, None), [0..4_096, 4_096..8_192, 8_192..9_000]);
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

#[uzu_test]
fn swa_ring_rewind_past_capacity_never_panics() {
    use super::{AttentionState, KVCache, KVCacheState, suffix_capacity};
    use crate::{
        backends::common::{
            Backend, Context, DeviceCapabilities, GpuBuffer,
            kernel::{KVCacheUpdateKernel, Kernels, kv_layout::KVLayout},
        },
        encodable_block::mixer::{LayerStateSnapshot, MixerState},
    };

    fn make_state<B: Backend>(
        context: &B::Context,
        ring_capacity: u32,
        use_sparse: bool,
    ) -> AttentionState<B> {
        let head_dim = 64u32;
        let num_kv_heads = 2u32;
        let layout = KVLayout::new(head_dim, num_kv_heads, 32, 0);
        let suffix_cap = suffix_capacity(Some(ring_capacity));
        let max_elements = ring_capacity + suffix_cap;
        let code_bytes = layout.code_bytes(max_elements);
        let scale_bytes = layout.scale_bytes(max_elements);
        let alloc = |bytes: usize| -> Box<dyn GpuBuffer<Backend = B>> {
            if use_sparse {
                Box::new(context.create_sparse_buffer(bytes).expect("sparse buffer"))
            } else {
                Box::new(context.create_buffer_gpu(bytes).expect("dense buffer"))
            }
        };
        let kv = KVCache {
            k_codes: alloc(code_bytes),
            v_codes: alloc(code_bytes),
            k_scales: alloc(scale_bytes),
            v_scales: alloc(scale_bytes),
            bf16_sinks: None,
            k_mean: None,
            layout,
            paged_layout: None,
            sliding_window_size: Some(ring_capacity),
        };
        let kv_cache_update = <B::Kernels as Kernels>::KVCacheUpdateKernel::new(
            context,
            head_dim,
            num_kv_heads,
            layout.backend_opaque_layout,
            false,
        )
        .expect("kv_cache_update");
        AttentionState {
            indexer: None,
            cache: KVCacheState::new(0, Some(ring_capacity)),
            suffix_capacity: suffix_cap,
            kv,
            kv_cache_update,
            paged_kv_update: None,
            #[cfg(all(test, feature = "ane", target_os = "macos"))]
            capture_qkvg_for_test: false,
            #[cfg(all(test, feature = "ane", target_os = "macos"))]
            qkvg_readback_for_test: None,
        }
    }

    fn check<B: Backend>(use_sparse: bool) {
        let context = create_context::<B>();
        if use_sparse && !context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS) {
            return;
        }
        let mut state = make_state::<B>(&context, 256, use_sparse);

        // Advance past the 256-token ring capacity (mirrors LFM3 4124 -> 4 and 612 -> 604 rewinds).
        state.cache.context_length = 400;
        state.cache.rope_position = 400;

        // Mid-sequence rewind past the overwritten ring must fail cleanly via try_rewind_kv /
        // try_restore_cpu without panicking or mutating state.
        assert_eq!(state.try_rewind_kv(100, 100, false).expect("try_rewind_kv"), None);
        assert_eq!(state.cache.context_length(), 400);
        let snap_mid = LayerStateSnapshot::Attention {
            context_length: 100,
            rope_position: 100,
            swa_ring: None,
            indexer_unpooled_keys: None,
            indexer_unpooled_rope: None,
        };
        assert!(!state.try_restore_cpu(&snap_mid).expect("try_restore_cpu"));
        assert_eq!(state.cache.context_length(), 400);

        // Rewind to 0 must always succeed as a full reset even on an overwritten ring.
        assert!(state.try_rewind_kv(0, 0, use_sparse).expect("try_rewind_kv(0)").is_some());
        assert_eq!(state.cache.context_length(), 0);
        assert_eq!(state.cache.rope_position(), 0);

        // Also verify rewind_kv(0, 0, ..) directly does not panic.
        state.cache.context_length = 612;
        state.cache.rope_position = 612;
        let _ = state.rewind_kv(0, 0, use_sparse).expect("rewind_kv(0)");
        assert_eq!(state.cache.context_length(), 0);

        // Non-wrapped rewind within ring_capacity still succeeds.
        state.cache.context_length = 250;
        state.cache.rope_position = 250;
        assert_eq!(state.try_rewind_kv(128, 128, false).expect("try_rewind_kv within ring"), Some(0));
        assert_eq!(state.cache.context_length(), 128);
        assert_eq!(state.cache.rope_position(), 128);

        // Forward restore without a ring snapshot returns Ok(false) cleanly.
        let snap_fwd = LayerStateSnapshot::Attention {
            context_length: 300,
            rope_position: 300,
            swa_ring: None,
            indexer_unpooled_keys: None,
            indexer_unpooled_rope: None,
        };
        assert!(!state.try_restore_cpu(&snap_fwd).expect("try_restore_cpu forward"));
        assert_eq!(state.cache.context_length(), 128);

        // Snapshot/restore with context_length = 0 and swa_ring = None always resets cleanly.
        state.cache.context_length = 612;
        state.cache.rope_position = 612;
        let snap_zero = LayerStateSnapshot::Attention {
            context_length: 0,
            rope_position: 0,
            swa_ring: None,
            indexer_unpooled_keys: None,
            indexer_unpooled_rope: None,
        };
        assert!(state.try_restore_cpu(&snap_zero).expect("try_restore_cpu zero"));
        assert_eq!(state.cache.context_length(), 0);
        assert_eq!(state.cache.rope_position(), 0);
    }

    check::<Cpu>(false);
    #[cfg(backend = "metal")]
    {
        check::<crate::backends::metal::Metal>(false);
        check::<crate::backends::metal::Metal>(true);
    }
}
