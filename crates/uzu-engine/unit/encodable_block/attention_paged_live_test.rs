#![cfg(backend = "metal")]

use std::{any::Any, fs, path::PathBuf};

use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

use super::*;
use crate::{
    backends::{
        common::{
            Backend, Buffer, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
            DeviceCapabilities, SparseBuffer, kernel::kv_page_layout::KVQuantFormat,
        },
        metal::{Metal, kernel::attention::AttentionMetalKernel},
    },
    config::{
        linear::LinearConfig,
        normalization::{NormalizationConfig, UpcastMode},
        rope::unscaled_rope::UnscaledRoPEConfig,
        token_mixer::{attention::AttentionConfig, sparse_attention::SparseAttentionIndexerConfig},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        mixer::{Mixer, MixerState, attention::AttentionState},
        residual::SublayerInput,
    },
    safetensors::ParameterLoader,
    tests::{
        assert::assert_parity,
        helpers::{buffer_to_vec, create_context},
    },
    utils::{maybe_mut::MaybeMut, size_for_shape::size_for_shape},
};

struct LiveAttentionFixture {
    attention: Attention<Metal>,
    config: AttentionConfig,
    weights_path: PathBuf,
    model_dim: u32,
    indexer: Option<SparseAttentionIndexerConfig>,
}

fn make_fixture(
    context: &<Metal as Backend>::Context,
    head_dim: u32,
    paged_selection: &str,
    with_qsa: bool,
    sliding_window_size: Option<u32>,
) -> LiveAttentionFixture {
    let num_heads = 2;
    let num_groups = 1;
    let model_dim = num_heads * head_dim;
    let has_gate = head_dim == 256;
    let has_per_head_gate = head_dim == 128;
    let config = AttentionConfig {
        ty: Default::default(),
        qkvg_projection_config: LinearConfig {},
        out_projection_config: LinearConfig {},
        query_norm_config: None,
        key_norm_config: None,
        num_heads,
        num_groups,
        head_dim,
        is_causal: true,
        scale: None,
        sliding_window_size,
        logit_soft_cap: None,
        has_sinks: false,
        has_qkvg_biases: false,
        has_out_biases: false,
        has_gate,
        has_per_head_gate,
        normalize_values: false,
        is_kv_sharing: false,
        log_scaling_config: None,
        stacked_projection_config: None,
    };
    let indexer = with_qsa.then(|| SparseAttentionIndexerConfig {
        query_norm_config: indexer_norm(),
        key_norm_config: indexer_norm(),
        num_heads: 4,
        head_dim: 128,
        compression_ratio: 4,
        token_budget: 16,
    });
    let mut builder = crate::encodable_block::state_snapshot_test::SafetensorsBuilder::new();
    let indexer_dim = indexer.as_ref().map_or(0, |cfg| (cfg.num_heads + 1) * cfg.head_dim);
    let projection_dim = config.qkvg_projection_dim() + indexer_dim;
    let prefix = if with_qsa {
        "attention."
    } else {
        ""
    };
    builder.add_bf16_linear(&format!("{prefix}qkvg_projection"), projection_dim, model_dim, 0.035);
    builder.add_bf16_linear(&format!("{prefix}out_projection"), model_dim, num_heads * head_dim, 0.035);
    let weights_path = builder.write_temp("paged-live-attention");

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let mut attention = runtime.block_on(async {
        let loader = ParameterLoader::<Metal>::new(&weights_path, context).await.expect("load test attention weights");
        let rope = UnscaledRoPEConfig {
            ty: Default::default(),
            base: 10_000.0,
            max_sequence_length: 8192,
            head_dim: head_dim.min(128),
        };
        let rope = crate::config::rope::AnyRoPEConfig::UnscaledRoPEConfig(rope);
        let (attention, _) =
            Attention::new(model_dim, DataType::BF16, Some(&rope), &config, indexer.as_ref(), &loader.tree(), context)
                .await
                .expect("construct attention layer");
        loader.assert_all_tensors_read().expect("all attention weights read");
        attention
    });
    let gate_row_stride = (projection_dim != config.qkvg_projection_dim())
        .then_some(projection_dim)
        .or_else(|| (has_gate || has_per_head_gate).then_some(projection_dim));
    attention.kernel = AttentionMetalKernel::new_with_kv_layout_selection(
        context,
        &crate::backends::common::kernel::AttentionKernelConfig {
            head_dim,
            num_groups,
            num_kv_heads: num_groups,
            num_q_heads: num_heads,
            max_context_length: Some(8192),
            has_sinks: false,
            gate_row_stride,
            per_head_gate: has_per_head_gate,
            is_kv_cache_ring: sliding_window_size.is_some(),
            is_causal: true,
            sliding_window_size,
            scale: None,
            data_type: DataType::BF16,
            sparse_compression_ratio: indexer.as_ref().map(|cfg| cfg.compression_ratio),
        },
        false,
        paged_selection,
    )
    .expect("construct selected AttentionMetalKernel");
    LiveAttentionFixture {
        attention,
        config,
        weights_path,
        model_dim,
        indexer,
    }
}

fn indexer_norm() -> NormalizationConfig {
    NormalizationConfig {
        epsilon: 1e-6,
        scale_offset: None,
        upcast_mode: UpcastMode::OnlyNormalization,
        subtract_mean: false,
        has_scale: false,
        has_biases: false,
    }
}

fn synthetic_input(
    rows: u32,
    width: u32,
    offset: f32,
) -> Vec<bf16> {
    (0..(rows * width) as usize).map(|i| bf16::from_f32(0.4 * ((i as f32 * 0.071 + offset).sin()))).collect()
}

fn run_live_step(
    context: &<Metal as Backend>::Context,
    attention: &Attention<Metal>,
    state: &mut AttentionState<Metal>,
    input: &[bf16],
    rows: u32,
) -> Vec<bf16> {
    let prefix = state.cache().prefix_len();
    state.prepare(prefix, rows).expect("prepare AttentionState");
    let mut command = context.create_command_buffer(None, None).expect("create command buffer");
    let mut input_scratch = command
        .allocate_scratch(size_for_shape(&[rows, input.len() as u32 / rows], DataType::BF16))
        .expect("input scratch");
    let input_const = command.allocate_constant_from_slice(input).expect("input constant");
    command.encode_copy(&input_const, &mut input_scratch);
    let batch = BatchTopology::flat(rows);
    let output = attention
        .encode(
            SublayerInput::Single(input_scratch),
            &batch,
            Some(MaybeMut::Mut(state as &mut dyn MixerState<Metal>)),
            &mut command,
        )
        .expect("live Attention::encode");
    state.encode_accept(&batch, &(0..rows).collect::<Box<[u32]>>(), &mut command).expect("accept rows");
    let mut readback = context.create_buffer_gpu(output.size()).expect("allocate output readback");
    command.encode_copy(&output, &mut readback);
    drop(input_const);
    block_on(command.end_encoding().submit().wait_until_completed()).expect("complete live attention");
    buffer_to_vec::<Metal, bf16>(context, &readback)
}

fn compare_outputs(
    label: &str,
    paged: &[bf16],
    legacy: &[bf16],
) {
    let paged: Vec<f32> = paged.iter().map(|value| value.to_f32()).collect();
    let legacy: Vec<f32> = legacy.iter().map(|value| value.to_f32()).collect();
    assert_parity(label, &legacy, &paged, 0.35, 0.18);
}

fn append_test_kv_rows(
    context: &<Metal as Backend>::Context,
    fixture: &LiveAttentionFixture,
    state: &mut AttentionState<Metal>,
    rows: u32,
    offset: u32,
) {
    let head_dim = fixture.config.head_dim;
    let kv_heads = fixture.config.num_groups;
    let row_stride = 2 * kv_heads * head_dim;
    let kv: Vec<bf16> =
        (0..rows * row_stride).map(|index| bf16::from_f32(((index + offset) as f32 * 0.023).sin() * 0.8)).collect();
    let prefix = state.cache().prefix_len();
    state.prepare(prefix, rows).expect("map paged K/V pages");
    let mut command = context.create_command_buffer(None, None).expect("append K/V command buffer");
    let kv = command.allocate_constant_from_slice(&kv).expect("K/V source rows");
    fixture
        .attention
        .append_projected_kv(&kv, row_stride, rows, state, &mut command)
        .expect("prepare live paged K/V rows");
    drop(kv);
    block_on(command.end_encoding().submit().wait_until_completed()).expect("complete K/V append");
}

#[uzu_test]
fn live_paged_prefill_decode_verify_parity_with_qsa_and_gates() {
    let context = create_context::<Metal>();
    let mut fixtures = Vec::new();
    for (head_dim, qsa, window) in [(256, true, None), (128, false, Some(256))] {
        let paged = make_fixture(&context, head_dim, "paged", qsa, window);
        let legacy = make_fixture(&context, head_dim, "int8_wht", qsa, window);
        assert_eq!(
            paged.attention.kernel.paged_kv_layout().unwrap().format,
            if head_dim == 256 {
                KVQuantFormat::Nvfp4
            } else {
                KVQuantFormat::AsymmetricWht {
                    k_bits: 8,
                    v_bits: 4,
                }
            }
        );
        if qsa {
            assert!(paged.attention.indexer.is_some(), "QSA indexer is active with paged dispatch");
        }
        let max_len = 8192;
        let paged_state = AttentionState::create_empty(&paged.attention, Some(max_len), &context).unwrap();
        let legacy_state = AttentionState::create_empty(&legacy.attention, Some(max_len), &context).unwrap();
        fixtures.push((paged, legacy, paged_state, legacy_state));
    }

    for (case, (paged, legacy, mut paged_state, mut legacy_state)) in fixtures.into_iter().enumerate() {
        let model_dim = paged.model_dim;
        for rows in [3u32, 1, 4] {
            let input = synthetic_input(rows, model_dim, case as f32 + rows as f32);
            let paged_out = run_live_step(&context, &paged.attention, &mut paged_state, &input, rows);
            let legacy_out = run_live_step(&context, &legacy.attention, &mut legacy_state, &input, rows);
            compare_outputs(&format!("head_dim={} q_len={rows}", paged.config.head_dim), &paged_out, &legacy_out);
        }

        let mut paged_prefill_state =
            AttentionState::create_empty(&paged.attention, Some(8192), &context).expect("paged prefill state");
        let mut legacy_prefill_state =
            AttentionState::create_empty(&legacy.attention, Some(8192), &context).expect("legacy prefill state");
        let input = synthetic_input(256, model_dim, case as f32 + 256.0);
        let paged_out = run_live_step(&context, &paged.attention, &mut paged_prefill_state, &input, 256);
        let legacy_out = run_live_step(&context, &legacy.attention, &mut legacy_prefill_state, &input, 256);
        for token in [0usize, 1, 255] {
            let start = token * model_dim as usize;
            let end = start + model_dim as usize;
            compare_outputs(
                &format!("head_dim={} q_len=256 token={token}", paged.config.head_dim),
                &paged_out[start..end],
                &legacy_out[start..end],
            );
        }

        let mut changed_future = input.clone();
        changed_future[2 * model_dim as usize..].copy_from_slice(&synthetic_input(
            254,
            model_dim,
            case as f32 + 1024.0,
        ));
        let mut future_state = AttentionState::create_empty(&paged.attention, Some(8192), &context).unwrap();
        let future_out = run_live_step(&context, &paged.attention, &mut future_state, &changed_future, 256);
        let first_rows = 2 * model_dim as usize;
        assert_eq!(
            &paged_out[..first_rows],
            &future_out[..first_rows],
            "future K/V rows must not affect earlier causal outputs for head_dim={}",
            paged.config.head_dim
        );

        let _ = fs::remove_file(&paged.weights_path);
        let _ = fs::remove_file(&legacy.weights_path);
        let _ = (&paged.indexer, &legacy.indexer);
    }
}

#[uzu_test]
fn live_paged_state_rewind_unmaps_sparse_pages() {
    let context = create_context::<Metal>();
    if !context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS) {
        return;
    }
    let fixture = make_fixture(&context, 128, "auto", false, None);
    let mut state = AttentionState::create_empty(&fixture.attention, Some(8192), &context).unwrap();
    let sparse = (state.kv.k_codes.as_ref() as &dyn Any)
        .downcast_ref::<<Metal as Backend>::SparseBuffer>()
        .expect("paged K buffer uses sparse mapping");
    assert_eq!(sparse.mapped_page_count(), 0);
    append_test_kv_rows(&context, &fixture, &mut state, 2048, 0);
    append_test_kv_rows(&context, &fixture, &mut state, 2048, 2048);
    append_test_kv_rows(&context, &fixture, &mut state, 8, 4096);
    let peak_pages = (state.kv.k_codes.as_ref() as &dyn Any)
        .downcast_ref::<<Metal as Backend>::SparseBuffer>()
        .unwrap()
        .mapped_page_count();
    assert!(peak_pages >= 3, "multiple 256 KiB pages should be mapped, got {peak_pages}");
    let reclaimed = state.rewind_kv(16, 16, true).unwrap();
    assert!(reclaimed >= 2 * 262_144, "expected at least two freed pages, reclaimed {reclaimed}");
    let after = (state.kv.k_codes.as_ref() as &dyn Any)
        .downcast_ref::<<Metal as Backend>::SparseBuffer>()
        .unwrap()
        .mapped_page_count();
    assert!(after < peak_pages, "rewind should unmap retired paged KV buffers");
    let mut reference = AttentionState::create_empty(&fixture.attention, Some(8192), &context).unwrap();
    append_test_kv_rows(&context, &fixture, &mut reference, 16, 0);
    let input = synthetic_input(1, fixture.model_dim, 53.0);
    let actual = run_live_step(&context, &fixture.attention, &mut state, &input, 1);
    let expected = run_live_step(&context, &fixture.attention, &mut reference, &input, 1);
    compare_outputs("paged decode after Anchor C0 rewind", &expected, &actual);
    let _ = fs::remove_file(&fixture.weights_path);
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn live_paged_ane_import_packs_sliding_and_sliced_full_attention() {
    use crate::backends::ane::AneLfm3LayerPrefillState;

    let context = create_context::<Metal>();
    for (sequence_length, window) in [(2655u32, Some(256)), (5000u32, None)] {
        let fixture = make_fixture(&context, 128, "auto", false, window);
        let row_stride = (fixture.config.num_heads + 2 * fixture.config.num_groups) * fixture.config.head_dim
            + fixture.config.num_heads;
        let mut rows = vec![bf16::ZERO; sequence_length as usize * row_stride as usize];
        for token in 0..sequence_length as usize {
            for channel in 0..row_stride as usize {
                rows[token * row_stride as usize + channel] = bf16::from_f32(((token + channel) as f32 * 0.013).sin());
            }
        }
        let mut state = AttentionState::create_empty(&fixture.attention, Some(8192), &context).unwrap();
        let mut command = context.create_command_buffer(None, None).unwrap();
        let imported = <Attention<Metal> as Mixer<Metal>>::import_ane_prefill_state(
            &fixture.attention,
            &mut state,
            &AneLfm3LayerPrefillState::Attention {
                qkvg_rows: rows,
                row_stride: row_stride as usize,
            },
            sequence_length,
            &mut command,
        )
        .unwrap();
        assert!(imported);
        assert_eq!(state.cache().prefix_len(), sequence_length);
        if let Some(sparse) = (state.kv.k_codes.as_ref() as &dyn Any).downcast_ref::<<Metal as Backend>::SparseBuffer>()
        {
            let mapped = sparse.mapped_page_count();
            assert!(mapped > 0, "ANE import must map paged KV storage");
            if window.is_some() {
                assert_eq!(mapped, 1, "trailing 256-token import fits within one active 256 KiB page");
            } else {
                assert_eq!(mapped, 3, "full 5,000-token import occupies three active pages");
            }
        }
        let readback_size = state.kv.k_codes.size();
        let mut packed_readback = context.create_buffer_gpu(readback_size).unwrap();
        command.encode_copy(&*state.kv.k_codes, &mut packed_readback);
        block_on(command.end_encoding().submit().wait_until_completed()).unwrap();
        let packed: Vec<u8> = buffer_to_vec::<Metal, u8>(&context, &packed_readback);
        assert!(packed.iter().any(|&byte| byte != 0), "ANE-imported values should be packed into paged K storage");

        let input = synthetic_input(1, fixture.model_dim, 17.0);
        let output = run_live_step(&context, &fixture.attention, &mut state, &input, 1);
        assert!(output.iter().all(|value| value.to_f32().is_finite()), "post-import decode should be finite");
        assert_eq!(state.cache().prefix_len(), sequence_length + 1);
        let _ = fs::remove_file(&fixture.weights_path);
    }
}

#[uzu_test]
fn live_paged_rejects_branching_trie() {
    use crate::backends::common::gpu_types::trie::TrieNode as GpuTrieNode;

    let context = create_context::<Metal>();
    for (head_dim, selection, qsa, window) in [(128, "auto", false, Some(256)), (256, "paged", true, None)] {
        let fixture = make_fixture(&context, head_dim, selection, qsa, window);
        let mut state = AttentionState::create_empty(&fixture.attention, Some(8192), &context).unwrap();
        let rows = 4u32;
        state.prepare(0, rows).unwrap();
        let input = synthetic_input(rows, fixture.model_dim, 9.0);
        let trie_nodes: Vec<GpuTrieNode> = bytemuck::cast_slice::<[u32; 4], GpuTrieNode>(&[
            [0, 3, 0, u32::MAX],
            [1, 1, 1, 0],
            [2, 3, 1, 0],
            [3, 3, 2, 2],
        ])
        .to_vec();
        let mut command = context.create_command_buffer(None, None).unwrap();
        let mut input_scratch =
            command.allocate_scratch(size_for_shape(&[rows, fixture.model_dim], DataType::BF16)).unwrap();
        let input_const = command.allocate_constant_from_slice(&input).unwrap();
        command.encode_copy(&input_const, &mut input_scratch);
        let trie_buf = crate::tests::helpers::create_buffer_with_data::<Metal, u32>(
            &context,
            bytemuck::cast_slice(&trie_nodes),
        );
        let batch = BatchTopology::trie(trie_buf, rows, false);
        let result = fixture.attention.encode(
            SublayerInput::Single(input_scratch),
            &batch,
            Some(MaybeMut::Mut(&mut state as &mut dyn MixerState<Metal>)),
            &mut command,
        );
        assert!(
            matches!(result, Err(MixerEncodeError::Attention(AttentionEncodeError::UnsupportedConfiguration(_)))),
            "expected UnsupportedConfiguration for paged head_dim={head_dim} selection={selection} with trie"
        );
        assert_eq!(state.cache().prefix_len(), 0, "rejected trie must not advance cache");
        let _ = fs::remove_file(&fixture.weights_path);
    }
}

#[uzu_test]
fn live_paged_swa_matches_non_paged_past_window() {
    let context = create_context::<Metal>();
    let window = Some(256u32);
    for selection in ["auto", "paged"] {
        let paged = make_fixture(&context, 128, selection, false, window);
        let legacy = make_fixture(&context, 128, "int8_wht", false, window);
        let model_dim = paged.model_dim;

        // Scenario A: fill 256 tokens, then step past the 256-token window across multiple chunk sizes.
        let mut paged_state = AttentionState::create_empty(&paged.attention, Some(8192), &context).unwrap();
        let mut legacy_state = AttentionState::create_empty(&legacy.attention, Some(8192), &context).unwrap();
        assert!(
            paged_state.cache().ring_params().is_none(),
            "paged SWA tracks linear positions (ring_capacity=None in KVCacheState)"
        );
        assert_eq!(paged_state.kv.sliding_window_size, window);
        assert!(legacy_state.cache().ring_params().is_some());

        let mut total = 0u32;
        for (step, rows) in [256u32, 16, 40, 1, 7].into_iter().enumerate() {
            let input = synthetic_input(rows, model_dim, total as f32 * 0.31 + step as f32);
            let paged_out = run_live_step(&context, &paged.attention, &mut paged_state, &input, rows);
            let legacy_out = run_live_step(&context, &legacy.attention, &mut legacy_state, &input, rows);
            total += rows;
            assert_eq!(paged_state.cache().prefix_len(), total);
            assert_eq!(legacy_state.cache().prefix_len(), total.min(256));
            compare_outputs(&format!("swa selection={selection} step={step} total={total} rows={rows}"), &paged_out, &legacy_out);
        }

        // Scenario B: single chunk straddling the 256-token boundary (200 + 100 + 8 = 308).
        let mut paged_wrap = AttentionState::create_empty(&paged.attention, Some(8192), &context).unwrap();
        let mut legacy_wrap = AttentionState::create_empty(&legacy.attention, Some(8192), &context).unwrap();
        let chunk0 = synthetic_input(200, model_dim, 11.0);
        let chunk1 = synthetic_input(100, model_dim, 211.0);
        let chunk2 = synthetic_input(8, model_dim, 311.0);
        for (label, chunk, rows) in [("chunk0", &chunk0, 200u32), ("chunk1", &chunk1, 100), ("chunk2", &chunk2, 8)] {
            let paged_out = run_live_step(&context, &paged.attention, &mut paged_wrap, chunk, rows);
            let legacy_out = run_live_step(&context, &legacy.attention, &mut legacy_wrap, chunk, rows);
            compare_outputs(&format!("swa wrap selection={selection} {label}"), &paged_out, &legacy_out);
        }

        // Scenario C: exact boundary eviction at window=256. Mutating token 0 must affect
        // position 255 (window [0, 255]) and must leave positions 256..260 (window >= [1, 256]) bitwise identical.
        let mut base_state = AttentionState::create_empty(&paged.attention, Some(8192), &context).unwrap();
        let mut mut_state = AttentionState::create_empty(&paged.attention, Some(8192), &context).unwrap();
        let prefix_200 = synthetic_input(200, model_dim, 41.0);
        let mut prefix_mut = prefix_200.clone();
        for val in &mut prefix_mut[..model_dim as usize] {
            *val = bf16::from_f32(-val.to_f32() * 3.0 + 1.5);
        }
        let suffix_60 = synthetic_input(60, model_dim, 241.0);
        let _ = run_live_step(&context, &paged.attention, &mut base_state, &prefix_200, 200);
        let _ = run_live_step(&context, &paged.attention, &mut mut_state, &prefix_mut, 200);
        let base_out = run_live_step(&context, &paged.attention, &mut base_state, &suffix_60, 60);
        let mut_out = run_live_step(&context, &paged.attention, &mut mut_state, &suffix_60, 60);

        let dim = model_dim as usize;
        let pos_255 = 55 * dim..56 * dim;
        let pos_256_to_259 = 56 * dim..60 * dim;
        assert_ne!(
            &base_out[pos_255.clone()],
            &mut_out[pos_255],
            "token 0 is inside position 255's window [0, 255] for selection={selection}"
        );
        assert_eq!(
            &base_out[pos_256_to_259.clone()],
            &mut_out[pos_256_to_259],
            "token 0 must be evicted for positions 256..260 for selection={selection}"
        );

        let _ = fs::remove_file(&paged.weights_path);
        let _ = fs::remove_file(&legacy.weights_path);
    }
}
