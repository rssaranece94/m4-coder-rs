use half::bf16;
use uzu_engine_macros::uzu_test;

use super::{chain_accept_points, chain_check_lengths, check_inputs, describe_mismatch, encode_values};
use crate::{
    backends::common::gpu_types::trie::TrieNode,
    data_type::DataType,
    encodable_block::mixer::delta_net::chain_verify::{last_chunk_start, linear_trie},
    speculators::prompt_lookup::build_chain,
    engine::prompt_lookup_config::{
        DEEP_VERIFY_TREE_MAX_DRAFT, DeepVerifyConfig, cap_deep_verify_to_tree,
    },
};

#[uzu_test]
fn lengths_cover_only_chains_deep_verify_can_send() {
    // 15 drafted tokens = 16 rows: always the tree path, nothing to check.
    assert!(chain_check_lengths(4).is_empty());
    assert!(chain_check_lengths(15).is_empty());
    assert_eq!(chain_check_lengths(16), vec![17]);
    assert_eq!(chain_check_lengths(31), vec![17, 32]);
    assert_eq!(chain_check_lengths(50), vec![17, 32, 40, 51]);
    assert_eq!(chain_check_lengths(63), vec![17, 32, 40, 64]);
    assert_eq!(chain_check_lengths(127), vec![17, 32, 40, 64, 128]);
    // Above the chain limit: clamped to 128 rows.
    assert_eq!(chain_check_lengths(500), vec![17, 32, 40, 64, 128]);
}

#[uzu_test]
fn accept_points_cover_both_accept_paths() {
    // 17 rows: last chunk starts at 16. Accept 14 is the longest replay of the committed state; 15 swaps in the spare
    // (already at row 16, nothing left to advance); 16 swaps in the spare advanced over row 16.
    assert_eq!(chain_accept_points(17), vec![0, 1, 8, 14, 15, 16]);
    assert_eq!(chain_accept_points(40), vec![0, 1, 15, 16, 17, 30, 31, 32, 38, 39]);
    assert_eq!(chain_accept_points(128), vec![0, 1, 15, 16, 17, 56, 110, 111, 112, 126, 127]);
    assert_eq!(chain_accept_points(1), vec![0]);
    assert!(chain_accept_points(0).is_empty());
    for n in [17, 32, 40, 51, 64, 128] {
        let points = chain_accept_points(n);
        let boundary = last_chunk_start(n);
        assert!(points.iter().all(|&a| a < n));
        assert_eq!(*points.last().unwrap(), n - 1);
        // Both accept paths are exercised, including the longest replay.
        assert!(points.contains(&(boundary - 2)), "n={n}: longest replay");
        assert!(points.contains(&(boundary - 1)), "n={n}: first spare swap");
    }
}

/// The check's verify trie must be the trie a real prompt-lookup pass sends for the same chain, or the check and the
/// reference could agree on a layout production never uses.
#[uzu_test]
fn linear_trie_matches_the_prompt_lookup_chain() {
    for n in [1usize, 2, 16, 17, 40, 128] {
        let draft: Vec<u64> = (1..n as u64).collect();
        let (nodes, _, _) = build_chain(0, &draft, n, 0, 0, false);
        let trie = linear_trie(n as u32);
        assert_eq!(bytemuck::cast_slice::<TrieNode, u8>(&trie), bytemuck::cast_slice::<TrieNode, u8>(&nodes), "n={n}");
    }
}

#[uzu_test]
fn values_encode_per_data_type() {
    let values = [1.0f32, -0.5, 0.25];
    let bf = encode_values(DataType::BF16, &values).unwrap();
    assert_eq!(bf.len(), 6);
    assert_eq!(bytemuck::cast_slice::<u8, bf16>(&bf)[1], bf16::from_f32(-0.5));
    assert_eq!(encode_values(DataType::F16, &values).unwrap().len(), 6);
    assert_eq!(encode_values(DataType::F32, &values).unwrap(), bytemuck::cast_slice::<f32, u8>(&values).to_vec());
    assert!(encode_values(DataType::I8, &values).is_none());
}

#[uzu_test]
fn inputs_are_deterministic_per_layer_and_bounded() {
    let a = check_inputs(3, 4, 10, 8, 16);
    let b = check_inputs(3, 4, 10, 8, 16);
    let c = check_inputs(4, 4, 10, 8, 16);
    assert_eq!(a, b);
    assert_ne!(a.0, c.0);
    assert_eq!((a.0.len(), a.1.len(), a.2.len()), (40, 8, 16));
    assert!(a.0.iter().all(|v| v.abs() <= 1.0));
    assert!(a.2.iter().all(|v| v.abs() <= 0.05));
}

#[uzu_test]
fn mismatch_detail_names_the_first_differing_byte() {
    assert_eq!(describe_mismatch("x", &[1, 2, 3], &[1, 2, 3]), None);
    assert_eq!(describe_mismatch("layer 0 o", &[1, 2, 3], &[1, 9, 3]).unwrap(), "layer 0 o byte 1 of 3/3");
    // A length difference is a mismatch too.
    assert_eq!(describe_mismatch("k", &[1, 2], &[1, 2, 3]).unwrap(), "k byte 2 of 2/3");
}

#[uzu_test]
fn cap_keeps_deep_verify_on_the_tree_path() {
    let deep = DeepVerifyConfig {
        max_draft: 127,
        min_match: 24,
    };
    let capped = cap_deep_verify_to_tree(deep);
    assert_eq!(capped.max_draft, DEEP_VERIFY_TREE_MAX_DRAFT);
    assert_eq!(capped.min_match, 24);
    assert!(chain_check_lengths(capped.max_draft).is_empty());
    let shallow = DeepVerifyConfig {
        max_draft: 8,
        min_match: 4,
    };
    assert_eq!(cap_deep_verify_to_tree(shallow), shallow);
}

/// The check on a real (synthetic-weight) DeltaNet layer, built through `Transformer::new` like a loaded model: every
/// probe at every length must be bit-equal.
#[cfg(not(target_arch = "wasm32"))]
#[uzu_test]
fn chain_check_passes_on_a_loaded_deltanet_layer() {
    use crate::{
        backends::common::Backend,
        encodable_block::{state_snapshot_test::build_qwen4_config_and_weights, transformer::Transformer},
        safetensors::ParameterLoader,
        tests::helpers::{create_context, for_each_non_cpu_backend},
    };

    let (config, weights_path) = build_qwen4_config_and_weights("qwen4-chain-check");
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
        let tally = runtime.block_on(async {
            let loader = ParameterLoader::<B>::new(&weights_path, &context).await.expect("load synthetic safetensors");
            let transformer =
                Transformer::new(DataType::BF16, DataType::BF16, None, &config, None, &loader.tree(), &context)
                    .await
                    .unwrap_or_else(|e| panic!("construct Transformer failed: {e}"));
            let started = std::time::Instant::now();
            let tally = transformer.check_chain_verify(&context, &chain_check_lengths(127)).await;
            eprintln!("[chain-check test] {} in {:.2} s", B::NAME, started.elapsed().as_secs_f64());
            tally
        });
        let tally = tally.expect("the synthetic Qwen4 model has a DeltaNet layer with tree verify");
        eprintln!("{}", tally.log_line());
        // 5 lengths x 2 start states x (1 output probe + accept points).
        let per_state: usize = chain_check_lengths(127).iter().map(|&n| 1 + chain_accept_points(n).len()).sum();
        assert_eq!(tally.probes, 2 * per_state, "{}", tally.log_line());
        assert!(tally.passed(), "{}", tally.log_line());
    });
    let _ = std::fs::remove_file(&weights_path);
}
