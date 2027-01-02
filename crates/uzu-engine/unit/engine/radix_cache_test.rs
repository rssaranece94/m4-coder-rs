use std::{
    fs,
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

use futures::executor::block_on;
use half::bf16;
use serde_json::json;
use uzu_engine_macros::uzu_test;

use super::{
    CheckpointAnchorKind, CheckpointError, CheckpointId, CheckpointLayerSpec, CheckpointPolicy, CheckpointTier,
    DEFAULT_TIER2_CHECKPOINT_MAX_BYTES, HybridPrefixCoordinator, MAX_PERIODIC_CHECKPOINT_INTERVAL,
    MIN_PERIODIC_CHECKPOINT_INTERVAL, RadixMatch, TieredCheckpointConfig, TieredCheckpointManager, UnifiedRadixCache,
    checkpoints::TestHookPoint, parse_tier2_max_mb,
};
use crate::{
    backends::common::{
        Backend, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
    },
    config::{
        activation::{AnyActivation, silu::SiLU},
        linear::LinearConfig,
        mlp::{AnyMLPConfig, dense_mlp::DenseMLPConfig},
        normalization::{NormalizationConfig, UpcastMode},
        residual::{AnyResidualConfig, gated::GatedResidualConfig},
        rope::{AnyRoPEConfig, unscaled_rope::UnscaledRoPEConfig},
        token_mixer::{
            AnyTokenMixerConfig,
            attention::{AttentionConfig, HeadNormConfig},
            convolutions::SeparableCausalConvConfig,
            delta_net::DeltaNetConfig,
        },
        transformer::TransformerConfig,
        transformer_layer::{MixerSublayerConfig, MlpSublayerConfig, SublayerConfigCommon, TransformerLayerConfig},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        transformer::{Transformer, TransformerState},
    },
    engine::governor::{MemoryGovernor, MemoryGovernorConfig},
    safetensors::ParameterLoader,
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend},
    utils::size_for_shape::size_for_shape,
};

fn make_token_stream(
    seed: u64,
    len: usize,
) -> Vec<u64> {
    (0..len).map(|i| seed.wrapping_mul(1_000_003).wrapping_add(i as u64 + 1)).collect()
}

#[uzu_test]
fn radix_tree_hybrid_prefix_match_and_branch_junction() {
    // Verify policy clamping to 8K..=16K and classification rules.
    let low_policy = CheckpointPolicy::with_periodic_interval(1024);
    assert_eq!(low_policy.periodic_interval_tokens, MIN_PERIODIC_CHECKPOINT_INTERVAL);
    let high_policy = CheckpointPolicy::with_periodic_interval(65_536);
    assert_eq!(high_policy.periodic_interval_tokens, MAX_PERIODIC_CHECKPOINT_INTERVAL);
    // Above 64K tokens, periodic capture throttles to high_context_interval_tokens (default 65,536).
    assert!(!high_policy.should_capture_periodic(65_536, 81_920));
    assert!(high_policy.should_capture_periodic(65_536, 131_072));
    assert!(high_policy.should_capture_periodic(0, 16_384));
    let policy = CheckpointPolicy::with_periodic_interval(8_192);
    assert_eq!(policy.classify_checkpoint(false, 0, 512, false), Some(CheckpointAnchorKind::PinnedAnchorC0));
    assert_eq!(policy.classify_checkpoint(true, 512, 8_704, false), Some(CheckpointAnchorKind::PeriodicBoundary));
    assert_eq!(policy.classify_checkpoint(true, 8_704, 10_000, true), Some(CheckpointAnchorKind::BranchJunction));

    let mut tree = UnifiedRadixCache::new(16);
    let trunk = make_token_stream(7, 17_000);

    let c0 = CheckpointId(100);
    let c1 = CheckpointId(101);
    let c2 = CheckpointId(102);

    tree.insert_prefix(&trunk[..512], Some(CheckpointAnchorKind::PinnedAnchorC0), Some(c0));
    tree.insert_prefix(&trunk[..8_192], Some(CheckpointAnchorKind::PeriodicBoundary), Some(c1));
    tree.insert_prefix(&trunk[..16_384], Some(CheckpointAnchorKind::PeriodicBoundary), Some(c2));
    tree.insert_prefix(&trunk[..17_000], Some(CheckpointAnchorKind::Frontier), None);

    // 1. Divergence before C0 (token 400): must NOT return C0 from token 512.
    let mut pre_c0_query = trunk[..450].to_vec();
    pre_c0_query[400] ^= 0xDEAD_BEEF;
    let m_pre_c0 = tree.match_prefix(&pre_c0_query);
    assert_eq!(m_pre_c0.matched_tokens, 400);
    assert_eq!(m_pre_c0.matched_node, tree.root());
    assert_eq!(m_pre_c0.nearest_checkpoint_id, None);
    assert_eq!(m_pre_c0.checkpoint_token_len, 0);
    assert_eq!(m_pre_c0.replay_tokens_start, 0);

    // 2. Divergence mid-edge between C0 (512) and C1 (8192) at token 5000:
    // must match 5000 tokens for KV accounting, but rewind DeltaNet state to C0 (512), NEVER C1!
    let mut mid_query = trunk[..5_200].to_vec();
    mid_query[5_000] ^= 0xCAFE_BABE;
    let m_mid = tree.match_prefix(&mid_query);
    assert_eq!(m_mid.matched_tokens, 5_000);
    assert_eq!(m_mid.nearest_checkpoint_id, Some(c0));
    assert_eq!(m_mid.checkpoint_token_len, 512);
    assert_eq!(m_mid.replay_tokens_start, 512);

    // 3. Divergence mid-turn at token 12000 (between C1=8192 and C2=16384).
    let mut retry_branch = trunk[..12_600].to_vec();
    for (idx, tok) in retry_branch[12_000..].iter_mut().enumerate() {
        *tok = 900_000_000 + idx as u64;
    }

    // Matching before splitting still resolves nearest preceding checkpoint C1 at 8192.
    let m_before_split = tree.match_prefix(&retry_branch);
    assert_eq!(m_before_split.matched_tokens, 12_000);
    assert_eq!(m_before_split.nearest_checkpoint_id, Some(c1));
    assert_eq!(m_before_split.checkpoint_token_len, 8_192);
    assert_eq!(m_before_split.replay_tokens_start, 8_192);

    // Explicit split_at_divergence creates a BranchJunction at 12000 without moving C2 upward.
    let split_match = tree.split_at_divergence(&trunk[..12_000]);
    assert_eq!(split_match.matched_tokens, 12_000);
    assert_eq!(tree.node(split_match.matched_node).and_then(|n| n.anchor), Some(CheckpointAnchorKind::BranchJunction));
    assert_eq!(tree.node(split_match.matched_node).and_then(|n| n.checkpoint_id), None);
    assert_eq!(split_match.nearest_checkpoint_id, Some(c1));
    assert_eq!(split_match.checkpoint_token_len, 8_192);

    // Insert the diverged retry branch; original C2 at 16384 stays intact.
    let branch_insert = tree.insert_prefix(&retry_branch, Some(CheckpointAnchorKind::Frontier), None);
    let m_orig_trunk = tree.match_prefix(&trunk);
    assert_eq!(m_orig_trunk.matched_tokens, 17_000);
    assert_eq!(m_orig_trunk.nearest_checkpoint_id, Some(c2));
    assert_eq!(m_orig_trunk.checkpoint_token_len, 16_384);

    // Querying a retry prefix of 12400 tokens on the diverged branch rewinds to C1 (8192).
    let m_retry = tree.match_prefix(&retry_branch[..12_400]);
    assert_eq!(m_retry.matched_tokens, 12_400);
    assert_eq!(m_retry.nearest_checkpoint_id, Some(c1));
    assert_eq!(m_retry.checkpoint_token_len, 8_192);
    assert_eq!(m_retry.replay_tokens_start, 8_192);

    // Verify logical KV pages are shared cleanly across the junction (12000 / 16 = 750 pages).
    let junction_pages = tree.collect_kv_pages(split_match.matched_node);
    let branch_pages = tree.collect_kv_pages(branch_insert.matched_node);
    let orig_pages = tree.collect_kv_pages(m_orig_trunk.matched_node);
    assert_eq!(junction_pages.len(), 12_000 / 16);
    assert_eq!(branch_pages.len(), 12_600 / 16);
    assert_eq!(&branch_pages[..junction_pages.len()], junction_pages.as_slice());
    assert_eq!(&orig_pages[..junction_pages.len()], junction_pages.as_slice());

    // Attaching a branch checkpoint at 12000 promotes subsequent retries to rewind to 12000.
    let c_branch = CheckpointId(103);
    tree.insert_prefix(&trunk[..12_000], Some(CheckpointAnchorKind::BranchJunction), Some(c_branch));
    let m_retry_with_ckpt: RadixMatch = tree.match_prefix(&retry_branch[..12_400]);
    assert_eq!(m_retry_with_ckpt.matched_tokens, 12_400);
    assert_eq!(m_retry_with_ckpt.nearest_checkpoint_id, Some(c_branch));
    assert_eq!(m_retry_with_ckpt.checkpoint_token_len, 12_000);
    assert_eq!(m_retry_with_ckpt.replay_tokens_start, 12_000);
}

#[uzu_test]
fn radix_tree_never_evicts_pinned_anchor_c0() {
    let mut tree = UnifiedRadixCache::new(16);
    let base = make_token_stream(11, 512);
    let c0 = CheckpointId(1);
    let c0_match = tree.insert_prefix(&base, Some(CheckpointAnchorKind::PinnedAnchorC0), Some(c0));

    // Add an explicitly pinned branch that must also survive eviction.
    let mut pinned_branch = base.clone();
    pinned_branch.extend_from_slice(&make_token_stream(999, 64));
    let c_pinned = CheckpointId(2);
    let pinned_match = tree.insert_prefix(&pinned_branch, Some(CheckpointAnchorKind::BranchJunction), Some(c_pinned));
    assert!(tree.pin(pinned_match.matched_node));

    // Insert 40 unpinned branches with checkpoints.
    for i in 0..40u64 {
        let mut seq = base.clone();
        seq.extend_from_slice(&make_token_stream(10_000 + i, 32));
        tree.insert_prefix(&seq, Some(CheckpointAnchorKind::Frontier), Some(CheckpointId(100 + i)));
    }

    // Touch C0 again before eviction; evict down to 4 nodes (root + C0 + pinned + 1 unpinned),
    // then aggressively down to 1 (must stop at the 3 protected nodes without evicting C0 or pinned).
    assert_eq!(tree.match_prefix(&base).nearest_checkpoint_id, Some(c0));
    let mut evicted = tree.evict_lru_except_pinned(4);
    assert_eq!(evicted.len(), 39);
    assert_eq!(tree.stats().total_nodes, 4);

    let evicted_rest = tree.evict_lru_except_pinned(1);
    assert_eq!(evicted_rest.len(), 1);
    assert_eq!(tree.stats().total_nodes, 3);
    evicted.extend(evicted_rest);
    assert_eq!(evicted.len(), 40);
    for ckpt in &evicted {
        assert_ne!(*ckpt, c0);
        assert_ne!(*ckpt, c_pinned);
    }

    // Anchor C0 and the explicitly pinned node remain intact and matchable.
    assert!(tree.node(c0_match.matched_node).is_some());
    assert!(tree.node(pinned_match.matched_node).is_some());
    let m_c0 = tree.match_prefix(&base);
    assert_eq!(m_c0.matched_tokens, 512);
    assert_eq!(m_c0.nearest_checkpoint_id, Some(c0));
    let m_pinned = tree.match_prefix(&pinned_branch);
    assert_eq!(m_pinned.matched_tokens, 576);
    assert_eq!(m_pinned.nearest_checkpoint_id, Some(c_pinned));

    let stats = tree.stats();
    assert_eq!(stats.evictions, 40);
    assert_eq!(stats.pinned_nodes, 2);
}

#[uzu_test]
fn tiered_checkpoint_16_hot_slots_and_2_slot_async_offload() {
    for_each_backend!(|B| run_tiered_checkpoint_test::<B>());
}

fn make_layer_bytes(
    ckpt_idx: u64,
    layer_idx: usize,
    len_bytes: usize,
    salt: u8,
) -> Vec<u8> {
    (0..len_bytes)
        .map(|i| {
            ((ckpt_idx.wrapping_mul(31) ^ (layer_idx as u64).wrapping_mul(17) ^ (i as u64) ^ u64::from(salt)) & 0xFF)
                as u8
        })
        .collect()
}

fn run_tiered_checkpoint_test<B: Backend>() {
    let context = create_context::<B>();
    let governor = MemoryGovernor::new(MemoryGovernorConfig::m4_pro_48gb());

    let layer_specs = vec![
        CheckpointLayerSpec {
            primary_bytes: 2048,
            secondary_bytes: Some(512),
        },
        CheckpointLayerSpec {
            primary_bytes: 1024,
            secondary_bytes: None,
        },
    ];
    let slot_bytes: usize = layer_specs.iter().map(CheckpointLayerSpec::total_bytes).sum();
    let config = TieredCheckpointConfig::default();
    assert_eq!(config.hot_gpu_slots, 4);
    assert_eq!(config.staging_ring_slots, 1);

    {
        let manager = TieredCheckpointManager::<B>::new(
            Arc::clone(&context),
            Arc::clone(&governor),
            layer_specs.clone(),
            config.clone(),
        )
        .expect("create tiered checkpoint manager");

        // Verify MemoryGovernor accounting covers (4 hot + 1 staging) * slot_bytes under this
        // manager's unique model id (prefixed with "deltanet_checkpoints").
        let expected_reserved = (4 + 1) * slot_bytes;
        assert_eq!(manager.reserved_bytes(), expected_reserved);
        assert!(manager.governor_model_id().starts_with("deltanet_checkpoints"));
        let gov_snap = governor.snapshot();
        assert_eq!(gov_snap.per_model_bytes.get(manager.governor_model_id()), Some(&expected_reserved));
        assert_eq!(gov_snap.logical_reserved_bytes, expected_reserved);

        // Save 20 checkpoints: C0 (PinnedAnchorC0) + C1..C19 (unpinned).
        // With 4 hot slots (1 pinned + 3 unpinned), C1..=C16 offload through the 1-slot staging ring to Tier 2.
        let mut expected_payloads: Vec<(Vec<u8>, Option<Vec<u8>>, Vec<u8>)> = Vec::with_capacity(20);
        for idx in 0..20u64 {
            let l0_pri = make_layer_bytes(idx, 0, 2048, 0x11);
            let l0_sec = make_layer_bytes(idx, 0, 512, 0x22);
            let l1_pri = make_layer_bytes(idx, 1, 1024, 0x33);

            let src_l0_pri = create_buffer_with_data::<B, u8>(&context, &l0_pri);
            let src_l0_sec = create_buffer_with_data::<B, u8>(&context, &l0_sec);
            let src_l1_pri = create_buffer_with_data::<B, u8>(&context, &l1_pri);
            let refs = [(&src_l0_pri, Some(&src_l0_sec)), (&src_l1_pri, None)];

            let anchor = if idx == 0 {
                Some(CheckpointAnchorKind::PinnedAnchorC0)
            } else {
                Some(CheckpointAnchorKind::PeriodicBoundary)
            };
            let tier = manager.save_checkpoint(CheckpointId(idx), anchor, &refs).expect("save checkpoint");
            assert_eq!(tier, CheckpointTier::HotGpu);
            expected_payloads.push((l0_pri, Some(l0_sec), l1_pri));
        }

        // Wait for background worker to drain the 2-slot staging ring into Tier 2 host RAM.
        manager.flush_async_offloads();

        let stats = manager.stats();
        assert_eq!(stats.hot_gpu_slots_total, 4);
        assert_eq!(stats.hot_gpu_slots_used, 4);
        assert_eq!(stats.hot_gpu_slots_pinned, 1);
        assert_eq!(stats.staging_ring_slots_total, 1);
        assert_eq!(stats.staging_ring_slots_busy, 0);
        assert_eq!(stats.pending_offloads, 0);
        assert_eq!(stats.cold_host_snapshots, 16);
        assert_eq!(stats.cold_host_bytes, 16 * slot_bytes);
        assert_eq!(stats.offloads_completed, 16);

        // Governor reservation never exceeded the wired pool size ((4 + 1) * slot_bytes).
        assert_eq!(governor.snapshot().logical_reserved_bytes, expected_reserved);

        // Anchor C0 stayed pinned in Tier 1; C1..=C16 are in Tier 2; C17..=C19 are in Tier 1.
        assert_eq!(manager.tier_of(CheckpointId(0)), Some(CheckpointTier::HotGpu));
        for idx in 1..=16u64 {
            assert_eq!(manager.tier_of(CheckpointId(idx)), Some(CheckpointTier::ColdHost));
        }
        for idx in 17..=19u64 {
            assert_eq!(manager.tier_of(CheckpointId(idx)), Some(CheckpointTier::HotGpu));
        }

        // Verify Anchor C0 hits Tier 1 directly with bit-exact bytes.
        {
            let lease_c0 = manager.get_or_promote(CheckpointId(0)).expect("C0 hit");
            assert_eq!(lease_c0.tier_before_access(), CheckpointTier::HotGpu);
            let actual_l0_pri = buffer_to_vec::<B, u8>(&context, &lease_c0[0].0);
            let actual_l0_sec = buffer_to_vec::<B, u8>(&context, lease_c0[0].1.as_ref().unwrap());
            let actual_l1_pri = buffer_to_vec::<B, u8>(&context, &lease_c0[1].0);
            assert_eq!(actual_l0_pri, expected_payloads[0].0);
            assert_eq!(Some(actual_l0_sec), expected_payloads[0].1);
            assert_eq!(actual_l1_pri, expected_payloads[0].2);
        }

        // Promote cold C1 from Tier 2 back to Tier 1; verify bit-exact promotion and eviction of C17.
        {
            let lease_c1 = manager.get_or_promote(CheckpointId(1)).expect("promote C1");
            assert_eq!(lease_c1.tier_before_access(), CheckpointTier::ColdHost);
            let actual_l0_pri = buffer_to_vec::<B, u8>(&context, &lease_c1[0].0);
            let actual_l0_sec = buffer_to_vec::<B, u8>(&context, lease_c1[0].1.as_ref().unwrap());
            let actual_l1_pri = buffer_to_vec::<B, u8>(&context, &lease_c1[1].0);
            assert_eq!(actual_l0_pri, expected_payloads[1].0);
            assert_eq!(Some(actual_l0_sec), expected_payloads[1].1);
            assert_eq!(actual_l1_pri, expected_payloads[1].2);
        }
        manager.flush_async_offloads();
        assert_eq!(manager.tier_of(CheckpointId(1)), Some(CheckpointTier::HotGpu));
        assert_eq!(manager.tier_of(CheckpointId(17)), Some(CheckpointTier::ColdHost));
        assert_eq!(manager.tier_of(CheckpointId(0)), Some(CheckpointTier::HotGpu));
        assert_eq!(manager.stats().promotions_completed, 1);

        // Verify restore_into copies cold C2 directly into destination GPU buffers bit-exactly.
        let mut dst_l0_pri = create_buffer::<B, u8>(&context, 2048);
        let mut dst_l0_sec = create_buffer::<B, u8>(&context, 512);
        let mut dst_l1_pri = create_buffer::<B, u8>(&context, 1024);
        let restored_from = manager
            .restore_into(CheckpointId(2), &mut [(&mut dst_l0_pri, Some(&mut dst_l0_sec)), (&mut dst_l1_pri, None)])
            .expect("restore_into C2");
        assert_eq!(restored_from, CheckpointTier::ColdHost);
        assert_eq!(buffer_to_vec::<B, u8>(&context, &dst_l0_pri), expected_payloads[2].0);
        assert_eq!(Some(buffer_to_vec::<B, u8>(&context, &dst_l0_sec)), expected_payloads[2].1);
        assert_eq!(buffer_to_vec::<B, u8>(&context, &dst_l1_pri), expected_payloads[2].2);

        // Verify synchronous capture_host_snapshot & restore_host_snapshot determinism.
        let snap_layers = vec![
            (make_layer_bytes(42, 0, 2048, 0x7A), Some(make_layer_bytes(42, 0, 512, 0x8B))),
            (make_layer_bytes(42, 1, 1024, 0x9C), None),
        ];
        manager
            .restore_host_snapshot(
                CheckpointId(42),
                Some(CheckpointAnchorKind::Frontier),
                &[(snap_layers[0].0.as_slice(), snap_layers[0].1.as_deref()), (snap_layers[1].0.as_slice(), None)],
            )
            .expect("restore_host_snapshot");
        let captured = manager.capture_host_snapshot(CheckpointId(42)).expect("capture_host_snapshot");
        assert_eq!(captured, snap_layers);
        manager.flush_async_offloads();
        assert_eq!(manager.tier_of(CheckpointId(0)), Some(CheckpointTier::HotGpu));

        // Verify MemoryGovernor blocks a second manager if wired limit would be exceeded.
        let tight_gov = MemoryGovernor::new(MemoryGovernorConfig::with_wired_limit_bytes(slot_bytes * 4));
        let err = TieredCheckpointManager::<B>::new(Arc::clone(&context), Arc::clone(&tight_gov), layer_specs, config);
        assert!(err.is_err());
        assert_eq!(tight_gov.snapshot().logical_reserved_bytes, 0);
    }

    // Dropping TieredCheckpointManager releases its MemoryGovernor reservation cleanly.
    let after_drop = governor.snapshot();
    assert_eq!(after_drop.logical_reserved_bytes, 0);
    assert!(after_drop.per_model_bytes.is_empty());
}

#[uzu_test]
fn parse_hot_gpu_slots_defaults_and_rejects_invalid() {
    use crate::engine::radix_cache::checkpoints::{DEFAULT_HOT_GPU_SLOTS, parse_hot_gpu_slots};

    assert_eq!(DEFAULT_HOT_GPU_SLOTS, 4);
    assert_eq!(parse_hot_gpu_slots(None), 4);
    assert_eq!(parse_hot_gpu_slots(Some("")), 4);
    assert_eq!(parse_hot_gpu_slots(Some("  ")), 4);
    assert_eq!(parse_hot_gpu_slots(Some("16")), 16);
    assert_eq!(parse_hot_gpu_slots(Some(" 8 ")), 8);
    assert_eq!(parse_hot_gpu_slots(Some("0")), 4);
    assert_eq!(parse_hot_gpu_slots(Some("invalid")), 4);
}

static GATE3_FILE_ID: AtomicU64 = AtomicU64::new(0);

struct Gate3SafetensorsBuilder {
    metadata: serde_json::Map<String, serde_json::Value>,
    tensors: serde_json::Map<String, serde_json::Value>,
    data: Vec<u8>,
    seed: u64,
}

impl Gate3SafetensorsBuilder {
    fn new() -> Self {
        Self {
            metadata: serde_json::Map::new(),
            tensors: serde_json::Map::new(),
            data: Vec::new(),
            seed: 1,
        }
    }

    fn next_seed(&mut self) -> f32 {
        let s = self.seed as f32;
        self.seed += 1;
        s
    }

    fn add_bf16_linear(
        &mut self,
        prefix: &str,
        out_dim: u32,
        in_dim: u32,
        amplitude: f32,
    ) {
        const FULL_PRECISION_SPEC: &str = r#"{"type": "FullPrecisionSpec", "layout": "output_input"}"#;
        self.metadata
            .insert(format!("{prefix}.weights.spec"), serde_json::Value::String(FULL_PRECISION_SPEC.to_string()));
        let count = out_dim as usize * in_dim as usize;
        let seed = self.next_seed();
        let start = self.data.len();
        for i in 0..count {
            let angle = (i as f32 * 0.137 + seed * 0.71) % 6.283185;
            let val = bf16::from_f32(amplitude * angle.sin());
            self.data.extend_from_slice(&val.to_bits().to_le_bytes());
        }
        self.tensors.insert(
            format!("{prefix}.weights.weights"),
            json!({
                "dtype": DataType::BF16,
                "shape": [out_dim, in_dim],
                "data_offsets": [start, self.data.len()],
            }),
        );
    }

    fn add_f32_tensor(
        &mut self,
        name: &str,
        shape: &[u32],
        values: impl FnOnce(usize) -> Vec<f32>,
    ) {
        let count = shape.iter().product::<u32>() as usize;
        let vals = values(count);
        assert_eq!(vals.len(), count);
        let start = self.data.len();
        for v in vals {
            self.data.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.insert(
            name.to_string(),
            json!({
                "dtype": DataType::F32,
                "shape": shape,
                "data_offsets": [start, self.data.len()],
            }),
        );
    }

    fn add_f32_scales(
        &mut self,
        name: &str,
        shape: &[u32],
        base: f32,
        amplitude: f32,
    ) {
        let seed = self.next_seed();
        self.add_f32_tensor(name, shape, |count| {
            (0..count).map(|i| base + amplitude * ((i as f32 * 0.23 + seed * 0.41).sin())).collect()
        });
    }

    fn write_temp(
        &self,
        tag: &str,
    ) -> PathBuf {
        let mut root = self.tensors.clone();
        root.insert("__metadata__".to_string(), serde_json::Value::Object(self.metadata.clone()));
        let header = serde_json::to_vec(&serde_json::Value::Object(root)).expect("serialize safetensors header");
        let id = GATE3_FILE_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("uzu-{tag}-{}-{id}.safetensors", std::process::id()));
        let mut bytes = Vec::with_capacity(8 + header.len() + self.data.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&self.data);
        fs::write(&path, bytes).expect("write synthetic safetensors");
        path
    }
}

fn build_synthetic_qwen4_transformer(tag: &str) -> (TransformerConfig, PathBuf) {
    let rms_norm = |scale_offset: Option<f32>| NormalizationConfig {
        epsilon: 1e-6,
        scale_offset,
        upcast_mode: UpcastMode::OnlyNormalization,
        subtract_mean: false,
        has_scale: true,
        has_biases: false,
    };
    let swiglu = AnyMLPConfig::DenseMLPConfig(DenseMLPConfig::unclipped(
        LinearConfig {},
        AnyActivation::SiLU(SiLU::default()),
        false,
        false,
    ));
    let common = SublayerConfigCommon {
        pre_norm_config: None,
        conv_config: None,
        post_norm_config: None,
        connection_config: None,
        output_conv_config: None,
    };

    let model_dim = 256u32;
    let hidden_dim = 512u32;
    let stream_count = 4u32;
    let low_rank_dim = 256u32;
    let stream_dim = stream_count * model_dim;

    let dn_num_heads = 4u32;
    let dn_num_groups = 2u32;
    let dn_head_dim = 128u32;
    let dn_value_head_dim = 128u32;
    let dn_kernel_size = 4u32;
    let dn_key_dim = dn_num_groups * dn_head_dim;
    let dn_value_dim = dn_num_heads * dn_value_head_dim;
    let dn_conv_dim = dn_key_dim * 2 + dn_value_dim;
    let dn_total_proj_dim = dn_conv_dim + dn_value_dim + dn_num_heads + dn_num_heads;

    let attn_num_heads = 4u32;
    let attn_num_groups = 2u32;
    let attn_head_dim = 256u32;

    let config = TransformerConfig {
        residual_config: AnyResidualConfig::GatedResidualConfig(GatedResidualConfig {
            ty: Default::default(),
            stream_count,
            low_rank_dim,
            norm_config: rms_norm(None),
            linear_config: LinearConfig {},
        }),
        layer_configs: Box::new([
            TransformerLayerConfig {
                prologue_configs: [].into(),
                mixer: MixerSublayerConfig {
                    common: common.clone(),
                    body_config: AnyTokenMixerConfig::DeltaNetConfig(DeltaNetConfig {
                        ty: Default::default(),
                        in_proj_config: LinearConfig {},
                        conv_config: SeparableCausalConvConfig {
                            has_biases: false,
                        },
                        out_proj_config: LinearConfig {},
                        norm_config: rms_norm(None),
                        num_heads: dn_num_heads,
                        num_groups: dn_num_groups,
                        head_dim: dn_head_dim,
                        value_head_dim: dn_value_head_dim,
                        kernel_size: dn_kernel_size,
                        output_gate: AnyActivation::SiLU(SiLU::default()),
                    }),
                },
                mlp: MlpSublayerConfig {
                    common: common.clone(),
                    body_config: swiglu.clone(),
                },
                epilogue_configs: [].into(),
                hidden_dim: None,
                kv_source_layer_index: None,
                rope_config: None,
            },
            TransformerLayerConfig {
                prologue_configs: [].into(),
                mixer: MixerSublayerConfig {
                    common: common.clone(),
                    body_config: AnyTokenMixerConfig::AttentionConfig(AttentionConfig {
                        ty: Default::default(),
                        qkvg_projection_config: LinearConfig {},
                        out_projection_config: LinearConfig {},
                        query_norm_config: Some(HeadNormConfig::Normalization(rms_norm(Some(1.0)))),
                        key_norm_config: Some(HeadNormConfig::Normalization(rms_norm(Some(1.0)))),
                        num_heads: attn_num_heads,
                        num_groups: attn_num_groups,
                        head_dim: attn_head_dim,
                        is_causal: true,
                        scale: None,
                        sliding_window_size: None,
                        logit_soft_cap: None,
                        has_sinks: false,
                        has_qkvg_biases: false,
                        has_out_biases: false,
                        has_gate: true,
                        has_per_head_gate: false,
                        normalize_values: false,
                        is_kv_sharing: false,
                        log_scaling_config: None,
                        stacked_projection_config: None,
                    }),
                },
                mlp: MlpSublayerConfig {
                    common,
                    body_config: swiglu,
                },
                epilogue_configs: [].into(),
                hidden_dim: None,
                kv_source_layer_index: None,
                rope_config: Some(AnyRoPEConfig::UnscaledRoPEConfig(UnscaledRoPEConfig {
                    ty: Default::default(),
                    base: 1_000_000.0,
                    max_sequence_length: 4096,
                    head_dim: 64,
                })),
            },
        ]),
        output_norm_config: Some(rms_norm(None)),
        model_dim,
        hidden_dim,
        layer_order: None,
    };

    let mut builder = Gate3SafetensorsBuilder::new();
    let linear_scale = 0.04f32;
    let add_gated_connection = |b: &mut Gate3SafetensorsBuilder, prefix: &str| {
        b.add_f32_scales(&format!("{prefix}.reader.norm.scales"), &[stream_count, model_dim], 1.0, 0.08);
        b.add_bf16_linear(&format!("{prefix}.reader.down_projection"), low_rank_dim, stream_dim, linear_scale);
        b.add_bf16_linear(&format!("{prefix}.reader.up_projection"), stream_dim, low_rank_dim, linear_scale);
        b.add_bf16_linear(&format!("{prefix}.injection"), stream_count, stream_dim, linear_scale);
    };

    add_gated_connection(&mut builder, "layers.0.mixer.connection");
    builder.add_bf16_linear("layers.0.mixer.body.in_proj", dn_total_proj_dim, model_dim, linear_scale);
    builder.add_f32_scales("layers.0.mixer.body.conv.weights", &[dn_conv_dim, dn_kernel_size], 0.15, 0.05);
    builder.add_f32_tensor("layers.0.mixer.body.a_log", &[dn_num_heads], |n| {
        (0..n).map(|i| -0.5 - 0.1 * (i as f32)).collect()
    });
    builder.add_f32_tensor("layers.0.mixer.body.dt_bias", &[dn_num_heads], |n| {
        (0..n).map(|i| 0.1 + 0.05 * (i as f32)).collect()
    });
    builder.add_f32_scales("layers.0.mixer.body.norm.scales", &[dn_value_head_dim], 1.0, 0.08);
    builder.add_bf16_linear("layers.0.mixer.body.out_proj", model_dim, dn_value_dim, linear_scale);

    add_gated_connection(&mut builder, "layers.1.mixer.connection");
    let qkvg_out = (attn_num_heads * 2 + 2 * attn_num_groups) * attn_head_dim;
    let attn_out_in = attn_num_heads * attn_head_dim;
    builder.add_bf16_linear("layers.1.mixer.body.qkvg_projection", qkvg_out, model_dim, linear_scale);
    builder.add_bf16_linear("layers.1.mixer.body.out_projection", model_dim, attn_out_in, linear_scale);
    builder.add_f32_scales("layers.1.mixer.body.query_norm.scales", &[attn_head_dim], 0.0, 0.1);
    builder.add_f32_scales("layers.1.mixer.body.key_norm.scales", &[attn_head_dim], 0.0, 0.1);

    for layer_idx in 0..2 {
        add_gated_connection(&mut builder, &format!("layers.{layer_idx}.mlp.connection"));
        builder.add_bf16_linear(
            &format!("layers.{layer_idx}.mlp.body.up_projection"),
            2 * hidden_dim,
            model_dim,
            linear_scale,
        );
        builder.add_bf16_linear(
            &format!("layers.{layer_idx}.mlp.body.down_projection"),
            model_dim,
            hidden_dim,
            linear_scale,
        );
    }

    builder.add_f32_scales("residual_head.reader.norm.scales", &[stream_count, model_dim], 1.0, 0.08);
    builder.add_bf16_linear("residual_head.reader.down_projection", low_rank_dim, stream_dim, linear_scale);
    builder.add_bf16_linear("residual_head.reader.up_projection", stream_dim, low_rank_dim, linear_scale);
    builder.add_f32_scales("output_norm.scales", &[model_dim], 1.0, 0.08);

    let weights_path = builder.write_temp(tag);
    (config, weights_path)
}

fn embed_tokens(
    tokens: &[u64],
    model_dim: u32,
) -> Vec<bf16> {
    let mut out = Vec::with_capacity(tokens.len() * model_dim as usize);
    for &tok in tokens {
        for d in 0..model_dim {
            let phase = (tok as f32) * 0.37 + (d as f32) * 0.19;
            out.push(bf16::from_f32(0.5 * phase.sin()));
        }
    }
    out
}

fn assert_bf16_bit_exact(
    label: &str,
    expected: &[bf16],
    actual: &[bf16],
) {
    assert_eq!(expected.len(), actual.len(), "{label} length mismatch");
    for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
        assert_eq!(
            e.to_bits(),
            a.to_bits(),
            "{label} mismatch at element {i}: expected {e:?} (0x{:04x}), got {a:?} (0x{:04x})",
            e.to_bits(),
            a.to_bits()
        );
    }
}

fn run_transformer_tokens<B: Backend>(
    context: &B::Context,
    allocation_pool: &Arc<B::AllocationPool>,
    transformer: &Transformer<B>,
    state: &mut TransformerState<B>,
    model_dim: u32,
    new_tokens: &[u64],
    full_prefix_after_step: &[u64],
    capture: Option<(&mut HybridPrefixCoordinator<B>, CheckpointAnchorKind, bool)>,
) -> Vec<bf16> {
    let seq_len = new_tokens.len() as u32;
    assert!(seq_len > 0);
    let input = embed_tokens(new_tokens, model_dim);
    state.prepare(state.context_length(), seq_len).expect("prepare state");

    let mut command_buffer =
        context.create_command_buffer(None, Some(allocation_pool.clone())).expect("create command buffer");
    let input_bytes = size_for_shape(&[seq_len, model_dim], DataType::BF16);
    let mut scratch = command_buffer.allocate_scratch(input_bytes).expect("allocate input scratch");
    let input_const = command_buffer.allocate_constant_from_slice(&input).expect("allocate constant input");
    command_buffer.encode_copy(&input_const, &mut scratch);

    let batch = BatchTopology::flat(seq_len);
    let output = transformer
        .encode(scratch, None::<&B::ScratchBuffer>, &batch, Some((0..seq_len).into()), Some(state), &mut command_buffer)
        .unwrap_or_else(|e| panic!("encode Transformer failed: {e}"));
    state.encode_accept(&batch, &(0..seq_len).collect::<Box<[u32]>>(), &mut command_buffer).expect("encode_accept");

    let mut cpu_capture = None;
    if let Some((coordinator, anchor, use_gpu_encoder)) = capture {
        if use_gpu_encoder {
            coordinator
                .capture_checkpoint(full_prefix_after_step, state, anchor, Some(&mut command_buffer))
                .expect("GPU capture_checkpoint");
        } else {
            cpu_capture = Some((coordinator, anchor));
        }
    }

    let out_buf = output.output.expect("transformer output");
    let mut readback = context.create_buffer_gpu(input_bytes).expect("allocate readback buffer");
    command_buffer.encode_copy((&out_buf).subrange(..input_bytes), &mut readback);
    drop(input_const);
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).expect("wait command buffer");

    if let Some((coordinator, anchor)) = cpu_capture {
        coordinator
            .capture_checkpoint(full_prefix_after_step, state, anchor, None)
            .expect("CPU fallback capture_checkpoint");
    }

    block_on(context.copyout::<bf16>(&readback)).expect("copyout output")
}

#[uzu_test]
fn gate3_20_turn_coding_session_with_retries_and_c0_rewind() {
    let (config, weights_path) = build_synthetic_qwen4_transformer("gate3-qwen4");
    for_each_backend!(|B| run_gate3_coding_session::<B>(&config, &weights_path));
    let _ = fs::remove_file(&weights_path);
}

fn run_gate3_coding_session<B: Backend>(
    config: &TransformerConfig,
    weights_path: &PathBuf,
) {
    let context = create_context::<B>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let transformer = runtime.block_on(async {
        let loader = ParameterLoader::<B>::new(weights_path, &context).await.expect("load synthetic safetensors");
        let transformer =
            Transformer::new(DataType::BF16, DataType::BF16, None, config, None, &loader.tree(), &context)
                .await
                .unwrap_or_else(|e| panic!("construct Transformer failed: {e}"));
        loader.assert_all_tensors_read().expect("every synthetic tensor read");
        transformer
    });

    let allocation_pool = context.create_allocation_pool();
    let governor = MemoryGovernor::new(MemoryGovernorConfig::m4_pro_48gb());
    let mut state = transformer.create_empty_state(Some(512), &context).expect("create session TransformerState");
    let mut trunk_ref_state =
        transformer.create_empty_state(Some(512), &context).expect("create clean reference TransformerState");

    let mut coordinator = HybridPrefixCoordinator::from_transformer_state(
        &state,
        CheckpointPolicy::default(),
        TieredCheckpointConfig {
            hot_gpu_slots: 6,
            staging_ring_slots: 2,
            governor_model_id: "gate3_deltanet_checkpoints".to_string(),
            ..TieredCheckpointConfig::default()
        },
        Arc::clone(&governor),
        &context,
    )
    .expect("create HybridPrefixCoordinator");

    // 1. Prefill Anchor C0 (System + Tools + Repo Map, 8 tokens) and pin in Tier 1 GPU.
    let c0_tokens = make_token_stream(100, 8);
    let mut session_tokens = c0_tokens.clone();

    let c0_out_session = run_transformer_tokens::<B>(
        &context,
        &allocation_pool,
        &transformer,
        &mut state,
        config.model_dim,
        &c0_tokens,
        &session_tokens,
        Some((&mut coordinator, CheckpointAnchorKind::PinnedAnchorC0, true)),
    );
    let c0_out_ref = run_transformer_tokens::<B>(
        &context,
        &allocation_pool,
        &transformer,
        &mut trunk_ref_state,
        config.model_dim,
        &c0_tokens,
        &session_tokens,
        None,
    );
    assert_bf16_bit_exact(&format!("Gate3 ({}) Anchor C0", B::NAME), &c0_out_ref, &c0_out_session);

    let c0_id = coordinator.anchor_c0_id().expect("Anchor C0 captured");
    assert_eq!(coordinator.checkpoints().unwrap().tier_of(c0_id), Some(CheckpointTier::HotGpu));

    // A shared prefix that diverges before C0 has no ancestor checkpoint. Matching
    // it must not clear the existing live state to token zero.
    let mut uncheckpointed_branch = c0_tokens[..2].to_vec();
    uncheckpointed_branch.extend_from_slice(&make_token_stream(101, 2));
    coordinator.radix_cache_mut().insert_prefix(&uncheckpointed_branch, Some(CheckpointAnchorKind::Frontier), None);
    let no_checkpoint_plan = coordinator
        .rewind_or_match(&uncheckpointed_branch, &mut state, true, &context)
        .expect("matching prefix without checkpoint");
    assert_eq!(no_checkpoint_plan.matched_tokens, uncheckpointed_branch.len());
    assert_eq!(no_checkpoint_plan.restored_checkpoint_len, 0);
    assert_eq!(state.context_length(), c0_tokens.len() as u32);

    // Also keep an independent clean state that only ever saw Anchor C0 for post-rewind verification.
    let mut c0_only_ref_state =
        transformer.create_empty_state(Some(512), &context).expect("create C0 reference TransformerState");
    let _ = run_transformer_tokens::<B>(
        &context,
        &allocation_pool,
        &transformer,
        &mut c0_only_ref_state,
        config.model_dim,
        &c0_tokens,
        &c0_tokens,
        None,
    );

    // 2. Simulate 20 coding turns (4 tokens per turn), capturing PeriodicBoundary and BranchJunction
    //    checkpoints, with 3 mid-session tool-call retries after turns 5, 11, and 16.
    let mut retry_count = 0usize;
    for turn in 1..=20u64 {
        let turn_tokens = make_token_stream(1000 + turn, 4);
        session_tokens.extend_from_slice(&turn_tokens);

        let anchor = if turn % 2 == 0 {
            Some((
                &mut coordinator,
                CheckpointAnchorKind::PeriodicBoundary,
                // Exercise both GPU encode_copy capture and CPU fallback capture.
                turn != 8,
            ))
        } else if turn == 5 {
            Some((&mut coordinator, CheckpointAnchorKind::BranchJunction, true))
        } else {
            None
        };

        let session_turn_out = run_transformer_tokens::<B>(
            &context,
            &allocation_pool,
            &transformer,
            &mut state,
            config.model_dim,
            &turn_tokens,
            &session_tokens,
            anchor,
        );
        let ref_turn_out = run_transformer_tokens::<B>(
            &context,
            &allocation_pool,
            &transformer,
            &mut trunk_ref_state,
            config.model_dim,
            &turn_tokens,
            &session_tokens,
            None,
        );
        assert_bf16_bit_exact(&format!("Gate3 ({}) turn {turn}", B::NAME), &ref_turn_out, &session_turn_out);

        // Mid-session tool-call retries diverging after turns 5, 11, and 16.
        if matches!(turn, 5 | 11 | 16) {
            retry_count += 1;
            let base_len = session_tokens.len();
            let shared_preamble = make_token_stream(50_000 + turn, 2);
            let bad_tool_tokens = make_token_stream(70_000 + turn, 4);
            let retry_tool_tokens = make_token_stream(90_000 + turn, 4);

            // Attempt 1 (bad tool call): advance state along shared_preamble + bad_tool_tokens.
            let mut failed_branch = session_tokens.clone();
            failed_branch.extend_from_slice(&shared_preamble);
            let _ = run_transformer_tokens::<B>(
                &context,
                &allocation_pool,
                &transformer,
                &mut state,
                config.model_dim,
                &shared_preamble,
                &failed_branch,
                None,
            );
            failed_branch.extend_from_slice(&bad_tool_tokens);
            let _ = run_transformer_tokens::<B>(
                &context,
                &allocation_pool,
                &transformer,
                &mut state,
                config.model_dim,
                &bad_tool_tokens,
                &failed_branch,
                None,
            );
            coordinator.radix_cache_mut().insert_prefix(&failed_branch, Some(CheckpointAnchorKind::Frontier), None);

            // Attempt 2 (retry): query coordinator with diverging tool-call trajectory.
            let mut retry_target = session_tokens.clone();
            retry_target.extend_from_slice(&shared_preamble);
            retry_target.extend_from_slice(&retry_tool_tokens);

            let plan = coordinator
                .rewind_or_match(&retry_target, &mut state, true, &context)
                .unwrap_or_else(|e| panic!("rewind_or_match retry {retry_count} failed: {e}"));

            // Must match up to the end of the shared preamble, while rewinding to the nearest
            // ancestor checkpoint at or before `base_len`.
            assert_eq!(plan.matched_tokens, base_len + shared_preamble.len());
            assert!(plan.restored_checkpoint_len <= base_len && plan.restored_checkpoint_len > 0);
            assert_eq!(plan.replay_start, plan.restored_checkpoint_len);
            assert_eq!(state.context_length() as usize, plan.restored_checkpoint_len);

            // For turn 11 (where turn 10 was PeriodicBoundary and turn 11 was not checkpointed),
            // verify replay_start < base_len replays the uncheckpointed turn 11 tokens first.
            if turn == 11 {
                assert_eq!(plan.replay_start, base_len - 4);
                let replay_turn11 = &session_tokens[plan.replay_start..base_len];
                let _ = run_transformer_tokens::<B>(
                    &context,
                    &allocation_pool,
                    &transformer,
                    &mut state,
                    config.model_dim,
                    replay_turn11,
                    &session_tokens,
                    Some((&mut coordinator, CheckpointAnchorKind::BranchJunction, false)),
                );
            } else {
                assert_eq!(plan.replay_start, base_len);
            }

            // Replay shared preamble + corrected tool-call tokens on both resumed and clean reference states.
            session_tokens.extend_from_slice(&shared_preamble);
            let resumed_preamble_out = run_transformer_tokens::<B>(
                &context,
                &allocation_pool,
                &transformer,
                &mut state,
                config.model_dim,
                &shared_preamble,
                &session_tokens,
                Some((&mut coordinator, CheckpointAnchorKind::BranchJunction, true)),
            );
            let ref_preamble_out = run_transformer_tokens::<B>(
                &context,
                &allocation_pool,
                &transformer,
                &mut trunk_ref_state,
                config.model_dim,
                &shared_preamble,
                &session_tokens,
                None,
            );
            assert_bf16_bit_exact(
                &format!("Gate3 ({}) retry {retry_count} preamble", B::NAME),
                &ref_preamble_out,
                &resumed_preamble_out,
            );

            session_tokens.extend_from_slice(&retry_tool_tokens);
            let resumed_retry_out = run_transformer_tokens::<B>(
                &context,
                &allocation_pool,
                &transformer,
                &mut state,
                config.model_dim,
                &retry_tool_tokens,
                &session_tokens,
                None,
            );
            let ref_retry_out = run_transformer_tokens::<B>(
                &context,
                &allocation_pool,
                &transformer,
                &mut trunk_ref_state,
                config.model_dim,
                &retry_tool_tokens,
                &session_tokens,
                None,
            );
            assert_bf16_bit_exact(
                &format!("Gate3 ({}) retry {retry_count} tool tokens", B::NAME),
                &ref_retry_out,
                &resumed_retry_out,
            );
        }
    }
    assert_eq!(retry_count, 3);

    // Ensure async Tier 1 -> Tier 2 offloads finished and Anchor C0 remained pinned in Tier 1.
    coordinator.flush_async_offloads();
    let ckpt_stats = coordinator.checkpoints().unwrap().stats();
    assert_eq!(coordinator.checkpoints().unwrap().tier_of(c0_id), Some(CheckpointTier::HotGpu));
    assert_eq!(ckpt_stats.hot_gpu_slots_pinned, 1);
    assert!(ckpt_stats.offloads_completed > 0, "expected unpinned checkpoints to offload to Tier 2");
    assert!(coordinator.radix_cache().stats().pinned_nodes >= 1);

    // 3. Rewind directly to Anchor C0 from Tier 1 GPU memory (zero cold re-prefill of C0).
    let c0_plan = coordinator.rewind_to_anchor_c0(&mut state, true, &context).expect("rewind_to_anchor_c0");
    assert_eq!(c0_plan.matched_tokens, 8);
    assert_eq!(c0_plan.restored_checkpoint_len, 8);
    assert_eq!(c0_plan.replay_start, 8);
    assert_eq!(state.context_length(), 8);
    assert_eq!(coordinator.checkpoints().unwrap().tier_of(c0_id), Some(CheckpointTier::HotGpu));
    assert!(
        c0_plan.restore_elapsed_us < 10_000,
        "expected Anchor C0 GPU restore < 10 ms, took {} us",
        c0_plan.restore_elapsed_us
    );

    // Verify resumed generation after Anchor C0 rewind is bit-exact with clean C0-only pass.
    let post_c0_tokens = make_token_stream(777_777, 4);
    let mut post_c0_prefix = c0_tokens.clone();
    post_c0_prefix.extend_from_slice(&post_c0_tokens);

    let resumed_post_c0_out = run_transformer_tokens::<B>(
        &context,
        &allocation_pool,
        &transformer,
        &mut state,
        config.model_dim,
        &post_c0_tokens,
        &post_c0_prefix,
        None,
    );
    let ref_post_c0_out = run_transformer_tokens::<B>(
        &context,
        &allocation_pool,
        &transformer,
        &mut c0_only_ref_state,
        config.model_dim,
        &post_c0_tokens,
        &post_c0_prefix,
        None,
    );
    assert_bf16_bit_exact(
        &format!("Gate3 ({}) post Anchor C0 rewind", B::NAME),
        &ref_post_c0_out,
        &resumed_post_c0_out,
    );

    // 4. Verify rewind_or_match for a brand-new session sharing Anchor C0 hits C0 directly
    //    (zero cold re-prefill of the 8-token C0 prefix).
    let new_session_suffix = make_token_stream(888_888, 4);
    let mut new_session_query = c0_tokens.clone();
    new_session_query.extend_from_slice(&new_session_suffix);
    let hit_plan = coordinator
        .rewind_or_match(&new_session_query, &mut state, true, &context)
        .expect("rewind_or_match on Anchor C0 prefix");
    assert_eq!(hit_plan.matched_tokens, 8);
    assert_eq!(hit_plan.restored_checkpoint_len, 8);
    assert_eq!(hit_plan.replay_start, 8);
    assert_eq!(state.context_length(), 8);
}

// ---------------------------------------------------------------------------------------------
// Lifecycle / panic-safety regression tests (manager level).
// ---------------------------------------------------------------------------------------------

type HookFn = Arc<dyn Fn() + Send + Sync>;

/// Runs `f` on a helper thread and fails the test (instead of hanging CI) if it does not finish.
fn run_with_timeout<T: Send + 'static>(
    label: &str,
    secs: u64,
    f: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(Duration::from_secs(secs)) {
        Ok(value) => value,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{label}: timed out after {secs}s (hang)"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{label}: helper thread panicked"),
    }
}

/// Returns `(hook, reached_rx, release_tx)`; the hook announces it was reached, then blocks until released.
fn pause_hook() -> (HookFn, mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (reached_tx, reached_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let reached_tx = std::sync::Mutex::new(reached_tx);
    let release_rx = std::sync::Mutex::new(release_rx);
    let hook: HookFn = Arc::new(move || {
        let _ = reached_tx.lock().unwrap().send(());
        let _ = release_rx.lock().unwrap().recv_timeout(Duration::from_secs(20));
    });
    (hook, reached_rx, release_tx)
}

fn small_specs() -> Vec<CheckpointLayerSpec> {
    vec![
        CheckpointLayerSpec {
            primary_bytes: 2048,
            secondary_bytes: Some(512),
        },
        CheckpointLayerSpec {
            primary_bytes: 1024,
            secondary_bytes: None,
        },
    ]
}

fn small_slot_bytes() -> usize {
    small_specs().iter().map(CheckpointLayerSpec::total_bytes).sum()
}

fn make_manager<B: Backend>(
    context: &Arc<B::Context>,
    governor: &Arc<MemoryGovernor>,
    hot: usize,
    staging: usize,
) -> TieredCheckpointManager<B> {
    TieredCheckpointManager::<B>::new(
        Arc::clone(context),
        Arc::clone(governor),
        small_specs(),
        TieredCheckpointConfig {
            hot_gpu_slots: hot,
            staging_ring_slots: staging,
            ..TieredCheckpointConfig::default()
        },
    )
    .expect("create manager")
}

fn save_small<B: Backend>(
    manager: &TieredCheckpointManager<B>,
    context: &Arc<B::Context>,
    idx: u64,
    anchor: Option<CheckpointAnchorKind>,
) -> Result<CheckpointTier, CheckpointError<B>> {
    let l0_pri = create_buffer_with_data::<B, u8>(context, &make_layer_bytes(idx, 0, 2048, 0x11));
    let l0_sec = create_buffer_with_data::<B, u8>(context, &make_layer_bytes(idx, 0, 512, 0x22));
    let l1_pri = create_buffer_with_data::<B, u8>(context, &make_layer_bytes(idx, 1, 1024, 0x33));
    manager.save_checkpoint(CheckpointId(idx), anchor, &[(&l0_pri, Some(&l0_sec)), (&l1_pri, None)])
}

fn expected_small(idx: u64) -> Vec<(Vec<u8>, Option<Vec<u8>>)> {
    vec![
        (make_layer_bytes(idx, 0, 2048, 0x11), Some(make_layer_bytes(idx, 0, 512, 0x22))),
        (make_layer_bytes(idx, 1, 1024, 0x33), None),
    ]
}

fn new_governor() -> Arc<MemoryGovernor> {
    MemoryGovernor::new(MemoryGovernorConfig::m4_pro_48gb())
}

#[uzu_test]
fn radix_cache_tier2_budget_env_parsing() {
    assert_eq!(parse_tier2_max_mb(None), DEFAULT_TIER2_CHECKPOINT_MAX_BYTES);
    assert_eq!(DEFAULT_TIER2_CHECKPOINT_MAX_BYTES, 1024 * 1024 * 1024);
    assert_eq!(parse_tier2_max_mb(Some("")), DEFAULT_TIER2_CHECKPOINT_MAX_BYTES);
    assert_eq!(parse_tier2_max_mb(Some("64")), 64 * 1024 * 1024);
    assert_eq!(parse_tier2_max_mb(Some(" 2048 ")), 2048 * 1024 * 1024);
    assert_eq!(parse_tier2_max_mb(Some("not-a-number")), DEFAULT_TIER2_CHECKPOINT_MAX_BYTES);
}

// R2: overwriting a pinned C0 in place must not downgrade its anchor.
#[uzu_test]
fn radix_cache_manager_overwrite_never_downgrades_c0() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let manager = make_manager::<B>(&context, &new_governor(), 2, 2);
        save_small(&manager, &context, 0, Some(CheckpointAnchorKind::PinnedAnchorC0)).expect("save C0");
        save_small(&manager, &context, 0, Some(CheckpointAnchorKind::PeriodicBoundary)).expect("overwrite C0");
        manager.unpin(CheckpointId(0)).expect("unpin");
        assert_eq!(manager.stats().hot_gpu_slots_pinned, 1, "C0 anchor was downgraded by in-place overwrite");
    });
}

// R4: a checkpoint being promoted must stay visible and removal must cancel the promotion.
#[uzu_test]
fn radix_cache_promotion_window_is_visible_and_cancellable() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let manager = Arc::new(make_manager::<B>(&context, &new_governor(), 2, 2));
        for idx in 0..3u64 {
            save_small(&manager, &context, idx, None).expect("save");
        }
        manager.flush_async_offloads();
        assert_eq!(manager.tier_of(CheckpointId(0)), Some(CheckpointTier::ColdHost));

        // Scenario A: concurrent tier_of / capture_host_snapshot during promotion.
        let (hook, reached, release) = pause_hook();
        manager.set_test_hook(TestHookPoint::Promote, Some(hook));
        let promoter = {
            let m = Arc::clone(&manager);
            thread::spawn(move || {
                m.get_or_promote(CheckpointId(0)).map(|l| l.tier_before_access()).map_err(|e| e.to_string())
            })
        };
        reached.recv_timeout(Duration::from_secs(10)).expect("promotion reached hook");
        assert_eq!(
            manager.tier_of(CheckpointId(0)),
            Some(CheckpointTier::ColdHost),
            "NotFound window during promotion"
        );
        assert_eq!(manager.stats().promotions_in_flight, 1);
        let capturer = {
            let m = Arc::clone(&manager);
            thread::spawn(move || m.capture_host_snapshot(CheckpointId(0)).map_err(|e| e.to_string()))
        };
        thread::sleep(Duration::from_millis(150));
        release.send(()).expect("release promotion");
        assert_eq!(promoter.join().expect("promoter"), Ok(CheckpointTier::ColdHost));
        assert_eq!(capturer.join().expect("capturer"), Ok(expected_small(0)));
        manager.set_test_hook(TestHookPoint::Promote, None);
        manager.flush_async_offloads();

        // Scenario B: remove() during promotion cancels it.
        let target = (0..3u64)
            .map(CheckpointId)
            .find(|id| manager.tier_of(*id) == Some(CheckpointTier::ColdHost))
            .expect("a cold checkpoint");
        let (hook, reached, release) = pause_hook();
        manager.set_test_hook(TestHookPoint::Promote, Some(hook));
        let promoter = {
            let m = Arc::clone(&manager);
            thread::spawn(move || m.get_or_promote(target).map(|_| ()).map_err(|e| e.to_string()))
        };
        reached.recv_timeout(Duration::from_secs(10)).expect("promotion reached hook");
        let remover = {
            let m = Arc::clone(&manager);
            thread::spawn(move || m.remove(target))
        };
        thread::sleep(Duration::from_millis(150));
        release.send(()).expect("release promotion");
        assert!(promoter.join().expect("promoter").is_err(), "cancelled promotion must not succeed");
        assert!(remover.join().expect("remover"), "remove during promotion must report removal");
        manager.set_test_hook(TestHookPoint::Promote, None);
        manager.flush_async_offloads();
        assert_eq!(manager.tier_of(target), None);
        let stats = manager.stats();
        assert!(stats.hot_gpu_slots_used <= 2);
        // No slot leaked: two fresh checkpoints still fit.
        save_small(&manager, &context, 10, None).expect("save after cancel");
        save_small(&manager, &context, 11, None).expect("save after cancel");
    });
}

// R5: panic in the encode closure of an in-place overwrite must not wedge the slot.
#[uzu_test]
fn radix_cache_encoder_panic_does_not_wedge_slot() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let manager = Arc::new(make_manager::<B>(&context, &new_governor(), 2, 2));
        save_small(&manager, &context, 1, None).expect("save");

        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _ =
                manager.save_checkpoint_with_encoder(CheckpointId(1), None, |_dest| panic!("injected encoder panic"));
        }));
        assert!(panicked.is_err());
        assert_eq!(manager.tier_of(CheckpointId(1)), None, "half-overwritten slot restored as valid");
        assert_eq!(manager.stats().hot_gpu_slots_used, 0);

        let m = Arc::clone(&manager);
        let c = Arc::clone(&context);
        let again = run_with_timeout("save after encoder panic", 5, move || {
            save_small(&m, &c, 1, None).map(|_| ()).map_err(|e| e.to_string())
        });
        assert_eq!(again, Ok(()));
        let m = Arc::clone(&manager);
        let snap = run_with_timeout("capture after encoder panic", 5, move || {
            m.capture_host_snapshot(CheckpointId(1)).map_err(|e| e.to_string())
        });
        assert_eq!(snap, Ok(expected_small(1)));
    });
}

// R5: panic during promotion must restore the Tier 2 snapshot and free the slot.
#[uzu_test]
fn radix_cache_promotion_panic_restores_snapshot() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let manager = Arc::new(make_manager::<B>(&context, &new_governor(), 2, 2));
        for idx in 0..3u64 {
            save_small(&manager, &context, idx, None).expect("save");
        }
        manager.flush_async_offloads();
        assert_eq!(manager.tier_of(CheckpointId(0)), Some(CheckpointTier::ColdHost));

        let armed = Arc::new(AtomicBool::new(true));
        let armed_hook = Arc::clone(&armed);
        manager.set_test_hook(
            TestHookPoint::Promote,
            Some(Arc::new(move || {
                if armed_hook.swap(false, Ordering::SeqCst) {
                    panic!("injected promotion panic");
                }
            })),
        );
        let panicked = catch_unwind(AssertUnwindSafe(|| manager.get_or_promote(CheckpointId(0)).map(|_| ())));
        assert!(panicked.is_err());
        manager.flush_async_offloads();
        assert_eq!(manager.tier_of(CheckpointId(0)), Some(CheckpointTier::ColdHost), "snapshot lost on panic");

        let m = Arc::clone(&manager);
        let tier = run_with_timeout("promote after panic", 5, move || {
            m.get_or_promote(CheckpointId(0)).map(|l| l.tier_before_access()).map_err(|e| e.to_string())
        });
        assert_eq!(tier, Ok(CheckpointTier::ColdHost));
    });
}

// R5/R6: capture_host_snapshot holds a lease; eviction and in-place overwrite must respect it.
#[uzu_test]
fn radix_cache_capture_host_snapshot_holds_lease() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let manager = Arc::new(make_manager::<B>(&context, &new_governor(), 2, 2));
        save_small(&manager, &context, 0, None).expect("save 0");
        save_small(&manager, &context, 1, None).expect("save 1");

        let (hook, reached, release) = pause_hook();
        manager.set_test_hook(TestHookPoint::Capture, Some(hook));
        let capturer = {
            let m = Arc::clone(&manager);
            thread::spawn(move || m.capture_host_snapshot(CheckpointId(0)).map_err(|e| e.to_string()))
        };
        reached.recv_timeout(Duration::from_secs(10)).expect("capture reached hook");

        // Id 0 is the LRU entry but is being read: it must not be chosen as eviction victim.
        save_small(&manager, &context, 2, None).expect("save 2 evicts something else");
        assert_eq!(
            manager.tier_of(CheckpointId(0)),
            Some(CheckpointTier::HotGpu),
            "read-in-progress entry was evicted"
        );
        // In-place overwrite of a checkpoint being read must be refused, not panic.
        let overwrite = catch_unwind(AssertUnwindSafe(|| save_small(&manager, &context, 0, None).map(|_| ())));
        assert!(matches!(overwrite, Ok(Err(CheckpointError::SlotBusy(_)))), "overwrite during read must be SlotBusy");

        release.send(()).expect("release capture");
        assert_eq!(capturer.join().expect("capturer"), Ok(expected_small(0)));
    });
}

// R7: a panicking offload worker must not wedge waiters or leak the staging slot.
#[uzu_test]
fn radix_cache_offload_worker_panic_is_contained() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let manager = Arc::new(make_manager::<B>(&context, &new_governor(), 2, 2));
        let armed = Arc::new(AtomicBool::new(true));
        let armed_hook = Arc::clone(&armed);
        manager.set_test_hook(
            TestHookPoint::Offload,
            Some(Arc::new(move || {
                if armed_hook.swap(false, Ordering::SeqCst) {
                    panic!("injected offload worker panic");
                }
            })),
        );
        for idx in 0..3u64 {
            save_small(&manager, &context, idx, None).expect("save");
        }
        let m = Arc::clone(&manager);
        run_with_timeout("flush after worker panic", 5, move || m.flush_async_offloads());
        let stats = manager.stats();
        assert_eq!(stats.pending_offloads, 0);
        assert_eq!(stats.staging_ring_slots_busy, 0, "staging slot leaked by panicked worker");
        assert_eq!(stats.offload_failures, 1);
        assert_eq!(manager.tier_of(CheckpointId(0)), None, "failed offload drops the checkpoint");

        // The worker keeps serving later offloads.
        let m = Arc::clone(&manager);
        let c = Arc::clone(&context);
        run_with_timeout("later offload", 5, move || {
            save_small(&m, &c, 3, None).expect("save 3");
            m.flush_async_offloads();
        });
        assert_eq!(manager.stats().cold_host_snapshots, 1);
    });
}

// R7: copy-out errors are counted instead of silently dropped.
#[uzu_test]
fn radix_cache_offload_copyout_failure_is_counted() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let manager = make_manager::<B>(&context, &new_governor(), 2, 2);
        manager.set_fail_offload_copyout(true);
        for idx in 0..3u64 {
            save_small(&manager, &context, idx, None).expect("save");
        }
        manager.flush_async_offloads();
        let stats = manager.stats();
        assert_eq!(stats.offload_failures, 1);
        assert_eq!(stats.offloads_completed, 0);
        assert_eq!(stats.cold_host_snapshots, 0);
        assert_eq!(stats.staging_ring_slots_busy, 0);
    });
}

// R7: when the worker is gone, the staging slot is returned on the send-failure path.
#[uzu_test]
fn radix_cache_send_failure_returns_staging_slot() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let mut manager = make_manager::<B>(&context, &new_governor(), 2, 1);
        manager.test_disconnect_worker();
        let manager = Arc::new(manager);
        save_small(&manager, &context, 0, None).expect("save 0");
        save_small(&manager, &context, 1, None).expect("save 1");
        let m = Arc::clone(&manager);
        let c = Arc::clone(&context);
        let first = run_with_timeout("first save with dead worker", 5, move || {
            save_small(&m, &c, 2, None).map(|_| ()).map_err(|e| e.to_string())
        });
        assert!(first.is_err());
        assert_eq!(manager.stats().staging_ring_slots_busy, 0, "staging slot leaked on send failure");
        let m = Arc::clone(&manager);
        let c = Arc::clone(&context);
        let second = run_with_timeout("second save with dead worker", 5, move || {
            save_small(&m, &c, 3, None).map(|_| ()).map_err(|e| e.to_string())
        });
        assert!(second.is_err());
    });
}

// R8: reservation covers hot + staging bytes and uses a unique id per manager instance.
#[uzu_test]
fn radix_cache_governor_accounting_includes_staging_and_unique_ids() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let governor = new_governor();
        let slot = small_slot_bytes();
        let expected = (4 + 2) * slot;
        let m1 = make_manager::<B>(&context, &governor, 4, 2);
        let m2 = make_manager::<B>(&context, &governor, 4, 2);
        assert_eq!(m1.reserved_bytes(), expected);
        assert_ne!(m1.governor_model_id(), m2.governor_model_id());
        let snap = governor.snapshot();
        assert_eq!(snap.logical_reserved_bytes, 2 * expected);
        assert_eq!(snap.per_model_bytes.get(m1.governor_model_id()), Some(&expected));
        assert_eq!(snap.per_model_bytes.get(m2.governor_model_id()), Some(&expected));
        let m2_id = m2.governor_model_id().to_string();
        drop(m1);
        let snap = governor.snapshot();
        assert_eq!(snap.logical_reserved_bytes, expected);
        assert_eq!(snap.per_model_bytes.get(&m2_id), Some(&expected));
        drop(m2);
        assert_eq!(governor.snapshot().logical_reserved_bytes, 0);
    });
}

// ---------------------------------------------------------------------------------------------
// Lifecycle regression tests (coordinator level, synthetic hybrid DeltaNet + Attention model).
// ---------------------------------------------------------------------------------------------

struct CoordFixture<B: Backend> {
    context: Arc<B::Context>,
    pool: Arc<B::AllocationPool>,
    transformer: Transformer<B>,
    state: TransformerState<B>,
    coordinator: HybridPrefixCoordinator<B>,
    model_dim: u32,
    tokens: Vec<u64>,
    slot_bytes: usize,
}

impl<B: Backend> CoordFixture<B> {
    fn new(
        config: &TransformerConfig,
        weights_path: &PathBuf,
        make_cfg: impl FnOnce(usize) -> TieredCheckpointConfig,
    ) -> Self {
        let context = create_context::<B>();
        let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
        let transformer = runtime.block_on(async {
            let loader = ParameterLoader::<B>::new(weights_path, &context).await.expect("load safetensors");
            Transformer::new(DataType::BF16, DataType::BF16, None, config, None, &loader.tree(), &context)
                .await
                .unwrap_or_else(|e| panic!("construct Transformer failed: {e}"))
        });
        let pool = context.create_allocation_pool();
        let governor = new_governor();
        let state = transformer.create_empty_state(Some(512), &context).expect("create state");
        let probe = HybridPrefixCoordinator::from_transformer_state(
            &state,
            CheckpointPolicy::default(),
            TieredCheckpointConfig::default(),
            Arc::clone(&governor),
            &context,
        )
        .expect("probe coordinator");
        let slot_bytes: usize = probe
            .checkpoints()
            .expect("recurrent layers")
            .layer_specs()
            .iter()
            .map(CheckpointLayerSpec::total_bytes)
            .sum();
        drop(probe);
        let coordinator = HybridPrefixCoordinator::from_transformer_state(
            &state,
            CheckpointPolicy::default(),
            make_cfg(slot_bytes),
            governor,
            &context,
        )
        .expect("coordinator");
        Self {
            context,
            pool,
            transformer,
            state,
            coordinator,
            model_dim: config.model_dim,
            tokens: Vec::new(),
            slot_bytes,
        }
    }

    fn advance(
        &mut self,
        new_tokens: &[u64],
    ) {
        self.tokens.extend_from_slice(new_tokens);
        let _ = run_transformer_tokens::<B>(
            &self.context,
            &self.pool,
            &self.transformer,
            &mut self.state,
            self.model_dim,
            new_tokens,
            &self.tokens,
            None,
        );
    }

    fn capture(
        &mut self,
        anchor: CheckpointAnchorKind,
    ) -> Result<CheckpointId, CheckpointError<B>> {
        self.coordinator.capture_checkpoint(&self.tokens, &self.state, anchor, None)
    }

    fn manager_stats(&self) -> super::CheckpointManagerStats {
        self.coordinator.checkpoints().expect("manager").stats()
    }
}

fn coordinator_test(
    tag: &str,
    run: impl Fn(&TransformerConfig, &PathBuf),
) {
    let (config, weights_path) = build_synthetic_qwen4_transformer(tag);
    run(&config, &weights_path);
    let _ = fs::remove_file(&weights_path);
}

fn big_cfg(
    hot: usize,
    tier2_max_bytes: usize,
) -> TieredCheckpointConfig {
    TieredCheckpointConfig {
        hot_gpu_slots: hot,
        staging_ring_slots: 2,
        tier2_max_bytes,
        ..TieredCheckpointConfig::default()
    }
}

// R1: Tier 2 byte budget is enforced after every capture; C0 survives.
#[uzu_test]
fn radix_cache_coordinator_enforces_tier2_budget() {
    coordinator_test("r1-budget", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(3, 2 * slot));
            let budget = 2 * fx.slot_bytes;
            fx.advance(&make_token_stream(100, 8));
            let c0 = fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("capture C0");
            let c0_tokens = fx.tokens.clone();
            for turn in 0..10u64 {
                fx.advance(&make_token_stream(200 + turn, 4));
                fx.capture(CheckpointAnchorKind::PeriodicBoundary).expect("capture periodic");
                fx.coordinator.flush_async_offloads();
                let stats = fx.manager_stats();
                assert!(
                    stats.cold_host_bytes <= budget,
                    "turn {turn}: Tier 2 bytes {} exceed budget {budget}",
                    stats.cold_host_bytes
                );
            }
            let stats = fx.manager_stats();
            assert_eq!(stats.hot_gpu_slots_pinned, 1);
            assert_eq!(fx.coordinator.checkpoints().unwrap().tier_of(c0), Some(CheckpointTier::HotGpu));
            assert_eq!(fx.coordinator.anchor_c0_id(), Some(c0));
            assert!(fx.coordinator.record(c0).is_some());
            assert_eq!(fx.coordinator.radix_cache_mut().match_prefix(&c0_tokens).nearest_checkpoint_id, Some(c0));
            // Only checkpoints that fit Tier 1 + Tier 2 are retained (3 hot + 2 cold).
            assert!(fx.coordinator.radix_cache().stats().checkpointed_nodes <= 5);
        });
    });
}

// R2: re-capturing at the same prefix must release the displaced checkpoint's resources.
#[uzu_test]
fn radix_cache_coordinator_overwrite_releases_displaced_checkpoint() {
    coordinator_test("r2-overwrite", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(6, 100 * slot));
            fx.advance(&make_token_stream(100, 8));
            let c0 = fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("capture C0");
            fx.advance(&make_token_stream(200, 4));
            let first = fx.capture(CheckpointAnchorKind::PeriodicBoundary).expect("first");
            let second = fx.capture(CheckpointAnchorKind::PeriodicBoundary).expect("second");
            assert_ne!(first, second);
            assert!(fx.coordinator.record(first).is_none(), "displaced record leaked");
            assert_eq!(fx.coordinator.checkpoints().unwrap().tier_of(first), None, "displaced slot leaked");
            assert_eq!(fx.manager_stats().hot_gpu_slots_used, 2);
            assert_eq!(fx.coordinator.anchor_c0_id(), Some(c0));
        });
    });
}

// R2: a second Anchor C0 is refused; a non-C0 capture at the C0 prefix is a no-op returning C0.
#[uzu_test]
fn radix_cache_coordinator_c0_prefix_capture_semantics() {
    coordinator_test("r2-c0-refuse", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(6, 100 * slot));
            fx.advance(&make_token_stream(100, 8));
            let c0 = fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("capture C0");

            let again_same_prefix = fx.capture(CheckpointAnchorKind::PinnedAnchorC0);
            assert!(matches!(again_same_prefix, Err(CheckpointError::AnchorExists(id)) if id == c0));
            // Non-C0 captures at the C0 prefix are a no-op returning the existing C0 id.
            for anchor in [
                CheckpointAnchorKind::PeriodicBoundary,
                CheckpointAnchorKind::BranchJunction,
                CheckpointAnchorKind::Frontier,
            ] {
                let at_c0 = fx.capture(anchor).expect("non-C0 capture at C0 prefix must be Ok");
                assert_eq!(at_c0, c0);
            }
            assert!(fx.coordinator.record(c0).is_some());
            let stats = fx.manager_stats();
            assert_eq!((stats.hot_gpu_slots_used, stats.hot_gpu_slots_pinned), (1, 1));

            fx.advance(&make_token_stream(200, 4));
            let second_c0 = fx.capture(CheckpointAnchorKind::PinnedAnchorC0);
            assert!(matches!(second_c0, Err(CheckpointError::AnchorExists(id)) if id == c0));

            assert_eq!(fx.coordinator.anchor_c0_id(), Some(c0));
            let stats = fx.manager_stats();
            assert_eq!((stats.hot_gpu_slots_used, stats.hot_gpu_slots_pinned), (1, 1));
        });
    });
}

// R2: explicit re-anchoring replaces C0 and releases the old anchor completely.
#[uzu_test]
fn radix_cache_coordinator_explicit_reanchor_releases_old_c0() {
    coordinator_test("r2-reanchor", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(6, 100 * slot));
            fx.advance(&make_token_stream(100, 8));
            let old_c0 = fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("capture C0");
            fx.advance(&make_token_stream(200, 4));
            let new_c0 = fx.coordinator.reanchor_c0(&fx.tokens, &fx.state, None).expect("explicit re-anchor");
            assert_ne!(old_c0, new_c0);
            assert_eq!(fx.coordinator.anchor_c0_id(), Some(new_c0));
            assert!(fx.coordinator.record(old_c0).is_none());
            assert_eq!(fx.coordinator.checkpoints().unwrap().tier_of(old_c0), None);
            let stats = fx.manager_stats();
            assert_eq!((stats.hot_gpu_slots_used, stats.hot_gpu_slots_pinned), (1, 1), "old C0 stayed pinned");
            assert_eq!(fx.coordinator.radix_cache().stats().pinned_nodes, 1, "old C0 tree node stayed pinned");
        });
    });
}

// R3: evicting a leased checkpoint must not leak its slot once the lease is released.
#[uzu_test]
fn radix_cache_coordinator_evicting_leased_checkpoint_does_not_leak() {
    coordinator_test("r3-leased", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(6, 100 * slot));
            fx.advance(&make_token_stream(100, 8));
            fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("capture C0");
            let mut last = None;
            for turn in 0..4u64 {
                fx.advance(&make_token_stream(300 + turn, 4));
                last = Some(fx.capture(CheckpointAnchorKind::PeriodicBoundary).expect("periodic"));
            }
            let leased_id = last.expect("captured");
            let lease = fx.coordinator.checkpoints().unwrap().get_or_promote(leased_id).expect("lease");
            let evicted = fx.coordinator.evict_lru_except_pinned(1);
            assert!(evicted.contains(&leased_id));
            drop(lease);
            assert_eq!(fx.coordinator.checkpoints().unwrap().tier_of(leased_id), None, "leased checkpoint leaked");
            assert_eq!(fx.manager_stats().hot_gpu_slots_used, 1, "slots leaked after lease release");
        });
    });
}

// R9: token slice / context length mismatch is an error, not a panic.
#[uzu_test]
fn radix_cache_coordinator_token_length_mismatch_is_error() {
    coordinator_test("r9-assert", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(6, 100 * slot));
            fx.advance(&make_token_stream(100, 8));
            let short = fx.tokens[..4].to_vec();
            let result = catch_unwind(AssertUnwindSafe(|| {
                fx.coordinator.capture_checkpoint(&short, &fx.state, CheckpointAnchorKind::PeriodicBoundary, None)
            }));
            match result {
                Ok(Err(CheckpointError::TokenLengthMismatch {
                    tokens: 4,
                    context_length: 8,
                })) => {},
                Ok(_) => panic!("expected TokenLengthMismatch error"),
                Err(_) => panic!("capture_checkpoint panicked on token length mismatch"),
            }
        });
    });
}

// R9: a restore that fails mid-way leaves the state empty so the next request replays fully.
#[uzu_test]
fn radix_cache_coordinator_failed_restore_resets_state() {
    coordinator_test("r9-restore", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(6, 100 * slot));
            fx.advance(&make_token_stream(100, 8));
            let c0 = fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("capture C0");
            fx.advance(&make_token_stream(200, 4));
            assert_eq!(fx.state.context_length(), 12);

            // Corrupt the Attention snapshot (layer 1) so the restore loop fails after layer 0.
            fx.coordinator.records_mut_for_test().get_mut(&c0).expect("record").layer_snapshots[1] =
                crate::encodable_block::mixer::LayerStateSnapshot::ShortConv {
                    is_empty: false,
                    conv_bytes: Vec::new(),
                };
            let result = fx.coordinator.rewind_to_anchor_c0(&mut fx.state, true, &fx.context);
            assert!(result.is_err(), "corrupted restore must fail");
            assert_eq!(fx.state.context_length(), 0, "half-restored state must be reset to empty");
        });
    });
}

/// Test-only fault hook: encodes one prefill chunk (including `encode_accept`, which advances the
/// context exactly like the streaming path does before it waits) and then drops the command buffer
/// without submitting it, as a failed GPU submission would. Returns the error the stream would see.
fn encode_prefill_chunk_then_fail<B: Backend>(
    fx: &mut CoordFixture<B>,
    chunk: &[u64],
) -> Result<(), String> {
    let seq_len = chunk.len() as u32;
    let input = embed_tokens(chunk, fx.model_dim);
    fx.state.prepare(fx.state.context_length(), seq_len).map_err(|e| e.to_string())?;
    let mut command_buffer =
        fx.context.create_command_buffer(None, Some(fx.pool.clone())).map_err(|e| e.to_string())?;
    let input_bytes = size_for_shape(&[seq_len, fx.model_dim], DataType::BF16);
    let mut scratch = command_buffer.allocate_scratch(input_bytes).map_err(|e| e.to_string())?;
    let input_const = command_buffer.allocate_constant_from_slice(&input).map_err(|e| e.to_string())?;
    command_buffer.encode_copy(&input_const, &mut scratch);
    let batch = BatchTopology::flat(seq_len);
    fx.transformer
        .encode(
            scratch,
            None::<&B::ScratchBuffer>,
            &batch,
            Some((0..seq_len).into()),
            Some(&mut fx.state),
            &mut command_buffer,
        )
        .map_err(|e| e.to_string())?;
    fx.state
        .encode_accept(&batch, &(0..seq_len).collect::<Box<[u32]>>(), &mut command_buffer)
        .map_err(|e| e.to_string())?;
    Err("injected prefill failure".to_string())
}

/// Resumes `target` on `fx` through the coordinator, returning the restored token count.
fn resume_prefix<B: Backend>(
    fx: &mut CoordFixture<B>,
    target: &[u64],
) -> usize {
    let plan = fx.coordinator.rewind_or_match(target, &mut fx.state, true, &fx.context).expect("rewind_or_match");
    fx.tokens = target[..plan.replay_start].to_vec();
    assert_eq!(fx.state.context_length() as usize, plan.replay_start, "state resumes exactly at the replay start");
    plan.replay_start
}

// A prefill that fails partway on a session with a restored prefix must surface as an error, leave
// no lease/pin/offload accounting behind, and let the next request match a fresh session exactly.
#[uzu_test]
fn radix_cache_failed_prefill_after_restore_leaves_no_leases_and_next_request_matches_fresh() {
    coordinator_test("r10-failed-prefill", |config, weights| {
        for_each_backend!(|B| {
            let turn1 = make_token_stream(700, 16);
            let suffix = make_token_stream(800, 8);
            let target: Vec<u64> = turn1.iter().chain(suffix.iter()).copied().collect();

            // Turn 1 builds the prefix (C0 at 8 tokens, a periodic checkpoint at 16) on `fx`.
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(6, 100 * slot));
            fx.advance(&turn1[..8]);
            fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("capture C0");
            fx.advance(&turn1[8..]);
            fx.capture(CheckpointAnchorKind::PeriodicBoundary).expect("capture turn-1 checkpoint");
            let tree_before = fx.coordinator.radix_cache().stats();
            let manager_before = fx.manager_stats();

            // Turn 2 restores the shared prefix, then its prefill dies on the second chunk.
            assert_eq!(resume_prefix(&mut fx, &target), 16, "turn 2 must restore the turn-1 checkpoint");
            fx.advance(&suffix[..4]);
            let failure = catch_unwind(AssertUnwindSafe(|| encode_prefill_chunk_then_fail(&mut fx, &suffix[4..])));
            match failure {
                Ok(Err(_)) => {},
                Ok(Ok(())) => panic!("injected fault must surface as an error"),
                Err(_) => panic!("failed prefill panicked instead of returning an error"),
            }

            // (b) nothing is left held by the aborted request.
            let tree_after = fx.coordinator.radix_cache().stats();
            assert_eq!(tree_after.pinned_nodes, tree_before.pinned_nodes, "pins leaked by failed prefill");
            let manager_after = fx.manager_stats();
            assert_eq!(manager_after.hot_gpu_slots_pinned, manager_before.hot_gpu_slots_pinned);
            assert_eq!(manager_after.hot_gpu_slots_used, manager_before.hot_gpu_slots_used);
            assert_eq!(manager_after.staging_ring_slots_busy, 0);
            assert_eq!(manager_after.pending_offloads, 0);
            assert_eq!(manager_after.promotions_in_flight, 0);

            // (c) the retry on the same session restores the checkpoint again (resetting the
            // half-advanced state) and reproduces a fresh session's output bit for bit.
            assert_eq!(resume_prefix(&mut fx, &target), 16, "retry must restore the turn-1 checkpoint");
            let mut retried = Vec::new();
            for chunk in suffix.chunks(4) {
                fx.tokens.extend_from_slice(chunk);
                retried.extend(run_transformer_tokens::<B>(
                    &fx.context,
                    &fx.pool,
                    &fx.transformer,
                    &mut fx.state,
                    fx.model_dim,
                    chunk,
                    &fx.tokens,
                    None,
                ));
            }

            let mut fresh = CoordFixture::<B>::new(config, weights, |slot| big_cfg(6, 100 * slot));
            fresh.advance(&turn1[..8]);
            fresh.advance(&turn1[8..]);
            let mut expected = Vec::new();
            for chunk in suffix.chunks(4) {
                fresh.tokens.extend_from_slice(chunk);
                expected.extend(run_transformer_tokens::<B>(
                    &fresh.context,
                    &fresh.pool,
                    &fresh.transformer,
                    &mut fresh.state,
                    fresh.model_dim,
                    chunk,
                    &fresh.tokens,
                    None,
                ));
            }
            assert_bf16_bit_exact("retry after failed prefill vs fresh session", &expected, &retried);

            // No checkpoint lease survives: `remove` refuses leased checkpoints.
            fx.coordinator.flush_async_offloads();
            let ids: Vec<CheckpointId> = fx.coordinator.records_mut_for_test().keys().copied().collect();
            for id in ids {
                assert!(fx.coordinator.checkpoints().unwrap().remove(id), "checkpoint {id:?} still leased");
            }
        });
    });
}

// R2: the tree reports the checkpoint it displaced, and removing a C0 checkpoint unpins its node.
#[uzu_test]
fn radix_cache_tree_reports_displaced_checkpoint_and_unpins_removed_c0() {
    let mut tree = UnifiedRadixCache::new(16);
    let base = make_token_stream(5, 64);
    let (_, none) = tree.insert_prefix_displacing(&base, Some(CheckpointAnchorKind::Frontier), Some(CheckpointId(1)));
    assert_eq!(none, None);
    let (_, displaced) =
        tree.insert_prefix_displacing(&base, Some(CheckpointAnchorKind::Frontier), Some(CheckpointId(2)));
    assert_eq!(displaced, Some(CheckpointId(1)));
    let (_, same) = tree.insert_prefix_displacing(&base, Some(CheckpointAnchorKind::Frontier), Some(CheckpointId(2)));
    assert_eq!(same, None);
    assert_eq!(tree.checkpoint_at(&base), Some((CheckpointId(2), Some(CheckpointAnchorKind::Frontier))));
    assert_eq!(tree.checkpoint_at(&base[..10]), None);

    let mut c0_tokens = make_token_stream(6, 32);
    tree.insert_prefix(&c0_tokens, Some(CheckpointAnchorKind::PinnedAnchorC0), Some(CheckpointId(3)));
    c0_tokens.extend_from_slice(&make_token_stream(7, 8));
    tree.insert_prefix(&c0_tokens, Some(CheckpointAnchorKind::Frontier), Some(CheckpointId(4)));
    assert_eq!(tree.stats().pinned_nodes, 1);
    assert!(tree.remove_checkpoint(CheckpointId(3)));
    assert_eq!(tree.stats().pinned_nodes, 0);
    assert!(!tree.remove_checkpoint(CheckpointId(3)));
    // Leaf checkpoint removal prunes the now-empty leaf.
    let nodes_before = tree.stats().total_nodes;
    assert!(tree.remove_checkpoint(CheckpointId(4)));
    assert!(tree.stats().total_nodes < nodes_before);
    assert_eq!(tree.lru_unpinned_checkpoints(), vec![CheckpointId(2)]);
}

// Review 3: a victim whose offload dispatch aborts must honour a concurrent remove().
#[uzu_test]
fn radix_cache_aborted_victim_offload_honours_cancel() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let mut manager = make_manager::<B>(&context, &new_governor(), 2, 1);
        manager.test_disconnect_worker();
        let manager = Arc::new(manager);
        save_small(&manager, &context, 0, None).expect("save 0");
        save_small(&manager, &context, 1, None).expect("save 1");

        let (hook, reached, release) = pause_hook();
        manager.set_test_hook(TestHookPoint::Dispatch, Some(hook));
        let saver = {
            let m = Arc::clone(&manager);
            let c = Arc::clone(&context);
            thread::spawn(move || save_small(&m, &c, 2, None).map(|_| ()).map_err(|e| e.to_string()))
        };
        reached.recv_timeout(Duration::from_secs(10)).expect("dispatch reached hook");
        let remover = {
            let m = Arc::clone(&manager);
            thread::spawn(move || m.remove(CheckpointId(0)))
        };
        thread::sleep(Duration::from_millis(150));
        release.send(()).expect("release dispatch");
        assert!(saver.join().expect("saver").is_err(), "dead worker: save must fail");
        assert!(remover.join().expect("remover"));
        assert_eq!(manager.tier_of(CheckpointId(0)), None, "removed victim re-inserted into Tier 1");
        assert_eq!(manager.stats().hot_gpu_slots_used, 1);
        assert_eq!(manager.test_cancel_marker_count(), 0, "stale cancel marker");
        assert_eq!(manager.stats().staging_ring_slots_busy, 0);
    });
}

// Review 6: if the worker dies outside panic containment, queued jobs must not strand waiters.
#[uzu_test]
fn radix_cache_worker_death_drains_queued_jobs() {
    for_each_backend!(|B| {
        let context = create_context::<B>();
        let manager = Arc::new(make_manager::<B>(&context, &new_governor(), 2, 2));
        let (hook, reached, release) = pause_hook();
        manager.set_test_hook(TestHookPoint::Offload, Some(hook));
        save_small(&manager, &context, 0, None).expect("save 0");
        save_small(&manager, &context, 1, None).expect("save 1");
        save_small(&manager, &context, 2, None).expect("save 2 -> job A");
        reached.recv_timeout(Duration::from_secs(10)).expect("worker paused on job A");
        save_small(&manager, &context, 3, None).expect("save 3 -> job B queued");

        let armed = Arc::new(AtomicBool::new(true));
        let armed_hook = Arc::clone(&armed);
        manager.set_test_hook(
            TestHookPoint::WorkerLoop,
            Some(Arc::new(move || {
                if armed_hook.swap(false, Ordering::SeqCst) {
                    panic!("injected worker death");
                }
            })),
        );
        release.send(()).expect("release job A");
        let m = Arc::clone(&manager);
        run_with_timeout("flush after worker death", 5, move || m.flush_async_offloads());
        let stats = manager.stats();
        assert_eq!(stats.pending_offloads, 0);
        assert_eq!(stats.staging_ring_slots_busy, 0, "staging slot leaked for queued job");
        assert_eq!(stats.offloads_completed, 1);
        assert_eq!(stats.offload_failures, 1);
    });
}

// Review 1: at the node cap the newest checkpoint must survive; oldest non-C0 ones are evicted.
#[uzu_test]
fn radix_cache_coordinator_node_cap_keeps_newest_checkpoint() {
    coordinator_test("rv1-nodecap", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| TieredCheckpointConfig {
                max_radix_nodes: 6,
                ..big_cfg(8, 100 * slot)
            });
            fx.advance(&make_token_stream(100, 8));
            let c0 = fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("C0");
            for turn in 0..12u64 {
                fx.advance(&make_token_stream(400 + turn, 4));
                let id = fx.capture(CheckpointAnchorKind::PeriodicBoundary).expect("periodic");
                assert!(fx.coordinator.record(id).is_some(), "turn {turn}: newest checkpoint was evicted");
                assert_eq!(fx.coordinator.latest_checkpoint_len(), Some(fx.tokens.len()), "turn {turn}");
                assert!(fx.coordinator.checkpoints().unwrap().tier_of(id).is_some());
                assert!(fx.coordinator.radix_cache().stats().total_nodes <= 6, "turn {turn}: node cap exceeded");
            }
            assert_eq!(fx.coordinator.anchor_c0_id(), Some(c0));
            assert!(fx.coordinator.record(c0).is_some());
        });
    });
}

// Review 2: a checkpoint lost to a failed offload must not make rewind_or_match error.
#[uzu_test]
fn radix_cache_coordinator_dangling_checkpoint_falls_back() {
    coordinator_test("rv2-dangling", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(2, 100 * slot));
            fx.advance(&make_token_stream(100, 8));
            let c0 = fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("C0");
            fx.advance(&make_token_stream(200, 4));
            let p1 = fx.capture(CheckpointAnchorKind::PeriodicBoundary).expect("P1");
            let p1_tokens = fx.tokens.clone();
            fx.coordinator.checkpoints().unwrap().set_fail_offload_copyout(true);
            fx.advance(&make_token_stream(201, 4));
            fx.capture(CheckpointAnchorKind::PeriodicBoundary).expect("P2 evicts P1 to a failing offload");
            fx.coordinator.flush_async_offloads();
            assert_eq!(fx.coordinator.checkpoints().unwrap().tier_of(p1), None);
            fx.coordinator.checkpoints().unwrap().set_fail_offload_copyout(false);

            let plan = fx
                .coordinator
                .rewind_or_match(&p1_tokens, &mut fx.state, true, &fx.context)
                .expect("dangling checkpoint must fall back, not error");
            assert_eq!(plan.restored_checkpoint_len, 8, "falls back to ancestor C0");
            assert!(fx.coordinator.record(p1).is_none());
            assert_eq!(fx.coordinator.anchor_c0_id(), Some(c0));
        });
    });
}

// Review 7: the Tier 2 budget is also enforced after a promotion (restore).
#[uzu_test]
fn radix_cache_coordinator_enforces_budget_after_promotion() {
    coordinator_test("rv7-promo-budget", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(2, 3 * slot));
            fx.advance(&make_token_stream(100, 8));
            fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("C0");
            let mut prefixes = Vec::new();
            for turn in 0..4u64 {
                fx.advance(&make_token_stream(500 + turn, 4));
                fx.capture(CheckpointAnchorKind::PeriodicBoundary).expect("periodic");
                prefixes.push(fx.tokens.clone());
            }
            fx.coordinator.flush_async_offloads();
            assert_eq!(fx.manager_stats().cold_host_snapshots, 3);

            let budget = fx.slot_bytes;
            fx.coordinator.set_tier2_max_bytes(budget);
            let plan =
                fx.coordinator.rewind_or_match(&prefixes[1], &mut fx.state, true, &fx.context).expect("promote P2");
            assert_eq!(plan.restored_checkpoint_len, prefixes[1].len());
            fx.coordinator.flush_async_offloads();
            let stats = fx.manager_stats();
            assert!(
                stats.cold_host_bytes <= budget,
                "Tier 2 {} > budget {budget} after promotion",
                stats.cold_host_bytes
            );
        });
    });
}

// Review 1: compaction frees checkpoint-less structure without changing prefix matching.
#[uzu_test]
fn radix_cache_tree_compaction_preserves_matching() {
    let mut tree = UnifiedRadixCache::new(16);
    let trunk = make_token_stream(9, 96);
    for (i, end) in [32usize, 64, 96].into_iter().enumerate() {
        tree.insert_prefix(
            &trunk[..end],
            Some(CheckpointAnchorKind::PeriodicBoundary),
            Some(CheckpointId(i as u64 + 1)),
        );
    }
    assert_eq!(tree.stats().total_nodes, 4);
    assert!(tree.remove_checkpoint(CheckpointId(1)));
    assert!(tree.remove_checkpoint(CheckpointId(2)));
    assert_eq!(tree.compact_checkpointless_nodes(), 2);
    assert_eq!(tree.stats().total_nodes, 2);
    let m = tree.match_prefix(&trunk);
    assert_eq!(m.matched_tokens, 96);
    assert_eq!(m.nearest_checkpoint_id, Some(CheckpointId(3)));
    assert_eq!(tree.collect_kv_pages(m.matched_node).len(), 96 / 16);
}

#[uzu_test]
fn radix_cache_coordinator_multiturn_frontier_advances_every_turn() {
    coordinator_test("multiturn-frontier", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| TieredCheckpointConfig {
                hot_gpu_slots: 3,
                tier2_max_bytes: slot,
                ..TieredCheckpointConfig::default()
            });

            // Turn 1 (cold): ends past anchor_c0, captures PinnedAnchorC0.
            fx.advance(&make_token_stream(1000, 12));
            let c0_len = fx.tokens.len();
            let c0 = fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("C0");
            assert_eq!(fx.coordinator.anchor_c0_id(), Some(c0));
            assert_eq!(fx.coordinator.advance_frontier_checkpoint(&fx.tokens, &fx.state, None).expect("no-op at C0"), None);

            // Turns 2..=5: each turn grows by < 8192 tokens (so periodic policy returns None),
            // simulating the live Qwen4 session that froze at Turn 1.
            let mut prev_cached = 0usize;
            let mut prev_frontier: Option<CheckpointId> = None;
            for turn in 2..=5u64 {
                let prev_end = fx.tokens.len();
                let followup = make_token_stream(2000 + turn, 4);
                let mut turn_prompt = fx.tokens.clone();
                turn_prompt.extend_from_slice(&followup);

                let plan = fx
                    .coordinator
                    .rewind_or_match(&turn_prompt, &mut fx.state, true, &fx.context)
                    .expect("rewind_or_match");
                assert_eq!(plan.restored_checkpoint_len, prev_end, "turn {turn}: expected hit at previous turn end");
                assert!(
                    plan.restored_checkpoint_len > prev_cached,
                    "turn {turn}: cached_tokens did not advance ({} <= {prev_cached})",
                    plan.restored_checkpoint_len
                );
                prev_cached = plan.restored_checkpoint_len;

                // Simulate prefill of followup + decode reply.
                fx.advance(&followup);
                fx.advance(&make_token_stream(3000 + turn, 2));

                // Periodic policy stays None because delta << 8192.
                assert_eq!(
                    fx.coordinator.policy().classify_checkpoint(
                        fx.coordinator.anchor_c0_id().is_some(),
                        fx.coordinator.latest_periodic_checkpoint_len().unwrap_or(0),
                        fx.tokens.len(),
                        false,
                    ),
                    None,
                    "turn {turn}: periodic policy should not fire for small deltas"
                );

                // Rolling frontier advances and cleanly replaces the previous frontier.
                let new_frontier = fx
                    .coordinator
                    .advance_frontier_checkpoint(&fx.tokens, &fx.state, None)
                    .expect("advance_frontier_checkpoint")
                    .expect("new frontier captured");
                if let Some(old_id) = prev_frontier {
                    assert_ne!(old_id, new_frontier);
                    assert!(fx.coordinator.record(old_id).is_none(), "turn {turn}: old frontier record leaked");
                    assert_eq!(
                        fx.coordinator.checkpoints().unwrap().tier_of(old_id),
                        None,
                        "turn {turn}: old frontier slot leaked"
                    );
                }
                prev_frontier = Some(new_frontier);

                // C0 remains pinned; latest_checkpoint_len advances; periodic anchor length stays at C0.
                assert_eq!(fx.coordinator.anchor_c0_id(), Some(c0));
                assert!(fx.coordinator.record(c0).is_some());
                assert_eq!(fx.coordinator.latest_checkpoint_len(), Some(fx.tokens.len()));
                assert_eq!(fx.coordinator.latest_periodic_checkpoint_len(), Some(c0_len));
            }
        });
    });
}

#[uzu_test]
fn radix_cache_live_state_fast_path_and_invalidation() {
    coordinator_test("live-fast-path", |config, weights| {
        for_each_backend!(|B| {
            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(4, 4 * slot));

            // Turn 1: capture C0; live_state_ckpt_id tracks it immediately.
            fx.advance(&make_token_stream(4000, 10));
            let c0 = fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("C0");
            assert_eq!(fx.coordinator.live_state_ckpt_id(), Some(c0));

            // (a) Turn 2 sequential continuation hits the zero-copy live-state fast path.
            let followup = make_token_stream(4001, 4);
            let mut turn2_prompt = fx.tokens.clone();
            turn2_prompt.extend_from_slice(&followup);
            let plan = fx
                .coordinator
                .rewind_or_match(&turn2_prompt, &mut fx.state, true, &fx.context)
                .expect("turn 2 match");
            assert!(plan.live_fast_path, "sequential continuation should use live fast path");
            assert_eq!(plan.restored_checkpoint_len, fx.tokens.len());

            // Advance and capture rolling frontier; fast path tracks the new frontier id.
            fx.advance(&followup);
            let f1 = fx
                .coordinator
                .advance_frontier_checkpoint(&fx.tokens, &fx.state, None)
                .expect("frontier")
                .expect("frontier id");
            assert_eq!(fx.coordinator.live_state_ckpt_id(), Some(f1));

            let mut turn3_prompt = fx.tokens.clone();
            turn3_prompt.extend_from_slice(&make_token_stream(4002, 3));
            let plan3 = fx
                .coordinator
                .rewind_or_match(&turn3_prompt, &mut fx.state, true, &fx.context)
                .expect("turn 3 match");
            assert!(plan3.live_fast_path, "frontier continuation should use live fast path");
            assert_eq!(plan3.restored_checkpoint_len, fx.tokens.len());

            // (b) Explicit invalidation (rewind/reset/export/import/abort) forces full Tier 1 restore.
            fx.coordinator.invalidate_live_state();
            assert_eq!(fx.coordinator.live_state_ckpt_id(), None);
            let plan_after_inv = fx
                .coordinator
                .rewind_or_match(&turn3_prompt, &mut fx.state, true, &fx.context)
                .expect("post-invalidation match");
            assert!(!plan_after_inv.live_fast_path, "invalidated live state must take full Tier 1 restore");
            assert_eq!(plan_after_inv.restored_checkpoint_len, fx.tokens.len());

            // Capturing again restores fast-path eligibility, and a divergent prompt (rewind) clears it.
            let f2_tokens = {
                let mut t = fx.tokens.clone();
                t.extend_from_slice(&make_token_stream(4003, 2));
                t
            };
            fx.advance(&make_token_stream(4003, 2));
            let f2 = fx
                .coordinator
                .advance_frontier_checkpoint(&f2_tokens, &fx.state, None)
                .expect("frontier 2")
                .expect("frontier 2 id");
            assert_eq!(fx.coordinator.live_state_ckpt_id(), Some(f2));

            // Diverge right after C0 -> must NOT take fast path (restores C0 via full restore) and clears live id.
            let mut diverged = fx.tokens[..10].to_vec();
            diverged.extend_from_slice(&make_token_stream(9999, 5));
            let plan_div = fx
                .coordinator
                .rewind_or_match(&diverged, &mut fx.state, true, &fx.context)
                .expect("diverged match");
            assert!(!plan_div.live_fast_path, "rewind to ancestor C0 must not use live fast path");
            assert_eq!(plan_div.restored_checkpoint_len, 10);
            assert_eq!(fx.coordinator.live_state_ckpt_id(), None);
        });
    });
}

#[uzu_test]
fn radix_cache_disk_index_skips_scan_when_ram_beats_disk() {
    use crate::engine::radix_cache::disk::{DiskCheckpointHeader, DiskCheckpointWriter, DiskModelFingerprint, hash_tokens, write_checkpoint_atomic};

    coordinator_test("disk-index-skip", |config, weights| {
        for_each_backend!(|B| {
            let dir = std::env::temp_dir().join(format!("uzu-radix-idx-skip-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp disk cache dir");

            let fp = DiskModelFingerprint {
                model_id: "test-model".into(),
                kv_layout: "paged".into(),
                num_layers: 1,
                layer_kinds: vec!["empty".into()],
            };

            let mut fx = CoordFixture::<B>::new(config, weights, |slot| big_cfg(4, 4 * slot));
            fx.advance(&make_token_stream(5000, 12));
            fx.capture(CheckpointAnchorKind::PinnedAnchorC0).expect("C0");

            // Write a .radx file shorter than/equal to the in-memory checkpoint (len=12).
            let short_tokens = fx.tokens[..12].to_vec();
            let short_header = DiskCheckpointHeader {
                fingerprint: fp.clone(),
                token_len: 12,
                prefix_hash: hash_tokens(&short_tokens),
                tokens: short_tokens,
                layers: vec![],
                stream_ops: vec![],
                speculator: None,
            };
            let _ = write_checkpoint_atomic(&dir, &short_header, &[], 1024 * 1024).expect("write short radx");

            let writer = DiskCheckpointWriter::new(dir.clone(), 1024 * 1024);
            fx.coordinator.set_disk_cache_for_test(writer, fp.clone());

            // Growing prompt matches 12 tokens in RAM; disk max is 12 -> must skip directory scan completely.
            let mut prompt = fx.tokens.clone();
            prompt.extend_from_slice(&make_token_stream(5001, 4));
            let plan = fx.coordinator.rewind_or_match(&prompt, &mut fx.state, true, &fx.context).expect("ram hit");
            assert_eq!(plan.restored_checkpoint_len, 12);
            assert_eq!(fx.coordinator.disk_scan_count(), 0, "disk scan should be skipped when RAM >= disk max");

            // Now add a strictly longer .radx file (len=16) and register it in the writer's index.
            let long_header = DiskCheckpointHeader {
                fingerprint: fp.clone(),
                token_len: 16,
                prefix_hash: hash_tokens(&prompt),
                tokens: prompt.clone(),
                layers: vec![],
                stream_ops: vec![],
                speculator: None,
            };
            let long_path = write_checkpoint_atomic(&dir, &long_header, &[], 1024 * 1024).expect("write long radx");
            // Re-attach a fresh writer initialized from the directory so the index sees len=16.
            let writer2 = DiskCheckpointWriter::new(dir.clone(), 1024 * 1024);
            assert!(writer2.has_strictly_longer_than(12));
            assert!(!writer2.has_strictly_longer_than(16));
            fx.coordinator.set_disk_cache_for_test(writer2, fp);

            let mut longer_prompt = prompt.clone();
            longer_prompt.extend_from_slice(&make_token_stream(5002, 2));
            let _ = fx.coordinator.rewind_or_match(&longer_prompt, &mut fx.state, true, &fx.context);
            assert_eq!(fx.coordinator.disk_scan_count(), 1, "disk scan must run when a longer .radx exists");

            let _ = std::fs::remove_file(long_path);
            let _ = std::fs::remove_dir_all(&dir);
        });
    });
}
