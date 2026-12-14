use std::{
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use futures::executor::block_on;
use half::bf16;
use serde_json::json;
use uzu_engine_macros::uzu_test;

use super::{
    CheckpointAnchorKind, CheckpointId, CheckpointLayerSpec, CheckpointPolicy, CheckpointTier, HybridPrefixCoordinator,
    MAX_PERIODIC_CHECKPOINT_INTERVAL, MIN_PERIODIC_CHECKPOINT_INTERVAL, RadixMatch, TieredCheckpointConfig,
    TieredCheckpointManager, UnifiedRadixCache,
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
    assert_eq!(config.hot_gpu_slots, 16);
    assert_eq!(config.staging_ring_slots, 2);

    {
        let manager = TieredCheckpointManager::<B>::new(
            Arc::clone(&context),
            Arc::clone(&governor),
            layer_specs.clone(),
            config.clone(),
        )
        .expect("create tiered checkpoint manager");

        // Verify MemoryGovernor accounting matches 16 * slot_bytes under "deltanet_checkpoints".
        let expected_reserved = 16 * slot_bytes;
        assert_eq!(manager.reserved_bytes(), expected_reserved);
        let gov_snap = governor.snapshot();
        assert_eq!(gov_snap.per_model_bytes.get("deltanet_checkpoints"), Some(&expected_reserved));
        assert_eq!(gov_snap.logical_reserved_bytes, expected_reserved);

        // Save 20 checkpoints: C0 (PinnedAnchorC0) + C1..C19 (unpinned).
        // Oldest unpinned C1..=C4 must offload through the 2-slot staging ring to Tier 2.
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
        assert_eq!(stats.hot_gpu_slots_total, 16);
        assert_eq!(stats.hot_gpu_slots_used, 16);
        assert_eq!(stats.hot_gpu_slots_pinned, 1);
        assert_eq!(stats.staging_ring_slots_total, 2);
        assert_eq!(stats.staging_ring_slots_busy, 0);
        assert_eq!(stats.pending_offloads, 0);
        assert_eq!(stats.cold_host_snapshots, 4);
        assert_eq!(stats.cold_host_bytes, 4 * slot_bytes);
        assert_eq!(stats.offloads_completed, 4);

        // Governor reservation never exceeded the wired Tier 1 pool size (16 * slot_bytes).
        assert_eq!(governor.snapshot().logical_reserved_bytes, expected_reserved);

        // Anchor C0 stayed pinned in Tier 1; C1..=C4 are in Tier 2; C5..=C19 are in Tier 1.
        assert_eq!(manager.tier_of(CheckpointId(0)), Some(CheckpointTier::HotGpu));
        for idx in 1..=4u64 {
            assert_eq!(manager.tier_of(CheckpointId(idx)), Some(CheckpointTier::ColdHost));
        }
        for idx in 5..=19u64 {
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

        // Promote cold C1 from Tier 2 back to Tier 1; verify bit-exact promotion and eviction of C5.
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
        assert_eq!(manager.tier_of(CheckpointId(5)), Some(CheckpointTier::ColdHost));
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
    assert!(!after_drop.per_model_bytes.contains_key("deltanet_checkpoints"));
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
        c0_plan.restore_elapsed_us < 5_000,
        "expected Anchor C0 GPU restore < 5 ms, took {} us",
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
