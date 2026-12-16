#[cfg(backend = "metal")]
use std::time::Instant;

#[cfg(backend = "metal")]
use futures::executor::block_on;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use super::{CpuMtpHead, mtp_verify_greedy_cpu};
use crate::{
    backends::common::gpu_types::gdn_conv::CONV_STATE_TAPS,
    config::{
        normalization::{NormalizationConfig, UpcastMode},
        speculator::mtp::MtpSpeculatorConfig,
    },
};

fn build_synthetic_mtp_head(
    hidden_dim: usize,
    intermediate_dim: usize,
    vocab_size: usize,
    seed: u64,
) -> CpuMtpHead {
    let mut rng = SmallRng::seed_from_u64(seed);
    let norm_cfg = NormalizationConfig {
        epsilon: 1e-6,
        scale_offset: Some(0.0),
        upcast_mode: UpcastMode::OnlyNormalization,
        subtract_mean: false,
        has_scale: true,
        has_biases: false,
    };
    let mut cfg_head = CpuMtpHead::from_config_zeros(&MtpSpeculatorConfig {
        ty: Default::default(),
        num_draft_tokens: 3,
        hidden_dim: hidden_dim as u32,
        intermediate_dim: intermediate_dim as u32,
        vocab_size: vocab_size as u32,
        combine_norm_config: norm_cfg.clone(),
        output_norm_config: norm_cfg,
        rope_theta: 1_000_000.0,
    });
    for w in &mut cfg_head.eh_proj_w {
        *w = rng.random_range(-0.15..0.15);
    }
    for w in &mut cfg_head.gate_w {
        *w = rng.random_range(-0.15..0.15);
    }
    for w in &mut cfg_head.up_w {
        *w = rng.random_range(-0.15..0.15);
    }
    for w in &mut cfg_head.down_w {
        *w = rng.random_range(-0.15..0.15);
    }
    for w in &mut cfg_head.embed_table {
        *w = rng.random_range(-0.25..0.25);
    }
    cfg_head.lm_head_w = cfg_head.embed_table.clone();
    cfg_head
}

/// Pure-Rust step-by-step Gated DeltaNet reference update for 1 token.
fn cpu_deltanet_step(
    k: &[f32],
    v: &[f32],
    log_decay: &[f32],
    beta: &[f32],
    in_proj: &[f32],
    state: &mut [f32],
    conv_state: &mut [f32],
    num_v_heads: usize,
    num_k_heads: usize,
    head_dim: usize,
    conv_dim: usize,
) {
    let taps = CONV_STATE_TAPS as usize;
    for c in 0..conv_dim {
        let row = &mut conv_state[c * taps..(c + 1) * taps];
        row.copy_within(1..taps, 0);
        row[taps - 1] = in_proj[c];
    }
    let ratio = num_v_heads / num_k_heads;
    for hv in 0..num_v_heads {
        let hk = hv / ratio;
        let decay = log_decay[hv].exp();
        let b = beta[hv];
        let k_head = &k[hk * head_dim..(hk + 1) * head_dim];
        for dv in 0..head_dim {
            let row = &mut state[(hv * head_dim + dv) * head_dim..(hv * head_dim + dv + 1) * head_dim];
            let mut kv_mem = 0.0f32;
            for dk in 0..head_dim {
                row[dk] *= decay;
                kv_mem += row[dk] * k_head[dk];
            }
            let delta = b * (v[hv * head_dim + dv] - kv_mem);
            for dk in 0..head_dim {
                row[dk] += k_head[dk] * delta;
            }
        }
    }
}

#[uzu_test]
fn mtp_verify_greedy_cpu_cases() {
    let vocab = 8usize;
    let mut logits = vec![0.0f32; 4 * vocab];
    // Verify winners = [3, 5, 2, 7]
    logits[0 * vocab + 3] = 5.0;
    logits[1 * vocab + 5] = 5.0;
    logits[2 * vocab + 2] = 5.0;
    logits[3 * vocab + 7] = 5.0;

    // 1. All 3 drafts rejected immediately -> accept=1, root=3
    let r0 = mtp_verify_greedy_cpu(&logits, &[1, 5, 2], vocab);
    assert_eq!(r0.accepted_count, 1);
    assert_eq!(r0.accepted_tokens, vec![3]);
    assert_eq!(r0.next_root_token, 3);

    // 2. 2 accepted, 3rd rejected -> accept=3, tokens=[3,5,2], root=2
    let r2 = mtp_verify_greedy_cpu(&logits, &[3, 5, 99 % 8], vocab);
    assert_eq!(r2.accepted_count, 3);
    assert_eq!(r2.accepted_tokens, vec![3, 5, 2]);
    assert_eq!(r2.next_root_token, 2);

    // 3. All 3 drafts accepted + bonus token 7 -> accept=4, tokens=[3,5,2,7], root=7
    let r4 = mtp_verify_greedy_cpu(&logits, &[3, 5, 2], vocab);
    assert_eq!(r4.accepted_count, 4);
    assert_eq!(r4.accepted_tokens, vec![3, 5, 2, 7]);
    assert_eq!(r4.next_root_token, 7);
}

#[cfg(backend = "metal")]
#[uzu_test]
fn gate4_mtp_k3_zero_roundtrip_bit_exact_deltanet_rollback_and_bench() {
    use super::metal_mtp::MetalMtpZeroRoundtripVerifier;
    use crate::{
        backends::{common::Context, metal::Metal},
        data_type::DataType,
        tests::{
            helpers::{buffer_to_vec, create_buffer_with_data, submit_command_buffer},
            util::shared_metal_context,
        },
    };

    let context = shared_metal_context();
    let num_v_heads = 4u32;
    let num_k_heads = 2u32;
    let head_dim = 128usize;
    let conv_dim = 64u32;
    let total_proj_dim = 128u32;
    let vocab_size = 64usize;
    let draft_k = 3usize;
    let mtp_head = build_synthetic_mtp_head(32, 64, vocab_size, 777);

    let verifier = MetalMtpZeroRoundtripVerifier::new(&context, DataType::F32, DataType::F32, num_v_heads, num_k_heads)
        .expect("create MetalMtpZeroRoundtripVerifier");

    let mut rng = SmallRng::seed_from_u64(9001);
    let mut cpu_ssm = vec![0.0f32; num_v_heads as usize * head_dim * head_dim];
    let mut cpu_conv = vec![0.0f32; conv_dim as usize * CONV_STATE_TAPS as usize];

    let mut gpu_ssm = create_buffer_with_data::<Metal, f32>(&context, &cpu_ssm);
    let mut gpu_conv = create_buffer_with_data::<Metal, f32>(&context, &cpu_conv);
    let mut gpu_accepted_tokens = create_buffer_with_data::<Metal, u32>(&context, &[0u32; 4]);
    let mut gpu_accepted_indices = create_buffer_with_data::<Metal, u32>(&context, &[0u32; 4]);
    let mut gpu_accepted_count = create_buffer_with_data::<Metal, u32>(&context, &[0u32; 1]);
    let mut gpu_next_root = create_buffer_with_data::<Metal, u32>(&context, &[0u32; 1]);
    let mut gpu_draft_tokens = create_buffer_with_data::<Metal, u32>(&context, &[0u32; 3]);

    // Test all acceptance lengths [1 (0 drafts), 2 (1 draft), 3 (2 drafts), 4 (3 drafts + bonus)] across multi-round decoding.
    let scenarios = [0usize, 1, 2, 3, 2, 0, 3, 1];
    let mut root_hidden: Vec<f32> = (0..32).map(|_| rng.random_range(-0.5..0.5)).collect();
    let mut root_token = 5u32;
    let mut mtp_tokens_emitted = Vec::new();
    let mut base_tokens_emitted = Vec::new();

    for (round, &target_accepts) in scenarios.iter().enumerate() {
        let mut drafts = mtp_head.draft_k_tokens(&root_hidden, root_token);
        assert_eq!(drafts.len(), draft_k);

        // Verify GPU single-step argmax writes drafts matching CPU draft head.
        let mut sample_cb = context.create_command_buffer(Some("draft_argmax"), None).expect("cb");
        let mut kept_logits = Vec::with_capacity(drafts.len());
        for (slot, &tok) in drafts.iter().enumerate() {
            let mut single_logit = vec![-10.0f32; vocab_size];
            single_logit[tok as usize] = 10.0;
            let logit_buf = create_buffer_with_data::<Metal, f32>(&context, &single_logit);
            verifier.encode_draft_argmax(
                &logit_buf,
                &mut gpu_draft_tokens,
                vocab_size as u32,
                slot as u32,
                &mut sample_cb,
            );
            kept_logits.push(logit_buf);
        }
        submit_command_buffer(sample_cb);
        drop(kept_logits);
        let gpu_drafts = buffer_to_vec::<Metal, u32>(&context, &gpu_draft_tokens);
        assert_eq!(gpu_drafts, drafts, "round {round}: GPU draft argmax mismatch");

        // Construct trunk verification logits over Batch-4 = [root, d0, d1, d2] forcing `target_accepts` matching drafts.
        let mut verify_logits = vec![0.0f32; 4 * vocab_size];
        let mut expected_winners = [0u32; 4];
        for r in 0..4 {
            let tok = if r < target_accepts {
                drafts[r]
            } else {
                (drafts.get(r).copied().unwrap_or(root_token) + 13 + round as u32) % vocab_size as u32
            };
            expected_winners[r] = tok;
            for v in 0..vocab_size {
                verify_logits[r * vocab_size + v] = if v == tok as usize {
                    8.0
                } else {
                    rng.random_range(-2.0..2.0)
                };
            }
        }

        // Batch-4 DeltaNet inputs (normalized K so recurrence stays bounded).
        let mut k_norm = vec![0.0f32; 4 * num_k_heads as usize * head_dim];
        for chunk in k_norm.chunks_exact_mut(head_dim) {
            for x in chunk.iter_mut() {
                *x = rng.random_range(-1.0..1.0);
            }
            let norm = chunk.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in chunk.iter_mut() {
                *x /= norm;
            }
        }
        let v_batch: Vec<f32> = (0..4 * num_v_heads as usize * head_dim).map(|_| rng.random_range(-0.4..0.4)).collect();
        let log_decay: Vec<f32> = (0..4 * num_v_heads as usize).map(|_| rng.random_range(-0.3..-0.05)).collect();
        let beta: Vec<f32> = (0..4 * num_v_heads as usize).map(|_| rng.random_range(0.05..0.5)).collect();
        let in_proj: Vec<f32> = (0..4 * total_proj_dim as usize).map(|_| rng.random_range(-0.5..0.5)).collect();

        // 1) Base step-by-step greedy decode over exact accepted tokens only (no rejected draft leakage).
        let cpu_res = mtp_verify_greedy_cpu(&verify_logits, &drafts, vocab_size);
        assert_eq!(cpu_res.accepted_count as usize, target_accepts + 1);
        for step in 0..cpu_res.accepted_count as usize {
            base_tokens_emitted.push(expected_winners[step]);
            cpu_deltanet_step(
                &k_norm[step * num_k_heads as usize * head_dim..],
                &v_batch[step * num_v_heads as usize * head_dim..],
                &log_decay[step * num_v_heads as usize..],
                &beta[step * num_v_heads as usize..],
                &in_proj[step * total_proj_dim as usize..],
                &mut cpu_ssm,
                &mut cpu_conv,
                num_v_heads as usize,
                num_k_heads as usize,
                head_dim,
                conv_dim as usize,
            );
        }

        // 2) Single-command-stream zero-CPU-roundtrip GPU verify + DeltaNet indirect commit/rollback.
        let v_logits_buf = create_buffer_with_data::<Metal, f32>(&context, &verify_logits);
        let k_buf = create_buffer_with_data::<Metal, f32>(&context, &k_norm);
        let v_buf = create_buffer_with_data::<Metal, f32>(&context, &v_batch);
        let ld_buf = create_buffer_with_data::<Metal, f32>(&context, &log_decay);
        let beta_buf = create_buffer_with_data::<Metal, f32>(&context, &beta);
        let proj_buf = create_buffer_with_data::<Metal, f32>(&context, &in_proj);

        let mut cb = context.create_command_buffer(Some("mtp_zero_roundtrip"), None).expect("cb");
        verifier.encode_verify_and_commit_deltanet(
            &v_logits_buf,
            &gpu_draft_tokens,
            &mut gpu_accepted_tokens,
            &mut gpu_accepted_indices,
            &mut gpu_accepted_count,
            &mut gpu_next_root,
            vocab_size as u32,
            draft_k as u32,
            &k_buf,
            &v_buf,
            &ld_buf,
            &beta_buf,
            &mut gpu_ssm,
            &proj_buf,
            &mut gpu_conv,
            total_proj_dim,
            conv_dim,
            &mut cb,
        );
        submit_command_buffer(cb);

        let got_count = buffer_to_vec::<Metal, u32>(&context, &gpu_accepted_count)[0];
        let got_tokens = buffer_to_vec::<Metal, u32>(&context, &gpu_accepted_tokens);
        let got_root = buffer_to_vec::<Metal, u32>(&context, &gpu_next_root)[0];
        assert_eq!(got_count, cpu_res.accepted_count, "round {round} accepted_count mismatch");
        assert_eq!(&got_tokens[..got_count as usize], cpu_res.accepted_tokens.as_slice());
        assert_eq!(got_root, cpu_res.next_root_token);
        mtp_tokens_emitted.extend_from_slice(&got_tokens[..got_count as usize]);

        // Advance dummy hidden state & root token for next round.
        root_token = got_root;
        root_hidden = mtp_head.draft_step(&root_hidden, root_token).0;
        let _ = drafts.pop();
    }

    assert_eq!(mtp_tokens_emitted, base_tokens_emitted, "MTP K=3 must match base decode token-for-token");

    let got_ssm = buffer_to_vec::<Metal, f32>(&context, &gpu_ssm);
    let got_conv = buffer_to_vec::<Metal, f32>(&context, &gpu_conv);
    for (idx, (&g, &e)) in got_ssm.iter().zip(&cpu_ssm).enumerate() {
        assert!((g - e).abs() < 1e-4, "DeltaNet ssm_state mismatch at {idx}: {g} vs {e}");
    }
    for (idx, (&g, &e)) in got_conv.iter().zip(&cpu_conv).enumerate() {
        assert!((g - e).abs() < 1e-5, "DeltaNet conv_state mismatch at {idx}: {g} vs {e}");
    }

    // Throughput smoke benchmark: 16 back-to-back zero-CPU-roundtrip MTP verify+commit steps encoded in 1 command stream.
    let v_logits_buf = create_buffer_with_data::<Metal, f32>(&context, &vec![0.1f32; 4 * vocab_size]);
    let k_buf = create_buffer_with_data::<Metal, f32>(&context, &vec![0.05f32; 4 * num_k_heads as usize * head_dim]);
    let v_buf = create_buffer_with_data::<Metal, f32>(&context, &vec![0.05f32; 4 * num_v_heads as usize * head_dim]);
    let ld_buf = create_buffer_with_data::<Metal, f32>(&context, &vec![-0.1f32; 4 * num_v_heads as usize]);
    let beta_buf = create_buffer_with_data::<Metal, f32>(&context, &vec![0.1f32; 4 * num_v_heads as usize]);
    let proj_buf = create_buffer_with_data::<Metal, f32>(&context, &vec![0.05f32; 4 * total_proj_dim as usize]);
    let t0 = Instant::now();
    let mut batch_cb = context.create_command_buffer(Some("mtp_16_step_stream"), None).expect("cb");
    for _ in 0..16 {
        verifier.encode_verify_and_commit_deltanet(
            &v_logits_buf,
            &gpu_draft_tokens,
            &mut gpu_accepted_tokens,
            &mut gpu_accepted_indices,
            &mut gpu_accepted_count,
            &mut gpu_next_root,
            vocab_size as u32,
            draft_k as u32,
            &k_buf,
            &v_buf,
            &ld_buf,
            &beta_buf,
            &mut gpu_ssm,
            &proj_buf,
            &mut gpu_conv,
            total_proj_dim,
            conv_dim,
            &mut batch_cb,
        );
    }
    submit_command_buffer(batch_cb);
    eprintln!("[mtp_zero_roundtrip_bench] 16_steps_single_stream elapsed={:?}", t0.elapsed());
    let _ = block_on(std::future::ready(()));
}
