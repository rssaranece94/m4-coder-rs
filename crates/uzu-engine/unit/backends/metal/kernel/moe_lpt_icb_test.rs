use std::time::Instant;

use futures::executor::block_on;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            BufferRef, CommandBufferEncoding, Context,
            gpu_types::moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
            kernel::moe::{MoeExpertActivation, MoeKernel},
        },
        metal::{
            Metal,
            kernel::moe::{
                MetalMoeKernel,
                icb::{LptChunkTask, MoeIcb4QueueDispatcher, lpt_partition_4_queues, lpt_sort_chunks},
            },
        },
    },
    data_type::DataType,
    tests::{
        helpers::{buffer_to_vec, create_buffer_with_data, submit_command_buffer},
        util::shared_metal_context,
    },
};

#[uzu_test]
fn moe_lpt_partition_balances_4_queues() {
    let mut chunks = vec![
        LptChunkTask { expert_idx: 0, pair_start: 0, count: 1, reserved: 0 },
        LptChunkTask { expert_idx: 1, pair_start: 1, count: 32, reserved: 0 },
        LptChunkTask { expert_idx: 2, pair_start: 33, count: 4, reserved: 0 },
        LptChunkTask { expert_idx: 3, pair_start: 37, count: 30, reserved: 0 },
        LptChunkTask { expert_idx: 4, pair_start: 67, count: 29, reserved: 0 },
        LptChunkTask { expert_idx: 5, pair_start: 96, count: 28, reserved: 0 },
        LptChunkTask { expert_idx: 6, pair_start: 124, count: 3, reserved: 0 },
        LptChunkTask { expert_idx: 7, pair_start: 127, count: 2, reserved: 0 },
    ];
    lpt_sort_chunks(&mut chunks);
    assert_eq!(
        chunks.iter().map(|c| c.count).collect::<Vec<_>>(),
        vec![32, 30, 29, 28, 4, 3, 2, 1],
        "LPT sort must order chunks strictly descending by token count"
    );

    let bins = lpt_partition_4_queues(&chunks);
    let loads: [u32; 4] = std::array::from_fn(|q| bins[q].iter().map(|c| c.count).sum());
    assert_eq!(loads.iter().sum::<u32>(), 129);
    assert_eq!(loads, [33, 32, 32, 32]);
}

#[uzu_test]
fn moe_icb_4_queue_matches_cpu_fp32_and_benchmarks_staged_vs_mega() {
    let context = shared_metal_context();
    let dispatcher = MoeIcb4QueueDispatcher::new(context.clone(), 64).expect("create 4-queue ICB dispatcher");

    let model_dim = 64u32;
    let hidden_dim = 32u32;
    let num_experts = 8u32;
    let chunks = vec![
        LptChunkTask { expert_idx: 0, pair_start: 0, count: 2, reserved: 0 },
        LptChunkTask { expert_idx: 1, pair_start: 2, count: 16, reserved: 0 },
        LptChunkTask { expert_idx: 2, pair_start: 18, count: 1, reserved: 0 },
        LptChunkTask { expert_idx: 3, pair_start: 19, count: 12, reserved: 0 },
        LptChunkTask { expert_idx: 4, pair_start: 31, count: 10, reserved: 0 },
        LptChunkTask { expert_idx: 5, pair_start: 41, count: 8, reserved: 0 },
        LptChunkTask { expert_idx: 6, pair_start: 49, count: 3, reserved: 0 },
        LptChunkTask { expert_idx: 7, pair_start: 52, count: 4, reserved: 0 },
    ];
    let total_tokens = 56usize;

    let mut rng = SmallRng::seed_from_u64(4242);
    let input_vec: Vec<f32> = (0..total_tokens * model_dim as usize).map(|_| rng.random_range(-0.5..0.5)).collect();
    let w_gate_vec: Vec<f32> =
        (0..num_experts as usize * hidden_dim as usize * model_dim as usize).map(|_| rng.random_range(-0.2..0.2)).collect();
    let w_up_vec: Vec<f32> =
        (0..num_experts as usize * hidden_dim as usize * model_dim as usize).map(|_| rng.random_range(-0.2..0.2)).collect();
    let w_down_vec: Vec<f32> =
        (0..num_experts as usize * model_dim as usize * hidden_dim as usize).map(|_| rng.random_range(-0.2..0.2)).collect();

    // CPU FP32 reference over the same LPT chunks.
    let mut expected = vec![0.0f32; total_tokens * model_dim as usize];
    for chunk in &chunks {
        let e = chunk.expert_idx as usize;
        let gu_base = e * hidden_dim as usize * model_dim as usize;
        let dn_base = e * model_dim as usize * hidden_dim as usize;
        for t in chunk.pair_start as usize..(chunk.pair_start + chunk.count) as usize {
            let x = &input_vec[t * model_dim as usize..(t + 1) * model_dim as usize];
            let mut hidden = vec![0.0f32; hidden_dim as usize];
            for h in 0..hidden_dim as usize {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for k in 0..model_dim as usize {
                    g += x[k] * w_gate_vec[gu_base + h * model_dim as usize + k];
                    u += x[k] * w_up_vec[gu_base + h * model_dim as usize + k];
                }
                let silu = g / (1.0f32 + (-g).exp());
                hidden[h] = silu * u;
            }
            for m in 0..model_dim as usize {
                let mut acc = 0.0f32;
                for h in 0..hidden_dim as usize {
                    acc += hidden[h] * w_down_vec[dn_base + m * hidden_dim as usize + h];
                }
                expected[t * model_dim as usize + m] += acc;
            }
        }
    }

    let in_buf = create_buffer_with_data::<Metal, f32>(&context, &input_vec);
    let wg_buf = create_buffer_with_data::<Metal, f32>(&context, &w_gate_vec);
    let wu_buf = create_buffer_with_data::<Metal, f32>(&context, &w_up_vec);
    let wd_buf = create_buffer_with_data::<Metal, f32>(&context, &w_down_vec);
    let mut out_buf = create_buffer_with_data::<Metal, f32>(&context, &vec![0.0f32; total_tokens * model_dim as usize]);

    let stats = dispatcher
        .dispatch_lpt_4_queues(&in_buf, &wg_buf, &wu_buf, &wd_buf, &mut out_buf, &chunks, model_dim, hidden_dim)
        .expect("4-queue ICB dispatch");
    assert_eq!(stats.total_chunks, chunks.len());
    assert_eq!(stats.per_queue_tokens, [16, 14, 13, 13], "LPT must balance token load across 4 queues: {:?}", stats);

    let got: Vec<f32> = buffer_to_vec::<Metal, f32>(&context, &out_buf);
    for (idx, (&g, &e)) in got.iter().zip(&expected).enumerate() {
        assert!((g - e).abs() < 1e-4, "4-queue ICB mismatch at {idx}: got {g}, expected {e}");
    }
    eprintln!("[moe_lpt_icb_bench] icb_4queue_56tok elapsed_ns={}", stats.elapsed_ns);

    // Smoke benchmark comparing MetalMoeKernel Staged-LPT (`batch=64`) vs Mega (`batch=16`).
    let m = 512u32;
    let h = 256u32;
    let shared = 1u32;
    let routed = 16u32;
    let top_k = 4u32;
    let qwen4_moe = MetalMoeKernel::new(
        &context,
        m,
        h,
        shared,
        routed,
        top_k,
        true,
        false,
        MoeRoutingMode::Softmax,
        1.0,
        MoeExpertActivation::SWIGLU,
        MoeExpertFormat::MiraiM,
    )
    .expect("construct MetalMoeKernel");

    let mut r_buf = create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; routed as usize * m as usize * 2]);
    let mut ru_buf =
        create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; routed as usize * 2 * h as usize * m as usize / 2]);
    let mut rd_buf =
        create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; routed as usize * m as usize * h as usize / 2]);
    let mut su_buf =
        create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; shared as usize * 2 * h as usize * m as usize / 2]);
    let mut sd_buf =
        create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; shared as usize * m as usize * h as usize / 2]);
    block_on(qwen4_moe.prepare_weights(&mut r_buf, &mut ru_buf, &mut rd_buf, Some(&mut su_buf), Some(&mut sd_buf), &context))
        .expect("prepare MoeKernel weights");

    let ru_scales =
        create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; routed as usize * 2 * h as usize * (m as usize / 32) * 2]);
    let rd_scales =
        create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; routed as usize * m as usize * (h as usize / 32) * 2]);
    let su_scales =
        create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; shared as usize * 2 * h as usize * (m as usize / 32) * 2]);
    let sd_scales =
        create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; shared as usize * m as usize * (h as usize / 32) * 2]);
    let shared_gate = create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; shared as usize * m as usize * 2]);
    let in_staged = create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; 64 * m as usize * 2]);

    let weights = MoeWeights::<Metal> {
        router_weights: &r_buf,
        router_bias: None,
        expert_bias: None,
        gate_weights: Some(&shared_gate),
        routed_up_weights: &ru_buf,
        routed_up_scales: &ru_scales,
        routed_up_zero_points: None,
        routed_up_global_scales: None,
        routed_down_weights: &rd_buf,
        routed_down_scales: &rd_scales,
        routed_down_zero_points: None,
        routed_down_global_scales: None,
        shared_up_weights: Some(&su_buf),
        shared_up_scales: Some(&su_scales),
        shared_up_zero_points: None,
        shared_up_global_scales: None,
        shared_down_weights: Some(&sd_buf),
        shared_down_scales: Some(&sd_scales),
        shared_down_zero_points: None,
        shared_down_global_scales: None,
        up_output_signs: None,
        down_input_signs: None,
        down_output_signs: None,
        input_signs: None,
        codebooks: None,
    };

    // Warmed-up benchmark comparing MetalMoeKernel Staged-LPT vs Mega across B=1, 4, 16, 64.
    for batch in [1u32, 4u32, 16u32, 64u32] {
        let mut out_buf = create_buffer_with_data::<Metal, u8>(&context, &vec![0u8; batch as usize * m as usize * 2]);
        // Warmup both routes.
        for use_staged in [false, true] {
            if use_staged == false && batch > 32 {
                continue;
            }
            let mut wcb = context.create_command_buffer(Some("moe_warm"), None).expect("cb");
            let mut scratch_in = wcb.allocate_scratch_for_shape(&[batch, m], DataType::BF16).expect("in");
            wcb.encode_copy(in_staged.subrange(0..batch as usize * m as usize * 2), &mut scratch_in);
            let mut scratch_out = wcb.allocate_scratch_for_shape(&[batch, m], DataType::BF16).expect("out");
            if use_staged {
                qwen4_moe
                    .encode_staged_for_bench(&scratch_in, weights, &mut scratch_out, batch, &mut wcb)
                    .expect("encode staged");
            } else {
                qwen4_moe.encode(&scratch_in, weights, &mut scratch_out, batch, &mut wcb).expect("encode default");
            }
            wcb.encode_copy(&scratch_out, &mut out_buf);
            submit_command_buffer(wcb);
        }

        let staged_t0 = Instant::now();
        for _ in 0..8 {
            let mut cb = context.create_command_buffer(Some("staged_lpt"), None).expect("cb");
            let mut scratch_in = cb.allocate_scratch_for_shape(&[batch, m], DataType::BF16).expect("in");
            cb.encode_copy(in_staged.subrange(0..batch as usize * m as usize * 2), &mut scratch_in);
            let mut scratch_out = cb.allocate_scratch_for_shape(&[batch, m], DataType::BF16).expect("out");
            qwen4_moe.encode_staged_for_bench(&scratch_in, weights, &mut scratch_out, batch, &mut cb).expect("encode");
            cb.encode_copy(&scratch_out, &mut out_buf);
            submit_command_buffer(cb);
        }
        let staged_avg = staged_t0.elapsed() / 8;

        let default_t0 = Instant::now();
        for _ in 0..8 {
            let mut cb = context.create_command_buffer(Some("default"), None).expect("cb");
            let mut scratch_in = cb.allocate_scratch_for_shape(&[batch, m], DataType::BF16).expect("in");
            cb.encode_copy(in_staged.subrange(0..batch as usize * m as usize * 2), &mut scratch_in);
            let mut scratch_out = cb.allocate_scratch_for_shape(&[batch, m], DataType::BF16).expect("out");
            qwen4_moe.encode(&scratch_in, weights, &mut scratch_out, batch, &mut cb).expect("encode");
            cb.encode_copy(&scratch_out, &mut out_buf);
            submit_command_buffer(cb);
        }
        let default_avg = default_t0.elapsed() / 8;
        eprintln!(
            "[moe_lpt_icb_bench] B={:2}: default(<=32 mega, >32 staged)={:?} | staged_lpt={:?}",
            batch, default_avg, staged_avg
        );
    }
}
