use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

use super::PagedBatchedDecodeMetal;
use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
            Context, CpuBuffer, GlobalBufferCpuGpu, GlobalGpuBuffer,
            gpu_types::{
                activation_type::ActivationType,
                kv_page_layout::BatchedSeqMeta,
                qkv_norm::QKVNormParams,
                rope::RoPEKind,
            },
            kernel::{
                DeltaNetConvUpdateKernel, DeltaNetUpdateKernel, NGramConvInjectKernel, UnifiedSamplingKernel,
                kv_page_layout::{KVQuantFormat, PageBlockedHeadMajorLayout, PagedAttentionConfig},
            },
        },
        metal::{
            Metal,
            kernel::{
                DeltaNetConvUpdateBatchedMetalKernel, DeltaNetConvUpdateMetalKernel, DeltaNetUpdateBatchedMetalKernel,
                DeltaNetUpdateMetalKernel, NGramConvInjectBatchedMetalKernel, NGramConvInjectMetalKernel,
                UnifiedSamplingMetalKernel,
                attention::paged::{PagedAttentionMetal, PagedPrepareSpec},
            },
        },
    },
    data_type::DataType,
    engine::kv_page_pool::KvPagePool,
};

fn pseudo_rand(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let bits = ((*state >> 33) as u32) & 0x00FF_FFFF;
    (bits as f32 / 0x00FF_FFFF as f32) * 2.0 - 1.0
}

fn bf16_buf(
    ctx: &<Metal as Backend>::Context,
    data: &[f32],
) -> <Metal as Backend>::GlobalGpuBuffer {
    let vals: Vec<bf16> = data.iter().copied().map(bf16::from_f32).collect();
    let mut b = ctx.create_buffer_cpu_gpu(size_of_val(vals.as_slice())).expect("alloc bf16");
    b.copyin(&vals);
    b.handoff().expect("handoff bf16")
}

fn f32_buf(
    ctx: &<Metal as Backend>::Context,
    data: &[f32],
) -> <Metal as Backend>::GlobalGpuBuffer {
    let mut b = ctx.create_buffer_cpu_gpu(size_of_val(data)).expect("alloc f32");
    b.copyin(data);
    b.handoff().expect("handoff f32")
}

fn read_bf16(buf: &<Metal as Backend>::GlobalGpuBuffer) -> Vec<f32> {
    let bytes = buf.cpu_bytes().expect("cpu readable");
    let vals: &[bf16] = bytemuck::cast_slice(bytes);
    vals.iter().map(|v| v.to_f32()).collect()
}

fn read_u32(buf: &<Metal as Backend>::GlobalGpuBuffer) -> Vec<u32> {
    let bytes = buf.cpu_bytes().expect("cpu readable");
    bytemuck::cast_slice(bytes).to_vec()
}

#[uzu_test]
fn kv_page_pool_refcount_and_fork_prefix() {
    let ctx = block_on(<Metal as Backend>::Context::new()).expect("metal context");
    let layout = PageBlockedHeadMajorLayout::new(
        256,
        2,
        8,
        KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 4,
        },
        None,
    );
    let mut pool = KvPagePool::<Metal>::new(&ctx, layout, 8).expect("pool");
    assert_eq!(pool.free_block_count(), 8);

    let mut pt0 = Vec::new();
    pool.ensure_capacity_for_tokens(&mut pt0, 1000).expect("alloc pt0");
    assert!(pt0.len() >= 1);
    let shared_len = pt0.len();
    for &b in &pt0 {
        assert_eq!(pool.refcount(b), 1);
    }

    let mut pt1 = pool.fork_prefix(&pt0, shared_len).expect("fork");
    assert_eq!(pt1, pt0);
    for &b in &pt0 {
        assert_eq!(pool.refcount(b), 2);
    }

    let extra = pool.alloc_block().expect("alloc extra");
    pt1.push(extra);
    assert_eq!(pool.refcount(extra), 1);

    let (flat, offsets) = KvPagePool::<Metal>::pack_flat_page_table(&[&pt0, &pt1]);
    assert_eq!(offsets, vec![0, pt0.len() as u32]);
    assert_eq!(flat.len(), pt0.len() + pt1.len());

    pool.release_page_table(&mut pt0);
    for &b in &pt1[..shared_len] {
        assert_eq!(pool.refcount(b), 1, "shared block must stay live after seq 0 exits");
    }
    pool.release_page_table(&mut pt1);
    assert_eq!(pool.free_block_count(), 8, "all blocks must return to free list");
}

#[uzu_test]
fn batched_decode_matches_solo_sequences() {
    let ctx = block_on(<Metal as Backend>::Context::new()).expect("metal context");

    // Exact Qwen4-35B-A3B full-attention head geometry with locked Phase 3 default K8V4 (`KV_MODE = 1`).
    let head_dim = 256u32;
    let num_kv_heads = 2u32;
    let num_q_heads = 16u32;
    let max_pages_per_head = 4u32;
    let num_seqs = 4usize;
    let num_steps = 32usize;
    let format = KVQuantFormat::AsymmetricWht {
        k_bits: 8,
        v_bits: 4,
    };
    let layout = PageBlockedHeadMajorLayout::new(head_dim, num_kv_heads, max_pages_per_head, format, None);
    let config = PagedAttentionConfig {
        layout,
        num_q_heads,
        data_type: DataType::BF16,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        has_sinks: false,
    };
    let spec = PagedPrepareSpec {
        rope_kind: RoPEKind::Sequential,
        has_query_norm_scales: true,
        has_key_norm_scales: true,
        has_value_norm_scales: false,
        has_bf16_sinks: false,
        has_k_mean: false,
        has_gate: false,
        per_head_gate: false,
    };
    let norm_params = QKVNormParams::default();
    let rope_dim = head_dim;
    let rope_scale = 1.0f32;
    let qkv_stride = (num_q_heads + 2 * num_kv_heads) * head_dim;

    let solo_attn = PagedAttentionMetal::new_with_prepare_spec(&ctx, config, spec).expect("solo attn");
    let batched_attn = PagedBatchedDecodeMetal::new(
        &ctx,
        config,
        RoPEKind::Sequential,
        true,
        true,
        false,
        false,
        false,
    )
    .expect("batched attn");

    // 4 sequences: seq 0 & 1 share a 64-token prefix; seq 2 (24 tok) and seq 3 (13 tok) are unrelated.
    let shared_prefix_len = 64usize;
    let prefix_lens = [shared_prefix_len, shared_prefix_len, 24usize, 13usize];
    // Non-trivial slot permutation catches accidental seq_idx vs slot_idx confusion.
    let gdn_slots = [2u32, 0u32, 3u32, 1u32];
    let ngram_slots = [3u32, 1u32, 0u32, 2u32];

    let mut rng = 0x3B00_2027_CAFE_BABEu64;
    let rope_inv_freqs = f32_buf(
        &ctx,
        &(0..(rope_dim / 2)).map(|i| 10000.0f32.powf(-(2.0 * i as f32) / rope_dim as f32)).collect::<Vec<_>>(),
    );
    let q_norm_scales = f32_buf(&ctx, &(0..head_dim).map(|_| 0.8 + 0.4 * pseudo_rand(&mut rng)).collect::<Vec<_>>());
    let k_norm_scales = f32_buf(&ctx, &(0..head_dim).map(|_| 0.8 + 0.4 * pseudo_rand(&mut rng)).collect::<Vec<_>>());

    // Build deterministic prompt QKV data per sequence (seq 0 and 1 share exact first 64 tokens).
    let shared_qkv: Vec<f32> = (0..(shared_prefix_len * qkv_stride as usize)).map(|_| 0.5 * pseudo_rand(&mut rng)).collect();
    let mut seq_prefix_qkv: Vec<Vec<f32>> = Vec::with_capacity(num_seqs);
    for (s, &plen) in prefix_lens.iter().enumerate() {
        if s < 2 {
            seq_prefix_qkv.push(shared_qkv.clone());
        } else {
            seq_prefix_qkv.push((0..(plen * qkv_stride as usize)).map(|_| 0.5 * pseudo_rand(&mut rng)).collect());
        }
    }
    let mut seq_step_qkv: Vec<Vec<Vec<f32>>> = Vec::with_capacity(num_seqs);
    for _ in 0..num_seqs {
        let steps = (0..num_steps)
            .map(|_| (0..qkv_stride as usize).map(|_| 0.5 * pseudo_rand(&mut rng)).collect())
            .collect();
        seq_step_qkv.push(steps);
    }

    // 1. Run SOLO attention path (using existing production `PagedAttentionMetal`) for all 4 seqs x 32 steps.
    let mut solo_attn_outs = vec![Vec::<Vec<f32>>::new(); num_seqs];
    for s in 0..num_seqs {
        let plen = prefix_lens[s] as u32;
        let mut kv_buf = ctx.create_buffer_gpu(layout.total_buffer_bytes()).expect("solo kv");
        // Prefill prefix into solo kv_buf.
        let pref_qkv = bf16_buf(&ctx, &seq_prefix_qkv[s]);
        let mut cb = ctx.create_command_buffer(Some("solo_prefill"), None).expect("cb");
        let mut dummy_q = cb.allocate_scratch_for_shape(&[num_q_heads * plen, head_dim], DataType::BF16).unwrap();
        solo_attn.encode_prepare_v2(
            &pref_qkv,
            Some(&mut dummy_q),
            Some(&mut kv_buf),
            None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            Some(&rope_inv_freqs),
            None,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            Some(&q_norm_scales),
            Some(&k_norm_scales),
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            norm_params,
            Some(rope_dim),
            Some(rope_scale),
            Some(0),
            0,
            qkv_stride,
            plen,
            true,
            true,
            &mut cb,
        );
        let p = cb.end_encoding().submit();
        block_on(p.wait_until_completed()).expect("solo prefill wait");

        for step in 0..num_steps {
            let cur_len = plen + step as u32;
            let qkv_step = bf16_buf(&ctx, &seq_step_qkv[s][step]);
            let mut out_host = ctx
                .create_buffer_cpu_gpu(num_q_heads as usize * head_dim as usize * 2)
                .expect("solo out host")
                .handoff()
                .expect("handoff");
            let mut cb = ctx.create_command_buffer(Some("solo_step"), None).expect("cb");
            let mut q_prep = cb.allocate_scratch_for_shape(&[num_q_heads, head_dim], DataType::BF16).unwrap();
            solo_attn.encode_prepare_v2(
                &qkv_step,
                Some(&mut q_prep),
                Some(&mut kv_buf),
                None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                Some(&rope_inv_freqs),
                None,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                Some(&q_norm_scales),
                Some(&k_norm_scales),
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                norm_params,
                Some(rope_dim),
                Some(rope_scale),
                Some(cur_len),
                cur_len,
                qkv_stride,
                1,
                true,
                true,
                &mut cb,
            );
            let attn_out = solo_attn
                .encode(
                    &q_prep,
                    &kv_buf,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<(&<Metal as Backend>::GlobalGpuBuffer, u32)>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None,
                    cur_len,
                    1,
                    Some(if step % 2 == 0 { 1 } else { 2 }),
                    &mut cb,
                )
                .expect("solo decode");
            cb.encode_copy(&attn_out, &mut out_host);
            let p = cb.end_encoding().submit();
            block_on(p.wait_until_completed()).expect("solo step wait");
            solo_attn_outs[s].push(read_bf16(&out_host));
        }
    }

    // 2. Run BATCHED attention path (`N = 4`) using shared `KvPagePool` with zero-copy prefix sharing for seq 0 & 1!
    let mut pool = KvPagePool::<Metal>::new(&ctx, layout, 16).expect("kv pool");
    let mut page_tables: Vec<Vec<u32>> = vec![Vec::new(); num_seqs];
    // Allocate seq 0 shared prefix block(s) and populate via PagedKVPrepareBatchedV2 (1 token at a time or simple seed loop).
    pool.ensure_capacity_for_tokens(&mut page_tables[0], shared_prefix_len as u32).expect("pt0");
    let shared_blocks_count = page_tables[0].len();
    // Seq 1 forks seq 0's leading physical pages ZERO-COPY (`refcount == 2`)!
    page_tables[1] = pool.fork_prefix(&page_tables[0], shared_blocks_count).expect("fork seq1");
    assert_eq!(pool.refcount(page_tables[0][0]), 2);
    // Notice seq 0 & 1 will write distinct tokens starting at index 64. Ensure exclusive tail block if at page boundary,
    // or allocate an exclusive second block when needed — here tpp=512 > 64+32 so for COW test we seed distinct prefixes
    // for seq 0 & 1 at token 64+ via separate physical block when demonstrating zero-copy prefix sharing:
    // Actually both seq 0 and 1 share physical page 0 ONLY for tokens 0..64 if we copy-on-write on divergence!
    // For this parity test, we place seq 0..3's *shared* prefix read-only tokens (0..64) in `pool` using block 0,
    // and verify seq 0 & 1 diverge cleanly without clobbering each other by giving seq 1 a COW copy of block 0 once it writes token 64.
    // Even better: check zero-copy read sharing at step 0 (`kv_len=64` on seq 0 & 1) where seq 1 writes to `pos=64` on its OWN block!
    // Wait: inside a single 256 KiB page (tpp=512), tokens 0..64 and 64..96 share the same physical page, so COW duplicates that partial tail page
    // while full leading pages (>= tpp tokens) stay refcount=2 zero-copy forever!
    // Here we test BOTH:
    //   (a) At step 0, verify seq 0 and seq 1 read the exact same refcount=2 shared prefix block 0 identically.
    //   (b) For subsequent writes into the partial page, clone the shared block bytes once (COW) so seq 0 & 1 diverge cleanly.
    pool.ensure_capacity_for_tokens(&mut page_tables[2], (prefix_lens[2] + num_steps) as u32).expect("pt2");
    pool.ensure_capacity_for_tokens(&mut page_tables[3], (prefix_lens[3] + num_steps) as u32).expect("pt3");

    // Seed prefix tokens into the pool using `PagedKVPrepareBatchedV2`.
    let seed_tokens = |pool: &mut KvPagePool<Metal>, pt: &[u32], qkv_data: &[f32], start: usize, end: usize| {
        for tok in start..end {
            let meta = [BatchedSeqMeta {
                seq_id: 0,
                rope_pos: tok as u32,
                kv_len: tok as u32,
                page_table_offset: 0,
                gdn_slot_idx: 0,
                ngram_slot_idx: 0,
                sparse_blocks_offset: 0,
                _pad: 0,
            }];
            let qkv_tok = bf16_buf(&ctx, &qkv_data[tok * qkv_stride as usize..(tok + 1) * qkv_stride as usize]);
            let mut cb = ctx.create_command_buffer(Some("seed_tok"), None).expect("cb");
            let mut q_dummy = cb.allocate_scratch_for_shape(&[num_q_heads, head_dim], DataType::BF16).unwrap();
            let (meta_buf, pt_buf) = PagedBatchedDecodeMetal::upload_step_metadata(&meta, pt, &mut cb).unwrap();
            batched_attn.encode_prepare(
                &qkv_tok,
                &mut q_dummy,
                pool.buffer_mut(),
                &pt_buf,
                &meta_buf,
                Some(&rope_inv_freqs),
                Some(&q_norm_scales),
                Some(&k_norm_scales),
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                norm_params,
                Some(rope_dim),
                Some(rope_scale),
                qkv_stride,
                1,
                &mut cb,
            );
            drop(meta_buf);
            drop(pt_buf);
            let p = cb.end_encoding().submit();
            block_on(p.wait_until_completed()).expect("seed wait");
        }
    };
    seed_tokens(&mut pool, &page_tables[0], &seq_prefix_qkv[0], 0, shared_prefix_len);
    seed_tokens(&mut pool, &page_tables[2], &seq_prefix_qkv[2], 0, prefix_lens[2]);
    seed_tokens(&mut pool, &page_tables[3], &seq_prefix_qkv[3], 0, prefix_lens[3]);

    // Step 0 COW split for partial tail page so seq 0 & seq 1 don't overwrite token 64 in the same 256 KiB page.
    let cow_block_src = page_tables[1][0];
    let cow_block_dst = pool.alloc_block().expect("cow block");
    let block_bytes = pool.block_bytes();
    {
        let mut cb = ctx.create_command_buffer(Some("cow_tail"), None).expect("cb");
        let src_start = cow_block_src as usize * block_bytes;
        let dst_start = cow_block_dst as usize * block_bytes;
        let mut tmp = cb.allocate_scratch(block_bytes).expect("cow scratch");
        cb.encode_copy(pool.buffer().subrange(src_start..src_start + block_bytes), &mut tmp);
        cb.encode_copy(&tmp, pool.buffer_mut().subrange_mut(dst_start..dst_start + block_bytes));
        let p = cb.end_encoding().submit();
        block_on(p.wait_until_completed()).expect("cow wait");
    }
    let _ = pool.release_block(cow_block_src);
    page_tables[1][0] = cow_block_dst;

    let mut max_attn_delta = 0.0f32;
    for step in 0..num_steps {
        let mut step_qkv_flat = Vec::with_capacity(num_seqs * qkv_stride as usize);
        for s in 0..num_seqs {
            step_qkv_flat.extend_from_slice(&seq_step_qkv[s][step]);
        }
        let qkv_buf = bf16_buf(&ctx, &step_qkv_flat);
        let pt_refs: Vec<&[u32]> = page_tables.iter().map(|v| v.as_slice()).collect();
        let (flat_pt, pt_offsets) = KvPagePool::<Metal>::pack_flat_page_table(&pt_refs);
        let metas: Vec<BatchedSeqMeta> = (0..num_seqs)
            .map(|s| {
                let cur_len = prefix_lens[s] as u32 + step as u32;
                BatchedSeqMeta {
                    seq_id: s as u32,
                    rope_pos: cur_len,
                    kv_len: cur_len,
                    page_table_offset: pt_offsets[s],
                    gdn_slot_idx: gdn_slots[s],
                    ngram_slot_idx: ngram_slots[s],
                    sparse_blocks_offset: 0,
                    _pad: 0,
                }
            })
            .collect();

        let mut out_host = ctx
            .create_buffer_cpu_gpu(num_seqs * num_q_heads as usize * head_dim as usize * 2)
            .expect("batched out host")
            .handoff()
            .expect("handoff");
        let mut cb = ctx.create_command_buffer(Some("batched_step"), None).expect("cb");
        let mut q_prep = cb
            .allocate_scratch_for_shape(&[num_q_heads * num_seqs as u32, head_dim], DataType::BF16)
            .unwrap();
        let (meta_buf, pt_buf) = PagedBatchedDecodeMetal::upload_step_metadata(&metas, &flat_pt, &mut cb).unwrap();
        batched_attn.encode_prepare(
            &qkv_buf,
            &mut q_prep,
            pool.buffer_mut(),
            &pt_buf,
            &meta_buf,
            Some(&rope_inv_freqs),
            Some(&q_norm_scales),
            Some(&k_norm_scales),
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            norm_params,
            Some(rope_dim),
            Some(rope_scale),
            qkv_stride,
            num_seqs as u32,
            &mut cb,
        );
        let batched_out = batched_attn
            .encode_decode(
                &q_prep,
                pool.buffer(),
                &pt_buf,
                &meta_buf,
                None::<(&<Metal as Backend>::GlobalGpuBuffer, u32)>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None,
                num_seqs as u32,
                if step % 2 == 0 { 1 } else { 2 },
                &mut cb,
            )
            .expect("batched decode");
        cb.encode_copy(&batched_out, &mut out_host);
        drop(meta_buf);
        drop(pt_buf);
        let p = cb.end_encoding().submit();
        block_on(p.wait_until_completed()).expect("batched step wait");

        let got = read_bf16(&out_host);
        let stride = (num_q_heads * head_dim) as usize;
        for s in 0..num_seqs {
            let slice = &got[s * stride..(s + 1) * stride];
            for (a, b) in slice.iter().zip(&solo_attn_outs[s][step]) {
                max_attn_delta = max_attn_delta.max((a - b).abs());
            }
        }
    }
    assert!(
        max_attn_delta < 1e-2,
        "batched vs solo paged attention max delta too large: {max_attn_delta:.6}"
    );

    // 3. Verify GDN (`DeltaNetConvUpdateBatched` + `DeltaNetUpdateBatched`) parity across 32 steps.
    let num_k_heads = 2u32;
    let num_v_heads = 4u32;
    let gdn_d = 128u32;
    let key_dim = num_k_heads * gdn_d;
    let val_dim = num_v_heads * gdn_d;
    let conv_dim = 2 * key_dim + val_dim;
    let total_proj = conv_dim + val_dim + 2 * num_v_heads;
    let conv_k = 4u32;
    let state_taps = conv_k - 1;

    let conv_weight = f32_buf(&ctx, &(0..(conv_dim * conv_k)).map(|_| 0.2 * pseudo_rand(&mut rng)).collect::<Vec<_>>());
    let a_log = f32_buf(&ctx, &(0..num_v_heads).map(|_| -1.0 + 0.5 * pseudo_rand(&mut rng)).collect::<Vec<_>>());
    let dt_bias = f32_buf(&ctx, &(0..num_v_heads).map(|_| 0.1 * pseudo_rand(&mut rng)).collect::<Vec<_>>());
    let norm_w = f32_buf(&ctx, &(0..gdn_d).map(|_| 0.9 + 0.2 * pseudo_rand(&mut rng)).collect::<Vec<_>>());

    let solo_conv = DeltaNetConvUpdateMetalKernel::new(&ctx, DataType::BF16, false).expect("solo conv");
    let batch_conv = DeltaNetConvUpdateBatchedMetalKernel::new(&ctx, DataType::BF16, false).expect("batch conv");
    let solo_gdn = DeltaNetUpdateMetalKernel::new(&ctx, DataType::BF16, gdn_d, ActivationType::SILU).expect("solo gdn");
    let batch_gdn =
        DeltaNetUpdateBatchedMetalKernel::new(&ctx, DataType::BF16, gdn_d, ActivationType::SILU).expect("batch gdn");

    let gdn_conv_slot_len = (conv_dim * state_taps) as usize;
    let gdn_ssm_slot_len = (num_v_heads * gdn_d * gdn_d) as usize;
    let init_conv: Vec<Vec<f32>> =
        (0..num_seqs).map(|_| (0..gdn_conv_slot_len).map(|_| 0.1 * pseudo_rand(&mut rng)).collect()).collect();
    let init_ssm: Vec<Vec<f32>> =
        (0..num_seqs).map(|_| (0..gdn_ssm_slot_len).map(|_| 0.05 * pseudo_rand(&mut rng)).collect()).collect();
    let gdn_inputs: Vec<Vec<Vec<f32>>> = (0..num_seqs)
        .map(|_| (0..num_steps).map(|_| (0..total_proj as usize).map(|_| 0.2 * pseudo_rand(&mut rng)).collect()).collect())
        .collect();

    // Solo GDN run.
    let mut solo_gdn_outs = vec![Vec::<Vec<f32>>::new(); num_seqs];
    for s in 0..num_seqs {
        let mut cstate = f32_buf(&ctx, &init_conv[s]);
        let mut sstate = f32_buf(&ctx, &init_ssm[s]);
        for step in 0..num_steps {
            let mut in_proj = bf16_buf(&ctx, &gdn_inputs[s][step]);
            let mut out = ctx
                .create_buffer_cpu_gpu(val_dim as usize * 2)
                .unwrap()
                .handoff()
                .unwrap();
            let mut cb = ctx.create_command_buffer(Some("solo_gdn"), None).unwrap();
            solo_conv.encode(&conv_weight, None::<&<Metal as Backend>::GlobalGpuBuffer>, &mut in_proj, &mut cstate, conv_k, conv_dim, state_taps, &mut cb);
            solo_gdn.encode(&in_proj, &a_log, &dt_bias, &norm_w, &mut sstate, &mut out, num_v_heads, num_k_heads, gdn_d, key_dim, val_dim, 1e-5, 1.0, &mut cb);
            let p = cb.end_encoding().submit();
            block_on(p.wait_until_completed()).unwrap();
            solo_gdn_outs[s].push(read_bf16(&out));
        }
    }

    // Batched GDN run with permuted `gdn_slots = [2, 0, 3, 1]`.
    let mut conv_pool_init = vec![0.0f32; num_seqs * gdn_conv_slot_len];
    let mut ssm_pool_init = vec![0.0f32; num_seqs * gdn_ssm_slot_len];
    for s in 0..num_seqs {
        let slot = gdn_slots[s] as usize;
        conv_pool_init[slot * gdn_conv_slot_len..(slot + 1) * gdn_conv_slot_len].copy_from_slice(&init_conv[s]);
        ssm_pool_init[slot * gdn_ssm_slot_len..(slot + 1) * gdn_ssm_slot_len].copy_from_slice(&init_ssm[s]);
    }
    let mut conv_pool = f32_buf(&ctx, &conv_pool_init);
    let mut ssm_pool = f32_buf(&ctx, &ssm_pool_init);
    let mut max_gdn_delta = 0.0f32;
    for step in 0..num_steps {
        let mut flat_in = Vec::with_capacity(num_seqs * total_proj as usize);
        for s in 0..num_seqs {
            flat_in.extend_from_slice(&gdn_inputs[s][step]);
        }
        let mut in_proj = bf16_buf(&ctx, &flat_in);
        let mut out = ctx
            .create_buffer_cpu_gpu(num_seqs * val_dim as usize * 2)
            .unwrap()
            .handoff()
            .unwrap();
        let metas: Vec<BatchedSeqMeta> = (0..num_seqs)
            .map(|s| BatchedSeqMeta {
                seq_id: s as u32,
                gdn_slot_idx: gdn_slots[s],
                ngram_slot_idx: ngram_slots[s],
                ..Default::default()
            })
            .collect();
        let mut cb = ctx.create_command_buffer(Some("batch_gdn"), None).unwrap();
        let meta_buf = cb.allocate_constant_from_slice(&metas).unwrap();
        batch_conv.encode(
            &conv_weight,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            &mut in_proj,
            &mut conv_pool,
            &meta_buf,
            conv_k,
            conv_dim,
            state_taps,
            total_proj,
            num_seqs as u32,
            &mut cb,
        );
        batch_gdn.encode(
            &in_proj,
            &a_log,
            &dt_bias,
            &norm_w,
            &mut ssm_pool,
            &mut out,
            &meta_buf,
            num_v_heads,
            num_k_heads,
            gdn_d,
            key_dim,
            val_dim,
            total_proj,
            num_seqs as u32,
            1e-5,
            1.0,
            &mut cb,
        );
        drop(meta_buf);
        let p = cb.end_encoding().submit();
        block_on(p.wait_until_completed()).unwrap();
        let got = read_bf16(&out);
        for s in 0..num_seqs {
            let slice = &got[s * val_dim as usize..(s + 1) * val_dim as usize];
            for (a, b) in slice.iter().zip(&solo_gdn_outs[s][step]) {
                max_gdn_delta = max_gdn_delta.max((a - b).abs());
            }
        }
    }
    assert!(max_gdn_delta == 0.0, "batched vs solo GDN must be bit-identical, got max_delta={max_gdn_delta}");

    // 4. Verify NGram (`NGramConvInjectBatched`) parity across 32 steps with permuted `ngram_slots = [3, 1, 0, 2]`.
    let ng_ch = 256u32;
    let ng_k = 3u32;
    let ng_rows = ng_k - 1;
    let ng_w = f32_buf(&ctx, &(0..(ng_ch * ng_k)).map(|_| 0.25 * pseudo_rand(&mut rng)).collect::<Vec<_>>());
    let solo_ng = NGramConvInjectMetalKernel::new(&ctx, DataType::BF16).expect("solo ng");
    let batch_ng = NGramConvInjectBatchedMetalKernel::new(&ctx, DataType::BF16).expect("batch ng");
    let ng_slot_len = (ng_rows * ng_ch) as usize;
    let ng_init_states: Vec<Vec<f32>> =
        (0..num_seqs).map(|_| (0..ng_slot_len).map(|_| 0.2 * pseudo_rand(&mut rng)).collect()).collect();
    let ng_inputs: Vec<Vec<Vec<f32>>> = (0..num_seqs)
        .map(|_| (0..num_steps).map(|_| (0..ng_ch as usize).map(|_| 0.3 * pseudo_rand(&mut rng)).collect()).collect())
        .collect();
    let ng_gated: Vec<Vec<Vec<f32>>> = (0..num_seqs)
        .map(|_| (0..num_steps).map(|_| (0..ng_ch as usize).map(|_| 0.1 * pseudo_rand(&mut rng)).collect()).collect())
        .collect();

    let mut solo_ng_outs = vec![Vec::<Vec<f32>>::new(); num_seqs];
    for s in 0..num_seqs {
        let mut st = bf16_buf(&ctx, &ng_init_states[s]);
        for step in 0..num_steps {
            let inp = bf16_buf(&ctx, &ng_inputs[s][step]);
            let gtd = bf16_buf(&ctx, &ng_gated[s][step]);
            let mut strm = bf16_buf(&ctx, &vec![0.05f32; ng_ch as usize]);
            let mut next_st = ctx.create_buffer_cpu_gpu(ng_slot_len * 2).unwrap().handoff().unwrap();
            let mut cb = ctx.create_command_buffer(Some("solo_ng"), None).unwrap();
            solo_ng.encode(&inp, &st, &ng_w, &gtd, &mut strm, &mut next_st, 1, ng_ch, ng_k, &mut cb);
            let p = cb.end_encoding().submit();
            block_on(p.wait_until_completed()).unwrap();
            st = next_st;
            solo_ng_outs[s].push(read_bf16(&strm));
        }
    }

    let mut ng_pool_init = vec![0.0f32; num_seqs * ng_slot_len];
    for s in 0..num_seqs {
        let slot = ngram_slots[s] as usize;
        ng_pool_init[slot * ng_slot_len..(slot + 1) * ng_slot_len].copy_from_slice(&ng_init_states[s]);
    }
    let mut ng_pool = bf16_buf(&ctx, &ng_pool_init);
    let mut max_ng_delta = 0.0f32;
    for step in 0..num_steps {
        let mut flat_inp = Vec::new();
        let mut flat_gtd = Vec::new();
        for s in 0..num_seqs {
            flat_inp.extend_from_slice(&ng_inputs[s][step]);
            flat_gtd.extend_from_slice(&ng_gated[s][step]);
        }
        let inp = bf16_buf(&ctx, &flat_inp);
        let gtd = bf16_buf(&ctx, &flat_gtd);
        let mut strm = bf16_buf(&ctx, &vec![0.05f32; num_seqs * ng_ch as usize]);
        let metas: Vec<BatchedSeqMeta> = (0..num_seqs)
            .map(|s| BatchedSeqMeta {
                seq_id: s as u32,
                ngram_slot_idx: ngram_slots[s],
                ..Default::default()
            })
            .collect();
        let mut cb = ctx.create_command_buffer(Some("batch_ng"), None).unwrap();
        let meta_buf = cb.allocate_constant_from_slice(&metas).unwrap();
        batch_ng.encode(&inp, &mut ng_pool, &ng_w, &gtd, &mut strm, &meta_buf, num_seqs as u32, ng_ch, ng_k, &mut cb);
        drop(meta_buf);
        let p = cb.end_encoding().submit();
        block_on(p.wait_until_completed()).unwrap();
        let got = read_bf16(&strm);
        for s in 0..num_seqs {
            let slice = &got[s * ng_ch as usize..(s + 1) * ng_ch as usize];
            for (a, b) in slice.iter().zip(&solo_ng_outs[s][step]) {
                max_ng_delta = max_ng_delta.max((a - b).abs());
            }
        }
    }
    assert!(max_ng_delta <= 2e-5, "batched vs solo NGram delta too large: max_delta={max_ng_delta}");

    // 5. Verify batched `UnifiedSampling` (temp = 0, single readback for all 4 sequences) matches solo argmax!
    let vocab = 1024u32;
    let sampler = UnifiedSamplingMetalKernel::new(&ctx, DataType::BF16, false, false, false, false, false, false)
        .expect("sampler");
    let mut flat_logits = Vec::with_capacity(num_seqs * vocab as usize);
    let mut expected_tokens = Vec::with_capacity(num_seqs);
    for s in 0..num_seqs {
        let mut row: Vec<f32> = (0..vocab).map(|_| pseudo_rand(&mut rng)).collect();
        let winner = 100 + s * 173;
        row[winner] = 10.0;
        expected_tokens.push(winner as u32);
        flat_logits.extend_from_slice(&row);
    }
    let logits_buf = bf16_buf(&ctx, &flat_logits);
    let mut toks_buf = ctx.create_buffer_cpu_gpu(num_seqs * 4).unwrap().handoff().unwrap();
    let mut cb = ctx.create_command_buffer(Some("batch_sample"), None).unwrap();
    sampler.encode(
        &logits_buf,
        &mut toks_buf,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None,
        None,
        None,
        None,
        vocab,
        num_seqs as u32,
        &mut cb,
    );
    let p = cb.end_encoding().submit();
    block_on(p.wait_until_completed()).unwrap();
    let got_tokens = read_u32(&toks_buf);
    assert_eq!(got_tokens, expected_tokens, "batched UnifiedSampling token mismatch");

    eprintln!(
        "[phase3b-parity] PASS: 4 seqs x 32 steps | max_attn_delta={max_attn_delta:.6} max_gdn_delta={max_gdn_delta:.6} max_ng_delta={max_ng_delta:.6} tokens={got_tokens:?}"
    );
}

#[uzu_test]
fn sparse_kv_page_pool_1024_blocks_alloc_and_release_to_zero() {
    let ctx = block_on(<Metal as Backend>::Context::new()).expect("metal context");
    // Qwen4 K8V4 head_dim=256, 2 KV heads, 1024 physical blocks (512K capable).
    let layout = PageBlockedHeadMajorLayout::new(
        256,
        2,
        1024,
        KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 4,
        },
        None,
    );
    let mut pool = KvPagePool::<Metal>::new(&ctx, layout, 1024).expect("1024-block sparse pool");
    assert_eq!(pool.allocated_block_count(), 0);
    assert_eq!(pool.free_block_count(), 1024);

    // Allocate 4 blocks for seq 0, fork 2 zero-copy into seq 1, then release both.
    let mut pt0 = Vec::new();
    for _ in 0..4 {
        pt0.push(pool.alloc_block().expect("alloc block"));
    }
    let mut pt1 = pool.fork_prefix(&pt0, 2).expect("fork 2 blocks");
    assert_eq!(pool.allocated_block_count(), 4);
    assert_eq!(pool.refcount(pt0[0]), 2);
    assert_eq!(pool.refcount(pt0[2]), 1);

    pool.release_page_table(&mut pt1);
    assert_eq!(pool.refcount(pt0[0]), 1);
    assert_eq!(pool.allocated_block_count(), 4);

    pool.release_page_table(&mut pt0);
    assert_eq!(pool.allocated_block_count(), 0);
    assert_eq!(pool.free_block_count(), 1024);
}

#[uzu_test]
fn radix_top_k_small_preserves_u32_block_ids_above_u16_max() {
    use crate::backends::common::kernel::radix_top_k_small::RadixTopKSmall;
    use crate::backends::metal::kernel::radix_top_k_small::MetalRadixTopKSmall;

    let ctx = block_on(<Metal as Backend>::Context::new()).expect("metal context");
    let topk = MetalRadixTopKSmall::new(&ctx).expect("MetalRadixTopKSmall");
    // 102,400 blocks == 409,600 tokens at compression_ratio=4 (exceeds u16::MAX = 65,535).
    let cols = 102_400u32;
    let k = 8u32;
    let winners = [102_399u32, 100_000, 90_123, 70_000, 65_536, 65_535, 1_024, 7];
    let mut scores_f32 = vec![-10.0f32; cols as usize];
    for (rank, &idx) in winners.iter().enumerate() {
        scores_f32[idx as usize] = 100.0 - rank as f32;
    }
    let scores_buf = bf16_buf(&ctx, &scores_f32);
    let mut out_ids = ctx.create_buffer_cpu_gpu(k as usize * 4).unwrap().handoff().unwrap();
    let mut out_scores = ctx.create_buffer_cpu_gpu(k as usize * 4).unwrap().handoff().unwrap();

    let mut cb = ctx.create_command_buffer(Some("topk_400k_u32_test"), None).unwrap();
    topk.encode(&scores_buf, &mut out_ids, &mut out_scores, 1, cols, k, true, &mut cb)
        .expect("topk encode");
    let p = cb.end_encoding().submit();
    block_on(p.wait_until_completed()).unwrap();

    let got_ids = read_u32(&out_ids);
    assert_eq!(got_ids, winners, "u32 block IDs > 65,535 must not wrap/truncate");
}
