use std::{collections::HashSet, time::Instant};

use futures::executor::block_on;
use half::{bf16, f16};
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable,
            CommandBufferPending, Context,
            gpu_types::{
                kv_layout,
                qkv_norm::{QKVL2Op, QKVNormParams},
                rope::RoPEKind,
                trie::TrieNode as GpuTrieNode,
            },
            kernel::{
                attention::KeyBlocks,
                indexer::{IndexerKernel, IndexerPrecision},
            },
        },
        metal::{
            Metal,
            kernel::indexer::{IndexerFp8MetalKernel, IndexerMetalKernel},
        },
    },
    data_type::DataType,
    tests::{
        assert::assert_parity,
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, submit_command_buffer},
    },
};

const NUM_HEADS: usize = 4;
const HEAD_DIM: usize = 128;
const COMPRESSION_RATIO: u32 = 4;

fn f32_to_e4m3(v: f32) -> u8 {
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        return sign | 0x7F;
    }
    if abs_bits >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    let mag = if abs_bits < 0x3C80_0000 {
        ((f32::from_bits(abs_bits) + 16384.0f32).to_bits() - 0x4680_0000) as u8
    } else {
        let shifted = abs_bits - (120 << 23);
        let lsb = (shifted >> 20) & 1;
        ((shifted + 0x7_FFFF + lsb) >> 20) as u8
    };
    sign | mag
}

fn e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 {
        -1.0f32
    } else {
        1.0f32
    };
    let mag = bits & 0x7F;
    if mag == 0x7F {
        return f32::NAN;
    }
    if mag < 8 {
        return sign * (mag as f32) / 512.0f32;
    }
    let exp = ((mag >> 3) as i32) - 7;
    let man = (mag & 0x7) as f32;
    sign * (1.0f32 + man / 8.0f32) * (exp as f32).exp2()
}

fn hadamard_transform(row: &mut [f32]) {
    for width in (0..row.len().ilog2()).map(|level| 1 << level) {
        for block in row.chunks_exact_mut(2 * width) {
            let (left, right) = block.split_at_mut(width);
            for (a, b) in left.iter_mut().zip(right) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
    }
    let scale = (row.len() as f32).sqrt().recip();
    row.iter_mut().for_each(|v| *v *= scale);
}

fn rotation_signs() -> [f32; HEAD_DIM] {
    std::array::from_fn(|channel| {
        if ((kv_layout::ROTATION_SIGN_BITS[channel / 32 % 8] >> (channel % 32)) & 1) != 0 {
            -1.0
        } else {
            1.0
        }
    })
}

fn rms_norm_row(
    input: &[f32],
    scales: Option<&[f32]>,
    eps: f32,
) -> Vec<f32> {
    let mean_sq = input.iter().map(|v| v * v).sum::<f32>() / input.len() as f32;
    let inv_rms = (mean_sq + eps).sqrt().recip();
    input
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let norm = v * inv_rms;
            match scales {
                Some(s) => norm * s[i],
                None => norm,
            }
        })
        .collect()
}

fn apply_rope_row(
    vec: &mut [f32],
    inv_freqs: &[f32],
    scale: f32,
    position: u32,
    rope_dim: usize,
) {
    let half = rope_dim / 2;
    let orig = vec.to_vec();
    for ch in 0..rope_dim {
        let paired = if ch < half {
            -orig[ch + half]
        } else {
            orig[ch - half]
        };
        let angle = position as f32 * inv_freqs[ch % half];
        let (sin_v, cos_v) = angle.sin_cos();
        vec[ch] = orig[ch] * (cos_v * scale) + paired * (sin_v * scale);
    }
}

fn prepare_fp32_vector(
    raw: &[f32],
    norm_scales: Option<&[f32]>,
    eps: f32,
    inv_freqs: &[f32],
    rope_scale: f32,
    position: u32,
    rope_dim: usize,
    signs: &[f32; HEAD_DIM],
) -> Vec<f32> {
    let mut v = rms_norm_row(raw, norm_scales, eps);
    apply_rope_row(&mut v, inv_freqs, rope_scale, position, rope_dim);
    for (x, s) in v.iter_mut().zip(signs.iter()) {
        *x *= *s;
    }
    hadamard_transform(&mut v);
    v
}

#[uzu_test]
fn fp8_e4m3_quantizer_roundtrip() {
    assert_eq!(f32_to_e4m3(0.0), 0x00);
    assert_eq!(f32_to_e4m3(-0.0), 0x80);
    assert_eq!(f32_to_e4m3(448.0), 0x7E);
    assert_eq!(f32_to_e4m3(1000.0), 0x7E);
    assert_eq!(f32_to_e4m3(-1000.0), 0xFE);
    assert_eq!(f32_to_e4m3(1.0), 0x38);
    assert_eq!(e4m3_to_f32(f32_to_e4m3(1.0)), 1.0);
    assert_eq!(f32_to_e4m3(1.0 / 512.0), 0x01);
    assert_eq!(f32_to_e4m3(0.5 / 512.0), 0x00); // tie to even 0
    assert_eq!(f32_to_e4m3(1.5 / 512.0), 0x02); // tie to even 2
    assert_eq!(f32_to_e4m3(7.5 / 512.0), 0x08); // subnormal->normal tie to even
    assert_eq!(e4m3_to_f32(0x08), 1.0 / 64.0);
    assert_eq!(f32_to_e4m3(432.0), 0x7E);
    assert_eq!(f32_to_e4m3(400.0), 0x7C);
}

#[uzu_test]
fn fp8_prepare_and_cache_update_matches_cpu() {
    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    assert_eq!(IndexerMetalKernel::default_precision(&metal, 128), IndexerPrecision::Fp8E4M3);
    assert_eq!(IndexerMetalKernel::default_precision(&metal, 256), IndexerPrecision::Int8);

    let kernel = IndexerFp8MetalKernel::new(&metal, NUM_HEADS as u32, HEAD_DIM as u32, COMPRESSION_RATIO).unwrap();
    let mut rng = SmallRng::seed_from_u64(101);
    let signs = rotation_signs();

    let suffix = 8u32;
    let prefix = 0u32;
    let cached_block_row = 16u32;
    let stride = (NUM_HEADS + 1) * HEAD_DIM;
    let rope_dim = 64usize;
    let rope_scale = 1.0f32;
    let eps = 1e-6f32;

    let q_norm: Vec<f32> = (0..HEAD_DIM).map(|_| rng.random_range(0.5..1.5)).collect();
    let k_norm: Vec<f32> = (0..HEAD_DIM).map(|_| rng.random_range(0.5..1.5)).collect();
    let inv_freqs: Vec<f32> = (0..rope_dim / 2).map(|i| 10000.0f32.powf(-(i as f32) * 2.0 / rope_dim as f32)).collect();
    let qkv_bf16: Vec<bf16> = (0..suffix as usize * stride).map(|_| bf16::from_f32(rng.random_range(-1.5..1.5))).collect();

    let mut q_fp8 = create_buffer::<Metal, u8>(&metal, NUM_HEADS * suffix as usize * HEAD_DIM);
    let mut k_fp8 = create_buffer::<Metal, u8>(&metal, (cached_block_row as usize + 16) * HEAD_DIM);
    let mut unpooled_keys = create_buffer::<Metal, bf16>(&metal, (COMPRESSION_RATIO as usize - 1 + suffix as usize) * HEAD_DIM);
    let mut draft_rows = create_buffer::<Metal, i32>(&metal, suffix as usize * COMPRESSION_RATIO as usize);

    let norm_params = QKVNormParams {
        op: [QKVL2Op::RmsNorm as u32, QKVL2Op::RmsNorm as u32, QKVL2Op::None as u32],
        full_layer: [1, 1, 0],
        epsilon: [eps, eps, 0.0],
        scale_offset: [0.0; 3],
        clip_threshold: [0.0; 3],
    };

    let mut cmd = metal.create_command_buffer(None, None).unwrap();
    cmd.encode_fill(&mut k_fp8, 0xFF);
    kernel.prepare_draft_blocks(None::<&<Metal as Backend>::ConstantBuffer>, suffix, prefix, &mut draft_rows, &mut cmd);
    kernel.prepare_fp8(
        &create_buffer_with_data::<Metal, bf16>(&metal, &qkv_bf16),
        Some(&mut q_fp8),
        &mut k_fp8,
        Some(&create_buffer_with_data::<Metal, f32>(&metal, &inv_freqs)),
        Some(&create_buffer_with_data::<Metal, f32>(&metal, &q_norm)),
        Some(&create_buffer_with_data::<Metal, f32>(&metal, &k_norm)),
        &draft_rows,
        &mut unpooled_keys,
        norm_params,
        NUM_HEADS as u32,
        RoPEKind::Sequential,
        Some(rope_dim as u32),
        Some(rope_scale),
        Some(0),
        None,
        0,
        stride as u32,
        suffix,
        prefix,
        None::<&<Metal as Backend>::ConstantBuffer>,
        None::<&mut <Metal as Backend>::ScratchBuffer>,
        DataType::BF16,
        &mut cmd,
    );
    let accepted: Vec<u32> = (0..suffix).collect();
    kernel.cache_update_fp8(
        &mut k_fp8,
        &mut unpooled_keys,
        &accepted,
        suffix,
        prefix,
        cached_block_row,
        None::<&mut <Metal as Backend>::ScratchBuffer>,
        &mut cmd,
    );
    submit_command_buffer(cmd);

    let actual_q = buffer_to_vec::<Metal, u8>(&metal, &q_fp8);
    let actual_k = buffer_to_vec::<Metal, u8>(&metal, &k_fp8);

    // Verify queries against CPU reference.
    for h in 0..NUM_HEADS {
        for t in 0..suffix as usize {
            let raw: Vec<f32> = qkv_bf16[t * stride + h * HEAD_DIM..][..HEAD_DIM]
                .iter()
                .map(|x| x.to_f32())
                .collect();
            let expected_f32 = prepare_fp32_vector(&raw, Some(&q_norm), eps, &inv_freqs, rope_scale, t as u32, rope_dim, &signs);
            let expected_deq: Vec<f32> = expected_f32.iter().map(|&v| e4m3_to_f32(f32_to_e4m3(v))).collect();
            let actual_deq: Vec<f32> = actual_q[(h * suffix as usize + t) * HEAD_DIM..][..HEAD_DIM]
                .iter()
                .map(|&b| e4m3_to_f32(b))
                .collect();
            assert_parity("IndexerPrepareFp8_Q", &expected_deq, &actual_deq, 0.15, 0.06);
        }
    }

    // Verify completed blocks (blocks 0 and 1, pooled from tokens 0..4 and 4..8) copied to cached_block_row.
    for block in 0..2usize {
        let mut pooled = vec![0.0f32; HEAD_DIM];
        for i in 0..COMPRESSION_RATIO as usize {
            let tok = block * COMPRESSION_RATIO as usize + i;
            for ch in 0..HEAD_DIM {
                pooled[ch] += qkv_bf16[tok * stride + NUM_HEADS * HEAD_DIM + ch].to_f32();
            }
        }
        for v in &mut pooled {
            *v /= COMPRESSION_RATIO as f32;
        }
        let expected_f32 = prepare_fp32_vector(
            &pooled,
            Some(&k_norm),
            eps,
            &inv_freqs,
            rope_scale,
            (block * COMPRESSION_RATIO as usize) as u32,
            rope_dim,
            &signs,
        );
        let expected_deq: Vec<f32> = expected_f32.iter().map(|&v| e4m3_to_f32(f32_to_e4m3(v))).collect();
        let draft_slot = (block + 1) * COMPRESSION_RATIO as usize - 1;
        let cached_slot = cached_block_row as usize + block;
        assert_eq!(
            &actual_k[draft_slot * HEAD_DIM..][..HEAD_DIM],
            &actual_k[cached_slot * HEAD_DIM..][..HEAD_DIM],
            "IndexerCacheUpdateFp8 should copy completed block {block}"
        );
        let actual_deq: Vec<f32> = actual_k[cached_slot * HEAD_DIM..][..HEAD_DIM]
            .iter()
            .map(|&b| e4m3_to_f32(b))
            .collect();
        assert_parity("IndexerPrepareFp8_K", &expected_deq, &actual_deq, 0.15, 0.06);
    }
}

#[uzu_test]
fn fp8_score_split_k_and_reduce_matches_cpu() {
    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let kernel = IndexerFp8MetalKernel::new(&metal, NUM_HEADS as u32, HEAD_DIM as u32, COMPRESSION_RATIO).unwrap();
    let mut rng = SmallRng::seed_from_u64(313);

    let trie_nodes: Vec<GpuTrieNode> = bytemuck::cast_slice::<[u32; 4], GpuTrieNode>(&[
        [0, 7, 0, u32::MAX],
        [1, 3, 1, 0],
        [2, 2, 2, 1],
        [3, 3, 2, 1],
        [4, 7, 1, 0],
        [5, 6, 2, 4],
        [6, 6, 3, 5],
        [7, 7, 2, 4],
    ])
    .to_vec();

    for (is_trie, rows, prefix, cached_row, k_splits) in [
        (false, 1u32, 256u32, 16u32, 1u32),
        (false, 1u32, 256u32, 16u32, 4u32),
        (false, 7u32, 135u32, 12u32, 1u32),
        (false, 7u32, 135u32, 12u32, 4u32),
        (true, 8u32, 6u32, 8u32, 1u32),
        (true, 8u32, 6u32, 8u32, 4u32),
    ] {
        let cached = prefix / COMPRESSION_RATIO;
        let suffix_candidates = if is_trie {
            rows
        } else {
            (prefix + rows) / COMPRESSION_RATIO - cached
        };
        let candidates = cached + suffix_candidates;
        let key_rows = cached_row + cached.max(rows) + suffix_candidates + COMPRESSION_RATIO * 2;
        let q_bytes: Vec<u8> = (0..NUM_HEADS * rows as usize * HEAD_DIM)
            .map(|_| f32_to_e4m3(rng.random_range(-2.0f32..2.0f32)))
            .collect();
        let k_bytes: Vec<u8> = (0..key_rows as usize * HEAD_DIM)
            .map(|_| f32_to_e4m3(rng.random_range(-2.0f32..2.0f32)))
            .collect();

        let mut expected = vec![f16::NEG_INFINITY; (rows * candidates) as usize];
        for row in 0..rows {
            for c in 0..candidates {
                let visible = if is_trie && c >= cached {
                    let node = &trie_nodes[(c - cached) as usize];
                    (prefix + node.height + 1).is_multiple_of(COMPRESSION_RATIO)
                        && (node.trie_start..=node.trie_end).contains(&row)
                } else {
                    c < (prefix + row + 1) / COMPRESSION_RATIO
                };
                if visible {
                    let slot = if c < cached {
                        cached_row + c
                    } else if is_trie {
                        c - cached
                    } else {
                        (c + 1) * COMPRESSION_RATIO - 1 - prefix
                    } as usize;
                    let relu_sum: f32 = (0..NUM_HEADS)
                        .map(|h| {
                            let q_off = (h * rows as usize + row as usize) * HEAD_DIM;
                            let k_off = slot * HEAD_DIM;
                            let dot: f32 = (0..HEAD_DIM)
                                .map(|d| e4m3_to_f32(q_bytes[q_off + d]) * e4m3_to_f32(k_bytes[k_off + d]))
                                .sum();
                            dot.max(0.0)
                        })
                        .sum();
                    expected[(row * candidates + c) as usize] = f16::from_f32(relu_sum);
                }
            }
        }

        let trie_buf = create_buffer_with_data::<Metal, u32>(&metal, bytemuck::cast_slice(&trie_nodes));
        let mut scores_buf = create_buffer::<Metal, f16>(&metal, expected.len());
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        kernel
            .score_fp8(
                &create_buffer_with_data::<Metal, u8>(&metal, &q_bytes),
                &create_buffer_with_data::<Metal, u8>(&metal, &k_bytes),
                &mut scores_buf,
                0,
                rows,
                rows,
                prefix,
                cached_row,
                32,
                candidates,
                k_splits,
                is_trie.then_some(&trie_buf),
                &mut cmd,
            )
            .unwrap();
        submit_command_buffer(cmd);

        let clamp = |x: &f16| x.max(f16::from_f32(-6e4));
        let actual = buffer_to_vec::<Metal, f16>(&metal, &scores_buf);
        assert_parity(
            &format!("IndexerScoreFp8_trie={is_trie}_rows={rows}_splits={k_splits}"),
            &expected.iter().map(clamp).collect::<Vec<_>>(),
            &actual.iter().map(clamp).collect::<Vec<_>>(),
            2e-3,
            2e-3,
        );
    }
}

#[uzu_test]
fn fp8_end_to_end_top_k_recall_and_microbench() {
    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let kernel = IndexerFp8MetalKernel::new(&metal, NUM_HEADS as u32, HEAD_DIM as u32, COMPRESSION_RATIO).unwrap();
    let mut rng = SmallRng::seed_from_u64(777);
    let signs = rotation_signs();

    let rope_dim = 64usize;
    let inv_freqs: Vec<f32> = (0..rope_dim / 2).map(|i| 10000.0f32.powf(-(i as f32) * 2.0 / rope_dim as f32)).collect();
    let q_norm: Vec<f32> = (0..HEAD_DIM).map(|_| rng.random_range(0.7..1.3)).collect();
    let k_norm: Vec<f32> = (0..HEAD_DIM).map(|_| rng.random_range(0.7..1.3)).collect();
    let eps = 1e-6f32;
    let norm_params = QKVNormParams {
        op: [QKVL2Op::RmsNorm as u32, QKVL2Op::RmsNorm as u32, QKVL2Op::None as u32],
        full_layer: [1, 1, 0],
        epsilon: [eps, eps, 0.0],
        scale_offset: [0.0; 3],
        clip_threshold: [0.0; 3],
    };

    for &candidates in &[64u32, 512, 16384, 65536] {
        let top_k = candidates.min(512);
        let cached_block_row = 16u32;
        let suffix = 4u32; // 1 suffix block
        let cached = candidates - 1;
        let prefix = cached * COMPRESSION_RATIO;

        // Build suffix QKV (4 tokens -> 4 query rows, 1 suffix block) through IndexerPrepareFp8.
        let stride = (NUM_HEADS + 1) * HEAD_DIM;
        let qkv_bf16: Vec<bf16> = (0..suffix as usize * stride)
            .map(|_| bf16::from_f32(rng.random_range(-1.5..1.5)))
            .collect();
        let mut q_fp8_buf = create_buffer::<Metal, u8>(&metal, NUM_HEADS * suffix as usize * HEAD_DIM);
        let mut k_fp8_vec = vec![0u8; (cached_block_row + candidates) as usize * HEAD_DIM];
        let mut k_fp8_f32 = vec![0.0f32; candidates as usize * HEAD_DIM];

        // Generate realistic RMS-normalized + RoPE + Hadamard cached keys in FP32 and F8E4M3.
        for c in 0..cached as usize {
            let mut raw = vec![0.0f32; HEAD_DIM];
            for d in 0..HEAD_DIM {
                raw[d] = rng.random_range(-1.5..1.5);
            }
            let rot = prepare_fp32_vector(
                &raw,
                Some(&k_norm),
                eps,
                &inv_freqs,
                1.0,
                c as u32 * COMPRESSION_RATIO,
                rope_dim,
                &signs,
            );
            let dst_fp8 = &mut k_fp8_vec[(cached_block_row as usize + c) * HEAD_DIM..][..HEAD_DIM];
            let dst_f32 = &mut k_fp8_f32[c * HEAD_DIM..][..HEAD_DIM];
            for d in 0..HEAD_DIM {
                dst_f32[d] = rot[d];
                dst_fp8[d] = f32_to_e4m3(rot[d]);
            }
        }
        // Last block (suffix) pooled from qkv_bf16 in FP32 reference.
        {
            let mut pooled = vec![0.0f32; HEAD_DIM];
            for i in 0..COMPRESSION_RATIO as usize {
                for d in 0..HEAD_DIM {
                    pooled[d] += qkv_bf16[i * stride + NUM_HEADS * HEAD_DIM + d].to_f32();
                }
            }
            for v in &mut pooled {
                *v /= COMPRESSION_RATIO as f32;
            }
            let rot = prepare_fp32_vector(&pooled, Some(&k_norm), eps, &inv_freqs, 1.0, prefix, rope_dim, &signs);
            k_fp8_f32[cached as usize * HEAD_DIM..][..HEAD_DIM].copy_from_slice(&rot);
        }

        let mut k_fp8_buf = create_buffer_with_data::<Metal, u8>(&metal, &k_fp8_vec);
        let mut unpooled_keys = create_buffer::<Metal, bf16>(&metal, (COMPRESSION_RATIO as usize - 1 + suffix as usize) * HEAD_DIM);
        let mut draft_rows = create_buffer::<Metal, i32>(&metal, suffix as usize * COMPRESSION_RATIO as usize);
        let inv_freq_buf = create_buffer_with_data::<Metal, f32>(&metal, &inv_freqs);
        let q_norm_buf = create_buffer_with_data::<Metal, f32>(&metal, &q_norm);
        let k_norm_buf = create_buffer_with_data::<Metal, f32>(&metal, &k_norm);
        let qkv_buf = create_buffer_with_data::<Metal, bf16>(&metal, &qkv_bf16);

        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        kernel.prepare_draft_blocks(None::<&<Metal as Backend>::ConstantBuffer>, suffix, prefix, &mut draft_rows, &mut cmd);
        kernel.prepare_fp8(
            &qkv_buf,
            Some(&mut q_fp8_buf),
            &mut k_fp8_buf,
            Some(&inv_freq_buf),
            Some(&q_norm_buf),
            Some(&k_norm_buf),
            &draft_rows,
            &mut unpooled_keys,
            norm_params,
            NUM_HEADS as u32,
            RoPEKind::Sequential,
            Some(rope_dim as u32),
            Some(1.0),
            Some(prefix),
            None,
            0,
            stride as u32,
            suffix,
            prefix,
            None::<&<Metal as Backend>::ConstantBuffer>,
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            DataType::BF16,
            &mut cmd,
        );
        submit_command_buffer(cmd);

        // Compute FP32 reference scores and top-K for query row 3 (which sees all `candidates` blocks).
        let q_row = (suffix - 1) as usize;
        let mut q_fp32 = vec![vec![0.0f32; HEAD_DIM]; NUM_HEADS];
        for h in 0..NUM_HEADS {
            let raw: Vec<f32> = qkv_bf16[q_row * stride + h * HEAD_DIM..][..HEAD_DIM]
                .iter()
                .map(|x| x.to_f32())
                .collect();
            q_fp32[h] = prepare_fp32_vector(
                &raw,
                Some(&q_norm),
                eps,
                &inv_freqs,
                1.0,
                prefix + q_row as u32,
                rope_dim,
                &signs,
            );
        }

        let mut ref_scores = vec![0.0f32; candidates as usize];
        for c in 0..candidates as usize {
            let k_slice = &k_fp8_f32[c * HEAD_DIM..][..HEAD_DIM];
            let mut sum = 0.0f32;
            for h in 0..NUM_HEADS {
                let dot: f32 = q_fp32[h].iter().zip(k_slice).map(|(a, b)| a * b).sum();
                sum += dot.max(0.0);
            }
            ref_scores[c] = sum;
        }

        // Score using IndexerScoreSplitKFp8 (single-pass K_SPLITS=1) for query row 3 (first_row=3, row_count=1)
        // and check score parity vs FP32.
        let mut gpu_scores_buf = create_buffer::<Metal, f16>(&metal, candidates as usize);
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        kernel
            .score_fp8(
                &q_fp8_buf,
                &k_fp8_buf,
                &mut gpu_scores_buf,
                q_row as u32,
                1,
                suffix,
                prefix,
                cached_block_row,
                64,
                candidates,
                1,
                None::<&<Metal as Backend>::ConstantBuffer>,
                &mut cmd,
            )
            .unwrap();
        submit_command_buffer(cmd);

        let gpu_scores = buffer_to_vec::<Metal, f16>(&metal, &gpu_scores_buf);
        let mut max_abs_err = 0.0f32;
        let mut sum_abs_err = 0.0f64;
        for c in 0..candidates as usize {
            let err = (gpu_scores[c].to_f32() - ref_scores[c]).abs();
            max_abs_err = max_abs_err.max(err);
            sum_abs_err += f64::from(err);
        }
        let mean_abs_err = sum_abs_err / candidates as f64;
        // Random ~128-dim unit-variance dot products have std ~11; FP8 E4M3 error is typically < ~1.5 abs.
        assert!(
            mean_abs_err < 1.5,
            "candidates={candidates}: mean_abs_err={mean_abs_err} too high (max={max_abs_err})"
        );

        // Run end-to-end select_blocks_fp8 (score + RadixTopKSmall) on all `suffix` rows and verify row `q_row` recall.
        let mut selected = create_buffer::<Metal, i32>(&metal, (suffix * top_k) as usize);
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        kernel
            .select_blocks_fp8(
                &q_fp8_buf,
                &k_fp8_buf,
                suffix,
                prefix,
                cached_block_row,
                candidates,
                KeyBlocks {
                    query_blocks: &mut selected,
                    blocks_per_query: top_k,
                },
                None::<&<Metal as Backend>::ConstantBuffer>,
                &mut cmd,
            )
            .unwrap();
        submit_command_buffer(cmd);

        let all_selected = buffer_to_vec::<Metal, i32>(&metal, &selected);
        let actual_ids: HashSet<u32> = all_selected[q_row * top_k as usize..][..top_k as usize]
            .iter()
            .map(|&id| id as u32)
            .collect();
        let mut ref_ranked: Vec<(f32, u32)> = ref_scores.iter().copied().zip(0..candidates).collect();
        ref_ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let ref_top: HashSet<u32> = ref_ranked.iter().take(top_k as usize).map(|&(_, id)| id).collect();
        let overlap = actual_ids.intersection(&ref_top).count();
        let recall = overlap as f64 / top_k as f64;
        assert!(
            recall >= 0.90,
            "candidates={candidates} top_k={top_k}: recall={recall:.4} ({overlap}/{top_k}) below 0.90"
        );

        // Microbenchmark: 5 warmup + 20 timed iterations for decode (rows=1) score_fp8 (k_splits=1 and k_splits=4) and e2e select.
        let mut selected_single = create_buffer::<Metal, i32>(&metal, top_k as usize);
        let warmup = 5;
        let iters = 20;
        let mut bench_mode = |k_splits: Option<u32>| -> f64 {
            let mut gpu_ns = 0.0f64;
            let mut wall_ns = 0.0f64;
            for iter in 0..(warmup + iters) {
                let mut cmd = metal.create_command_buffer(None, None).unwrap().with_timestamps();
                if let Some(splits) = k_splits {
                    kernel
                        .score_fp8(
                            &q_fp8_buf,
                            &k_fp8_buf,
                            &mut gpu_scores_buf,
                            q_row as u32,
                            1,
                            suffix,
                            prefix,
                            cached_block_row,
                            64,
                            candidates,
                            splits,
                            None::<&<Metal as Backend>::ConstantBuffer>,
                            &mut cmd,
                        )
                        .unwrap();
                } else {
                    kernel
                        .select_blocks_fp8(
                            &q_fp8_buf,
                            &k_fp8_buf,
                            1,
                            prefix,
                            cached_block_row,
                            candidates,
                            KeyBlocks {
                                query_blocks: &mut selected_single,
                                blocks_per_query: top_k,
                            },
                            None::<&<Metal as Backend>::ConstantBuffer>,
                            &mut cmd,
                        )
                        .unwrap();
                }
                let start = Instant::now();
                let completed = block_on(cmd.end_encoding().submit().wait_until_completed()).unwrap();
                let elapsed = start.elapsed();
                if iter >= warmup {
                    wall_ns += elapsed.as_secs_f64() * 1e9;
                    if let Some(d) = completed.gpu_execution_time() {
                        gpu_ns += d.as_secs_f64() * 1e9;
                    }
                }
            }
            let us = if gpu_ns > 0.0 { gpu_ns } else { wall_ns } / (iters as f64 * 1e3);
            us
        };

        let score_direct_us = bench_mode(Some(1));
        let score_split4_us = bench_mode(Some(4));
        let e2e_select_us = bench_mode(None);
        let bytes_moved = candidates as f64 * HEAD_DIM as f64 + (NUM_HEADS * HEAD_DIM) as f64;
        let bw_gbs = bytes_moved / (score_direct_us * 1e3);
        eprintln!(
            "[FP8 Indexer] candidates={candidates:5} ({:3}K tok) top_k={top_k:3} recall={recall:.4} \
             mean_abs_err={mean_abs_err:.4} max_abs_err={max_abs_err:.4} \
             score_k1={score_direct_us:.1}us ({bw_gbs:.1} GB/s) score_k4={score_split4_us:.1}us e2e={e2e_select_us:.1}us",
            candidates * COMPRESSION_RATIO / 1024
        );
    }
}
