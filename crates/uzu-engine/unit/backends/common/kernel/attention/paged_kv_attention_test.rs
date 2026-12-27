#[cfg(backend = "metal")]
use std::ops::Range;

use half::bf16;
use rand::{SeedableRng, rngs::SmallRng};
use rand_distr::{Distribution, StandardNormal};
use uzu_engine_macros::uzu_test;

#[cfg(backend = "metal")]
use crate::backends::common::SparseBuffer;
#[cfg(backend = "metal")]
use crate::backends::metal::{
    Metal,
    kernel::attention::paged::{PagedAttentionMetal, PagedKVPrepareV2Metal},
};
use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, Context,
            gpu_types::{qkv_norm::QKVNormParams, rope::RoPEKind},
            kernel::kv_page_layout::{
                KVQuantFormat, PageBlockedHeadMajorLayout, PagedAttentionConfig, QSA_BLOCK_TOKENS, SPARSE_PAGE_BYTES,
            },
        },
        cpu::{
            Cpu,
            kernel::attention::paged::{PagedAttentionCpu, PagedKVPrepareCpu},
        },
    },
    data_type::DataType,
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context, submit_command_buffer},
};

fn cosine_similarity(
    a: &[f32],
    b: &[f32],
) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom == 0.0 {
        1.0
    } else {
        (dot / denom) as f32
    }
}

#[cfg(backend = "metal")]
fn max_abs_diff(
    a: &[f32],
    b: &[f32],
) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn to_f32_vec(values: &[bf16]) -> Vec<f32> {
    values.iter().map(|v| v.to_f32()).collect()
}

fn generate_qkv_row(
    rng: &mut SmallRng,
    token_idx: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
) -> Vec<bf16> {
    let dim = head_dim as usize;
    let total_heads = (num_q_heads + 2 * num_kv_heads) as usize;
    let mut row = vec![bf16::ZERO; total_heads * dim];
    let phase = (token_idx % 17) as f32 * 0.37;
    for h in 0..total_heads {
        let base = h * dim;
        for c in 0..dim {
            let noise: f32 = StandardNormal.sample(rng);
            // Combine Gaussian activations with low-rank semantic alignment
            // so softmax concentrates on matching keys rather than averaging white noise.
            let semantic = if h < num_q_heads as usize {
                0.5 * ((c as f32 * 0.11 + (h % 4) as f32).cos())
            } else if h < (num_q_heads + num_kv_heads) as usize {
                0.5 * ((c as f32 * 0.11 + phase).cos())
            } else {
                0.6 * ((c as f32 * 0.07 + phase).sin())
            };
            row[base + c] = bf16::from_f32(semantic + 0.45 * noise);
        }
    }
    row
}

fn generate_qkv(
    seed: u64,
    total_tokens: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
) -> Vec<bf16> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(total_tokens as usize * ((num_q_heads + 2 * num_kv_heads) * head_dim) as usize);
    for t in 0..total_tokens {
        out.extend(generate_qkv_row(&mut rng, t, num_q_heads, num_kv_heads, head_dim));
    }
    out
}

/// Unquantized FP32 reference attention on raw `qkv` (no RoPE/norm, matching prepared inputs when RopeKind::None).
fn reference_fp32_attention(
    qkv: &[bf16],
    config: PagedAttentionConfig,
    prefix_len: u32,
    suffix_len: u32,
    selected_blocks: Option<(&[i32], u32)>,
) -> Vec<f32> {
    let dim = config.layout.head_dim as usize;
    let num_q_heads = config.num_q_heads as usize;
    let num_kv_heads = config.layout.num_kv_heads as usize;
    let gqa_factor = num_q_heads / num_kv_heads;
    let row_stride = (num_q_heads + 2 * num_kv_heads) * dim;
    let total_kv_len = (prefix_len + suffix_len) as usize;
    let scale = config.scale.unwrap_or(1.0 / (dim as f32).sqrt());
    let mut out = vec![0.0f32; suffix_len as usize * num_q_heads * dim];

    for q_tok in 0..suffix_len as usize {
        let q_row_tok = prefix_len as usize + q_tok;
        for q_head in 0..num_q_heads {
            let kv_head = q_head / gqa_factor;
            let q_off = q_row_tok * row_stride + q_head * dim;
            let visible_end = if config.is_causal {
                (q_row_tok + 1).min(total_kv_len)
            } else {
                total_kv_len
            };

            let key_indices: Vec<usize> = if let Some((blocks, bpq)) = selected_blocks {
                let mut keys = Vec::new();
                for b in 0..bpq as usize {
                    let bid = blocks[q_tok * bpq as usize + b];
                    if bid < 0 {
                        continue;
                    }
                    let base = bid as usize * QSA_BLOCK_TOKENS as usize;
                    for j in 0..QSA_BLOCK_TOKENS as usize {
                        if base + j < visible_end {
                            keys.push(base + j);
                        }
                    }
                }
                if config.is_causal {
                    let tail_count = visible_end % QSA_BLOCK_TOKENS as usize;
                    let tail_start = visible_end - tail_count;
                    for t in tail_start..visible_end {
                        keys.push(t);
                    }
                }
                keys
            } else {
                let visible_start = match config.sliding_window_size {
                    Some(w) if w > 0 => (q_row_tok + 1).saturating_sub(w as usize),
                    Some(_) => visible_end,
                    None => 0,
                };
                (visible_start..visible_end).collect()
            };

            let mut scores = Vec::with_capacity(key_indices.len());
            let mut max_score = f32::NEG_INFINITY;
            for &k_tok in &key_indices {
                let k_off = k_tok * row_stride + (num_q_heads + kv_head) * dim;
                let mut dot = 0.0f32;
                for c in 0..dim {
                    dot += qkv[q_off + c].to_f32() * qkv[k_off + c].to_f32();
                }
                let s = dot * scale;
                max_score = max_score.max(s);
                scores.push(s);
            }
            let mut denom = 0.0f32;
            let mut acc = vec![0.0f32; dim];
            if max_score.is_finite() {
                for (&k_tok, &s) in key_indices.iter().zip(&scores) {
                    let p = (s - max_score).exp();
                    denom += p;
                    let v_off = k_tok * row_stride + (num_q_heads + num_kv_heads + kv_head) * dim;
                    for c in 0..dim {
                        acc[c] += p * qkv[v_off + c].to_f32();
                    }
                }
            }
            if denom > 0.0 {
                let out_off = (q_tok * num_q_heads + q_head) * dim;
                for c in 0..dim {
                    out[out_off + c] = acc[c] / denom;
                }
            }
        }
    }
    out
}

fn run_cpu_paged(
    qkv: &[bf16],
    config: PagedAttentionConfig,
    prefix_len: u32,
    suffix_len: u32,
    selected_blocks: Option<(&[i32], u32)>,
    num_splits: u32,
) -> Vec<f32> {
    let context = create_context::<Cpu>();
    let layout = config.layout;
    let dim = layout.head_dim;
    let num_q_heads = config.num_q_heads;
    let num_kv_heads = layout.num_kv_heads;
    let row_stride = (num_q_heads + 2 * num_kv_heads) * dim;
    let total_tokens = prefix_len + suffix_len;

    let mut k_pages = create_buffer::<Cpu, u8>(&context, layout.total_buffer_bytes());
    let mut v_pages = create_buffer::<Cpu, u8>(&context, layout.total_buffer_bytes());
    let mut q_prepared = create_buffer::<Cpu, bf16>(&context, (num_q_heads * suffix_len * dim) as usize);

    let mut cmd = context.create_command_buffer(None, None).unwrap();
    let prefix_qkv = (prefix_len > 0).then(|| {
        let buf = create_buffer_with_data::<Cpu, bf16>(&context, &qkv[..(prefix_len * row_stride) as usize]);
        buf
    });
    if let Some(prefix_qkv) = &prefix_qkv {
        let prep_prefix =
            PagedKVPrepareCpu::new(&context, config, RoPEKind::None, true, false, false, false, false).unwrap();
        prep_prefix.encode(
            prefix_qkv,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            Some(&mut k_pages),
            Some(&mut v_pages),
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            QKVNormParams::default(),
            None,
            None,
            None,
            0,
            row_stride,
            prefix_len,
            &mut cmd,
        );
    }

    let suffix_qkv = create_buffer_with_data::<Cpu, bf16>(
        &context,
        &qkv[(prefix_len * row_stride) as usize..(total_tokens * row_stride) as usize],
    );
    let prep_suffix =
        PagedKVPrepareCpu::new(&context, config, RoPEKind::None, true, true, false, false, false).unwrap();
    prep_suffix.encode(
        &suffix_qkv,
        Some(&mut q_prepared),
        Some(&mut k_pages),
        Some(&mut v_pages),
        None::<&<Cpu as Backend>::GlobalGpuBuffer>,
        None::<&<Cpu as Backend>::GlobalGpuBuffer>,
        None::<&<Cpu as Backend>::GlobalGpuBuffer>,
        None::<&<Cpu as Backend>::GlobalGpuBuffer>,
        QKVNormParams::default(),
        None,
        None,
        None,
        prefix_len,
        row_stride,
        suffix_len,
        &mut cmd,
    );

    let blocks_buf = selected_blocks.map(|(b, _)| create_buffer_with_data::<Cpu, i32>(&context, b));
    let attn = PagedAttentionCpu::new(&context, config).unwrap();
    let out = attn
        .encode(
            &q_prepared,
            &k_pages,
            &v_pages,
            blocks_buf.as_ref().zip(selected_blocks.map(|(_, bpq)| bpq)),
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            prefix_len,
            suffix_len,
            Some(num_splits),
            &mut cmd,
        )
        .unwrap();
    let mut readback = create_buffer::<Cpu, bf16>(&context, (suffix_len * num_q_heads * dim) as usize);
    cmd.encode_copy(&out, &mut readback);
    submit_command_buffer(cmd);
    to_f32_vec(&buffer_to_vec::<Cpu, bf16>(&context, &readback))
}

#[cfg(backend = "metal")]
fn run_metal_paged(
    qkv: &[bf16],
    config: PagedAttentionConfig,
    prefix_len: u32,
    suffix_len: u32,
    selected_blocks: Option<(&[i32], u32)>,
    num_splits: u32,
    sparse_map_pages: Option<&[(u32, Range<u32>)]>,
) -> Vec<f32> {
    let context = create_context::<Metal>();
    let layout = config.layout;
    let dim = layout.head_dim;
    let num_q_heads = config.num_q_heads;
    let num_kv_heads = layout.num_kv_heads;
    let row_stride = (num_q_heads + 2 * num_kv_heads) * dim;
    let total_tokens = prefix_len + suffix_len;

    let mut kv_pages = context.create_sparse_buffer(layout.total_buffer_bytes()).unwrap();
    if let Some(ranges) = sparse_map_pages {
        for &(head, ref pages) in ranges {
            let head_base = head as usize * layout.head_stride_bytes();
            let byte_range = (head_base + pages.start as usize * SPARSE_PAGE_BYTES)
                ..(head_base + pages.end as usize * SPARSE_PAGE_BYTES);
            kv_pages.map_range(byte_range).unwrap();
        }
    } else {
        let tpp = layout.unified_page_offsets().tokens_per_page;
        let end_page = total_tokens.div_ceil(tpp).min(layout.max_pages_per_head);
        for h in 0..num_kv_heads {
            let head_base = h as usize * layout.head_stride_bytes();
            kv_pages.map_range(head_base..(head_base + end_page as usize * SPARSE_PAGE_BYTES)).unwrap();
        }
    }

    let mut q_prepared = create_buffer::<Metal, bf16>(&context, (num_q_heads * suffix_len * dim) as usize);
    let mut cmd = context.create_command_buffer(None, None).unwrap();

    let prefix_qkv = (prefix_len > 0)
        .then(|| create_buffer_with_data::<Metal, bf16>(&context, &qkv[..(prefix_len * row_stride) as usize]));
    if let Some(prefix_qkv) = &prefix_qkv {
        let prep_prefix = PagedKVPrepareV2Metal::new(
            &context,
            config,
            RoPEKind::None,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        prep_prefix.encode(
            prefix_qkv,
            None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
            Some(&mut kv_pages),
            None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            QKVNormParams::default(),
            None,
            None,
            None,
            0,
            row_stride,
            prefix_len,
            &mut cmd,
        );
    }

    let suffix_qkv = create_buffer_with_data::<Metal, bf16>(
        &context,
        &qkv[(prefix_len * row_stride) as usize..(total_tokens * row_stride) as usize],
    );
    let prep_suffix = PagedKVPrepareV2Metal::new(
        &context,
        config,
        RoPEKind::None,
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
    )
    .unwrap();
    prep_suffix.encode(
        &suffix_qkv,
        Some(&mut q_prepared),
        Some(&mut kv_pages),
        None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        QKVNormParams::default(),
        None,
        None,
        None,
        prefix_len,
        row_stride,
        suffix_len,
        &mut cmd,
    );

    let blocks_buf = selected_blocks.map(|(b, _)| create_buffer_with_data::<Metal, i32>(&context, b));
    let attn = PagedAttentionMetal::new(&context, config).unwrap();
    let out = attn
        .encode(
            &q_prepared,
            &kv_pages,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            blocks_buf.as_ref().zip(selected_blocks.map(|(_, bpq)| bpq)),
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None,
            prefix_len,
            suffix_len,
            Some(num_splits),
            &mut cmd,
        )
        .unwrap();

    let mut readback = create_buffer::<Metal, bf16>(&context, (suffix_len * num_q_heads * dim) as usize);
    cmd.encode_copy(&out, &mut readback);
    submit_command_buffer(cmd);
    to_f32_vec(&buffer_to_vec::<Metal, bf16>(&context, &readback))
}

#[uzu_test]
fn test_paged_kv_layout_invariants() {
    let formats = [
        (128, KVQuantFormat::Nvfp4),
        (256, KVQuantFormat::Nvfp4),
        (
            128,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 4,
            },
        ),
        (
            128,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 3,
            },
        ),
        (
            256,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 4,
            },
        ),
        (128, KVQuantFormat::Int8Wht),
    ];

    for (dim, format) in formats {
        let layout = PageBlockedHeadMajorLayout::new(dim, 4, 8, format, Some(2));
        let tpp = layout.tokens_per_page();
        assert_eq!(tpp % QSA_BLOCK_TOKENS, 0, "tokens_per_page must be a multiple of 4");
        assert_eq!(layout.blocks_per_page() * QSA_BLOCK_TOKENS, tpp);
        assert!(tpp as usize * layout.k_bytes_per_token() <= SPARSE_PAGE_BYTES);
        assert!(tpp as usize * layout.v_bytes_per_token() <= SPARSE_PAGE_BYTES);

        // Zero cross-page 4-token block splits for K, V, and scales.
        for head in 0..layout.num_kv_heads {
            for blk in 0..(layout.blocks_per_page() * 3) {
                let t0 = blk * QSA_BLOCK_TOKENS;
                let t3 = t0 + QSA_BLOCK_TOKENS - 1;
                assert_eq!(
                    layout.k_page_offset(head, t0) / SPARSE_PAGE_BYTES,
                    layout.k_page_offset(head, t3) / SPARSE_PAGE_BYTES
                );
                assert_eq!(
                    layout.k_scale_offset(head, t0) / SPARSE_PAGE_BYTES,
                    layout.k_scale_offset(head, t3) / SPARSE_PAGE_BYTES
                );
                assert_eq!(
                    layout.v_page_offset(head, t0) / SPARSE_PAGE_BYTES,
                    layout.v_page_offset(head, t3) / SPARSE_PAGE_BYTES
                );
                assert_eq!(
                    layout.v_scale_offset(head, t0) / SPARSE_PAGE_BYTES,
                    layout.v_scale_offset(head, t3) / SPARSE_PAGE_BYTES
                );
            }
        }

        // Rolling 2-page window transitions across 6 pages.
        let window = Some(256);
        let mut prefix = 0u32;
        while prefix < tpp * 6 {
            let active = layout.active_page_indices(prefix, 1, window);
            assert!(active.len() <= 2, "rolling 2-page cap exceeded: {:?}", active);
            for h in 0..layout.num_kv_heads {
                let active_bytes = layout.active_page_range_for_head(h, prefix, 1, window);
                let retired_bytes = layout.retired_page_range_for_head(h, prefix, 1, window);
                assert_eq!(retired_bytes.end, active_bytes.start);
                assert_eq!(active_bytes.len() % SPARSE_PAGE_BYTES, 0);
                assert_eq!(retired_bytes.len() % SPARSE_PAGE_BYTES, 0);
            }
            prefix += 128;
        }
    }
}

#[cfg(backend = "metal")]
#[uzu_test]
fn test_paged_kv_sparse_buffer_rolling_mmu() {
    let context = create_context::<Metal>();
    let num_kv_heads = 4u32;
    let layout = PageBlockedHeadMajorLayout::new(256, num_kv_heads, 12, KVQuantFormat::Nvfp4, Some(2));
    let tpp = layout.tokens_per_page();
    let window = Some(256u32);

    let mut sparse_k = context.create_sparse_buffer(layout.total_buffer_bytes()).unwrap();
    let mut sparse_v = context.create_sparse_buffer(layout.total_buffer_bytes()).unwrap();

    // Advance across 6 page boundaries in 256-token steps and verify mapped_page_count() <= 2 * num_kv_heads.
    let mut max_observed = 0usize;
    let mut prefix = 0u32;
    while prefix < tpp * 6 {
        let suffix = 1u32;
        for h in 0..num_kv_heads {
            let active = layout.active_page_range_for_head(h, prefix, suffix, window);
            let retired = layout.retired_page_range_for_head(h, prefix, suffix, window);
            sparse_k.map_range(active.clone()).unwrap();
            sparse_k.unmap_range(retired.clone()).unwrap();
            sparse_v.map_range(active).unwrap();
            sparse_v.unmap_range(retired).unwrap();
        }
        let mapped_k = sparse_k.mapped_page_count();
        let mapped_v = sparse_v.mapped_page_count();
        assert!(mapped_k <= (2 * num_kv_heads) as usize, "mapped_k={} > {}", mapped_k, 2 * num_kv_heads);
        assert!(mapped_v <= (2 * num_kv_heads) as usize, "mapped_v={} > {}", mapped_v, 2 * num_kv_heads);
        max_observed = max_observed.max(mapped_k);
        prefix += 256;
    }
    assert_eq!(max_observed, (2 * num_kv_heads) as usize);

    // Also run GPU Prepare + Attention on a rolling 2-page SWA buffer crossing 3 pages (page 0 retired/unmapped).
    let swa_layout = PageBlockedHeadMajorLayout::new(
        128,
        2,
        6,
        KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 4,
        },
        None,
    );
    let swa_tpp = swa_layout.unified_page_offsets().tokens_per_page;
    let total_tokens = swa_tpp * 2 + 300; // Crosses 2 unified page boundaries.
    let config = PagedAttentionConfig {
        layout: swa_layout,
        num_q_heads: 4,
        data_type: DataType::BF16,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        has_sinks: false,
    };
    let qkv = generate_qkv(11, total_tokens, config.num_q_heads, swa_layout.num_kv_heads, swa_layout.head_dim);
    let prefix_len = total_tokens - 1;
    let suffix_len = 1u32;

    let mut kv_pages = context.create_sparse_buffer(swa_layout.total_buffer_bytes()).unwrap();
    let row_stride = (config.num_q_heads + 2 * swa_layout.num_kv_heads) * swa_layout.head_dim;

    // Step through chunks, mapping active unified pages before preparing each chunk.
    let prep_prefix = PagedKVPrepareV2Metal::new(
        &context,
        config,
        RoPEKind::None,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
    )
    .unwrap();
    let mut offset = 0u32;
    let chunk = 512u32;
    while offset < prefix_len {
        let len = chunk.min(prefix_len - offset);
        let end_page = (offset + len).div_ceil(swa_tpp).min(swa_layout.max_pages_per_head);
        for h in 0..swa_layout.num_kv_heads {
            let base = h as usize * swa_layout.head_stride_bytes();
            kv_pages.map_range(base..(base + end_page as usize * SPARSE_PAGE_BYTES)).unwrap();
        }
        let qkv_buf = create_buffer_with_data::<Metal, bf16>(
            &context,
            &qkv[(offset * row_stride) as usize..((offset + len) * row_stride) as usize],
        );
        let mut cmd = context.create_command_buffer(None, None).unwrap();
        prep_prefix.encode(
            &qkv_buf,
            None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
            Some(&mut kv_pages),
            None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            QKVNormParams::default(),
            None,
            None,
            None,
            offset,
            row_stride,
            len,
            &mut cmd,
        );
        submit_command_buffer(cmd);
        offset += len;
    }

    let end_page = total_tokens.div_ceil(swa_tpp).min(swa_layout.max_pages_per_head);
    for h in 0..swa_layout.num_kv_heads {
        let base = h as usize * swa_layout.head_stride_bytes();
        kv_pages.map_range(base..(base + end_page as usize * SPARSE_PAGE_BYTES)).unwrap();
    }

    let mut q_prepared =
        create_buffer::<Metal, bf16>(&context, (config.num_q_heads * suffix_len * swa_layout.head_dim) as usize);
    let suffix_qkv = create_buffer_with_data::<Metal, bf16>(
        &context,
        &qkv[(prefix_len * row_stride) as usize..(total_tokens * row_stride) as usize],
    );
    let prep_suffix = PagedKVPrepareV2Metal::new(
        &context,
        config,
        RoPEKind::None,
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
    )
    .unwrap();
    let attn = PagedAttentionMetal::new(&context, config).unwrap();
    let mut cmd = context.create_command_buffer(None, None).unwrap();
    prep_suffix.encode(
        &suffix_qkv,
        Some(&mut q_prepared),
        Some(&mut kv_pages),
        None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        QKVNormParams::default(),
        None,
        None,
        None,
        prefix_len,
        row_stride,
        suffix_len,
        &mut cmd,
    );
    let out = attn
        .encode(
            &q_prepared,
            &kv_pages,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<(&<Metal as Backend>::GlobalGpuBuffer, u32)>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None,
            prefix_len,
            suffix_len,
            Some(16),
            &mut cmd,
        )
        .unwrap();
    let mut readback = create_buffer::<Metal, bf16>(&context, (config.num_q_heads * swa_layout.head_dim) as usize);
    cmd.encode_copy(&out, &mut readback);
    submit_command_buffer(cmd);
    let metal_out = to_f32_vec(&buffer_to_vec::<Metal, bf16>(&context, &readback));
    let fp32_ref = reference_fp32_attention(&qkv, config, prefix_len, suffix_len, None);
    let cos = cosine_similarity(&metal_out, &fp32_ref);
    assert!(cos > 0.995, "Rolling MMU SWA cosine similarity {} <= 0.995", cos);
}

#[uzu_test]
fn test_paged_kv_nvfp4_parity() {
    let layout = PageBlockedHeadMajorLayout::new(256, 2, 2, KVQuantFormat::Nvfp4, None);
    let config = PagedAttentionConfig {
        layout,
        num_q_heads: 4,
        data_type: DataType::BF16,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        has_sinks: false,
    };
    let prefix_len = 60u32;
    let suffix_len = 6u32; // Exercises partial tail (66 % 4 == 2) as well!
    let qkv = generate_qkv(42, prefix_len + suffix_len, config.num_q_heads, layout.num_kv_heads, layout.head_dim);

    // 1. Dense causal.
    let fp32_dense = reference_fp32_attention(&qkv, config, prefix_len, suffix_len, None);
    let cpu_dense = run_cpu_paged(&qkv, config, prefix_len, suffix_len, None, 16);
    assert!(
        cosine_similarity(&cpu_dense, &fp32_dense) > 0.995,
        "NVFP4 CPU dense cos={}",
        cosine_similarity(&cpu_dense, &fp32_dense)
    );

    #[cfg(backend = "metal")]
    {
        let metal_dense = run_metal_paged(&qkv, config, prefix_len, suffix_len, None, 16, None);
        let diff = max_abs_diff(&cpu_dense, &metal_dense);
        let cos = cosine_similarity(&cpu_dense, &metal_dense);
        assert!(cos > 0.999 && diff < 0.05, "NVFP4 dense CPU-vs-Metal mismatch: cos={}, max_diff={}", cos, diff);
        assert!(cosine_similarity(&metal_dense, &fp32_dense) > 0.995);
    }

    // 2. Sparse QSA selected blocks (v2 semantics: selected prefix blocks [0..prefix_len/4) +
    //    uncompressed prefix tail + causal suffix tokens [prefix_len..prefix_len+suffix_len)).
    let blocks_per_query = 4u32;
    let selected: Vec<i32> = (0..suffix_len).flat_map(|_| [0, 3, 7, 10]).collect();
    let fp32_sparse = {
        let dim = layout.head_dim as usize;
        let num_q = config.num_q_heads as usize;
        let num_kv = layout.num_kv_heads as usize;
        let gqa = num_q / num_kv;
        let stride = (num_q + 2 * num_kv) * dim;
        let scale = 1.0 / (dim as f32).sqrt();
        let num_full_blocks = prefix_len / QSA_BLOCK_TOKENS;
        let mut out = vec![0.0f32; suffix_len as usize * num_q * dim];
        for qt in 0..suffix_len {
            let mut visible = vec![false; (prefix_len + suffix_len) as usize];
            for b in 0..blocks_per_query {
                let blk = selected[(qt * blocks_per_query + b) as usize];
                if blk >= 0 && (blk as u32) < num_full_blocks {
                    for t in (blk as u32 * 4)..((blk as u32 + 1) * 4) {
                        visible[t as usize] = true;
                    }
                }
            }
            for t in (num_full_blocks * 4)..prefix_len {
                visible[t as usize] = true;
            }
            for t in prefix_len..=(prefix_len + qt) {
                visible[t as usize] = true;
            }
            for qh in 0..num_q {
                let kvh = qh / gqa;
                let qb = (prefix_len + qt) as usize * stride + qh * dim;
                let scores: Vec<f32> = (0..(prefix_len + suffix_len) as usize)
                    .map(|k| {
                        if !visible[k] {
                            f32::NEG_INFINITY
                        } else {
                            let kb = k * stride + (num_q + kvh) * dim;
                            (0..dim).map(|c| qkv[qb + c].to_f32() * qkv[kb + c].to_f32()).sum::<f32>() * scale
                        }
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let den: f32 = ex.iter().sum();
                let ob = (qt as usize * num_q + qh) * dim;
                for (k, &w) in ex.iter().enumerate() {
                    if !visible[k] {
                        continue;
                    }
                    let vb = k * stride + (num_q + num_kv + kvh) * dim;
                    for c in 0..dim {
                        out[ob + c] += (w / den) * qkv[vb + c].to_f32();
                    }
                }
            }
        }
        out
    };

    #[cfg(backend = "metal")]
    {
        let metal_sparse =
            run_metal_paged(&qkv, config, prefix_len, suffix_len, Some((&selected, blocks_per_query)), 16, None);
        let cos = cosine_similarity(&metal_sparse, &fp32_sparse);
        assert!(cos > 0.995, "NVFP4 v2 sparse Metal-vs-FP32 cos={cos}");
    }
}

#[uzu_test]
fn test_paged_kv_asymmetric_wht_parity_and_v_skip() {
    for v_bits in [4u8, 3u8] {
        let layout = PageBlockedHeadMajorLayout::new(
            128,
            2,
            2,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits,
            },
            None,
        );
        let config = PagedAttentionConfig {
            layout,
            num_q_heads: 4,
            data_type: DataType::BF16,
            is_causal: true,
            sliding_window_size: None,
            scale: None,
            has_sinks: false,
        };
        let prefix_len = 48u32;
        let suffix_len = 4u32;
        let qkv = generate_qkv(
            100 + u64::from(v_bits),
            prefix_len + suffix_len,
            config.num_q_heads,
            layout.num_kv_heads,
            layout.head_dim,
        );

        let fp32_ref = reference_fp32_attention(&qkv, config, prefix_len, suffix_len, None);
        let cpu_out = run_cpu_paged(&qkv, config, prefix_len, suffix_len, None, 16);
        let cpu_cos = cosine_similarity(&cpu_out, &fp32_ref);
        assert!(cpu_cos > 0.995, "AsymWht v_bits={} CPU-vs-FP32 cos={}", v_bits, cpu_cos);

        #[cfg(backend = "metal")]
        {
            let metal_out = run_metal_paged(&qkv, config, prefix_len, suffix_len, None, 16, None);
            let cos = cosine_similarity(&cpu_out, &metal_out);
            let diff = max_abs_diff(&cpu_out, &metal_out);
            assert!(cos > 0.999 && diff < 0.05, "AsymWht v_bits={} CPU-vs-Metal cos={}, diff={}", v_bits, cos, diff);
            assert!(cosine_similarity(&metal_out, &fp32_ref) > 0.995);
        }
    }

    // Explicit V-skip < eps (1e-4) test:
    // Key 0 has score +12.0 and Key 1 has score +1.5, so prob_1 = exp(-10.5) = 2.75e-5 < 1e-4.
    // With V_0 = 0.0 and V_1 = +1000.0, skipping V < 1e-4 yields 0.0 (whereas attending V_1 would give ~0.0275).
    let layout = PageBlockedHeadMajorLayout::new(
        128,
        1,
        1,
        KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 4,
        },
        None,
    );
    let config = PagedAttentionConfig {
        layout,
        num_q_heads: 1,
        data_type: DataType::BF16,
        is_causal: true,
        sliding_window_size: None,
        scale: Some(1.0),
        has_sinks: false,
    };
    let dim = 128usize;
    let stride = 3 * dim;
    let mut qkv = vec![bf16::ZERO; 2 * stride];
    // Token 0: K_0 = +1.0 on channels 0..24, V_0 = 0.0
    for c in 0..24 {
        qkv[dim + c] = bf16::from_f32(1.0);
    }
    // Token 1: Q = +0.5 on 0..24, K_1 = +0.125 on 0..24 (dot_0=12.0, dot_1=1.5), V_1 = +1000.0
    for c in 0..24 {
        qkv[stride + c] = bf16::from_f32(0.5);
        qkv[stride + dim + c] = bf16::from_f32(0.125);
    }
    for c in 0..dim {
        qkv[stride + 2 * dim + c] = bf16::from_f32(1000.0);
    }
    let cpu_skip = run_cpu_paged(&qkv, config, 1, 1, None, 1);
    for &val in &cpu_skip {
        assert!(val.abs() < 1e-4, "Expected V_0 (0.0), got {} (V_1 outlier not skipped?)", val);
    }
    #[cfg(backend = "metal")]
    {
        let metal_skip = run_metal_paged(&qkv, config, 1, 1, None, 1, None);
        for &val in &metal_skip {
            assert!(val.abs() < 1e-4, "Metal expected V_0 (0.0), got {}", val);
        }
    }
}

#[uzu_test]
fn test_paged_kv_split_k_4096_and_64k_sparse() {
    // 1. KV_LEN = 4096 dense causal across multiple 256 KiB pages with num_splits = 16 and 32.
    let layout_4k = PageBlockedHeadMajorLayout::new(256, 2, 4, KVQuantFormat::Nvfp4, None);
    let config_4k = PagedAttentionConfig {
        layout: layout_4k,
        num_q_heads: 4,
        data_type: DataType::BF16,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        has_sinks: false,
    };
    let prefix_4k = 4095u32;
    let suffix_4k = 1u32;
    let qkv_4k =
        generate_qkv(777, prefix_4k + suffix_4k, config_4k.num_q_heads, layout_4k.num_kv_heads, layout_4k.head_dim);
    let fp32_4k = reference_fp32_attention(&qkv_4k, config_4k, prefix_4k, suffix_4k, None);

    for splits in [16u32, 32u32] {
        let cpu_4k = run_cpu_paged(&qkv_4k, config_4k, prefix_4k, suffix_4k, None, splits);
        assert!(cosine_similarity(&cpu_4k, &fp32_4k) > 0.995);
        #[cfg(backend = "metal")]
        {
            let metal_4k = run_metal_paged(&qkv_4k, config_4k, prefix_4k, suffix_4k, None, splits, None);
            let cos = cosine_similarity(&cpu_4k, &metal_4k);
            let diff = max_abs_diff(&cpu_4k, &metal_4k);
            assert!(cos > 0.9994 && diff < 0.08, "4K splits={} cos={}, diff={}", splits, cos, diff);
        }
    }

    // 2. Simulated 64K (65,536 tokens) sparse-selected blocks with only touched pages mapped in MetalSparseBuffer!
    let kv_len_64k = 65_536u32;
    let tpp_est = PageBlockedHeadMajorLayout::new(256, 2, 1, KVQuantFormat::Nvfp4, None)
        .unified_page_offsets()
        .tokens_per_page;
    let pages_64k = kv_len_64k.div_ceil(tpp_est);
    let layout_64k = PageBlockedHeadMajorLayout::new(256, 2, pages_64k, KVQuantFormat::Nvfp4, None);
    let config_64k = PagedAttentionConfig {
        layout: layout_64k,
        num_q_heads: 4,
        data_type: DataType::BF16,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        has_sinks: false,
    };
    // Select 64 QSA 4-token blocks (256 tokens) distributed across 0 .. 65536 (first, middle, and final pages).
    let selected_blocks: Vec<i32> = (0..64i32)
        .map(|i| match i % 4 {
            0 => i / 4,         // early blocks in page 0
            1 => 4000 + i,      // ~16K
            2 => 8000 + i,      // ~32K
            _ => 16300 + i / 4, // ~65K (final page)
        })
        .collect();
    let bpq = selected_blocks.len() as u32;
    let dim = layout_64k.head_dim;
    let row_stride = (config_64k.num_q_heads + 2 * layout_64k.num_kv_heads) * dim;

    // Collect the exact active tokens (selected block tokens + query token at 65535) so we only prepare & map touched pages!
    let mut touched_tokens: Vec<u32> = selected_blocks
        .iter()
        .flat_map(|&b| {
            let base = b as u32 * QSA_BLOCK_TOKENS;
            base..base + QSA_BLOCK_TOKENS
        })
        .collect();
    let query_tok = kv_len_64k - 1;
    touched_tokens.push(query_tok);
    touched_tokens.sort_unstable();
    touched_tokens.dedup();

    let mut touched_pages: Vec<u32> = touched_tokens
        .iter()
        .map(|&t| t / layout_64k.unified_page_offsets().tokens_per_page)
        .collect();
    touched_pages.sort_unstable();
    touched_pages.dedup();
    assert!(touched_pages.len() < pages_64k as usize, "sparse 64K test should touch a small subset of pages");

    let mut rng = SmallRng::seed_from_u64(64_000);
    let mut touched_qkv: Vec<(u32, Vec<bf16>)> = Vec::with_capacity(touched_tokens.len());
    for &t in &touched_tokens {
        touched_qkv.push((t, generate_qkv_row(&mut rng, t, config_64k.num_q_heads, layout_64k.num_kv_heads, dim)));
    }

    // FP32 reference over the selected blocks.
    let fp32_64k = {
        let dim_u = dim as usize;
        let q_heads = config_64k.num_q_heads as usize;
        let kv_heads = layout_64k.num_kv_heads as usize;
        let gqa = q_heads / kv_heads;
        let scale = 1.0 / (dim_u as f32).sqrt();
        let q_row = &touched_qkv.last().unwrap().1;
        let mut out = vec![0.0f32; q_heads * dim_u];
        for qh in 0..q_heads {
            let kvh = qh / gqa;
            let mut max_s = f32::NEG_INFINITY;
            let mut scores = Vec::new();
            let mut rows = Vec::new();
            for &b in &selected_blocks {
                let base = b as u32 * QSA_BLOCK_TOKENS;
                for t in base..base + QSA_BLOCK_TOKENS {
                    let idx = touched_tokens.binary_search(&t).unwrap();
                    let row = &touched_qkv[idx].1;
                    let dot: f32 = (0..dim_u)
                        .map(|c| q_row[qh * dim_u + c].to_f32() * row[(q_heads + kvh) * dim_u + c].to_f32())
                        .sum();
                    let s = dot * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                    rows.push(row);
                }
            }
            let mut denom = 0.0f32;
            let mut acc = vec![0.0f32; dim_u];
            for (s, row) in scores.into_iter().zip(rows) {
                let p = (s - max_s).exp();
                denom += p;
                for c in 0..dim_u {
                    acc[c] += p * row[(q_heads + kv_heads + kvh) * dim_u + c].to_f32();
                }
            }
            for c in 0..dim_u {
                out[qh * dim_u + c] = acc[c] / denom;
            }
        }
        out
    };

    // CPU 64K sparse run.
    let cpu_64k = {
        let context = create_context::<Cpu>();
        let mut k_pages = create_buffer::<Cpu, u8>(&context, layout_64k.total_buffer_bytes());
        let mut v_pages = create_buffer::<Cpu, u8>(&context, layout_64k.total_buffer_bytes());
        let mut q_prepared = create_buffer::<Cpu, bf16>(&context, (config_64k.num_q_heads * dim) as usize);
        let prep_kv =
            PagedKVPrepareCpu::new(&context, config_64k, RoPEKind::None, true, false, false, false, false).unwrap();
        let prep_q =
            PagedKVPrepareCpu::new(&context, config_64k, RoPEKind::None, false, true, false, false, false).unwrap();
        let mut cmd = context.create_command_buffer(None, None).unwrap();
        let row_bufs: Vec<_> =
            touched_qkv.iter().map(|(t, row)| (*t, create_buffer_with_data::<Cpu, bf16>(&context, row))).collect();
        for (t, buf) in &row_bufs {
            prep_kv.encode(
                buf,
                None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
                Some(&mut k_pages),
                Some(&mut v_pages),
                None::<&<Cpu as Backend>::GlobalGpuBuffer>,
                None::<&<Cpu as Backend>::GlobalGpuBuffer>,
                None::<&<Cpu as Backend>::GlobalGpuBuffer>,
                None::<&<Cpu as Backend>::GlobalGpuBuffer>,
                QKVNormParams::default(),
                None,
                None,
                None,
                *t,
                row_stride,
                1,
                &mut cmd,
            );
            if *t == query_tok {
                prep_q.encode(
                    buf,
                    Some(&mut q_prepared),
                    None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
                    None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
                    None::<&<Cpu as Backend>::GlobalGpuBuffer>,
                    None::<&<Cpu as Backend>::GlobalGpuBuffer>,
                    None::<&<Cpu as Backend>::GlobalGpuBuffer>,
                    None::<&<Cpu as Backend>::GlobalGpuBuffer>,
                    QKVNormParams::default(),
                    None,
                    None,
                    None,
                    *t,
                    row_stride,
                    1,
                    &mut cmd,
                );
            }
        }
        let blocks_buf = create_buffer_with_data::<Cpu, i32>(&context, &selected_blocks);
        let attn = PagedAttentionCpu::new(&context, config_64k).unwrap();
        let out = attn
            .encode(
                &q_prepared,
                &k_pages,
                &v_pages,
                Some((&blocks_buf, bpq)),
                None::<&<Cpu as Backend>::GlobalGpuBuffer>,
                query_tok,
                1,
                Some(32),
                &mut cmd,
            )
            .unwrap();
        let mut readback = create_buffer::<Cpu, bf16>(&context, (config_64k.num_q_heads * dim) as usize);
        cmd.encode_copy(&out, &mut readback);
        submit_command_buffer(cmd);
        to_f32_vec(&buffer_to_vec::<Cpu, bf16>(&context, &readback))
    };
    assert!(cosine_similarity(&cpu_64k, &fp32_64k) > 0.995, "64K CPU cos={}", cosine_similarity(&cpu_64k, &fp32_64k));

    #[cfg(backend = "metal")]
    {
        let context = create_context::<Metal>();
        let mut kv_pages = context.create_sparse_buffer(layout_64k.total_buffer_bytes()).unwrap();
        for h in 0..layout_64k.num_kv_heads {
            let head_base = h as usize * layout_64k.head_stride_bytes();
            for &p in &touched_pages {
                let r =
                    (head_base + p as usize * SPARSE_PAGE_BYTES)..(head_base + (p as usize + 1) * SPARSE_PAGE_BYTES);
                kv_pages.map_range(r).unwrap();
            }
        }
        assert_eq!(kv_pages.mapped_page_count(), touched_pages.len() * layout_64k.num_kv_heads as usize);

        let mut q_prepared = create_buffer::<Metal, bf16>(&context, (config_64k.num_q_heads * dim) as usize);
        let prep_kv = PagedKVPrepareV2Metal::new(
            &context,
            config_64k,
            RoPEKind::None,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        let prep_q = PagedKVPrepareV2Metal::new(
            &context,
            config_64k,
            RoPEKind::None,
            false,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
        )
        .unwrap();
        let mut cmd = context.create_command_buffer(None, None).unwrap();
        let row_bufs: Vec<_> =
            touched_qkv.iter().map(|(t, row)| (*t, create_buffer_with_data::<Metal, bf16>(&context, row))).collect();
        for (t, buf) in &row_bufs {
            prep_kv.encode(
                buf,
                None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                Some(&mut kv_pages),
                None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                QKVNormParams::default(),
                None,
                None,
                None,
                *t,
                row_stride,
                1,
                &mut cmd,
            );
            if *t == query_tok {
                prep_q.encode(
                    buf,
                    Some(&mut q_prepared),
                    None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                    None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    QKVNormParams::default(),
                    None,
                    None,
                    None,
                    *t,
                    row_stride,
                    1,
                    &mut cmd,
                );
            }
        }
        let blocks_buf = create_buffer_with_data::<Metal, i32>(&context, &selected_blocks);
        let attn = PagedAttentionMetal::new(&context, config_64k).unwrap();
        let out = attn
            .encode(
                &q_prepared,
                &kv_pages,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                Some((&blocks_buf, bpq)),
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None,
                query_tok,
                1,
                Some(32),
                &mut cmd,
            )
            .unwrap();
        let mut readback = create_buffer::<Metal, bf16>(&context, (config_64k.num_q_heads * dim) as usize);
        cmd.encode_copy(&out, &mut readback);
        submit_command_buffer(cmd);
        let metal_64k = to_f32_vec(&buffer_to_vec::<Metal, bf16>(&context, &readback));
        let cos = cosine_similarity(&cpu_64k, &metal_64k);
        let diff = max_abs_diff(&cpu_64k, &metal_64k);
        assert!(cos > 0.999 && diff < 0.05, "64K sparse Split-K CPU-vs-Metal cos={}, diff={}", cos, diff);
        assert!(cosine_similarity(&metal_64k, &fp32_64k) > 0.995);
    }
}
