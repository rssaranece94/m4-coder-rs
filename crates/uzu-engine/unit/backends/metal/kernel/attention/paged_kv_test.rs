use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, Context,
            gpu_types::{
                kv_cache_update::Copy as KVCacheCopy,
                qkv_norm::QKVNormParams,
                trie::TrieNode as GpuTrieNode,
            },
            kernel::{
                AttentionKernel, AttentionKernelConfig,
                kv_page_layout::{KVQuantFormat, PageBlockedHeadMajorLayout, PagedAttentionConfig, QSA_BLOCK_TOKENS},
            },
        },
        metal::{
            Metal,
            kernel::attention::{
                AttentionMetalKernel,
                paged::{PagedAttentionMetal, PagedPrepareSpec},
            },
        },
    },
    data_type::DataType,
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, submit_command_buffer},
};

fn cosine_sim_f32(
    a: &[f32],
    b: &[f32],
) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[allow(clippy::too_many_arguments)]
fn fp32_attention_ref(
    qkv: &[bf16],
    stride: usize,
    head_dim: usize,
    num_q: usize,
    num_kv: usize,
    prefix_len: u32,
    suffix_len: u32,
    selected_blocks: Option<(&[i32], u32)>,
    trie: Option<&[GpuTrieNode]>,
    sinks: Option<&[bf16]>,
    gates: Option<(&[bf16], usize, bool)>, // (buf, row_stride, per_head_gate)
) -> Vec<f32> {
    let gqa = num_q / num_kv;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let total = (prefix_len + suffix_len) as usize;
    let num_full_blocks = prefix_len / QSA_BLOCK_TOKENS;
    let mut out = vec![0.0f32; suffix_len as usize * num_q * head_dim];

    for qt in 0..suffix_len {
        let is_pad = trie.is_some_and(|nodes| nodes[qt as usize].trie_start == u32::MAX);
        if is_pad {
            continue;
        }
        let mut visible = vec![false; total];
        if let Some((blocks, bpq)) = selected_blocks {
            for b in 0..bpq {
                let blk = blocks[(qt * bpq + b) as usize];
                if blk >= 0 && (blk as u32) < num_full_blocks {
                    for t in (blk as u32 * 4)..((blk as u32 + 1) * 4) {
                        visible[t as usize] = true;
                    }
                }
            }
            for t in (num_full_blocks * 4)..prefix_len {
                visible[t as usize] = true;
            }
        } else {
            for t in 0..prefix_len {
                visible[t as usize] = true;
            }
        }
        for k_rel in 0..suffix_len {
            let vis = if let Some(nodes) = trie {
                let nd = nodes[k_rel as usize];
                nd.trie_start != u32::MAX && qt >= nd.trie_start && qt <= nd.trie_end
            } else {
                k_rel <= qt
            };
            visible[(prefix_len + k_rel) as usize] = vis;
        }

        for qh in 0..num_q {
            let kvh = qh / gqa;
            let qb = (prefix_len + qt) as usize * stride + qh * head_dim;
            let mut max_score = sinks.map_or(f32::NEG_INFINITY, |s| s[qh].to_f32());
            let mut scores = vec![f32::NEG_INFINITY; total];
            for k in 0..total {
                if !visible[k] {
                    continue;
                }
                let kb = k * stride + (num_q + kvh) * head_dim;
                let dot: f32 = (0..head_dim).map(|c| qkv[qb + c].to_f32() * qkv[kb + c].to_f32()).sum();
                let sc = dot * scale;
                scores[k] = sc;
                max_score = max_score.max(sc);
            }
            if !max_score.is_finite() {
                continue;
            }
            let mut denom = sinks.map_or(0.0f32, |s| (s[qh].to_f32() - max_score).exp());
            let ob = (qt as usize * num_q + qh) * head_dim;
            for k in 0..total {
                if !visible[k] {
                    continue;
                }
                let w = (scores[k] - max_score).exp();
                denom += w;
                let vb = k * stride + (num_q + num_kv + kvh) * head_dim;
                for c in 0..head_dim {
                    out[ob + c] += w * qkv[vb + c].to_f32();
                }
            }
            if denom > 0.0 {
                let inv = 1.0 / denom;
                for c in 0..head_dim {
                    let mut v = out[ob + c] * inv;
                    if let Some((gbuf, gstride, per_head)) = gates {
                        let gch = if per_head { qh } else { qh * head_dim + c };
                        v *= sigmoid_f32(gbuf[qt as usize * gstride + gch].to_f32());
                    }
                    out[ob + c] = v;
                }
            }
        }
    }
    out
}

fn dequant_paged_ref_from_gpu(
    kv_bytes: &[u8],
    bf16_sinks: Option<&[bf16]>,
    q_prepared: &[bf16],
    layout: PageBlockedHeadMajorLayout,
    num_q_heads: usize,
    prefix_len: u32,
    suffix_len: u32,
    selected_blocks: Option<(&[i32], u32)>,
    trie: Option<&[GpuTrieNode]>,
    sinks: Option<&[bf16]>,
    gate: Option<(&[bf16], usize, bool)>,
) -> Vec<f32> {
    let head_dim = layout.head_dim as usize;
    let num_kv = layout.num_kv_heads as usize;
    let gqa = num_q_heads / num_kv;
    let off = layout.unified_page_offsets();
    let tpp = off.tokens_per_page as usize;
    let kc_bt = layout.k_code_bytes_per_token();
    let vc_bt = layout.v_code_bytes_per_token();
    let ks_bt = layout.k_scale_bytes_per_token();
    let vs_bt = layout.v_scale_bytes_per_token();
    let max_pages = layout.max_pages_per_head as usize;
    let page_bytes = crate::backends::common::kernel::kv_page_layout::SPARSE_PAGE_BYTES;
    let scale_factor = 1.0 / (head_dim as f32).sqrt();

    let e4m3_to_f32 = |b: u8| -> f32 {
        crate::safetensors_ollama::cpu_e4m3_to_f32(b)
    };
    let fp4_to_f32 = |n: u8| -> f32 {
        crate::safetensors_ollama::cpu_fp4_to_f32(n & 0xFu8)
    };

    let read_kv = |kvh: usize, tok: usize, is_val: bool, out: &mut [f32]| {
        if let Some(sb) = bf16_sinks
            && tok < 4
        {
            let base = ((kvh * 4 + tok) * 2 + usize::from(is_val)) * head_dim;
            for d in 0..head_dim {
                out[d] = sb[base + d].to_f32();
            }
            return;
        }
        let page = tok / tpp;
        let tip = tok % tpp;
        let pbase = (kvh * max_pages + page) * page_bytes;
        let (coff, soff, cbt, sbt) = if is_val {
            (off.v_code_off, off.v_scale_off, vc_bt, vs_bt)
        } else {
            (off.k_code_off, off.k_scale_off, kc_bt, ks_bt)
        };
        let codes = &kv_bytes[pbase + coff + tip * cbt..pbase + coff + (tip + 1) * cbt];
        let scales = &kv_bytes[pbase + soff + tip * sbt..pbase + soff + (tip + 1) * sbt];
        match layout.format {
            KVQuantFormat::Nvfp4 | KVQuantFormat::Nvfp4Wht => {
                for g in 0..(head_dim / 16) {
                    let s = e4m3_to_f32(scales[g]);
                    for j in 0..8 {
                        let byte = codes[g * 8 + j];
                        out[g * 16 + j * 2] = fp4_to_f32(byte & 0xF) * s;
                        out[g * 16 + j * 2 + 1] = fp4_to_f32(byte >> 4) * s;
                    }
                }
            },
            KVQuantFormat::Bf16 => {
                for d in 0..head_dim {
                    out[d] = bf16::from_le_bytes([codes[d * 2], codes[d * 2 + 1]]).to_f32();
                }
            },
            KVQuantFormat::Int8Wht => {
                let s = bf16::from_le_bytes([scales[0], scales[1]]).to_f32();
                for d in 0..head_dim {
                    out[d] = (codes[d] as i8) as f32 * s;
                }
            },
            KVQuantFormat::AsymmetricWht {
                k_bits,
                v_bits,
            } => {
                let bits = if is_val { v_bits } else { k_bits };
                if !is_val {
                    let s = bf16::from_le_bytes([scales[0], scales[1]]).to_f32();
                    for d in 0..head_dim {
                        out[d] = (codes[d] as i8) as f32 * s;
                    }
                } else {
                    let s = bf16::from_le_bytes([scales[0], scales[1]]).to_f32();
                    let z = bf16::from_le_bytes([scales[2], scales[3]]).to_f32();
                    if bits == 4 {
                        for d in 0..(head_dim / 2) {
                            let b = codes[d];
                            out[d * 2] = (b & 0xF) as f32 * s + z;
                            out[d * 2 + 1] = (b >> 4) as f32 * s + z;
                        }
                    } else {
                        for grp in 0..(head_dim / 8) {
                            let p = (codes[grp * 3] as u32)
                                | ((codes[grp * 3 + 1] as u32) << 8)
                                | ((codes[grp * 3 + 2] as u32) << 16);
                            for j in 0..8 {
                                out[grp * 8 + j] = ((p >> (j * 3)) & 7) as f32 * s + z;
                            }
                        }
                    }
                }
            },
        }
    };

    let signs = |d: usize| -> f32 {
        if (crate::backends::common::gpu_types::kv_layout::ROTATION_SIGN_BITS[d / 32 % 8] >> (d % 32)) & 1 != 0 {
            -1.0
        } else {
            1.0
        }
    };
    let total_kv = (prefix_len + suffix_len) as usize;
    let mut k_buf = vec![0.0f32; head_dim];
    let mut v_buf = vec![0.0f32; head_dim];
    let mut out = vec![0.0f32; suffix_len as usize * num_q_heads * head_dim];
    let mut key_list = Vec::with_capacity(total_kv);

    for qh in 0..num_q_heads {
        let kvh = qh / gqa;
        for qt in 0..suffix_len as usize {
            let out_base = (qt * num_q_heads + qh) * head_dim;
            if let Some(nodes) = trie
                && nodes[qt].trie_start == u32::MAX
            {
                continue;
            }
            let q_row = &q_prepared[(qh * suffix_len as usize + qt) * head_dim..(qh * suffix_len as usize + qt + 1) * head_dim];
            key_list.clear();
            if let Some((sel, bpq)) = selected_blocks {
                let num_full_blocks = prefix_len / QSA_BLOCK_TOKENS;
                for b in 0..bpq as usize {
                    let blk = sel[qt * bpq as usize + b];
                    if blk >= 0 && (blk as u32) < num_full_blocks {
                        let base = blk as usize * QSA_BLOCK_TOKENS as usize;
                        for j in 0..QSA_BLOCK_TOKENS as usize {
                            key_list.push(base + j);
                        }
                    }
                }
                let tail_start = (num_full_blocks * QSA_BLOCK_TOKENS) as usize;
                for k in tail_start..prefix_len as usize {
                    key_list.push(k);
                }
            } else {
                for k in 0..prefix_len as usize {
                    key_list.push(k);
                }
            }
            for k_rel in 0..suffix_len as usize {
                let vis = if let Some(nodes) = trie {
                    let node = nodes[k_rel];
                    node.trie_start != u32::MAX && (qt as u32) >= node.trie_start && (qt as u32) <= node.trie_end
                } else {
                    k_rel <= qt
                };
                if vis {
                    key_list.push(prefix_len as usize + k_rel);
                }
            }

            let mut scores = Vec::with_capacity(key_list.len());
            let mut max_s = f32::NEG_INFINITY;
            for &kt in &key_list {
                read_kv(kvh, kt, false, &mut k_buf);
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_row[d].to_f32() * k_buf[d];
                }
                let s = dot * scale_factor;
                max_s = max_s.max(s);
                scores.push(s);
            }
            if let Some(sv) = sinks {
                max_s = max_s.max(sv[qh].to_f32());
            }
            let mut denom = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];
            for (idx, &kt) in key_list.iter().enumerate() {
                let w = (scores[idx] - max_s).exp();
                denom += w;
                if w >= 1e-4 {
                    read_kv(kvh, kt, true, &mut v_buf);
                    for d in 0..head_dim {
                        acc[d] += w * v_buf[d];
                    }
                }
            }
            if let Some(sv) = sinks {
                denom += (sv[qh].to_f32() - max_s).exp();
            }
            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            for d in 0..head_dim {
                acc[d] *= inv;
            }
            if layout.format.uses_wht() {
                let mut step = 1usize;
                while step < head_dim {
                    let mut i = 0usize;
                    while i < head_dim {
                        for j in 0..step {
                            let a = acc[i + j];
                            let b = acc[i + j + step];
                            acc[i + j] = a + b;
                            acc[i + j + step] = a - b;
                        }
                        i += step * 2;
                    }
                    step *= 2;
                }
                let wht_scale = 1.0 / (head_dim as f32).sqrt();
                for d in 0..head_dim {
                    acc[d] = acc[d] * wht_scale * signs(d);
                }
            }
            for d in 0..head_dim {
                let mut val = acc[d];
                if let Some((g_buf, g_stride, per_head)) = gate {
                    let g_ch = if per_head { qh } else { qh * head_dim + d };
                    let g = g_buf[qt * g_stride + g_ch].to_f32();
                    val *= 1.0 / (1.0 + (-g).exp());
                }
                out[out_base + d] = val;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_paged_v2_case(
    metal: &<Metal as Backend>::Context,
    format: KVQuantFormat,
    head_dim: u32,
    num_kv_heads: u32,
    num_q_heads: u32,
    prefix_len: u32,
    suffix_len: u32,
    selected_blocks: Option<(&[i32], u32)>,
    trie: Option<&[GpuTrieNode]>,
    has_sinks: bool,
    has_gate: bool,
    per_head_gate: bool,
    splits: u32,
    seed: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = prefix_len + suffix_len;
    let stride = (num_q_heads + 2 * num_kv_heads) * head_dim;
    let mut rng = SmallRng::seed_from_u64(seed);
    let qkv: Vec<bf16> = (0..(total * stride) as usize)
        .map(|_| bf16::from_f32(rng.random_range(-0.45..0.45)))
        .collect();
    let sinks_vec = has_sinks.then(|| {
        (0..num_q_heads).map(|_| bf16::from_f32(rng.random_range(-0.5..0.5))).collect::<Vec<_>>()
    });
    let gate_stride = if per_head_gate {
        num_q_heads as usize
    } else {
        (num_q_heads * head_dim) as usize
    };
    let gates_vec = has_gate.then(|| {
        (0..(suffix_len as usize * gate_stride))
            .map(|_| bf16::from_f32(rng.random_range(-1.5..1.5)))
            .collect::<Vec<_>>()
    });

    let tpp = PageBlockedHeadMajorLayout::new(head_dim, num_kv_heads, 1, format, None)
        .unified_page_offsets()
        .tokens_per_page;
    let max_pages = total.div_ceil(tpp).max(1);
    let layout = PageBlockedHeadMajorLayout::new(head_dim, num_kv_heads, max_pages, format, None);
    let config = PagedAttentionConfig {
        layout,
        num_q_heads,
        data_type: DataType::BF16,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        has_sinks,
    };
    let spec = PagedPrepareSpec {
        has_bf16_sinks: format.uses_bf16_sinks(),
        has_k_mean: format.uses_k_mean(),
        has_gate,
        per_head_gate: has_gate && per_head_gate,
        ..Default::default()
    };
    let attn = PagedAttentionMetal::new_with_prepare_spec(metal, config, spec).unwrap();
    let mut kv_pages = create_buffer::<Metal, u8>(metal, layout.total_buffer_bytes());
    let mut bf16_sinks = format
        .uses_bf16_sinks()
        .then(|| create_buffer_with_data::<Metal, bf16>(metal, &vec![bf16::ZERO; layout.bf16_sink_buffer_bytes() / 2]));
    let mut k_mean = format
        .uses_k_mean()
        .then(|| create_buffer_with_data::<Metal, f32>(metal, &vec![0.0f32; layout.k_mean_buffer_bytes() / 4]));
    let mut q_out = create_buffer::<Metal, bf16>(metal, (num_q_heads * suffix_len * head_dim) as usize);
    let s_buf = create_buffer_with_data::<Metal, bf16>(metal, &qkv[(prefix_len * stride) as usize..]);
    let t_buf = trie.map(|n| create_buffer_with_data::<Metal, u32>(metal, bytemuck::cast_slice(n)));
    let b_buf = selected_blocks.map(|(b, _)| create_buffer_with_data::<Metal, i32>(metal, b));
    let sinks_buf = sinks_vec.as_ref().map(|s| create_buffer_with_data::<Metal, bf16>(metal, s));
    let gate_buf = gates_vec.as_ref().map(|g| create_buffer_with_data::<Metal, bf16>(metal, g));

    let mut cmd = metal.create_command_buffer(None, None).unwrap();
    let kv_stride = 2 * num_kv_heads * head_dim;
    let p_kv_buf = (prefix_len > 0).then(|| {
        let p_kv: Vec<bf16> = (0..prefix_len as usize)
            .flat_map(|t| {
                let start = t * stride as usize + (num_q_heads * head_dim) as usize;
                qkv[start..start + kv_stride as usize].iter().copied()
            })
            .collect();
        create_buffer_with_data::<Metal, bf16>(metal, &p_kv)
    });
    let p_qkvg_buf = (prefix_len > 0 && format.uses_k_mean() && prefix_len >= 64 && trie.is_none())
        .then(|| create_buffer_with_data::<Metal, bf16>(metal, &qkv[..(prefix_len * stride) as usize]));
    if let Some(p_buf) = &p_kv_buf {
        if let Some(qkvg_prefix) = &p_qkvg_buf {
            attn.encode_k_mean_compute(
                qkvg_prefix,
                k_mean.as_mut().unwrap(),
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                QKVNormParams::default(),
                None,
                None,
                None,
                stride,
                prefix_len,
                &mut cmd,
            );
        }
        attn.encode_prepare_v2(
            p_buf,
            None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
            Some(&mut kv_pages),
            bf16_sinks.as_mut(),
            k_mean.as_ref(),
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
            kv_stride,
            prefix_len,
            true,
            false,
            &mut cmd,
        );
    }
    attn.encode_prepare_v2(
        &s_buf,
        Some(&mut q_out),
        Some(&mut kv_pages),
        bf16_sinks.as_mut(),
        k_mean.as_ref(),
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None,
        t_buf.as_ref(),
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        QKVNormParams::default(),
        None,
        None,
        None,
        prefix_len,
        stride,
        suffix_len,
        true,
        true,
        &mut cmd,
    );
    let out = attn
        .encode(
            &q_out,
            &kv_pages,
            bf16_sinks.as_ref(),
            b_buf.as_ref().zip(selected_blocks.map(|(_, bpq)| bpq)),
            t_buf.as_ref(),
            sinks_buf.as_ref(),
            gate_buf.as_ref(),
            has_gate.then_some(gate_stride as u32),
            prefix_len,
            suffix_len,
            Some(splits),
            &mut cmd,
        )
        .unwrap();
    let mut rb = create_buffer::<Metal, bf16>(metal, (suffix_len * num_q_heads * head_dim) as usize);
    cmd.encode_copy(&out, &mut rb);
    submit_command_buffer(cmd);
    let gpu: Vec<f32> = buffer_to_vec::<Metal, bf16>(metal, &rb).iter().map(|v| v.to_f32()).collect();
    let kv_bytes = buffer_to_vec::<Metal, u8>(metal, &kv_pages);
    let q_prep = buffer_to_vec::<Metal, bf16>(metal, &q_out);
    let sink_prep = bf16_sinks.as_ref().map(|b| buffer_to_vec::<Metal, bf16>(metal, b));
    let quant_ref = dequant_paged_ref_from_gpu(
        &kv_bytes,
        sink_prep.as_deref(),
        &q_prep,
        layout,
        num_q_heads as usize,
        prefix_len,
        suffix_len,
        selected_blocks,
        trie,
        sinks_vec.as_deref(),
        gates_vec.as_deref().map(|g| (g, gate_stride, per_head_gate)),
    );
    let expected = fp32_attention_ref(
        &qkv,
        stride as usize,
        head_dim as usize,
        num_q_heads as usize,
        num_kv_heads as usize,
        prefix_len,
        suffix_len,
        selected_blocks,
        trie,
        sinks_vec.as_deref(),
        gates_vec.as_deref().map(|g| (g, gate_stride, per_head_gate)),
    );
    (gpu, quant_ref, expected)
}

#[uzu_test]
fn gate2_paged_v2_comprehensive_parity() {
    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let k8v4 = KVQuantFormat::AsymmetricWht {
        k_bits: 8,
        v_bits: 4,
    };
    let k8v3 = KVQuantFormat::AsymmetricWht {
        k_bits: 8,
        v_bits: 3,
    };
    let formats = [
        (k8v4, 0.992f32, "K8V4"),
        (k8v3, 0.965f32, "K8V3"),
        (KVQuantFormat::Nvfp4Wht, 0.996f32, "Nvfp4Wht"),
    ];

    let mut failed: Vec<String> = Vec::new();
    let mut min_fp32 = [1.0f32; 3];
    let mut min_qref = [1.0f32; 3];
    for (f_idx, (format, min_cos, name)) in formats.iter().copied().enumerate() {
        for head_dim in [128u32, 256u32] {
            let num_kv = 2u32;
            let num_q = if head_dim == 128 { 8 } else { 16 };
            for (batch, prefix, splits, has_sinks, has_gate, per_head) in [
                (1u32, 64u32, 1u32, !format.uses_k_mean(), true, head_dim == 128),
                (1, 64, 4, !format.uses_k_mean(), true, head_dim == 128),
                (4, 32, 1, false, true, false),
                (16, 32, 1, !format.uses_k_mean(), false, false),
                (64, 16, 1, !format.uses_k_mean(), true, head_dim == 128),
                (128, 8, 1, false, true, false),
                (2048, 0, 1, false, false, false),
            ] {
                let (gpu, qref, expected) = run_paged_v2_case(
                    &metal,
                    format,
                    head_dim,
                    num_kv,
                    num_q,
                    prefix,
                    batch,
                    None,
                    None,
                    has_sinks,
                    has_gate,
                    per_head,
                    splits,
                    100 + batch as u64 + head_dim as u64,
                );
                assert!(
                    gpu.iter().all(|v| v.is_finite()),
                    "NaN/Inf in {name} D={head_dim} B={batch} prefix={prefix} splits={splits}"
                );
                let cos_q = cosine_sim_f32(&qref, &gpu);
                let cos_f = cosine_sim_f32(&expected, &gpu);
                min_qref[f_idx] = min_qref[f_idx].min(cos_q);
                min_fp32[f_idx] = min_fp32[f_idx].min(cos_f);
                if cos_q < 0.9995 {
                    failed.push(format!("GPU-vs-qref dense {name} D={head_dim} B={batch} splits={splits} cos={cos_q:.6} < 0.9995"));
                }
                if cos_f < min_cos {
                    failed.push(format!("FP32 dense {name} D={head_dim} B={batch} splits={splits} cos={cos_f:.6} < {min_cos}"));
                }
            }
        }
    }

    // 2. QSA sparse sweep with prefix_len % 4 in {0, 1, 2, 3}.
    for (f_idx, (format, min_cos, name)) in formats.iter().copied().enumerate() {
        for rem in 0..4u32 {
            let prefix = 64u32 + rem;
            let suffix = 4u32;
            let bpq = 8u32;
            let selected: Vec<i32> = (0..suffix)
                .flat_map(|_| [0, 1, 4, 7, 10, 12, 15, -1])
                .collect();
            let (gpu, qref, expected) = run_paged_v2_case(
                &metal,
                format,
                256,
                2,
                16,
                prefix,
                suffix,
                Some((&selected, bpq)),
                None,
                !format.uses_k_mean(),
                true,
                false,
                4,
                500 + rem as u64,
            );
            assert!(gpu.iter().all(|v| v.is_finite()), "NaN/Inf in sparse {name} prefix={prefix}");
            let cos_q = cosine_sim_f32(&qref, &gpu);
            let cos_f = cosine_sim_f32(&expected, &gpu);
            min_qref[f_idx] = min_qref[f_idx].min(cos_q);
            min_fp32[f_idx] = min_fp32[f_idx].min(cos_f);
            if cos_q < 0.9995 {
                failed.push(format!("GPU-vs-qref sparse {name} prefix={prefix} cos={cos_q:.6} < 0.9995"));
            }
            if cos_f < min_cos {
                failed.push(format!("FP32 sparse {name} prefix={prefix} cos={cos_f:.6} < {min_cos}"));
            }
        }
    }

    // 3. Branching trie with padding rows (trie_start == u32::MAX).
    let trie_nodes = vec![
        GpuTrieNode {
            trie_start: 0,
            trie_end: 4,
            height: 0,
            parent: -1,
        },
        GpuTrieNode {
            trie_start: 1,
            trie_end: 2,
            height: 1,
            parent: 0,
        },
        GpuTrieNode {
            trie_start: 2,
            trie_end: 2,
            height: 2,
            parent: 1,
        },
        GpuTrieNode {
            trie_start: u32::MAX,
            trie_end: u32::MAX,
            height: 0,
            parent: -1,
        },
        GpuTrieNode {
            trie_start: 4,
            trie_end: 4,
            height: 1,
            parent: 0,
        },
    ];
    for (f_idx, (format, min_cos, name)) in formats.iter().copied().enumerate() {
        for head_dim in [128u32, 256u32] {
            let num_q = if head_dim == 128 { 8 } else { 16 };
            for splits in [1u32, 4u32] {
                let (gpu, qref, expected) = run_paged_v2_case(
                    &metal,
                    format,
                    head_dim,
                    2,
                    num_q,
                    16,
                    trie_nodes.len() as u32,
                    None,
                    Some(&trie_nodes),
                    !format.uses_k_mean(),
                    true,
                    head_dim == 128,
                    splits,
                    700 + splits as u64 + head_dim as u64,
                );
                assert!(gpu.iter().all(|v| v.is_finite()), "NaN/Inf in trie {name} D={head_dim} splits={splits}");
                // Verify padding row (index 3) is exact zero!
                let row_len = (num_q * head_dim) as usize;
                assert!(
                    gpu[3 * row_len..4 * row_len].iter().all(|&v| v == 0.0),
                    "trie padding row must be zero for {name} D={head_dim} splits={splits}"
                );
                let cos_q = cosine_sim_f32(&qref, &gpu);
                let cos_f = cosine_sim_f32(&expected, &gpu);
                min_qref[f_idx] = min_qref[f_idx].min(cos_q);
                min_fp32[f_idx] = min_fp32[f_idx].min(cos_f);
                if cos_q < 0.9995 {
                    failed.push(format!("GPU-vs-qref trie {name} D={head_dim} splits={splits} cos={cos_q:.6} < 0.9995"));
                }
                if cos_f < min_cos {
                    failed.push(format!("FP32 trie {name} D={head_dim} splits={splits} cos={cos_f:.6} < {min_cos}"));
                }
            }
        }
    }
    eprintln!(
        "gate2_paged_v2 min cosine vs quant-CPU: K8V4={:.6} K8V3={:.6} Nvfp4Wht={:.6}",
        min_qref[0], min_qref[1], min_qref[2]
    );
    eprintln!(
        "gate2_paged_v2 min cosine vs FP32:      K8V4={:.6} K8V3={:.6} Nvfp4Wht={:.6} (failures={})",
        min_fp32[0], min_fp32[1], min_fp32[2], failed.len()
    );
    assert!(failed.is_empty(), "gate2_paged_v2 failures:\n{}", failed.join("\n"));

    // 4. Non-contiguous encode_accept compaction end-to-end attention parity.
    {
        let head_dim = 256u32;
        let num_kv = 2u32;
        let num_q = 8u32;
        let prefix = 8u32;
        let suffix = 6u32;
        let accepted = [0u32, 2, 5];
        let stride = (num_q + 2 * num_kv) * head_dim;
        let kv_stride = 2 * num_kv * head_dim;
        let mut rng = SmallRng::seed_from_u64(909);
        let qkv: Vec<bf16> = (0..((prefix + suffix + 1) * stride) as usize)
            .map(|_| bf16::from_f32(rng.random_range(-0.4..0.4)))
            .collect();
        let layout = PageBlockedHeadMajorLayout::new(head_dim, num_kv, 1, k8v4, None);
        let config = PagedAttentionConfig {
            layout,
            num_q_heads: num_q,
            data_type: DataType::BF16,
            is_causal: true,
            sliding_window_size: None,
            scale: None,
            has_sinks: false,
        };
        let attn = PagedAttentionMetal::new(&metal, config).unwrap();
        let mut kv_pages = create_buffer::<Metal, u8>(&metal, layout.total_buffer_bytes());
        let p_kv: Vec<bf16> = (0..prefix as usize)
            .flat_map(|t| {
                let s = t * stride as usize + (num_q * head_dim) as usize;
                qkv[s..s + kv_stride as usize].iter().copied()
            })
            .collect();
        let p_buf = create_buffer_with_data::<Metal, bf16>(&metal, &p_kv);
        let s_buf = create_buffer_with_data::<Metal, bf16>(&metal, &qkv[(prefix * stride) as usize..((prefix + suffix) * stride) as usize]);
        let next_buf = create_buffer_with_data::<Metal, bf16>(&metal, &qkv[((prefix + suffix) * stride) as usize..]);
        let mut q_dummy = create_buffer::<Metal, bf16>(&metal, (num_q * suffix * head_dim) as usize);
        let mut q_next = create_buffer::<Metal, bf16>(&metal, (num_q * head_dim) as usize);
        let copies = [
            KVCacheCopy {
                source: prefix + 2,
                destination: prefix + 1,
            },
            KVCacheCopy {
                source: prefix + 5,
                destination: prefix + 2,
            },
        ];
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        attn.encode_prepare_v2(&p_buf, None::<&mut <Metal as Backend>::GlobalGpuBuffer>, Some(&mut kv_pages), None::<&mut <Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, QKVNormParams::default(), None, None, None, 0, kv_stride, prefix, true, false, &mut cmd);
        attn.encode_prepare_v2(&s_buf, Some(&mut q_dummy), Some(&mut kv_pages), None::<&mut <Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, QKVNormParams::default(), None, None, None, prefix, stride, suffix, true, true, &mut cmd);
        attn.encode_kv_update_v2(&mut kv_pages, None::<&mut <Metal as Backend>::GlobalGpuBuffer>, &copies, &mut cmd);
        let new_prefix = prefix + accepted.len() as u32;
        attn.encode_prepare_v2(&next_buf, Some(&mut q_next), Some(&mut kv_pages), None::<&mut <Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, QKVNormParams::default(), None, None, None, new_prefix, stride, 1, true, true, &mut cmd);
        let out = attn.encode(&q_next, &kv_pages, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<(&<Metal as Backend>::GlobalGpuBuffer, u32)>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None, new_prefix, 1, Some(1), &mut cmd).unwrap();
        let mut rb = create_buffer::<Metal, bf16>(&metal, (num_q * head_dim) as usize);
        cmd.encode_copy(&out, &mut rb);
        submit_command_buffer(cmd);
        let got: Vec<f32> = buffer_to_vec::<Metal, bf16>(&metal, &rb).iter().map(|v| v.to_f32()).collect();

        // Compacted sequence: [0..prefix, prefix+0, prefix+2, prefix+5, prefix+suffix]
        let mut compacted = Vec::with_capacity(((new_prefix + 1) * stride) as usize);
        compacted.extend_from_slice(&qkv[..(prefix * stride) as usize]);
        for &idx in &accepted {
            let s = ((prefix + idx) * stride) as usize;
            compacted.extend_from_slice(&qkv[s..s + stride as usize]);
        }
        let s = ((prefix + suffix) * stride) as usize;
        compacted.extend_from_slice(&qkv[s..s + stride as usize]);
        let expected = fp32_attention_ref(&compacted, stride as usize, head_dim as usize, num_q as usize, num_kv as usize, new_prefix, 1, None, None, None, None);
        let cos = cosine_sim_f32(&expected, &got);
        assert!(cos >= 0.992, "compacted accept [0,2,5] parity cos={cos:.6} < 0.992");
    }
}

#[uzu_test]
fn diagnose_k8v4_self_consistency() {
    let metal = crate::tests::util::shared_metal_context();
    let k8v4 = KVQuantFormat::AsymmetricWht {
        k_bits: 8,
        v_bits: 4,
    };
    let head_dim = 256u32;
    let num_kv = 2u32;
    let num_q = 16u32;
    let prefix = 74u32; // matches gate6b pp49 + token 25
    let suffix = 8u32;
    let total = prefix + suffix;
    let stride = (num_q + 2 * num_kv) * head_dim;
    let kv_stride = 2 * num_kv * head_dim;
    let mut rng = SmallRng::seed_from_u64(2525);
    let qkv: Vec<bf16> = (0..(total * stride) as usize)
        .map(|_| bf16::from_f32(rng.random_range(-0.4..0.4)))
        .collect();
    let layout = PageBlockedHeadMajorLayout::new(head_dim, num_kv, 1, k8v4, None);
    let config = PagedAttentionConfig {
        layout,
        num_q_heads: num_q,
        data_type: DataType::BF16,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        has_sinks: false,
    };
    let attn = PagedAttentionMetal::new(&metal, config).unwrap();
    let p_kv: Vec<bf16> = (0..prefix as usize)
        .flat_map(|t| {
            let s = t * stride as usize + (num_q * head_dim) as usize;
            qkv[s..s + kv_stride as usize].iter().copied()
        })
        .collect();
    let p_buf = create_buffer_with_data::<Metal, bf16>(&metal, &p_kv);

    let read_out = |metal: &crate::backends::metal::context::MetalContext,
                    attn: &PagedAttentionMetal,
                    kv_pages: &<Metal as Backend>::GlobalGpuBuffer,
                    q_buf: &<Metal as Backend>::GlobalGpuBuffer,
                    trie: Option<&<Metal as Backend>::GlobalGpuBuffer>,
                    pfx: u32,
                    sfx: u32,
                    splits: u32|
     -> Vec<f32> {
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        let out = attn
            .encode(
                q_buf,
                kv_pages,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<(&<Metal as Backend>::GlobalGpuBuffer, u32)>,
                trie,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None,
                pfx,
                sfx,
                Some(splits),
                &mut cmd,
            )
            .unwrap();
        let mut rb = create_buffer::<Metal, bf16>(metal, (sfx * num_q * head_dim) as usize);
        cmd.encode_copy(&out, &mut rb);
        submit_command_buffer(cmd);
        buffer_to_vec::<Metal, bf16>(metal, &rb).iter().map(|v| v.to_f32()).collect()
    };

    // A: sequential B=1 decode for suffix tokens 0..8
    let zero_page = vec![0u8; layout.total_buffer_bytes()];
    let mut kv_b1 = create_buffer_with_data::<Metal, u8>(&metal, &zero_page);
    let mut out_b1 = Vec::with_capacity((suffix * num_q * head_dim) as usize);
    {
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        attn.encode_prepare_v2(&p_buf, None::<&mut <Metal as Backend>::GlobalGpuBuffer>, Some(&mut kv_b1), None::<&mut <Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, QKVNormParams::default(), None, None, None, 0, kv_stride, prefix, true, false, &mut cmd);
        submit_command_buffer(cmd);
    }
    for i in 0..suffix {
        let row_slice = &qkv[((prefix + i) * stride) as usize..((prefix + i + 1) * stride) as usize];
        let s_buf = create_buffer_with_data::<Metal, bf16>(&metal, row_slice);
        let mut q_buf = create_buffer::<Metal, bf16>(&metal, (num_q * head_dim) as usize);
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        attn.encode_prepare_v2(&s_buf, Some(&mut q_buf), Some(&mut kv_b1), None::<&mut <Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, QKVNormParams::default(), None, None, None, prefix + i, stride, 1, true, true, &mut cmd);
        submit_command_buffer(cmd);
        out_b1.extend(read_out(&metal, &attn, &kv_b1, &q_buf, None, prefix + i, 1, 1));
    }

    // B: batched B=8 linear verify (splits=1 and splits=4)
    let mut kv_b8 = create_buffer_with_data::<Metal, u8>(&metal, &zero_page);
    let s_buf = create_buffer_with_data::<Metal, bf16>(&metal, &qkv[(prefix * stride) as usize..]);
    let mut q_b8 = create_buffer::<Metal, bf16>(&metal, (suffix * num_q * head_dim) as usize);
    {
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        attn.encode_prepare_v2(&p_buf, None::<&mut <Metal as Backend>::GlobalGpuBuffer>, Some(&mut kv_b8), None::<&mut <Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, QKVNormParams::default(), None, None, None, 0, kv_stride, prefix, true, false, &mut cmd);
        attn.encode_prepare_v2(&s_buf, Some(&mut q_b8), Some(&mut kv_b8), None::<&mut <Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, QKVNormParams::default(), None, None, None, prefix, stride, suffix, true, true, &mut cmd);
        submit_command_buffer(cmd);
    }
    let out_b8_s1 = read_out(&metal, &attn, &kv_b8, &q_b8, None, prefix, suffix, 1);
    let out_b8_s4 = read_out(&metal, &attn, &kv_b8, &q_b8, None, prefix, suffix, 4);

    // C: batched B=8 linear trie (prepare_trie + trie attend)
    let trie_nodes: Vec<GpuTrieNode> = (0..suffix)
        .map(|i| GpuTrieNode {
            parent: if i == 0 { -1 } else { (i - 1) as i32 },
            trie_start: i,
            trie_end: suffix - 1,
            height: i,
        })
        .collect();
    let trie_buf = create_buffer_with_data::<Metal, u32>(&metal, bytemuck::cast_slice(&trie_nodes));
    let mut kv_trie = create_buffer_with_data::<Metal, u8>(&metal, &zero_page);
    let mut q_trie = create_buffer::<Metal, bf16>(&metal, (suffix * num_q * head_dim) as usize);
    {
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        attn.encode_prepare_v2(&p_buf, None::<&mut <Metal as Backend>::GlobalGpuBuffer>, Some(&mut kv_trie), None::<&mut <Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, QKVNormParams::default(), None, None, None, 0, kv_stride, prefix, true, false, &mut cmd);
        attn.encode_prepare_v2(&s_buf, Some(&mut q_trie), Some(&mut kv_trie), None::<&mut <Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None, Some(&trie_buf), None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, None::<&<Metal as Backend>::GlobalGpuBuffer>, QKVNormParams::default(), None, None, None, prefix, stride, suffix, true, true, &mut cmd);
        submit_command_buffer(cmd);
    }
    let out_trie_s1 = read_out(&metal, &attn, &kv_trie, &q_trie, Some(&trie_buf), prefix, suffix, 1);

    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let kv_b1_bytes = buffer_to_vec::<Metal, u8>(&metal, &kv_b1);
    let kv_b8_bytes = buffer_to_vec::<Metal, u8>(&metal, &kv_b8);
    let kv_trie_bytes = buffer_to_vec::<Metal, u8>(&metal, &kv_trie);
    let kv_diff_b1_b8 = kv_b1_bytes.iter().zip(&kv_b8_bytes).filter(|(a, b)| a != b).count();
    let kv_diff_b8_trie = kv_b8_bytes.iter().zip(&kv_trie_bytes).filter(|(a, b)| a != b).count();
    let d_b1_b8_s1 = max_abs(&out_b1, &out_b8_s1);
    let d_b8_s1_s4 = max_abs(&out_b8_s1, &out_b8_s4);
    let d_b8_trie = max_abs(&out_b8_s1, &out_trie_s1);
    let c_b1_b8 = cosine_sim_f32(&out_b1, &out_b8_s1);
    eprintln!(
        "[diag_k8v4] kv_byte_diff(b1,b8)={kv_diff_b1_b8} kv_byte_diff(b8,trie)={kv_diff_b8_trie} \
         max_abs(b1,b8_s1)={d_b1_b8_s1:.6e} (cos={c_b1_b8:.7}) max_abs(b8_s1,b8_s4)={d_b8_s1_s4:.6e} max_abs(b8_s1,trie_s1)={d_b8_trie:.6e}"
    );
    assert_eq!(kv_diff_b1_b8, 0, "K8V4 KV bytes differ between B=1 and B=8");
    assert_eq!(kv_diff_b8_trie, 0, "K8V4 KV bytes differ between linear and trie");
    assert!(d_b1_b8_s1 <= 5e-4, "K8V4 B=1 vs B=8 s=1 output differs: {d_b1_b8_s1}");
    assert!(d_b8_trie == 0.0, "K8V4 linear vs trie output differs: {d_b8_trie}");
}

#[uzu_test]
fn gate2_paged_v2_boundary_layer_k8v4() {
    let metal = crate::tests::util::shared_metal_context();
    let cfg = AttentionKernelConfig {
        head_dim: 256,
        num_groups: 2,
        num_kv_heads: 2,
        num_q_heads: 16,
        max_context_length: Some(4096),
        has_sinks: false,
        gate_row_stride: None,
        per_head_gate: false,
        is_kv_cache_ring: false,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        data_type: DataType::BF16,
        sparse_compression_ratio: None,
    };
    let mut kernel = AttentionMetalKernel::new_with_kv_layout_selection(&metal, &cfg, false, "paged_nvfp4").unwrap();
    assert_eq!(kernel.paged_kv_layout().unwrap().format, KVQuantFormat::Nvfp4Wht);
    // SAFETY: test runs serially.
    unsafe {
        std::env::set_var("UZU_KV_LAYOUT", "paged_nvfp4");
        std::env::remove_var("UZU_PAGED_NVFP4_BOUNDARY_K8V4");
    }
    kernel.protect_paged_boundary_k8v4(&metal).unwrap();
    let protected = kernel.paged_kv_layout().unwrap();
    assert_eq!(
        protected.format,
        KVQuantFormat::AsymmetricWht {
            k_bits: 8,
            v_bits: 4
        },
        "boundary layer must downgrade to K8V4"
    );
    assert!(!protected.format.uses_bf16_sinks(), "K8V4 boundary layer must not allocate bf16_sinks");
    assert!(!protected.format.uses_k_mean(), "K8V4 boundary layer must not allocate k_mean");
    unsafe {
        std::env::remove_var("UZU_KV_LAYOUT");
    }
}

/// Real-weight `S=2048` prefill benchmark and 3-needle long-context retrieval harness.
///
/// Select target via `UZU_NEEDLE_TARGET=prefill|lfm3_64k|lfm3_128k|qwen4_64k|qwen4_256k`.
/// Skips when `UZU_NEEDLE_TARGET` is unset or manifests are absent.
#[uzu_test]
fn real_weights_paged_v2_prefill_and_needles() {
    use std::{path::Path, time::Instant};

    const LFM3_MANIFEST: &str = "/Users/Shared/ollama/manifests/registry.ollama.ai/library/lfm3/1.7b-mxfp8";
    const QWEN4_MANIFEST: &str = "/Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-nvfp4";

    let Ok(target) = std::env::var("UZU_NEEDLE_TARGET") else {
        eprintln!("[paged_v2_bench] SKIP: set UZU_NEEDLE_TARGET=prefill|lfm3_64k|lfm3_128k|qwen4_64k|qwen4_256k");
        return;
    };
    let manifest = if target.starts_with("lfm3") {
        LFM3_MANIFEST
    } else {
        QWEN4_MANIFEST
    };
    if !Path::new(manifest).exists() {
        eprintln!("[paged_v2_bench] SKIP: manifest not found: {manifest}");
        return;
    }

    let _guard = crate::tests::util::GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let layout_env = std::env::var("UZU_KV_LAYOUT").unwrap_or_else(|_| "int8_wht".to_string());
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");

    runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let model = engine.load_language_model(Path::new(manifest)).await.expect("load model");
        let tokenizer = model.tokenizer();

        let make_greedy = || crate::engine::language_model::stream::LanguageModelStreamOptions {
            sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
            timestamps: None,
            grammar: None,
            max_thinking_tokens: if target.starts_with("lfm3") { None } else { Some(0) },
            anchor_c0_tokens: None,
        };

        if target == "prefill" {
            let lfm3 = engine.load_language_model(Path::new(LFM3_MANIFEST)).await.expect("load lfm3");
            for (name, m) in [("qwen4", &model), ("lfm3", &lfm3)] {
                // Deterministic 2048-token code-like prompt.
                let chunk = "fn process_item(idx: usize, val: f32) -> f32 { let scaled = val * 1.25 + (idx as f32) * 0.01; if scaled > 10.0 { scaled - 3.5 } else { scaled + 0.5 } }\n";
                let mut text = String::new();
                while text.len() < 24_000 {
                    text.push_str(chunk);
                }
                let mut ids: Vec<u64> = m
                    .tokenizer()
                    .encode(text.as_str(), false)
                    .expect("encode prefill prompt")
                    .get_ids()
                    .iter()
                    .map(|&id| u64::from(id))
                    .collect();
                ids.truncate(2048);
                assert_eq!(ids.len(), 2048, "prefill prompt must have 2048 tokens");

                // 1 warmup + 2 timed runs.
                let mut times_ms = Vec::new();
                for run in 0..3 {
                    let mut state = m.create_empty_state(Some(4096), 42).expect("prefill state");
                    let mut stream = m
                        .stream(
                            &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&ids)],
                            &mut state,
                            make_greedy(),
                        )
                        .expect("prefill stream");
                    let t0 = Instant::now();
                    let tok = stream.generate().await.expect("prefill first token");
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    assert!(tok.is_some());
                    stream.close().await.expect("close prefill stream");
                    if run > 0 {
                        times_ms.push(ms);
                    }
                }
                let mean_ms = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
                let tok_s = 2048.0 / (mean_ms / 1000.0);
                let wired_gib = engine.current_memory_usage().unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
                eprintln!(
                    "[prefill_2048] layout={layout_env} model={name} runs_ms={times_ms:.2?} mean_ms={mean_ms:.2}ms tok_s={tok_s:.1} wired={wired_gib:.2}GiB"
                );
            }
            return;
        }

        let (ctx_tokens, is_qwen4) = match target.as_str() {
            "lfm3_64k" => (65_536usize, false),
            "lfm3_128k" => (131_072usize, false),
            "qwen4_64k" => (65_536usize, true),
            "qwen4_256k" => (262_144usize, true),
            other => panic!("unknown UZU_NEEDLE_TARGET={other}"),
        };
        let needles = [
            ("ALPHA", "7391-QUARTZ-4820"),
            ("BRAVO", "2914-COBALT-8653"),
            ("CHARLIE", "5082-AMBER-1947"),
        ];
        // Pure non-numeric prose filler (no stray numbers/codes) so small models cleanly retrieve the 3 needles.
        let sentences = [
            "The morning fog drifted slowly across the quiet harbor while wooden fishing boats swayed gently beside the weathered pier.\n",
            "Bakers stacked warm loaves of sourdough bread along oak shelves beneath brass lamps glowing softly through the cool dawn.\n",
            "A violinist tuned her instrument inside the stone courtyard as pigeons gathered near the fountain beneath tall cypress trees.\n",
            "Gardeners trimmed rosemary hedges along gravel paths winding past cedar greenhouses filled with blooming ferns and herbs.\n",
            "Librarians sorted antique atlases by river basin and placed linen bookmarks carefully between fragile parchment maps.\n",
            "Sailors coiled hemp rope beside canvas sails folded neatly on the wide teak deck under pale silver clouds.\n",
            "Potters shaped damp clay bowls on spinning wheels while afternoon sunlight warmed the dusty windows of the workshop.\n",
            "Hikers paused beside a clear mountain creek to sip herbal tea and admire bright wildflowers swaying in the breeze.\n",
        ];
        let mut body_text = String::with_capacity(ctx_tokens * 6);
        let mut rec = 0usize;
        let header = if is_qwen4 {
            "<|im_start|>user\nPlease read the following story carefully. Inside the story are three secret passcodes for ALPHA, BRAVO, and CHARLIE. Memorize them exactly.\n\n"
        } else {
            "<|startoftext|><|im_start|>user\nPlease read the following story carefully. Inside the story are three secret passcodes for ALPHA, BRAVO, and CHARLIE. Memorize them exactly.\n\n"
        };
        let footer = "\n\nQuestion: State the exact secret passcode for ALPHA, the exact secret passcode for BRAVO, and the exact secret passcode for CHARLIE. Reply concisely as:\nALPHA: <passcode>\nBRAVO: <passcode>\nCHARLIE: <passcode><|im_end|>\n<|im_start|>assistant\n";
        let header_ids: Vec<u64> = tokenizer.encode(header, false).expect("encode header").get_ids().iter().map(|&id| u64::from(id)).collect();
        let footer_ids: Vec<u64> = tokenizer.encode(footer, false).expect("encode footer").get_ids().iter().map(|&id| u64::from(id)).collect();
        let needle_ids: Vec<Vec<u64>> = needles
            .iter()
            .map(|(label, code)| {
                let s = format!("\nImportant note: The secret passcode for {label} is {code}.\n");
                tokenizer.encode(s.as_str(), false).expect("encode needle").get_ids().iter().map(|&id| u64::from(id)).collect()
            })
            .collect();

        let mut block_ids: Vec<u64> = Vec::with_capacity(ctx_tokens);
        let reserved = header_ids.len() + footer_ids.len() + needle_ids.iter().map(Vec::len).sum::<usize>();
        let body_len = ctx_tokens.saturating_sub(reserved);
        while block_ids.len() < body_len {
            body_text.push_str(sentences[rec % sentences.len()]);
            rec += 1;
            if rec % 256 == 0 || body_text.len() >= 16_384 {
                let ids = tokenizer.encode(body_text.as_str(), false).expect("encode body chunk");
                for &id in ids.get_ids() {
                    block_ids.push(u64::from(id));
                    if block_ids.len() >= body_len {
                        break;
                    }
                }
                body_text.clear();
            }
        }
        if !body_text.is_empty() && block_ids.len() < body_len {
            let ids = tokenizer.encode(body_text.as_str(), false).expect("encode body tail");
            for &id in ids.get_ids() {
                block_ids.push(u64::from(id));
                if block_ids.len() >= body_len {
                    break;
                }
            }
        }

        let pos0 = (body_len * 15) / 100;
        let pos1 = (body_len * 50) / 100;
        let pos2 = (body_len * 85) / 100;
        let mut prompt_ids = Vec::with_capacity(ctx_tokens + 64);
        prompt_ids.extend_from_slice(&header_ids);
        prompt_ids.extend_from_slice(&block_ids[..pos0]);
        prompt_ids.extend_from_slice(&needle_ids[0]);
        prompt_ids.extend_from_slice(&block_ids[pos0..pos1]);
        prompt_ids.extend_from_slice(&needle_ids[1]);
        prompt_ids.extend_from_slice(&block_ids[pos1..pos2]);
        prompt_ids.extend_from_slice(&needle_ids[2]);
        prompt_ids.extend_from_slice(&block_ids[pos2..]);
        prompt_ids.extend_from_slice(&footer_ids);

        let max_ctx = (prompt_ids.len() + 512) as u32;
        let mut state = model.create_empty_state(Some(max_ctx), 42).expect("needle state");
        let mut stream = model
            .stream(
                &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&prompt_ids)],
                &mut state,
                make_greedy(),
            )
            .expect("needle stream");
        let t_pre = Instant::now();
        let mut out_ids = Vec::new();
        if let Some(tok) = stream.generate().await.expect("needle first token") {
            out_ids.push(tok as u32);
        }
        let prefill_s = t_pre.elapsed().as_secs_f64();
        let t_dec = Instant::now();
        for _ in 0..95 {
            match stream.generate().await.expect("needle decode token") {
                Some(tok) => out_ids.push(tok as u32),
                None => break,
            }
        }
        let decode_s = t_dec.elapsed().as_secs_f64();
        let wired_gib = engine.current_memory_usage().unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
        stream.close().await.expect("close needle stream");

        let reply = tokenizer.decode(&out_ids, true).unwrap_or_default();
        let hits = needles.iter().filter(|(_, code)| reply.contains(code)).count();
        let hit_flags: Vec<bool> = needles.iter().map(|(_, code)| reply.contains(code)).collect();
        eprintln!(
            "[needle] layout={layout_env} target={target} prompt_tok={} prefill={prefill_s:.2}s ({:.1} tok/s) decode_tok={} decode={decode_s:.2}s wired={wired_gib:.2}GiB recall={hits}/3 flags={hit_flags:?} reply={:?}",
            prompt_ids.len(),
            prompt_ids.len() as f64 / prefill_s.max(1e-6),
            out_ids.len(),
            reply.replace('\n', "\\n"),
        );
    });
}

#[uzu_test]
fn paged_bf16_matches_fp32_ref() {
    let metal = block_on(<Metal as Backend>::Context::new()).expect("metal context");
    for &(head_dim, num_kv, num_q, prefix, suffix, splits) in &[
        (128u32, 2u32, 8u32, 64u32, 1u32, 1u32),
        (128, 2, 8, 96, 1, 2),
        (128, 2, 8, 64, 64, 1),
        (256, 2, 16, 64, 1, 1),
        (256, 2, 16, 96, 1, 2),
        (256, 2, 16, 64, 64, 1),
    ] {
        let (gpu, fp32_ref, _) = run_paged_v2_case(
            &metal,
            KVQuantFormat::Bf16,
            head_dim,
            num_kv,
            num_q,
            prefix,
            suffix,
            None,
            None,
            false,
            false,
            false,
            splits,
            0xBF16_2027,
        );
        let max_err = gpu.iter().zip(&fp32_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let cos = cosine_sim_f32(&gpu, &fp32_ref);
        assert!(
            max_err < 1e-2 && cos > 0.9999,
            "paged_bf16 D={head_dim} p={prefix} s={suffix} splits={splits}: max_err={max_err:.6} cos={cos:.6}"
        );
    }
}
