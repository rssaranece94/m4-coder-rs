use futures::executor::block_on;
use half::{bf16, f16};
use rand::{RngExt, SeedableRng, rngs::SmallRng, seq::SliceRandom};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBufferEncoding, Context, Kernels,
            gpu_types::{kv_layout, rope::RoPEKind, trie::TrieNode as GpuTrieNode},
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, AttentionPrepareKernel,
                attention::KeyBlocks, indexer::IndexerKernel,
            },
        },
        metal::{
            Metal,
            kernel::{
                AttentionBlockScoreMetalKernel, RadixTopKSmallMetalKernel, attention::AttentionMetalKernel,
                indexer::IndexerMetalKernel,
            },
        },
    },
    data_type::DataType,
    encodable_block::mixer::attention::{KVCache, KVCacheState},
    tests::{
        assert::{assert_eq_float, assert_parity},
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, submit_command_buffer},
    },
};

#[uzu_test]
fn attention_selects_paged_kv_by_head_dimension() {
    use crate::backends::common::kernel::kv_page_layout::KVQuantFormat;

    let mut config = AttentionKernelConfig {
        head_dim: 256,
        num_groups: 8,
        num_kv_heads: 8,
        num_q_heads: 8,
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
    let k8v4 = KVQuantFormat::AsymmetricWht {
        k_bits: 8,
        v_bits: 4,
    };
    assert_eq!(AttentionMetalKernel::select_paged_format_for(&config, "auto").unwrap(), Some(k8v4));
    assert_eq!(AttentionMetalKernel::select_paged_format_for(&config, "paged").unwrap(), Some(k8v4));
    assert_eq!(
        AttentionMetalKernel::select_paged_format_for(&config, "paged_nvfp4").unwrap(),
        Some(KVQuantFormat::Nvfp4Wht)
    );
    assert_eq!(
        AttentionMetalKernel::select_paged_format_for(&config, "paged_nvfp4_all").unwrap(),
        Some(KVQuantFormat::Nvfp4Wht)
    );
    assert_eq!(AttentionMetalKernel::select_paged_format_for(&config, "int8_wht").unwrap(), None);

    config.head_dim = 128;
    // LFM3 (D=128) stays on non-paged int8_wht under `auto` and `paged_nvfp4`; explicit modes still opt in.
    assert_eq!(AttentionMetalKernel::select_paged_format_for(&config, "auto").unwrap(), None);
    assert_eq!(AttentionMetalKernel::select_paged_format_for(&config, "paged").unwrap(), Some(k8v4));
    assert_eq!(AttentionMetalKernel::select_paged_format_for(&config, "paged_nvfp4").unwrap(), None);
    assert_eq!(
        AttentionMetalKernel::select_paged_format_for(&config, "paged_nvfp4_all").unwrap(),
        Some(KVQuantFormat::Nvfp4Wht)
    );
    assert_eq!(AttentionMetalKernel::select_paged_format_for(&config, "int8_wht").unwrap(), None);

    // SWA / ring layers must always stay on dense rings regardless of selection.
    let mut ring_config = config;
    ring_config.is_kv_cache_ring = true;
    for sel in ["auto", "paged", "paged_nvfp4", "paged_nvfp4_all", "int8_wht"] {
        assert_eq!(AttentionMetalKernel::select_paged_format_for(&ring_config, sel).unwrap(), None);
    }
    let mut swa_config = config;
    swa_config.sliding_window_size = Some(256);
    for sel in ["auto", "paged", "paged_nvfp4", "paged_nvfp4_all", "int8_wht"] {
        assert_eq!(AttentionMetalKernel::select_paged_format_for(&swa_config, sel).unwrap(), None);
    }

    // `auto` gracefully skips unsupported head dimensions.
    let mut other_dim = config;
    other_dim.head_dim = 64;
    assert_eq!(AttentionMetalKernel::select_paged_format_for(&other_dim, "auto").unwrap(), None);
    assert!(AttentionMetalKernel::select_paged_format_for(&other_dim, "paged").is_err());

    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let kernel = AttentionMetalKernel::new_with_mxu(&metal, &config, false).unwrap();
    assert!(kernel.paged_kv_layout().is_none(), "unset UZU_KV_LAYOUT must default to non-paged int8_wht");
    let kernel = AttentionMetalKernel::new_with_kv_layout_selection(&metal, &config, false, "auto").unwrap();
    assert!(kernel.paged_kv_layout().is_none(), "auto must keep D=128 on int8_wht");
    let mut d256 = config;
    d256.head_dim = 256;
    let kernel = AttentionMetalKernel::new_with_kv_layout_selection(&metal, &d256, false, "auto").unwrap();
    assert_eq!(kernel.paged_kv_layout().unwrap().format, k8v4);
    config.head_dim = 256;
    let kernel = AttentionMetalKernel::new_with_mxu(&metal, &config, false).unwrap();
    assert!(kernel.paged_kv_layout().is_none(), "unset UZU_KV_LAYOUT must default to non-paged int8_wht");
    let kernel = AttentionMetalKernel::new_with_kv_layout_selection(&metal, &config, false, "auto").unwrap();
    assert_eq!(kernel.paged_kv_layout().unwrap().format, k8v4);
    // max_pages must include ATTENTION_SUFFIX_CAPACITY so writes at context == max_context never overflow.
    let layout = kernel.paged_kv_layout().unwrap();
    let expected_pages = (4096u32 + crate::encodable_block::mixer::attention::ATTENTION_SUFFIX_CAPACITY)
        .div_ceil(layout.unified_page_offsets().tokens_per_page);
    assert_eq!(layout.max_pages_per_head, expected_pages);
}

#[uzu_test]
fn paged_recommended_splits_scales_with_kv_len_and_rows() {
    use crate::backends::metal::kernel::attention::paged::PagedAttentionMetal;

    // Apple M4 Pro: 20 GPU cores.
    let cores = 20;

    // Qwen4 dense decode (2 KV heads, GQA=8, B=1 -> base_tgs=2, TARGET_TG_PER_CORE=4, min_keys_per_split=64).
    assert_eq!(PagedAttentionMetal::recommended_splits_v2(cores, 2, 8, 1, 0, false), 1);
    assert_eq!(PagedAttentionMetal::recommended_splits_v2(cores, 2, 8, 1, 128, false), 2);
    assert_eq!(PagedAttentionMetal::recommended_splits_v2(cores, 2, 8, 1, 256, false), 4);
    assert_eq!(PagedAttentionMetal::recommended_splits_v2(cores, 2, 8, 1, 4096, false), 40);

    // Qwen4 wide verify (2 KV heads, GQA=8, B=24 -> base_tgs=48 < 80, long dense targets 160 -> 4 splits).
    assert_eq!(PagedAttentionMetal::recommended_splits_v2(cores, 2, 8, 24, 16_384, false), 4);
    // Qwen4 prefill (B=256 -> base_tgs saturates GPU) stays at 1 split.
    assert_eq!(PagedAttentionMetal::recommended_splits_v2(cores, 2, 8, 256, 16_384, true), 1);

    // LFM3 global decode (4 KV heads, GQA=4, B=1 -> q_tiles=1, base_tgs=4).
    assert_eq!(PagedAttentionMetal::recommended_splits_v2(cores, 4, 4, 1, 128, false), 2);
    assert_eq!(PagedAttentionMetal::recommended_splits_v2(cores, 4, 4, 1, 4096, false), 20);
    // LFM3 prefill (B=256 -> base_tgs=512 >= 80) stays at 1 split!
    assert_eq!(PagedAttentionMetal::recommended_splits_v2(cores, 4, 4, 256, 8192, false), 1);
}

#[uzu_test]
fn paged_attention_accepts_trie_input() {
    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    for head_dim in [128u32, 256] {
        let config = AttentionKernelConfig {
            head_dim,
            num_groups: 2,
            num_kv_heads: 2,
            num_q_heads: 8,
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
        let kernel = AttentionMetalKernel::new_with_kv_layout_selection(&metal, &config, false, "paged").unwrap();
        let layout = kernel.paged_kv_layout().expect("paged selection enables paged KV");
        let suffix = 4u32;
        let trie_nodes: Vec<GpuTrieNode> = bytemuck::cast_slice::<[u32; 4], GpuTrieNode>(&[
            [0, 3, 0, u32::MAX],
            [1, 1, 1, 0],
            [2, 3, 1, 0],
            [3, 3, 2, 2],
        ])
        .to_vec();
        let q: Vec<bf16> = (0..(config.num_q_heads * suffix * head_dim)).map(|i| bf16::from_f32((i as f32 * 0.03).sin())).collect();
        let q = create_buffer_with_data::<Metal, bf16>(&metal, &q);
        let q_scales = create_buffer::<Metal, bf16>(&metal, (config.num_q_heads * suffix) as usize);
        let kv_pages = create_buffer::<Metal, u8>(&metal, layout.total_buffer_bytes());
        let dummy = create_buffer::<Metal, u8>(&metal, 1);
        let trie = create_buffer_with_data::<Metal, u32>(&metal, bytemuck::cast_slice(&trie_nodes));
        let mut command = metal.create_command_buffer(None, None).unwrap();
        let out = kernel
            .encode(
                AttentionInput {
                    query_codes: &q,
                    query_scales: &q_scales,
                    k_codes: &kv_pages,
                    k_scales: &dummy,
                    v_codes: &dummy,
                    v_scales: &dummy,
                },
                AttentionArguments {
                    suffix_length: suffix,
                    trie: Some(&trie),
                    key_blocks: None::<KeyBlocks<&<Metal as Backend>::GlobalGpuBuffer>>,
                    sinks: None,
                    cache: KVCacheState::new(0, None),
                    gate: None::<&<Metal as Backend>::GlobalGpuBuffer>,
                },
                &mut command,
            )
            .expect("paged v2 must accept branching trie input");
        let mut readback = create_buffer::<Metal, bf16>(&metal, (suffix * config.num_q_heads * head_dim) as usize);
        command.encode_copy(&out, &mut readback);
        submit_command_buffer(command);
        let host = buffer_to_vec::<Metal, bf16>(&metal, &readback);
        assert!(host.iter().all(|v| v.to_f32().is_finite()), "trie output must be finite");
    }
}

#[uzu_test]
fn paged_attention_gqa_v2_lfm3_gqa4_odd_batch_and_trie() {
    use crate::backends::{
        common::kernel::kv_page_layout::{KVQuantFormat, PageBlockedHeadMajorLayout, PagedAttentionConfig},
        metal::kernel::attention::paged::PagedAttentionMetal,
    };

    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let head_dim = 128u32;
    let num_kv_heads = 2u32;
    let gqa_factor = 4u32;
    let num_q_heads = num_kv_heads * gqa_factor;
    let format = KVQuantFormat::AsymmetricWht {
        k_bits: 8,
        v_bits: 4,
    };
    let layout = PageBlockedHeadMajorLayout::new(head_dim, num_kv_heads, 1, format, None);
    let config = PagedAttentionConfig {
        layout,
        num_q_heads,
        data_type: DataType::BF16,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        has_sinks: false,
    };
    let attn = PagedAttentionMetal::new(&metal, config).unwrap();
    let stride = (num_q_heads + 2 * num_kv_heads) * head_dim;
    let prefix = 6u32;
    let mut rng = SmallRng::seed_from_u64(314);

    // Odd batches B=1 and B=3 (exercises half-TG guard on LFM3 gqa_factor=4!).
    for suffix in [1u32, 3u32] {
        let total = prefix + suffix;
        let qkv: Vec<bf16> = (0..(total * stride)).map(|_| bf16::from_f32(rng.random_range(-0.5..0.5))).collect();
        let trie_nodes: Option<Vec<GpuTrieNode>> = (suffix == 3).then(|| {
            // Root 0 -> branch 1, branch 2 (1 and 2 must NOT attend to each other!).
            vec![
                GpuTrieNode {
                    trie_start: 0,
                    trie_end: 2,
                    height: 0,
                    parent: -1,
                },
                GpuTrieNode {
                    trie_start: 1,
                    trie_end: 1,
                    height: 1,
                    parent: 0,
                },
                GpuTrieNode {
                    trie_start: 2,
                    trie_end: 2,
                    height: 1,
                    parent: 0,
                },
            ]
        });

        let mut kv_pages = create_buffer::<Metal, u8>(&metal, layout.total_buffer_bytes());
        let mut q_buf = create_buffer::<Metal, bf16>(&metal, (num_q_heads * suffix * head_dim) as usize);
        let kv_stride = 2 * num_kv_heads * head_dim;
        let p_kv: Vec<bf16> = (0..prefix as usize)
            .flat_map(|t| {
                let start = t * stride as usize + (num_q_heads * head_dim) as usize;
                qkv[start..start + kv_stride as usize].iter().copied()
            })
            .collect();
        let p_buf = create_buffer_with_data::<Metal, bf16>(&metal, &p_kv);
        let s_buf = create_buffer_with_data::<Metal, bf16>(&metal, &qkv[(prefix * stride) as usize..]);
        let t_buf = trie_nodes.as_ref().map(|n| create_buffer_with_data::<Metal, u32>(&metal, bytemuck::cast_slice(n)));

        // Compute FP32 reference with exact trie visibility.
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut expected = vec![0.0f32; (suffix * num_q_heads * head_dim) as usize];
        for qt in 0..suffix {
            for qh in 0..num_q_heads {
                let kvh = qh / gqa_factor;
                let qb = ((prefix + qt) * stride + qh * head_dim) as usize;
                let qv: Vec<f32> = qkv[qb..qb + head_dim as usize].iter().map(|v| v.to_f32()).collect();
                let mut scores = Vec::with_capacity(total as usize);
                for k in 0..total {
                    let vis = if k < prefix {
                        true
                    } else if let Some(nodes) = &trie_nodes {
                        let nd = nodes[(k - prefix) as usize];
                        qt >= nd.trie_start && qt <= nd.trie_end
                    } else {
                        (k - prefix) <= qt
                    };
                    if !vis {
                        scores.push(f32::NEG_INFINITY);
                    } else {
                        let kb = (k * stride + (num_q_heads + kvh) * head_dim) as usize;
                        let dot: f32 = qv.iter().zip(&qkv[kb..kb + head_dim as usize]).map(|(&a, b)| a * b.to_f32()).sum();
                        scores.push(dot * scale);
                    }
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let den: f32 = ex.iter().sum();
                let ob = ((qt * num_q_heads + qh) * head_dim) as usize;
                for (k, &w) in ex.iter().enumerate() {
                    let p = w / den;
                    if p == 0.0 {
                        continue;
                    }
                    let vb = k * stride as usize + ((num_q_heads + num_kv_heads + kvh) * head_dim) as usize;
                    for c in 0..head_dim as usize {
                        expected[ob + c] += p * qkv[vb + c].to_f32();
                    }
                }
            }
        }

        for splits in [1u32, 4u32] {
            let mut cmd = metal.create_command_buffer(None, None).unwrap();
            attn.encode_prepare_v2(
                &p_buf,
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
                Default::default(),
                None,
                None,
                None,
                0,
                kv_stride,
                prefix,
                true,
                false,
                &mut cmd,
            );
            attn.encode_prepare_v2(
                &s_buf,
                Some(&mut q_buf),
                Some(&mut kv_pages),
                None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None,
                t_buf.as_ref(),
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                Default::default(),
                None,
                None,
                None,
                prefix,
                stride,
                suffix,
                true,
                true,
                &mut cmd,
            );
            let out = attn
                .encode(
                    &q_buf,
                    &kv_pages,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<(&<Metal as Backend>::GlobalGpuBuffer, u32)>,
                    t_buf.as_ref(),
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None,
                    prefix,
                    suffix,
                    Some(splits),
                    &mut cmd,
                )
                .unwrap();
            let mut rb = create_buffer::<Metal, bf16>(&metal, expected.len());
            cmd.encode_copy(&out, &mut rb);
            submit_command_buffer(cmd);
            let got: Vec<f32> = buffer_to_vec::<Metal, bf16>(&metal, &rb).iter().map(|v| v.to_f32()).collect();
            let cos = cosine_sim(&expected, &got);
            assert!(
                cos > 0.99,
                "LFM3 gqa4 parity cos={cos} <= 0.99 suffix={suffix} splits={splits} trie={}",
                t_buf.is_some()
            );
        }
    }
}

const COMPRESSION_RATIO: usize = 4;

type AttentionShape = (usize, usize, usize, usize, usize, bool);

pub(super) fn fill_attention(
    count: usize,
    phase: f32,
) -> Vec<bf16> {
    (0..count).map(|i| bf16::from_f32(((i as f32) * 0.017 + phase).sin() * 0.5)).collect()
}

fn path_tokens(
    nodes: &[GpuTrieNode],
    prefix: u32,
    ratio: u32,
) -> Vec<i32> {
    let mut path = Vec::new();
    let mut path_token_indices = Vec::new();
    for (node, trie_node) in nodes.iter().enumerate() {
        path.truncate(trie_node.height as usize);
        path.push(node as u32);
        let length = (prefix + trie_node.height + 1) as i32;
        path_token_indices.extend((length - ratio as i32..length).map(|token| match token {
            token if token < 0 => -1,
            token if token < prefix as i32 => token,
            token => (prefix + path[token as usize - prefix as usize]) as i32,
        }));
    }
    path_token_indices
}

#[uzu_test]
fn attention_matches_cpu() {
    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    type Prepare = <<Metal as Backend>::Kernels as Kernels>::AttentionPrepareKernel;
    const NAN: u16 = bf16::NAN.to_bits();
    const DENORMAL: u16 = 1; // 1 / scale overflows to inf
    for (use_mxu, sparse) in [(false, false), (false, true), (true, false), (true, true)]
        .into_iter()
        .filter(|&(use_mxu, _)| !use_mxu || metal.supports_mxu)
    {
        // (query heads, suffix, prefix, trie, shared KV, unwritten scale bits)
        for (q_heads, suffix, prefix, use_trie, reader, poison) in [
            (8, 80, 16, false, false, NAN),
            (8, 24, 37, false, false, NAN),
            (8, 64, 0, true, false, NAN),
            (64, 80, 16, false, false, NAN),
            (24, 1, 1024, false, false, NAN),
            (16, 16, 1024, false, false, DENORMAL),
            (24, 80, 16, false, false, NAN),
            (24, 3, 16, true, true, NAN),
            (24, 8, 32, false, false, DENORMAL),
            (16, 3, 37, true, false, DENORMAL),
            (32, 1, 1024, false, false, NAN),
            (32, 1024, 24, false, false, bf16::MAX.to_bits()),
            (32, 3, 1024, true, false, bf16::INFINITY.to_bits()),
            (24, 8, 0, true, false, NAN),
            (24, 8, 4096, true, false, NAN),
            (24, 8, 32768, true, false, DENORMAL),
            (32, 8, 4097, true, false, NAN),
            (24, 63, 29, true, false, NAN),
            (24, 64, 0, true, false, NAN),
            (8, 80, 16384, false, false, NAN),
        ] {
            let (head_dim, kv_heads) = match q_heads {
                24 | 32 if sparse => (256, 2),
                8 => (64, 2),
                32 => (128, 2),
                64 => (512, 4),
                _ => (256, 4),
            };
            if sparse && head_dim != 256 {
                continue;
            }
            let trie: Vec<GpuTrieNode> = if use_trie && suffix == 8 {
                // (start, end, height, parent)
                bytemuck::cast_slice::<[u32; 4], GpuTrieNode>(&[
                    [0, 7, 0, u32::MAX],
                    [1, 3, 1, 0],
                    [2, 2, 2, 1],
                    [3, 3, 2, 1],
                    [4, 7, 1, 0],
                    [5, 6, 2, 4],
                    [6, 6, 3, 5],
                    [7, 7, 2, 4],
                ])
                .to_vec()
            } else {
                (0..suffix as u32)
                    .map(|index| GpuTrieNode {
                        trie_start: index,
                        trie_end: suffix as u32 - 1,
                        height: index,
                        parent: index as i32 - 1,
                    })
                    .collect()
            };
            let (shape, nodes) =
                ((head_dim, q_heads, kv_heads, suffix, prefix, true), use_trie.then_some(trie.as_slice()));
            let gate_stride = q_heads * head_dim + 17;
            let gates = matches!(prefix, 37 | 4096).then(|| fill_attention(suffix * gate_stride, 3.0));
            let config = AttentionKernelConfig {
                head_dim: head_dim as u32,
                num_groups: kv_heads as u32,
                num_kv_heads: kv_heads as u32,
                num_q_heads: q_heads as u32,
                max_context_length: None,
                has_sinks: false,
                gate_row_stride: gates.as_ref().map(|_| gate_stride as u32),
                per_head_gate: false,
                is_kv_cache_ring: false,
                is_causal: true,
                sliding_window_size: None,
                scale: Some(1.0 / (head_dim as f32).sqrt()),
                data_type: DataType::BF16,
                sparse_compression_ratio: sparse.then_some(COMPRESSION_RATIO as u32),
            };
            let gate = gates.as_ref().map(|data| create_buffer_with_data::<Metal, bf16>(&metal, data));
            let kernel = AttentionMetalKernel::new_with_mxu(&metal, &config, use_mxu).unwrap();
            let indexer =
                sparse.then(|| IndexerMetalKernel::new(&metal, 4, 128, COMPRESSION_RATIO as u32, use_mxu).unwrap());
            if sparse && !use_mxu && q_heads == 24 && suffix == 1 && prefix == 1024 {
                let codes =
                    create_buffer_with_data::<Metal, i8>(&metal, &[vec![1; 128], vec![-1; 128]].concat().repeat(6));
                let scales = create_buffer_with_data::<Metal, bf16>(&metal, &[bf16::ONE; 12]);
                let mut selected = create_buffer_with_data::<Metal, i32>(&metal, &[-123; 12]);
                let mut command = metal.create_command_buffer(None, None).unwrap();
                indexer
                    .as_ref()
                    .unwrap()
                    .select_blocks(
                        &codes,
                        &scales,
                        &codes,
                        &scales,
                        2,
                        16,
                        8,
                        4,
                        KeyBlocks {
                            query_blocks: &mut selected,
                            blocks_per_query: 2,
                        },
                        None::<&<Metal as Backend>::ConstantBuffer>,
                        &mut command,
                    )
                    .unwrap();
                submit_command_buffer(command);
                let mut selected = buffer_to_vec::<Metal, i32>(&metal, &selected);
                selected[..4].as_chunks_mut::<2>().0.iter_mut().for_each(|ids| ids.sort_unstable());
                assert_eq!(&selected[..4], &[0, 2, 1, 3]);
                assert_eq!(&selected[4..], &[-123; 8]);
            }
            let (queries, keys, values) = attention_inputs(shape);
            let stride = (q_heads + 2 * kv_heads) * head_dim;
            let mut rows = vec![bf16::ZERO; (prefix + suffix) * stride];
            for (row, (k, v)) in
                rows.chunks_mut(stride).zip(keys.chunks(kv_heads * head_dim).zip(values.chunks(kv_heads * head_dim)))
            {
                let (key_row, value_row) = row[q_heads * head_dim..].split_at_mut(kv_heads * head_dim);
                key_row.copy_from_slice(k);
                value_row.copy_from_slice(v);
            }
            for (index, query) in queries.chunks(head_dim).enumerate() {
                rows[(prefix + index % suffix) * stride + index / suffix * head_dim..][..head_dim]
                    .copy_from_slice(query);
            }
            let mut rng = SmallRng::seed_from_u64(7);
            let tail_start =
                |node: usize| (prefix + usize::from(!use_trie) * (node + 1)) / COMPRESSION_RATIO * COMPRESSION_RATIO;
            // q16 exercises dense parity with every block selected.
            let dropped = |node: usize, block: usize| q_heads != 16 && (block * 7 + node).is_multiple_of(5);
            let completes = |node: usize, a: usize| {
                (prefix + trie[a].height as usize + 1).is_multiple_of(COMPRESSION_RATIO)
                    && (trie[a].trie_start as usize..=trie[a].trie_end as usize).contains(&node)
            };
            let blocks_per_query = (prefix + suffix).div_ceil(COMPRESSION_RATIO);
            let block_list: Vec<i32> = (0..suffix * usize::from(sparse))
                .flat_map(|node| {
                    let complete = tail_start(node) / COMPRESSION_RATIO;
                    let mut row: Vec<i32> =
                        (0..complete).filter(|&block| !dropped(node, block)).map(|block| block as i32).collect();
                    row.extend((0..suffix).filter(|&a| use_trie && completes(node, a)).map(|a| (complete + a) as i32));
                    let invalid_block = complete + (0..suffix).find(|&a| use_trie && !completes(node, a)).unwrap_or(0);
                    row.extend(
                        (row.len()..blocks_per_query).map(|i| [kv_layout::NO_KEY_SLOT, invalid_block as i32][i % 2]),
                    );
                    row.shuffle(&mut rng);
                    row
                })
                .collect();
            let expected_token_indices = path_tokens(&trie, prefix as u32, COMPRESSION_RATIO as u32);
            let mut fill = metal.create_command_buffer(None, None).unwrap();
            let mut kv =
                KVCache::<Metal>::allocate_scratch(kernel.kv_layout(), (prefix + suffix).max(2048) as u32, &mut fill)
                    .unwrap();
            let pattern =
                create_buffer_with_data::<Metal, u16>(&metal, &vec![poison; kv.k_scales.size() / size_of::<bf16>()]);
            for buffer in [&mut kv.k_codes, &mut kv.v_codes] {
                fill.encode_fill(buffer.as_mut(), poison as u8);
            }
            for buffer in [&mut kv.k_scales, &mut kv.v_scales] {
                fill.encode_copy(&pattern, buffer.as_mut());
            }
            submit_command_buffer(fill);
            let mut step =
                |rows: &[bf16], prefix: usize, trie: Option<&[GpuTrieNode]>, append_kv: bool, attend: bool| {
                    let suffix = rows.len() / stride;
                    let query_rows = q_heads / kv_heads * suffix;
                    let prepare = Prepare::new(
                        &metal,
                        DataType::BF16,
                        head_dim as u32,
                        RoPEKind::None,
                        None,
                        kv_heads as u32,
                        kernel.kv_layout().backend_opaque_layout,
                        append_kv,
                        true,
                        false,
                        false,
                        false,
                        false,
                        0,
                        trie.is_some(),
                    )
                    .unwrap();
                    let mut query_codes = create_buffer::<Metal, i8>(&metal, kv_heads * query_rows * head_dim);
                    let mut query_scales = create_buffer::<Metal, bf16>(&metal, kv_heads * query_rows);
                    let mut command_buffer = metal.create_command_buffer(None, None).unwrap();
                    let trie = trie.map(|nodes| command_buffer.allocate_constant_from_slice(nodes).unwrap());
                    let key_blocks = (sparse && attend).then(|| {
                        let mut packed = block_list.clone();
                        packed.resize(suffix * (blocks_per_query + COMPRESSION_RATIO), i32::MIN);
                        let mut query_blocks = create_buffer_with_data::<Metal, i32>(&metal, &packed);
                        indexer.as_ref().unwrap().prepare_draft_blocks(
                            trie.as_ref(),
                            suffix as u32,
                            prefix as u32,
                            (&mut query_blocks).subrange_mut(suffix * blocks_per_query * size_of::<i32>()..),
                            &mut command_buffer,
                        );
                        query_blocks
                    });
                    let rows = create_buffer_with_data::<Metal, bf16>(&metal, rows);
                    prepare.encode(
                        &rows,
                        Some(&mut query_codes),
                        Some(&mut query_scales),
                        append_kv.then_some(kv.k_codes.as_mut()),
                        append_kv.then_some(kv.k_scales.as_mut()),
                        append_kv.then_some(kv.v_codes.as_mut()),
                        append_kv.then_some(kv.v_scales.as_mut()),
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                        Default::default(),
                        q_heads as u32,
                        None,
                        None,
                        None,
                        prefix as u32,
                        stride as u32,
                        suffix as u32,
                        query_rows as u32,
                        None,
                        trie.as_ref(),
                        None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                        &mut command_buffer,
                    );
                    if !attend {
                        submit_command_buffer(command_buffer);
                        return Vec::new();
                    }
                    let input = AttentionInput {
                        query_codes: &query_codes,
                        query_scales: &query_scales,
                        k_codes: kv.k_codes.as_ref(),
                        k_scales: kv.k_scales.as_ref(),
                        v_codes: kv.v_codes.as_ref(),
                        v_scales: kv.v_scales.as_ref(),
                    };
                    let arguments = AttentionArguments {
                        sinks: None,
                        suffix_length: suffix as u32,
                        trie: trie.as_ref(),
                        cache: KVCacheState::new(prefix as u32, None),
                        gate: gate.as_ref(),
                        key_blocks: key_blocks.as_ref().map(|query_blocks| KeyBlocks {
                            query_blocks,
                            blocks_per_query: blocks_per_query as u32,
                        }),
                    };
                    let pooled = kernel.encode(input, arguments, &mut command_buffer).unwrap();
                    let mut output = create_buffer::<Metal, bf16>(&metal, suffix * q_heads * head_dim);
                    command_buffer.encode_copy(&pooled, &mut output);
                    drop((pooled, trie));
                    submit_command_buffer(command_buffer);
                    if let Some(selected) = key_blocks {
                        let packed = buffer_to_vec::<Metal, i32>(&metal, &selected);
                        let members_start = suffix * blocks_per_query;
                        assert_eq!(&packed[..members_start], &block_list);
                        assert_eq!(&packed[members_start..], &expected_token_indices);
                    }
                    buffer_to_vec::<Metal, bf16>(&metal, &output)
                };
            if prefix > 0 {
                step(&rows[..prefix * stride], 0, None, true, false);
            }
            let mut actual = step(&rows[prefix * stride..], prefix, nodes, true, true);
            if reader {
                // The reader's own K/V rows are junk: appending them would change the output.
                rows[prefix * stride..].chunks_mut(stride).for_each(|row| row[q_heads * head_dim..].fill(bf16::ONE));
                actual = step(&rows[prefix * stride..], prefix, nodes, false, true);
            }
            let label = format!(
                "int8 attention mxu={use_mxu} sparse={sparse} q{q_heads} S{suffix} L{prefix} trie={use_trie} reader={reader}"
            );
            let mut expected = quantized_attention_reference(shape, nodes, &|node, key| {
                !sparse || key >= tail_start(node) || !dropped(node, key / COMPRESSION_RATIO)
            });
            if let Some(gates) = &gates {
                for (token, row) in expected.chunks_exact_mut(q_heads * head_dim).enumerate() {
                    for (channel, value) in row.iter_mut().enumerate() {
                        *value = bf16::from_f32(
                            value.to_f32() / (1.0 + (-gates[token * gate_stride + channel].to_f32()).exp()),
                        );
                    }
                }
            }
            assert_eq_float::<bf16>(
                &expected,
                &actual,
                if use_mxu {
                    1e-2
                } else {
                    5e-3
                },
                &label,
            );
        }
    }
}

fn attention_inputs(shape: AttentionShape) -> (Vec<bf16>, Vec<bf16>, Vec<bf16>) {
    let (dim, q_heads, kv_heads, suffix, prefix, _) = shape;
    let mut rng = SmallRng::seed_from_u64(42);
    let queries = (0..q_heads * suffix * dim).map(|_| bf16::from_f32(rng.random_range(-2.0..2.0))).collect();
    let keys = (0..(prefix + suffix) * kv_heads * dim).map(|_| bf16::from_f32(rng.random_range(-1.0..1.0))).collect();
    let values = (0..(prefix + suffix) * kv_heads * dim)
        .map(|i| bf16::from_f32(rng.random_range(-0.5..0.5) + 0.25 * (i % dim) as f32 / dim as f32))
        .collect();
    (queries, keys, values)
}

fn quantized_attention_reference(
    shape: AttentionShape,
    nodes: Option<&[GpuTrieNode]>,
    attended: &dyn Fn(usize, usize) -> bool,
) -> Vec<bf16> {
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
        row.iter_mut().for_each(|value| *value *= scale);
    }
    let (head_dim, q_heads, kv_heads, suffix, prefix, causal) = shape;
    let signs: Vec<f32> = (0..head_dim)
        .map(|channel| match kv_layout::ROTATION_SIGN_BITS[channel / 32 % 8] >> (channel % 32) & 1 {
            0 => 1.0,
            _ => -1.0,
        })
        .collect();
    let quantize = |input: &[bf16]| {
        let mut result = Vec::with_capacity(input.len());
        for row in input.chunks_exact(head_dim) {
            let mut rotated: Vec<f32> = row.iter().zip(&signs).map(|(value, sign)| value.to_f32() * sign).collect();
            hadamard_transform(&mut rotated);
            let maximum = rotated.iter().fold(0.0f32, |maximum, value| maximum.max(value.abs()));
            let scale = bf16::from_f32(match maximum {
                0.0 => 1.0,
                _ => maximum / 127.0,
            })
            .to_f32();
            result.extend(rotated.iter().map(|value| (value / scale).round_ties_even().clamp(-127.0, 127.0) * scale));
        }
        result
    };
    let (queries, keys, values) = attention_inputs(shape);
    let queries = quantize(&queries);
    let keys = quantize(&keys);
    let values = quantize(&values);
    let length = prefix + suffix;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut result = vec![0.0f32; suffix * q_heads * head_dim];
    for head in 0..q_heads {
        let kv_head = head / (q_heads / kv_heads);
        for token in 0..suffix {
            let query = &queries[(head * suffix + token) * head_dim..][..head_dim];
            let mut scores = vec![f32::NEG_INFINITY; length];
            for (key, score) in scores.iter_mut().enumerate() {
                if !attended(token, key) {
                    continue;
                }
                if causal && key >= prefix {
                    let visible = nodes.map_or(key - prefix <= token, |nodes| {
                        let ancestor = &nodes[key - prefix];
                        (ancestor.trie_start..=ancestor.trie_end).contains(&(token as u32))
                    });
                    if !visible {
                        continue;
                    }
                }
                let k = &keys[(key * kv_heads + kv_head) * head_dim..][..head_dim];
                *score = query.iter().zip(k).map(|(q, k)| q * k).sum::<f32>() * scale;
            }
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|score| (score - maximum).exp()).collect();
            let denominator: f32 = weights.iter().sum();
            let output = &mut result[(token * q_heads + head) * head_dim..][..head_dim];
            for (key, weight) in weights.iter().enumerate() {
                let v = &values[(key * kv_heads + kv_head) * head_dim..][..head_dim];
                for (sum, value) in output.iter_mut().zip(v) {
                    *sum += weight * value / denominator;
                }
            }
        }
    }
    for row in result.chunks_exact_mut(head_dim) {
        hadamard_transform(row);
        row.iter_mut().zip(&signs).for_each(|(value, sign)| *value *= sign);
    }
    result.into_iter().map(bf16::from_f32).collect()
}

#[uzu_test]
fn block_score_matches_cpu() {
    let (metal, mut rng) = (block_on(<Metal as Backend>::Context::new()).unwrap(), SmallRng::seed_from_u64(11));
    let ratio = COMPRESSION_RATIO as u32;
    for (suffix, chain, cached, open, first_row, row_count) in
        [(4u32, 1, 3u32, 3, 0, 4), (8, 0, 5, 1, 0, 8), (21, 1, 40, 3, 0, 21), (33, 1, 70, 2, 8, 17)]
    {
        let prefix = cached * ratio + open;
        let candidate_blocks =
            cached + chain * (0..suffix).filter(|n| (prefix + n + 1).is_multiple_of(ratio)).count() as u32;
        let (q, k) = ((0..4 * suffix * 128).map(|_| rng.random_range(-127..=127i8)), 64 + cached);
        let (q, k) = (q.collect::<Vec<_>>(), (0..k * 128).map(|_| rng.random_range(-127..=127i8)).collect::<Vec<_>>());
        let mut scales = |n: usize| (0..n).map(|_| bf16::from_f32(rng.random_range(0.001..0.02))).collect::<Vec<_>>();
        let (qs, ks) = (scales(4 * suffix as usize), scales(k.len() / 128));
        let mut expected = vec![f16::NEG_INFINITY; (row_count * candidate_blocks) as usize];
        for (row, candidate) in (0..row_count).flat_map(|row| (0..candidate_blocks).map(move |c| (row, c))) {
            if candidate < (prefix + first_row + row + 1) / ratio {
                let key = if candidate < cached {
                    64 + candidate
                } else {
                    (candidate + 1) * ratio - 1 - prefix
                } as usize;
                let relu_sum: f32 = (0..4)
                    .map(|head| {
                        let query = head * suffix as usize + (first_row + row) as usize;
                        let dot: i32 =
                            (0..128).map(|c| i32::from(q[query * 128 + c]) * i32::from(k[key * 128 + c])).sum();
                        (qs[query].to_f32() * dot as f32).max(0.0)
                    })
                    .sum();
                expected[(row * candidate_blocks + candidate) as usize] = f16::from_f32(relu_sum * ks[key].to_f32());
            }
        }
        let q = create_buffer_with_data::<Metal, i8>(&metal, &q);
        let qs = create_buffer_with_data::<Metal, bf16>(&metal, &qs);
        let k = create_buffer_with_data::<Metal, i8>(&metal, &k);
        let ks = create_buffer_with_data::<Metal, bf16>(&metal, &ks);
        for (mxu, group_rows, blocks_per_group) in [(false, 16, 32), (false, 32, 256), (true, 64, 32)] {
            if mxu && !metal.supports_mxu {
                continue;
            }
            let kernel = AttentionBlockScoreMetalKernel::new(&metal, 4, 128, mxu, ratio, false).unwrap();
            let mut scores = create_buffer::<Metal, f16>(&metal, expected.len());
            let mut command = metal.create_command_buffer(None, None).unwrap();
            kernel.encode(
                &q,
                &qs,
                &k,
                &ks,
                &mut scores,
                first_row,
                row_count,
                suffix,
                prefix,
                64,
                group_rows,
                blocks_per_group,
                candidate_blocks,
                None::<&<Metal as Backend>::ConstantBuffer>,
                &mut command,
            );
            submit_command_buffer(command);
            let clamp = |x: &f16| x.max(f16::from_f32(-6e4)); // assert_parity cannot compare inf, so -inf must match exactly
            let actual = buffer_to_vec::<Metal, f16>(&metal, &scores);
            assert_parity(
                "AttentionBlockScore",
                &expected.iter().map(clamp).collect::<Vec<_>>(),
                &actual.iter().map(clamp).collect::<Vec<_>>(),
                6e-4,
                0.0,
            );
        }
    }
}

#[uzu_test]
fn radix_top_k_small_half() {
    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let input = create_buffer_with_data::<Metal, f16>(
        &metal,
        &[f16::NEG_INFINITY, f16::MAX, f16::ONE, f16::NEG_ONE, f16::INFINITY, f16::from_f32(2.0)],
    );
    for (sorted, write_scores) in [(false, false), (false, true), (true, false), (true, true)] {
        let kernel = RadixTopKSmallMetalKernel::new(&metal, DataType::F16, sorted, write_scores, false, false).unwrap();
        let mut packed = create_buffer_with_data::<Metal, i32>(&metal, &[-123; 7]);
        let mut scores = create_buffer::<Metal, f32>(&metal, 3);
        let mut command_buffer = metal.create_command_buffer(None, None).unwrap();
        kernel.encode(
            &input,
            (&mut packed).subrange_mut(..3 * size_of::<i32>()),
            write_scores.then_some(&mut scores),
            1,
            6,
            3,
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            None::<&<Metal as Backend>::ScratchBuffer>,
            1,
            &mut command_buffer,
        );
        submit_command_buffer(command_buffer);
        let packed = buffer_to_vec::<Metal, i32>(&metal, &packed);
        assert_eq!(&packed[3..], &[-123; 4]);
        let mut ids = packed[..3].to_vec();
        ids.sort_unstable();
        assert_eq!(ids, [1, 4, 5]);
        if write_scores {
            let mut pairs: Vec<_> =
                packed[..3].iter().copied().zip(buffer_to_vec::<Metal, f32>(&metal, &scores)).collect();
            pairs.sort_by_key(|&(id, _)| id);
            assert_eq!(pairs, vec![(1, f16::MAX.to_f32()), (4, f32::INFINITY), (5, 2.0)]);
        }
    }
}

fn cpu_quant_dequant_int8(row: &[f32]) -> Vec<f32> {
    let abs_max = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let scale = bf16::from_f32(if abs_max > 0.0 {
        abs_max / 127.0
    } else {
        1.0
    })
    .to_f32();
    row.iter().map(|&v| (v / scale).round_ties_even().clamp(-127.0, 127.0) * scale).collect()
}

fn cpu_quant_dequant_asym_u(
    row: &[f32],
    bits: u8,
) -> Vec<f32> {
    let q_max = ((1u32 << bits) - 1) as f32;
    let v_min = row.iter().copied().fold(f32::INFINITY, f32::min);
    let v_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = v_max - v_min;
    let scale = bf16::from_f32(if range > 0.0 {
        range / q_max
    } else {
        1.0
    })
    .to_f32();
    let zero = bf16::from_f32(v_min).to_f32();
    row.iter().map(|&v| zero + scale * ((v - zero) / scale).round_ties_even().clamp(0.0, q_max)).collect()
}

fn cpu_quant_dequant_nvfp4_fixed6(row: &[f32]) -> Vec<f32> {
    use crate::backends::cpu::kernel::attention::paged::{e2m1_to_f32, e4m3_to_f32, float_to_e2m1, float_to_e4m3_scale};
    let mut out = vec![0.0f32; row.len()];
    for (g, chunk) in row.chunks_exact(16).enumerate() {
        let g_max = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if g_max < 1e-12 {
            continue;
        }
        let s = e4m3_to_f32(float_to_e4m3_scale(g_max / 6.0));
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        for (i, &v) in chunk.iter().enumerate() {
            out[g * 16 + i] = e2m1_to_f32(float_to_e2m1(v * inv)) * s;
        }
    }
    out
}

fn cpu_quant_dequant_nvfp4_four_over_six(row: &[f32]) -> Vec<f32> {
    use crate::backends::cpu::kernel::attention::paged::{e2m1_to_f32, e4m3_to_f32, float_to_e2m1, float_to_e4m3_scale};
    let mut out = vec![0.0f32; row.len()];
    for (g, chunk) in row.chunks_exact(16).enumerate() {
        let g_max = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if g_max < 1e-12 {
            continue;
        }
        let s6 = e4m3_to_f32(float_to_e4m3_scale(g_max / 6.0));
        let s4 = e4m3_to_f32(float_to_e4m3_scale(g_max / 4.0));
        let inv6 = if s6 > 0.0 { 1.0 / s6 } else { 0.0 };
        let inv4 = if s4 > 0.0 { 1.0 / s4 } else { 0.0 };
        let mut mse6 = 0.0f32;
        let mut mse4 = 0.0f32;
        let mut r6 = [0.0f32; 16];
        let mut r4 = [0.0f32; 16];
        for i in 0..16 {
            r6[i] = e2m1_to_f32(float_to_e2m1(chunk[i] * inv6)) * s6;
            r4[i] = e2m1_to_f32(float_to_e2m1(chunk[i] * inv4)) * s4;
            mse6 += (chunk[i] - r6[i]) * (chunk[i] - r6[i]);
            mse4 += (chunk[i] - r4[i]) * (chunk[i] - r4[i]);
        }
        let chosen = if mse4 < mse6 { r4 } else { r6 };
        out[g * 16..(g + 1) * 16].copy_from_slice(&chosen);
    }
    out
}

fn cosine_sim(
    a: &[f32],
    b: &[f32],
) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn cpu_wht(row: &mut [f32]) {
    let mut width = 1;
    while width < row.len() {
        for block in row.chunks_exact_mut(2 * width) {
            let (left, right) = block.split_at_mut(width);
            for (a, b) in left.iter_mut().zip(right) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        width <<= 1;
    }
    let scale = (row.len() as f32).sqrt().recip();
    for v in row.iter_mut() {
        *v *= scale;
    }
}

fn cpu_apply_rotation_sign_and_wht(row: &mut [f32]) {
    for (c, v) in row.iter_mut().enumerate() {
        let sign = if (kv_layout::ROTATION_SIGN_BITS[c / 32 % 8] >> (c % 32)) & 1 != 0 {
            -1.0
        } else {
            1.0
        };
        *v *= sign;
    }
    cpu_wht(row);
}

fn cpu_dequant_unified_token(
    pages: &[u8],
    layout: &crate::backends::common::kernel::kv_page_layout::PageBlockedHeadMajorLayout,
    kv_head: u32,
    tok: u32,
    is_key: bool,
) -> Vec<f32> {
    use crate::backends::{
        common::kernel::kv_page_layout::{KVQuantFormat, SPARSE_PAGE_BYTES},
        cpu::kernel::attention::paged::{e2m1_to_f32, e4m3_to_f32},
    };
    let meta = layout.unified_page_meta();
    let page = tok / meta.tokens_per_page;
    let tip = tok % meta.tokens_per_page;
    let pbase = (kv_head as usize * meta.max_pages_per_head as usize + page as usize) * SPARSE_PAGE_BYTES;
    let dim = layout.head_dim as usize;
    let mut out = vec![0.0f32; dim];

    let (code_off, scale_off) = if is_key {
        (
            pbase + meta.k_code_off as usize + tip as usize * meta.k_code_bytes_tok as usize,
            pbase + meta.k_scale_off as usize + tip as usize * meta.k_scale_bytes_tok as usize,
        )
    } else {
        (
            pbase + meta.v_code_off as usize + tip as usize * meta.v_code_bytes_tok as usize,
            pbase + meta.v_scale_off as usize + tip as usize * meta.v_scale_bytes_tok as usize,
        )
    };

    match layout.format {
        KVQuantFormat::Nvfp4 | KVQuantFormat::Nvfp4Wht => {
            for g in 0..(dim / 16) {
                let s = e4m3_to_f32(pages[scale_off + g]);
                for b in 0..8 {
                    let byte = pages[code_off + g * 8 + b];
                    out[g * 16 + 2 * b] = e2m1_to_f32(byte & 0xF) * s;
                    out[g * 16 + 2 * b + 1] = e2m1_to_f32(byte >> 4) * s;
                }
            }
        },
        KVQuantFormat::Bf16 => {
            for c in 0..dim {
                out[c] = bf16::from_le_bytes([pages[code_off + c * 2], pages[code_off + c * 2 + 1]]).to_f32();
            }
        },
        KVQuantFormat::Int8Wht => {
            let s = bf16::from_le_bytes([pages[scale_off], pages[scale_off + 1]]).to_f32();
            for c in 0..dim {
                out[c] = (pages[code_off + c] as i8) as f32 * s;
            }
        },
        KVQuantFormat::AsymmetricWht {
            v_bits,
            ..
        } => {
            if is_key {
                let s = bf16::from_le_bytes([pages[scale_off], pages[scale_off + 1]]).to_f32();
                for c in 0..dim {
                    out[c] = (pages[code_off + c] as i8) as f32 * s;
                }
            } else {
                let s = bf16::from_le_bytes([pages[scale_off], pages[scale_off + 1]]).to_f32();
                let z = bf16::from_le_bytes([pages[scale_off + 2], pages[scale_off + 3]]).to_f32();
                match v_bits {
                    4 => {
                        for b in 0..(dim / 2) {
                            let byte = pages[code_off + b];
                            out[2 * b] = z + s * (byte & 0xF) as f32;
                            out[2 * b + 1] = z + s * (byte >> 4) as f32;
                        }
                    },
                    3 => {
                        for g in 0..(dim / 8) {
                            let p = (pages[code_off + g * 3] as u32)
                                | ((pages[code_off + g * 3 + 1] as u32) << 8)
                                | ((pages[code_off + g * 3 + 2] as u32) << 16);
                            for k in 0..8 {
                                out[g * 8 + k] = z + s * ((p >> (3 * k)) & 7) as f32;
                            }
                        }
                    },
                    _ => unreachable!(),
                }
            }
        },
    }
    out
}

#[uzu_test]
fn paged_kv_update_v2_non_contiguous_and_chained_compaction() {
    use crate::backends::{
        common::{
            gpu_types::kv_cache_update::Copy as KVCacheCopy,
            kernel::kv_page_layout::{
                KVQuantFormat, PAGED_BF16_SINK_TOKENS, PageBlockedHeadMajorLayout, SPARSE_PAGE_BYTES,
            },
        },
        metal::kernel::attention::paged::PagedKVCacheUpdateV2Metal,
    };

    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let formats = [
        (
            256u32,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 4,
            },
        ),
        (
            256,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 3,
            },
        ),
        (256, KVQuantFormat::Nvfp4Wht),
        (128, KVQuantFormat::Int8Wht),
    ];

    for (head_dim, format) in formats {
        let num_kv_heads = 2u32;
        let max_pages = 2u32; // Exercises cross-page copy!
        let layout = PageBlockedHeadMajorLayout::new(head_dim, num_kv_heads, max_pages, format, None);
        let meta = layout.unified_page_meta();
        let tpp = meta.tokens_per_page;
        let updater = PagedKVCacheUpdateV2Metal::new(&metal, layout).unwrap();

        let total_bytes = layout.total_buffer_bytes();
        let mut init = vec![0u8; total_bytes];
        let fill_tok = |buf: &mut [u8], kv_head: u32, tok: u32, tag: u8| {
            let page = tok / tpp;
            let tip = tok % tpp;
            let pbase = (kv_head as usize * max_pages as usize + page as usize) * SPARSE_PAGE_BYTES;
            for (off, len, region_tag) in [
                (meta.k_code_off as usize, meta.k_code_bytes_tok as usize, 1u8),
                (meta.v_code_off as usize, meta.v_code_bytes_tok as usize, 2u8),
                (meta.k_scale_off as usize, meta.k_scale_bytes_tok as usize, 3u8),
                (meta.v_scale_off as usize, meta.v_scale_bytes_tok as usize, 4u8),
            ] {
                let start = pbase + off + tip as usize * len;
                for i in 0..len {
                    buf[start + i] = tag.wrapping_mul(31).wrapping_add(kv_head as u8 * 7).wrapping_add(region_tag).wrapping_add(i as u8);
                }
            }
        };

        // 1. Non-contiguous tree accept [0, 2, 5] across page boundary (prefix = tpp - 1)
        let prefix = tpp - 1;
        let mut expected = init.clone();
        for h in 0..num_kv_heads {
            for idx in 0..6u32 {
                fill_tok(&mut init, h, prefix + idx, 10 + idx as u8);
                fill_tok(&mut expected, h, prefix + idx, 10 + idx as u8);
            }
        }
        // Accepting [0, 2, 5] emits Copy(prefix+2 -> prefix+1), Copy(prefix+5 -> prefix+2).
        let copies_tree = [
            KVCacheCopy {
                source: prefix + 2,
                destination: prefix + 1,
            },
            KVCacheCopy {
                source: prefix + 5,
                destination: prefix + 2,
            },
        ];
        // Compute reference sequentially
        for copy in copies_tree {
            for h in 0..num_kv_heads {
                let sp = (h as usize * max_pages as usize + (copy.source / tpp) as usize) * SPARSE_PAGE_BYTES;
                let dp = (h as usize * max_pages as usize + (copy.destination / tpp) as usize) * SPARSE_PAGE_BYTES;
                let st = (copy.source % tpp) as usize;
                let dt = (copy.destination % tpp) as usize;
                for (off, len) in [
                    (meta.k_code_off as usize, meta.k_code_bytes_tok as usize),
                    (meta.v_code_off as usize, meta.v_code_bytes_tok as usize),
                    (meta.k_scale_off as usize, meta.k_scale_bytes_tok as usize),
                    (meta.v_scale_off as usize, meta.v_scale_bytes_tok as usize),
                ] {
                    let src_slice = expected[sp + off + st * len..sp + off + (st + 1) * len].to_vec();
                    expected[dp + off + dt * len..dp + off + (dt + 1) * len].copy_from_slice(&src_slice);
                }
            }
        }

        let mut kv_buf = create_buffer_with_data::<Metal, u8>(&metal, &init);
        let mut sinks_buf = format.uses_bf16_sinks().then(|| {
            let s: Vec<bf16> = (0..(layout.bf16_sink_buffer_bytes() / 2)).map(|i| bf16::from_f32(i as f32 * 0.25)).collect();
            create_buffer_with_data::<Metal, bf16>(&metal, &s)
        });
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        updater.encode(&mut kv_buf, sinks_buf.as_mut(), &copies_tree, &mut cmd);
        submit_command_buffer(cmd);
        let actual = buffer_to_vec::<Metal, u8>(&metal, &kv_buf);
        assert_eq!(actual, expected, "non-contiguous [0,2,5] mismatch for D={head_dim} {format:?}");

        // 2. Chained WAR-sensitive accept [1, 2, 3] starting from 0:
        // Copy(1 -> 0), Copy(2 -> 1), Copy(3 -> 2) — also verifies bf16_sinks compaction!
        let mut init2 = vec![0u8; total_bytes];
        let mut exp2 = vec![0u8; total_bytes];
        for h in 0..num_kv_heads {
            for idx in 0..4u32 {
                fill_tok(&mut init2, h, idx, 50 + idx as u8);
                fill_tok(&mut exp2, h, idx, 50 + idx as u8);
            }
        }
        let copies_chain = [
            KVCacheCopy {
                source: 1,
                destination: 0,
            },
            KVCacheCopy {
                source: 2,
                destination: 1,
            },
            KVCacheCopy {
                source: 3,
                destination: 2,
            },
        ];
        let init_sinks: Vec<bf16> =
            (0..(layout.bf16_sink_buffer_bytes() / 2)).map(|i| bf16::from_f32(1.0 + i as f32 * 0.125)).collect();
        let mut exp_sinks = init_sinks.clone();
        for copy in copies_chain {
            for h in 0..num_kv_heads {
                let sp = h as usize * max_pages as usize * SPARSE_PAGE_BYTES;
                let dp = sp;
                for (off, len) in [
                    (meta.k_code_off as usize, meta.k_code_bytes_tok as usize),
                    (meta.v_code_off as usize, meta.v_code_bytes_tok as usize),
                    (meta.k_scale_off as usize, meta.k_scale_bytes_tok as usize),
                    (meta.v_scale_off as usize, meta.v_scale_bytes_tok as usize),
                ] {
                    let s = exp2[sp + off + copy.source as usize * len..sp + off + (copy.source as usize + 1) * len]
                        .to_vec();
                    exp2[dp + off + copy.destination as usize * len..dp + off + (copy.destination as usize + 1) * len]
                        .copy_from_slice(&s);
                }
                if format.uses_bf16_sinks()
                    && copy.source < PAGED_BF16_SINK_TOKENS
                    && copy.destination < PAGED_BF16_SINK_TOKENS
                {
                    let stride = 2 * head_dim as usize;
                    let sb = (h as usize * PAGED_BF16_SINK_TOKENS as usize + copy.source as usize) * stride;
                    let db = (h as usize * PAGED_BF16_SINK_TOKENS as usize + copy.destination as usize) * stride;
                    let s = exp_sinks[sb..sb + stride].to_vec();
                    exp_sinks[db..db + stride].copy_from_slice(&s);
                }
            }
        }
        let mut kv_buf2 = create_buffer_with_data::<Metal, u8>(&metal, &init2);
        let mut sinks_buf2 =
            format.uses_bf16_sinks().then(|| create_buffer_with_data::<Metal, bf16>(&metal, &init_sinks));
        let mut cmd2 = metal.create_command_buffer(None, None).unwrap();
        updater.encode(&mut kv_buf2, sinks_buf2.as_mut(), &copies_chain, &mut cmd2);
        submit_command_buffer(cmd2);
        let actual2 = buffer_to_vec::<Metal, u8>(&metal, &kv_buf2);
        assert_eq!(actual2, exp2, "chained [1,2,3] WAR mismatch for D={head_dim} {format:?}");
        if let Some(sb) = sinks_buf2 {
            let actual_sinks = buffer_to_vec::<Metal, bf16>(&metal, &sb);
            assert_eq!(actual_sinks, exp_sinks, "bf16_sinks chained [1,2,3] mismatch for D={head_dim} {format:?}");
        }

        // 3. Edge case: src >= 4 copied into dst < 4 must dequantize NVFP4 src into bf16_sinks[dst].
        if format.uses_bf16_sinks() {
            let mut init3 = vec![0u8; total_bytes];
            for h in 0..num_kv_heads {
                fill_tok(&mut init3, h, 5, 77);
            }
            let init_sinks3 = vec![bf16::from_bits(0x1234); layout.bf16_sink_buffer_bytes() / 2];
            let mut kv_buf3 = create_buffer_with_data::<Metal, u8>(&metal, &init3);
            let mut sinks_buf3 = create_buffer_with_data::<Metal, bf16>(&metal, &init_sinks3);
            let copy_edge = [KVCacheCopy {
                source: 5,
                destination: 1,
            }];
            let mut cmd3 = metal.create_command_buffer(None, None).unwrap();
            updater.encode(&mut kv_buf3, Some(&mut sinks_buf3), &copy_edge, &mut cmd3);
            submit_command_buffer(cmd3);
            let actual_sinks3 = buffer_to_vec::<Metal, bf16>(&metal, &sinks_buf3);
            for h in 0..num_kv_heads {
                let expected_k = cpu_dequant_unified_token(&init3, &layout, h, 5, true);
                let expected_v = cpu_dequant_unified_token(&init3, &layout, h, 5, false);
                let k_base = (h as usize * PAGED_BF16_SINK_TOKENS as usize + 1) * 2 * head_dim as usize;
                let v_base = k_base + head_dim as usize;
                for c in 0..head_dim as usize {
                    assert_eq!(
                        actual_sinks3[k_base + c].to_bits(),
                        bf16::from_f32(expected_k[c]).to_bits(),
                        "bf16_sinks dequant K mismatch h={h} c={c}"
                    );
                    assert_eq!(
                        actual_sinks3[v_base + c].to_bits(),
                        bf16::from_f32(expected_v[c]).to_bits(),
                        "bf16_sinks dequant V mismatch h={h} c={c}"
                    );
                }
            }
        }
    }
}

#[uzu_test]
fn paged_kv_prepare_v2_trie_padding_isolation_and_mrope() {
    use crate::backends::{
        common::{
            gpu_types::rope::RoPEGridParams,
            kernel::kv_page_layout::{
                KVQuantFormat, PageBlockedHeadMajorLayout, PagedAttentionConfig, SPARSE_PAGE_BYTES,
            },
        },
        metal::kernel::attention::paged::PagedKVPrepareV2Metal,
    };

    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let head_dim = 128u32;
    let num_q_heads = 4u32;
    let num_kv_heads = 2u32;
    let suffix = 4u32;
    let rope_dim = 64u32;
    let format = KVQuantFormat::Nvfp4Wht;
    let layout = PageBlockedHeadMajorLayout::new(head_dim, num_kv_heads, 1, format, None);
    let config = PagedAttentionConfig {
        layout,
        num_q_heads,
        data_type: DataType::BF16,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        has_sinks: false,
    };

    let mut rng = SmallRng::seed_from_u64(101);
    let stride = (num_q_heads + 2 * num_kv_heads) * head_dim;
    let qkvg: Vec<bf16> = (0..(suffix * stride)).map(|_| bf16::from_f32(rng.random_range(-1.0..1.0))).collect();
    let inv_freq: Vec<f32> = (0..(rope_dim / 2)).map(|i| 10_000.0f32.powf(-(2.0 * i as f32) / rope_dim as f32)).collect();
    let k_mean: Vec<f32> = (0..(num_kv_heads * head_dim)).map(|i| ((i as f32) * 0.1).sin() * 0.2).collect();

    // Row 2 is a padding row (trie_start == u32::MAX); row 3 has height 1 (same depth as row 1).
    let trie_nodes = vec![
        GpuTrieNode {
            trie_start: 0,
            trie_end: 3,
            height: 0,
            parent: -1,
        },
        GpuTrieNode {
            trie_start: 1,
            trie_end: 1,
            height: 1,
            parent: 0,
        },
        GpuTrieNode {
            trie_start: u32::MAX,
            trie_end: u32::MAX,
            height: 0,
            parent: -1,
        },
        GpuTrieNode {
            trie_start: 3,
            trie_end: 3,
            height: 1,
            parent: 0,
        },
    ];

    let sentinel_byte = 0xA5u8;
    let sentinel_sink = bf16::from_bits(0x4321);
    let qkvg_buf = create_buffer_with_data::<Metal, bf16>(&metal, &qkvg);
    let mut q_out = create_buffer_with_data::<Metal, bf16>(
        &metal,
        &vec![bf16::from_f32(99.0); (num_q_heads * suffix * head_dim) as usize],
    );
    let mut kv_pages = create_buffer_with_data::<Metal, u8>(&metal, &vec![sentinel_byte; layout.total_buffer_bytes()]);
    let mut bf16_sinks = create_buffer_with_data::<Metal, bf16>(
        &metal,
        &vec![sentinel_sink; layout.bf16_sink_buffer_bytes() / 2],
    );
    let k_mean_buf = create_buffer_with_data::<Metal, f32>(&metal, &k_mean);
    let inv_freq_buf = create_buffer_with_data::<Metal, f32>(&metal, &inv_freq);
    let trie_buf = create_buffer_with_data::<Metal, u32>(&metal, bytemuck::cast_slice(&trie_nodes));

    let prep_trie = PagedKVPrepareV2Metal::new(
        &metal,
        config,
        RoPEKind::Sequential,
        true,
        true,
        false,
        false,
        false,
        false,
        true,
        false,
        true,
        true,
    )
    .unwrap();
    let mut cmd = metal.create_command_buffer(None, None).unwrap();
    prep_trie.encode(
        &qkvg_buf,
        Some(&mut q_out),
        Some(&mut kv_pages),
        Some(&mut bf16_sinks),
        Some(&k_mean_buf),
        Some(&inv_freq_buf),
        None,
        Some(&trie_buf),
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        Default::default(),
        Some(rope_dim),
        Some(1.0),
        Some(0),
        0,
        stride,
        suffix,
        &mut cmd,
    );
    submit_command_buffer(cmd);

    let q_host = buffer_to_vec::<Metal, bf16>(&metal, &q_out);
    let pages_host = buffer_to_vec::<Metal, u8>(&metal, &kv_pages);
    let sinks_host = buffer_to_vec::<Metal, bf16>(&metal, &bf16_sinks);
    let meta = layout.unified_page_meta();

    // Padding row 2: q_out must be exact zero; kv_pages and bf16_sinks must keep sentinels!
    for h in 0..num_q_heads {
        let base = ((h * suffix + 2) * head_dim) as usize;
        assert!(q_host[base..base + head_dim as usize].iter().all(|v| v.to_f32() == 0.0), "padding q_out must be 0");
    }
    for h in 0..num_kv_heads {
        let pbase = h as usize * SPARSE_PAGE_BYTES;
        for (off, len) in [
            (meta.k_code_off as usize, meta.k_code_bytes_tok as usize),
            (meta.v_code_off as usize, meta.v_code_bytes_tok as usize),
            (meta.k_scale_off as usize, meta.k_scale_bytes_tok as usize),
            (meta.v_scale_off as usize, meta.v_scale_bytes_tok as usize),
        ] {
            let start = pbase + off + 2 * len;
            assert!(
                pages_host[start..start + len].iter().all(|&b| b == sentinel_byte),
                "padding row must never write kv_pages"
            );
        }
        let sbase = (h as usize * 4 + 2) * 2 * head_dim as usize;
        assert!(
            sinks_host[sbase..sbase + 2 * head_dim as usize].iter().all(|v| v.to_bits() == sentinel_sink.to_bits()),
            "padding row must never write bf16_sinks"
        );
    }

    // Smoke-check mRoPE grid path compiles and executes cleanly with finite output.
    let prep_mrope = PagedKVPrepareV2Metal::new(
        &metal,
        config,
        RoPEKind::InterleavedGrid,
        true,
        true,
        false,
        false,
        false,
        false,
        false,
        true,
        true,
        true,
    )
    .unwrap();
    let grid = RoPEGridParams {
        first_cell: 0,
        grid_width: 2,
        grid_height: 2,
        height_pairs: 8,
        width_pairs: 8,
        merge_size: 1,
    };
    let mut cmd2 = metal.create_command_buffer(None, None).unwrap();
    prep_mrope.encode(
        &qkvg_buf,
        Some(&mut q_out),
        Some(&mut kv_pages),
        Some(&mut bf16_sinks),
        Some(&k_mean_buf),
        Some(&inv_freq_buf),
        Some(grid),
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        Default::default(),
        Some(rope_dim),
        Some(1.0),
        Some(7),
        0,
        stride,
        suffix,
        &mut cmd2,
    );
    submit_command_buffer(cmd2);
    let q_mrope = buffer_to_vec::<Metal, bf16>(&metal, &q_out);
    assert!(q_mrope.iter().all(|v| v.to_f32().is_finite()), "mRoPE q_out must be finite");
}

#[uzu_test]
fn paged_kv_prepare_v2_cpu_vs_gpu_parity_and_four_over_six() {
    use crate::backends::{
        common::kernel::kv_page_layout::{KVQuantFormat, PageBlockedHeadMajorLayout, PagedAttentionConfig},
        metal::kernel::attention::paged::PagedKVPrepareV2Metal,
    };

    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let cases = [
        (256u32, KVQuantFormat::Nvfp4Wht),
        (128, KVQuantFormat::Nvfp4Wht),
        (256, KVQuantFormat::Nvfp4),
        (
            256,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 4,
            },
        ),
        (
            256,
            KVQuantFormat::AsymmetricWht {
                k_bits: 8,
                v_bits: 3,
            },
        ),
        (128, KVQuantFormat::Int8Wht),
    ];

    for (head_dim, format) in cases {
        let num_q_heads = 4u32;
        let num_kv_heads = 2u32;
        let suffix = 8u32;
        let layout = PageBlockedHeadMajorLayout::new(head_dim, num_kv_heads, 1, format, None);
        let config = PagedAttentionConfig {
            layout,
            num_q_heads,
            data_type: DataType::BF16,
            is_causal: true,
            sliding_window_size: None,
            scale: None,
            has_sinks: false,
        };
        let mut rng = SmallRng::seed_from_u64(42 + head_dim as u64);
        let stride = (num_q_heads + 2 * num_kv_heads) * head_dim;
        let qkvg: Vec<bf16> = (0..(suffix * stride))
            .map(|i| {
                // Inject periodic outliers to trigger Four-Over-Six selection (M=4 vs M=6).
                let base = rng.random_range(-0.6..0.6);
                let out = if i % 16 == 0 {
                    base * 4.0
                } else {
                    base
                };
                bf16::from_f32(out)
            })
            .collect();
        let k_mean: Vec<f32> = if format.uses_k_mean() {
            (0..(num_kv_heads * head_dim)).map(|_| rng.random_range(-0.25..0.25)).collect()
        } else {
            Vec::new()
        };

        let qkvg_buf = create_buffer_with_data::<Metal, bf16>(&metal, &qkvg);
        let mut q_out = create_buffer::<Metal, bf16>(&metal, (num_q_heads * suffix * head_dim) as usize);
        let mut kv_pages = create_buffer::<Metal, u8>(&metal, layout.total_buffer_bytes());
        let mut bf16_sinks =
            format.uses_bf16_sinks().then(|| create_buffer::<Metal, bf16>(&metal, layout.bf16_sink_buffer_bytes() / 2));
        let k_mean_buf = format.uses_k_mean().then(|| create_buffer_with_data::<Metal, f32>(&metal, &k_mean));

        let prep = PagedKVPrepareV2Metal::new(
            &metal,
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
            format.uses_bf16_sinks(),
            format.uses_k_mean(),
        )
        .unwrap();
        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        prep.encode(
            &qkvg_buf,
            Some(&mut q_out),
            Some(&mut kv_pages),
            bf16_sinks.as_mut(),
            k_mean_buf.as_ref(),
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            Default::default(),
            None,
            None,
            None,
            0,
            stride,
            suffix,
            &mut cmd,
        );
        submit_command_buffer(cmd);

        let pages_host = buffer_to_vec::<Metal, u8>(&metal, &kv_pages);
        let sinks_host = bf16_sinks.as_ref().map(|b| buffer_to_vec::<Metal, bf16>(&metal, b));
        for h in 0..num_kv_heads {
            for t in 0..suffix {
                for is_key in [true, false] {
                    let head_idx = if is_key {
                        num_q_heads + h
                    } else {
                        num_q_heads + num_kv_heads + h
                    };
                    let start = (t * stride + head_idx * head_dim) as usize;
                    let mut ref_row: Vec<f32> =
                        qkvg[start..start + head_dim as usize].iter().map(|v| v.to_f32()).collect();

                    if format.uses_k_mean() && is_key {
                        let mb = (h * head_dim) as usize;
                        for (v, &m) in ref_row.iter_mut().zip(&k_mean[mb..mb + head_dim as usize]) {
                            *v -= m;
                        }
                    }
                    if format.uses_wht() {
                        cpu_apply_rotation_sign_and_wht(&mut ref_row);
                    }
                    // Check post-k_mean, post-WHT BF16 sink mirror for leading 4 tokens.
                    if let Some(sh) = &sinks_host
                        && t < 4
                    {
                        let sb = ((h as usize * 4 + t as usize) * 2 + usize::from(!is_key)) * head_dim as usize;
                        let actual_sink: Vec<f32> = sh[sb..sb + head_dim as usize].iter().map(|v| v.to_f32()).collect();
                        let sink_cos = cosine_sim(&ref_row, &actual_sink);
                        assert!(
                            sink_cos > 0.9999,
                            "bf16_sinks post-WHT cosine {sink_cos} <= 0.9999 D={head_dim} h={h} t={t} k={is_key}"
                        );
                    }
                    let got = cpu_dequant_unified_token(&pages_host, &layout, h, t, is_key);
                    let cos_raw = cosine_sim(&ref_row, &got);
                    // For quantized V/NVFP4, compare against CPU quantized+dequantized (should match > 0.9999)
                    // AND assert reasonable fidelity against unquantized FP32.
                    let (expected_quant, raw_floor) = match format {
                        KVQuantFormat::Bf16 => {
                            let rounded = ref_row.iter().map(|&v| bf16::from_f32(v).to_f32()).collect::<Vec<_>>();
                            (rounded, 0.99995)
                        },
                        KVQuantFormat::Int8Wht => (cpu_quant_dequant_int8(&ref_row), 0.9995),
                        KVQuantFormat::AsymmetricWht {
                            v_bits: _,
                            ..
                        } if is_key => (cpu_quant_dequant_int8(&ref_row), 0.9995),
                        KVQuantFormat::AsymmetricWht {
                            v_bits,
                            ..
                        } => (cpu_quant_dequant_asym_u(&ref_row, v_bits), if v_bits == 4 { 0.99 } else { 0.95 }),
                        KVQuantFormat::Nvfp4 | KVQuantFormat::Nvfp4Wht => {
                            let q46 = cpu_quant_dequant_nvfp4_four_over_six(&ref_row);
                            let q6 = cpu_quant_dequant_nvfp4_fixed6(&ref_row);
                            let mse46: f32 = ref_row.iter().zip(&q46).map(|(a, b)| (a - b) * (a - b)).sum();
                            let mse6: f32 = ref_row.iter().zip(&q6).map(|(a, b)| (a - b) * (a - b)).sum();
                            assert!(mse46 <= mse6 + 1e-6, "Four-Over-Six MSE {mse46} must not exceed fixed-6 {mse6}");
                            (q46, 0.99)
                        },
                    };
                    assert!(
                        cos_raw > raw_floor,
                        "KV unquantized cosine {cos_raw} <= {raw_floor} for D={head_dim} {format:?} h={h} t={t} is_key={is_key}"
                    );
                    let cos_q = cosine_sim(&expected_quant, &got);
                    assert!(
                        cos_q > 0.9995,
                        "KV CPU-vs-GPU dequantized parity cosine {cos_q} <= 0.9995 for D={head_dim} {format:?} h={h} t={t} is_key={is_key}"
                    );
                }
            }
        }
    }
}

#[uzu_test]
fn paged_kv_nvfp4_wht_qwen_outlier_stress_test() {
    use crate::backends::{
        common::kernel::kv_page_layout::{KVQuantFormat, PageBlockedHeadMajorLayout, PagedAttentionConfig},
        metal::kernel::attention::paged::{PagedAttentionMetal, PagedPrepareSpec},
    };

    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let head_dim = 256u32;
    let num_kv_heads = 2u32;
    let num_q_heads = 4u32;
    let prefix_len = 8_191u32;
    let suffix_len = 1u32;
    let total_tokens = prefix_len + suffix_len;
    let stride = (num_q_heads + 2 * num_kv_heads) * head_dim;
    let tpp = PageBlockedHeadMajorLayout::new(head_dim, num_kv_heads, 1, KVQuantFormat::Nvfp4Wht, None)
        .unified_page_offsets()
        .tokens_per_page;
    let max_pages = total_tokens.div_ceil(tpp);

    let mut rng = SmallRng::seed_from_u64(2026);
    let mut qkv = vec![bf16::ZERO; (total_tokens * stride) as usize];
    for t in 0..total_tokens {
        for qh in 0..num_q_heads {
            let base = (t * stride + qh * head_dim) as usize;
            for c in 0..head_dim as usize {
                // Queries align with sink tokens (realistic ~50% sink attention mass over 8K)
                // and with the persistent outlier K channels.
                let mut qv = rng.random_range(-0.3..0.3);
                if c == 5 || c == 128 {
                    qv += 6.0; // with sink K=12.0: 2 * 6 * 12 / 16 = +9.0 logit (~50% sink weight)
                }
                if matches!(c, 13 | 71 | 149 | 223) {
                    qv += 1.2;
                }
                qkv[base + c] = bf16::from_f32(qv);
            }
        }
        for kvh in 0..num_kv_heads {
            let kb = (t * stride + (num_q_heads + kvh) * head_dim) as usize;
            let vb = (t * stride + (num_q_heads + num_kv_heads + kvh) * head_dim) as usize;
            for c in 0..head_dim as usize {
                let mut kv_val = rng.random_range(-0.35..0.35);
                let mut vv_val = rng.random_range(-0.35..0.35);
                // Persistent 10x channel mean bias on 4 outlier channels of K.
                if matches!(c, 13 | 71 | 149 | 223) {
                    kv_val += 3.5;
                }
                // Dynamic 10x+ massive-activation spikes on attention sink tokens 0..4.
                if t < 4 && (c == 5 || c == 128) {
                    kv_val += 12.0;
                    vv_val += 3.5;
                }
                if t % 512 == 0 && c == 64 {
                    vv_val += 3.5;
                }
                qkv[kb + c] = bf16::from_f32(kv_val);
                qkv[vb + c] = bf16::from_f32(vv_val);
            }
        }
    }

    // Exact FP32 reference for the decode query at t = prefix_len.
    let scale = 1.0 / (head_dim as f32).sqrt();
    let gqa = num_q_heads / num_kv_heads;
    let mut fp32_ref = vec![0.0f32; (num_q_heads * head_dim) as usize];
    for qh in 0..num_q_heads {
        let kvh = qh / gqa;
        let qb = (prefix_len * stride + qh * head_dim) as usize;
        let qv: Vec<f32> = qkv[qb..qb + head_dim as usize].iter().map(|v| v.to_f32()).collect();
        let mut scores = vec![0.0f32; total_tokens as usize];
        for k in 0..total_tokens {
            let kb = (k * stride + (num_q_heads + kvh) * head_dim) as usize;
            let dot: f32 = qv.iter().zip(&qkv[kb..kb + head_dim as usize]).map(|(&a, b)| a * b.to_f32()).sum();
            scores[k as usize] = dot * scale;
        }
        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
        let den: f32 = ex.iter().sum();
        let ob = (qh * head_dim) as usize;
        for (k, &w) in ex.iter().enumerate() {
            let p = w / den;
            let vb = k * stride as usize + ((num_q_heads + num_kv_heads + kvh) * head_dim) as usize;
            for c in 0..head_dim as usize {
                fp32_ref[ob + c] += p * qkv[vb + c].to_f32();
            }
        }
    }

    // Helper to run one mode across prefix (linear, chunked at 4096) + decode token.
    let run_mode = |format: KVQuantFormat, use_k_mean: bool, use_bf16_sinks: bool| -> Vec<f32> {
        let layout = PageBlockedHeadMajorLayout::new(head_dim, num_kv_heads, max_pages, format, None);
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
            has_bf16_sinks: use_bf16_sinks,
            has_k_mean: use_k_mean,
            ..Default::default()
        };
        let attn = PagedAttentionMetal::new_with_prepare_spec(&metal, config, spec).unwrap();
        let mut kv_pages = create_buffer::<Metal, u8>(&metal, layout.total_buffer_bytes());
        let mut sinks_buf = use_bf16_sinks.then(|| create_buffer::<Metal, bf16>(&metal, layout.bf16_sink_buffer_bytes() / 2));
        let mut k_mean_buf = use_k_mean.then(|| create_buffer::<Metal, f32>(&metal, layout.k_mean_buffer_bytes() / 4));
        let mut q_buf = create_buffer::<Metal, bf16>(&metal, (num_q_heads * head_dim) as usize);

        let p_buf = create_buffer_with_data::<Metal, bf16>(&metal, &qkv[..(prefix_len * stride) as usize]);
        let s_buf = create_buffer_with_data::<Metal, bf16>(&metal, &qkv[(prefix_len * stride) as usize..]);
        let mut q_dummy = create_buffer::<Metal, bf16>(&metal, (num_q_heads * prefix_len * head_dim) as usize);

        let mut cmd = metal.create_command_buffer(None, None).unwrap();
        if use_k_mean {
            attn.encode_k_mean_compute(
                &p_buf,
                k_mean_buf.as_mut().unwrap(),
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                None,
                None::<&<Metal as Backend>::GlobalGpuBuffer>,
                Default::default(),
                None,
                None,
                None,
                stride,
                prefix_len,
                &mut cmd,
            );
        }
        attn.encode_prepare_v2(
            &p_buf,
            Some(&mut q_dummy),
            Some(&mut kv_pages),
            sinks_buf.as_mut(),
            k_mean_buf.as_ref(),
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            Default::default(),
            None,
            None,
            None,
            0,
            stride,
            prefix_len,
            true,
            true,
            &mut cmd,
        );
        attn.encode_prepare_v2(
            &s_buf,
            Some(&mut q_buf),
            Some(&mut kv_pages),
            sinks_buf.as_mut(),
            k_mean_buf.as_ref(),
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            Default::default(),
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
                &q_buf,
                &kv_pages,
                sinks_buf.as_ref(),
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
        let mut rb = create_buffer::<Metal, bf16>(&metal, fp32_ref.len());
        cmd.encode_copy(&out, &mut rb);
        submit_command_buffer(cmd);

        if use_k_mean {
            let gpu_mean = buffer_to_vec::<Metal, f32>(&metal, k_mean_buf.as_ref().unwrap());
            let mut cpu_mean = vec![0.0f32; (num_kv_heads * head_dim) as usize];
            let count = (prefix_len - 4) as f32;
            for kvh in 0..num_kv_heads {
                for t in 4..prefix_len {
                    let kb = (t * stride + (num_q_heads + kvh) * head_dim) as usize;
                    for c in 0..head_dim as usize {
                        cpu_mean[(kvh * head_dim) as usize + c] += qkv[kb + c].to_f32();
                    }
                }
                for c in 0..head_dim as usize {
                    cpu_mean[(kvh * head_dim) as usize + c] /= count;
                }
            }
            let mean_cos = cosine_sim(&cpu_mean, &gpu_mean);
            assert!(mean_cos > 0.99999, "PagedKMeanCompute CPU-vs-GPU cosine {mean_cos} <= 0.99999");
        }

        buffer_to_vec::<Metal, bf16>(&metal, &rb).iter().map(|v| v.to_f32()).collect()
    };

    let out_nvfp4 = run_mode(KVQuantFormat::Nvfp4, false, false);
    let out_unsmoothed = run_mode(KVQuantFormat::Nvfp4Wht, false, false);
    let out_full = run_mode(KVQuantFormat::Nvfp4Wht, true, true);

    let err_nvfp4 = 1.0 - cosine_sim(&fp32_ref, &out_nvfp4);
    let err_unsmoothed = 1.0 - cosine_sim(&fp32_ref, &out_unsmoothed);
    let err_full = 1.0 - cosine_sim(&fp32_ref, &out_full);
    eprintln!(
        "8K outlier stress: err_nvfp4={err_nvfp4:.6} err_unsmoothed_wht={err_unsmoothed:.6} err_nvfp4_wht_full={err_full:.6} (ratio={:.2}x)",
        err_nvfp4 / err_full.max(1e-9)
    );
    assert!(
        err_full * 5.0 < err_nvfp4,
        "expected Nvfp4Wht full cosine error ({err_full}) < err_nvfp4/5 ({})",
        err_nvfp4 / 5.0
    );
    assert!(
        err_full < err_unsmoothed,
        "expected Nvfp4Wht full cosine error ({err_full}) < unsmoothed WHT ({err_unsmoothed})"
    );
}
