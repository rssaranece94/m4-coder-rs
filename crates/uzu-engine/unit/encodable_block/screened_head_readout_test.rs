//! Embedding-level checks of the screened readout against the full readout on synthetic heads (Metal).
use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{Backend, Context, gpu_types::microfloat::MicrofloatFormat},
    config::{
        embedding::{AnyEmbeddingConfig, tied_embedding::TiedEmbeddingConfig, untied_embedding::UntiedEmbeddingConfig},
        weight_matrix::{
            AnyWeightMatrixSpec, Layout,
            output_stack::{OutputStackPart, OutputStackSpec},
            full_precision_spec::FullPrecisionSpec,
            microfloat_spec::{MicrofloatScaleMode, MicrofloatSpec},
        },
    },
    data_type::DataType,
    encodable_block::embedding::Embedding,
    safetensors::ParameterLoader,
    safetensors_ollama::cpu_e4m3_to_f32,
    tests::helpers::{
        buffer_readback, buffer_to_vec, create_buffer_with_data, create_context, for_each_non_cpu_backend,
        submit_command_buffer,
    },
};

const VOCAB: usize = 4096;

struct Synthetic {
    /// Raw safetensors bytes pieces: (name, dtype, shape, bytes).
    tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    metadata: Vec<(String, String)>,
    config: AnyEmbeddingConfig,
}

fn tied_config() -> AnyEmbeddingConfig {
    AnyEmbeddingConfig::TiedEmbeddingConfig(TiedEmbeddingConfig {
        ty: Default::default(),
        input_scale: None,
        logit_scale: None,
        logit_soft_cap: None,
    })
}

fn untied_config() -> AnyEmbeddingConfig {
    AnyEmbeddingConfig::UntiedEmbeddingConfig(UntiedEmbeddingConfig {
        ty: Default::default(),
        input_scale: None,
        logit_scale: None,
        logit_soft_cap: None,
    })
}

fn load<B: Backend>(
    context: &B::Context,
    synthetic: &Synthetic,
    dim: usize,
    vocab: usize,
) -> Embedding<B> {
    let mut header = serde_json::json!({"__metadata__": {}});
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in &synthetic.tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        header[name] = serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]});
    }
    for (key, json) in &synthetic.metadata {
        header["__metadata__"][key] = json.clone().into();
    }
    let header = serde_json::to_vec(&header).unwrap();
    let path = std::env::temp_dir().join(format!("uzu-screened-{:016x}.safetensors", rand::random::<u64>()));
    std::fs::write(&path, [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat()).unwrap();
    let loader = block_on(ParameterLoader::<B>::new(&path, context)).unwrap();
    std::fs::remove_file(path).unwrap();
    let (mut embedding, _) =
        block_on(Embedding::new(vocab as u32, dim as u32, DataType::BF16, &synthetic.config, &loader.tree(), context))
            .unwrap();
    block_on(embedding.build_screened_head(&synthetic.config, &loader.tree(), context));
    loader.assert_all_tensors_read().unwrap();
    embedding
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()).collect()
}

fn gaussian(rng: &mut SmallRng) -> f32 {
    let (a, b): (f32, f32) = (rng.random_range(1e-6f32..1.0), rng.random_range(0.0f32..1.0));
    (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
}

fn dense_spec(layout: Layout) -> String {
    serde_json::to_string(&FullPrecisionSpec {
        ty: Default::default(),
        layout,
    })
    .unwrap()
}

/// Nearest positive/negative E4M3 code for `v` (scale byte 127 = 1.0).
fn e4m3_code(v: f32) -> u8 {
    let sign = if v < 0.0 {
        0x80u8
    } else {
        0
    };
    let best = (0u8..127)
        .min_by(|&a, &b| (cpu_e4m3_to_f32(a) - v.abs()).abs().total_cmp(&(cpu_e4m3_to_f32(b) - v.abs()).abs()))
        .unwrap();
    sign | best
}

/// A head plus the "planted" inputs: each gets a winner row aligned with it, an exact duplicate at a lower and a higher
/// index (ties) and a 1-ulp-perturbed copy (near-tie).
fn planted_inputs(
    rng: &mut SmallRng,
    dim: usize,
    count: usize,
) -> Vec<Vec<f32>> {
    (0..count).map(|_| (0..dim).map(|_| bf16::from_f32(gaussian(rng)).to_f32()).collect()).collect()
}

fn dense_head(
    rng: &mut SmallRng,
    dim: usize,
    planted: &[Vec<f32>],
) -> Vec<f32> {
    let mut w: Vec<f32> = (0..VOCAB * dim).map(|_| gaussian(rng) * 0.3).collect();
    for (i, x) in planted.iter().enumerate() {
        let rows = [100 + i * 40, 120 + i * 40, 3000 + i * 10, 3001 + i * 10];
        for (k, &r) in rows.iter().enumerate() {
            for (c, v) in w[r * dim..(r + 1) * dim].iter_mut().enumerate() {
                *v = bf16::from_f32(x[c] * 2.0).to_f32();
                if k == 3 && c == 0 {
                    // one bf16 ulp away in a single element
                    *v = f32::from_bits(v.to_bits().wrapping_add(1 << 16));
                }
            }
        }
    }
    w
}

fn dense_tied(
    dim: usize,
    planted: &[Vec<f32>],
    rng: &mut SmallRng,
) -> Synthetic {
    let w = dense_head(rng, dim, planted);
    Synthetic {
        tensors: vec![("embedding.weights".into(), "BF16", vec![VOCAB, dim], bf16_bytes(&w))],
        metadata: vec![("embedding.spec".into(), dense_spec(Layout::InputOutput))],
        config: tied_config(),
    }
}

fn mxfp8_untied(
    dim: usize,
    planted: &[Vec<f32>],
    rng: &mut SmallRng,
) -> Synthetic {
    microfloat_untied(MicrofloatFormat::Mxfp8, VOCAB, dim, &[VOCAB], planted, rng)
}

/// Nearest FP4 (E2M1) code for `v`: sign in bit 3, magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6.
fn fp4_code(v: f32) -> u8 {
    const GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let best = (0u8..8).min_by(|&a, &b| (GRID[a as usize] - v.abs()).abs().total_cmp(&(GRID[b as usize] - v.abs()).abs()));
    best.unwrap() | if v < 0.0 { 8 } else { 0 }
}

/// An untied head of `format` (scales of 1.0, global scale 1.0) stored as a stack of parts with `part_rows` rows each
/// (a single entry is a plain head). Planted rows per input: a winner, tied duplicates and a one-code near-tie.
fn microfloat_untied(
    format: MicrofloatFormat,
    vocab: usize,
    dim: usize,
    part_rows: &[usize],
    planted: &[Vec<f32>],
    rng: &mut SmallRng,
) -> Synthetic {
    assert_eq!(part_rows.iter().sum::<usize>(), vocab);
    let (group, bits) = match format {
        MicrofloatFormat::Nvfp4 => (16, 4),
        MicrofloatFormat::Mxfp4 => (32, 4),
        MicrofloatFormat::Mxfp8 => (32, 8),
    };
    let fp4 = format != MicrofloatFormat::Mxfp8;
    let element = |v: f32| if fp4 { fp4_code(v) } else { e4m3_code(v) };
    // One code per element (a nibble for FP4).
    let mut codes: Vec<u8> = (0..vocab * dim)
        .map(|_| {
            let sign = if fp4 { 8u8 } else { 0x80 } * rng.random_range(0..2u8);
            sign | rng.random_range(0..if fp4 { 5u8 } else { 0x48 })
        })
        .collect();
    for (i, x) in planted.iter().enumerate() {
        let rows = [100 + i * 40, 120 + i * 40, 3000 + i * 10, 3001 + i * 10];
        for (k, &r) in rows.iter().enumerate() {
            for c in 0..dim {
                codes[r * dim + c] = element(x[c]);
            }
            if k == 3 {
                codes[r * dim] ^= 1; // one code step
            }
        }
    }
    let scale_byte = match format {
        MicrofloatFormat::Nvfp4 => 0x38u8, // E4M3 1.0
        _ => 127u8,                          // E8M0 1.0
    };
    let (weight_dtype, scale_dtype) = match format {
        MicrofloatFormat::Nvfp4 => ("U8", "F8_E4M3"),
        MicrofloatFormat::Mxfp4 => ("U8", "U8"),
        MicrofloatFormat::Mxfp8 => ("F8_E4M3", "U8"),
    };
    let spec = || {
        AnyWeightMatrixSpec::MicrofloatSpec(MicrofloatSpec {
            ty: Default::default(),
            bits,
            group_size: group as u32,
            scale_mode: match format {
                MicrofloatFormat::Nvfp4 => MicrofloatScaleMode::Nvfp4,
                MicrofloatFormat::Mxfp4 => MicrofloatScaleMode::Mxfp4,
                MicrofloatFormat::Mxfp8 => MicrofloatScaleMode::Mxfp8,
            },
            layout: Layout::OutputInput,
        })
    };
    let input = (0..vocab * dim).map(|_| gaussian(rng) * 0.1).collect::<Vec<_>>();
    let mut tensors = vec![("input_embedding.weights".to_string(), "BF16", vec![vocab, dim], bf16_bytes(&input))];
    let stacked = part_rows.len() > 1;
    let mut first = 0;
    for (index, &rows) in part_rows.iter().enumerate() {
        let prefix = if stacked { format!("output_embedding.parts.{index}") } else { "output_embedding".to_string() };
        let part = &codes[first * dim..(first + rows) * dim];
        let (packed, cols) = if fp4 {
            (part.chunks(2).map(|p| p[0] | (p[1] << 4)).collect::<Vec<u8>>(), dim / 2)
        } else {
            (part.to_vec(), dim)
        };
        tensors.push((format!("{prefix}.weights"), weight_dtype, vec![rows, cols], packed));
        tensors.push((format!("{prefix}.scales"), scale_dtype, vec![rows, dim / group], vec![scale_byte; rows * dim / group]));
        if format == MicrofloatFormat::Nvfp4 {
            tensors.push((format!("{prefix}.global_scale"), "F32", vec![1], 1.0f32.to_le_bytes().to_vec()));
        }
        first += rows;
    }
    let output_spec = if stacked {
        AnyWeightMatrixSpec::OutputStackSpec(OutputStackSpec {
            ty: Default::default(),
            parts: part_rows.iter().map(|&rows| OutputStackPart { rows: rows as u32, spec: spec() }).collect(),
            has_row_positions: false,
        })
    } else {
        spec()
    };
    Synthetic {
        tensors,
        metadata: vec![
            ("input_embedding.spec".into(), dense_spec(Layout::InputOutput)),
            ("output_embedding.spec".into(), serde_json::to_string(&output_spec).unwrap()),
        ],
        config: untied_config(),
    }
}

fn argmax(logits: &[bf16]) -> usize {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if v.to_f32() > logits[best].to_f32() {
            best = i;
        }
    }
    best
}

/// Runs full and screened readout for `batch` rows of `xs` and returns both logit tables.
fn run<B: Backend>(
    context: &B::Context,
    embedding: &Embedding<B>,
    xs: &[&Vec<f32>],
) -> (Vec<bf16>, Vec<bf16>) {
    let flat: Vec<bf16> = xs.iter().flat_map(|x| x.iter().map(|v| bf16::from_f32(*v))).collect();
    let input = create_buffer_with_data::<B, bf16>(context, &flat);
    let mut cb = context.create_command_buffer(None, None).unwrap();
    let batch = xs.len() as u32;
    let full =
        embedding.encode_readout(&input, batch, embedding.vocab_size(), None::<&B::GlobalGpuBuffer>, true, &mut cb).unwrap();
    let screened = embedding.encode_readout_screened(&input, batch, &mut cb).unwrap();
    submit_command_buffer(cb);
    let read = |b: &B::ScratchBuffer| buffer_to_vec::<B, bf16>(context, &buffer_readback::<B>(context, b));
    (read(&full), read(&screened))
}

fn check_single_row<B: Backend>(
    context: &B::Context,
    embedding: &Embedding<B>,
    planted: &[Vec<f32>],
    dim: usize,
    label: &str,
) {
    assert!(embedding.has_screened_head(), "{label}: no screen was built");
    let mut rng = SmallRng::seed_from_u64(99);
    let random: Vec<Vec<f32>> = planted_inputs(&mut rng, dim, 56);
    let mut pruned = 0usize;
    for x in planted.iter().chain(&random) {
        let (full, screened) = run::<B>(context, embedding, &[x]);
        for (i, (f, s)) in full.iter().zip(&screened).enumerate() {
            if s.to_f32() == f32::NEG_INFINITY && f.to_f32() != f32::NEG_INFINITY {
                pruned += 1;
            } else {
                assert_eq!(s.to_bits(), f.to_bits(), "{label}: logit {i} differs from the full readout");
            }
        }
        assert_eq!(argmax(&screened), argmax(&full), "{label}: greedy token differs");
    }
    assert!(pruned > 0, "{label}: the screen pruned nothing");
}

fn check_batched_uses_full_readout<B: Backend>(
    context: &B::Context,
    embedding: &Embedding<B>,
    planted: &[Vec<f32>],
    label: &str,
) {
    let (full, screened) = run::<B>(context, embedding, &[&planted[0], &planted[1]]);
    assert_eq!(full.len(), screened.len());
    assert!(
        full.iter().zip(&screened).all(|(f, s)| f.to_bits() == s.to_bits()),
        "{label}: two-row screened readout is not bitwise identical to the full readout"
    );
}

/// 1..=8 rows on a head whose shared-list gathered readout has the full readout's tiling: every screened logit is
/// -inf or bitwise equal to the full readout's at the same batch size, and the per-row greedy argmax is equal.
fn check_multi_row<B: Backend>(
    context: &B::Context,
    embedding: &Embedding<B>,
    planted: &[Vec<f32>],
    dim: usize,
    label: &str,
) {
    assert!(embedding.has_screened_head(), "{label}: no screen was built");
    let vocab = embedding.vocab_size() as usize;
    let mut rng = SmallRng::seed_from_u64(123);
    let random: Vec<Vec<f32>> = planted_inputs(&mut rng, dim, 16);
    for rows in 1..=8usize {
        let mut pruned = 0usize;
        assert!(embedding.screened_head_supports_rows(rows as u32), "{label}: {rows} rows must use the screen");
        // Each batch row is a different planted input (their winner rows differ), then random ones, then a mix.
        let mut batches: Vec<Vec<&Vec<f32>>> = Vec::new();
        for start in 0..planted.len() {
            batches.push((0..rows).map(|i| &planted[(start + i) % planted.len()]).collect());
        }
        for chunk in random.chunks(rows).filter(|chunk| chunk.len() == rows) {
            batches.push(chunk.iter().collect());
        }
        batches.push((0..rows).map(|i| if i % 2 == 0 { &planted[i] } else { &random[i] }).collect());
        for batch in &batches {
            let (full, screened) = run::<B>(context, embedding, batch);
            assert_eq!(full.len(), rows * vocab);
            for row in 0..rows {
                let (f, s) = (&full[row * vocab..(row + 1) * vocab], &screened[row * vocab..(row + 1) * vocab]);
                for (i, (f, s)) in f.iter().zip(s).enumerate() {
                    if s.to_f32() == f32::NEG_INFINITY && f.to_f32() != f32::NEG_INFINITY {
                        pruned += 1;
                    } else {
                        assert_eq!(s.to_bits(), f.to_bits(), "{label}: m={rows} row {row} logit {i} differs");
                    }
                }
                assert_eq!(argmax(s), argmax(f), "{label}: m={rows} row {row} greedy token differs");
            }
        }
        assert!(pruned > 0, "{label}: m={rows}: the screen pruned nothing");
    }
}

#[uzu_test]
fn screened_readout_matches_full_readout_dense_bf16_tied() {
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let dim = 2048;
        let mut rng = SmallRng::seed_from_u64(1);
        let planted = planted_inputs(&mut rng, dim, 8);
        let embedding = load::<B>(&context, &dense_tied(dim, &planted, &mut rng), dim, VOCAB);
        check_single_row::<B>(&context, &embedding, &planted, dim, "dense bf16 tied");
        assert!(!embedding.screened_head_supports_rows(2), "dense tied heads keep the single-row restriction");
        check_batched_uses_full_readout::<B>(&context, &embedding, &planted, "dense bf16 tied");
    });
}

#[uzu_test]
fn screened_readout_matches_full_readout_mxfp8_untied() {
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let dim = 1024;
        let mut rng = SmallRng::seed_from_u64(2);
        let planted = planted_inputs(&mut rng, dim, 8);
        let embedding = load::<B>(&context, &mxfp8_untied(dim, &planted, &mut rng), dim, VOCAB);
        check_single_row::<B>(&context, &embedding, &planted, dim, "mxfp8 untied");
        check_multi_row::<B>(&context, &embedding, planted.as_slice(), dim, "mxfp8 untied");
    });
}

/// Format, vocabulary and part layout variants of the untied microfloat head, 1..=8 rows each.
fn check_variant(
    format: MicrofloatFormat,
    vocab: usize,
    part_rows: &[usize],
    label: &str,
) {
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let dim = 1024;
        let mut rng = SmallRng::seed_from_u64(7 + vocab as u64 + part_rows.len() as u64);
        let planted = planted_inputs(&mut rng, dim, 8);
        let synthetic = microfloat_untied(format, vocab, dim, part_rows, &planted, &mut rng);
        let embedding = load::<B>(&context, &synthetic, dim, vocab);
        check_multi_row::<B>(&context, &embedding, planted.as_slice(), dim, label);
    });
}

/// Real heads have more than 8192 rows (bf16 GEMV `rows_per_sg = 4`).
#[uzu_test]
fn screened_readout_matches_full_readout_mxfp8_untied_large_vocabulary() {
    check_variant(MicrofloatFormat::Mxfp8, 16384, &[16384], "mxfp8 untied 16384");
}

#[uzu_test]
fn screened_readout_matches_full_readout_mxfp4_untied_large_vocabulary() {
    check_variant(MicrofloatFormat::Mxfp4, 12288, &[12288], "mxfp4 untied 12288");
}

#[uzu_test]
fn screened_readout_matches_full_readout_nvfp4_untied() {
    check_variant(MicrofloatFormat::Nvfp4, VOCAB, &[VOCAB], "nvfp4 untied");
}

#[uzu_test]
fn screened_readout_matches_full_readout_nvfp4_untied_large_vocabulary() {
    check_variant(MicrofloatFormat::Nvfp4, 12288, &[12288], "nvfp4 untied 12288");
}

/// Two parts: the second starts at row 1536 (`first_row != 0`, `row_count != vocab`).
#[uzu_test]
fn screened_readout_matches_full_readout_mxfp8_two_part_stack() {
    check_variant(MicrofloatFormat::Mxfp8, VOCAB, &[1536, VOCAB - 1536], "mxfp8 two-part stack");
}

#[uzu_test]
fn screened_readout_matches_full_readout_nvfp4_two_part_stack_large_vocabulary() {
    check_variant(MicrofloatFormat::Nvfp4, 12288, &[5000, 12288 - 5000], "nvfp4 two-part stack 12288");
}

/// Load-time kernel check (ADR-022) on synthetic heads: exact screens pass every supported row count; narrowing the
/// mask restricts `screened_head_supports_rows`, and an empty mask drops the screen so the full head serves.
#[uzu_test]
fn kernel_check_passes_exact_screens_and_narrowing_falls_back() {
    use crate::{
        encodable_block::screened_head_check::{ALL_ROWS_ALLOWED, check_screened_head},
        engine::kernel_check_config::KernelCheckMode,
    };
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let dim = 1024;
        let mut rng = SmallRng::seed_from_u64(31);
        let planted = planted_inputs(&mut rng, dim, 8);
        // The head source is gone after load, so the probes are the planted inputs (winners, ties, near-ties) plus
        // random ones; on real weights `build_probes` derives them from the head rows.
        let probes: Vec<Vec<f32>> = planted.iter().cloned().chain(planted_inputs(&mut rng, dim, 8)).collect();

        let mut tied = load::<B>(&context, &dense_tied(dim, &planted, &mut rng), dim, VOCAB);
        let mask = block_on(check_screened_head(&tied, &context, &probes, DataType::BF16, KernelCheckMode::Check, 8));
        assert_eq!(mask, 0b10, "a dense tied head serves one row only");
        assert_eq!(
            block_on(check_screened_head(&tied, &context, &probes, DataType::BF16, KernelCheckMode::Off, 8)),
            ALL_ROWS_ALLOWED
        );
        tied.apply_screened_rows_allowed(0);
        assert!(!tied.has_screened_head(), "an empty mask drops the screen");
        let (full, screened) = run::<B>(&context, &tied, &[&planted[0]]);
        assert!(full.iter().zip(&screened).all(|(f, s)| f.to_bits() == s.to_bits()), "fallback is the full readout");

        let mut untied = load::<B>(&context, &mxfp8_untied(dim, &planted, &mut rng), dim, VOCAB);
        let mask = block_on(check_screened_head(&untied, &context, &probes, DataType::BF16, KernelCheckMode::Check, 8));
        assert_eq!(mask, ALL_ROWS_ALLOWED, "an exact untied microfloat screen passes 1..=8 rows");
        let capped = block_on(check_screened_head(&untied, &context, &probes, DataType::BF16, KernelCheckMode::Check, 2));
        assert_eq!(capped, 0b110, "row counts above the max-rows cap are not checked and stay out of the mask");
        untied.apply_screened_rows_allowed(0b110);
        assert!(untied.has_screened_head());
        assert!(untied.screened_head_supports_rows(1) && untied.screened_head_supports_rows(2));
        assert!(!untied.screened_head_supports_rows(3), "row counts outside the mask use the full readout");
        let (full, screened) = run::<B>(&context, &untied, &[&planted[0], &planted[1], &planted[2]]);
        assert!(full.iter().zip(&screened).all(|(f, s)| f.to_bits() == s.to_bits()));
    });
}
