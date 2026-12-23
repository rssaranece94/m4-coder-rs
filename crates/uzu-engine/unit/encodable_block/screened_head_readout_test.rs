//! Embedding-level checks of the screened readout against the full readout on synthetic heads (Metal).
use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{Backend, Context},
    config::{
        embedding::{AnyEmbeddingConfig, tied_embedding::TiedEmbeddingConfig, untied_embedding::UntiedEmbeddingConfig},
        weight_matrix::{
            Layout,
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
        block_on(Embedding::new(VOCAB as u32, dim as u32, DataType::BF16, &synthetic.config, &loader.tree(), context))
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
    let group = 32;
    let mut codes: Vec<u8> = (0..VOCAB * dim).map(|_| e4m3_code(gaussian(rng) * 0.5)).collect();
    let scales = vec![127u8; VOCAB * dim / group];
    for (i, x) in planted.iter().enumerate() {
        let rows = [100 + i * 40, 120 + i * 40, 3000 + i * 10, 3001 + i * 10];
        for (k, &r) in rows.iter().enumerate() {
            for c in 0..dim {
                codes[r * dim + c] = e4m3_code(x[c]);
            }
            if k == 3 {
                codes[r * dim] ^= 1; // one E4M3 ulp
            }
        }
    }
    let input = (0..VOCAB * dim).map(|_| gaussian(rng) * 0.1).collect::<Vec<_>>();
    Synthetic {
        tensors: vec![
            ("input_embedding.weights".into(), "BF16", vec![VOCAB, dim], bf16_bytes(&input)),
            ("output_embedding.weights".into(), "F8_E4M3", vec![VOCAB, dim], codes),
            ("output_embedding.scales".into(), "U8", vec![VOCAB, dim / group], scales),
        ],
        metadata: vec![
            ("input_embedding.spec".into(), dense_spec(Layout::InputOutput)),
            (
                "output_embedding.spec".into(),
                serde_json::to_string(&MicrofloatSpec {
                    ty: Default::default(),
                    bits: 8,
                    group_size: 32,
                    scale_mode: MicrofloatScaleMode::Mxfp8,
                    layout: Layout::OutputInput,
                })
                .unwrap(),
            ),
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
        embedding.encode_readout(&input, batch, VOCAB as u32, None::<&B::GlobalGpuBuffer>, true, &mut cb).unwrap();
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

#[uzu_test]
fn screened_readout_matches_full_readout_dense_bf16_tied() {
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let dim = 2048;
        let mut rng = SmallRng::seed_from_u64(1);
        let planted = planted_inputs(&mut rng, dim, 8);
        let embedding = load::<B>(&context, &dense_tied(dim, &planted, &mut rng), dim);
        check_single_row::<B>(&context, &embedding, &planted, dim, "dense bf16 tied");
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
        let embedding = load::<B>(&context, &mxfp8_untied(dim, &planted, &mut rng), dim);
        check_single_row::<B>(&context, &embedding, &planted, dim, "mxfp8 untied");
        check_batched_uses_full_readout::<B>(&context, &embedding, &planted, "mxfp8 untied");
    });
}
