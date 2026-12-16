use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use futures::executor::block_on;
use half::bf16;
use serde_json::json;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{Backend, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context},
        cpu::Cpu,
    },
    config::{
        activation::{AnyActivation, silu::SiLU},
        linear::LinearConfig,
        mlp::{AnyMLPConfig, dense_mlp::DenseMLPConfig},
        normalization::{NormalizationConfig, UpcastMode},
        residual::{AnyResidualConfig, additive::AdditiveResidualConfig, gated::GatedResidualConfig},
        rope::{AnyRoPEConfig, unscaled_rope::UnscaledRoPEConfig},
        token_mixer::{
            AnyTokenMixerConfig,
            attention::{AttentionConfig, HeadNormConfig},
            convolutions::SeparableCausalConvConfig,
            delta_net::DeltaNetConfig,
            short_conv::ShortConvConfig,
        },
        transformer::TransformerConfig,
        transformer_layer::{MixerSublayerConfig, MlpSublayerConfig, SublayerConfigCommon, TransformerLayerConfig},
    },
    data_type::DataType,
    encodable_block::{batch_topology::BatchTopology, transformer::Transformer},
    safetensors::ParameterLoader,
    tests::{
        assert::assert_parity,
        helpers::{create_context, for_each_non_cpu_backend},
    },
    utils::size_for_shape::size_for_shape,
};

const FULL_PRECISION_SPEC: &str = r#"{"type": "FullPrecisionSpec", "layout": "output_input"}"#;
const COSINE_SIMILARITY_MIN: f64 = 0.9995;

static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(0);

struct SafetensorsBuilder {
    metadata: serde_json::Map<String, serde_json::Value>,
    tensors: serde_json::Map<String, serde_json::Value>,
    data: Vec<u8>,
    seed: u64,
}

impl SafetensorsBuilder {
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
        let id = NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("uzu-{tag}-{}-{id}.safetensors", std::process::id()));
        let mut bytes = Vec::with_capacity(8 + header.len() + self.data.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&self.data);
        fs::write(&path, bytes).expect("write synthetic safetensors");
        path
    }
}

fn rms_norm_config(scale_offset: Option<f32>) -> NormalizationConfig {
    NormalizationConfig {
        epsilon: 1e-6,
        scale_offset,
        upcast_mode: UpcastMode::OnlyNormalization,
        subtract_mean: false,
        has_scale: true,
        has_biases: false,
    }
}

fn swiglu_mlp_config() -> AnyMLPConfig {
    AnyMLPConfig::DenseMLPConfig(DenseMLPConfig::unclipped(
        LinearConfig {},
        AnyActivation::SiLU(SiLU::default()),
        false,
        false,
    ))
}

fn common_sublayer(
    pre_norm: bool,
    post_norm: bool,
) -> SublayerConfigCommon {
    SublayerConfigCommon {
        pre_norm_config: pre_norm.then(|| rms_norm_config(None)),
        conv_config: None,
        post_norm_config: post_norm.then(|| rms_norm_config(None)),
        connection_config: None,
        output_conv_config: None,
    }
}

fn unscaled_rope_config(
    head_dim: u32,
    base: f32,
    max_sequence_length: u32,
) -> AnyRoPEConfig {
    AnyRoPEConfig::UnscaledRoPEConfig(UnscaledRoPEConfig {
        ty: Default::default(),
        base,
        max_sequence_length,
        head_dim,
    })
}

fn cosine_similarity(
    a: &[bf16],
    b: &[bf16],
) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut norm_a, mut norm_b) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x.to_f32());
        let yf = f64::from(y.to_f32());
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    assert!(norm_a > 0.0 && norm_b > 0.0, "degenerate zero output vector");
    dot / (norm_a.sqrt() * norm_b.sqrt())
}

fn synthetic_activations(
    rows: u32,
    model_dim: u32,
    offset: f32,
) -> Vec<bf16> {
    (0..rows as usize * model_dim as usize).map(|i| bf16::from_f32(0.5 * ((i as f32 * 0.19 + offset).sin()))).collect()
}

fn run_prefill_and_decode<B: Backend>(
    config: &TransformerConfig,
    weights_path: &PathBuf,
    prefill_input: &[bf16],
    decode_input: &[bf16],
) -> (Vec<bf16>, Vec<bf16>) {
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

    let mut state = transformer.create_empty_state(Some(512), &context).expect("create TransformerState");
    let allocation_pool = context.create_allocation_pool();

    let mut run_step = |input: &[bf16], seq_len: u32| -> Vec<bf16> {
        state.prepare(state.context_length(), seq_len).expect("prepare state");
        let mut command_buffer =
            context.create_command_buffer(None, Some(allocation_pool.clone())).expect("create command buffer");
        let input_bytes = size_for_shape(&[seq_len, config.model_dim], DataType::BF16);
        let mut scratch = command_buffer.allocate_scratch(input_bytes).expect("allocate input scratch");
        let input_const = command_buffer.allocate_constant_from_slice(input).expect("allocate constant input");
        command_buffer.encode_copy(&input_const, &mut scratch);

        let batch = BatchTopology::flat(seq_len);
        let output = transformer
            .encode(
                scratch,
                None::<&B::ScratchBuffer>,
                &batch,
                Some((0..seq_len).into()),
                Some(&mut state),
                &mut command_buffer,
            )
            .unwrap_or_else(|e| panic!("encode Transformer failed: {e}"));
        state.encode_accept(&batch, &(0..seq_len).collect::<Box<[u32]>>(), &mut command_buffer).expect("encode_accept");

        let out_buf = output.output.expect("transformer output");
        let mut readback = context.create_buffer_gpu(input_bytes).expect("allocate readback buffer");
        command_buffer.encode_copy((&out_buf).subrange(..input_bytes), &mut readback);
        drop(input_const);
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).expect("wait command buffer");
        block_on(context.copyout::<bf16>(&readback)).expect("copyout output")
    };

    let prefill_seq_len = (prefill_input.len() / config.model_dim as usize) as u32;
    let decode_seq_len = (decode_input.len() / config.model_dim as usize) as u32;
    let prefill_out = run_step(prefill_input, prefill_seq_len);
    let decode_out = run_step(decode_input, decode_seq_len);
    (prefill_out, decode_out)
}

fn assert_block_parity(
    name: &str,
    config: &TransformerConfig,
    weights_path: &PathBuf,
    prefill_len: u32,
) {
    let prefill_input = synthetic_activations(prefill_len, config.model_dim, 0.3);
    let decode_input = synthetic_activations(1, config.model_dim, 4.7);

    let (cpu_prefill, cpu_decode) = run_prefill_and_decode::<Cpu>(config, weights_path, &prefill_input, &decode_input);
    assert!(cpu_prefill.iter().all(|v| v.to_f32().is_finite()), "{name} CPU prefill produced non-finite output");
    assert!(cpu_decode.iter().all(|v| v.to_f32().is_finite()), "{name} CPU decode produced non-finite output");

    for_each_non_cpu_backend!(|B| {
        let (gpu_prefill, gpu_decode) =
            run_prefill_and_decode::<B>(config, weights_path, &prefill_input, &decode_input);
        let prefill_cos = cosine_similarity(&cpu_prefill, &gpu_prefill);
        let decode_cos = cosine_similarity(&cpu_decode, &gpu_decode);
        assert!(
            prefill_cos > COSINE_SIMILARITY_MIN,
            "{name} prefill cosine similarity {prefill_cos:.6} <= {COSINE_SIMILARITY_MIN}"
        );
        assert!(
            decode_cos > COSINE_SIMILARITY_MIN,
            "{name} decode cosine similarity {decode_cos:.6} <= {COSINE_SIMILARITY_MIN}"
        );
        assert_parity(&format!("{name} prefill"), &cpu_prefill, &gpu_prefill, 0.20, 0.20);
        assert_parity(&format!("{name} decode"), &cpu_decode, &gpu_decode, 0.20, 0.20);
    });
}

/// Synthetic LFM3-style block:
/// - Layer 0: ShortConv (kernel_size=7, no bias, no RoPE) + Sandwich RMSNorm -> SwiGLU MLP + Sandwich RMSNorm
/// - Layer 1: Global Full-Attention (head_dim=128, partial RoPE rope_dim=64, theta=1_000_000) + Sandwich RMSNorm -> SwiGLU MLP + Sandwich RMSNorm
/// - Layer 2: SWA Attention (window=256, head_dim=128, full RoPE rope_dim=128, theta=10_000) + Sandwich RMSNorm -> SwiGLU MLP + Sandwich RMSNorm
#[uzu_test]
fn lfm3_block_prefill_decode_parity() {
    let model_dim = 256u32;
    let hidden_dim = 512u32;
    let num_heads = 4u32;
    let num_groups = 2u32;
    let head_dim = 128u32;
    let kernel_size = 7u32;

    let attn_config = |sliding_window_size: Option<u32>| AttentionConfig {
        ty: Default::default(),
        qkvg_projection_config: LinearConfig {},
        out_projection_config: LinearConfig {},
        query_norm_config: None,
        key_norm_config: None,
        num_heads,
        num_groups,
        head_dim,
        is_causal: true,
        scale: None,
        sliding_window_size,
        logit_soft_cap: None,
        has_sinks: false,
        has_qkvg_biases: false,
        has_out_biases: false,
        has_gate: false,
        has_per_head_gate: false,
        normalize_values: false,
        is_kv_sharing: false,
        log_scaling_config: None,
        stacked_projection_config: None,
    };

    let config = TransformerConfig {
        residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
        layer_configs: Box::new([
            // Layer 0: ShortConv (conv_L_cache = 7) + Sandwich RMSNorm + SwiGLU MLP
            TransformerLayerConfig {
                prologue_configs: [].into(),
                mixer: MixerSublayerConfig {
                    common: common_sublayer(true, true),
                    body_config: AnyTokenMixerConfig::ShortConvConfig(ShortConvConfig {
                        ty: Default::default(),
                        in_projection_config: LinearConfig {},
                        conv_config: SeparableCausalConvConfig {
                            has_biases: false,
                        },
                        out_projection_config: LinearConfig {},
                        kernel_size,
                    }),
                },
                mlp: MlpSublayerConfig {
                    common: common_sublayer(true, true),
                    body_config: swiglu_mlp_config(),
                },
                epilogue_configs: [].into(),
                hidden_dim: None,
                kv_source_layer_index: None,
                rope_config: None,
            },
            // Layer 1: Global Full-Attention with partial RoPE (rope_dim = 64, head_dim = 128, theta = 1_000_000)
            TransformerLayerConfig {
                prologue_configs: [].into(),
                mixer: MixerSublayerConfig {
                    common: common_sublayer(true, true),
                    body_config: AnyTokenMixerConfig::AttentionConfig(attn_config(None)),
                },
                mlp: MlpSublayerConfig {
                    common: common_sublayer(true, true),
                    body_config: swiglu_mlp_config(),
                },
                epilogue_configs: [].into(),
                hidden_dim: None,
                kv_source_layer_index: None,
                rope_config: Some(unscaled_rope_config(64, 1_000_000.0, 4096)),
            },
            // Layer 2: SWA Attention (window = 256, rope_dim = 128, head_dim = 128, theta = 10_000)
            TransformerLayerConfig {
                prologue_configs: [].into(),
                mixer: MixerSublayerConfig {
                    common: common_sublayer(true, true),
                    body_config: AnyTokenMixerConfig::AttentionConfig(attn_config(Some(256))),
                },
                mlp: MlpSublayerConfig {
                    common: common_sublayer(true, true),
                    body_config: swiglu_mlp_config(),
                },
                epilogue_configs: [].into(),
                hidden_dim: None,
                kv_source_layer_index: None,
                rope_config: Some(unscaled_rope_config(128, 10_000.0, 4096)),
            },
        ]),
        output_norm_config: Some(rms_norm_config(None)),
        model_dim,
        hidden_dim,
        layer_order: None,
    };

    let mut builder = SafetensorsBuilder::new();
    let linear_scale = 0.15f32;

    // Layer 0: ShortConv
    builder.add_f32_scales("layers.0.mixer.pre_norm.scales", &[model_dim], 1.0, 0.08);
    builder.add_f32_scales("layers.0.mixer.post_norm.scales", &[model_dim], 1.0, 0.08);
    builder.add_bf16_linear("layers.0.mixer.body.in_projection", model_dim * 3, model_dim, linear_scale);
    builder.add_bf16_linear("layers.0.mixer.body.out_projection", model_dim, model_dim, linear_scale);
    builder.add_f32_scales("layers.0.mixer.body.conv.weights", &[model_dim, kernel_size], 0.15, 0.05);

    // Layers 1 & 2: Global + SWA Attention
    for layer_idx in [1usize, 2usize] {
        let qkv_out = (num_heads + 2 * num_groups) * head_dim;
        let attn_out_in = num_heads * head_dim;
        builder.add_f32_scales(&format!("layers.{layer_idx}.mixer.pre_norm.scales"), &[model_dim], 1.0, 0.08);
        builder.add_f32_scales(&format!("layers.{layer_idx}.mixer.post_norm.scales"), &[model_dim], 1.0, 0.08);
        builder.add_bf16_linear(
            &format!("layers.{layer_idx}.mixer.body.qkvg_projection"),
            qkv_out,
            model_dim,
            linear_scale,
        );
        builder.add_bf16_linear(
            &format!("layers.{layer_idx}.mixer.body.out_projection"),
            model_dim,
            attn_out_in,
            linear_scale,
        );
    }

    // SwiGLU MLP + Sandwich norms for all 3 layers
    for layer_idx in 0..3 {
        builder.add_f32_scales(&format!("layers.{layer_idx}.mlp.pre_norm.scales"), &[model_dim], 1.0, 0.08);
        builder.add_f32_scales(&format!("layers.{layer_idx}.mlp.post_norm.scales"), &[model_dim], 1.0, 0.08);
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

    builder.add_f32_scales("output_norm.scales", &[model_dim], 1.0, 0.08);

    let weights_path = builder.write_temp("lfm3-parity");
    assert_block_parity("LFM3", &config, &weights_path, 8);
    let _ = fs::remove_file(&weights_path);
}

/// Synthetic Qwen4-style block:
/// - GatedResidual (4 streams, rank-256)
/// - Layer 0: DeltaNet (head_dim=128, value_head_dim=128, kernel_size=4) + SwiGLU MLP
/// - Layer 1: Attention (head_dim=256, rope_dim=64, has_gate=true, query/key norm with scale_offset=1.0) + SwiGLU MLP
#[uzu_test]
fn qwen4_block_prefill_decode_parity() {
    let model_dim = 256u32;
    let hidden_dim = 512u32;
    let stream_count = 4u32;
    let low_rank_dim = 256u32;
    let stream_dim = stream_count * model_dim;

    // DeltaNet params
    let dn_num_heads = 4u32;
    let dn_num_groups = 2u32;
    let dn_head_dim = 128u32;
    let dn_value_head_dim = 128u32;
    let dn_kernel_size = 4u32;
    let dn_key_dim = dn_num_groups * dn_head_dim;
    let dn_value_dim = dn_num_heads * dn_value_head_dim;
    let dn_conv_dim = dn_key_dim * 2 + dn_value_dim;
    let dn_total_proj_dim = dn_conv_dim + dn_value_dim + dn_num_heads + dn_num_heads;

    // Attention params
    let attn_num_heads = 4u32;
    let attn_num_groups = 2u32;
    let attn_head_dim = 256u32;

    let gated_residual = GatedResidualConfig {
        ty: Default::default(),
        stream_count,
        low_rank_dim,
        norm_config: rms_norm_config(None),
        linear_config: LinearConfig {},
    };

    let config = TransformerConfig {
        residual_config: AnyResidualConfig::GatedResidualConfig(gated_residual),
        layer_configs: Box::new([
            // Layer 0: DeltaNet + SwiGLU MLP
            TransformerLayerConfig {
                prologue_configs: [].into(),
                mixer: MixerSublayerConfig {
                    common: common_sublayer(false, false),
                    body_config: AnyTokenMixerConfig::DeltaNetConfig(DeltaNetConfig {
                        ty: Default::default(),
                        in_proj_config: LinearConfig {},
                        conv_config: SeparableCausalConvConfig {
                            has_biases: false,
                        },
                        out_proj_config: LinearConfig {},
                        norm_config: rms_norm_config(None),
                        num_heads: dn_num_heads,
                        num_groups: dn_num_groups,
                        head_dim: dn_head_dim,
                        value_head_dim: dn_value_head_dim,
                        kernel_size: dn_kernel_size,
                        output_gate: AnyActivation::SiLU(SiLU::default()),
                    }),
                },
                mlp: MlpSublayerConfig {
                    common: common_sublayer(false, false),
                    body_config: swiglu_mlp_config(),
                },
                epilogue_configs: [].into(),
                hidden_dim: None,
                kv_source_layer_index: None,
                rope_config: None,
            },
            // Layer 1: Gated Attention with Q/K norm (scale_offset = 1.0) + partial RoPE (rope_dim = 64, head_dim = 256)
            TransformerLayerConfig {
                prologue_configs: [].into(),
                mixer: MixerSublayerConfig {
                    common: common_sublayer(false, false),
                    body_config: AnyTokenMixerConfig::AttentionConfig(AttentionConfig {
                        ty: Default::default(),
                        qkvg_projection_config: LinearConfig {},
                        out_projection_config: LinearConfig {},
                        query_norm_config: Some(HeadNormConfig::Normalization(rms_norm_config(Some(1.0)))),
                        key_norm_config: Some(HeadNormConfig::Normalization(rms_norm_config(Some(1.0)))),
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
                    common: common_sublayer(false, false),
                    body_config: swiglu_mlp_config(),
                },
                epilogue_configs: [].into(),
                hidden_dim: None,
                kv_source_layer_index: None,
                rope_config: Some(unscaled_rope_config(64, 1_000_000.0, 4096)),
            },
        ]),
        output_norm_config: Some(rms_norm_config(None)),
        model_dim,
        hidden_dim,
        layer_order: None,
    };

    let mut builder = SafetensorsBuilder::new();
    let linear_scale = 0.04f32;

    let add_gated_connection = |b: &mut SafetensorsBuilder, prefix: &str| {
        b.add_f32_scales(&format!("{prefix}.reader.norm.scales"), &[stream_count, model_dim], 1.0, 0.08);
        b.add_bf16_linear(&format!("{prefix}.reader.down_projection"), low_rank_dim, stream_dim, linear_scale);
        b.add_bf16_linear(&format!("{prefix}.reader.up_projection"), stream_dim, low_rank_dim, linear_scale);
        b.add_bf16_linear(&format!("{prefix}.injection"), stream_count, stream_dim, linear_scale);
    };

    // Layer 0: DeltaNet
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

    // Layer 1: Gated Attention with Q/K norm (scale_offset = 1.0)
    add_gated_connection(&mut builder, "layers.1.mixer.connection");
    let qkvg_out = (attn_num_heads * 2 + 2 * attn_num_groups) * attn_head_dim;
    let attn_out_in = attn_num_heads * attn_head_dim;
    builder.add_bf16_linear("layers.1.mixer.body.qkvg_projection", qkvg_out, model_dim, linear_scale);
    builder.add_bf16_linear("layers.1.mixer.body.out_projection", model_dim, attn_out_in, linear_scale);
    builder.add_f32_scales("layers.1.mixer.body.query_norm.scales", &[attn_head_dim], 0.0, 0.1);
    builder.add_f32_scales("layers.1.mixer.body.key_norm.scales", &[attn_head_dim], 0.0, 0.1);

    // MLPs + connections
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

    // Residual head + output norm
    builder.add_f32_scales("residual_head.reader.norm.scales", &[stream_count, model_dim], 1.0, 0.08);
    builder.add_bf16_linear("residual_head.reader.down_projection", low_rank_dim, stream_dim, linear_scale);
    builder.add_bf16_linear("residual_head.reader.up_projection", stream_dim, low_rank_dim, linear_scale);
    builder.add_f32_scales("output_norm.scales", &[model_dim], 1.0, 0.08);

    let weights_path = builder.write_temp("qwen4-parity");
    assert_block_parity("Qwen4", &config, &weights_path, 8);
    let _ = fs::remove_file(&weights_path);
}
