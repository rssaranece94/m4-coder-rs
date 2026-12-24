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
    backends::common::{
        Backend, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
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
    encodable_block::{
        batch_topology::BatchTopology,
        mixer::LayerStateSnapshot,
        transformer::{Transformer, TransformerState},
    },
    safetensors::ParameterLoader,
    tests::helpers::{create_context, for_each_backend},
    utils::size_for_shape::size_for_shape,
};

const FULL_PRECISION_SPEC: &str = r#"{"type": "FullPrecisionSpec", "layout": "output_input"}"#;

static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(0);

pub(crate) struct SafetensorsBuilder {
    metadata: serde_json::Map<String, serde_json::Value>,
    tensors: serde_json::Map<String, serde_json::Value>,
    data: Vec<u8>,
    seed: u64,
}

impl SafetensorsBuilder {
    pub(crate) fn new() -> Self {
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

    pub(crate) fn add_bf16_linear(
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

    pub(crate) fn write_temp(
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

pub(crate) fn unscaled_rope_config(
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

fn synthetic_activations(
    rows: u32,
    model_dim: u32,
    offset: f32,
) -> Vec<bf16> {
    (0..rows as usize * model_dim as usize).map(|i| bf16::from_f32(0.5 * ((i as f32 * 0.19 + offset).sin()))).collect()
}

fn run_step<B: Backend>(
    context: &B::Context,
    allocation_pool: &std::sync::Arc<B::AllocationPool>,
    transformer: &Transformer<B>,
    state: &mut TransformerState<B>,
    model_dim: u32,
    input: &[bf16],
    seq_len: u32,
) -> Vec<bf16> {
    state.prepare(state.context_length(), seq_len).expect("prepare state");
    let mut command_buffer =
        context.create_command_buffer(None, Some(allocation_pool.clone())).expect("create command buffer");
    let input_bytes = size_for_shape(&[seq_len, model_dim], DataType::BF16);
    let mut scratch = command_buffer.allocate_scratch(input_bytes).expect("allocate input scratch");
    let input_const = command_buffer.allocate_constant_from_slice(input).expect("allocate constant input");
    command_buffer.encode_copy(&input_const, &mut scratch);

    let batch = BatchTopology::flat(seq_len);
    let output = transformer
        .encode(scratch, None::<&B::ScratchBuffer>, &batch, Some((0..seq_len).into()), Some(state), &mut command_buffer)
        .unwrap_or_else(|e| panic!("encode Transformer failed: {e}"));
    state.encode_accept(&batch, &(0..seq_len).collect::<Box<[u32]>>(), &mut command_buffer).expect("encode_accept");

    let out_buf = output.output.expect("transformer output");
    let mut readback = context.create_buffer_gpu(input_bytes).expect("allocate readback buffer");
    command_buffer.encode_copy((&out_buf).subrange(..input_bytes), &mut readback);
    drop(input_const);
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).expect("wait command buffer");
    block_on(context.copyout::<bf16>(&readback)).expect("copyout output")
}

fn assert_bit_exact(
    label: &str,
    expected: &[bf16],
    actual: &[bf16],
) {
    assert_eq!(expected.len(), actual.len(), "{label} length mismatch");
    for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
        assert_eq!(
            e.to_bits(),
            a.to_bits(),
            "{label} mismatch at element {i}: expected {e:?} (0x{:04x}), got {a:?} (0x{:04x})",
            e.to_bits(),
            a.to_bits()
        );
    }
}

fn verify_snapshot_rewind_bit_exact<B: Backend>(
    name: &str,
    config: &TransformerConfig,
    weights_path: &PathBuf,
) {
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

    let allocation_pool = context.create_allocation_pool();
    let prefill_6 = synthetic_activations(6, config.model_dim, 0.3);
    let divergent_4 = synthetic_activations(4, config.model_dim, 9.1);
    let target_3 = synthetic_activations(3, config.model_dim, 4.7);

    // 1. Clean 6 + 3 reference run
    let mut ref_state = transformer.create_empty_state(Some(512), &context).expect("create ref TransformerState");
    let _ = run_step::<B>(&context, &allocation_pool, &transformer, &mut ref_state, config.model_dim, &prefill_6, 6);
    let ref_target_out =
        run_step::<B>(&context, &allocation_pool, &transformer, &mut ref_state, config.model_dim, &target_3, 3);

    // 2. Diverge & restore_cpu / rewind_to run
    let mut state = transformer.create_empty_state(Some(512), &context).expect("create TransformerState");
    let _ = run_step::<B>(&context, &allocation_pool, &transformer, &mut state, config.model_dim, &prefill_6, 6);
    assert_eq!(state.context_length(), 6);

    let snapshot_c0 = state.snapshot_cpu().expect("snapshot_cpu at C0");
    assert_eq!(snapshot_c0.context_length, 6);

    // Divergent branch (4 tokens)
    let _ = run_step::<B>(&context, &allocation_pool, &transformer, &mut state, config.model_dim, &divergent_4, 4);
    assert_eq!(state.context_length(), 10);

    // Restore back to C0
    state.restore_cpu(&snapshot_c0).expect("restore_cpu to C0");
    assert_eq!(state.context_length(), 6);

    // Run 3 target tokens and compare bit-exactly against clean 6+3 run
    let restored_target_out =
        run_step::<B>(&context, &allocation_pool, &transformer, &mut state, config.model_dim, &target_3, 3);
    assert_bit_exact(&format!("{name} ({}) CPU snapshot restore", B::NAME), &ref_target_out, &restored_target_out);

    // 3. Test GPU-to-GPU recurrent checkpointing + rewind_kv back to C0
    let mut gpu_state = transformer.create_empty_state(Some(512), &context).expect("create gpu TransformerState");
    let _ = run_step::<B>(&context, &allocation_pool, &transformer, &mut gpu_state, config.model_dim, &prefill_6, 6);

    // Allocate GPU checkpoint buffers for recurrent layers
    let mut gpu_checkpoints: Vec<Option<(B::GlobalGpuBuffer, Option<B::GlobalGpuBuffer>)>> = Vec::new();
    {
        let mut cb = context.create_command_buffer(None, Some(allocation_pool.clone())).expect("create cb");
        for layer_state in gpu_state.states() {
            let (conv_bytes, ssm_bytes) = layer_state.recurrent_byte_sizes();
            if conv_bytes > 0 {
                let mut conv_buf = context.create_buffer_gpu(conv_bytes).expect("alloc conv checkpoint");
                let mut ssm_buf =
                    (ssm_bytes > 0).then(|| context.create_buffer_gpu(ssm_bytes).expect("alloc ssm checkpoint"));
                let supported =
                    layer_state.snapshot_to_gpu(&mut conv_buf, ssm_buf.as_mut(), &mut cb).expect("snapshot_to_gpu");
                assert!(supported);
                gpu_checkpoints.push(Some((conv_buf, ssm_buf)));
            } else {
                gpu_checkpoints.push(None);
            }
        }
        block_on(cb.end_encoding().submit().wait_until_completed()).expect("wait gpu snapshot");
    }

    // Run divergent 4 tokens
    let _ = run_step::<B>(&context, &allocation_pool, &transformer, &mut gpu_state, config.model_dim, &divergent_4, 4);

    // Restore recurrent layers via restore_from_gpu and attention layers via rewind_kv (or CPU SWA ring if wrapped)
    {
        let mut cb = context.create_command_buffer(None, Some(allocation_pool.clone())).expect("create cb");
        for ((layer_state, checkpoint), layer_snap) in
            gpu_state.states_mut().iter_mut().zip(gpu_checkpoints.iter()).zip(snapshot_c0.layers.iter())
        {
            if let Some((conv_buf, ssm_buf)) = checkpoint {
                let supported =
                    layer_state.restore_from_gpu(conv_buf, ssm_buf.as_ref(), false, &mut cb).expect("restore_from_gpu");
                assert!(supported);
            } else if matches!(
                layer_snap,
                LayerStateSnapshot::Attention {
                    swa_ring: Some(_),
                    ..
                }
            ) {
                layer_state.restore_cpu(layer_snap).expect("restore SWA ring");
            } else {
                layer_state.rewind_kv(6, 6, false).expect("rewind_kv");
            }
        }
        block_on(cb.end_encoding().submit().wait_until_completed()).expect("wait gpu restore");
    }

    gpu_state.set_context_length(6);
    let gpu_restored_out =
        run_step::<B>(&context, &allocation_pool, &transformer, &mut gpu_state, config.model_dim, &target_3, 3);
    assert_bit_exact(&format!("{name} ({}) GPU snapshot restore", B::NAME), &ref_target_out, &gpu_restored_out);
}

fn build_lfm3_config_and_weights(
    swa_window: Option<u32>,
    tag: &str,
) -> (TransformerConfig, PathBuf) {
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
            TransformerLayerConfig {
                prologue_configs: [].into(),
                mixer: MixerSublayerConfig {
                    common: common_sublayer(true, true),
                    body_config: AnyTokenMixerConfig::AttentionConfig(attn_config(swa_window)),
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

    builder.add_f32_scales("layers.0.mixer.pre_norm.scales", &[model_dim], 1.0, 0.08);
    builder.add_f32_scales("layers.0.mixer.post_norm.scales", &[model_dim], 1.0, 0.08);
    builder.add_bf16_linear("layers.0.mixer.body.in_projection", model_dim * 3, model_dim, linear_scale);
    builder.add_bf16_linear("layers.0.mixer.body.out_projection", model_dim, model_dim, linear_scale);
    builder.add_f32_scales("layers.0.mixer.body.conv.weights", &[model_dim, kernel_size], 0.15, 0.05);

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
    let weights_path = builder.write_temp(tag);
    (config, weights_path)
}

pub(crate) fn build_qwen4_config_and_weights(tag: &str) -> (TransformerConfig, PathBuf) {
    let model_dim = 256u32;
    let hidden_dim = 512u32;
    let stream_count = 4u32;
    let low_rank_dim = 256u32;
    let stream_dim = stream_count * model_dim;

    let dn_num_heads = 4u32;
    let dn_num_groups = 2u32;
    let dn_head_dim = 128u32;
    let dn_value_head_dim = 128u32;
    let dn_kernel_size = 4u32;
    let dn_key_dim = dn_num_groups * dn_head_dim;
    let dn_value_dim = dn_num_heads * dn_value_head_dim;
    let dn_conv_dim = dn_key_dim * 2 + dn_value_dim;
    let dn_total_proj_dim = dn_conv_dim + dn_value_dim + dn_num_heads + dn_num_heads;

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

    add_gated_connection(&mut builder, "layers.1.mixer.connection");
    let qkvg_out = (attn_num_heads * 2 + 2 * attn_num_groups) * attn_head_dim;
    let attn_out_in = attn_num_heads * attn_head_dim;
    builder.add_bf16_linear("layers.1.mixer.body.qkvg_projection", qkvg_out, model_dim, linear_scale);
    builder.add_bf16_linear("layers.1.mixer.body.out_projection", model_dim, attn_out_in, linear_scale);
    builder.add_f32_scales("layers.1.mixer.body.query_norm.scales", &[attn_head_dim], 0.0, 0.1);
    builder.add_f32_scales("layers.1.mixer.body.key_norm.scales", &[attn_head_dim], 0.0, 0.1);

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

    builder.add_f32_scales("residual_head.reader.norm.scales", &[stream_count, model_dim], 1.0, 0.08);
    builder.add_bf16_linear("residual_head.reader.down_projection", low_rank_dim, stream_dim, linear_scale);
    builder.add_bf16_linear("residual_head.reader.up_projection", stream_dim, low_rank_dim, linear_scale);
    builder.add_f32_scales("output_norm.scales", &[model_dim], 1.0, 0.08);

    let weights_path = builder.write_temp(tag);
    (config, weights_path)
}

#[uzu_test]
fn state_snapshot_qwen4_deltanet_attention_bit_exact() {
    let (config, weights_path) = build_qwen4_config_and_weights("qwen4-snapshot");
    for_each_backend!(|B| {
        verify_snapshot_rewind_bit_exact::<B>("Qwen4", &config, &weights_path);
    });
    let _ = fs::remove_file(&weights_path);
}

#[uzu_test]
fn state_snapshot_lfm3_shortconv_attention_bit_exact() {
    let config = build_lfm3_config_and_weights(Some(256), "lfm3-snapshot");
    let (config, weights_path) = config;
    for_each_backend!(|B| {
        verify_snapshot_rewind_bit_exact::<B>("LFM3", &config, &weights_path);
    });
    let _ = fs::remove_file(&weights_path);
}

#[uzu_test]
fn state_snapshot_cpu_swa_ring_wrap_bit_exact() {
    // Window = 4, prefill = 6 wraps the ring before snapshot; divergent 4 overwrites the ring.
    // On Cpu, SwaRingSnapshot restores the ring contents bit-exactly.
    use crate::backends::cpu::Cpu;

    let (config, weights_path) = build_lfm3_config_and_weights(Some(4), "lfm3-swa-wrap");
    verify_snapshot_rewind_bit_exact::<Cpu>("LFM3-SWA-Wrap", &config, &weights_path);
    let _ = fs::remove_file(&weights_path);
}

#[cfg(backend = "metal")]
#[uzu_test]
fn state_snapshot_metal_sparse_page_reclaim() {
    use std::any::Any;

    use crate::{
        backends::{
            common::{DeviceCapabilities, SparseBuffer},
            metal::Metal,
        },
        encodable_block::mixer::{
            Mixer, MixerState,
            attention::{ATTENTION_SUFFIX_CAPACITY, Attention, AttentionState},
        },
    };

    let context = create_context::<Metal>();
    if !context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS) {
        return;
    }

    let model_dim = 1024u32;
    let num_heads = 8u32;
    let num_groups = 8u32;
    let head_dim = 128u32;

    let attn_config = AttentionConfig {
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
        sliding_window_size: None,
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

    let mut builder = SafetensorsBuilder::new();
    let qkv_out = (num_heads + 2 * num_groups) * head_dim;
    let attn_out_in = num_heads * head_dim;
    builder.add_bf16_linear("qkvg_projection", qkv_out, model_dim, 0.05);
    builder.add_bf16_linear("out_projection", model_dim, attn_out_in, 0.05);
    let weights_path = builder.write_temp("metal-sparse-reclaim");

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let attention = runtime.block_on(async {
        let loader = ParameterLoader::<Metal>::new(&weights_path, &context).await.expect("load safetensors");
        let rope_cfg = unscaled_rope_config(64, 10_000.0, 16_384);
        let (attn, _) =
            Attention::new(model_dim, DataType::BF16, Some(&rope_cfg), &attn_config, None, &loader.tree(), &context)
                .await
                .expect("construct Attention");
        loader.assert_all_tensors_read().expect("all tensors read");
        attn
    });

    let mut boxed_state = attention.create_empty_state(Some(8192), &context).expect("create AttentionState");
    let state = (boxed_state.as_mut() as &mut dyn Any).downcast_mut::<AttentionState<Metal>>().expect("AttentionState");

    let k_sparse = (state.kv.k_codes.as_ref() as &dyn Any)
        .downcast_ref::<<Metal as Backend>::SparseBuffer>()
        .expect("k_codes is MetalSparseBuffer");
    assert_eq!(k_sparse.mapped_page_count(), 0);

    // Map initial small prefix
    state.prepare(0, 64).expect("initial prepare");
    let initial_pages = (state.kv.k_codes.as_ref() as &dyn Any)
        .downcast_ref::<<Metal as Backend>::SparseBuffer>()
        .unwrap()
        .mapped_page_count();
    assert!(initial_pages > 0);

    // Advance past ATTENTION_SUFFIX_CAPACITY + >256 KiB boundary (8 kv heads * 128 = 1024 B/token -> 256 tokens/page).
    let divergent_ctx = ATTENTION_SUFFIX_CAPACITY + 1024;
    state.skip(divergent_ctx);
    state.prepare(divergent_ctx, 512).expect("divergent prepare");

    let peak_pages = (state.kv.k_codes.as_ref() as &dyn Any)
        .downcast_ref::<<Metal as Backend>::SparseBuffer>()
        .unwrap()
        .mapped_page_count();
    assert!(peak_pages > initial_pages, "expected peak_pages ({peak_pages}) > initial_pages ({initial_pages})");

    // Rewind to context_length = 0 with unmap_freed_sparse = true; should reclaim >256 KiB pages above keep_end.
    let bytes_reclaimed = state.rewind_kv(0, 0, true).expect("rewind_kv with unmap");
    assert!(bytes_reclaimed >= 256 * 1024, "expected >= 256 KiB reclaimed, got {bytes_reclaimed}");

    let post_rewind_pages = (state.kv.k_codes.as_ref() as &dyn Any)
        .downcast_ref::<<Metal as Backend>::SparseBuffer>()
        .unwrap()
        .mapped_page_count();
    assert!(post_rewind_pages < peak_pages, "expected mapped pages to drop from {peak_pages} to {post_rewind_pages}");

    let _ = fs::remove_file(&weights_path);
}

/// Runs a speculative (trie) pass of `rows` linear-chain rows on `state` and returns its batch, WITHOUT accepting it:
/// the state is left with an in-flight suffix, as it is during decode with a drafter while the next pass is queued.
fn run_draft_pass<B: Backend>(
    context: &B::Context,
    allocation_pool: &std::sync::Arc<B::AllocationPool>,
    transformer: &Transformer<B>,
    state: &mut TransformerState<B>,
    model_dim: u32,
    rows: u32,
) -> BatchTopology<B> {
    use crate::{
        backends::common::{CpuBuffer, GlobalBufferCpuGpu, gpu_types::trie::TrieNode},
        encodable_block::mixer::delta_net::chain_verify::linear_trie,
    };

    let nodes: Vec<TrieNode> = linear_trie(rows);
    let node_bytes: &[u8] = bytemuck::cast_slice(&nodes);
    let mut nodes_buffer = context.create_buffer_cpu_gpu(node_bytes.len()).expect("allocate trie nodes");
    nodes_buffer.as_slice_mut::<u8>()[..node_bytes.len()].copy_from_slice(node_bytes);
    let batch = BatchTopology::trie(nodes_buffer.handoff().expect("hand off trie nodes"), rows, true);

    state.prepare(state.context_length(), rows).expect("prepare state");
    let mut command_buffer =
        context.create_command_buffer(None, Some(allocation_pool.clone())).expect("create command buffer");
    let input = synthetic_activations(rows, model_dim, 2.3);
    let input_bytes = size_for_shape(&[rows, model_dim], DataType::BF16);
    let mut scratch = command_buffer.allocate_scratch(input_bytes).expect("allocate input scratch");
    let input_const = command_buffer.allocate_constant_from_slice(&input).expect("allocate constant input");
    command_buffer.encode_copy(&input_const, &mut scratch);
    let output = transformer
        .encode(scratch, None::<&B::ScratchBuffer>, &batch, Some((0..rows).into()), Some(state), &mut command_buffer)
        .unwrap_or_else(|e| panic!("encode draft pass failed: {e}"));
    drop(output);
    drop(input_const);
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).expect("wait draft pass");
    batch
}

/// Regression for the server crash "cannot snapshot ... with unaccepted suffix": during decode with a drafter the
/// prefix cache captured a checkpoint while a draft pass was still in flight. A pending draft must make the state
/// report an unaccepted suffix (so the stream skips the capture), and after the accept the state must snapshot again.
#[uzu_test]
fn draft_pass_blocks_snapshot_until_accepted() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use crate::tests::helpers::for_each_non_cpu_backend;

    let (config, weights_path) = build_qwen4_config_and_weights("qwen4-draft-suffix");
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
        let transformer = runtime.block_on(async {
            let loader = ParameterLoader::<B>::new(&weights_path, &context).await.expect("load synthetic safetensors");
            Transformer::new(DataType::BF16, DataType::BF16, None, &config, None, &loader.tree(), &context)
                .await
                .unwrap_or_else(|e| panic!("construct Transformer failed: {e}"))
        });
        let allocation_pool = context.create_allocation_pool();
        let mut state = transformer.create_empty_state(Some(512), &context).expect("create TransformerState");
        let prefill = synthetic_activations(6, config.model_dim, 0.3);
        let _ = run_step::<B>(&context, &allocation_pool, &transformer, &mut state, config.model_dim, &prefill, 6);
        assert!(!state.has_unaccepted_suffix(), "a fully accepted prefill leaves no suffix");

        let batch = run_draft_pass::<B>(&context, &allocation_pool, &transformer, &mut state, config.model_dim, 4);
        assert!(state.has_unaccepted_suffix(), "an un-accepted draft pass must be reported");
        let snapshot = catch_unwind(AssertUnwindSafe(|| state.snapshot_cpu()));
        let message = snapshot.err().and_then(|panic| panic.downcast_ref::<&str>().map(|s| s.to_string()));
        assert!(
            message.as_deref().is_some_and(|m| m.contains("unaccepted suffix")),
            "snapshotting mid-draft must hit the unaccepted-suffix assertion (the server crash), got {message:?}"
        );

        // Accept the first two draft rows: the state is consistent again and snapshots.
        let mut command_buffer =
            context.create_command_buffer(None, Some(allocation_pool.clone())).expect("create command buffer");
        state.encode_accept(&batch, &[0, 1], &mut command_buffer).expect("accept draft rows");
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).expect("wait accept");
        assert!(!state.has_unaccepted_suffix(), "an accepted draft leaves no suffix");
        let snapshot = state.snapshot_cpu().expect("snapshot after accept");
        assert_eq!(snapshot.context_length, 8);
    });
    let _ = fs::remove_file(&weights_path);
}
