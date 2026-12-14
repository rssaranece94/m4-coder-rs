use std::{collections::HashMap, path::Path, sync::Arc};

use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::{
    backends::common::{Backend, Kernels, kernel::ContextRingUpdateKernel},
    config::{
        activation::AnyActivation,
        activation::sigmoid::Sigmoid,
        activation::silu::SiLU,
        decoder::DecoderConfig,
        embedding::{AnyEmbeddingConfig, tied_embedding::TiedEmbeddingConfig, untied_embedding::UntiedEmbeddingConfig},
        linear::LinearConfig,
        mlp::{
            AnyMLPConfig, dense_mlp::DenseMLPConfig, mixture_of_experts::MixtureOfExpertsConfig,
        },
        model::{generation::GenerationConfig, language_model::LanguageModelConfig},
        normalization::{NormalizationConfig, UpcastMode},
        residual::{AnyResidualConfig, additive::AdditiveResidualConfig, gated::GatedResidualConfig},
        rope::{AnyRoPEConfig, unscaled_rope::UnscaledRoPEConfig},
        stream_op::{
            AnyStreamOpConfig,
            ngram_injection::{NGramHashConfig, NGramInjectionConfig},
        },
        token_codec::AnyTokenCodecConfig,
        token_mixer::{
            AnyTokenMixerConfig,
            attention::{AttentionConfig, HeadNormConfig},
            convolutions::SeparableCausalConvConfig,
            delta_net::DeltaNetConfig,
            short_conv::ShortConvConfig,
            sparse_attention::{SparseAttentionConfig, SparseAttentionIndexerConfig},
        },
        transformer::TransformerConfig,
        transformer_layer::{MixerSublayerConfig, MlpSublayerConfig, SublayerConfigCommon, TransformerLayerConfig},
        weight_matrix::{
            AnyWeightMatrixSpec, Layout,
            full_precision_spec::FullPrecisionSpec,
            interleaved_rows_spec::{FloatDType, InterleavedRowsSpec},
            microfloat_spec::{MicrofloatScaleMode, MicrofloatSpec},
            output_stack::{OutputStackPart, OutputStackSpec},
        },
    },
    data_type::DataType,
    encodable_block::{decoder::Decoder, embedding_table_disk::DEFAULT_HOT_ROW_CACHE_BYTES, sampling::Sampling},
    engine::{
        Engine,
        governor::MemoryGovernor,
        language_model::{EngineLoadLanguageModelError, LanguageModel},
    },
    safetensors::{VirtualParameterProvider, VirtualTensorSource},
    safetensors_ollama::{OllamaManifest, OllamaShardedPleTable},
};

#[derive(Debug, Deserialize)]
struct HfRopeParams {
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct HfLfm3Config {
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    #[serde(rename = "conv_L_cache")]
    conv_l_cache: u32,
    #[serde(default)]
    conv_bias: bool,
    sliding_window: u32,
    #[serde(default)]
    use_sandwich_norm: bool,
    tie_word_embeddings: bool,
    norm_eps: f32,
    max_position_embeddings: u32,
    layer_types: Vec<String>,
    rope_parameters: HashMap<String, HfRopeParams>,
    eos_token_id: serde_json::Value,
}

fn parse_stop_tokens(val: &serde_json::Value) -> Box<[u64]> {
    match val {
        serde_json::Value::Number(n) => n.as_u64().map(|id| vec![id].into_boxed_slice()).unwrap_or_default(),
        serde_json::Value::Array(arr) => arr.iter().filter_map(|v| v.as_u64()).collect::<Vec<_>>().into_boxed_slice(),
        _ => [].into(),
    }
}

fn rms_norm(
    epsilon: f32,
    scale_offset: Option<f32>,
) -> NormalizationConfig {
    NormalizationConfig {
        epsilon,
        scale_offset,
        upcast_mode: UpcastMode::FullLayer,
        subtract_mean: false,
        has_scale: true,
        has_biases: false,
    }
}

fn detect_linear_spec(
    manifest: &OllamaManifest,
    blob_key: &str,
) -> std::io::Result<(AnyWeightMatrixSpec, DataType, u32, u32)> {
    let (_path, _off, meta, hdr) = manifest.read_tensor_header(blob_key)?;
    let w_meta = hdr
        .get(blob_key)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("missing {blob_key} in blob")))?;
    let quant_type = meta.get("quant_type").map(String::as_str);
    let group_size: u32 = meta.get("group_size").and_then(|s| s.parse().ok()).unwrap_or(32);
    let out_dim = *w_meta.shape.first().unwrap_or(&0) as u32;

    match (w_meta.dtype.as_str(), quant_type) {
        ("BF16", None) => {
            let in_dim = *w_meta.shape.get(1).unwrap_or(&0) as u32;
            let spec = AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
                ty: Default::default(),
                layout: Layout::OutputInput,
            });
            Ok((spec, DataType::BF16, out_dim, in_dim))
        },
        ("U32", Some("mxfp8")) => {
            let packed_in = *w_meta.shape.get(1).unwrap_or(&0) as u32;
            let in_dim = packed_in * 4;
            let spec = AnyWeightMatrixSpec::MicrofloatSpec(MicrofloatSpec {
                ty: Default::default(),
                bits: 8,
                group_size,
                scale_mode: MicrofloatScaleMode::Mxfp8,
                layout: Layout::OutputInput,
            });
            Ok((spec, DataType::F8E4M3, out_dim, in_dim))
        },
        ("U32", Some("nvfp4")) => {
            let packed_in = *w_meta.shape.get(1).unwrap_or(&0) as u32;
            let in_dim = packed_in * 8;
            let spec = AnyWeightMatrixSpec::MicrofloatSpec(MicrofloatSpec {
                ty: Default::default(),
                bits: 4,
                group_size,
                scale_mode: MicrofloatScaleMode::Nvfp4,
                layout: Layout::OutputInput,
            });
            Ok((spec, DataType::U8, out_dim, in_dim))
        },
        (dt, qt) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("unsupported linear format for {blob_key}: dtype={dt}, quant_type={qt:?}"),
        )),
    }
}

fn register_weight_tensors<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    virtual_weight_prefix: &str,
    blob_key: &str,
) -> std::io::Result<AnyWeightMatrixSpec> {
    let (spec, weight_dtype, out_dim, in_dim) = detect_linear_spec(manifest, blob_key)?;
    match &spec {
        AnyWeightMatrixSpec::FullPrecisionSpec(_) => {
            provider.insert_tensor(
                format!("{virtual_weight_prefix}.weights"),
                VirtualTensorSource::OllamaBlob {
                    blob_key: blob_key.to_owned(),
                    subtensor_name: blob_key.to_owned(),
                    dtype: DataType::BF16,
                    shape: [out_dim, in_dim].into(),
                    bf16_to_f32: false,
                },
            );
        },
        AnyWeightMatrixSpec::MicrofloatSpec(mf) => {
            let packed_cols = match mf.bits {
                4 => in_dim / 2,
                8 => in_dim,
                _ => unreachable!(),
            };
            let scale_dtype = match mf.scale_mode {
                MicrofloatScaleMode::Nvfp4 => DataType::F8E4M3,
                MicrofloatScaleMode::Mxfp4 | MicrofloatScaleMode::Mxfp8 => DataType::U8,
            };
            provider.insert_tensor(
                format!("{virtual_weight_prefix}.weights"),
                VirtualTensorSource::OllamaBlob {
                    blob_key: blob_key.to_owned(),
                    subtensor_name: blob_key.to_owned(),
                    dtype: weight_dtype,
                    shape: [out_dim, packed_cols].into(),
                    bf16_to_f32: false,
                },
            );
            provider.insert_tensor(
                format!("{virtual_weight_prefix}.scales"),
                VirtualTensorSource::OllamaBlob {
                    blob_key: blob_key.to_owned(),
                    subtensor_name: format!("{blob_key}.scale"),
                    dtype: scale_dtype,
                    shape: [out_dim, in_dim / mf.group_size].into(),
                    bf16_to_f32: false,
                },
            );
            if matches!(mf.scale_mode, MicrofloatScaleMode::Nvfp4) {
                provider.insert_tensor(
                    format!("{virtual_weight_prefix}.global_scale"),
                    VirtualTensorSource::OllamaBlob {
                        blob_key: blob_key.to_owned(),
                        subtensor_name: format!("{blob_key}.global_scale"),
                        dtype: DataType::F32,
                        shape: [1].into(),
                        bf16_to_f32: false,
                    },
                );
            }
        },
        _ => unreachable!(),
    }
    Ok(spec)
}

fn register_linear<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    virtual_linear_prefix: &str,
    blob_key: &str,
) -> std::io::Result<()> {
    let w_prefix = format!("{virtual_linear_prefix}.weights");
    let spec = register_weight_tensors(provider, manifest, &w_prefix, blob_key)?;
    provider.insert_metadata(
        format!("{w_prefix}.spec"),
        serde_json::to_string(&spec).expect("serialize WeightMatrixSpec"),
    );
    Ok(())
}

fn register_output_stack<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    stack_prefix: &str,
    parts: &[(&str, u32)],
) -> std::io::Result<()> {
    let mut stack_parts = Vec::with_capacity(parts.len());
    for (idx, &(blob_key, rows)) in parts.iter().enumerate() {
        let part_prefix = format!("{stack_prefix}.parts.{idx}");
        let spec = register_weight_tensors(provider, manifest, &part_prefix, blob_key)?;
        stack_parts.push(OutputStackPart {
            rows,
            spec,
        });
    }
    let stack_spec = AnyWeightMatrixSpec::OutputStackSpec(OutputStackSpec {
        ty: Default::default(),
        parts: stack_parts.into_boxed_slice(),
        has_row_positions: false,
    });
    provider.insert_metadata(
        format!("{stack_prefix}.spec"),
        serde_json::to_string(&stack_spec).expect("serialize OutputStackSpec"),
    );
    Ok(())
}

fn register_stacked_linear<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    virtual_linear_prefix: &str,
    parts: &[(&str, u32)],
) -> std::io::Result<()> {
    register_output_stack(provider, manifest, &format!("{virtual_linear_prefix}.weights"), parts)
}

fn register_rmsnorm<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    virtual_norm_prefix: &str,
    blob_key: &str,
    shape: &[u32],
) {
    provider.insert_tensor(
        format!("{virtual_norm_prefix}.scales"),
        VirtualTensorSource::OllamaBlob {
            blob_key: blob_key.to_owned(),
            subtensor_name: blob_key.to_owned(),
            dtype: DataType::F32,
            shape: shape.into(),
            bf16_to_f32: true,
        },
    );
}

#[derive(Debug, Deserialize)]
struct HfQwen4TextConfig {
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    hc_count: u32,
    hc_lowrank: u32,
    linear_conv_kernel_dim: u32,
    linear_key_head_dim: u32,
    linear_num_key_heads: u32,
    linear_num_value_heads: u32,
    linear_value_head_dim: u32,
    moe_intermediate_size: u32,
    #[serde(default)]
    shared_expert_intermediate_size: u32,
    num_experts: u32,
    num_experts_per_tok: u32,
    #[serde(default = "default_norm_eps")]
    rms_norm_eps: f32,
    max_position_embeddings: u32,
    indexer_budget: u32,
    indexer_compress_ratio: u32,
    indexer_head_dim: u32,
    #[allow(dead_code)]
    indexer_kv_heads: u32,
    indexer_n_heads: u32,
    layer_types: Vec<String>,
    rope_parameters: HfRopeParams,
    eos_token_id: serde_json::Value,
    #[serde(default)]
    ngram_size: u32,
    #[serde(default)]
    heads_per_ngram: u32,
    #[serde(default)]
    ple_conv_kernel_size: u32,
    #[serde(default)]
    ple_embed_dim: u32,
    #[serde(default)]
    split_ngram_parts: u32,
    #[serde(default)]
    output_gate_type: Option<String>,
    #[serde(default)]
    ple_layer_ids: Vec<u32>,
}

fn default_norm_eps() -> f32 {
    1e-6
}

fn read_i64_tensor(
    manifest: &OllamaManifest,
    blob_key: &str,
) -> std::io::Result<Vec<i64>> {
    let (_meta, raw) = manifest.read_raw_tensor(blob_key)?;
    if raw.len() % 8 != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("expected I64 tensor bytes multiple of 8 for {blob_key}, got {}", raw.len()),
        ));
    }
    Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

fn register_qwen4_hyper_connection<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    virtual_conn_prefix: &str,
    ollama_hc_prefix: &str,
    stream_count: u32,
    model_dim: u32,
    low_rank_dim: u32,
    with_injection: bool,
) -> std::io::Result<()> {
    let stream_dim = stream_count * model_dim;
    register_rmsnorm(
        provider,
        &format!("{virtual_conn_prefix}.reader.norm"),
        &format!("{ollama_hc_prefix}.hc_norm.weight"),
        &[stream_count, model_dim],
    );
    register_stacked_linear(
        provider,
        manifest,
        &format!("{virtual_conn_prefix}.reader.down_projection"),
        &[(&format!("{ollama_hc_prefix}.input_mix_weight_down.weight"), low_rank_dim)],
    )?;
    register_linear(
        provider,
        manifest,
        &format!("{virtual_conn_prefix}.reader.up_projection"),
        &format!("{ollama_hc_prefix}.input_mix_weight_up.weight"),
    )?;
    if with_injection {
        register_stacked_linear(
            provider,
            manifest,
            &format!("{virtual_conn_prefix}.injection"),
            &[(&format!("{ollama_hc_prefix}.block_inject_weight.weight"), stream_count)],
        )?;
    }
    let _ = stream_dim;
    Ok(())
}

fn register_qwen4_nvfp4_experts<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    virtual_expert_prefix: &str,
    blob_key: &str,
    experts: u32,
    rows: u32,
    cols: u32,
    swap_halves: bool,
) {
    let w_prefix = format!("{virtual_expert_prefix}.weights");
    let spec = AnyWeightMatrixSpec::MicrofloatSpec(MicrofloatSpec {
        ty: Default::default(),
        bits: 4,
        group_size: 16,
        scale_mode: MicrofloatScaleMode::Nvfp4,
        layout: Layout::OutputInput,
    });
    provider.insert_metadata(
        format!("{w_prefix}.spec"),
        serde_json::to_string(&spec).expect("serialize Nvfp4 expert spec"),
    );
    let make_src = |subtensor_name: String, dtype: DataType, shape: [u32; 3]| -> VirtualTensorSource {
        if swap_halves {
            VirtualTensorSource::OllamaExpertHalfSwapped {
                blob_key: blob_key.to_owned(),
                subtensor_name,
                dtype,
                shape: shape.into(),
                experts,
            }
        } else {
            VirtualTensorSource::OllamaBlob {
                blob_key: blob_key.to_owned(),
                subtensor_name,
                dtype,
                shape: shape.into(),
                bf16_to_f32: false,
            }
        }
    };
    provider.insert_tensor(
        format!("{w_prefix}.weights"),
        make_src(blob_key.to_owned(), DataType::U8, [experts, rows, cols / 2]),
    );
    provider.insert_tensor(
        format!("{w_prefix}.scales"),
        make_src(format!("{blob_key}.scale"), DataType::F8E4M3, [experts, rows, cols / 16]),
    );
    provider.insert_tensor(
        format!("{w_prefix}.global_scale"),
        VirtualTensorSource::OllamaBlob {
            blob_key: blob_key.to_owned(),
            subtensor_name: format!("{blob_key}.global_scale"),
            dtype: DataType::F32,
            shape: [experts].into(),
            bf16_to_f32: false,
        },
    );
}

fn translate_qwen4<B: Backend>(
    manifest: &OllamaManifest,
    cfg_val: &serde_json::Value,
    provider: &mut VirtualParameterProvider<'_, B>,
    governor: Arc<MemoryGovernor>,
) -> std::io::Result<LanguageModelConfig> {
    let text_val = cfg_val.get("text_config").unwrap_or(cfg_val);
    let hf: HfQwen4TextConfig = serde_json::from_value(text_val.clone())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    assert_eq!(hf.layer_types.len(), hf.num_hidden_layers as usize);
    let active_layers = hf.layer_types.len();

    // Untied embedding: BF16 input table + MXFP8 lm_head (`OutputStackSpec` 1-part).
    provider.insert_metadata(
        "decoder.embedding.input_embedding.spec",
        serde_json::to_string(&AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
            ty: Default::default(),
            layout: Layout::InputOutput,
        }))
        .unwrap(),
    );
    provider.insert_tensor(
        "decoder.embedding.input_embedding.weights",
        VirtualTensorSource::OllamaBlob {
            blob_key: "model.language_model.embed_tokens.weight".to_owned(),
            subtensor_name: "model.language_model.embed_tokens.weight".to_owned(),
            dtype: DataType::BF16,
            shape: [hf.vocab_size, hf.hidden_size].into(),
            bf16_to_f32: false,
        },
    );
    register_output_stack(
        provider,
        manifest,
        "decoder.embedding.output_embedding",
        &[("lm_head.weight", hf.vocab_size)],
    )?;

    // Global `residual_head` (`hyper_connection_mixer`).
    register_qwen4_hyper_connection(
        provider,
        manifest,
        "decoder.transformer.residual_head",
        "model.language_model.hyper_connection_mixer",
        hf.hc_count,
        hf.hidden_size,
        hf.hc_lowrank,
        false,
    )?;

    // Determine PLE injection layer (`ple_layer_ids` in config is 1-based -> prologue of 0-based layer `id - 1`).
    let ple_blob_layer = if !hf.ple_layer_ids.is_empty() {
        hf.ple_layer_ids[0].saturating_sub(1)
    } else {
        1
    };

    let expert_dense_cfg = DenseMLPConfig::unclipped(
        LinearConfig {},
        AnyActivation::SiLU(SiLU::default()),
        false,
        false,
    );
    let gated_residual_cfg = GatedResidualConfig {
        ty: Default::default(),
        stream_count: hf.hc_count,
        low_rank_dim: hf.hc_lowrank,
        norm_config: rms_norm(hf.rms_norm_eps, Some(1.0)),
        linear_config: LinearConfig {},
    };
    let rope_partial = hf.rope_parameters.partial_rotary_factor.unwrap_or(0.25);
    let rope_dim = ((hf.head_dim as f32) * rope_partial).round() as u32;
    let rope_theta = hf.rope_parameters.rope_theta.unwrap_or(10_000_000.0);

    let mut layer_configs = Vec::with_capacity(active_layers);
    for (idx, layer_type) in hf.layer_types.iter().take(active_layers).enumerate() {
        let l_prefix = format!("decoder.transformer.layers.{idx}");
        let h_prefix = format!("model.language_model.layers.{idx}");

        register_qwen4_hyper_connection(
            provider,
            manifest,
            &format!("{l_prefix}.mixer.connection"),
            &format!("{h_prefix}.attn_hyper_connection"),
            hf.hc_count,
            hf.hidden_size,
            hf.hc_lowrank,
            true,
        )?;
        register_qwen4_hyper_connection(
            provider,
            manifest,
            &format!("{l_prefix}.mlp.connection"),
            &format!("{h_prefix}.mlp_hyper_connection"),
            hf.hc_count,
            hf.hidden_size,
            hf.hc_lowrank,
            true,
        )?;

        let (mixer_body, rope_config) = match layer_type.as_str() {
            "linear_attention" => {
                let qkv_rows = (2 * hf.linear_num_key_heads + hf.linear_num_value_heads) * hf.linear_value_head_dim;
                let v_rows = hf.linear_num_value_heads * hf.linear_value_head_dim;
                register_stacked_linear(
                    provider,
                    manifest,
                    &format!("{l_prefix}.mixer.body.in_proj"),
                    &[
                        (&format!("{h_prefix}.linear_attn.in_proj_qkv.weight"), qkv_rows),
                        (&format!("{h_prefix}.linear_attn.in_proj_z.weight"), v_rows),
                        (&format!("{h_prefix}.linear_attn.in_proj_b.weight"), hf.linear_num_value_heads),
                        (&format!("{h_prefix}.linear_attn.in_proj_a.weight"), hf.linear_num_value_heads),
                    ],
                )?;
                register_linear(
                    provider,
                    manifest,
                    &format!("{l_prefix}.mixer.body.out_proj"),
                    &format!("{h_prefix}.linear_attn.out_proj.weight"),
                )?;
                provider.insert_tensor(
                    format!("{l_prefix}.mixer.body.conv.weights"),
                    VirtualTensorSource::OllamaBlob {
                        blob_key: format!("{h_prefix}.linear_attn.conv1d.weight"),
                        subtensor_name: format!("{h_prefix}.linear_attn.conv1d.weight"),
                        dtype: DataType::F32,
                        shape: [qkv_rows, hf.linear_conv_kernel_dim].into(),
                        bf16_to_f32: true,
                    },
                );
                for (dst_leaf, src_leaf) in [
                    ("a_log", "linear_attn.A_log"),
                    ("dt_bias", "linear_attn.dt_bias"),
                ] {
                    let src_key = format!("{h_prefix}.{src_leaf}");
                    provider.insert_tensor(
                        format!("{l_prefix}.mixer.body.{dst_leaf}"),
                        VirtualTensorSource::OllamaBlob {
                            blob_key: src_key.clone(),
                            subtensor_name: src_key,
                            dtype: DataType::F32,
                            shape: [hf.linear_num_value_heads].into(),
                            bf16_to_f32: true,
                        },
                    );
                }
                register_rmsnorm(
                    provider,
                    &format!("{l_prefix}.mixer.body.norm"),
                    &format!("{h_prefix}.linear_attn.norm.weight"),
                    &[hf.linear_value_head_dim],
                );
                let body = AnyTokenMixerConfig::DeltaNetConfig(DeltaNetConfig {
                    ty: Default::default(),
                    in_proj_config: LinearConfig {},
                    conv_config: SeparableCausalConvConfig {
                        has_biases: false,
                    },
                    out_proj_config: LinearConfig {},
                    norm_config: rms_norm(hf.rms_norm_eps, None),
                    num_heads: hf.linear_num_value_heads,
                    num_groups: hf.linear_num_key_heads,
                    head_dim: hf.linear_key_head_dim,
                    value_head_dim: hf.linear_value_head_dim,
                    kernel_size: hf.linear_conv_kernel_dim,
                    output_gate: match hf.output_gate_type.as_deref() {
                        Some("sigmoid") => AnyActivation::Sigmoid(Sigmoid {
                            ty: Default::default(),
                        }),
                        _ => AnyActivation::SiLU(SiLU::default()),
                    },
                });
                (body, None)
            },
            "full_attention" => {
                // Q + Gate interleaved per head `[Q_h0, Gate_h0, ...]` -> de-interleaved into `[Q, K, V, Gate, IndexerQK]`.
                let q_rows = hf.num_attention_heads * hf.head_dim;
                let kv_rows = hf.num_key_value_heads * hf.head_dim;
                let idx_rows = (hf.indexer_n_heads + 1) * hf.indexer_head_dim;
                let q_blob = format!("{h_prefix}.self_attn.q_proj.weight");
                let qkvg_prefix = format!("{l_prefix}.mixer.body.attention.qkvg_projection.weights");
                let bf16_spec = AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
                    ty: Default::default(),
                    layout: Layout::OutputInput,
                });

                // Part 0: Q (even 256-row chunks from q_proj)
                provider.insert_tensor(
                    format!("{qkvg_prefix}.parts.0.weights"),
                    VirtualTensorSource::OllamaDeinterleavedChunks {
                        blob_key: q_blob.clone(),
                        subtensor_name: q_blob.clone(),
                        dtype: DataType::BF16,
                        shape: [q_rows, hf.hidden_size].into(),
                        num_chunks: hf.num_attention_heads,
                        chunk_rows: hf.head_dim,
                        part: 0,
                    },
                );
                // Part 1: K, Part 2: V
                let spec_k = register_weight_tensors(
                    provider,
                    manifest,
                    &format!("{qkvg_prefix}.parts.1"),
                    &format!("{h_prefix}.self_attn.k_proj.weight"),
                )?;
                let spec_v = register_weight_tensors(
                    provider,
                    manifest,
                    &format!("{qkvg_prefix}.parts.2"),
                    &format!("{h_prefix}.self_attn.v_proj.weight"),
                )?;
                // Attention expects `[Q, K, V, IndexerQK, Gate]` when `indexer` is present
                // (`indexer_offset = (Q+K+V)`, `gate_offset = projection_dim - Q`).
                // Part 3: Indexer Q+K
                let spec_idx = register_weight_tensors(
                    provider,
                    manifest,
                    &format!("{qkvg_prefix}.parts.3"),
                    &format!("{h_prefix}.self_attn.indexer.index_qk_proj.weight"),
                )?;
                // Part 4: Gate (odd 256-row chunks from q_proj)
                provider.insert_tensor(
                    format!("{qkvg_prefix}.parts.4.weights"),
                    VirtualTensorSource::OllamaDeinterleavedChunks {
                        blob_key: q_blob.clone(),
                        subtensor_name: q_blob,
                        dtype: DataType::BF16,
                        shape: [q_rows, hf.hidden_size].into(),
                        num_chunks: hf.num_attention_heads,
                        chunk_rows: hf.head_dim,
                        part: 1,
                    },
                );
                let stack_spec = AnyWeightMatrixSpec::OutputStackSpec(OutputStackSpec {
                    ty: Default::default(),
                    parts: vec![
                        OutputStackPart { rows: q_rows, spec: bf16_spec.clone() },
                        OutputStackPart { rows: kv_rows, spec: spec_k },
                        OutputStackPart { rows: kv_rows, spec: spec_v },
                        OutputStackPart { rows: idx_rows, spec: spec_idx },
                        OutputStackPart { rows: q_rows, spec: bf16_spec },
                    ]
                    .into_boxed_slice(),
                    has_row_positions: false,
                });
                provider.insert_metadata(
                    format!("{qkvg_prefix}.spec"),
                    serde_json::to_string(&stack_spec).expect("serialize SparseAttention qkvg spec"),
                );

                register_linear(
                    provider,
                    manifest,
                    &format!("{l_prefix}.mixer.body.attention.out_projection"),
                    &format!("{h_prefix}.self_attn.o_proj.weight"),
                )?;
                register_rmsnorm(
                    provider,
                    &format!("{l_prefix}.mixer.body.attention.query_norm"),
                    &format!("{h_prefix}.self_attn.q_norm.weight"),
                    &[hf.head_dim],
                );
                register_rmsnorm(
                    provider,
                    &format!("{l_prefix}.mixer.body.attention.key_norm"),
                    &format!("{h_prefix}.self_attn.k_norm.weight"),
                    &[hf.head_dim],
                );
                register_rmsnorm(
                    provider,
                    &format!("{l_prefix}.mixer.body.indexer.query_norm"),
                    &format!("{h_prefix}.self_attn.indexer.q_layernorm.weight"),
                    &[hf.indexer_head_dim],
                );
                register_rmsnorm(
                    provider,
                    &format!("{l_prefix}.mixer.body.indexer.key_norm"),
                    &format!("{h_prefix}.self_attn.indexer.k_layernorm.weight"),
                    &[hf.indexer_head_dim],
                );

                let body = AnyTokenMixerConfig::SparseAttentionConfig(SparseAttentionConfig {
                    ty: Default::default(),
                    attention_config: AttentionConfig {
                        ty: Default::default(),
                        qkvg_projection_config: LinearConfig {},
                        out_projection_config: LinearConfig {},
                        query_norm_config: Some(HeadNormConfig::Normalization(rms_norm(hf.rms_norm_eps, Some(1.0)))),
                        key_norm_config: Some(HeadNormConfig::Normalization(rms_norm(hf.rms_norm_eps, Some(1.0)))),
                        num_heads: hf.num_attention_heads,
                        num_groups: hf.num_key_value_heads,
                        head_dim: hf.head_dim,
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
                    },
                    indexer_config: SparseAttentionIndexerConfig {
                        query_norm_config: rms_norm(hf.rms_norm_eps, Some(1.0)),
                        key_norm_config: rms_norm(hf.rms_norm_eps, Some(1.0)),
                        num_heads: hf.indexer_n_heads,
                        head_dim: hf.indexer_head_dim,
                        compression_ratio: hf.indexer_compress_ratio,
                        token_budget: hf.indexer_budget,
                    },
                });
                let rope = AnyRoPEConfig::UnscaledRoPEConfig(UnscaledRoPEConfig {
                    ty: Default::default(),
                    base: rope_theta,
                    max_sequence_length: hf.max_position_embeddings,
                    head_dim: rope_dim,
                });
                (body, Some(rope))
            },
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unsupported Qwen4 layer_type {other:?} at layer {idx}"),
                ));
            },
        };

        // MoE MLP (`NVFP4` routed experts + `MXFP8` dense shared expert + `BF16` shared_expert_gate).
        let mlp_prefix = format!("{l_prefix}.mlp.body");
        register_linear(
            provider,
            manifest,
            &format!("{mlp_prefix}.router"),
            &format!("{h_prefix}.mlp.gate.weight"),
        )?;
        register_qwen4_nvfp4_experts(
            provider,
            &format!("{mlp_prefix}.routed_experts.up_projection"),
            &format!("{h_prefix}.mlp.experts.gate_up_proj.weight"),
            hf.num_experts,
            2 * hf.moe_intermediate_size,
            hf.hidden_size,
            true,
        );
        register_qwen4_nvfp4_experts(
            provider,
            &format!("{mlp_prefix}.routed_experts.down_projection"),
            &format!("{h_prefix}.mlp.experts.down_proj.weight"),
            hf.num_experts,
            hf.hidden_size,
            hf.moe_intermediate_size,
            false,
        );
        if hf.shared_expert_intermediate_size > 0 {
            register_stacked_linear(
                provider,
                manifest,
                &format!("{mlp_prefix}.shared_experts.up_projection"),
                &[
                    (&format!("{h_prefix}.mlp.shared_expert.up_proj.weight"), hf.shared_expert_intermediate_size),
                    (&format!("{h_prefix}.mlp.shared_expert.gate_proj.weight"), hf.shared_expert_intermediate_size),
                ],
            )?;
            register_linear(
                provider,
                manifest,
                &format!("{mlp_prefix}.shared_experts.down_projection"),
                &format!("{h_prefix}.mlp.shared_expert.down_proj.weight"),
            )?;
            register_linear(
                provider,
                manifest,
                &format!("{mlp_prefix}.gate"),
                &format!("{h_prefix}.mlp.shared_expert_gate.weight"),
            )?;
        }

        // Prologue NGramInjection (PLE) on `ple_blob_layer` (layer 1 in Ollama manifest; Model.Forward runs PLE before Layer 1).
        let mut prologue_configs = Vec::new();
        if idx as u32 == ple_blob_layer && hf.split_ngram_parts > 0 {
            let ple_h = format!("{h_prefix}.ple");
            let ple_l = format!("{l_prefix}.prologue.0");
            let multipliers = read_i64_tensor(manifest, &format!("{ple_h}.ple_embedding.layer_multipliers"))?
                .into_iter()
                .map(|v| v as u64)
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let head_vocab_sizes_i64 =
                read_i64_tensor(manifest, &format!("{ple_h}.ple_embedding.ngram_heads_vocab_sizes"))?;
            let head_vocab_sizes = head_vocab_sizes_i64
                .iter()
                .map(|&v| v as u32)
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let total_rows: u32 = head_vocab_sizes.iter().sum();
            let num_heads = (hf.ngram_size - 1) * hf.heads_per_ngram;
            let row_dim = hf.ple_embed_dim / num_heads;

            let sharded_ple = Arc::new(OllamaShardedPleTable::open_qwen4_shards(
                manifest,
                &format!("{ple_h}.ple_embedding.ngram_embedding"),
                hf.split_ngram_parts as usize,
                DEFAULT_HOT_ROW_CACHE_BYTES,
                Some(governor.clone()),
            )?);
            let ngram_spec = AnyWeightMatrixSpec::InterleavedRowsSpec(InterleavedRowsSpec {
                ty: Default::default(),
                quantization_spec: None,
                float_dtype: FloatDType::Bfloat16,
            });
            provider.insert_metadata(
                format!("{ple_l}.ngram_embedding.spec"),
                serde_json::to_string(&ngram_spec).expect("serialize NGram InterleavedRowsSpec"),
            );
            provider.insert_tensor(
                format!("{ple_l}.ngram_embedding.records"),
                VirtualTensorSource::ShardedPle {
                    table: sharded_ple,
                    dtype: DataType::U8,
                    shape: [total_rows, row_dim * 2].into(),
                },
            );
            register_linear(
                provider,
                manifest,
                &format!("{ple_l}.key_projection"),
                &format!("{ple_h}.key_proj.weight"),
            )?;
            register_linear(
                provider,
                manifest,
                &format!("{ple_l}.value_projection"),
                &format!("{ple_h}.value_proj.weight"),
            )?;
            register_rmsnorm(
                provider,
                &format!("{ple_l}.key_norm"),
                &format!("{ple_h}.norm_key.weight"),
                &[hf.hc_count, hf.hidden_size],
            );
            register_rmsnorm(
                provider,
                &format!("{ple_l}.query_norm"),
                &format!("{ple_h}.norm_query.weight"),
                &[hf.hc_count, hf.hidden_size],
            );
            register_rmsnorm(
                provider,
                &format!("{ple_l}.conv_norm"),
                &format!("{ple_h}.norm_conv.weight"),
                &[hf.hc_count, hf.hidden_size],
            );
            provider.insert_tensor(
                format!("{ple_l}.conv.weights"),
                VirtualTensorSource::OllamaBlob {
                    blob_key: format!("{ple_h}.conv1d.weight"),
                    subtensor_name: format!("{ple_h}.conv1d.weight"),
                    dtype: DataType::F32,
                    shape: [hf.hc_count * hf.hidden_size, hf.ple_conv_kernel_size].into(),
                    bf16_to_f32: true,
                },
            );
            let eos = parse_stop_tokens(&hf.eos_token_id).first().copied().unwrap_or(248044) as u32;
            prologue_configs.push(AnyStreamOpConfig::NGramInjectionConfig(NGramInjectionConfig {
                ty: Default::default(),
                hash_config: NGramHashConfig {
                    token_vocab_size: hf.vocab_size,
                    ngram_size: hf.ngram_size,
                    heads_per_ngram: hf.heads_per_ngram,
                    eos_token_id: eos,
                    multipliers,
                    head_vocab_sizes,
                },
                linear_config: LinearConfig {},
                norm_config: rms_norm(hf.rms_norm_eps, Some(1.0)),
                conv_config: SeparableCausalConvConfig {
                    has_biases: false,
                },
                embedding_dim: hf.ple_embed_dim,
                conv_kernel_size: hf.ple_conv_kernel_size,
            }));
        }

        let moe_cfg = MixtureOfExpertsConfig {
            ty: Default::default(),
            expert_config: expert_dense_cfg.clone(),
            router_config: LinearConfig {},
            routing_function: serde_json::from_str(r#"{"type":"SoftmaxRouting"}"#).expect("SoftmaxRouting"),
            num_routed_total_experts: hf.num_experts,
            num_routed_active_experts: hf.num_experts_per_tok,
            router_has_biases: false,
            num_shared_experts: u32::from(hf.shared_expert_intermediate_size > 0),
            expert_hidden_dim: hf.moe_intermediate_size,
            gate_config: (hf.shared_expert_intermediate_size > 0).then_some(LinearConfig {}),
        };
        let sublayer_common = SublayerConfigCommon {
            pre_norm_config: None,
            conv_config: None,
            post_norm_config: None,
            connection_config: None,
            output_conv_config: None,
        };
        layer_configs.push(TransformerLayerConfig {
            prologue_configs: prologue_configs.into_boxed_slice(),
            mixer: MixerSublayerConfig {
                common: sublayer_common.clone(),
                body_config: mixer_body,
            },
            mlp: MlpSublayerConfig {
                common: sublayer_common,
                body_config: AnyMLPConfig::MixtureOfExpertsConfig(moe_cfg),
            },
            epilogue_configs: [].into(),
            hidden_dim: None,
            kv_source_layer_index: None,
            rope_config,
        });
    }

    Ok(LanguageModelConfig {
        ty: Default::default(),
        token_codec_config: AnyTokenCodecConfig::RawTextCodecConfig(
            serde_json::from_str(r#"{"type":"RawTextCodecConfig"}"#).expect("RawTextCodecConfig"),
        ),
        decoder_config: DecoderConfig {
            embedding_config: AnyEmbeddingConfig::UntiedEmbeddingConfig(UntiedEmbeddingConfig {
                ty: Default::default(),
                input_scale: None,
                logit_soft_cap: None,
                logit_scale: None,
            }),
            transformer_config: TransformerConfig {
                residual_config: AnyResidualConfig::GatedResidualConfig(gated_residual_cfg),
                layer_configs: layer_configs.into_boxed_slice(),
                output_norm_config: None,
                model_dim: hf.hidden_size,
                hidden_dim: hf.moe_intermediate_size,
                layer_order: None,
            },
            vocab_size: hf.vocab_size,
            ple_model_config: None,
            embedding_norm_config: None,
        },
        generation_config: GenerationConfig {
            stop_token_ids: parse_stop_tokens(&hf.eos_token_id),
            temperature: Some(0.0),
            top_k: None,
            top_p: None,
            min_p: None,
            banned_tokens: None,
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            suffix_repetition_length: None,
        },
        vision_config: None,
    })
}

fn translate_lfm3<B: Backend>(
    manifest: &OllamaManifest,
    cfg_bytes: &[u8],
    provider: &mut VirtualParameterProvider<'_, B>,
) -> std::io::Result<LanguageModelConfig> {
    let hf: HfLfm3Config =
        serde_json::from_slice(cfg_bytes).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    assert!(hf.tie_word_embeddings, "LFM3 Ollama adapter currently expects tied embeddings");
    assert_eq!(hf.layer_types.len(), hf.num_hidden_layers as usize);

    // Tied embedding `[vocab_size, hidden_size]` (`BF16`, InputOutput layout).
    provider.insert_metadata(
        "decoder.embedding.embedding.spec",
        serde_json::to_string(&AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
            ty: Default::default(),
            layout: Layout::InputOutput,
        }))
        .unwrap(),
    );
    provider.insert_tensor(
        "decoder.embedding.embedding.weights",
        VirtualTensorSource::OllamaBlob {
            blob_key: "model.embed_tokens.weight".to_owned(),
            subtensor_name: "model.embed_tokens.weight".to_owned(),
            dtype: DataType::BF16,
            shape: [hf.vocab_size, hf.hidden_size].into(),
            bf16_to_f32: false,
        },
    );

    // Final output RMSNorm (`model.embedding_norm.weight`).
    register_rmsnorm(provider, "decoder.transformer.output_norm", "model.embedding_norm.weight", &[hf.hidden_size]);

    let full_rope = hf.rope_parameters.get("full_attention").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "missing full_attention rope_parameters")
    })?;
    let swa_rope = hf.rope_parameters.get("sliding_attention").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "missing sliding_attention rope_parameters")
    })?;

    let mut layer_configs = Vec::with_capacity(hf.num_hidden_layers as usize);
    for (idx, layer_type) in hf.layer_types.iter().enumerate() {
        let l_prefix = format!("decoder.transformer.layers.{idx}");
        let h_prefix = format!("model.layers.{idx}");

        register_rmsnorm(
            provider,
            &format!("{l_prefix}.mixer.pre_norm"),
            &format!("{h_prefix}.operator_norm.weight"),
            &[hf.hidden_size],
        );
        if hf.use_sandwich_norm {
            register_rmsnorm(
                provider,
                &format!("{l_prefix}.mixer.post_norm"),
                &format!("{h_prefix}.post_operator_norm.weight"),
                &[hf.hidden_size],
            );
        }
        register_rmsnorm(
            provider,
            &format!("{l_prefix}.mlp.pre_norm"),
            &format!("{h_prefix}.ffn_norm.weight"),
            &[hf.hidden_size],
        );
        if hf.use_sandwich_norm {
            register_rmsnorm(
                provider,
                &format!("{l_prefix}.mlp.post_norm"),
                &format!("{h_prefix}.post_ffn_norm.weight"),
                &[hf.hidden_size],
            );
        }

        // SwiGLU MLP: Uzu `GatedActMul` expects `[value (w3), gate (w1)]`.
        register_stacked_linear(
            provider,
            manifest,
            &format!("{l_prefix}.mlp.body.up_projection"),
            &[
                (&format!("{h_prefix}.feed_forward.w3.weight"), hf.intermediate_size),
                (&format!("{h_prefix}.feed_forward.w1.weight"), hf.intermediate_size),
            ],
        )?;
        register_linear(
            provider,
            manifest,
            &format!("{l_prefix}.mlp.body.down_projection"),
            &format!("{h_prefix}.feed_forward.w2.weight"),
        )?;

        let (mixer_body, rope_config) = match layer_type.as_str() {
            "conv" => {
                register_linear(
                    provider,
                    manifest,
                    &format!("{l_prefix}.mixer.body.in_projection"),
                    &format!("{h_prefix}.conv.in_proj.weight"),
                )?;
                register_linear(
                    provider,
                    manifest,
                    &format!("{l_prefix}.mixer.body.out_projection"),
                    &format!("{h_prefix}.conv.out_proj.weight"),
                )?;
                provider.insert_tensor(
                    format!("{l_prefix}.mixer.body.conv.weights"),
                    VirtualTensorSource::OllamaBlob {
                        blob_key: format!("{h_prefix}.conv.conv.weight"),
                        subtensor_name: format!("{h_prefix}.conv.conv.weight"),
                        dtype: DataType::F32,
                        shape: [hf.hidden_size, hf.conv_l_cache].into(),
                        bf16_to_f32: true,
                    },
                );
                let body = AnyTokenMixerConfig::ShortConvConfig(ShortConvConfig {
                    ty: Default::default(),
                    in_projection_config: LinearConfig {},
                    conv_config: SeparableCausalConvConfig {
                        has_biases: hf.conv_bias,
                    },
                    out_projection_config: LinearConfig {},
                    kernel_size: hf.conv_l_cache,
                });
                (body, None)
            },
            "full_attention" | "sliding_attention" => {
                let is_sliding = layer_type == "sliding_attention";
                let q_key = format!("{h_prefix}.self_attn.q_proj.weight");
                let k_key = format!("{h_prefix}.self_attn.k_proj.weight");
                let v_key = format!("{h_prefix}.self_attn.v_proj.weight");
                let g_key = format!("{h_prefix}.self_attn.gate_proj.weight");
                register_stacked_linear(
                    provider,
                    manifest,
                    &format!("{l_prefix}.mixer.body.qkvg_projection"),
                    &[
                        (&q_key, hf.num_attention_heads * hf.head_dim),
                        (&k_key, hf.num_key_value_heads * hf.head_dim),
                        (&v_key, hf.num_key_value_heads * hf.head_dim),
                        (&g_key, hf.num_attention_heads),
                    ],
                )?;
                register_linear(
                    provider,
                    manifest,
                    &format!("{l_prefix}.mixer.body.out_projection"),
                    &format!("{h_prefix}.self_attn.o_proj.weight"),
                )?;
                register_rmsnorm(
                    provider,
                    &format!("{l_prefix}.mixer.body.query_norm"),
                    &format!("{h_prefix}.self_attn.q_norm.weight"),
                    &[hf.head_dim],
                );
                register_rmsnorm(
                    provider,
                    &format!("{l_prefix}.mixer.body.key_norm"),
                    &format!("{h_prefix}.self_attn.k_norm.weight"),
                    &[hf.head_dim],
                );

                let rope_params = if is_sliding { swa_rope } else { full_rope };
                // Note: Ollama MLX LFM3 full_attention uses full head_dim (128) pairing across 0..128;
                // 64/64 greedy parity vs Ollama is locked with head_dim = hf.head_dim.
                let _ = rope_params.partial_rotary_factor;
                let rope_dim = hf.head_dim;
                let rope_theta = rope_params.rope_theta.unwrap_or(10_000.0);

                let body = AnyTokenMixerConfig::AttentionConfig(AttentionConfig {
                    ty: Default::default(),
                    qkvg_projection_config: LinearConfig {},
                    out_projection_config: LinearConfig {},
                    query_norm_config: Some(HeadNormConfig::Normalization(rms_norm(hf.norm_eps, None))),
                    key_norm_config: Some(HeadNormConfig::Normalization(rms_norm(hf.norm_eps, None))),
                    num_heads: hf.num_attention_heads,
                    num_groups: hf.num_key_value_heads,
                    head_dim: hf.head_dim,
                    is_causal: true,
                    scale: None,
                    sliding_window_size: is_sliding.then_some(hf.sliding_window),
                    logit_soft_cap: None,
                    has_sinks: false,
                    has_qkvg_biases: false,
                    has_out_biases: false,
                    has_gate: false,
                    has_per_head_gate: true,
                    normalize_values: false,
                    is_kv_sharing: false,
                    log_scaling_config: None,
                    stacked_projection_config: None,
                });
                let rope = AnyRoPEConfig::UnscaledRoPEConfig(UnscaledRoPEConfig {
                    ty: Default::default(),
                    base: rope_theta,
                    max_sequence_length: hf.max_position_embeddings,
                    head_dim: rope_dim,
                });
                (body, Some(rope))
            },
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unsupported LFM3 layer_type {other:?} at layer {idx}"),
                ));
            },
        };

        let post_norm_config = hf.use_sandwich_norm.then(|| rms_norm(hf.norm_eps, None));
        layer_configs.push(TransformerLayerConfig {
            prologue_configs: [].into(),
            mixer: MixerSublayerConfig {
                common: SublayerConfigCommon {
                    pre_norm_config: Some(rms_norm(hf.norm_eps, None)),
                    conv_config: None,
                    post_norm_config: post_norm_config.clone(),
                    connection_config: None,
                    output_conv_config: None,
                },
                body_config: mixer_body,
            },
            mlp: MlpSublayerConfig {
                common: SublayerConfigCommon {
                    pre_norm_config: Some(rms_norm(hf.norm_eps, None)),
                    conv_config: None,
                    post_norm_config,
                    connection_config: None,
                    output_conv_config: None,
                },
                body_config: AnyMLPConfig::DenseMLPConfig(DenseMLPConfig::unclipped(
                    LinearConfig {},
                    AnyActivation::SiLU(SiLU::default()),
                    false,
                    false,
                )),
            },
            epilogue_configs: [].into(),
            hidden_dim: None,
            kv_source_layer_index: None,
            rope_config,
        });
    }

    Ok(LanguageModelConfig {
        ty: Default::default(),
        token_codec_config: AnyTokenCodecConfig::RawTextCodecConfig(
            serde_json::from_str(r#"{"type":"RawTextCodecConfig"}"#).expect("RawTextCodecConfig"),
        ),
        decoder_config: DecoderConfig {
            embedding_config: AnyEmbeddingConfig::TiedEmbeddingConfig(TiedEmbeddingConfig {
                ty: Default::default(),
                input_scale: None,
                logit_soft_cap: None,
                logit_scale: None,
            }),
            transformer_config: TransformerConfig {
                residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
                layer_configs: layer_configs.into_boxed_slice(),
                output_norm_config: Some(rms_norm(hf.norm_eps, None)),
                model_dim: hf.hidden_size,
                hidden_dim: hf.intermediate_size,
                layer_order: None,
            },
            vocab_size: hf.vocab_size,
            ple_model_config: None,
            embedding_norm_config: None,
        },
        generation_config: GenerationConfig {
            stop_token_ids: parse_stop_tokens(&hf.eos_token_id),
            temperature: Some(0.0),
            top_k: None,
            top_p: None,
            min_p: None,
            banned_tokens: None,
            repetition_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            suffix_repetition_length: None,
        },
        vision_config: None,
    })
}

pub(crate) async fn load_ollama_language_model<B: Backend>(
    engine: &Arc<Engine<B>>,
    manifest_path: &Path,
) -> Result<LanguageModel<B>, EngineLoadLanguageModelError<B>> {
    let manifest = Arc::new(OllamaManifest::open(manifest_path, None)?);
    let cfg_bytes = manifest.read_json_bytes("config.json")?;
    let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)?;
    let model_type = cfg_val["model_type"].as_str().unwrap_or_default();

    let tok_bytes = manifest
        .read_json_bytes("tokenizer.json")
        .or_else(|_| manifest.read_json_bytes("tokenizer-compat/tokenizer.json"))?;
    let tokenizer = Arc::new(Tokenizer::from_bytes(tok_bytes)?);

    let mut provider = VirtualParameterProvider::<B>::new(manifest.clone(), engine.context().as_ref());
    let config = match model_type {
        "lfm3" => translate_lfm3(&manifest, &cfg_bytes, &mut provider)?,
        "qwen4_moe" | "qwen4_moe_text" => {
            translate_qwen4(&manifest, &cfg_val, &mut provider, engine.governor().clone())?
        },
        other => {
            return Err(EngineLoadLanguageModelError::IO(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                format!("Ollama graph translator does not yet handle model_type {other:?}"),
            )));
        },
    };

    let data_type = DataType::BF16;
    let decoder = Decoder::new(
        data_type,
        &config.decoder_config,
        None,
        None,
        &provider.tree().subtree("decoder"),
        engine.context().as_ref(),
    )
    .await?;

    provider.assert_all_tensors_read()?;

    let sampling = Sampling::new(config.decoder_config.vocab_size, data_type);
    let context_ring_update =
        <B::Kernels as Kernels>::ContextRingUpdateKernel::new(engine.context())
            .map_err(EngineLoadLanguageModelError::Backend)?;
    let vocab_size = config.decoder_config.vocab_size as usize;

    Ok(LanguageModel::from_parts(
        engine.clone(),
        decoder,
        None,
        sampling,
        context_ring_update,
        config.generation_config,
        tokenizer,
        None,
        vocab_size,
    ))
}
