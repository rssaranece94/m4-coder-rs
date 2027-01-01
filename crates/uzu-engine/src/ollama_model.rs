use std::{collections::HashMap, path::Path, sync::Arc};

use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::{
    backends::common::{Backend, Kernels, kernel::ContextRingUpdateKernel},
    config::{
        activation::{AnyActivation, sigmoid::Sigmoid, silu::SiLU},
        decoder::DecoderConfig,
        dflash::DFlashDraftConfig,
        embedding::{AnyEmbeddingConfig, tied_embedding::TiedEmbeddingConfig, untied_embedding::UntiedEmbeddingConfig},
        linear::LinearConfig,
        mlp::{AnyMLPConfig, dense_mlp::DenseMLPConfig, mixture_of_experts::MixtureOfExpertsConfig},
        model::{generation::GenerationConfig, language_model::LanguageModelConfig},
        normalization::{NormalizationConfig, UpcastMode},
        residual::{AnyResidualConfig, additive::AdditiveResidualConfig, gated::GatedResidualConfig},
        rope::{AnyRoPEConfig, unscaled_rope::UnscaledRoPEConfig},
        speculator::dflash::{DFlashCandidateSelectorConfig, DFlashSpeculatorConfig},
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
        transformer_layer::{
            MixerSublayerConfig, MlpSublayerConfig, SublayerConfigCommon, TransformerLayerConfig,
            TransformerLayerConvConfig,
        },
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
        governor::{MemoryGovernor, ModelRole},
        language_model::{EngineLoadLanguageModelError, LanguageModel},
    },
    safetensors::{ParameterLoader, VirtualParameterProvider, VirtualTensorSource},
    safetensors_ollama::{OllamaManifest, OllamaShardedPleTable, invalid_data},
    speculators::dflash_tfm::{DFlashTfmSpeculator, DFlashTfmTreeConstructionMethod, DFlashTfmTreeShape},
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

const QWEN4_ENDOFTEXT_TOKEN_ID: u64 = 248_044;
const QWEN4_IM_END_TOKEN_ID: u64 = 248_046;

fn parse_stop_tokens(val: &serde_json::Value) -> Box<[u64]> {
    match val {
        serde_json::Value::Number(n) => n.as_u64().map(|id| vec![id].into_boxed_slice()).unwrap_or_default(),
        serde_json::Value::Array(arr) => arr.iter().filter_map(|v| v.as_u64()).collect::<Vec<_>>().into_boxed_slice(),
        _ => [].into(),
    }
}

/// Resolves Qwen4 chat stop tokens, preferring `<|im_end|>` from the tokenizer (falling back to
/// `248046` when `hf.eos_token_id` is `248044`, Qwen4's `<|endoftext|>` pad/document separator).
/// Leaves `NGramHashConfig.eos_token_id` untouched at `hf.eos_token_id` (`248044`).
fn qwen4_chat_stop_tokens(
    eos_token_id: &serde_json::Value,
    tokenizer: Option<&Tokenizer>,
) -> Box<[u64]> {
    if let Some(im_end) = tokenizer.and_then(|tok| tok.token_to_id("<|im_end|>")).map(u64::from) {
        return vec![im_end].into_boxed_slice();
    }
    let parsed = parse_stop_tokens(eos_token_id);
    let filtered: Vec<u64> = parsed.iter().copied().filter(|&id| id != QWEN4_ENDOFTEXT_TOKEN_ID).collect();
    if !filtered.is_empty() {
        return filtered.into_boxed_slice();
    }
    if parsed.contains(&QWEN4_ENDOFTEXT_TOKEN_ID) {
        return vec![QWEN4_IM_END_TOKEN_ID].into_boxed_slice();
    }
    parsed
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
    let default_group_size = if quant_type == Some("nvfp4") {
        16
    } else {
        32
    };
    let group_size: u32 = meta.get("group_size").and_then(|s| s.parse().ok()).unwrap_or(default_group_size);
    if group_size == 0 {
        return Err(invalid_data(format!("group_size must be non-zero for {blob_key}")));
    }
    let dim = |value: usize| {
        u32::try_from(value).map_err(|_| invalid_data(format!("dimension {value} of {blob_key} does not fit in u32")))
    };
    let unpack = |packed: u32, factor: u32| {
        packed
            .checked_mul(factor)
            .ok_or_else(|| invalid_data(format!("{packed} packed columns of {blob_key} overflow u32")))
    };
    let out_dim = dim(*w_meta.shape.first().unwrap_or(&0))?;

    match (w_meta.dtype.as_str(), quant_type) {
        ("BF16", None) => {
            let in_dim = dim(*w_meta.shape.get(1).unwrap_or(&0))?;
            let spec = AnyWeightMatrixSpec::FullPrecisionSpec(FullPrecisionSpec {
                ty: Default::default(),
                layout: Layout::OutputInput,
            });
            Ok((spec, DataType::BF16, out_dim, in_dim))
        },
        ("U32", Some("mxfp8")) => {
            let packed_in = dim(*w_meta.shape.get(1).unwrap_or(&0))?;
            let in_dim = unpack(packed_in, 4)?;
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
            let packed_in = dim(*w_meta.shape.get(1).unwrap_or(&0))?;
            let in_dim = unpack(packed_in, 8)?;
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

fn make_ollama_blob_source(
    ext_manifest: Option<&Arc<OllamaManifest>>,
    blob_key: &str,
    subtensor_name: &str,
    dtype: DataType,
    shape: Box<[u32]>,
    bf16_to_f32: bool,
) -> VirtualTensorSource {
    match ext_manifest {
        Some(manifest) => VirtualTensorSource::OllamaExternalBlob {
            manifest: Arc::clone(manifest),
            blob_key: blob_key.to_owned(),
            subtensor_name: subtensor_name.to_owned(),
            dtype,
            shape,
            bf16_to_f32,
        },
        None => VirtualTensorSource::OllamaBlob {
            blob_key: blob_key.to_owned(),
            subtensor_name: subtensor_name.to_owned(),
            dtype,
            shape,
            bf16_to_f32,
        },
    }
}

fn register_weight_tensors_from<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    ext_manifest: Option<&Arc<OllamaManifest>>,
    virtual_weight_prefix: &str,
    blob_key: &str,
) -> std::io::Result<AnyWeightMatrixSpec> {
    let (spec, weight_dtype, out_dim, in_dim) = detect_linear_spec(manifest, blob_key)?;
    match &spec {
        AnyWeightMatrixSpec::FullPrecisionSpec(_) => {
            provider.insert_tensor(
                format!("{virtual_weight_prefix}.weights"),
                make_ollama_blob_source(
                    ext_manifest,
                    blob_key,
                    blob_key,
                    DataType::BF16,
                    [out_dim, in_dim].into(),
                    false,
                ),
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
                make_ollama_blob_source(
                    ext_manifest,
                    blob_key,
                    blob_key,
                    weight_dtype,
                    [out_dim, packed_cols].into(),
                    false,
                ),
            );
            provider.insert_tensor(
                format!("{virtual_weight_prefix}.scales"),
                make_ollama_blob_source(
                    ext_manifest,
                    blob_key,
                    &format!("{blob_key}.scale"),
                    scale_dtype,
                    [out_dim, in_dim / mf.group_size].into(),
                    false,
                ),
            );
            if matches!(mf.scale_mode, MicrofloatScaleMode::Nvfp4) {
                provider.insert_tensor(
                    format!("{virtual_weight_prefix}.global_scale"),
                    make_ollama_blob_source(
                        ext_manifest,
                        blob_key,
                        &format!("{blob_key}.global_scale"),
                        DataType::F32,
                        [1].into(),
                        false,
                    ),
                );
            }
        },
        _ => unreachable!(),
    }
    Ok(spec)
}

fn register_weight_tensors<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    virtual_weight_prefix: &str,
    blob_key: &str,
) -> std::io::Result<AnyWeightMatrixSpec> {
    register_weight_tensors_from(provider, manifest, None, virtual_weight_prefix, blob_key)
}

fn register_linear_from<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    ext_manifest: Option<&Arc<OllamaManifest>>,
    virtual_linear_prefix: &str,
    blob_key: &str,
) -> std::io::Result<()> {
    let w_prefix = format!("{virtual_linear_prefix}.weights");
    let spec = register_weight_tensors_from(provider, manifest, ext_manifest, &w_prefix, blob_key)?;
    provider
        .insert_metadata(format!("{w_prefix}.spec"), serde_json::to_string(&spec).expect("serialize WeightMatrixSpec"));
    Ok(())
}

fn register_linear<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    virtual_linear_prefix: &str,
    blob_key: &str,
) -> std::io::Result<()> {
    register_linear_from(provider, manifest, None, virtual_linear_prefix, blob_key)
}

fn register_output_stack_from<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    ext_manifest: Option<&Arc<OllamaManifest>>,
    stack_prefix: &str,
    parts: &[(&str, u32)],
) -> std::io::Result<()> {
    let mut stack_parts = Vec::with_capacity(parts.len());
    for (idx, &(blob_key, rows)) in parts.iter().enumerate() {
        let part_prefix = format!("{stack_prefix}.parts.{idx}");
        let spec = register_weight_tensors_from(provider, manifest, ext_manifest, &part_prefix, blob_key)?;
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

fn register_output_stack<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    stack_prefix: &str,
    parts: &[(&str, u32)],
) -> std::io::Result<()> {
    register_output_stack_from(provider, manifest, None, stack_prefix, parts)
}

fn register_stacked_linear_from<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    ext_manifest: Option<&Arc<OllamaManifest>>,
    virtual_linear_prefix: &str,
    parts: &[(&str, u32)],
) -> std::io::Result<()> {
    register_output_stack_from(provider, manifest, ext_manifest, &format!("{virtual_linear_prefix}.weights"), parts)
}

fn register_stacked_linear<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    manifest: &OllamaManifest,
    virtual_linear_prefix: &str,
    parts: &[(&str, u32)],
) -> std::io::Result<()> {
    register_output_stack(provider, manifest, &format!("{virtual_linear_prefix}.weights"), parts)
}

fn register_rmsnorm_from<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    ext_manifest: Option<&Arc<OllamaManifest>>,
    virtual_norm_prefix: &str,
    blob_key: &str,
    shape: &[u32],
) {
    provider.insert_tensor(
        format!("{virtual_norm_prefix}.scales"),
        make_ollama_blob_source(ext_manifest, blob_key, blob_key, DataType::F32, shape.into(), true),
    );
}

fn register_rmsnorm<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    virtual_norm_prefix: &str,
    blob_key: &str,
    shape: &[u32],
) {
    register_rmsnorm_from(provider, None, virtual_norm_prefix, blob_key, shape);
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

/// Row width (BF16 values) of the PLE n-gram table: `ple_embed_dim / ((ngram_size - 1) * heads_per_ngram)`.
fn ple_row_dim(
    ngram_size: u32,
    heads_per_ngram: u32,
    ple_embed_dim: u32,
) -> std::io::Result<u32> {
    let num_heads = ngram_size
        .checked_sub(1)
        .and_then(|n| n.checked_mul(heads_per_ngram))
        .filter(|&heads| heads > 0)
        .ok_or_else(|| {
        invalid_data(format!(
            "invalid PLE config: ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram} must give at least one head"
        ))
    })?;
    match ple_embed_dim / num_heads {
        0 => Err(invalid_data(format!("ple_embed_dim {ple_embed_dim} is smaller than the {num_heads} PLE heads"))),
        row_dim => Ok(row_dim),
    }
}

fn translate_qwen4<B: Backend>(
    manifest: &OllamaManifest,
    cfg_val: &serde_json::Value,
    provider: &mut VirtualParameterProvider<'_, B>,
    governor: Arc<MemoryGovernor>,
    tokenizer: Option<&Tokenizer>,
) -> std::io::Result<LanguageModelConfig> {
    let text_val = cfg_val.get("text_config").unwrap_or(cfg_val);
    let hf: HfQwen4TextConfig = serde_json::from_value(text_val.clone())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    if hf.layer_types.len() != hf.num_hidden_layers as usize {
        return Err(invalid_data(format!(
            "layer_types has {} entries but num_hidden_layers is {}",
            hf.layer_types.len(),
            hf.num_hidden_layers
        )));
    }
    let active_layers = hf.layer_types.len();

    // Determine PLE injection layer (`ple_layer_ids` in config is 1-based -> prologue of 0-based layer `id - 1`).
    let ple_blob_layer = if !hf.ple_layer_ids.is_empty() {
        hf.ple_layer_ids[0].saturating_sub(1)
    } else {
        1
    };
    // Validate the PLE (n-gram) geometry before touching any blob.
    let ple_row_dim = if hf.split_ngram_parts > 0 && (ple_blob_layer as usize) < active_layers {
        Some(ple_row_dim(hf.ngram_size, hf.heads_per_ngram, hf.ple_embed_dim)?)
    } else {
        None
    };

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

    let expert_dense_cfg =
        DenseMLPConfig::unclipped(LinearConfig {}, AnyActivation::SiLU(SiLU::default()), false, false);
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
                for (dst_leaf, src_leaf) in [("a_log", "linear_attn.A_log"), ("dt_bias", "linear_attn.dt_bias")] {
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
                        OutputStackPart {
                            rows: q_rows,
                            spec: bf16_spec.clone(),
                        },
                        OutputStackPart {
                            rows: kv_rows,
                            spec: spec_k,
                        },
                        OutputStackPart {
                            rows: kv_rows,
                            spec: spec_v,
                        },
                        OutputStackPart {
                            rows: idx_rows,
                            spec: spec_idx,
                        },
                        OutputStackPart {
                            rows: q_rows,
                            spec: bf16_spec,
                        },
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
        register_linear(provider, manifest, &format!("{mlp_prefix}.router"), &format!("{h_prefix}.mlp.gate.weight"))?;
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
                .map(|&v| u32::try_from(v).map_err(|_| invalid_data(format!("invalid PLE head vocab size {v}"))))
                .collect::<std::io::Result<Vec<_>>>()?
                .into_boxed_slice();
            let total_rows = head_vocab_sizes
                .iter()
                .try_fold(0u32, |total, &v| total.checked_add(v))
                .ok_or_else(|| invalid_data("PLE head vocab sizes overflow u32"))?;
            let row_dim = ple_row_dim.ok_or_else(|| invalid_data("PLE geometry was not validated"))?;
            let row_bytes = row_dim.checked_mul(2).ok_or_else(|| invalid_data("PLE row width overflows u32"))?;

            let sharded_ple = Arc::new(OllamaShardedPleTable::open_qwen4_shards(
                manifest,
                &format!("{ple_h}.ple_embedding.ngram_embedding"),
                hf.split_ngram_parts as usize,
                DEFAULT_HOT_ROW_CACHE_BYTES,
                Some(governor.clone()),
            )?);
            // The declared `[total_rows, row_dim * 2]` byte table must match what the shards actually hold.
            sharded_ple.validate_layout(total_rows as usize, row_dim as usize)?;
            // Opt-in (UZU_PLE_PREWARM): read the shards into the OS page cache in the background (ADR-021).
            if crate::engine::ple_prewarm_config::ple_prewarm_enabled()
                && let Err(error) = sharded_ple.start_prewarm()
            {
                eprintln!("[ple-prewarm] could not start the pre-warm thread: {error}");
            }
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
                    shape: [total_rows, row_bytes].into(),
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
            stop_token_ids: qwen4_chat_stop_tokens(&hf.eos_token_id, tokenizer),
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
    force_full_rope_for_ollama_mlx: bool,
    provider: &mut VirtualParameterProvider<'_, B>,
) -> std::io::Result<LanguageModelConfig> {
    let hf: HfLfm3Config =
        serde_json::from_slice(cfg_bytes).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    if !hf.tie_word_embeddings {
        return Err(invalid_data("LFM3 Ollama adapter currently expects tied embeddings"));
    }
    if hf.layer_types.len() != hf.num_hidden_layers as usize {
        return Err(invalid_data(format!(
            "layer_types has {} entries but num_hidden_layers is {}",
            hf.layer_types.len(),
            hf.num_hidden_layers
        )));
    }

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

                let rope_params = if is_sliding {
                    swa_rope
                } else {
                    full_rope
                };
                let rope_dim = if force_full_rope_for_ollama_mlx {
                    hf.head_dim
                } else {
                    let partial_rotary_factor = rope_params.partial_rotary_factor.unwrap_or(0.5);
                    (hf.head_dim as f32 * partial_rotary_factor).round() as u32
                };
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

#[derive(Debug, Deserialize)]
struct HfDFlash2InnerConfig {
    block_size: u32,
    target_layer_ids: Box<[u32]>,
    #[serde(default = "default_dflash2_mask_token")]
    mask_token_id: u64,
    #[serde(default)]
    conv_kernel_size: u32,
    #[serde(default)]
    conv_group_size: u32,
    #[serde(default)]
    selector_rank: u32,
    #[serde(default)]
    selector_top_k: u32,
}

fn default_dflash2_mask_token() -> u64 {
    248077
}

#[derive(Debug, Deserialize)]
struct HfDFlash2Config {
    hidden_size: u32,
    vocab_size: u32,
    max_position_embeddings: u32,
    num_hidden_layers: u32,
    intermediate_size: u32,
    #[serde(default = "default_norm_eps")]
    rms_norm_eps: f32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    #[serde(default)]
    sliding_window: Option<u32>,
    #[serde(default = "default_dflash2_rope_theta")]
    rope_theta: f32,
    #[serde(default)]
    block_size: Option<u32>,
    #[serde(default)]
    dflash_config: Option<HfDFlash2InnerConfig>,
}

fn default_dflash2_rope_theta() -> f32 {
    10_000_000.0
}

fn dflash_norm(eps: f32) -> NormalizationConfig {
    NormalizationConfig {
        epsilon: eps,
        scale_offset: None,
        upcast_mode: UpcastMode::OnlyNormalization,
        subtract_mean: false,
        has_scale: true,
        has_biases: false,
    }
}

fn translate_ollama_dflash2<B: Backend>(
    provider: &mut VirtualParameterProvider<'_, B>,
    dflash_manifest: &Arc<OllamaManifest>,
    is_external: bool,
    num_target_layers: u32,
) -> std::io::Result<(DFlashSpeculatorConfig, DFlashTfmTreeShape, usize)> {
    let cfg_bytes = dflash_manifest.read_json_bytes("draft/config.json")?;
    let df: HfDFlash2Config =
        serde_json::from_slice(&cfg_bytes).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let inner = df.dflash_config.as_ref().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "draft/config.json missing dflash_config")
    })?;
    let ext = is_external.then_some(dflash_manifest);
    let prefix = "speculator.draft_model";
    let h = df.hidden_size;
    let i_dim = df.intermediate_size;
    let kv_rows = df.num_key_value_heads * df.head_dim;
    let block_size = df.block_size.unwrap_or(inner.block_size);
    let conv_ksz = inner.conv_kernel_size;
    let conv_gsz = inner.conv_group_size;

    let mut total_bytes = 0usize;
    let mut track_blob = |name: &str| {
        if let Some(p) = dflash_manifest.blob_path_for(name)
            && let Ok(meta) = std::fs::metadata(p)
        {
            total_bytes += meta.len() as usize;
        }
    };

    register_linear_from(provider, dflash_manifest, ext, &format!("{prefix}.context_projection"), "draft.fc.weight")?;
    track_blob("draft.fc.weight");
    register_rmsnorm_from(provider, ext, &format!("{prefix}.context_norm"), "draft.hidden_norm.weight", &[h]);
    track_blob("draft.hidden_norm.weight");
    register_rmsnorm_from(provider, ext, &format!("{prefix}.output_norm"), "draft.norm.weight", &[h]);
    track_blob("draft.norm.weight");

    let mut kv_parts = Vec::with_capacity(df.num_hidden_layers as usize * 2);
    for layer_idx in 0..df.num_hidden_layers {
        kv_parts.push((format!("draft.layers.{layer_idx}.self_attn.k_proj.weight"), kv_rows));
        kv_parts.push((format!("draft.layers.{layer_idx}.self_attn.v_proj.weight"), kv_rows));
    }
    let kv_refs: Vec<(&str, u32)> = kv_parts.iter().map(|(k, r)| (k.as_str(), *r)).collect();
    register_stacked_linear_from(provider, dflash_manifest, ext, &format!("{prefix}.state_kv_projection"), &kv_refs)?;

    let rope_config = AnyRoPEConfig::UnscaledRoPEConfig(UnscaledRoPEConfig {
        ty: Default::default(),
        base: df.rope_theta,
        max_sequence_length: df.max_position_embeddings,
        head_dim: df.head_dim,
    });
    let norm_cfg = dflash_norm(df.rms_norm_eps);
    let q_rows = df.num_attention_heads * df.head_dim;

    let conv_config = (conv_ksz > 0 && conv_gsz > 0).then(|| TransformerLayerConvConfig {
        conv_config: SeparableCausalConvConfig {
            has_biases: false,
        },
        kernel_projection_config: LinearConfig {},
        conv_kernel_size: conv_ksz,
        conv_group_size: conv_gsz,
    });

    let mut layer_configs = Vec::with_capacity(df.num_hidden_layers as usize);
    for layer_idx in 0..df.num_hidden_layers {
        let vp = format!("{prefix}.layers.{layer_idx}");
        let hp = format!("draft.layers.{layer_idx}");

        register_rmsnorm_from(
            provider,
            ext,
            &format!("{vp}.mixer.pre_norm"),
            &format!("{hp}.input_layernorm.weight"),
            &[h],
        );
        if conv_config.is_some() {
            for (sub, hp_conv) in [("mixer.conv", "attention_conv"), ("mlp.conv", "mlp_conv")] {
                let bk = format!("{hp}.{hp_conv}.base_kernel");
                let kp = format!("{hp}.{hp_conv}.kernel_projection.weight");
                track_blob(&bk);
                track_blob(&kp);
                provider.insert_tensor(
                    format!("{vp}.{sub}.pre_conv.weights"),
                    VirtualTensorSource::OllamaDFlashConvKernel {
                        manifest: Arc::clone(dflash_manifest),
                        blob_key: bk.clone(),
                        subtensor_name: bk.clone(),
                        shape: [h, conv_ksz].into(),
                        kernel_size: conv_ksz,
                        side: 0,
                    },
                );
                provider.insert_tensor(
                    format!("{vp}.{sub}.post_conv.weights"),
                    VirtualTensorSource::OllamaDFlashConvKernel {
                        manifest: Arc::clone(dflash_manifest),
                        blob_key: bk.clone(),
                        subtensor_name: bk,
                        shape: [h, conv_ksz].into(),
                        kernel_size: conv_ksz,
                        side: 1,
                    },
                );
                register_linear_from(provider, dflash_manifest, ext, &format!("{vp}.{sub}.kernel_projection"), &kp)?;
            }
        }

        let q_k = format!("{hp}.self_attn.q_proj.weight");
        let k_k = format!("{hp}.self_attn.k_proj.weight");
        let v_k = format!("{hp}.self_attn.v_proj.weight");
        let o_k = format!("{hp}.self_attn.o_proj.weight");
        track_blob(&q_k);
        track_blob(&k_k);
        track_blob(&v_k);
        track_blob(&o_k);
        register_stacked_linear_from(
            provider,
            dflash_manifest,
            ext,
            &format!("{vp}.mixer.body.qkvg_projection"),
            &[(&q_k, q_rows), (&k_k, kv_rows), (&v_k, kv_rows)],
        )?;
        register_rmsnorm_from(
            provider,
            ext,
            &format!("{vp}.mixer.body.query_norm"),
            &format!("{hp}.self_attn.q_norm.weight"),
            &[df.head_dim],
        );
        register_rmsnorm_from(
            provider,
            ext,
            &format!("{vp}.mixer.body.key_norm"),
            &format!("{hp}.self_attn.k_norm.weight"),
            &[df.head_dim],
        );
        register_linear_from(provider, dflash_manifest, ext, &format!("{vp}.mixer.body.out_projection"), &o_k)?;

        register_rmsnorm_from(
            provider,
            ext,
            &format!("{vp}.mlp.pre_norm"),
            &format!("{hp}.post_attention_layernorm.weight"),
            &[h],
        );
        let up_k = format!("{hp}.mlp.up_proj.weight");
        let gate_k = format!("{hp}.mlp.gate_proj.weight");
        let down_k = format!("{hp}.mlp.down_proj.weight");
        track_blob(&up_k);
        track_blob(&gate_k);
        track_blob(&down_k);
        register_stacked_linear_from(
            provider,
            dflash_manifest,
            ext,
            &format!("{vp}.mlp.body.up_projection"),
            &[(&up_k, i_dim), (&gate_k, i_dim)],
        )?;
        register_linear_from(provider, dflash_manifest, ext, &format!("{vp}.mlp.body.down_projection"), &down_k)?;

        layer_configs.push(TransformerLayerConfig {
            prologue_configs: [].into(),
            mixer: MixerSublayerConfig {
                common: SublayerConfigCommon {
                    pre_norm_config: Some(norm_cfg.clone()),
                    conv_config: conv_config.clone(),
                    post_norm_config: None,
                    connection_config: None,
                    output_conv_config: None,
                },
                body_config: AnyTokenMixerConfig::AttentionConfig(AttentionConfig {
                    ty: Default::default(),
                    qkvg_projection_config: LinearConfig {},
                    out_projection_config: LinearConfig {},
                    query_norm_config: Some(HeadNormConfig::Normalization(norm_cfg.clone())),
                    key_norm_config: Some(HeadNormConfig::Normalization(norm_cfg.clone())),
                    num_heads: df.num_attention_heads,
                    num_groups: df.num_key_value_heads,
                    head_dim: df.head_dim,
                    is_causal: true,
                    scale: Some(1.0 / (df.head_dim as f32).sqrt()),
                    sliding_window_size: df.sliding_window,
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
                }),
            },
            mlp: MlpSublayerConfig {
                common: SublayerConfigCommon {
                    pre_norm_config: Some(norm_cfg.clone()),
                    conv_config: conv_config.clone(),
                    post_norm_config: None,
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
            rope_config: Some(rope_config.clone()),
        });
    }

    let mut candidate_selector_config = None;
    let hp_sel = "draft.candidate_selector.hidden_projection.weight";
    let pre_sel = "draft.candidate_selector.predecessor_codebook";
    let suc_sel = "draft.candidate_selector.successor_codebook";
    if inner.selector_rank > 0
        && inner.selector_top_k > 0
        && dflash_manifest.blob_path_for(hp_sel).is_some()
        && dflash_manifest.blob_path_for(pre_sel).is_some()
        && dflash_manifest.blob_path_for(suc_sel).is_some()
    {
        track_blob(hp_sel);
        track_blob(pre_sel);
        track_blob(suc_sel);
        let sel_prefix = "speculator.candidate_selector";
        register_linear_from(provider, dflash_manifest, ext, &format!("{sel_prefix}.hidden_projection"), hp_sel)?;
        provider.insert_tensor(
            format!("{sel_prefix}.predecessor_codebook"),
            make_ollama_blob_source(
                ext,
                pre_sel,
                pre_sel,
                DataType::BF16,
                [df.vocab_size, inner.selector_rank].into(),
                false,
            ),
        );
        provider.insert_tensor(
            format!("{sel_prefix}.successor_codebook"),
            make_ollama_blob_source(
                ext,
                suc_sel,
                suc_sel,
                DataType::BF16,
                [df.vocab_size, inner.selector_rank].into(),
                false,
            ),
        );
        candidate_selector_config = Some(DFlashCandidateSelectorConfig {
            rank: inner.selector_rank,
            top_k: inner.selector_top_k,
            vocab_size: df.vocab_size,
            hidden_projection_config: LinearConfig {},
        });
    }

    let draft_config = DFlashDraftConfig {
        model_dim: h,
        hidden_dim: i_dim,
        block_size,
        mask_token_id: inner.mask_token_id,
        target_layer_ids: inner.target_layer_ids.clone(),
        num_target_layers,
        vocab_size: df.vocab_size,
        context_projection_config: LinearConfig {},
        context_norm_config: norm_cfg.clone(),
        rope_config,
        layer_configs: layer_configs.into_boxed_slice(),
        output_norm_config: norm_cfg,
    };
    let use_selector =
        candidate_selector_config.is_some() && std::env::var("UZU_DFLASH_SELECTOR").ok().as_deref() != Some("0");
    let default_budget = if draft_config.layer_configs.iter().all(|l| match &l.mixer.body_config {
        AnyTokenMixerConfig::AttentionConfig(a) => a.is_causal,
        _ => false,
    }) {
        block_size.min(4)
    } else {
        block_size
    };
    let budget = std::env::var("UZU_DFLASH_BUDGET")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .map(|b| clamp_dflash_budget(b, block_size))
        .unwrap_or(default_budget);
    let spec_config = DFlashSpeculatorConfig {
        ty: Default::default(),
        draft_config,
        adapter_config: None,
        confidence_head_config: None,
        candidate_selector_config,
    };
    let shape = DFlashTfmTreeShape {
        tree_budget: budget,
        max_tree_depth: budget,
        dflash_depth_override: (budget < block_size).then_some(budget),
        construction_method: if use_selector {
            DFlashTfmTreeConstructionMethod::CandidateSelector
        } else {
            DFlashTfmTreeConstructionMethod::Argmax
        },
    };
    Ok((spec_config, shape, total_bytes))
}

enum DrafterFile {
    /// A JSON Ollama manifest (first non-whitespace byte is `{`).
    Manifest,
    /// Anything else; handed to the safetensors loader, which validates it.
    Safetensors,
}

/// Decides what a `--drafter` file is from its first bytes, without reading the whole file.
///
/// A safetensors file starts with a little-endian `u64` header length followed by a `{...}` JSON header, so
/// that is recognised first (its length prefix can itself begin with `{`).
fn classify_drafter_file(path: &Path) -> std::io::Result<DrafterFile> {
    use std::{io::Read, os::unix::fs::FileExt};

    const MAX_WHITESPACE_SCAN_BYTES: usize = 1024 * 1024;

    let mut file = std::fs::File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut prefix = [0u8; 9];
    if file.read_exact_at(&mut prefix, 0).is_ok() {
        let header_len = u64::from_le_bytes(prefix[..8].try_into().expect("8 bytes"));
        if prefix[8] == b'{' && crate::safetensors_ollama::checked_header_data_start(header_len, file_len).is_ok() {
            return Ok(DrafterFile::Safetensors);
        }
    }
    let mut scanned = 0usize;
    let mut chunk = [0u8; 4096];
    while scanned < MAX_WHITESPACE_SCAN_BYTES {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        if let Some(byte) = chunk[..read].iter().find(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r')) {
            return Ok(if *byte == b'{' {
                DrafterFile::Manifest
            } else {
                DrafterFile::Safetensors
            });
        }
        scanned += read;
    }
    Ok(DrafterFile::Safetensors)
}

/// Whether a drafter manifest layer is an MTP tensor: `mtp.*`, or the `blk.40` segment (not `blk.400`).
fn is_mtp_tensor_name(name: &str) -> bool {
    name.starts_with("mtp.") || name.split('.').zip(name.split('.').skip(1)).any(|(a, b)| a == "blk" && b == "40")
}

/// Clamps a requested DFlash budget to `[2, block_size]` without panicking when `block_size < 2`.
fn clamp_dflash_budget(
    requested: u32,
    block_size: u32,
) -> u32 {
    requested.max(2).min(block_size)
}

enum DrafterSource {
    None,
    VirtualDFlash2(DFlashSpeculatorConfig, DFlashTfmTreeShape),
    DirectoryDFlash(crate::speculators::dflash_tfm::ResolvedDFlashTfmSpeculator),
    #[allow(dead_code)]
    StandaloneMtpValidated {
        tensor_count: usize,
        weight_bytes: usize,
    },
}

pub(crate) async fn load_ollama_language_model<B: Backend>(
    engine: &Arc<Engine<B>>,
    manifest_path: &Path,
    drafter_path: Option<&Path>,
    enable_ane_lfm3: bool,
) -> Result<LanguageModel<B>, EngineLoadLanguageModelError<B>> {
    let manifest = Arc::new(OllamaManifest::open(manifest_path, None)?);
    let mut memory_reservations = vec![
        engine
            .governor()
            .try_reserve(
                &format!("ollama-language-model:{}", manifest_path.display()),
                ModelRole::MainCoder,
                manifest.wired_weight_bytes() as usize,
            )
            .map_err(|e| EngineLoadLanguageModelError::IO(std::io::Error::other(e.to_string())))?,
    ];
    let cfg_bytes = manifest.read_json_bytes("config.json")?;
    let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)?;
    let model_type = cfg_val["model_type"].as_str().unwrap_or_default();

    let tok_bytes = manifest
        .read_json_bytes("tokenizer.json")
        .or_else(|_| manifest.read_json_bytes("tokenizer-compat/tokenizer.json"))?;
    let tokenizer = Arc::new(Tokenizer::from_bytes(tok_bytes)?);

    let mut provider = VirtualParameterProvider::<B>::new(manifest.clone(), engine.context().as_ref());
    let config = match model_type {
        "lfm3" => translate_lfm3(&manifest, &cfg_bytes, manifest.runner.as_deref() == Some("mlx"), &mut provider)?,
        "qwen4_moe" | "qwen4_moe_text" => {
            translate_qwen4(&manifest, &cfg_val, &mut provider, engine.governor().clone(), Some(tokenizer.as_ref()))?
        },
        other => {
            return Err(EngineLoadLanguageModelError::IO(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                format!("Ollama graph translator does not yet handle model_type {other:?}"),
            )));
        },
    };

    let num_target_layers = config.decoder_config.transformer_config.layer_configs.len() as u32;
    let drafter_source = match drafter_path {
        None if manifest.blob_path_for("draft/config.json").is_some() => {
            let (spec_cfg, shape, drafter_bytes) =
                translate_ollama_dflash2(&mut provider, &manifest, false, num_target_layers)?;
            memory_reservations.push(
                engine
                    .governor()
                    .try_reserve("ollama:dflash2-bundled", ModelRole::SpeculativeDrafter, drafter_bytes)
                    .map_err(|e| EngineLoadLanguageModelError::IO(std::io::Error::other(e.to_string())))?,
            );
            DrafterSource::VirtualDFlash2(spec_cfg, shape)
        },
        None => DrafterSource::None,
        Some(dpath) if dpath.is_dir() => {
            if dpath.join("shapes.json").exists() {
                if let Some(resolved) = DFlashTfmSpeculator::<B>::resolve(dpath, engine.context().as_ref()).await? {
                    if let Ok(meta) = std::fs::metadata(dpath.join("model.safetensors")) {
                        memory_reservations.push(
                            engine
                                .governor()
                                .try_reserve("dir:dflash", ModelRole::SpeculativeDrafter, meta.len() as usize)
                                .map_err(|e| EngineLoadLanguageModelError::IO(std::io::Error::other(e.to_string())))?,
                        );
                    }
                    DrafterSource::DirectoryDFlash(resolved)
                } else {
                    DrafterSource::None
                }
            } else {
                return Err(EngineLoadLanguageModelError::IO(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("unsupported drafter directory (missing shapes.json): {}", dpath.display()),
                )));
            }
        },
        Some(dpath) => {
            if let DrafterFile::Manifest = classify_drafter_file(dpath)? {
                // A JSON manifest that fails to parse is an error; never fall through to the safetensors branch.
                let ext_manifest = Arc::new(OllamaManifest::open(dpath, None)?);
                if ext_manifest.blob_path_for("draft/config.json").is_some() {
                    let (spec_cfg, shape, drafter_bytes) =
                        translate_ollama_dflash2(&mut provider, &ext_manifest, true, num_target_layers)?;
                    memory_reservations.push(
                        engine
                            .governor()
                            .try_reserve(
                                &format!("ollama:dflash2:{}", dpath.display()),
                                ModelRole::SpeculativeDrafter,
                                drafter_bytes,
                            )
                            .map_err(|e| EngineLoadLanguageModelError::IO(std::io::Error::other(e.to_string())))?,
                    );
                    DrafterSource::VirtualDFlash2(spec_cfg, shape)
                } else {
                    let mut mtp_count = 0usize;
                    let mut mtp_bytes = 0usize;
                    for name in ext_manifest.layer_names() {
                        if is_mtp_tensor_name(name) {
                            mtp_count += 1;
                            if let Some(p) = ext_manifest.blob_path_for(name)
                                && let Ok(meta) = std::fs::metadata(p)
                            {
                                mtp_bytes += meta.len() as usize;
                            }
                        }
                    }
                    if mtp_count == 0 {
                        return Err(EngineLoadLanguageModelError::IO(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "drafter manifest {} contains neither draft/config.json nor mtp.*/blk.40 tensors",
                                dpath.display()
                            ),
                        )));
                    }
                    DrafterSource::StandaloneMtpValidated {
                        tensor_count: mtp_count,
                        weight_bytes: mtp_bytes,
                    }
                }
            } else {
                let loader = ParameterLoader::new(dpath, engine.context().as_ref()).await?;
                let file_bytes = std::fs::metadata(dpath).map(|m| m.len() as usize).unwrap_or(0);
                let _ = loader;
                DrafterSource::StandaloneMtpValidated {
                    tensor_count: 1,
                    weight_bytes: file_bytes,
                }
            }
        },
    };

    let (tree_budget, hidden_indices): (Option<u32>, Option<&[u32]>) = match &drafter_source {
        DrafterSource::VirtualDFlash2(cfg, shape) => {
            (Some(shape.tree_budget), Some(&cfg.draft_config.target_layer_ids))
        },
        DrafterSource::DirectoryDFlash(resolved) => {
            (Some(resolved.tree_budget()), Some(resolved.hidden_feature_indices()))
        },
        DrafterSource::None
        | DrafterSource::StandaloneMtpValidated {
            ..
        } => (None, None),
    };

    let data_type = DataType::BF16;
    // Holds the peak transient MoE repack bytes until the decoder is built (released on error too).
    let moe_load_transient = crate::engine::moe_load_transient::MoeLoadTransientReservation::reserve_for_decoder(
        engine.governor(),
        &manifest_path.display().to_string(),
        &config.decoder_config,
        crate::backends::common::Context::repacks_moe_experts(engine.context().as_ref()),
    )
    .map_err(|e| EngineLoadLanguageModelError::IO(std::io::Error::other(e.to_string())))?;
    let decoder = Decoder::new(
        data_type,
        &config.decoder_config,
        tree_budget,
        hidden_indices,
        &provider.tree().subtree("decoder"),
        engine.context().as_ref(),
    )
    .await?;
    drop(moe_load_transient);

    let speculator = match drafter_source {
        DrafterSource::VirtualDFlash2(cfg, shape) => Some(
            DFlashTfmSpeculator::load_from_tree(
                cfg,
                shape,
                &provider.tree().subtree("speculator"),
                decoder.embedding(),
                engine.context().clone(),
            )
            .await?,
        ),
        DrafterSource::DirectoryDFlash(resolved) => {
            Some(DFlashTfmSpeculator::load(resolved, decoder.embedding(), engine.context().clone()).await?)
        },
        DrafterSource::StandaloneMtpValidated {
            tensor_count,
            weight_bytes,
        } => {
            // No governor memory is reserved: nothing from this drafter is loaded.
            // `tracing` is not a dependency of this crate; stderr warnings are the existing convention here.
            eprintln!(
                "[ollama] warning: standalone MTP drafters are validated but not yet executed; speculation is \
                 disabled ({tensor_count} tensors, {weight_bytes} bytes ignored)"
            );
            None
        },
        DrafterSource::None => None,
    };

    provider.assert_all_tensors_read()?;

    let sampling = Sampling::new(config.decoder_config.vocab_size, data_type);
    let context_ring_update = <B::Kernels as Kernels>::ContextRingUpdateKernel::new(engine.context())
        .map_err(EngineLoadLanguageModelError::Backend)?;
    let vocab_size = config.decoder_config.vocab_size as usize;

    #[cfg(all(feature = "ane", target_os = "macos"))]
    let ane_lfm3 = if enable_ane_lfm3 {
        if model_type == "lfm3" {
            build_ollama_ane_lfm3(&manifest, &cfg_bytes, engine.governor())
        } else {
            eprintln!(
                "[ane] --enable-ane-lfm3 is strictly scoped to LFM3 batched prefill; keeping {model_type} on Metal"
            );
            None
        }
    } else {
        None
    };
    #[cfg(not(all(feature = "ane", target_os = "macos")))]
    if enable_ane_lfm3 {
        eprintln!("[ane] --enable-ane-lfm3 requested without `ane` feature enabled on macOS; falling back to Metal");
    }

    let model = LanguageModel::from_parts(
        engine.clone(),
        decoder,
        speculator,
        sampling,
        context_ring_update,
        config.generation_config,
        tokenizer,
        None,
        vocab_size,
        #[cfg(all(feature = "ane", target_os = "macos"))]
        ane_lfm3,
        memory_reservations,
    );
    model.warm_pipelines();
    Ok(model)
}

#[cfg(all(feature = "ane", target_os = "macos"))]
fn read_ollama_f32_vector(
    manifest: &OllamaManifest,
    key: &str,
) -> std::io::Result<Box<[f32]>> {
    use std::os::unix::fs::FileExt;
    let header = manifest.read_blob_header(key)?;
    let t = header
        .tensors
        .get(key)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("missing tensor {key}")))?;
    let (offset, byte_len) = header.range_from_shape(t)?;
    let mut bytes = vec![0u8; byte_len];
    std::fs::File::open(&header.path)?.read_exact_at(&mut bytes, offset)?;
    let out: Vec<f32> = match t.dtype.as_str() {
        "F32" => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        "BF16" => bytes.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        "F16" => bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        other => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported vector dtype {other} for {key}"),
            ));
        },
    };
    Ok(out.into_boxed_slice())
}

/// Decodes one NVFP4 row: byte `j` of `codes` holds element `2j` (low nibble) and `2j + 1` (high nibble) as FP4
/// E2M1, and each 16-element group shares one E4M3 scale from `scales`; value = `fp4 * e4m3(scale) * global_scale`.
/// `codes` must hold `out.len() / 2` bytes and `scales` `out.len() / 16`. A non-finite result (an E4M3 NaN scale) is
/// an error, so the ANE loader falls back to Metal instead of feeding NaN to the ANE.
#[cfg(all(feature = "ane", target_os = "macos"))]
pub(crate) fn nvfp4_row_to_f32(
    codes: &[u8],
    scales: &[u8],
    global_scale: f32,
    out: &mut [f32],
) -> std::io::Result<()> {
    if out.len() % 16 != 0 || codes.len() * 2 != out.len() || scales.len() * 16 != out.len() {
        return Err(invalid_data(format!(
            "NVFP4 row of {} elements needs {} code bytes and {} scales, got {} and {}",
            out.len(),
            out.len() / 2,
            out.len() / 16,
            codes.len(),
            scales.len()
        )));
    }
    for ((group, group_codes), &scale_bits) in out.chunks_exact_mut(16).zip(codes.chunks_exact(8)).zip(scales) {
        let scale = crate::safetensors_ollama::cpu_e4m3_to_f32(scale_bits) * global_scale;
        for (pair, &byte) in group.chunks_exact_mut(2).zip(group_codes) {
            pair[0] = crate::safetensors_ollama::cpu_fp4_to_f32(byte & 0xF) * scale;
            pair[1] = crate::safetensors_ollama::cpu_fp4_to_f32(byte >> 4) * scale;
        }
    }
    if let Some(index) = out.iter().position(|value| !value.is_finite()) {
        return Err(invalid_data(format!("NVFP4 element {index} decodes to {}", out[index])));
    }
    Ok(())
}

/// `(rows, FP16 columns)` of a 2-D weight as loaded for the ANE: packed `U32` words hold four FP8 (mxfp8) or eight
/// FP4 (nvfp4) elements, so their FP16 width is `u32_cols * 4` or `* 8`; everything else keeps `shape[1]`.
#[cfg(all(feature = "ane", target_os = "macos"))]
fn ollama_fp16_dims(
    key: &str,
    dtype: &str,
    quant_type: &str,
    shape: &[usize],
) -> std::io::Result<(usize, usize)> {
    let &[rows, cols] = shape else {
        return Err(invalid_data(format!("expected 2D weight for {key}, got shape {shape:?}")));
    };
    if dtype == "U32" && quant_type == "mxfp8" {
        let cols =
            cols.checked_mul(4).ok_or_else(|| invalid_data(format!("mxfp8 column count overflows for {key}")))?;
        Ok((rows, cols))
    } else if dtype == "U32" && quant_type == "nvfp4" {
        let cols =
            cols.checked_mul(8).ok_or_else(|| invalid_data(format!("nvfp4 column count overflows for {key}")))?;
        Ok((rows, cols))
    } else {
        Ok((rows, cols))
    }
}

/// Reads an NVFP4 tensor's packed codes, its `.scale` (E4M3, one per 16 elements) and its `.global_scale`.
#[cfg(all(feature = "ane", target_os = "macos"))]
fn read_nvfp4_parts(
    header: &crate::safetensors_ollama::BlobHeader,
    file: &std::fs::File,
    key: &str,
    codes_meta: &crate::safetensors_ollama::BlobTensorMeta,
) -> std::io::Result<(Vec<u8>, Vec<u8>, f32)> {
    use std::os::unix::fs::FileExt;
    check_nvfp4_group_size(header, key)?;
    let read = |meta: &crate::safetensors_ollama::BlobTensorMeta| -> std::io::Result<Vec<u8>> {
        let (offset, len) = header.range_from_shape(meta)?;
        let mut bytes = vec![0u8; len];
        file.read_exact_at(&mut bytes, offset)?;
        Ok(bytes)
    };
    let meta = |suffix: &str| {
        let name = format!("{key}{suffix}");
        header.tensors.get(&name).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("missing {name}")))
    };
    let scale_meta = meta(".scale")?;
    let gs_meta = meta(".global_scale")?;
    let global_scale =
        crate::safetensors_ollama::read_global_scale_f32(file, header, &format!("{key}.global_scale"), gs_meta)?;
    if !global_scale.is_finite() {
        return Err(invalid_data(format!("{key}.global_scale is not finite")));
    }
    Ok((read(codes_meta)?, read(scale_meta)?, global_scale))
}

/// The ANE decode assumes NVFP4's 16-element scale groups; a blob declaring another `group_size` is refused.
#[cfg(all(feature = "ane", target_os = "macos"))]
fn check_nvfp4_group_size(
    header: &crate::safetensors_ollama::BlobHeader,
    key: &str,
) -> std::io::Result<()> {
    match header.metadata.get("group_size").map(|value| value.trim()) {
        None | Some("16") => Ok(()),
        Some(other) => Err(invalid_data(format!("{key}: nvfp4 group_size {other} is not supported on the ANE (needs 16)"))),
    }
}

/// How the ANE reads token embedding rows from `key`, and the file offset of its row data. BF16 `[vocab, hidden]`
/// rows are read as is; NVFP4 (`U32 [vocab, hidden / 8]` codes with `.scale` and `.global_scale`) rows are decoded.
/// Anything else is an error, so the caller falls back to Metal instead of misreading the rows.
#[cfg(all(feature = "ane", target_os = "macos"))]
fn ane_embed_rows(
    header: &crate::safetensors_ollama::BlobHeader,
    key: &str,
    hidden: usize,
    vocab: usize,
) -> std::io::Result<(crate::engine::language_model::AneEmbedRows, u64)> {
    use crate::engine::language_model::AneEmbedRows;
    let meta =
        header.tensors.get(key).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("missing {key}")))?;
    let quant_type = header.metadata.get("quant_type").map(String::as_str).unwrap_or("");
    let (offset, _) = header.range_from_shape(meta)?;
    match (meta.dtype.as_str(), quant_type, meta.shape.as_slice()) {
        ("BF16", _, &[rows, cols]) if rows >= vocab && cols == hidden => Ok((AneEmbedRows::Bf16, offset)),
        ("U32", "nvfp4", &[rows, cols]) if rows >= vocab && cols.checked_mul(8) == Some(hidden) && hidden % 16 == 0 => {
            check_nvfp4_group_size(header, key)?;
            let scale_name = format!("{key}.scale");
            let scale_meta = header
                .tensors
                .get(&scale_name)
                .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("missing {scale_name}")))?;
            if scale_meta.shape.as_slice() != [rows, hidden / 16] {
                return Err(invalid_data(format!(
                    "{scale_name} has shape {:?}, expected [{rows}, {}]",
                    scale_meta.shape,
                    hidden / 16
                )));
            }
            let (scale_offset, _) = header.range_from_shape(scale_meta)?;
            let gs_name = format!("{key}.global_scale");
            let gs_meta = header
                .tensors
                .get(&gs_name)
                .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("missing {gs_name}")))?;
            let file = std::fs::File::open(&header.path)?;
            let global_scale = crate::safetensors_ollama::read_global_scale_f32(&file, header, &gs_name, gs_meta)?;
            if !global_scale.is_finite() {
                return Err(invalid_data(format!("{gs_name} is not finite")));
            }
            Ok((
                AneEmbedRows::Nvfp4 {
                    scale_offset,
                    global_scale,
                },
                offset,
            ))
        },
        (dtype, quant_type, shape) => Err(invalid_data(format!(
            "{key}: ANE embeddings support BF16 [vocab, {hidden}] or nvfp4, got dtype={dtype} quant_type={quant_type:?} \
             shape={shape:?}"
        ))),
    }
}

#[cfg(all(feature = "ane", target_os = "macos"))]
fn read_ollama_linear_parts_raw(
    manifest: &OllamaManifest,
    key: &str,
) -> std::io::Result<(usize, usize, Vec<half::f16>)> {
    use std::os::unix::fs::FileExt;
    let header = manifest.read_blob_header(key)?;
    let t = header
        .tensors
        .get(key)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("missing tensor {key}")))?;
    let file = std::fs::File::open(&header.path)?;
    let quant_type = header.metadata.get("quant_type").map(String::as_str).unwrap_or("");
    let (rows, cols) = ollama_fp16_dims(key, &t.dtype, quant_type, &t.shape)?;
    let elements =
        rows.checked_mul(cols).ok_or_else(|| invalid_data(format!("weight element count overflows for {key}")))?;
    if t.dtype == "U32" && quant_type == "mxfp8" {
        let (code_off, code_bytes_len) = header.range_from_shape(t)?;
        let mut codes = vec![0u8; code_bytes_len];
        file.read_exact_at(&mut codes, code_off)?;
        let scale_key = format!("{key}.scale");
        let st = header
            .tensors
            .get(&scale_key)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("missing scale {scale_key}")))?;
        let (scale_off, scale_len) = header.range_from_shape(st)?;
        let mut scales = vec![0u8; scale_len];
        file.read_exact_at(&mut scales, scale_off)?;
        let surf = crate::backends::ane::lfm3_prefill::mxfp8_to_fp16_iosurface(&codes, &scales, rows, cols)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        let mut vals = Vec::with_capacity(elements);
        let copied = surf
            .read_f16(|s| s.get(..elements).map(|prefix| vals.extend_from_slice(prefix)).is_some())
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        if !copied {
            return Err(invalid_data(format!("ANE surface for {key} is smaller than {elements} FP16 values")));
        }
        Ok((rows, cols, vals))
    } else if t.dtype == "U32" && quant_type == "nvfp4" {
        let (codes, scales, global_scale) = read_nvfp4_parts(&header, &file, key, t)?;
        let code_row = cols / 2;
        let scale_row = cols / 16;
        if codes.len() != rows * code_row || scales.len() != rows * scale_row {
            return Err(invalid_data(format!(
                "{key}: nvfp4 codes/scales hold {}/{} bytes, a {rows}x{cols} weight needs {}/{}",
                codes.len(),
                scales.len(),
                rows * code_row,
                rows * scale_row
            )));
        }
        let mut row = vec![0.0f32; cols];
        let mut vals = Vec::with_capacity(elements);
        for r in 0..rows {
            nvfp4_row_to_f32(
                &codes[r * code_row..(r + 1) * code_row],
                &scales[r * scale_row..(r + 1) * scale_row],
                global_scale,
                &mut row,
            )
            .map_err(|error| invalid_data(format!("{key} row {r}: {error}")))?;
            vals.extend(row.iter().map(|&v| half::f16::from_f32(v)));
            if let Some(col) = vals[r * cols..].iter().position(|value| !value.is_finite()) {
                return Err(invalid_data(format!("{key} row {r} col {col} overflows FP16")));
            }
        }
        Ok((rows, cols, vals))
    } else {
        let (offset, byte_len) = header.range_from_shape(t)?;
        let mut bytes = vec![0u8; byte_len];
        file.read_exact_at(&mut bytes, offset)?;
        let vals: Vec<half::f16> = match t.dtype.as_str() {
            "BF16" => bytes
                .chunks_exact(2)
                .map(|c| half::f16::from_f32(half::bf16::from_le_bytes([c[0], c[1]]).to_f32()))
                .collect(),
            "F16" => bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]])).collect(),
            "F32" => bytes
                .chunks_exact(4)
                .map(|c| half::f16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect(),
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unsupported dtype {other} for {key}"),
                ));
            },
        };
        if vals.len() != elements {
            return Err(invalid_data(format!("{key} holds {} values but its shape needs {elements}", vals.len())));
        }
        Ok((rows, cols, vals))
    }
}

#[cfg(all(feature = "ane", target_os = "macos"))]
fn load_stacked_fp16_iosurface(
    manifest: &OllamaManifest,
    keys: &[&str],
) -> std::io::Result<std::sync::Arc<crate::backends::ane::iosurface_bridge::AneIoSurface>> {
    let mut total_rows = 0usize;
    let mut expected_cols = None;
    let mut all_vals = Vec::new();
    for &key in keys {
        let (rows, cols, vals) = read_ollama_linear_parts_raw(manifest, key)?;
        if let Some(c) = expected_cols {
            if c != cols {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("mismatched cols in stacked ANE weight {key}: {cols} != {c}"),
                ));
            }
        } else {
            expected_cols = Some(cols);
        }
        total_rows = total_rows.checked_add(rows).ok_or_else(|| invalid_data("ANE weight row count overflow"))?;
        all_vals.extend_from_slice(&vals);
    }
    let cols = expected_cols.unwrap_or(0);
    let elements = total_rows.checked_mul(cols).ok_or_else(|| invalid_data("ANE weight element count overflow"))?;
    if elements != all_vals.len() {
        return Err(invalid_data(format!(
            "stacked ANE weight has {} values but {total_rows}x{cols} needs {elements}",
            all_vals.len()
        )));
    }
    // Padded to the ANE linear row alignment; the extra rows are zero (see `ANE_LINEAR_ROW_ALIGN`).
    let surf = crate::backends::ane::orion_compiler::new_linear_surface(total_rows, cols)
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    let written = surf
        .write_f16(|dst| dst.get_mut(..all_vals.len()).map(|prefix| prefix.copy_from_slice(&all_vals)).is_some())
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    if !written {
        return Err(invalid_data("ANE surface is smaller than the stacked weight"));
    }
    Ok(std::sync::Arc::new(surf))
}

#[cfg(all(feature = "ane", target_os = "macos"))]
fn stacked_fp16_iosurface_bytes(
    manifest: &OllamaManifest,
    keys: &[&str],
) -> std::io::Result<usize> {
    let mut total_rows = 0usize;
    let mut expected_cols = None;
    for key in keys {
        let header = manifest.read_blob_header(key)?;
        let tensor = header
            .tensors
            .get(*key)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("missing tensor {key}")))?;
        // Same width the real load uses (`read_ollama_linear_parts_raw`), so the governor reservation matches.
        let quant_type = header.metadata.get("quant_type").map(String::as_str).unwrap_or("");
        let (rows, cols) = ollama_fp16_dims(key, &tensor.dtype, quant_type, &tensor.shape)?;
        if let Some(expected_cols) = expected_cols
            && expected_cols != cols
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("mismatched cols in stacked ANE weight {key}: {cols} != {expected_cols}"),
            ));
        }
        expected_cols = Some(cols);
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "ANE weight row count overflow"))?;
    }
    // The surface holds the padded row count (`load_stacked_fp16_iosurface` uses `new_linear_surface`).
    crate::backends::ane::orion_compiler::ane_linear_rows(total_rows)
        .checked_mul(expected_cols.unwrap_or(0))
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<half::f16>()))
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "ANE weight byte count overflow"))
}

#[cfg(all(feature = "ane", target_os = "macos"))]
fn build_ollama_ane_lfm3(
    manifest: &OllamaManifest,
    cfg_bytes: &[u8],
    governor: &Arc<crate::engine::governor::MemoryGovernor>,
) -> Option<std::sync::Arc<crate::engine::language_model::AneLfm3RuntimeBinding>> {
    use crate::backends::ane::lfm3_prefill::{
        AneLfm3Coprocessor, AneLfm3LayerWeights, AneLfm3MixerWeights, AneLfm3WeightPool,
    };

    if !crate::backends::ane::is_available() {
        eprintln!("[ane] AppleNeuralEngine dynamically unavailable; LFM3 batched prefill falling back to Metal");
        return None;
    }
    let hf: HfLfm3Config = match serde_json::from_slice(cfg_bytes) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[ane] LFM3 config parse failed ({e}); falling back to Metal");
            return None;
        },
    };
    let full_rope = hf.rope_parameters.get("full_attention")?;
    let swa_rope = hf.rope_parameters.get("sliding_attention")?;
    let Ok(embed_header) = manifest.read_blob_header("model.embed_tokens.weight") else {
        eprintln!("[ane] LFM3 embed_tokens header missing; falling back to Metal");
        return None;
    };
    let (embed_rows, embed_offset) = match ane_embed_rows(
        &embed_header,
        "model.embed_tokens.weight",
        hf.hidden_size as usize,
        hf.vocab_size as usize,
    ) {
        Ok(found) => found,
        Err(error) => {
            eprintln!("[ane] LFM3 embed_tokens not usable on the ANE ({error}); falling back to Metal");
            return None;
        },
    };
    let embed_path = embed_header.path.clone();
    let Ok(output_norm) = read_ollama_f32_vector(manifest, "model.embedding_norm.weight") else {
        eprintln!("[ane] LFM3 embedding_norm load failed; falling back to Metal");
        return None;
    };

    let ane_weight_bytes = match hf.layer_types.iter().enumerate().try_fold(0usize, |total, (idx, layer_type)| {
        let hp = format!("model.layers.{idx}");
        let mut layer_bytes = stacked_fp16_iosurface_bytes(manifest, &[&format!("{hp}.feed_forward.w3.weight")])?
            + stacked_fp16_iosurface_bytes(manifest, &[&format!("{hp}.feed_forward.w1.weight")])?
            + stacked_fp16_iosurface_bytes(manifest, &[&format!("{hp}.feed_forward.w2.weight")])?;
        layer_bytes += match layer_type.as_str() {
            "conv" => {
                stacked_fp16_iosurface_bytes(manifest, &[&format!("{hp}.conv.in_proj.weight")])?
                    + stacked_fp16_iosurface_bytes(manifest, &[&format!("{hp}.conv.out_proj.weight")])?
            },
            "full_attention" | "sliding_attention" => {
                stacked_fp16_iosurface_bytes(
                    manifest,
                    &[
                        &format!("{hp}.self_attn.q_proj.weight"),
                        &format!("{hp}.self_attn.k_proj.weight"),
                        &format!("{hp}.self_attn.v_proj.weight"),
                        &format!("{hp}.self_attn.gate_proj.weight"),
                    ],
                )? + stacked_fp16_iosurface_bytes(manifest, &[&format!("{hp}.self_attn.o_proj.weight")])?
            },
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unsupported LFM3 layer type {layer_type:?}"),
                ));
            },
        };
        total
            .checked_add(layer_bytes)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "ANE weight pool byte count overflow"))
    }) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("[ane] LFM3 weight size preflight failed ({error}); falling back to Metal");
            return None;
        },
    };
    let weight_pool = match AneLfm3WeightPool::reserve(governor, ane_weight_bytes) {
        Ok(pool) => pool,
        Err(error) => {
            eprintln!("[ane] MemoryGovernor rejected ANE LFM3 weights ({error}); falling back to Metal");
            return None;
        },
    };

    let mut layers = Vec::with_capacity(hf.num_hidden_layers as usize);
    for (idx, layer_type) in hf.layer_types.iter().enumerate() {
        let hp = format!("model.layers.{idx}");
        let mixer_norm = read_ollama_f32_vector(manifest, &format!("{hp}.operator_norm.weight")).ok()?;
        let mixer_post_norm = if hf.use_sandwich_norm {
            Some(read_ollama_f32_vector(manifest, &format!("{hp}.post_operator_norm.weight")).ok()?)
        } else {
            None
        };
        let mlp_norm = read_ollama_f32_vector(manifest, &format!("{hp}.ffn_norm.weight")).ok()?;
        let mlp_post_norm = if hf.use_sandwich_norm {
            Some(read_ollama_f32_vector(manifest, &format!("{hp}.post_ffn_norm.weight")).ok()?)
        } else {
            None
        };
        let w_up = load_stacked_fp16_iosurface(manifest, &[&format!("{hp}.feed_forward.w3.weight")]).ok()?;
        let w_gate = load_stacked_fp16_iosurface(manifest, &[&format!("{hp}.feed_forward.w1.weight")]).ok()?;
        let w_down = load_stacked_fp16_iosurface(manifest, &[&format!("{hp}.feed_forward.w2.weight")]).ok()?;
        let mixer = match layer_type.as_str() {
            "conv" => {
                let in_proj_w = load_stacked_fp16_iosurface(manifest, &[&format!("{hp}.conv.in_proj.weight")]).ok()?;
                let out_proj_w =
                    load_stacked_fp16_iosurface(manifest, &[&format!("{hp}.conv.out_proj.weight")]).ok()?;
                let conv_weights_raw = read_ollama_f32_vector(manifest, &format!("{hp}.conv.conv.weight")).ok()?;
                // Transpose `[d, kernel_size]` -> `[kernel_size, d]` for contiguous SIMD tap sweeps.
                let ksz = hf.conv_l_cache as usize;
                let hd_sz = hf.hidden_size as usize;
                if hd_sz.checked_mul(ksz).is_none_or(|needed| needed > conv_weights_raw.len()) {
                    eprintln!(
                        "[ane] LFM3 conv weight has {} values, fewer than {hd_sz}x{ksz}; falling back to Metal",
                        conv_weights_raw.len()
                    );
                    return None;
                }
                // Only the first `hidden*ksz` values were ever read; keep exactly that (matches the coprocessor shape check).
                let mut conv_weights = vec![0.0f32; hd_sz * ksz];
                for ch in 0..hd_sz {
                    for tap in 0..ksz {
                        conv_weights[tap * hd_sz + ch] = conv_weights_raw[ch * ksz + tap];
                    }
                }
                AneLfm3MixerWeights::ShortConv {
                    in_proj_w,
                    out_proj_w,
                    conv_weights: conv_weights.into_boxed_slice(),
                    kernel_size: hf.conv_l_cache,
                }
            },
            "full_attention" | "sliding_attention" => {
                let is_sliding = layer_type == "sliding_attention";
                let qkvg_proj_w = load_stacked_fp16_iosurface(
                    manifest,
                    &[
                        &format!("{hp}.self_attn.q_proj.weight"),
                        &format!("{hp}.self_attn.k_proj.weight"),
                        &format!("{hp}.self_attn.v_proj.weight"),
                        &format!("{hp}.self_attn.gate_proj.weight"),
                    ],
                )
                .ok()?;
                let out_proj_w =
                    load_stacked_fp16_iosurface(manifest, &[&format!("{hp}.self_attn.o_proj.weight")]).ok()?;
                let q_norm = read_ollama_f32_vector(manifest, &format!("{hp}.self_attn.q_norm.weight")).ok()?;
                let k_norm = read_ollama_f32_vector(manifest, &format!("{hp}.self_attn.k_norm.weight")).ok()?;
                let rope_params = if is_sliding {
                    swa_rope
                } else {
                    full_rope
                };
                AneLfm3MixerWeights::Attention {
                    qkvg_proj_w,
                    out_proj_w,
                    q_norm,
                    k_norm,
                    num_heads: hf.num_attention_heads,
                    num_kv_heads: hf.num_key_value_heads,
                    head_dim: hf.head_dim,
                    // Match `translate_lfm3`: this Metal/Ollama adapter intentionally uses full
                    // head_dim RoPE even when the HF config reports a partial_rotary_factor.
                    rope_dim: hf.head_dim,
                    rope_base: rope_params.rope_theta.unwrap_or(10_000.0),
                    sliding_window: is_sliding.then_some(hf.sliding_window),
                }
            },
            _ => return None,
        };
        layers.push(AneLfm3LayerWeights {
            mixer_norm,
            mixer_post_norm,
            mlp_norm,
            mlp_post_norm,
            mixer,
            w_up,
            w_gate,
            w_down,
        });
    }

    let coproc = match AneLfm3Coprocessor::new(
        hf.hidden_size,
        hf.intermediate_size,
        hf.norm_eps,
        layers,
        output_norm,
        weight_pool,
    ) {
        Ok(c) => std::sync::Arc::new(c),
        Err(e) => {
            eprintln!("[ane] LFM3 coprocessor init failed ({e}); falling back to Metal");
            return None;
        },
    };
    if let Err(e) = coproc.warmup_buckets() {
        eprintln!("[ane] LFM3 Orion bucket warmup failed ({e}); falling back to Metal");
        return None;
    }
    eprintln!(
        "[ane] Initialized dynamic ANE LFM3 coprocessor ({} layers, {:.1} MiB FP16 IOSurface weights, {} Orion buckets compiled)",
        hf.num_hidden_layers,
        ane_weight_bytes as f64 / (1024.0 * 1024.0),
        coproc.templates.compile_count()
    );
    Some(std::sync::Arc::new(crate::engine::language_model::AneLfm3RuntimeBinding {
        coprocessor: coproc,
        embed_path,
        embed_offset,
        embed_rows,
        model_dim: hf.hidden_size as usize,
        vocab_size: hf.vocab_size as usize,
        prefill_count: std::sync::atomic::AtomicUsize::new(0),
    }))
}

#[cfg(test)]
#[path = "../unit/ollama_model_test.rs"]
mod tests;
