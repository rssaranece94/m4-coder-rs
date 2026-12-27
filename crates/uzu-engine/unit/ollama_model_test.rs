use std::{
    fs,
    path::{Path, PathBuf},
};

use uzu_engine_macros::uzu_test;

use super::{
    DrafterFile, clamp_dflash_budget, classify_drafter_file, detect_linear_spec, is_mtp_tensor_name,
    qwen4_chat_stop_tokens, translate_lfm3, translate_qwen4,
};
use crate::{
    backends::cpu::Cpu,
    config::weight_matrix::{AnyWeightMatrixSpec, microfloat_spec::MicrofloatScaleMode},
    engine::governor::{MemoryGovernor, MemoryGovernorConfig},
    safetensors::VirtualParameterProvider,
    safetensors_ollama::OllamaManifest,
    tests::helpers::create_context,
};

const TEST_DIGEST: &str = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn write_nvfp4_manifest(
    root: &Path,
    quant_type: &str,
) -> (PathBuf, OllamaManifest) {
    write_linear_manifest(root, serde_json::json!({"quant_type": quant_type}), "U32", serde_json::json!([2, 4]))
}

/// One-blob manifest whose only tensor `model.layers.0.weight` has the given metadata, dtype and shape.
fn write_linear_manifest(
    root: &Path,
    metadata: serde_json::Value,
    dtype: &str,
    shape: serde_json::Value,
) -> (PathBuf, OllamaManifest) {
    let blobs = root.join("blobs");
    let manifest_dir = root.join("manifests/library/test/latest");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&manifest_dir).unwrap();

    let key = "model.layers.0.weight";
    let header = serde_json::json!({
        "__metadata__": metadata,
        key: {"dtype": dtype, "shape": shape, "data_offsets": [0, 32]}
    });
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let blob = blobs.join(TEST_DIGEST.replace(':', "-"));
    let mut blob_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    blob_bytes.extend(header_bytes);
    let blob_len = blob_bytes.len();
    fs::write(blob, blob_bytes).unwrap();

    let manifest_path = manifest_dir.join("manifest");
    fs::write(
        &manifest_path,
        serde_json::json!({
            "runner": "mlx",
            "format": "safetensors",
            "layers": [{
                "mediaType": "application/vnd.ollama.image.model",
                "digest": TEST_DIGEST,
                "size": blob_len,
                "name": key
            }]
        })
        .to_string(),
    )
    .unwrap();
    let manifest = OllamaManifest::open(&manifest_path, None).unwrap();
    (manifest_path, manifest)
}

#[uzu_test]
fn wp6_detect_linear_spec_defaults_nvfp4_group_size_to_16() {
    let root = std::env::temp_dir().join(format!("uzu-wp6-nvfp4-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let (_manifest_path, manifest) = write_nvfp4_manifest(&root, "nvfp4");

    let (spec, _, _, _) = detect_linear_spec(&manifest, "model.layers.0.weight").unwrap();
    let AnyWeightMatrixSpec::MicrofloatSpec(spec) = spec else {
        panic!("expected microfloat spec");
    };
    assert_eq!(spec.group_size, 16);
    assert_eq!(spec.scale_mode, MicrofloatScaleMode::Nvfp4);

    fs::remove_dir_all(root).unwrap();
}

// ---------------------------------------------------------------------------------------------
// Hardening tests.
// ---------------------------------------------------------------------------------------------

fn assert_invalid_data<T>(result: std::io::Result<T>) {
    match result {
        Err(error) => assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "unexpected error: {error}"),
        Ok(_) => panic!("expected an InvalidData error, got Ok"),
    }
}

fn linear_spec_for(
    test: &str,
    metadata: serde_json::Value,
    dtype: &str,
    shape: serde_json::Value,
) -> std::io::Result<(AnyWeightMatrixSpec, crate::data_type::DataType, u32, u32)> {
    let root = std::env::temp_dir().join(format!("uzu-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let (_path, manifest) = write_linear_manifest(&root, metadata, dtype, shape);
    let result = detect_linear_spec(&manifest, "model.layers.0.weight");
    fs::remove_dir_all(root).unwrap();
    result
}

// L6 ---------------------------------------------------------------------------------------

#[uzu_test]
fn l6_zero_group_size_is_invalid_data() {
    let result = linear_spec_for(
        "l6-group0",
        serde_json::json!({"quant_type": "mxfp8", "group_size": "0"}),
        "U32",
        serde_json::json!([2, 8]),
    );
    assert_invalid_data(result);
}

#[uzu_test]
fn l6_packed_width_overflow_is_invalid_data() {
    // 2^31 packed U32 columns * 4 overflows u32.
    let mxfp8 = linear_spec_for(
        "l6-overflow-mxfp8",
        serde_json::json!({"quant_type": "mxfp8"}),
        "U32",
        serde_json::json!([2, 1u64 << 31]),
    );
    assert_invalid_data(mxfp8);
    let nvfp4 = linear_spec_for(
        "l6-overflow-nvfp4",
        serde_json::json!({"quant_type": "nvfp4"}),
        "U32",
        serde_json::json!([2, 1u64 << 30]),
    );
    assert_invalid_data(nvfp4);
}

#[uzu_test]
fn l6_dimension_truncation_is_invalid_data() {
    // 2^32 rows would silently truncate to 0 with `as u32`.
    let result = linear_spec_for(
        "l6-truncate",
        serde_json::json!({"quant_type": "mxfp8"}),
        "U32",
        serde_json::json!([1u64 << 32, 8]),
    );
    assert_invalid_data(result);
}

#[uzu_test]
fn l6_valid_group_size_is_preserved() {
    let (spec, _, out_dim, in_dim) = linear_spec_for(
        "l6-group64",
        serde_json::json!({"quant_type": "mxfp8", "group_size": "64"}),
        "U32",
        serde_json::json!([2, 8]),
    )
    .expect("valid spec");
    let AnyWeightMatrixSpec::MicrofloatSpec(spec) = spec else {
        panic!("expected microfloat spec");
    };
    assert_eq!((spec.group_size, out_dim, in_dim), (64, 2, 32));
}

fn empty_manifest(test: &str) -> (PathBuf, OllamaManifest) {
    let root = std::env::temp_dir().join(format!("uzu-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("blobs")).unwrap();
    let manifest_dir = root.join("manifests/library/test/latest");
    fs::create_dir_all(&manifest_dir).unwrap();
    let path = manifest_dir.join("manifest");
    fs::write(&path, r#"{"layers":[]}"#).unwrap();
    let manifest = OllamaManifest::open(&path, None).unwrap();
    (root, manifest)
}

fn qwen4_config(overrides: serde_json::Value) -> serde_json::Value {
    let mut cfg = serde_json::json!({
        "vocab_size": 16, "hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 4, "hc_count": 2, "hc_lowrank": 2, "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 4, "linear_num_key_heads": 1, "linear_num_value_heads": 1,
        "linear_value_head_dim": 4, "moe_intermediate_size": 8, "num_experts": 2, "num_experts_per_tok": 1,
        "max_position_embeddings": 64, "indexer_budget": 4, "indexer_compress_ratio": 2, "indexer_head_dim": 4,
        "indexer_kv_heads": 1, "indexer_n_heads": 1,
        "layer_types": ["linear_attention", "linear_attention"], "rope_parameters": {}, "eos_token_id": 1,
    });
    for (key, value) in overrides.as_object().unwrap() {
        cfg[key] = value.clone();
    }
    cfg
}

fn run_translate_qwen4(
    test: &str,
    cfg: &serde_json::Value,
) -> std::io::Result<()> {
    let (root, manifest) = empty_manifest(test);
    let context = create_context::<Cpu>();
    let mut provider = VirtualParameterProvider::<Cpu>::new(std::sync::Arc::new(manifest), &context);
    let governor = MemoryGovernor::new(MemoryGovernorConfig::with_wired_limit_bytes(64 * 1024 * 1024));
    let manifest_ref = OllamaManifest::open(root.join("manifests/library/test/latest/manifest"), None).unwrap();
    let result = translate_qwen4::<Cpu>(&manifest_ref, cfg, &mut provider, governor, None).map(|_| ());
    fs::remove_dir_all(root).unwrap();
    result
}

#[uzu_test]
fn l6_qwen4_ngram_size_zero_is_invalid_data() {
    // `ngram_size` defaults to 0: `(ngram_size - 1) * heads` underflowed.
    let cfg = qwen4_config(serde_json::json!({"split_ngram_parts": 4, "heads_per_ngram": 2, "ple_embed_dim": 8}));
    assert_invalid_data(run_translate_qwen4("l6-ngram0", &cfg));
}

#[uzu_test]
fn l6_qwen4_zero_heads_per_ngram_is_invalid_data() {
    // `ple_embed_dim / num_heads` divided by zero.
    let cfg = qwen4_config(
        serde_json::json!({"split_ngram_parts": 4, "ngram_size": 3, "heads_per_ngram": 0, "ple_embed_dim": 8}),
    );
    assert_invalid_data(run_translate_qwen4("l6-heads0", &cfg));
}

#[uzu_test]
fn l6_qwen4_ple_row_dim_zero_is_invalid_data() {
    let cfg = qwen4_config(
        serde_json::json!({"split_ngram_parts": 4, "ngram_size": 3, "heads_per_ngram": 4, "ple_embed_dim": 2}),
    );
    assert_invalid_data(run_translate_qwen4("l6-rowdim0", &cfg));
}

#[uzu_test]
fn l7_qwen4_layer_count_mismatch_is_invalid_data() {
    let cfg = qwen4_config(serde_json::json!({"num_hidden_layers": 5}));
    assert_invalid_data(run_translate_qwen4("l7-qwen4-layers", &cfg));
}

fn minimal_tokenizer_with_vocab(entries: &[(&str, u32)]) -> tokenizers::Tokenizer {
    let vocab: serde_json::Map<String, serde_json::Value> =
        entries.iter().map(|&(tok, id)| (tok.to_owned(), serde_json::json!(id))).collect();
    let json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": entries[0].0,
        }
    });
    tokenizers::Tokenizer::from_bytes(json.to_string().as_bytes()).expect("build minimal tokenizer")
}

#[uzu_test]
fn qwen4_chat_stop_tokens_excludes_endoftext_and_keeps_ngram_eos() {
    use crate::config::stream_op::AnyStreamOpConfig;

    // Fallback helper checks without and with a tokenizer.
    assert_eq!(qwen4_chat_stop_tokens(&serde_json::json!(248_044), None).as_ref(), [248_046]);
    assert_eq!(qwen4_chat_stop_tokens(&serde_json::json!([248_044]), None).as_ref(), [248_046]);
    assert_eq!(qwen4_chat_stop_tokens(&serde_json::json!([248_044, 248_046]), None).as_ref(), [248_046]);
    let custom_tok = minimal_tokenizer_with_vocab(&[("<|endoftext|>", 248_044), ("<|im_end|>", 248_099)]);
    assert_eq!(qwen4_chat_stop_tokens(&serde_json::json!(248_044), Some(&custom_tok)).as_ref(), [248_099]);

    // End-to-end translate_qwen4 check with a synthetic 1-layer linear_attention + 1-shard PLE manifest.
    let root = std::env::temp_dir().join(format!("uzu-qwen4-stop-tokens-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let blobs = root.join("blobs");
    let manifest_dir = root.join("manifests/library/test/latest");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&manifest_dir).unwrap();

    let mut data: Vec<u8> = Vec::new();
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), serde_json::json!({}));
    let l0 = "model.language_model.layers.0";
    let ple = format!("{l0}.ple.ple_embedding");
    let mut add_bf16 = |name: &str, shape: &[u64]| {
        let count: u64 = shape.iter().product();
        let byte_len = (count * 2) as usize;
        let start = data.len();
        data.resize(start + byte_len, 0);
        header.insert(
            name.to_owned(),
            serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, start + byte_len]}),
        );
    };
    add_bf16("lm_head.weight", &[16, 8]);
    for hc in [
        "model.language_model.hyper_connection_mixer".to_owned(),
        format!("{l0}.attn_hyper_connection"),
        format!("{l0}.mlp_hyper_connection"),
    ] {
        add_bf16(&format!("{hc}.input_mix_weight_down.weight"), &[2, 16]);
        add_bf16(&format!("{hc}.input_mix_weight_up.weight"), &[16, 2]);
        add_bf16(&format!("{hc}.block_inject_weight.weight"), &[2, 8]);
    }
    add_bf16(&format!("{l0}.linear_attn.in_proj_qkv.weight"), &[12, 8]);
    add_bf16(&format!("{l0}.linear_attn.in_proj_z.weight"), &[4, 8]);
    add_bf16(&format!("{l0}.linear_attn.in_proj_b.weight"), &[1, 8]);
    add_bf16(&format!("{l0}.linear_attn.in_proj_a.weight"), &[1, 8]);
    add_bf16(&format!("{l0}.linear_attn.out_proj.weight"), &[8, 4]);
    add_bf16(&format!("{l0}.mlp.gate.weight"), &[2, 8]);
    add_bf16(&format!("{l0}.ple.key_proj.weight"), &[16, 16]);
    add_bf16(&format!("{l0}.ple.value_proj.weight"), &[16, 16]);
    drop(add_bf16);

    let mut add_bytes = |name: &str, dtype: &str, shape: &[u64], bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.to_owned(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, start + bytes.len()]}),
        );
    };
    add_bytes(&format!("{ple}.layer_multipliers"), "I64", &[1], &1i64.to_le_bytes());
    add_bytes(&format!("{ple}.ngram_heads_vocab_sizes"), "I64", &[1], &4i64.to_le_bytes());
    let shard_key = format!("{ple}.ngram_embedding.shard_0.weight");
    add_bytes(&shard_key, "U8", &[4, 8], &[0u8; 32]);
    add_bytes(&format!("{shard_key}.scale"), "U8", &[4, 1], &[0u8; 4]);
    add_bytes(&format!("{shard_key}.global_scale"), "F32", &[1], &1.0f32.to_le_bytes());
    drop(add_bytes);

    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut blob_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    blob_bytes.extend(header_bytes);
    blob_bytes.extend(data);
    let blob_len = blob_bytes.len();
    fs::write(blobs.join(TEST_DIGEST.replace(':', "-")), blob_bytes).unwrap();

    let layer_names: Vec<&str> = vec![
        "lm_head.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        "model.language_model.hyper_connection_mixer.block_inject_weight.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.ple.key_proj.weight",
        "model.language_model.layers.0.ple.value_proj.weight",
        "model.language_model.layers.0.ple.ple_embedding.layer_multipliers",
        "model.language_model.layers.0.ple.ple_embedding.ngram_heads_vocab_sizes",
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight.scale",
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight.global_scale",
    ];
    let layers: Vec<serde_json::Value> = layer_names
        .into_iter()
        .map(|name| {
            serde_json::json!({
                "mediaType": "application/vnd.ollama.image.model",
                "digest": TEST_DIGEST,
                "size": blob_len,
                "name": name,
            })
        })
        .collect();
    let manifest_path = manifest_dir.join("manifest");
    fs::write(&manifest_path, serde_json::json!({"runner": "mlx", "format": "safetensors", "layers": layers}).to_string()).unwrap();

    let manifest = OllamaManifest::open(&manifest_path, None).unwrap();
    let context = create_context::<Cpu>();
    let mut provider = VirtualParameterProvider::<Cpu>::new(std::sync::Arc::new(manifest), &context);
    let governor = MemoryGovernor::new(MemoryGovernorConfig::with_wired_limit_bytes(64 * 1024 * 1024));
    let manifest_ref = OllamaManifest::open(&manifest_path, None).unwrap();
    let cfg = qwen4_config(serde_json::json!({
        "num_hidden_layers": 1,
        "layer_types": ["linear_attention"],
        "eos_token_id": 248_044,
        "split_ngram_parts": 1,
        "ple_layer_ids": [1],
        "ngram_size": 2,
        "heads_per_ngram": 1,
        "ple_embed_dim": 16,
    }));
    let tok = minimal_tokenizer_with_vocab(&[("<|endoftext|>", 248_044), ("<|im_end|>", 248_046)]);
    let translated =
        translate_qwen4::<Cpu>(&manifest_ref, &cfg, &mut provider, governor, Some(&tok)).expect("translate_qwen4");
    fs::remove_dir_all(root).unwrap();

    assert_eq!(translated.generation_config.stop_token_ids.as_ref(), [248_046]);
    assert!(!translated.generation_config.stop_token_ids.contains(&248_044));
    assert!(translated.generation_config.banned_tokens.is_none());

    let ngram_eos = translated.decoder_config.transformer_config.layer_configs[0]
        .prologue_configs
        .iter()
        .find_map(|op| match op {
            AnyStreamOpConfig::NGramInjectionConfig(cfg) => Some(cfg.hash_config.eos_token_id),
            _ => None,
        })
        .expect("PLE NGramInjectionConfig present on layer 0");
    assert_eq!(ngram_eos, 248_044);
}

fn run_translate_lfm3(
    test: &str,
    cfg: &serde_json::Value,
) -> std::io::Result<()> {
    let (root, manifest) = empty_manifest(test);
    let context = create_context::<Cpu>();
    let mut provider = VirtualParameterProvider::<Cpu>::new(std::sync::Arc::new(manifest), &context);
    let manifest_ref = OllamaManifest::open(root.join("manifests/library/test/latest/manifest"), None).unwrap();
    let result = translate_lfm3::<Cpu>(&manifest_ref, cfg.to_string().as_bytes(), true, &mut provider).map(|_| ());
    fs::remove_dir_all(root).unwrap();
    result
}

fn lfm3_config(overrides: serde_json::Value) -> serde_json::Value {
    let mut cfg = serde_json::json!({
        "vocab_size": 16, "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4, "conv_L_cache": 3, "sliding_window": 8,
        "tie_word_embeddings": true, "norm_eps": 1e-5, "max_position_embeddings": 64, "layer_types": ["conv"],
        "rope_parameters": {}, "eos_token_id": 1,
    });
    for (key, value) in overrides.as_object().unwrap() {
        cfg[key] = value.clone();
    }
    cfg
}

#[uzu_test]
fn l7_lfm3_untied_embeddings_is_invalid_data() {
    let cfg = lfm3_config(serde_json::json!({"tie_word_embeddings": false}));
    assert_invalid_data(run_translate_lfm3("l7-lfm3-untied", &cfg));
}

#[uzu_test]
fn l7_lfm3_layer_count_mismatch_is_invalid_data() {
    let cfg = lfm3_config(serde_json::json!({"num_hidden_layers": 3}));
    assert_invalid_data(run_translate_lfm3("l7-lfm3-layers", &cfg));
}

#[uzu_test]
fn l6_dflash_budget_clamp_does_not_panic_for_small_block_sizes() {
    assert_eq!(clamp_dflash_budget(10, 16), 10);
    assert_eq!(clamp_dflash_budget(1, 16), 2);
    assert_eq!(clamp_dflash_budget(100, 16), 16);
    // `u32::clamp(2, block_size)` panics when `block_size < 2`.
    assert_eq!(clamp_dflash_budget(5, 1), 1);
    assert_eq!(clamp_dflash_budget(5, 0), 0);
}

// L8 ---------------------------------------------------------------------------------------

#[uzu_test]
fn l8_mtp_tensor_name_matches_blk_40_segment_only() {
    assert!(is_mtp_tensor_name("mtp.layers.0.weight"));
    assert!(is_mtp_tensor_name("blk.40.attn_q.weight"));
    assert!(is_mtp_tensor_name("model.blk.40.ffn.weight"));
    assert!(!is_mtp_tensor_name("blk.400.attn_q.weight"));
    assert!(!is_mtp_tensor_name("blk.4.attn_q.weight"));
    assert!(!is_mtp_tensor_name("model.blk.401.ffn.weight"));
    assert!(!is_mtp_tensor_name("xblk.40.attn"));
}

// L4 ---------------------------------------------------------------------------------------

fn write_drafter(
    test: &str,
    bytes: &[u8],
) -> (PathBuf, PathBuf) {
    let root = std::env::temp_dir().join(format!("uzu-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let path = root.join("drafter");
    fs::write(&path, bytes).unwrap();
    (root, path)
}

fn is_manifest(kind: DrafterFile) -> bool {
    matches!(kind, DrafterFile::Manifest)
}

#[uzu_test]
fn l4_malformed_json_manifest_is_not_treated_as_safetensors() {
    let (root, path) = write_drafter("l4-malformed", br#"{"layers": [{"mediaType": "x", "digest": "#);
    assert!(is_manifest(classify_drafter_file(&path).unwrap()));
    // The caller then opens it as a manifest and surfaces that parse error instead of falling through.
    assert_invalid_data(OllamaManifest::open(&path, None));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l4_json_manifest_with_leading_whitespace_is_a_manifest() {
    let (root, path) = write_drafter("l4-whitespace", b"  \n\t {\"layers\": []}");
    assert!(is_manifest(classify_drafter_file(&path).unwrap()));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l4_safetensors_file_is_not_a_manifest() {
    let header = br#"{"__metadata__":{}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0u8; 64]);
    let (root, path) = write_drafter("l4-safetensors", &bytes);
    assert!(!is_manifest(classify_drafter_file(&path).unwrap()));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l4_safetensors_whose_length_prefix_starts_with_open_brace_is_not_a_manifest() {
    // Header length 123 == b'{': the first byte of the file is `{`, but the file is still safetensors.
    let mut header = br#"{"__metadata__":{}}"#.to_vec();
    header.resize(123, b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    assert_eq!(bytes[0], b'{');
    let (root, path) = write_drafter("l4-brace-prefix", &bytes);
    assert!(!is_manifest(classify_drafter_file(&path).unwrap()));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l4_empty_file_is_not_a_manifest() {
    let (root, path) = write_drafter("l4-empty", b"");
    assert!(!is_manifest(classify_drafter_file(&path).unwrap()));
    fs::remove_dir_all(root).unwrap();
}

// L9 (ANE preflight; the size function is plain file IO so it runs without ANE hardware) ---------

#[cfg(all(feature = "ane", target_os = "macos"))]
fn stacked_bytes_for(
    test: &str,
    metadata: serde_json::Value,
    dtype: &str,
    shape: serde_json::Value,
) -> std::io::Result<usize> {
    let root = std::env::temp_dir().join(format!("uzu-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let (_path, manifest) = write_linear_manifest(&root, metadata, dtype, shape);
    let result = super::stacked_fp16_iosurface_bytes(&manifest, &["model.layers.0.weight"]);
    fs::remove_dir_all(root).unwrap();
    result
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn l9_ane_preflight_counts_unpacked_mxfp8_width() {
    // U32 [4, 8] mxfp8 unpacks to 8 * 4 = 32 FP16 columns; the 4 rows are padded to the ANE linear row
    // alignment (64) => 64 * 32 * 2 bytes.
    let bytes =
        stacked_bytes_for("l9-mxfp8", serde_json::json!({"quant_type": "mxfp8"}), "U32", serde_json::json!([4, 8]))
            .expect("valid mxfp8 weight");
    assert_eq!(bytes, crate::backends::ane::orion_compiler::ane_linear_rows(4) * 32 * 2);
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn l9_ane_preflight_keeps_bf16_width() {
    let bytes = stacked_bytes_for("l9-bf16", serde_json::json!({}), "BF16", serde_json::json!([4, 8]))
        .expect("valid bf16 weight");
    assert_eq!(bytes, crate::backends::ane::orion_compiler::ane_linear_rows(4) * 8 * 2);
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn l9_ane_preflight_rejects_non_2d_and_overflowing_shapes() {
    assert!(stacked_bytes_for("l9-1d", serde_json::json!({}), "BF16", serde_json::json!([4])).is_err());
    assert!(
        stacked_bytes_for(
            "l9-overflow",
            serde_json::json!({"quant_type": "mxfp8"}),
            "U32",
            serde_json::json!([4, usize::MAX / 2])
        )
        .is_err()
    );
}

/// Writes a one-tensor blob with real data (`key` = layer name = tensor name) and returns its manifest.
#[cfg(all(feature = "ane", target_os = "macos"))]
fn real_weight_manifest(
    test: &str,
    metadata: serde_json::Value,
    dtype: &str,
    shape: &[usize],
    scale: Option<(&[usize], usize)>,
    data_len: usize,
) -> (PathBuf, OllamaManifest) {
    let root = std::env::temp_dir().join(format!("uzu-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("blobs")).unwrap();
    let manifest_dir = root.join("manifests/library/test/latest");
    fs::create_dir_all(&manifest_dir).unwrap();
    let key = "model.layers.0.weight";
    let mut header = serde_json::json!({
        "__metadata__": metadata,
        key: {"dtype": dtype, "shape": shape, "data_offsets": [0, data_len]},
    });
    let mut data = vec![0u8; data_len];
    if let Some((scale_shape, scale_len)) = scale {
        header[format!("{key}.scale")] =
            serde_json::json!({"dtype": "U8", "shape": scale_shape, "data_offsets": [data_len, data_len + scale_len]});
        data.extend(vec![127u8; scale_len]);
    }
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut blob = (header_bytes.len() as u64).to_le_bytes().to_vec();
    blob.extend(header_bytes);
    blob.extend(data);
    fs::write(root.join("blobs").join(TEST_DIGEST.replace(':', "-")), &blob).unwrap();
    let path = manifest_dir.join("manifest");
    fs::write(
        &path,
        serde_json::json!({"layers": [{"mediaType": "x", "digest": TEST_DIGEST, "size": blob.len(), "name": key}]})
            .to_string(),
    )
    .unwrap();
    let manifest = OllamaManifest::open(&path, None).unwrap();
    (root, manifest)
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn l9_ane_preflight_bytes_match_real_load_bytes() {
    let key = "model.layers.0.weight";
    let cases = [
        // U32 [4, 8] mxfp8: 128 code bytes, one scale byte per row (32 columns).
        (
            "l9-match-mxfp8",
            serde_json::json!({"quant_type": "mxfp8"}),
            "U32",
            vec![4, 8],
            Some((vec![4usize, 1], 4)),
            128,
        ),
        ("l9-match-bf16", serde_json::json!({}), "BF16", vec![4, 8], None, 64),
    ];
    for (test, metadata, dtype, shape, scale, data_len) in cases {
        let (root, manifest) = real_weight_manifest(
            test,
            metadata,
            dtype,
            &shape,
            scale.as_ref().map(|(s, l)| (s.as_slice(), *l)),
            data_len,
        );
        let preflight = super::stacked_fp16_iosurface_bytes(&manifest, &[key]).expect("preflight");
        let (rows, cols, vals) = super::read_ollama_linear_parts_raw(&manifest, key).expect("real load");
        assert_eq!(vals.len(), rows * cols, "{test}");
        // The load allocates the rows padded to the ANE linear row alignment (`new_linear_surface`); the
        // governor reservation counts the same padded rows.
        let padded = crate::backends::ane::orion_compiler::ane_linear_rows(rows) * cols;
        assert_eq!(preflight, padded * std::mem::size_of::<half::f16>(), "{test}: preflight vs real load bytes");
        fs::remove_dir_all(root).unwrap();
    }
}

// ---- NVFP4 weights and embeddings for the ANE LFM3 loader ----

/// E4M3 0x38 = 1.0, 0x40 = 2.0; FP4 E2M1 nibbles 1 = 0.5, 2 = 1.0, 7 = 6.0, 9 = -0.5.
#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn ane_nvfp4_row_decode_matches_reference() {
    // 16 elements: one scale group. Byte j holds element 2j (low nibble) and 2j+1 (high nibble).
    let mut codes = [0u8; 8];
    codes[0] = 0x21; // e0 = 0.5, e1 = 1.0
    codes[1] = 0x97; // e2 = 6.0, e3 = -0.5
    let scales = [0x40u8]; // 2.0
    let mut out = [f32::NAN; 16];
    super::nvfp4_row_to_f32(&codes, &scales, 0.25, &mut out).unwrap();
    // value = fp4 * e4m3(scale) * global_scale = fp4 * 2.0 * 0.25
    assert_eq!(&out[..4], &[0.25, 0.5, 3.0, -0.25]);
    assert!(out[4..].iter().all(|&v| v == 0.0));
    for (i, &v) in out.iter().enumerate() {
        let nibble = (codes[i / 2] >> (4 * (i % 2))) & 0xF;
        let reference = crate::safetensors_ollama::cpu_fp4_to_f32(nibble)
            * crate::safetensors_ollama::cpu_e4m3_to_f32(scales[0])
            * 0.25;
        assert_eq!(v, reference, "element {i}");
    }
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn ane_nvfp4_row_decode_rejects_mismatched_lengths() {
    let mut out = [0.0f32; 16];
    assert_invalid_data(super::nvfp4_row_to_f32(&[0u8; 7], &[0x38], 1.0, &mut out));
    assert_invalid_data(super::nvfp4_row_to_f32(&[0u8; 8], &[0x38, 0x38], 1.0, &mut out));
    let mut odd = [0.0f32; 15];
    assert_invalid_data(super::nvfp4_row_to_f32(&[0u8; 8], &[0x38], 1.0, &mut odd));
}

/// One-blob manifest for a 2x16 NVFP4 weight `w` (codes U32 [2,2], scales U8 [2,1], global_scale F32 []) plus a
/// BF16 [2,16] tensor `e`, with real data bytes.
#[cfg(all(feature = "ane", target_os = "macos"))]
fn write_nvfp4_data_manifest(root: &Path) -> (PathBuf, OllamaManifest, Vec<u8>, [u8; 2]) {
    let blobs = root.join("blobs");
    let manifest_dir = root.join("manifests/library/test/latest");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&manifest_dir).unwrap();
    let codes: Vec<u8> = (0..16u8).map(|i| i.wrapping_mul(37) ^ 0x5a).collect();
    let scales = [0x38u8, 0x40u8];
    let global_scale = 0.5f32;
    let bf16: Vec<u8> = (0..32).flat_map(|i| half::bf16::from_f32(i as f32 - 8.0).to_le_bytes()).collect();
    let mut data = codes.clone();
    data.extend_from_slice(&scales);
    data.extend_from_slice(&global_scale.to_le_bytes());
    data.extend_from_slice(&bf16);
    let header = serde_json::json!({
        "__metadata__": {"quant_type": "nvfp4", "group_size": "16"},
        "w": {"dtype": "U32", "shape": [2, 2], "data_offsets": [0, 16]},
        "w.scale": {"dtype": "U8", "shape": [2, 1], "data_offsets": [16, 18]},
        "w.global_scale": {"dtype": "F32", "shape": [], "data_offsets": [18, 22]},
        "e": {"dtype": "BF16", "shape": [2, 16], "data_offsets": [22, 86]}
    });
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut blob_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    blob_bytes.extend(header_bytes);
    blob_bytes.extend(&data);
    let blob_len = blob_bytes.len();
    fs::write(blobs.join(TEST_DIGEST.replace(':', "-")), blob_bytes).unwrap();
    let layer = |name: &str| serde_json::json!({"mediaType": "application/vnd.ollama.image.model", "digest": TEST_DIGEST, "size": blob_len, "name": name});
    let manifest_path = manifest_dir.join("manifest");
    fs::write(
        &manifest_path,
        serde_json::json!({"runner": "mlx", "format": "safetensors", "layers": [layer("w"), layer("e")]}).to_string(),
    )
    .unwrap();
    let manifest = OllamaManifest::open(&manifest_path, None).unwrap();
    (manifest_path, manifest, codes, scales)
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn ane_linear_loader_decodes_nvfp4_to_fp16() {
    let root = std::env::temp_dir().join(format!("uzu_ane_nvfp4_linear_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let (_, manifest, codes, scales) = write_nvfp4_data_manifest(&root);
    let (rows, cols, vals) = super::read_ollama_linear_parts_raw(&manifest, "w").unwrap();
    assert_eq!((rows, cols), (2, 16), "U32 nvfp4 codes hold 8 FP4 elements per word");
    for row in 0..2 {
        let mut expected = [0.0f32; 16];
        super::nvfp4_row_to_f32(&codes[row * 8..row * 8 + 8], &scales[row..row + 1], 0.5, &mut expected).unwrap();
        for col in 0..16 {
            assert_eq!(vals[row * 16 + col], half::f16::from_f32(expected[col]), "row {row} col {col}");
        }
    }
    let _ = fs::remove_dir_all(&root);
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn ane_embed_rows_accept_bf16_and_nvfp4_and_reject_others() {
    use crate::engine::language_model::AneEmbedRows;
    let root = std::env::temp_dir().join(format!("uzu_ane_nvfp4_embed_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let (_, manifest, _, _) = write_nvfp4_data_manifest(&root);
    let header = manifest.read_blob_header("w").unwrap();
    match super::ane_embed_rows(&header, "e", 16, 2).unwrap() {
        (AneEmbedRows::Bf16, offset) => assert_eq!(offset, header.data_start + 22),
        other => panic!("BF16 embedding detected as {other:?}"),
    }
    match super::ane_embed_rows(&header, "w", 16, 2).unwrap() {
        (
            AneEmbedRows::Nvfp4 {
                scale_offset,
                global_scale,
            },
            offset,
        ) => {
            assert_eq!(offset, header.data_start);
            assert_eq!(scale_offset, header.data_start + 16);
            assert_eq!(global_scale, 0.5);
        },
        other => panic!("NVFP4 embedding detected as {other:?}"),
    }
    assert!(super::ane_embed_rows(&header, "e", 32, 2).is_err(), "hidden size mismatch must be rejected");
    assert!(super::ane_embed_rows(&header, "w.scale", 16, 2).is_err(), "U8 tensor is not an embedding format");
    let _ = fs::remove_dir_all(&root);
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn ane_fp16_dims_unpack_nvfp4_and_mxfp8() {
    assert_eq!(super::ollama_fp16_dims("k", "U32", "nvfp4", &[2, 2]).unwrap(), (2, 16));
    assert_eq!(super::ollama_fp16_dims("k", "U32", "mxfp8", &[2, 2]).unwrap(), (2, 8));
    assert_eq!(super::ollama_fp16_dims("k", "BF16", "", &[2, 2]).unwrap(), (2, 2));
}

/// Two 16-element groups with different scales: catches a decoder that reuses the first scale or indexes scales
/// per element instead of per group.
#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn ane_nvfp4_row_decode_uses_one_scale_per_group() {
    let codes = [0x22u8; 16]; // every element = 1.0
    let scales = [0x38u8, 0x40u8]; // 1.0, 2.0
    let mut out = [0.0f32; 32];
    super::nvfp4_row_to_f32(&codes, &scales, 1.0, &mut out).unwrap();
    assert!(out[..16].iter().all(|&v| v == 1.0), "group 0: {:?}", &out[..16]);
    assert!(out[16..].iter().all(|&v| v == 2.0), "group 1: {:?}", &out[16..]);
    // An E4M3 NaN scale (0x7F) must be an error, not NaN weights.
    assert_invalid_data(super::nvfp4_row_to_f32(&codes, &[0x38, 0x7F], 1.0, &mut out));
}

/// `AneEmbedRows::read_row` seeks to row `tok` (not row 0) for both formats.
#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn ane_embed_read_row_seeks_to_the_token_row() {
    let root = std::env::temp_dir().join(format!("uzu_ane_nvfp4_read_row_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let (_, manifest, codes, scales) = write_nvfp4_data_manifest(&root);
    let header = manifest.read_blob_header("w").unwrap();
    let file = fs::File::open(&header.path).unwrap();
    let (mut raw, mut scratch) = (Vec::new(), Vec::new());

    let (bf16_rows, bf16_offset) = super::ane_embed_rows(&header, "e", 16, 2).unwrap();
    let mut row = [0.0f32; 16];
    bf16_rows.read_row(&file, bf16_offset, 1, &mut raw, &mut scratch, &mut row).unwrap();
    let expected: Vec<f32> = (16..32).map(|i| i as f32 - 8.0).collect();
    assert_eq!(row.as_slice(), expected.as_slice(), "BF16 row 1");

    let (nvfp4_rows, nvfp4_offset) = super::ane_embed_rows(&header, "w", 16, 2).unwrap();
    nvfp4_rows.read_row(&file, nvfp4_offset, 1, &mut raw, &mut scratch, &mut row).unwrap();
    let mut expected = [0.0f32; 16];
    super::nvfp4_row_to_f32(&codes[8..16], &scales[1..2], 0.5, &mut expected).unwrap();
    assert_eq!(row, expected, "NVFP4 row 1 must use code bytes 8..16 and scale byte 1");
    nvfp4_rows.read_row(&file, nvfp4_offset, 0, &mut raw, &mut scratch, &mut row).unwrap();
    super::nvfp4_row_to_f32(&codes[..8], &scales[..1], 0.5, &mut expected).unwrap();
    assert_eq!(row, expected, "NVFP4 row 0");
    let _ = fs::remove_dir_all(&root);
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn ane_nvfp4_group_size_other_than_16_is_refused() {
    let root = std::env::temp_dir().join(format!("uzu_ane_nvfp4_group_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let (manifest_path, _, _, _) = write_nvfp4_data_manifest(&root);
    let blob = root.join("blobs").join(TEST_DIGEST.replace(':', "-"));
    let mut bytes = fs::read(&blob).unwrap();
    // Same-length byte patch inside the JSON header, so the declared blob size stays valid.
    let needle = b"\"group_size\":\"16\"";
    let at = bytes.windows(needle.len()).position(|w| w == needle).expect("fixture must contain group_size 16");
    bytes[at + needle.len() - 3..at + needle.len() - 1].copy_from_slice(b"32");
    fs::write(&blob, &bytes).unwrap();
    let manifest = OllamaManifest::open(&manifest_path, None).unwrap();
    assert!(super::read_ollama_linear_parts_raw(&manifest, "w").is_err());
    let header = manifest.read_blob_header("w").unwrap();
    assert!(super::ane_embed_rows(&header, "w", 16, 2).is_err());
    let _ = fs::remove_dir_all(&root);
}
