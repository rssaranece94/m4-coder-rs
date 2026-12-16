use std::{
    fs,
    path::{Path, PathBuf},
};

use uzu_engine_macros::uzu_test;

use super::{
    DrafterFile, clamp_dflash_budget, classify_drafter_file, detect_linear_spec, is_mtp_tensor_name, translate_lfm3,
    translate_qwen4,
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
    let result = translate_qwen4::<Cpu>(&manifest_ref, cfg, &mut provider, governor).map(|_| ());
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
