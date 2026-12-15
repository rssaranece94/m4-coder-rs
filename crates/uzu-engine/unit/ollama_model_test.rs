use std::{
    fs,
    path::{Path, PathBuf},
};

use uzu_engine_macros::uzu_test;

use super::detect_linear_spec;
use crate::{
    config::weight_matrix::{AnyWeightMatrixSpec, microfloat_spec::MicrofloatScaleMode},
    safetensors_ollama::OllamaManifest,
};

fn write_nvfp4_manifest(
    root: &Path,
    quant_type: &str,
) -> (PathBuf, OllamaManifest) {
    let blobs = root.join("blobs");
    let manifest_dir = root.join("manifests/library/test/latest");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&manifest_dir).unwrap();

    let key = "model.layers.0.weight";
    let header = serde_json::json!({
        "__metadata__": {"quant_type": quant_type},
        key: {"dtype": "U32", "shape": [2, 4], "data_offsets": [0, 32]}
    });
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let blob = blobs.join("sha256-weight");
    let mut blob_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    blob_bytes.extend(header_bytes);
    fs::write(blob, blob_bytes).unwrap();

    let manifest_path = manifest_dir.join("manifest");
    fs::write(
        &manifest_path,
        serde_json::json!({
            "runner": "mlx",
            "format": "safetensors",
            "layers": [{
                "mediaType": "application/vnd.ollama.image.model",
                "digest": "sha256:weight",
                "size": 32,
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
