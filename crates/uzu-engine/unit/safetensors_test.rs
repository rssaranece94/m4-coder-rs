use std::{fs, path::PathBuf, sync::Arc};

use uzu_engine_macros::uzu_test;

use super::{ParameterLoader, ParameterLoaderError, VirtualParameterProvider, VirtualTensorSource};
use crate::{
    backends::cpu::Cpu, data_type::DataType, safetensors_ollama::OllamaManifest, tests::helpers::create_context,
};

fn temp_root(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("uzu-st-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    root
}

fn safetensors_bytes(
    header: &serde_json::Value,
    data: &[u8],
) -> Vec<u8> {
    let header_bytes = serde_json::to_vec(header).unwrap();
    [(header_bytes.len() as u64).to_le_bytes().as_slice(), &header_bytes, data].concat()
}

fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::runtime::Runtime::new().expect("tokio runtime").block_on(future)
}

fn assert_io_invalid_data<T>(result: Result<T, ParameterLoaderError<Cpu>>) {
    match result {
        Err(ParameterLoaderError::IO(error)) => assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "{error}"),
        Err(other) => panic!("expected IO(InvalidData), got {other}"),
        Ok(_) => panic!("expected IO(InvalidData), got Ok"),
    }
}

fn assert_invalid_representation<T>(result: Result<T, ParameterLoaderError<Cpu>>) {
    match result {
        Err(ParameterLoaderError::InvalidTensorRepresentation {
            ..
        }) => {},
        Err(other) => panic!("expected InvalidTensorRepresentation, got {other}"),
        Ok(_) => panic!("expected InvalidTensorRepresentation, got Ok"),
    }
}

fn load(
    root: &std::path::Path,
    bytes: &[u8],
) -> Result<(), ParameterLoaderError<Cpu>> {
    let path = root.join("model.safetensors");
    fs::write(&path, bytes).unwrap();
    let context = create_context::<Cpu>();
    block_on(async { ParameterLoader::<Cpu>::new(&path, &context).await.map(|_| ()) })
}

// L1 ---------------------------------------------------------------------------------------

#[uzu_test]
fn l1_loader_header_length_overflowing_u64_is_error() {
    let root = temp_root("l1-overflow");
    let mut bytes = u64::MAX.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    assert!(
        matches!(load(&root, &bytes), Err(ParameterLoaderError::IO(e)) if e.kind() == std::io::ErrorKind::InvalidData)
    );
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l1_loader_header_length_past_end_of_file_is_error() {
    let root = temp_root("l1-past-eof");
    let mut bytes = 4096u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    assert!(
        matches!(load(&root, &bytes), Err(ParameterLoaderError::IO(e)) if e.kind() == std::io::ErrorKind::InvalidData)
    );
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l1_loader_file_shorter_than_length_prefix_is_error() {
    let root = temp_root("l1-short");
    assert!(
        matches!(load(&root, &[1, 2, 3]), Err(ParameterLoaderError::IO(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof)
    );
    fs::remove_dir_all(root).unwrap();
}

// L3: file-backed tensors ---------------------------------------------------------------------

fn file_loader_case(
    root: &std::path::Path,
    shape: &[u32],
    offsets: (u64, u64),
    data: &[u8],
) -> (PathBuf, serde_json::Value) {
    let header = serde_json::json!({"w": {"dtype": "U8", "shape": shape, "data_offsets": [offsets.0, offsets.1]}});
    let path = root.join("model.safetensors");
    fs::write(&path, safetensors_bytes(&header, data)).unwrap();
    (path, header)
}

#[uzu_test]
fn l3_file_tensor_range_past_end_of_file_is_error() {
    let root = temp_root("l3-file-past-eof");
    // Header says 4 bytes at [0, 4) but the file has no data section at all.
    let (path, _) = file_loader_case(&root, &[4], (0, 4), &[]);
    let context = create_context::<Cpu>();
    let result = block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.unwrap();
        loader.tree().read_slice::<u8>("w", &[4]).await
    });
    assert!(
        matches!(result, Err(ParameterLoaderError::InvalidTensorRepresentation { .. })),
        "expected InvalidTensorRepresentation, got {:?}",
        result.as_ref().err().map(|e| e.to_string())
    );
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_file_tensor_claim_past_end_of_file_is_error() {
    let root = temp_root("l3-file-claim");
    let (path, _) = file_loader_case(&root, &[4], (0, 4), &[]);
    let context = create_context::<Cpu>();
    let result = block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.unwrap();
        loader.tree().claim("w", &[4], DataType::U8).map(|_| ())
    });
    assert_invalid_representation(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_file_tensor_reversed_offsets_are_error() {
    let root = temp_root("l3-file-reversed");
    let (path, _) = file_loader_case(&root, &[4], (9, 5), &[0u8; 16]);
    let context = create_context::<Cpu>();
    let result = block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.unwrap();
        loader.tree().read_slice::<u8>("w", &[4]).await.map(|_| ())
    });
    assert_invalid_representation(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_read_slice_with_overflowing_shape_is_error_without_allocating() {
    let root = temp_root("l3-huge-shape");
    let (path, _) = file_loader_case(&root, &[4], (0, 4), &[0u8; 4]);
    let context = create_context::<Cpu>();
    let result = block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.unwrap();
        loader.tree().read_slice::<u8>("w", &[u32::MAX, u32::MAX, u32::MAX]).await.map(|_| ())
    });
    // The checked size computation rejects this before any allocation or header lookup. The old unchecked
    // code either panicked (overflow checks) or wrapped and failed later with `InvalidTensor`, so asserting
    // this exact variant also fails on the old code in a release build.
    assert_invalid_representation(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_valid_file_tensor_still_reads() {
    let root = temp_root("l3-file-valid");
    let (path, _) = file_loader_case(&root, &[4], (0, 4), &[1, 2, 3, 4]);
    let context = create_context::<Cpu>();
    let data = block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.unwrap();
        let data = loader.tree().read_slice::<u8>("w", &[4]).await.unwrap();
        loader.assert_all_tensors_read().unwrap();
        data
    });
    assert_eq!(&*data, &[1, 2, 3, 4]);
    fs::remove_dir_all(root).unwrap();
}

// L3 / L7: virtual (Ollama blob) tensors ----------------------------------------------------------

/// A manifest with one blob `blob` holding `tensors` (`(name, dtype, shape, offsets)`) and `data`.
fn virtual_manifest(
    root: &std::path::Path,
    tensors: &[(&str, &str, Vec<u64>, (u64, u64))],
    data: &[u8],
) -> Arc<OllamaManifest> {
    let mut header = serde_json::Map::new();
    for (name, dtype, shape, offsets) in tensors {
        header.insert(
            (*name).to_owned(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offsets.0, offsets.1]}),
        );
    }
    let blob = safetensors_bytes(&serde_json::Value::Object(header), data);
    let digest = format!("sha256:{:064x}", 1);
    fs::create_dir_all(root.join("blobs")).unwrap();
    fs::write(root.join("blobs").join(digest.replace(':', "-")), &blob).unwrap();
    let manifest_dir = root.join("manifests/registry/library/m");
    fs::create_dir_all(&manifest_dir).unwrap();
    let manifest_path = manifest_dir.join("tag");
    fs::write(
        &manifest_path,
        serde_json::json!({"layers": [{"mediaType": "x", "digest": digest, "size": blob.len(), "name": "blob"}]})
            .to_string(),
    )
    .unwrap();
    Arc::new(OllamaManifest::open(&manifest_path, None).unwrap())
}

/// Reads the `U8` virtual tensor `t` backed by `source`.
fn read_virtual(
    manifest: Arc<OllamaManifest>,
    source: VirtualTensorSource,
    shape: &[u32],
) -> Result<Vec<u8>, ParameterLoaderError<Cpu>> {
    let context = create_context::<Cpu>();
    let mut provider = VirtualParameterProvider::<Cpu>::new(manifest, &context);
    provider.insert_tensor("t", source);
    block_on(async { provider.tree().read_slice::<u8>("t", shape).await.map(|b| b.into_vec()) })
}

#[uzu_test]
fn l7_dflash_conv_kernel_with_empty_shape_is_error() {
    let root = temp_root("l7-conv-empty-shape");
    let manifest = virtual_manifest(&root, &[("k", "BF16", vec![2, 2, 4], (0, 32))], &[0u8; 32]);
    let source = VirtualTensorSource::OllamaDFlashConvKernel {
        manifest: manifest.clone(),
        blob_key: "blob".into(),
        subtensor_name: "k".into(),
        shape: [].into(),
        kernel_size: 2,
        side: 0,
    };
    // BF16 scalar is 2 bytes; the loader asks for exactly that.
    let context = create_context::<Cpu>();
    let mut provider = VirtualParameterProvider::<Cpu>::new(manifest, &context);
    provider.insert_tensor("t", source);
    let result = block_on(async { provider.tree().read_buffer("t", &[], DataType::BF16).await.map(|_| ()) });
    assert_io_invalid_data(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l7_dflash_conv_kernel_shape_kernel_mismatch_is_error() {
    let root = temp_root("l7-conv-mismatch");
    let manifest = virtual_manifest(&root, &[("k", "BF16", vec![2, 2, 4], (0, 32))], &[0u8; 32]);
    let source = VirtualTensorSource::OllamaDFlashConvKernel {
        manifest: manifest.clone(),
        blob_key: "blob".into(),
        subtensor_name: "k".into(),
        shape: [4, 2].into(),
        kernel_size: 3,
        side: 0,
    };
    let context = create_context::<Cpu>();
    let mut provider = VirtualParameterProvider::<Cpu>::new(manifest, &context);
    provider.insert_tensor("t", source);
    let result = block_on(async { provider.tree().read_buffer("t", &[4, 2], DataType::BF16).await.map(|_| ()) });
    assert_io_invalid_data(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l7_dflash_conv_kernel_blob_length_mismatch_is_error() {
    let root = temp_root("l7-conv-len");
    // [model_dim=4, ksz=2] needs 2 sides * 2 taps * 4 channels * 2 bytes = 32 bytes; blob tensor has 16.
    let manifest = virtual_manifest(&root, &[("k", "BF16", vec![2, 2, 2], (0, 16))], &[0u8; 16]);
    let source = VirtualTensorSource::OllamaDFlashConvKernel {
        manifest: manifest.clone(),
        blob_key: "blob".into(),
        subtensor_name: "k".into(),
        shape: [4, 2].into(),
        kernel_size: 2,
        side: 0,
    };
    let context = create_context::<Cpu>();
    let mut provider = VirtualParameterProvider::<Cpu>::new(manifest, &context);
    provider.insert_tensor("t", source);
    let result = block_on(async { provider.tree().read_buffer("t", &[4, 2], DataType::BF16).await.map(|_| ()) });
    assert_io_invalid_data(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l7_deinterleaved_chunks_zero_chunks_is_error() {
    let root = temp_root("l7-deint-zero");
    let manifest = virtual_manifest(&root, &[("m", "U8", vec![8], (0, 8))], &[0u8; 8]);
    let source = VirtualTensorSource::OllamaDeinterleavedChunks {
        blob_key: "blob".into(),
        subtensor_name: "m".into(),
        dtype: DataType::U8,
        shape: [4].into(),
        num_chunks: 0,
        chunk_rows: 1,
        part: 0,
    };
    assert_io_invalid_data(read_virtual(manifest, source, &[4]));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l7_deinterleaved_chunks_blob_length_mismatch_is_error() {
    let root = temp_root("l7-deint-len");
    // Output [4] U8 needs a 8-byte source; the blob tensor has 6.
    let manifest = virtual_manifest(&root, &[("m", "U8", vec![6], (0, 6))], &[0u8; 6]);
    let source = VirtualTensorSource::OllamaDeinterleavedChunks {
        blob_key: "blob".into(),
        subtensor_name: "m".into(),
        dtype: DataType::U8,
        shape: [4].into(),
        num_chunks: 2,
        chunk_rows: 1,
        part: 0,
    };
    assert_io_invalid_data(read_virtual(manifest, source, &[4]));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l7_deinterleaved_chunks_valid_still_reads() {
    let root = temp_root("l7-deint-valid");
    let data: Vec<u8> = (0..8).collect();
    let manifest = virtual_manifest(&root, &[("m", "U8", vec![8], (0, 8))], &data);
    let make = |part| VirtualTensorSource::OllamaDeinterleavedChunks {
        blob_key: "blob".into(),
        subtensor_name: "m".into(),
        dtype: DataType::U8,
        shape: [4].into(),
        num_chunks: 2,
        chunk_rows: 1,
        part,
    };
    assert_eq!(read_virtual(manifest.clone(), make(0), &[4]).unwrap(), vec![0, 1, 4, 5]);
    assert_eq!(read_virtual(manifest, make(1), &[4]).unwrap(), vec![2, 3, 6, 7]);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l7_expert_half_swapped_zero_experts_is_error() {
    let root = temp_root("l7-expert-zero");
    let manifest = virtual_manifest(&root, &[("m", "U8", vec![8], (0, 8))], &[0u8; 8]);
    let source = VirtualTensorSource::OllamaExpertHalfSwapped {
        blob_key: "blob".into(),
        subtensor_name: "m".into(),
        dtype: DataType::U8,
        shape: [8].into(),
        experts: 0,
    };
    assert_io_invalid_data(read_virtual(manifest, source, &[8]));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l7_expert_half_swapped_blob_length_mismatch_is_error() {
    let root = temp_root("l7-expert-len");
    let manifest = virtual_manifest(&root, &[("m", "U8", vec![6], (0, 6))], &[0u8; 6]);
    let source = VirtualTensorSource::OllamaExpertHalfSwapped {
        blob_key: "blob".into(),
        subtensor_name: "m".into(),
        dtype: DataType::U8,
        shape: [8].into(),
        experts: 2,
    };
    assert_io_invalid_data(read_virtual(manifest, source, &[8]));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l7_expert_half_swapped_valid_still_swaps() {
    let root = temp_root("l7-expert-valid");
    let data: Vec<u8> = (0..8).collect();
    let manifest = virtual_manifest(&root, &[("m", "U8", vec![8], (0, 8))], &data);
    let source = VirtualTensorSource::OllamaExpertHalfSwapped {
        blob_key: "blob".into(),
        subtensor_name: "m".into(),
        dtype: DataType::U8,
        shape: [8].into(),
        experts: 2,
    };
    assert_eq!(read_virtual(manifest, source, &[8]).unwrap(), vec![2, 3, 0, 1, 6, 7, 4, 5]);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_virtual_blob_offsets_overflowing_bf16_widening_is_error() {
    let root = temp_root("l3-virtual-bf16-overflow");
    let manifest = virtual_manifest(&root, &[("m", "BF16", vec![2], (0, 1 << 63))], &[0u8; 4]);
    let source = VirtualTensorSource::OllamaBlob {
        blob_key: "blob".into(),
        subtensor_name: "m".into(),
        dtype: DataType::F32,
        shape: [2].into(),
        bf16_to_f32: true,
    };
    let context = create_context::<Cpu>();
    let mut provider = VirtualParameterProvider::<Cpu>::new(manifest, &context);
    provider.insert_tensor("t", source);
    let result = block_on(async { provider.tree().read_buffer("t", &[2], DataType::F32).await.map(|_| ()) });
    assert_io_invalid_data(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_virtual_claim_range_past_end_of_file_is_error() {
    let root = temp_root("l3-virtual-claim");
    let manifest = virtual_manifest(&root, &[("m", "U8", vec![4], (0, 1 << 20))], &[0u8; 4]);
    let context = create_context::<Cpu>();
    let mut provider = VirtualParameterProvider::<Cpu>::new(manifest, &context);
    provider.insert_tensor(
        "t",
        VirtualTensorSource::OllamaBlob {
            blob_key: "blob".into(),
            subtensor_name: "m".into(),
            dtype: DataType::U8,
            shape: [4].into(),
            bf16_to_f32: false,
        },
    );
    assert_io_invalid_data(provider.tree().claim("t", &[4], DataType::U8));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_virtual_claim_reversed_offsets_are_error() {
    let root = temp_root("l3-virtual-claim-rev");
    let manifest = virtual_manifest(&root, &[("m", "U8", vec![4], (3, 1))], &[0u8; 4]);
    let context = create_context::<Cpu>();
    let mut provider = VirtualParameterProvider::<Cpu>::new(manifest, &context);
    provider.insert_tensor(
        "t",
        VirtualTensorSource::OllamaBlob {
            blob_key: "blob".into(),
            subtensor_name: "m".into(),
            dtype: DataType::U8,
            shape: [4].into(),
            bf16_to_f32: false,
        },
    );
    assert_io_invalid_data(provider.tree().claim("t", &[4], DataType::U8));
    fs::remove_dir_all(root).unwrap();
}
