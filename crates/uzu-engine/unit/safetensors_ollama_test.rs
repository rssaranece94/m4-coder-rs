use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::Arc,
};

use uzu_engine_macros::uzu_test;

use crate::{
    backends::cpu::Cpu,
    encodable_block::embedding_table_disk::{DEFAULT_HOT_ROW_CACHE_BYTES, HotRowLruCache},
    safetensors_ollama::{
        MappedPleShard, OllamaManifest, OllamaShardedPleTable, PleLookupStats, PlePrewarmSummary, PleShardBacking,
        ple_lookup_stats_record, ple_lookup_stats_take,
    },
    tests::helpers::create_context,
    utils::file::MmapRegion,
};

fn temp_root(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("uzu-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    root
}

fn write_manifest(
    root: &Path,
    depth: usize,
) -> PathBuf {
    let blobs = root.join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    let mut manifest_dir = root.join("manifests");
    for index in 0..depth {
        manifest_dir.push(format!("level_{index}"));
    }
    fs::create_dir_all(&manifest_dir).unwrap();
    let manifest_path = manifest_dir.join("manifest");
    fs::write(&manifest_path, r#"{"layers":[]}"#).unwrap();
    manifest_path
}

#[uzu_test]
fn wp6_manifest_open_finds_blobs_at_varying_ancestor_depths() {
    for depth in [1, 5, 9] {
        let root = temp_root(&format!("manifest-depth-{depth}"));
        let manifest_path = write_manifest(&root, depth);
        let manifest = OllamaManifest::open(&manifest_path, None).unwrap();
        assert_eq!(manifest.blobs_dir, root.join("blobs"));
        fs::remove_dir_all(root).unwrap();
    }
}

fn mapped_shard(
    path: &Path,
    row_count: usize,
) -> MappedPleShard {
    let code_row_bytes = 8;
    let scale_row_bytes = 1;
    let codes = vec![0x11u8; row_count * code_row_bytes];
    let scales = vec![0x3Fu8; row_count * scale_row_bytes];
    fs::write(path, [codes, scales].concat()).unwrap();
    let file = File::open(path).unwrap();
    let codes_mmap = MmapRegion::map_random_access(&file, 0, row_count * code_row_bytes).unwrap();
    let scales_mmap =
        MmapRegion::map_random_access(&file, (row_count * code_row_bytes) as u64, row_count * scale_row_bytes).unwrap();
    MappedPleShard {
        shard_idx: 0,
        num_rows: row_count,
        code_row_bytes,
        scale_row_bytes,
        backing: PleShardBacking::Mmap {
            codes: codes_mmap,
            scales: scales_mmap,
        },
        global_scale: 1.0,
    }
}

#[uzu_test]
fn wp6_ple_global_lookup_handles_uneven_shard_row_counts() {
    let root = temp_root("ple-uneven");
    let shard0 = mapped_shard(&root.join("shard0"), 2);
    let mut shard1 = mapped_shard(&root.join("shard1"), 3);
    shard1.shard_idx = 1;
    let table = OllamaShardedPleTable {
        shards: vec![shard0, shard1],
        hot_cache: Arc::new(HotRowLruCache::new(DEFAULT_HOT_ROW_CACHE_BYTES, None)),
        total_mapped_bytes: 0,
    };

    let mut row = [0u8; 32];
    table.lookup_global_bf16_row(2, 16, &mut row).unwrap();
    table.lookup_global_bf16_row(4, 16, &mut row).unwrap();
    assert_eq!(table.num_rows(), 5);
    assert!(table.lookup_global_bf16_row(5, 16, &mut row).is_err());

    fs::remove_dir_all(root).unwrap();
}

/// Deterministic pseudo-random bytes (xorshift) so every row decodes to different BF16 values.
fn varied_bytes(
    seed: u64,
    len: usize,
    avoid_nan_scale: bool,
) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let byte = (x >> 24) as u8;
            // E4M3 0x7F / 0xFF are NaN; keep scales finite so the comparison is about real values.
            if avoid_nan_scale && byte & 0x7F == 0x7F {
                0x3C
            } else {
                byte
            }
        })
        .collect()
}

fn varied_shard(
    path: &Path,
    shard_idx: usize,
    row_count: usize,
) -> MappedPleShard {
    let (code_row_bytes, scale_row_bytes) = (8usize, 1usize);
    let codes = varied_bytes(shard_idx as u64 + 1, row_count * code_row_bytes, false);
    let scales = varied_bytes(shard_idx as u64 + 100, row_count * scale_row_bytes, true);
    fs::write(path, [codes, scales].concat()).unwrap();
    let file = File::open(path).unwrap();
    MappedPleShard {
        shard_idx,
        num_rows: row_count,
        code_row_bytes,
        scale_row_bytes,
        backing: PleShardBacking::Mmap {
            codes: MmapRegion::map_random_access(&file, 0, row_count * code_row_bytes).unwrap(),
            scales: MmapRegion::map_random_access(&file, (row_count * code_row_bytes) as u64, row_count).unwrap(),
        },
        global_scale: 0.75 + shard_idx as f32 * 0.5,
    }
}

const ROW_ELEMS: usize = 16;
const SHARD_ROWS: [usize; 3] = [40, 70, 130];

/// Two independent tables over identical data, so the slow path's packed cache never helps the fast one.
fn varied_tables(name: &str) -> (PathBuf, OllamaShardedPleTable, OllamaShardedPleTable) {
    let root = temp_root(name);
    let make = |tag: &str| OllamaShardedPleTable {
        shards: SHARD_ROWS
            .iter()
            .enumerate()
            .map(|(i, &rows)| varied_shard(&root.join(format!("{tag}-shard{i}")), i, rows))
            .collect(),
        hot_cache: Arc::new(HotRowLruCache::new(DEFAULT_HOT_ROW_CACHE_BYTES, None)),
        total_mapped_bytes: 0,
    };
    let (slow, fast) = (make("slow"), make("fast"));
    (root, slow, fast)
}

fn slow_rows(
    table: &OllamaShardedPleTable,
    ids: &[u32],
) -> Vec<Vec<u8>> {
    ids.iter()
        .map(|&id| {
            let mut row = vec![0u8; ROW_ELEMS * 2];
            table.lookup_global_bf16_row(id, ROW_ELEMS, &mut row).unwrap();
            row
        })
        .collect()
}

fn assert_fast_matches(
    fast: &OllamaShardedPleTable,
    ids: &[u32],
    expected: &[Vec<u8>],
) -> PleLookupStats {
    let (rows, stats) = fast.lookup_global_bf16_rows_fast(ids, ROW_ELEMS);
    assert_eq!(rows.len(), ids.len());
    for ((got, want), id) in rows.iter().zip(expected).zip(ids) {
        assert_eq!(&got.as_ref().expect("row")[..], &want[..], "row {id}");
    }
    stats
}

#[uzu_test]
fn ple_fast_lookup_all_miss_matches_slow_across_shards_and_threads() {
    let (root, slow, fast) = varied_tables("ple-fast-all-miss");
    // Every row of every shard (240 rows: enough for several worker threads), in a shuffled-ish order.
    let ids: Vec<u32> = (0..240u32).map(|i| (i * 37) % 240).collect();
    let expected = slow_rows(&slow, &ids);
    let stats = assert_fast_matches(&fast, &ids, &expected);
    assert_eq!(stats.decoded_hits, 0);
    assert_eq!(stats.mmap_reads, 240);
    assert_eq!(stats.packed_hits, 0);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn ple_fast_lookup_boundary_ids_across_shards() {
    let (root, slow, fast) = varied_tables("ple-fast-boundaries");
    let ids = [0u32, 39, 40, 41, 109, 110, 239];
    let expected = slow_rows(&slow, &ids);
    assert_fast_matches(&fast, &ids, &expected);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn ple_fast_lookup_repeated_ids_match_slow() {
    let (root, slow, fast) = varied_tables("ple-fast-repeats");
    let ids = [3u32, 3, 0, 3, 150, 0, 150];
    let expected = slow_rows(&slow, &ids);
    assert_fast_matches(&fast, &ids, &expected);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn ple_fast_lookup_second_call_hits_decoded_cache() {
    let (root, slow, fast) = varied_tables("ple-fast-cache-hits");
    let ids: Vec<u32> = (0..100u32).map(|i| i * 2 + 1).collect();
    let expected = slow_rows(&slow, &ids);
    let first = assert_fast_matches(&fast, &ids, &expected);
    assert_eq!(first.decoded_hits, 0);
    let second = assert_fast_matches(&fast, &ids, &expected);
    assert_eq!(second.decoded_hits, ids.len() as u64);
    assert_eq!((second.mmap_reads, second.packed_hits), (0, 0));
    // Partially overlapping call: old ids hit, new ids decode, bytes still identical.
    let mixed = [1u32, 2, 3, 4, 200];
    let expected = slow_rows(&slow, &mixed);
    let third = assert_fast_matches(&fast, &mixed, &expected);
    assert_eq!(third.decoded_hits, 2);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn ple_clear_row_caches_empties_both_caches_and_bytes_are_unchanged() {
    let (root, slow, fast) = varied_tables("ple-clear-caches");
    let ids: Vec<u32> = (0..100u32).map(|i| i * 2 + 1).collect();
    let expected = slow_rows(&slow, &ids);
    // Warm both caches: the fast path fills the decoded cache and the packed cache.
    assert_fast_matches(&fast, &ids, &expected);
    let warm = assert_fast_matches(&fast, &ids, &expected);
    assert_eq!(warm.decoded_hits, ids.len() as u64);
    assert!(fast.cache_stats().entries > 0);
    fast.clear_row_caches();
    assert_eq!((fast.cache_stats().entries, fast.cache_stats().resident_bytes), (0, 0));
    // Decoded cache is empty too: every row is a miss again and goes to storage, bytes unchanged.
    let cold = assert_fast_matches(&fast, &ids, &expected);
    assert_eq!((cold.decoded_hits, cold.packed_hits, cold.mmap_reads), (0, 0, ids.len() as u64));
    // The scalar path's packed cache is cleared as well, and still returns identical bytes.
    fast.clear_row_caches();
    let mut row = vec![0u8; ROW_ELEMS * 2];
    let scalar = fast.lookup_global_bf16_row_stats(ids[0], ROW_ELEMS, &mut row).unwrap();
    assert_eq!(row, expected[0]);
    assert_eq!((scalar.mmap_reads, scalar.packed_hits), (1, 0));
    // Clearing a table whose decoded cache was never created is fine.
    slow.clear_row_caches();
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn ple_fast_lookup_out_of_range_id_errors_like_slow() {
    let (root, slow, fast) = varied_tables("ple-fast-oob");
    let ids = [5u32, 240, 7, u32::MAX];
    let mut dst = vec![0u8; ROW_ELEMS * 2];
    let slow_err = slow.lookup_global_bf16_row(240, ROW_ELEMS, &mut dst).unwrap_err();
    let (rows, _) = fast.lookup_global_bf16_rows_fast(&ids, ROW_ELEMS);
    assert!(rows[0].is_ok() && rows[2].is_ok());
    for bad in [&rows[1], &rows[3]] {
        let err = bad.as_ref().err().expect("out-of-range id must error");
        assert_eq!(err.kind(), slow_err.kind());
        assert_eq!(err.to_string(), slow_err.to_string());
    }
    // A failed row must not poison the cache: asking again still errors.
    let (again, _) = fast.lookup_global_bf16_rows_fast(&[240], ROW_ELEMS);
    assert!(again[0].is_err());
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn ple_lookup_stats_take_reads_and_resets() {
    let stats = PleLookupStats {
        calls: 1,
        ids: 5,
        unique: 4,
        ..Default::default()
    };
    let _ = ple_lookup_stats_take();
    ple_lookup_stats_record(&stats);
    ple_lookup_stats_record(&stats);
    // Other tests running concurrently may add to the process-wide counters, so only lower bounds hold.
    let taken = ple_lookup_stats_take();
    assert!(taken.calls >= 2 && taken.ids >= 10 && taken.unique >= 8);
}

// ---------------------------------------------------------------------------------------------
// Hardening tests (malformed / hostile manifests and blobs must yield `Err`, never panic).
// ---------------------------------------------------------------------------------------------

/// Writes `blobs` (`(layer name, raw blob bytes)`) under `<root>/blobs` with well-formed digests and a manifest
/// whose `size` fields match the blobs.
fn blob_manifest_raw(
    test: &str,
    blobs: &[(&str, Vec<u8>)],
) -> (PathBuf, OllamaManifest) {
    let root = temp_root(test);
    let blobs_dir = root.join("blobs");
    fs::create_dir_all(&blobs_dir).unwrap();
    let mut layers = Vec::new();
    for (index, (name, bytes)) in blobs.iter().enumerate() {
        let digest = format!("sha256:{:064x}", index + 1);
        fs::write(blobs_dir.join(digest.replace(':', "-")), bytes).unwrap();
        layers.push(serde_json::json!({
            "mediaType": "application/vnd.ollama.image.model",
            "digest": digest,
            "size": bytes.len(),
            "name": name,
        }));
    }
    let manifest_dir = root.join("manifests/registry/library/m");
    fs::create_dir_all(&manifest_dir).unwrap();
    let manifest_path = manifest_dir.join("tag");
    fs::write(&manifest_path, serde_json::json!({"runner": "mlx", "layers": layers}).to_string()).unwrap();
    let manifest = OllamaManifest::open(&manifest_path, None).expect("well-formed manifest opens");
    (root, manifest)
}

fn safetensors_blob(
    header: &serde_json::Value,
    data: &[u8],
) -> Vec<u8> {
    let header_bytes = serde_json::to_vec(header).unwrap();
    [(header_bytes.len() as u64).to_le_bytes().as_slice(), &header_bytes, data].concat()
}

fn write_manifest_json(
    root: &Path,
    manifest: &serde_json::Value,
) -> PathBuf {
    let manifest_dir = root.join("manifests/registry/library/m");
    fs::create_dir_all(&manifest_dir).unwrap();
    fs::create_dir_all(root.join("blobs")).unwrap();
    let path = manifest_dir.join("tag");
    fs::write(&path, manifest.to_string()).unwrap();
    path
}

fn assert_invalid_data<T>(result: std::io::Result<T>) {
    match result {
        Err(error) => assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "unexpected error: {error}"),
        Ok(_) => panic!("expected an InvalidData error, got Ok"),
    }
}

// L1 ---------------------------------------------------------------------------------------

#[uzu_test]
fn l1_header_length_overflowing_u64_is_invalid_data() {
    let mut blob = u64::MAX.to_le_bytes().to_vec();
    blob.extend_from_slice(b"{}");
    let (root, manifest) = blob_manifest_raw("l1-overflow", &[("t", blob)]);
    assert_invalid_data(manifest.read_tensor_header("t"));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l1_header_length_past_end_of_file_is_invalid_data() {
    let mut blob = 1000u64.to_le_bytes().to_vec();
    blob.extend_from_slice(b"{}");
    let (root, manifest) = blob_manifest_raw("l1-past-eof", &[("t", blob)]);
    assert_invalid_data(manifest.read_tensor_header("t"));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l1_header_length_over_100_mib_cap_is_invalid_data() {
    // Sparse 101 MiB file whose declared header fits in the file but exceeds the 100 MiB cap.
    let hdr_len = 100u64 * 1024 * 1024 + 1;
    let root = temp_root("l1-cap");
    let blobs = root.join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    let digest = format!("sha256:{:064x}", 1);
    let blob_path = blobs.join(digest.replace(':', "-"));
    let file = File::create(&blob_path).unwrap();
    file.set_len(8 + hdr_len).unwrap();
    std::os::unix::fs::FileExt::write_all_at(&file, &hdr_len.to_le_bytes(), 0).unwrap();
    let manifest_path = write_manifest_json(
        &root,
        &serde_json::json!({"layers": [{"mediaType": "x", "digest": digest, "size": 8 + hdr_len, "name": "t"}]}),
    );
    let manifest = OllamaManifest::open(&manifest_path, None).unwrap();
    assert_invalid_data(manifest.read_tensor_header("t"));
    fs::remove_dir_all(root).unwrap();
}

// L2 ---------------------------------------------------------------------------------------

fn manifest_with_digest(
    test: &str,
    digest: &str,
) -> std::io::Result<OllamaManifest> {
    let root = temp_root(test);
    let path = write_manifest_json(
        &root,
        &serde_json::json!({"layers": [{"mediaType": "x", "digest": digest, "size": 1, "name": "t"}]}),
    );
    let result = OllamaManifest::open(&path, None);
    fs::remove_dir_all(root).unwrap();
    result
}

#[uzu_test]
fn l2_digest_path_traversal_is_rejected() {
    let hex = "ab".repeat(32);
    for (index, digest) in [
        "../../../etc/hosts".to_owned(),
        "sha256:../../../../etc/hosts".to_owned(),
        "/etc/hosts".to_owned(),
        "sha256:/etc/hosts".to_owned(),
        format!("sha256:{}", "AB".repeat(32)),
        format!("sha256:{}", &hex[..63]),
        format!("sha256:{hex}0"),
        format!("sha512:{hex}"),
        format!("sha256-{hex}"),
        String::new(),
    ]
    .iter()
    .enumerate()
    {
        assert_invalid_data(manifest_with_digest(&format!("l2-digest-{index}"), digest));
    }
}

#[uzu_test]
fn l2_well_formed_digest_is_accepted() {
    let digest = format!("sha256:{}", "0123456789abcdef".repeat(4));
    manifest_with_digest("l2-digest-ok", &digest).expect("valid digest");
}

#[uzu_test]
fn l2_blob_size_mismatch_is_invalid_data() {
    let blob = safetensors_blob(&serde_json::json!({}), &[]);
    let root = temp_root("l2-size");
    let digest = format!("sha256:{:064x}", 7);
    fs::create_dir_all(root.join("blobs")).unwrap();
    fs::write(root.join("blobs").join(digest.replace(':', "-")), &blob).unwrap();
    let path = write_manifest_json(
        &root,
        &serde_json::json!({"layers": [{"mediaType": "x", "digest": digest, "size": blob.len() + 1, "name": "t"}]}),
    );
    let manifest = OllamaManifest::open(&path, None).unwrap();
    assert_invalid_data(manifest.read_tensor_header("t"));
    assert_invalid_data(manifest.read_json_bytes("t"));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l2_manifest_over_16_mib_is_rejected() {
    // Valid JSON padded with whitespace so only the size cap can reject it.
    let root = temp_root("l2-big-manifest");
    let path = write_manifest_json(&root, &serde_json::json!({"layers": []}));
    let mut padded = br#"{"layers":[]}"#.to_vec();
    padded.resize(16 * 1024 * 1024 + 1, b' ');
    fs::write(&path, padded).unwrap();
    assert_invalid_data(OllamaManifest::open(&path, None));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l2_total_size_overflow_is_rejected() {
    let root = temp_root("l2-total-overflow");
    let hex = |n: usize| format!("sha256:{n:064x}");
    let path = write_manifest_json(
        &root,
        &serde_json::json!({"layers": [
            {"mediaType": "x", "digest": hex(1), "size": u64::MAX, "name": "a"},
            {"mediaType": "x", "digest": hex(2), "size": 2, "name": "b"},
        ]}),
    );
    assert_invalid_data(OllamaManifest::open(&path, None));
    fs::remove_dir_all(root).unwrap();
}

// L3 ---------------------------------------------------------------------------------------

fn raw_tensor_manifest(
    test: &str,
    dtype: &str,
    shape: &[u64],
    offsets: (u64, u64),
    data: &[u8],
) -> (PathBuf, OllamaManifest) {
    let header = serde_json::json!({"w": {"dtype": dtype, "shape": shape, "data_offsets": [offsets.0, offsets.1]}});
    blob_manifest_raw(test, &[("w", safetensors_blob(&header, data))])
}

#[uzu_test]
fn l3_reversed_offsets_are_invalid_data() {
    let (root, manifest) = raw_tensor_manifest("l3-reversed", "U8", &[4], (10, 5), &[0u8; 16]);
    assert_invalid_data(manifest.read_raw_tensor("w"));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_offsets_past_end_of_file_are_invalid_data() {
    let (root, manifest) = raw_tensor_manifest("l3-past-eof", "U8", &[1 << 32], (0, 1 << 32), &[0u8; 16]);
    assert_invalid_data(manifest.read_raw_tensor("w"));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_offset_addition_overflow_is_invalid_data() {
    let (root, manifest) = raw_tensor_manifest("l3-add-overflow", "U8", &[1], (u64::MAX - 1, u64::MAX), &[0u8; 16]);
    assert_invalid_data(manifest.read_raw_tensor("w"));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_length_not_matching_shape_and_dtype_is_invalid_data() {
    // F32 [2, 2] needs 16 bytes, the header claims 8.
    let (root, manifest) = raw_tensor_manifest("l3-len-mismatch", "F32", &[2, 2], (0, 8), &[0u8; 16]);
    assert_invalid_data(manifest.read_raw_tensor("w"));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_shape_product_overflow_is_invalid_data() {
    let (root, manifest) = raw_tensor_manifest("l3-shape-overflow", "F32", &[1 << 62, 1 << 62], (0, 16), &[0u8; 16]);
    assert_invalid_data(manifest.read_raw_tensor("w"));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_valid_raw_tensor_still_reads() {
    let data: Vec<u8> = (0..16).collect();
    let (root, manifest) = raw_tensor_manifest("l3-valid", "F32", &[2, 2], (0, 16), &data);
    let (meta, bytes) = manifest.read_raw_tensor("w").expect("valid tensor");
    assert_eq!(meta.shape, vec![2, 2]);
    assert_eq!(bytes, data);
    fs::remove_dir_all(root).unwrap();
}

fn microfloat_manifest(
    test: &str,
    codes_offsets: (u64, u64),
    scale_dtype_len: usize,
) -> (PathBuf, OllamaManifest) {
    // mxfp8: U32 [2, 8] codes (64 bytes) => input_dim 32 => one scale per row.
    let header = serde_json::json!({
        "__metadata__": {"quant_type": "mxfp8"},
        "w": {"dtype": "U32", "shape": [2, 8], "data_offsets": [codes_offsets.0, codes_offsets.1]},
        "w.scale": {"dtype": "U8", "shape": [2, 1], "data_offsets": [64, 64 + scale_dtype_len]},
    });
    blob_manifest_raw(test, &[("w", safetensors_blob(&header, &[0u8; 66]))])
}

#[uzu_test]
fn l3_microfloat_codes_shorter_than_shape_is_error() {
    // U32 [2, 8] needs 64 bytes of codes; header claims 16.
    let (root, manifest) = microfloat_manifest("l3-mf-short", (0, 16), 2);
    let context = create_context::<Cpu>();
    assert!(matches!(
        manifest.load_microfloat_tensor::<Cpu>("w", &context),
        Err(crate::safetensors_ollama::OllamaLoadError::Io(e)) if e.kind() == std::io::ErrorKind::InvalidData
    ));
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_microfloat_valid_still_loads() {
    let (root, manifest) = microfloat_manifest("l3-mf-valid", (0, 64), 2);
    let context = create_context::<Cpu>();
    let loaded = manifest.load_microfloat_tensor::<Cpu>("w", &context).expect("valid mxfp8 tensor");
    assert_eq!((loaded.output_dim, loaded.input_dim, loaded.group_size), (2, 32, 32));
    assert_eq!(loaded.total_weight_bytes, 66);
    fs::remove_dir_all(root).unwrap();
}

// L5 ---------------------------------------------------------------------------------------

const SHARD_KEY: &str = "p.shard_0.weight";

/// Header for one NVFP4 shard: `rows` rows of 8 code bytes (U32 `[rows, 2]`) and 1 scale byte each.
fn shard_header(
    rows: u64,
    code_shape: serde_json::Value,
    scale_shape: serde_json::Value,
    gs_dtype: &str,
    gs_shape: serde_json::Value,
    gs_len: u64,
) -> (serde_json::Value, Vec<u8>) {
    let codes = rows * 8;
    let scales = rows;
    let header = serde_json::json!({
        SHARD_KEY: {"dtype": "U32", "shape": code_shape, "data_offsets": [0, codes]},
        format!("{SHARD_KEY}.scale"): {"dtype": "U8", "shape": scale_shape, "data_offsets": [codes, codes + scales]},
        format!("{SHARD_KEY}.global_scale"): {
            "dtype": gs_dtype, "shape": gs_shape, "data_offsets": [codes + scales, codes + scales + gs_len]
        },
    });
    let mut data = vec![0x11u8; codes as usize];
    data.extend(vec![0x3Fu8; scales as usize]);
    data.extend(1.0f32.to_le_bytes());
    data.extend([0u8; 8]);
    (header, data)
}

fn open_shard(
    test: &str,
    header_data: (serde_json::Value, Vec<u8>),
    num_shards: usize,
) -> (PathBuf, std::io::Result<OllamaShardedPleTable>) {
    let (root, manifest) = blob_manifest_raw(test, &[(SHARD_KEY, safetensors_blob(&header_data.0, &header_data.1))]);
    let result = OllamaShardedPleTable::open_qwen4_shards(&manifest, "p", num_shards, 0, None);
    (root, result)
}

fn good_shard(rows: u64) -> (serde_json::Value, Vec<u8>) {
    shard_header(rows, serde_json::json!([rows, 2]), serde_json::json!([rows, 1]), "F32", serde_json::json!([1]), 4)
}

#[uzu_test]
fn l5_valid_shard_opens_and_validates_layout() {
    let (root, result) = open_shard("l5-valid", good_shard(3), 1);
    let table = result.expect("valid shard");
    assert_eq!(table.num_rows(), 3);
    table.validate_layout(3, 16).expect("declared layout matches");
    let mut row = [0u8; 32];
    table.lookup_global_bf16_row(2, 16, &mut row).unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l5_empty_code_shape_is_error() {
    let mut hd = good_shard(2);
    hd.0[SHARD_KEY]["shape"] = serde_json::json!([]);
    let (root, result) = open_shard("l5-empty-shape", hd, 1);
    assert_invalid_data(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l5_zero_rows_is_error() {
    let hd = shard_header(0, serde_json::json!([0, 2]), serde_json::json!([0, 1]), "F32", serde_json::json!([1]), 4);
    let (root, result) = open_shard("l5-zero-rows", hd, 1);
    assert_invalid_data(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l5_scale_rows_differing_from_code_rows_is_error() {
    let hd = shard_header(2, serde_json::json!([2, 2]), serde_json::json!([3, 1]), "F32", serde_json::json!([1]), 4);
    let (root, result) = open_shard("l5-scale-rows", hd, 1);
    assert_invalid_data(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l5_global_scale_wrong_dtype_is_error() {
    let hd = shard_header(2, serde_json::json!([2, 2]), serde_json::json!([2, 1]), "BF16", serde_json::json!([2]), 4);
    let (root, result) = open_shard("l5-gs-dtype", hd, 1);
    assert_invalid_data(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l5_global_scale_wrong_length_is_error() {
    let hd = shard_header(2, serde_json::json!([2, 2]), serde_json::json!([2, 1]), "F32", serde_json::json!([2]), 8);
    let (root, result) = open_shard("l5-gs-len", hd, 1);
    assert_invalid_data(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l5_huge_shard_count_is_error_without_huge_allocation() {
    let (root, result) = open_shard("l5-shard-count", good_shard(2), u32::MAX as usize);
    assert!(result.is_err());
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l5_declared_layout_mismatch_is_error() {
    let (root, result) = open_shard("l5-layout", good_shard(2), 1);
    let table = result.expect("valid shard");
    assert_invalid_data(table.validate_layout(3, 16)); // wrong total rows
    assert_invalid_data(table.validate_layout(2, 32)); // wrong row width
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l5_lookup_with_mismatched_row_width_is_error_not_panic() {
    let (root, result) = open_shard("l5-lookup-width", good_shard(2), 1);
    let table = result.expect("valid shard");
    let mut row = [0u8; 64];
    assert!(table.lookup_global_bf16_row(0, 32, &mut row).is_err());
    let mut short = [0u8; 4];
    assert!(table.lookup_global_bf16_row(0, 16, &mut short).is_err());
    assert!(table.lookup_packed_row(5, 0).is_err());
    assert!(table.lookup_packed_row(0, 99).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l3_validated_range_boundaries() {
    use crate::safetensors_ollama::validated_range;

    // Exactly filling the file is fine; one byte more is not.
    assert_eq!(validated_range((0, 16), 8, 24, Some(16)).unwrap(), (8, 16));
    assert_invalid_data(validated_range((0, 17), 8, 24, None));
    // Empty tensors are valid anywhere up to the end of the file.
    assert_eq!(validated_range((16, 16), 8, 24, Some(0)).unwrap(), (24, 0));
    assert_invalid_data(validated_range((17, 17), 8, 24, None));
    // end < start, expected-size mismatch, and u64 overflow of `data_start + offset`.
    assert_invalid_data(validated_range((5, 4), 8, 24, None));
    assert_invalid_data(validated_range((0, 8), 8, 24, Some(9)));
    assert_invalid_data(validated_range((0, u64::MAX), 8, u64::MAX, None));
    assert_invalid_data(validated_range((u64::MAX, u64::MAX), 8, u64::MAX, None));
}

// Review follow-ups --------------------------------------------------------------------------

#[uzu_test]
fn l5_padded_shards_with_more_rows_than_declared_are_accepted() {
    let (root, result) = open_shard("l5-padded", good_shard(4), 1);
    let table = result.expect("valid shard");
    table.validate_layout(3, 16).expect("shards may hold more rows than declared");
    table.validate_layout(4, 16).expect("exact row count");
    assert_invalid_data(table.validate_layout(5, 16));
    assert_invalid_data(table.validate_layout(3, 32)); // widths stay exact
    fs::remove_dir_all(root).unwrap();
}

fn shard_with_global_scale(
    dtype: &str,
    gs_bytes: &[u8],
) -> (serde_json::Value, Vec<u8>) {
    let (mut header, mut data) = good_shard(2);
    let gs_off = 2 * 8 + 2;
    data.truncate(gs_off);
    data.extend_from_slice(gs_bytes);
    header[format!("{SHARD_KEY}.global_scale")] = serde_json::json!({
        "dtype": dtype, "shape": [1], "data_offsets": [gs_off, gs_off + gs_bytes.len()]
    });
    (header, data)
}

#[uzu_test]
fn l5_global_scale_bf16_and_f16_are_converted_to_f32() {
    let cases: [(&str, Vec<u8>); 3] = [
        ("BF16", half::bf16::from_f32(2.5).to_le_bytes().to_vec()),
        ("F16", half::f16::from_f32(0.75).to_le_bytes().to_vec()),
        ("F32", 3.0f32.to_le_bytes().to_vec()),
    ];
    for ((dtype, bytes), expected) in cases.into_iter().zip([2.5f32, 0.75, 3.0]) {
        let (root, result) = open_shard(&format!("l5-gs-{dtype}"), shard_with_global_scale(dtype, &bytes), 1);
        let table = result.unwrap_or_else(|e| panic!("{dtype} global scale rejected: {e}"));
        assert_eq!(table.shards[0].global_scale, expected, "{dtype}");
        fs::remove_dir_all(root).unwrap();
    }
}

#[uzu_test]
fn l5_global_scale_other_dtypes_are_rejected() {
    let (root, result) = open_shard("l5-gs-u8", shard_with_global_scale("U8", &[1]), 1);
    assert_invalid_data(result);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn l5_microfloat_nvfp4_bf16_global_scale_is_widened_to_f32() {
    let header = serde_json::json!({
        "__metadata__": {"quant_type": "nvfp4"},
        "w": {"dtype": "U32", "shape": [2, 4], "data_offsets": [0, 32]},
        "w.scale": {"dtype": "U8", "shape": [2, 2], "data_offsets": [32, 36]},
        "w.global_scale": {"dtype": "BF16", "shape": [1], "data_offsets": [36, 38]},
    });
    let mut data = vec![0u8; 36];
    data.extend(half::bf16::from_f32(2.0).to_le_bytes());
    let (root, manifest) = blob_manifest_raw("l5-mf-bf16-gs", &[("w", safetensors_blob(&header, &data))]);
    let context = create_context::<Cpu>();
    let loaded = manifest.load_microfloat_tensor::<Cpu>("w", &context).expect("nvfp4 with BF16 global scale");
    assert_eq!(loaded.total_weight_bytes, 32 + 4 + 4);
    fs::remove_dir_all(root).unwrap();
}

fn mapped_bytes(table: &OllamaShardedPleTable) -> u64 {
    table
        .shards
        .iter()
        .map(|shard| match &shard.backing {
            PleShardBacking::Mmap {
                codes,
                scales,
            } => (codes.mapped_len() + scales.mapped_len()) as u64,
            PleShardBacking::Pread { .. } => 0,
        })
        .sum()
}

fn all_rows(table: &OllamaShardedPleTable) -> Vec<u8> {
    let mut out = Vec::new();
    let mut row = vec![0u8; ROW_ELEMS * 2];
    for global in 0..table.num_rows() {
        table.lookup_global_bf16_row(global as u32, ROW_ELEMS, &mut row).unwrap();
        out.extend_from_slice(&row);
    }
    out
}

#[uzu_test]
fn ple_prewarm_reads_every_shard_and_leaves_rows_unchanged() {
    let (root, slow, fast) = varied_tables("ple-prewarm-all");
    let expected = all_rows(&slow);
    let table = Arc::new(fast);
    let summary = OllamaShardedPleTable::prewarm_shards(&Arc::downgrade(&table));
    assert_eq!(
        summary,
        PlePrewarmSummary {
            shards: SHARD_ROWS.len(),
            bytes: mapped_bytes(&table),
            stopped: false,
        }
    );
    // Lookups still work after the advice flips and return the same rows (the mapping is read-only, so this guards
    // against a broken mapping, not changed bytes).
    assert_eq!(all_rows(&table), expected);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn ple_prewarm_stops_once_the_table_is_dropped() {
    let (root, slow, fast) = varied_tables("ple-prewarm-stop");
    drop(slow);
    let table = Arc::new(fast);
    let weak = Arc::downgrade(&table);
    drop(table);
    let summary = OllamaShardedPleTable::prewarm_shards(&weak);
    assert_eq!(
        summary,
        PlePrewarmSummary {
            shards: 0,
            bytes: 0,
            stopped: true,
        }
    );
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn ple_prewarm_thread_reports_the_full_table() {
    let (root, slow, fast) = varied_tables("ple-prewarm-thread");
    drop(slow);
    let table = Arc::new(fast);
    let summary = table.start_prewarm().unwrap().join().unwrap();
    assert_eq!(summary.shards, SHARD_ROWS.len());
    assert_eq!(summary.bytes, mapped_bytes(&table));
    assert!(!summary.stopped);
    drop(table);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn mmap_prewarm_covers_the_mapping_and_handles_empty() {
    let root = temp_root("mmap-prewarm");
    let path = root.join("blob");
    let bytes = varied_bytes(7, 100_000, false);
    fs::write(&path, &bytes).unwrap();
    let file = File::open(&path).unwrap();
    // An unaligned offset exercises the page-alignment pad.
    let region = MmapRegion::map_random_access(&file, 1_000, 90_000).unwrap();
    assert_eq!(region.prewarm(), region.mapped_len());
    assert!(region.mapped_len() >= 90_000);
    assert_eq!(region.as_slice(), &bytes[1_000..91_000]);
    let empty = MmapRegion::map_random_access(&file, 0, 0).unwrap();
    assert_eq!(empty.prewarm(), 0);
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn ple_pread_backing_matches_mmap_and_skips_prewarm() {
    let (root, mmap_table, mut pread_table) = varied_tables("ple-pread-parity");
    // Reopen the same shard files with PleShardBacking::Pread.
    let mut pread_shards = Vec::new();
    for (i, &rows) in SHARD_ROWS.iter().enumerate() {
        let path = root.join(format!("slow-shard{i}"));
        let file = File::open(&path).unwrap();
        let (code_row_bytes, scale_row_bytes) = (8usize, 1usize);
        let code_len = rows * code_row_bytes;
        let scale_len = rows * scale_row_bytes;
        pread_shards.push(MappedPleShard {
            shard_idx: i,
            num_rows: rows,
            code_row_bytes,
            scale_row_bytes,
            backing: PleShardBacking::Pread {
                file,
                code_off: 0,
                code_len,
                scale_off: code_len as u64,
                scale_len,
            },
            global_scale: 0.75 + i as f32 * 0.5,
        });
    }
    pread_table.shards = pread_shards;
    assert!(mmap_table.is_mmap_backed());
    assert!(!pread_table.is_mmap_backed());

    let expected = all_rows(&mmap_table);
    assert_eq!(all_rows(&pread_table), expected);

    let ids: Vec<u32> = (0..240u32).map(|i| (i * 19) % 240).collect();
    let expected_fast = slow_rows(&mmap_table, &ids);
    assert_fast_matches(&pread_table, &ids, &expected_fast);

    let pread_arc = Arc::new(pread_table);
    let summary = pread_arc.start_prewarm().unwrap().join().unwrap();
    assert_eq!(
        summary,
        PlePrewarmSummary {
            shards: 0,
            bytes: 0,
            stopped: false,
        }
    );
    fs::remove_dir_all(root).unwrap();
}

#[uzu_test]
fn ple_unified_cache_caps_packed_and_decoded_and_tracks_governor() {
    use crate::engine::governor::{MemoryGovernor, MemoryGovernorConfig};

    let (root, _slow, mut table) = varied_tables("ple-unified-cap");
    let cap = 64usize; // Fits at most 2 decoded rows (32 B each) or 7 packed rows (9 B each).
    let governor = MemoryGovernor::new(MemoryGovernorConfig::with_wired_limit_bytes(16 * 1024 * 1024));
    table.hot_cache = Arc::new(HotRowLruCache::new(cap, Some(governor.clone())));

    let ids: Vec<u32> = (0..40u32).collect();
    let (rows, _) = table.lookup_global_bf16_rows_fast(&ids, ROW_ELEMS);
    assert!(rows.iter().all(Result::is_ok));

    let stats = table.cache_stats();
    assert!(stats.resident_bytes <= cap, "unified PLE cache exceeded cap: {} > {cap}", stats.resident_bytes);
    assert_eq!(stats.max_bytes, cap);
    assert_eq!(governor.snapshot().logical_reserved_bytes, stats.resident_bytes);
    assert!(stats.evictions > 0);

    // Also mix in scalar packed lookups and verify invariant holds.
    let mut dst = vec![0u8; ROW_ELEMS * 2];
    for id in [0u32, 5, 10, 20, 39] {
        table.lookup_global_bf16_row(id, ROW_ELEMS, &mut dst).unwrap();
        let st = table.cache_stats();
        assert!(st.resident_bytes <= cap);
        assert_eq!(governor.snapshot().logical_reserved_bytes, st.resident_bytes);
    }

    table.clear_row_caches();
    assert_eq!(governor.snapshot().logical_reserved_bytes, 0);
    drop(table);
    assert_eq!(governor.snapshot().logical_reserved_bytes, 0);
    fs::remove_dir_all(root).unwrap();
}
