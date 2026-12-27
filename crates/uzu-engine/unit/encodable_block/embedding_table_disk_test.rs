use std::{panic::AssertUnwindSafe, path::PathBuf, sync::Arc};

use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::cpu::Cpu,
    encodable_block::embedding_table_disk::{
        DEFAULT_HOT_ROW_CACHE_BYTES, DiskBackingMode, EmbeddingTableDisk, EmbeddingTableDiskError, SharedFiles,
        start_lookup,
    },
    engine::governor::{MemoryGovernor, MemoryGovernorConfig},
    safetensors::{ParameterLoader, ParameterLoaderError},
    tests::helpers::create_context,
};

const NUM_ROWS: u32 = 37;
const ROW_DIM: u32 = 6;
const ROW_SIZE: usize = ROW_DIM as usize * 2;

/// Row `index` holds `index * 100 + column` so any misread is attributable.
fn row(index: u32) -> Vec<u8> {
    (0..ROW_DIM).flat_map(|column| bf16::from_f32((index * 100 + column) as f32).to_le_bytes()).collect()
}

fn write_table(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("uzu-{name}-{}.safetensors", std::process::id()));
    let bytes = (0..NUM_ROWS).flat_map(row).collect::<Vec<u8>>();
    let header = serde_json::to_vec(&serde_json::json!({
        "ngram_embedding.records": {"dtype": "U8", "shape": [NUM_ROWS, ROW_SIZE], "data_offsets": [0, bytes.len()]}
    }))
    .expect("safetensors header");
    std::fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header, &bytes].concat())
        .expect("write safetensors");
    path
}

/// Loads the table and drops the loader, so what comes back only has the
/// duplicated descriptor to read from.
fn load_table(name: &str) -> (EmbeddingTableDisk, PathBuf) {
    let path = write_table(name);
    let context = create_context::<Cpu>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let table = runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let table = EmbeddingTableDisk::load(
            NUM_ROWS,
            ROW_SIZE,
            &loader.tree().subtree("ngram_embedding"),
            &mut SharedFiles::default(),
        )
        .await
        .expect("load table");
        loader.assert_all_tensors_read().expect("claim marks the tensor as read");
        table
    });
    (table, path)
}

#[uzu_test]
fn load_shares_file_handles() {
    let path = write_table("ngram-table-shared");
    let context = create_context::<Cpu>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let (first, second, separate) = runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let tree = loader.tree().subtree("ngram_embedding");
        let load = async |files: &mut SharedFiles| {
            EmbeddingTableDisk::load(NUM_ROWS, ROW_SIZE, &tree, files).await.expect("load table")
        };
        let mut files = SharedFiles::default();
        let first = load(&mut files).await;
        let second = load(&mut files).await;
        let separate = load(&mut SharedFiles::default()).await;
        (first, second, separate)
    });
    std::fs::remove_file(&path).expect("remove safetensors");

    assert!(
        Arc::ptr_eq(first.file.as_ref().unwrap(), second.file.as_ref().unwrap()),
        "tables loaded with the same `SharedFiles` share a handle"
    );
    assert!(
        !Arc::ptr_eq(first.file.as_ref().unwrap(), separate.file.as_ref().unwrap()),
        "tables loaded with different `SharedFiles` don't"
    );
}

fn lookup(query: &[(&EmbeddingTableDisk, impl AsRef<[u32]>)]) -> std::io::Result<Vec<Vec<u8>>> {
    start_lookup(query, None).finish()
}

#[uzu_test]
fn lookup_reads_rows_after_loader_and_file_are_gone() {
    let (table, path) = load_table("ngram-table");
    std::fs::remove_file(&path).expect("remove safetensors");

    let ids = [0, NUM_ROWS - 1, 5, 5, 17];
    let rows = lookup(&[(&table, ids)]).expect("lookup").pop().unwrap();
    assert_eq!(rows.len(), ids.len() * ROW_SIZE);
    for (&id, actual) in ids.iter().zip(rows.as_chunks::<ROW_SIZE>().0) {
        assert_eq!(actual, row(id).as_slice(), "row {id}");
    }
}

#[uzu_test]
fn lookup_keeps_lookups_in_order() {
    let (table, path) = load_table("ngram-table-many");
    std::fs::remove_file(&path).expect("remove safetensors");

    let lookups = [(&table, vec![9, 2, 9]), (&table, vec![]), (&table, vec![2, 30])];
    let rows = lookup(&lookups).expect("lookup");
    assert_eq!(rows.len(), lookups.len());
    for ((_, ids), rows) in lookups.iter().zip(&rows) {
        assert_eq!(*rows, ids.iter().flat_map(|&id| row(id)).collect::<Vec<_>>());
    }
}

#[uzu_test]
fn lookup_reuses_rows_read_ahead() {
    let (table, path) = load_table("ngram-table-ahead");
    std::fs::remove_file(&path).expect("remove safetensors");

    let lookups = [(&table, vec![9, 2, 9]), (&table, vec![2, 30])];
    let ahead = start_lookup(&[(&table, [30, 4, 9])], None);
    let rows = start_lookup(&lookups, Some(ahead)).finish().expect("lookup");
    assert_eq!(rows, lookup(&lookups).expect("lookup"));
}

#[uzu_test]
fn lookup_rejects_out_of_range_id() {
    let (table, path) = load_table("ngram-table-range");
    std::fs::remove_file(&path).expect("remove safetensors");

    // Out-of-range ids surface as an `Err` from `finish()` rather than a panic.
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| lookup(&[(&table, [NUM_ROWS])])));
    let lookup_result = result.expect("an out-of-range id must not panic");
    let error = lookup_result.expect_err("id equal to the row count must not be read");
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);

    // In-range ids in the same lookup are unaffected by a later lookup failing.
    assert!(lookup(&[(&table, [NUM_ROWS - 1])]).is_ok());
    assert!(lookup(&[(&table, [u32::MAX])]).is_err());
}

#[uzu_test]
fn load_rejects_wrong_shape_without_claiming() {
    let path = write_table("ngram-table-shape");
    let context = create_context::<Cpu>();
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let tree = loader.tree().subtree("ngram_embedding");
        let result = EmbeddingTableDisk::load(NUM_ROWS, ROW_SIZE + 1, &tree, &mut SharedFiles::default()).await;
        assert!(matches!(
            result,
            Err(EmbeddingTableDiskError::ParameterLoaderError(ParameterLoaderError::InvalidTensor { .. }))
        ));
        assert!(
            matches!(loader.assert_all_tensors_read(), Err(ParameterLoaderError::UnreadTensors(_))),
            "a failed claim must leave the tensor unread"
        );
    });
    std::fs::remove_file(&path).expect("remove safetensors");
}

#[uzu_test]
fn hot_row_lru_cache_hits_evicts_and_tracks_governor() {
    assert_eq!(DEFAULT_HOT_ROW_CACHE_BYTES, 256 * 1024 * 1024);

    let path = write_table("ngram-table-lru");
    let context = create_context::<Cpu>();
    let governor = MemoryGovernor::new(MemoryGovernorConfig::with_wired_limit_bytes(64 * 1024 * 1024));
    let mut files = SharedFiles::with_config(DiskBackingMode::Mmap, ROW_SIZE * 2, Some(governor.clone()));

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let table = runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let table = EmbeddingTableDisk::load(NUM_ROWS, ROW_SIZE, &loader.tree().subtree("ngram_embedding"), &mut files)
            .await
            .expect("load table");
        loader.assert_all_tensors_read().expect("claim marks tensor read");
        table
    });
    assert!(table.is_mmap_backed(), "explicit Mmap mode should attach MmapRegion");
    std::fs::remove_file(&path).expect("remove safetensors after mmap");

    // 1. Cold lookup of [1, 2] -> 2 misses, both inserted (fills 2-row cap).
    let rows = lookup(&[(&table, [1, 2])]).expect("cold lookup");
    assert_eq!(rows[0], [row(1), row(2)].concat());
    let stats = table.hot_cache().stats();
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.entries, 2);
    assert_eq!(stats.resident_bytes, ROW_SIZE * 2);
    assert_eq!(governor.snapshot().logical_reserved_bytes, ROW_SIZE * 2);

    // 2. Warm lookup of [2, 1] (touches row 2, then row 1 -> row 2 becomes LRU!) -> 2 hits, 0 misses.
    let warm = lookup(&[(&table, [2, 1])]).expect("warm lookup");
    assert_eq!(warm[0], [row(2), row(1)].concat());
    let stats = table.hot_cache().stats();
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.hits, 2);

    // 3. Lookup row 3 (miss) -> evicts row 2 (LRU), keeps [1, 3].
    let evict = lookup(&[(&table, [3])]).expect("evict lookup");
    assert_eq!(evict[0], row(3));
    let stats = table.hot_cache().stats();
    assert_eq!(stats.misses, 3);
    assert_eq!(stats.evictions, 1);
    assert_eq!(stats.entries, 2);
    assert_eq!(stats.resident_bytes, ROW_SIZE * 2);

    // Row 1 must hit, row 2 must miss.
    let check_hit = lookup(&[(&table, [1])]).expect("row 1 should still be cached");
    assert_eq!(check_hit[0], row(1));
    assert_eq!(table.hot_cache().stats().hits, 3);

    let check_evicted = lookup(&[(&table, [2])]).expect("row 2 was evicted");
    assert_eq!(check_evicted[0], row(2));
    assert_eq!(table.hot_cache().stats().misses, 4);

    // Drop table & SharedFiles -> releases MemoryGovernor PleCache reservation.
    drop(table);
    drop(files);
    assert_eq!(governor.snapshot().logical_reserved_bytes, 0);
}

#[uzu_test]
fn pread_mode_matches_mmap_with_ahead_and_cache() {
    let path = write_table("ngram-table-pread");
    let context = create_context::<Cpu>();
    let mut files = SharedFiles::with_config(DiskBackingMode::Pread, ROW_SIZE * 4, None);

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let table = runtime.block_on(async {
        let loader = ParameterLoader::<Cpu>::new(&path, &context).await.expect("parameter loader");
        let table = EmbeddingTableDisk::load(NUM_ROWS, ROW_SIZE, &loader.tree().subtree("ngram_embedding"), &mut files)
            .await
            .expect("load table");
        loader.assert_all_tensors_read().expect("claim marks tensor read");
        table
    });
    assert!(!table.is_mmap_backed());
    std::fs::remove_file(&path).expect("remove safetensors");

    let ahead = start_lookup(&[(&table, [4, 7])], None);
    let rows = start_lookup(&[(&table, [7, 10, 4])], Some(ahead)).finish().expect("ahead + pread lookup");
    assert_eq!(rows[0], [row(7), row(10), row(4)].concat());
    assert_eq!(table.hot_cache().stats().entries, 3);
}

#[uzu_test]
fn ple_backing_defaults_to_pread_and_parses_env() {
    use crate::encodable_block::embedding_table_disk::parse_ple_backing;

    assert_eq!(DiskBackingMode::default(), DiskBackingMode::Pread);
    assert_eq!(parse_ple_backing(None), (DiskBackingMode::Pread, vec![]));
    assert_eq!(parse_ple_backing(Some("")), (DiskBackingMode::Pread, vec![]));
    assert_eq!(parse_ple_backing(Some("  pread ")), (DiskBackingMode::Pread, vec![]));
    assert_eq!(parse_ple_backing(Some("PREAD")), (DiskBackingMode::Pread, vec![]));
    assert_eq!(parse_ple_backing(Some("mmap")), (DiskBackingMode::Mmap, vec![]));
    assert_eq!(parse_ple_backing(Some(" MMAP ")), (DiskBackingMode::Mmap, vec![]));

    let (mode, warnings) = parse_ple_backing(Some("bogus"));
    assert_eq!(mode, DiskBackingMode::Pread);
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("UZU_PLE_BACKING"));
}
