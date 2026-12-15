use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::Arc,
};

use uzu_engine_macros::uzu_test;

use crate::{
    encodable_block::embedding_table_disk::{DEFAULT_HOT_ROW_CACHE_BYTES, HotRowLruCache},
    safetensors_ollama::{MappedPleShard, OllamaManifest, OllamaShardedPleTable},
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
        codes_mmap,
        scales_mmap,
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
