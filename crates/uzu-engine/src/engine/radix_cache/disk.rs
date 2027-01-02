//! Optional versioned, XXH3-128-checksummed persistent disk cache for hybrid KV + recurrent checkpoints.
//!
//! Disabled by default. Enable with `UZU_RADIX_CACHE_DIR=/path` (or CLI `--radix-cache-dir`).
//! Optional size cap: `UZU_RADIX_CACHE_MAX_GB` (default `8` GiB, LRU eviction by mtime).
//!
//! File format (`UZURADX1`, version 1):
//! ```text
//! [0..8]      magic      = b"UZURADX1"
//! [8..12]     version    = 1u32 LE
//! [12..16]    header_len = u32 LE
//! [16..24]    payload_len = u64 LE
//! [24..40]    payload_xxh3_128 = [u8; 16]
//! [40..40+H]  header JSON (DiskCheckpointHeader)
//! [40+H..]    raw contiguous payload bytes
//! ```
//! Writes go to a sibling temp file, `sync_all()`, then atomic `rename()`.

use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::SystemTime,
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const RADIX_CACHE_DIR_ENV: &str = "UZU_RADIX_CACHE_DIR";
pub const RADIX_CACHE_MAX_GB_ENV: &str = "UZU_RADIX_CACHE_MAX_GB";
pub const DEFAULT_RADIX_CACHE_MAX_GB: u64 = 8;

const MAGIC: &[u8; 8] = b"UZURADX1";
const FORMAT_VERSION: u32 = 1;
const FIXED_HEADER_BYTES: usize = 8 + 4 + 4 + 8 + 16;
const FILE_EXT: &str = "radx";

static SAVE_SEQ: AtomicU64 = AtomicU64::new(1);
static EXPLICIT_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();

#[derive(Debug, Error)]
pub enum DiskCacheError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("header JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid checkpoint magic or format version")]
    BadFormat,
    #[error("truncated checkpoint file")]
    Truncated,
    #[error("payload checksum mismatch")]
    ChecksumMismatch,
    #[error("checkpoint metadata mismatch: {0}")]
    MetadataMismatch(String),
}

/// Identifies a model + KV layout configuration so stale/incompatible checkpoints are ignored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskModelFingerprint {
    pub model_id: String,
    pub kv_layout: String,
    pub num_layers: usize,
    pub layer_kinds: Vec<String>,
}

/// Per-layer byte slices inside the contiguous payload blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum DiskLayerMeta {
    Attention {
        is_paged: bool,
        context_length: u32,
        rope_position: u32,
        k_mean_ready: bool,
        paged_tpp: u32,
        paged_num_kv_heads: u32,
        paged_end_page: u32,
        k_codes_len: usize,
        v_codes_len: usize,
        k_scales_len: usize,
        v_scales_len: usize,
        bf16_sinks_len: usize,
        k_mean_len: usize,
        idx_unpooled_keys_len: usize,
        idx_unpooled_rope_len: usize,
        idx_block_codes_len: usize,
        idx_block_scales_len: usize,
    },
    Recurrent {
        conv_len: usize,
        ssm_len: usize,
    },
    Empty,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskNGramMeta {
    pub history: Vec<u32>,
    pub conv_bytes: Vec<u8>,
    pub is_empty: bool,
}

/// Optional serialized speculator (`DFlashState`) draft KV cache metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskSpeculatorMeta {
    pub context_length: u32,
    #[serde(default)]
    pub layer_kinds: Vec<String>,
    pub layers: Vec<DiskLayerMeta>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskCheckpointHeader {
    pub fingerprint: DiskModelFingerprint,
    pub token_len: u32,
    pub prefix_hash: u64,
    pub tokens: Vec<u64>,
    pub layers: Vec<DiskLayerMeta>,
    #[serde(default)]
    pub stream_ops: Vec<Option<DiskNGramMeta>>,
    #[serde(default)]
    pub speculator: Option<DiskSpeculatorMeta>,
}

/// Compute a collision-resistant 64-bit hash over an exact token sequence.
pub fn hash_tokens(tokens: &[u64]) -> u64 {
    let mut bytes = Vec::with_capacity(tokens.len() * 8);
    for &t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    xxhash_rust::xxh3::xxh3_64(&bytes)
}

fn payload_checksum(payload: &[u8]) -> [u8; 16] {
    xxhash_rust::xxh3::xxh3_128(payload).to_le_bytes()
}

/// Sets an explicit process-wide directory (e.g. from `--radix-cache-dir`), overriding env.
pub fn set_radix_cache_dir(dir: Option<PathBuf>) {
    let _ = EXPLICIT_DIR.set(dir);
}

/// Active persistent radix cache directory (`None` = disabled).
pub fn radix_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = EXPLICIT_DIR.get() {
        return dir.clone();
    }
    std::env::var(RADIX_CACHE_DIR_ENV)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Maximum disk cache size in bytes (env `UZU_RADIX_CACHE_MAX_GB`, default 8 GiB).
pub fn radix_cache_max_bytes() -> u64 {
    let gb = std::env::var(RADIX_CACHE_MAX_GB_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_RADIX_CACHE_MAX_GB);
    gb.saturating_mul(1024 * 1024 * 1024)
}

/// One-line description for startup logs.
pub fn describe_radix_cache_disk() -> String {
    match radix_cache_dir() {
        Some(dir) => format!(
            "disk radix cache: {} (max {} GiB, {RADIX_CACHE_DIR_ENV})",
            dir.display(),
            radix_cache_max_bytes() / (1024 * 1024 * 1024)
        ),
        None => format!("disk radix cache: off ({RADIX_CACHE_DIR_ENV})"),
    }
}

/// Atomically writes a versioned, BLAKE3-checksummed checkpoint file and enforces LRU byte cap.
pub fn write_checkpoint_atomic(
    dir: &Path,
    header: &DiskCheckpointHeader,
    payload: &[u8],
    max_bytes: u64,
) -> Result<PathBuf, DiskCacheError> {
    write_checkpoint_atomic_with_evictions(dir, header, payload, max_bytes).map(|(path, _)| path)
}

/// Atomically writes a checkpoint file and enforces LRU byte cap, returning `(path, evicted_paths)`.
pub fn write_checkpoint_atomic_with_evictions(
    dir: &Path,
    header: &DiskCheckpointHeader,
    payload: &[u8],
    max_bytes: u64,
) -> Result<(PathBuf, Vec<PathBuf>), DiskCacheError> {
    fs::create_dir_all(dir)?;
    let header_bytes = serde_json::to_vec(header)?;
    let header_len: u32 = header_bytes
        .len()
        .try_into()
        .map_err(|_| DiskCacheError::MetadataMismatch("header too large".into()))?;
    let payload_len = payload.len() as u64;
    let payload_hash = payload_checksum(payload);

    let seq = SAVE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".tmp-{}-{seq}.{FILE_EXT}", std::process::id()));
    let final_path = dir.join(format!("{:016x}-{}.{FILE_EXT}", header.prefix_hash, header.token_len));

    let result = (|| -> Result<(), DiskCacheError> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(MAGIC)?;
        file.write_all(&FORMAT_VERSION.to_le_bytes())?;
        file.write_all(&header_len.to_le_bytes())?;
        file.write_all(&payload_len.to_le_bytes())?;
        file.write_all(&payload_hash)?;
        file.write_all(&header_bytes)?;
        file.write_all(payload)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
        return Err(result.unwrap_err());
    }

    let evicted = evict_lru_to_budget_paths(dir, max_bytes, Some(&final_path)).map(|(_, paths)| paths).unwrap_or_default();
    Ok((final_path, evicted))
}

/// Reads and strictly validates a checkpoint file against magic, version, checksum, and `expected` fingerprint.
pub fn read_checkpoint(
    path: &Path,
    expected: &DiskModelFingerprint,
) -> Result<(DiskCheckpointHeader, Vec<u8>), DiskCacheError> {
    let mut file = File::open(path)?;
    let mut fixed = [0u8; FIXED_HEADER_BYTES];
    file.read_exact(&mut fixed).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            DiskCacheError::Truncated
        } else {
            DiskCacheError::Io(e)
        }
    })?;
    if &fixed[0..8] != MAGIC {
        return Err(DiskCacheError::BadFormat);
    }
    let version = u32::from_le_bytes(fixed[8..12].try_into().unwrap());
    if version != FORMAT_VERSION {
        return Err(DiskCacheError::BadFormat);
    }
    let header_len = u32::from_le_bytes(fixed[12..16].try_into().unwrap()) as usize;
    let payload_len = u64::from_le_bytes(fixed[16..24].try_into().unwrap()) as usize;
    let expected_hash = &fixed[24..40];

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            DiskCacheError::Truncated
        } else {
            DiskCacheError::Io(e)
        }
    })?;
    let header: DiskCheckpointHeader = serde_json::from_slice(&header_bytes)?;
    if &header.fingerprint != expected {
        return Err(DiskCacheError::MetadataMismatch(format!(
            "expected {:?}, found {:?}",
            expected, header.fingerprint
        )));
    }
    if header.tokens.len() != header.token_len as usize {
        return Err(DiskCacheError::MetadataMismatch("token_len does not match tokens slice".into()));
    }
    if hash_tokens(&header.tokens) != header.prefix_hash {
        return Err(DiskCacheError::MetadataMismatch("prefix_hash mismatch".into()));
    }

    let mut payload = vec![0u8; payload_len];
    file.read_exact(&mut payload).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            DiskCacheError::Truncated
        } else {
            DiskCacheError::Io(e)
        }
    })?;
    let actual_hash = payload_checksum(&payload);
    if &actual_hash != expected_hash {
        return Err(DiskCacheError::ChecksumMismatch);
    }
    Ok((header, payload))
}

/// Reads only the header of a checkpoint file without pulling the payload blob into RAM.
pub fn read_checkpoint_header(
    path: &Path,
    expected: &DiskModelFingerprint,
) -> Result<DiskCheckpointHeader, DiskCacheError> {
    let mut file = File::open(path)?;
    let mut fixed = [0u8; FIXED_HEADER_BYTES];
    file.read_exact(&mut fixed).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            DiskCacheError::Truncated
        } else {
            DiskCacheError::Io(e)
        }
    })?;
    if &fixed[0..8] != MAGIC || u32::from_le_bytes(fixed[8..12].try_into().unwrap()) != FORMAT_VERSION {
        return Err(DiskCacheError::BadFormat);
    }
    let header_len = u32::from_le_bytes(fixed[12..16].try_into().unwrap()) as usize;
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            DiskCacheError::Truncated
        } else {
            DiskCacheError::Io(e)
        }
    })?;
    let header: DiskCheckpointHeader = serde_json::from_slice(&header_bytes)?;
    if &header.fingerprint != expected {
        return Err(DiskCacheError::MetadataMismatch("fingerprint mismatch".into()));
    }
    if header.tokens.len() != header.token_len as usize || hash_tokens(&header.tokens) != header.prefix_hash {
        return Err(DiskCacheError::MetadataMismatch("token header mismatch".into()));
    }
    Ok(header)
}

/// Finds the longest exact-prefix-matching checkpoint file on disk for `target_tokens`.
/// Only considers files whose fingerprint matches `expected` and whose saved token sequence
/// is a strict prefix of (or strictly shorter than, for follow-up replay) `target_tokens`.
pub fn find_best_prefix_checkpoint(
    dir: &Path,
    expected: &DiskModelFingerprint,
    target_tokens: &[u64],
) -> Option<(PathBuf, u32)> {
    let entries = fs::read_dir(dir).ok()?;
    let mut best: Option<(PathBuf, u32)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some(FILE_EXT) {
            continue;
        }
        if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(".tmp-")) {
            continue;
        }
        let Ok(header) = read_checkpoint_header(&path, expected) else {
            continue;
        };
        let len = header.token_len as usize;
        if len == 0 || len > target_tokens.len() {
            continue;
        }
        if header.tokens.as_slice() != &target_tokens[..len] {
            continue;
        }
        if best.as_ref().is_none_or(|(_, best_len)| header.token_len > *best_len) {
            best = Some((path, header.token_len));
        }
    }
    best
}

/// Evicts oldest `.radx` files until total directory usage is `<= max_bytes`, returning the
/// removed paths so callers can keep an in-memory index in sync.
pub fn evict_lru_to_budget_paths(
    dir: &Path,
    max_bytes: u64,
    protect: Option<&Path>,
) -> io::Result<(u64, Vec<PathBuf>)> {
    let mut files: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total: u64 = 0;
    for entry in fs::read_dir(dir)?.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some(FILE_EXT) {
            continue;
        }
        if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(".tmp-")) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let len = meta.len();
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        total = total.saturating_add(len);
        files.push((path, len, mtime));
    }
    if total <= max_bytes {
        return Ok((0, Vec::new()));
    }
    files.sort_by_key(|(_, _, mtime)| *mtime);
    let mut freed = 0u64;
    let mut evicted = Vec::new();
    for (path, len, _) in files {
        if total <= max_bytes {
            break;
        }
        if protect.is_some_and(|p| p == path.as_path()) {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
            freed = freed.saturating_add(len);
            evicted.push(path);
        }
    }
    Ok((freed, evicted))
}

/// Evicts oldest `.radx` files until total directory usage is `<= max_bytes`.
pub fn evict_lru_to_budget(
    dir: &Path,
    max_bytes: u64,
    protect: Option<&Path>,
) -> io::Result<u64> {
    evict_lru_to_budget_paths(dir, max_bytes, protect).map(|(freed, _)| freed)
}

/// Parses the `token_len` encoded in a `<16-hex-hash>-<token_len>.radx` filename.
fn parse_radx_token_len(path: &Path) -> Option<u32> {
    if path.extension().and_then(|e| e.to_str()) != Some(FILE_EXT) {
        return None;
    }
    let stem = path.file_stem()?.to_str()?;
    if stem.starts_with(".tmp-") {
        return None;
    }
    let (_, len_str) = stem.rsplit_once('-')?;
    len_str.parse::<u32>().ok()
}

#[derive(Default)]
struct DiskIndex {
    /// Known `.radx` files mapped to their `token_len` (populated once from filenames at startup
    /// and updated in-place on save/eviction so hot turns never call `fs::read_dir`).
    files: std::collections::HashMap<PathBuf, u32>,
    max_token_len: u32,
}

impl DiskIndex {
    fn from_dir(dir: &Path) -> Self {
        let mut idx = Self::default();
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(len) = parse_radx_token_len(&path) {
                    idx.files.insert(path, len);
                    idx.max_token_len = idx.max_token_len.max(len);
                }
            }
        }
        idx
    }

    fn record_save(
        &mut self,
        path: PathBuf,
        token_len: u32,
    ) {
        self.files.insert(path, token_len);
        self.max_token_len = self.max_token_len.max(token_len);
    }

    fn record_evictions(
        &mut self,
        evicted: &[PathBuf],
    ) {
        if evicted.is_empty() {
            return;
        }
        let mut recompute = false;
        for path in evicted {
            if let Some(removed_len) = self.files.remove(path)
                && removed_len == self.max_token_len
            {
                recompute = true;
            }
        }
        if recompute {
            self.max_token_len = self.files.values().copied().max().unwrap_or(0);
        }
    }
}

enum DiskWriteJob {
    Save {
        header: DiskCheckpointHeader,
        payload: Vec<u8>,
    },
    Flush(mpsc::Sender<()>),
}

/// Background writer thread persisting checkpoint payloads off the decode hot path.
pub struct DiskCheckpointWriter {
    dir: PathBuf,
    max_bytes: u64,
    index: std::sync::Arc<parking_lot::Mutex<DiskIndex>>,
    tx: mpsc::Sender<DiskWriteJob>,
    handle: Option<JoinHandle<()>>,
}

impl DiskCheckpointWriter {
    pub fn new(
        dir: PathBuf,
        max_bytes: u64,
    ) -> Self {
        let index = std::sync::Arc::new(parking_lot::Mutex::new(DiskIndex::from_dir(&dir)));
        let worker_index = std::sync::Arc::clone(&index);
        let (tx, rx) = mpsc::channel::<DiskWriteJob>();
        let worker_dir = dir.clone();
        let handle = thread::Builder::new()
            .name("radix-disk-writer".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        DiskWriteJob::Save {
                            header,
                            payload,
                        } => {
                            let bytes = payload.len();
                            match write_checkpoint_atomic_with_evictions(&worker_dir, &header, &payload, max_bytes) {
                                Ok((path, evicted)) => {
                                    let mut idx = worker_index.lock();
                                    idx.record_save(path.clone(), header.token_len);
                                    idx.record_evictions(&evicted);
                                    drop(idx);
                                    eprintln!(
                                        "[radix-disk] saved {} tok ({:.1} MiB) -> {}",
                                        header.token_len,
                                        bytes as f64 / (1024.0 * 1024.0),
                                        path.display()
                                    );
                                },
                                Err(err) => eprintln!("[radix-disk] save failed: {err}"),
                            }
                        },
                        DiskWriteJob::Flush(done) => {
                            let _ = done.send(());
                        },
                    }
                }
            })
            .expect("spawn radix-disk-writer thread");
        Self {
            dir,
            max_bytes,
            index,
            tx,
            handle: Some(handle),
        }
    }

    /// Returns `true` if at least one known `.radx` file has `token_len > min_len`.
    /// Uses only the in-memory index (zero filesystem calls).
    pub fn has_strictly_longer_than(
        &self,
        min_len: usize,
    ) -> bool {
        (self.index.lock().max_token_len as usize) > min_len
    }

    /// Records a known saved checkpoint in the in-memory index (e.g. for synchronous tests).
    pub fn record_known_checkpoint(
        &self,
        path: PathBuf,
        token_len: u32,
    ) {
        self.index.lock().record_save(path, token_len);
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    pub fn enqueue(
        &self,
        header: DiskCheckpointHeader,
        payload: Vec<u8>,
    ) {
        let _ = self.tx.send(DiskWriteJob::Save {
            header,
            payload,
        });
    }

    pub fn flush(&self) {
        let (done_tx, done_rx) = mpsc::channel();
        if self.tx.send(DiskWriteJob::Flush(done_tx)).is_ok() {
            let _ = done_rx.recv();
        }
    }
}

impl Drop for DiskCheckpointWriter {
    fn drop(&mut self) {
        self.flush();
        drop(self.tx.clone());
        let _ = self.handle.take();
    }
}

#[cfg(test)]
mod tests {
    use uzu_engine_macros::uzu_test;

    use super::*;

    fn fp(layout: &str) -> DiskModelFingerprint {
        DiskModelFingerprint {
            model_id: "qwen4/35b-a3b-dflash2-nvfp4".into(),
            kv_layout: layout.into(),
            num_layers: 2,
            layer_kinds: vec!["attention:256".into(), "recurrent:1024:4096".into()],
        }
    }

    fn make_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "uzu-radix-disk-{label}-{}-{}",
            std::process::id(),
            SAVE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[uzu_test]
    fn round_trip_save_and_reload() {
        let dir = make_temp_dir("roundtrip");
        let tokens = vec![10u64, 20, 30, 40];
        let header = DiskCheckpointHeader {
            fingerprint: fp("int8_wht"),
            token_len: tokens.len() as u32,
            prefix_hash: hash_tokens(&tokens),
            tokens: tokens.clone(),
            layers: vec![DiskLayerMeta::Recurrent {
                conv_len: 4,
                ssm_len: 4,
            }],
            stream_ops: vec![],
            speculator: None,
        };
        let payload = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let path = write_checkpoint_atomic(&dir, &header, &payload, 1024 * 1024).expect("write");
        let (got_hdr, got_payload) = read_checkpoint(&path, &fp("int8_wht")).expect("read");
        assert_eq!(got_hdr, header);
        assert_eq!(got_payload, payload);

        let best = find_best_prefix_checkpoint(&dir, &fp("int8_wht"), &[10, 20, 30, 40, 50]);
        assert_eq!(best, Some((path, 4)));
        assert!(find_best_prefix_checkpoint(&dir, &fp("int8_wht"), &[10, 20, 99]).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[uzu_test]
    fn rejects_corrupt_payload_and_layout_mismatch() {
        let dir = make_temp_dir("corrupt");
        let tokens = vec![1u64, 2, 3];
        let header = DiskCheckpointHeader {
            fingerprint: fp("int8_wht"),
            token_len: 3,
            prefix_hash: hash_tokens(&tokens),
            tokens,
            layers: vec![],
            stream_ops: vec![],
            speculator: None,
        };
        let path = write_checkpoint_atomic(&dir, &header, &[9, 8, 7, 6], 1024 * 1024).expect("write");

        // Layout mismatch rejected cleanly.
        assert!(matches!(
            read_checkpoint(&path, &fp("paged_bf16")),
            Err(DiskCacheError::MetadataMismatch(_))
        ));

        // Flip one payload byte -> checksum mismatch.
        let mut bytes = fs::read(&path).expect("read raw");
        *bytes.last_mut().unwrap() ^= 0xFF;
        fs::write(&path, &bytes).expect("write corrupt");
        assert!(matches!(read_checkpoint(&path, &fp("int8_wht")), Err(DiskCacheError::ChecksumMismatch)));
        let _ = fs::remove_dir_all(&dir);
    }

    #[uzu_test]
    fn lru_eviction_enforces_budget() {
        let dir = make_temp_dir("lru");
        let make = |tok: u64, payload_len: usize| {
            let tokens = vec![tok];
            let header = DiskCheckpointHeader {
                fingerprint: fp("int8_wht"),
                token_len: 1,
                prefix_hash: hash_tokens(&tokens),
                tokens,
                layers: vec![],
                stream_ops: vec![],
                speculator: None,
            };
            (header, vec![0xABu8; payload_len])
        };
        let (h1, p1) = make(1, 4096);
        let path1 = write_checkpoint_atomic(&dir, &h1, &p1, 100_000).expect("w1");
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (h2, p2) = make(2, 4096);
        let path2 = write_checkpoint_atomic(&dir, &h2, &p2, 5000).expect("w2");
        assert!(!path1.exists(), "oldest checkpoint should be evicted");
        assert!(path2.exists(), "newest checkpoint should be protected");
        let _ = fs::remove_dir_all(&dir);
    }

    #[uzu_test]
    fn speculator_round_trip_and_legacy_header_fallback() {
        let dir = make_temp_dir("speculator");
        let tokens = vec![11u64, 22, 33, 44];
        let prefix_hash = hash_tokens(&tokens);
        let spec = DiskSpeculatorMeta {
            context_length: 4,
            layer_kinds: vec!["dense:2:128:32:0".into()],
            layers: vec![DiskLayerMeta::Attention {
                is_paged: false,
                context_length: 4,
                rope_position: 4,
                k_mean_ready: false,
                paged_tpp: 0,
                paged_num_kv_heads: 0,
                paged_end_page: 0,
                k_codes_len: 4,
                v_codes_len: 4,
                k_scales_len: 0,
                v_scales_len: 0,
                bf16_sinks_len: 0,
                k_mean_len: 0,
                idx_unpooled_keys_len: 0,
                idx_unpooled_rope_len: 0,
                idx_block_codes_len: 0,
                idx_block_scales_len: 0,
            }],
        };
        let header = DiskCheckpointHeader {
            fingerprint: fp("int8_wht"),
            token_len: 4,
            prefix_hash,
            tokens: tokens.clone(),
            layers: vec![DiskLayerMeta::Recurrent {
                conv_len: 2,
                ssm_len: 2,
            }],
            stream_ops: vec![],
            speculator: Some(spec.clone()),
        };
        let payload = vec![1u8, 2, 3, 4, 10, 11, 12, 13, 20, 21, 22, 23];
        let path = write_checkpoint_atomic(&dir, &header, &payload, 1024 * 1024).expect("write");
        let (got_hdr, got_payload) = read_checkpoint(&path, &fp("int8_wht")).expect("read");
        assert_eq!(got_hdr.speculator, Some(spec));
        assert_eq!(got_payload, payload);

        // Simulate a legacy Phase 2B `.radx` file whose JSON omits `speculator`.
        let legacy_json = serde_json::json!({
            "fingerprint": fp("int8_wht"),
            "token_len": 4u32,
            "prefix_hash": prefix_hash,
            "tokens": tokens,
            "layers": [],
            "stream_ops": [],
        });
        let hdr_bytes = serde_json::to_vec(&legacy_json).expect("legacy json");
        let legacy_payload = [7u8, 8, 9, 10];
        let legacy_path = dir.join("legacy.radx");
        let mut raw = Vec::new();
        raw.extend_from_slice(MAGIC);
        raw.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        raw.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(legacy_payload.len() as u64).to_le_bytes());
        raw.extend_from_slice(&payload_checksum(&legacy_payload));
        raw.extend_from_slice(&hdr_bytes);
        raw.extend_from_slice(&legacy_payload);
        fs::write(&legacy_path, &raw).expect("write legacy");
        let (legacy_hdr, got_legacy_payload) = read_checkpoint(&legacy_path, &fp("int8_wht")).expect("read legacy");
        assert_eq!(legacy_hdr.speculator, None);
        assert_eq!(got_legacy_payload, legacy_payload);
        let _ = fs::remove_dir_all(&dir);
    }
}
