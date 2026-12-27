use std::io;
#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

#[cfg(not(target_arch = "wasm32"))]
use parking_lot::Mutex;
use thiserror::Error;

#[cfg(not(target_arch = "wasm32"))]
#[allow(unused_imports)]
pub use crate::safetensors_ollama::{PleLookupStats, ple_lookup_stats_take};
#[cfg(all(not(target_arch = "wasm32"), unix))]
use crate::utils::file::MmapRegion;
use crate::{
    backends::Backend,
    safetensors::{ParameterLoaderError, ParameterTree},
};
#[cfg(not(target_arch = "wasm32"))]
use crate::{
    data_type::DataType,
    engine::{
        governor::{MemoryGovernor, ModelRole},
        ple_lookup_config::ple_fast_lookup_enabled,
    },
    safetensors_ollama::{OllamaShardedPleTable, ple_lookup_stats_record},
    utils::file::{self, ReadTarget, open_random_access},
};

/// Default DRAM capacity for the PLE / N-gram hot-row LRU cache (256 MiB).
pub const DEFAULT_HOT_ROW_CACHE_BYTES: usize = 256 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const PLE_CACHE_MODEL_ID: &str = "ple-hot-row-lru";

/// Environment variable selecting PLE / disk-table backing mode: `pread` (default) or `mmap`.
pub const PLE_BACKING_ENV: &str = "UZU_PLE_BACKING";

/// Backing I/O strategy for [`EmbeddingTableDisk`] and sharded PLE lookups.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskBackingMode {
    /// Random-access `pread` (`F_NOCACHE`, `F_RDAHEAD=0` on Apple Silicon) via the P-core I/O pool.
    Pread,
    /// `mmap(..., PROT_READ | MAP_PRIVATE)` + `madvise(MADV_RANDOM)` (falls back to `Pread` on non-Unix).
    Mmap,
}

impl Default for DiskBackingMode {
    fn default() -> Self {
        Self::Pread
    }
}

/// Pure parser over `UZU_PLE_BACKING` (`None`/blank -> `Pread` silently; invalid -> `Pread` with warning).
pub fn parse_ple_backing(raw: Option<&str>) -> (DiskBackingMode, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (DiskBackingMode::Pread, warnings);
    };
    let mode = if raw.eq_ignore_ascii_case("pread") {
        DiskBackingMode::Pread
    } else if raw.eq_ignore_ascii_case("mmap") {
        DiskBackingMode::Mmap
    } else {
        warnings.push(format!(
            "[ple-backing] ignoring invalid {PLE_BACKING_ENV}={raw:?} (expected pread|mmap); using pread"
        ));
        DiskBackingMode::Pread
    };
    (mode, warnings)
}

// 0 = unset, 1 = pread, 2 = mmap.
#[cfg(not(target_arch = "wasm32"))]
static PLE_BACKING_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets the process-wide PLE backing mode, overriding `UZU_PLE_BACKING`.
#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
pub fn set_ple_backing_mode(mode: DiskBackingMode) {
    let encoded = match mode {
        DiskBackingMode::Pread => 1,
        DiskBackingMode::Mmap => 2,
    };
    PLE_BACKING_STATE.store(encoded, Ordering::SeqCst);
}

/// Effective PLE backing mode. Read once from `UZU_PLE_BACKING` unless overridden via [`set_ple_backing_mode`].
#[cfg(not(target_arch = "wasm32"))]
pub fn ple_backing_mode() -> DiskBackingMode {
    match PLE_BACKING_STATE.load(Ordering::SeqCst) {
        1 => return DiskBackingMode::Pread,
        2 => return DiskBackingMode::Mmap,
        _ => {},
    }
    let (mode, warnings) = parse_ple_backing(std::env::var(PLE_BACKING_ENV).ok().as_deref());
    let wanted = match mode {
        DiskBackingMode::Pread => 1,
        DiskBackingMode::Mmap => 2,
    };
    match PLE_BACKING_STATE.compare_exchange(0, wanted, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => {
            for warning in warnings {
                eprintln!("{warning}");
            }
            mode
        },
        Err(2) => DiskBackingMode::Mmap,
        Err(_) => DiskBackingMode::Pread,
    }
}

/// Telemetry snapshot for [`HotRowLruCache`].
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PleCacheStats {
    pub resident_bytes: usize,
    pub max_bytes: usize,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

#[cfg(not(target_arch = "wasm32"))]
struct LruSlot {
    key: (u64, u64),
    value: Arc<[u8]>,
    prev: Option<usize>,
    next: Option<usize>,
    occupied: bool,
}

#[cfg(not(target_arch = "wasm32"))]
struct LruInner {
    map: HashMap<(u64, u64), usize>,
    slots: Vec<LruSlot>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    resident_bytes: usize,
    max_bytes: usize,
    governor_reserved_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl LruInner {
    fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            slots: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
            resident_bytes: 0,
            max_bytes,
            governor_reserved_bytes: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn detach(
        &mut self,
        idx: usize,
    ) {
        let prev = self.slots[idx].prev;
        let next = self.slots[idx].next;
        match prev {
            Some(p) => self.slots[p].next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.slots[n].prev = prev,
            None => self.tail = prev,
        }
        self.slots[idx].prev = None;
        self.slots[idx].next = None;
    }

    fn push_front(
        &mut self,
        idx: usize,
    ) {
        self.slots[idx].prev = None;
        self.slots[idx].next = self.head;
        match self.head {
            Some(old_head) => self.slots[old_head].prev = Some(idx),
            None => self.tail = Some(idx),
        }
        self.head = Some(idx);
    }

    fn evict_tail(&mut self) -> Option<usize> {
        let tail_idx = self.tail?;
        self.detach(tail_idx);
        let slot = &mut self.slots[tail_idx];
        slot.occupied = false;
        let freed = slot.value.len();
        slot.value = Arc::from([]);
        let key = slot.key;
        self.map.remove(&key);
        self.resident_bytes = self.resident_bytes.saturating_sub(freed);
        self.evictions += 1;
        self.free.push(tail_idx);
        Some(freed)
    }

    fn get(
        &mut self,
        key: (u64, u64),
    ) -> Option<Arc<[u8]>> {
        if self.max_bytes == 0 {
            self.misses += 1;
            return None;
        }
        let Some(&idx) = self.map.get(&key) else {
            self.misses += 1;
            return None;
        };
        self.detach(idx);
        self.push_front(idx);
        self.hits += 1;
        Some(self.slots[idx].value.clone())
    }

    fn insert(
        &mut self,
        key: (u64, u64),
        bytes: &[u8],
    ) {
        let row_len = bytes.len();
        if self.max_bytes == 0 || row_len == 0 || row_len > self.max_bytes {
            return;
        }
        if let Some(&existing_idx) = self.map.get(&key) {
            let old_len = self.slots[existing_idx].value.len();
            self.slots[existing_idx].value = Arc::from(bytes);
            self.resident_bytes = self.resident_bytes.saturating_sub(old_len).saturating_add(row_len);
            self.detach(existing_idx);
            self.push_front(existing_idx);
            while self.resident_bytes > self.max_bytes {
                if self.evict_tail().is_none() {
                    break;
                }
            }
            return;
        }

        while self.resident_bytes.saturating_add(row_len) > self.max_bytes {
            if self.evict_tail().is_none() {
                break;
            }
        }

        let value: Arc<[u8]> = Arc::from(bytes);
        let idx = if let Some(reused) = self.free.pop() {
            self.slots[reused] = LruSlot {
                key,
                value,
                prev: None,
                next: None,
                occupied: true,
            };
            reused
        } else {
            let next_idx = self.slots.len();
            self.slots.push(LruSlot {
                key,
                value,
                prev: None,
                next: None,
                occupied: true,
            });
            next_idx
        };
        self.map.insert(key, idx);
        self.resident_bytes = self.resident_bytes.saturating_add(row_len);
        self.push_front(idx);
    }
}

/// Bounded O(1) DRAM LRU cache for hot PLE / N-gram rows (default 256 MiB).
#[cfg(not(target_arch = "wasm32"))]
pub struct HotRowLruCache {
    inner: Mutex<LruInner>,
    governor: Option<Arc<MemoryGovernor>>,
    // Cached hit/miss atomics mirror `inner` for lock-free inspection if desired.
    hit_counter: AtomicU64,
    miss_counter: AtomicU64,
}

#[cfg(not(target_arch = "wasm32"))]
impl HotRowLruCache {
    /// Creates an LRU row cache capped at `max_bytes` with optional [`MemoryGovernor`] tracking.
    pub fn new(
        max_bytes: usize,
        governor: Option<Arc<MemoryGovernor>>,
    ) -> Self {
        Self {
            inner: Mutex::new(LruInner::new(max_bytes)),
            governor,
            hit_counter: AtomicU64::new(0),
            miss_counter: AtomicU64::new(0),
        }
    }

    pub fn get(
        &self,
        key: (u64, u64),
    ) -> Option<Arc<[u8]>> {
        let res = self.inner.lock().get(key);
        if res.is_some() {
            self.hit_counter.fetch_add(1, Ordering::Relaxed);
        } else {
            self.miss_counter.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    pub fn insert(
        &self,
        key: (u64, u64),
        bytes: &[u8],
    ) {
        let mut inner = self.inner.lock();
        if let Some(governor) = &self.governor {
            let projected_resident = inner.resident_bytes.saturating_add(bytes.len()).min(inner.max_bytes);
            if projected_resident > inner.governor_reserved_bytes {
                let delta = projected_resident - inner.governor_reserved_bytes;
                let reservation = match governor.try_reserve(PLE_CACHE_MODEL_ID, ModelRole::PleCache, delta) {
                    Ok(reservation) => reservation,
                    Err(_) => {
                        // Pressure above wired cap: skip growing DRAM cache rather than risking swap.
                        return;
                    },
                };
                inner.governor_reserved_bytes = projected_resident;
                reservation.commit();
            }
        }
        inner.insert(key, bytes);
        if let Some(governor) = &self.governor
            && inner.governor_reserved_bytes > inner.resident_bytes
        {
            let excess = inner.governor_reserved_bytes - inner.resident_bytes;
            governor.release(PLE_CACHE_MODEL_ID, ModelRole::PleCache, excess);
            inner.governor_reserved_bytes = inner.resident_bytes;
        }
    }

    #[allow(dead_code)]
    pub fn stats(&self) -> PleCacheStats {
        let inner = self.inner.lock();
        PleCacheStats {
            resident_bytes: inner.resident_bytes,
            max_bytes: inner.max_bytes,
            entries: inner.map.len(),
            hits: inner.hits,
            misses: inner.misses,
            evictions: inner.evictions,
        }
    }

    #[allow(dead_code)]
    pub fn clear(&self) {
        let mut inner = self.inner.lock();
        inner.map.clear();
        inner.slots.clear();
        inner.free.clear();
        inner.head = None;
        inner.tail = None;
        inner.resident_bytes = 0;
        if let Some(governor) = &self.governor
            && inner.governor_reserved_bytes > 0
        {
            governor.release(PLE_CACHE_MODEL_ID, ModelRole::PleCache, inner.governor_reserved_bytes);
            inner.governor_reserved_bytes = 0;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for HotRowLruCache {
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        if let Some(governor) = &self.governor
            && inner.governor_reserved_bytes > 0
        {
            governor.release(PLE_CACHE_MODEL_ID, ModelRole::PleCache, inner.governor_reserved_bytes);
            inner.governor_reserved_bytes = 0;
        }
    }
}

/// Like [`EmbeddingTable`](super::embedding_table::EmbeddingTable), but stored on disk (used for ngram embeddings).
#[cfg(not(target_arch = "wasm32"))]
pub struct EmbeddingTableDisk {
    file: Option<Arc<std::fs::File>>,
    file_id: u64,
    #[cfg(unix)]
    mmap: Option<Arc<MmapRegion>>,
    sharded_ple: Option<Arc<OllamaShardedPleTable>>,
    hot_cache: Arc<HotRowLruCache>,
    range: std::range::Range<u64>,
    num_rows: u32,
    row_size: usize,
}

// Uninhabited type on wasm
#[cfg(target_arch = "wasm32")]
pub enum EmbeddingTableDisk {}

#[cfg(not(target_arch = "wasm32"))]
static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(1);

pub struct SharedFiles {
    #[cfg(not(target_arch = "wasm32"))]
    files: HashMap<PathBuf, (u64, Arc<std::fs::File>)>,
    #[cfg(not(target_arch = "wasm32"))]
    backing_mode: DiskBackingMode,
    #[cfg(not(target_arch = "wasm32"))]
    hot_cache: Arc<HotRowLruCache>,
}

impl Default for SharedFiles {
    fn default() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::with_config(ple_backing_mode(), DEFAULT_HOT_ROW_CACHE_BYTES, None)
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self {}
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl SharedFiles {
    /// Creates a [`SharedFiles`] handle registry with explicit backing I/O mode,
    /// DRAM hot-row cache budget, and optional [`MemoryGovernor`] tracking.
    pub fn with_config(
        backing_mode: DiskBackingMode,
        hot_cache_bytes: usize,
        governor: Option<Arc<MemoryGovernor>>,
    ) -> Self {
        Self {
            files: HashMap::new(),
            backing_mode,
            hot_cache: Arc::new(HotRowLruCache::new(hot_cache_bytes, governor)),
        }
    }

    /// Returns the shared hot-row LRU cache used by tables loaded via this registry.
    #[allow(dead_code)]
    pub fn hot_cache(&self) -> &Arc<HotRowLruCache> {
        &self.hot_cache
    }

    fn open(
        &mut self,
        path: &Path,
    ) -> io::Result<(u64, Arc<std::fs::File>)> {
        if let Some((file_id, file)) = self.files.get(path) {
            return Ok((*file_id, file.clone()));
        }
        let file = Arc::new(open_random_access(path)?);
        let file_id = NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed);
        self.files.insert(path.to_path_buf(), (file_id, file.clone()));
        Ok((file_id, file))
    }
}

#[derive(Debug, Error)]
pub enum EmbeddingTableDiskError<B: Backend> {
    #[error("On-disk embedding tables are not supported on this platform")]
    UnsupportedPlatform,
    #[error("ParameterLoader error: {0}")]
    ParameterLoaderError(#[from] ParameterLoaderError<B>),
    #[error("Failed to open table: {0}")]
    Open(#[source] io::Error),
}

#[cfg(target_arch = "wasm32")]
impl EmbeddingTableDisk {
    pub async fn load<B: Backend>(
        _: u32,
        _: usize,
        _: &ParameterTree<'_, B>,
        _: &mut SharedFiles,
    ) -> Result<Self, EmbeddingTableDiskError<B>> {
        Err(EmbeddingTableDiskError::UnsupportedPlatform)
    }

    #[allow(dead_code)]
    pub(crate) fn clear_ple_row_caches(&self) {
        match *self {}
    }
}

#[cfg(target_arch = "wasm32")]
pub struct PendingLookup<'a>(std::marker::PhantomData<&'a EmbeddingTableDisk>);

#[cfg(target_arch = "wasm32")]
pub fn start_lookup<'a>(
    lookups: &[(&'a EmbeddingTableDisk, impl AsRef<[u32]>)],
    _: Option<PendingLookup<'a>>,
) -> PendingLookup<'a> {
    match lookups.first() {
        None => PendingLookup(std::marker::PhantomData),
        Some((table, _)) => match **table {},
    }
}

#[cfg(target_arch = "wasm32")]
impl PendingLookup<'_> {
    pub fn finish(self) -> io::Result<Vec<Vec<u8>>> {
        Ok(Vec::new())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl EmbeddingTableDisk {
    pub async fn load<B: Backend>(
        num_rows: u32,
        row_size: usize,
        tree: &ParameterTree<'_, B>,
        files: &mut SharedFiles,
    ) -> Result<Self, EmbeddingTableDiskError<B>> {
        let row_size_u32 = u32::try_from(row_size).map_err(|_| {
            EmbeddingTableDiskError::Open(io::Error::new(io::ErrorKind::InvalidInput, "row size does not fit in u32"))
        })?;
        if let Some(sharded_ple) = tree.claim_sharded_ple("records", &[num_rows, row_size_u32], DataType::U8)? {
            let file_id = NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed);
            return Ok(Self {
                file: None,
                file_id,
                #[cfg(unix)]
                mmap: None,
                hot_cache: sharded_ple.hot_cache().clone(),
                sharded_ple: Some(sharded_ple),
                range: (0..0).into(),
                num_rows,
                row_size,
            });
        }
        let region = tree.claim("records", &[num_rows, row_size_u32], DataType::U8)?;
        let (file_id, file) = files.open(&region.path).map_err(EmbeddingTableDiskError::Open)?;
        #[cfg(unix)]
        let mmap = if files.backing_mode == DiskBackingMode::Mmap {
            let map_len = usize::try_from(region.range.end.saturating_sub(region.range.start))
                .ok()
                .filter(|&len| len == num_rows as usize * row_size);
            match map_len {
                Some(len) => MmapRegion::map_random_access(&file, region.range.start, len).ok().map(Arc::new),
                None => None,
            }
        } else {
            None
        };
        Ok(Self {
            file: Some(file),
            file_id,
            #[cfg(unix)]
            mmap,
            sharded_ple: None,
            hot_cache: files.hot_cache.clone(),
            range: region.range,
            num_rows,
            row_size,
        })
    }

    #[allow(dead_code)]
    pub fn hot_cache(&self) -> &Arc<HotRowLruCache> {
        &self.hot_cache
    }

    /// Test-facing: empties the in-process row caches of a sharded PLE table (no-op for other tables).
    #[allow(dead_code)]
    pub(crate) fn clear_ple_row_caches(&self) {
        if let Some(ple) = &self.sharded_ple {
            ple.clear_row_caches();
        }
    }

    #[allow(dead_code)]
    pub fn is_mmap_backed(&self) -> bool {
        #[cfg(unix)]
        {
            self.mmap.is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// File offset of row `id`, or `None` when `id` is outside the table.
    fn offset(
        &self,
        id: u32,
    ) -> Option<u64> {
        if id >= self.num_rows {
            return None;
        }
        let row_offset = (id as u64).checked_mul(self.row_size as u64)?;
        self.range.start.checked_add(row_offset)
    }
}

/// Reads only the rows `ahead` doesn't already cover and aren't in the hot-row LRU cache.
#[cfg(not(target_arch = "wasm32"))]
pub fn start_lookup<'a>(
    query: &[(&'a EmbeddingTableDisk, impl AsRef<[u32]>)],
    ahead: Option<PendingLookup<'a>>,
) -> PendingLookup<'a> {
    let PendingLookup {
        mut unique_index,
        mut slots,
        mut pending_count,
        mut miss_targets,
        mut reads,
        ..
    } = ahead.unwrap_or_default();
    let mut new_reads = Vec::new();
    let fast_ple = ple_fast_lookup_enabled();
    let mut ple_stats = PleLookupStats::default();
    let mut touched_ple = false;
    let tables = query
        .iter()
        .map(|(table, ids)| {
            // Fast path: sharded-PLE (slot, id) pairs resolved together after the id loop.
            let mut ple_batch: Vec<(usize, u32)> = Vec::new();
            let unique_indices = ids
                .as_ref()
                .iter()
                .map(|&id| {
                    if table.sharded_ple.is_some() {
                        touched_ple = true;
                        ple_stats.ids += 1;
                    }
                    let Some(file_offset) = table.offset(id) else {
                        // Reported from `finish()`; an out-of-range id must not read (or panic).
                        let slot_idx = slots.len();
                        slots.push(UniqueSlot::Error(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("n-gram id {id} out of range for a table with {} rows", table.num_rows),
                        )));
                        return slot_idx;
                    };
                    let cache_key = (table.file_id, file_offset);
                    if let Some(&existing) = unique_index.get(&cache_key) {
                        return existing;
                    }
                    let slot_idx = slots.len();
                    unique_index.insert(cache_key, slot_idx);
                    if let Some(ple) = &table.sharded_ple {
                        ple_stats.unique += 1;
                        if fast_ple {
                            // Placeholder, replaced once the batch below resolves.
                            slots.push(UniqueSlot::Pending(usize::MAX));
                            ple_batch.push((slot_idx, id));
                        } else {
                            let wall = Instant::now();
                            let mut row_bytes = vec![0u8; table.row_size];
                            match ple.lookup_global_bf16_row_stats(id, table.row_size / 2, &mut row_bytes) {
                                Err(err) => slots.push(UniqueSlot::Error(err)),
                                Ok(row_stats) => {
                                    ple_stats.accumulate(&row_stats);
                                    slots.push(UniqueSlot::Cached(Arc::from(row_bytes)));
                                },
                            }
                            ple_stats.wall_ns += wall.elapsed().as_nanos() as u64;
                        }
                    } else if let Some(cached) = table.hot_cache.get(cache_key) {
                        slots.push(UniqueSlot::Cached(cached));
                    } else {
                        let miss_idx = pending_count + new_reads.len();
                        slots.push(UniqueSlot::Pending(miss_idx));
                        let (target, read_offset) = {
                            let file = table.file.as_ref().expect("file handle required when not sharded PLE");
                            #[cfg(unix)]
                            if let Some(mmap) = &table.mmap {
                                (ReadTarget::Mmap(mmap.clone()), id as u64 * table.row_size as u64)
                            } else {
                                (ReadTarget::File(file.clone()), file_offset)
                            }
                            #[cfg(not(unix))]
                            {
                                (ReadTarget::File(file.clone()), file_offset)
                            }
                        };
                        new_reads.push((target, read_offset, vec![0u8; table.row_size]));
                        miss_targets.push((table.hot_cache.clone(), cache_key));
                    }
                    slot_idx
                })
                .collect();
            if let (true, Some(ple)) = (!ple_batch.is_empty(), &table.sharded_ple) {
                let rows: Vec<u32> = ple_batch.iter().map(|&(_, id)| id).collect();
                let (results, batch_stats) = ple.lookup_global_bf16_rows_fast(&rows, table.row_size / 2);
                ple_stats.accumulate(&batch_stats);
                for ((slot_idx, _), result) in ple_batch.into_iter().zip(results) {
                    slots[slot_idx] = match result {
                        Ok(bytes) => UniqueSlot::Cached(bytes),
                        Err(err) => UniqueSlot::Error(err),
                    };
                }
            }
            TableLookup {
                table,
                unique_indices,
            }
        })
        .collect();
    if touched_ple {
        ple_stats.calls = 1;
        ple_lookup_stats_record(&ple_stats);
    }
    if !new_reads.is_empty() {
        pending_count += new_reads.len();
        reads.push(file::start_read_targets_at(new_reads));
    }
    PendingLookup {
        tables,
        unique_index,
        slots,
        pending_count,
        miss_targets,
        reads,
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum UniqueSlot {
    Cached(Arc<[u8]>),
    Pending(usize),
    Error(io::Error),
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct PendingLookup<'a> {
    tables: Vec<TableLookup<'a>>,
    /// (file_id, file_offset) -> slot index in `slots`.
    unique_index: HashMap<(u64, u64), usize>,
    slots: Vec<UniqueSlot>,
    pending_count: usize,
    miss_targets: Vec<(Arc<HotRowLruCache>, (u64, u64))>,
    reads: Vec<file::PendingRead>,
}

#[cfg(not(target_arch = "wasm32"))]
struct TableLookup<'a> {
    table: &'a EmbeddingTableDisk,
    /// Each id's slot index in `PendingLookup::slots`.
    unique_indices: Vec<usize>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PendingLookup<'_> {
    /// Returns each table's rows in id order.
    pub fn finish(self) -> io::Result<Vec<Vec<u8>>> {
        let mut fetched_rows = Vec::with_capacity(self.pending_count);
        for read in self.reads {
            fetched_rows.extend(read.wait()?);
        }
        for ((cache, key), row_bytes) in self.miss_targets.into_iter().zip(&fetched_rows) {
            cache.insert(key, row_bytes);
        }
        let mut outputs = Vec::with_capacity(self.tables.len());
        for lookup in self.tables {
            let mut rows = Vec::with_capacity(lookup.unique_indices.len() * lookup.table.row_size);
            for &slot_idx in &lookup.unique_indices {
                match &self.slots[slot_idx] {
                    UniqueSlot::Cached(bytes) => rows.extend_from_slice(bytes),
                    UniqueSlot::Pending(miss_idx) => rows.extend_from_slice(&fetched_rows[*miss_idx]),
                    UniqueSlot::Error(err) => return Err(io::Error::new(err.kind(), err.to_string())),
                }
            }
            outputs.push(rows);
        }
        Ok(outputs)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/encodable_block/embedding_table_disk_test.rs"]
mod tests;
