use std::{
    collections::VecDeque,
    io, mem,
    path::Path,
    sync::{
        Arc, Once, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

pub use async_fs::read;
use futures::io::{AsyncReadExt, AsyncSeekExt, SeekFrom};
use parking_lot::{Condvar, Mutex};

pub struct File(futures::lock::Mutex<async_fs::File>);

impl File {
    pub async fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        Ok(Self(futures::lock::Mutex::new(async_fs::File::open(path).await?)))
    }

    /// Current length of the file in bytes.
    pub async fn len(&self) -> io::Result<u64> {
        let file = self.0.lock().await;
        Ok(file.metadata().await?.len())
    }

    pub async fn read_exact_at(
        &self,
        buffer: &mut [u8],
        offset: u64,
    ) -> io::Result<()> {
        let mut file = self.0.lock().await;
        file.seek(SeekFrom::Start(offset)).await?;
        file.read_exact(buffer).await
    }
}

/// Promotes the current thread to high-priority interactive P-core scheduling on Apple Silicon.
pub fn promote_current_thread_to_p_core_qos() {
    #[cfg(target_vendor = "apple")]
    unsafe {
        let _ = libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0);
    }
}

/// Read-only `mmap(..., MADV_RANDOM)` region backed by a file descriptor.
#[cfg(unix)]
pub struct MmapRegion {
    base: *mut libc::c_void,
    map_len: usize,
    head_pad: usize,
    len: usize,
}

#[cfg(unix)]
// SAFETY: `MmapRegion` holds an immutable `PROT_READ` private mapping for its lifetime
// and is unmapped only in `Drop`.
unsafe impl Send for MmapRegion {}
#[cfg(unix)]
unsafe impl Sync for MmapRegion {}

#[cfg(unix)]
impl MmapRegion {
    /// Maps `[offset .. offset + len]` read-only with `MADV_RANDOM`.
    pub fn map_random_access(
        file: &std::fs::File,
        offset: u64,
        len: usize,
    ) -> io::Result<Self> {
        use std::os::fd::AsRawFd;

        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "mmap offset overflow"))?;
        let file_len = file.metadata()?.len();
        if end > file_len {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        if len == 0 {
            return Ok(Self {
                base: std::ptr::null_mut(),
                map_len: 0,
                head_pad: 0,
                len: 0,
            });
        }

        let page_size_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = if page_size_raw > 0 {
            page_size_raw as u64
        } else {
            4096
        };
        let aligned_offset = (offset / page_size) * page_size;
        let head_pad = (offset - aligned_offset) as usize;
        let map_len = len
            .checked_add(head_pad)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "mmap length overflow"))?;
        let libc_offset = libc::off_t::try_from(aligned_offset)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "mmap offset out of off_t range"))?;

        let ptr = unsafe {
            libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), libc_offset)
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        unsafe {
            let _ = libc::madvise(ptr, map_len, libc::MADV_RANDOM);
        }
        Ok(Self {
            base: ptr,
            map_len,
            head_pad,
            len,
        })
    }

    /// Returns the mapped byte slice for this region.
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `[head_pad .. head_pad + len]` lies within `[0 .. map_len]` and was bounds-checked against `file.metadata()?.len()`.
            unsafe { std::slice::from_raw_parts((self.base as *const u8).add(self.head_pad), self.len) }
        }
    }

    /// Mapped length in bytes, including the page-alignment pad before the requested offset.
    pub fn mapped_len(&self) -> usize {
        self.map_len
    }

    /// Reads the whole mapping into the OS page cache and returns the bytes covered (the mapped length).
    ///
    /// The mapping is switched to `MADV_NORMAL` (so faults use the kernel's clustered read-in instead of one page at a
    /// time), asked to read ahead with `MADV_WILLNEED`, one byte per page is read, and `MADV_RANDOM` (how
    /// [`Self::map_random_access`] maps) is restored. Not `MADV_SEQUENTIAL`: that lets the kernel drop pages behind
    /// the reader early, which defeats the purpose. Only reads: the mapped bytes are unchanged. Advice errors are
    /// ignored (it is advisory).
    pub fn prewarm(&self) -> usize {
        if self.map_len == 0 || self.base.is_null() {
            return 0;
        }
        let page_size_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = if page_size_raw > 0 {
            page_size_raw as usize
        } else {
            4096
        };
        unsafe {
            let _ = libc::madvise(self.base, self.map_len, libc::MADV_NORMAL);
            let _ = libc::madvise(self.base, self.map_len, libc::MADV_WILLNEED);
        }
        let base = self.base as *const u8;
        let mut checksum = 0u8;
        let mut offset = 0usize;
        while offset < self.map_len {
            // SAFETY: `offset < map_len`, and `[base .. base + map_len]` is a live `PROT_READ` mapping.
            checksum = checksum.wrapping_add(unsafe { std::ptr::read_volatile(base.add(offset)) });
            offset += page_size;
        }
        std::hint::black_box(checksum);
        unsafe {
            let _ = libc::madvise(self.base, self.map_len, libc::MADV_RANDOM);
        }
        self.mapped_len()
    }

    /// Copies `[rel_offset .. rel_offset + dst.len()]` out of the mapping.
    pub fn read_slice(
        &self,
        rel_offset: usize,
        dst: &mut [u8],
    ) -> io::Result<()> {
        let end = rel_offset.checked_add(dst.len()).ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        let slice = self.as_slice();
        if end > slice.len() {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        dst.copy_from_slice(&slice[rel_offset..end]);
        Ok(())
    }
}

#[cfg(unix)]
impl Drop for MmapRegion {
    fn drop(&mut self) {
        if self.map_len > 0 && !self.base.is_null() {
            unsafe {
                let _ = libc::munmap(self.base, self.map_len);
            }
        }
    }
}

/// Source backing an async random-access read batch.
pub enum ReadTarget {
    File(Arc<std::fs::File>),
    #[cfg(unix)]
    Mmap(Arc<MmapRegion>),
}

/// Tell the OS to avoid caching as much as possible while opening the file.
pub fn open_random_access(path: impl AsRef<Path>) -> io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // This is hard-coded FILE_FLAG_RANDOM_ACCESS from the Win32 headers.
        // I feel it's not worth it to pull a crate for this.
        options.custom_flags(0x1000_0000);
    }
    let file = options.open(path)?;
    #[cfg(target_vendor = "apple")]
    {
        use std::os::fd::AsRawFd;
        for (command, value) in [(libc::F_RDAHEAD, 0), (libc::F_NOCACHE, 1)] {
            if unsafe { libc::fcntl(file.as_raw_fd(), command, value) } == -1 {
                return Err(io::Error::last_os_error());
            }
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::fd::AsRawFd;
        let errno = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        if errno != 0 {
            return Err(io::Error::from_raw_os_error(errno));
        }
    }
    Ok(file)
}

#[allow(dead_code)]
pub fn start_read_exact_at(reads: Vec<(Arc<std::fs::File>, u64, Vec<u8>)>) -> PendingRead {
    let wrapped = reads.into_iter().map(|(file, offset, buf)| (ReadTarget::File(file), offset, buf)).collect();
    start_read_targets_at(wrapped)
}

/// Dispatches async random-access reads over files and/or `MmapRegion`s on the P-core I/O pool.
pub fn start_read_targets_at(mut reads: Vec<(ReadTarget, u64, Vec<u8>)>) -> PendingRead {
    if reads.is_empty() {
        return PendingRead {
            job: None,
            reads,
        };
    }
    // TODO(perf): This is bound by SSD latency, not CPU, so threads are *mostly* fine. However,
    // using io_uring on Linux or IoRing on Windows might be the more proper way to do this. On
    // macOS, Metal IO (`MTLIOCommandQueue`) seems to be slower (~2-5x) for small random reads.
    let job = Arc::new(ReadJob::new(reads.iter_mut().map(|(target, offset, buffer)| {
        let source = match target {
            ReadTarget::File(file) => ReadSource::File(Arc::as_ptr(file)),
            #[cfg(unix)]
            ReadTarget::Mmap(region) => ReadSource::Mmap(Arc::clone(region)),
        };
        Read {
            source,
            offset: *offset,
            buffer: buffer.as_mut_ptr(),
            len: buffer.len(),
        }
    })));
    io_pool().submit(job.clone());
    PendingRead {
        job: Some(job),
        reads,
    }
}

/// Reads in flight. Dropping it waits for them.
pub struct PendingRead {
    job: Option<Arc<ReadJob>>,
    reads: Vec<(ReadTarget, u64, Vec<u8>)>,
}

impl PendingRead {
    /// Returns the filled buffers in the order they were given.
    pub fn wait(mut self) -> io::Result<Vec<Vec<u8>>> {
        if let Some(job) = &self.job {
            job.wait()?;
        }
        Ok(mem::take(&mut self.reads).into_iter().map(|(_, _, buffer)| buffer).collect())
    }
}

impl Drop for PendingRead {
    fn drop(&mut self) {
        // The pool may still be writing into the buffers.
        if let Some(job) = &self.job {
            let _ = job.wait();
        }
    }
}

// TODO(perf): The best count depends on the storage device and on how many reads a call has (fewer
// threads are cheaper for single-token decode, more are faster for prefill), so it should probably
// be tuned per machine and batch size.
const IO_THREADS: usize = 64;

// Not rayon, because rayon spins before sleeping.
struct IoPool {
    queue: Mutex<VecDeque<Arc<ReadJob>>>,
    wake: Condvar,
}

fn io_pool() -> &'static IoPool {
    static POOL: OnceLock<IoPool> = OnceLock::new();
    static STARTED: Once = Once::new();
    let pool = POOL.get_or_init(|| IoPool {
        queue: Mutex::new(VecDeque::new()),
        wake: Condvar::new(),
    });
    STARTED.call_once(|| {
        for index in 0..IO_THREADS {
            std::thread::Builder::new()
                .name(format!("uzu-io-{index}"))
                .spawn(|| {
                    promote_current_thread_to_p_core_qos();
                    pool.work();
                })
                .expect("failed to spawn the file read pool");
        }
    });
    pool
}

impl IoPool {
    fn submit(
        &self,
        job: Arc<ReadJob>,
    ) {
        self.queue.lock().push_back(job);
        self.wake.notify_all();
    }

    fn work(&self) {
        loop {
            let job = {
                let mut queue = self.queue.lock();
                loop {
                    if let Some(job) = queue.front() {
                        break job.clone();
                    }
                    self.wake.wait(&mut queue);
                }
            };
            // Every thread works on the oldest job until its reads are all
            // claimed, so jobs finish in submission order.
            while let Some(index) = job.claim() {
                job.run(index);
            }
            let mut queue = self.queue.lock();
            if queue.front().is_some_and(|front| Arc::ptr_eq(front, &job)) {
                queue.pop_front();
            }
        }
    }
}

enum ReadSource {
    File(*const std::fs::File),
    #[cfg(unix)]
    Mmap(Arc<MmapRegion>),
}

struct Read {
    source: ReadSource,
    offset: u64,
    buffer: *mut u8,
    len: usize,
}

/// One [`start_read_exact_at`] call, with erased borrows (so that pool threads can hold it).
struct ReadJob {
    reads: Box<[Read]>,
    next: AtomicUsize,
    remaining: AtomicUsize,
    failed: AtomicBool,
    error: Mutex<Option<io::Error>>,
    done: Mutex<bool>,
    done_signal: Condvar,
}

// SAFETY: the files and buffers outlive the reads (`PendingRead` owns them and waits when dropped),
// each read touches a different buffer, and `std::fs::File` is `Sync`.
unsafe impl Send for ReadJob {}
unsafe impl Sync for ReadJob {}

impl ReadJob {
    fn new(reads: impl Iterator<Item = Read>) -> Self {
        let reads = reads.collect::<Box<[_]>>();
        Self {
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(reads.len()),
            failed: AtomicBool::new(false),
            error: Mutex::new(None),
            // Nothing will decrement `remaining` for an empty job.
            done: Mutex::new(reads.is_empty()),
            done_signal: Condvar::new(),
            reads,
        }
    }

    fn claim(&self) -> Option<usize> {
        let index = self.next.fetch_add(1, Ordering::Relaxed);
        (index < self.reads.len()).then_some(index)
    }

    fn run(
        &self,
        index: usize,
    ) {
        // Once a read failed the call fails anyway, so skip the rest.
        if !self.failed.load(Ordering::Relaxed) {
            let read = &self.reads[index];
            let buffer = unsafe { std::slice::from_raw_parts_mut(read.buffer, read.len) };
            let result = match &read.source {
                // SAFETY: see `unsafe impl Sync for ReadJob`, `index` was claimed by this thread only.
                ReadSource::File(file) => read_one(unsafe { &**file }, read.offset, buffer),
                #[cfg(unix)]
                ReadSource::Mmap(region) => {
                    let rel_offset =
                        usize::try_from(read.offset).map_err(|_| io::Error::from(io::ErrorKind::UnexpectedEof));
                    rel_offset.and_then(|off| region.read_slice(off, buffer))
                },
            };
            if let Err(error) = result {
                self.failed.store(true, Ordering::Relaxed);
                self.error.lock().get_or_insert(error);
            }
        }
        // The buffer writes happen before this release, and the last decrement
        // acquires all of them before waking the caller through `done`.
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            *self.done.lock() = true;
            self.done_signal.notify_one();
        }
    }

    fn wait(&self) -> io::Result<()> {
        let mut done = self.done.lock();
        while !*done {
            self.done_signal.wait(&mut done);
        }
        drop(done);
        self.error.lock().take().map_or(Ok(()), Err)
    }
}

fn read_one(
    file: &std::fs::File,
    offset: u64,
    buffer: &mut [u8],
) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buffer, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut buffer = buffer;
        let mut offset = offset;
        while !buffer.is_empty() {
            match file.seek_read(buffer, offset) {
                Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
                Ok(read) => {
                    buffer = &mut buffer[read..];
                    offset += read as u64;
                },
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {},
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}

pub async fn exists(path: impl AsRef<Path>) -> bool {
    async_fs::metadata(path).await.is_ok()
}

#[cfg(test)]
#[path = "../../unit/utils/file_test.rs"]
mod tests;
