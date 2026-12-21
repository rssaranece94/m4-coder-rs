//! LFM3 batched prompt prefill (`B >= 32`) on the Apple Neural Engine (ANE).
//!
//! Strictly scoped to LFM3 (`hidden_size = 2048 <= 32 MB` ANE SRAM). Never routes Qwen4 MoE
//! or single-token (`B = 1`) decode to ANE. Runs independently of Metal GPU compute so
//! `InteractiveCoder` (Qwen4 Metal decode) sustains `< 10%` slowdown under concurrent 4K prefill.

use std::sync::Arc;

use half::{bf16, f16};

use super::{
    ANE_PREFILL_MIN_BATCH, AneError,
    iosurface_bridge::AneIoSurface,
    orion_compiler::{OrionTemplateCache, ane_linear_rows, choose_seq_bucket, new_linear_surface},
};
use crate::{
    engine::governor::{GpuPriorityArbiter, MemoryGovernor, MemoryGovernorError, MemoryReservationGuard, ModelRole},
    safetensors_ollama::{cpu_e4m3_to_f32, cpu_e8m0_to_f32},
};

#[derive(Clone)]
pub enum AneLfm3MixerWeights {
    ShortConv {
        in_proj_w: Arc<AneIoSurface>,
        out_proj_w: Arc<AneIoSurface>,
        /// Transposed `[kernel_size, model_dim]` causal tap weights for contiguous SIMD sweeps.
        conv_weights: Box<[f32]>,
        kernel_size: u32,
    },
    Attention {
        qkvg_proj_w: Arc<AneIoSurface>,
        out_proj_w: Arc<AneIoSurface>,
        q_norm: Box<[f32]>,
        k_norm: Box<[f32]>,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rope_dim: u32,
        rope_base: f32,
        sliding_window: Option<u32>,
    },
}

#[derive(Clone)]
pub struct AneLfm3LayerWeights {
    pub mixer_norm: Box<[f32]>,
    pub mixer_post_norm: Option<Box<[f32]>>,
    pub mlp_norm: Box<[f32]>,
    pub mlp_post_norm: Option<Box<[f32]>>,
    pub mixer: AneLfm3MixerWeights,
    pub w_up: Arc<AneIoSurface>,
    pub w_gate: Arc<AneIoSurface>,
    pub w_down: Arc<AneIoSurface>,
}

/// Lifetime-owned reservation for the ANE FP16 IOSurface weight pool.
pub struct AneLfm3WeightPool {
    _reservation: MemoryReservationGuard,
}

impl AneLfm3WeightPool {
    pub fn reserve(
        governor: &Arc<MemoryGovernor>,
        bytes: usize,
    ) -> Result<Self, MemoryGovernorError> {
        Ok(Self {
            _reservation: governor.try_reserve("ane:lfm3_fp16_coprocessor", ModelRole::AneWeights, bytes)?,
        })
    }
}

pub struct AneLfm3PrefillOutput {
    /// Final normalized hidden states `[seq_len, model_dim]` in row-major F32.
    pub final_hidden: Vec<f32>,
    /// Per-transformer-layer state required to continue decoding on Metal.
    pub layer_states: Vec<AneLfm3LayerPrefillState>,
    /// Exact number of prompt tokens processed.
    pub sequence_length: usize,
    /// Number of tokens processed across ANE buckets.
    pub tokens_processed: usize,
    /// Number of Orion bucket compilations triggered across this prefill (0 after warmup).
    pub compiler_invocations: usize,
    /// Wall-clock split of this prefill into ANE evaluation, IOSurface copies and CPU compute.
    pub timings: AnePrefillTimings,
}

/// Per-prefill wall-clock breakdown, used to judge whether overlapping CPU phases with ANE evaluation would pay.
///
/// `ane` is the time spent inside `eval_linear_1x1` (synchronous `evaluateWithQoS`; includes a template compile if
/// the bucket was not warmed up, see `compiler_invocations`). `io` is the time spent in IOSurface
/// row-major <-> channel-first copies (`write_from_row_major_f32*` / `read_to_row_major_f32*`). `total` is the
/// whole prefill; the CPU share is derived as `total - ane - io` (norms, conv/attention, SwiGLU incl. its surface
/// locks, residuals, final norm), so it needs no timer calls inside the per-token loops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnePrefillTimings {
    pub total: std::time::Duration,
    pub ane: std::time::Duration,
    pub io: std::time::Duration,
    /// CPU GQA attention (a part of `cpu()`).
    pub attn: std::time::Duration,
}

impl AnePrefillTimings {
    /// CPU compute: everything that is neither ANE evaluation nor surface copies.
    pub fn cpu(&self) -> std::time::Duration {
        self.total.saturating_sub(self.ane).saturating_sub(self.io)
    }

    /// Share of the prefill wall clock spent in ANE evaluation, in percent (0 for an empty prefill).
    pub fn ane_share_percent(&self) -> f64 {
        if self.total.is_zero() {
            0.0
        } else {
            self.ane.as_secs_f64() / self.total.as_secs_f64() * 100.0
        }
    }

    /// `ane=…ms cpu=…ms io=…ms ane_share=…% attn=…ms`, appended to the `[ane] lfm3 prefill:` log line.
    pub fn summary(&self) -> String {
        format!(
            "ane={:.1}ms cpu={:.1}ms io={:.1}ms ane_share={:.0}% attn={:.1}ms",
            self.ane.as_secs_f64() * 1000.0,
            self.cpu().as_secs_f64() * 1000.0,
            self.io.as_secs_f64() * 1000.0,
            self.ane_share_percent(),
            self.attn.as_secs_f64() * 1000.0,
        )
    }
}

/// Runs `f` and adds its wall-clock time to `slot`.
#[inline]
fn timed<R>(
    slot: &mut std::time::Duration,
    f: impl FnOnce() -> R,
) -> R {
    let started = std::time::Instant::now();
    let result = f();
    *slot += started.elapsed();
    result
}

pub enum AneLfm3LayerPrefillState {
    ShortConv {
        /// Trailing `(kernel_size - 1) * model_dim` gated convolution inputs, row-major.
        conv_state: Vec<bf16>,
    },
    Attention {
        /// Raw QKVG projection rows, before RoPE/QK normalization, row-major BF16.
        /// Metal's attention prepare kernel uses these to populate its native KV cache.
        qkvg_rows: Vec<bf16>,
        row_stride: usize,
    },
}

/// Dequantizes an MXFP8 weight matrix (`[rows, cols]`, group size 32) directly into a packed
/// `[1, 1, rows, cols]` FP16 `IOSurface` ready for zero-copy ANE `matmul` execution.
pub fn mxfp8_to_fp16_iosurface(
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Arc<AneIoSurface>, AneError> {
    if codes.len() != rows * cols {
        return Err(AneError::ShapeMismatch(format!(
            "mxfp8 codes length {} != rows*cols ({rows}*{cols})",
            codes.len()
        )));
    }
    let scale_stride = cols.div_ceil(32);
    if scales.len() != rows * scale_stride {
        return Err(AneError::ShapeMismatch(format!(
            "mxfp8 scales length {} != rows*scale_stride ({rows}*{scale_stride})",
            scales.len()
        )));
    }
    let surf = new_linear_surface(rows, cols)?;
    let non_finite = surf.write_f16(|dst| {
        let mut non_finite = 0usize;
        for r in 0..rows {
            let row_codes = &codes[r * cols..(r + 1) * cols];
            let row_scales = &scales[r * scale_stride..(r + 1) * scale_stride];
            let row_dst = &mut dst[r * cols..(r + 1) * cols];
            for (g, &e8m0) in row_scales.iter().enumerate() {
                let scale = if e8m0 == 0 {
                    0.0f32
                } else {
                    cpu_e8m0_to_f32(e8m0)
                };
                let c_start = g * 32;
                let c_end = (c_start + 32).min(cols);
                for c in c_start..c_end {
                    let v = cpu_e4m3_to_f32(row_codes[c]);
                    let w = if v.is_nan() {
                        0.0f32
                    } else {
                        v * scale
                    };
                    let h = f16::from_f32(w);
                    non_finite += usize::from(!h.is_finite());
                    row_dst[c] = h;
                }
            }
        }
        non_finite
    })?;
    reject_non_finite_weights("mxfp8", non_finite)?;
    Ok(Arc::new(surf))
}

/// Converts BF16 row-major weights `[rows, cols]` into `[1, 1, rows, cols]` FP16 `IOSurface`.
pub fn bf16_to_fp16_iosurface(
    weights: &[bf16],
    rows: usize,
    cols: usize,
) -> Result<Arc<AneIoSurface>, AneError> {
    if weights.len() != rows * cols {
        return Err(AneError::ShapeMismatch(format!(
            "bf16 weight length {} != rows*cols ({rows}*{cols})",
            weights.len()
        )));
    }
    let surf = new_linear_surface(rows, cols)?;
    let non_finite = surf.write_f16(|dst| {
        let mut non_finite = 0usize;
        for (dst_elem, &src_elem) in dst[..rows * cols].iter_mut().zip(weights.iter()) {
            let h = f16::from_f32(src_elem.to_f32());
            non_finite += usize::from(!h.is_finite());
            *dst_elem = h;
        }
        non_finite
    })?;
    reject_non_finite_weights("bf16", non_finite)?;
    Ok(Arc::new(surf))
}

/// Fails weight loading when conversion to FP16 produced NaN/inf (source NaN/inf or FP16 saturation).
/// A silently saturated weight would poison every prefill, so this is rejected at load and the engine
/// keeps using Metal. (MXFP8 code NaNs are mapped to 0 before conversion and are not counted.)
fn reject_non_finite_weights(
    kind: &str,
    non_finite: usize,
) -> Result<(), AneError> {
    if non_finite > 0 {
        return Err(AneError::NonFinite {
            stage: if kind == "mxfp8" {
                "mxfp8 weight conversion (non-finite or saturated FP16 weights)"
            } else {
                "bf16 weight conversion (non-finite or saturated FP16 weights)"
            },
        });
    }
    Ok(())
}

#[inline]
fn rms_norm_in_place(
    row: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let n = row.len() as f32;
    let mut acc = [0.0f32; 8];
    let mut chunks = row.chunks_exact(8);
    for chunk in &mut chunks {
        for i in 0..8 {
            acc[i] += chunk[i] * chunk[i];
        }
    }
    let mut sum_sq = acc.iter().sum::<f32>();
    for &x in chunks.remainder() {
        sum_sq += x * x;
    }
    let inv_rms = 1.0f32 / (sum_sq / n + eps).sqrt();
    for ((dst, &x), &w) in out.iter_mut().zip(row.iter()).zip(weight.iter()) {
        *dst = x * inv_rms * w;
    }
}

#[inline]
fn dot_f32_simd(
    a: &[f32],
    b: &[f32],
) -> f32 {
    let mut acc = [0.0f32; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (xa, xb) in (&mut ca).zip(&mut cb) {
        for i in 0..8 {
            acc[i] += xa[i] * xb[i];
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&xa, &xb) in ca.remainder().iter().zip(cb.remainder().iter()) {
        sum += xa * xb;
    }
    sum
}

#[inline]
fn axpy_f32_simd(
    dst: &mut [f32],
    scale: f32,
    src: &[f32],
) {
    let mut cd = dst.chunks_exact_mut(8);
    let mut cs = src.chunks_exact(8);
    for (yd, xs) in (&mut cd).zip(&mut cs) {
        for i in 0..8 {
            yd[i] += scale * xs[i];
        }
    }
    for (yd, &xs) in cd.into_remainder().iter_mut().zip(cs.remainder().iter()) {
        *yd += scale * xs;
    }
}

#[inline(always)]
fn round_bf16_fast(v: f32) -> f32 {
    let bits = v.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return v;
    }
    let rounding_bias = 0x0000_7FFF + ((bits >> 16) & 1);
    f32::from_bits((bits.wrapping_add(rounding_bias)) & 0xFFFF_0000)
}

#[inline]
fn round_bf16_slice(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = round_bf16_fast(*v);
    }
}

#[inline]
fn apply_rope_with_tables(
    vec: &mut [f32],
    cos_row: &[f32],
    sin_row: &[f32],
    half: usize,
) {
    let (lo, hi) = vec.split_at_mut(half);
    for i in 0..half {
        let x0 = lo[i];
        let x1 = hi[i];
        let c = cos_row[i];
        let s = sin_row[i];
        lo[i] = x0 * c - x1 * s;
        hi[i] = x1 * c + x0 * s;
    }
}

/// Largest finite FP16 magnitude; scaled peaks above this would saturate to inf.
const FP16_SAFE_MAX: f32 = 65504.0;

/// Max `|v|` over `row`; any NaN/inf is an error (a plain `fold(max)` silently ignores NaN).
#[inline]
fn row_max_abs(
    row: &[f32],
    stage: &'static str,
) -> Result<f32, AneError> {
    let mut m = 0.0f32;
    for &v in row {
        if !v.is_finite() {
            return Err(AneError::NonFinite {
                stage,
            });
        }
        m = m.max(v.abs());
    }
    Ok(m)
}

/// Per-token FP16 scale: `(32 / max).clamp(lo, hi)`, additionally scaled *down* when the scaled peak would
/// exceed [`FP16_SAFE_MAX`] (unchanged for any value that previously fit in FP16).
#[inline]
fn token_scale(
    max_abs: f32,
    lo: f32,
    hi: f32,
) -> f32 {
    if max_abs <= 1e-6 {
        return 1.0;
    }
    let s = (32.0f32 / max_abs).clamp(lo, hi);
    if max_abs * s > FP16_SAFE_MAX {
        FP16_SAFE_MAX / max_abs
    } else {
        s
    }
}

/// Reference for [`token_scales_then_round`] (tests compare the two).
#[cfg(test)]
fn out_proj_token_scales(
    attn_out: &[f32],
    d: usize,
    chunk_len: usize,
    token_scales: &mut [f32],
) -> Result<(), AneError> {
    for t in 0..chunk_len {
        let max_abs = row_max_abs(&attn_out[t * d..(t + 1) * d], "mixer output before out_proj")?;
        token_scales[t] = token_scale(max_abs, 1.0, 4096.0);
    }
    Ok(())
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_owned())
}

/// Runs `f`, mapping a panic to `AneError::Panicked` so the caller falls back to Metal instead of unwinding.
fn catch_panic_as_err<T>(f: impl FnOnce() -> Result<T, AneError>) -> Result<T, AneError> {
    // AssertUnwindSafe: on panic the closure's captured state is discarded (only `&self` data that is
    // immutable or behind poison-tolerant mutexes, plus locals dropped during unwinding).
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .unwrap_or_else(|payload| Err(AneError::Panicked(panic_message(payload))))
}

thread_local! {
    /// Set while the current thread is executing a pool job (including the inline fallback).
    static IN_POOL_JOB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs one job, catching panics and marking the thread as "inside a pool job".
fn run_job_guarded(
    f: &(dyn Fn(usize) + Sync),
    idx: usize,
) -> std::thread::Result<()> {
    let was = IN_POOL_JOB.with(|c| c.replace(true));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(idx)));
    IN_POOL_JOB.with(|c| c.set(was));
    result
}

type PoolJobRef = &'static (dyn Fn(usize) + Sync);

struct PoolJob {
    f: PoolJobRef,
    idx: usize,
    done: std::sync::mpsc::Sender<std::thread::Result<()>>,
}

/// Small persistent thread pool (no new dependency) replacing per-call `std::thread::scope` spawns
/// (previously up to 12 fresh threads per layer per chunk).
struct WorkerPool {
    senders: Vec<std::sync::mpsc::Sender<PoolJob>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl WorkerPool {
    fn new(workers: usize) -> std::io::Result<Self> {
        let workers = workers.max(1);
        let mut senders = Vec::with_capacity(workers);
        let mut handles = Vec::with_capacity(workers);
        for i in 0..workers {
            let (tx, rx) = std::sync::mpsc::channel::<PoolJob>();
            let handle = std::thread::Builder::new().name(format!("ane-prefill-{i}")).spawn(move || {
                for job in rx {
                    let PoolJob {
                        f,
                        idx,
                        done,
                    } = job;
                    let result = run_job_guarded(f, idx);
                    // `f` (the lifetime-erased borrow) is dead after the call above; only the completion
                    // signal remains.
                    let _ = done.send(result);
                }
            })?;
            senders.push(tx);
            handles.push(handle);
        }
        Ok(Self {
            senders,
            handles,
        })
    }

    /// Test-only: a pool whose workers have already exited, so every dispatch hits the inline fallback.
    #[cfg(test)]
    fn with_dead_workers(workers: usize) -> Self {
        let senders = (0..workers).map(|_| std::sync::mpsc::channel::<PoolJob>().0).collect();
        Self {
            senders,
            handles: Vec::new(),
        }
    }

    /// Runs `f(0..n)` across the pool and blocks until every job finished; a job panic is re-raised here.
    ///
    /// Must not be called from inside a pool job (the job would wait on workers that are busy running it,
    /// which can deadlock); this is `debug_assert`ed.
    fn run(
        &self,
        n: usize,
        f: &(dyn Fn(usize) + Sync),
    ) {
        debug_assert!(!IN_POOL_JOB.with(|c| c.get()), "WorkerPool::run called from inside a pool job (deadlock risk)");
        if n == 0 {
            return;
        }
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        // SAFETY: the lifetime is erased only so jobs can cross to worker threads. This function never
        // returns or unwinds before every dispatched job has sent its completion: workers always send (job
        // panics are caught), inline-fallback panics are caught and recorded below, and a disconnected
        // `done_rx` implies every job (and its sender) has been dropped. So `f` outlives every use.
        let f_static: PoolJobRef = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), PoolJobRef>(f) };
        let mut dispatched = 0usize;
        let mut first_panic = None;
        for idx in 0..n {
            let job = PoolJob {
                f: f_static,
                idx,
                done: done_tx.clone(),
            };
            match self.senders[idx % self.senders.len()].send(job) {
                Ok(()) => dispatched += 1,
                // Worker is gone: run inline, but never unwind before the dispatched jobs are drained.
                Err(std::sync::mpsc::SendError(job)) => {
                    if let Err(payload) = run_job_guarded(job.f, job.idx) {
                        first_panic.get_or_insert(payload);
                    }
                },
            }
        }
        drop(done_tx);
        for _ in 0..dispatched {
            match done_rx.recv() {
                Ok(Ok(())) => {},
                Ok(Err(payload)) => {
                    first_panic.get_or_insert(payload);
                },
                Err(_) => break,
            }
        }
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
    }

    /// Splits `data` into `chunk_len`-sized blocks and runs `f(block_index, block)` for each on the pool.
    fn for_each_chunk_mut<T: Send>(
        &self,
        data: &mut [T],
        chunk_len: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        let cells: Vec<std::sync::Mutex<Option<&mut [T]>>> =
            data.chunks_mut(chunk_len.max(1)).map(|c| std::sync::Mutex::new(Some(c))).collect();
        self.run(cells.len(), &|i| {
            let block = cells[i].lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(block) = block {
                f(i, block);
            }
        });
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.senders.clear();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

const POOL_WORKERS: usize = 4;
const MAX_BUCKET: usize = 512;

/// Inputs for GQA attention over one chunk; `run_range` is deterministic per row, so any row partition
/// across threads yields bit-identical output.
struct AttnParams<'a> {
    q_chunk: &'a [f32],
    proj: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    q_dim: usize,
    kv_dim: usize,
    nh: usize,
    hd: usize,
    gqa_ratio: usize,
    scale: f32,
    prev_len: usize,
    total_qkvg: usize,
    sliding_window: Option<u32>,
}

impl AttnParams<'_> {
    fn run_range(
        &self,
        t_base: usize,
        out_block: &mut [f32],
    ) {
        let (q_dim, kv_dim, nh, hd) = (self.q_dim, self.kv_dim, self.nh, self.hd);
        let local_rows = out_block.len() / q_dim;
        let mut scores = Vec::with_capacity(self.prev_len + t_base + local_rows + 1);
        for dt in 0..local_rows {
            let t = t_base + dt;
            let row = &self.proj[t * self.total_qkvg..(t + 1) * self.total_qkvg];
            let gate_row = &row[q_dim + 2 * kv_dim..q_dim + 2 * kv_dim + nh];
            let q_pos = self.prev_len + t;
            let k_begin =
                self.sliding_window.map(|w| q_pos.saturating_sub((w as usize).saturating_sub(1))).unwrap_or(0);
            let k_end = q_pos + 1;
            let win_len = k_end - k_begin;
            scores.resize(win_len, 0.0);
            let q_row = &self.q_chunk[t * q_dim..(t + 1) * q_dim];
            let out_row = &mut out_block[dt * q_dim..(dt + 1) * q_dim];
            out_row.fill(0.0);
            for h in 0..nh {
                let kv_h = h / self.gqa_ratio;
                let q_h = &q_row[h * hd..(h + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for (step, kp) in (k_begin..k_end).enumerate() {
                    let k_h = &self.k[kp * kv_dim + kv_h * hd..kp * kv_dim + (kv_h + 1) * hd];
                    let s = dot_f32_simd(q_h, k_h) * self.scale;
                    scores[step] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores[..win_len] {
                    let e = (*s - max_s).exp();
                    *s = e;
                    sum_exp += e;
                }
                let head_gate = 1.0f32 / (1.0f32 + (-gate_row[h]).exp());
                let inv_sum = head_gate / sum_exp;
                let out_h = &mut out_row[h * hd..(h + 1) * hd];
                for (step, kp) in (k_begin..k_end).enumerate() {
                    let p = scores[step] * inv_sum;
                    let v_h = &self.v[kp * kv_dim + kv_h * hd..kp * kv_dim + (kv_h + 1) * hd];
                    axpy_f32_simd(out_h, p, v_h);
                }
            }
        }
    }
}

/// Worker count for attention over a chunk (`1` = run inline on the caller's thread).
fn attention_workers(
    chunk_len: usize,
    prev_len: usize,
) -> usize {
    if chunk_len >= 64 && (prev_len + chunk_len) >= 256 {
        POOL_WORKERS
    } else {
        1
    }
}

fn run_attention(
    pool: &WorkerPool,
    params: &AttnParams<'_>,
    workers: usize,
    out: &mut [f32],
) {
    if workers <= 1 {
        params.run_range(0, out);
        return;
    }
    let chunk_len = out.len() / params.q_dim;
    let rows_per_worker = chunk_len.div_ceil(workers);
    pool.for_each_chunk_mut(out, rows_per_worker * params.q_dim, |w_idx, block| {
        params.run_range(w_idx * rows_per_worker, block)
    });
}

/// Environment variable selecting the Accelerate (AMX) attention path for ANE prefill. Default off.
pub(crate) const ANE_ATTN_ACCELERATE_ENV: &str = "UZU_ANE_ATTN_ACCELERATE";

/// Which CPU implementation runs GQA attention during ANE prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttentionBackend {
    /// Per-row scalar/SIMD loop (`AttnParams::run_range`); the reference.
    Scalar,
    /// Per-head `cblas_sgemm` (AMX) for scores and the value mix (`run_attention_accelerate`).
    Accelerate,
}

/// Pure parser for [`ANE_ATTN_ACCELERATE_ENV`]. Unset, blank and off values select `Scalar` silently; on values
/// select `Accelerate`; anything else selects `Scalar` with a warning to print once.
pub(crate) fn parse_attention_backend(raw: Option<&str>) -> (AttentionBackend, Option<String>) {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (AttentionBackend::Scalar, None);
    };
    match raw.to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => (AttentionBackend::Scalar, None),
        "1" | "true" | "on" | "yes" => (AttentionBackend::Accelerate, None),
        _ => (
            AttentionBackend::Scalar,
            Some(format!("[ane] ignoring invalid {ANE_ATTN_ACCELERATE_ENV}={raw:?}; using the scalar attention path")),
        ),
    }
}

/// Effective attention backend (env parsed once per process; any warning printed once).
fn attention_backend() -> AttentionBackend {
    static BACKEND: std::sync::OnceLock<AttentionBackend> = std::sync::OnceLock::new();
    *BACKEND.get_or_init(|| {
        let (backend, warning) = parse_attention_backend(std::env::var(ANE_ATTN_ACCELERATE_ENV).ok().as_deref());
        if let Some(warning) = warning {
            eprintln!("{warning}");
        }
        backend
    })
}

/// Query rows per score tile in `run_attention_accelerate`: bounds the score buffer to
/// `ATTN_ROW_TILE x keys` and skips most of the causally masked upper triangle.
const ATTN_ROW_TILE: usize = 64;

/// Same result as `run_attention` (to float rounding), computed per head with Accelerate GEMMs:
/// `S = scale * Q_h K_g^T` over a row tile's key range, a masked softmax per row scaled by the head's sigmoid gate,
/// then `O_h = P V_g`. Heads are split across the pool when the chunk is large enough (same rule as the scalar path).
/// Must not be called from inside a pool job. Output is deterministic for a given input.
fn run_attention_accelerate(
    pool: &WorkerPool,
    params: &AttnParams<'_>,
    out: &mut [f32],
) -> Result<(), AneError> {
    use super::accelerate::{exp_shifted_in_place, scale_in_place, sgemm};
    let (q_dim, kv_dim, nh, hd) = (params.q_dim, params.kv_dim, params.nh, params.hd);
    let bad = |what: String| Err(AneError::ShapeMismatch(format!("accelerate attention: {what}")));
    if q_dim == 0 || hd == 0 || nh * hd != q_dim || params.gqa_ratio == 0 || nh % params.gqa_ratio != 0 {
        return bad(format!("q_dim={q_dim} nh={nh} hd={hd} gqa_ratio={}", params.gqa_ratio));
    }
    if (nh / params.gqa_ratio) * hd > kv_dim || out.len() % q_dim != 0 {
        return bad(format!("kv_dim={kv_dim} out={} q_dim={q_dim}", out.len()));
    }
    let chunk_len = out.len() / q_dim;
    let total = params.prev_len + chunk_len;
    let gate_end = q_dim + 2 * kv_dim + nh;
    if params.q_chunk.len() < chunk_len * q_dim
        || params.k.len() < total * kv_dim
        || params.v.len() < total * kv_dim
        || params.total_qkvg < gate_end
        || params.proj.len() < chunk_len * params.total_qkvg
    {
        return bad(format!(
            "chunk={chunk_len} prev={} q={} k={} v={} proj={} total_qkvg={}",
            params.prev_len,
            params.q_chunk.len(),
            params.k.len(),
            params.v.len(),
            params.proj.len(),
            params.total_qkvg
        ));
    }
    if chunk_len == 0 {
        return Ok(());
    }
    // The P*V GEMM multiplies masked (zero) probabilities by every V row in a tile's key range, so one Inf/NaN V
    // row would turn rows the scalar path never reads into NaN. Reject non-finite K/V instead (the caller then
    // falls back to Metal). Rows before `prev_len` were checked when their own chunk ran.
    let new_kv = params.prev_len * kv_dim..total * kv_dim;
    if !params.k[new_kv.clone()].iter().chain(&params.v[new_kv]).all(|x| x.is_finite()) {
        return Err(AneError::NonFinite {
            stage: "attention k/v",
        });
    }
    let window_start =
        |q_pos: usize| params.sliding_window.map(|w| q_pos.saturating_sub((w as usize).saturating_sub(1))).unwrap_or(0);

    // One head into `dst` ([chunk_len, hd], row-major), tiling query rows so scores stay small.
    let one_head = |h: usize, dst: &mut [f32], scores: &mut Vec<f32>| -> Result<(), AneError> {
        let g = h / params.gqa_ratio;
        let head_gate = |t: usize| {
            let gate = params.proj[t * params.total_qkvg + q_dim + 2 * kv_dim + h];
            1.0f32 / (1.0f32 + (-gate).exp())
        };
        for r0 in (0..chunk_len).step_by(ATTN_ROW_TILE) {
            let r1 = (r0 + ATTN_ROW_TILE).min(chunk_len);
            let rows = r1 - r0;
            let k_lo = window_start(params.prev_len + r0);
            let n_keys = params.prev_len + r1 - k_lo;
            scores.resize(rows * n_keys, 0.0);
            sgemm(
                true,
                rows,
                n_keys,
                hd,
                params.scale,
                &params.q_chunk[r0 * q_dim + h * hd..],
                q_dim,
                &params.k[k_lo * kv_dim + g * hd..],
                kv_dim,
                0.0,
                scores,
                n_keys,
            )?;
            for dt in 0..rows {
                let q_pos = params.prev_len + r0 + dt;
                let (lo, hi) = (window_start(q_pos) - k_lo, q_pos + 1 - k_lo);
                let row = &mut scores[dt * n_keys..(dt + 1) * n_keys];
                row[..lo].fill(0.0);
                row[hi..].fill(0.0);
                let sum = exp_shifted_in_place(&mut row[lo..hi])?;
                scale_in_place(&mut row[lo..hi], head_gate(r0 + dt) / sum);
            }
            sgemm(
                false,
                rows,
                hd,
                n_keys,
                1.0,
                scores,
                n_keys,
                &params.v[k_lo * kv_dim + g * hd..],
                kv_dim,
                0.0,
                &mut dst[r0 * hd..r1 * hd],
                hd,
            )?;
        }
        Ok(())
    };

    // Head-major staging buffer, then scatter to the row-major `[chunk_len, q_dim]` layout the caller expects.
    let mut staged = vec![0.0f32; nh * chunk_len * hd];
    let head_len = chunk_len * hd;
    if attention_workers(chunk_len, params.prev_len) <= 1 {
        let mut scores = Vec::new();
        for (h, dst) in staged.chunks_mut(head_len).enumerate() {
            one_head(h, dst, &mut scores)?;
        }
    } else {
        let heads_per_worker = nh.div_ceil(POOL_WORKERS);
        let first_err: std::sync::Mutex<Option<AneError>> = std::sync::Mutex::new(None);
        pool.for_each_chunk_mut(&mut staged, heads_per_worker * head_len, |w_idx, block| {
            let mut scores = Vec::new();
            for (i, dst) in block.chunks_mut(head_len).enumerate() {
                if let Err(e) = one_head(w_idx * heads_per_worker + i, dst, &mut scores) {
                    first_err.lock().unwrap_or_else(|p| p.into_inner()).get_or_insert(e);
                    return;
                }
            }
        });
        if let Some(e) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
    }
    for (h, head) in staged.chunks(head_len).enumerate() {
        for (t, src) in head.chunks(hd).enumerate() {
            out[t * q_dim + h * hd..t * q_dim + (h + 1) * hd].copy_from_slice(src);
        }
    }
    Ok(())
}

/// `SiLU(gate) * up` for channels `ch_base..ch_base + local_ch`, writing `[local_ch, chunk_len]` products into
/// `dst_blk` and updating the per-token peak. Returns `false` if any product is NaN/inf.
fn swiglu_block(
    gt: &[f16],
    up: &[f16],
    bucket_sz: usize,
    chunk_len: usize,
    ch_base: usize,
    dst_blk: &mut [f32],
    tok_max: &mut [f32; MAX_BUCKET],
) -> bool {
    let mut finite = true;
    let silu = silu_table();
    let local_ch = dst_blk.len() / chunk_len;
    for dch in 0..local_ch {
        let row_off = (ch_base + dch) * bucket_sz;
        let dst_row = &mut dst_blk[dch * chunk_len..(dch + 1) * chunk_len];
        for t in 0..chunk_len {
            let idx = row_off + t;
            let u = round_bf16_fast(up[idx].to_f32());
            let prod = round_bf16_fast(u * silu[gt[idx].to_bits() as usize]);
            finite &= prod.is_finite();
            dst_row[t] = prod;
            let a = prod.abs();
            if a > tok_max[t] {
                tok_max[t] = a;
            }
        }
    }
    finite
}

/// Phase 1 of the MLP activation: products into `scratch` (`[hd_mlp, chunk_len]`) and the per-token peak in
/// `tok_max`. `pool = None` runs single-threaded; both paths are bit-identical.
fn swiglu_products(
    pool: Option<&WorkerPool>,
    gt: &[f16],
    up: &[f16],
    hd_mlp: usize,
    bucket_sz: usize,
    chunk_len: usize,
    scratch: &mut [f32],
    tok_max: &mut [f32; MAX_BUCKET],
) -> Result<(), AneError> {
    let finite = match pool {
        None => swiglu_block(gt, up, bucket_sz, chunk_len, 0, scratch, tok_max),
        Some(pool) => {
            let ch_per_worker = hd_mlp.div_ceil(POOL_WORKERS);
            let partials: Vec<std::sync::Mutex<([f32; MAX_BUCKET], bool)>> =
                (0..POOL_WORKERS).map(|_| std::sync::Mutex::new(([0.0f32; MAX_BUCKET], true))).collect();
            pool.for_each_chunk_mut(scratch, ch_per_worker * chunk_len, |w_idx, blk| {
                let mut local = [0.0f32; MAX_BUCKET];
                let ok = swiglu_block(gt, up, bucket_sz, chunk_len, w_idx * ch_per_worker, blk, &mut local);
                *partials[w_idx].lock().unwrap_or_else(|e| e.into_inner()) = (local, ok);
            });
            let mut all_finite = true;
            for partial in &partials {
                let (local, ok) = *partial.lock().unwrap_or_else(|e| e.into_inner());
                all_finite &= ok;
                for t in 0..chunk_len {
                    if local[t] > tok_max[t] {
                        tok_max[t] = local[t];
                    }
                }
            }
            all_finite
        },
    };
    if finite {
        Ok(())
    } else {
        Err(AneError::NonFinite {
            stage: "mlp swiglu",
        })
    }
}

fn repack_block(
    scratch: &[f32],
    scales: &[f32],
    dst_blk: &mut [f16],
    ch_base: usize,
    bucket_sz: usize,
    chunk_len: usize,
) -> bool {
    let mut finite = true;
    let local_ch = dst_blk.len() / bucket_sz;
    for dch in 0..local_ch {
        let src_row = &scratch[(ch_base + dch) * chunk_len..(ch_base + dch + 1) * chunk_len];
        let dst_row = &mut dst_blk[dch * bucket_sz..dch * bucket_sz + chunk_len];
        for t in 0..chunk_len {
            let h = f16::from_f32(src_row[t] * scales[t]);
            finite &= h.is_finite();
            dst_row[t] = h;
        }
    }
    finite
}

/// Phase 2 of the MLP activation: scaled FP16 repack of `scratch` into the `[hd_mlp, bucket_sz]` surface slice.
fn swiglu_repack(
    pool: Option<&WorkerPool>,
    scratch: &[f32],
    scales: &[f32],
    up_dst: &mut [f16],
    hd_mlp: usize,
    bucket_sz: usize,
    chunk_len: usize,
) -> Result<(), AneError> {
    let finite = match pool {
        None => repack_block(scratch, scales, up_dst, 0, bucket_sz, chunk_len),
        Some(pool) => {
            let ch_per_worker = hd_mlp.div_ceil(POOL_WORKERS);
            let all_finite = std::sync::atomic::AtomicBool::new(true);
            pool.for_each_chunk_mut(up_dst, ch_per_worker * bucket_sz, |w_idx, blk| {
                if !repack_block(scratch, scales, blk, w_idx * ch_per_worker, bucket_sz, chunk_len) {
                    all_finite.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            });
            all_finite.load(std::sync::atomic::Ordering::Relaxed)
        },
    };
    if finite {
        Ok(())
    } else {
        Err(AneError::NonFinite {
            stage: "mlp activation fp16 pack",
        })
    }
}

/// Environment variable: when set to `1`, each ANE prefill logs an FNV-1a hash of its output (final hidden states and
/// every layer's saved state). Default off. Used to prove a CPU-side change left the output bit-identical: run the
/// same prompt before and after and compare the hashes.
pub(crate) const ANE_PREFILL_HASH_ENV: &str = "UZU_ANE_PREFILL_HASH";

fn prefill_hash_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(ANE_PREFILL_HASH_ENV).is_ok_and(|v| v.trim() == "1"))
}

/// FNV-1a over the bits of `final_hidden`, then each layer's conv state or bf16 qkvg rows, in layer order.
fn prefill_output_hash(
    final_hidden: &[f32],
    layer_states: &[AneLfm3LayerPrefillState],
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |x: u64| {
        h ^= x;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    final_hidden.iter().for_each(|v| mix(v.to_bits() as u64));
    for state in layer_states {
        match state {
            AneLfm3LayerPrefillState::ShortConv {
                conv_state,
            } => conv_state.iter().for_each(|v| mix(v.to_bits() as u64)),
            AneLfm3LayerPrefillState::Attention {
                qkvg_rows,
                ..
            } => qkvg_rows.iter().for_each(|v| mix(v.to_bits() as u64)),
        }
    }
    h
}

/// Token rows per block when splitting `rows` rows across the pool (at least 1).
fn rows_per_block(rows: usize) -> usize {
    rows.div_ceil(POOL_WORKERS).max(1)
}

/// Runs `f(block_index, block)` for every block, on the pool when given, and returns the first error. Blocks are
/// disjoint and each element's arithmetic does not depend on the partition, so the result is identical with or
/// without the pool. Must not be called from inside a pool job.
fn run_blocks<P: Send>(
    pool: Option<&WorkerPool>,
    blocks: Vec<P>,
    f: impl Fn(usize, P) -> Result<(), AneError> + Sync,
) -> Result<(), AneError> {
    match pool {
        None => blocks.into_iter().enumerate().try_for_each(|(i, b)| f(i, b)),
        Some(pool) => {
            let cells: Vec<std::sync::Mutex<Option<P>>> =
                blocks.into_iter().map(|b| std::sync::Mutex::new(Some(b))).collect();
            let first_err: std::sync::Mutex<Option<AneError>> = std::sync::Mutex::new(None);
            pool.run(cells.len(), &|i| {
                let block = cells[i].lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(block) = block
                    && let Err(e) = f(i, block)
                {
                    first_err.lock().unwrap_or_else(|p| p.into_inner()).get_or_insert(e);
                }
            });
            first_err.into_inner().unwrap_or_else(|p| p.into_inner()).map_or(Ok(()), Err)
        },
    }
}

/// `dst[t] = round_bf16(rms_norm(src[t]) * weight)` for each `d`-wide row of `dst` (same per-row arithmetic as the
/// former norm loop followed by `round_bf16_slice`).
fn norm_rows_rounded(
    pool: Option<&WorkerPool>,
    src: &[f32],
    weight: &[f32],
    eps: f32,
    dst: &mut [f32],
    d: usize,
) -> Result<(), AneError> {
    let rpb = rows_per_block(dst.len() / d);
    run_blocks(pool, dst.chunks_mut(rpb * d).collect(), |bi, blk| {
        for (r, out) in blk.chunks_mut(d).enumerate() {
            let t = bi * rpb + r;
            rms_norm_in_place(&src[t * d..(t + 1) * d], weight, eps, out);
            round_bf16_slice(out);
        }
        Ok(())
    })
}

/// Per token: `max |row|` -> FP16 token scale (error on non-finite), then round the row to bf16. Same per-row
/// arithmetic as the former `out_proj_token_scales` followed by `round_bf16_slice`.
fn token_scales_then_round(
    pool: Option<&WorkerPool>,
    rows: &mut [f32],
    d: usize,
    scales: &mut [f32],
) -> Result<(), AneError> {
    let rpb = rows_per_block(scales.len());
    let blocks: Vec<_> = rows.chunks_mut(rpb * d).zip(scales.chunks_mut(rpb)).collect();
    run_blocks(pool, blocks, |_, (rows, scales)| {
        for (row, scale) in rows.chunks_mut(d).zip(scales.iter_mut()) {
            *scale = token_scale(row_max_abs(row, "mixer output before out_proj")?, 1.0, 4096.0);
        }
        round_bf16_slice(rows);
        Ok(())
    })
}

/// Residual add per token: round `delta` to bf16; with `post_norm`, `scratch = round_bf16(rms_norm(delta))` is
/// added instead; then `x` is rounded to bf16. Same per-row arithmetic as the former whole-chunk loops.
fn residual_add_rows(
    pool: Option<&WorkerPool>,
    x: &mut [f32],
    delta: &mut [f32],
    scratch: &mut [f32],
    post_norm: Option<&[f32]>,
    eps: f32,
    d: usize,
) -> Result<(), AneError> {
    let rpb = rows_per_block(x.len() / d) * d;
    let blocks: Vec<_> = x.chunks_mut(rpb).zip(delta.chunks_mut(rpb)).zip(scratch.chunks_mut(rpb)).collect();
    run_blocks(pool, blocks, |_, ((x, delta), scratch)| {
        for ((x, delta), scratch) in x.chunks_mut(d).zip(delta.chunks_mut(d)).zip(scratch.chunks_mut(d)) {
            round_bf16_slice(delta);
            let add: &[f32] = match post_norm {
                Some(weight) => {
                    rms_norm_in_place(delta, weight, eps, scratch);
                    round_bf16_slice(scratch);
                    scratch
                },
                None => delta,
            };
            for (h, &a) in x.iter_mut().zip(add) {
                *h += a;
            }
            round_bf16_slice(x);
        }
        Ok(())
    })
}

/// Short-conv gated inputs: `conv_rows[t][ch] = round_bf16(x_in[ch] * pre_gate[ch])` from the `[pre_gate, post_gate,
/// x_in]` projection row `t` (width `3d`).
fn conv_gate_inputs(
    pool: Option<&WorkerPool>,
    proj: &[f32],
    conv_rows: &mut [f32],
    d: usize,
) -> Result<(), AneError> {
    let rpb = rows_per_block(conv_rows.len() / d);
    run_blocks(pool, conv_rows.chunks_mut(rpb * d).collect(), |bi, blk| {
        for (r, dst) in blk.chunks_mut(d).enumerate() {
            let t = bi * rpb + r;
            let row = &proj[t * 3 * d..(t + 1) * 3 * d];
            let (pre_gate, x_in) = (&row[..d], &row[2 * d..3 * d]);
            for ch in 0..d {
                dst[ch] = round_bf16_fast(x_in[ch] * pre_gate[ch]);
            }
        }
        Ok(())
    })
}

/// Short-conv output per token: `out[t] = round_bf16(sum_tap w[tap] * conv_in[t + tap]) * post_gate[t]` with
/// `conv_weights` as `[ksz, d]` (same accumulation order as the former loop).
fn conv_outputs(
    pool: Option<&WorkerPool>,
    proj: &[f32],
    conv_in: &[f32],
    conv_weights: &[f32],
    ksz: usize,
    out: &mut [f32],
    d: usize,
) -> Result<(), AneError> {
    let rpb = rows_per_block(out.len() / d);
    run_blocks(pool, out.chunks_mut(rpb * d).collect(), |bi, blk| {
        for (r, out_row) in blk.chunks_mut(d).enumerate() {
            let t = bi * rpb + r;
            let post_gate = &proj[t * 3 * d + d..t * 3 * d + 2 * d];
            out_row.fill(0.0);
            for tap in 0..ksz {
                let w_tap = &conv_weights[tap * d..(tap + 1) * d];
                let in_tap = &conv_in[(t + tap) * d..(t + tap + 1) * d];
                let mut co = out_row.chunks_exact_mut(8);
                let mut cw = w_tap.chunks_exact(8);
                let mut ci = in_tap.chunks_exact(8);
                for ((o, w), x) in (&mut co).zip(&mut cw).zip(&mut ci) {
                    for i in 0..8 {
                        o[i] += w[i] * x[i];
                    }
                }
                for ((o, &w), &x) in co.into_remainder().iter_mut().zip(cw.remainder()).zip(ci.remainder()) {
                    *o += w * x;
                }
            }
            for ch in 0..d {
                out_row[ch] = round_bf16_fast(out_row[ch] * post_gate[ch]);
            }
        }
        Ok(())
    })
}

/// Geometry of one attention layer's qkvg row for [`attn_prep_rows`].
struct QkvgLayout<'a> {
    nh: usize,
    nkv: usize,
    hd: usize,
    half: usize,
    total_qkvg: usize,
    row_stride: usize,
    q_norm: &'a [f32],
    k_norm: &'a [f32],
    eps: f32,
}

/// Per token of a chunk: store the bf16 qkvg row, then q/k RMS norm + RoPE into `q` and the new `k` rows, and copy
/// the new `v` rows (same per-token arithmetic as the former loop). `k_new`/`v_new` are the chunk's rows of the
/// K/V caches.
#[allow(clippy::too_many_arguments)]
fn attn_prep_rows(
    pool: Option<&WorkerPool>,
    l: &QkvgLayout<'_>,
    proj: &[f32],
    cos: &[f32],
    sin: &[f32],
    qkvg_rows: &mut [bf16],
    q: &mut [f32],
    k_new: &mut [f32],
    v_new: &mut [f32],
) -> Result<(), AneError> {
    let (q_dim, kv_dim) = (l.nh * l.hd, l.nkv * l.hd);
    let rpb = rows_per_block(q.len() / q_dim);
    let blocks: Vec<_> = q
        .chunks_mut(rpb * q_dim)
        .zip(qkvg_rows.chunks_mut(rpb * l.row_stride))
        .zip(k_new.chunks_mut(rpb * kv_dim))
        .zip(v_new.chunks_mut(rpb * kv_dim))
        .collect();
    run_blocks(pool, blocks, |bi, (((q_b, rows_b), k_b), v_b)| {
        for r in 0..q_b.len() / q_dim {
            let t = bi * rpb + r;
            let row = &proj[t * l.total_qkvg..(t + 1) * l.total_qkvg];
            for (dst, &src) in rows_b[r * l.row_stride..(r + 1) * l.row_stride].iter_mut().zip(row) {
                *dst = bf16::from_f32(src);
            }
            let cos_row = &cos[t * l.half..(t + 1) * l.half];
            let sin_row = &sin[t * l.half..(t + 1) * l.half];
            for h in 0..l.nh {
                let dst = &mut q_b[r * q_dim + h * l.hd..r * q_dim + (h + 1) * l.hd];
                rms_norm_in_place(&row[h * l.hd..(h + 1) * l.hd], l.q_norm, l.eps, dst);
                apply_rope_with_tables(dst, cos_row, sin_row, l.half);
            }
            for h in 0..l.nkv {
                let dst = &mut k_b[r * kv_dim + h * l.hd..r * kv_dim + (h + 1) * l.hd];
                rms_norm_in_place(&row[q_dim + h * l.hd..q_dim + (h + 1) * l.hd], l.k_norm, l.eps, dst);
                apply_rope_with_tables(dst, cos_row, sin_row, l.half);
            }
            v_b[r * kv_dim..(r + 1) * kv_dim].copy_from_slice(&row[q_dim + kv_dim..q_dim + 2 * kv_dim]);
        }
        Ok(())
    })
}

/// `silu(g) = g / (1 + exp(-g))` for `g = round_bf16(f16::from_bits(b))`, for every 16-bit pattern `b`. The MLP gate
/// arrives as FP16, so this table gives exactly the value the direct expression would (same expression, computed
/// once per process) without an `exp` per element.
fn silu_table() -> &'static [f32] {
    static TABLE: std::sync::OnceLock<Box<[f32]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=u16::MAX)
            .map(|b| {
                let g = round_bf16_fast(f16::from_bits(b).to_f32());
                g / (1.0f32 + (-g).exp())
            })
            .collect()
    })
}

/// Channels per tile in the surface pack/unpack transposes (tokens per tile is 8).
const IO_TILE_CH: usize = 32;
const IO_TILE_T: usize = 8;

/// Pack row-major `[active, channels]` f32 into channel-first `[channels, bucket]` f16 for channels
/// `ch_base..ch_base + dst_blk.len() / bucket`, zeroing positions `active..bucket`. Element `(t, c)` becomes
/// `f16::from_f32(src[t, c])`, or `f16::from_f32(src[t, c] * scales[t])` with scales: the same expression as
/// `AneIoSurface::write_from_row_major_f32{,_token_scaled}`, so the result is bit-identical. Returns `false` if
/// any packed value is not finite in FP16.
fn pack_block(
    src: &[f32],
    channels: usize,
    active: usize,
    bucket: usize,
    scales: Option<&[f32]>,
    ch_base: usize,
    dst_blk: &mut [f16],
) -> bool {
    let local_ch = dst_blk.len() / bucket;
    let mut finite = true;
    let mut tile = [[f16::ZERO; IO_TILE_T]; IO_TILE_CH];
    for c0 in (0..local_ch).step_by(IO_TILE_CH) {
        let cn = IO_TILE_CH.min(local_ch - c0);
        for t0 in (0..active).step_by(IO_TILE_T) {
            let tn = IO_TILE_T.min(active - t0);
            for dt in 0..tn {
                let t = t0 + dt;
                let row = &src[t * channels + ch_base + c0..t * channels + ch_base + c0 + cn];
                match scales {
                    Some(scales) => {
                        let s = scales[t];
                        for (dc, &x) in row.iter().enumerate() {
                            let h = f16::from_f32(x * s);
                            finite &= h.is_finite();
                            tile[dc][dt] = h;
                        }
                    },
                    None => {
                        for (dc, &x) in row.iter().enumerate() {
                            let h = f16::from_f32(x);
                            finite &= h.is_finite();
                            tile[dc][dt] = h;
                        }
                    },
                }
            }
            for dc in 0..cn {
                let off = (c0 + dc) * bucket + t0;
                dst_blk[off..off + tn].copy_from_slice(&tile[dc][..tn]);
            }
        }
        for dc in 0..cn {
            dst_blk[(c0 + dc) * bucket + active..(c0 + dc + 1) * bucket].fill(f16::ZERO);
        }
    }
    finite
}

/// Unpack channel-first `[channels, bucket]` f16 into row-major rows `t_base..t_base + dst_blk.len() / channels`
/// of `[active, channels]` f32. Element `(t, c)` becomes `src[c, t].to_f32()`, or `src[c, t].to_f32() * (1 / scales[t])`
/// with scales: the same expression as `AneIoSurface::read_to_row_major_f32{,_token_scaled}` (bit-identical).
/// Returns `false` if any value is not finite.
fn unpack_block(
    src: &[f16],
    channels: usize,
    bucket: usize,
    scales: Option<&[f32]>,
    t_base: usize,
    dst_blk: &mut [f32],
) -> bool {
    let local_t = dst_blk.len() / channels;
    let mut finite = true;
    let mut tile = [[0.0f32; IO_TILE_CH]; IO_TILE_T];
    for t0 in (0..local_t).step_by(IO_TILE_T) {
        let tn = IO_TILE_T.min(local_t - t0);
        let mut inv = [1.0f32; IO_TILE_T];
        if let Some(scales) = scales {
            for dt in 0..tn {
                inv[dt] = 1.0f32 / scales[t_base + t0 + dt];
            }
        }
        for c0 in (0..channels).step_by(IO_TILE_CH) {
            let cn = IO_TILE_CH.min(channels - c0);
            for dc in 0..cn {
                let off = (c0 + dc) * bucket + t_base + t0;
                let col = &src[off..off + tn];
                if scales.is_some() {
                    for (dt, &h) in col.iter().enumerate() {
                        let v = h.to_f32() * inv[dt];
                        finite &= v.is_finite();
                        tile[dt][dc] = v;
                    }
                } else {
                    for (dt, &h) in col.iter().enumerate() {
                        let v = h.to_f32();
                        finite &= v.is_finite();
                        tile[dt][dc] = v;
                    }
                }
            }
            for dt in 0..tn {
                let off = (t0 + dt) * channels + c0;
                dst_blk[off..off + cn].copy_from_slice(&tile[dt][..cn]);
            }
        }
    }
    finite
}

/// Parallel, tiled replacement for `AneIoSurface::write_from_row_major_f32{,_token_scaled}` writing into the
/// surface slice `dst` (bit-identical output; see `pack_block`). `pool = None` runs on the caller's thread.
fn pack_channel_first(
    pool: Option<&WorkerPool>,
    src: &[f32],
    channels: usize,
    active: usize,
    bucket: usize,
    scales: Option<&[f32]>,
    dst: &mut [f16],
    stage: &'static str,
) -> Result<(), AneError> {
    if channels == 0 || bucket == 0 || active > bucket || src.len() < active * channels || dst.len() < channels * bucket
    {
        return Err(AneError::ShapeMismatch(format!(
            "{stage}: channels={channels} active={active} bucket={bucket} src={} dst={}",
            src.len(),
            dst.len()
        )));
    }
    if scales.is_some_and(|s| s.len() < active) {
        return Err(AneError::ShapeMismatch(format!("{stage}: fewer token scales than {active} tokens")));
    }
    let dst = &mut dst[..channels * bucket];
    let finite = match pool {
        None => pack_block(src, channels, active, bucket, scales, 0, dst),
        Some(pool) => {
            let ch_per_worker = channels.div_ceil(POOL_WORKERS);
            let all_finite = std::sync::atomic::AtomicBool::new(true);
            pool.for_each_chunk_mut(dst, ch_per_worker * bucket, |w_idx, blk| {
                if !pack_block(src, channels, active, bucket, scales, w_idx * ch_per_worker, blk) {
                    all_finite.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            });
            all_finite.load(std::sync::atomic::Ordering::Relaxed)
        },
    };
    finite.then_some(()).ok_or(AneError::NonFinite {
        stage,
    })
}

/// Parallel, tiled replacement for `AneIoSurface::read_to_row_major_f32{,_token_scaled}` reading the surface
/// slice `src` (bit-identical output; see `unpack_block`). `pool = None` runs on the caller's thread.
fn unpack_channel_first(
    pool: Option<&WorkerPool>,
    src: &[f16],
    channels: usize,
    active: usize,
    bucket: usize,
    scales: Option<&[f32]>,
    dst: &mut [f32],
    stage: &'static str,
) -> Result<(), AneError> {
    if channels == 0 || bucket == 0 || active > bucket || dst.len() < active * channels || src.len() < channels * bucket
    {
        return Err(AneError::ShapeMismatch(format!(
            "{stage}: channels={channels} active={active} bucket={bucket} src={} dst={}",
            src.len(),
            dst.len()
        )));
    }
    if scales.is_some_and(|s| s.len() < active) {
        return Err(AneError::ShapeMismatch(format!("{stage}: fewer token scales than {active} tokens")));
    }
    let dst = &mut dst[..active * channels];
    let finite = match pool {
        None => unpack_block(src, channels, bucket, scales, 0, dst),
        Some(pool) => {
            let rows_per_worker = active.div_ceil(POOL_WORKERS);
            let all_finite = std::sync::atomic::AtomicBool::new(true);
            pool.for_each_chunk_mut(dst, rows_per_worker * channels, |w_idx, blk| {
                if !unpack_block(src, channels, bucket, scales, w_idx * rows_per_worker, blk) {
                    all_finite.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            });
            all_finite.load(std::sync::atomic::Ordering::Relaxed)
        },
    };
    finite.then_some(()).ok_or(AneError::NonFinite {
        stage,
    })
}

/// Validates cross-layer shape invariants the prefill loop relies on (strides, surface reuse, norm widths),
/// before any ANE work. Pure; cheap.
pub(crate) fn validate_coprocessor_shapes(
    model_dim: u32,
    hidden_dim: u32,
    layers: &[AneLfm3LayerWeights],
    output_norm: &[f32],
) -> Result<(), AneError> {
    let mismatch = |msg: String| Err(AneError::ShapeMismatch(msg));
    let (d, hid) = (model_dim as usize, hidden_dim as usize);
    if d == 0 || hid == 0 {
        return mismatch(format!("model_dim ({d}) and hidden_dim ({hid}) must be non-zero"));
    }
    if output_norm.len() != d {
        return mismatch(format!("output_norm length {} != model_dim {d}", output_norm.len()));
    }
    // Every weight here feeds an ANE linear with `rows` outputs, which reads `ane_linear_rows(rows)` rows.
    let need = |surf: &AneIoSurface, rows: usize, cols: usize, what: &str| -> Result<(), AneError> {
        let rows = ane_linear_rows(rows);
        let bytes = rows
            .checked_mul(cols)
            .and_then(|e| e.checked_mul(std::mem::size_of::<f16>()))
            .ok_or_else(|| AneError::ShapeMismatch(format!("{what}: size overflow")))?;
        if surf.byte_len() < bytes {
            return Err(AneError::ShapeMismatch(format!(
                "{what}: surface holds {} bytes, needs {bytes} ({rows}x{cols} fp16)",
                surf.byte_len()
            )));
        }
        Ok(())
    };
    let mut qkvg_width: Option<usize> = None;
    for (i, layer) in layers.iter().enumerate() {
        for (name, norm) in [("mixer_norm", Some(&layer.mixer_norm)), ("mlp_norm", Some(&layer.mlp_norm))] {
            if norm.is_some_and(|n| n.len() != d) {
                return mismatch(format!("layer {i} {name} length != model_dim {d}"));
            }
        }
        for (name, norm) in [("mixer_post_norm", &layer.mixer_post_norm), ("mlp_post_norm", &layer.mlp_post_norm)] {
            if norm.as_ref().is_some_and(|n| n.len() != d) {
                return mismatch(format!("layer {i} {name} length != model_dim {d}"));
            }
        }
        need(&layer.w_up, hid, d, &format!("layer {i} w_up"))?;
        need(&layer.w_gate, hid, d, &format!("layer {i} w_gate"))?;
        need(&layer.w_down, d, hid, &format!("layer {i} w_down"))?;
        match &layer.mixer {
            AneLfm3MixerWeights::ShortConv {
                in_proj_w,
                out_proj_w,
                conv_weights,
                kernel_size,
            } => {
                let ksz = *kernel_size as usize;
                if ksz == 0 || conv_weights.len() != ksz * d {
                    return mismatch(format!(
                        "layer {i} conv_weights length {} != kernel_size {ksz} * model_dim {d}",
                        conv_weights.len()
                    ));
                }
                need(in_proj_w, 3 * d, d, &format!("layer {i} in_proj"))?;
                need(out_proj_w, d, d, &format!("layer {i} out_proj"))?;
            },
            AneLfm3MixerWeights::Attention {
                qkvg_proj_w,
                out_proj_w,
                q_norm,
                k_norm,
                num_heads,
                num_kv_heads,
                head_dim,
                rope_dim,
                ..
            } => {
                let (nh, nkv, hd, rope) =
                    (*num_heads as usize, *num_kv_heads as usize, *head_dim as usize, *rope_dim as usize);
                if nh == 0 || nkv == 0 || hd == 0 || nh % nkv != 0 {
                    return mismatch(format!(
                        "layer {i} invalid heads: num_heads {nh}, num_kv_heads {nkv}, head_dim {hd}"
                    ));
                }
                if nh * hd != d {
                    return mismatch(format!(
                        "layer {i} num_heads*head_dim ({nh}*{hd}) != model_dim {d}; attention output stride assumes equality"
                    ));
                }
                if rope % 2 != 0 || rope > hd {
                    return mismatch(format!("layer {i} rope_dim {rope} must be even and <= head_dim {hd}"));
                }
                if q_norm.len() != hd || k_norm.len() != hd {
                    return mismatch(format!("layer {i} q_norm/k_norm length must equal head_dim {hd}"));
                }
                let width = (nh + 2 * nkv) * hd + nh;
                match qkvg_width {
                    Some(w) if w != width => {
                        return mismatch(format!(
                            "layer {i} qkvg width {width} differs from earlier attention layers ({w}); the shared qkvg output surface assumes one width"
                        ));
                    },
                    _ => qkvg_width = Some(width),
                }
                need(qkvg_proj_w, width, d, &format!("layer {i} qkvg_proj"))?;
                need(out_proj_w, d, d, &format!("layer {i} out_proj"))?;
            },
        }
    }
    Ok(())
}

/// Persistent ANE coprocessor executor for LFM3 batched prefill (`B >= 32`).
pub struct AneLfm3Coprocessor {
    pub model_dim: u32,
    pub hidden_dim: u32,
    pub norm_eps: f32,
    pub layers: Vec<AneLfm3LayerWeights>,
    pub output_norm: Box<[f32]>,
    pub templates: Arc<OrionTemplateCache>,
    pool: WorkerPool,
    _weight_pool: AneLfm3WeightPool,
}

impl AneLfm3Coprocessor {
    pub fn new(
        model_dim: u32,
        hidden_dim: u32,
        norm_eps: f32,
        layers: Vec<AneLfm3LayerWeights>,
        output_norm: Box<[f32]>,
        weight_pool: AneLfm3WeightPool,
    ) -> Result<Self, AneError> {
        validate_coprocessor_shapes(model_dim, hidden_dim, &layers, &output_norm)?;
        if !super::is_available() {
            return Err(AneError::Unavailable("ANE hardware/framework unavailable"));
        }
        Ok(Self {
            pool: WorkerPool::new(POOL_WORKERS)?,
            model_dim,
            hidden_dim,
            norm_eps,
            layers,
            output_norm,
            templates: Arc::new(OrionTemplateCache::new()),
            _weight_pool: weight_pool,
        })
    }

    pub fn warmup_buckets(&self) -> Result<(), AneError> {
        // Pre-compile static Orion templates for S in {64, 256, 512} once per process.
        for &bucket in &super::ANE_SEQ_BUCKETS {
            self.templates.get_or_compile_linear_1x1(self.model_dim, self.hidden_dim, bucket)?;
            self.templates.get_or_compile_linear_1x1(self.hidden_dim, self.model_dim, bucket)?;
            self.templates.get_or_compile_linear_1x1(self.model_dim, 3 * self.model_dim, bucket)?;
            self.templates.get_or_compile_linear_1x1(self.model_dim, self.model_dim, bucket)?;
            // QKVG width for LFM3: (16 + 2*4)*128 + 16 = 3088 (compiled as 3136, see ane_linear_rows)
            if let Some(first_attn) = self.layers.iter().find_map(|l| match &l.mixer {
                AneLfm3MixerWeights::Attention {
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    ..
                } => Some((num_heads + 2 * num_kv_heads) * head_dim + num_heads),
                _ => None,
            }) {
                self.templates.get_or_compile_linear_1x1(self.model_dim, first_attn, bucket)?;
            }
        }
        Ok(())
    }

    /// Runs full 24-layer LFM3 batched prefill over ANE (97%+ FLOPs on ANE, zero GPU lock).
    /// Acquires `arbiter.acquire_sidecar_ane()` when provided so `InteractiveCoder` is never blocked.
    ///
    /// Rejects prompts above [`super::prefill_max_tokens`] before any ANE work, and maps a panic anywhere in
    /// the prefill to `Err` so the caller falls back to Metal.
    pub fn prefill_embeddings(
        &self,
        embeddings: &[f32],
        seq_len: u32,
        arbiter: Option<&GpuPriorityArbiter>,
    ) -> Result<AneLfm3PrefillOutput, AneError> {
        super::check_prefill_len(seq_len as usize, super::prefill_max_tokens())?;
        catch_panic_as_err(|| self.prefill_embeddings_inner(embeddings, seq_len, arbiter))
    }

    fn prefill_embeddings_inner(
        &self,
        embeddings: &[f32],
        seq_len: u32,
        arbiter: Option<&GpuPriorityArbiter>,
    ) -> Result<AneLfm3PrefillOutput, AneError> {
        if seq_len < ANE_PREFILL_MIN_BATCH {
            return Err(AneError::ShapeMismatch(format!(
                "ANE prefill requires B >= {ANE_PREFILL_MIN_BATCH}, got {seq_len}"
            )));
        }
        let d = self.model_dim as usize;
        let hd_mlp = self.hidden_dim as usize;
        if (seq_len as usize).checked_mul(d) != Some(embeddings.len()) {
            return Err(AneError::ShapeMismatch(format!(
                "embeddings length {} != seq_len * model_dim ({seq_len} * {d})",
                embeddings.len()
            )));
        }

        let _ane_guard = arbiter.map(|a| a.acquire_sidecar_ane());
        let prefill_started = std::time::Instant::now();
        let mut ane_time = std::time::Duration::ZERO;
        let mut io_time = std::time::Duration::ZERO;
        let mut attn_time = std::time::Duration::ZERO;
        let mut hidden = embeddings.to_vec();
        let seq = seq_len as usize;
        round_bf16_slice(&mut hidden);

        // Per-layer causal state across S<=512 tiles so 2K–4K dumps maintain exact causality.
        let mut conv_rings: Vec<Vec<f32>> = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                AneLfm3MixerWeights::ShortConv {
                    kernel_size,
                    ..
                } => vec![0.0f32; (*kernel_size as usize).saturating_sub(1) * d],
                _ => Vec::new(),
            })
            .collect();
        let mut kv_caches: Vec<(Vec<f32>, Vec<f32>)> = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                AneLfm3MixerWeights::Attention {
                    num_kv_heads,
                    head_dim,
                    ..
                } => {
                    let kv_w = (*num_kv_heads * *head_dim) as usize;
                    (Vec::with_capacity(seq * kv_w), Vec::with_capacity(seq * kv_w))
                },
                _ => (Vec::new(), Vec::new()),
            })
            .collect();
        let mut layer_states = self
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                AneLfm3MixerWeights::ShortConv {
                    kernel_size,
                    ..
                } => AneLfm3LayerPrefillState::ShortConv {
                    conv_state: vec![bf16::ZERO; kernel_size.saturating_sub(1) as usize * d],
                },
                AneLfm3MixerWeights::Attention {
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    ..
                } => {
                    let row_stride = (num_heads + 2 * num_kv_heads) as usize * *head_dim as usize + *num_heads as usize;
                    AneLfm3LayerPrefillState::Attention {
                        qkvg_rows: vec![bf16::ZERO; seq * row_stride],
                        row_stride,
                    }
                },
            })
            .collect::<Vec<_>>();

        // Precompute RoPE inverse frequencies once per attention layer.
        let inv_freqs: Vec<Vec<f32>> = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                AneLfm3MixerWeights::Attention {
                    rope_dim,
                    rope_base,
                    ..
                } => {
                    let rope_dim = *rope_dim as usize;
                    let half = rope_dim / 2;
                    let inv_rot = 1.0f32 / (rope_dim as f32);
                    (0..half).map(|i| 1.0f32 / rope_base.powf((2 * i) as f32 * inv_rot)).collect()
                },
                _ => Vec::new(),
            })
            .collect();

        // Reusable scratch buffers hoisted outside all chunk/layer loops.
        let max_bucket = MAX_BUCKET;
        let max_qkvg = self
            .layers
            .iter()
            .filter_map(|l| match &l.mixer {
                AneLfm3MixerWeights::Attention {
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    ..
                } => Some(((num_heads + 2 * num_kv_heads) * head_dim + num_heads) as usize),
                _ => None,
            })
            .max()
            .unwrap_or(3 * d);

        let x_surf_512 = AneIoSurface::new_fp16_channel_first(d, max_bucket)?;
        let y_model_512 = new_linear_surface(d, max_bucket)?;
        let y_3d_512 = new_linear_surface(3 * d, max_bucket)?;
        let y_up_512 = new_linear_surface(hd_mlp, max_bucket)?;
        let y_gt_512 = new_linear_surface(hd_mlp, max_bucket)?;
        let y_qkvg_512 = if max_qkvg != 3 * d {
            Some(new_linear_surface(max_qkvg, max_bucket)?)
        } else {
            None
        };

        let mut chunk_normed = vec![0.0f32; max_bucket * d];
        let mut chunk_proj = vec![0.0f32; max_bucket * max_qkvg.max(3 * d)];
        let mut conv_in = vec![0.0f32; (16 + max_bucket) * d];
        let mut q_chunk = vec![0.0f32; max_bucket * d];
        let mut chunk_attn_out = vec![0.0f32; max_bucket * d];
        let mut chunk_out_proj = vec![0.0f32; max_bucket * d];
        let mut chunk_post_normed = vec![0.0f32; max_bucket * d];
        let mut cos_table = Vec::new();
        let mut sin_table = Vec::new();
        let mut token_scales = vec![1.0f32; max_bucket];
        let mut swiglu_scratch = vec![0.0f32; hd_mlp * max_bucket];

        for chunk_start in (0..seq).step_by(max_bucket) {
            let chunk_len = (seq - chunk_start).min(max_bucket);
            let bucket = choose_seq_bucket(chunk_len as u32);
            let bucket_sz = bucket as usize;

            // Reuse pre-allocated 512-wide surfaces when bucket == 512; allocate tight bucket surfaces only for the tail chunk if < 512.
            let tail_surfs = if bucket_sz == max_bucket {
                None
            } else {
                Some((
                    AneIoSurface::new_fp16_channel_first(d, bucket_sz)?,
                    new_linear_surface(d, bucket_sz)?,
                    new_linear_surface(3 * d, bucket_sz)?,
                    new_linear_surface(hd_mlp, bucket_sz)?,
                    new_linear_surface(hd_mlp, bucket_sz)?,
                    if max_qkvg != 3 * d {
                        Some(new_linear_surface(max_qkvg, bucket_sz)?)
                    } else {
                        None
                    },
                ))
            };
            let (x_surf, y_model_surf, y_3d_surf, y_up_surf, y_gt_surf, y_qkvg_opt) = match &tail_surfs {
                Some((a, b, c, u, g, q)) => (a, b, c, u, g, q.as_ref()),
                None => (&x_surf_512, &y_model_512, &y_3d_512, &y_up_512, &y_gt_512, y_qkvg_512.as_ref()),
            };

            // Surface copies run on the pool for chunks large enough to amortise the dispatch (bit-identical either way).
            let io_pool = (chunk_len >= 64).then_some(&self.pool);
            // Per-token CPU work uses the same rule (bit-identical either way).
            let cpu_pool = io_pool;
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let x_slice = &mut hidden[chunk_start * d..(chunk_start + chunk_len) * d];

                // 1. Mixer pre_norm -> [chunk_len, d]
                norm_rows_rounded(
                    cpu_pool,
                    x_slice,
                    &layer.mixer_norm,
                    self.norm_eps,
                    &mut chunk_normed[..chunk_len * d],
                    d,
                )?;
                timed(&mut io_time, || {
                    x_surf.write_f16(|dst| {
                        pack_channel_first(
                            io_pool,
                            &chunk_normed[..chunk_len * d],
                            d,
                            chunk_len,
                            bucket_sz,
                            None,
                            dst,
                            "fp16 pack",
                        )
                    })
                })??;

                // 2. Mixer forward (projections on ANE!)
                match &layer.mixer {
                    AneLfm3MixerWeights::ShortConv {
                        in_proj_w,
                        out_proj_w,
                        conv_weights,
                        kernel_size,
                    } => {
                        let ksz = *kernel_size as usize;
                        timed(&mut ane_time, || {
                            self.templates.eval_linear_1x1(
                                self.model_dim,
                                3 * self.model_dim,
                                bucket,
                                x_surf,
                                in_proj_w,
                                y_3d_surf,
                            )
                        })?;
                        let proj_len = chunk_len * 3 * d;
                        timed(&mut io_time, || {
                            y_3d_surf.read_f16(|src| {
                                unpack_channel_first(
                                    io_pool,
                                    src,
                                    3 * d,
                                    chunk_len,
                                    bucket_sz,
                                    None,
                                    &mut chunk_proj[..proj_len],
                                    "ane output read",
                                )
                            })
                        })??;
                        round_bf16_slice(&mut chunk_proj[..proj_len]);

                        let ring = &mut conv_rings[layer_idx];
                        let hist_len = ksz.saturating_sub(1);
                        let needed_conv = (hist_len + chunk_len) * d;
                        if conv_in.len() < needed_conv {
                            conv_in.resize(needed_conv, 0.0);
                        }
                        conv_in[..hist_len * d].copy_from_slice(ring);
                        conv_gate_inputs(
                            cpu_pool,
                            &chunk_proj[..proj_len],
                            &mut conv_in[hist_len * d..(hist_len + chunk_len) * d],
                            d,
                        )?;
                        if hist_len > 0 {
                            ring.copy_from_slice(&conv_in[chunk_len * d..(chunk_len + hist_len) * d]);
                            if let AneLfm3LayerPrefillState::ShortConv {
                                conv_state,
                            } = &mut layer_states[layer_idx]
                            {
                                for (dst, &src) in conv_state.iter_mut().zip(ring.iter()) {
                                    *dst = bf16::from_f32(src);
                                }
                            }
                        }
                        conv_outputs(
                            cpu_pool,
                            &chunk_proj[..proj_len],
                            &conv_in[..(hist_len + chunk_len) * d],
                            conv_weights,
                            ksz,
                            &mut chunk_attn_out[..chunk_len * d],
                            d,
                        )?;
                        token_scales_then_round(
                            cpu_pool,
                            &mut chunk_attn_out[..chunk_len * d],
                            d,
                            &mut token_scales[..chunk_len],
                        )?;
                        timed(&mut io_time, || {
                            x_surf.write_f16(|dst| {
                                pack_channel_first(
                                    io_pool,
                                    &chunk_attn_out[..chunk_len * d],
                                    d,
                                    chunk_len,
                                    bucket_sz,
                                    Some(&token_scales[..chunk_len]),
                                    dst,
                                    "fp16 pack (token scaled)",
                                )
                            })
                        })??;
                        timed(&mut ane_time, || {
                            self.templates.eval_linear_1x1(
                                self.model_dim,
                                self.model_dim,
                                bucket,
                                x_surf,
                                out_proj_w,
                                y_model_surf,
                            )
                        })?;
                        timed(&mut io_time, || {
                            y_model_surf.read_f16(|src| {
                                unpack_channel_first(
                                    io_pool,
                                    src,
                                    d,
                                    chunk_len,
                                    bucket_sz,
                                    Some(&token_scales[..chunk_len]),
                                    &mut chunk_out_proj[..chunk_len * d],
                                    "ane output read (token scaled)",
                                )
                            })
                        })??;
                    },
                    AneLfm3MixerWeights::Attention {
                        qkvg_proj_w,
                        out_proj_w,
                        q_norm,
                        k_norm,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        rope_dim,
                        rope_base: _,
                        sliding_window,
                    } => {
                        let nh = *num_heads as usize;
                        let nkv = *num_kv_heads as usize;
                        let hd = *head_dim as usize;
                        let half = *rope_dim as usize / 2;
                        let q_dim = nh * hd;
                        let kv_dim = nkv * hd;
                        let total_qkvg = (q_dim + 2 * kv_dim + nh) as u32;
                        let qkvg_out_ref = y_qkvg_opt.unwrap_or(y_3d_surf);
                        timed(&mut ane_time, || {
                            self.templates.eval_linear_1x1(
                                self.model_dim,
                                total_qkvg,
                                bucket,
                                x_surf,
                                qkvg_proj_w,
                                qkvg_out_ref,
                            )
                        })?;
                        let proj_len = chunk_len * total_qkvg as usize;
                        timed(&mut io_time, || {
                            qkvg_out_ref.read_f16(|src| {
                                unpack_channel_first(
                                    io_pool,
                                    src,
                                    total_qkvg as usize,
                                    chunk_len,
                                    bucket_sz,
                                    None,
                                    &mut chunk_proj[..proj_len],
                                    "ane output read",
                                )
                            })
                        })??;
                        round_bf16_slice(&mut chunk_proj[..proj_len]);

                        let gqa_ratio = nh / nkv;
                        let scale = 1.0f32 / (hd as f32).sqrt();
                        let (ref mut k_cache, ref mut v_cache) = kv_caches[layer_idx];
                        let prev_len = k_cache.len() / kv_dim;
                        let AneLfm3LayerPrefillState::Attention {
                            qkvg_rows,
                            row_stride,
                        } = &mut layer_states[layer_idx]
                        else {
                            unreachable!("attention mixer has non-attention ANE state")
                        };

                        // RoPE cos/sin for `[prev_len .. prev_len + chunk_len]`, then per-token q/k norm + RoPE into the
                        // chunk's query rows and new K/V cache rows.
                        cos_table.resize(chunk_len * half, 0.0);
                        sin_table.resize(chunk_len * half, 0.0);
                        // Kept inline and sequential on purpose: the same `sin_cos` loop moved into a helper compiled to
                        // last-bit-different values on real weights (end-to-end prefill hash changed), and this loop costs
                        // only ~26 ms per 4K prefill. See ADR-018.
                        let freqs = &inv_freqs[layer_idx];
                        for t in 0..chunk_len {
                            let pos_f = (prev_len + t) as f32;
                            let cos_row = &mut cos_table[t * half..(t + 1) * half];
                            let sin_row = &mut sin_table[t * half..(t + 1) * half];
                            for (i, &freq) in freqs.iter().enumerate() {
                                let (s, c) = (pos_f * freq).sin_cos();
                                sin_row[i] = s;
                                cos_row[i] = c;
                            }
                        }
                        k_cache.resize((prev_len + chunk_len) * kv_dim, 0.0);
                        v_cache.resize((prev_len + chunk_len) * kv_dim, 0.0);
                        let stride = *row_stride;
                        attn_prep_rows(
                            cpu_pool,
                            &QkvgLayout {
                                nh,
                                nkv,
                                hd,
                                half,
                                total_qkvg: total_qkvg as usize,
                                row_stride: stride,
                                q_norm,
                                k_norm,
                                eps: self.norm_eps,
                            },
                            &chunk_proj[..proj_len],
                            &cos_table,
                            &sin_table,
                            &mut qkvg_rows[chunk_start * stride..(chunk_start + chunk_len) * stride],
                            &mut q_chunk[..chunk_len * q_dim],
                            &mut k_cache[prev_len * kv_dim..],
                            &mut v_cache[prev_len * kv_dim..],
                        )?;

                        // GQA attention (pooled across P-cores for long chunks) + trailing per_head sigmoid gate.
                        let total_qkvg_sz = total_qkvg as usize;
                        let attn = AttnParams {
                            q_chunk: &q_chunk[..chunk_len * q_dim],
                            proj: &chunk_proj[..chunk_len * total_qkvg_sz],
                            k: k_cache.as_slice(),
                            v: v_cache.as_slice(),
                            q_dim,
                            kv_dim,
                            nh,
                            hd,
                            gqa_ratio,
                            scale,
                            prev_len,
                            total_qkvg: total_qkvg_sz,
                            sliding_window: *sliding_window,
                        };
                        let attn_started = std::time::Instant::now();
                        match attention_backend() {
                            AttentionBackend::Accelerate => {
                                run_attention_accelerate(&self.pool, &attn, &mut chunk_attn_out[..chunk_len * q_dim])?
                            },
                            AttentionBackend::Scalar => run_attention(
                                &self.pool,
                                &attn,
                                attention_workers(chunk_len, prev_len),
                                &mut chunk_attn_out[..chunk_len * q_dim],
                            ),
                        }
                        attn_time += attn_started.elapsed();

                        token_scales_then_round(
                            cpu_pool,
                            &mut chunk_attn_out[..chunk_len * d],
                            d,
                            &mut token_scales[..chunk_len],
                        )?;
                        timed(&mut io_time, || {
                            x_surf.write_f16(|dst| {
                                pack_channel_first(
                                    io_pool,
                                    &chunk_attn_out[..chunk_len * d],
                                    d,
                                    chunk_len,
                                    bucket_sz,
                                    Some(&token_scales[..chunk_len]),
                                    dst,
                                    "fp16 pack (token scaled)",
                                )
                            })
                        })??;
                        timed(&mut ane_time, || {
                            self.templates.eval_linear_1x1(
                                self.model_dim,
                                self.model_dim,
                                bucket,
                                x_surf,
                                out_proj_w,
                                y_model_surf,
                            )
                        })?;
                        timed(&mut io_time, || {
                            y_model_surf.read_f16(|src| {
                                unpack_channel_first(
                                    io_pool,
                                    src,
                                    d,
                                    chunk_len,
                                    bucket_sz,
                                    Some(&token_scales[..chunk_len]),
                                    &mut chunk_out_proj[..chunk_len * d],
                                    "ane output read (token scaled)",
                                )
                            })
                        })??;
                    },
                }

                // Residual add 1 (with LFM3 sandwich post_operator_norm when present)
                residual_add_rows(
                    cpu_pool,
                    x_slice,
                    &mut chunk_out_proj[..chunk_len * d],
                    &mut chunk_post_normed[..chunk_len * d],
                    layer.mixer_post_norm.as_deref(),
                    self.norm_eps,
                    d,
                )?;

                // 3. MLP pre_norm -> ANE `linear_1x1` projections (w_up, w_gate, w_down) -> Residual add 2
                norm_rows_rounded(
                    cpu_pool,
                    x_slice,
                    &layer.mlp_norm,
                    self.norm_eps,
                    &mut chunk_normed[..chunk_len * d],
                    d,
                )?;
                timed(&mut io_time, || {
                    x_surf.write_f16(|dst| {
                        pack_channel_first(
                            io_pool,
                            &chunk_normed[..chunk_len * d],
                            d,
                            chunk_len,
                            bucket_sz,
                            None,
                            dst,
                            "fp16 pack",
                        )
                    })
                })??;
                timed(&mut ane_time, || {
                    self.templates.eval_linear_1x1(
                        self.model_dim,
                        self.hidden_dim,
                        bucket,
                        x_surf,
                        &layer.w_up,
                        y_up_surf,
                    )
                })?;
                timed(&mut ane_time, || {
                    self.templates.eval_linear_1x1(
                        self.model_dim,
                        self.hidden_dim,
                        bucket,
                        x_surf,
                        &layer.w_gate,
                        y_gt_surf,
                    )
                })?;
                // Compute SiLU(gate) * up with per-token dynamic FP16 rescaling for `w_down` across 4 P-cores.
                let mut mlp_tok_max = [0.0f32; MAX_BUCKET];
                let mlp_pool = (chunk_len >= 64).then_some(&self.pool);
                y_gt_surf.read_f16(|gt_src| {
                    y_up_surf.read_f16(|up_src| {
                        swiglu_products(
                            mlp_pool,
                            &gt_src[..hd_mlp * bucket_sz],
                            &up_src[..hd_mlp * bucket_sz],
                            hd_mlp,
                            bucket_sz,
                            chunk_len,
                            &mut swiglu_scratch[..hd_mlp * chunk_len],
                            &mut mlp_tok_max,
                        )
                    })?
                })??;
                for t in 0..chunk_len {
                    token_scales[t] = token_scale(mlp_tok_max[t], 0.25, 2048.0);
                }
                let scales_ref = &token_scales[..chunk_len];
                y_up_surf.write_f16(|up_dst| {
                    swiglu_repack(
                        mlp_pool,
                        &swiglu_scratch[..hd_mlp * chunk_len],
                        scales_ref,
                        &mut up_dst[..hd_mlp * bucket_sz],
                        hd_mlp,
                        bucket_sz,
                        chunk_len,
                    )
                })??;
                timed(&mut ane_time, || {
                    self.templates.eval_linear_1x1(
                        self.hidden_dim,
                        self.model_dim,
                        bucket,
                        y_up_surf,
                        &layer.w_down,
                        y_model_surf,
                    )
                })?;

                timed(&mut io_time, || {
                    y_model_surf.read_f16(|src| {
                        unpack_channel_first(
                            io_pool,
                            src,
                            d,
                            chunk_len,
                            bucket_sz,
                            Some(&token_scales[..chunk_len]),
                            &mut chunk_out_proj[..chunk_len * d],
                            "ane output read (token scaled)",
                        )
                    })
                })??;
                residual_add_rows(
                    cpu_pool,
                    x_slice,
                    &mut chunk_out_proj[..chunk_len * d],
                    &mut chunk_post_normed[..chunk_len * d],
                    layer.mlp_post_norm.as_deref(),
                    self.norm_eps,
                    d,
                )?;
            }
        }

        // 4. Final output RMSNorm
        let mut final_hidden = vec![0.0f32; seq * d];
        for t in 0..seq {
            rms_norm_in_place(
                &hidden[t * d..(t + 1) * d],
                &self.output_norm,
                self.norm_eps,
                &mut final_hidden[t * d..(t + 1) * d],
            );
        }

        if prefill_hash_enabled() {
            eprintln!(
                "[ane] prefill output hash: {seq} tokens {:016x}",
                prefill_output_hash(&final_hidden, &layer_states)
            );
        }

        Ok(AneLfm3PrefillOutput {
            final_hidden,
            layer_states,
            sequence_length: seq,
            tokens_processed: seq,
            compiler_invocations: self.templates.compile_count(),
            timings: AnePrefillTimings {
                total: prefill_started.elapsed(),
                ane: ane_time,
                io: io_time,
                attn: attn_time,
            },
        })
    }
}

#[cfg(test)]
#[path = "../../../unit/backends/ane/lfm3_prefill_test.rs"]
mod tests;
