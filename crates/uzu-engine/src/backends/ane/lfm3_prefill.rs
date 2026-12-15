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
    orion_compiler::{OrionTemplateCache, choose_seq_bucket},
};
use crate::engine::governor::{
    GpuPriorityArbiter, MemoryGovernor, MemoryGovernorError, MemoryReservationGuard, ModelRole,
};
use crate::safetensors_ollama::{cpu_e4m3_to_f32, cpu_e8m0_to_f32};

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
    let surf = AneIoSurface::new_fp16_channel_first(rows, cols)?;
    surf.write_f16(|dst| {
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
                    row_dst[c] = f16::from_f32(w);
                }
            }
        }
    });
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
    let surf = AneIoSurface::new_fp16_channel_first(rows, cols)?;
    surf.write_f16(|dst| {
        for (dst_elem, &src_elem) in dst[..rows * cols].iter_mut().zip(weights.iter()) {
            *dst_elem = f16::from_f32(src_elem.to_f32());
        }
    });
    Ok(Arc::new(surf))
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

/// Persistent ANE coprocessor executor for LFM3 batched prefill (`B >= 32`).
pub struct AneLfm3Coprocessor {
    pub model_dim: u32,
    pub hidden_dim: u32,
    pub norm_eps: f32,
    pub layers: Vec<AneLfm3LayerWeights>,
    pub output_norm: Box<[f32]>,
    pub templates: Arc<OrionTemplateCache>,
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
        if !super::is_available() {
            return Err(AneError::Unavailable("ANE hardware/framework unavailable"));
        }
        Ok(Self {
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
            // QKVG width for LFM3: (16 + 2*4)*128 + 16 = 3088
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
    pub fn prefill_embeddings(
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
        if embeddings.len() != (seq_len as usize) * d {
            return Err(AneError::ShapeMismatch(format!(
                "embeddings length {} != seq_len * model_dim ({seq_len} * {d})",
                embeddings.len()
            )));
        }

        let _ane_guard = arbiter.map(|a| a.acquire_sidecar_ane());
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
        let max_bucket = 512usize;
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
        let y_model_512 = AneIoSurface::new_fp16_channel_first(d, max_bucket)?;
        let y_3d_512 = AneIoSurface::new_fp16_channel_first(3 * d, max_bucket)?;
        let y_up_512 = AneIoSurface::new_fp16_channel_first(hd_mlp, max_bucket)?;
        let y_gt_512 = AneIoSurface::new_fp16_channel_first(hd_mlp, max_bucket)?;
        let y_qkvg_512 = if max_qkvg != 3 * d {
            Some(AneIoSurface::new_fp16_channel_first(max_qkvg, max_bucket)?)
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
                    AneIoSurface::new_fp16_channel_first(d, bucket_sz)?,
                    AneIoSurface::new_fp16_channel_first(3 * d, bucket_sz)?,
                    AneIoSurface::new_fp16_channel_first(hd_mlp, bucket_sz)?,
                    AneIoSurface::new_fp16_channel_first(hd_mlp, bucket_sz)?,
                    if max_qkvg != 3 * d {
                        Some(AneIoSurface::new_fp16_channel_first(max_qkvg, bucket_sz)?)
                    } else {
                        None
                    },
                ))
            };
            let (x_surf, y_model_surf, y_3d_surf, y_up_surf, y_gt_surf, y_qkvg_opt) = match &tail_surfs {
                Some((a, b, c, u, g, q)) => (a, b, c, u, g, q.as_ref()),
                None => (&x_surf_512, &y_model_512, &y_3d_512, &y_up_512, &y_gt_512, y_qkvg_512.as_ref()),
            };

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let x_slice = &mut hidden[chunk_start * d..(chunk_start + chunk_len) * d];

                // 1. Mixer pre_norm -> [chunk_len, d]
                for t in 0..chunk_len {
                    rms_norm_in_place(
                        &x_slice[t * d..(t + 1) * d],
                        &layer.mixer_norm,
                        self.norm_eps,
                        &mut chunk_normed[t * d..(t + 1) * d],
                    );
                }
                round_bf16_slice(&mut chunk_normed[..chunk_len * d]);
                x_surf.write_from_row_major_f32(&chunk_normed[..chunk_len * d], d, chunk_len, bucket_sz);

                // 2. Mixer forward (projections on ANE!)
                match &layer.mixer {
                    AneLfm3MixerWeights::ShortConv {
                        in_proj_w,
                        out_proj_w,
                        conv_weights,
                        kernel_size,
                    } => {
                        let ksz = *kernel_size as usize;
                        self.templates.eval_linear_1x1(
                            self.model_dim,
                            3 * self.model_dim,
                            bucket,
                            x_surf,
                            in_proj_w,
                            y_3d_surf,
                        )?;
                        let proj_len = chunk_len * 3 * d;
                        y_3d_surf.read_to_row_major_f32(&mut chunk_proj[..proj_len], 3 * d, chunk_len, bucket_sz);
                        round_bf16_slice(&mut chunk_proj[..proj_len]);

                        let ring = &mut conv_rings[layer_idx];
                        let hist_len = ksz.saturating_sub(1);
                        let needed_conv = (hist_len + chunk_len) * d;
                        if conv_in.len() < needed_conv {
                            conv_in.resize(needed_conv, 0.0);
                        }
                        conv_in[..hist_len * d].copy_from_slice(ring);
                        for t in 0..chunk_len {
                            let row = &chunk_proj[t * 3 * d..(t + 1) * 3 * d];
                            let dst = &mut conv_in[(hist_len + t) * d..(hist_len + t + 1) * d];
                            let (pre_gate, x_in) = (&row[..d], &row[2 * d..3 * d]);
                            for ch in 0..d {
                                dst[ch] = round_bf16_fast(x_in[ch] * pre_gate[ch]);
                            }
                        }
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
                        for t in 0..chunk_len {
                            let row = &chunk_proj[t * 3 * d..(t + 1) * 3 * d];
                            let post_gate = &row[d..2 * d];
                            let out_row = &mut chunk_attn_out[t * d..(t + 1) * d];
                            out_row.fill(0.0);
                            // `conv_weights` stored as `[ksz, d]` for contiguous NEON vectorization across `0..d`.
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
                                for ((o, &w), &x) in
                                    co.into_remainder().iter_mut().zip(cw.remainder()).zip(ci.remainder())
                                {
                                    *o += w * x;
                                }
                            }
                            for ch in 0..d {
                                out_row[ch] = round_bf16_fast(out_row[ch] * post_gate[ch]);
                            }
                        }
                        for t in 0..chunk_len {
                            let row = &chunk_attn_out[t * d..(t + 1) * d];
                            let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                            token_scales[t] = if max_abs > 1e-6 {
                                (32.0f32 / max_abs).clamp(1.0, 4096.0)
                            } else {
                                1.0
                            };
                        }
                        round_bf16_slice(&mut chunk_attn_out[..chunk_len * d]);
                        x_surf.write_from_row_major_f32_token_scaled(
                            &chunk_attn_out[..chunk_len * d],
                            d,
                            chunk_len,
                            bucket_sz,
                            &token_scales[..chunk_len],
                        );
                        self.templates.eval_linear_1x1(
                            self.model_dim,
                            self.model_dim,
                            bucket,
                            x_surf,
                            out_proj_w,
                            y_model_surf,
                        )?;
                        y_model_surf.read_to_row_major_f32_token_scaled(
                            &mut chunk_out_proj[..chunk_len * d],
                            d,
                            chunk_len,
                            bucket_sz,
                            &token_scales[..chunk_len],
                        );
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
                        self.templates.eval_linear_1x1(
                            self.model_dim,
                            total_qkvg,
                            bucket,
                            x_surf,
                            qkvg_proj_w,
                            qkvg_out_ref,
                        )?;
                        let proj_len = chunk_len * total_qkvg as usize;
                        qkvg_out_ref.read_to_row_major_f32(
                            &mut chunk_proj[..proj_len],
                            total_qkvg as usize,
                            chunk_len,
                            bucket_sz,
                        );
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

                        // Precompute cos/sin table for `[prev_len .. prev_len + chunk_len]` once per chunk.
                        let freqs = &inv_freqs[layer_idx];
                        cos_table.resize(chunk_len * half, 0.0);
                        sin_table.resize(chunk_len * half, 0.0);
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

                        for t in 0..chunk_len {
                            let row = &chunk_proj[t * total_qkvg as usize..(t + 1) * total_qkvg as usize];
                            let dst_base = (chunk_start + t) * *row_stride;
                            for (dst, &src) in qkvg_rows[dst_base..dst_base + *row_stride].iter_mut().zip(row) {
                                *dst = bf16::from_f32(src);
                            }
                            let cos_row = &cos_table[t * half..(t + 1) * half];
                            let sin_row = &sin_table[t * half..(t + 1) * half];
                            for h in 0..nh {
                                let src = &row[h * hd..(h + 1) * hd];
                                let dst = &mut q_chunk[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                                rms_norm_in_place(src, q_norm, self.norm_eps, dst);
                                apply_rope_with_tables(dst, cos_row, sin_row, half);
                            }
                            let k_start = k_cache.len();
                            k_cache.resize(k_start + kv_dim, 0.0);
                            for h in 0..nkv {
                                let src = &row[q_dim + h * hd..q_dim + (h + 1) * hd];
                                let dst = &mut k_cache[k_start + h * hd..k_start + (h + 1) * hd];
                                rms_norm_in_place(src, k_norm, self.norm_eps, dst);
                                apply_rope_with_tables(dst, cos_row, sin_row, half);
                            }
                            v_cache.extend_from_slice(&row[q_dim + kv_dim..q_dim + 2 * kv_dim]);
                        }

                        // Parallel GQA attention across P-cores (`<= 4` threads) + trailing per_head sigmoid gate.
                        let total_qkvg_sz = total_qkvg as usize;
                        let workers = if chunk_len >= 64 && (prev_len + chunk_len) >= 256 {
                            4
                        } else {
                            1
                        };
                        let rows_per_worker = chunk_len.div_ceil(workers);
                        let q_chunk_slice = &q_chunk[..chunk_len * q_dim];
                        let proj_slice = &chunk_proj[..chunk_len * total_qkvg_sz];
                        let k_ref = k_cache.as_slice();
                        let v_ref = v_cache.as_slice();
                        let out_slice = &mut chunk_attn_out[..chunk_len * q_dim];
                        let run_attn_range = |t_base: usize, out_block: &mut [f32]| {
                            let local_rows = out_block.len() / q_dim;
                            let mut scores = Vec::with_capacity(prev_len + t_base + local_rows + 1);
                            for dt in 0..local_rows {
                                let t = t_base + dt;
                                let row = &proj_slice[t * total_qkvg_sz..(t + 1) * total_qkvg_sz];
                                let gate_row = &row[q_dim + 2 * kv_dim..q_dim + 2 * kv_dim + nh];
                                let q_pos = prev_len + t;
                                let k_begin = sliding_window
                                    .map(|w| q_pos.saturating_sub((w as usize).saturating_sub(1)))
                                    .unwrap_or(0);
                                let k_end = q_pos + 1;
                                let win_len = k_end - k_begin;
                                scores.resize(win_len, 0.0);
                                let q_row = &q_chunk_slice[t * q_dim..(t + 1) * q_dim];
                                let out_row = &mut out_block[dt * q_dim..(dt + 1) * q_dim];
                                out_row.fill(0.0);
                                for h in 0..nh {
                                    let kv_h = h / gqa_ratio;
                                    let q_h = &q_row[h * hd..(h + 1) * hd];
                                    let mut max_s = f32::NEG_INFINITY;
                                    for (step, kp) in (k_begin..k_end).enumerate() {
                                        let k_h = &k_ref[kp * kv_dim + kv_h * hd..kp * kv_dim + (kv_h + 1) * hd];
                                        let s = dot_f32_simd(q_h, k_h) * scale;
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
                                        let v_h = &v_ref[kp * kv_dim + kv_h * hd..kp * kv_dim + (kv_h + 1) * hd];
                                        axpy_f32_simd(out_h, p, v_h);
                                    }
                                }
                            }
                        };
                        if workers == 1 {
                            run_attn_range(0, out_slice);
                        } else {
                            std::thread::scope(|scope| {
                                for (w_idx, out_block) in out_slice.chunks_mut(rows_per_worker * q_dim).enumerate() {
                                    let t_base = w_idx * rows_per_worker;
                                    scope.spawn(move || run_attn_range(t_base, out_block));
                                }
                            });
                        }

                        for t in 0..chunk_len {
                            let row = &chunk_attn_out[t * d..(t + 1) * d];
                            let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                            token_scales[t] = if max_abs > 1e-6 {
                                (32.0f32 / max_abs).clamp(1.0, 4096.0)
                            } else {
                                1.0
                            };
                        }
                        round_bf16_slice(&mut chunk_attn_out[..chunk_len * d]);
                        x_surf.write_from_row_major_f32_token_scaled(
                            &chunk_attn_out[..chunk_len * d],
                            d,
                            chunk_len,
                            bucket_sz,
                            &token_scales[..chunk_len],
                        );
                        self.templates.eval_linear_1x1(
                            self.model_dim,
                            self.model_dim,
                            bucket,
                            x_surf,
                            out_proj_w,
                            y_model_surf,
                        )?;
                        y_model_surf.read_to_row_major_f32_token_scaled(
                            &mut chunk_out_proj[..chunk_len * d],
                            d,
                            chunk_len,
                            bucket_sz,
                            &token_scales[..chunk_len],
                        );
                    },
                }

                // Residual add 1 (with LFM3 sandwich post_operator_norm when present)
                round_bf16_slice(&mut chunk_out_proj[..chunk_len * d]);
                if let Some(post_norm) = &layer.mixer_post_norm {
                    for t in 0..chunk_len {
                        rms_norm_in_place(
                            &chunk_out_proj[t * d..(t + 1) * d],
                            post_norm,
                            self.norm_eps,
                            &mut chunk_post_normed[t * d..(t + 1) * d],
                        );
                    }
                    round_bf16_slice(&mut chunk_post_normed[..chunk_len * d]);
                    for (h, &delta) in x_slice.iter_mut().zip(chunk_post_normed[..chunk_len * d].iter()) {
                        *h += delta;
                    }
                } else {
                    for (h, &delta) in x_slice.iter_mut().zip(chunk_out_proj[..chunk_len * d].iter()) {
                        *h += delta;
                    }
                }
                round_bf16_slice(x_slice);

                // 3. MLP pre_norm -> ANE `linear_1x1` projections (w_up, w_gate, w_down) -> Residual add 2
                for t in 0..chunk_len {
                    rms_norm_in_place(
                        &x_slice[t * d..(t + 1) * d],
                        &layer.mlp_norm,
                        self.norm_eps,
                        &mut chunk_normed[t * d..(t + 1) * d],
                    );
                }
                round_bf16_slice(&mut chunk_normed[..chunk_len * d]);
                x_surf.write_from_row_major_f32(&chunk_normed[..chunk_len * d], d, chunk_len, bucket_sz);
                self.templates.eval_linear_1x1(
                    self.model_dim,
                    self.hidden_dim,
                    bucket,
                    x_surf,
                    &layer.w_up,
                    y_up_surf,
                )?;
                self.templates.eval_linear_1x1(
                    self.model_dim,
                    self.hidden_dim,
                    bucket,
                    x_surf,
                    &layer.w_gate,
                    y_gt_surf,
                )?;
                // Compute SiLU(gate) * up with per-token dynamic FP16 rescaling for `w_down` across 4 P-cores.
                let mut mlp_tok_max = [0.0f32; 512];
                let mlp_workers = if chunk_len >= 64 {
                    4
                } else {
                    1
                };
                let ch_per_worker = hd_mlp.div_ceil(mlp_workers);
                y_gt_surf.read_f16(|gt_src| {
                    y_up_surf.read_f16(|up_src| {
                        let gt_used = &gt_src[..hd_mlp * bucket_sz];
                        let up_used = &up_src[..hd_mlp * bucket_sz];
                        let scratch_used = &mut swiglu_scratch[..hd_mlp * chunk_len];
                        if mlp_workers == 1 {
                            for ch in 0..hd_mlp {
                                let row_off = ch * bucket_sz;
                                let dst_row = &mut scratch_used[ch * chunk_len..(ch + 1) * chunk_len];
                                for t in 0..chunk_len {
                                    let idx = row_off + t;
                                    let g = round_bf16_fast(gt_used[idx].to_f32());
                                    let u = round_bf16_fast(up_used[idx].to_f32());
                                    let prod = round_bf16_fast(u * (g / (1.0f32 + (-g).exp())));
                                    dst_row[t] = prod;
                                    let a = prod.abs();
                                    if a > mlp_tok_max[t] {
                                        mlp_tok_max[t] = a;
                                    }
                                }
                            }
                        } else {
                            let mut partials = [[0.0f32; 512]; 4];
                            std::thread::scope(|scope| {
                                for ((w_idx, dst_blk), max_blk) in scratch_used
                                    .chunks_mut(ch_per_worker * chunk_len)
                                    .enumerate()
                                    .zip(partials.iter_mut())
                                {
                                    let ch_base = w_idx * ch_per_worker;
                                    let local_ch = dst_blk.len() / chunk_len;
                                    scope.spawn(move || {
                                        for dch in 0..local_ch {
                                            let row_off = (ch_base + dch) * bucket_sz;
                                            let dst_row = &mut dst_blk[dch * chunk_len..(dch + 1) * chunk_len];
                                            for t in 0..chunk_len {
                                                let idx = row_off + t;
                                                let g = round_bf16_fast(gt_used[idx].to_f32());
                                                let u = round_bf16_fast(up_used[idx].to_f32());
                                                let prod = round_bf16_fast(u * (g / (1.0f32 + (-g).exp())));
                                                dst_row[t] = prod;
                                                let a = prod.abs();
                                                if a > max_blk[t] {
                                                    max_blk[t] = a;
                                                }
                                            }
                                        }
                                    });
                                }
                            });
                            for partial in &partials[..mlp_workers] {
                                for t in 0..chunk_len {
                                    if partial[t] > mlp_tok_max[t] {
                                        mlp_tok_max[t] = partial[t];
                                    }
                                }
                            }
                        }
                    });
                });
                for t in 0..chunk_len {
                    let m = mlp_tok_max[t];
                    token_scales[t] = if m > 1e-6 {
                        (32.0f32 / m).clamp(0.25, 2048.0)
                    } else {
                        1.0
                    };
                }
                let scales_ref = &token_scales[..chunk_len];
                y_up_surf.write_f16(|up_dst| {
                    let up_used = &mut up_dst[..hd_mlp * bucket_sz];
                    let scratch_used = &swiglu_scratch[..hd_mlp * chunk_len];
                    if mlp_workers == 1 {
                        for ch in 0..hd_mlp {
                            let row_off = ch * bucket_sz;
                            let src_row = &scratch_used[ch * chunk_len..(ch + 1) * chunk_len];
                            for t in 0..chunk_len {
                                up_used[row_off + t] = f16::from_f32(src_row[t] * scales_ref[t]);
                            }
                        }
                    } else {
                        std::thread::scope(|scope| {
                            for (w_idx, dst_blk) in up_used.chunks_mut(ch_per_worker * bucket_sz).enumerate() {
                                let ch_base = w_idx * ch_per_worker;
                                let local_ch = dst_blk.len() / bucket_sz;
                                scope.spawn(move || {
                                    for dch in 0..local_ch {
                                        let src_row =
                                            &scratch_used[(ch_base + dch) * chunk_len..(ch_base + dch + 1) * chunk_len];
                                        let dst_row = &mut dst_blk[dch * bucket_sz..dch * bucket_sz + chunk_len];
                                        for t in 0..chunk_len {
                                            dst_row[t] = f16::from_f32(src_row[t] * scales_ref[t]);
                                        }
                                    }
                                });
                            }
                        });
                    }
                });
                self.templates.eval_linear_1x1(
                    self.hidden_dim,
                    self.model_dim,
                    bucket,
                    y_up_surf,
                    &layer.w_down,
                    y_model_surf,
                )?;

                y_model_surf.read_to_row_major_f32_token_scaled(
                    &mut chunk_out_proj[..chunk_len * d],
                    d,
                    chunk_len,
                    bucket_sz,
                    &token_scales[..chunk_len],
                );
                round_bf16_slice(&mut chunk_out_proj[..chunk_len * d]);
                if let Some(post_norm) = &layer.mlp_post_norm {
                    for t in 0..chunk_len {
                        rms_norm_in_place(
                            &chunk_out_proj[t * d..(t + 1) * d],
                            post_norm,
                            self.norm_eps,
                            &mut chunk_post_normed[t * d..(t + 1) * d],
                        );
                    }
                    round_bf16_slice(&mut chunk_post_normed[..chunk_len * d]);
                    for (h, &delta) in x_slice.iter_mut().zip(chunk_post_normed[..chunk_len * d].iter()) {
                        *h += delta;
                    }
                } else {
                    for (h, &delta) in x_slice.iter_mut().zip(chunk_out_proj[..chunk_len * d].iter()) {
                        *h += delta;
                    }
                }
                round_bf16_slice(x_slice);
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

        Ok(AneLfm3PrefillOutput {
            final_hidden,
            layer_states,
            sequence_length: seq,
            tokens_processed: seq,
            compiler_invocations: self.templates.compile_count(),
        })
    }
}
