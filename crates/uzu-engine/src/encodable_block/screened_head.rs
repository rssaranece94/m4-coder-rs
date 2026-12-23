//! Exact "screened" LM head for greedy decoding (opt-in via `UZU_SCREENED_HEAD`, see
//! [`crate::engine::screened_head_config`]).
//!
//! The final readout (`logits = x · Wᵀ` over the whole vocabulary) is memory bound. At load time we build a cheap NVFP4
//! copy `Q` of the head together with a per-row bound `c_r`. Per pass:
//!
//! 1. screen: `s[b, r] = x_b · q_r` for every row with the NVFP4 `MicrofloatGemv` (f32 output);
//! 2. `ScreenedHeadRowBound`: `nx_b = ‖x_b‖ (1 + 2^-10)`, `L_b = max_r (s[b, r] - c_r nx_b)`;
//! 3. `ScreenedHeadMark`: row `r` survives iff `bf16(s[b, r] + c_r nx_b) >= bf16(L_b)` for ANY batch row `b`; it writes
//!    ONE positional index list `[vocab]` shared by all batch rows (the union of the survivors);
//! 4. the exact readout is run through the existing gathered path with that list, so survivors land at their own
//!    vocabulary position and pruned rows are never computed or written. With one row this is the plain gathered
//!    readout. With 2..=8 rows the gathered `MicrofloatGemv` runs in shared mode with the same input-row tile as the
//!    full readout, so each computed logit is bitwise equal to the full readout's (see [`ScreenedHead::supports_rows`]);
//! 5. `ScreenedHeadFill` writes `-inf` into every pruned position.
//!
//! # Why the result is exact
//!
//! `c_r = e_r + 2^-8 n_r` with `e_r = ‖w_r - q_r‖₂` and `n_r = ‖w_r‖₂` (computed in f64, rounded up in f32). For the
//! exact logit `l_r = x·w_r = x·q_r + x·(w_r - q_r)` Cauchy–Schwarz gives `|l_r - x·q_r| <= e_r ‖x‖`; the `2^-8 n_r ‖x‖`
//! term covers the f32 / half-dot accumulation error of both the screen GEMV and the exact readout, and the
//! `(1 + 2^-10)` factor on `‖x‖` covers the error of `nx` itself. Hence `l_r <= s_r + c_r nx` and `l_r >= s_r - c_r nx`
//! for every row. The true maximum satisfies `l_max >= max_r (s_r - c_r nx) = L_b`. Rounding to bf16 is monotone, so a
//! row whose bf16-rounded logit equals the bf16 maximum (including a tie at a lower index) has
//! `bf16(s_r + c_r nx) >= bf16(l_r) = bf16(l_max) >= bf16(L_b)` and therefore survives. Greedy argmax over the
//! `-inf`-filled logits (lowest index wins ties) returns exactly the token the full readout returns.

use half::bf16;
use parking_lot::Mutex;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, Kernels,
        gpu_types::microfloat::MicrofloatFormat,
        kernel::{
            ScreenedHeadFillKernel, ScreenedHeadMarkKernel, ScreenedHeadRowBoundKernel,
            matmul::{MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulKernel, MatmulOutput, MicrofloatB},
        },
    },
    config::weight_matrix::{AnyWeightMatrixSpec, Layout, microfloat_spec::MicrofloatScaleMode},
    data_type::DataType,
    safetensors::{ParameterLoaderError, ParameterTree},
    safetensors_ollama::{cpu_e4m3_to_f32, cpu_e8m0_to_f32, cpu_fp4_to_f32},
};

/// Group size of the NVFP4 screen.
pub const SCREEN_GROUP: usize = 16;
const FP4_GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

// ---------------------------------------------------------------------------------------------------------------------
// CPU references of the selection rule (also what the CPU backend kernels run).
// ---------------------------------------------------------------------------------------------------------------------

/// `(nx, L)` for one batch row: `nx = ‖x‖ (1 + 2^-10)` and `L = max_r (screen[r] - bound[r] nx)`.
pub fn row_bound_reference(
    x: impl Iterator<Item = f32>,
    screen: &[f32],
    bound: &[f32],
) -> (f32, f32) {
    let mut sum = 0.0f32;
    for v in x {
        sum = v.mul_add(v, sum);
    }
    let nx = sum.sqrt() * (1.0 + 1.0 / 1024.0);
    let lower = screen.iter().zip(bound).map(|(s, c)| s - c * nx).fold(f32::NEG_INFINITY, f32::max);
    (nx, lower)
}

/// The survival rule: `bf16_rne(screen + bound * nx) >= bf16_rne(lower)`.
pub fn survives(
    screen: f32,
    bound: f32,
    nx: f32,
    lower: f32,
) -> bool {
    let hi = screen + bound * nx;
    bf16::from_f32(hi).to_f32() >= bf16::from_f32(lower).to_f32()
}

// ---------------------------------------------------------------------------------------------------------------------
// Host side: head dequantization and NVFP4 quantization.
// ---------------------------------------------------------------------------------------------------------------------

/// The head's rows exactly as the GPU readout reads them (stored row order).
pub enum HeadSource {
    Dense {
        data_type: DataType,
        rows: usize,
        cols: usize,
        bytes: Vec<u8>,
    },
    Microfloat {
        format: MicrofloatFormat,
        rows: usize,
        cols: usize,
        codes: Vec<u8>,
        scales: Vec<u8>,
        global_scale: f32,
    },
}

impl HeadSource {
    pub fn rows(&self) -> usize {
        match self {
            Self::Dense {
                rows,
                ..
            }
            | Self::Microfloat {
                rows,
                ..
            } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Dense {
                cols,
                ..
            }
            | Self::Microfloat {
                cols,
                ..
            } => *cols,
        }
    }

    /// Dequantizes one row to f32 the way the GPU readout sees it.
    pub fn row_f32(
        &self,
        row: usize,
        out: &mut [f32],
    ) {
        match self {
            Self::Dense {
                data_type,
                cols,
                bytes,
                ..
            } => match data_type {
                DataType::BF16 => {
                    for (c, o) in out.iter_mut().enumerate() {
                        let i = (row * cols + c) * 2;
                        *o = bf16::from_le_bytes([bytes[i], bytes[i + 1]]).to_f32();
                    }
                },
                DataType::F16 => {
                    for (c, o) in out.iter_mut().enumerate() {
                        let i = (row * cols + c) * 2;
                        *o = half::f16::from_le_bytes([bytes[i], bytes[i + 1]]).to_f32();
                    }
                },
                DataType::F32 => {
                    for (c, o) in out.iter_mut().enumerate() {
                        let i = (row * cols + c) * 4;
                        *o = f32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
                    }
                },
                other => unreachable!("dense head data type {other:?} is rejected at load"),
            },
            Self::Microfloat {
                format,
                cols,
                codes,
                scales,
                global_scale,
                ..
            } => match format {
                MicrofloatFormat::Mxfp8 => {
                    let groups = cols / 32;
                    for (c, o) in out.iter_mut().enumerate() {
                        let scale = cpu_e8m0_to_f32(scales[row * groups + c / 32]);
                        *o = cpu_e4m3_to_f32(codes[row * cols + c]) * scale;
                    }
                },
                MicrofloatFormat::Mxfp4 => {
                    let (groups, row_bytes) = (cols / 32, cols / 2);
                    for (c, o) in out.iter_mut().enumerate() {
                        let byte = codes[row * row_bytes + c / 2];
                        let nibble = if c % 2 == 0 {
                            byte & 0xF
                        } else {
                            byte >> 4
                        };
                        *o = cpu_fp4_to_f32(nibble) * cpu_e8m0_to_f32(scales[row * groups + c / 32]);
                    }
                },
                MicrofloatFormat::Nvfp4 => {
                    let (groups, row_bytes) = (cols / 16, cols / 2);
                    for (c, o) in out.iter_mut().enumerate() {
                        let byte = codes[row * row_bytes + c / 2];
                        let nibble = if c % 2 == 0 {
                            byte & 0xF
                        } else {
                            byte >> 4
                        };
                        *o = cpu_fp4_to_f32(nibble) * cpu_e4m3_to_f32(scales[row * groups + c / 16]) * global_scale;
                    }
                },
            },
        }
    }
}

pub enum HeadReadError<B: Backend> {
    /// The head cannot be screened (the screen is simply not built).
    Ineligible(String),
    Load(ParameterLoaderError<B>),
}

impl<B: Backend> From<ParameterLoaderError<B>> for HeadReadError<B> {
    fn from(error: ParameterLoaderError<B>) -> Self {
        Self::Load(error)
    }
}

fn ineligible<B: Backend>(reason: impl Into<String>) -> HeadReadError<B> {
    HeadReadError::Ineligible(reason.into())
}

/// Reads the host bytes of one weight matrix (`[rows, cols]` in stored order).
async fn read_part<B: Backend>(
    tree: &ParameterTree<'_, B>,
    spec: &AnyWeightMatrixSpec,
    rows: usize,
    cols: usize,
    data_type: DataType,
    tied: bool,
) -> Result<HeadSource, HeadReadError<B>> {
    match spec {
        AnyWeightMatrixSpec::FullPrecisionSpec(spec) => {
            // Tied tables are loaded input-output (`[vocab, dim]`), untied linear heads output-input (`[vocab, dim]`).
            let expected = if tied {
                Layout::InputOutput
            } else {
                Layout::OutputInput
            };
            if spec.layout != expected {
                return Err(ineligible(format!("dense head layout {:?}", spec.layout)));
            }
            if !matches!(data_type, DataType::BF16 | DataType::F16 | DataType::F32) {
                return Err(ineligible(format!("dense head data type {data_type:?}")));
            }
            let bytes = tree.read_bytes("weights", &[rows as u32, cols as u32], data_type).await?;
            Ok(HeadSource::Dense {
                data_type,
                rows,
                cols,
                bytes: bytes.into_vec(),
            })
        },
        AnyWeightMatrixSpec::MicrofloatSpec(spec) if !tied && spec.layout == Layout::OutputInput => {
            let (format, pack, weight_type, scale_type) = match (&spec.scale_mode, spec.bits, spec.group_size) {
                (MicrofloatScaleMode::Nvfp4, 4, 16) => (MicrofloatFormat::Nvfp4, 2, DataType::U8, DataType::F8E4M3),
                (MicrofloatScaleMode::Mxfp4, 4, 32) => (MicrofloatFormat::Mxfp4, 2, DataType::U8, DataType::U8),
                (MicrofloatScaleMode::Mxfp8, 8, 32) => (MicrofloatFormat::Mxfp8, 1, DataType::F8E4M3, DataType::U8),
                _ => return Err(ineligible(format!("microfloat head {spec:?}"))),
            };
            let group = spec.group_size as usize;
            if !cols.is_multiple_of(group) {
                return Err(ineligible(format!("head width {cols} not divisible by {group}")));
            }
            let codes = tree.read_bytes("weights", &[rows as u32, (cols / pack) as u32], weight_type).await?;
            let scales = tree.read_bytes("scales", &[rows as u32, (cols / group) as u32], scale_type).await?;
            let global_scale = if format == MicrofloatFormat::Nvfp4 {
                tree.read_slice::<f32>("global_scale", &[1]).await?[0]
            } else {
                1.0
            };
            Ok(HeadSource::Microfloat {
                format,
                rows,
                cols,
                codes: codes.into_vec(),
                scales: scales.into_vec(),
                global_scale,
            })
        },
        other => Err(ineligible(format!("head spec {other:?}"))),
    }
}

/// Reads the whole head (`vocab` rows of `hidden` columns, stored order) for screening. `spec` is the head's weight
/// matrix spec and `tree` the tree it was loaded from. A flat output stack of plain parts is concatenated in row order;
/// anything with an input/output transform, nested stacks or other formats is ineligible.
pub async fn read_head_source<B: Backend>(
    tree: &ParameterTree<'_, B>,
    spec: AnyWeightMatrixSpec,
    vocab: u32,
    hidden: u32,
    data_type: DataType,
    tied: bool,
) -> Result<HeadSource, HeadReadError<B>> {
    let (vocab, hidden) = (vocab as usize, hidden as usize);
    if !hidden.is_multiple_of(SCREEN_GROUP) {
        return Err(ineligible(format!("hidden size {hidden} is not a multiple of {SCREEN_GROUP}")));
    }
    // The full readout of a part with <= 16 rows can take the tiny-N microfloat GEMV, whose reduction order differs from
    // the gathered GEMV, so such heads cannot be rescored bit-exactly.
    const TINY_ROWS: usize = 16;
    let AnyWeightMatrixSpec::OutputStackSpec(stack) = spec else {
        if !tied && vocab <= TINY_ROWS {
            return Err(ineligible(format!("untied head with only {vocab} rows")));
        }
        return read_part(tree, &spec, vocab, hidden, data_type, tied).await;
    };
    let parts = stack.into_parts(vocab as u32).map_err(|e| ineligible(e.to_string()))?;
    let mut merged: Option<HeadSource> = None;
    for (index, (range, spec)) in parts.into_iter().enumerate() {
        let part_tree = tree.subtree(&format!("parts.{index}"));
        let rows = (range.end - range.start) as usize;
        if !tied && rows <= TINY_ROWS {
            return Err(ineligible(format!("untied output stack part {index} has only {rows} rows")));
        }
        let part = read_part(&part_tree, &spec, rows, hidden, data_type, tied).await?;
        merged = Some(match (merged, part) {
            (None, part) => part,
            (
                Some(HeadSource::Dense {
                    data_type,
                    rows: r0,
                    cols,
                    mut bytes,
                }),
                HeadSource::Dense {
                    rows: r1,
                    bytes: b1,
                    ..
                },
            ) => {
                bytes.extend_from_slice(&b1);
                HeadSource::Dense {
                    data_type,
                    rows: r0 + r1,
                    cols,
                    bytes,
                }
            },
            (
                Some(HeadSource::Microfloat {
                    format,
                    rows: r0,
                    cols,
                    mut codes,
                    mut scales,
                    global_scale,
                }),
                HeadSource::Microfloat {
                    format: f1,
                    rows: r1,
                    codes: c1,
                    scales: s1,
                    global_scale: g1,
                    ..
                },
            ) if format == f1 && global_scale == g1 => {
                codes.extend_from_slice(&c1);
                scales.extend_from_slice(&s1);
                HeadSource::Microfloat {
                    format,
                    rows: r0 + r1,
                    cols,
                    codes,
                    scales,
                    global_scale,
                }
            },
            _ => return Err(ineligible("output stack parts with mixed head formats")),
        });
    }
    merged.ok_or_else(|| ineligible("empty output stack"))
}

/// Round-to-nearest-even onto the signed E2M1 grid (ties to the even code, saturating at 6); returns the nibble.
fn fp4_rne_nibble(v: f64) -> u8 {
    let a = v.abs().min(6.0);
    let mut best = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, &g) in FP4_GRID.iter().enumerate() {
        let d = (a - g).abs();
        if d < best_d || (d == best_d && i % 2 == 0 && best % 2 == 1) {
            best = i;
            best_d = d;
        }
    }
    best as u8
        | if v.is_sign_negative() && best != 0 {
            8
        } else {
            0
        }
}

/// Round-to-nearest-even onto the positive finite E4M3 values (`table[code]`, code `0..=126`); returns the code.
fn e4m3_rne_code(
    v: f64,
    table: &[f64],
) -> u8 {
    let v = v.clamp(0.0, *table.last().unwrap());
    let hi = table.partition_point(|&t| t < v).min(table.len() - 1);
    let lo = hi.saturating_sub(1);
    let (dl, dh) = (v - table[lo], table[hi] - v);
    (if dl < dh || (dl == dh && lo % 2 == 0) {
        lo
    } else {
        hi
    }) as u8
}

/// The NVFP4 copy of a head plus the per-row error bound, in the exact layout `MicrofloatGemv` reads.
pub struct ScreenHost {
    pub rows: usize,
    pub cols: usize,
    /// `[rows, cols / 2]`, low nibble = even column.
    pub codes: Vec<u8>,
    /// `[rows, cols / 16]` E4M3 bytes.
    pub scales: Vec<u8>,
    pub global_scale: f32,
    /// `c_r = e_r + 2^-8 n_r`, rounded up to f32.
    pub bound: Vec<f32>,
}

fn thread_count() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// Quantizes every row produced by `row_f32` to NVFP4 (group 16, one f32 global scale) and computes the bounds.
pub fn quantize_screen(
    rows: usize,
    cols: usize,
    row_f32: &(impl Fn(usize, &mut [f32]) + Sync),
) -> ScreenHost {
    assert!(cols.is_multiple_of(SCREEN_GROUP), "screen width must be a multiple of {SCREEN_GROUP}");
    let per = rows.div_ceil(thread_count()).max(1);
    // Pass 1: tensor amax -> global scale.
    let amax = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..rows)
            .step_by(per)
            .map(|start| {
                scope.spawn(move || {
                    let mut buf = vec![0f32; cols];
                    let mut amax = 0.0f32;
                    for r in start..(start + per).min(rows) {
                        row_f32(r, &mut buf);
                        amax = buf.iter().fold(amax, |m, v| m.max(v.abs()));
                    }
                    amax
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).fold(0.0f32, f32::max)
    });
    if !amax.is_finite() {
        // Non-finite head weights: no usable bound exists. `is_usable` reports false and no screen is built.
        return ScreenHost {
            rows,
            cols,
            codes: Vec::new(),
            scales: Vec::new(),
            global_scale: f32::NAN,
            bound: Vec::new(),
        };
    }
    let global_scale: f32 = if amax > 0.0 {
        (amax as f64 / (6.0 * 448.0)) as f32
    } else {
        1.0
    };
    let global = global_scale as f64;
    let e4m3_table: Vec<f64> = (0u8..127).map(|c| cpu_e4m3_to_f32(c) as f64).collect();

    let (row_bytes, groups) = (cols / 2, cols / SCREEN_GROUP);
    let mut codes = vec![0u8; rows * row_bytes];
    let mut scales = vec![0u8; rows * groups];
    let mut bound = vec![0f32; rows];
    std::thread::scope(|scope| {
        let table = &e4m3_table;
        for (t, ((code_slab, scale_slab), bound_slab)) in codes
            .chunks_mut(per * row_bytes)
            .zip(scales.chunks_mut(per * groups))
            .zip(bound.chunks_mut(per))
            .enumerate()
        {
            scope.spawn(move || {
                let mut buf = vec![0f32; cols];
                for (i, bound_out) in bound_slab.iter_mut().enumerate() {
                    let r = t * per + i;
                    row_f32(r, &mut buf);
                    let code_row = &mut code_slab[i * row_bytes..(i + 1) * row_bytes];
                    let scale_row = &mut scale_slab[i * groups..(i + 1) * groups];
                    let (mut err2, mut norm2) = (0.0f64, 0.0f64);
                    for (g, wb) in buf.chunks(SCREEN_GROUP).enumerate() {
                        let amax = wb.iter().fold(0.0f64, |m, v| m.max((*v as f64).abs()));
                        let mut code = e4m3_rne_code(amax / 6.0 / global, table);
                        if code == 0 {
                            code = 1;
                        }
                        scale_row[g] = code;
                        let scale = table[code as usize] * global;
                        for (j, &w) in wb.iter().enumerate() {
                            let w = w as f64;
                            let nibble = fp4_rne_nibble(w / scale);
                            let q = FP4_GRID[(nibble & 7) as usize].copysign(if nibble & 8 != 0 {
                                -1.0
                            } else {
                                1.0
                            }) * scale;
                            err2 += (w - q) * (w - q);
                            norm2 += w * w;
                            let k = g * SCREEN_GROUP + j;
                            if k % 2 == 0 {
                                code_row[k / 2] = nibble;
                            } else {
                                code_row[k / 2] |= nibble << 4;
                            }
                        }
                    }
                    let c = err2.sqrt() + norm2.sqrt() / 256.0;
                    *bound_out = (c as f32).next_up();
                }
            });
        }
    });
    ScreenHost {
        rows,
        cols,
        codes,
        scales,
        global_scale,
        bound,
    }
}

impl ScreenHost {
    /// False if the head had non-finite weights or any bound is non-finite (the screen would be unsound).
    pub fn is_usable(&self) -> bool {
        self.global_scale.is_finite() && self.bound.len() == self.rows && self.bound.iter().all(|c| c.is_finite())
    }
}

#[cfg(test)]
impl ScreenHost {
    /// Decodes row `row` of the NVFP4 copy to f64 (global scale included), like the GEMV does.
    pub fn decode_row(
        &self,
        row: usize,
        out: &mut [f64],
    ) {
        let (row_bytes, groups) = (self.cols / 2, self.cols / SCREEN_GROUP);
        for (c, o) in out.iter_mut().enumerate() {
            let byte = self.codes[row * row_bytes + c / 2];
            let nibble = if c % 2 == 0 {
                byte & 0xF
            } else {
                byte >> 4
            };
            *o = cpu_fp4_to_f32(nibble) as f64
                * cpu_e4m3_to_f32(self.scales[row * groups + c / SCREEN_GROUP]) as f64
                * self.global_scale as f64;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU side.
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum ScreenedHeadError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Matmul error: {0}")]
    Matmul(#[source] <<B::Kernels as Kernels>::MatmulKernel as MatmulKernel>::Error),
    #[error("head is not eligible for screening: {0}")]
    Ineligible(String),
}

/// NVFP4 screen buffers and kernels for one head.
pub struct ScreenedHead<B: Backend> {
    codes: B::GlobalGpuBuffer,
    scales: B::GlobalGpuBuffer,
    global_scale: B::GlobalGpuBuffer,
    bound: B::GlobalGpuBuffer,
    vocab_size: u32,
    hidden_size: u32,
    /// Added to the row position to form the id the gathered readout expects.
    index_base: u32,
    data_type: DataType,
    screen: Mutex<<B::Kernels as Kernels>::MatmulKernel>,
    row_bound: <B::Kernels as Kernels>::ScreenedHeadRowBoundKernel,
    mark: <B::Kernels as Kernels>::ScreenedHeadMarkKernel,
    fill: <B::Kernels as Kernels>::ScreenedHeadFillKernel,
}

fn upload<B: Backend>(
    context: &B::Context,
    bytes: &[u8],
) -> Result<B::GlobalGpuBuffer, B::Error> {
    let mut buffer = context.create_buffer_cpu_gpu(bytes.len().max(4))?;
    buffer.as_slice_mut::<u8>()[..bytes.len()].copy_from_slice(bytes);
    buffer.handoff()
}

impl<B: Backend> ScreenedHead<B> {
    /// Builds the screen from the head's host rows (CPU quantization, then upload).
    pub fn build(
        head: &HeadSource,
        index_base: u32,
        data_type: DataType,
        context: &B::Context,
    ) -> Result<Self, ScreenedHeadError<B>> {
        let host = quantize_screen(head.rows(), head.cols(), &|row, out| head.row_f32(row, out));
        Self::from_host(&host, index_base, data_type, context)
    }

    pub fn from_host(
        host: &ScreenHost,
        index_base: u32,
        data_type: DataType,
        context: &B::Context,
    ) -> Result<Self, ScreenedHeadError<B>> {
        if !host.is_usable() {
            return Err(ScreenedHeadError::Ineligible("non-finite head weights or screen bounds".into()));
        }
        let backend = ScreenedHeadError::Backend;
        Ok(Self {
            codes: upload::<B>(context, &host.codes).map_err(backend)?,
            scales: upload::<B>(context, &host.scales).map_err(backend)?,
            global_scale: upload::<B>(context, &host.global_scale.to_le_bytes()).map_err(backend)?,
            bound: upload::<B>(context, bytemuck::cast_slice(&host.bound)).map_err(backend)?,
            vocab_size: host.rows as u32,
            hidden_size: host.cols as u32,
            index_base,
            data_type,
            screen: Mutex::new(
                <B::Kernels as Kernels>::MatmulKernel::new(context, data_type, data_type, DataType::F32)
                    .map_err(ScreenedHeadError::Matmul)?,
            ),
            row_bound: <B::Kernels as Kernels>::ScreenedHeadRowBoundKernel::new(context, data_type).map_err(backend)?,
            mark: <B::Kernels as Kernels>::ScreenedHeadMarkKernel::new(context).map_err(backend)?,
            fill: <B::Kernels as Kernels>::ScreenedHeadFillKernel::new(context, data_type).map_err(backend)?,
        })
    }

    /// Largest batch the shared-list readout can serve bitwise-exactly (`MicrofloatGemv` batch limit).
    pub const MAX_SHARED_ROWS: u32 = 8;

    /// Whether the screen may be used for a readout of `rows` rows. One row is exact for every eligible head; 2..=8
    /// rows need the shared-list gathered `MicrofloatGemv` (untied microfloat heads only, `microfloat_head`), because
    /// only that kernel reproduces the full readout's tiling bit for bit.
    pub fn supports_rows(
        rows: u32,
        microfloat_head: bool,
    ) -> bool {
        rows == 1 || (microfloat_head && (2..=Self::MAX_SHARED_ROWS).contains(&rows))
    }

    /// Steps 1-3: returns the shared positional index list `[vocab]` for the exact gathered readout
    /// (`row + index_base` for rows that survive for any batch row, `0xFFFFFFFF` for pruned rows).
    pub fn encode_survivors(
        &self,
        input: impl BufferRef<Backend = B>,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, ScreenedHeadError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("screened head");
        let backend = ScreenedHeadError::Backend;
        let mut screen =
            command_buffer.allocate_scratch_for_shape(&[batch_dim, self.vocab_size], DataType::F32).map_err(backend)?;
        let mut x_norm = command_buffer.allocate_scratch_for_shape(&[batch_dim], DataType::F32).map_err(backend)?;
        let mut lower = command_buffer.allocate_scratch_for_shape(&[batch_dim], DataType::F32).map_err(backend)?;
        let mut survivors =
            command_buffer.allocate_scratch_for_shape(&[self.vocab_size], DataType::U32).map_err(backend)?;
        let arguments = MatmulArguments {
            a: MatmulA::FullPrecision {
                values: input,
                offset: 0,
            },
            b: MatmulB::Microfloat(MicrofloatB {
                codes: &self.codes,
                scales: &self.scales,
                global_scale: Some(&self.global_scale),
                format: MicrofloatFormat::Nvfp4,
                group_size: SCREEN_GROUP as u32,
                weights_layout: Default::default(),
            }),
            b_leading_dimension: None,
            b_transpose: true,
            output: MatmulOutput::new(&mut screen, MatmulDOps::none()),
            gather: None::<crate::backends::common::kernel::matmul::MatmulGather<&B::ScratchBuffer>>,
            m: batch_dim,
            n: self.vocab_size,
            k: self.hidden_size,
        };
        self.screen.lock().encode(arguments, command_buffer).map_err(ScreenedHeadError::Matmul)?;
        self.row_bound.encode(
            input,
            &screen,
            &self.bound,
            &mut x_norm,
            &mut lower,
            self.vocab_size,
            self.hidden_size,
            batch_dim,
            command_buffer,
        );
        self.mark.encode(
            &screen,
            &self.bound,
            &x_norm,
            &lower,
            &mut survivors,
            self.vocab_size,
            self.index_base,
            batch_dim,
            command_buffer,
        );
        Ok(survivors)
    }

    /// Step 5: pruned positions of `logits` (`[batch, vocab]`, column order of the shared `survivors` list) become
    /// `-inf`.
    pub fn encode_fill(
        &self,
        logits: &mut B::ScratchBuffer,
        survivors: &B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        debug_assert!(matches!(self.data_type, DataType::BF16 | DataType::F32));
        self.fill.encode(logits, survivors, self.vocab_size, batch_dim * self.vocab_size, command_buffer);
    }
}

#[cfg(test)]
#[path = "../../unit/encodable_block/screened_head_test.rs"]
mod tests;

#[cfg(test)]
#[path = "../../unit/encodable_block/screened_head_readout_test.rs"]
mod readout_tests;
