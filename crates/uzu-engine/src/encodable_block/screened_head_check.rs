//! Load-time bit check and race of the screened LM head against the full readout (ADR-022, `UZU_KERNEL_CHECK`).
//!
//! The screened readout ([`super::screened_head`]) claims that every logit it computes is bitwise equal to the full
//! readout's and that the greedy argmax is the same. Its unit tests check that on synthetic heads; this check runs the
//! claim on the real head at load, for every row count the screen supports (1, or 1..=8 with the shared-list gather):
//!
//! - probe inputs are built from the real head rows ([`build_probes`]): clear winners (a head row blended with noise
//!   at cosine 0.5 to 0.2, three magnitudes), near ties between two neighbouring rows, pure noise, all zeros and a very
//!   large input;
//! - per batch: the full readout, the screened readout and a second screened readout run in one command buffer;
//!   [`compare_readouts`] requires every non-pruned screened logit to equal the full logit bit for bit, the per-row
//!   argmax to be equal (lowest index on ties) and the second screened run to equal the first bit for bit (a data race
//!   inside a kernel would show up there);
//! - a failure at `r` rows (or an encoding error) disallows `r` and every larger row count; a failure at one row drops
//!   the screen. In `race` mode each row count that passed is then timed against the full readout in balanced pairs
//!   and keeps the screen only where it is faster (see [`crate::engine::kernel_choice`]).
//!
//! The result is a bitmask of allowed row counts (bit `r` = `r` rows) that
//! [`Embedding::screened_head_supports_rows`] respects. Non-finite inputs (NaN, Inf) are not probed: the bound
//! arithmetic is only claimed for finite inputs, and the decoder never feeds non-finite hidden states on purpose.

use std::time::{Duration, Instant};

use bytemuck::{AnyBitPattern, NoUninit};
use half::{bf16, f16};

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
        Context, CpuBuffer, GlobalBufferCpuGpu,
    },
    data_type::DataType,
    encodable_block::{embedding::Embedding, screened_head::HeadSource},
    engine::{
        kernel_check_config::{KERNEL_CHOICE_CUTOFF, KernelCheckMode, forced_choice, kernel_choice_trials},
        kernel_choice::{CheckTally, RaceTally, alternative_first, first_mismatch},
    },
};

/// Most row counts a screen can serve (bit `r` of the allowed mask, `r` in 1..=8).
pub const MAX_CHECKED_ROWS: u32 = 8;
/// Batches per row count above one (one row runs every probe).
const MULTI_ROW_BATCHES: usize = 6;
const CLEAR_WINNERS: usize = 24;
const NEAR_TIES: usize = 16;
const NOISE: usize = 4;

/// Mask with every row count 1..=8 allowed.
pub const ALL_ROWS_ALLOWED: u32 = ((1u32 << (MAX_CHECKED_ROWS + 1)) - 1) & !1;

/// Label of the check and race for `rows` rows (also the `UZU_KERNEL_CHOICE_FORCE` key).
pub fn label(rows: u32) -> String {
    format!("screened-head/{rows}")
}

/// Small deterministic generator (SplitMix64), so probes do not depend on a RNG crate's stream. Also used by the
/// GDN chain check (`mixer::delta_net::chain_check`).
pub(crate) struct SplitMix(pub(crate) u64);

impl SplitMix {
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn gaussian(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }

    fn noise(
        &mut self,
        dim: usize,
    ) -> Vec<f64> {
        (0..dim).map(|_| self.gaussian()).collect()
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn scaled(
    v: &[f64],
    length: f64,
) -> Vec<f64> {
    let n = norm(v);
    if n == 0.0 {
        return vec![0.0; v.len()];
    }
    v.iter().map(|x| x * length / n).collect()
}

fn head_row(
    head: &HeadSource,
    row: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f32; head.cols()];
    head.row_f32(row, &mut out);
    out.into_iter().map(f64::from).collect()
}

/// Unit vector of `w` blended with noise orthogonal to it at cosine `cosine`, scaled to `length`. A zero row gives
/// plain noise.
fn blend(
    w: &[f64],
    noise: &[f64],
    cosine: f64,
    length: f64,
) -> Vec<f64> {
    let w_unit = scaled(w, 1.0);
    if norm(&w_unit) == 0.0 {
        return scaled(noise, length);
    }
    let along: f64 = noise.iter().zip(&w_unit).map(|(n, u)| n * u).sum();
    let orthogonal: Vec<f64> = noise.iter().zip(&w_unit).map(|(n, u)| n - along * u).collect();
    let orthogonal = scaled(&orthogonal, 1.0);
    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    let mixed: Vec<f64> = w_unit.iter().zip(&orthogonal).map(|(u, o)| cosine * u + sine * o).collect();
    scaled(&mixed, length)
}

/// Deterministic probe inputs (one `[cols]` vector each, in f32) built from the real head rows.
pub fn build_probes(head: &HeadSource) -> Vec<Vec<f32>> {
    let (rows, dim) = (head.rows(), head.cols());
    let mut rng = SplitMix(0x5EED_0F_5C2E_E4ED);
    let mut probes: Vec<Vec<f64>> = Vec::new();
    if rows == 0 || dim == 0 {
        return Vec::new();
    }
    // Clear winners: cosine 0.5 / 0.35 / 0.2 at lengths 16 / 64 / 256.
    for i in 0..CLEAR_WINNERS {
        let token = (i * 7919 + 101) % rows;
        let cosine = [0.5, 0.35, 0.2][i % 3];
        let length = [16.0, 64.0, 256.0][(i / 3) % 3];
        let noise = rng.noise(dim);
        probes.push(blend(&head_row(head, token), &noise, cosine, length));
    }
    // Near ties: two neighbouring rows (usually one GEMV tile) weighted equally, plus 5% noise.
    for i in 0..NEAR_TIES {
        let token = if rows > 1 {
            (i * 104_729 + 7) % (rows - 1)
        } else {
            0
        };
        let a = scaled(&head_row(head, token), 1.0);
        let b = scaled(&head_row(head, (token + 1).min(rows - 1)), 1.0);
        let sum: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let noise = scaled(&rng.noise(dim), 0.05 * 64.0);
        let tie = scaled(&sum, 64.0);
        probes.push(tie.iter().zip(&noise).map(|(t, n)| t + n).collect());
    }
    for _ in 0..NOISE {
        let noise = rng.noise(dim);
        probes.push(scaled(&noise, 64.0));
    }
    probes.push(vec![0.0; dim]);
    let noise = rng.noise(dim);
    probes.push(scaled(&noise, 4096.0));
    probes.into_iter().map(|p| p.into_iter().map(|v| v as f32).collect()).collect()
}

/// Probe indices of batch `batch` for `rows` rows: one probe per batch for one row, otherwise a stride over all probes
/// so each batch mixes probe kinds.
pub fn batch_indices(
    probe_count: usize,
    rows: usize,
    batch: usize,
) -> Vec<usize> {
    (0..rows).map(|i| ((batch * rows + i) * 7) % probe_count.max(1)).collect()
}

/// Number of batches for `rows` rows.
pub fn batch_count(
    probe_count: usize,
    rows: usize,
) -> usize {
    if rows <= 1 {
        probe_count
    } else {
        MULTI_ROW_BATCHES.min(probe_count.div_ceil(rows))
    }
}

/// A logit element type the check can compare bit for bit.
pub trait LogitRepr: AnyBitPattern + NoUninit + Copy + Send {
    fn from_f32(value: f32) -> Self;
    fn to_f32(self) -> f32;
    fn bits(self) -> u32;
}

impl LogitRepr for bf16 {
    fn from_f32(value: f32) -> Self {
        bf16::from_f32(value)
    }

    fn to_f32(self) -> f32 {
        bf16::to_f32(self)
    }

    fn bits(self) -> u32 {
        u32::from(self.to_bits())
    }
}

impl LogitRepr for f16 {
    fn from_f32(value: f32) -> Self {
        f16::from_f32(value)
    }

    fn to_f32(self) -> f32 {
        f16::to_f32(self)
    }

    fn bits(self) -> u32 {
        u32::from(self.to_bits())
    }
}

impl LogitRepr for f32 {
    fn from_f32(value: f32) -> Self {
        value
    }

    fn to_f32(self) -> f32 {
        self
    }

    fn bits(self) -> u32 {
        self.to_bits()
    }
}

/// Greedy argmax with the lowest index winning ties (NaNs never win).
pub fn argmax<T: LogitRepr>(logits: &[T]) -> usize {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if v.to_f32() > logits[best].to_f32() || logits[best].to_f32().is_nan() && !v.to_f32().is_nan() {
            best = i;
        }
    }
    best
}

/// Compares one batch: `full`, `screened` and `repeat` are `[rows, vocab]` logit tables. Returns the number of pruned
/// logits, or a description of the first difference.
pub fn compare_readouts<T: LogitRepr>(
    full: &[T],
    screened: &[T],
    repeat: &[T],
    rows: usize,
    vocab: usize,
) -> Result<usize, String> {
    let expected = rows * vocab;
    if full.len() < expected || screened.len() < expected || repeat.len() < expected {
        return Err(format!(
            "short output: full {} screened {} repeat {} < {expected}",
            full.len(),
            screened.len(),
            repeat.len()
        ));
    }
    let bits = |table: &[T]| table[..expected].iter().map(|v| v.bits()).collect::<Vec<u32>>();
    let (screened_bits, repeat_bits) = (bits(screened), bits(repeat));
    if let Some(index) = first_mismatch(&screened_bits, &repeat_bits) {
        return Err(format!("second screened run differs at row {} logit {}", index / vocab, index % vocab));
    }
    let mut pruned = 0usize;
    for row in 0..rows {
        let range = row * vocab..(row + 1) * vocab;
        let (f, s) = (&full[range.clone()], &screened[range]);
        for (i, (f, s)) in f.iter().zip(s).enumerate() {
            let is_pruned = s.to_f32() == f32::NEG_INFINITY && f.to_f32() != f32::NEG_INFINITY;
            if is_pruned {
                pruned += 1;
            } else if s.bits() != f.bits() {
                return Err(format!(
                    "row {row} logit {i}: screened {:#x} vs full {:#x}",
                    s.bits(),
                    f.bits()
                ));
            }
        }
        let (screened_token, full_token) = (argmax(s), argmax(f));
        if screened_token != full_token {
            return Err(format!("row {row}: greedy token {screened_token} vs full {full_token}"));
        }
    }
    Ok(pruned)
}

fn upload<B: Backend, T: LogitRepr>(
    context: &B::Context,
    values: &[T],
) -> Result<B::GlobalGpuBuffer, String> {
    let bytes = (std::mem::size_of_val(values)).max(4);
    let mut buffer = context.create_buffer_cpu_gpu(bytes).map_err(|error| format!("buffer: {error}"))?;
    buffer.as_slice_mut::<T>()[..values.len()].copy_from_slice(values);
    buffer.handoff().map_err(|error| format!("buffer: {error}"))
}

fn batch_input<T: LogitRepr>(
    probes: &[Vec<f32>],
    indices: &[usize],
) -> Vec<T> {
    indices.iter().flat_map(|&i| probes[i].iter().map(|v| T::from_f32(*v))).collect()
}

/// Runs the full readout, the screened readout and the screened readout again on `input` (`[rows, dim]`).
async fn run_batch<B: Backend, T: LogitRepr>(
    embedding: &Embedding<B>,
    context: &B::Context,
    input: &[T],
    rows: u32,
) -> Result<(Vec<T>, Vec<T>, Vec<T>), String> {
    let vocab = embedding.vocab_size();
    let input = upload::<B, T>(context, input)?;
    let mut command_buffer =
        context.create_command_buffer(Some("kernel check"), None).map_err(|error| format!("command buffer: {error}"))?;
    let copy_out = |source: &B::ScratchBuffer,
                        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding|
     -> Result<B::GlobalGpuBuffer, String> {
        let mut destination =
            context.create_buffer_gpu(BufferRef::size(&source)).map_err(|error| format!("buffer: {error}"))?;
        command_buffer.encode_copy(source, &mut destination);
        Ok(destination)
    };
    let full = embedding
        .encode_readout(&input, rows, vocab, None::<&B::GlobalGpuBuffer>, true, &mut command_buffer)
        .map_err(|error| format!("full readout: {error}"))?;
    let full = copy_out(&full, &mut command_buffer)?;
    let screened = embedding
        .encode_readout_screened(&input, rows, &mut command_buffer)
        .map_err(|error| format!("screened readout: {error}"))?;
    let screened = copy_out(&screened, &mut command_buffer)?;
    let repeat = embedding
        .encode_readout_screened(&input, rows, &mut command_buffer)
        .map_err(|error| format!("screened readout: {error}"))?;
    let repeat = copy_out(&repeat, &mut command_buffer)?;
    command_buffer.end_encoding().submit().wait_until_completed().await.map_err(|error| format!("submit: {error}"))?;
    let read = async |buffer: &B::GlobalGpuBuffer| context.copyout::<T>(buffer).await.map_err(|e| format!("read: {e}"));
    Ok((read(&full).await?, read(&screened).await?, read(&repeat).await?))
}

/// GPU time of one readout (submit to completion; encoding overlaps the GPU during decode, so it is left out).
async fn time_readout<B: Backend, T: LogitRepr>(
    embedding: &Embedding<B>,
    context: &B::Context,
    input: &B::GlobalGpuBuffer,
    rows: u32,
    screened: bool,
) -> Result<Duration, String> {
    let mut command_buffer =
        context.create_command_buffer(Some("kernel race"), None).map_err(|error| format!("command buffer: {error}"))?;
    let result = if screened {
        embedding.encode_readout_screened(input, rows, &mut command_buffer)
    } else {
        embedding.encode_readout(input, rows, embedding.vocab_size(), None::<&B::GlobalGpuBuffer>, true, &mut command_buffer)
    };
    let output = result.map_err(|error| format!("readout: {error}"))?;
    let started = Instant::now();
    command_buffer.end_encoding().submit().wait_until_completed().await.map_err(|error| format!("submit: {error}"))?;
    let elapsed = started.elapsed();
    drop(output);
    Ok(elapsed)
}

/// Verdict for one row count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsVerdict {
    /// Some probe differed (or failed to encode): this and every larger row count stay on the full readout.
    BitCheckFailed,
    /// Exact, but the full readout was not slower (race mode) or the race was forced off: only this count is dropped.
    RaceLost,
    /// The screen serves this row count.
    Serve,
}

/// Bit check (and race) of `rows` rows.
async fn check_rows<B: Backend, T: LogitRepr>(
    embedding: &Embedding<B>,
    context: &B::Context,
    probes: &[Vec<f32>],
    rows: u32,
    mode: KernelCheckMode,
) -> RowsVerdict {
    let vocab = embedding.vocab_size() as usize;
    let mut tally = CheckTally::new(label(rows));
    let mut pruned = 0usize;
    for batch in 0..batch_count(probes.len(), rows as usize) {
        let input = batch_input::<T>(probes, &batch_indices(probes.len(), rows as usize, batch));
        match run_batch::<B, T>(embedding, context, &input, rows).await {
            Ok((full, screened, repeat)) => match compare_readouts(&full, &screened, &repeat, rows as usize, vocab) {
                Ok(count) => {
                    pruned += count;
                    tally.record_equal();
                },
                Err(detail) => tally.record_differ(format!("batch {batch}: {detail}")),
            },
            Err(detail) => tally.record_differ(format!("batch {batch}: {detail}")),
        }
    }
    let average = pruned as f64 / (tally.probes.max(1) * rows as usize * vocab.max(1)) as f64;
    eprintln!("{} ({:.1}% pruned)", tally.log_line(), 100.0 * average);
    if !tally.passed() {
        return RowsVerdict::BitCheckFailed;
    }
    if !mode.races() {
        return RowsVerdict::Serve;
    }
    let forced = forced_choice(&label(rows));
    let mut race = RaceTally::new();
    if forced.is_none() {
        let input = batch_input::<T>(probes, &batch_indices(probes.len(), rows as usize, 0));
        let timed: Result<(), String> = async {
            let input = upload::<B, T>(context, &input)?;
            // An even count keeps both orders equally often.
            for trial in 0..kernel_choice_trials().next_multiple_of(2) as usize {
                let (original, alternative) = if alternative_first(trial) {
                    let alternative = time_readout::<B, T>(embedding, context, &input, rows, true).await?;
                    (time_readout::<B, T>(embedding, context, &input, rows, false).await?, alternative)
                } else {
                    let original = time_readout::<B, T>(embedding, context, &input, rows, false).await?;
                    (original, time_readout::<B, T>(embedding, context, &input, rows, true).await?)
                };
                race.push(original, alternative);
            }
            Ok(())
        }
        .await;
        if let Err(detail) = timed {
            eprintln!("[kernel-choice] {}: timing failed ({detail}) -> kept original", label(rows));
            return RowsVerdict::RaceLost;
        }
    }
    let outcome = race.decide(label(rows), KERNEL_CHOICE_CUTOFF, forced);
    eprintln!("{}", outcome.log_line());
    if outcome.selected {
        RowsVerdict::Serve
    } else {
        RowsVerdict::RaceLost
    }
}

/// Folds per-row-count verdicts (in increasing row order) into the allowed mask: a failed bit check stops at that row
/// count, a lost race drops only its own.
pub fn allowed_mask(verdicts: impl IntoIterator<Item = (u32, RowsVerdict)>) -> u32 {
    let mut allowed = 0u32;
    for (rows, verdict) in verdicts {
        match verdict {
            RowsVerdict::Serve => allowed |= 1 << rows,
            RowsVerdict::RaceLost => {},
            RowsVerdict::BitCheckFailed => break,
        }
    }
    allowed
}

/// Runs the bit check (and in `race` mode the race) for every row count the screen supports and returns the mask of
/// allowed row counts (bit `r` = `r` rows). Row counts are checked in increasing order; the first failure disallows it
/// and every larger count. Only row counts up to `max_rows` are checked (the decoder never screens more rows per pass,
/// see `UZU_SCREENED_HEAD_MAX_ROWS`), so larger counts stay out of the mask. Returns [`ALL_ROWS_ALLOWED`] if `mode` is
/// off and `0` if the embedding has no screen.
pub async fn check_screened_head<B: Backend>(
    embedding: &Embedding<B>,
    context: &B::Context,
    probes: &[Vec<f32>],
    data_type: DataType,
    mode: KernelCheckMode,
    max_rows: u32,
) -> u32 {
    if !mode.checks() {
        return ALL_ROWS_ALLOWED;
    }
    if !embedding.has_screened_head() {
        return 0;
    }
    if probes.is_empty() {
        eprintln!("[kernel-check] screened-head: no probes -> kept original");
        return 0;
    }
    let mut verdicts = Vec::new();
    for rows in (1..=max_rows.min(MAX_CHECKED_ROWS)).filter(|&rows| embedding.screened_head_supports_rows(rows)) {
        let verdict = match data_type {
            DataType::BF16 => check_rows::<B, bf16>(embedding, context, probes, rows, mode).await,
            DataType::F16 => check_rows::<B, f16>(embedding, context, probes, rows, mode).await,
            DataType::F32 => check_rows::<B, f32>(embedding, context, probes, rows, mode).await,
            other => {
                eprintln!("[kernel-check] screened-head: unsupported data type {other:?} -> kept original");
                return 0;
            },
        };
        verdicts.push((rows, verdict));
        if verdict == RowsVerdict::BitCheckFailed {
            break;
        }
    }
    allowed_mask(verdicts)
}

#[cfg(test)]
#[path = "../../unit/encodable_block/screened_head_check_test.rs"]
mod tests;
