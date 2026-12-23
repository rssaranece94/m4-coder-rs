use half::bf16;
use uzu_engine_macros::uzu_test;

use super::{HeadSource, SCREEN_GROUP, quantize_screen, row_bound_reference, survives};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn random_head(
    rows: usize,
    cols: usize,
    seed: u64,
) -> Vec<f32> {
    let mut rng = Lcg(seed);
    let mut w: Vec<f32> = (0..rows * cols)
        .map(|_| {
            let (a, b) = (rng.next(), rng.next());
            // heavy-ish tails and a per-row scale so rows differ in magnitude
            a * a * a * b.abs().max(0.05)
        })
        .collect();
    for r in 0..rows {
        let gain = 0.2 + (r % 7) as f32 * 0.3;
        for v in &mut w[r * cols..(r + 1) * cols] {
            *v = bf16::from_f32(*v * gain).to_f32();
        }
    }
    w
}

#[uzu_test]
fn quantizer_layout_round_trips_against_cpu_decode() {
    let (rows, cols) = (37, 128);
    let w = random_head(rows, cols, 1);
    let host = quantize_screen(rows, cols, &|r, out| out.copy_from_slice(&w[r * cols..(r + 1) * cols]));
    assert_eq!(host.codes.len(), rows * cols / 2);
    assert_eq!(host.scales.len(), rows * cols / SCREEN_GROUP);
    assert!(host.global_scale > 0.0);
    let mut q = vec![0f64; cols];
    for r in 0..rows {
        host.decode_row(r, &mut q);
        let row = &w[r * cols..(r + 1) * cols];
        let err = row.iter().zip(&q).map(|(w, q)| (*w as f64 - q).powi(2)).sum::<f64>().sqrt();
        let norm = row.iter().map(|w| (*w as f64).powi(2)).sum::<f64>().sqrt();
        // FP4 relative step is at most 1/3 of the group max (grid 4..6) -> error far below the row norm.
        assert!(err <= 0.25 * norm, "row {r}: err {err} norm {norm}");
        let c = err + norm / 256.0;
        assert!(host.bound[r] as f64 >= c, "row {r}: bound {} < {c}", host.bound[r]);
        assert!(host.bound[r] as f64 <= c * (1.0 + 1e-6), "row {r}: bound not tight");
    }
}

#[uzu_test]
fn head_source_dense_bf16_row_decodes() {
    let (rows, cols) = (3, 32);
    let w = random_head(rows, cols, 2);
    let bytes: Vec<u8> = w.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()).collect();
    let head = HeadSource::Dense {
        data_type: crate::data_type::DataType::BF16,
        rows,
        cols,
        bytes,
    };
    let mut out = vec![0f32; cols];
    head.row_f32(2, &mut out);
    assert_eq!(out, w[2 * cols..3 * cols]);
}

fn exact_logit_bf16(
    w: &[f32],
    x: &[f32],
) -> f32 {
    let mut acc = 0.0f32;
    for (a, b) in w.iter().zip(x) {
        acc = a.mul_add(*b, acc);
    }
    bf16::from_f32(acc).to_f32()
}

/// Runs the CPU reference of RowBound + Mark for one `x` and checks every row tying the bf16 maximum survives.
fn check_selection(
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> usize {
    let host = quantize_screen(rows, cols, &|r, out| out.copy_from_slice(&w[r * cols..(r + 1) * cols]));
    let mut q = vec![0f64; cols];
    let screen: Vec<f32> = (0..rows)
        .map(|r| {
            host.decode_row(r, &mut q);
            q.iter().zip(x).map(|(q, x)| q * *x as f64).sum::<f64>() as f32
        })
        .collect();
    let (nx, lower) = row_bound_reference(x.iter().copied(), &screen, &host.bound);
    let logits: Vec<f32> = (0..rows).map(|r| exact_logit_bf16(&w[r * cols..(r + 1) * cols], x)).collect();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut survivors = 0;
    for r in 0..rows {
        let kept = survives(screen[r], host.bound[r], nx, lower);
        survivors += kept as usize;
        if logits[r] == max {
            assert!(kept, "row {r} ties the bf16 maximum {max} but was pruned");
        }
    }
    survivors
}

#[uzu_test]
fn survivors_contain_every_bf16_argmax_row() {
    let (rows, cols) = (512, 128);
    let w = random_head(rows, cols, 3);
    let mut rng = Lcg(4);
    let mut total = 0;
    for _ in 0..40 {
        let x: Vec<f32> = (0..cols).map(|_| bf16::from_f32(rng.next() * 3.0).to_f32()).collect();
        total += check_selection(&w, rows, cols, &x);
    }
    // The screen must actually prune something on random data.
    assert!(total < 40 * rows, "nothing was pruned");
}

#[uzu_test]
fn survivors_keep_constructed_ties_and_near_ties() {
    let (rows, cols) = (256, 64);
    let mut w = random_head(rows, cols, 5);
    let mut rng = Lcg(6);
    let x: Vec<f32> = (0..cols).map(|_| bf16::from_f32(rng.next()).to_f32()).collect();
    // Make row 200 the clear winner, row 17 an exact duplicate (lower index tie) and rows 30..40 near-ties.
    let winner: Vec<f32> = x.iter().map(|v| v * 4.0).collect();
    w[200 * cols..201 * cols].copy_from_slice(&winner);
    w[17 * cols..18 * cols].copy_from_slice(&winner);
    for (k, r) in (30..40).enumerate() {
        for (c, v) in w[r * cols..(r + 1) * cols].iter_mut().enumerate() {
            *v = winner[c] * (1.0 - (k as f32 + 1.0) * 1e-4);
        }
    }
    let survivors = check_selection(&w, rows, cols, &x);
    assert!(survivors >= 12, "winner, tie and near-ties must survive, got {survivors}");

    // A fully degenerate head (all rows equal): everything ties, everything must survive.
    let row0: Vec<f32> = w[..cols].to_vec();
    let flat: Vec<f32> = (0..rows).flat_map(|_| row0.clone()).collect();
    assert_eq!(check_selection(&flat, rows, cols, &x), rows);
}
