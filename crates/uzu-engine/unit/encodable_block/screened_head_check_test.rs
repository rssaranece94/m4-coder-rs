//! Pure parts of the screened-head kernel check (the GPU check against synthetic heads lives in
//! `screened_head_readout_test.rs`, next to its synthetic heads).
use half::bf16;
use uzu_engine_macros::uzu_test;

use super::{
    ALL_ROWS_ALLOWED, RowsVerdict, allowed_mask, argmax, batch_count, batch_indices, build_probes, compare_readouts,
    label,
};
use crate::{data_type::DataType, encodable_block::screened_head::HeadSource};

fn logits(values: &[f32]) -> Vec<bf16> {
    values.iter().map(|v| bf16::from_f32(*v)).collect()
}

#[uzu_test]
fn compare_accepts_equal_and_pruned_logits() {
    let full = logits(&[1.0, 3.0, -2.0, 0.5, /* row 1 */ 0.0, -1.0, 7.0, 7.0]);
    let screened = logits(&[f32::NEG_INFINITY, 3.0, f32::NEG_INFINITY, 0.5, f32::NEG_INFINITY, -1.0, 7.0, 7.0]);
    assert_eq!(compare_readouts(&full, &screened, &screened, 2, 4), Ok(3));
}

#[uzu_test]
fn compare_rejects_a_corrupted_logit() {
    let full = logits(&[1.0, 3.0, -2.0, 0.5]);
    let mut screened = full.clone();
    screened[3] = bf16::from_bits(screened[3].to_bits() + 1);
    let error = compare_readouts(&full, &screened, &screened, 1, 4).unwrap_err();
    assert!(error.contains("row 0 logit 3"), "{error}");
}

#[uzu_test]
fn compare_rejects_signed_zero_and_wrong_token() {
    let full = logits(&[0.0, 1.0]);
    let screened = logits(&[-0.0, 1.0]);
    assert!(compare_readouts(&full, &screened, &screened, 1, 2).is_err(), "-0.0 is not bitwise 0.0");
    // Pruning the true winner changes the greedy token.
    let full = logits(&[1.0, 5.0, 2.0]);
    let screened = logits(&[1.0, f32::NEG_INFINITY, 2.0]);
    let error = compare_readouts(&full, &screened, &screened, 1, 3).unwrap_err();
    assert!(error.contains("greedy token 2 vs full 1"), "{error}");
}

#[uzu_test]
fn compare_rejects_a_differing_second_run_and_short_output() {
    let full = logits(&[1.0, 2.0, 3.0, 4.0]);
    let mut repeat = full.clone();
    repeat[2] = bf16::from_f32(9.0);
    let error = compare_readouts(&full, &full, &repeat, 2, 2).unwrap_err();
    assert!(error.contains("second screened run differs at row 1 logit 0"), "{error}");
    assert!(compare_readouts(&full[..3], &full, &full, 2, 2).unwrap_err().contains("short output"));
}

#[uzu_test]
fn argmax_lowest_index_wins_ties_and_nan_never_wins() {
    assert_eq!(argmax(&logits(&[1.0, 4.0, 4.0, 2.0])), 1);
    assert_eq!(argmax(&logits(&[f32::NAN, 1.0, 0.5])), 1);
    assert_eq!(argmax(&logits(&[f32::NEG_INFINITY, f32::NEG_INFINITY])), 0);
}

#[uzu_test]
fn allowed_mask_stops_at_a_failed_bit_check_and_skips_lost_races() {
    use RowsVerdict::*;
    assert_eq!(allowed_mask([(1, Serve), (2, Serve), (3, BitCheckFailed), (4, Serve)]), 0b110);
    assert_eq!(allowed_mask([(1, RaceLost), (2, Serve), (3, RaceLost)]), 0b100);
    assert_eq!(allowed_mask([(1, BitCheckFailed), (2, Serve)]), 0);
    assert_eq!(allowed_mask((1..=8).map(|r| (r, Serve))), ALL_ROWS_ALLOWED);
    assert_eq!(ALL_ROWS_ALLOWED, 0b1_1111_1110);
}

#[uzu_test]
fn batches_cover_probes_and_stay_in_range() {
    assert_eq!(batch_count(46, 1), 46);
    assert_eq!(batch_count(46, 2), 6);
    assert_eq!(batch_count(10, 8), 2);
    for rows in 1..=8usize {
        for batch in 0..batch_count(46, rows) {
            let indices = batch_indices(46, rows, batch);
            assert_eq!(indices.len(), rows);
            assert!(indices.iter().all(|&i| i < 46));
        }
    }
    let mut seen: Vec<usize> = (0..46).flat_map(|b| batch_indices(46, 1, b)).collect();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 46, "one row visits every probe");
    assert_eq!(label(3), "screened-head/3");
}

fn dense_head(
    rows: usize,
    cols: usize,
) -> HeadSource {
    let bytes = (0..rows * cols)
        .flat_map(|i| bf16::from_f32(((i * 37 % 101) as f32 - 50.0) / 25.0).to_le_bytes())
        .collect();
    HeadSource::Dense {
        data_type: DataType::BF16,
        rows,
        cols,
        bytes,
    }
}

#[uzu_test]
fn probes_are_deterministic_and_shaped() {
    let head = dense_head(300, 64);
    let probes = build_probes(&head);
    assert_eq!(probes, build_probes(&head));
    assert_eq!(probes.len(), 46);
    assert!(probes.iter().all(|p| p.len() == 64 && p.iter().all(|v| v.is_finite())));
    let length = |p: &Vec<f32>| p.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
    assert!(probes.iter().any(|p| length(p) == 0.0), "one all-zero probe");
    assert!(probes.iter().any(|p| length(p) > 4000.0), "one large probe");
    // A clear winner points at its row: cosine 0.5 with row (0 * 7919 + 101) % 300.
    let mut row = vec![0.0f32; 64];
    head.row_f32(101, &mut row);
    let dot: f64 = probes[0].iter().zip(&row).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
    let cosine = dot / (length(&probes[0]) * length(&row));
    assert!((cosine - 0.5).abs() < 1e-3, "cosine {cosine}");
    assert!(build_probes(&dense_head(0, 64)).is_empty());
    assert_eq!(build_probes(&dense_head(1, 8)).len(), 46, "a one-row head still gets probes");
}
