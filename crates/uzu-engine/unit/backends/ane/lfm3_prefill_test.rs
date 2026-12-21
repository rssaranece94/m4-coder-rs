use half::{bf16, f16};
use uzu_engine_macros::uzu_test;

use super::*;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32 * 2.0 - 1.0) * 2.0
}

fn rand_vec(
    n: usize,
    seed: &mut u64,
) -> Vec<f32> {
    (0..n).map(|_| lcg(seed)).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn surf(
    rows: usize,
    cols: usize,
) -> Arc<AneIoSurface> {
    Arc::new(new_linear_surface(rows, cols).unwrap())
}

// ---- non-finite handling -------------------------------------------------------------------------

#[uzu_test]
fn row_max_abs_rejects_nan_and_inf() {
    assert_eq!(row_max_abs(&[1.0, -3.5, 2.0], "t").unwrap(), 3.5);
    assert!(matches!(
        row_max_abs(&[1.0, f32::NAN, 2.0], "t"),
        Err(AneError::NonFinite {
            stage: "t"
        })
    ));
    assert!(matches!(row_max_abs(&[f32::NEG_INFINITY], "t"), Err(AneError::NonFinite { .. })));
}

#[uzu_test]
fn token_scale_is_unchanged_for_fp16_safe_values_and_scales_down_otherwise() {
    // Previous behaviour: out_proj (32/max).clamp(1, 4096); 0 / tiny -> 1.
    for max in [1e-7f32, 0.0, 1e-3, 0.5, 8.0, 32.0, 100.0, 5_000.0, 60_000.0, 62_000.0, 65_000.0, 65_504.0] {
        let old = if max > 1e-6 {
            (32.0f32 / max).clamp(1.0, 4096.0)
        } else {
            1.0
        };
        assert_eq!(token_scale(max, 1.0, 4096.0), old, "out_proj max={max}");
        let old_mlp = if max > 1e-6 {
            (32.0f32 / max).clamp(0.25, 2048.0)
        } else {
            1.0
        };
        // Everything that previously fit in FP16 (<= 65504 after scaling) is exactly unchanged.
        if max * old_mlp <= 65504.0 {
            assert_eq!(token_scale(max, 0.25, 2048.0), old_mlp, "mlp max={max}");
        }
    }
    // Large peaks are scaled down so max*scale stays representable in FP16.
    for max in [70_000.0f32, 1.0e6, 3.0e9] {
        let s = token_scale(max, 1.0, 4096.0);
        assert!(s < 1.0 && f16::from_f32(max * s).is_finite(), "max={max} s={s}");
        let s = token_scale(max, 0.25, 2048.0);
        assert!(f16::from_f32(max * s).is_finite(), "mlp max={max} s={s}");
    }
}

#[uzu_test]
fn out_proj_scales_error_on_nan_row() {
    let mut rows = vec![1.0f32; 4 * 8];
    let mut scales = [0.0f32; 4];
    out_proj_token_scales(&rows, 8, 4, &mut scales).unwrap();
    rows[2 * 8 + 3] = f32::NAN;
    assert!(out_proj_token_scales(&rows, 8, 4, &mut scales).is_err());
}

#[uzu_test]
fn weight_conversion_rejects_saturated_or_non_finite_weights() {
    let ok = vec![bf16::from_f32(0.5); 4 * 8];
    assert!(bf16_to_fp16_iosurface(&ok, 4, 8).is_ok());
    let mut bad = ok.clone();
    bad[5] = bf16::from_f32(1.0e30); // saturates to inf in FP16
    assert!(matches!(bf16_to_fp16_iosurface(&bad, 4, 8), Err(AneError::NonFinite { .. })));
    bad[5] = bf16::NAN;
    assert!(matches!(bf16_to_fp16_iosurface(&bad, 4, 8), Err(AneError::NonFinite { .. })));

    // MXFP8: a NaN code (e4m3 0x7F) is intentionally mapped to 0 and stays accepted.
    let scales = vec![127u8; 4]; // 2^0
    let mut codes = vec![0x38u8; 4 * 32]; // 1.0
    assert!(mxfp8_to_fp16_iosurface(&codes, &scales, 4, 32).is_ok());
    codes[7] = 0x7F;
    assert!(mxfp8_to_fp16_iosurface(&codes, &scales, 4, 32).is_ok(), "NaN code -> 0 is intentional");
    // A huge E8M0 scale saturates FP16 and must be rejected.
    let huge_scales = vec![250u8; 4];
    assert!(matches!(
        mxfp8_to_fp16_iosurface(&vec![0x38u8; 4 * 32], &huge_scales, 4, 32),
        Err(AneError::NonFinite { .. })
    ));
}

// ---- worker pool / thread reuse -------------------------------------------------------------------

#[uzu_test]
fn pool_runs_every_block_and_is_reusable() {
    let pool = WorkerPool::new(4).unwrap();
    for round in 0..50usize {
        let mut data = vec![0usize; 1000];
        pool.for_each_chunk_mut(&mut data, 77, |i, blk| {
            for v in blk.iter_mut() {
                *v = i + round;
            }
        });
        for (i, blk) in data.chunks(77).enumerate() {
            assert!(blk.iter().all(|&v| v == i + round));
        }
    }
}

#[uzu_test]
fn pool_reraises_job_panics_and_stays_usable() {
    let pool = WorkerPool::new(2).unwrap();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.run(4, &|i| {
            if i == 2 {
                panic!("job boom");
            }
        })
    }));
    assert!(r.is_err());
    let counter = std::sync::atomic::AtomicUsize::new(0);
    pool.run(8, &|_| {
        counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    });
    assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 8);
}

#[uzu_test]
fn pooled_attention_is_bit_identical_to_single_threaded() {
    let pool = WorkerPool::new(4).unwrap();
    let (nh, nkv, hd) = (4usize, 2usize, 16usize);
    let (q_dim, kv_dim) = (nh * hd, nkv * hd);
    let total_qkvg = q_dim + 2 * kv_dim + nh;
    for (chunk_len, prev_len, window) in [(96usize, 200usize, None), (64, 192, Some(48u32)), (130, 400, Some(256))] {
        let mut seed = 42u64;
        let q = rand_vec(chunk_len * q_dim, &mut seed);
        let proj = rand_vec(chunk_len * total_qkvg, &mut seed);
        let k = rand_vec((prev_len + chunk_len) * kv_dim, &mut seed);
        let v = rand_vec((prev_len + chunk_len) * kv_dim, &mut seed);
        let params = AttnParams {
            q_chunk: &q,
            proj: &proj,
            k: &k,
            v: &v,
            q_dim,
            kv_dim,
            nh,
            hd,
            gqa_ratio: nh / nkv,
            scale: 1.0 / (hd as f32).sqrt(),
            prev_len,
            total_qkvg,
            sliding_window: window,
        };
        assert_eq!(attention_workers(chunk_len, prev_len), POOL_WORKERS, "pooled path must be exercised");
        let mut serial = vec![0.0f32; chunk_len * q_dim];
        run_attention(&pool, &params, 1, &mut serial);
        let mut pooled = vec![f32::NAN; chunk_len * q_dim];
        run_attention(&pool, &params, POOL_WORKERS, &mut pooled);
        assert_eq!(bits(&serial), bits(&pooled), "chunk_len={chunk_len} prev_len={prev_len}");
    }
}

fn swiglu_inputs(
    hd_mlp: usize,
    bucket: usize,
    seed: &mut u64,
) -> (Vec<f16>, Vec<f16>) {
    let g = rand_vec(hd_mlp * bucket, seed).into_iter().map(f16::from_f32).collect();
    let u = rand_vec(hd_mlp * bucket, seed).into_iter().map(f16::from_f32).collect();
    (g, u)
}

#[uzu_test]
fn pooled_swiglu_is_bit_identical_to_single_threaded() {
    let pool = WorkerPool::new(4).unwrap();
    let (hd_mlp, bucket) = (203usize, 256usize); // not divisible by 4 workers
    for chunk_len in [64usize, 100, 256] {
        let mut seed = 7u64 + chunk_len as u64;
        let (gt, up) = swiglu_inputs(hd_mlp, bucket, &mut seed);

        let mut scratch_a = vec![0.0f32; hd_mlp * chunk_len];
        let mut max_a = [0.0f32; MAX_BUCKET];
        swiglu_products(None, &gt, &up, hd_mlp, bucket, chunk_len, &mut scratch_a, &mut max_a).unwrap();
        let mut scratch_b = vec![0.0f32; hd_mlp * chunk_len];
        let mut max_b = [0.0f32; MAX_BUCKET];
        swiglu_products(Some(&pool), &gt, &up, hd_mlp, bucket, chunk_len, &mut scratch_b, &mut max_b).unwrap();
        assert_eq!(bits(&scratch_a), bits(&scratch_b));
        assert_eq!(bits(&max_a), bits(&max_b));

        let scales: Vec<f32> = (0..chunk_len).map(|t| token_scale(max_a[t], 0.25, 2048.0)).collect();
        let mut dst_a = vec![f16::ZERO; hd_mlp * bucket];
        let mut dst_b = vec![f16::ZERO; hd_mlp * bucket];
        swiglu_repack(None, &scratch_a, &scales, &mut dst_a, hd_mlp, bucket, chunk_len).unwrap();
        swiglu_repack(Some(&pool), &scratch_a, &scales, &mut dst_b, hd_mlp, bucket, chunk_len).unwrap();
        assert!(dst_a.iter().zip(&dst_b).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[uzu_test]
fn swiglu_rejects_non_finite_ane_output() {
    let pool = WorkerPool::new(4).unwrap();
    let (hd_mlp, bucket, chunk_len) = (16usize, 64usize, 64usize);
    let mut seed = 3u64;
    let (mut gt, up) = swiglu_inputs(hd_mlp, bucket, &mut seed);
    gt[5 * bucket + 9] = f16::NAN; // previously ignored by the `a > max` fold
    for p in [None, Some(&pool)] {
        let mut scratch = vec![0.0f32; hd_mlp * chunk_len];
        let mut max = [0.0f32; MAX_BUCKET];
        assert!(matches!(
            swiglu_products(p, &gt, &up, hd_mlp, bucket, chunk_len, &mut scratch, &mut max),
            Err(AneError::NonFinite { .. })
        ));
    }
    // Repack saturation: scaled product beyond FP16 range must error rather than write inf.
    let scratch = vec![1.0e6f32; hd_mlp * chunk_len];
    let scales = vec![1.0f32; chunk_len];
    let mut dst = vec![f16::ZERO; hd_mlp * bucket];
    assert!(swiglu_repack(None, &scratch, &scales, &mut dst, hd_mlp, bucket, chunk_len).is_err());
    assert!(swiglu_repack(Some(&pool), &scratch, &scales, &mut dst, hd_mlp, bucket, chunk_len).is_err());
}

// ---- shape validation ------------------------------------------------------------------------------

fn attn_layer(
    d: usize,
    hid: usize,
    nh: u32,
    nkv: u32,
    hd: u32,
) -> AneLfm3LayerWeights {
    let width = ((nh + 2 * nkv) * hd + nh) as usize;
    AneLfm3LayerWeights {
        mixer_norm: vec![1.0; d].into(),
        mixer_post_norm: None,
        mlp_norm: vec![1.0; d].into(),
        mlp_post_norm: None,
        mixer: AneLfm3MixerWeights::Attention {
            qkvg_proj_w: surf(width, d),
            out_proj_w: surf(d, d),
            q_norm: vec![1.0; hd as usize].into(),
            k_norm: vec![1.0; hd as usize].into(),
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            rope_dim: hd,
            rope_base: 10000.0,
            sliding_window: None,
        },
        w_up: surf(hid, d),
        w_gate: surf(hid, d),
        w_down: surf(d, hid),
    }
}

#[uzu_test]
fn coprocessor_shape_validation() {
    let (d, hid) = (64usize, 128usize);
    let norm = vec![1.0f32; d];
    let good = vec![attn_layer(d, hid, 4, 2, 16), attn_layer(d, hid, 4, 2, 16)];
    validate_coprocessor_shapes(d as u32, hid as u32, &good, &norm).expect("valid shapes");

    // nh * hd != d
    let bad = vec![attn_layer(d, hid, 4, 2, 8)];
    let err = validate_coprocessor_shapes(d as u32, hid as u32, &bad, &norm).unwrap_err();
    assert!(matches!(err, AneError::ShapeMismatch(_)), "{err}");

    // differing qkvg widths across attention layers (different kv heads, same nh*hd == d)
    let mixed = vec![attn_layer(d, hid, 4, 2, 16), attn_layer(d, hid, 4, 4, 16)];
    let err = validate_coprocessor_shapes(d as u32, hid as u32, &mixed, &norm).unwrap_err();
    assert!(err.to_string().contains("qkvg width"), "{err}");

    // wrong output norm / undersized weight surface / bad head ratio
    assert!(validate_coprocessor_shapes(d as u32, hid as u32, &good, &norm[..d - 1]).is_err());
    let mut small = vec![attn_layer(d, hid, 4, 2, 16)];
    small[0].w_up = surf(1, 1); // 49152-byte minimum still < 128*64*2? ensure with bigger hid below
    assert!(validate_coprocessor_shapes(d as u32, 100_000, &small, &norm).is_err());
    assert!(validate_coprocessor_shapes(d as u32, hid as u32, &[attn_layer(d, hid, 4, 3, 16)], &norm).is_err());
}

// ---- panic containment ------------------------------------------------------------------------------

#[uzu_test]
fn catch_panic_as_err_maps_panics() {
    let err = catch_panic_as_err::<()>(|| panic!("kaboom {}", 7)).unwrap_err();
    assert!(matches!(&err, AneError::Panicked(m) if m.contains("kaboom 7")), "{err}");
    let err = catch_panic_as_err::<()>(|| std::panic::panic_any(5u8)).unwrap_err();
    assert!(matches!(err, AneError::Panicked(_)));
    assert_eq!(catch_panic_as_err(|| Ok(3)).unwrap(), 3);
    assert!(matches!(catch_panic_as_err::<()>(|| Err(AneError::Unavailable("x"))), Err(AneError::Unavailable("x"))));
}

#[uzu_test]
fn pool_dead_worker_inline_fallback_runs_jobs_and_defers_panics() {
    let pool = WorkerPool::with_dead_workers(2);
    let counter = std::sync::atomic::AtomicUsize::new(0);
    pool.run(5, &|_| {
        counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    });
    assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 5);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.run(4, &|i| {
            if i == 1 {
                panic!("inline boom");
            }
        })
    }));
    assert!(r.is_err(), "inline-fallback panic must be re-raised after draining, not lost");
}

#[uzu_test]
fn pool_reentrant_run_is_rejected_in_debug_builds() {
    if !cfg!(debug_assertions) {
        return;
    }
    let pool = WorkerPool::new(2).unwrap();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.run(1, &|_| pool.run(1, &|_| {}));
    }));
    assert!(r.is_err());
    pool.run(2, &|_| {}); // pool still usable
}

// ---- ANE linear output tail (real ANE; skipped where ANE is unavailable) -------------------------

/// Relative RMS error of `y` against `y_ref` over `rows` of a row-major `[s, out_c]` output.
fn linear_rows_rel_err(
    y: &[f32],
    y_ref: &[f32],
    out_c: usize,
    s: usize,
    rows: std::ops::Range<usize>,
) -> f64 {
    let (mut err, mut norm) = (0f64, 0f64);
    for t in 0..s {
        for r in rows.clone() {
            let (a, b) = (y[t * out_c + r] as f64, y_ref[t * out_c + r] as f64);
            err += (a - b) * (a - b);
            norm += b * b;
        }
    }
    (err / norm.max(1e-30)).sqrt()
}

/// The ANE computes a short output tail of a 1x1 linear wrongly at large K and S >= 256: 2048->3088 at S=256
/// (LFM3's qkvg width, whose last 16 rows are the per-head gates) got the last 16 rows wrong. The surfaces are
/// built the way LFM3 prefill builds them.
#[uzu_test]
fn ane_linear_short_output_tail_matches_cpu() {
    if !crate::backends::ane::is_available() {
        return;
    }
    let cache = OrionTemplateCache::new();
    for s in [256usize, 512] {
        check_linear_tail(&cache, 2048, 3088, s);
    }
}

fn check_linear_tail(
    cache: &OrionTemplateCache,
    in_c: usize,
    out_c: usize,
    s: usize,
) {
    let mut seed = 7u64;
    // `lcg` spans [-2, 0]; shift to zero mean so a shared offset cannot hide per-row errors.
    let mut centered = || lcg(&mut seed) + 1.0;
    let x: Vec<f32> = (0..s * in_c).map(|_| centered()).collect();
    let w: Vec<bf16> = (0..out_c * in_c).map(|_| bf16::from_f32(centered() * 0.02)).collect();
    let w_surf = bf16_to_fp16_iosurface(&w, out_c, in_c).unwrap();
    let x_surf = AneIoSurface::new_fp16_channel_first(in_c, s).unwrap();
    x_surf.write_from_row_major_f32(&x, in_c, s, s).unwrap();
    let y_surf = new_linear_surface(out_c, s).unwrap();
    // An output surface without the padded rows is refused, never written past.
    let tight = AneIoSurface::new_fp16_channel_first(out_c, s).unwrap();
    let err = cache.eval_linear_1x1(in_c as u32, out_c as u32, s as u32, &x_surf, &w_surf, &tight).unwrap_err();
    assert!(matches!(&err, AneError::ShapeMismatch(m) if m.contains("linear output")), "{err}");
    cache.eval_linear_1x1(in_c as u32, out_c as u32, s as u32, &x_surf, &w_surf, &y_surf).unwrap();
    let mut y = vec![0f32; s * out_c];
    y_surf.read_to_row_major_f32(&mut y, out_c, s, s).unwrap();

    // Reference on fp16-rounded inputs with f32 accumulation, for the first and last 64 rows only.
    let x16: Vec<f32> = x.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let mut y_ref = vec![0f32; s * out_c];
    for t in 0..s {
        for r in (0..64).chain(out_c - 64..out_c) {
            let w_row = &w[r * in_c..(r + 1) * in_c];
            let x_row = &x16[t * in_c..(t + 1) * in_c];
            y_ref[t * out_c + r] = w_row.iter().zip(x_row).map(|(a, b)| f16::from_f32(a.to_f32()).to_f32() * b).sum();
        }
    }
    // fp16 rounding alone gives ~2e-4 here; the broken tail gave ~2e-2.
    let head = linear_rows_rel_err(&y, &y_ref, out_c, s, 0..64);
    let tail = linear_rows_rel_err(&y, &y_ref, out_c, s, out_c - 16..out_c);
    assert!(head < 2e-3, "S={s}: first 64 rows relative RMS error {head:.3e}");
    assert!(tail < 2e-3, "S={s}: last 16 rows (the short tail) relative RMS error {tail:.3e}");
}

#[uzu_test]
fn linear_surfaces_are_padded_to_the_row_alignment_and_zeroed() {
    use crate::backends::ane::orion_compiler::{ANE_LINEAR_ROW_ALIGN, ane_linear_rows};
    assert_eq!(ANE_LINEAR_ROW_ALIGN, 64);
    assert_eq!(ane_linear_rows(3088), 3136);
    assert_eq!(ane_linear_rows(3072), 3072, "aligned widths are unchanged");
    assert_eq!(ane_linear_rows(1), 64);
    let w: Vec<bf16> = (0..3 * 8).map(|i| bf16::from_f32(i as f32 + 1.0)).collect();
    let s = bf16_to_fp16_iosurface(&w, 3, 8).unwrap();
    assert!(s.byte_len() >= 64 * 8 * 2);
    s.read_f16(|v| {
        assert_eq!(v[3 * 8 - 1].to_f32(), 24.0, "real rows are kept");
        assert!(v[3 * 8..64 * 8].iter().all(|x| x.to_f32() == 0.0), "padding rows are zero");
    })
    .unwrap();
}

// ---- prefill timing breakdown ----------------------------------------------------------------------

#[uzu_test]
fn prefill_timings_accumulate_and_format() {
    use std::time::Duration;

    let ms = Duration::from_millis;
    let timings = AnePrefillTimings {
        total: ms(100),
        ane: ms(30),
        io: ms(10),
        attn: ms(25),
    };
    assert_eq!(timings.cpu(), ms(60));
    assert!((timings.ane_share_percent() - 30.0).abs() < 1e-9);
    assert_eq!(timings.summary(), "ane=30.0ms cpu=60.0ms io=10.0ms ane_share=30% attn=25.0ms");

    // `ane + io` can never push the derived CPU share below zero, and an empty prefill has no share.
    let skewed = AnePrefillTimings {
        total: ms(10),
        ane: ms(8),
        io: ms(5),
        attn: ms(0),
    };
    assert_eq!(skewed.cpu(), Duration::ZERO);
    assert_eq!(AnePrefillTimings::default().ane_share_percent(), 0.0);

    // `timed` adds to the slot rather than overwriting it, and returns the closure's value.
    let mut slot = Duration::ZERO;
    assert_eq!(timed(&mut slot, || 7), 7);
    let first = slot;
    timed(&mut slot, || std::thread::sleep(ms(2)));
    assert!(slot >= first + ms(2));
}

fn synthetic_layer(
    d: usize,
    hid: usize,
    attention: bool,
    seed: &mut u64,
) -> AneLfm3LayerWeights {
    let conv_weights: Box<[f32]> = (0..3 * d).map(|_| (lcg(seed) + 1.0) * 0.1).collect();
    let mut weights = |rows: usize, cols: usize| {
        let w: Vec<bf16> = (0..rows * cols).map(|_| bf16::from_f32((lcg(seed) + 1.0) * 0.02)).collect();
        bf16_to_fp16_iosurface(&w, rows, cols).unwrap()
    };
    let mixer = if attention {
        let (nh, nkv, hd) = (4u32, 2u32, (d / 4) as u32);
        AneLfm3MixerWeights::Attention {
            qkvg_proj_w: weights(((nh + 2 * nkv) * hd + nh) as usize, d),
            out_proj_w: weights(d, d),
            q_norm: vec![1.0; hd as usize].into(),
            k_norm: vec![1.0; hd as usize].into(),
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            rope_dim: hd,
            rope_base: 10000.0,
            sliding_window: None,
        }
    } else {
        AneLfm3MixerWeights::ShortConv {
            in_proj_w: weights(3 * d, d),
            out_proj_w: weights(d, d),
            conv_weights,
            kernel_size: 3,
        }
    };
    AneLfm3LayerWeights {
        mixer_norm: vec![1.0; d].into(),
        mixer_post_norm: None,
        mlp_norm: vec![1.0; d].into(),
        mlp_post_norm: None,
        mixer,
        w_up: weights(hid, d),
        w_gate: weights(hid, d),
        w_down: weights(d, hid),
    }
}

/// Real-ANE prefill on a small synthetic model (skipped where ANE is unavailable): the breakdown must be
/// self-consistent, and the numbers are printed for `--nocapture` runs.
#[uzu_test]
fn ane_prefill_reports_timing_breakdown() {
    use crate::engine::governor::MemoryGovernorConfig;

    if !crate::backends::ane::is_available() {
        return;
    }
    let (d, hid, seq) = (512usize, 1024usize, 300usize);
    let mut seed = 11u64;
    let layers = vec![
        synthetic_layer(d, hid, false, &mut seed),
        synthetic_layer(d, hid, true, &mut seed),
        synthetic_layer(d, hid, false, &mut seed),
        synthetic_layer(d, hid, true, &mut seed),
    ];
    let governor = MemoryGovernor::new(MemoryGovernorConfig::with_wired_limit_bytes(256 * 1024 * 1024));
    let pool = AneLfm3WeightPool::reserve(&governor, 64 * 1024 * 1024).unwrap();
    let coprocessor = AneLfm3Coprocessor::new(d as u32, hid as u32, 1e-5, layers, vec![1.0; d].into(), pool).unwrap();
    coprocessor.warmup_buckets().unwrap();

    let embeddings: Vec<f32> = (0..seq * d).map(|_| (lcg(&mut seed) + 1.0) * 0.1).collect();
    let output = coprocessor.prefill_embeddings(&embeddings, seq as u32, None).unwrap();
    let t = output.timings;
    println!("[ane] synthetic prefill: {seq} tokens, {}", t.summary());

    assert!(t.total > std::time::Duration::ZERO);
    assert!(t.ane > std::time::Duration::ZERO, "every layer evaluates on the ANE");
    assert!(t.io > std::time::Duration::ZERO, "every ANE call is bracketed by surface copies");
    assert!(t.ane + t.io <= t.total, "timed phases cannot exceed the wall clock");
    assert_eq!(t.cpu() + t.ane + t.io, t.total);
    assert!((0.0..=100.0).contains(&t.ane_share_percent()));
}

// ---- Accelerate (AMX) attention -------------------------------------------------------------------

/// Random GQA attention inputs with the qkvg row layout the prefill uses.
fn attn_case(
    nh: usize,
    nkv: usize,
    hd: usize,
    chunk_len: usize,
    prev_len: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (q_dim, kv_dim) = (nh * hd, nkv * hd);
    let total_qkvg = q_dim + 2 * kv_dim + nh;
    let mut seed = seed;
    // Scale like RMS-normed q/k so scores have a realistic spread.
    let q = rand_vec(chunk_len * q_dim, &mut seed).into_iter().map(|x| x * 0.5).collect();
    let proj = rand_vec(chunk_len * total_qkvg, &mut seed);
    let k = rand_vec((prev_len + chunk_len) * kv_dim, &mut seed).into_iter().map(|x| x * 0.5).collect();
    let v = rand_vec((prev_len + chunk_len) * kv_dim, &mut seed);
    (q, proj, k, v)
}

fn attn_max_rel_err(
    reference: &[f32],
    candidate: &[f32],
) -> f32 {
    let scale = reference.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-6);
    reference.iter().zip(candidate).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / scale
}

#[uzu_test]
fn accelerate_attention_matches_reference() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    // (nh, nkv, hd, chunk_len, prev_len, window): LFM3 shapes (16/4/128) for full and sliding layers, a cold
    // start, an odd tail chunk, a chunk shorter than the window, and a small odd geometry.
    let cases = [
        (16usize, 4usize, 128usize, 512usize, 1536usize, None),
        (16, 4, 128, 512, 1536, Some(256u32)),
        (16, 4, 128, 64, 0, None),
        (16, 4, 128, 37, 4096, None),
        (16, 4, 128, 100, 300, Some(256)),
        (4, 2, 16, 130, 400, Some(48)),
        (4, 1, 32, 1, 0, None),
        // GQA ratio 1, heads not divisible by the worker count (pooled), window 1 and window 0 (both one key).
        (6, 6, 16, 100, 300, Some(1)),
        (6, 3, 16, 80, 200, Some(0)),
    ];
    for (nh, nkv, hd, chunk_len, prev_len, window) in cases {
        let (q, proj, k, v) = attn_case(nh, nkv, hd, chunk_len, prev_len, 7 + chunk_len as u64);
        let (q_dim, kv_dim) = (nh * hd, nkv * hd);
        let params = AttnParams {
            q_chunk: &q,
            proj: &proj,
            k: &k,
            v: &v,
            q_dim,
            kv_dim,
            nh,
            hd,
            gqa_ratio: nh / nkv,
            scale: 1.0 / (hd as f32).sqrt(),
            prev_len,
            total_qkvg: q_dim + 2 * kv_dim + nh,
            sliding_window: window,
        };
        let mut reference = vec![0.0f32; chunk_len * q_dim];
        run_attention(&pool, &params, 1, &mut reference);
        let mut fast = vec![f32::NAN; chunk_len * q_dim];
        run_attention_accelerate(&pool, &params, &mut fast).unwrap();
        let err = attn_max_rel_err(&reference, &fast);
        assert!(
            err < 2e-5,
            "nh={nh} nkv={nkv} hd={hd} chunk={chunk_len} prev={prev_len} window={window:?}: max rel err {err:e}"
        );
        // Deterministic: the same inputs give bit-identical output.
        let mut again = vec![f32::NAN; chunk_len * q_dim];
        run_attention_accelerate(&pool, &params, &mut again).unwrap();
        assert_eq!(bits(&fast), bits(&again), "non-deterministic for chunk={chunk_len} prev={prev_len}");
    }
}

#[uzu_test]
fn accelerate_attention_rejects_non_finite_kv() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    let (nh, nkv, hd, chunk_len, prev_len) = (4usize, 2usize, 16usize, 70usize, 200usize);
    let (q, proj, k, mut v) = attn_case(nh, nkv, hd, chunk_len, prev_len, 3);
    let (q_dim, kv_dim) = (nh * hd, nkv * hd);
    // A non-finite value in the last key row: every query row's tile range includes it via masking only.
    v[(prev_len + chunk_len - 1) * kv_dim] = f32::INFINITY;
    let params = AttnParams {
        q_chunk: &q,
        proj: &proj,
        k: &k,
        v: &v,
        q_dim,
        kv_dim,
        nh,
        hd,
        gqa_ratio: nh / nkv,
        scale: 1.0 / (hd as f32).sqrt(),
        prev_len,
        total_qkvg: q_dim + 2 * kv_dim + nh,
        sliding_window: None,
    };
    let mut out = vec![0.0f32; chunk_len * q_dim];
    let err = run_attention_accelerate(&pool, &params, &mut out).unwrap_err();
    assert!(matches!(err, AneError::NonFinite { .. }), "{err}");
}

#[uzu_test]
fn ane_attention_backend_env_parsing() {
    assert_eq!(parse_attention_backend(None), (AttentionBackend::Scalar, None));
    assert_eq!(parse_attention_backend(Some("")), (AttentionBackend::Scalar, None));
    assert_eq!(parse_attention_backend(Some("0")), (AttentionBackend::Scalar, None));
    assert_eq!(parse_attention_backend(Some(" 1 ")), (AttentionBackend::Accelerate, None));
    assert_eq!(parse_attention_backend(Some("true")), (AttentionBackend::Accelerate, None));
    let (backend, warning) = parse_attention_backend(Some("fast"));
    assert_eq!(backend, AttentionBackend::Scalar);
    assert!(warning.unwrap().contains(ANE_ATTN_ACCELERATE_ENV));
}

/// Reports reference vs Accelerate time for one LFM3 full-attention chunk late in a 16K prompt (no assertion on
/// speed: timing depends on load; run with --nocapture to see it).
#[uzu_test]
fn accelerate_attention_speed_report() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    let (nh, nkv, hd, chunk_len, prev_len) = (16usize, 4usize, 128usize, 512usize, 15872usize);
    let (q, proj, k, v) = attn_case(nh, nkv, hd, chunk_len, prev_len, 99);
    let (q_dim, kv_dim) = (nh * hd, nkv * hd);
    let params = AttnParams {
        q_chunk: &q,
        proj: &proj,
        k: &k,
        v: &v,
        q_dim,
        kv_dim,
        nh,
        hd,
        gqa_ratio: nh / nkv,
        scale: 1.0 / (hd as f32).sqrt(),
        prev_len,
        total_qkvg: q_dim + 2 * kv_dim + nh,
        sliding_window: None,
    };
    let mut reference = vec![0.0f32; chunk_len * q_dim];
    let started = std::time::Instant::now();
    run_attention(&pool, &params, attention_workers(chunk_len, prev_len), &mut reference);
    let scalar = started.elapsed();
    let mut fast = vec![0.0f32; chunk_len * q_dim];
    let started = std::time::Instant::now();
    run_attention_accelerate(&pool, &params, &mut fast).unwrap();
    let accelerate = started.elapsed();
    eprintln!(
        "[ane-attn] chunk={chunk_len} prev={prev_len}: scalar {:.1} ms, accelerate {:.1} ms ({:.1}x), max rel err {:e}",
        scalar.as_secs_f64() * 1e3,
        accelerate.as_secs_f64() * 1e3,
        scalar.as_secs_f64() / accelerate.as_secs_f64(),
        attn_max_rel_err(&reference, &fast)
    );
}

// ---- parallel surface pack/unpack (must be bit-identical to the AneIoSurface methods) ----------------

fn f16_bits(v: &[f16]) -> Vec<u16> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// (channels, active, bucket): LFM3 widths (2048 hidden, 3088 qkvg, 6144 conv in_proj) at full and partial buckets,
/// plus odd shapes that exercise every tile tail.
const IO_SHAPES: [(usize, usize, usize); 10] = [
    (2048, 512, 512),
    (3088, 512, 512),
    (6144, 512, 512),
    (3088, 256, 256),
    (6144, 100, 256),
    (2048, 37, 64),
    (2048, 64, 64),
    (33, 9, 64),
    (5, 3, 8),
    (40, 0, 64),
];

#[uzu_test]
fn parallel_pack_matches_surface_write_bit_for_bit() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    for (channels, active, bucket) in IO_SHAPES {
        let mut seed = (channels * 31 + active) as u64;
        // Values up to ~200 with token scales up to ~50 reach the FP16 range without saturating.
        let src: Vec<f32> = rand_vec(active * channels, &mut seed).into_iter().map(|x| x * 100.0).collect();
        let scales: Vec<f32> = (0..active).map(|t| 0.25 + (t % 13) as f32 * 3.5).collect();
        for scaled in [false, true] {
            let surface = AneIoSurface::new_fp16_channel_first(channels, bucket).unwrap();
            // Garbage first, so the padding must really be zeroed by both paths.
            surface.write_f16(|d| d.fill(f16::from_f32(-7.0))).unwrap();
            if scaled {
                surface.write_from_row_major_f32_token_scaled(&src, channels, active, bucket, &scales).unwrap();
            } else {
                surface.write_from_row_major_f32(&src, channels, active, bucket).unwrap();
            }
            let expected = surface.read_f16(|d| f16_bits(&d[..channels * bucket])).unwrap();
            for use_pool in [false, true] {
                let mut dst = vec![f16::from_f32(-7.0); channels * bucket];
                pack_channel_first(
                    use_pool.then_some(&pool),
                    &src,
                    channels,
                    active,
                    bucket,
                    scaled.then_some(&scales[..]),
                    &mut dst,
                    "test",
                )
                .unwrap();
                assert_eq!(
                    f16_bits(&dst),
                    expected,
                    "pack channels={channels} active={active} bucket={bucket} scaled={scaled} pool={use_pool}"
                );
            }
        }
    }
}

#[uzu_test]
fn parallel_unpack_matches_surface_read_bit_for_bit() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    for (channels, active, bucket) in IO_SHAPES {
        let mut seed = (channels * 17 + active) as u64;
        let raw: Vec<f16> =
            rand_vec(channels * bucket, &mut seed).into_iter().map(|x| f16::from_f32(x * 300.0)).collect();
        let scales: Vec<f32> = (0..active).map(|t| 0.25 + (t % 11) as f32 * 7.0).collect();
        let surface = AneIoSurface::new_fp16_channel_first(channels, bucket).unwrap();
        surface.write_f16(|d| d[..raw.len()].copy_from_slice(&raw)).unwrap();
        for scaled in [false, true] {
            let mut expected = vec![0.0f32; active * channels];
            if scaled {
                surface.read_to_row_major_f32_token_scaled(&mut expected, channels, active, bucket, &scales).unwrap();
            } else {
                surface.read_to_row_major_f32(&mut expected, channels, active, bucket).unwrap();
            }
            for use_pool in [false, true] {
                let mut dst = vec![f32::NAN; active * channels];
                unpack_channel_first(
                    use_pool.then_some(&pool),
                    &raw,
                    channels,
                    active,
                    bucket,
                    scaled.then_some(&scales[..]),
                    &mut dst,
                    "test",
                )
                .unwrap();
                assert_eq!(
                    bits(&dst),
                    bits(&expected),
                    "unpack channels={channels} active={active} bucket={bucket} scaled={scaled} pool={use_pool}"
                );
            }
        }
    }
}

#[uzu_test]
fn parallel_pack_and_unpack_reject_non_finite_and_bad_shapes() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    let (channels, active, bucket) = (64usize, 70usize, 128usize);
    for use_pool in [false, true] {
        let p = use_pool.then_some(&pool);
        // 1e6 saturates FP16 (max 65504); so does a finite value pushed over by its token scale.
        let mut src = vec![1.0f32; active * channels];
        src[69 * channels + 63] = 1e6;
        let mut dst = vec![f16::ZERO; channels * bucket];
        let err = pack_channel_first(p, &src, channels, active, bucket, None, &mut dst, "fp16 pack").unwrap_err();
        assert!(
            matches!(
                err,
                AneError::NonFinite {
                    stage: "fp16 pack"
                }
            ),
            "{err}"
        );
        src[69 * channels + 63] = 1000.0;
        let scales = vec![100.0f32; active];
        let err = pack_channel_first(p, &src, channels, active, bucket, Some(&scales), &mut dst, "s").unwrap_err();
        assert!(matches!(err, AneError::NonFinite { .. }), "{err}");

        let mut raw = vec![f16::ONE; channels * bucket];
        raw[5 * bucket + 3] = f16::NAN;
        let mut out = vec![0.0f32; active * channels];
        let err = unpack_channel_first(p, &raw, channels, active, bucket, None, &mut out, "read").unwrap_err();
        assert!(
            matches!(
                err,
                AneError::NonFinite {
                    stage: "read"
                }
            ),
            "{err}"
        );
        // A NaN in the padding (t >= active) is never read.
        raw[5 * bucket + 3] = f16::ONE;
        raw[5 * bucket + 100] = f16::NAN;
        unpack_channel_first(p, &raw, channels, active, bucket, None, &mut out, "read").unwrap();

        for (a, b) in [(129usize, 128usize), (0, 0)] {
            let err = pack_channel_first(p, &src, channels, a, b, None, &mut dst, "shape").unwrap_err();
            assert!(matches!(err, AneError::ShapeMismatch(_)), "{err}");
            let err = unpack_channel_first(p, &raw, channels, a, b, None, &mut out, "shape").unwrap_err();
            assert!(matches!(err, AneError::ShapeMismatch(_)), "{err}");
        }
        let err = pack_channel_first(p, &src, channels, active, bucket, Some(&scales[..3]), &mut dst, "s").unwrap_err();
        assert!(matches!(err, AneError::ShapeMismatch(_)), "{err}");
    }
}

/// Reports old (AneIoSurface methods) vs new (pooled, tiled) copy time for one full 512-token bucket (no assertion
/// on speed; run with --nocapture to see it).
#[uzu_test]
fn parallel_io_speed_report() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    let bucket = 512usize;
    for channels in [2048usize, 3088, 6144] {
        let mut seed = channels as u64;
        let src: Vec<f32> = rand_vec(bucket * channels, &mut seed);
        let scales = vec![1.5f32; bucket];
        let surface = AneIoSurface::new_fp16_channel_first(channels, bucket).unwrap();
        let mut rows = vec![0.0f32; bucket * channels];
        let reps = 20;
        let time = |f: &mut dyn FnMut()| {
            f();
            let started = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            started.elapsed().as_secs_f64() * 1e3 / reps as f64
        };
        let old_w = time(&mut || surface.write_from_row_major_f32(&src, channels, bucket, bucket).unwrap());
        let new_w = time(&mut || {
            surface
                .write_f16(|d| pack_channel_first(Some(&pool), &src, channels, bucket, bucket, None, d, "w"))
                .unwrap()
                .unwrap()
        });
        let old_ws = time(&mut || {
            surface.write_from_row_major_f32_token_scaled(&src, channels, bucket, bucket, &scales).unwrap()
        });
        let new_ws = time(&mut || {
            surface
                .write_f16(|d| pack_channel_first(Some(&pool), &src, channels, bucket, bucket, Some(&scales), d, "w"))
                .unwrap()
                .unwrap()
        });
        let old_r = time(&mut || surface.read_to_row_major_f32(&mut rows, channels, bucket, bucket).unwrap());
        let new_r = time(&mut || {
            surface
                .read_f16(|s| unpack_channel_first(Some(&pool), s, channels, bucket, bucket, None, &mut rows, "r"))
                .unwrap()
                .unwrap()
        });
        let old_rs = time(&mut || {
            surface.read_to_row_major_f32_token_scaled(&mut rows, channels, bucket, bucket, &scales).unwrap()
        });
        let new_rs = time(&mut || {
            surface
                .read_f16(|s| {
                    unpack_channel_first(Some(&pool), s, channels, bucket, bucket, Some(&scales), &mut rows, "r")
                })
                .unwrap()
                .unwrap()
        });
        eprintln!(
            "[ane-io] channels={channels} bucket={bucket} ms old->new: write {old_w:.2}->{new_w:.2}, write_scaled \
             {old_ws:.2}->{new_ws:.2}, read {old_r:.2}->{new_r:.2}, read_scaled {old_rs:.2}->{new_rs:.2}"
        );
    }
}

// ---- parallel per-token CPU work (must be bit-identical to the former inline loops) --------------------
// Each `ref_*` below is the loop it replaced, copied verbatim from `prefill_embeddings_inner` before the change.

fn same_bits(
    a: &[f32],
    b: &[f32],
    what: &str,
) {
    assert_eq!(bits(a), bits(b), "{what}");
}

fn cpu_cases() -> [(usize, usize); 6] {
    // (d, chunk_len): LFM3 hidden at a full bucket, an odd tail, a pool-sized chunk, and a small odd geometry.
    // Plus a width that is not a multiple of 8 (SIMD remainder paths) and chunks with fewer blocks than workers.
    [(2048, 512), (2048, 37), (2048, 64), (24, 70), (27, 66), (2048, 3)]
}

#[uzu_test]
fn silu_table_matches_direct_expression_for_every_f16() {
    let table = silu_table();
    assert_eq!(table.len(), 1 << 16);
    for b in 0..=u16::MAX {
        let g = round_bf16_fast(f16::from_bits(b).to_f32());
        let direct = g / (1.0f32 + (-g).exp());
        let got = table[b as usize];
        assert!(got.to_bits() == direct.to_bits() || (got.is_nan() && direct.is_nan()), "bits {b:#06x}");
    }
}

#[uzu_test]
fn swiglu_block_matches_direct_expression() {
    let (hd_mlp, bucket, chunk_len) = (40usize, 64usize, 37usize);
    let mut seed = 5u64;
    let mut gt: Vec<f16> = rand_vec(hd_mlp * bucket, &mut seed).into_iter().map(|x| f16::from_f32(x * 6.0)).collect();
    let up: Vec<f16> = rand_vec(hd_mlp * bucket, &mut seed).into_iter().map(|x| f16::from_f32(x * 3.0)).collect();
    // Extremes of the gate: largest finite, smallest subnormal, signed zero.
    gt[0] = f16::MAX;
    gt[1] = f16::MIN;
    gt[2] = f16::from_bits(1);
    gt[3] = f16::NEG_ZERO;
    let mut scratch = vec![0.0f32; hd_mlp * chunk_len];
    let mut tok_max = [0.0f32; MAX_BUCKET];
    assert!(swiglu_block(&gt, &up, bucket, chunk_len, 0, &mut scratch, &mut tok_max));
    let mut want_max = [0.0f32; MAX_BUCKET];
    for ch in 0..hd_mlp {
        for t in 0..chunk_len {
            let idx = ch * bucket + t;
            let g = round_bf16_fast(gt[idx].to_f32());
            let u = round_bf16_fast(up[idx].to_f32());
            let prod = round_bf16_fast(u * (g / (1.0f32 + (-g).exp())));
            assert_eq!(scratch[ch * chunk_len + t].to_bits(), prod.to_bits(), "ch={ch} t={t}");
            want_max[t] = want_max[t].max(prod.abs());
        }
    }
    assert_eq!(bits(&tok_max), bits(&want_max));
}

#[uzu_test]
fn parallel_norm_scale_and_residual_match_former_loops() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    for (d, chunk_len) in cpu_cases() {
        let mut seed = (d + chunk_len) as u64;
        let x: Vec<f32> = rand_vec(chunk_len * d, &mut seed).into_iter().map(|v| v * 3.0).collect();
        let weight = rand_vec(d, &mut seed);
        let post = rand_vec(d, &mut seed);
        let delta = rand_vec(chunk_len * d, &mut seed);
        let eps = 1e-5f32;
        for use_pool in [false, true] {
            let p = use_pool.then_some(&pool);
            let what = format!("d={d} chunk={chunk_len} pool={use_pool}");

            // Pre-norm.
            let mut want = vec![0.0f32; chunk_len * d];
            for t in 0..chunk_len {
                rms_norm_in_place(&x[t * d..(t + 1) * d], &weight, eps, &mut want[t * d..(t + 1) * d]);
            }
            round_bf16_slice(&mut want[..chunk_len * d]);
            let mut got = vec![f32::NAN; chunk_len * d];
            norm_rows_rounded(p, &x, &weight, eps, &mut got, d).unwrap();
            same_bits(&want, &got, &format!("norm {what}"));

            // Token scales + rounding.
            let mut want_rows = delta.iter().map(|v| v * 40.0).collect::<Vec<f32>>();
            let mut want_scales = vec![0.0f32; chunk_len];
            out_proj_token_scales(&want_rows, d, chunk_len, &mut want_scales).unwrap();
            round_bf16_slice(&mut want_rows[..chunk_len * d]);
            let mut got_rows = delta.iter().map(|v| v * 40.0).collect::<Vec<f32>>();
            let mut got_scales = vec![f32::NAN; chunk_len];
            token_scales_then_round(p, &mut got_rows, d, &mut got_scales).unwrap();
            same_bits(&want_rows, &got_rows, &format!("scaled rows {what}"));
            same_bits(&want_scales, &got_scales, &format!("scales {what}"));

            // Residual add, with and without the sandwich post-norm.
            for post_norm in [None, Some(&post[..])] {
                let (mut wx, mut wd, mut ws) = (x.clone(), delta.clone(), vec![0.0f32; chunk_len * d]);
                round_bf16_slice(&mut wd[..chunk_len * d]);
                if let Some(post_norm) = post_norm {
                    for t in 0..chunk_len {
                        rms_norm_in_place(&wd[t * d..(t + 1) * d], post_norm, eps, &mut ws[t * d..(t + 1) * d]);
                    }
                    round_bf16_slice(&mut ws[..chunk_len * d]);
                    for (h, &dl) in wx.iter_mut().zip(ws[..chunk_len * d].iter()) {
                        *h += dl;
                    }
                } else {
                    for (h, &dl) in wx.iter_mut().zip(wd[..chunk_len * d].iter()) {
                        *h += dl;
                    }
                }
                round_bf16_slice(&mut wx);
                let (mut gx, mut gd, mut gs) = (x.clone(), delta.clone(), vec![0.0f32; chunk_len * d]);
                residual_add_rows(p, &mut gx, &mut gd, &mut gs, post_norm, eps, d).unwrap();
                same_bits(&wx, &gx, &format!("residual x post={} {what}", post_norm.is_some()));
                same_bits(&wd, &gd, &format!("residual delta {what}"));
            }
        }
    }
}

#[uzu_test]
fn parallel_token_scales_reject_non_finite() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    let (d, chunk_len) = (16usize, 70usize);
    for use_pool in [false, true] {
        let mut rows = vec![1.0f32; chunk_len * d];
        rows[69 * d + 3] = f32::NAN;
        let mut scales = vec![0.0f32; chunk_len];
        let err = token_scales_then_round(use_pool.then_some(&pool), &mut rows, d, &mut scales).unwrap_err();
        assert!(
            matches!(
                err,
                AneError::NonFinite {
                    stage: "mixer output before out_proj"
                }
            ),
            "{err}"
        );
    }
}

#[uzu_test]
fn parallel_short_conv_matches_former_loops() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    let ksz = 3usize;
    let hist_len = ksz - 1;
    for (d, chunk_len) in cpu_cases() {
        let mut seed = (d * 3 + chunk_len) as u64;
        let chunk_proj = rand_vec(chunk_len * 3 * d, &mut seed);
        let conv_weights = rand_vec(ksz * d, &mut seed);
        let ring = rand_vec(hist_len * d, &mut seed);

        let mut want_in = vec![0.0f32; (hist_len + chunk_len) * d];
        want_in[..hist_len * d].copy_from_slice(&ring);
        for t in 0..chunk_len {
            let row = &chunk_proj[t * 3 * d..(t + 1) * 3 * d];
            let dst = &mut want_in[(hist_len + t) * d..(hist_len + t + 1) * d];
            let (pre_gate, x_in) = (&row[..d], &row[2 * d..3 * d]);
            for ch in 0..d {
                dst[ch] = round_bf16_fast(x_in[ch] * pre_gate[ch]);
            }
        }
        let mut want_out = vec![0.0f32; chunk_len * d];
        for t in 0..chunk_len {
            let row = &chunk_proj[t * 3 * d..(t + 1) * 3 * d];
            let post_gate = &row[d..2 * d];
            let out_row = &mut want_out[t * d..(t + 1) * d];
            out_row.fill(0.0);
            for tap in 0..ksz {
                let w_tap = &conv_weights[tap * d..(tap + 1) * d];
                let in_tap = &want_in[(t + tap) * d..(t + tap + 1) * d];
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

        for use_pool in [false, true] {
            let p = use_pool.then_some(&pool);
            let mut got_in = vec![f32::NAN; (hist_len + chunk_len) * d];
            got_in[..hist_len * d].copy_from_slice(&ring);
            conv_gate_inputs(p, &chunk_proj, &mut got_in[hist_len * d..], d).unwrap();
            same_bits(&want_in, &got_in, &format!("conv inputs d={d} chunk={chunk_len} pool={use_pool}"));
            let mut got_out = vec![f32::NAN; chunk_len * d];
            conv_outputs(p, &chunk_proj, &got_in, &conv_weights, ksz, &mut got_out, d).unwrap();
            same_bits(&want_out, &got_out, &format!("conv outputs d={d} chunk={chunk_len} pool={use_pool}"));
        }
    }
}

#[uzu_test]
fn parallel_attention_prep_matches_former_loop() {
    let pool = WorkerPool::new(POOL_WORKERS).unwrap();
    // (nh, nkv, hd, rope_dim, chunk_len, prev_len): LFM3 geometry plus a small one with partial RoPE.
    for (nh, nkv, hd, rope_dim, chunk_len, prev_len) in [
        (16usize, 4usize, 128usize, 128usize, 512usize, 1024usize),
        (16, 4, 128, 128, 37, 4096),
        (4, 2, 16, 8, 70, 3),
        (2, 1, 12, 6, 2, 5),
    ] {
        let (q_dim, kv_dim, half) = (nh * hd, nkv * hd, rope_dim / 2);
        let total_qkvg = q_dim + 2 * kv_dim + nh;
        let row_stride = total_qkvg;
        let mut seed = (chunk_len + prev_len) as u64;
        let chunk_proj = rand_vec(chunk_len * total_qkvg, &mut seed);
        let q_norm = rand_vec(hd, &mut seed);
        let k_norm = rand_vec(hd, &mut seed);
        let eps = 1e-5f32;
        let freqs: Vec<f32> = (0..half).map(|i| 1.0f32 / 1_000_000f32.powf((2 * i) as f32 / rope_dim as f32)).collect();
        let chunk_start = prev_len;
        let seq = prev_len + chunk_len;
        let k_prev = rand_vec(prev_len * kv_dim, &mut seed);
        let v_prev = rand_vec(prev_len * kv_dim, &mut seed);

        // Former loop.
        let (mut cos_table, mut sin_table) = (vec![0.0f32; chunk_len * half], vec![0.0f32; chunk_len * half]);
        for t in 0..chunk_len {
            let pos_f = (prev_len + t) as f32;
            for (i, &freq) in freqs.iter().enumerate() {
                let (s, c) = (pos_f * freq).sin_cos();
                sin_table[t * half + i] = s;
                cos_table[t * half + i] = c;
            }
        }
        let mut want_rows = vec![bf16::ZERO; seq * row_stride];
        let mut want_q = vec![0.0f32; chunk_len * q_dim];
        let (mut want_k, mut want_v) = (k_prev.clone(), v_prev.clone());
        for t in 0..chunk_len {
            let row = &chunk_proj[t * total_qkvg..(t + 1) * total_qkvg];
            let dst_base = (chunk_start + t) * row_stride;
            for (dst, &src) in want_rows[dst_base..dst_base + row_stride].iter_mut().zip(row) {
                *dst = bf16::from_f32(src);
            }
            let cos_row = &cos_table[t * half..(t + 1) * half];
            let sin_row = &sin_table[t * half..(t + 1) * half];
            for h in 0..nh {
                let dst = &mut want_q[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                rms_norm_in_place(&row[h * hd..(h + 1) * hd], &q_norm, eps, dst);
                apply_rope_with_tables(dst, cos_row, sin_row, half);
            }
            let k_start = want_k.len();
            want_k.resize(k_start + kv_dim, 0.0);
            for h in 0..nkv {
                let dst = &mut want_k[k_start + h * hd..k_start + (h + 1) * hd];
                rms_norm_in_place(&row[q_dim + h * hd..q_dim + (h + 1) * hd], &k_norm, eps, dst);
                apply_rope_with_tables(dst, cos_row, sin_row, half);
            }
            want_v.extend_from_slice(&row[q_dim + kv_dim..q_dim + 2 * kv_dim]);
        }

        for use_pool in [false, true] {
            let p = use_pool.then_some(&pool);
            let what = format!("nh={nh} chunk={chunk_len} prev={prev_len} pool={use_pool}");
            let mut rows = vec![bf16::ZERO; seq * row_stride];
            let mut q = vec![f32::NAN; chunk_len * q_dim];
            let (mut k, mut v) = (k_prev.clone(), v_prev.clone());
            k.resize(seq * kv_dim, f32::NAN);
            v.resize(seq * kv_dim, f32::NAN);
            attn_prep_rows(
                p,
                &QkvgLayout {
                    nh,
                    nkv,
                    hd,
                    half,
                    total_qkvg,
                    row_stride,
                    q_norm: &q_norm,
                    k_norm: &k_norm,
                    eps,
                },
                &chunk_proj,
                &cos_table,
                &sin_table,
                &mut rows[chunk_start * row_stride..seq * row_stride],
                &mut q,
                &mut k[prev_len * kv_dim..],
                &mut v[prev_len * kv_dim..],
            )
            .unwrap();
            assert_eq!(
                rows.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want_rows.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "qkvg rows {what}"
            );
            same_bits(&want_q, &q, &format!("q {what}"));
            same_bits(&want_k, &k, &format!("k {what}"));
            same_bits(&want_v, &v, &format!("v {what}"));
        }
    }
}

#[uzu_test]
fn prefill_output_hash_is_stable_and_sees_every_part() {
    let hidden = vec![1.0f32, -2.5, 3.25];
    let states = vec![
        AneLfm3LayerPrefillState::ShortConv {
            conv_state: vec![bf16::from_f32(0.5); 4],
        },
        AneLfm3LayerPrefillState::Attention {
            qkvg_rows: vec![bf16::from_f32(-1.0); 6],
            row_stride: 3,
        },
    ];
    let base = prefill_output_hash(&hidden, &states);
    assert_eq!(base, prefill_output_hash(&hidden, &states));
    // One flipped bit anywhere changes the hash.
    let mut h2 = hidden.clone();
    h2[2] = f32::from_bits(h2[2].to_bits() ^ 1);
    assert_ne!(base, prefill_output_hash(&h2, &states));
    let mut s2 = vec![
        AneLfm3LayerPrefillState::ShortConv {
            conv_state: vec![bf16::from_f32(0.5); 4],
        },
        AneLfm3LayerPrefillState::Attention {
            qkvg_rows: vec![bf16::from_f32(-1.0); 6],
            row_stride: 3,
        },
    ];
    if let AneLfm3LayerPrefillState::Attention {
        qkvg_rows,
        ..
    } = &mut s2[1]
    {
        qkvg_rows[5] = bf16::from_bits(qkvg_rows[5].to_bits() ^ 1);
    }
    assert_ne!(base, prefill_output_hash(&hidden, &s2));
}
