use half::{bf16, f16};
use uzu_engine_macros::uzu_test;

use super::*;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*seed >> 33) as u32) as f32 / u32::MAX as f32 * 2.0 - 1.0) * 2.0
}

fn rand_vec(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n).map(|_| lcg(seed)).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn surf(rows: usize, cols: usize) -> Arc<AneIoSurface> {
    Arc::new(AneIoSurface::new_fp16_channel_first(rows, cols).unwrap())
}

// ---- non-finite handling -------------------------------------------------------------------------

#[uzu_test]
fn row_max_abs_rejects_nan_and_inf() {
    assert_eq!(row_max_abs(&[1.0, -3.5, 2.0], "t").unwrap(), 3.5);
    assert!(matches!(row_max_abs(&[1.0, f32::NAN, 2.0], "t"), Err(AneError::NonFinite { stage: "t" })));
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

fn swiglu_inputs(hd_mlp: usize, bucket: usize, seed: &mut u64) -> (Vec<f16>, Vec<f16>) {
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

fn attn_layer(d: usize, hid: usize, nh: u32, nkv: u32, hd: u32) -> AneLfm3LayerWeights {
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
