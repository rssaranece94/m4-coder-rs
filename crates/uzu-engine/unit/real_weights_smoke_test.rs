use std::{path::Path, time::Instant};

use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::tests::util::GPU_MEM_TEST_LOCK;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, Context, CpuBuffer,
            gpu_types::{gemm::GemmDTransform, microfloat::MicrofloatFormat},
        },
        metal::Metal,
    },
    data_type::DataType,
    encodable_block::embedding_table_disk::DEFAULT_HOT_ROW_CACHE_BYTES,
    engine::governor::{MemoryGovernor, MemoryGovernorConfig, ModelRole},
    safetensors_ollama::{
        OllamaManifest, OllamaShardedPleTable, cpu_e4m3_to_f32, cpu_e8m0_to_f32, cpu_fp4_to_f32, parse_blob_dtype,
    },
    tests::{
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, submit_command_buffer},
        util::shared_metal_context,
    },
};

const LFM3_MANIFEST: &str = "/Users/Shared/ollama/manifests/registry.ollama.ai/library/lfm3/1.7b-mxfp8";
const QWEN4_MANIFEST: &str = "/Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-nvfp4";
const QWEN4_DFLASH2_MANIFEST: &str =
    "/Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-dflash2-nvfp4";

#[uzu_test]
fn governor_ollama_wired_weight_bytes_exclude_ple_and_bundled_drafter() {
    let layer = |name: &str, size| crate::safetensors_ollama::ManifestLayer {
        media_type: "application/vnd.ollama.image.model".to_owned(),
        digest: format!("sha256:{name}"),
        size,
        name: Some(name.to_owned()),
    };
    let layers = [
        layer("model.language_model.embed_tokens.weight", 100),
        layer("model.language_model.layers.0.self_attn.q_proj.weight", 50),
        layer("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", 1_000),
        layer("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight.scale", 500),
        layer("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight.global_scale", 4),
        layer("draft/config.json", 10),
        layer("draft.layers.0.self_attn.q_proj.weight", 200),
        layer("tokenizer.json", 50),
    ];
    let manifest = OllamaManifest {
        manifest_path: std::path::PathBuf::from("/tmp/manifest"),
        blobs_dir: std::path::PathBuf::from("/tmp/blobs"),
        runner: None,
        format: None,
        total_bytes: layers.iter().map(|entry| entry.size).sum(),
        layers_by_name: layers.iter().cloned().map(|entry| (entry.name.clone().unwrap(), entry)).collect(),
        ordered_names: layers.iter().map(|entry| entry.name.clone().unwrap()).collect(),
    };

    assert_eq!(manifest.wired_weight_bytes(), 150);
}

fn have_local_ollama_models() -> bool {
    Path::new(LFM3_MANIFEST).exists() && Path::new(QWEN4_MANIFEST).exists()
}

/// Reports a skipped real-weights test. Set `UZU_REQUIRE_REAL_WEIGHTS=1` to turn the skip into a failure.
fn skip_or_fail(
    test: &str,
    reason: &str,
) {
    if std::env::var("UZU_REQUIRE_REAL_WEIGHTS").as_deref() == Ok("1") {
        panic!("[{test}] required real weights are missing (UZU_REQUIRE_REAL_WEIGHTS=1): {reason}");
    }
    eprintln!("[{test}] skipped: {reason}");
}

fn cosine_similarity(
    a: &[f32],
    b: &[f32],
) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

#[uzu_test]
fn real_weights_check1_manifests_nvfp4_mxfp8_and_sharded_ple() {
    if !have_local_ollama_models() {
        skip_or_fail("real_weights_check1", "local /Users/Shared/ollama manifests not present");
        return;
    }
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let lfm3 = OllamaManifest::open(LFM3_MANIFEST, None).expect("open lfm3 manifest");
    let qwen4 = OllamaManifest::open(QWEN4_MANIFEST, None).expect("open qwen4 manifest");

    assert_eq!(lfm3.runner.as_deref(), Some("mlx"));
    assert_eq!(qwen4.runner.as_deref(), Some("mlx"));
    assert!(lfm3.layer_count() >= 290, "unexpected lfm3 layer count {}", lfm3.layer_count());
    assert!(qwen4.layer_count() >= 1470, "unexpected qwen4 layer count {}", qwen4.layer_count());
    assert_eq!(parse_blob_dtype("BF16"), Some(DataType::BF16));

    // Verify real config.json & hf_quant_config.json parse cleanly.
    let lfm3_cfg: serde_json::Value =
        serde_json::from_slice(&lfm3.read_json_bytes("config.json").expect("lfm3 config.json")).unwrap();
    assert_eq!(lfm3_cfg["conv_L_cache"], 7);
    assert_eq!(lfm3_cfg["sliding_window"], 256);
    assert_eq!(lfm3_cfg["use_sandwich_norm"], true);

    let qwen4_cfg: serde_json::Value =
        serde_json::from_slice(&qwen4.read_json_bytes("config.json").expect("qwen4 config.json")).unwrap();
    assert_eq!(qwen4_cfg["text_config"]["split_ngram_parts"], 128);
    assert_eq!(qwen4_cfg["text_config"]["num_experts"], 256);
    assert_eq!(qwen4_cfg["text_config"]["num_experts_per_tok"], 8);

    // Check 1A: Real LFM3 MXFP8 weight matrix (`model.layers.0.feed_forward.w1.weight`) parity on Metal 4 vs CPU reference.
    let context = shared_metal_context();
    let w1 = lfm3
        .load_microfloat_tensor::<Metal>("model.layers.0.feed_forward.w1.weight", &context)
        .expect("load real lfm3 w1 MXFP8");
    assert_eq!((w1.output_dim, w1.input_dim, w1.group_size), (7680, 2048, 32));

    let mut rng = SmallRng::seed_from_u64(12345);
    let x_vec: Vec<f32> = (0..w1.input_dim as usize).map(|_| rng.random_range(-0.5..0.5)).collect();
    let (_, w1_bytes) = lfm3.read_raw_tensor("model.layers.0.feed_forward.w1.weight").unwrap();
    // Direct reference over actual raw code/scale bytes from the blob header.
    let (_, w1_off, _, w1_hdr) = lfm3.read_tensor_header("model.layers.0.feed_forward.w1.weight").unwrap();
    let scale_meta = &w1_hdr["model.layers.0.feed_forward.w1.weight.scale"];
    let mut w1_scales = vec![0u8; (scale_meta.data_offsets.1 - scale_meta.data_offsets.0) as usize];
    let blob_path = lfm3.blob_path_for("model.layers.0.feed_forward.w1.weight").unwrap();
    std::os::unix::fs::FileExt::read_exact_at(
        &std::fs::File::open(blob_path).unwrap(),
        &mut w1_scales,
        w1_off + scale_meta.data_offsets.0,
    )
    .unwrap();

    let mut cpu_y = vec![0.0f32; w1.output_dim as usize];
    for row in 0..w1.output_dim as usize {
        let row_codes = &w1_bytes[row * w1.input_dim as usize..(row + 1) * w1.input_dim as usize];
        let row_sc = &w1_scales[row * 64..(row + 1) * 64];
        let mut acc = 0.0f32;
        for col in 0..w1.input_dim as usize {
            let s = cpu_e8m0_to_f32(row_sc[col / 32]);
            let w = cpu_e4m3_to_f32(row_codes[col]);
            acc += x_vec[col] * (w * s);
        }
        cpu_y[row] = acc;
    }

    let x_buf = create_buffer_with_data::<Metal, f32>(&context, &x_vec);
    let mut y_buf = create_buffer::<Metal, f32>(&context, w1.output_dim as usize);
    let gemv_mxfp8 = crate::backends::metal::kernel::MicrofloatGemvMetalKernel::new(
        &context,
        DataType::F32,
        DataType::F32,
        DataType::F32,
        MicrofloatFormat::Mxfp8,
        1,
        4,
        GemmDTransform::empty(),
        false,
        false,
        false,
    )
    .expect("MicrofloatGemv Mxfp8");
    let mut cb = context.create_command_buffer(Some("real_lfm3_w1"), None).unwrap();
    gemv_mxfp8.encode(
        &w1.codes,
        &w1.scales,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        &x_buf,
        &mut y_buf,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        w1.input_dim,
        w1.output_dim,
        w1.output_dim,
        1,
        1.0,
        None,
        None,
        None,
        &mut cb,
    );
    submit_command_buffer(cb);
    let gpu_y = buffer_to_vec::<Metal, f32>(&context, &y_buf);
    let cos_lfm3 = cosine_similarity(&gpu_y, &cpu_y);
    eprintln!("[real_weights_check1] real LFM3 layer0.ffn.w1 MXFP8 Metal vs CPU cos={cos_lfm3:.6}");
    assert!(cos_lfm3 > 0.9999, "real LFM3 MXFP8 parity failed: cos={cos_lfm3}");

    // Check 1B: Real Qwen4 layer-0 NVFP4 MoE expert 0 parity (`down_proj` `[256, 2048, 64]` + `global_scale[0]`).
    let q_dn = qwen4
        .load_microfloat_tensor::<Metal>("model.language_model.layers.0.mlp.experts.down_proj.weight", &context)
        .expect("load real qwen4 layer0 experts.down_proj NVFP4");
    assert_eq!((q_dn.mixture_dim, q_dn.output_dim, q_dn.input_dim, q_dn.group_size), (Some(256), 2048, 512, 16));

    let expert_code_bytes = 2048usize * 256usize;
    let expert_scale_bytes = 2048usize * 32usize;
    let q_codes_bytes =
        unsafe { std::slice::from_raw_parts(q_dn.codes.cpu_ptr().as_ptr().cast::<u8>(), expert_code_bytes) };
    let q_scales_bytes =
        unsafe { std::slice::from_raw_parts(q_dn.scales.cpu_ptr().as_ptr().cast::<u8>(), expert_scale_bytes) };
    let q_gs_val = unsafe { *q_dn.global_scale.as_ref().unwrap().cpu_ptr().as_ptr().cast::<f32>() };

    let x_moe: Vec<f32> = (0..512).map(|_| rng.random_range(-0.5..0.5)).collect();
    let mut cpu_moe_y = vec![0.0f32; 2048];
    for row in 0..2048 {
        let rc = &q_codes_bytes[row * 256..(row + 1) * 256];
        let rs = &q_scales_bytes[row * 32..(row + 1) * 32];
        let mut acc = 0.0f32;
        for col in 0..512 {
            let byte = rc[col >> 1];
            let nib = if (col & 1) == 1 {
                byte >> 4
            } else {
                byte & 0x0F
            };
            let s = cpu_e4m3_to_f32(rs[col / 16]);
            acc += x_moe[col] * (cpu_fp4_to_f32(nib) * s);
        }
        cpu_moe_y[row] = acc * q_gs_val;
    }

    let x_moe_buf = create_buffer_with_data::<Metal, f32>(&context, &x_moe);
    let mut y_moe_buf = create_buffer::<Metal, f32>(&context, 2048);
    let gemv_nvfp4 = crate::backends::metal::kernel::MicrofloatGemvMetalKernel::new(
        &context,
        DataType::F32,
        DataType::F32,
        DataType::F32,
        MicrofloatFormat::Nvfp4,
        1,
        4,
        GemmDTransform::empty(),
        false,
        false,
        false,
    )
    .expect("MicrofloatGemv Nvfp4");
    let mut cb2 = context.create_command_buffer(Some("real_qwen4_exp0_dn"), None).unwrap();
    gemv_nvfp4.encode(
        q_dn.codes.subrange(0..expert_code_bytes),
        q_dn.scales.subrange(0..expert_scale_bytes),
        Some(q_dn.global_scale.as_ref().unwrap().subrange(0..4)),
        &x_moe_buf,
        &mut y_moe_buf,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        None::<&<Metal as Backend>::GlobalGpuBuffer>,
        512,
        2048,
        2048,
        1,
        1.0,
        None,
        None,
        None,
        &mut cb2,
    );
    submit_command_buffer(cb2);
    let gpu_moe_y = buffer_to_vec::<Metal, f32>(&context, &y_moe_buf);
    let cos_nvfp4 = cosine_similarity(&gpu_moe_y, &cpu_moe_y);
    eprintln!("[real_weights_check1] real Qwen4 layer0 expert0 down_proj NVFP4 (gs={q_gs_val:.7}) cos={cos_nvfp4:.6}");
    assert!(cos_nvfp4 > 0.9999, "real Qwen4 NVFP4 parity failed: cos={cos_nvfp4}");

    // Check 1C: Route all 128 real Qwen4 PLE shards (~10.72 GiB) via Mmap(MADV_RANDOM) + 256 MiB HotRowLruCache.
    let governor = MemoryGovernor::new(MemoryGovernorConfig::m4_pro_48gb());
    let before_gpu_bytes = context.current_memory_usage().unwrap_or(0);
    let ple = OllamaShardedPleTable::open_qwen4_shards(
        &qwen4,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
        128,
        DEFAULT_HOT_ROW_CACHE_BYTES,
        Some(governor.clone()),
    )
    .expect("open all 128 Qwen4 PLE shards via mmap");
    let after_gpu_bytes = context.current_memory_usage().unwrap_or(0);
    assert_eq!(ple.shard_count(), 128);
    assert!(
        ple.total_mapped_bytes() > 10 * 1024 * 1024 * 1024,
        "expected >10 GiB mapped PLE, got {}",
        ple.total_mapped_bytes()
    );
    assert_eq!(
        after_gpu_bytes.saturating_sub(before_gpu_bytes),
        0,
        "10.72 GiB PLE mmap must allocate 0 GPU wired bytes!"
    );

    let probes = [(0usize, 0usize), (17, 42), (63, 1024), (127, 999_999)];
    for &(s, r) in &probes {
        let (row, gs) = ple.lookup_packed_row(s, r).expect("cold PLE shard read");
        assert_eq!(row.len(), 72);
        assert!(gs.is_finite() && gs > 0.0);
    }
    assert_eq!(ple.cache_stats().misses, 4);
    assert_eq!(ple.cache_stats().hits, 0);
    for &(s, r) in &probes {
        let _ = ple.lookup_packed_row(s, r).expect("warm PLE shard read");
    }
    assert_eq!(ple.cache_stats().hits, 4, "repeated bigrams must hit 256 MiB HotRowLruCache 100%");
    eprintln!(
        "[real_weights_check1] mapped_ple_gib={:.2} gpu_delta=0B lru_hits={} lru_misses={}",
        ple.total_mapped_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        ple.cache_stats().hits,
        ple.cache_stats().misses,
    );
}

#[uzu_test]
fn real_weights_check3_effective_bandwidth_and_memory_governor() {
    if !have_local_ollama_models() {
        skip_or_fail("real_weights_check3", "local /Users/Shared/ollama manifests not present");
        return;
    }
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let lfm3 = OllamaManifest::open(LFM3_MANIFEST, None).expect("open lfm3 manifest");
    let qwen4 = OllamaManifest::open(QWEN4_MANIFEST, None).expect("open qwen4 manifest");
    let context = shared_metal_context();

    // Load 16 layers of real LFM3 w1/w3 MXFP8 (~500 MiB total weights, >> Apple9 L2/SLC!) to prevent cache residency artifacts.
    let mut loaded_lfm3 = Vec::new();
    let mut lfm3_stream_bytes = 0usize;
    for layer in 0..16 {
        for proj in ["w1", "w3"] {
            let key = format!("model.layers.{layer}.feed_forward.{proj}.weight");
            let t = lfm3.load_microfloat_tensor::<Metal>(&key, &context).expect("load lfm3 MXFP8");
            lfm3_stream_bytes += t.total_weight_bytes;
            loaded_lfm3.push(t);
        }
    }
    // Load real Qwen4 layer-0 & layer-1 NVFP4 experts (`~860 MiB`) to measure NVFP4 streaming bandwidth.
    let mut loaded_qwen4_experts = Vec::new();
    let mut nvfp4_stream_bytes = 0usize;
    for layer in 0..2 {
        for proj in ["gate_up_proj", "down_proj"] {
            let key = format!("model.language_model.layers.{layer}.mlp.experts.{proj}.weight");
            let t = qwen4.load_microfloat_tensor::<Metal>(&key, &context).expect("load qwen4 NVFP4");
            nvfp4_stream_bytes += t.total_weight_bytes;
            loaded_qwen4_experts.push(t);
        }
    }

    let gemv_mxfp8 = crate::backends::metal::kernel::MicrofloatGemvMetalKernel::new(
        &context,
        DataType::BF16,
        DataType::BF16,
        DataType::BF16,
        MicrofloatFormat::Mxfp8,
        1,
        4,
        GemmDTransform::empty(),
        false,
        false,
        false,
    )
    .unwrap();
    let x_buf = create_buffer::<Metal, bf16>(&context, 2048);
    let mut y_buf = create_buffer::<Metal, bf16>(&context, 7680);

    // Warmup all real LFM3 & Qwen4 weights into GPU residency before timing.
    let mut warm_cb = context.create_command_buffer(Some("warm_mxfp8"), None).unwrap();
    for t in &loaded_lfm3 {
        gemv_mxfp8.encode(
            &t.codes,
            &t.scales,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            &x_buf,
            &mut y_buf,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            t.input_dim,
            t.output_dim,
            t.output_dim,
            1,
            1.0,
            None,
            None,
            None,
            &mut warm_cb,
        );
    }
    submit_command_buffer(warm_cb);

    // Baseline pure M4 Pro GPU DRAM bandwidth via BlitCopy (256 MiB read + 256 MiB write = 512 MiB traffic).
    let blit_bytes = 256usize * 1024 * 1024;
    let blit_src = create_buffer::<Metal, u8>(&context, blit_bytes);
    let mut blit_dst = create_buffer::<Metal, u8>(&context, blit_bytes);
    let mut blit_warm = context.create_command_buffer(Some("blit_warm"), None).unwrap();
    blit_warm.encode_copy(&blit_src, &mut blit_dst);
    submit_command_buffer(blit_warm);
    let mut blit_cb = context.create_command_buffer(Some("blit_bw"), None).unwrap();
    blit_cb.encode_copy(&blit_src, &mut blit_dst);
    let blit_done = futures::executor::block_on(crate::backends::common::CommandBufferPending::wait_until_completed(
        crate::backends::common::CommandBufferExecutable::submit(blit_cb.end_encoding()),
    ))
    .unwrap();
    let dt_blit =
        crate::backends::common::CommandBufferCompleted::gpu_execution_time(&blit_done).unwrap().as_secs_f64();
    let gbs_blit = ((2 * blit_bytes) as f64 / 1e9) / dt_blit;
    eprintln!("[real_weights_check3] M4 Pro BlitCopy R+W baseline: {:.1} GB/s ({:.3}ms)", gbs_blit, dt_blit * 1e3);

    // Benchmark 3 full passes over all 32 real MXFP8 projections (~1.5 GiB DRAM traffic)
    // using disjoint output subranges so Metal 4 emits zero WAW barriers between projections.
    let passes = 3usize;
    let total_dispatches = passes * loaded_lfm3.len();
    let mut y_mxfp8_pool = create_buffer::<Metal, bf16>(&context, total_dispatches * 7680);
    let total_mxfp8_bytes = lfm3_stream_bytes * passes;
    let mut best_mxfp8_gpu = f64::MAX;
    let mut best_mxfp8_wall = f64::MAX;
    for it in 0..4usize {
        let mut bench_cb = context.create_command_buffer(Some("bench_mxfp8_stream"), None).unwrap();
        let mut dispatch_idx = 0usize;
        for _ in 0..passes {
            for t in &loaded_lfm3 {
                let byte_off = dispatch_idx * 7680 * 2;
                let byte_end = byte_off + (t.output_dim as usize) * 2;
                gemv_mxfp8.encode(
                    &t.codes,
                    &t.scales,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    &x_buf,
                    (&mut y_mxfp8_pool).subrange_mut(byte_off..byte_end),
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    t.input_dim,
                    t.output_dim,
                    t.output_dim,
                    1,
                    1.0,
                    None,
                    None,
                    None,
                    &mut bench_cb,
                );
                dispatch_idx += 1;
            }
        }
        let t0 = Instant::now();
        let mxfp8_done =
            futures::executor::block_on(crate::backends::common::CommandBufferPending::wait_until_completed(
                crate::backends::common::CommandBufferExecutable::submit(bench_cb.end_encoding()),
            ))
            .unwrap();
        let dt_w = t0.elapsed().as_secs_f64();
        let dt_g = crate::backends::common::CommandBufferCompleted::gpu_execution_time(&mxfp8_done)
            .map(|d| d.as_secs_f64())
            .unwrap_or(dt_w);
        eprintln!(
            "[real_weights_check3] MXFP8 iter={}: {:.1} GB/s (gpu={:.3}ms)",
            it,
            (total_mxfp8_bytes as f64 / 1e9) / dt_g,
            dt_g * 1e3
        );
        if dt_g < best_mxfp8_gpu {
            best_mxfp8_gpu = dt_g;
            best_mxfp8_wall = dt_w;
        }
    }
    let dt_mxfp8_wall = best_mxfp8_wall;
    let dt_mxfp8_gpu = best_mxfp8_gpu;
    let gbs_mxfp8 = (total_mxfp8_bytes as f64 / 1e9) / dt_mxfp8_gpu;

    // Benchmark real NVFP4 GEMV on realistic dense projection shape (`8192 x 2048`) built from
    // contiguous real Qwen4 `gate_up_proj` expert blocks (`256 * 1024 x 2048` -> 32 chunks x 3 passes).
    let gemv_nvfp4 = crate::backends::metal::kernel::MicrofloatGemvMetalKernel::new(
        &context,
        DataType::BF16,
        DataType::BF16,
        DataType::BF16,
        MicrofloatFormat::Nvfp4,
        1,
        4,
        GemmDTransform::empty(),
        false,
        false,
        true,
    )
    .unwrap();
    let chunk_experts = 8usize;
    let dense_out = 1024u32 * chunk_experts as u32;
    let dense_in = 2048u32;
    let num_chunks = 256 / chunk_experts;
    let mut y_moe_pool = create_buffer::<Metal, bf16>(&context, 3 * 2 * num_chunks * dense_out as usize);
    let mut warm_nv = context.create_command_buffer(Some("warm_nvfp4"), None).unwrap();
    for t in &loaded_qwen4_experts {
        if t.input_dim == 2048 && t.output_dim == 1024 {
            let chunk_code = (dense_out as usize) * (dense_in as usize / 2);
            let chunk_scale = (dense_out as usize) * (dense_in as usize / 16);
            for c in 0..num_chunks {
                let y_off = c * (dense_out as usize) * 2;
                gemv_nvfp4.encode(
                    t.codes.subrange(c * chunk_code..(c + 1) * chunk_code),
                    t.scales.subrange(c * chunk_scale..(c + 1) * chunk_scale),
                    Some(t.global_scale.as_ref().unwrap().subrange(c * chunk_experts * 4..(c * chunk_experts + 1) * 4)),
                    &x_buf,
                    (&mut y_moe_pool).subrange_mut(y_off..y_off + (dense_out as usize) * 2),
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    None::<&<Metal as Backend>::GlobalGpuBuffer>,
                    dense_in,
                    dense_out,
                    dense_out,
                    1,
                    1.0,
                    None,
                    None,
                    None,
                    &mut warm_nv,
                );
            }
        }
    }
    submit_command_buffer(warm_nv);

    let mut nvfp4_bytes = 0usize;
    let mut best_nvfp4_gpu = f64::MAX;
    let mut best_nvfp4_wall = f64::MAX;
    for it in 0..4usize {
        let mut nvfp4_cb = context.create_command_buffer(Some("bench_nvfp4_stream"), None).unwrap();
        let mut iter_bytes = 0usize;
        let mut moe_dispatch_idx = 0usize;
        for _pass in 0..3usize {
            for t in &loaded_qwen4_experts {
                if t.input_dim == 2048 && t.output_dim == 1024 {
                    let chunk_code = (dense_out as usize) * (dense_in as usize / 2);
                    let chunk_scale = (dense_out as usize) * (dense_in as usize / 16);
                    for c in 0..num_chunks {
                        let y_off = moe_dispatch_idx * (dense_out as usize) * 2;
                        gemv_nvfp4.encode(
                            t.codes.subrange(c * chunk_code..(c + 1) * chunk_code),
                            t.scales.subrange(c * chunk_scale..(c + 1) * chunk_scale),
                            Some(
                                t.global_scale
                                    .as_ref()
                                    .unwrap()
                                    .subrange(c * chunk_experts * 4..(c * chunk_experts + 1) * 4),
                            ),
                            &x_buf,
                            (&mut y_moe_pool).subrange_mut(y_off..y_off + (dense_out as usize) * 2),
                            None::<&<Metal as Backend>::GlobalGpuBuffer>,
                            None::<&<Metal as Backend>::GlobalGpuBuffer>,
                            None::<&<Metal as Backend>::GlobalGpuBuffer>,
                            dense_in,
                            dense_out,
                            dense_out,
                            1,
                            1.0,
                            None,
                            None,
                            None,
                            &mut nvfp4_cb,
                        );
                        iter_bytes += chunk_code + chunk_scale;
                        moe_dispatch_idx += 1;
                    }
                }
            }
        }
        nvfp4_bytes = iter_bytes;
        let t1 = Instant::now();
        let nvfp4_done =
            futures::executor::block_on(crate::backends::common::CommandBufferPending::wait_until_completed(
                crate::backends::common::CommandBufferExecutable::submit(nvfp4_cb.end_encoding()),
            ))
            .unwrap();
        let dt_w = t1.elapsed().as_secs_f64();
        let dt_g = crate::backends::common::CommandBufferCompleted::gpu_execution_time(&nvfp4_done)
            .map(|d| d.as_secs_f64())
            .unwrap_or(dt_w);
        eprintln!(
            "[real_weights_check3] NVFP4 iter={}: {:.1} GB/s (gpu={:.3}ms)",
            it,
            (iter_bytes as f64 / 1e9) / dt_g,
            dt_g * 1e3
        );
        if dt_g < best_nvfp4_gpu {
            best_nvfp4_gpu = dt_g;
            best_nvfp4_wall = dt_w;
        }
    }
    let dt_nvfp4_wall = best_nvfp4_wall;
    let dt_nvfp4_gpu = best_nvfp4_gpu;
    let gbs_nvfp4 = (nvfp4_bytes as f64 / 1e9) / dt_nvfp4_gpu;

    // Co-resident wired memory governor budget check from exact manifest byte counts.
    let ple_bytes: u64 = 128 * 90_002_532;
    let qwen4_wired_weights = qwen4.total_bytes.saturating_sub(ple_bytes);
    let lfm3_wired_weights = lfm3.total_bytes;
    let deltanet_ckpts_bytes = 16usize * 65_000_000;
    let qsa_1m_kv_bytes = 7_560 * 1024 * 1024;
    let lfm3_64k_kv_bytes = 560 * 1024 * 1024;
    let scratch_bytes = 870 * 1024 * 1024;

    let gov = MemoryGovernor::new(MemoryGovernorConfig::m4_pro_48gb());
    gov.try_reserve("qwen4", ModelRole::MainCoder, qwen4_wired_weights as usize).unwrap().commit();
    gov.try_reserve("lfm3", ModelRole::Sidecar, lfm3_wired_weights as usize).unwrap().commit();
    gov.try_reserve("ple", ModelRole::PleCache, DEFAULT_HOT_ROW_CACHE_BYTES).unwrap().commit();
    gov.try_reserve("ckpts", ModelRole::DeltaNetCheckpoints, deltanet_ckpts_bytes).unwrap().commit();
    gov.try_reserve("scratch", ModelRole::ScratchArena, scratch_bytes).unwrap().commit();
    gov.try_reserve("kv", ModelRole::KvCache, qsa_1m_kv_bytes + lfm3_64k_kv_bytes).unwrap().commit();
    let snap = gov.snapshot();

    eprintln!(
        "[real_weights_check3] MXFP8 stream: {:.1} MiB in gpu={:.3}ms (wall={:.3}ms) => {:.1} GB/s | NVFP4 stream: {:.1} MiB in gpu={:.3}ms (wall={:.3}ms) => {:.1} GB/s | Governor @1M co-resident: {:.2} GiB (high_watermark={:.2} GiB, needs_compaction={})",
        total_mxfp8_bytes as f64 / (1024.0 * 1024.0),
        dt_mxfp8_gpu * 1e3,
        dt_mxfp8_wall * 1e3,
        gbs_mxfp8,
        nvfp4_bytes as f64 / (1024.0 * 1024.0),
        dt_nvfp4_gpu * 1e3,
        dt_nvfp4_wall * 1e3,
        gbs_nvfp4,
        snap.effective_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        gov.config().high_watermark_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        gov.needs_compaction(),
    );
    assert!(
        snap.effective_used_bytes < gov.config().high_watermark_bytes,
        "Co-resident budget ({}) exceeded 38.5 GiB watermark!",
        snap.effective_used_bytes
    );
    let _ = (bf16::ZERO, nvfp4_stream_bytes);
}

#[uzu_test]
fn real_weights_lfm3_64_token_ollama_parity() {
    if !have_local_ollama_models() {
        skip_or_fail("lfm3_parity", "local /Users/Shared/ollama manifests not present");
        return;
    }
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Recorded from `lfm3:1.7b-mxfp8` on local Ollama (`temperature=0, repeat_penalty=1.0, top_k=1, num_predict=64`).
    const PROMPT_TOKENS: [u64; 35] = [
        124894, 124899, 5922, 207, 22497, 267, 47300, 1446, 3570, 20459, 116773, 7946, 34, 331, 2251, 17, 9495, 331,
        2251, 72, 1492, 40238, 20, 415, 267, 8771, 2982, 6581, 22, 124900, 207, 124899, 63514, 207, 124901,
    ];
    const EXPECTED_TOKENS: [u64; 64] = [
        2083, 1094, 310, 5272, 267, 47300, 1446, 3570, 20459, 116773, 7946, 34, 331, 2251, 17, 9495, 331, 2251, 72,
        1492, 40238, 20, 415, 267, 8771, 2982, 6581, 22, 440, 1446, 1252, 1288, 278, 92189, 91230, 1579, 39, 30628,
        91230, 8055, 34, 410, 16, 24, 10463, 24, 20, 410, 16, 25, 10463, 25, 20, 410, 16, 26, 10463, 25, 20, 4222, 22,
        1938, 1094, 310,
    ];

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let generated: Vec<u64> = runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let load_t0 = Instant::now();
        let model = engine
            .load_language_model(Path::new(LFM3_MANIFEST))
            .await
            .expect("load real lfm3:1.7b-mxfp8 from Ollama manifest");
        eprintln!("[lfm3_parity] loaded LFM3 in {:?}", load_t0.elapsed());

        let mut state = model.create_empty_state(Some(512), 42).expect("create LFM3 state");
        let options = crate::engine::language_model::stream::LanguageModelStreamOptions {
            sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
            timestamps: None,
            grammar: None,
            max_thinking_tokens: None,
            anchor_c0_tokens: None,
        };
        let mut stream = model
            .stream(
                &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&PROMPT_TOKENS)],
                &mut state,
                options,
            )
            .expect("start LFM3 stream");

        let mut out = Vec::with_capacity(64);
        let gen_t0 = Instant::now();
        for _ in 0..64 {
            match stream.generate().await.expect("generate token") {
                Some(tok) => out.push(tok),
                None => break,
            }
        }
        let elapsed = gen_t0.elapsed();
        let _ = stream.close().await;
        eprintln!(
            "[lfm3_parity] generated {} tokens in {:?} ({:.1} tok/s)",
            out.len(),
            elapsed,
            out.len() as f64 / elapsed.as_secs_f64()
        );

        out
    });

    let matched = generated.iter().zip(EXPECTED_TOKENS.iter()).take_while(|(a, b)| a == b).count();
    eprintln!("[lfm3_parity] matched_prefix={matched}/64\n  got:      {generated:?}\n  expected: {EXPECTED_TOKENS:?}");
    assert!(matched >= 62, "LFM3 Ollama parity regression (prefix matched {matched}/64, expected >= 62)");
}

#[uzu_test]
fn real_weights_qwen4_64_token_ollama_parity() {
    if !have_local_ollama_models() {
        skip_or_fail("qwen4_parity", "local /Users/Shared/ollama manifests not present");
        return;
    }
    // Each Qwen4 load wires ~40 GiB: never let two run at once.
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Recorded from `qwen4:35b-a3b-nvfp4` on local Ollama (`temperature=0, repeat_penalty=1.0, top_k=1, num_predict=64`).
    const CONTEXT: [u64; 113] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 32671,
        709, 1510, 8556, 73111, 1393, 25, 560, 21, 19, 8, 1411, 560, 21, 19, 63, 1608, 18971, 11, 440, 264, 9522, 4479,
        3847, 13, 248046, 198, 248045, 74455, 198, 248068, // 64 expected generated tokens:
        760, 1156, 6587, 264, 32671, 709, 1510, 72758, 38044, 1393, 25, 560, 21, 19, 8, 1411, 560, 21, 19, 63, 1608,
        18971, 11, 440, 264, 9522, 4479, 3847, 13, 6558, 728, 3165, 4101, 11, 39318, 13099, 1970, 13, 271, 35944, 778,
        25, 16000, 7465, 13, 560, 21, 19, 73111, 888, 36879, 506, 15336, 7, 24, 18, 553, 353, 1220, 6088, 421, 303,
        279, 4479,
    ];
    let prompt_tokens = &CONTEXT[..49];
    let expected_tokens = &CONTEXT[49..];

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let generated = runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let load_t0 = Instant::now();
        let model = engine
            .load_language_model(Path::new(QWEN4_MANIFEST))
            .await
            .expect("load real qwen4:35b-a3b-nvfp4 from Ollama manifest");
        let gov_snap = engine.governor().snapshot();
        eprintln!(
            "[qwen4_parity] loaded Qwen4 in {:?} (wired_used={:.2} GiB)",
            load_t0.elapsed(),
            gov_snap.effective_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );

        let mut state = model.create_empty_state(Some(512), 42).expect("create Qwen4 state");
        let options = crate::engine::language_model::stream::LanguageModelStreamOptions {
            sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
            timestamps: None,
            grammar: None,
            max_thinking_tokens: None,
            anchor_c0_tokens: None,
        };
        let mut stream = model
            .stream(
                &[crate::engine::language_model::stream::LanguageModelInput::Tokens(prompt_tokens)],
                &mut state,
                options,
            )
            .expect("start Qwen4 stream");

        let mut out = Vec::with_capacity(64);
        let gen_t0 = Instant::now();
        for _ in 0..64 {
            match stream.generate().await.expect("generate Qwen4 token") {
                Some(tok) => out.push(tok),
                None => break,
            }
        }
        let elapsed = gen_t0.elapsed();
        let _ = stream.close().await;
        eprintln!(
            "[qwen4_parity] generated {} tokens in {:?} ({:.1} tok/s)",
            out.len(),
            elapsed,
            out.len() as f64 / elapsed.as_secs_f64()
        );
        out
    });

    let matched_prefix = generated.iter().zip(expected_tokens.iter()).take_while(|(a, b)| a == b).count();
    let total_pos_eq = generated.iter().zip(expected_tokens.iter()).filter(|(a, b)| a == b).count();
    let mut dp = vec![vec![0usize; expected_tokens.len() + 1]; generated.len() + 1];
    for i in 0..generated.len() {
        for j in 0..expected_tokens.len() {
            dp[i + 1][j + 1] = if generated[i] == expected_tokens[j] {
                dp[i][j] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    let lcs = dp[generated.len()][expected_tokens.len()];
    eprintln!(
        "[qwen4_parity] matched_prefix={matched_prefix}/64 total_pos_eq={total_pos_eq}/64 lcs={lcs}/64\n  got:      {generated:?}\n  expected: {expected_tokens:?}"
    );
    assert!(
        matched_prefix >= 32 && lcs >= 50,
        "Qwen4 Ollama parity below threshold (matched_prefix={matched_prefix}/64, lcs={lcs}/64)"
    );
}

#[uzu_test]
fn real_weights_qwen4_tg128_speed() {
    if !have_local_ollama_models() {
        skip_or_fail("qwen4_tg128", "local /Users/Shared/ollama manifests not present");
        return;
    }
    // Each Qwen4 load wires ~40 GiB: never let two run at once.
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    const PROMPT: [u64; 49] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 32671,
        709, 1510, 8556, 73111, 1393, 25, 560, 21, 19, 8, 1411, 560, 21, 19, 63, 1608, 18971, 11, 440, 264, 9522, 4479,
        3847, 13, 248046, 198, 248045, 74455, 198, 248068,
    ];

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let load_t0 = Instant::now();
        let model = engine
            .load_language_model(Path::new(QWEN4_MANIFEST))
            .await
            .expect("load real qwen4:35b-a3b-nvfp4");
        let load_elapsed = load_t0.elapsed();

        let mut state = model.create_empty_state(Some(512), 42).expect("create Qwen4 state");
        let options = crate::engine::language_model::stream::LanguageModelStreamOptions {
            sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
            timestamps: None,
            grammar: None,
            max_thinking_tokens: None,
            anchor_c0_tokens: None,
        };
        let mut stream = model
            .stream(&[crate::engine::language_model::stream::LanguageModelInput::Tokens(&PROMPT)], &mut state, options)
            .expect("start Qwen4 stream");

        let prefill_t0 = Instant::now();
        let first_tok = stream.generate().await.expect("first token");
        let prefill_elapsed = prefill_t0.elapsed();
        assert!(first_tok.is_some());

        let tg_t0 = Instant::now();
        let mut count = 0usize;
        for _ in 0..128 {
            match stream.generate().await.expect("generate Qwen4 token") {
                Some(_) => count += 1,
                None => break,
            }
        }
        let tg_elapsed = tg_t0.elapsed();
        let _ = stream.close().await;
        let gov = engine.governor().snapshot();
        let tok_s = count as f64 / tg_elapsed.as_secs_f64();
        eprintln!(
            "[qwen4_tg128] load={:?} pp49+first={:?} tg{}={:?} ({:.2} tok/s) wired={:.2} GiB (MTP=off; blk.40 not in Ollama safetensors)",
            load_elapsed,
            prefill_elapsed,
            count,
            tg_elapsed,
            tok_s,
            gov.effective_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        assert_eq!(count, 128);
        assert!(tok_s >= 15.0, "expected >= 15 tok/s on Qwen4 decode, got {tok_s:.2}");
    });
}

#[uzu_test]
fn gate5_dual_model_coresident_soak_test() {
    if !have_local_ollama_models() {
        skip_or_fail("gate5_soak", "local /Users/Shared/ollama manifests not present");
        return;
    }
    // Loads Qwen4 + LFM3 (~40 GiB wired): never overlap with another real-weight test.
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    use crate::engine::{
        language_model::grammar::{Grammar, GrammarConfig, grammar_cache_stats},
        radix_cache::{
            CheckpointAnchorKind, CheckpointPolicy, HybridPrefixCoordinator, TieredCheckpointConfig,
            build_session_state_compaction_prompt,
        },
    };

    const SYSTEM_ANCHOR_C0: [u64; 49] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 32671,
        709, 1510, 8556, 73111, 1393, 25, 560, 21, 19, 8, 1411, 560, 21, 19, 63, 1608, 18971, 11, 440, 264, 9522, 4479,
        3847, 13, 248046, 198, 248045, 74455, 198, 248068,
    ];

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create shared Metal engine");
        let gov = engine.governor().clone();
        let arbiter = gov.arbiter().clone();

        // 1. Load Qwen4 (MainCoder) and LFM3 (Sidecar) concurrently on one Engine<Metal>.
        let qwen4 = engine
            .load_language_model(Path::new(QWEN4_MANIFEST))
            .await
            .expect("load co-resident Qwen4");
        let lfm3 = engine
            .load_language_model(Path::new(LFM3_MANIFEST))
            .await
            .expect("load co-resident LFM3");

        let co_snap = gov.snapshot();
        let co_gib = co_snap.effective_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "[gate5_soak] Co-resident Qwen4 + LFM3 loaded: effective_used={co_gib:.2} GiB (watermark={:.2} GiB)",
            gov.config().high_watermark_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        assert!(
            co_snap.effective_used_bytes < gov.config().high_watermark_bytes,
            "Co-resident baseline {co_gib:.2} GiB already exceeds 38.5 GiB watermark"
        );

        // Allocate sparse 512K-capable Qwen4 state + 64K LFM3 state.
        let mut qwen4_state = qwen4.create_empty_state(Some(524_288), 42).expect("qwen4 512K state");
        let mut lfm3_state = lfm3.create_empty_state(Some(65_536), 42).expect("lfm3 64K state");

        // 2. Verify xgrammar-rs compiled schema cache hits across turns with zero recompile overhead.
        let tool_schema = r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"],"additionalProperties":false}"#;
        let gcfg = GrammarConfig::json_schema_simple(tool_schema.to_string());
        let gstats0 = grammar_cache_stats();
        let _g1 = Grammar::new(&gcfg, qwen4.tokenizer(), None, None).expect("compile tool grammar");
        let _g2 = Grammar::new(&gcfg, qwen4.tokenizer(), None, None).expect("reuse cached tool grammar");
        let gstats1 = grammar_cache_stats();
        assert!(gstats1.hits >= gstats0.hits + 1, "expected xgrammar-rs cache hit");

        // 3. Prefill Anchor C0 under InteractiveCoder priority and pin CheckpointAnchorKind::PinnedAnchorC0.
        let coder_guard = arbiter.acquire_coder();
        assert!(arbiter.try_acquire_sidecar().is_none(), "sidecar must yield to active coder");
        let c0_options = crate::engine::language_model::stream::LanguageModelStreamOptions {
            sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
            timestamps: None,
            grammar: None,
            max_thinking_tokens: Some(4),
            anchor_c0_tokens: None,
        };
        let mut guard_tokens = Vec::new();
        {
            let mut q_stream = qwen4
                .stream(
                    &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&SYSTEM_ANCHOR_C0)],
                    &mut qwen4_state,
                    c0_options,
                )
                .expect("prefill Anchor C0");
            for _ in 0..8 {
                match q_stream.generate().await.expect("qwen4 generate") {
                    Some(tok) => guard_tokens.push(tok),
                    None => break,
                }
            }
            let _ = q_stream.close().await;
        }
        assert_eq!(guard_tokens.len(), 8);

        let think_end = qwen4.tokenizer().token_to_id("</think>").map(u64::from);
        if let Some(end_id) = think_end {
            assert!(
                guard_tokens[..=5].contains(&end_id),
                "ThinkingGuard (cap=4) should emit </think> ({end_id}) promptly, got {guard_tokens:?}"
            );
        }

        // Capture Anchor C0 on all Qwen4 tokens processed so far, then advance past additional coding turns.
        let mut coordinator = HybridPrefixCoordinator::<Metal>::from_transformer_state(
            qwen4_state.transformer_state(),
            CheckpointPolicy::default(),
            TieredCheckpointConfig::default(),
            gov.clone(),
            engine.context(),
        )
        .expect("build HybridPrefixCoordinator");
        let c0_tokens = qwen4_state.tokens().to_vec();
        coordinator
            .capture_checkpoint(&c0_tokens, qwen4_state.transformer_state(), CheckpointAnchorKind::PinnedAnchorC0, None)
            .expect("capture Anchor C0");
        drop(coder_guard);

        // 4. Filter an oversized >2K-token tool output through co-resident LFM3 sidecar under arbiter.
        let big_tool_dump: String = (0..280)
            .map(|i| format!("crates/uzu-engine/src/mod_{i}.rs:{i}: error[E0308]: mismatched types expected f32 found bf16"))
            .collect::<Vec<_>>()
            .join("\n");
        let filter_prompt = format!(
            "<|startoftext|><|im_start|>user\nSummarize failing files and error codes concisely:\n{}<|im_end|>\n<|im_start|>assistant\n",
            &big_tool_dump[..big_tool_dump.len().min(6_000)]
        );
        let filter_ids: Vec<u64> = lfm3
            .tokenizer()
            .encode(filter_prompt.as_str(), false)
            .expect("tokenize LFM3 filter prompt")
            .get_ids()
            .iter()
            .map(|&id| u64::from(id))
            .collect();
        let sidecar_guard = arbiter.acquire_sidecar_async().await;
        let mut lfm_out_ids = Vec::new();
        {
            let mut lfm_stream = lfm3
                .stream(
                    &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&filter_ids)],
                    &mut lfm3_state,
                    lfm3.default_stream_options(),
                )
                .expect("start LFM3 tool filter");
            for _ in 0..48 {
                match lfm_stream.generate().await.expect("lfm3 generate") {
                    Some(tok) => lfm_out_ids.push(tok as u32),
                    None => break,
                }
            }
            let _ = lfm_stream.close().await;
        }
        let filtered_summary = lfm3.tokenizer().decode(&lfm_out_ids, true).unwrap_or_default();
        assert!(!filtered_summary.is_empty());
        drop(sidecar_guard);

        // 5. Simulate multi-turn coding session exceeding ATTENTION_SUFFIX_CAPACITY (4096) so physical
        // sparse KV pages map past the C0 rewind keep threshold, plus 512K KV accounting crossing 38.5 GiB.
        let turn_tokens = vec![16u64; 5_120];
        {
            let mut q_turn_stream = qwen4
                .stream(
                    &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&turn_tokens)],
                    &mut qwen4_state,
                    qwen4.default_stream_options(),
                )
                .expect("extend Qwen4 coding episode");
            for _ in 0..8 {
                let _ = q_turn_stream.generate().await.expect("episode decode");
            }
            let _ = q_turn_stream.close().await;
        }

        let pressure_gov = MemoryGovernor::new(gov.config());
        let active_baseline = gov.snapshot().effective_used_bytes;
        pressure_gov
            .try_reserve("qwen4+lfm3", ModelRole::MainCoder, active_baseline)
            .expect("account live co-resident baseline").commit();
        let headroom_to_watermark = gov.config().high_watermark_bytes.saturating_sub(active_baseline);
        let sim_kv_512k_bytes = headroom_to_watermark + (128 * 1024 * 1024);
        pressure_gov
            .try_reserve("qwen4-512k-sim", ModelRole::KvCache, sim_kv_512k_bytes)
            .expect("reserve KV pressure above 38.5 GiB high watermark but under 42 GiB cap").commit();
        assert!(pressure_gov.needs_compaction(), "38.5 GiB high watermark must trigger compaction");

        // 6. Trigger LFM3 SESSION_STATE.md summarization + < 5 ms Anchor C0 rewind + sparse KV unmap.
        let compaction_prompt = build_session_state_compaction_prompt("Modified delta_net.rs + server/compactor.rs; tests passing.");
        let compact_prompt_chat = format!(
            "<|startoftext|><|im_start|>user\n{compaction_prompt}<|im_end|>\n<|im_start|>assistant\n"
        );
        let compact_ids: Vec<u64> = lfm3
            .tokenizer()
            .encode(compact_prompt_chat.as_str(), false)
            .expect("tokenize LFM3 compaction")
            .get_ids()
            .iter()
            .map(|&id| u64::from(id))
            .collect();
        let mut lfm_compact_state = lfm3.create_empty_state(Some(4096), 42).expect("lfm3 compact state");
        let _sidecar_guard2 = arbiter.acquire_sidecar_async().await;
        let mut summary_ids = Vec::new();
        {
            let mut c_stream = lfm3
                .stream(
                    &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&compact_ids)],
                    &mut lfm_compact_state,
                    lfm3.default_stream_options(),
                )
                .expect("start LFM3 compaction summary");
            for _ in 0..48 {
                match c_stream.generate().await.expect("lfm3 compact generate") {
                    Some(tok) => summary_ids.push(tok as u32),
                    None => break,
                }
            }
            let _ = c_stream.close().await;
        }
        drop(_sidecar_guard2);
        let session_state_md = lfm3.tokenizer().decode(&summary_ids, true).unwrap_or_default();

        let _coder_guard2 = arbiter.acquire_coder();
        let (_plan, report) = coordinator
            .compact_language_model_to_anchor_c0(&mut qwen4_state, engine.context())
            .expect("Anchor C0 rewind compaction");
        pressure_gov.release("qwen4-512k-sim", ModelRole::KvCache, sim_kv_512k_bytes);

        let post_snap = gov.snapshot();
        let pressure_post = pressure_gov.snapshot();
        let post_gib = post_snap.effective_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(
            report.rewind_elapsed_us < 5_000,
            "Anchor C0 rewind exceeded 5ms budget: {}us",
            report.rewind_elapsed_us
        );
        assert!(
            report.reclaimed_sparse_bytes > 0,
            "expected physical sparse KV pages to unmap on Anchor C0 rewind"
        );
        assert!(
            !gov.needs_compaction()
                && !pressure_gov.needs_compaction()
                && post_snap.effective_used_bytes < gov.config().high_watermark_bytes
                && pressure_post.effective_used_bytes < gov.config().high_watermark_bytes,
            "post-compaction memory ({post_gib:.2} GiB) must drop below 38.5 GiB watermark"
        );

        // Resume Qwen4 generation cleanly from rewound Anchor C0 + compacted summary tokens.
        let summary_prefix = format!("SESSION_STATE.md:\n{session_state_md}\nContinue implementation:");
        let resume_ids: Vec<u64> = qwen4
            .tokenizer()
            .encode(summary_prefix.as_str(), false)
            .expect("encode resume summary")
            .get_ids()
            .iter()
            .map(|&id| u64::from(id))
            .collect();
        let mut resumed = Vec::new();
        {
            let mut resume_stream = qwen4
                .stream(
                    &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&resume_ids)],
                    &mut qwen4_state,
                    qwen4.default_stream_options(),
                )
                .expect("resume Qwen4 after compaction");
            for _ in 0..32 {
                match resume_stream.generate().await.expect("resumed decode") {
                    Some(tok) => resumed.push(tok),
                    None => break,
                }
            }
            let _ = resume_stream.close().await;
        }
        assert_eq!(resumed.len(), 32);

        eprintln!(
            "[gate5_soak] PASS | co_resident={co_gib:.2} GiB -> post_compaction={post_gib:.2} GiB | \
             c0_rewind={}us | reclaimed_sparse={:.2} MiB | lfm3_filter_len={} tok | xgrammar_hits={} | resumed=32 tok",
            report.rewind_elapsed_us,
            report.reclaimed_sparse_bytes as f64 / (1024.0 * 1024.0),
            lfm_out_ids.len(),
            gstats1.hits,
        );
    });
}

#[uzu_test]
fn real_weights_qwen4_profile_1tok() {
    if !have_local_ollama_models() {
        skip_or_fail("qwen4_profile_1tok", "local /Users/Shared/ollama manifests not present");
        return;
    }
    // Each Qwen4 load wires ~40 GiB: never let two run at once.
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    use crate::{backends::common::TimestampSource, utils::timestamps::TimestampSender};
    use std::collections::BTreeMap;

    const PROMPT: [u64; 49] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 32671,
        709, 1510, 8556, 73111, 1393, 25, 560, 21, 19, 8, 1411, 560, 21, 19, 63, 1608, 18971, 11, 440, 264, 9522, 4479,
        3847, 13, 248046, 198, 248045, 74455, 198, 248068,
    ];

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let model = engine.load_language_model(Path::new(QWEN4_MANIFEST)).await.expect("load real qwen4:35b-a3b-nvfp4");

        // Warmup stream (4 decode tokens)
        let mut state = model.create_empty_state(Some(512), 42).expect("create Qwen4 state");
        {
            let options = crate::engine::language_model::stream::LanguageModelStreamOptions {
                sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
                timestamps: None,
                grammar: None,
                max_thinking_tokens: None,
                anchor_c0_tokens: None,
            };
            let mut stream = model
                .stream(
                    &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&PROMPT)],
                    &mut state,
                    options,
                )
                .expect("start warmup stream");
            for _ in 0..5 {
                let _ = stream.generate().await.expect("warmup token");
            }
            let _ = stream.close().await;
        }

        // Profiled stream (prefill 4 tokens, then 4 warmed B=1 decode steps with GPU+CPU timestamps)
        let (tx, rx) = std::sync::mpsc::channel();
        let sender = TimestampSender::from(tx);
        let mut state2 = model.create_empty_state(Some(512), 42).expect("create Qwen4 state2");
        let wall_per_tok: Vec<f64> = {
            let options = crate::engine::language_model::stream::LanguageModelStreamOptions {
                sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
                timestamps: Some(sender),
                grammar: None,
                max_thinking_tokens: None,
                anchor_c0_tokens: None,
            };
            let mut stream = model
                .stream(
                    &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&PROMPT)],
                    &mut state2,
                    options,
                )
                .expect("start profiled stream");
            // Prefill + first token + 3 warmup decode tokens
            for _ in 0..4 {
                let _ = stream.generate().await.expect("warm token");
            }
            // Drain warmup timestamps
            while rx.try_recv().is_ok() {}

            let mut walls = Vec::new();
            for _ in 0..4 {
                let t0 = Instant::now();
                let tok = stream.generate().await.expect("profiled token");
                assert!(tok.is_some());
                walls.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let _ = stream.close().await;
            walls
        };

        let mut spans = Vec::new();
        while let Ok(batch) = rx.try_recv() {
            spans.extend(batch.into_vec());
        }

        let mut gpu_totals: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        let mut cpu_totals: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        let mut cb_gpu_spans: Vec<(String, f64)> = Vec::new();

        for s in &spans {
            let dur_ms = s.end.saturating_duration_since(s.start).as_secs_f64() * 1e3;
            match s.source {
                TimestampSource::Gpu => {
                    // Leaf name after last '/'
                    let leaf = s.name.rsplit('/').next().unwrap_or(&s.name).to_string();
                    if !s.name.contains('/') {
                        cb_gpu_spans.push((s.name.clone(), dur_ms));
                    }
                    let entry = gpu_totals.entry(leaf).or_insert((0.0, 0));
                    entry.0 += dur_ms;
                    entry.1 += 1;
                },
                TimestampSource::Cpu => {
                    let entry = cpu_totals.entry(s.name.clone()).or_insert((0.0, 0));
                    entry.0 += dur_ms;
                    entry.1 += 1;
                },
            }
        }

        let num_tok = 4.0;
        let avg_wall = wall_per_tok.iter().sum::<f64>() / num_tok;
        eprintln!(
            "[qwen4_profile_1tok] Wall per B=1 decode token: {wall_per_tok:?} ms (avg={avg_wall:.3} ms => {:.2} tok/s)",
            1000.0 / avg_wall
        );
        eprintln!("[qwen4_profile_1tok] --- Command Buffers (GPU total across 4 tokens) ---");
        let total_cb_gpu: f64 = cb_gpu_spans.iter().map(|(_, d)| *d).sum();
        for (name, dur) in &cb_gpu_spans {
            eprintln!("  CB {name:<36} {dur:.3} ms");
        }
        eprintln!(
            "  Total CB GPU / tok: {:.3} ms (CPU+wait overhead / tok: {:.3} ms)",
            total_cb_gpu / num_tok,
            avg_wall - total_cb_gpu / num_tok
        );

        eprintln!("[qwen4_profile_1tok] --- GPU Stage Breakdown (per 1-token average) ---");
        for (name, (tot, cnt)) in &gpu_totals {
            eprintln!("  GPU {name:<32} {:>7.3} ms/tok  (count={:.1}/tok)", *tot / num_tok, *cnt as f64 / num_tok);
        }
        eprintln!("[qwen4_profile_1tok] --- CPU Stage Breakdown (per 1-token average) ---");
        for (name, (tot, cnt)) in &cpu_totals {
            eprintln!("  CPU {name:<32} {:>7.3} ms/tok  (count={:.1}/tok)", *tot / num_tok, *cnt as f64 / num_tok);
        }
    });
}

/// Minimum decode tok/s for gate6b, or `None` when the speed assertion is skipped. `env` is `UZU_GATE6B_MIN_TOKS`
/// (wins when set, on any power source; panics if not a finite f64), `on_ac` is `Some(true)` on AC power,
/// `Some(false)` on battery and `None` when undetected (treated as AC).
/// Defaults: `Some(75.0)` on AC (DFlash2 measures ~80 tok/s); `None` on battery, where decode speed is throttled and
/// a lowered bar (~base decode speed) would hide a DFlash2 regression, so only parity is asserted there.
fn gate6b_min_toks(
    env: Option<&str>,
    on_ac: Option<bool>,
) -> Option<f64> {
    if let Some(raw) = env {
        return match raw.trim().parse::<f64>() {
            Ok(value) if value.is_finite() => Some(value),
            _ => panic!("UZU_GATE6B_MIN_TOKS must be a finite number (tok/s), got {raw:?}"),
        };
    }
    if on_ac.unwrap_or(true) {
        Some(75.0)
    } else {
        None
    }
}

/// Reads the power source from `pmset -g batt`; `None` if the command fails or the output is unrecognised.
fn detect_on_ac_power() -> Option<bool> {
    let output = std::process::Command::new("pmset").args(["-g", "batt"]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    if text.contains("AC Power") {
        Some(true)
    } else if text.contains("Battery Power") {
        Some(false)
    } else {
        None
    }
}

/// Returns the gate6b threshold and a description of where it came from.
fn gate6b_min_toks_from_environment() -> (Option<f64>, &'static str) {
    let env = std::env::var("UZU_GATE6B_MIN_TOKS").ok();
    let on_ac = detect_on_ac_power();
    let source = if env.is_some() {
        "env UZU_GATE6B_MIN_TOKS"
    } else {
        match on_ac {
            Some(true) => "AC power",
            Some(false) => "battery power",
            None => "power source undetected, assuming AC",
        }
    };
    (gate6b_min_toks(env.as_deref(), on_ac), source)
}

#[uzu_test]
fn gate6b_min_toks_selection() {
    assert_eq!(gate6b_min_toks(None, Some(true)), Some(75.0));
    assert_eq!(gate6b_min_toks(None, Some(false)), None, "speed assertion is skipped on battery");
    assert_eq!(gate6b_min_toks(None, None), Some(75.0));
    assert_eq!(gate6b_min_toks(Some("42.5"), Some(false)), Some(42.5), "the env override always asserts");
    assert_eq!(gate6b_min_toks(Some(" 60 "), Some(true)), Some(60.0));
}

/// Whether gate6c asserts the < 10% concurrent decode drop. Like gate6b's speed bar it is skipped on battery, where
/// the GPU and ANE share a throttled power budget (an M4 run measured ~34% there vs ~3% on AC); `force` is
/// `UZU_GATE6C_REQUIRE_DROP=1`. Undetected power is treated as AC.
fn gate6c_drop_asserted(
    force: bool,
    on_ac: Option<bool>,
) -> bool {
    force || on_ac.unwrap_or(true)
}

#[uzu_test]
fn gate6c_concurrent_drop_assert_selection() {
    assert!(gate6c_drop_asserted(false, Some(true)), "asserted on AC");
    assert!(gate6c_drop_asserted(false, None), "undetected power is treated as AC");
    assert!(!gate6c_drop_asserted(false, Some(false)), "skipped on battery");
    assert!(gate6c_drop_asserted(true, Some(false)), "UZU_GATE6C_REQUIRE_DROP=1 asserts on battery too");
}

#[uzu_test]
fn gate6b_min_toks_rejects_bad_env_value() {
    for bad in ["fast", "", "NaN", "inf"] {
        let result = std::panic::catch_unwind(|| gate6b_min_toks(Some(bad), Some(true)));
        assert!(result.is_err(), "{bad:?} should be rejected");
    }
}

#[uzu_test]
fn gate6b_dflash2_greedy_parity_and_speed() {
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !Path::new(QWEN4_MANIFEST).exists() || !Path::new(QWEN4_DFLASH2_MANIFEST).exists() {
        skip_or_fail("gate6b", "qwen4 base or dflash2 Ollama manifest not present");
        return;
    }

    // Coding prompt directly generating Rust implementation (`binary_search`).
    const CODING_PROMPT_TEXT: &str = "<|im_start|>system\nYou are a helpful coding assistant. Output concise, idiomatic Rust code.<|im_end|>\n<|im_start|>user\nImplement `pub fn binary_search(nums: &[i32], target: i32) -> Option<usize>` in Rust.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n```rust\n";

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        // 1. Base greedy 64 tokens (without drafter).
        let (base_tokens, prompt_ids) = {
            let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
            let model = engine
                .load_language_model(Path::new(QWEN4_MANIFEST))
                .await
                .expect("load base Qwen4");
            let encoded = model
                .tokenizer()
                .encode(CODING_PROMPT_TEXT, false)
                .expect("encode coding prompt");
            let prompt_ids: Vec<u64> = encoded.get_ids().iter().map(|&id| id as u64).collect();
            let mut state = model.create_empty_state(Some(512), 42).expect("base state");
            let options = crate::engine::language_model::stream::LanguageModelStreamOptions {
                sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
                timestamps: None,
                grammar: None,
                max_thinking_tokens: None,
            anchor_c0_tokens: None,
            };
            let mut stream = model
                .stream(&[crate::engine::language_model::stream::LanguageModelInput::Tokens(&prompt_ids)], &mut state, options)
                .expect("base stream");
            let mut tokens = Vec::with_capacity(64);
            for _ in 0..64 {
                match stream.generate().await.expect("base token") {
                    Some(tok) => tokens.push(tok),
                    None => break,
                }
            }
            stream.close().await.expect("close base stream");
            (tokens, prompt_ids)
        };
        assert_eq!(base_tokens.len(), 64, "base Qwen4 stopped before 64 tokens");

        // 2. Speculative greedy decode with sidecar DFlash2 manifest (`--drafter-model` path).
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine for spec");
        let load_t0 = Instant::now();
        let spec_model = engine
            .load_language_model_with_drafter(Path::new(QWEN4_MANIFEST), Some(Path::new(QWEN4_DFLASH2_MANIFEST)))
            .await
            .expect("load Qwen4 + DFlash2 sidecar drafter");
        let load_elapsed = load_t0.elapsed();

        let drafter_bytes = engine.governor().role_reserved_bytes(ModelRole::SpeculativeDrafter);
        assert!(
            drafter_bytes >= 300_000_000 && drafter_bytes <= 2_000_000_000,
            "SpeculativeDrafter governor reservation out of range: {drafter_bytes}"
        );
        let snap = engine.governor().snapshot();
        eprintln!(
            "[gate6b] loaded base+DFlash2 in {:.2}s (drafter={:.2} MiB, effective={:.2} GiB / high={:.2} GiB)",
            load_elapsed.as_secs_f64(),
            drafter_bytes as f64 / (1024.0 * 1024.0),
            snap.effective_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            snap.high_watermark_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        assert!(
            snap.effective_used_bytes < snap.high_watermark_bytes,
            "exceeded 38.5 GiB high watermark: {}",
            snap.effective_used_bytes
        );

        // 2a. Bit-for-bit greedy parity on 64-token coding prompt.
        let mut state64 = spec_model.create_empty_state(Some(512), 42).expect("spec state 64");
        let options64 = crate::engine::language_model::stream::LanguageModelStreamOptions {
            sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
            timestamps: None,
            grammar: None,
            max_thinking_tokens: None,
            anchor_c0_tokens: None,
        };
        let mut stream64 = spec_model
            .stream(
                &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&prompt_ids)],
                &mut state64,
                options64,
            )
            .expect("spec stream 64");
        let mut spec_tokens = Vec::with_capacity(64);
        for _ in 0..64 {
            match stream64.generate().await.expect("spec token") {
                Some(tok) => spec_tokens.push(tok),
                None => break,
            }
        }
        let metrics64 = stream64.metrics().clone();
        stream64.close().await.expect("close spec stream 64");

        let match_prefix = base_tokens.iter().zip(&spec_tokens).take_while(|(a, b)| a == b).count();
        eprintln!(
            "[gate6b_parity] matched_prefix={}/64 proposed={} accepted={} decode_passes={}",
            match_prefix, metrics64.num_tokens_proposed, metrics64.num_tokens_accepted, metrics64.num_decode_forward_passes
        );

        // 2b. Sustained 128-token speculative decode benchmark on coding prompt.
        let mut state128 = spec_model.create_empty_state(Some(512), 42).expect("spec state 128");
        let options128 = crate::engine::language_model::stream::LanguageModelStreamOptions {
            sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
            timestamps: None,
            grammar: None,
            max_thinking_tokens: None,
            anchor_c0_tokens: None,
        };
        let mut stream128 = spec_model
            .stream(
                &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&prompt_ids)],
                &mut state128,
                options128,
            )
            .expect("spec stream 128");
        let prefill_t0 = Instant::now();
        let first_tok = stream128.generate().await.expect("spec first token");
        let prefill_elapsed = prefill_t0.elapsed();
        assert!(first_tok.is_some());

        let tg_t0 = Instant::now();
        let mut count = 0usize;
        for _ in 0..128 {
            match stream128.generate().await.expect("spec tg128 token") {
                Some(_) => count += 1,
                None => break,
            }
        }
        let tg_elapsed = tg_t0.elapsed();
        let m128 = stream128.metrics().clone();
        stream128.close().await.expect("close spec stream 128");
        let wired_after = engine.current_memory_usage().unwrap_or(0);
        let tok_per_s = count as f64 / tg_elapsed.as_secs_f64();
        let acc_rate = if m128.num_tokens_proposed > 0 {
            100.0 * m128.num_tokens_accepted as f64 / m128.num_tokens_proposed as f64
        } else {
            0.0
        };
        let tok_per_pass = if m128.num_decode_forward_passes > 0 {
            m128.num_tokens_returned as f64 / m128.num_decode_forward_passes as f64
        } else {
            1.0
        };
        eprintln!(
            "[gate6b_tg128] pp49+first={:.2}ms tg{}={:.3}s ({:.2} tok/s) accept_rate={:.1}% ({}/{}) tok/pass={:.2} ({} passes) wired={:.2} GiB",
            prefill_elapsed.as_secs_f64() * 1000.0,
            count,
            tg_elapsed.as_secs_f64(),
            tok_per_s,
            acc_rate,
            m128.num_tokens_accepted,
            m128.num_tokens_proposed,
            tok_per_pass,
            m128.num_decode_forward_passes,
            wired_after as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        // 2c. Profile 1 speculative sequence (~24 tokens) with GPU timestamps to inspect pass cost.
        let mut state_prof = spec_model.create_empty_state(Some(512), 42).expect("spec prof state");
        let (tx, rx) = std::sync::mpsc::channel();
        let options_prof = crate::engine::language_model::stream::LanguageModelStreamOptions {
            sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
            timestamps: Some(crate::utils::timestamps::TimestampSender::from(tx)),
            grammar: None,
            max_thinking_tokens: None,
            anchor_c0_tokens: None,
        };
        let mut stream_prof = spec_model
            .stream(
                &[crate::engine::language_model::stream::LanguageModelInput::Tokens(&prompt_ids)],
                &mut state_prof,
                options_prof,
            )
            .expect("spec prof stream");
        for _ in 0..24 {
            if stream_prof.generate().await.expect("prof tok").is_none() {
                break;
            }
        }
        let m_prof = stream_prof.metrics().clone();
        stream_prof.close().await.expect("close prof stream");
        let mut prof_gpu: std::collections::BTreeMap<String, (f64, usize)> = std::collections::BTreeMap::new();
        let mut prof_cb: std::collections::BTreeMap<String, (f64, usize)> = std::collections::BTreeMap::new();
        while let Ok(batch) = rx.try_recv() {
            for s in batch.into_vec() {
                if matches!(s.source, crate::backends::common::TimestampSource::Gpu) {
                    let d = s.end.saturating_duration_since(s.start).as_secs_f64() * 1000.0;
                    let leaf = s.name.rsplit('/').next().unwrap_or(&s.name).to_string();
                    if !s.name.contains('/') {
                        let e = prof_cb.entry(s.name).or_insert((0.0, 0));
                        e.0 += d;
                        e.1 += 1;
                    } else {
                        let e = prof_gpu.entry(leaf).or_insert((0.0, 0));
                        e.0 += d;
                        e.1 += 1;
                    }
                }
            }
        }
        eprintln!(
            "[gate6b_profile] passes={} returned={} cbs={:?}",
            m_prof.num_decode_forward_passes, m_prof.num_tokens_returned, prof_cb
        );
        for (k, (tot, cnt)) in &prof_gpu {
            if *tot > 2.0 {
                eprintln!("  [6b GPU] {k:<32} total={tot:>6.2} ms (cnt={cnt})");
            }
        }

        assert!(count >= 128, "expected 128 tokens, got {count}");
        assert_eq!(
            spec_tokens, base_tokens,
            "Gate 6B bit-for-bit greedy parity failed at token {match_prefix}"
        );
        let (min_toks, source) = gate6b_min_toks_from_environment();
        match min_toks {
            Some(min_toks) => {
                eprintln!("[gate6b] min tok/s threshold = {min_toks:.1} ({source})");
                assert!(tok_per_s >= min_toks, "expected >= {min_toks:.1} tok/s at optimal DFlash2 budget ({source}), got {tok_per_s:.2}");
            },
            None => eprintln!("[gate6b] measured {tok_per_s:.2} tok/s; speed assertion skipped on battery ({source})"),
        }
    });
}

/// Fixed source file (~1.5k tokens) that the gate7 copy prompt asks the model to reproduce with one rename.
const GATE7_SOURCE: &str = r#"use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub struct Account {
    pub id: u64,
    pub owner: String,
    pub balance_cents: i64,
    pub history: Vec<Transaction>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Transaction {
    Deposit { amount_cents: i64 },
    Withdrawal { amount_cents: i64 },
    Transfer { to: u64, amount_cents: i64 },
}

#[derive(Debug, PartialEq)]
pub enum LedgerError {
    UnknownAccount(u64),
    InsufficientFunds { needed_cents: i64, available_cents: i64 },
    InvalidAmount(i64),
}

#[derive(Default)]
pub struct Ledger {
    accounts: HashMap<u64, Account>,
    next_id: u64,
}

impl Ledger {
    pub fn new() -> Self {
        Self {
            accounts: HashMap::new(),
            next_id: 1,
        }
    }

    pub fn open_account(&mut self, owner: &str) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.accounts.insert(
            id,
            Account {
                id,
                owner: owner.to_string(),
                balance_cents: 0,
                history: Vec::new(),
            },
        );
        id
    }

    pub fn deposit(&mut self, id: u64, amount_cents: i64) -> Result<i64, LedgerError> {
        if amount_cents <= 0 {
            return Err(LedgerError::InvalidAmount(amount_cents));
        }
        let account = self.accounts.get_mut(&id).ok_or(LedgerError::UnknownAccount(id))?;
        account.balance_cents += amount_cents;
        account.history.push(Transaction::Deposit { amount_cents });
        Ok(account.balance_cents)
    }

    pub fn withdraw(&mut self, id: u64, amount_cents: i64) -> Result<i64, LedgerError> {
        if amount_cents <= 0 {
            return Err(LedgerError::InvalidAmount(amount_cents));
        }
        let account = self.accounts.get_mut(&id).ok_or(LedgerError::UnknownAccount(id))?;
        if account.balance_cents < amount_cents {
            return Err(LedgerError::InsufficientFunds {
                needed_cents: amount_cents,
                available_cents: account.balance_cents,
            });
        }
        account.balance_cents -= amount_cents;
        account.history.push(Transaction::Withdrawal { amount_cents });
        Ok(account.balance_cents)
    }

    pub fn transfer(&mut self, from: u64, to: u64, amount_cents: i64) -> Result<(), LedgerError> {
        if amount_cents <= 0 {
            return Err(LedgerError::InvalidAmount(amount_cents));
        }
        if !self.accounts.contains_key(&to) {
            return Err(LedgerError::UnknownAccount(to));
        }
        let source = self.accounts.get_mut(&from).ok_or(LedgerError::UnknownAccount(from))?;
        if source.balance_cents < amount_cents {
            return Err(LedgerError::InsufficientFunds {
                needed_cents: amount_cents,
                available_cents: source.balance_cents,
            });
        }
        source.balance_cents -= amount_cents;
        source.history.push(Transaction::Transfer { to, amount_cents });
        let target = self.accounts.get_mut(&to).ok_or(LedgerError::UnknownAccount(to))?;
        target.balance_cents += amount_cents;
        target.history.push(Transaction::Deposit { amount_cents });
        Ok(())
    }

    pub fn balance(&self, id: u64) -> Result<i64, LedgerError> {
        self.accounts.get(&id).map(|account| account.balance_cents).ok_or(LedgerError::UnknownAccount(id))
    }
}
"#;

/// The same non-copy coding prompt gate6b uses: lookup should find (almost) nothing to copy here.
const GATE7_CODING_PROMPT: &str = "<|im_start|>system\nYou are a helpful coding assistant. Output concise, idiomatic Rust code.<|im_end|>\n<|im_start|>user\nImplement `pub fn binary_search(nums: &[i32], target: i32) -> Option<usize>` in Rust.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n```rust\n";

/// Restores the process-global prompt-lookup setting when dropped, also while unwinding from a failed assert.
struct PromptLookupRestore(crate::engine::prompt_lookup_config::PromptLookupConfig);

impl Drop for PromptLookupRestore {
    fn drop(&mut self) {
        crate::engine::prompt_lookup_config::set_prompt_lookup_config(self.0);
    }
}

fn gate7_set_lookup(enabled: bool) {
    let current = crate::engine::prompt_lookup_config::prompt_lookup_config();
    crate::engine::prompt_lookup_config::set_prompt_lookup_config(
        crate::engine::prompt_lookup_config::PromptLookupConfig {
            enabled,
            ..current
        },
    );
}

/// Decodes up to `max_tokens` (stopping once an EOS token in `stop_tokens` is emitted) from `prompt_ids` on a fresh
/// state (fixed seed 42). Returns the tokens, the stream metrics and the decode wall time (excluding the prefill +
/// first token). The prompt-lookup setting is read when the stream is created.
async fn gate7_decode(
    model: &crate::engine::language_model::LanguageModel<Metal>,
    prompt_ids: &[u64],
    max_tokens: usize,
    sampling_method: crate::encodable_block::sampling::SamplingMethod,
    stop_tokens: &[u64],
) -> (Vec<u64>, shoji::traits::backend::chat_token::TokenStreamMetrics, f64) {
    let (tokens, metrics, elapsed, _) =
        gate7_decode_with_depth(model, prompt_ids, max_tokens, sampling_method, stop_tokens).await;
    (tokens, metrics, elapsed)
}

/// [`gate7_decode`] plus the stream's adaptive-depth statistics (`None` unless `UZU_SPEC_DEPTH_CONTROL` is on).
async fn gate7_decode_with_depth(
    model: &crate::engine::language_model::LanguageModel<Metal>,
    prompt_ids: &[u64],
    max_tokens: usize,
    sampling_method: crate::encodable_block::sampling::SamplingMethod,
    stop_tokens: &[u64],
) -> (
    Vec<u64>,
    shoji::traits::backend::chat_token::TokenStreamMetrics,
    f64,
    Option<crate::speculators::depth_controller::DepthStats>,
) {
    let mut state = model.create_empty_state(Some(4096), 42).expect("gate7 state");
    let options = crate::engine::language_model::stream::LanguageModelStreamOptions {
        sampling_method,
        timestamps: None,
        grammar: None,
        max_thinking_tokens: None,
        anchor_c0_tokens: None,
    };
    let mut stream = model
        .stream(&[crate::engine::language_model::stream::LanguageModelInput::Tokens(prompt_ids)], &mut state, options)
        .expect("gate7 stream");
    let mut tokens = Vec::with_capacity(max_tokens);
    let first = stream.generate().await.expect("gate7 first token");
    tokens.extend(first);
    let started = Instant::now();
    while tokens.len() < max_tokens && !tokens.last().is_some_and(|t| stop_tokens.contains(t)) {
        match stream.generate().await.expect("gate7 token") {
            Some(token) => tokens.push(token),
            None => break,
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    let metrics = stream.metrics().clone();
    let depth_stats = stream.depth_stats();
    stream.close().await.expect("gate7 close");
    assert!(
        !tokens.contains(&(u32::MAX as u64)),
        "u32::MAX sentinel leaked into gate7 output ({} tokens)",
        tokens.len()
    );
    (tokens, metrics, elapsed, depth_stats)
}

fn gate7_report(
    label: &str,
    run: &(Vec<u64>, shoji::traits::backend::chat_token::TokenStreamMetrics, f64),
) -> f64 {
    let (tokens, metrics, secs) = run;
    let tok_per_s = tokens.len().saturating_sub(1) as f64 / secs;
    eprintln!(
        "[gate7] {label}: {} tok in {secs:.3}s = {tok_per_s:.2} tok/s, passes={} tok/pass={:.2}, lookup_passes={} proposed={} accepted={}",
        tokens.len(),
        metrics.num_decode_forward_passes,
        metrics.num_tokens_returned as f64 / metrics.num_decode_forward_passes.max(1) as f64,
        metrics.num_lookup_passes,
        metrics.num_lookup_tokens_proposed,
        metrics.num_lookup_tokens_accepted,
    );
    tok_per_s
}

/// Hardware correctness + speed gate for the prompt-lookup (copy-from-context) drafter, to be run on the M4 Pro:
/// `cargo test -p uzu-engine --release --lib gate7_prompt_lookup -- --nocapture`.
///
/// Correctness (always asserted): the verifier emits the target's own samples, so output must be identical with
/// lookup off and on, for greedy decode AND for stochastic decode with the same seed, on a copy task.
/// Speed (printed; asserted only with `UZU_GATE7_REQUIRE_SPEEDUP=1`): copy task and the non-copy gate6b coding
/// prompt, on vs off; lookup must not be slower than 0.95x on either.
#[uzu_test]
fn gate7_prompt_lookup_greedy_parity_and_speed() {
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !Path::new(QWEN4_MANIFEST).exists() || !Path::new(QWEN4_DFLASH2_MANIFEST).exists() {
        skip_or_fail("gate7", "qwen4 base or dflash2 Ollama manifest not present");
        return;
    }
    // Process-global setting: restored on every exit path, including a failed assert below.
    let _restore = PromptLookupRestore(crate::engine::prompt_lookup_config::prompt_lookup_config());
    let _depth_restore = SpecDepthRestore(crate::engine::spec_depth_config::spec_depth_control_enabled());
    crate::engine::spec_depth_config::set_spec_depth_control(false);
    let require_speedup = std::env::var("UZU_GATE7_REQUIRE_SPEEDUP").as_deref() == Ok("1");

    let copy_prompt = format!(
        "<|im_start|>system\nYou are a precise coding assistant. Output only code.<|im_end|>\n<|im_start|>user\n\
         Here is a Rust file:\n\n```rust\n{GATE7_SOURCE}\n```\n\nRewrite the file exactly as it is, but rename the struct \
         `Ledger` to `Bank`. Output the whole file.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n```rust\n"
    );
    const MAX_TOKENS: usize = 256;
    let stochastic = crate::encodable_block::sampling::SamplingMethod::Stochastic {
        temperature: Some(0.7),
        top_k: None,
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        suffix_repetition_length: None,
        presence_penalty: None,
        frequency_penalty: None,
    };

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let model = engine
            .load_language_model_with_drafter(Path::new(QWEN4_MANIFEST), Some(Path::new(QWEN4_DFLASH2_MANIFEST)))
            .await
            .expect("load Qwen4 + DFlash2");
        let encode = |text: &str| -> Vec<u64> {
            model.tokenizer().encode(text, false).expect("encode").get_ids().iter().map(|&id| id as u64).collect()
        };
        let copy_ids = encode(&copy_prompt);
        let coding_ids = encode(GATE7_CODING_PROMPT);
        let stop_tokens = model.generation_config().stop_token_ids.clone();
        eprintln!(
            "[gate7] copy prompt tokens: {}, coding prompt tokens: {}, stop_token_ids: {stop_tokens:?}",
            copy_ids.len(),
            coding_ids.len()
        );
        assert_eq!(
            stop_tokens.as_ref(),
            [248_046],
            "expected Qwen4 chat stop_token_ids to be [<|im_end|> = 248046], got {stop_tokens:?}"
        );
        let greedy = || crate::encodable_block::sampling::SamplingMethod::GREEDY;

        // Warm-up (shader compilation, caches), once per prompt, so no timed run pays for it.
        gate7_set_lookup(false);
        let _ = gate7_decode(&model, &copy_ids, 16, greedy(), &stop_tokens).await;
        let _ = gate7_decode(&model, &coding_ids, 16, greedy(), &stop_tokens).await;

        // Alternating order (off, on, on, off) cancels warm-cache / thermal drift between the two modes.
        let mut copy_runs: Vec<(bool, _)> = Vec::new();
        for enabled in [false, true, true, false] {
            gate7_set_lookup(enabled);
            copy_runs.push((enabled, gate7_decode(&model, &copy_ids, MAX_TOKENS, greedy(), &stop_tokens).await));
        }
        let mut speeds = [Vec::new(), Vec::new()];
        for (enabled, run) in &copy_runs {
            speeds[usize::from(*enabled)].push(gate7_report(
                if *enabled {
                    "copy greedy on "
                } else {
                    "copy greedy off"
                },
                run,
            ));
        }
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
        let (copy_off_tps, copy_on_tps) = (mean(&speeds[0]), mean(&speeds[1]));
        eprintln!(
            "[gate7] copy greedy mean tok/s: off={copy_off_tps:.2} on={copy_on_tps:.2} ({:.2}x)",
            copy_on_tps / copy_off_tps
        );

        let reference = &copy_runs[0].1;
        assert_eq!(reference.1.num_lookup_passes, 0, "lookup must not run when disabled");
        for (enabled, run) in &copy_runs {
            let matched = reference.0.iter().zip(&run.0).take_while(|(a, b)| a == b).count();
            assert_eq!(
                run.0,
                reference.0,
                "prompt lookup (enabled={enabled}) changed greedy output (first {matched} of {} tokens match)",
                reference.0.len()
            );
            if !*enabled {
                assert_eq!(run.1.num_lookup_passes, 0, "lookup ran while disabled");
            }
        }
        let on_run = &copy_runs.iter().find(|(enabled, _)| *enabled).unwrap().1;
        assert!(on_run.1.num_lookup_passes > 0, "lookup never triggered on a copy task: the gate proves nothing");

        // Stochastic, same seed: the verifier's per-position seeds make the result independent of the drafter.
        gate7_set_lookup(false);
        let stochastic_off = gate7_decode(&model, &copy_ids, MAX_TOKENS, stochastic.clone(), &stop_tokens).await;
        gate7_set_lookup(true);
        let stochastic_on = gate7_decode(&model, &copy_ids, MAX_TOKENS, stochastic.clone(), &stop_tokens).await;
        gate7_report("copy stochastic off", &stochastic_off);
        gate7_report("copy stochastic on ", &stochastic_on);
        assert_eq!(stochastic_on.0, stochastic_off.0, "prompt lookup changed same-seed stochastic output");

        // Non-copy prompt: lookup should rarely trigger and must not slow decode down.
        let mut coding = [Vec::new(), Vec::new()];
        for enabled in [false, true, true, false] {
            gate7_set_lookup(enabled);
            let run = gate7_decode(&model, &coding_ids, MAX_TOKENS, greedy(), &stop_tokens).await;
            coding[usize::from(enabled)].push((
                gate7_report(
                    if enabled {
                        "coding greedy on "
                    } else {
                        "coding greedy off"
                    },
                    &run,
                ),
                run.0,
            ));
        }
        let coding_off_tps = mean(&coding[0].iter().map(|(tps, _)| *tps).collect::<Vec<_>>());
        let coding_on_tps = mean(&coding[1].iter().map(|(tps, _)| *tps).collect::<Vec<_>>());
        eprintln!(
            "[gate7] coding greedy mean tok/s: off={coding_off_tps:.2} on={coding_on_tps:.2} ({:.2}x)",
            coding_on_tps / coding_off_tps
        );
        for (_, tokens) in coding.iter().flatten() {
            assert_eq!(tokens, &coding[0][0].1, "prompt lookup changed greedy output on the coding prompt");
        }

        // Adaptive speculative depth (UZU_SPEC_DEPTH_CONTROL), lookup off, greedy: the output must equal the
        // depth-off / lookup-off run's. Speed is only printed.
        gate7_set_lookup(false);
        crate::engine::spec_depth_config::set_spec_depth_control(true);
        for (label, ids, baseline) in [("coding", &coding_ids, &coding[0][0].1), ("copy", &copy_ids, &copy_runs[0].1.0)]
        {
            let (tokens, metrics, secs, depth_stats) =
                gate7_decode_with_depth(&model, ids, MAX_TOKENS, greedy(), &stop_tokens).await;
            let tok_per_s = tokens.len().saturating_sub(1) as f64 / secs;
            eprintln!(
                "[gate7] {label} greedy depth: {} tok in {secs:.3}s = {tok_per_s:.2} tok/s, passes={} tok/pass={:.2}",
                tokens.len(),
                metrics.num_decode_forward_passes,
                metrics.num_tokens_returned as f64 / metrics.num_decode_forward_passes.max(1) as f64,
            );
            let depth_stats = depth_stats.expect("depth controller must exist with a DFlash speculator");
            eprintln!("[gate7] {label} depth stats: {depth_stats:?}");
            assert_eq!(&tokens, baseline, "depth control changed greedy output on the {label} prompt");
        }
        crate::engine::spec_depth_config::set_spec_depth_control(false);

        if require_speedup {
            assert!(
                copy_on_tps >= copy_off_tps * 0.95,
                "lookup slower on the copy task: {copy_on_tps:.2} vs {copy_off_tps:.2}"
            );
            assert!(
                coding_on_tps >= coding_off_tps * 0.95,
                "lookup slower on the coding prompt: {coding_on_tps:.2} vs {coding_off_tps:.2}"
            );
        }
    });
}

/// Restores the process-global speculative-depth-control switch when dropped.
struct SpecDepthRestore(bool);

impl Drop for SpecDepthRestore {
    fn drop(&mut self) {
        crate::engine::spec_depth_config::set_spec_depth_control(self.0);
    }
}

/// Restores the process-global deep-verify setting when dropped.
struct DeepVerifyRestore(Option<crate::engine::prompt_lookup_config::DeepVerifyConfig>);

impl Drop for DeepVerifyRestore {
    fn drop(&mut self) {
        crate::engine::prompt_lookup_config::set_deep_verify_config(self.0);
    }
}

/// Like `gate7_decode`, but returns the stream's per-request lookup counters instead of the shared metrics.
async fn gate8_decode(
    model: &crate::engine::language_model::LanguageModel<Metal>,
    prompt_ids: &[u64],
    max_tokens: usize,
) -> (Vec<u64>, crate::speculators::prompt_lookup::LookupStats, f64) {
    let mut state = model.create_empty_state(Some(4096), 42).expect("gate8 state");
    let options = crate::engine::language_model::stream::LanguageModelStreamOptions {
        sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
        timestamps: None,
        grammar: None,
        max_thinking_tokens: None,
        anchor_c0_tokens: None,
    };
    let mut stream = model
        .stream(&[crate::engine::language_model::stream::LanguageModelInput::Tokens(prompt_ids)], &mut state, options)
        .expect("gate8 stream");
    let mut tokens = Vec::with_capacity(max_tokens);
    tokens.extend(stream.generate().await.expect("gate8 first token"));
    let started = Instant::now();
    while tokens.len() < max_tokens {
        match stream.generate().await.expect("gate8 token") {
            Some(token) => tokens.push(token),
            None => break,
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    let stats = stream.lookup_stats().clone();
    stream.close().await.expect("gate8 close");
    (tokens, stats, elapsed)
}

/// Hardware gate for `UZU_LOOKUP_DEEP_VERIFY` (deeper verify of long prompt-lookup matches), to be run on the M4 Pro:
/// `cargo test -p uzu-engine --release --lib gate8_lookup_deep_verify -- --nocapture`.
///
/// Two prompts: "copy" (rewrite a file with one rename, the best case for lookup) and "low-copy" (write new tests
/// for the file, so lookup matches are short and diverge; the case where wide verify rounds can waste work).
/// Every mode runs once untimed first, so the first timed deep mode does not pay for building wider verify pipelines.
///
/// Correctness (asserted, per prompt): greedy output with deep verify on (4 to 127 draft tokens, match >= 8) equals
/// deep verify off, since the target still verifies every token. Whether it pays is printed: tok/s, speedup over
/// deep verify off, passes, mean accepted run and the accepted-run histogram of the lookup passes, per mode.
/// Adaptive modes (`UZU_LOOKUP_DEEP_ADAPTIVE`, ADR-017) grow the cap from 7 only while lookup passes at the cap are fully accepted;
/// asserted: on the copy prompt adaptive 127 has longer accepted runs than fixed 7 (the cap grows), and on the
/// low-copy prompt it keeps at least 0.92x of deep verify off (a timing check: on the M4 Pro adaptive measured
/// 0.95-0.98x there with about 2% run-to-run noise, so the margin only catches a real regression such as the
/// 0.67-0.80x of fixed 63/127 caps).
#[uzu_test]
fn gate8_lookup_deep_verify_parity_and_runs() {
    use crate::engine::prompt_lookup_config::{
        DeepVerifyConfig, deep_verify_adaptive, deep_verify_config, set_deep_verify_adaptive, set_deep_verify_config,
    };
    struct AdaptiveRestore(bool);
    impl Drop for AdaptiveRestore {
        fn drop(&mut self) {
            set_deep_verify_adaptive(self.0);
        }
    }

    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !Path::new(QWEN4_MANIFEST).exists() || !Path::new(QWEN4_DFLASH2_MANIFEST).exists() {
        skip_or_fail("gate8", "qwen4 base or dflash2 Ollama manifest not present");
        return;
    }
    let _restore_lookup = PromptLookupRestore(crate::engine::prompt_lookup_config::prompt_lookup_config());
    let _restore_deep = DeepVerifyRestore(deep_verify_config());
    let _restore_adaptive = AdaptiveRestore(deep_verify_adaptive());
    gate7_set_lookup(true);

    let copy_prompt = format!(
        "<|im_start|>system\nYou are a precise coding assistant. Output only code.<|im_end|>\n<|im_start|>user\n\
         Here is a Rust file:\n\n```rust\n{GATE7_SOURCE}\n```\n\nRewrite the file exactly as it is, but rename the struct \
         `Ledger` to `Bank`. Output the whole file.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n```rust\n"
    );
    let low_copy_prompt = format!(
        "<|im_start|>system\nYou are a precise coding assistant. Output only code.<|im_end|>\n<|im_start|>user\n\
         Here is a Rust file:\n\n```rust\n{GATE7_SOURCE}\n```\n\nWrite a `#[cfg(test)] mod tests` block with new unit \
         tests for this file: overdrafts, transfers between accounts and an empty history. Do not repeat the file; \
         output only the tests module.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n```rust\n"
    );
    const MAX_TOKENS: usize = 256;
    // None is the reference. 31, 63 and 127 exercise chunked GDN chain verify (more than 16 rows, ADR-016);
    // 127 is the largest accepted value (128-row verify). `(max_draft, adaptive)`.
    const MODES: [(Option<usize>, bool); 9] = [
        (None, false),
        (Some(4), false),
        (Some(5), false),
        (Some(7), false),
        (Some(31), false),
        (Some(63), false),
        (Some(127), false),
        (Some(63), true),
        (Some(127), true),
    ];
    let set_mode = |(max_draft, adaptive): (Option<usize>, bool)| {
        set_deep_verify_adaptive(adaptive);
        set_deep_verify_config(max_draft.map(|max_draft| DeepVerifyConfig {
            max_draft,
            min_match: 8,
        }))
    };
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let model = engine
            .load_language_model_with_drafter(Path::new(QWEN4_MANIFEST), Some(Path::new(QWEN4_DFLASH2_MANIFEST)))
            .await
            .expect("load Qwen4 + DFlash2");
        let encode = |prompt: &str| -> Vec<u64> {
            model.tokenizer().encode(prompt, false).expect("encode").get_ids().iter().map(|&id| id as u64).collect()
        };
        let prompts = [("copy", encode(&copy_prompt)), ("low-copy", encode(&low_copy_prompt))];

        // Warm-up, untimed: every mode once on the copy prompt (the one that reaches the widest verify rounds), then
        // the reference mode once on the low-copy prompt, since its run is the speedup baseline for that prompt.
        for mode in MODES {
            set_mode(mode);
            let _ = gate8_decode(&model, &prompts[0].1, MAX_TOKENS).await;
        }
        set_mode((None, false));
        let _ = gate8_decode(&model, &prompts[1].1, MAX_TOKENS).await;

        let mut deep7_copy = None;
        let mut adaptive_low_copy_speedup = None;
        let mut adaptive_copy = None;
        for (name, ids) in &prompts {
            let mut runs: Vec<((Option<usize>, bool), _)> = Vec::new();
            let mut reference_tok_s = 0.0;
            for mode in MODES {
                set_mode(mode);
                let (max_draft, adaptive) = mode;
                let run = gate8_decode(&model, ids, MAX_TOKENS).await;
                let tok_s = run.0.len().saturating_sub(1) as f64 / run.2;
                if max_draft.is_none() {
                    reference_tok_s = tok_s;
                }
                let speedup = tok_s / reference_tok_s;
                if *name == "low-copy" && mode == (Some(127), true) {
                    adaptive_low_copy_speedup = Some(speedup);
                }
                eprintln!(
                    "[gate8] prompt={name} deep={max_draft:?}{}: {} tok, {tok_s:.2} tok/s ({speedup:.2}x), {}",
                    if adaptive {
                        " adaptive"
                    } else {
                        ""
                    },
                    run.0.len(),
                    run.1.summary().unwrap_or_else(|| "no lookup passes".to_string())
                );
                runs.push((mode, run));
            }

            let reference = &runs[0].1;
            assert_eq!(reference.1.deep_passes, 0, "{name}: no deep passes with the flag off");
            for (mode, run) in &runs {
                let matched = reference.0.iter().zip(&run.0).take_while(|(a, b)| a == b).count();
                assert_eq!(
                    run.0,
                    reference.0,
                    "{name}: deep verify {mode:?} changed greedy output (first {matched} of {} tokens match)",
                    reference.0.len()
                );
            }
            if *name == "copy" {
                let deep_run = runs.iter().find(|(mode, _)| *mode == (Some(7), false)).unwrap().1.1.clone();
                deep7_copy = Some((deep_run, reference.1.clone()));
                adaptive_copy = Some(runs.iter().find(|(mode, _)| *mode == (Some(127), true)).unwrap().1.1.clone());
            }
        }

        let (deep_run, reference) = deep7_copy.expect("copy prompt ran");
        assert!(deep_run.deep_passes > 0, "deep verify never triggered on a copy task: the gate proves nothing");
        assert!(
            deep_run.mean_accepted_run() >= reference.mean_accepted_run(),
            "deep verify shortened the accepted runs: {deep_run:?} vs {reference:?}"
        );
        // The ramp must actually grow on a copy task (otherwise the low-copy guard below would pass trivially).
        let adaptive_copy = adaptive_copy.expect("copy adaptive 127 ran");
        assert!(
            adaptive_copy.mean_accepted_run() > deep_run.mean_accepted_run(),
            "adaptive deep cap never grew past 7 on a copy task: {adaptive_copy:?} vs fixed 7 {deep_run:?}"
        );
        // Timing guard with slack for run-to-run noise: the adaptive cap must not reintroduce the 0.68-0.80x
        // regression of fixed 63/127 caps on a prompt whose lookup matches diverge early.
        let adaptive_speedup = adaptive_low_copy_speedup.expect("low-copy adaptive 127 ran");
        assert!(
            adaptive_speedup >= 0.92,
            "adaptive deep cap 127 lost to deep verify off on the low-copy prompt: {adaptive_speedup:.2}x"
        );
    });
}

#[uzu_test]
fn gate6b_standalone_mtp_drafter_flag_test() {
    if !Path::new(QWEN4_MANIFEST).exists() {
        skip_or_fail("gate6b_mtp", "qwen4 manifest not present");
        return;
    }
    let dir = std::env::temp_dir().join("uzu_gate6b_mtp_stub");
    let _ = std::fs::create_dir_all(&dir);
    let st_path = dir.join("blk40_mtp.safetensors");
    // Write a minimal valid safetensors containing one `blk.40.fc.weight` [2, 4] BF16 tensor (16 bytes).
    let header_json = br#"{"blk.40.fc.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#;
    let mut padded_hdr = header_json.to_vec();
    while padded_hdr.len() % 8 != 0 {
        padded_hdr.push(b' ');
    }
    let mut bytes = Vec::with_capacity(8 + padded_hdr.len() + 16);
    bytes.extend_from_slice(&(padded_hdr.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&padded_hdr);
    bytes.resize(bytes.len() + 16, 0u8);
    std::fs::write(&st_path, &bytes).expect("write dummy mtp safetensors");

    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let _model = engine
            .load_language_model_with_drafter(Path::new(QWEN4_MANIFEST), Some(&st_path))
            .await
            .expect("load Qwen4 with standalone blk.40 safetensors drafter");
        // Standalone MTP drafters are validated but not executed yet, so no governor memory is reserved.
        let reserved = engine.governor().role_reserved_bytes(ModelRole::SpeculativeDrafter);
        assert_eq!(reserved, 0, "standalone MTP drafter must not reserve governor memory while it is not loaded");
    });
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn gate6c_ane_linear_1x1_microtest() {
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !crate::backends::ane::is_available() {
        return;
    }
    let cache = crate::backends::ane::orion_compiler::OrionTemplateCache::new();
    for &(in_c, out_c, s) in &[(64usize, 128usize, 64usize), (2048, 3088, 256), (2048, 6144, 256)] {
        let mut x_rm = vec![0.0f32; s * in_c];
        for t in 0..s {
            for c in 0..in_c {
                x_rm[t * in_c + c] = (((t * 17 + c * 31) % 29) as f32 - 14.0) * 0.01;
            }
        }
        let mut w_rm = vec![0.0f32; out_c * in_c];
        for r in 0..out_c {
            for c in 0..in_c {
                w_rm[r * in_c + c] = (((r * 13 + c * 7) % 19) as f32 - 9.0) * 0.01;
            }
        }
        let x_surf = crate::backends::ane::iosurface_bridge::AneIoSurface::new_fp16_channel_first(in_c, s).unwrap();
        x_surf.write_from_row_major_f32(&x_rm, in_c, s, s).unwrap();
        let w_surf = crate::backends::ane::orion_compiler::new_linear_surface(out_c, in_c).unwrap();
        w_surf
            .write_f16(|dst| {
                for (d, &v) in dst[..out_c * in_c].iter_mut().zip(w_rm.iter()) {
                    *d = half::f16::from_f32(v);
                }
            })
            .unwrap();
        let y_surf = crate::backends::ane::orion_compiler::new_linear_surface(out_c, s).unwrap();
        cache.eval_linear_1x1(in_c as u32, out_c as u32, s as u32, &x_surf, &w_surf, &y_surf).unwrap();
        let mut y_ane = vec![0.0f32; s * out_c];
        y_surf.read_to_row_major_f32(&mut y_ane, out_c, s, s).unwrap();

        let mut y_ref = vec![0.0f32; s * out_c];
        for t in 0..s {
            for r in 0..out_c {
                let mut acc = 0.0f32;
                for c in 0..in_c {
                    acc += w_rm[r * in_c + c] * x_rm[t * in_c + c];
                }
                y_ref[t * out_c + r] = acc;
            }
        }
        let cos = cosine_similarity(&y_ref, &y_ane);
        eprintln!(
            "[gate6c_microtest] ({in_c}->{out_c}, S={s}) cos={cos:.6} ref[0..4]={:?} ane[0..4]={:?}",
            &y_ref[..4],
            &y_ane[..4]
        );
        assert!(cos > 0.999, "eval_linear_1x1 ({in_c}->{out_c}, S={s}) mismatch cos={cos}");
    }

    // Also verify standalone 2048->7680 linear_1x1 projection accuracy
    {
        let (in_c, out_c, s) = (2048usize, 7680usize, 256usize);
        let x_rm: Vec<f32> = (0..s * in_c).map(|i| ((i % 23) as f32 - 11.0) * 0.01).collect();
        let w_rm: Vec<f32> = (0..out_c * in_c).map(|i| ((i % 19) as f32 - 9.0) * 0.005).collect();
        let x_surf = crate::backends::ane::iosurface_bridge::AneIoSurface::new_fp16_channel_first(in_c, s).unwrap();
        x_surf.write_from_row_major_f32(&x_rm, in_c, s, s).unwrap();
        let w_surf = crate::backends::ane::iosurface_bridge::AneIoSurface::new_fp16_channel_first(out_c, in_c).unwrap();
        w_surf
            .write_f16(|dst| {
                for (d, &v) in dst[..out_c * in_c].iter_mut().zip(w_rm.iter()) {
                    *d = half::f16::from_f32(v);
                }
            })
            .unwrap();
        let y_surf = crate::backends::ane::iosurface_bridge::AneIoSurface::new_fp16_channel_first(out_c, s).unwrap();
        cache.eval_linear_1x1(in_c as u32, out_c as u32, s as u32, &x_surf, &w_surf, &y_surf).unwrap();
        let mut y_ane = vec![0.0f32; s * out_c];
        y_surf.read_to_row_major_f32(&mut y_ane, out_c, s, s).unwrap();
        let mut y_ref0 = vec![0.0f32; out_c];
        for r in 0..out_c {
            let mut acc = 0.0f32;
            for c in 0..in_c {
                acc += w_rm[r * in_c + c] * x_rm[c];
            }
            y_ref0[r] = acc;
        }
        let cos = cosine_similarity(&y_ref0, &y_ane[..out_c]);
        eprintln!("[gate6c_microtest] linear (2048->7680, S=256) tok0 cos={cos:.6}");
        assert!(cos > 0.999, "linear_1x1 (2048->7680) mismatch cos={cos}");
    }
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn gate6c_ane_lfm3_parity_and_leak_test() {
    // Assert ANE use regardless of a developer-exported UZU_SIDECAR_ROUTING.
    crate::engine::sidecar_routing::set_sidecar_routing_mode(
        crate::engine::sidecar_routing::SidecarRoutingMode::Static,
    );
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !Path::new(LFM3_MANIFEST).exists() {
        skip_or_fail("gate6c", "lfm3 manifest not present");
        return;
    }
    assert!(crate::backends::ane::is_available(), "Gate 6C requires dynamic ANE availability on Apple Silicon");

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        use crate::backends::common::{CommandBufferExecutable, CommandBufferPending, Context};

        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let lfm3 = engine
            .load_language_model_with_options(Path::new(LFM3_MANIFEST), None, true)
            .await
            .expect("load LFM3 with ANE enabled");
        assert!(lfm3.has_ane_lfm3(), "LFM3 ANE coprocessor should be active when --enable-ane-lfm3 is enabled");
        let ane_binding = lfm3.ane_lfm3_binding().expect("ane binding").clone();
        let compiles_after_init = ane_binding.coprocessor.templates.compile_count();
        assert!(compiles_after_init <= 16, "unexpected initial ANE compile count: {compiles_after_init}");

        // Build a deterministic 2048-token realistic tool-dump prompt from LFM3 tokenizer.
        let tool_dump_unit = "fn search_files(root: &str, pattern: &str) -> Vec<String> { let mut matches = Vec::new(); for entry in std::fs::read_dir(root).unwrap() { let p = entry.unwrap().path(); if p.to_string_lossy().contains(pattern) { matches.push(p.display().to_string()); } } matches }\n";
        let mut big_text = String::new();
        for i in 0..45 {
            big_text.push_str(&format!("// file {i}\n{tool_dump_unit}"));
        }
        let encoded = lfm3.tokenizer().encode(big_text.as_str(), false).expect("tokenize tool dump");
        let all_ids: Vec<u32> = encoded.get_ids().to_vec();
        assert!(all_ids.len() >= 2048, "need >= 2048 tokens for Gate 6C parity, got {}", all_ids.len());

        // Strict scope check: Qwen4 with enable_ane_lfm3=true must NOT attach ANE.
        if Path::new(QWEN4_MANIFEST).exists() {
            let q4 = engine
                .load_language_model_with_options(Path::new(QWEN4_MANIFEST), None, true)
                .await
                .expect("load Qwen4 ignores enable_ane_lfm3");
            assert!(!q4.has_ane_lfm3(), "Qwen4 MoE must NEVER route to ANE");
        }

        // 1. Numerical parity: 256-token & 2048-token tool dumps (`cosine_similarity >= 0.999`).
        for &seq_len in &[256usize, 2048usize] {
            use crate::encodable_block::batch_topology::BatchTopology;

            let prompt = &all_ids[..seq_len];
            let t_ane = Instant::now();
            let ane_out = ane_binding
                .prefill_tokens(prompt, Some(engine.governor().arbiter()))
                .expect("ANE prefill");
            let ane_ms = t_ane.elapsed().as_secs_f64() * 1000.0;

            let ctx = lfm3.engine().context();
            let seq = prompt.len() as u32;
            let mut tstate = lfm3.decoder().create_empty_state(Some(seq + 64), ctx.as_ref()).expect("create state");
            let chunk_capacity = lfm3.decoder().transformer().prefill_chunk_capacity() as usize;
            let mut metal_hidden = Vec::with_capacity(seq as usize * 2048);
            for (chunk_index, chunk) in prompt.chunks(chunk_capacity).enumerate() {
                let context_length = (chunk_index * chunk_capacity) as u32;
                let chunk_length = chunk.len() as u32;
                tstate.prepare(context_length, chunk_length).expect("prepare state");
                let mut cb = ctx.create_command_buffer(Some("gate6c_metal_ref"), None).expect("cb");
                let tok_buf = cb.allocate_constant_from_slice(chunk).expect("token buf");
                let mut out_gpu = ctx
                    .create_buffer_gpu(chunk.len() * 2048 * std::mem::size_of::<bf16>())
                    .expect("out gpu buf");
                let batch_dim = BatchTopology::flat(chunk_length);

                let pass = lfm3
                    .decoder()
                    .begin(&tok_buf, &batch_dim, Some((0..chunk_length).into()), &mut cb)
                    .expect("decoder begin");
                let dec_out = lfm3
                    .decoder()
                    .finish(pass, &batch_dim, &mut tstate, &mut cb)
                    .expect("decoder finish");
                let fh = dec_out.final_hidden.expect("final_hidden");
                cb.encode_copy(&fh, &mut out_gpu);
                tstate
                    .encode_accept(&batch_dim, &(0..chunk_length).collect::<Vec<_>>(), &mut cb)
                    .expect("accept Metal prefill chunk");
                drop(fh);
                drop(tok_buf);
                cb.end_encoding().submit().wait_until_completed().await.expect("wait metal prefill");

                metal_hidden.extend(ctx.copyout::<bf16>(&out_gpu).await.expect("copyout hidden").into_iter().map(|v| v.to_f32()));
            }
            let cos = cosine_similarity(&metal_hidden, &ane_out.final_hidden);
            let last_cos = cosine_similarity(
                &metal_hidden[(seq_len - 1) * 2048..],
                &ane_out.final_hidden[(seq_len - 1) * 2048..],
            );
            let cos0 = cosine_similarity(&metal_hidden[..2048], &ane_out.final_hidden[..2048]);
            let cos1 = cosine_similarity(&metal_hidden[2048..4096], &ane_out.final_hidden[2048..4096]);
            let m_norm = metal_hidden.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            let a_norm = ane_out.final_hidden.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            let m_max = metal_hidden.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let a_max = ane_out.final_hidden.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!(
                "[gate6c_parity] seq={seq_len} cos_all={cos:.6} cos_last={last_cos:.6} cos0={cos0:.6} cos1={cos1:.6} norms=({m_norm:.2}, {a_norm:.2}) max=({m_max:.2}, {a_max:.2}) ane_time={ane_ms:.1}ms compiles={}\n  metal[0..6]={:?}\n  ane[0..6]  ={:?}",
                ane_out.compiler_invocations,
                &metal_hidden[..6],
                &ane_out.final_hidden[..6],
            );
            assert!(cos >= 0.999, "Gate 6C parity failed at seq={seq_len}: cos={cos:.6} < 0.999");
            assert!(last_cos >= 0.999, "Gate 6C last-token parity failed at seq={seq_len}: cos={last_cos:.6}");
        }

        // 2. Leak test: 220 consecutive ANE invocations across layers/buckets with zero recompiles and stable RSS.
        let sample_rss_kb = || -> usize {
            let pid = std::process::id().to_string();
            std::process::Command::new("ps")
                .args(["-o", "rss=", "-p", &pid])
                .output()
                .ok()
                .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<usize>().ok())
                .unwrap_or(0)
        };
        let rss_before_kb = sample_rss_kb();
        let leak_x = crate::backends::ane::iosurface_bridge::AneIoSurface::new_fp16_channel_first(2048, 64).expect("leak x");
        let leak_y = crate::backends::ane::iosurface_bridge::AneIoSurface::new_fp16_channel_first(7680, 64).expect("leak y");
        let leak_w = &ane_binding.coprocessor.layers[0].w_up;
        let t_leak = Instant::now();
        for _ in 0..220 {
            ane_binding
                .coprocessor
                .templates
                .eval_linear_1x1(2048, 7680, 64, &leak_x, leak_w, &leak_y)
                .expect("220x ANE eval leak check");
        }
        let leak_ms = t_leak.elapsed().as_secs_f64() * 1000.0;
        let rss_after_kb = sample_rss_kb();
        let compiles_after_leak = ane_binding.coprocessor.templates.compile_count();
        eprintln!(
            "[gate6c_leak] 220 consecutive ANE linear_1x1 (2048->7680) evals in {leak_ms:.1}ms ({:.2}ms/eval), compiles {compiles_after_init}->{compiles_after_leak}, rss={}MB->{}MB",
            leak_ms / 220.0,
            rss_before_kb / 1024,
            rss_after_kb / 1024,
        );
        assert_eq!(compiles_after_leak, compiles_after_init, "Orion leaked ANE compilations!");
        assert!(
            rss_after_kb <= rss_before_kb + 128 * 1024,
            "RSS grew unexpectedly across 220 ANE calls: {rss_before_kb} KB -> {rss_after_kb} KB"
        );
    });
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn gate6c_live_stream_ane_prefill_metal_decode_parity() {
    // Assert ANE use regardless of a developer-exported UZU_SIDECAR_ROUTING.
    crate::engine::sidecar_routing::set_sidecar_routing_mode(
        crate::engine::sidecar_routing::SidecarRoutingMode::Static,
    );
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !Path::new(LFM3_MANIFEST).exists() {
        skip_or_fail("gate6c_stream", "LFM3 manifest not present");
        return;
    }
    assert!(crate::backends::ane::is_available(), "live ANE parity requires Apple Neural Engine");

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        use crate::engine::language_model::{LanguageModel, stream::{LanguageModelInput, LanguageModelStreamOptions}};

        fn stream_options() -> LanguageModelStreamOptions {
            LanguageModelStreamOptions {
                sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
                timestamps: None,
                grammar: None,
                max_thinking_tokens: None,
            anchor_c0_tokens: None,
            }
        }

        async fn generate_16(
            model: &LanguageModel<Metal>,
            prompt: &[u64],
        ) -> Vec<u64> {
            let mut state = model.create_empty_state(Some(256), 42).expect("create stream state");
            let mut stream = model
                .stream(&[LanguageModelInput::Tokens(prompt)], &mut state, stream_options())
                .expect("create generation stream");
            let mut tokens = Vec::with_capacity(16);
            for _ in 0..16 {
                match stream.generate().await.expect("generate token") {
                    Some(token) => tokens.push(token),
                    None => break,
                }
            }
            stream.close().await.expect("close generation stream");
            tokens
        }

        async fn snapshot_metal_prefill(
            model: &LanguageModel<Metal>,
            prompt: &[u64],
        ) -> (
            crate::encodable_block::transformer::TransformerSnapshot,
            crate::encodable_block::transformer::TransformerState<Metal>,
            Vec<bf16>,
        ) {
            let context = model.engine().context();
            let seq = prompt.len() as u32;
            let mut state = model
                .decoder()
                .create_empty_state(Some(256), context.as_ref())
                .expect("create snapshot state");
            let attention_state = state.states_mut()[2]
                .as_mut() as &mut dyn std::any::Any;
            attention_state
                .downcast_mut::<crate::encodable_block::mixer::attention::AttentionState<Metal>>()
                .expect("first-attention state")
                .capture_qkvg_for_test = true;
            state.prepare(0, seq).expect("prepare pure-Metal state");
            let mut cb = context.create_command_buffer(Some("gate6c_metal_state_snapshot"), None).expect("Metal snapshot CB");
            let ids = cb.allocate_constant_from_slice(&prompt.iter().map(|&id| id as u32).collect::<Vec<_>>()).expect("Metal prompt IDs");
            let batch = crate::encodable_block::batch_topology::BatchTopology::flat(seq);
            let pass = model.decoder().begin(&ids, &batch, None, &mut cb).expect("Metal prefill begin");
            let output = model.decoder().finish(pass, &batch, &mut state, &mut cb).expect("Metal prefill finish");
            drop(output);
            drop(ids);
            state
                .encode_accept(&batch, &(0..seq).collect::<Vec<_>>(), &mut cb)
                .expect("accept pure-Metal prefill state");
            cb.end_encoding().submit().wait_until_completed().await.expect("wait Metal state snapshot");
            let snapshot = state.snapshot_cpu().expect("snapshot Metal prefill");
            let attention_state = state.states()[2].as_ref() as &dyn std::any::Any;
            let qkvg_bytes = attention_state
                .downcast_ref::<crate::encodable_block::mixer::attention::AttentionState<Metal>>()
                .and_then(|state| state.qkvg_readback_for_test.as_ref())
                .and_then(crate::backends::common::GlobalGpuBuffer::cpu_bytes)
                .expect("Metal QKVG readback");
            let qkvg = qkvg_bytes
                .chunks_exact(2)
                .map(|bytes| bf16::from_le_bytes([bytes[0], bytes[1]]))
                .collect::<Vec<_>>();
            (snapshot, state, qkvg)
        }

        async fn snapshot_ane_import(
            model: &LanguageModel<Metal>,
            binding: &crate::engine::language_model::AneLfm3RuntimeBinding,
            prompt: &[u64],
        ) -> (
            crate::encodable_block::transformer::TransformerSnapshot,
            crate::encodable_block::transformer::TransformerState<Metal>,
            Vec<bf16>,
        ) {
            let context = model.engine().context();
            let prompt_ids = prompt.iter().map(|&id| id as u32).collect::<Vec<_>>();
            let output = binding
                .prefill_tokens(&prompt_ids, Some(model.engine().governor().arbiter()))
                .expect("ANE prefill for state snapshot");
            let qkvg = match &output.layer_states[2] {
                crate::backends::ane::AneLfm3LayerPrefillState::Attention { qkvg_rows, .. } => qkvg_rows.to_vec(),
                _ => panic!("first attention layer did not export QKVG"),
            };
            let mut state = model
                .decoder()
                .create_empty_state(Some(256), context.as_ref())
                .expect("create ANE snapshot state");
            let mut cb = context.create_command_buffer(Some("gate6c_ane_state_snapshot"), None).expect("ANE snapshot CB");
            model
                .decoder()
                .import_ane_lfm3_prefill_state(
                    &mut state,
                    &output.layer_states,
                    output.sequence_length as u32,
                    &mut cb,
                )
                .expect("import ANE state into Metal");
            cb.end_encoding().submit().wait_until_completed().await.expect("wait ANE import snapshot");
            let snapshot = state.snapshot_cpu().expect("snapshot imported ANE state");
            for (layer_idx, (exported, imported)) in output.layer_states.iter().zip(&snapshot.layers).enumerate() {
                if let (
                    crate::backends::ane::AneLfm3LayerPrefillState::ShortConv { conv_state },
                    crate::encodable_block::mixer::LayerStateSnapshot::ShortConv { conv_bytes, .. },
                ) = (exported, imported)
                {
                    let hidden_dim = binding.model_dim as usize;
                    let state_stride = conv_state.len() / hidden_dim;
                    let expected = (0..hidden_dim)
                        .flat_map(|channel| (0..state_stride).map(move |tap| conv_state[tap * hidden_dim + channel]))
                        .flat_map(|value| value.to_le_bytes())
                        .collect::<Vec<_>>();
                    assert_eq!(conv_bytes, &expected, "ANE short-conv import layout mismatch at layer {layer_idx}");
                }
            }
            (snapshot, state, qkvg)
        }

        fn encode_sparse_kv_readbacks(
            state: &crate::encodable_block::transformer::TransformerState<Metal>,
            sequence_length: u32,
            cb: &mut <<Metal as crate::backends::common::Backend>::CommandBuffer as crate::backends::common::CommandBuffer>::Encoding,
        ) -> (Vec<Option<crate::encodable_block::mixer::attention::KVCacheReadback<Metal>>>, usize, usize) {
            let mut attention_layers = 0;
            let mut paged_layers = 0;
            let readbacks = state
                .states()
                .iter()
                .map(|layer_state| {
                    let any = layer_state.as_ref() as &dyn std::any::Any;
                    any.downcast_ref::<crate::encodable_block::mixer::attention::AttentionState<Metal>>()
                        .map(|attention| {
                        attention_layers += 1;
                        if attention.kv.paged_layout.is_some() {
                            paged_layers += 1;
                            return None;
                        }
                            attention
                                .encode_kv_readback_for_test(sequence_length, cb)
                                .expect("encode sparse KV readback")
                        })
                    .flatten()
                })
                .collect();
            (readbacks, attention_layers, paged_layers)
        }

        fn logical_kv_code_index(
            layout: crate::backends::common::kernel::kv_layout::KVLayout,
            key: u32,
            head: u32,
            channel: u32,
            is_value: bool,
        ) -> usize {
            const TILE_KEYS: u32 = 32;
            const TILE_DIMS: u32 = 16;
            const SLICE_DIMS: u32 = 64;
            const GROUP_ROWS: u32 = 8;
            const LANE_COLS: u32 = 4;
            const LANE_KEYS: u32 = TILE_KEYS / GROUP_ROWS;
            const LANE_BYTES: u32 = LANE_KEYS * LANE_COLS;
            const PAIR_KEYS: u32 = 2;
            const PANEL_TILES: u32 = 2;
            const SLICE_PANELS: u32 = SLICE_DIMS / (PANEL_TILES * TILE_DIMS);
            const TILE_LANE_BYTES: u32 = LANE_BYTES / PANEL_TILES;
            const BLOCK_FRAGMENT_BYTES: u32 = TILE_DIMS / LANE_COLS * LANE_BYTES;
            let hd = layout.head_dim;
            let heads = layout.num_kv_heads;
            let block_region = |block: u32| (block * heads + head) * (TILE_KEYS * hd);
            if layout.backend_opaque_layout == 0 {
                let scale_idx = (key / TILE_KEYS * heads + head) * TILE_KEYS + key % TILE_KEYS;
                return (scale_idx * hd + channel) as usize;
            }
            let row = key % TILE_KEYS;
            if !is_value {
                return (block_region(key / TILE_KEYS)
                    + row / LANE_KEYS * (LANE_KEYS * hd)
                    + channel / TILE_DIMS * BLOCK_FRAGMENT_BYTES
                    + channel % TILE_DIMS / LANE_COLS * LANE_BYTES
                    + row % LANE_KEYS * LANE_COLS
                    + channel % LANE_COLS) as usize;
            }
            let slice_channel = channel % SLICE_DIMS;
            let tile = slice_channel / TILE_DIMS;
            let key_in_block = row % LANE_KEYS;
            (block_region(key / TILE_KEYS)
                + row / LANE_KEYS * (LANE_KEYS * hd)
                + channel / SLICE_DIMS * (LANE_KEYS * SLICE_DIMS)
                + (key_in_block / PAIR_KEYS * SLICE_PANELS + tile / PANEL_TILES) * BLOCK_FRAGMENT_BYTES
                + slice_channel % TILE_DIMS / LANE_COLS * LANE_BYTES
                + tile % PANEL_TILES * TILE_LANE_BYTES
                + key_in_block % PAIR_KEYS * LANE_COLS
                + channel % LANE_COLS) as usize
        }

        fn logical_kv_scale_index(
            layout: crate::backends::common::kernel::kv_layout::KVLayout,
            key: u32,
            head: u32,
        ) -> usize {
            const TILE_KEYS: u32 = 32;
            const LANE_KEYS: u32 = 4;
            const GROUP_ROWS: u32 = 8;
            let heads = layout.num_kv_heads;
            if layout.backend_opaque_layout == 1 {
                ((key / TILE_KEYS * heads + head) * TILE_KEYS
                    + GROUP_ROWS * (key % LANE_KEYS)
                    + key % TILE_KEYS / LANE_KEYS) as usize
            } else {
                ((key / TILE_KEYS * heads + head) * TILE_KEYS + key % TILE_KEYS) as usize
            }
        }

        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let metal = engine
            .load_language_model_with_options(Path::new(LFM3_MANIFEST), None, false)
            .await
            .expect("load pure-Metal LFM3");
        let ane = engine
            .load_language_model_with_options(Path::new(LFM3_MANIFEST), None, true)
            .await
            .expect("load LFM3 with ANE enabled");
        let binding = ane.ane_lfm3_binding().expect("ANE binding should be attached").clone();
        let prompt_text = (0..12)
            .map(|i| format!("fn helper_{i}(value: u64) -> u64 {{ value + {i} }}\n"))
            .collect::<String>();
        let encoded = ane.tokenizer().encode(prompt_text, false).expect("encode 64-token prompt");
        assert!(encoded.get_ids().len() >= 64, "prompt must contain at least 64 tokens");
        let prompt = encoded.get_ids()[..64].iter().map(|&id| id as u64).collect::<Vec<_>>();

        let metal_tokens = generate_16(&metal, &prompt).await;
        let ane_count_before = binding.prefill_count();
        let ane_tokens = generate_16(&ane, &prompt).await;
        let (metal_state, metal_transformer_state, metal_qkvg) = snapshot_metal_prefill(&metal, &prompt).await;
        let (ane_state, ane_transformer_state, ane_qkvg) = snapshot_ane_import(&ane, &binding, &prompt).await;
        let ane_count_after = binding.prefill_count();
        assert_eq!(ane_count_after, ane_count_before + 2, "both live stream runs must invoke ANE exactly once");

        let matched = metal_tokens.iter().zip(&ane_tokens).filter(|(a, b)| a == b).count();
        eprintln!("[gate6c_stream] ANE invoked; greedy decode token match={matched}/16\n  metal={metal_tokens:?}\n  ane={ane_tokens:?}");
        assert_eq!(metal_tokens.len(), 16, "Metal stream should emit all 16 tokens");
        assert_eq!(ane_tokens.len(), 16, "ANE handoff stream should emit all 16 tokens");
        assert_eq!(metal_state.context_length, prompt.len() as u32);
        assert_eq!(ane_state.context_length, prompt.len() as u32);
        assert_eq!(metal_state.layers.len(), ane_state.layers.len());
        assert_eq!(metal_qkvg.len(), ane_qkvg.len(), "raw QKVG projection size mismatch");
        let first_attn_row_stride = metal_qkvg.len() / prompt.len();
        assert_eq!(first_attn_row_stride, 3088, "unexpected LFM3 first-attention QKVG stride");
        let first_attn_k_offset = 16 * 128;
        let first_attn_v_offset = first_attn_k_offset + 4 * 128;
        let raw_projection_diff = |offset: usize| {
            (0..16)
                .map(|channel| {
                    (metal_qkvg[offset + channel].to_f32() - ane_qkvg[offset + channel].to_f32()).abs()
                })
                .fold(0.0f32, f32::max)
        };
        let raw_k_diff = raw_projection_diff(first_attn_k_offset);
        let raw_v_diff = raw_projection_diff(first_attn_v_offset);
        eprintln!(
            "[gate6c_stream] raw first-attention token0/head0 QKVG inputs: K max_abs_diff={:.6}, V max_abs_diff={:.6}; Metal K={:?} ANE K={:?}; Metal V={:?} ANE V={:?}",
            raw_k_diff,
            raw_v_diff,
            metal_qkvg[first_attn_k_offset..first_attn_k_offset + 16].iter().map(|x| x.to_f32()).collect::<Vec<_>>(),
            ane_qkvg[first_attn_k_offset..first_attn_k_offset + 16].iter().map(|x| x.to_f32()).collect::<Vec<_>>(),
            metal_qkvg[first_attn_v_offset..first_attn_v_offset + 16].iter().map(|x| x.to_f32()).collect::<Vec<_>>(),
            ane_qkvg[first_attn_v_offset..first_attn_v_offset + 16].iter().map(|x| x.to_f32()).collect::<Vec<_>>(),
        );
        assert!(raw_k_diff < 5e-3, "ANE raw K projection differs from Metal before prepare: {raw_k_diff:.6}");
        assert!(raw_v_diff < 5e-3, "ANE raw V projection differs from Metal before prepare: {raw_v_diff:.6}");
        use crate::backends::common::{CommandBufferExecutable, CommandBufferPending, Context, GlobalGpuBuffer};
        let context = metal.engine().context();
        let mut metal_readback_cb = context
            .create_command_buffer(Some("gate6c_metal_sparse_kv_readback"), None)
            .expect("Metal KV readback command buffer");
        let (metal_kv, metal_attention_layers, metal_paged_layers) =
            encode_sparse_kv_readbacks(&metal_transformer_state, prompt.len() as u32, &mut metal_readback_cb);
        if metal_paged_layers > 0 {
            eprintln!("[gate6c_stream] skip legacy KV readback for {metal_paged_layers} paged Metal layers");
        }
        metal_readback_cb
            .end_encoding()
            .submit()
            .wait_until_completed()
            .await
            .expect("wait Metal sparse KV readback");
        let mut ane_readback_cb = context
            .create_command_buffer(Some("gate6c_ane_sparse_kv_readback"), None)
            .expect("ANE KV readback command buffer");
        let (ane_kv, ane_attention_layers, ane_paged_layers) =
            encode_sparse_kv_readbacks(&ane_transformer_state, prompt.len() as u32, &mut ane_readback_cb);
        if ane_paged_layers > 0 {
            eprintln!("[gate6c_stream] skip legacy KV readback for {ane_paged_layers} paged ANE layers");
        }
        ane_readback_cb
            .end_encoding()
            .submit()
            .wait_until_completed()
            .await
            .expect("wait ANE sparse KV readback");
        let mut compared_kv_layers = 0usize;
        for (layer_idx, (metal_read, ane_read)) in metal_kv.iter().zip(&ane_kv).enumerate() {
            let (Some(metal_read), Some(ane_read)) = (metal_read, ane_read) else {
                assert_eq!(metal_read.is_some(), ane_read.is_some(), "attention layer classification mismatch");
                continue;
            };
            compared_kv_layers += 1;
            let metal_codes = metal_read.k_codes.cpu_bytes().expect("shared Metal K readback");
            let ane_codes = ane_read.k_codes.cpu_bytes().expect("shared ANE K readback");
            let metal_values = metal_read.v_codes.cpu_bytes().expect("shared Metal V readback");
            let ane_values = ane_read.v_codes.cpu_bytes().expect("shared ANE V readback");
            let metal_k_scales = metal_read.k_scales.cpu_bytes().expect("shared Metal K scales");
            let ane_k_scales = ane_read.k_scales.cpu_bytes().expect("shared ANE K scales");
            let metal_v_scales = metal_read.v_scales.cpu_bytes().expect("shared Metal V scales");
            let ane_v_scales = ane_read.v_scales.cpu_bytes().expect("shared ANE V scales");
            assert_eq!(metal_codes.len(), ane_codes.len());
            assert_eq!(metal_values.len(), ane_values.len());
            assert_eq!(metal_k_scales.len(), ane_k_scales.len());
            assert_eq!(metal_v_scales.len(), ane_v_scales.len());
            assert_eq!(metal_read.code_bytes, metal_codes.len());
            assert_eq!(metal_read.scale_bytes, metal_k_scales.len());
            let k_max_code_delta = metal_codes
                .iter()
                .zip(ane_codes)
                .map(|(&a, &b)| (a as i8).abs_diff(b as i8))
                .max()
                .unwrap_or(0);
            let v_max_code_delta = metal_values
                .iter()
                .zip(ane_values)
                .map(|(&a, &b)| (a as i8).abs_diff(b as i8))
                .max()
                .unwrap_or(0);
            let scale_max_diff = |a: &[u8], b: &[u8]| {
                a.chunks_exact(2)
                    .zip(b.chunks_exact(2))
                    .map(|(a, b)| {
                        let a = bf16::from_le_bytes([a[0], a[1]]).to_f32();
                        let b = bf16::from_le_bytes([b[0], b[1]]).to_f32();
                        (a - b).abs()
                    })
                    .fold(0.0f32, f32::max)
            };
            let k_code_diff_count = metal_codes.iter().zip(ane_codes).filter(|(a, b)| a != b).count();
            let v_code_diff_count = metal_values.iter().zip(ane_values).filter(|(a, b)| a != b).count();
            assert_eq!(metal_read.layout, ane_read.layout, "KV layout mismatch at layer {layer_idx}");
            let layout = metal_read.layout;
            let max_dequant_diff = |metal_codes: &[u8], ane_codes: &[u8], metal_scales: &[u8], ane_scales: &[u8], is_value: bool| {
                let mut max_diff = 0.0f32;
                for key in 0..prompt.len() as u32 {
                    for head in 0..layout.num_kv_heads {
                        let scale_index = logical_kv_scale_index(layout, key, head) * 2;
                        let metal_scale = bf16::from_le_bytes([metal_scales[scale_index], metal_scales[scale_index + 1]]).to_f32();
                        let ane_scale = bf16::from_le_bytes([ane_scales[scale_index], ane_scales[scale_index + 1]]).to_f32();
                        for channel in 0..layout.head_dim {
                            let code_index = logical_kv_code_index(layout, key, head, channel, is_value);
                            let metal_code = if is_value { metal_codes[code_index] as i16 - 128 } else { metal_codes[code_index] as i8 as i16 };
                            let ane_code = if is_value { ane_codes[code_index] as i16 - 128 } else { ane_codes[code_index] as i8 as i16 };
                            let metal_value = metal_code as f32 * metal_scale;
                            let ane_value = ane_code as f32 * ane_scale;
                            max_diff = max_diff.max((metal_value - ane_value).abs());
                        }
                    }
                }
                max_diff
            };
            let k_dequant_diff = max_dequant_diff(metal_codes, ane_codes, metal_k_scales, ane_k_scales, false);
            let v_dequant_diff = max_dequant_diff(metal_values, ane_values, metal_v_scales, ane_v_scales, true);
            eprintln!("[gate6c_stream] layer {layer_idx} sparse KV max_abs_diff K={k_dequant_diff:.6} V={v_dequant_diff:.6}; raw code deltas K={k_max_code_delta} ({k_code_diff_count}/{} bytes) V={v_max_code_delta} ({v_code_diff_count}/{} bytes); scale max diff K={:.6} V={:.6}", metal_codes.len(), metal_values.len(), scale_max_diff(metal_k_scales, ane_k_scales), scale_max_diff(metal_v_scales, ane_v_scales));
            if layer_idx == 2 {
                let first_k = (0..16)
                    .map(|channel| metal_codes[logical_kv_code_index(layout, 0, 0, channel, false)])
                    .collect::<Vec<_>>();
                let imported_k = (0..16)
                    .map(|channel| ane_codes[logical_kv_code_index(layout, 0, 0, channel, false)])
                    .collect::<Vec<_>>();
                let first_v = (0..16)
                    .map(|channel| metal_values[logical_kv_code_index(layout, 0, 0, channel, true)])
                    .collect::<Vec<_>>();
                let imported_v = (0..16)
                    .map(|channel| ane_values[logical_kv_code_index(layout, 0, 0, channel, true)])
                    .collect::<Vec<_>>();
                eprintln!("[gate6c_stream] layer2 token0/head0 codes K metal={first_k:02x?} ANE={imported_k:02x?}; V metal={first_v:02x?} ANE={imported_v:02x?}");
            }
        }
        assert_eq!(metal_attention_layers, 11, "expected six global and five Metal attention layers");
        assert_eq!(ane_attention_layers, 11, "expected six global and five ANE attention layers");
        assert_eq!(compared_kv_layers + metal_paged_layers, metal_attention_layers);
        assert_eq!(compared_kv_layers + ane_paged_layers, ane_attention_layers);
        let mut max_short_conv_diff = 0.0f32;
        for (layer_idx, (metal_layer, ane_layer)) in metal_state.layers.iter().zip(&ane_state.layers).enumerate() {
            match (metal_layer, ane_layer) {
                (
                    crate::encodable_block::mixer::LayerStateSnapshot::ShortConv { conv_bytes: metal, .. },
                    crate::encodable_block::mixer::LayerStateSnapshot::ShortConv { conv_bytes: ane, .. },
                ) => {
                    assert_eq!(metal.len(), ane.len(), "short-conv state size mismatch at layer {layer_idx}");
                    let max_diff = metal
                        .chunks_exact(2)
                        .zip(ane.chunks_exact(2))
                        .map(|(a, b)| {
                            let a = bf16::from_le_bytes([a[0], a[1]]).to_f32();
                            let b = bf16::from_le_bytes([b[0], b[1]]).to_f32();
                            (a - b).abs()
                        })
                        .fold(0.0f32, f32::max);
                    eprintln!("[gate6c_stream] layer {layer_idx} short-conv max_abs_diff={max_diff:.6}");
                    max_short_conv_diff = max_short_conv_diff.max(max_diff);
                },
                (
                    crate::encodable_block::mixer::LayerStateSnapshot::Attention { context_length: ml, rope_position: mr, .. },
                    crate::encodable_block::mixer::LayerStateSnapshot::Attention { context_length: al, rope_position: ar, .. },
                ) => {
                    assert_eq!((ml, mr), (al, ar), "attention offset mismatch at layer {layer_idx}");
                    eprintln!("[gate6c_stream] layer {layer_idx} attention positions={ml}, rope_position={mr}");
                },
                _ => panic!("mixer type mismatch at layer {layer_idx}"),
            }
        }
        eprintln!("[gate6c_stream] max short-conv state abs diff={max_short_conv_diff:.6} (diagnostic; ANE FP16 path drifts from Metal prefill)");
        assert!(matched >= 14, "ANE/Metal greedy decode matched only {matched}/16 tokens");

        // Compare prefill logits directly. Greedy token sequences can diverge after a tiny
        // logit perturbation, so this checks numerical parity independently of argmax ties.
        let prompt_u32 = prompt.iter().map(|&id| id as u32).collect::<Vec<_>>();
        let seq = prompt.len() as u32;
        let context = metal.engine().context();
        let mut metal_state = metal.decoder().create_empty_state(Some(256), context.as_ref()).expect("create Metal decoder state");
        metal_state.prepare(0, seq).expect("prepare Metal decoder state");
        let mut metal_cb = context.create_command_buffer(Some("gate6c_stream_metal_logits"), None).expect("Metal logits command buffer");
        let metal_ids = metal_cb.allocate_constant_from_slice(&prompt_u32).expect("Metal prompt IDs");
        let batch_dim = crate::encodable_block::batch_topology::BatchTopology::flat(seq);
        let metal_pass = metal
            .decoder()
            .begin(&metal_ids, &batch_dim, Some((seq - 1..seq).into()), &mut metal_cb)
            .expect("Metal decoder begin");
        let metal_logits = metal
            .decoder()
            .finish(metal_pass, &batch_dim, &mut metal_state, &mut metal_cb)
            .expect("Metal decoder finish")
            .logits
            .expect("Metal logits");
        drop(metal_ids);
        metal_cb.end_encoding().submit().wait_until_completed().await.expect("wait Metal logits");
        let metal_logits = context.copyout::<bf16>(metal_logits.page()).await.expect("copy Metal logits");

        let ane_output = binding
            .prefill_tokens(&prompt_u32, Some(engine.governor().arbiter()))
            .expect("direct ANE prefill for logit parity");
        let last_hidden = ane_output.final_hidden[(seq as usize - 1) * binding.model_dim..seq as usize * binding.model_dim]
            .iter()
            .map(|&value| bf16::from_f32(value))
            .collect::<Vec<_>>();
        let mut ane_cb = context.create_command_buffer(Some("gate6c_stream_ane_logits"), None).expect("ANE logits command buffer");
        let ane_hidden = ane_cb.allocate_constant_from_slice(&last_hidden).expect("ANE final hidden");
        let ane_logits = ane
            .decoder()
            .readout_ane_prefill_hidden(&ane_hidden, &mut ane_cb)
            .expect("ANE readout");
        drop(ane_hidden);
        ane_cb.end_encoding().submit().wait_until_completed().await.expect("wait ANE logits");
        let ane_logits = context.copyout::<bf16>(ane_logits.page()).await.expect("copy ANE logits");
        let metal_logits = metal_logits.iter().map(|value| value.to_f32()).collect::<Vec<_>>();
        let ane_logits = ane_logits.iter().map(|value| value.to_f32()).collect::<Vec<_>>();
        let logit_cosine = cosine_similarity(&metal_logits, &ane_logits);
        eprintln!("[gate6c_stream] prefill logit cosine={logit_cosine:.6}; exact decode token match={matched}/16");
        assert!(logit_cosine >= 0.995, "ANE/Metal prefill logit cosine too low: {logit_cosine:.6}");
    });
}

/// Default prompt lengths for [`gate9_ane_long_prompt_parity_and_timing`]; `UZU_GATE9_LENS` (comma-separated)
/// overrides them.
const ANE_LONG_DEFAULT_LENS: [usize; 5] = [4096, 6144, 8192, 12288, 16384];

/// Parses `UZU_GATE9_LENS`; unset, blank or unparsable values give the defaults.
fn ane_long_lens(raw: Option<&str>) -> Vec<usize> {
    let parsed = raw
        .map(|raw| raw.split(',').map(|part| part.trim().parse::<usize>()).collect::<Result<Vec<_>, _>>())
        .and_then(Result::ok)
        .filter(|lens| !lens.is_empty() && lens.iter().all(|&len| len >= 64));
    parsed.unwrap_or_else(|| ANE_LONG_DEFAULT_LENS.to_vec())
}

#[uzu_test]
fn ane_long_lens_parsing() {
    assert_eq!(ane_long_lens(None), ANE_LONG_DEFAULT_LENS);
    assert_eq!(ane_long_lens(Some("")), ANE_LONG_DEFAULT_LENS);
    assert_eq!(ane_long_lens(Some("6144, 16384")), [6144, 16384]);
    assert_eq!(ane_long_lens(Some("4096,8192,")), ANE_LONG_DEFAULT_LENS, "trailing comma");
    assert_eq!(ane_long_lens(Some("8192,x")), ANE_LONG_DEFAULT_LENS);
    assert_eq!(ane_long_lens(Some("32")), ANE_LONG_DEFAULT_LENS, "below the ANE minimum batch");
}

/// ANE prefill above the default 4096-token cap: the prompt's K/V is imported into Metal in several 4096-token
/// ranges (`ane_import_ranges`), a path the other gates never reach. For each length the live stream (ANE prefill,
/// Metal decode) must emit the same first greedy token as pure Metal and at least 14 of 16 (as `gate6c_live_stream`),
/// and the time to first token of both is reported so the cap can be chosen from data. Both models are warmed up
/// first so pipeline and ANE template compiles do not land in the first measured length.
/// Named `gate9` (not `gate6*`) so the `real-weights` step's `gate6` filter, which runs at the default cap, does not
/// select it; `verify-m4.sh --only ane-long` runs it with the cap raised.
///
/// Opt-in: it runs only when `UZU_ANE_PREFILL_MAX_TOKENS` is at least the longest length (default lengths
/// 4096, 6144, 8192, 12288, 16384; `UZU_GATE9_LENS` overrides), otherwise it prints why and passes. Example:
/// `UZU_ANE_PREFILL_MAX_TOKENS=16384 cargo test -p uzu-engine --features ane --lib -- gate9 --test-threads=1 --nocapture`
#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn gate9_ane_long_prompt_parity_and_timing() {
    let lens = ane_long_lens(std::env::var("UZU_GATE9_LENS").ok().as_deref());
    let longest = *lens.iter().max().expect("at least one length");
    let cap = crate::backends::ane::prefill_max_tokens() as usize;
    if cap < longest {
        eprintln!(
            "[gate9] skipped: UZU_ANE_PREFILL_MAX_TOKENS is {cap}, below the longest length {longest}; \
             set it to at least {longest} to run this gate"
        );
        return;
    }
    // Assert ANE use regardless of a developer-exported UZU_SIDECAR_ROUTING.
    crate::engine::sidecar_routing::set_sidecar_routing_mode(
        crate::engine::sidecar_routing::SidecarRoutingMode::Static,
    );
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !Path::new(LFM3_MANIFEST).exists() {
        skip_or_fail("gate9", "LFM3 manifest not present");
        return;
    }
    assert!(crate::backends::ane::is_available(), "gate9 requires the Apple Neural Engine");

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        use crate::engine::language_model::{
            LanguageModel,
            stream::{LanguageModelInput, LanguageModelStreamOptions},
        };

        /// Greedy-decodes 16 tokens; returns them and the seconds until the first one (prefill + one step).
        async fn generate_16(
            model: &LanguageModel<Metal>,
            prompt: &[u64],
        ) -> (Vec<u64>, f64) {
            let options = LanguageModelStreamOptions {
                sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
                timestamps: None,
                grammar: None,
                max_thinking_tokens: None,
                anchor_c0_tokens: None,
            };
            let context_length = prompt.len() as u32 + 64;
            let mut state = model.create_empty_state(Some(context_length), 42).expect("create stream state");
            let started = Instant::now();
            let mut stream =
                model.stream(&[LanguageModelInput::Tokens(prompt)], &mut state, options).expect("create stream");
            let mut tokens = Vec::with_capacity(16);
            let mut first_token_seconds = 0.0;
            for i in 0..16 {
                match stream.generate().await.expect("generate token") {
                    Some(token) => tokens.push(token),
                    None => break,
                }
                if i == 0 {
                    first_token_seconds = started.elapsed().as_secs_f64();
                }
            }
            stream.close().await.expect("close stream");
            (tokens, first_token_seconds)
        }

        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let metal = engine
            .load_language_model_with_options(Path::new(LFM3_MANIFEST), None, false)
            .await
            .expect("load pure-Metal LFM3");
        let ane = engine
            .load_language_model_with_options(Path::new(LFM3_MANIFEST), None, true)
            .await
            .expect("load LFM3 with ANE enabled");
        let binding = ane
            .ane_lfm3_binding()
            .expect(
                "ANE binding not attached: the LFM3 checkpoint could not be loaded for the ANE; the \
                 '[ane] ... falling back to Metal' line above says why",
            )
            .clone();

        // Varied code so attention has real work (no single repeated line); deterministic.
        let text = (0..longest / 8)
            .map(|i| {
                format!(
                    "fn step_{i}(state: &mut [u32], k: usize) -> u32 {{ let v = state[k % {m}] ^ {x}; state[k % {m}] = v.rotate_left({r}); v }}\n",
                    m = 7 + i % 13,
                    x = i.wrapping_mul(2_654_435_761) % 1_000_003,
                    r = i % 31 + 1,
                )
            })
            .collect::<String>();
        let encoded = ane.tokenizer().encode(text, false).expect("encode gate9 prompt");
        let ids = encoded.get_ids();
        assert!(ids.len() >= longest, "prompt text gives {} tokens, need {longest}", ids.len());

        // Warm-up (not measured): Metal pipelines and every ANE bucket template compile here.
        let warmup = ids[..256].iter().map(|&id| id as u64).collect::<Vec<_>>();
        let _ = generate_16(&metal, &warmup).await;
        let _ = generate_16(&ane, &warmup).await;

        let mut failures = Vec::new();
        for &len in &lens {
            let prompt = ids[..len].iter().map(|&id| id as u64).collect::<Vec<_>>();
            let (metal_tokens, metal_seconds) = generate_16(&metal, &prompt).await;
            let before = binding.prefill_count();
            let (ane_tokens, ane_seconds) = generate_16(&ane, &prompt).await;
            let ane_used = binding.prefill_count() == before + 1;
            let matched = metal_tokens.iter().zip(&ane_tokens).filter(|(a, b)| a == b).count();
            let first_match = metal_tokens.first() == ane_tokens.first();
            eprintln!(
                "[gate9] len={len} ane_used={ane_used} match={matched}/16 first_token_match={first_match} \
                 metal_ttft={metal_seconds:.2}s ({:.0} tok/s) ane_ttft={ane_seconds:.2}s ({:.0} tok/s) \
                 ane/metal time={:.1}x",
                len as f64 / metal_seconds,
                len as f64 / ane_seconds,
                ane_seconds / metal_seconds,
            );
            if !ane_used {
                failures.push(format!("len={len}: ANE prefill did not run (fell back to Metal)"));
            } else if metal_tokens.len() != 16 || ane_tokens.len() != 16 {
                failures.push(format!("len={len}: short output metal={} ane={}", metal_tokens.len(), ane_tokens.len()));
            } else if !first_match || matched < 14 {
                failures.push(format!(
                    "len={len}: greedy match {matched}/16\n  metal={metal_tokens:?}\n  ane={ane_tokens:?}"
                ));
            }
        }
        assert!(failures.is_empty(), "gate9 failures:\n{}", failures.join("\n"));
    });
}

/// Battery rule of `auto` sidecar routing on real weights, through the real routing call site: with the coder idle,
/// an eligible prompt at or above the battery minimum goes to the ANE only while the Mac is on battery; shorter
/// prompts, AC power, or the rule switched off keep today's Metal routing; an active coder still uses the ANE.
/// Checks against whatever power source the machine is on now (never skips); run once unplugged and once plugged in.
#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn gate6e_battery_routing_follows_power_source() {
    use crate::engine::{power_source, sidecar_routing as routing};
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !Path::new(LFM3_MANIFEST).exists() {
        skip_or_fail("gate6e_battery_routing", "LFM3 manifest not present");
        return;
    }
    assert!(crate::backends::ane::is_available(), "gate6e requires the Apple Neural Engine");
    let source = power_source::current_power_source();
    assert_ne!(source, power_source::PowerSource::Unknown, "could not read the power source");
    let on_battery = source.is_battery();
    eprintln!("[gate6e] power source: {source:?}");

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        use crate::engine::language_model::stream::{LanguageModelInput, LanguageModelStreamOptions};
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let lfm3 = engine
            .load_language_model_with_options(Path::new(LFM3_MANIFEST), None, true)
            .await
            .expect("load LFM3 with ANE enabled");
        let binding = lfm3.ane_lfm3_binding().expect("ANE binding should be attached").clone();
        let text = (0..600)
            .map(|i| format!("fn route_{i}(x: u64) -> u64 {{ x.rotate_left({}) ^ {} }}\n", i % 31 + 1, i * 7919))
            .collect::<String>();
        let ids = lfm3.tokenizer().encode(text, false).expect("encode").get_ids().to_vec();
        // The rule's minimum for this test: the default, or the ANE window if someone lowered it below that.
        let min = routing::BATTERY_MIN_TOKENS_DEFAULT.min(crate::backends::ane::prefill_max_tokens() as usize);
        assert!(ids.len() >= min, "prompt gives {} tokens, need {min}", ids.len());
        assert!(min / 2 >= crate::backends::ane::ANE_PREFILL_MIN_BATCH as usize, "ANE window too small for gate6e");

        // Runs one 2-token generation and reports whether the ANE prefill ran.
        let used_ane = async |len: usize| -> bool {
            let prompt = ids[..len].iter().map(|&id| id as u64).collect::<Vec<_>>();
            let options = LanguageModelStreamOptions {
                sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
                timestamps: None,
                grammar: None,
                max_thinking_tokens: None,
                anchor_c0_tokens: None,
            };
            let mut state = lfm3.create_empty_state(Some(len as u32 + 16), 42).expect("state");
            let before = binding.prefill_count();
            let mut stream = lfm3.stream(&[LanguageModelInput::Tokens(&prompt)], &mut state, options).expect("stream");
            for _ in 0..2 {
                assert!(stream.generate().await.expect("generate").is_some());
            }
            stream.close().await.expect("close");
            binding.prefill_count() == before + 1
        };

        // Restores the process-wide routing state on every exit, including a panic part-way.
        struct RestoreRouting(routing::SidecarRoutingMode);
        impl Drop for RestoreRouting {
            fn drop(&mut self) {
                routing::set_battery_routing(None);
                routing::set_sidecar_routing_mode(self.0);
            }
        }
        let _restore = RestoreRouting(routing::sidecar_routing_mode());
        routing::set_sidecar_routing_mode(routing::SidecarRoutingMode::Auto);
        let rule_on = routing::BatteryRouting {
            enabled: true,
            min_tokens: min,
        };
        routing::set_battery_routing(Some(rule_on));
        let long = used_ane(min).await;
        let short = used_ane(min / 2).await;
        routing::set_battery_routing(Some(routing::BatteryRouting {
            enabled: false,
            ..rule_on
        }));
        let rule_off = used_ane(min).await;
        routing::set_battery_routing(Some(rule_on));
        let coder_busy = {
            let _coder = engine.governor().arbiter().acquire_coder();
            used_ane(min / 2).await
        };
        drop(_restore);

        eprintln!(
            "[gate6e] on_battery={on_battery}: {min} tokens ane={long}, {} tokens ane={short}, rule off ane={rule_off}, coder busy ane={coder_busy}",
            min / 2
        );
        assert_eq!(long, on_battery, "{min}-token prompt, coder idle, rule on: ANE only on battery");
        assert!(!short, "a prompt below the battery minimum stays on Metal");
        assert!(!rule_off, "with the rule off, an idle coder keeps Metal routing");
        assert!(coder_busy, "an active coder still routes to the ANE");
    });
}

#[cfg(all(feature = "ane", target_os = "macos"))]
#[uzu_test]
fn gate6c_concurrent_4k_ane_prefill_and_qwen4_tg128() {
    // Assert ANE use regardless of a developer-exported UZU_SIDECAR_ROUTING.
    crate::engine::sidecar_routing::set_sidecar_routing_mode(
        crate::engine::sidecar_routing::SidecarRoutingMode::Static,
    );
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !have_local_ollama_models() {
        skip_or_fail("gate6c_concurrent", "Qwen4 or LFM3 manifest missing");
        return;
    }

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
        let lfm3 = engine
            .load_language_model_with_options(Path::new(LFM3_MANIFEST), None, true)
            .await
            .expect("load LFM3 with ANE");
        assert!(lfm3.has_ane_lfm3());
        let ane_binding = lfm3.ane_lfm3_binding().expect("ane binding").clone();

        let qwen4 = if Path::new(QWEN4_DFLASH2_MANIFEST).exists() {
            engine
                .load_language_model_with_drafter(Path::new(QWEN4_MANIFEST), Some(Path::new(QWEN4_DFLASH2_MANIFEST)))
                .await
                .expect("load Qwen4+DFlash2")
        } else {
            engine.load_language_model(Path::new(QWEN4_MANIFEST)).await.expect("load Qwen4")
        };

        let q4_prompt: Vec<u64> = qwen4
            .tokenizer()
            .encode(
                "<|im_start|>user\nImplement `pub fn binary_search(nums: &[i32], target: i32) -> Option<usize>` in Rust.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n```rust\n",
                false,
            )
            .unwrap()
            .get_ids()
            .iter()
            .map(|&id| id as u64)
            .collect();

        let mut lfm_ids: Vec<u32> = lfm3
            .tokenizer()
            .encode("fn tool_dump_entry(x: usize) -> usize { x * 2 + 1 }\n", false)
            .unwrap()
            .get_ids()
            .to_vec();
        while lfm_ids.len() < 4096 {
            let remain = 4096 - lfm_ids.len();
            let take = remain.min(lfm_ids.len());
            let ext: Vec<u32> = lfm_ids[..take].to_vec();
            lfm_ids.extend(ext);
        }

        let run_qwen4_tg128 = async || -> f64 {
            let mut state = qwen4.create_empty_state(Some(512), 42).expect("q4 state");
            let opts = crate::engine::language_model::stream::LanguageModelStreamOptions {
                sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
                timestamps: None,
                grammar: None,
                max_thinking_tokens: None,
            anchor_c0_tokens: None,
            };
            let _coder_guard = engine.governor().arbiter().acquire_coder();
            let mut stream = qwen4
                .stream(&[crate::engine::language_model::stream::LanguageModelInput::Tokens(&q4_prompt)], &mut state, opts)
                .expect("q4 stream");
            assert!(stream.generate().await.expect("first tok").is_some());
            let t0 = Instant::now();
            let mut n = 0usize;
            for _ in 0..128 {
                if stream.generate().await.expect("gen").is_none() {
                    break;
                }
                n += 1;
            }
            let dt = t0.elapsed().as_secs_f64();
            stream.close().await.expect("close");
            n as f64 / dt
        };

        // Warm both paths before measuring so Metal/ANE clock ramp-up does not bias either sample.
        let arbiter_bg = engine.governor().arbiter().clone();
        let run_concurrent = async || {
            let arbiter_bg = arbiter_bg.clone();
            let ane_binding = ane_binding.clone();
            let lfm_ids = lfm_ids.clone();
            let ane_handle = std::thread::spawn(move || {
                let t0 = Instant::now();
                let out = ane_binding
                    .prefill_tokens(&lfm_ids, Some(&arbiter_bg))
                    .expect("concurrent LFM3 4K ANE prefill");
                (out.tokens_processed, t0.elapsed().as_secs_f64(), out.compiler_invocations)
            });
            let qwen_tok_s = run_qwen4_tg128().await;
            let (ane_toks, ane_sec, compiles) = ane_handle.join().expect("join ANE thread");
            (qwen_tok_s, ane_toks, ane_sec, compiles)
        };

        let _ = run_qwen4_tg128().await;
        let _ = run_concurrent().await;

        // Alternate steady-state measurements to avoid ordering/ramp-up bias.
        let solo1 = run_qwen4_tg128().await;
        let (conc1, ane_toks1, ane_sec1, compiles1) = run_concurrent().await;
        let (conc2, ane_toks2, ane_sec2, compiles2) = run_concurrent().await;
        let solo2 = run_qwen4_tg128().await;
        let solo_tok_s = (solo1 + solo2) / 2.0;
        let conc_tok_s = (conc1 + conc2) / 2.0;
        let ane_toks = ane_toks1 + ane_toks2;
        let ane_sec = ane_sec1 + ane_sec2;
        let compiles = compiles1 + compiles2;

        let slowdown_pct = ((solo_tok_s - conc_tok_s) / solo_tok_s) * 100.0;
        let wired_gib = engine.current_memory_usage().unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "[gate6c_concurrent] qwen4_solo={solo_tok_s:.2} tok/s (samples={solo1:.2},{solo2:.2}) qwen4_concurrent={conc_tok_s:.2} tok/s (samples={conc1:.2},{conc2:.2}, drop={slowdown_pct:.1}%), lfm3_4k_ane={ane_toks} toks in {ane_sec:.2}s ({:.1} tok/s prefill, compiles={compiles}), wired={wired_gib:.2} GiB",
            ane_toks as f64 / ane_sec
        );
        assert_eq!(engine.governor().arbiter().active_ane_sidecar_count(), 0);
        assert!(wired_gib < 38.5, "exceeded 38.5 GiB wired cap: {wired_gib:.2}");
        let force_drop = std::env::var("UZU_GATE6C_REQUIRE_DROP").is_ok_and(|value| value.trim() == "1");
        if !gate6c_drop_asserted(force_drop, detect_on_ac_power()) {
            eprintln!(
                "[gate6c_concurrent] drop {slowdown_pct:.1}% not asserted on battery power (UZU_GATE6C_REQUIRE_DROP=1 forces it)"
            );
            return;
        }
        assert!(
            conc_tok_s >= solo_tok_s * 0.90,
            "Qwen4 concurrent drop {slowdown_pct:.1}% exceeded < 10% Gate 6C limit ({solo_tok_s:.2} -> {conc_tok_s:.2})"
        );
    });
}

/// Restores the process-global prompt-restore-point switch when dropped.
struct PromptRestorePointRestore(bool);

impl Drop for PromptRestorePointRestore {
    fn drop(&mut self) {
        crate::engine::restore_point_config::set_prompt_restore_point(self.0);
    }
}

/// Runs one coordinator-backed turn (`prompt`, then `decode` greedy tokens) and returns nothing; the checkpoints
/// it captured stay in `coordinator`.
async fn gate5_restore_point_turn(
    model: &crate::engine::language_model::LanguageModel<Metal>,
    state: &mut crate::engine::language_model::state::LanguageModelState<Metal>,
    coordinator: &mut crate::engine::radix_cache::HybridPrefixCoordinator<Metal>,
    prompt: &[u64],
    decode: usize,
) {
    let mut options = model.default_stream_options();
    options.sampling_method = crate::encodable_block::sampling::SamplingMethod::GREEDY;
    let mut stream = model
        .stream_with_prefix_coordinator(
            &[crate::engine::language_model::stream::LanguageModelInput::Tokens(prompt)],
            state,
            coordinator,
            options,
        )
        .expect("restore-point turn stream");
    for _ in 0..decode {
        if stream.generate().await.expect("restore-point turn decode").is_none() {
            break;
        }
    }
    stream.close().await.expect("restore-point turn close");
}

/// `UZU_PROMPT_RESTORE_POINT`: a prefill of at least `anchor_c0_tokens` tokens captures a checkpoint at
/// `prompt_len - 4`, so a retry whose history matches the prompt but not the reply restores exactly there. With the
/// flag off the same flow restores at no checkpoint inside the prompt. To be run on hardware that can run the Metal
/// kernels: `cargo test -p uzu-engine --features ane --lib gate5_prompt_restore_point`.
#[uzu_test]
fn gate5_prompt_restore_point_two_turn_retry() {
    if !Path::new(LFM3_MANIFEST).exists() {
        skip_or_fail("gate5_restore_point", "local LFM3 Ollama manifest not present");
        return;
    }
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = PromptRestorePointRestore(crate::engine::restore_point_config::prompt_restore_point_enabled());

    use crate::engine::radix_cache::{CheckpointPolicy, HybridPrefixCoordinator, TieredCheckpointConfig};

    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    runtime.block_on(async {
        let engine = crate::engine::Engine::<Metal>::new().await.expect("create shared Metal engine");
        let model = engine.load_language_model(Path::new(LFM3_MANIFEST)).await.expect("load LFM3");
        let policy = CheckpointPolicy::default();
        let prompt_len = policy.anchor_c0_tokens + 96;
        let prompt: Vec<u64> = (0..prompt_len as u64).map(|i| 1_000 + (i * 7) % 3_000).collect();
        // Same history, different assistant reply, then a new user turn.
        let mut retry = prompt.clone();
        retry.extend((0..48u64).map(|i| 9_000 + i));
        retry.extend((0..32u64).map(|i| 5_000 + i));

        for (enabled, label) in [(true, "on"), (false, "off")] {
            crate::engine::restore_point_config::set_prompt_restore_point(enabled);
            let mut state = model.create_empty_state(Some(8_192), 42).expect("state");
            let mut coordinator = HybridPrefixCoordinator::<Metal>::from_transformer_state(
                state.transformer_state(),
                policy,
                TieredCheckpointConfig::default(),
                engine.governor().clone(),
                engine.context(),
            )
            .expect("build HybridPrefixCoordinator");

            gate5_restore_point_turn(&model, &mut state, &mut coordinator, &prompt, 4).await;
            let plan = coordinator
                .rewind_or_match(&retry, state.transformer_state_mut(), true, engine.context())
                .expect("rewind_or_match on the retry");
            eprintln!(
                "[gate5_restore_point] flag {label}: matched {} restored checkpoint at {} (prompt {prompt_len})",
                plan.matched_tokens, plan.restored_checkpoint_len
            );
            if enabled {
                assert_eq!(plan.restored_checkpoint_len, prompt_len - 4, "restore point should serve the retry");
            } else {
                assert!(
                    plan.restored_checkpoint_len < prompt_len - 4,
                    "flag off must not capture a restore point (restored at {})",
                    plan.restored_checkpoint_len
                );
            }
        }
    });
}

/// Headline numbers of one [`gate10_measure`] run, for cross-run summary lines.
#[derive(Clone, Copy, Default)]
struct Gate10Metrics {
    tok_s: f64,
    gpu_idle_ms: Option<f64>,
    ple_wall_ms_per_pass: Option<f64>,
    ple_mmap_reads_per_pass: Option<f64>,
    ple_unique_per_pass: Option<f64>,
}

/// Decodes `timed_tokens` tokens after `warmup_tokens` with an in-process timestamp collector, then prints one
/// `[gate10]` line per span name (digits in names are folded to `#`): count, total ms, mean ms per pass and per token.
/// Measurement only: the only assertions are sanity checks.
async fn gate10_measure(
    label: &str,
    model: &crate::engine::language_model::LanguageModel<Metal>,
    prompt_ids: &[u64],
    warmup_tokens: usize,
    timed_tokens: usize,
    clear_before_timing: bool,
) -> (Vec<u64>, Gate10Metrics) {
    use crate::{
        backends::common::{TimestampSource, TimestampSpan},
        utils::timestamps::TimestampSender,
    };

    let (tx, rx) = std::sync::mpsc::channel::<Box<[TimestampSpan]>>();
    let mut state = model.create_empty_state(Some(4096), 42).expect("gate10 state");
    let options = crate::engine::language_model::stream::LanguageModelStreamOptions {
        sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
        timestamps: Some(TimestampSender::from(tx)),
        grammar: None,
        max_thinking_tokens: None,
        anchor_c0_tokens: None,
    };
    let mut stream = model
        .stream(&[crate::engine::language_model::stream::LanguageModelInput::Tokens(prompt_ids)], &mut state, options)
        .expect("gate10 stream");

    let mut tokens: Vec<u64> = Vec::new();
    let mut generated = 0usize;
    while generated < warmup_tokens {
        match stream.generate().await.expect("gate10 warm-up token") {
            Some(token) => {
                generated += 1;
                tokens.push(token);
            },
            None => break,
        }
    }
    // Prefill and warm-up refill the PLE row caches, so a "cold" run empties them again right before timing.
    if clear_before_timing {
        model.decoder().clear_ple_row_caches();
    }
    // Sharded-PLE counters cover the timed region only (warm-up lookups are discarded).
    let _ = crate::encodable_block::embedding_table_disk::ple_lookup_stats_take();
    let t0 = Instant::now();
    let mut timed = 0usize;
    while timed < timed_tokens {
        match stream.generate().await.expect("gate10 token") {
            Some(token) => {
                timed += 1;
                tokens.push(token);
            },
            None => break,
        }
    }
    let t1 = Instant::now();
    let ple = crate::encodable_block::embedding_table_disk::ple_lookup_stats_take();
    let wall_ms = (t1 - t0).as_secs_f64() * 1e3;
    let _ = stream.close().await;

    // Only spans fully inside the timed region (warm-up and close-time spans are dropped).
    let spans: Vec<TimestampSpan> =
        rx.try_iter().flat_map(|batch| batch.into_vec()).filter(|s| s.start >= t0 && s.end <= t1).collect();
    assert!(timed > 0, "[gate10] {label}: no tokens generated");
    assert!(!spans.is_empty(), "[gate10] {label}: no timestamp spans recorded");

    let fold = |name: &str| -> String {
        let mut out = String::new();
        let mut in_digits = false;
        for c in name.chars() {
            if c.is_ascii_digit() {
                if !in_digits {
                    out.push('#');
                }
                in_digits = true;
            } else {
                in_digits = false;
                out.push(c);
            }
        }
        out
    };
    let mut agg: std::collections::BTreeMap<(bool, String), (usize, f64)> = Default::default();
    for s in &spans {
        let entry = agg.entry((s.source == TimestampSource::Gpu, fold(&s.name))).or_default();
        entry.0 += 1;
        entry.1 += (s.end - s.start).as_secs_f64() * 1e3;
    }
    let passes = agg.get(&(false, "encode layers".to_string())).map_or(0, |e| e.0).max(1);
    let mut metrics = Gate10Metrics {
        tok_s: timed as f64 / (wall_ms / 1e3),
        ..Default::default()
    };
    eprintln!(
        "[gate10] {label}: {timed} tokens in {wall_ms:.1} ms = {:.2} tok/s, ~{passes} forward passes (count of 'encode layers')",
        timed as f64 / (wall_ms / 1e3)
    );
    if ple.calls > 0 {
        let n = ple.calls as f64;
        let ms = |ns: u64| ns as f64 / 1e6 / n;
        metrics.ple_wall_ms_per_pass = Some(ms(ple.wall_ns));
        metrics.ple_mmap_reads_per_pass = Some(ple.mmap_reads as f64 / n);
        metrics.ple_unique_per_pass = Some(ple.unique as f64 / n);
        eprintln!(
            "[gate10] {label} ple (per pass, {} lookups): ids={:.1} unique={:.1} decoded_hits={:.1} packed_hits={:.1} \
             mmap_reads={:.1} fetch={:.3} ms dequant={:.3} ms (thread-summed) wall={:.3} ms",
            ple.calls,
            ple.ids as f64 / n,
            ple.unique as f64 / n,
            ple.decoded_hits as f64 / n,
            ple.packed_hits as f64 / n,
            ple.mmap_reads as f64 / n,
            ms(ple.fetch_ns),
            ms(ple.dequant_ns),
            ms(ple.wall_ns)
        );
    }
    for ((gpu, name), (count, total)) in &agg {
        eprintln!(
            "[gate10] {label} {} {name:?}: count={count} total={total:.2} ms mean/pass={:.3} ms per-token={:.3} ms",
            if *gpu {
                "GPU"
            } else {
                "CPU"
            },
            total / passes as f64,
            total / timed as f64
        );
    }

    // GPU busy = union of all GPU spans (command-buffer spans contain their debug groups).
    let mut gpu: Vec<(Instant, Instant)> =
        spans.iter().filter(|s| s.source == TimestampSource::Gpu).map(|s| (s.start, s.end)).collect();
    gpu.sort();
    let mut busy_ms = 0.0;
    let mut cursor: Option<(Instant, Instant)> = None;
    for (start, end) in gpu {
        cursor = match cursor {
            Some((cs, ce)) if start <= ce => Some((cs, ce.max(end))),
            Some((cs, ce)) => {
                busy_ms += (ce - cs).as_secs_f64() * 1e3;
                Some((start, end))
            },
            None => Some((start, end)),
        };
    }
    if let Some((cs, ce)) = cursor {
        busy_ms += (ce - cs).as_secs_f64() * 1e3;
    }
    if busy_ms > 0.0 {
        metrics.gpu_idle_ms = Some((wall_ms - busy_ms).max(0.0));
        eprintln!(
            "[gate10] {label}: GPU busy={busy_ms:.1} ms of wall={wall_ms:.1} ms; GPU idle ~= {:.1} ms ({:.1}%), {:.3} ms/token",
            (wall_ms - busy_ms).max(0.0),
            100.0 * (wall_ms - busy_ms).max(0.0) / wall_ms,
            (wall_ms - busy_ms).max(0.0) / timed as f64
        );
    } else {
        eprintln!("[gate10] {label}: no GPU spans recorded, GPU idle unavailable");
    }
    (tokens, metrics)
}

/// Restores the process-global PLE fast-lookup flag when dropped, also while unwinding from a failed assert.
struct PleFastLookupRestore(bool);

impl Drop for PleFastLookupRestore {
    fn drop(&mut self) {
        crate::engine::ple_lookup_config::set_ple_fast_lookup(self.0);
    }
}

/// Measurement-only: per-span CPU and GPU time of decode passes, to size "per-layer early submit" (committing the
/// forward in chunks of layers so the GPU starts while the CPU still encodes later layers). No timing asserts.
/// `cargo test -p uzu-engine --release --lib gate10_decode_pass_timing -- --nocapture`
#[uzu_test]
fn gate10_decode_pass_timing() {
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore_lookup = PromptLookupRestore(crate::engine::prompt_lookup_config::prompt_lookup_config());
    gate7_set_lookup(false);
    let _restore_ple = PleFastLookupRestore(crate::engine::ple_lookup_config::ple_fast_lookup_enabled());
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");

    if Path::new(QWEN4_MANIFEST).exists() && Path::new(QWEN4_DFLASH2_MANIFEST).exists() {
        runtime.block_on(async {
            let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
            let model = engine
                .load_language_model_with_drafter(Path::new(QWEN4_MANIFEST), Some(Path::new(QWEN4_DFLASH2_MANIFEST)))
                .await
                .expect("load Qwen4 + DFlash2");
            let prompt = format!(
                "<|im_start|>system\nYou are a precise coding assistant. Output only code.<|im_end|>\n<|im_start|>user\n\
                 Here is a Rust file:\n\n```rust\n{GATE7_SOURCE}\n```\n\nWrite a `#[cfg(test)] mod tests` block with new \
                 unit tests for this file. Output only the tests module.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n```rust\n"
            );
            let ids: Vec<u64> =
                model.tokenizer().encode(prompt.as_str(), false).expect("encode").get_ids().iter().map(|&id| id as u64).collect();
            // The in-process PLE row caches (packed + decoded) are emptied before each cold run, so the fast path's
            // parallel-miss path is actually exercised. The OS page cache cannot be dropped without sudo and stays
            // warm after the first run: "cold#1" may include first-touch file I/O for slow only (pages can already be
            // resident from an earlier process), and "cold#2" compares
            // in-process-cold, OS-warm. The two warm runs follow without clearing.
            eprintln!(
                "[gate10] note: OS page cache stays warm after the first run (cannot drop it without sudo); slow cold#1 \
                 may include first-touch file I/O, cold#2 pair compares in-process-cold, OS-warm"
            );
            // ADR-021: with UZU_PLE_PREWARM on, a background thread reads the PLE shards in after load; its
            // `[ple-prewarm] warmed ...` line shows whether that finished before slow cold#1. Compare after `sudo purge`.
            eprintln!(
                "[gate10] ple prewarm: {}",
                if crate::engine::ple_prewarm_config::ple_prewarm_enabled() { "on" } else { "off" }
            );
            let clear = || model.decoder().clear_ple_row_caches();
            let run = |label: &'static str, fast: bool, clear_first: bool| {
                if clear_first {
                    clear();
                }
                crate::engine::ple_lookup_config::set_ple_fast_lookup(fast);
                // Cold runs also clear after warm-up, right before timing.
                gate10_measure(label, &model, &ids, 32, 256, clear_first)
            };
            let (t_slow1, _) = run("qwen4+dflash2 slow cold#1", false, true).await;
            let (t_fast1, _) = run("qwen4+dflash2 fast cold#1", true, true).await;
            let (t_slow2, m_slow2) = run("qwen4+dflash2 slow cold#2", false, true).await;
            let (t_fast2, m_fast2) = run("qwen4+dflash2 fast cold#2", true, true).await;
            let (t_fast_w, m_fast_w) = run("qwen4+dflash2 fast warm", true, false).await;
            let (t_slow_w, m_slow_w) = run("qwen4+dflash2 slow warm", false, false).await;
            for (name, tokens) in [
                ("fast cold#1", &t_fast1),
                ("slow cold#2", &t_slow2),
                ("fast cold#2", &t_fast2),
                ("fast warm", &t_fast_w),
                ("slow warm", &t_slow_w),
            ] {
                assert_eq!(&t_slow1, tokens, "[gate10] qwen4+dflash2: {name} changed the generated tokens vs slow cold#1");
            }
            let fmt = |v: Option<f64>| v.map_or("n/a".to_string(), |x| format!("{x:.1}"));
            for (pair, fast, slow) in [("cold#2", m_fast2, m_slow2), ("warm", m_fast_w, m_slow_w)] {
                eprintln!(
                    "[gate10] summary {pair}: fast {:.2} vs slow {:.2} tok/s ({:+.1}%); GPU idle ms fast {} vs slow {}; ple wall ms/pass fast {} vs slow {}; mmap_reads/pass fast {} vs slow {}; unique/pass fast {} vs slow {}",
                    fast.tok_s,
                    slow.tok_s,
                    100.0 * (fast.tok_s / slow.tok_s - 1.0),
                    fmt(fast.gpu_idle_ms),
                    fmt(slow.gpu_idle_ms),
                    fmt(fast.ple_wall_ms_per_pass),
                    fmt(slow.ple_wall_ms_per_pass),
                    fmt(fast.ple_mmap_reads_per_pass),
                    fmt(slow.ple_mmap_reads_per_pass),
                    fmt(fast.ple_unique_per_pass),
                    fmt(slow.ple_unique_per_pass)
                );
            }
        });
    } else {
        skip_or_fail("gate10", "qwen4 base or dflash2 Ollama manifest not present");
    }

    if Path::new(LFM3_MANIFEST).exists() {
        runtime.block_on(async {
            let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
            let model = engine.load_language_model(Path::new(LFM3_MANIFEST)).await.expect("load LFM3");
            // ChatML prompt tokens recorded for the LFM3 parity test (35 tokens).
            let ids: Vec<u64> = vec![
                124894, 124899, 5922, 207, 22497, 267, 47300, 1446, 3570, 20459, 116773, 7946, 34, 331, 2251, 17, 9495,
                331, 2251, 72, 1492, 40238, 20, 415, 267, 8771, 2982, 6581, 22, 124900, 207, 124899, 63514, 207,
                124901,
            ];
            gate10_measure("lfm3", &model, &ids, 16, 128, false).await;
        });
    } else {
        skip_or_fail("gate10", "lfm3 Ollama manifest not present");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// gate11: CPU feasibility of an exact screened LM head (4-bit screen + Cauchy-Schwarz bound + exact rescoring).
// ---------------------------------------------------------------------------------------------------------------------

const GATE11_POSITIONS: usize = 128;
const GATE11_MAX_CHUNKS: usize = 8;
const FP4_GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The readout matrix as stored on disk, dequantized row by row on demand.
enum Gate11Head {
    Bf16 {
        bytes: Vec<u8>,
    },
    Mxfp8 {
        codes: Vec<u8>,
        scales: Vec<u8>,
        group: usize,
    },
}

struct Gate11Weights {
    label: &'static str,
    rows: usize,
    cols: usize,
    head: Gate11Head,
}

impl Gate11Weights {
    /// Bytes the exact kernel reads per vocabulary row.
    fn exact_bytes_per_row(&self) -> f64 {
        match &self.head {
            Gate11Head::Bf16 {
                ..
            } => 2.0 * self.cols as f64,
            Gate11Head::Mxfp8 {
                group,
                ..
            } => self.cols as f64 + (self.cols / group) as f64,
        }
    }

    fn row_f32(
        &self,
        row: usize,
        out: &mut [f32],
    ) {
        let cols = self.cols;
        match &self.head {
            Gate11Head::Bf16 {
                bytes,
            } => {
                let base = row * cols * 2;
                for (c, o) in out.iter_mut().enumerate() {
                    *o = bf16::from_le_bytes([bytes[base + 2 * c], bytes[base + 2 * c + 1]]).to_f32();
                }
            },
            Gate11Head::Mxfp8 {
                codes,
                scales,
                group,
            } => {
                let groups = cols / group;
                for (c, o) in out.iter_mut().enumerate() {
                    let scale = cpu_e8m0_to_f32(scales[row * groups + c / group]);
                    *o = cpu_e4m3_to_f32(codes[row * cols + c]) * scale;
                }
            },
        }
    }
}

fn gate11_read_tensor(
    header: &crate::safetensors_ollama::BlobHeader,
    key: &str,
) -> (Vec<usize>, String, Vec<u8>) {
    use std::os::unix::fs::FileExt;
    let meta = header.tensors.get(key).unwrap_or_else(|| panic!("missing tensor {key}"));
    let (offset, len) = header.range_from_shape(meta).expect("tensor range");
    let file = std::fs::File::open(&header.path).expect("open blob");
    let mut bytes = vec![0u8; len];
    file.read_exact_at(&mut bytes, offset).expect("read tensor");
    (meta.shape.clone(), meta.dtype.clone(), bytes)
}

fn gate11_load_head(
    manifest: &OllamaManifest,
    key: &str,
    label: &'static str,
) -> Gate11Weights {
    let header = manifest.read_blob_header(key).expect("read head blob header");
    let quant = header.metadata.get("quant_type").cloned();
    let (shape, dtype, bytes) = gate11_read_tensor(&header, key);
    assert_eq!(shape.len(), 2, "head {key} must be 2D");
    match (dtype.as_str(), quant.as_deref()) {
        ("BF16", None) => Gate11Weights {
            label,
            rows: shape[0],
            cols: shape[1],
            head: Gate11Head::Bf16 {
                bytes,
            },
        },
        ("U32", Some("mxfp8")) => {
            let group: usize = header.metadata.get("group_size").and_then(|s| s.parse().ok()).unwrap_or(32);
            let cols = shape[1] * 4;
            let (scale_shape, scale_dtype, scales) = gate11_read_tensor(&header, &format!("{key}.scale"));
            assert_eq!(scale_dtype, "U8", "mxfp8 head scales must be E8M0 bytes");
            assert_eq!(scale_shape, vec![shape[0], cols / group], "mxfp8 head scale shape");
            Gate11Weights {
                label,
                rows: shape[0],
                cols,
                head: Gate11Head::Mxfp8 {
                    codes: bytes,
                    scales,
                    group,
                },
            }
        },
        other => panic!("gate11: unsupported head format {other:?} for {key}"),
    }
}

/// Round-to-nearest-even onto the signed E2M1 grid (ties go to the even code, saturating at 6).
fn gate11_fp4_rne(v: f64) -> f64 {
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
    FP4_GRID[best].copysign(v)
}

/// Round-to-nearest-even onto the positive finite E4M3 values (`table[code]`, code 0..=126), saturating at 448.
fn gate11_e4m3_rne(
    v: f64,
    table: &[f64],
) -> f64 {
    let v = v.clamp(0.0, *table.last().unwrap());
    let hi = table.partition_point(|&t| t < v).min(table.len() - 1);
    let lo = hi.saturating_sub(1);
    let (dl, dh) = (v - table[lo], table[hi] - v);
    if dl < dh || (dl == dh && lo % 2 == 0) {
        table[lo]
    } else {
        table[hi]
    }
}

/// `sum_i a[i]*b[i]` for three vectors against one `x`, with independent lanes so the loop vectorizes.
fn gate11_dot3(
    w: &[f64],
    mx: &[f64],
    nv: &[f64],
    x: &[f64],
) -> (f64, f64, f64) {
    let mut a = [0.0f64; 4];
    let mut b = [0.0f64; 4];
    let mut c = [0.0f64; 4];
    for (((w, mx), nv), x) in
        w.as_chunks::<4>().0.iter().zip(mx.as_chunks::<4>().0).zip(nv.as_chunks::<4>().0).zip(x.as_chunks::<4>().0)
    {
        for i in 0..4 {
            a[i] += w[i] * x[i];
            b[i] += mx[i] * x[i];
            c[i] += nv[i] * x[i];
        }
    }
    (a.iter().sum(), b.iter().sum(), c.iter().sum())
}

fn gate11_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// Splits `0..count` into contiguous ranges, runs `f` on each in its own scoped thread, returns results in order.
fn gate11_par_ranges<T: Send>(
    count: usize,
    f: impl Fn(std::ops::Range<usize>) -> T + Sync,
) -> Vec<T> {
    let per = count.div_ceil(gate11_threads()).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..count)
            .step_by(per)
            .map(|start| {
                let f = &f;
                scope.spawn(move || f(start..(start + per).min(count)))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    })
}

fn gate11_par_map<T: Send>(
    count: usize,
    f: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    gate11_par_ranges(count, |range| range.map(&f).collect::<Vec<_>>()).into_iter().flatten().collect()
}

fn gate11_bf16(v: f64) -> bf16 {
    bf16::from_f32(v as f32)
}

fn gate11_pcts(values: &mut [usize]) -> (usize, usize, usize) {
    values.sort_unstable();
    let n = values.len();
    (values[n / 2], values[(n * 9 / 10).min(n - 1)], values[n - 1])
}

fn gate11_median_f64(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

/// Runs `ids` through the decoder in `positions`-sized prefill chunks and returns the final-normalized hidden rows of
/// the last chunk (the exact buffer the readout matmul consumes) plus the GPU logits for those rows.
async fn gate11_hidden_states(
    model: &crate::engine::language_model::LanguageModel<Metal>,
    ids: &[u32],
    hidden_dim: usize,
    vocab: usize,
    keep: Option<usize>,
) -> (usize, Vec<f32>, Vec<bf16>) {
    use crate::{
        backends::common::{CommandBufferExecutable, CommandBufferPending},
        encodable_block::batch_topology::BatchTopology,
    };
    let decoder = model.decoder();
    let ctx = model.engine().context();
    let capacity = decoder.transformer().prefill_chunk_capacity() as usize;
    let cap_rows = GATE11_POSITIONS.min(capacity);
    // `keep == None`: the first `chunks * cap_rows` prompt tokens, measuring the last chunk. `Some(k)`: every token,
    // measuring the last `k` positions (the final chunk has exactly `k` rows).
    let (ids, keep) = match keep {
        None => {
            let chunks = (ids.len() / cap_rows).clamp(1, GATE11_MAX_CHUNKS);
            assert!(ids.len() >= chunks * cap_rows, "gate11 prompt has only {} tokens, need {cap_rows}", ids.len());
            (&ids[..chunks * cap_rows], cap_rows)
        },
        Some(k) => {
            assert!(k >= 1 && k <= cap_rows && k <= ids.len(), "gate11: bad keep {k}");
            (ids, k)
        },
    };
    let lead = ids.len() - keep;
    let mut bounds: Vec<(usize, usize)> =
        (0..lead).step_by(cap_rows).map(|start| (start, (start + cap_rows).min(lead))).collect();
    bounds.push((lead, ids.len()));
    let pool = ctx.create_allocation_pool();
    let mut state = decoder.create_empty_state(Some((ids.len() + 64) as u32), ctx.as_ref()).expect("create state");
    let mut out_hidden = Vec::new();
    let mut out_logits = Vec::new();
    for (chunk, &(start, end)) in bounds.iter().enumerate() {
        let tokens = &ids[start..end];
        let rows = end - start;
        let last = chunk + 1 == bounds.len();
        state.prepare(start as u32, rows as u32).expect("prepare state");
        let mut cb = ctx.create_command_buffer(Some("gate11 prefill"), Some(pool.clone())).expect("command buffer");
        let mut token_ids = cb.allocate_constant_from_slice(tokens).expect("token ids");
        let batch = BatchTopology::flat(rows as u32);
        let output_range = last.then(|| (0..rows as u32).into());
        let mut pass = decoder.begin(&token_ids, &batch, output_range, &mut cb).expect("decoder begin");
        let mut pendings = Vec::new();
        if decoder.has_pre_ngram_steps() {
            pass = decoder.encode_pre_ngram(pass, &batch, &mut state, &mut cb).expect("encode pre n-gram");
            let next =
                ctx.create_command_buffer(Some("gate11 prefill (n-gram layers)"), Some(pool.clone())).expect("cb");
            drop(token_ids);
            pendings.push(std::mem::replace(&mut cb, next).end_encoding().submit());
            token_ids = cb.allocate_constant_from_slice(tokens).expect("token ids");
        }
        let ngram_read =
            decoder.has_ngram_embeddings().then(|| decoder.start_ngram_read(&mut state, tokens, None, None));
        let output = decoder.finish(pass, &batch, &mut state, &mut cb).expect("decoder finish");
        if let Some(read) = ngram_read {
            decoder.finish_ngram_read(&mut state, read).expect("finish n-gram read");
        }
        state.encode_accept(&batch, &(0..rows as u32).collect::<Vec<_>>(), &mut cb).expect("accept prefill chunk");
        let mut readbacks = None;
        if last {
            let hidden = output.final_hidden.as_ref().expect("final hidden");
            let logits = output.logits.as_ref().expect("logits");
            let hidden_bytes = rows * hidden_dim * std::mem::size_of::<bf16>();
            let logits_bytes = rows * vocab * std::mem::size_of::<bf16>();
            let mut hidden_out = ctx.create_buffer_gpu(hidden_bytes).expect("hidden readback");
            let mut logits_out = ctx.create_buffer_gpu(logits_bytes).expect("logits readback");
            cb.encode_copy(hidden.subrange(..hidden_bytes), &mut hidden_out);
            cb.encode_copy(logits.subrange(..logits_bytes), &mut logits_out);
            readbacks = Some((hidden_out, logits_out));
        }
        drop(output);
        drop(token_ids);
        pendings.push(cb.end_encoding().submit());
        for pending in pendings {
            pending.wait_until_completed().await.expect("wait gate11 prefill");
        }
        if let Some((hidden_out, logits_out)) = readbacks {
            out_hidden =
                ctx.copyout::<bf16>(&hidden_out).await.expect("copyout hidden").into_iter().map(bf16::to_f32).collect();
            out_logits = ctx.copyout::<bf16>(&logits_out).await.expect("copyout logits");
        }
    }
    (keep, out_hidden, out_logits)
}

#[derive(Default, Clone)]
struct Gate11Stat {
    exact_rule: usize,
    bf16_rule: usize,
}

/// Soundness-checked survivor counts for one (format, bound) pair at one position.
fn gate11_survivors(
    n: usize,
    label: &str,
    l: &dyn Fn(usize) -> f64,
    s: &dyn Fn(usize) -> f64,
    bound: &dyn Fn(usize) -> f64,
    vocab: usize,
    lmax_bf16: bf16,
    argmax_row: usize,
) -> Gate11Stat {
    let mut floor = f64::NEG_INFINITY;
    for r in 0..vocab {
        floor = floor.max(s(r) - bound(r));
    }
    let floor_bf16 = gate11_bf16(floor);
    let mut stat = Gate11Stat::default();
    for r in 0..vocab {
        let hi = s(r) + bound(r);
        let keep_exact = hi >= floor;
        let keep_bf16 = gate11_bf16(hi) >= floor_bf16;
        stat.exact_rule += keep_exact as usize;
        stat.bf16_rule += keep_bf16 as usize;
        let ties_max = gate11_bf16(l(r)) == lmax_bf16;
        assert!(
            keep_exact || r != argmax_row,
            "[gate11] UNSOUND ({label}, pos {n}): exact argmax row {r} pruned: l={} s={} B={} floor={floor}",
            l(r),
            s(r),
            bound(r)
        );
        assert!(
            keep_bf16 || !ties_max,
            "[gate11] UNSOUND bf16 rule ({label}, pos {n}): row {r} ties the bf16 max but is pruned: l={} s={} B={} \
             floor={floor}",
            l(r),
            s(r),
            bound(r)
        );
    }
    stat
}

fn gate11_report_model(
    name: &str,
    weights: &Gate11Weights,
    x: &[f32],
    positions: usize,
    gpu_logits: &[bf16],
) {
    let (vocab, hidden) = (weights.rows, weights.cols);
    assert_eq!(x.len(), positions * hidden);
    assert_eq!(gpu_logits.len(), positions * vocab, "{name}: GPU logits shape vs head rows");
    let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let x_norm: Vec<f64> =
        (0..positions).map(|n| x64[n * hidden..(n + 1) * hidden].iter().map(|v| v * v).sum::<f64>().sqrt()).collect();

    let started = Instant::now();
    // Pass 1: tensor amax for the NVFP4 global scale.
    let tensor_amax = gate11_par_ranges(vocab, |range| {
        let mut buf = vec![0f32; hidden];
        let mut amax = 0.0f32;
        for r in range {
            weights.row_f32(r, &mut buf);
            amax = buf.iter().fold(amax, |m, v| m.max(v.abs()));
        }
        amax as f64
    })
    .into_iter()
    .fold(0.0, f64::max);
    let global = tensor_amax / (6.0 * 448.0);
    let e4m3_table: Vec<f64> = (0u8..127).map(|c| cpu_e4m3_to_f32(c) as f64).collect();

    // Pass 2: per row quantize both screens, errors and all dot products. Row layout: l[N], s_mx[N], s_nv[N], e_mx, e_nv, |w|.
    // Extra per-row data: block (32 col) error norms per format, the same with the top-k outlier columns removed, and
    // the screen scores corrected to score the outlier columns exactly.
    const KS: [usize; 3] = [16, 64, 256];
    assert!(hidden % 32 == 0 && hidden >= 256, "gate11 needs H % 32 == 0");
    let nb = hidden / 32;
    let blk_off = 3 * positions + 3;
    let blkk_off = blk_off + 2 * nb;
    let sk_off = blkk_off + 6 * nb;
    let stride = sk_off + 6 * positions;
    let mut col_mean = vec![0f64; hidden];
    for n in 0..positions {
        for (c, m) in col_mean.iter_mut().enumerate() {
            *m += x64[n * hidden + c].abs() / positions as f64;
        }
    }
    let mut outl: Vec<usize> = (0..hidden).collect();
    outl.sort_by(|&a, &b| col_mean[b].total_cmp(&col_mean[a]).then(a.cmp(&b)));
    outl.truncate(KS[2]);
    let outl = &outl;
    let masks: Vec<Vec<bool>> = KS
        .iter()
        .map(|&k| {
            let mut m = vec![false; hidden];
            for &j in &outl[..k] {
                m[j] = true;
            }
            m
        })
        .collect();
    let block_norm = |v: &[f64], skip: Option<&[bool]>| -> Vec<f64> {
        (0..nb)
            .map(|b| {
                (b * 32..(b + 1) * 32).filter(|&c| !skip.is_some_and(|m| m[c])).map(|c| v[c] * v[c]).sum::<f64>().sqrt()
            })
            .collect()
    };
    let xb: Vec<Vec<f64>> = (0..positions).map(|n| block_norm(&x64[n * hidden..(n + 1) * hidden], None)).collect();
    let xbk: Vec<Vec<Vec<f64>>> = masks
        .iter()
        .map(|m| (0..positions).map(|n| block_norm(&x64[n * hidden..(n + 1) * hidden], Some(m))).collect())
        .collect();
    let x_frac: Vec<f64> = KS
        .iter()
        .map(|&k| {
            gate11_median_f64(
                &mut (0..positions)
                    .map(|n| {
                        let xs = &x64[n * hidden..(n + 1) * hidden];
                        outl[..k].iter().map(|&j| xs[j] * xs[j]).sum::<f64>() / xs.iter().map(|v| v * v).sum::<f64>()
                    })
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let mut table = vec![0f64; vocab * stride];
    let per_thread = vocab.div_ceil(gate11_threads()).max(1);
    let (x64_ref, table_ref) = (&x64, &e4m3_table);
    let (masks_ref, block_norm_ref) = (&masks, &block_norm);
    std::thread::scope(|scope| {
        for (t, slab) in table.chunks_mut(per_thread * stride).enumerate() {
            scope.spawn(move || {
                let (mut buf, mut w, mut mx, mut nv) =
                    (vec![0f32; hidden], vec![0f64; hidden], vec![0f64; hidden], vec![0f64; hidden]);
                let (x64, e4m3_table) = (x64_ref, table_ref);
                let (masks, block_norm) = (masks_ref, block_norm_ref);
                for (i, out) in slab.chunks_mut(stride).enumerate() {
                    let r = t * per_thread + i;
                    let buf = &mut buf;
                    let (w, mx, nv) = (&mut w, &mut mx, &mut nv);
                    weights.row_f32(r, buf);
                    for (d, &s) in w.iter_mut().zip(buf.iter()) {
                        *d = s as f64;
                    }
                    // MXFP4: E8M0 scale per 32, 2^ceil(log2(amax/6)).
                    for (wb, mb) in w.chunks(32).zip(mx.chunks_mut(32)) {
                        let amax = wb.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                        let scale = if amax == 0.0 {
                            1.0
                        } else {
                            2f64.powi(((amax / 6.0).log2().ceil() as i32).clamp(-127, 127))
                        };
                        for (d, &v) in mb.iter_mut().zip(wb) {
                            *d = gate11_fp4_rne(v / scale) * scale;
                        }
                    }
                    // NVFP4: E4M3 scale per 16 (relative to the per-tensor global scale), f32 global.
                    for (wb, nb) in w.chunks(16).zip(nv.chunks_mut(16)) {
                        let amax = wb.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                        let mut sq = gate11_e4m3_rne(amax / 6.0 / global, e4m3_table);
                        if sq == 0.0 {
                            sq = e4m3_table[1];
                        }
                        let scale = sq * global;
                        for (d, &v) in nb.iter_mut().zip(wb) {
                            *d = gate11_fp4_rne(v / scale) * scale;
                        }
                    }
                    let (mut e_mx, mut e_nv, mut wn) = (0.0f64, 0.0f64, 0.0f64);
                    for c in 0..hidden {
                        e_mx += (w[c] - mx[c]) * (w[c] - mx[c]);
                        e_nv += (w[c] - nv[c]) * (w[c] - nv[c]);
                        wn += w[c] * w[c];
                    }
                    for n in 0..positions {
                        let (l, smx, snv) = gate11_dot3(w, mx, nv, &x64[n * hidden..(n + 1) * hidden]);
                        out[n] = l;
                        out[positions + n] = smx;
                        out[2 * positions + n] = snv;
                    }
                    let dmx: Vec<f64> = w.iter().zip(mx.iter()).map(|(a, b)| a - b).collect();
                    let dnv: Vec<f64> = w.iter().zip(nv.iter()).map(|(a, b)| a - b).collect();
                    for (f, d) in [&dmx, &dnv].into_iter().enumerate() {
                        out[blk_off + f * nb..blk_off + (f + 1) * nb].copy_from_slice(&block_norm(d, None));
                        for (ki, &k) in KS.iter().enumerate() {
                            let o = blkk_off + (ki * 2 + f) * nb;
                            out[o..o + nb].copy_from_slice(&block_norm(d, Some(&masks[ki])));
                            for n in 0..positions {
                                let xs = &x64[n * hidden..(n + 1) * hidden];
                                let corr: f64 = outl[..k].iter().map(|&j| d[j] * xs[j]).sum();
                                out[sk_off + (ki * 2 + f) * positions + n] = out[(1 + f) * positions + n] + corr;
                            }
                        }
                    }
                    out[3 * positions] = e_mx.sqrt();
                    out[3 * positions + 1] = e_nv.sqrt();
                    out[3 * positions + 2] = wn.sqrt();
                }
            });
        }
    });
    eprintln!(
        "[gate11] {name}: head {} V={vocab} H={hidden}, quantized + {positions} x 3 dots in {:.1}s",
        weights.label,
        started.elapsed().as_secs_f64()
    );

    let e = |r: usize, f: usize| table[r * stride + 3 * positions + f];
    let l_at = |n: usize, r: usize| table[r * stride + n];
    let s_at = |n: usize, f: usize, r: usize| table[r * stride + (1 + f) * positions + n];
    let rel_err = |f: usize| {
        let (sum, count) = (0..vocab)
            .filter(|&r| e(r, 2) > 0.0)
            .fold((0.0f64, 0usize), |(sum, count), r| (sum + e(r, f) / e(r, 2), count + 1));
        sum / count as f64
    };
    let median_e = |f: usize| gate11_median_f64(&mut (0..vocab).map(|r| e(r, f)).collect::<Vec<_>>());

    // Exact argmax, gap, GPU agreement and bf16 tie statistics per position.
    struct Pos {
        argmax: usize,
        gap: f64,
        lmax_bf16: bf16,
        tie_rows: usize,
        gpu_match: bool,
        gpu_max_abs: f64,
    }
    let pos: Vec<Pos> = gate11_par_map(positions, |n| {
        let (mut a, mut best, mut second) = (0usize, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for r in 0..vocab {
            let v = l_at(n, r);
            if v > best {
                second = best;
                best = v;
                a = r;
            } else if v > second {
                second = v;
            }
        }
        let lmax_bf16 = gate11_bf16(best);
        let tie_rows = (0..vocab).filter(|&r| gate11_bf16(l_at(n, r)) == lmax_bf16).count();
        let g = &gpu_logits[n * vocab..(n + 1) * vocab];
        let gmax = g.iter().map(|v| v.to_f32()).fold(f32::NEG_INFINITY, f32::max);
        let gpu_arg = g.iter().position(|v| v.to_f32() == gmax).unwrap();
        let cpu_arg = (0..vocab).find(|&r| gate11_bf16(l_at(n, r)) == lmax_bf16).unwrap();
        let gpu_max_abs = (0..vocab).map(|r| (g[r].to_f32() as f64 - l_at(n, r)).abs()).fold(0.0f64, f64::max);
        Pos {
            argmax: a,
            gap: best - second,
            lmax_bf16,
            tie_rows,
            gpu_match: gpu_arg == cpu_arg,
            gpu_max_abs,
        }
    });
    let ties = pos.iter().filter(|p| p.tie_rows > 1).count();
    let gpu_matches = pos.iter().filter(|p| p.gpu_match).count();
    let gpu_max_abs = pos.iter().map(|p| p.gpu_max_abs).fold(0.0f64, f64::max);
    let median_gap = gate11_median_f64(&mut pos.iter().map(|p| p.gap).collect::<Vec<_>>());
    let median_xn = gate11_median_f64(&mut x_norm.clone());
    eprintln!(
        "[gate11] {name}: logit transform: none (translate config has logit_scale=None, logit_soft_cap=None); \
         median exact top1-top2 gap {median_gap:.4}, median |x| {median_xn:.3}; bf16 argmax ties (>1 row at max): \
         {ties}/{positions}; GPU bf16 argmax == CPU bf16 argmax (lowest index): {gpu_matches}/{positions}, max |gpu logit \
         - cpu f64 logit| = {gpu_max_abs:.4}"
    );
    // The CPU dequantisation and the sampled x must reproduce the GPU readout, or every number below is meaningless
    // (e.g. a wrong MXFP8 code order on Qwen4). Loose limits: f64 vs the kernel's f32/bf16 rounding, rare near-ties.
    assert!(
        gpu_max_abs < 1.0 && gpu_matches * 100 >= positions * 95,
        "[gate11] {name}: CPU head/x do not match the GPU readout (max |diff| {gpu_max_abs:.4}, argmax matches \
         {gpu_matches}/{positions})"
    );

    let full_bytes = vocab as f64 * weights.exact_bytes_per_row();
    eprintln!(
        "[gate11] {name}: fraction of |x|^2 held by the top-k columns (by mean |x_j|), median over positions: k=16 {:.3}, \
         k=64 {:.3}, k=256 {:.3}",
        x_frac[0], x_frac[1], x_frac[2]
    );
    // Bytes ratio (screen + p90 survivors + k exact columns) / full head, under a BF16 and an MXFP8 exact head.
    let dual = |screen_bytes: f64, survivors: f64, k: usize| {
        let ratio = |per_row: f64| {
            let per_weight = per_row / hidden as f64;
            (screen_bytes + survivors * per_row + k as f64 * vocab as f64 * per_weight) / (vocab as f64 * per_row)
        };
        (ratio(2.0 * hidden as f64), ratio(hidden as f64 + (hidden / 32) as f64))
    };
    // Mean bytes ratio per pass when a pass with more than T*V survivors falls back to screen + the full exact head.
    let fallback = |screen_bytes: f64, counts: &[usize], k: usize| -> String {
        let mut out = String::new();
        for t in [0.01f64, 0.05, 0.20] {
            let limit = t * vocab as f64;
            let fell_back = counts.iter().filter(|&&c| c as f64 > limit).count();
            let mean = |per_row: f64| {
                let per_weight = per_row / hidden as f64;
                let full = vocab as f64 * per_row;
                counts
                    .iter()
                    .map(|&c| {
                        if c as f64 > limit {
                            screen_bytes + full
                        } else {
                            screen_bytes + c as f64 * per_row + k as f64 * vocab as f64 * per_weight
                        }
                    })
                    .sum::<f64>()
                    / counts.len() as f64
                    / full
            };
            out += &format!(
                " T={:.0}%: bf16 {:.3} mxfp8 {:.3} (fallback {:.0}%);",
                t * 100.0,
                mean(2.0 * hidden as f64),
                mean(hidden as f64 + (hidden / 32) as f64),
                100.0 * fell_back as f64 / counts.len() as f64
            );
        }
        out
    };
    for (f, fmt) in ["MXFP4", "NVFP4"].into_iter().enumerate() {
        let screen_bytes = vocab as f64 * hidden as f64 / 2.0
            + if f == 0 {
                vocab as f64 * hidden as f64 / 32.0
            } else {
                vocab as f64 * hidden as f64 / 16.0
            };
        eprintln!(
            "[gate11] {name} {fmt}: mean e_r/|w_r| = {:.4}, median e_r = {:.5}, typical bound B = median e_r * median |x| \
             = {:.4}, screen bytes / full head bytes = {:.3}",
            rel_err(f),
            median_e(f),
            median_e(f) * median_xn,
            screen_bytes / full_bytes
        );
        for oracle in [false, true] {
            let stats: Vec<Gate11Stat> = gate11_par_map(positions, |n| {
                let slack = x_norm[n] * (1.0 + 1e-6);
                let bound = |r: usize| {
                    if oracle {
                        (l_at(n, r) - s_at(n, f, r)).abs() * (1.0 + 1e-9) + 1e-12
                    } else {
                        e(r, f) * slack
                    }
                };
                gate11_survivors(
                    n,
                    &format!(
                        "{name} {fmt} {}",
                        if oracle {
                            "oracle"
                        } else {
                            "bound"
                        }
                    ),
                    &|r| l_at(n, r),
                    &|r| s_at(n, f, r),
                    &bound,
                    vocab,
                    pos[n].lmax_bf16,
                    pos[n].argmax,
                )
            });
            for (rule, pick) in [("exact", true), ("bf16-rounded", false)] {
                let mut counts: Vec<usize> = stats
                    .iter()
                    .map(|s| {
                        if pick {
                            s.exact_rule
                        } else {
                            s.bf16_rule
                        }
                    })
                    .collect();
                let (median, p90, max) = gate11_pcts(&mut counts);
                let pct = |c: usize| 100.0 * c as f64 / vocab as f64;
                let ratio = (screen_bytes + p90 as f64 * weights.exact_bytes_per_row()) / full_bytes;
                eprintln!(
                    "[gate11] {name} {fmt} {:6} {rule:12}: survivors median {median} ({:.3}%) p90 {p90} ({:.3}%) max {max} \
                     ({:.3}%) | est bytes/pass ratio at p90 = {ratio:.3}",
                    if oracle {
                        "oracle"
                    } else {
                        "bound"
                    },
                    pct(median),
                    pct(p90),
                    pct(max)
                );
                if !pick {
                    eprintln!(
                        "[gate11] {name} {fmt} {:6} mean bytes ratio with fallback:{}",
                        if oracle {
                            "oracle"
                        } else {
                            "bound"
                        },
                        fallback(screen_bytes, &counts, 0)
                    );
                    let (r_bf16, r_mxfp8) = dual(screen_bytes, p90 as f64, 0);
                    eprintln!(
                        "[gate11] {name} {fmt} {:6} bytes ratio at p90 (bf16-rounded) under bf16 exact head = {r_bf16:.3}, \
                         under mxfp8 exact head = {r_mxfp8:.3}",
                        if oracle {
                            "oracle"
                        } else {
                            "bound"
                        }
                    );
                }
            }
        }

        // Per-block bound (32-column blocks) and outlier-channel split variants, bf16-rounded rule.
        let variants: Vec<(String, usize, Option<usize>)> = std::iter::once(("per-block".to_owned(), 0usize, None))
            .chain(KS.iter().enumerate().map(|(ki, &k)| (format!("outlier k={k} per-block"), k, Some(ki))))
            .collect();
        for (label, k, ki) in variants {
            let stats: Vec<Gate11Stat> = gate11_par_map(positions, |n| {
                let xbv: &[f64] = match ki {
                    None => &xb[n],
                    Some(ki) => &xbk[ki][n],
                };
                let off = match ki {
                    None => blk_off + f * nb,
                    Some(ki) => blkk_off + (ki * 2 + f) * nb,
                };
                let bound = |r: usize| {
                    let row = &table[r * stride + off..r * stride + off + nb];
                    row.iter().zip(xbv).map(|(a, b)| a * b).sum::<f64>() * (1.0 + 1e-6)
                };
                let s_of = |r: usize| match ki {
                    None => s_at(n, f, r),
                    Some(ki) => table[r * stride + sk_off + (ki * 2 + f) * positions + n],
                };
                gate11_survivors(
                    n,
                    &format!("{name} {fmt} {label}"),
                    &|r| l_at(n, r),
                    &s_of,
                    &bound,
                    vocab,
                    pos[n].lmax_bf16,
                    pos[n].argmax,
                )
            });
            let mut counts: Vec<usize> = stats.iter().map(|s| s.bf16_rule).collect();
            let (median, p90, max) = gate11_pcts(&mut counts);
            let pct = |c: usize| 100.0 * c as f64 / vocab as f64;
            eprintln!(
                "[gate11] {name} {fmt} {label}: mean bytes ratio with fallback:{}",
                fallback(screen_bytes, &counts, k)
            );
            let (r_bf16, r_mxfp8) = dual(screen_bytes, p90 as f64, k);
            eprintln!(
                "[gate11] {name} {fmt} {label}: survivors median {median} ({:.3}%) p90 {p90} ({:.3}%) max {max} ({:.3}%) | \
                 bytes ratio at p90 (outlier columns scored exactly: {k}): bf16 exact head {r_bf16:.3}, mxfp8 exact head \
                 {r_mxfp8:.3}",
                pct(median),
                pct(p90),
                pct(max)
            );
        }

        // Approximate draft head: recall of the exact top-32 within the screen's top-M.
        const MS: [usize; 4] = [32, 64, 256, 1024];
        let recalls: Vec<([f64; 4], [bool; 4])> = gate11_par_map(positions, |n| {
            let order = |score: &dyn Fn(usize) -> f64| {
                let mut idx: Vec<usize> = (0..vocab).collect();
                idx.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
                idx
            };
            let screen_order = order(&|r| s_at(n, f, r));
            let mut rank = vec![0usize; vocab];
            for (i, &r) in screen_order.iter().enumerate() {
                rank[r] = i;
            }
            let exact_top = &order(&|r| l_at(n, r))[..32];
            let mut recall = [0.0; 4];
            let mut top1 = [false; 4];
            for (i, &m) in MS.iter().enumerate() {
                recall[i] = exact_top.iter().filter(|&&r| rank[r] < m).count() as f64 / 32.0;
                top1[i] = rank[exact_top[0]] < m;
            }
            (recall, top1)
        });
        for (i, &m) in MS.iter().enumerate() {
            let mut rec: Vec<f64> = recalls.iter().map(|r| r.0[i]).collect();
            let min = rec.iter().copied().fold(f64::INFINITY, f64::min);
            let median = gate11_median_f64(&mut rec);
            let top1 = recalls.iter().filter(|r| r.1[i]).count();
            eprintln!(
                "[gate11] {name} {fmt} draft head top-M={m}: recall of exact top-32 median {median:.3} min {min:.3}; exact \
                 top-1 inside screen top-M at {top1}/{positions} positions"
            );
        }
    }
}

#[uzu_test]
fn gate11_screened_head_feasibility() {
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rust_source_prompt = |think: bool, head: &str, tail: &str| {
        format!(
            "{head}<|im_start|>system\nYou are a precise coding assistant. Output only code.<|im_end|>\n<|im_start|>user\n\
             Here is a Rust file:\n\n```rust\n{GATE7_SOURCE}\n```\n\nRewrite the file exactly as it is, but rename the \
             struct `Ledger` to `Bank`. Output the whole file.<|im_end|>\n<|im_start|>assistant\n{}{tail}",
            if think {
                "<think>\n</think>\n\n"
            } else {
                ""
            }
        )
    };
    // (name, manifest, head tensor, prompt)
    let models: [(&str, &str, &str, String); 2] = [
        ("lfm3", LFM3_MANIFEST, "model.embed_tokens.weight", rust_source_prompt(false, "<|startoftext|>", "```rust\n")),
        ("qwen4", QWEN4_MANIFEST, "lm_head.weight", rust_source_prompt(true, "", "```rust\n")),
    ];
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    for (name, manifest_path, head_key, prompt) in models {
        if !Path::new(manifest_path).exists() {
            skip_or_fail("gate11", &format!("{name} manifest not present"));
            continue;
        }
        let manifest = OllamaManifest::open(manifest_path, None).expect("open manifest");
        let weights = gate11_load_head(
            &manifest,
            head_key,
            if name == "lfm3" {
                "BF16 (tied embedding)"
            } else {
                "MXFP8"
            },
        );
        let samples = runtime.block_on(async {
            use crate::engine::language_model::stream::{LanguageModelInput, LanguageModelStreamOptions};
            let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
            let model = engine.load_language_model(Path::new(manifest_path)).await.expect("load model");
            let ids: Vec<u32> = model.tokenizer().encode(prompt.as_str(), false).expect("encode").get_ids().to_vec();
            eprintln!("[gate11] {name}: prompt has {} tokens", ids.len());
            let mut samples =
                vec![("prompt", gate11_hidden_states(&model, &ids, weights.cols, weights.rows, None).await)];

            // Greedy continuation through a normal stream.
            let prompt_u64: Vec<u64> = ids.iter().map(|&id| id as u64).collect();
            let generated: Vec<u32> = {
                let mut state = model
                    .create_empty_state(Some((ids.len() + GATE11_POSITIONS + 64) as u32), 42)
                    .expect("stream state");
                let mut stream = model
                    .stream(
                        &[LanguageModelInput::Tokens(&prompt_u64)],
                        &mut state,
                        LanguageModelStreamOptions {
                            sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
                            timestamps: None,
                            grammar: None,
                            max_thinking_tokens: None,
                            anchor_c0_tokens: None,
                        },
                    )
                    .expect("create generation stream");
                let mut generated = Vec::with_capacity(GATE11_POSITIONS);
                while generated.len() < GATE11_POSITIONS {
                    match stream.generate().await.expect("generate token") {
                        Some(token) => generated.push(token as u32),
                        None => break,
                    }
                }
                stream.close().await.expect("close generation stream");
                generated
            };
            eprintln!("[gate11] {name}: generated {} greedy tokens", generated.len());
            if generated.len() >= 16 {
                // Positions P-1 .. P+G-2 predict the G generated tokens: feed prompt + all but the last token.
                let mut full = ids.clone();
                full.extend_from_slice(&generated[..generated.len() - 1]);
                samples.push((
                    "decode",
                    gate11_hidden_states(&model, &full, weights.cols, weights.rows, Some(generated.len())).await,
                ));
            } else {
                eprintln!("[gate11] {name}: too few generated tokens for the decode measurement");
            }
            samples
        });
        for (mode, (positions, hidden, gpu_logits)) in samples {
            gate11_report_model(&format!("{name} {mode}"), &weights, &hidden, positions, &gpu_logits);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// gate12: exact screened LM head (UZU_SCREENED_HEAD) must generate the same greedy tokens as the full head.
// ---------------------------------------------------------------------------------------------------------------------

/// Restores the process-global screened-head flag when dropped, also while unwinding from a failed assert.
struct ScreenedHeadRestore(bool);

impl Drop for ScreenedHeadRestore {
    fn drop(&mut self) {
        crate::engine::screened_head_config::set_screened_head(self.0);
    }
}

/// Restores the process-global screened-head row limit when dropped, also while unwinding from a failed assert.
struct ScreenedHeadMaxRowsRestore(u32);

impl Drop for ScreenedHeadMaxRowsRestore {
    fn drop(&mut self) {
        crate::engine::screened_head_config::set_screened_head_max_rows(self.0);
    }
}

/// Greedy-decodes `warmup + timed` tokens and returns all of them plus the tok/s of the timed part.
async fn gate12_decode(
    model: &crate::engine::language_model::LanguageModel<Metal>,
    prompt_ids: &[u64],
    warmup_tokens: usize,
    timed_tokens: usize,
) -> (Vec<u64>, f64) {
    let mut state = model.create_empty_state(Some(4096), 42).expect("gate12 state");
    let options = crate::engine::language_model::stream::LanguageModelStreamOptions {
        sampling_method: crate::encodable_block::sampling::SamplingMethod::GREEDY,
        timestamps: None,
        grammar: None,
        max_thinking_tokens: None,
        anchor_c0_tokens: None,
    };
    let mut stream = model
        .stream(&[crate::engine::language_model::stream::LanguageModelInput::Tokens(prompt_ids)], &mut state, options)
        .expect("gate12 stream");
    let mut tokens = Vec::new();
    while tokens.len() < warmup_tokens {
        match stream.generate().await.expect("gate12 warm-up token") {
            Some(token) => tokens.push(token),
            None => break,
        }
    }
    let warm = tokens.len();
    let t0 = Instant::now();
    while tokens.len() - warm < timed_tokens {
        match stream.generate().await.expect("gate12 token") {
            Some(token) => tokens.push(token),
            None => break,
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let _ = stream.close().await;
    let timed = tokens.len() - warm;
    assert!(timed > 0, "[gate12] no tokens generated");
    (tokens, timed as f64 / secs)
}

/// Full head vs screened head on the same model instance (flag on at load, toggled per run).
async fn gate12_compare(
    label: &str,
    model: &crate::engine::language_model::LanguageModel<Metal>,
    prompt_ids: &[u64],
    warmup_tokens: usize,
    timed_tokens: usize,
) {
    use crate::engine::screened_head_config::set_screened_head;
    assert!(
        model.decoder().embedding().has_screened_head(),
        "[gate12] {label}: no screen was built at load (see the [screened-head] line above)"
    );
    // Warm-up run: pipelines, caches.
    set_screened_head(false);
    let _ = gate12_decode(model, prompt_ids, warmup_tokens, timed_tokens).await;
    let mut full_rates = Vec::new();
    let mut screened_rates = Vec::new();
    let mut reference: Option<Vec<u64>> = None;
    for round in 0..2 {
        set_screened_head(false);
        let (full, full_rate) = gate12_decode(model, prompt_ids, warmup_tokens, timed_tokens).await;
        set_screened_head(true);
        let (screened, screened_rate) = gate12_decode(model, prompt_ids, warmup_tokens, timed_tokens).await;
        assert_eq!(full, screened, "[gate12] {label}: round {round}: screened head changed the generated tokens");
        if let Some(reference) = &reference {
            assert_eq!(reference, &full, "[gate12] {label}: a repeated full-head run changed the tokens");
        }
        reference = Some(full);
        eprintln!(
            "[gate12] {label} round {round}: full {full_rate:.2} tok/s, screened {screened_rate:.2} tok/s ({:.2}x)",
            screened_rate / full_rate
        );
        full_rates.push(full_rate);
        screened_rates.push(screened_rate);
    }
    let best = |rates: &[f64]| rates.iter().copied().fold(0.0, f64::max);
    eprintln!(
        "[gate12] {label}: tokens identical ({} generated); best full {:.2} tok/s, best screened {:.2} tok/s, speedup {:.2}x",
        reference.as_ref().map_or(0, Vec::len),
        best(&full_rates),
        best(&screened_rates),
        best(&screened_rates) / best(&full_rates)
    );
    // Leave the flag on: the next model in this gate builds its screen only if the flag is on while it loads.
    set_screened_head(true);
}

/// `UZU_REQUIRE_REAL_WEIGHTS=1 cargo test -p uzu-engine --release --lib gate12_screened_head -- --nocapture`
#[uzu_test]
fn gate12_screened_head() {
    let _guard = GPU_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore_lookup = PromptLookupRestore(crate::engine::prompt_lookup_config::prompt_lookup_config());
    gate7_set_lookup(false);
    let _restore_screen = ScreenedHeadRestore(crate::engine::screened_head_config::screened_head_enabled());
    let _restore_rows = ScreenedHeadMaxRowsRestore(crate::engine::screened_head_config::screened_head_max_rows());
    // Default row limit (1): multi-row verify readouts use the full head.
    crate::engine::screened_head_config::set_screened_head_max_rows(
        crate::engine::screened_head_config::DEFAULT_SCREENED_HEAD_MAX_ROWS,
    );
    // The screen is only built when the flag is on while the model loads.
    crate::engine::screened_head_config::set_screened_head(true);
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");

    if Path::new(LFM3_MANIFEST).exists() {
        runtime.block_on(async {
            let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
            let model = engine.load_language_model(Path::new(LFM3_MANIFEST)).await.expect("load LFM3");
            // ChatML prompt tokens recorded for the LFM3 parity test (35 tokens).
            let ids: Vec<u64> = vec![
                124894, 124899, 5922, 207, 22497, 267, 47300, 1446, 3570, 20459, 116773, 7946, 34, 331, 2251, 17, 9495,
                331, 2251, 72, 1492, 40238, 20, 415, 267, 8771, 2982, 6581, 22, 124900, 207, 124899, 63514, 207,
                124901,
            ];
            gate12_compare("lfm3", &model, &ids, 16, 128).await;
        });
    } else {
        skip_or_fail("gate12", "lfm3 Ollama manifest not present");
    }

    if Path::new(QWEN4_MANIFEST).exists() {
        runtime.block_on(async {
            let prompt = format!(
                "<|im_start|>system\nYou are a precise coding assistant. Output only code.<|im_end|>\n<|im_start|>user\n\
                 Here is a Rust file:\n\n```rust\n{GATE7_SOURCE}\n```\n\nWrite a `#[cfg(test)] mod tests` block with new \
                 unit tests for this file. Output only the tests module.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n```rust\n"
            );
            // Plain Qwen4 in its own engine: the governor counts the device's allocated bytes, so the plain model's
            // buffers must be gone (engine dropped, as in the other gates) before Qwen4 + DFlash2 is loaded.
            let ids: Vec<u64> = {
                let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine");
                let plain = engine.load_language_model(Path::new(QWEN4_MANIFEST)).await.expect("load Qwen4");
                let ids: Vec<u64> = plain
                    .tokenizer()
                    .encode(prompt.as_str(), false)
                    .expect("encode")
                    .get_ids()
                    .iter()
                    .map(|&id| id as u64)
                    .collect();
                gate12_compare("qwen4", &plain, &ids, 32, 256).await;
                ids
            };
            if Path::new(QWEN4_DFLASH2_MANIFEST).exists() {
                // Default limit: only the prefill row is screened; verify passes (up to 8 rows) use the full head.
                // Max-rows=8: the batched screen (ADR-020) on 2..=8-row verify passes too, kept to re-measure its
                // cost. Each limit gets its own load with the limit already set: with UZU_KERNEL_CHECK the rows the
                // screen may serve are checked and fixed at load, up to the limit in effect then (ADR-022), so a model
                // loaded at the default limit would keep serving 1-row screens only. Each engine is dropped before
                // the next load, as for plain Qwen4 above.
                for (label, max_rows) in [
                    ("qwen4+dflash2", crate::engine::screened_head_config::DEFAULT_SCREENED_HEAD_MAX_ROWS),
                    ("qwen4+dflash2 max-rows=8", 8),
                ] {
                    crate::engine::screened_head_config::set_screened_head_max_rows(max_rows);
                    let engine = crate::engine::Engine::<Metal>::new().await.expect("create Metal engine for spec");
                    let model = engine
                        .load_language_model_with_drafter(
                            Path::new(QWEN4_MANIFEST),
                            Some(Path::new(QWEN4_DFLASH2_MANIFEST)),
                        )
                        .await
                        .expect("load Qwen4 + DFlash2");
                    gate12_compare(label, &model, &ids, 32, 256).await;
                }
                crate::engine::screened_head_config::set_screened_head_max_rows(
                    crate::engine::screened_head_config::DEFAULT_SCREENED_HEAD_MAX_ROWS,
                );
            } else {
                skip_or_fail("gate12", "dflash2 Ollama manifest not present");
            }
        });
    } else {
        skip_or_fail("gate12", "qwen4 Ollama manifest not present");
    }
}
