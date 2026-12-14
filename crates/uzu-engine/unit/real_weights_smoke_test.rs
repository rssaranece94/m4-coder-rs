use std::{path::Path, sync::Mutex, time::Instant};

static GPU_MEM_TEST_LOCK: Mutex<()> = Mutex::new(());

use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, Context, CpuBuffer,
            gpu_types::{gemm::GemmDTransform, microfloat::MicrofloatFormat},
        },
        cpu::Cpu,
        metal::Metal,
    },
    data_type::DataType,
    encodable_block::embedding_table_disk::DEFAULT_HOT_ROW_CACHE_BYTES,
    engine::governor::{MemoryGovernor, MemoryGovernorConfig, ModelRole},
    safetensors_ollama::{
        OllamaManifest, OllamaShardedPleTable, cpu_e4m3_to_f32, cpu_e8m0_to_f32, cpu_fp4_to_f32,
        parse_blob_dtype,
    },
    tests::{
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, submit_command_buffer},
        util::shared_metal_context,
    },
};

const LFM3_MANIFEST: &str = "/Users/Shared/ollama/manifests/registry.ollama.ai/library/lfm3/1.7b-mxfp8";
const QWEN4_MANIFEST: &str = "/Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-nvfp4";

fn have_local_ollama_models() -> bool {
    Path::new(LFM3_MANIFEST).exists() && Path::new(QWEN4_MANIFEST).exists()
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
        eprintln!("[real_weights_check1] skipped: local /Users/Shared/ollama manifests not present");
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
        GemmDTransform::empty(),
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
    let q_codes_bytes = unsafe { std::slice::from_raw_parts(q_dn.codes.cpu_ptr().as_ptr().cast::<u8>(), expert_code_bytes) };
    let q_scales_bytes = unsafe { std::slice::from_raw_parts(q_dn.scales.cpu_ptr().as_ptr().cast::<u8>(), expert_scale_bytes) };
    let q_gs_val = unsafe { *q_dn.global_scale.as_ref().unwrap().cpu_ptr().as_ptr().cast::<f32>() };

    let x_moe: Vec<f32> = (0..512).map(|_| rng.random_range(-0.5..0.5)).collect();
    let mut cpu_moe_y = vec![0.0f32; 2048];
    for row in 0..2048 {
        let rc = &q_codes_bytes[row * 256..(row + 1) * 256];
        let rs = &q_scales_bytes[row * 32..(row + 1) * 32];
        let mut acc = 0.0f32;
        for col in 0..512 {
            let byte = rc[col >> 1];
            let nib = if (col & 1) == 1 { byte >> 4 } else { byte & 0x0F };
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
        GemmDTransform::empty(),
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
        eprintln!("[real_weights_check3] skipped: local /Users/Shared/ollama manifests not present");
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
        GemmDTransform::empty(),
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
    let blit_done = futures::executor::block_on(
        crate::backends::common::CommandBufferPending::wait_until_completed(
            crate::backends::common::CommandBufferExecutable::submit(blit_cb.end_encoding()),
        ),
    )
    .unwrap();
    let dt_blit = crate::backends::common::CommandBufferCompleted::gpu_execution_time(&blit_done)
        .unwrap()
        .as_secs_f64();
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
        let mxfp8_done = futures::executor::block_on(
            crate::backends::common::CommandBufferPending::wait_until_completed(
                crate::backends::common::CommandBufferExecutable::submit(bench_cb.end_encoding()),
            ),
        )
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
        GemmDTransform::empty(),
        false,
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
        let nvfp4_done = futures::executor::block_on(
            crate::backends::common::CommandBufferPending::wait_until_completed(
                crate::backends::common::CommandBufferExecutable::submit(nvfp4_cb.end_encoding()),
            ),
        )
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
    gov.try_reserve("qwen4", ModelRole::MainCoder, qwen4_wired_weights as usize).unwrap();
    gov.try_reserve("lfm3", ModelRole::Sidecar, lfm3_wired_weights as usize).unwrap();
    gov.try_reserve("ple", ModelRole::PleCache, DEFAULT_HOT_ROW_CACHE_BYTES).unwrap();
    gov.try_reserve("ckpts", ModelRole::DeltaNetCheckpoints, deltanet_ckpts_bytes).unwrap();
    gov.try_reserve("scratch", ModelRole::ScratchArena, scratch_bytes).unwrap();
    gov.try_reserve("kv", ModelRole::KvCache, qsa_1m_kv_bytes + lfm3_64k_kv_bytes).unwrap();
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
    let _ = (Cpu::new_context_unused_marker(), bf16::ZERO, nvfp4_stream_bytes);
}

#[allow(dead_code)]
trait CpuContextMarker {
    fn new_context_unused_marker() {}
}
impl CpuContextMarker for Cpu {}
