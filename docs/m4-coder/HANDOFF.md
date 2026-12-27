# `m4-coder-rs` — Complete Status, Plan & Resume Handoff

**Last updated:** 2026-12-27
**Repo:** repository root of this checkout (`m4-coder-rs`, fork of `trymirai/uzu` `v0.7.14`, commit `744e7d15` + uncommitted ANE prefix-reset & `gate7` EOS fixes on `fix/p1-hardening-and-hw-gate`)  
**Target Hardware:** Apple M4 Pro (14-core CPU, 20-core Apple9 GPU, 48 GiB unified LPDDR5X, 273 GB/s), macOS (`arm64`), Xcode 27.3.

---

## 1. Environment & Build/Test Quickstart (Verified Working)

1. **Wired Memory Limit** (run once per reboot for 256K–1M dual-model co-residency):
   ```bash
   sudo sysctl iogpu.wired_limit_mb=43008   # 42.0 GiB wired cap (6 GiB for OS/IDE)
   ```
2. **Metal 4.1 Toolchain Path** (Xcode 27.3 note: **leave `EXTERNAL_TOOLCHAINS_DIR` unset** on Xcode 27.3, as setting it breaks `xcrun --toolchain MetalToolchain`; only export it on older Xcode 27.2 hosts where required):
   ```bash
   export RUSTC_BOOTSTRAP=1   # Required because Homebrew rustc is stable and uzu-engine tests use #![feature(custom_test_frameworks)]
   ```
3. **Verify Commands:**
   ```bash
   # Fast CPU check (works offline, inside sandbox):
   cargo check --offline -p uzu-engine --no-default-features --features cpu

   # Full Metal 4.1 + CPU check (needs EXTERNAL_TOOLCHAINS_DIR & access to cryptex mount):
   cargo check --offline -p uzu-engine

   # Run uzu-engine tests (Metal + CPU):
   cargo test --offline -p uzu-engine <filter>

   # Local CPU tests (parallel by default; RUST_TEST_THREADS=1 forces serial):
   RUSTC_BOOTSTRAP=1 cargo test -p uzu-engine --no-default-features --features cpu --lib
   RUSTC_BOOTSTRAP=1 cargo test -p uzu-engine --no-default-features --features cpu,ane --lib
   cargo test -p cli --no-default-features --features cpu

   # On the M4 Pro (see HARDWARE_VERIFICATION.md):
   scripts/verify-m4.sh
   ```
   Heavy tests (`real_weights|gate5|gate6|gate7`) run serially after the parallel batch (harness two-phase run) and share one in-process lock; in nextest they are serialized by the `real-weights` test group (`.config/nextest.toml`).

---

## 2. What Is Completed

### WP-1..WP-7 Integration Delivery (**COMPLETE**)
- Live server hardening covers LFM3 thinking defaults, radix/Anchor C0 rewind, paged KV layouts, OpenAI sampling/tool compatibility, MemoryGovernor and ANE accounting, Ollama/build hygiene, and the Hermes integration layer.
- [`hermes-config.yaml`](./hermes-config.yaml) is the version-controlled Hermes Agent template. It uses `qwen4-coder` at `http://127.0.0.1:8000/v1`, routes auxiliary work to `lfm3-sidecar`, enables compression at `0.50`, and records Qwen4's `presence_penalty: 1.5` non-thinking preset.
- [`run-m4-coder-server.sh`](../../scripts/run-m4-coder-server.sh) checks the wired-memory limit and launches Qwen4 + DFlash2 + LFM3 with ANE.
- [`hermes_e2e_test.rs`](../../crates/legacy/cli/unit/server/hermes_e2e_test.rs) exercises `/v1/models`, sidecar thinking/content, sampling penalties, strict required tools, and Anchor C0 compaction through Rocket with a lightweight backend.
- The benchmark harness remains at [`scripts/benchmarks/`](../../scripts/benchmarks/); run it on AC power and preserve model/manifest paths with reports.

### Hardening Phases 1-7 (ADR-004 to ADR-011; code complete, hardware gate mostly passing — 2 timing findings)
Design choices, rationale and rollback for each phase are in [DECISIONS.md](./DECISIONS.md):
- Phase 1 correctness fixes (ADR-004); Phase 2 loader validation, server limits, sidecar prompt fencing (ADR-005); Phase 3 memory lifecycle (ADR-006); Phase 4 ANE hardening, grammar cache key, DFlash/ThinkingGuard edge cases (ADR-007).
- Process-wide governor accounting (ADR-008): reservations from all `Engine`s in a process share one total; `UZU_GOVERNOR_PER_ENGINE=1` restores per-engine accounting. Defaults: 42 GiB wired limit / 38.5 GiB high / 40 GiB critical on the fixed 48 GiB preset; host-derived limits are clamped to 0.875 x RAM, and a sysctl of 0 means 0.75 x RAM (`crates/uzu-engine/src/engine/governor.rs`).
- Phase 5 sidecar routing, `--sidecar-routing static|auto` (ADR-009); Phase 6 prompt lookup, `--prompt-lookup` (ADR-010).
- Phase 7 (ADR-011): server-side `stop`, SSE keep-alive, rate-limited auth log, MoE load reservation (`UZU_MOE_LOAD_RESERVE=0` disables; audited wired identically in `ollama_model.rs` and `language_model/mod.rs`), gate6b speed assertion skipped on battery (`UZU_GATE6B_MIN_TOKS` always asserts), parallel local tests with a `real-weights` nextest group, GitHub-hosted CI (`.github/workflows/m4-coder.yml`), launcher defaults. Commits `af029280` (`spawn_blocking` cold `xgrammar-rs`) and `744e7d15` (SWA ring rewind, NVFP4 `rows_per_sub` + `float4` overflow, `verify-m4.sh`).
- **2026-12-27 M4 Pro Hardware Gate (`fix/p1-hardening-and-hw-gate`, AC power, `iogpu.wired_limit_mb=43008`):**
  - Logs: baseline `/Users/saran/Code/m4-coder-rs-logs/20261227-130740`, final server re-run `/Users/saran/Code/m4-coder-rs-logs/20261227-144708`.
  - **PASS:** `metal-build`, `server-crates` (`cli` 230/230, 1 ignored), `governor-double-load` (3/3), `ane-long` (`gate9` 16/16 parity 4096..16384; Metal `1913→1715 tok/s` vs ANE `324→100 tok/s`), `real_weights` (6/6: MXFP8 `255.5 GB/s`, NVFP4 `205.8 GB/s`, Governor @1M `34.61 GiB < 38.50 GiB`, LFM3 `102.8 tok/s`, Qwen4 `43.4 tok/s`, `tg128 49.55 tok/s @ 22.69 GiB`), `gate5_soak`, `gate6c` (parity/leak/concurrent/live_stream/gate6e), `gate3`, `gate12_screened_head` (`84.13`/`80.76`, 288 identical), `moe_test::test_nvfp4_weight_encoding` (1/1, `0.35s`), `swa_ring_rewind_past_capacity_never_panics` (1/1, `0.16s`), `state_snapshot` (5/5, `0.58s`), `radix_cache` (30/30 incl. `gate3`), `gate5_prompt_restore_point_two_turn_retry` (1/1, `1.41s`; on=`604/608`, off=`0/608`), `tiny_prefix_resets_to_zero_for_ane_eligible_prompt` (1/1, `0.00s`), `gate7_prompt_lookup_greedy_parity_and_speed` (`--release`, `UZU_GATE7_REQUIRE_SPEEDUP=1`, stops at `[248044, 248046]`, 1/1, `54.51s`; `copy greedy` `89.40→120.62 tok/s (1.35x)`, `copy stochastic` `83.04→121.01 tok/s`, `coding greedy` `69.22→76.82 tok/s (1.11x)` 136/136 through EOS, depth control parity PASS, zero `u32::MAX`), `gate8_lookup_deep_verify_parity_and_runs` (`--release`, 1/1, `119.12s`; 100% parity all 9×2 modes, `copy Some(63) adaptive=191.90 tok/s (1.59x)`, `low-copy Some(127) adaptive=84.41 tok/s (0.99x)`), `ane-cap` (`4092/4095/4096` on ANE, `>=4097` Metal fallback, RSS `19.92 GiB`), and `server-smoke` (RSS `19.66 GiB`, `spec_tokens_per_pass=2.52`, prefix cache `2004/1959`, SIGINT `1s`, `shared_engines=1`).
  - **Open timing findings:**
    - `gate6b_dflash2_greedy_parity_and_speed` (`UZU_SCREENED_HEAD=1`, `--release`): **FAIL** on `75.0 tok/s` AC floor (`73.24 tok/s`, `64/64` parity PASS, `wired=21.55 GiB`). `decode (n-gram layers)` rose only `+0.12 ms` (`30.59 → 30.71 ms`); `accept_rate` shifted `68.3% → 64.2%` (`47 → 50` passes, `tok/pass 2.74 → 2.58`).
    - `compactor-contention` (`20261227-144708`): **FAIL** (`solo=52.46`, `concurrent=36.79 tok/s`, `drop=29.9%` vs `10%`, RSS `17.17 GiB`) — improved from `78.9%` (`11.25 tok/s`) with concurrent sidecar prompts on ANE (`3018 tok`, `3.13–3.47s`); one request (`62b442f2`) routed to Metal in an inter-request gap (`auto routing`) and solo run 3 spiked (`62.06` vs `47.83/47.48 tok/s`).
  - Note: Qwen4 Ollama `config.json` lists only `[248044]` in `eos_token_id` (omits `248046`). `tree_verify.metal:326` (`fragment_mma(qh0, u, qkd_right)`) left untouched because guarding `NaN * 0.0f` is not zero-overhead.
- Still open (ADR-011): multi-turn ANE continuation, the objc2 `exception` feature, mmap-to-pread, a fully zero-copy body parse.

### Baseline & Local Docs
- Cloned `rssaranece94/m4-coder-rs` (`uzu v0.7.14`), ran `cargo fetch` (all crates cached offline including `mtl-rs v0.5.4`, `objc2-metal v0.3.2`, `xgrammar-rs v0.2.8`).
- Verified baseline Metal 4.1 build (`cargo check --offline -p uzu-engine`) and baseline Metal GPU tests (`trie`: 23 passed, `kv_cache`: 2 passed).
- Created local documentation suite in `docs/m4-coder/`:
  - [README.md](./README.md) — host setup, sysctl, MetalToolchain & test commands
  - [ARCHITECTURE.md](./ARCHITECTURE.md) — full `uzu-engine` v0.7.14 audit, 48 GB dual-model memory budget, and exact gap matrix
  - [ROADMAP.md](./ROADMAP.md) — phased plan (Phases 0–7), gate criteria, progress log
  - [DECISIONS.md](./DECISIONS.md) — ADR-001 (forked `uzu-engine` Path A), ADR-002 (MetalToolchain cryptex), ADR-003 (shared `Engine` + `MemoryGovernor`), ADR-004 to ADR-010 (hardening phases 1-6, process-wide governor accounting, sidecar routing, prompt lookup) and ADR-011 (Phase 7 hardening); the file starts with an index
  - [HANDOFF.md](./HANDOFF.md) — this resume guide

### Phase 0: Shared Engine, `MemoryGovernor`, & `GpuPriorityArbiter` (**COMPLETE — Gate 0 PASSED**)
- `crates/uzu-engine/src/backends/common/context.rs`: Added `Context::current_memory_usage(&self) -> Option<usize>`.
- `crates/uzu-engine/src/backends/metal/context.rs`: Implemented `MetalContext::current_memory_usage` returning `Some(self.device.current_allocated_size())`.
- `crates/uzu-engine/Cargo.toml`: Added `tokio` (`features = ["sync"]`).
- `crates/uzu-engine/src/engine/governor.rs`:
  - `MemoryGovernorConfig` (`42 GiB` wired limit, `38.5 GiB` high watermark, `40.0 GiB` critical watermark, `from_host_or_default()` reading `iogpu.wired_limit_mb` via `sysctlbyname`).
  - `MemoryGovernor` tracking per-model/per-role (`MainCoder`, `Sidecar`, `DeltaNetCheckpoints`, `PleCache`, `ScratchArena`, `KvCache`) reservations + live Metal allocation probe; refuses growth crossing wired/critical limits instead of swapping.
  - `GpuPriorityArbiter` (`acquire_coder`, `try_acquire_sidecar`, `acquire_sidecar_blocking`, `acquire_sidecar_async`) gating `LFM3` compactor jobs (tool-output filter, episode summary) until no coder request is active; sidecar chat requests run concurrently with the coder (`acquire_sidecar_concurrent`). With `--sidecar-routing auto` (needs `--enable-ane-lfm3` and a separate sidecar model with an ANE binding), sidecar prefill uses ANE only while a coder request is active (Metal otherwise), and tool-output filter jobs whose prompt fits the ANE window (default cap: tool outputs of roughly 8.0–8.2k characters) run immediately instead of waiting; larger inputs and episode summaries still wait.
- `crates/uzu-engine/src/engine/mod.rs`: Wired `governor: Arc<MemoryGovernor>` into `Engine<B>` (`Engine::new`, `Engine::with_governor_config`, `governor()`, `context()`, `current_memory_usage()`).
- `crates/legacy/uzu/src/engine/bridge/{backend.rs, chat_token_backend.rs, classification_backend.rs, decision_backend.rs}`: Added process-wide `shared_engine::<B>()` + `UzuChatTokenBackendInstance::new_with_engine(...)` so co-resident models share one `Engine`, `MetalContext`, `MetalHeaps`, and `MemoryGovernor`.
- **Gate 0 Verification Observed:**
  - `uzu_engine::engine::governor::tests::*`: **7 passed; 0 failed** (Metal + CPU).
  - `uzu` lib `shared_engine_reuses_same_engine_and_governor`: **1 passed; 0 failed**.
  - `cargo check --offline -p uzu` (with Metal 4): **exit code 0**.

### Phase 1: 128-Bit NVFP4/MXFP8 Dense Matmul & LFM3/Qwen4 Invariants (**COMPLETE — Gate 1 PASSED**)
- **Track 1A (`NVFP4` / `MXFP4` / `MXFP8` Dense Matmul):**
  - `crates/uzu-engine/src/config/weight_matrix/microfloat_spec.rs`: Added `MicrofloatScaleMode::Mxfp8`.
  - `crates/uzu-engine/src/backends/common/gpu_types/{mod.rs, microfloat.rs}` + generated `crates/uzu-engine/src/backends/metal/kernel/generated/microfloat.h`: Added `MicrofloatFormat { Nvfp4, Mxfp4, Mxfp8 }`.
  - `crates/uzu-engine/src/backends/common/kernel/matmul/{mod.rs, matmul_b.rs, routing.rs}` + `unit/common/matmul/shape.rs`: Added `MicrofloatB`, `MatmulB::Microfloat`, and `MatmulShape::b_microfloat`.
  - `crates/uzu-engine/src/encodable_block/{weight_matrix.rs, linear/mod.rs, linear/matmul.rs}`: Added `WeightMatrix::load` and `dyn Linear` support for `MicrofloatSpec` (`Nvfp4`, `Mxfp4`, `Mxfp8`).
  - `crates/uzu-engine/src/backends/metal/kernel/common/microfloat.h`: Pure ALU bit-shift dequantizers (`fp4_to_half4`, `fp4_to_half`, `e4m3_to_half`, `e4m3x4_to_half4`, `e8m0_to_float`, `e8m0x4_to_float4`, `unpack_fp4_x32`, `unpack_fp8_x16`).
  - `crates/uzu-engine/src/backends/metal/kernel/matmul/{microfloat_matmul.metal, microfloat.rs, matmul_metal_kernel.rs, mod.rs, gemv/kernel.rs, gemm/kernel.rs}`: Dedicated `MicrofloatGemv` (128-bit `uint4` loads, 4-block unroll, scalar tails, `MatmulGather`, `MatmulDOps`) and `MicrofloatGemm` (`32x64x32` tiled), wired into `MatmulMetalKernel::encode`.
  - `crates/uzu-engine/src/backends/cpu/kernel/matmul/{reference.rs, kernel.rs}`: CPU reference implementation for `Microfloat`.
  - `crates/uzu-engine/unit/backends/common/kernel/matmul/{mod.rs, microfloat_matmul_test.rs}`: **57 passed; 0 failed** (Metal 4 + CPU).
- **Track 1B (`LFM3` & `Qwen4` Invariants + Parity):**
  - `crates/uzu-engine/src/engine/language_model/mod.rs`: Removed `UnsupportedVisionRoPE` restriction so VLMs (`LFM3-VL-2B`) can use 1D / Dual-RoPE decoder layers.
  - `crates/uzu-engine/unit/encodable_block/kv_cache_state_test.rs`: Added `sequential_rope_position_after_image` (**1 passed; 0 failed**).
  - `crates/uzu-engine/unit/backends/common/kernel/short_conv/short_conv_{decode,prefill,pack,trie}_test.rs`: Added `kernel_size = 7` (`conv_L_cache = 7`) tests (**63 passed; 0 failed** on Metal 4 + CPU).
  - `crates/uzu-engine/src/encodable_block/mod.rs` + `crates/uzu-engine/unit/encodable_block/lfm3_qwen4_parity_test.rs`: Synthetic `LFM3` (`ShortConv L=7` + `Dual-RoPE` + `SWA` + `Sandwich RMSNorm`) and `Qwen4` (`GatedResidual` + `DeltaNet` + `Gated QSA head_dim=256 rope_dim=64 scale_offset=1.0`) prefill+decode parity tests (**2 passed; 0 failed** on Metal 4 + CPU, `cosine_similarity > 0.9995`).

### Phase 2: FP8 Indexer, NVFP4 / Asymmetric WHT KV, & 256 KiB Page-Blocked Head-Major Attention (**COMPLETE — Gate 2 PASSED**)
- **Track 2A (FP8 `F8E4M3` QSA Indexer + 128-bit Split-K Scorer):**
  - `crates/uzu-engine/src/backends/metal/kernel/attention/indexer_fp8.metal`: Pure ALU `float_to_e4m3`, `IndexerPrepareFp8`, `IndexerScoreSplitKFp8` (128-bit `uint4` loads unpacked via `e4m3x4_to_half4`), `IndexerScoreReduceFp8`, `IndexerCacheUpdateFp8`.
  - `crates/uzu-engine/src/backends/common/kernel/indexer.rs`, `backends/metal/kernel/indexer.rs`, `encodable_block/mixer/attention/indexer.rs`: `IndexerPrecision::{Int8, Fp8E4M3}`, `IndexerFp8MetalKernel`, zero-scale-buffer `IndexerCache`.
  - `crates/uzu-engine/unit/backends/metal/kernel/attention/indexer_fp8_test.rs`: **4 passed; 0 failed** (64K tok `46.3 us`, 256K tok `109.0 us` e2e).
- **Track 2B (256 KiB Page-Blocked Head-Major Sparse KV + NVFP4 + Asymmetric WHT + Split-K):**
  - `crates/uzu-engine/src/backends/common/buffer/sparse.rs`, `backends/metal/{heaps.rs, buffer/sparse.rs}`: `map_range`, `unmap_range`, `mapped_page_count`, `MetalHeapPage::split_pages`, hardware MMU unmapping (`MTLSparseTextureMappingMode::Unmap`).
  - `crates/uzu-engine/src/backends/common/kernel/kv_page_layout.rs`: `PageBlockedHeadMajorLayout` (`256 KiB` pages, `KVQuantFormat::{Int8Wht, Nvfp4, AsymmetricWht}`).
  - `crates/uzu-engine/src/backends/metal/kernel/attention/{paged_kv.metal, paged.rs}` & `backends/cpu/kernel/attention/paged.rs`: `PagedKVPrepare`, `PagedSplitKAttention` (`16..32` splits, V-dequant skip `< 1e-4`), `PagedSplitKCombine`.
  - `crates/uzu-engine/unit/backends/common/kernel/attention/paged_kv_attention_test.rs`: **5 passed; 0 failed** on Metal 4 + CPU (`kernel_test` **3 passed; 0 failed**).

### Phase 3: Unified Radix Prefix Cache + Tiered Async FP32 DeltaNet Checkpoints (**COMPLETE — Gate 3 PASSED**)
- **Track 3A (State Snapshot, Restore & Sparse KV Rewind):**
  - `crates/uzu-engine/src/backends/common/buffer/{global.rs, sparse.rs}`, `cpu/buffer/dense.rs`, `metal/buffer/{dense.rs, sparse.rs}`: Added `cpu_bytes` / `cpu_bytes_mut` and `SparseBuffer::page_size()`.
  - `crates/uzu-engine/src/encodable_block/mixer/{mod.rs, delta_net.rs, short_conv.rs, attention/state.rs, attention/indexer.rs}`: Added `LayerStateSnapshot`, `SwaRingSnapshot`, and `MixerState::{recurrent_byte_sizes, snapshot_cpu, restore_cpu, snapshot_to_gpu, restore_from_gpu, rewind_kv}` (with `MetalSparseBuffer::unmap_range` page reclaim on rewind and `IndexerCache::rewind`).
  - `crates/uzu-engine/src/encodable_block/{stream_op/ngram_injection.rs, transformer_layer.rs, transformer.rs, dflash.rs}` & `engine/language_model/state.rs`: Added `NGramSnapshot`, `TransformerSnapshot`, `DFlashSnapshot`, and `LanguageModelSnapshot`.
  - `crates/uzu-engine/unit/encodable_block/state_snapshot_test.rs`: **4 passed; 0 failed** on Metal 4 + CPU (`0.64s`).
- **Track 3B + Gate 3 Integration (`UnifiedRadixCache`, `TieredCheckpointManager`, `HybridPrefixCoordinator`):**
  - `crates/uzu-engine/src/backends/common/context.rs` & `backends/{metal,cpu,webgpu,vulkan}/context.rs`: Added `Context::clone_arc`.
  - `crates/uzu-engine/src/engine/radix_cache/{mod.rs, tree.rs, checkpoints.rs, session.rs}`:
    - `UnifiedRadixCache` with `CheckpointAnchorKind::{PinnedAnchorC0, PeriodicBoundary, BranchJunction, Frontier}`, exact radix edge matching, ancestor-checkpoint walking, and LRU eviction preserving pinned `Anchor C0`.
    - `TieredCheckpointManager<B>` with 16 hot wired GPU slots (`ModelRole::DeltaNetCheckpoints` in `MemoryGovernor`), 2-slot `GlobalBufferCpuGpu` async staging ring (`deltanet-ckpt-offload` worker) into Tier 2 pageable host RAM, and `save_checkpoint_with_encoder`.
    - `HybridPrefixCoordinator<B>` wiring `UnifiedRadixCache` + `TieredCheckpointManager<B>` + `TransformerState<B>` (`capture_checkpoint`, `rewind_or_match`, `rewind_to_anchor_c0`).
  - `crates/uzu-engine/unit/engine/radix_cache_test.rs`: **4 passed; 0 failed** on Metal 4 + CPU (`3.35s`, including `gate3_20_turn_coding_session_with_retries_and_c0_rewind` verifying bit-exact 20-turn session with 3 mid-session tool-call retries and `< 5 ms` `Anchor C0` rewind).

### Phase 4 Milestone 4.1: PLE / NGram NVMe `mmap` + 256 MiB Hot-Row LRU Cache + P-Core QoS (**COMPLETE**)
- `crates/uzu-engine/src/utils/file.rs`:
  - Added `promote_current_thread_to_p_core_qos()` (`libc::pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0)`) on `IoPool` worker threads (`uzu-io-*`) so random PLE/NGram prefetch reads run on Apple Silicon P-cores.
  - Added bounds-checked `MmapRegion::map_random_access` (`MAP_PRIVATE` + `madvise(MADV_RANDOM)`, page-aligned offset handling) and `ReadTarget::{File, Mmap}` + `start_read_targets_at` with zero-wakeup short-circuit when empty.
- `crates/uzu-engine/src/encodable_block/embedding_table_disk.rs`:
  - Added `DiskBackingMode::{Pread, Mmap}` (`Mmap` default on Unix) and O(1) bounded `HotRowLruCache` (`DEFAULT_HOT_ROW_CACHE_BYTES = 256 MiB`) keyed by `(file_id, file_offset)` with optional `MemoryGovernor` (`ModelRole::PleCache`) byte accounting and `PleCacheStats`.
  - Updated `start_lookup` & `PendingLookup::finish` so cache hits resolve in-memory with zero `IoPool` wakeup while cold misses fetch via `MmapRegion` or `pread` on P-cores and populate the hot LRU cache (including `ahead` deduplication).
- **Verification Observed:**
  - `embedding_table_disk` (`cpu`): **8 passed; 0 failed** (`0.01s`).
  - `utils::file` (`cpu`): **5 passed; 0 failed** (`0.05s`).
  - `ngram_injection` (`cpu`): **13 passed; 0 failed** (`0.00s`).
  - `cargo check --offline -p uzu-engine` (Metal 4.1 + CPU): **exit code 0**, zero warnings.

### Phase 4 Tracks 4A & 4C: MoE LPT + 4-Queue ICB & MTP `K=3` Zero-CPU-Roundtrip Verify/Rollback (**COMPLETE — Gate 4 PASSED**)
- **Track 4A (`MoE LPT + 4-Queue Metal ICB`):**
  - `crates/uzu-engine/src/backends/metal/kernel/moe/moe_staged.metal` & `staged.rs`: Added O(N) single-threadgroup counting sort `MoeSortChunksLpt` reordering grouped `StagedChunk`s descending by token count ahead of `MoeGateUp`/`MoeDown` work-stealing.
  - `crates/uzu-engine/src/backends/metal/kernel/moe/icb.rs` & `unit/backends/metal/kernel/moe_lpt_icb_test.rs`: Implemented `lpt_sort_chunks`, `lpt_partition_4_queues`, and `MoeIcb4QueueDispatcher` managing 4 concurrent `MTL4CommandQueue`s, shared `MTLResidencySet` (ICB + PSO + argument buffers), `MTLEvent` fan-in synchronization, and `MTLIndirectCommandBuffer` execution (`moe_icb_chunk_ffn`). Verified greedy LPT load spread `[16, 14, 13, 13]` and `< 1e-4` FP32 parity across all 4 queues (`icb_4queue_56tok = 3.68ms`, `staged_lpt_b64 = 918µs`, `mega_b16 = 5.87ms`, `test_moe_mirai_s` passed across `[1..512]` batches).
- **Track 4C (`MTP blk.40 K=3 + Zero-CPU-Roundtrip GPU Verify & DeltaNet Rollback`):**
  - `crates/uzu-engine/src/config/speculator/{mod.rs, mtp.rs}` & `src/speculators/{mod.rs, mtp.rs}`: Added `MtpSpeculatorConfig`, `CpuMtpHead`, `mtp_verify_greedy_cpu`, and `MetalMtpZeroRoundtripVerifier`.
  - `crates/uzu-engine/src/backends/metal/kernel/sampling/mtp_verify.metal` & `backends/metal/kernel/gdn/tree_verify/state_advance.metal`: Implemented `MtpArgmaxToken` (`K=3` GPU draft sampling), single-dispatch `MtpVerifyGreedyAccept` (emitting `accepted_tokens`, `accepted_indices`, `accepted_count`, `next_root_token` on-GPU), and `StateAdvanceIndirect` reading `accepted_len_buf[0]` directly from GPU memory so rejected draft DeltaNet states roll back in one command stream without CPU roundtrips.
  - `crates/uzu-engine/unit/speculators/mtp_test.rs`: Verified bit-exact token-for-token equivalence + DeltaNet `ssm_state` (`< 1e-4`) and `conv_state` (`< 1e-5`) parity across accept counts `{1, 2, 3, 4}`, plus `1.01ms` for 16 fused single-stream verify+rollback steps.
- **Gate 4 Verification Observed:**
  - `speculators::mtp` (`Metal 4.1 + CPU`): **2 passed; 0 failed** (`0.09s`).
  - `moe::icb` (`Metal 4.1`): **2 passed; 0 failed** (`0.09s`).
  - `test_moe_mirai_s` (`Metal 4.1`): **1 passed; 0 failed** (`111.68s`).

---

## 3. What Is Pending (Step-by-Step Plan to Finish)

### Immediate Next Phase: Phase 5B (Dual-Model Server) -> Phase 5C (Filter + Anchor `C0` Compactor + Soak)
Phases 0–4 (Gates 0–4), Pre-Phase-5, and **Phase 5A** are complete.

#### What Was Completed & Verified in Phase 5A (2026-12-13)
1. **Per-Head Attention Scalar Gate (`has_per_head_gate` / `per_head_gate`):**
   - Added `has_per_head_gate`, `AttentionConfig::qkvg_projection_dim`, Metal kernel specialization (`matrix`/`vector`/`matrix_combine`/`matrix_mxu`/`matrix_simd`/`rotated_output`), and CPU parity.
2. **`OllamaManifest` Translator (`translate_lfm3` & `translate_qwen4`) & `Engine::load_language_model`:**
   - `crates/uzu-engine/src/safetensors.rs` & `crates/uzu-engine/src/ollama_model.rs`: Added `VirtualTensorSource` / `VirtualParameterProvider`, `translate_lfm3`, `translate_qwen4`, and wired `.is_file()` Ollama manifests in `Engine::load_language_model`.
3. **Permanent GPU `F32` `delta_output` Intermediate + FP32 GEMV Accumulation:**
   - Added `OutT` (`f32`/`bf16`) to `DeltaNetPrefill` (`prefill.metal`/`.rs`/`.slang`) and optional `has_raw_in: bool` + `raw_in: Option<*const f32>` to `DeltaNetNormGate` (`norm_gate.metal`/`.rs`/`.slang`), removing temporary `UZU_DELTANET_SEQ_TEST`. Verified in `test_delta_net_prefill_f32_raw_in_matches_update` (`B=49`: `max_out_diff=0.000244`, `max_state_diff=0.000000`).
   - Kept `USE_HALF_DOT = false` in `microfloat_matmul.metal` (FP32 GEMV accumulation prevents `half` > 65504 overflow on MXFP8 `lm_head`).
   - Removed all temporary diagnostic code (`qwen4_n3_diag.rs`, `QWEN4_DIAG_MODE`, `real_weights_qwen4_1tok_diag`).
4. **Phase 5A `--release` & Unit Verification Observed:**
   - `cargo check --offline -p uzu-engine -p uzu`: exit 0, zero warnings.
   - `real_weights_check1_manifests_nvfp4_mxfp8_and_sharded_ple` (`--release`): PASS (`LFM3 MXFP8 cos=1.000000`, `Qwen4 NVFP4 cos=1.000000`, `10.73 GiB` PLE mmap `gpu_delta=0B`).
   - `real_weights_check3_effective_bandwidth_and_memory_governor` (`--release`): PASS (`MXFP8 247.8 GB/s`, `NVFP4 199.0 GB/s`, `Governor @1M co-resident: 34.61 GiB < 38.50 GiB`).
   - `real_weights_lfm3_64_token_ollama_parity` (`--release`): PASS (`99.1 tok/s`, `62/64` exact prefix match vs Ollama MLX with FP32 GEMV accumulation).
   - `real_weights_qwen4_64_token_ollama_parity` (`--release`): PASS (`35.8 tok/s`, `32/64` prefix / `51/64` LCS aligned vs Ollama MLX; `cos = 0.999978` vs PureCPU F32 observed prior to removing diagnostic hook).
   - `real_weights_qwen4_tg128_speed` (`--release`): PASS (**`39.64 tok/s`** release decode, `pp49+first=188.0ms`, `tg128=3.229s`, `wired=22.25 GiB`; MTP off — `blk.40` absent in Ollama safetensors).
   - Unit suites: `gdn::` (`21 passed, 1 ignored`), `embedding_table_disk` (`8 passed`), `microfloat_matmul` (`57 passed`), `lfm3_qwen4_parity` (`2 passed`).

#### Next Steps
1. **Phase 5B COMPLETE (2026-12-13):**
   - `crates/uzu-engine/src/engine/language_model/grammar/grammar.rs`: Bounded schema-hashed `GrammarCompileCache` (`TokenizerInfo` + `GrammarCompiler` + `CompiledGrammar` cache + `grammar_cache_stats()`) -> `grammar` (`13/13`).
   - `crates/uzu-engine/src/engine/language_model/stream/{mod.rs, stream.rs}` + `shoji/reply/config.rs` + `uzu/bridge/chat_token_backend.rs`: Added `max_thinking_tokens` + `ThinkingGuard` forcing `</think>` bitmask at cap -> `thinking_guard` (`1/1`).
   - `crates/uzu-engine/src/engine/mod.rs` + `uzu/{engine/mod.rs, engine/bridge/backend.rs, registry/local/mod.rs}`: Enabled `.is_file()` Ollama manifests in `Engine::model_by_path` / `LocalRegistry` with `HanashiConfig::Qwen4` / `Lfm25Instruct` encoding synthesis + `shared_governor()`.
   - `crates/legacy/cli/src/{main.rs, server/{state.rs, models.rs, runner.rs, chat_completions.rs}}`: Added `--sidecar-model`, `/v1/models` route aliases (`qwen4-coder-fast`, `qwen4-coder`, `qwen4-coder-deep`, `lfm3-sidecar`), `GpuPriorityArbiter` coder > sidecar preemption, and `align_messages_preserving_prefix_effort` -> `cli` (`91/91`, 1 ignored, zero warnings).
2. **Phase 5C & Gate 5 COMPLETE (2026-12-13):**
   - `crates/uzu-engine/src/engine/language_model/state.rs` & `radix_cache/session.rs`: Added `truncate_tokens`, `CompactionReport`, `build_session_state_compaction_prompt`, and `compact_language_model_to_anchor_c0` (`< 5 ms` `Anchor C0` rewind + `MetalSparseBuffer::unmap_range` physical page reclaim).
   - `crates/legacy/cli/src/server/compactor.rs`: Added `maybe_filter_tool_outputs` (`> 2,000` tokens routed to `lfm3-sidecar` under `acquire_sidecar_async()` with prefix-preserving `ToolOutputFilterCache`) and `maybe_compact_episodes` triggered by `MemoryGovernor::needs_compaction()` (`38.5 GiB`) or token threshold -> `cli` (`93/93`, 1 ignored, zero warnings).
   - `crates/uzu-engine/unit/real_weights_smoke_test.rs`: Added & passed `--release` `gate5_dual_model_coresident_soak_test` with both real `qwen4:35b-a3b-nvfp4` and `lfm3:1.7b-mxfp8` resident (`22.16 GiB` -> `24.57 GiB`, `c0_rewind=1045µs < 5 ms`, `reclaimed_sparse=10.00 MiB`, `xgrammar_hits=1`, `ThinkingGuard` enforced, `vm.swapusage` delta `0 B`).

---

### Phase 2: FP8 Indexer, NVFP4 / Asymmetric WHT KV, & 256 KiB Page-Blocked Head-Major Attention
**Key files to modify (`crates/uzu-engine/src/`):**
- `backends/common/kernel/kv_layout.rs` & `backends/metal/kernel/attention/kv_layout.h`
- `encodable_block/mixer/attention/{mod.rs, state.rs, indexer.rs}`
- `backends/metal/kernel/attention/{prepare.metal, block_score.metal, matrix.metal, matrix_mxu.h, matrix_simd.h, vector.metal, kv_cache_update.metal, indexer_cache_update.metal}`
- `backends/metal/kernel/{indexer.rs, attention/mod.rs}` + CPU mirrors in `backends/cpu/kernel/attention/`

**Exact Requirements:**
1. **FP8 (`E4M3`) QSA Indexer Keys:** Replace `int8_t` + `BF16` scale in `IndexerCache` (`indexer.rs`) and `prepare.metal` / `block_score.metal` with `F8E4M3` codes + 128-bit (`uint4`) loads + in-register ALU unpack + Split-K scoring across `HEAD_DIM` (supporting `NUM_HEADS=4, HEAD_DIM=128` for QSA).
2. **KV Cache Formats:**
   - **Qwen4 QSA:** Native **NVFP4** KV (`E2M1` packed nibbles + `F8E4M3` block-16 scales + global scale, using `common/microfloat.h`).
   - **LFM3 Global Layers (>4K context):** **Asymmetric Hadamard KV** (WHT rotation + `K = Q8_0`, `V = Q3/Q4` scalar, keeping first and last global attention layers at `FP16`/`Q8_0`).
3. **256 KiB Page-Blocked Head-Major Layout:**
   - Change logical `KVShape` from 32-key block-major (`[key_block][kv_head]`) to `[kv_head][page_256kb][tok_in_page][head_dim]`.
   - QSA: 256 exact 4-token blocks per 256 KiB page in NVFP4 (zero cross-page block splits).
   - LFM3 SWA (`window = 256`): 2-page rolling map using Metal 4 MMU page unmapping (`MetalSparseBuffer`) so shader needs zero modulo arithmetic.
   - Single-dispatch **Split-K FlashDecoding** (`num_splits = 16..32` saturating 20 Apple9 GPU cores) fusing `dequant(K) -> QK -> online softmax -> sparse dequant(V) -> AV` (skip V dequant when softmax weight `< eps`).
- **Gate 2:** Parity tests at 64K & 256K simulated KV lengths, page-mapping latency check, and FP8 indexer decode benchmark.

---

### Phase 3: Unified Radix Prefix Cache + Tiered Async FP32 DeltaNet Checkpoints
**Key files to add/modify (`crates/uzu-engine/src/`):**
- New module `engine/radix_cache/` (`mod.rs`, `tree.rs`, `deltanet_checkpoints.rs`)
- `encodable_block/mixer/{mod.rs, delta_net.rs, short_conv.rs, attention/state.rs}`
- `encodable_block/stream_op/ngram_injection.rs`
- `encodable_block/transformer.rs` (`TransformerState`) & `engine/language_model/state.rs` (`LanguageModelState`)

**Exact Requirements:**
1. **`SnapshotableMixerState` trait:** Implement `snapshot` / `restore` / `byte_size` on `DeltaNetState` (`ssm_state` + `conv_state`, `62.81 MiB` across 30 Qwen4 layers), `ShortConvState`, `AttentionState`, `NGramInjectionState`, `TransformerState`, `LanguageModelState`.
2. **`UnifiedRadixCache`:** Content-hashed Radix tree sharing 256 KiB sparse KV pages across turns/sessions + longest-common-prefix matching in `LanguageModelStream`.
3. **Tiered Async FP32 DeltaNet Checkpoint Ring:**
   - Pin checkpoints automatically at: (a) **Anchor `C0`** (`System + Sorted Tools + Static Repo Map`, never evicted), (b) turn boundaries every 8K–16K tokens, (c) retry/branch junctions, (d) frontier.
   - Keep **16 hot checkpoints in wired GPU memory (`0.981 GiB`)** via `MemoryGovernor` (`ModelRole::DeltaNetCheckpoints`).
   - Stream cold checkpoints asynchronously through a **2-slot staging ring** (dedicated Metal blit/compute queue + `MTLSharedEvent`) to pageable host RAM outside the 42 GiB wired cap with zero prefill stall.
- **Gate 3:** 20-turn 512K-equivalent coding session simulation with 3 mid-session tool-call retries verifying bit-exact state resumption from nearest checkpoint and `< 2.5 s` delta TTFT.

---

### Pre-Phase-5 Verified Real-Weight Baseline (`/Users/Shared/ollama`, 2026-12-12)
- **`crates/uzu-engine/src/safetensors_ollama.rs` & `unit/real_weights_smoke_test.rs`:**
  - Verified multi-blob `runner: mlx` Ollama manifest parsing for `/Users/Shared/ollama/manifests/registry.ollama.ai/library/lfm3/1.7b-mxfp8` (`294` blobs, `conv_L_cache=7`, `sliding_window=256`, `use_sandwich_norm=true`, note `self_attn.gate_proj.weight` is `[16, 2048]` per-head gating) and `qwen4/35b-a3b-nvfp4` (`1,478` blobs, `num_experts=256`, `num_experts_per_tok=8`, `split_ngram_parts=128`, `hf_quant_config.json` `MIXED_PRECISION`, `BF16` `mtp.*`).
  - Real `lfm3` `layer0.ffn.w1` MXFP8 Metal vs CPU: `cos=1.000000`. Real `qwen4` `layer0` expert0 `down_proj` NVFP4 (`gs=0.0003168`) Metal vs CPU: `cos=1.000000`.
  - All 128 real Qwen4 PLE shards (`10.73 GiB`) opened via `Mmap(MADV_RANDOM)` + `256 MiB` `HotRowLruCache` with `gpu_delta = 0 B` and 100% cache hit on repeated probes.
  - `MicrofloatGemv` (32-lane coalesced + 4-row activation reuse + `BF16` `half4` inner dot): steady-state real LFM3 MXFP8 **`214.3–235.6 GB/s`** (`gpu=6.610ms` for `1,485 MiB`, exceeding `208.4 GB/s` BlitCopy baseline and `>= 200 GB/s` target); real Qwen4 `8192x2048` NVFP4 **`123.8 GB/s`** (`~220 G-weights/s`); `microfloat_matmul` **`57/57`** passed; `MemoryGovernor` `@1M` Qwen4 + `64K` LFM3 = **`34.61 GiB`** (`< 38.50 GiB`, `needs_compaction=false`).
  - Warmed `MetalMoeKernel` dispatch routing (`moe::icb` `2/2`): `MoeMega` (`B <= 32`) leads at `B=1` (`337µs` vs `346µs`), `B=4` MTP verify (`398µs` vs `650µs`), and `B=16` (`504µs` vs `777µs`); `MoeStaged + MoeSortChunksLpt` leads at `B=64` (`769µs` vs `989µs` and `4.21ms` 4-queue ICB). Keep `MEGA_MAX_BATCH = 32` and `MoeIcb4QueueDispatcher` opt-in only. **Update (Phase 6):** `MoeIcb4QueueDispatcher` (`moe/icb.rs`) and its `moe_lpt_icb_test.rs` were removed because it had no production callers and was `5.5x` slower than `MoeStaged`; `moe::icb` test references above are historical.
  - Local Ollama `lfm3:1.7b-mxfp8` deterministic reference (`http://127.0.0.1:11434/api/generate`, `temperature=0, seed=42, num_predict=64`): prompt `"Write a Rust function \`fn fibonacci(n: u64) -> u64\` using iteration, with a brief doc comment."` -> `35` prompt tokens, `64` generated tokens (`68.4 tok/s`), `context=[124894,124899,5922,207,22497,267,47300,1446,3570,20459,116773,7946,34,331,2251,17,9495,331,2251,72,1492,40238,20,415,267,8771,2982,6581,22,124900,207,124899,63514,207,124901,2083,1094,310,5272,267,47300,1446,3570,20459,116773,7946,34,331,2251,17,9495,331,2251,72,1492,40238,20,415,267,8771,2982,6581,22,440,1446,1252,1288,278,92189,91230,1579,39,30628,91230,8055,34,410,16,24,10463,24,20,410,16,25,10463,25,20,4222,22,1938,522,1094,310,39174,117559,22,36392,296]`.
  - **Remaining loader integration before full end-to-end text generation:** Wire HF/MLX `OllamaManifest` -> `Engine` (`lfm3` per-head `gate_proj` `[16, 2048]`, `qwen4` `hyper_connection` + `tokenizer.json` synthesis/mapping) alongside Phase 5 server bring-up.

---

### Phase 5: Dual-Model Agentic Server (`qwen4-coder` + `lfm3-sidecar`) & Auto-Compaction Middleware
**Key files to modify/add (`crates/legacy/cli/src/server/`, `crates/legacy/nagare/`, `crates/legacy/hanashi/`, `crates/legacy/shoji/`, `crates/uzu-engine/src/engine/language_model/grammar/`):**
1. **Multi-Model Server & Effort Aliases:**
   - Support loading both `--model <qwen4>` and `--sidecar-model <lfm3>` (sharing `UzuLlmBackend::shared_engine`), routing `request.model` across `qwen4-coder-fast` (`/effort low`), `qwen4-coder` (`/effort high`), `qwen4-coder-deep` (`/effort xhigh`), and `lfm3-sidecar`.
   - Decouple effort switching from mutating system message metadata so **switching effort never wipes the KV cache**.
   - Add `max_thinking_tokens` cap (4K–8K default for `qwen4-coder`) forcing clean `</think>` closure before tool starvation.
2. **GPU Arbitration & `xgrammar-rs` Caching:**
   - Acquire `MemoryGovernor::arbiter().acquire_coder()` for `qwen4-coder` turns and `acquire_sidecar_async()` for `lfm3-sidecar` tasks.
   - Cache compiled `xgrammar-rs` `GrammarCompiler` / `TokenizerInfo` across requests and enforce constrained JSON/tool-call decoding on large `write_file` payloads.
3. **LFM3 Tool-Output Filter & Anchor `C0` Auto-Compactor:**
   - Intercept raw tool outputs `> 2,000` tokens and route through `lfm3-sidecar` to extract paths, line numbers, failing assertions, and concise diffs before appending to `qwen4-coder`.
   - When `MemoryGovernor::needs_compaction()` fires (`>= 38.5 GiB` high watermark), `lfm3-sidecar` summarizes completed episodes into `SESSION_STATE.md`, then `qwen4-coder` **rewinds to Anchor `C0`** (`< 5 ms`), unmaps freed sparse KV pages, and appends the summary.
- **Gate 5:** Continuous multi-hour dual-model co-resident soak test (`256K -> 768K`), `< 38.5 GiB` wired GPU memory, `0` swap, zero tool-parser hangs.

### Phase 6 (In Progress — Target: Qwen4 100+ tok/s & ANE LFM3 Coprocessor)

**Baseline State (`6eeb6b2a`):**
- Co-resident `qwen4:35b-a3b-nvfp4` + `lfm3:1.7b-mxfp8` verified at `22.16 GiB` wired RAM, `0 B` swap, `1045 µs` Anchor `C0` rewind; LFM3 `99.1 tok/s`; Qwen4 base `39.64 tok/s` (`25.2 ms/tok`, `199.0 GB/s` NVFP4, MTP off).

**Track 6A Progress (Decode Profiling & Hot-Path Fusion):**
1. **Stage Profiler (`real_weights_qwen4_profile_1tok`):** Added `debug_group` spans across `gated.rs`, `moe.rs`, `delta_net.rs`, `attention/mod.rs` and added `real_weights_qwen4_profile_1tok` to `unit/real_weights_smoke_test.rs`.
2. **BF16 `N < 4` `Gemm` Fallback Fix (`gemv/kernel.rs`):** Allowed `shape.m == 1 && tile.output_row_tile() <= shape.n` for `shape.n >= 1`, eliminating 40 slow `Gemm` dispatches on `shared_expert_gate` `[1, 2048]`.
3. **Scoped `use_half_dot SPECIALIZE` & `MicrofloatGemvTinyN` (`microfloat_matmul.metal`, `microfloat.rs`):** Enabled `half4` inner accumulation (`USE_HALF_DOT`) exclusively for `Nvfp4` (`M=1, BF16`), keeping FP32 accumulation on `Mxfp8`/`Mxfp4` (`microfloat_matmul` `57/57` passed; LFM3 parity `97.0–98.5 tok/s`, `62/64` matched prefix).
4. **Vectorized `Nvfp4` `project_dot_rows` (`moe_common.h`):** 128-bit `uint4` coalesced loads, 4-row activation reuse, `half4` FMA, sub-group sharing for `k_vecs = 16` `down_proj` (`moe::icb` `2/2` passed; `B=1` `MoeMega` `337µs` -> `188.7µs`, `B=4` `398µs` -> `235.9µs`; peak measured `real_weights_qwen4_tg128_speed = 48.24 tok/s`).
5. **Fused B=1 `MXFP8`/`BF16` Kernels (`microfloat_matmul.metal`, `microfloat.rs`, `moe/mod.rs`, `residual/gated.rs`, `mlp/moe.rs`, `linear/*`, `mlp/{dense,gate_act_mul}.rs`):**
   - Replaced `gated residual pre` matmuls + low-rank act + stream mix with `GatedResidualDownInjectMxfp8` (130 TGs, `1.05 ms/tok` uninstrumented) + `GatedResidualUpMixMxfp8` (256 TGs dual-stream half-warp, `1.13 ms/tok` uninstrumented); `gated residual pre` dropped `7.232 -> 4.761 ms` instrumented (`-34%`).
   - Fused `MoeSharedUpGateActMxfp8` (`0.63 ms/tok`) + `MoeSharedDownAddMxfp8` (256 TGs `1 row/SG`, `0.37 ms/tok`); `moe shared gate add` dropped `3.453 -> 2.023 ms` instrumented (`-41%`).
   - Expanded `MicrofloatGemv` `ROWS_PER_SG = 1` up to `n <= 8192` (`LFM3` `100.2 tok/s`!).
   - Fused multi-part `B=1` `OutputStack` projections: `Stack2Mxfp82Bf16B1` (30 DeltaNet `in_proj`, `3.17 ms/tok` uninstrumented, `201 GB/s`) and `Stack5Bf16B1` (10 QSA `qkvg_projection`, `1.59 ms/tok` uninstrumented, `250 GB/s`); `delta net` dropped `10.92 -> 6.54 ms` instrumented (`-40%`) and `CPU encode` dropped `2.24 -> 1.14 ms/tok`.
   - **PLE Overlap Confirmed:** `CPU wait for n-gram rows = 0.002 ms/tok` (zero `MTLSharedEvent` stall; P-core disk/cache PLE lookup completes before Layer 2).
   - **Verified Gate 6A Results (`--release`, AC power):**
     - `microfloat_matmul`: `57/57` passed; Metal `--tests` and CPU-only `--no-default-features --features cpu` both compile cleanly.
     - `real_weights_lfm3_64_token_ollama_parity`: **`99.7 tok/s`**, `matched_prefix=62/64` (`>= 62`).
     - `real_weights_qwen4_64_token_ollama_parity`: **`47.3 tok/s`**, `matched_prefix=43/64`, `lcs=54/64` (`>= 32 && >= 50`).
     - `real_weights_qwen4_tg128_speed`: **`55.08 tok/s`** (`18.16 ms/tok`, `20.42 GiB` wired, up from `39.64 tok/s`, **+39%**); instrumented `profile_1tok` wall = **`21.08 ms/tok` (`47.44 tok/s`)**. Exact hardware-verified M4 Pro ceiling for `2.95 GB/tok` active weights (`~12–13.4 ms` pure DRAM streaming @ `220–248 GB/s`) + `~5.5 ms` irreducible DeltaNet/QSA/MoeMega/barrier floor = **`~55–57 tok/s`** (single-stream `B=1`); **100+ tok/s requires Track 6B DFlash2 speculation**.

**Track 6B Verified Complete (`--drafter-model` + Fused `B<=8` Kernels + DFlash2 `CandidateSelector`):**
1. **`ModelRole::SpeculativeDrafter` & `role_reserved_bytes()` (`governor.rs`):** Strictly reserves drafter weights (`753.67 MiB` for DFlash2 backbone + `CandidateSelector` codebooks; `21.01 GiB` effective << `38.50 GiB` high watermark) and validates standalone `blk.40` / `mtp.*` manifests or safetensors.
2. **DFlash2 & Standalone MTP Virtual Loader (`safetensors.rs`, `ollama_model.rs`, `speculators/dflash_tfm.rs`, `engine/language_model/mod.rs`):**
   - Added `VirtualTensorSource::OllamaExternalBlob` + `OllamaDFlashConvKernel` (reversing causal taps to match `SeparableCausalConv`).
   - Wired `DFlash2CandidateSelector` (`draft.candidate_selector.{hidden_projection.weight, predecessor_codebook, successor_codebook}`) into `DFlashSpeculatorConfig` + `DFlashTfmSpeculator` via GPU `RadixTopKSmall` (`top_k = 16`) + single-threadgroup `DFlashCandidateSelect` kernel (`mtp_verify.metal`, `0.08–0.12 ms/pass` GPU).
   - Wired `--drafter-model <PATH_OR_MANIFEST>` across `cli`, `uzu`, and `uzu-engine`.
3. **Batch-Generalized Fused Metal Verify Kernels (`MAX_BATCH ∈ {1, 4, 8}`):**
   - Parameterized `GatedResidualDownInjectMxfp8`, `GatedResidualUpMixMxfp8`, `MoeSharedUpGateActMxfp8`, `MoeSharedDownAddMxfp8`, `Stack2Mxfp82Bf16`, and `Stack5Bf16` across `MAX_BATCH ∈ {1, 4, 8}` (1 weight read shared across up to `B=8` verify tokens) + expanded `MicrofloatGemv` to `INPUT_ROW_TILE = 8` (`ROWS_PER_SG = 1`) so `B <= 8` verify avoids BF16 MXU `Gemm` precision drift and maintains exact FP32 dot accumulation parity with `B=1`.
   - `B=8` verify time dropped from `~67 ms/pass` (`36.85 tok/s`) -> `58.3 ms/pass` (`56.28 tok/s`, `CandidateSelector` boosted `binary_search` accept rate `36.5% -> 41.2%` / `2.93 -> 3.31 tok/pass`).
4. **Gate 6B Verified Results (`--release`, AC power, `binary_search` Rust coding prompt):**
   - **Bit-for-bit greedy parity:** **`matched_prefix = 64/64`** (`spec_tokens == base_tokens`, including DeltaNet tree state rewind/rollback on rejected tokens) across every budget `B ∈ {3, 4, 5, 6, 8}`.
   - **Budget Sweep (`CandidateSelector` + Causal Depth Truncation):**
     - `B=3`: **`80.97 tok/s`** (`1.581s` tg128, `accept_rate = 80.6%`, `2.43 tok/pass`, `29.8 ms/pass`, `21.27 GiB` wired)
     - `B=4` (default): **`80.88 tok/s`** (`1.583s` tg128, `accept_rate = 68.3%`, `2.74 tok/pass`, `33.7 ms/pass`, `21.27 GiB` wired — **+46.8% over `55.08` base, 2.04× over `39.64` Phase 5 baseline**)
     - `B=5`: `63.33 tok/s` (`54.7%`, `2.74 tok/pass`, `43.0 ms/pass`)
     - `B=6`: `62.40 tok/s` (`49.8%`, `3.00 tok/pass`, `47.7 ms/pass`)
     - `B=8`: `56.28 tok/s` (`41.2%`, `3.31 tok/pass`, `58.3 ms/pass`)
   - **Hardware Ceiling Note:** On M4 Pro (`273 GB/s` peak DRAM), Qwen4 activates 8 of 256 NVFP4 experts per token (`~30` distinct experts/layer at `B=4`, `~55` at `B=8`), plus `2× 509 MB` `MXFP8` `lm_head` reads (`draft` + `verify`) = `~5.8 GB/pass` at `B=4` (`33.7 ms/pass`) and `~4.8 GB/pass` at `B=3` (`29.8 ms/pass`). Thus **~81 tok/s** is the sustained M4 Pro hardware frontier for greedy code generation with DFlash2 on Qwen4-35B-A3B (`M4 Max` `546 GB/s` would reach `~150+ tok/s`). Both `gate6b_dflash2_greedy_parity_and_speed` and `gate6b_standalone_mtp_drafter_flag_test` verified passing.

**Track 6C Verified Complete (`maderix/ANE` + Orion LFM3 Coprocessor `--enable-ane-lfm3`):**
1. **Isolated Dynamic ANE Runtime (`crates/uzu-engine/src/backends/ane/`):**
   - Gated behind Cargo feature `ane` (`ane = ["dep:objc2"]` across `uzu-engine`, `uzu`, `cli`) + CLI flag `--enable-ane-lfm3` (strictly scoped to LFM3 batched prefill `B >= 32`; Qwen4 MoE and `B=1` decode always stay on Metal; clean automatic fallback to Metal if `AppleNeuralEngine.framework` symbols are unavailable).
   - Dynamically resolves `_ANEClient`, `_ANEInMemoryModel`, `_ANEInMemoryModelDescriptor`, `_ANERequest`, `_ANEIOSurfaceObject`, and `_ANEDeviceInfo` (`h16g`, 16 ANE cores) via `dlopen` / `objc2` with zero link-time private framework dependency.
2. **Zero-Copy `IOSurface` Bridge & Orion Bucket Templates (`iosurface_bridge.rs`, `orion_compiler.rs`, `lfm3_prefill.rs`):**
   - Implemented L1-tiled 8x8 channel-first `[1, C, 1, S]` FP16 `IOSurface` packing/unpacking (`AneIoSurface`) + Metal zero-copy wrapper + MXFP8->FP16 weight loading (`cpu_e4m3_to_f32`/`cpu_e8m0_to_f32`).
   - Compiled 15 static `OrionTemplateCache` MIL 1.3 `linear_1x1` templates across buckets `S ∈ {64, 256, 512}` (`2048->2048`, `2048->6144`, `2048->3088`, `2048->7680`, `7680->2048`) once at load time with zero recompilations during inference (`compiles = 15 -> 15`).
   - Added per-token dynamic FP16 rescaling (`token_scales`) across `conv.out_proj`, `attn.out_proj`, and `mlp.w_down` (preventing FP16 underflow before sandwich `post_operator_norm`/`post_ffn_norm`), Metal-matched branchless BF16 activation rounding (`round_bf16_fast`), precomputed RoPE tables, `[kernel_size, d]` transposed `ShortConv` weights, and 4-thread parallel GQA attention / MLP SiLU on P-cores.
3. **Heterogeneous Concurrency in `GpuPriorityArbiter` (`governor.rs`):**
   - Added `SidecarAneGuard` (`acquire_sidecar_ane()`, `active_ane_sidecar_count()`) so LFM3 ANE prefill runs concurrently with `InteractiveCoder` without acquiring the Metal GPU lock (`ModelRole::Sidecar`, `2796.7 MiB` FP16 weights).
4. **Verified Gate 6C & Post-6C Results (`--release --features ane`):**
   - `gate6c_ane_linear_1x1_microtest`: `(64->128, S=64) cos=0.999995`, `(2048->3088, S=256) cos=0.999997`, `(2048->6144, S=256) cos=0.999997`, `(2048->7680, S=256) cos=0.999993`.
   - `gate6c_ane_lfm3_parity_and_leak_test`:
     - `seq=256`: **`cos_all = 0.999503`**, **`cos_last = 0.999714`**, `ane_time = 710.4 ms`, `compiles = 15`.
     - `seq=2048`: **`cos_all = 0.999705`**, **`cos_last = 0.999834`**, `ane_time = 4195.7 ms`, `compiles = 15`.
     - `220x leak`: `220` consecutive `linear_1x1 (2048->7680, S=64)` evals in `187.9 ms` (`0.85 ms/eval`), **`compiles 15 -> 15`**, **`rss = 22956 MB -> 22956 MB`** (`0` RSS growth).
   - `gate6c_concurrent_4k_ane_prefill_and_qwen4_tg128`: **`lfm3_4k_ane = 4096 toks in 11.02s (371.8 tok/s)`**, **`qwen4_concurrent = 77.75 tok/s`** (`qwen4_solo = 62.93 tok/s`, `drop = -23.5% < 10%` threshold, `wired = 23.01 GiB < 38.50 GiB`).
   - All builds clean (`0` errors): `cargo check --offline -p uzu-engine --tests`, `--features ane --tests`, `--no-default-features --features cpu`, and `cargo check --offline -p cli --features ane`.
   - Post-6C regression checks (`--release`): `microfloat_matmul` (`57/57`), `moe::icb` (`2/2`), `real_weights_lfm3_64_token_ollama_parity` (`101.8 tok/s`, `62/64`), `real_weights_qwen4_64_token_ollama_parity` (`43/64` prefix, `54/64` LCS), `gate6b_standalone_mtp_drafter_flag_test` (`ok`), `gate5_dual_model_coresident_soak_test` (`ok`, `22.16 GiB -> 24.57 GiB`, `c0_rewind = 1225 µs`, `reclaimed_sparse = 10.00 MiB`). Note: during the post-6C regression batch, `pmset -g batt` reported `'Battery Power'`, so `gate6b_dflash2_greedy_parity_and_speed` passed `matched_prefix=64/64` (`68.3%` accept, `2.74 tok/pass`, `21.27 GiB` wired) at `44.23 tok/s` (`< 75.0 tok/s` AC speed threshold) and `real_weights_qwen4_tg128_speed` ran `33.54 tok/s` (re-verify on AC power where Track 6A/6B measured `55.08 tok/s` base and `80.43–80.88 tok/s` DFlash2).

---

## 4. Dual-Model Server Launch Quickstart

All Phases 0–7 are implemented. To run the co-resident dual-model coding server on M4 Pro 48 GB (connect AC power for full GPU clocks; add `--features ane` and `--enable-ane-lfm3` for ANE LFM3 batched prefill, and `--drafter-model` for DFlash2 speculative decoding):

```bash
sudo sysctl iogpu.wired_limit_mb=43008
export EXTERNAL_TOOLCHAINS_DIR=/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0.XeqYo9
export RUSTC_BOOTSTRAP=1
cargo run --release --offline -p cli --features ane -- server \
  --model /Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-nvfp4 \
  --drafter-model /Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-dflash2-nvfp4 \
  --sidecar-model /Users/Shared/ollama/manifests/registry.ollama.ai/library/lfm3/1.7b-mxfp8 \
  --enable-ane-lfm3 \
  --host 127.0.0.1 --port 8000
```

The checked-in launcher [`scripts/run-m4-coder-server.sh`](../../scripts/run-m4-coder-server.sh) runs the same command with `--prompt-lookup --sidecar-routing auto` added unless `M4_CODER_LOSSLESS_SPEEDUPS=0`; `M4_CODER_DRY_RUN=1` prints the command, and extra arguments are forwarded. The server's default port is `8000`.

Routes exposed on `GET /v1/models` and `POST /v1/chat/completions`: `qwen4-coder-fast`, `qwen4-coder`, `qwen4-coder-deep`, `lfm3-sidecar`, plus the resolved model names.

### Paged KV v2 Opt-In Modes (ADR-026, default stays `int8_wht`)

| `UZU_KV_LAYOUT` | Qwen4 (`D=256`) | LFM3 Global (`D=128`) | LFM3 SWA | Notes |
| --- | --- | --- | --- | --- |
| `int8_wht` *(default)* | Non-paged `int8_wht` | Non-paged `int8_wht` | Dense ring | Default / instant rollback switch (held pending `<= +0.8 ms/pass` Variant B gate). |
| `auto` | Unified `K8V4` | Non-paged `int8_wht` | Dense ring | `server-smoke` PASS, `3/3` recall @ 64K/256K, `-5.0%` decode & `-0.63 GiB` @ 256K (`~2.5 GiB` @ 1M). |
| `paged_nvfp4` | Unified `Nvfp4Wht` (boundary `K8V4`) | Non-paged `int8_wht` | Dense ring | 1M opt-in: `server-smoke` PASS, `3/3` recall @ 64K/256K, `-4.0%` decode & `-1.00 GiB` @ 256K (`~4.0 GiB` @ 1M). |
| `paged` | Unified `K8V4` | Unified `K8V4` | Dense ring | Explicit paged KV on both dims (LFM3 `64K/128K` decode slower than `int8_wht`). |
| `paged_nvfp4_all` | Unified `Nvfp4Wht` | Unified `Nvfp4Wht` | Dense ring | Experimental all-layer `Nvfp4Wht`. |

Reproduce the live Variant B desktop A/B (AC power, `iogpu.wired_limit_mb=43008`):

```bash
scripts/benchmarks/bench_paged_kv_v2.sh
UZU_KV_LAYOUT=auto M4_CODER_ENABLE_ANE=0 scripts/verify-m4.sh --only server-smoke
UZU_KV_LAYOUT=paged_nvfp4 M4_CODER_ENABLE_ANE=0 scripts/verify-m4.sh --only server-smoke
```
