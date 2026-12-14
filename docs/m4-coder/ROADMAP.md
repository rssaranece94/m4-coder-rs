# `m4-coder-rs` Implementation Roadmap & Verification Gates

Execution rule: **Never advance past a phase until its verification gate passes and is recorded here.**

---

## Phase 0: Local Documentation, Baseline Build & Memory Governor
- [x] Clone fork & inspect `uzu-engine` v0.7.14 codebase across Metal 4, mixers, server, PLE, and speculators.
- [x] Create local documentation suite under `docs/m4-coder/`.
- [x] Verify baseline `uzu-engine` Metal 4 build & unit tests pass on this M4 Pro host.
- [x] Implement `MemoryGovernor` (42 GiB wired cap / 38.5 GiB active watermark, dual-model budget tracking, priority arbitration) and shared `Engine` registry support.
- **Gate 0:** PASSED (2026-12-12) — `uzu-engine` Metal 4.1 + `uzu` build cleanly; `7 passed; 0 failed` (`uzu_engine::engine::governor::tests::*`) on Metal+CPU; `shared_engine_reuses_same_engine_and_governor` passed.

## Phase 1: 128-Bit NVFP4/MXFP8 Dense Matmul & LFM3/Qwen4 Bring-Up
- [x] Add `NVFP4` (`bits=4, gs=16`), `MXFP4` (`bits=4, gs=32`), & `MXFP8` (`bits=8, gs=32`) dense `Linear` / `WeightMatrix` support (`microfloat_matmul.metal` GEMV/GEMM with 128-bit `uint4` coalesced loads, pure ALU bit-shift dequantization in `common/microfloat.h`, 4-block unrolling, `MatmulDOps`, `MatmulGather`, and CPU parity reference).
- [x] Verify/extend `ShortConv` (`conv_L_cache = 7`), Sandwich RMSNorm, Dual-RoPE, and remove `UnsupportedVisionRoPE` restriction for 1D/Dual-RoPE VLMs (`LFM3-VL-2B`), plus add `sequential_rope_position_after_image` test.
- [x] Add `microfloat_matmul_test` and `lfm3_qwen4_parity_test` (synthetic LFM3 & Qwen4 block CPU-vs-Metal prefill+decode parity).
- **Gate 1:** PASSED (2026-12-12) — On Metal 4 + CPU: `microfloat_matmul` (`57 passed; 0 failed`), `short_conv` (`63 passed; 0 failed`), `lfm3_qwen4` (`2 passed; 0 failed`, `cosine_similarity > 0.9995`), `sequential_rope_position_after_image` (`1 passed; 0 failed`).

## Phase 2: FP8 Indexer, NVFP4 / Asymmetric WHT KV, & Page-Blocked Head-Major Attention
- [x] Implement **FP8 (`F8E4M3`)** Indexer key storage + 128-bit (`uint4`) coalesced loads + Split-K `IndexerScoreSplitKFp8` / `IndexerScoreReduceFp8` + `IndexerPrepareFp8` / `IndexerCacheUpdateFp8` (`indexer_fp8.metal`, wired into `IndexerKernel` & `Indexer`).
- [x] Implement `SparseBuffer::{map_range, unmap_range, mapped_page_count}` with hardware MMU unmapping (`MTLSparseTextureMappingMode::Unmap`) in `MetalSparseBuffer` and single-page `MetalHeapPage::split_pages`.
- [x] Implement `PageBlockedHeadMajorLayout` (`256 KiB` pages, `[kv_head][page][tok_in_page]`, zero cross-page 4-token block splits), **NVFP4 KV** (`Qwen4`), **Asymmetric Hadamard KV (`K=Q8_0, V=Q4/Q3`)** (`LFM3`), and single-dispatch **Split-K FlashDecoding (`16..32` splits)** with `V`-dequant skip `< 1e-4` (`paged_kv.metal` + CPU reference).
- **Gate 2:** PASSED (2026-12-12) — On Metal 4 + CPU: `paged_kv` (`5 passed; 0 failed`, including rolling 2-page MMU `unmap_range`, NVFP4 dense & sparse `cos > 0.999`, Asymmetric WHT Q8/Q4/Q3 + V-skip, Split-K 4096 & 64K sparse), `indexer_fp8` (`4 passed; 0 failed`, 64K tok `46.3us` / 256K tok `109.0us` e2e), `kernel_test` (`3 passed; 0 failed`, zero regressions).

## Phase 3: Unified Radix Prefix Cache + Tiered Async FP32 DeltaNet Checkpoints
- [x] Implement `SnapshotableMixerState` (`snapshot_cpu`, `restore_cpu`, `snapshot_to_gpu`, `restore_from_gpu`, `rewind_kv`, `recurrent_byte_sizes`) on `DeltaNetState`, `ShortConvState`, `AttentionState` (including `IndexerCache` unpooled tail & `SparseBuffer::unmap_range` page reclaim), `NGramInjectionState`, `DFlashState`, `TransformerState`, and `LanguageModelState`.
- [x] Implement `UnifiedRadixCache` (`radix_cache/tree.rs`) with content-hashed radix edges, `Anchor C0` (`PinnedAnchorC0`) non-eviction, 8K–16K `PeriodicBoundary`, `BranchJunction` divergence tracking, and ancestor-checkpoint prefix matching.
- [x] Implement `TieredCheckpointManager` (`radix_cache/checkpoints.rs`) with 16 hot wired GPU slots (`MemoryGovernor` `ModelRole::DeltaNetCheckpoints`) + 2-slot `GlobalBufferCpuGpu` async offload staging ring to pageable host RAM (`Tier 2`) + `HybridPrefixCoordinator` (`radix_cache/session.rs`).
- **Gate 3:** PASSED (2026-12-12) — On Metal 4 + CPU: `radix_cache` (`4 passed; 0 failed`, `3.35s`, including `gate3_20_turn_coding_session_with_retries_and_c0_rewind` with 3 mid-session tool-call retries, bit-exact resumption, and `< 5 ms` `Anchor C0` rewind) and `state_snapshot` (`4 passed; 0 failed`, `0.64s`, including `MetalSparseBuffer` physical page reclaim).

## Phase 4: LPT/ICB MoE, Async PLE LRU Cache, & Zero-CPU-Roundtrip MTP `K=3`
- [x] Add LPT descending chunk sort (`MoeSortChunksLpt` in `moe_staged.metal` / `staged.rs`) + 4-queue Metal ICB (`MTLIndirectCommandBuffer` + 4 `MTL4CommandQueue`s + `MTLEvent` sync in `moe/icb.rs`) dispatch path and benchmark vs `MoeMega`.
- [x] Implement NVMe `mmap` (`MADV_RANDOM`) + **256 MiB DRAM hot-bigram LRU cache** (`ModelRole::PleCache`) + P-core (`QOS_CLASS_USER_INITIATED`) async PLE/NGram I/O worker QoS (`utils/file.rs`, `embedding_table_disk.rs`, zero-wakeup hit path).
- [x] Implement **MTP `blk.40` (`K=3`)** speculator (`config/speculator/mtp.rs`, `speculators/mtp.rs`) + single-command-stream **GPU Verify/Accept/DeltaNet Rollback** (`mtp_verify.metal`, `StateAdvanceIndirect` in `state_advance.metal`, zero CPU roundtrips per step).
- **Gate 4:** PASSED (2026-12-12) — On M4 Pro Metal 4.1 + CPU: `speculators::mtp` (`2 passed; 0 failed`, `0.09s`, bit-exact token-for-token greedy + DeltaNet `ssm_state`/`conv_state` rollback equivalence, `16_steps_single_stream = 1.01ms`), `moe::icb` (`2 passed; 0 failed`, `0.09s`, 4-queue ICB `< 1e-4` FP32 parity, `mega_b16 = 5.87ms`, `staged_lpt_b64 = 918µs`, `icb_4queue_56tok = 3.68ms`), `test_moe_mirai_s` (`1 passed; 0 failed`, `111.68s`), plus Milestone 4.1 (`embedding_table_disk` 8/8, `utils::file` 5/5, `ngram_injection` 13/13).

## Pre-Phase-5 Real-Weight Validation (`/Users/Shared/ollama`)
- [x] Implement `OllamaManifest` & `OllamaShardedPleTable` (`crates/uzu-engine/src/safetensors_ollama.rs`) for multi-blob `runner: mlx` Ollama manifests + 128-shard PLE mmap (`MADV_RANDOM`, `0 B` GPU wired) + `256 MiB` `HotRowLruCache`.
- [x] Optimize `MicrofloatGemv` (`microfloat_matmul.metal`) to 32-lane coalesced K-reduction, 4-row activation reuse, `simd_sum`, and `half4` inner dot (`AT=BF16, DT=BF16`) while preserving FP32 parity for `DT=F32`.
- [x] Benchmark warmed `MetalMoeKernel` (`MoeMega` for `B<=32` decode/MTP-verify vs `MoeStaged + MoeSortChunksLpt` for `B>32`) and keep `MoeIcb4QueueDispatcher` opt-in (`5.5x` slower than `MoeStaged` at `B=56..64`).
- [x] Verify co-resident `MemoryGovernor` headroom at 1M Qwen4 + 64K LFM3 and record Ollama `lfm3:1.7b-mxfp8` deterministic greedy reference (`temperature=0, seed=42`).
- **Pre-Phase-5 Gate:** PASSED (2026-12-12) — On real `/Users/Shared/ollama` weights & M4 Pro Metal 4.1: `safetensors_ollama` (`2 passed; 0 failed`: real `lfm3` `layer0.ffn.w1` MXFP8 `cos=1.000000`, real `qwen4` `layer0` expert0 `down_proj` NVFP4 `gs=0.0003168` `cos=1.000000`, `10.73 GiB` 128-shard PLE mmap `gpu_delta=0B`, LFM3 MXFP8 peak steady-state **`235.6 GB/s`** (`214.3–235.6 GB/s`, beating `208.4 GB/s` BlitCopy baseline and `>= 200 GB/s` target), Qwen4 `8192x2048` NVFP4 **`123.8 GB/s`** (`~220 G-weights/s`), `MemoryGovernor` `@1M` co-resident **`34.61 GiB < 38.50 GiB`**, `microfloat_matmul` (`57 passed; 0 failed`), `moe::icb` (`2 passed; 0 failed`: `B=1` `Mega 337µs` / `Staged 346µs`, `B=4` `Mega 398µs` / `Staged 650µs`, `B=16` `Mega 504µs` / `Staged 777µs`, `B=64` `Staged 769µs` / `Mega 989µs` vs `icb_4queue_56tok 4.21ms`).

## Phase 5: Dual-Model Agentic Server & Auto-Compaction Middleware
- [ ] Wire full HF/MLX multi-blob `OllamaManifest` -> `LanguageModel` loader adapter (including `lfm3` per-head `self_attn.gate_proj` `[16, 2048]`, `qwen4` `hyper_connection` / `MIXED_PRECISION` + `tokenizer.json` mapping) for end-to-end generation parity against Ollama.
- [ ] Multi-model co-resident server (`qwen4-coder`, `qwen4-coder-fast`, `qwen4-coder-deep`, `lfm3-sidecar`) sharing one `Engine` + priority GPU arbiter.
- [ ] Effort aliases without KV wipe + `max_thinking_tokens` guard + `xgrammar-rs` grammar cache & constrained tool-call decoding.
- [ ] LFM3 tool-output pre-filter (>2K tokens) + Anchor `C0` checkpoint-anchored auto-compactor triggered by `MemoryGovernor` watermark.
- **Gate 5:** Dual-model co-resident integration & soak tests verify `< 38.5 GiB` wired memory, `0` swap, non-hanging tool parsing, and Anchor `C0` rewind compaction.

---

## Live Progress Log
- **2026-12-12 (Baseline & Gate 0):** Repo cloned (`uzu` v0.7.14 fork), local MetalToolchain (`27B47`, `metal 32023.922`) & Cargo cache verified, `uzu-engine` CPU + Metal 4.1 builds verified, local docs created under `docs/m4-coder/`. Implemented `MemoryGovernor` + `GpuPriorityArbiter` + shared `Engine` registry (`7 passed` `governor` Metal+CPU tests, `1 passed` `shared_engine` test).
- **2026-12-12 (Gate 3):** Implemented `SnapshotableMixerState` + `TransformerState`/`LanguageModelState` snapshot/restore & sparse KV unmap (`state_snapshot`: `4 passed`), `UnifiedRadixCache` + `TieredCheckpointManager` (16 hot GPU slots + 2-slot async host staging ring) + `HybridPrefixCoordinator` (`radix_cache`: `4 passed`, including 20-turn coding session with 3 tool-call retries and `< 5 ms` `Anchor C0` rewind on Metal 4 + CPU). Ready to start Phase 4.
- **2026-12-12 (Gate 4 — Phase 4 Complete):** Completed Track 4A (`MoeSortChunksLpt` O(N) counting sort in `moe_staged.metal` + `MoeIcb4QueueDispatcher` across 4 `MTL4CommandQueue`s + `MTLIndirectCommandBuffer` in `moe/icb.rs`) and Track 4C (`MtpSpeculatorConfig`, `CpuMtpHead`, `MtpArgmaxToken` + `MtpVerifyGreedyAccept` in `mtp_verify.metal`, and `StateAdvanceIndirect` in `state_advance.metal` for zero-CPU-roundtrip DeltaNet state commit/rollback). Verified on M4 Pro Metal 4.1: `speculators::mtp` (2/2, `1.01ms` for 16 single-stream verify+rollback steps), `moe::icb` (2/2, `staged_lpt_b64 = 918µs` vs `mega_b16 = 5.87ms`, `icb_4queue_56tok = 3.68ms`), `test_moe_mirai_s` (1/1 across `[1..512]` batches).
- **2026-12-12 (Pre-Phase-5 Real-Weight & Bandwidth Gate):** Validated real `/Users/Shared/ollama` blobs (`lfm3:1.7b-mxfp8` 294 blobs / `config.json`, `qwen4:35b-a3b-nvfp4` 1,478 blobs / `config.json` + `hf_quant_config.json` + 128-shard `10.73 GiB` PLE via `MADV_RANDOM` mmap with `0 B` wired GPU memory). Refactored `MicrofloatGemv` to 32-lane coalesced loads + 4-row activation reuse + `BF16` `half4` inner dot (`235.6 GB/s` MXFP8, `123.8 GB/s` NVFP4 = `~220 G-weights/s`, `microfloat_matmul` `57/57`). Warmed MoE benchmark confirmed `MoeMega` wins `B=1..32` (`B=4` MTP verify `398µs` vs `650µs` Staged) while `MoeStaged + LPT` wins `B=64` (`769µs` vs `4.21ms` 4-queue ICB). Recorded Ollama `lfm3:1.7b-mxfp8` deterministic greedy reference (`35` prompt + `64` generated tokens @ `68.4 tok/s`). Ready for Phase 5!
