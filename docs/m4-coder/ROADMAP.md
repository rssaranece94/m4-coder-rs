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
- [ ] Implement **FP8 (`E4M3`)** Indexer key storage + 128-bit load Split-K `AttentionBlockScore` kernel.
- [ ] Implement **NVFP4 KV** (`Qwen4`) and **Asymmetric Hadamard KV (`K=Q8_0, V=Q3/Q4`)** (`LFM3`).
- [ ] Implement **256 KiB Page-Blocked Head-Major (`[kv_head][tok_in_page][head_dim]`)** Metal 4 sparse KV layout (256 blocks/page NVFP4 QSA, 2-page rolling MMU unmap for LFM3 SWA) + single-dispatch Split-K FlashDecoding (`16..32` splits, V-dequant skip `< eps`).
- **Gate 2:** Parity & page-boundary tests at 64K & 256K simulated/synthetic KV lengths; zero page-mapping latency spikes; bandwidth/tok/s microbenchmark meets target.

## Phase 3: Unified Radix Prefix Cache + Tiered Async FP32 DeltaNet Checkpoints
- [ ] Implement `SnapshotableMixerState` (`snapshot` / `restore`) on `DeltaNetState`, `ShortConvState`, `AttentionState`, `NGramInjectionState`, `TransformerState`, `LanguageModelState`.
- [ ] Implement `UnifiedRadixCache` (content-hashed prefix tree sharing paged KV blocks across turns/requests).
- [ ] Implement **Tiered Async DeltaNet Checkpoint Manager**: Anchor `C0`, 8K–16K turn boundaries, branch/retry junctions, frontier; 16 hot wired GPU slots (`0.97 GiB`) + 2-slot async staging ring to pageable host RAM.
- **Gate 3:** Multi-turn 512K-equivalent session simulation with 3 mid-session tool-call retries verifies bit-exact state resumption from nearest checkpoint and fast delta prefill (< 2.5 s TTFT target).

## Phase 4: LPT/ICB MoE, Async PLE LRU Cache, & Zero-CPU-Roundtrip MTP `K=3`
- [ ] Add LPT descending chunk sort + 4-queue Metal ICB (`MTLIndirectCommandBuffer`) dispatch path to MoE and benchmark vs `MoeMega`.
- [ ] Implement NVMe `mmap` (`MADV_RANDOM`) + **256 MiB DRAM hot-bigram LRU cache** + P-core (`QOS_CLASS_USER_INITIATED`) async PLE prefetcher synced via `MTLSharedEvent`.
- [ ] Implement **MTP `blk.40` (`K=3`)** speculator + single-command-stream **GPU Verify/Accept/DeltaNet Rollback** (zero CPU roundtrips per step).
- **Gate 4:** Bit-for-bit greedy equivalence between MTP `K=3` and base decode (including rejected draft DeltaNet rollback) + throughput benchmarks.

## Phase 5: Dual-Model Agentic Server & Auto-Compaction Middleware
- [ ] Multi-model co-resident server (`qwen4-coder`, `qwen4-coder-fast`, `qwen4-coder-deep`, `lfm3-sidecar`) sharing one `Engine` + priority GPU arbiter.
- [ ] Effort aliases without KV wipe + `max_thinking_tokens` guard + `xgrammar-rs` grammar cache & constrained tool-call decoding.
- [ ] LFM3 tool-output pre-filter (>2K tokens) + Anchor `C0` checkpoint-anchored auto-compactor triggered by `MemoryGovernor` watermark.
- **Gate 5:** Dual-model co-resident integration & soak tests verify `< 38.5 GiB` wired memory, `0` swap, non-hanging tool parsing, and Anchor `C0` rewind compaction.

---

## Live Progress Log
- **2026-12-12 (Baseline & Gate 0):** Repo cloned (`uzu` v0.7.14 fork), local MetalToolchain (`27B47`, `metal 32023.922`) & Cargo cache verified, `uzu-engine` CPU + Metal 4.1 builds verified, local docs created under `docs/m4-coder/`. Implemented `MemoryGovernor` + `GpuPriorityArbiter` + shared `Engine` registry (`7 passed` `governor` Metal+CPU tests, `1 passed` `shared_engine` test).
- **2026-12-12 (Gate 1):** Implemented 128-bit `uint4` coalesced ALU bit-shift `NVFP4`/`MXFP4`/`MXFP8` dense `Matmul`/`WeightMatrix`/`Linear` (`microfloat.h` + `microfloat_matmul.metal`), removed `UnsupportedVisionRoPE` for 1D/Dual-RoPE VLMs, added `ShortConv L=7` tests, and added synthetic `LFM3` + `Qwen4` block parity tests. Verified on Metal 4 + CPU (`57` `microfloat_matmul`, `63` `short_conv`, `2` `lfm3_qwen4`, `1` `sequential_rope_position_after_image` — all passing). Ready to start Phase 2.
