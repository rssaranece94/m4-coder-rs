# `m4-coder-rs` Architecture & Gap Analysis vs `uzu-engine` v0.7.14

## 1. Why Forking `uzu` (`uzu-engine`) Works
`trymirai/uzu` (`v0.7.14`) already provides the core Rust + Metal 4 (`mtl-rs v0.5.4`) foundation:
- **Metal 4 HAL (`crates/uzu-engine/src/backends/metal/`)**:
  - `MetalContext` (`context.rs`): `MTLResidencySet`, compute + sparse `MTL4CommandQueue`s, `MTL4CommandAllocator`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable` (31 buffer slots), automatic `RangeSet<u64>` barrier tracking.
  - `MetalHeaps` (`heaps.rs`) & `MetalSparseBuffer` (`buffer/sparse.rs`): `MTLHeapType::PLACEMENT` heaps with `MTLSparsePageSize::SIZE_256` (256 KiB pages), mapped via `MTL4UpdateSparseBufferMappingOperation`.
- **Token Mixers & Blocks (`crates/uzu-engine/src/encodable_block/`)**:
  - `DeltaNet` (`mixer/delta_net.rs`): FP32 `ssm_state` (`[Hv, Dv, Dk]`) and `conv_state` (`[conv_dim, 3]`), chunked prefill, `DeltaNetTreeVerify`.
  - `ShortConv` (`mixer/short_conv.rs`): decode/pack/prefill/trie verification.
  - `Attention` & `Indexer` (`mixer/attention/`): GQA/MQA, sliding window ring buffer, `SparseAttentionConfig`, `IndexerCache`, `has_gate`, `scale_offset` RMSNorm.
  - `Sublayer` (`transformer_layer.rs`): Sandwich RMSNorm (`pre_norm_config` + `post_norm_config`) and per-layer `RoPEConfig` (including partial RoPE `rope.head_dim < attn.head_dim` and dual `base` per layer).
  - `MixtureOfExperts` (`mlp/moe.rs`): `Nvfp4` / `MiraiM` / `MiraiS`, `MoeMega` persistent kernel + `MoeStaged` fallback.
- **Orchestration & Grammar**:
  - `xgrammar-rs v0.2.8` integrated in `crates/uzu-engine/src/engine/language_model/grammar/`.
  - `crates/legacy/{uzu,nagare,hanashi,token-stream-parser,cli}` providing session management, chat templates, streaming parsers, and OpenAI-compatible HTTP server (`crates/legacy/cli/src/server/`).

---

## 2. Dual-Model 48 GB M4 Pro Memory Budget

Target cap: **`42.0 GiB` wired GPU limit (`43008 MiB`)**, hard active runtime watermark **`38.5 GiB` (`~3.5 GiB` reserve, zero swap)**.

| Component | Budget | Notes |
| --- | --- | --- |
| `Qwen4-35B-A3B` 4-bit trunk | `~19.60 GiB` | `MiraiM` / `UD-IQ4_XS` / `NVFP4` |
| `Qwen4` PLE DRAM hot-bigram LRU cache | `0.25 GiB` | Fronts `11.5 GiB` NVMe-streamed PLE table |
| `Qwen4` MTP `blk.40` | `0.38 GiB` | `K=3` draft head |
| `Qwen4` live FP32 DeltaNet state (30 layers) | `0.061 GiB` | `62.81 MiB` (`96 KiB conv + 2.00 MiB ssm` per layer) |
| `Qwen4` static scratch arena | `0.65 GiB` | Pre-allocated forward-pass workspace |
| `LFM3-1.7B Q8_0` weights + scratch | `2.05 GiB` | `1.85 GiB` weights + `0.20 GiB` scratch |
| `LFM3` 64K Asymmetric Hadamard KV | `0.56 GiB` | `K=Q8_0, V=Q3/Q4` on 6 global layers |
| 16 hot FP32 DeltaNet checkpoints | `0.981 GiB` | `1,005.00 MiB` (`16 × 62.81 MiB`) in wired GPU memory |
| **Fixed Baseline (Co-Resident)** | **`24.52 GiB`** | Leaves `17.48 GiB` before 42 GiB cap (`13.98 GiB` before 38.5 GiB watermark) |
| `Qwen4` KV + FP8 Indexer @ 512K | `3.78 GiB` | NVFP4 KV + FP8 Indexer (+10% page padding) |
| `Qwen4` KV + FP8 Indexer @ 1M | `7.56 GiB` | Total `~32.08 GiB` (< `38.5 GiB` watermark) |

---

## 3. Exact Gap Matrix (`uzu-engine` v0.7.14 → `m4-coder-rs`)

| Subsystem | Current `uzu-engine` v0.7.14 State | Target `m4-coder-rs` Requirement | Phase |
| --- | --- | --- | --- |
| **Memory & Engine Sharing** | Each `UzuChatTokenBackendInstance` creates its own `uzu_engine::Engine`; no memory governor or watermark. | Shared `Arc<uzu_engine::Engine>` + `MemoryGovernor` (42 GiB cap, 38.5 GiB high watermark, per-model residency & arbitration). | Phase 0 |
| **Dense Matmul (`Linear`)** | `MicrofloatSpec` (`Nvfp4`, `Mxfp4`) rejected in `dyn Linear`; no `MXFP8` anywhere. | 128-bit (`uint4`) coalesced ALU bit-shift `NVFP4` & `MXFP8` GEMV/GEMM kernels with 4-block unrolling. | Phase 1 |
| **LFM3-1.7B / VL-2B** | `ShortConv`, Dual-RoPE, SandwichNorm work; `UnsupportedVisionRoPE` blocks VLM with 1D/Dual-RoPE; `ShortConv` `kernel_size=7` needs verification. | Support `conv_L_cache=7`, allow 1D/Dual-RoPE on VLMs, support flexible VLM projectors. | Phase 1 |
| **QSA Indexer Keys** | Stored as `INT8` (`int8_t`) + `BF16` scale in dense `RowMajor` buffer; `block_score.metal` non-Split-K across `HEAD_DIM`. | **FP8 (`E4M3`)** Indexer keys with 128-bit loads + in-register unpack + Split-K scoring. | Phase 2 |
| **KV Cache Format & Layout** | WHT + `int8_t` (K) / `uchar` (V) + `BF16` scale; logical `KVShape` is 32-key block-major (`[key_block][kv_head]`). | **NVFP4 KV** (`Qwen4`) + **Asymmetric WHT KV (`K=Q8_0, V=Q3/Q4`)** (`LFM3`) + **256 KiB Page-Blocked Head-Major** layout (`[kv_head][tok_in_page][head_dim]`) + Split-K FlashDecoding (`16..32` splits, skip V dequant `< eps`). | Phase 2 |
| **Prefix Cache & DeltaNet Checkpoints** | Monotonic `LanguageModelState`; in-place `DeltaNetState` mutation; no snapshot/restore; no Radix tree. | `UnifiedRadixCache` (paged KV sharing) + **Tiered Async FP32 DeltaNet Checkpoint Ring** (Anchor `C0` + 8K–16K + branch junctions; 16 hot GPU slots + 2-slot async staging ring to pageable host RAM). | Phase 3 |
| **MoE Scheduling** | `MoeMega` persistent work-stealing & `MoeStaged`; no LPT sorting; no Metal ICBs. | LPT descending chunk sort + 4-queue Metal ICB (`MTLIndirectCommandBuffer`) path benchmarked vs `MoeMega`. | Phase 4 |
| **PLE Cache & Prefetch** | `PerLayerEmbedding` 100% GPU-resident; `EmbeddingTableDisk` uses `F_NOCACHE` `pread` on 64 generic threads with zero cross-step cache. | NVMe `mmap` (`MADV_RANDOM`) + **256 MiB DRAM hot-bigram LRU cache** + P-core (`QOS_CLASS_USER_INITIATED`) async prefetcher via `MTLSharedEvent`. | Phase 4 |
| **Speculative MTP `blk.40`** | Only `DFlash` speculator (`Weaver`/`Argmax`), with per-step CPU `copyout` + `trie::accept` bubble. | Built-in **MTP `blk.40` (`K=3`)** + single-stream **GPU Verify/Accept/DeltaNet Rollback** (zero CPU roundtrips per step). | Phase 4 |
| **Agentic Server & Middleware** | Single `--model` Rocket server; effort change wipes KV; total-only `max_tokens`; raw tool dumps; no auto-compaction. | Co-resident `qwen4-coder` (`/effort` aliases without KV wipe, `max_thinking_tokens`) + `lfm3-sidecar`, priority GPU arbiter, `xgrammar-rs` grammar cache + tool enforcement, LFM3 tool-output filter (>2K tokens), Anchor `C0` auto-compaction. | Phase 5 |
