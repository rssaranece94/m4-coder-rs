# Upstream Merge & Research Audit Plan (`m4-coder-rs`)

**Audit Date:** 2027-01-02  
**Local `HEAD`:** `68c0ff6c` (`main`)  
**Upstream Target:** `upstream/main` (`33d8132c`, immediately after tag `0.7.20` / `f4bb2458`)  
**Merge Base:** `085b9a33` (`44` commits in `HEAD..upstream/main -- crates/uzu-engine/`)  
**Scope Guardrails:** Read-only audit of `crates/uzu-engine/` only. Ignored `crates/legacy/*`, `apps/*`, bindings, Vulkan backend, and M5/M6 NAX (`Apple10+` / `nax.h`) changes. No `git merge upstream/main` performed.

---

## 1. Upstream `trymirai/uzu` Audit Table (`HEAD..upstream/main`)

| Target Area | Key Files | Upstream Commits | Status | Notes / M4 Pro & Batching Impact |
|---|---|---|---|---|
| **Sampling Fixes** | `kernel/rng.h`, `kernel/sampling/unified_sampling.metal`, `kernel/radix_top_k_small/radix_top_k_small.metal`, `kernel/weaver/weaver_selection.metal` | `33d8132c` (PR #1513) | `ALREADY_PRESENT` (local `rng.h` fix) / `MISSING_HIGH_ROI` (PR #1513 cleanup) | Local commit `b9968979` already fixed `gumbel_noise` to keep the uniform strictly in `(0, 1)`. Neither `unified_sampling.metal` nor `radix_top_k_small.metal` changed in `HEAD..upstream/main`. Upstream PR #1513 (`33d8132c`) deletes the duplicate `gumbel_noise`, switches `weaver_selection.metal` to `target_gumbel_noise`, and prevents noise in greedy draft trees (`dflash_tfm.rs`, `tree_rounds.rs`). |
| **Cache Control** | `kernel/common/cache_control.h` | `25ea79dd` / refactor only | `ALREADY_PRESENT` | Diff is 3 lines (`#include "defines.h"` and removing duplicate `MTL_GPU_FAMILY_APPLE9 = 1009`). No functional change for M4. |
| **Small-Batch GEMM** | `kernel/matmul/gemm/gemm_split_k_reduce.metal`, `small_batch/packed.h`, `small_batch/direct.h` | `12debca3` (PR #1512), `a7f4062c` | `MISSING_NEEDS_BATCH_ADAPTATION` (`direct.h`) / `ALREADY_PRESENT` (`packed.h`, `gemm_split_k_reduce.metal`) | `small_batch/packed.h` has zero diff. `gemm_split_k_reduce.metal` only changes `rht_factors` pointer type to `uint` for `hadamard::apply_signs` (low-ROI refactor). `small_batch/direct.h` is rewritten in PR #1512 (`-165/+?` lines, 8-bit `W8_SIGN_MASK` strip loads) as part of the pre-M5 MoE/GR simplification; cherry-pick only if adapting against local batched decode shapes. |
| **GDN Kernels** | `kernel/gdn/chunked/*`, `kernel/gdn/conv_scan.metal`, `kernel/gdn/update.metal` | `42849223` (#1441), `990ea393` (#1443), `a42c5567` (#1448), `dbb3e0b9` (#1440), `ac74eb4c` (#1447) | `MISSING_HIGH_ROI` | `42849223` removes a 128B spill on M4 Pro and speeds up GDN conv scan by **11–18% on M4 Pro**. `990ea393` removes a barrier and spills in GDN output/state. `dbb3e0b9` uses raw Q/K in chunked GDN prefill. `a42c5567` loads BF16 V tile earlier. `update.metal` / `conv_update.metal` / `common/gram.h` were deleted upstream — verify no local callers before porting deletions. |
| **KV Quantization** | `kernel/attention/int8_quantization.h` | `5ec41ef8` (#1478) | `MISSING_HIGH_ROI` | Small, self-contained 11-line diff replacing `metal::precise::divide` with exact reciprocal + FMA correction for `127` and `bf16` scales (paired with RoPE angle reuse in `prepare.metal`). Note: `m4-coder-rs` Phase 2 uses lossless BF16 KV on its main paged path, so this only helps INT8 KV paths. |
| **Sparse Buffers** | `backends/common/buffer/sparse.rs`, `backends/metal/buffer/sparse.rs` | `25ea79dd` (#1433) | `SKIP_NON_M4` (do not overwrite) | **Critical divergence:** Local `HEAD` adds `map_range`, `unmap_range`, `mapped_page_count`, and `page_size` to `SparseBuffer` for our paged KV cache / continuous batching. Upstream only refactored the `Backend` associated type alias (`SparseBuffer<B>`). Do **not** merge upstream's `sparse.rs`. |
| **Cooperative MoE** | `kernel/moe/moe_mega.metal`, `kernel/moe/moe_staged.metal`, `kernel/moe/moe_common.h`, `kernel/moe/moe_tree.h` | `12debca3` (PR #1512), `9574dd82` (#1501), `59e2a0a3` (#1442) | `MISSING_NEEDS_BATCH_ADAPTATION` (`#1512`) / `SKIP_NON_M4` (`#1442`) | PR #1512 (`12debca3`) explicitly simplifies and optimizes MoE and Gated Residual kernels **on pre-M5** (`-6116/+3504` lines total). It is a major refactor that must be adapted cleanly against local `BatchedPoolState` / decode paths. Skip `#1442` (M5 Pro/Max MoE gate/up worker tuning). |
| **DFlash-Weaver** | `kernel/weaver/weaver_selection.metal`, `speculators/dflash_tfm.rs`, `encodable_block/draft/tree_rounds.rs` | `33d8132c` (#1513), `7aa3e0a1`, `c7712b3d`, `7bc45a45`, `bfbc8edc` | `MISSING_NEEDS_BATCH_ADAPTATION` | PR #1513 fixes noise in greedy draft trees (small, clean cherry-pick). The broader DFlash 2 speculator / confidence head changes (`c7712b3d`, `7bc45a45`, `bfbc8edc`) are new speculative-decoding features that need adaptation to continuous batching before enabling. |
| **M4 Trellis Decode** | `kernel/matmul/gemm/gemm_trellis_decode.metal`, `trellis.rs`, `common/trellis_tail_biting.h` | `3eba996f`, `d693bd27`, `ee2bb4ee`, `a7f4062c` | `MISSING_HIGH_ROI` (if using Trellis) | `3eba996f` specifically speeds up trellis decode on **M3 and M4**. |
| **Attention / Norm / Residual Perf** | `kernel/attention/kv_cache_update.metal`, `matrix_combine.metal`, `kernel/normalization/normalization.metal`, `kernel/tensor_add_scale/tensor_add_scale.metal` | `fc82189f` (#1463), `d741a331` (#1471), `d9644596` (#1479), `152b9f2f` (#1470), `13b29b5d` (#1439) | `MISSING_HIGH_ROI` (`#1463`, `#1470`, `#1479`, `#1439`) / `SKIP_NON_M4` (`matrix_mxu.h` in `#1471`) | `#1479` fuses residual add + post-norm (1.41x kernel, 1.013x TTFT). `#1470` vectorizes residual add. `#1463` parallelizes sliding-window KV copy (64x). `#1439` gives ~2% sparse attention speedup on M4 Pro. `matrix_mxu.h` in `#1471` is M5/MXU only; `matrix_combine.metal` barrier-free combine can be evaluated separately. |
| **`mtl-rs` Version Delta** | `Cargo.toml` | N/A | `ALREADY_PRESENT` | Both local `HEAD` and `upstream/main` pin `metal = { package = "mtl-rs", version = "0.5.4" }` (zero version delta). Workspace metadata bumped from `0.7.14` to `0.7.20`. |

---

## 2. `ml-explore/mlx` PR #5286 Evaluation

- **PR Title:** `[Metal] Enable windowed fused SDPA backward on NAX GPUs`
- **State:** `open` (draft: `false`, merged: `false`)
- **Source Note:** `gh` CLI is not installed locally; metadata and diff were retrieved directly from the GitHub REST API (`https://api.github.com/repos/ml-explore/mlx/pulls/5286`).
- **Changed Files (2 files, +21 / -18 lines):**
  1. `mlx/backend/metal/scaled_dot_product_attention.cpp` (+2 / -5): Narrows `has_fused_kernel`'s NAX exclusion from `output_logsumexp && (window_size > 0 || has_arr_mask) && metal::is_nax_available()` to `output_logsumexp && has_arr_mask && metal::is_nax_available()`.
  2. `python/tests/test_fast_sdpa.py` (+19 / -13): Re-enables `test_sdpa_grad_window_and_mask` on NAX GPUs and adds a `(97, 159, 256)` shape test case.

### 5-Gate Scoring Matrix

| Gate | Score | Reasoning |
|---|---|---|
| **(a) Hardware:** Apple9/M4 standard Metal vs. M5 NAX/CUDA? | **0 / 5 (Fail)** | Strictly gated behind `metal::is_nax_available()` (Apple M5+ NAX only). Benchmarks in the PR were run exclusively on Apple M5. Zero effect on Apple9 / M4 Pro. |
| **(b) Batching / Intensity:** Helps `M=2..64` weight reuse, strided batching, or GQA SDPA? | **0 / 5 (Fail)** | Strictly targets the **backward/training pass** (`output_logsumexp`, `dQ/dK/dV` VJP gradients) for windowed attention. `m4-coder-rs` is an inference engine; it does not run SDPA backward passes. |
| **(c) Abstraction:** Static Metal kernel/buffer concept vs. MLX lazy-graph/Python-only? | **0 / 5 (Fail)** | Pure dispatch-guard removal in MLX's `has_fused_kernel()` plus a Python unit test. Introduces no new Metal kernel, tiling scheme, or buffer abstraction to port. |
| **(d) Unified Memory:** Helps `MTLHeap` / residency / wired-memory safety? | **1 / 5 (Pass-only on M5 training)** | Reduces peak allocation from 7.105 GB to 0.132 GB at 8K tokens *only* by avoiding score-matrix materialization in M5 windowed backward passes. Not applicable to M4 inference or `MTLHeap`/wired-memory management. |
| **(e) Quantization ABI:** Transfers to 4-bit group-64 Mirai-M / NVFP4 layouts? | **0 / 5 (Fail)** | Operates on `bf16` / `fp16` / `fp32` training activations only. No quantization ABI interaction. |

### **VERDICT: `SKIP`**

PR #5286 is a 2-file MLX dispatch-guard tweak enabling **training backward-pass** fused windowed SDPA on **Apple M5 NAX GPUs** (`metal::is_nax_available()`). It has no new Metal kernel code and provides zero benefit to `m4-coder-rs` inference or continuous decode batching on Apple M4 Pro.

---

## 3. Recommended Phase 1–5 Port vs. Skip Roadmap

- **Phase 1 (Quick Wins, Zero API Risk):**
  - **Port:** PR #1513 (`33d8132c`) greedy draft-tree noise cleanup (`rng.h`, `weaver_selection.metal`, `dflash_tfm.rs`, `tree_rounds.rs`); `#1478` (`5ec41ef8`) RoPE angle reuse & `int8_quantization.h` exact reciprocal divide; `#1470` (`152b9f2f`) vectorized residual add; `#1463` (`fc82189f`) parallel sliding-window KV copy.
  - **Skip:** `cache_control.h` (cosmetic), `small_batch/packed.h` (unchanged), `mtl-rs` bump (still `0.5.4`), `sparse.rs` (would clobber local paged KV methods).
- **Phase 2 (GDN & Attention M4 Pro Perf):**
  - **Port:** `#1441` (`42849223`, 11–18% faster GDN conv scan on M4 Pro, removes 128B spill), `#1443` (`990ea393`, removes barrier/spills), `#1448` (`a42c5567`), `#1440` (`dbb3e0b9`), `#1439` (`13b29b5d`, ~2% sparse attention on M4 Pro).
  - **Evaluate carefully:** Deleting `gdn/update.metal` / `conv_update.metal` (verify no local callers first).
- **Phase 3 (Residual/Norm Fusion & Buffer Safety):**
  - **Port:** `#1479` (`d9644596`, fused residual add + post-norm, 1.41x kernel speedup), `#1500` (`890f3fab`, auto-retain global buffers — check compatibility with `BatchedPoolState`).
  - **Skip:** `matrix_mxu.h` changes in `#1471` (M5/MXU only).
- **Phase 4 (Pre-M5 MoE / GR / Trellis Kernels — Needs Batch Adaptation):**
  - **Port selectively:** `#1512` (`12debca3`, pre-M5 MoE & GR kernel simplification) and `3eba996f` (M3/M4 trellis decode speedup) on a dedicated branch, validated against continuous decode batching (`M=2..64`).
  - **Skip:** `#1442` (`59e2a0a3`, M5 Pro/Max MoE worker tuning), `110629b1` (mHC prefill only if mHC models are used).
- **Phase 5 (Speculative / External Research):**
  - **Skip:** `ml-explore/mlx` PR #5286 (M5 NAX backward pass only).
  - **Defer:** DFlash 2 / confidence head (`c7712b3d`, `7bc45a45`, `bfbc8edc`) until continuous-batching speculator API is ready.

---

## 4. Final Phase 1–4 Execution Summary & Benchmarks (`main` locked at `839e41de5`)

| Phase | Branch / Commits | Outcome | Key Findings |
|---|---|---|---|
| **Phase 1** | `feat/uzu-phase1-quickwins` (`273c7db00`, `3660d3362`, `e8507a7a4`, `0abaadb97`) — merged into `main` | **MERGED** | Ported PR #1513 (`rng.h`/`weaver_selection.metal`/`dflash_tfm.rs`), PR #1478 (RoPE angle reuse + `int8_quantization.h` exact reciprocal divide), PR #1470 (vectorized residual add). PR #1463 (`fc82189f`) was already in `main` as `3123ed962`. |
| **Phase 2** | `feat/uzu-phase2-gdn-m4` (`1e9cac25e`, `5f0e79704`, `1538110be`, `839e41de5`) — merged into `main` | **MERGED** | Ported PR #1440 (raw Q/K in chunked GDN prefill; deleted unused `common/gram.h`, kept `conv_update.metal`), PR #1443, PR #1448, and PR #1439 (direct single-split sparse attention). PR #1441 (`42849223`) was already in `main` as `78f6924d6`. |
| **Phase 3** | `feat/uzu-phase3-fusion-safety` (no code changes) | **SKIPPED / ALREADY_PRESENT** | PR #1479 (`d9644596`) skipped — local `normalization.metal` already fuses `ShortcutMode::Add`/`residual_add` with `mixture_size`, while upstream's `AddBeforeNorm` conflicts across 30 files with `Backend` type-alias churn. PR #1500 (`890f3fab`) skipped — depends on TLSF block allocator (`ce09ce37`) + `Backend` refactor across 26 files. `matrix_combine.metal` (`d741a331`) is already present in `HEAD`. |
| **Phase 4** | `feat/uzu-phase4-moe-pre-m5` (reverted cleanly) | **DROPPED** | `3eba996f` (Trellis) skipped — zero served models use Trellis weights. `12debca3` (PR #1512) **blocked** by 5 missing upstream prerequisites (`build/` `void` buffer element, `REQUIRE(...)` DSL macro from PR #1472, `MetalMatmul` enum/`best_for()`/`is_mxu()` from PR #1465, `MATMUL.is_mxu()` in `GROUPS(...)`, and M5/M6 `igemm16x16x16_fp` parameterization). Local `moe_mega.metal:175` uses float `atomic_fetch_add_explicit` in `write_router_logit`; N=1 sequential (`temperature: 0, seed: 42`) is 100% identical (`hash=493f218464e50a63`), while N=4 concurrent differs across runs. |

### Benchmark Summary (`bench_concurrent.py`, Apple M4 Pro)

| Model | Scenario | N | Baseline (`68c0ff6c` est.) | Phase 1 (Merged) | Phase 2 (`839e41de5`, in `main`) | Peak Phys (GiB) | Failures / `alloc_after` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Mirai Qwen4 (`trymirai/Qwen4-35B-A3B-M`)** | A (Shared 8K) | 1 | ~101 tok/s | 112.88 tok/s | **113.32 tok/s** | 19.15 | 0 / 0 |
| **Mirai Qwen4 (`trymirai/Qwen4-35B-A3B-M`)** | A (Shared 8K) | 4 | ~135 tok/s | 135.68 tok/s | **135.04 tok/s** | 19.15 | 0 / 0 |
| **Mirai Qwen4 (`trymirai/Qwen4-35B-A3B-M`)** | B (Unrelated 2K) | 1 | ~101 tok/s | 110.77 tok/s | **110.67 tok/s** | 19.16 | 0 / 0 |
| **Mirai Qwen4 (`trymirai/Qwen4-35B-A3B-M`)** | B (Unrelated 2K) | 4 | ~135 tok/s | 142.09 tok/s | **133.76 tok/s** | 19.16 | 0 / 0 |
| **Ollama Qwen4 (`35b-a3b-dflash2-nvfp4`)** | A (Shared 8K) | 1 | — | 49.01 tok/s | **49.03 tok/s** | 22.30 | 0 / 0 |
| **Ollama Qwen4 (`35b-a3b-dflash2-nvfp4`)** | A (Shared 8K) | 4 | — | 91.44 tok/s | **91.68 tok/s** | 21.42 | 0 / 0 |
| **Ollama Qwen4 (`35b-a3b-dflash2-nvfp4`)** | B (Unrelated 2K) | 1 | — | 55.63 tok/s | **54.86 tok/s** | 21.44 | 0 / 0 |
| **Ollama Qwen4 (`35b-a3b-dflash2-nvfp4`)** | B (Unrelated 2K) | 4 | — | 91.39 tok/s | **91.64 tok/s** | 21.44 | 0 / 0 |

- **Tests at `main` (`839e41de5`):** **1,320 passed, 6 ignored, 3 pre-existing paged failures** (`paged_recommended_splits_scales_with_kv_len_and_rows`, `paged_attention_accepts_trie_input`, `live_paged_state_rewind_unmaps_sparse_pages`), 17/17 heavy tests passed, `batched_decode` & `radix_cache` 100% green.
- **Disconnect check:** Passed on both Mirai and Ollama (`aborted_2_ok=True`, `survivors_2_ok=True`, `alloc_after=0`, `drained=('0', '256', '0', '82', '4', '2')`).
- **Recommendation:** Keep `main` locked at **`839e41de5`** (Phases 1 + 2 complete). Do **not** merge `12debca3` without first porting upstream's `MetalMatmul` + `REQUIRE(...)` DSL build-script changes.
