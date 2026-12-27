# `m4-coder-rs` — Local Dual-Model Agentic Coding Engine (M4 Pro 48 GB)

`m4-coder-rs` is a fork of [`trymirai/uzu`](https://github.com/trymirai/uzu) (`v0.7.14`) specialized into a zero-Python, pure **Rust + Metal 4 (`.metal` / `metal4.1`)** dual-model agentic coding engine for **Apple M4 Pro (14-core CPU, 20-core Apple9 GPU, 48 GB unified LPDDR5X, 273 GB/s)**.

It co-resides:
1. **Main Coder:** `Qwen4-35B-A3B` (256K → 1M context, 30 Gated DeltaNet + 10 QSA + 256-expert MoE + MTP `blk.40`)
2. **Sidecar Summarizer / Filter / Compactor:** `LiquidAI LFM3-1.7B Q8_0` (or `LFM3-VL-2B`, 64K–256K context, 13 ShortConv + 5 SWA + 6 Global Attention)

---

## Local Documentation Index

| Document | Purpose |
| --- | --- |
| [README.md](./README.md) | Environment setup, build/test commands, wired-memory sysctl, quick index |
| [ARCHITECTURE.md](./ARCHITECTURE.md) | Baseline `uzu-engine` audit, gap matrix, memory budget, dual-model design |
| [ROADMAP.md](./ROADMAP.md) | Phased implementation plan, verification gates, live progress log |
| [DECISIONS.md](./DECISIONS.md) | Architectural Decision Records (ADR-001 through ADR-011, with an index at the top) & hardware/toolchain notes |
| [HARDWARE_VERIFICATION.md](./HARDWARE_VERIFICATION.md) | M4 Pro hardware verification checklist (run [`scripts/verify-m4.sh`](../../scripts/verify-m4.sh)) |
| [hermes-config.yaml](./hermes-config.yaml) | Version-controlled Hermes Agent provider, auxiliary-route, and sampling template |

---

## Host Environment & Toolchain Notes

Observed on local build machine:
- **OS:** macOS 27.2.1 (`arm64`, `BuildVersion 26B131`)
- **Physical RAM:** 48 GiB (`hw.memsize = 51539607552`)
- **Xcode:** 27.2 (`BuildVersion 27B52`)
- **Metal Toolchain (`MetalToolchain`):** Build `27B47`, `Apple metal version 32023.922` (`air64-apple-darwin27.2.0`), mounted by `cryptexd` at:
  `/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0.XeqYo9`
- **Rust:** `rustc 1.100.1` / `cargo 1.100.1`, edition `2024`

### Wired GPU Memory Limit (Required for 256K–1M Co-Residency)
```bash
# Check current limit (0 = default OS cap):
sysctl -n iogpu.wired_limit_mb

# Set 42.0 GiB wired GPU budget (reserves 6.0 GiB for macOS, IDE, terminal):
sudo sysctl iogpu.wired_limit_mb=43008
```

### Build & Test Commands
If `xcrun -sdk macosx metal` cannot automatically locate the mounted Metal Toolchain cryptex, export `EXTERNAL_TOOLCHAINS_DIR` (discoverable via `xcodebuild -showComponent MetalToolchain`):

```bash
# Discover Metal Toolchain Search Path:
xcodebuild -showComponent MetalToolchain

# Build Metal 4 engine (offline after initial `cargo fetch`):
EXTERNAL_TOOLCHAINS_DIR=/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0.XeqYo9 \
  cargo check --offline -p uzu-engine

# Build CPU-only engine (fast host-logic verification):
cargo check --offline -p uzu-engine --no-default-features --features cpu

# Run unit tests (CPU + Metal when toolchain path is set; RUSTC_BOOTSTRAP=1 enables custom_test_frameworks on stable rustc):
RUSTC_BOOTSTRAP=1 EXTERNAL_TOOLCHAINS_DIR=/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0.XeqYo9 \
  cargo test --offline -p uzu-engine
```

### Local CPU Tests (no Metal toolchain needed)
Tests run in parallel by default: `.cargo/config.toml` no longer forces `RUST_TEST_THREADS=1`, and the test harness honours `RUST_TEST_THREADS` if it is set (`--test-threads` wins; set `RUST_TEST_THREADS=1` to run everything serially). Heavy tests (`real_weights|gate5|gate6|gate7`) run after the parallel batch, one at a time, and also share one in-process lock; under `cargo nextest` by the `real-weights` test group (`.config/nextest.toml`, `max-threads = 1`).

```bash
RUSTC_BOOTSTRAP=1 cargo test -p uzu-engine --no-default-features --features cpu --lib
RUSTC_BOOTSTRAP=1 cargo test -p uzu-engine --no-default-features --features cpu,ane --lib
cargo test -p cli --no-default-features --features cpu
```

On the M4 Pro run [`scripts/verify-m4.sh`](../../scripts/verify-m4.sh) (see [HARDWARE_VERIFICATION.md](./HARDWARE_VERIFICATION.md)).

## Live Dual-Model Server

Build the release CLI with ANE support, then use the checked-in launcher:

```bash
cargo build --release -p cli --features ane
./scripts/run-m4-coder-server.sh
```

The launcher checks `iogpu.wired_limit_mb`, warns when it is still `0`, and starts Qwen4, DFlash2, and LFM3 (Metal-only by default for desktop RAM headroom; ANE opt-in) on `127.0.0.1:8000` (the server's default port is `8000`).

It exposes `qwen4-coder-fast`, `qwen4-coder`, `qwen4-coder-deep`, and (when `M4_CODER_ENABLE_SIDECAR=1`) `lfm3-sidecar` through `/v1/models` and `/v1/chat/completions`.

Launch profiles:

```bash
# Desktop default (ANE off, pread PLE, 4+1 checkpoint slots — keeps 48 GiB RAM in green):
./scripts/run-m4-coder-server.sh

# Maximum coder headroom (no LFM3 sidecar loaded):
M4_CODER_ENABLE_SIDECAR=0 ./scripts/run-m4-coder-server.sh

# Concurrent ANE sidecar prefill (+~2.7-3.2 GiB duplicated wired FP16 weights):
M4_CODER_ENABLE_ANE=1 ./scripts/run-m4-coder-server.sh

# Max-throughput benchmark profile (mmap PLE + background prewarm; +10.7 GiB page cache):
M4_CODER_ENABLE_ANE=1 UZU_PLE_BACKING=mmap UZU_PLE_PREWARM=1 UZU_HOT_GPU_SLOTS=16 ./scripts/run-m4-coder-server.sh
```

Launcher options (environment variables; any extra arguments are forwarded to `cli server`):

| Variable | Default | Effect |
| --- | --- | --- |
| `M4_CODER_ENABLE_SIDECAR` | `1` | `0` omits `--sidecar-model` (also disables ANE and `--sidecar-routing auto`) to save sidecar RAM. |
| `M4_CODER_ENABLE_ANE` | `0` | `1` passes `--enable-ane-lfm3`, ANE env vars, and (when `M4_CODER_LOSSLESS_SPEEDUPS!=0`) `--sidecar-routing auto`. Default `0` saves ~2.7–3.2 GiB of duplicated wired FP16 weights and avoids spurious ANE routing warnings. |
| `M4_CODER_LOSSLESS_SPEEDUPS` | on | The launcher passes `--prompt-lookup` (and `--sidecar-routing auto` only when `M4_CODER_ENABLE_ANE=1`) unless this is `0`. Prompt lookup is output-identical by design (same exact trie verify path as DFlash; hardware confirmation by gate7 pending). `--sidecar-routing auto` runs the same LFM3 model on Metal when the GPU is free and on the ANE while the coder is busy; ANE and Metal numerics differ slightly (gate6c tolerances), so sidecar text can differ run to run depending on timing (same model, not lower precision). The code defaults of the flags stay off. |
| `UZU_PLE_BACKING` | `pread` | Sharded PLE backing mode: `pread` (uses `F_NOCACHE` + `F_RDAHEAD=0` so random n-gram lookups stay inside the single unified 256 MiB LRU tracked under `ModelRole::PleCache`) or `mmap` (opt-in `MADV_RANDOM` mapping; enables `UZU_PLE_PREWARM=1`). |
| `UZU_PLE_PREWARM` | `0` | Background page-cache pre-warm of Qwen4's 10.73 GiB PLE shards (ADR-021). Only takes effect with `UZU_PLE_BACKING=mmap`. |
| `UZU_HOT_GPU_SLOTS` | `4` | Wired Tier-1 DeltaNet checkpoint slots (default `4`, down from `16`; staging ring default `1`, down from `2` — saves ~0.80 GiB at idle). |
| `M4_CODER_DRY_RUN` | `0` | `1` prints the assembled command instead of running it (the release binary need not exist). |


### Server Hardening Flags (opt-in)
| Flag | Default | Effect |
| --- | --- | --- |
| `--api-key <KEY>` / `M4_CODER_API_KEY` | unset (no auth) | Require `Authorization: Bearer <KEY>`; prefer the env var (flags show in `ps`). An empty value aborts startup. |
| `--max-body-mb <N>` | `64` | Request body limit (1–4096 MiB). |
| `--strict-openai-params` | off | Reject `n != 1` and a malformed `stop` (not a string or an array of at most 4 strings) with 400. `stop` is implemented server-side (content text only), so a valid `stop` is accepted. Without the flag `n > 1` is ignored with a one-time warning, and `stop` stays lenient: malformed values are ignored and more than 4 entries are all honoured. |
| `--max-queued-requests <N>` | unlimited | Return 429 when more than N coder requests are waiting. |
| `--sidecar-routing <static\|auto>` / `UZU_SIDECAR_ROUTING` | `static` | Only matters with `--enable-ane-lfm3` and a separate `--sidecar-model` that gets an ANE binding (needs the `ane` build feature). `static`: sidecar prefill uses the ANE whenever eligible. `auto`: sidecar prefill uses the ANE while a coder request is active and Metal otherwise (ANE is ~5x slower than Metal); tool-output filter jobs whose prompt fits the ANE window run immediately instead of waiting for the coder (with the default 4096-token cap that is only tool outputs of roughly 8.0–8.2k characters, because the size check is deliberately conservative), while larger filter inputs and episode summaries still wait. The flag overrides the env var; an invalid env value warns and uses `static`. |
| `UZU_SIDECAR_ANE_ON_BATTERY` / `UZU_SIDECAR_BATTERY_MIN_TOKENS` | off (launcher: `1`) / `2048` | Only with `auto` routing. When on (`1`), a sidecar prompt of at least the minimum also uses the ANE while the coder is idle if the Mac is on battery (read from IOKit before each prefill; desktops and failed reads count as AC). On battery the GPU slows far more than the ANE (M4 Pro, 4K prompt: Metal 3.24 s on AC vs 5.45 s on battery; ANE 4.43 s vs 5.28 s), but below about 2K tokens Metal is still faster (M3 Pro on battery: ANE 2.5x slower at 128 tokens, 1.1x at 1K, even at 2K). Energy measured once (M3 Pro on AC, 4K prompt): Metal about 102 J, ANE about 64 J per prefill at equal speed; not measured on the M4 Pro. Like `auto`, sidecar text can differ slightly between ANE and Metal runs. Each decision is logged as `[ane] lfm3 prefill routed to …`. See ADR-019. |
| `UZU_ANE_ATTN_ACCELERATE` | off (launcher: `1`) | ANE sidecar prefill computes attention with Apple Accelerate (AMX) instead of the scalar CPU loop: 3-19x faster ANE prefill (M3 Pro, 4K prompt: 28 s to 8 s before the later copy and CPU speedups). Not bit-identical to the scalar path (relative error ~7e-6; gate6c 16/16 tokens). An invalid value warns once and uses the scalar path. See ADR-016. |
| `--prompt-lookup[=BOOL]` / `UZU_PROMPT_LOOKUP` | off | Copy-from-context drafting. Only has an effect with `--drafter-model` (DFlash2); a warning is logged otherwise. On a pass where the latest tokens (>= `min_ngram`) repeat an earlier span of the context and at least `min_draft` continuation tokens exist, that span's continuation is verified as a chain INSTEAD of the DFlash draft for that pass; all other passes run DFlash unchanged. Output-identical to lookup-off by design (same exact trie verify path as DFlash: the verifier always emits the target's own samples); hardware confirmation by gate7 is pending. Helps file rewrites and edits; costs nothing when nothing matches. `--prompt-lookup` enables, `--prompt-lookup=false` disables; the flag overrides the env var (`1`/`true` enables). The request log gains `lookup N passes, A/P draft tokens accepted` when lookup ran. |
| `UZU_PROMPT_LOOKUP_MIN_NGRAM` / `_MAX_NGRAM` / `_MIN_DRAFT` / `_MIN_MATCH` | `3` / `8` / `3` / `5` | Prompt-lookup tuning: window length hashed (minimum match), longest suffix match searched, minimum draft tokens needed to replace a DFlash draft, and the suffix match length required to use lookup at all (or `max_ngram` reached; shorter matches usually lose to the DFlash tree). Lookup is also switched off per stream while it accepts fewer tokens per pass than DFlash, and re-probed every 32 passes. Invalid values warn once and use the default. |
| `UZU_MOE_LOAD_RESERVE` | on | `0` disables the transient MoE repack reservation made while a model loads (see ADR-011). Read on each load. |

A warning is logged when `--host` is not loopback and no API key is set.

Server behaviour worth knowing:
- `stop` (OpenAI, a string or up to 4 strings) is matched on the assistant's content text only; generation is cancelled as soon as a stop completes. After a stop the next turn rewinds instead of hitting the prefix cache.
- While a request waits for the session, the SSE stream sends `: keep-alive` comments every 3 s.
- Rejected unauthenticated requests are logged at most once per 10 s, with a count of suppressed rejections.
- The usage object may carry `spec_tokens_per_pass` and `spec_lookup_passes` / `spec_lookup_accepted` / `spec_lookup_proposed`; each is omitted when absent (the lookup ones also when zero).

### Memory Governor Defaults
Implemented in `crates/uzu-engine/src/engine/governor.rs` (ADR-006, ADR-008):

| Setting | Value |
| --- | --- |
| Fixed preset `MemoryGovernorConfig::m4_pro_48gb()` | wired limit 42 GiB, high watermark 41,339,060,224 B (38.5 GiB), critical watermark 42,949,672,960 B (40 GiB) |
| Host-derived default (`from_host_or_default`) | wired limit from `UZU_WIRED_LIMIT_MB` if set, else `iogpu.wired_limit_mb`; both clamped to at most 0.875 x physical RAM (when RAM is known). A value of 0 falls back to 0.75 x RAM (RAM unknown: 48 GiB assumed for this default only). |
| Watermarks | high = 11/12 and critical = 20/21 of the wired limit |
| Accounting | process-wide: all `Engine`s in one process share one reservation total; admission checks `max(process_total, device_probe) + bytes` against the engine's own limits. Config, stats and the GPU arbiter stay per engine. |
| `UZU_GOVERNOR_PER_ENGINE=1` (or `true`) | kill switch: each `Engine` uses isolated accounting again (read when the engine is created; logs once) |

### Phase 7 Test Variables
| Variable | Effect |
| --- | --- |
| `RUST_TEST_THREADS` | Test-harness thread count (parallel by default; `1` = serial). |
| `UZU_GATE6B_MIN_TOKS` | Minimum decode tok/s asserted by `gate6b_dflash2_greedy_parity_and_speed`. Default 75.0 on AC power; on battery (detected via `pmset -g batt`; undetected is treated as AC) the speed assertion is skipped (parity is still asserted) and the measured tok/s is printed. When set, the value is always asserted, on any power source. A non-numeric value panics. |
| `UZU_GATE7_REQUIRE_SPEEDUP=1` | `gate7_prompt_lookup_greedy_parity_and_speed` asserts the prompt-lookup speedup; otherwise the speed is only printed. |

## Hermes Agent Setup

Copy or reference [`hermes-config.yaml`](./hermes-config.yaml) from the Hermes Agent CLI configuration directory. The template points the primary provider at `http://127.0.0.1:8000/v1`, routes compression/web/triage to `lfm3-sidecar`, enables compression at a `0.50` threshold, and sets the Qwen4 non-thinking preset to `presence_penalty: 1.5`.

## Benchmark Guide

Use the benchmark harness in [`scripts/benchmarks/`](../../scripts/benchmarks/) for comparative runs:

```bash
cd scripts/benchmarks
uv run benchman --help
```

For the local `uzu` engine, build `scripts/benchmarks/engine-uzu` and follow its [`README.md`](../../scripts/benchmarks/README.md). Run on AC power and retain the generated report, memory sample, and exact model manifest paths so results can be reproduced.
