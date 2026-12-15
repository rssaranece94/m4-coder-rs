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
| [ROADMAP.md](./ROADMAP.md) | Phased implementation plan (Phases 0–5), verification gates, live progress log |
| [DECISIONS.md](./DECISIONS.md) | Architectural Decision Records (ADRs) & hardware/toolchain notes |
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

## Live Dual-Model Server

Build the release CLI with ANE support, then use the checked-in launcher:

```bash
cargo build --release -p cli --features ane
./scripts/run-m4-coder-server.sh
```

The launcher checks `iogpu.wired_limit_mb`, warns when it is still `0`, and starts Qwen4, DFlash2, and LFM3 with ANE enabled on `127.0.0.1:8000`. It exposes `qwen4-coder-fast`, `qwen4-coder`, `qwen4-coder-deep`, and `lfm3-sidecar` through `/v1/models` and `/v1/chat/completions`.

### Server Hardening Flags (opt-in)
| Flag | Default | Effect |
| --- | --- | --- |
| `--api-key <KEY>` / `M4_CODER_API_KEY` | unset (no auth) | Require `Authorization: Bearer <KEY>`; prefer the env var (flags show in `ps`). An empty value aborts startup. |
| `--max-body-mb <N>` | `64` | Request body limit (1–4096 MiB). |
| `--strict-openai-params` | off | Reject `n != 1` and non-empty `stop` with 400 instead of ignoring them. |
| `--max-queued-requests <N>` | unlimited | Return 429 when more than N coder requests are waiting. |
| `--sidecar-routing <static\|auto>` / `UZU_SIDECAR_ROUTING` | `static` | Only matters with `--enable-ane-lfm3` and a separate `--sidecar-model` that gets an ANE binding (needs the `ane` build feature). `static`: sidecar prefill uses the ANE whenever eligible. `auto`: sidecar prefill uses the ANE while a coder request is active and Metal otherwise (ANE is ~5x slower than Metal); tool-output filter jobs whose prompt fits the ANE window run immediately instead of waiting for the coder (with the default 4096-token cap that is only tool outputs of roughly 8.0–8.2k characters, because the size check is deliberately conservative), while larger filter inputs and episode summaries still wait. The flag overrides the env var; an invalid env value warns and uses `static`. |
| `--prompt-lookup[=BOOL]` / `UZU_PROMPT_LOOKUP` | off | Copy-from-context drafting. Only has an effect with `--drafter-model` (DFlash2); a warning is logged otherwise. On a pass where the latest tokens (>= `min_ngram`) repeat an earlier span of the context and at least `min_draft` continuation tokens exist, that span's continuation is verified as a chain INSTEAD of the DFlash draft for that pass; all other passes run DFlash unchanged. Output is identical to lookup-off (the verifier always emits the target's own samples). Helps file rewrites and edits; costs nothing when nothing matches. `--prompt-lookup` enables, `--prompt-lookup=false` disables; the flag overrides the env var (`1`/`true` enables). The request log gains `lookup N passes, A/P draft tokens accepted` when lookup ran. |
| `UZU_PROMPT_LOOKUP_MIN_NGRAM` / `_MAX_NGRAM` / `_MIN_DRAFT` / `_MIN_MATCH` | `3` / `8` / `3` / `5` | Prompt-lookup tuning: window length hashed (minimum match), longest suffix match searched, minimum draft tokens needed to replace a DFlash draft, and the suffix match length required to use lookup at all (or `max_ngram` reached; shorter matches usually lose to the DFlash tree). Lookup is also switched off per stream while it accepts fewer tokens per pass than DFlash, and re-probed every 32 passes. Invalid values warn once and use the default. |

A warning is logged when `--host` is not loopback and no API key is set.

## Hermes Agent Setup

Copy or reference [`hermes-config.yaml`](./hermes-config.yaml) from the Hermes Agent CLI configuration directory. The template points the primary provider at `http://127.0.0.1:8000/v1`, routes compression/web/triage to `lfm3-sidecar`, enables compression at a `0.50` threshold, and sets the Qwen4 non-thinking preset to `presence_penalty: 1.5`.

## Benchmark Guide

Use the benchmark harness in [`scripts/benchmarks/`](../../scripts/benchmarks/) for comparative runs:

```bash
cd scripts/benchmarks
uv run benchman --help
```

For the local `uzu` engine, build `scripts/benchmarks/engine-uzu` and follow its [`README.md`](../../scripts/benchmarks/README.md). Run on AC power and retain the generated report, memory sample, and exact model manifest paths so results can be reproduced.
