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
