# Architectural Decision Records (ADRs)

## ADR-001: Extend Forked `uzu-engine` (`Path A`) Instead of Clean-Room Rewrite
- **Date:** 2026-12-12
- **Status:** Accepted
- **Context:** The workspace `rssaranece94/m4-coder-rs` is a complete fork of `trymirai/uzu` v0.7.14, which already implements Metal 4 (`mtl-rs v0.5.4`), `MTLHeapType::PLACEMENT` 256 KiB sparse buffers, `DeltaNet` (with FP32 state, chunked prefill, and tree verify), `ShortConv`, `SparseAttention` + `Indexer`, `MixtureOfExperts` (with `Nvfp4` + `MoeMega`), `Sublayer` Sandwich RMSNorm, per-layer partial RoPE, `xgrammar-rs`, `token-stream-parser`, and OpenAI HTTP serving.
- **Decision:** Build `m4-coder-rs` enhancements directly inside the `uzu-engine` + `crates/legacy/` workspace (adding modular sub-modules/crates cleanly where appropriate such as `MemoryGovernor`, `UnifiedRadixCache`, `MtpSpeculator`, and dual-model server orchestration) rather than discarding ~60K+ LOC of verified Metal 4 infrastructure.
- **Consequences:** Immediate access to working Metal 4 bindings, build-time `.metal` shader compilation (`build/metal/`), `#[uzu_test]`/`#[uzu_bench]` harness, and `xgrammar-rs` integration; all changes must preserve upstream testability and avoid breaking existing `uzu-engine` tests.

## ADR-002: Metal 4.1 Compilation with Mounted `MetalToolchain` Cryptex
- **Date:** 2026-12-12
- **Status:** Accepted
- **Context:** `crates/uzu-engine/build/metal/toolchain.rs` compiles `.metal` shaders using `xcrun -sdk macosx metal -std=metal4.1 -mmacosx-version-min=27.0`. On this host (macOS 27.2.1 + Xcode 27.2), `MetalToolchain` (`27B47`, `metalfe-32023.922.4`) is installed and mounted at `/private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0.XeqYo9`, which requires `EXTERNAL_TOOLCHAINS_DIR` when `xcrun` does not auto-resolve it (and outside sandbox because cryptex paths are outside the workspace sandbox).
- **Decision:** Do not hardcode machine-specific cryptex paths into `.cargo/config.toml`; document `EXTERNAL_TOOLCHAINS_DIR` in `docs/m4-coder/README.md` and pass it when invoking Metal builds/tests.

## ADR-003: Single Shared `Engine` & `MemoryGovernor` for Dual-Model Co-Residency
- **Date:** 2026-12-12
- **Status:** Accepted
- **Context:** Currently, `UzuChatTokenBackendInstance::new` instantiates a fresh `uzu_engine::Engine<B>` per model, creating isolated `MetalContext` / `MetalHeaps` / `BlockAllocator` instances.
- **Decision:** Introduce a shared `MemoryGovernor` inside `uzu_engine::Engine` (and share one `Arc<Engine>` across models in `UzuLlmBackend` and the multi-model server) enforcing the 42.0 GiB wired cap and 38.5 GiB active watermark, plus priority GPU arbitration so `Qwen4` decode preempts `LFM3` background compaction/filtering.
