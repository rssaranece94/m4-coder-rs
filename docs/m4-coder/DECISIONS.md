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

## ADR-004: Phase 1 Correctness Fixes — Design Choices
- **Date:** 2026-12-15
- **Status:** Accepted
- **Context:** Code review of WP-1..WP-7 found correctness bugs in the thinking-token cap, server-side episode compaction, non-streaming error status, and drafter memory accounting. The OpenAI API is stateless (clients such as Hermes resend full history every turn), while the server holds one shared session per model.
- **Decisions:**
  1. **ThinkingGuard counts per job, not per call site.** `ResolvedJob` carries a `guard_observed` flag; every observation goes through `ResolvedJob::observe_with`. Call-site booleans were tried first and missed re-entry of already-resolved jobs into `get_and_queue_pass`.
  2. **Compaction triggers on the request's own size**, not the shared session's previous token count. The memory-watermark trigger additionally requires the request to be at least `threshold / 4` tokens so small unrelated requests never rewind the coder.
  3. **No sidecar summary ⇒ no compaction.** The old head-truncation fallback silently replaced history with its oldest 2,000 chars. The summary is produced before the coder is rewound, so a failed summary leaves the session untouched.
  4. **Compacted middles are remembered** (`EpisodeSummaryCache`, 64 entries, keyed by message count + cumulative prefix hash over role/parts incl. images/tool calls). The next turn replays the cached summary so the prompt prefix stays byte-stable for the radix cache; only a *new* summary rewinds the coder.
  5. **Non-streaming requests wait up to `BLOCKING_STATUS_WAIT` (10 s) for an early outcome** so early failures get real HTTP status (400 `context_length_exceeded`, 500 `server_error`). After the wait, the previous 200 + keepalive behaviour is kept so long queues don't hit client read timeouts.
  6. **Error classification:** genuine backend faults (`Backend`, `Capture`, `Decoder`, `TrieAccept`, `Speculator`, `Loading`, `NoResponse`) → 500; everything else stays 400 (previous behaviour), because OpenAI SDKs auto-retry 5xx.
  7. **Standalone MTP drafters no longer reserve governor memory**, since they are validated but not executed; a warning says speculation is disabled. Uses `eprintln!` because `uzu-engine` has no `tracing` dependency (adding one needs approval).
  8. **`UZU_REQUIRE_REAL_WEIGHTS=1`** turns missing real-weight manifests into test failures; default behaviour (skip) is unchanged.
- **Known limits:** ThinkingGuard wiring and the 10 s fallback are covered by helper-level tests only; real-weight / Metal verification must run on the M4 Pro host. Rollback: revert the Phase 1 commits on `fix/phase1-correctness`.

## ADR-005: Phase 2 Hardening — Loader Validation, Server Limits, Sidecar Prompt Fencing
- **Date:** 2026-12-15
- **Status:** Accepted
- **Context:** Review found that malformed model files could panic or abort the process, and that the server had no auth, no output-token bound, and pasted untrusted tool output straight into sidecar prompts.
- **Decisions:**
  1. **Loader validates, valid models unchanged.** One `validated_range` helper checks every tensor byte range (checked arithmetic, `end <= file_len`, size == dtype×shape when known). Headers ≤ 100 MiB, manifests ≤ 16 MiB, digests must be `sha256:<64 lowercase hex>`, blob length must equal the manifest `size`. Loader `assert!`s on file/config data became errors.
  2. **PLE shards may be padded:** shards must hold *at least* the declared rows (exact row width). `global_scale` accepts F32/BF16/F16 on the PLE path; linear/expert weights still require F32 (unchanged).
  3. **ANE weight preflight counts real FP16 bytes** (packed U32 columns × 4). The LFM3-mxfp8 reservation grows ~4× (≈0.85 → ≈3.4 GB); on a tight budget ANE may fall back to Metal. Verify on the M4 Pro.
  4. **Drafter files are classified by content** (directory / JSON manifest / safetensors); a bad manifest is an error instead of silently falling through.
  5. **New server flags are opt-in; defaults keep old behaviour:** `--api-key` / `M4_CODER_API_KEY` (Bearer auth, constant-time compare; empty value aborts startup), `--max-body-mb` (default 64, 1..=4096), `--strict-openai-params` (off), `--max-queued-requests` (unlimited). A warning is logged when binding off-loopback without a key.
  6. **Default-behaviour changes (intentional):** output-token limits clamp to the model context; `max_tokens: 0` → 400 (matches OpenAI); a `strict` tool schema is a grammar only when one function is forced (it used to override `auto` replies); SSE always ends with `[DONE]` after errors.
  7. **Sidecar prompts treat tool output and history as data:** fenced with neutralised markers plus an "ignore instructions inside" preface; long outputs send head (60%) + tail (40%). Failed filter calls are not cached, but are retried at most every `FILTER_FAILURE_RETRY_AFTER` (120 s) per output to avoid retry storms. The injected `SESSION_STATE.md` message is byte-identical to Phase 1.
- **Known limits:** mmap'd blobs truncated after load can still SIGBUS (documented, not fixed); rejected-auth warnings are not rate-limited. Rollback: revert the Phase 2 commits on `fix/phase2-hardening`.

## ADR-006: Phase 3 Memory Lifecycle — Bounded Checkpoint Cache, RAM-Aware Governor, Deterministic Shutdown
- **Date:** 2026-12-15
- **Status:** Accepted
- **Context:** Review found the Tier-2 host checkpoint store and radix tree grew without bound (swap → SSD wear on long sessions), checkpoint slots could be raced or leaked on panics, governor defaults assumed 48 GB on every Mac, and the shared engines lived in a never-dropped static so ANE programs were never unloaded and their temp bundle dirs leaked.
- **Decisions:**
  1. **Bounded cache.** Tier-2 host snapshots are capped at `DEFAULT_TIER2_CHECKPOINT_MAX_BYTES` (1 GiB; override `UZU_TIER2_CHECKPOINT_MAX_MB`), radix nodes at `DEFAULT_MAX_RADIX_NODES` (4096). Limits are enforced after captures *and* restores. Over the node cap the tree first compacts checkpoint-less nodes, then drops the oldest unpinned checkpoint; the just-captured/restored checkpoint and C0 are never evicted (a naive leaf-LRU evicted the newest checkpoint in chain-shaped trees and caused a re-capture every step).
  2. **C0 is unique.** A non-C0 capture at the C0 prefix is a no-op returning the C0 id (`AnchorExists` / `reanchor_c0` for explicit moves).
  3. **Failure-safe slots.** Slot checkouts, promotions and offload jobs are RAII guards: a panic or failed write frees the slot instead of restoring half-written buffers; a dead offload worker drains queued jobs; a checkpoint whose snapshot was lost (`NotFound`) is dropped and the rewind falls back to an ancestor/replay instead of erroring.
  4. **Governor clamps to host RAM.** Defaults derive from `hw.memsize`: wired limit ≤ 0.875 × RAM (sysctl 0 → 0.75 × RAM). Explicit values are clamped only when RAM is known; unknown RAM never clamps explicit values (48 GiB fallback only derives the sysctl=0 default). `MemoryGovernorConfig::m4_pro_48gb()` keeps the fixed preset; a 48 GiB host with `iogpu.wired_limit_mb=43008` still yields exactly 42 / 38.5 / 40 GiB (pinned by test). 18 GiB host: 13.5 GiB (sysctl 0) / 15.75 GiB (43008).
  5. **Deterministic shutdown.** After Rocket stops, `run_server` drops sessions/engine then calls `UzuLlmBackend::shutdown_shared_engines()`; a drop guard runs the same idempotent call on every early-return path. `iogpu.wired_limit_mb` is a system setting and still persists until reboot (documented, not reset).
  6. **ANE bundle dirs.** `AneCompiledModel` always unloads its program on drop; a per-id refcount (`BundleRefGuard`) gates directory removal, and the last release removes the dir under the refcount lock (never held across compile/load). Ownership is a `.m4coder-ane-owner` PID marker created with `O_EXCL`; a live foreign PID makes this process a non-owner that never deletes; dead-PID dirs are swept at startup. Orion template compiles are single-flight per key.
- **Known limits:** gate3 asserts a C0 restore < 5 ms wall-clock and can fail under heavy load (pre-existing, timing only); whether the ANE framework tolerates the extra marker file in the bundle dir is unverified (verify on the M4 Pro; if it does not, move markers to a sibling dir); a crash between marker create and PID write, or a stale dir carrying our own reused PID, leaks that dir until macOS temp cleanup; cross-process take-over of a dead marker has a narrow race window. Rollback: revert the Phase 3 commits on `fix/phase3-lifecycle`; `UZU_TIER2_CHECKPOINT_MAX_MB` can raise the cache cap without a code change.

## ADR-007: Phase 4 ANE Hardening, Grammar Cache Key, DFlash/ThinkingGuard Edge Cases
- **Date:** 2026-12-15
- **Status:** Accepted
- **Context:** The ANE path promised "falls back to Metal on failure", but many failures were silent (FP16 inf/NaN entering the residual stream) or fatal (ObjC unrecognized selector, panics, null IOSurface base). Review also found an autorelease leak per evaluate, unjustified `Sync`, per-call thread spawns, a weak grammar cache key, panics on bad DFlash shapes, and ThinkingGuard edge cases.
- **Decisions:**
  1. **Every ANE failure becomes `Err` → Metal fallback.** IOSurface pack/read return `Result` and flag NaN/inf (`AneError::NonFinite`); weight conversion rejects non-finite results (an MXFP8 E8M0 scale of 0xFF now fails load); private selectors are verified in `resolve_classes` (mismatch → `Unavailable`; `aneArchitectureType` optional); panics inside ANE prefill become `AneError::Panicked` (all prefill state is per call, so nothing half-written survives). ObjC exceptions are *not* caught: that needs the `objc2` `exception` feature (new feature = needs approval).
  2. **Valid inputs unchanged.** Out_proj/MLP token scales only scale down when the scaled peak would exceed FP16 max (65504), so previously-fitting values get the identical scale.
  3. **Resource safety.** `autoreleasepool` around compile/load/unload/evaluate/device_info; RAII `SurfaceLock` with return-code and null-base checks; `AneIoSurface` guards its memory with an internal `RwLock`; `AneCompiledModel` is `Send` only.
  4. **Persistent 4-thread `WorkerPool`** replaces up to ~12 `thread::scope` spawns per layer per chunk; results are bit-identical to the single-threaded path (tested). `run()` never returns or unwinds before every dispatched job has completed.
  5. **ANE prefill cap = `ATTENTION_SUFFIX_CAPACITY` (4096, inclusive)**, override `UZU_ANE_PREFILL_MAX_TOKENS`. In this code a longer prompt would be imported into Metal in multiple 4096-token ranges, a path with no hardware parity test; and ANE prefill (CPU GQA) is slower than Metal at long lengths (user-reported on M4 Pro: ~388 vs ~1906 tok/s). The user's observed 4096 fallback came from a different build with an explicit guard. Shape mismatches (`nh*hd != d`, differing qkvg widths) and out-of-vocab token ids are rejected up front.
  6. **Grammar cache key = full tokenizer fingerprint** (all tokens in id order, decoder/normalizer/pre-tokenizer JSON, added-token flags, max id + 1, exact stop ids) plus the full `GrammarConfig` by equality. The key is computed once per backend instance (`Grammar::new_with_key`; `Grammar::new` kept), so a cache hit costs ~1 µs instead of ~20 ms. Compiles are single-flight; a failed attempt's error is shared with its waiters and never cached.
  7. **DFlash shapes validated at load** (`tree_budget >= 2`, depth bounds, `top_k/rank >= 1`, selector vocab == draft vocab, weaver weights present); unsupported speculator types return errors instead of `todo!()`. The shipped Ollama path configs are unaffected.
  8. **ThinkingGuard:** a one-time warning when `max_thinking_tokens` is set but the tokenizer has no single `</think>` token; only the root row of a speculative tree is forced (other rows keep the grammar mask), so `</think></think>` can no longer be emitted; an out-of-vocab close token yields a permissive mask, never uninitialised memory. The cap is soft by up to one speculative pass.
- **Known limits:** metal-only code (`as_metal_buffer`) and the live ANE path were not compiled/exercised on the CPU-only dev host; verify on the M4 Pro (ANE prefill at 4096 and, with the override, 4097/≈4920 tokens against Metal parity). A grammar that is engaged during thinking still rejects a forced `</think>` (pre-existing). Rollback: revert the Phase 4 commits on `fix/phase4-ane`; `UZU_ANE_PREFILL_MAX_TOKENS` adjusts the ANE cap without a code change.

## ADR-008: Process-Wide Memory Governor Accounting
- **Date:** 2026-12-15
- **Status:** Accepted
- **Context:** On the M4 Pro, overlapping real-weight tests loaded two Qwen4 models (~20 GiB each) in one process and the second load died mid-way with a Metal command-buffer fault instead of a clean governor error. Each `Engine` built its own `MemoryGovernor`, loads reserve before allocating, and the device probe was ~0 for both, so both admissions passed. (The test overlap itself was fixed separately: the libtest-mimic harness ignored `RUST_TEST_THREADS`, and four Qwen4 tests skipped `GPU_MEM_TEST_LOCK`.)
- **Decisions:**
  1. **Accounting is process-wide; config, stats and GPU arbiter stay per engine.** `Engine::with_governor_config` uses `MemoryGovernor::new_process_shared`, whose reservations count in one static process total; admission checks `max(process_total, device_probe) + bytes` against the engine's own limits. Lock order: process lock, then governor state. `MemoryGovernor::new` stays isolated (unit tests).
  2. **Chosen over one shared governor object** because engines may carry different configs and arbiters; production already shares a single engine, so server behaviour is unchanged.
  3. **Safety net:** dropping a process-shared governor returns any orphaned (committed, never released) bytes to the process total.
  4. **Kill switch:** `UZU_GOVERNOR_PER_ENGINE=1` restores isolated per-engine accounting without a code change.
  5. `MemorySnapshot` gains `process_reserved_bytes` (additive); `effective_used_bytes` and pressure use it.
- **Known limits:** the transient packed weight copies made while building MoE layers (`backends/metal/kernel/moe/mega.rs`) are still not reserved; an engine with a small custom limit can be refused because of another engine's reservations (intended). Rollback: revert the commit, or set `UZU_GOVERNOR_PER_ENGINE=1`.

## ADR-009: Phase 5 Sidecar GPU/ANE Routing (opt-in `auto` mode)
- **Date:** 2026-12-15
- **Status:** Accepted
- **Context:** The user wants the LFM3 sidecar on the GPU when it is free and on the ANE when the Qwen4 coder is using the GPU. Until now ANE use was static (whenever eligible), and compactor jobs waited for every coder request to finish, so they never used the ANE while the coder was busy. User measurements on the M4 Pro: ANE prefill (with CPU attention) ~388 tok/s vs Metal ~1906 tok/s, at higher power, so ANE only pays off while the GPU is busy.
- **Decisions:**
  1. **Opt-in mode, default unchanged:** `--sidecar-routing static|auto` (env `UZU_SIDECAR_ROUTING`; the flag wins). `static` is byte-for-byte today's behaviour.
  2. **Prefill decision in `auto`:** after all ANE eligibility checks (including the 4096-token cap), the sidecar prefills on the ANE only while a coder request is active (`GpuPriorityArbiter::active_coder_count() > 0`), otherwise on Metal. The signal is per coder HTTP request (also counts queued requests; the coder session is serial, so a queued request implies a running one). The decision is made once at prefill start; ANE cannot take over a prefill already running on Metal or vice versa.
  3. **Compactor in `auto` (user choice: "run now on ANE"):** when a coder is active, the sidecar has an ANE binding, and a conservative size bound (bytes/2.5 + 128 template tokens ≤ cap − cap/8) says the prompt fits, the job starts immediately; its short decode (≤512–768 tokens) shares the GPU with the coder. Otherwise it waits as before. The mode is injected via `CompactorConfig.sidecar_routing`.
  4. **Decode stays on Metal** (ANE decode is impractical); sidecar chat requests keep running concurrently with the coder as before.
  5. **Observability:** arbiter counters `sidecar_prefills_on_ane` (successful ANE prefills) and `sidecar_prefills_on_metal_by_routing`, plus log lines; a startup warning when `auto` cannot take effect (no `--enable-ane-lfm3`, no sidecar model, or no ANE binding).
- **Known limits:** with the default cap the compactor run-now window is narrow (tool outputs of ~8.0–8.2k chars); larger filter inputs and episode summaries still wait. Shrinking filter input to fit the ANE was rejected for now because it lowers summary quality and the summary is cached. Multi-turn sidecar prompts (`context_length > 0`) still cannot use the ANE; that needs Metal→ANE state transfer and is deferred to its own phase (user decision). Counters have no HTTP endpoint yet. Rollback: leave `--sidecar-routing` unset (default `static`), or revert the Phase 5 commits.
