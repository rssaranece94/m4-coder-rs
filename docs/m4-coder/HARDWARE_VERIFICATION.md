# Hardware verification checklist (M4 Pro, 48 GB)

Several changes could not be verified on the dev machine (M3 Pro, no Metal toolchain, no models). Run
`scripts/verify-m4.sh` on the M4 Pro. Nothing is downloaded: steps SKIP when model files are missing, and a missing
`xcrun metal` SKIPs `metal-build`. A SKIP is not a PASS; every step below must show PASS on the target machine.

Prerequisites: `sudo sysctl iogpu.wired_limit_mb=43008`, the three Ollama manifests present under
`/Users/Shared/ollama/manifests/registry.ollama.ai/library/` (`qwen4/35b-a3b-nvfp4`, `qwen4/35b-a3b-dflash2-nvfp4`,
`lfm3/1.7b-mxfp8`), nothing listening on port 8000, and a quiet machine (no other GPU load). Power state matters for gate6b
(see Phase 7). Logs per step go to a temp dir printed at the start (`VERIFY_LOG_DIR` to choose).

```
scripts/verify-m4.sh --list                       # steps
scripts/verify-m4.sh                              # everything (exit code != 0 if any step FAILs)
scripts/verify-m4.sh --only metal-build,unit      # selected steps (flag repeatable or comma list)
```

Run `metal-build` first: the server steps use `target/release/cli`.

## Steps

| Step | What it runs |
|---|---|
| `metal-build` | `RUSTC_BOOTSTRAP=1 cargo build --release -p cli --features ane`, then `cargo test -p uzu-engine --lib --no-run`; asserts `backends/metal/kernel/moe/icb.rs` is gone |
| `unit` | `cargo test -p uzu-engine` (default features) |
| `real-weights` | `UZU_REQUIRE_REAL_WEIGHTS=1 cargo test -p uzu-engine --lib -- <filter> --test-threads=1 --nocapture` for `real_weights`, `gate5`, `gate6`, `gate7` (libtest-mimic takes one filter per run) |
| `gate7-lookup` | same with filter `gate7` and `UZU_GATE7_REQUIRE_SPEEDUP=1` (`VERIFY_GATE7_SPEEDUP=0` for parity only) |
| `ane-cap` | unit tests `prefill_limit`, then a static-routing server and sidecar prompts of exactly 4096, 4097 and 4920 tokens |
| `server-smoke` | launcher + curl: blocking, streaming, `stop`, usage fields, routing logs, SIGINT shutdown |
| `governor-double-load` | governor unit tests; second server only with `VERIFY_DOUBLE_SERVER=1` |
| `compactor-contention` | coder tok/s solo vs. with a looping sidecar request; prints both |

## Checklist by phase

### Phase 3: shutdown and unload

| Change | Step | PASS looks like |
|---|---|---|
| `UzuLlmBackend::shutdown_shared_engines()` and the explicit teardown after `rocket.launch()` | `server-smoke` | After SIGINT the process exits within 120 s (RSS is returned to the OS on exit). Log has `server shutdown complete: sessions and engines released shared_engines=N` (the `uzu` crate's own `shared engines released` line is filtered out of the server log); port 8000 is free again. |
| Same, with ANE bundles dropped | `server-smoke` | No hang or crash on exit; the script prints RSS before shutdown. |

Manual equivalent:
```
scripts/run-m4-coder-server.sh 2>&1 | tee /tmp/m4.log     # wait for "listening"
# in another shell: kill -INT $(pgrep -f 'target/release/cli server'); then
grep "server shutdown complete" /tmp/m4.log; pgrep -f 'cli server' || echo gone
```

### Phase 4: ANE fallback, 4096 inclusive cap, ANE marker tolerance

| Change | Step | PASS looks like |
|---|---|---|
| `ANE_PREFILL_MAX_TOKENS` = `ATTENTION_SUFFIX_CAPACITY` (4096), inclusive; `check_prefill_len` | `ane-cap` | Unit tests `prefill_limit_check_rejects_only_above_max` and `prefill_limit_env_parsing` pass. Server probe with `prompt_tokens=4096`: HTTP 200, no `[ane] lfm3 prefill fallback` line. |
| Prompts above 4096 tokens fall back to Metal cleanly | `ane-cap` | HTTP 200, server stays alive, and each request whose reported `prompt_tokens` exceeds 4096 adds `[ane] lfm3 prefill fallback: ANE evaluation failed (prompt has N tokens, above the ANE prefill limit of 4096)`. The check uses the server-reported count, falling back to the target when unavailable. |
| ANE init failures degrade to Metal | `server-smoke` | Startup log shows `ANE LFM3 enabled for sidecar model`; any `[ane] ... falling back to Metal` line is explainable and requests still succeed. |
| ANE marker tolerance (gate6c) | `real-weights` (filter `gate6`) | `gate6c_ane_lfm3_parity_and_leak_test` and `gate6c_live_stream_ane_prefill_metal_decode_parity` pass. |
| ANE 4K prefill concurrent with Qwen4 decode | `real-weights` (`gate6`) | `gate6c_concurrent_4k_ane_prefill_and_qwen4_tg128`: concurrent tok/s is at least 90% of solo and wired memory is under 38.5 GiB. |

Notes: the probe uses `--sidecar-routing static` because under `auto` an idle GPU sends sidecar prefill to Metal
(`[ane] lfm3 prefill routed to Metal: GPU idle (auto routing)`), which would never exercise the ANE cap. The script
calibrates the filler word count to hit the exact token count and prints a WARN (boundary result approximate) if it cannot.
`UZU_ANE_PREFILL_MAX_TOKENS` overrides the cap (values above 4096 warn: the multi-range K/V import is not parity-verified).

### Phase 5: sidecar routing and compactor run-now on ANE

| Change | Step | PASS looks like |
|---|---|---|
| `--sidecar-routing auto` plumbing | `server-smoke` | Startup log has `sidecar prefill routing` with `mode="auto"`. |
| Idle GPU routes sidecar prefill to Metal | `server-smoke` | After an idle sidecar request the log has `[ane] lfm3 prefill routed to Metal: GPU idle (auto routing)`. |
| Compactor run-now on ANE while a coder is active | `compactor-contention` | Log has `compactor sidecar job running now: ANE prefill while the coder is active (auto routing)` (the script prints the count) and coder tok/s drops by no more than 10% (`VERIFY_MAX_DROP_PCT`). |

### Phase 6: prompt lookup parity and speed, ICB removal compile

| Change | Step | PASS looks like |
|---|---|---|
| `backends/metal/kernel/moe/icb.rs` deleted; Metal kernels still compile | `metal-build` | Both cargo commands succeed; the script reports `icb.rs is absent`. FAIL here is the highest-priority finding: it was never compiled after the deletion. |
| Prompt lookup greedy parity (lookup on == lookup off, token for token) | `gate7-lookup` | `gate7_prompt_lookup_greedy_parity_and_speed` passes. |
| Stochastic parity and speedup (being added to the gate7 tests by another change; referenced by the `gate7` prefix) | `gate7-lookup` | All `gate7*` tests pass with `UZU_GATE7_REQUIRE_SPEEDUP=1`; the `[gate7] lookup off/on: ... tok/s ... lookup_passes=... accepted=...` lines show lookup on faster than off. |
| Lookup active in the server | `server-smoke` | Startup log has the prompt-lookup config line; blocking usage JSON contains `spec_tokens_per_pass`. |

Prompt-lookup tuning env vars (read in code): `UZU_PROMPT_LOOKUP`, `UZU_PROMPT_LOOKUP_MIN_NGRAM`,
`UZU_PROMPT_LOOKUP_MAX_NGRAM`, `UZU_PROMPT_LOOKUP_MIN_DRAFT`.

### Phase 7: stop sequences, SSE keepalive, MoE load reservation, gate6b thresholds

| Change | Step | PASS looks like |
|---|---|---|
| `stop` sequences (`StopMatcher`) | `server-smoke` | Request with `stop: ["10"]` on a 1..20 counting prompt returns `finish_reason: "stop"`, content ends before `10`. |
| SSE keepalive | `server-smoke` | Streaming request returns HTTP 200, `data: [DONE]`, and the script reports the number of `: keep-alive` comments (3 s period, so often 0 for a short reply; to force one, use a prompt that prefill-blocks for more than 3 s and watch `smoke.stream.txt`). |
| MoE load reservation (memory governor) | `real-weights` (`real_weights`, `gate5`) | `real_weights_check3_effective_bandwidth_and_memory_governor` and `gate5_dual_model_coresident_soak_test` pass; wired memory stays under the governor limit. |
| Process-wide governor | `governor-double-load` | Governor unit tests pass. With `VERIFY_DOUBLE_SERVER=1` the second server (port 8001) exits with a governor/memory refusal and the first keeps answering. Without that opt-in, do the manual check below. |
| gate6b thresholds | `real-weights` (filter `gate6`) | `gate6b_dflash2_greedy_parity_and_speed`: greedy parity with the drafter, and at least 75 tok/s on AC power. On battery the speed assertion is skipped (parity is still asserted) unless `UZU_GATE6B_MIN_TOKS` is set. Any value forces that floor, e.g. `UZU_GATE6B_MIN_TOKS=60 scripts/verify-m4.sh --only real-weights`. |

Manual double-load check (second server):
```
M4_CODER_DRY_RUN=1 scripts/run-m4-coder-server.sh        # prints the command
scripts/run-m4-coder-server.sh                           # terminal 1 (port 8000)
# terminal 2: same command with --port 8001 -> expect refusal (log: "memory reservation ... refused above critical")
UZU_GOVERNOR_PER_ENGINE=1 <same command, port 8001>      # kill switch: isolated per-engine accounting, no refusal
```
`UZU_GOVERNOR_PER_ENGINE=1` (or `true`) restores the old per-engine governor; do not export it while verifying the
process-wide governor. The `compactor-contention` and `ane-cap` steps start the server through the launcher, so
`M4_CODER_API_KEY`, if set, is picked up by the server and used by the script as a Bearer token (never echoed).

## Commands run by each step (copy/paste)

```
export RUSTC_BOOTSTRAP=1
# metal-build
xcrun -f metal
cargo build --release -p cli --features ane
cargo test -p uzu-engine --lib --no-run
# unit
cargo test -p uzu-engine
# real-weights (serial, one filter per run)
for f in real_weights gate5 gate6 gate7; do
  UZU_REQUIRE_REAL_WEIGHTS=1 cargo test -p uzu-engine --lib -- "$f" --test-threads=1 --nocapture
done
# gate7-lookup
UZU_REQUIRE_REAL_WEIGHTS=1 UZU_GATE7_REQUIRE_SPEEDUP=1 cargo test -p uzu-engine --lib -- gate7 --test-threads=1 --nocapture
# ane-cap
cargo test -p uzu-engine --lib -- prefill_limit --test-threads=1
M4_CODER_LOSSLESS_SPEEDUPS=0 scripts/run-m4-coder-server.sh --sidecar-routing static
#   then POST model=lfm3-sidecar prompts of 4096 / 4097 / 4920 tokens to http://127.0.0.1:8000/v1/chat/completions
#   and: grep "lfm3 prefill fallback" <server log>
# server-smoke
scripts/run-m4-coder-server.sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-coder-fast","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}'   # add -H "Authorization: Bearer $M4_CODER_API_KEY" if set
#   stream: add "stream":true and curl -N; stop: add "stop":["10"]; then SIGINT the server
# governor-double-load
cargo test -p uzu-engine --lib -- process_shared_governors_see_each_others_reservations --test-threads=1
cargo test -p uzu-engine --lib -- dropping_process_shared_governor_returns_orphaned_reservations --test-threads=1
cargo test -p uzu-engine --lib -- per_engine_env_value_parsing --test-threads=1
# compactor-contention: see scripts/verify-m4.sh (coder 256-token greedy request x3, solo vs. with a looping ~3000-word sidecar prompt)
```

## Known limitations of the script

- `compactor-contention` measures end-to-end request tok/s (completion tokens over wall time, small prefill included), not
  pure decode. The in-process equivalent with a stricter 10% limit is `gate6c_concurrent_4k_ane_prefill_and_qwen4_tg128`.
- The launcher hard-codes port 8000 and the model paths; the script SKIPs the server steps if the port is busy.
- Each server step loads the model set from scratch (minutes); `--only` lets you run them individually.
- `shellcheck` was not available on the dev machine; run it on the M4 Pro if you edit the script.
