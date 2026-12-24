#!/usr/bin/env bash
# Launches the local M4 coder server. Extra arguments are forwarded to `cli server`.
#   M4_CODER_LOSSLESS_SPEEDUPS=0  omit --prompt-lookup and --sidecar-routing auto (both are on by default)
#   M4_CODER_ENGINE_FLAGS=0       set none of the engine flags below (each is on by default)
#   M4_CODER_DRY_RUN=1            print the engine flags and the assembled command instead of running it
#   UZU_ANE_ATTN_ACCELERATE=0     use the old scalar attention in ANE sidecar prefill (default here: 1, ADR-016)
#   UZU_SIDECAR_ANE_ON_BATTERY=0  keep idle-coder sidecar prefill on Metal when on battery (default here: 1, ADR-019)
#   Server stdout/stderr are also appended to ~/Code/m4-coder-rs-logs/hermes.log
#
# Engine flags (docs/m4-coder/DECISIONS.md). Each one already set in the environment is kept, so e.g.
# UZU_KERNEL_CHECK=off or UZU_LOOKUP_DEEP_VERIFY=127 overrides the default here:
#   UZU_LOOKUP_DEEP_VERIFY=63    deep prompt-lookup verify, drafts up to 63 tokens (ADR-016; needs --prompt-lookup)
#   UZU_LOOKUP_DEEP_ADAPTIVE=1   grow the deep cap only after full accepts (ADR-017); with 63: 1.45-1.48x on copy-heavy
#                                prompts, 0.95-0.97x on low-copy prompts, output identical
#   UZU_SCREENED_HEAD=1          exact screened LM head for 1-row greedy readouts (ADR-019); 1.00-1.07x, output identical
#   UZU_PLE_PREWARM=0            PLE page-cache pre-warm off (ADR-021): it holds 10.7 GiB of page cache and pushed
#                                memory pressure into the red; set 1 for +13% on the first answer after a cold cache
#   UZU_ANE_PREFILL_MAX_TOKENS=8192  sidecar prompts up to 8192 tokens prefill on the ANE (engine default 4096); above
#                                4096 the ANE->Metal K/V import is multi-range, which has no hardware parity test
#   UZU_KERNEL_CHECK=race        load-time bit check and race of the new kernels (ADR-022); a failed check falls back to
#                                the old path; adds about 4 s to load
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bin="$repo_root/target/release/cli"

if [[ "$(sysctl -n iogpu.wired_limit_mb)" == "0" ]]; then
  echo "WARNING: iogpu.wired_limit_mb is 0; the default macOS cap is too low for dual-model serving." >&2
  echo "Run: sudo sysctl iogpu.wired_limit_mb=43008" >&2
fi

if [[ ! -x "$bin" && "${M4_CODER_DRY_RUN:-0}" != "1" ]]; then
  echo "ERROR: $bin not found. Build it with:" >&2
  echo "  cd \"$repo_root\" && RUSTC_BOOTSTRAP=1 cargo build --release -p cli --features ane" >&2
  exit 1
fi

args=(
  server
  --model /Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-nvfp4
  --drafter-model /Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-dflash2-nvfp4
  --sidecar-model /Users/Shared/ollama/manifests/registry.ollama.ai/library/lfm3/1.7b-mxfp8
  --enable-ane-lfm3
  --host 127.0.0.1
  --port 8000
  # Stability fix, not a speedup: quoted <tool_call>/<function=> tags stay text and drifted Qwen4 calls are
  # recovered. Deleting this line is the kill switch.
  --tool-call-recovery
)

# Output-identical speedups: prompt-lookup drafting (verified by the target model) and which chip runs sidecar prefill.
if [[ "${M4_CODER_LOSSLESS_SPEEDUPS:-1}" != "0" ]]; then
  args+=(--prompt-lookup --sidecar-routing auto)
fi

# ANE sidecar prefill settings. The code defaults stay off; the launcher turns them on unless already set.
# Accelerate attention: 3-19x faster ANE prefill, relative error ~7e-6 vs the scalar path (gate6c 16/16 tokens).
# Battery rule: with auto routing and the coder idle, prompts of >= UZU_SIDECAR_BATTERY_MIN_TOKENS (2048) use the
# ANE while unplugged; on AC nothing changes.
export UZU_ANE_ATTN_ACCELERATE="${UZU_ANE_ATTN_ACCELERATE:-1}"
export UZU_SIDECAR_ANE_ON_BATTERY="${UZU_SIDECAR_ANE_ON_BATTERY:-1}"

# Engine flags: defaults only, a value already in the environment wins. Kill switch: M4_CODER_ENGINE_FLAGS=0.
engine_flags=()
if [[ "${M4_CODER_ENGINE_FLAGS:-1}" != "0" ]]; then
  export UZU_LOOKUP_DEEP_VERIFY="${UZU_LOOKUP_DEEP_VERIFY:-63}"
  export UZU_LOOKUP_DEEP_ADAPTIVE="${UZU_LOOKUP_DEEP_ADAPTIVE:-1}"
  export UZU_SCREENED_HEAD="${UZU_SCREENED_HEAD:-1}"
  export UZU_KERNEL_CHECK="${UZU_KERNEL_CHECK:-race}"
  # The pre-warm reads 10.7 GiB into the page cache and pushed memory pressure into the red on 48 GiB (ADR-021).
  export UZU_PLE_PREWARM="${UZU_PLE_PREWARM:-0}"
  export UZU_ANE_PREFILL_MAX_TOKENS="${UZU_ANE_PREFILL_MAX_TOKENS:-8192}"
  engine_flags+=(UZU_LOOKUP_DEEP_VERIFY UZU_LOOKUP_DEEP_ADAPTIVE UZU_SCREENED_HEAD UZU_KERNEL_CHECK UZU_PLE_PREWARM \
    UZU_ANE_PREFILL_MAX_TOKENS)
fi

if [[ "${M4_CODER_DRY_RUN:-0}" == "1" ]]; then
  printf '%s ' "UZU_ANE_ATTN_ACCELERATE=${UZU_ANE_ATTN_ACCELERATE}" "UZU_SIDECAR_ANE_ON_BATTERY=${UZU_SIDECAR_ANE_ON_BATTERY}"
  for name in ${engine_flags[@]+"${engine_flags[@]}"}; do
    printf '%s=%q ' "$name" "${!name}"
  done
  printf '%q ' "$bin" "${args[@]}" "$@"
  printf '\n'
  exit 0
fi

log_dir="$HOME/Code/m4-coder-rs-logs"
mkdir -p "$log_dir"
exec > >(tee -a "$log_dir/hermes.log") 2>&1
exec "$bin" "${args[@]}" "$@"
