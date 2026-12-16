#!/usr/bin/env bash
# Launches the local M4 coder server. Extra arguments are forwarded to `cli server`.
#   M4_CODER_LOSSLESS_SPEEDUPS=0  omit --prompt-lookup and --sidecar-routing auto (both are on by default)
#   M4_CODER_DRY_RUN=1            print the assembled command instead of running it
#   Server stdout/stderr are also appended to ~/Code/m4-coder-rs-logs/hermes.log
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

if [[ "${M4_CODER_DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "$bin" "${args[@]}" "$@"
  printf '\n'
  exit 0
fi

log_dir="$HOME/Code/m4-coder-rs-logs"
mkdir -p "$log_dir"
exec > >(tee -a "$log_dir/hermes.log") 2>&1
exec "$bin" "${args[@]}" "$@"
