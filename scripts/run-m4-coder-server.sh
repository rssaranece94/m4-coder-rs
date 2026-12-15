#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$(sysctl -n iogpu.wired_limit_mb)" == "0" ]]; then
  echo "WARNING: iogpu.wired_limit_mb is 0; the default macOS cap is too low for dual-model serving." >&2
  echo "Run: sudo sysctl iogpu.wired_limit_mb=43008" >&2
fi

exec "$repo_root/target/release/cli" server \
  --model /Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-nvfp4 \
  --drafter-model /Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-dflash2-nvfp4 \
  --sidecar-model /Users/Shared/ollama/manifests/registry.ollama.ai/library/lfm3/1.7b-mxfp8 \
  --enable-ane-lfm3 \
  --host 127.0.0.1 \
  --port 8000
