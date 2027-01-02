#!/usr/bin/env bash
# Launches the local M4 coder server. Extra arguments are forwarded to `cli server`.
#   M4_CODER_ENABLE_SIDECAR=0     omit --sidecar-model (also disables ANE and sidecar routing; default: 1)
#   M4_CODER_ENABLE_ANE=1         enable --enable-ane-lfm3 and ANE sidecar routing flags (default: 0, saves ~2.7-3.2 GiB)
#   M4_CODER_LOSSLESS_SPEEDUPS=0  omit --prompt-lookup and (when ANE is enabled) --sidecar-routing auto (default: 1)
#   M4_CODER_ENGINE_FLAGS=0       set none of the engine flags below (each is on by default)
#   M4_CODER_DRY_RUN=1            print the engine flags and the assembled command instead of running it
#   UZU_ANE_ATTN_ACCELERATE=0     use the old scalar attention in ANE sidecar prefill (default when ANE=1: 1, ADR-016)
#   UZU_SIDECAR_ANE_ON_BATTERY=0  keep idle-coder sidecar prefill on Metal when on battery (default when ANE=1: 1, ADR-019)
#   Server stdout/stderr are also appended to ~/Code/m4-coder-rs-logs/hermes.log
#
# Engine flags (docs/m4-coder/DECISIONS.md). Each one already set in the environment is kept, so e.g.
# UZU_KERNEL_CHECK=off or UZU_LOOKUP_DEEP_VERIFY=127 overrides the default here:
#   UZU_LOOKUP_DEEP_VERIFY=63    deep prompt-lookup verify, drafts up to 63 tokens (ADR-016; needs --prompt-lookup)
#   UZU_LOOKUP_DEEP_ADAPTIVE=1   grow the deep cap only after full accepts (ADR-017); with 63: 1.45-1.48x on copy-heavy
#                                prompts, 0.95-0.97x on low-copy prompts, output identical
#   UZU_SCREENED_HEAD=1          exact screened LM head for 1-row greedy readouts (ADR-019); 1.00-1.07x, output identical
#   UZU_PLE_PREWARM=0            PLE page-cache pre-warm off (ADR-021): it holds 10.7 GiB of page cache and pushed
#                                memory pressure into the red; set 1 with UZU_PLE_BACKING=mmap for cold-cache warming
#   UZU_PLE_BACKING=pread        read PLE shards via F_NOCACHE pread instead of mmap (set mmap for old behavior)
#   UZU_HOT_GPU_SLOTS=4          wired Tier-1 DeltaNet checkpoint slots (default 4, down from 16; saves ~0.80 GiB)
#   M4_CODER_TOOL_FILTER_THRESHOLD=5000  lfm3-sidecar tool-output filter threshold in tokens (0 disables;
#                                keeps router-capped 12K-char source reads verbatim for Hermes while filtering huge logs)
#   UZU_ANE_PREFILL_MAX_TOKENS=8192  (when M4_CODER_ENABLE_ANE=1) sidecar prompts up to 8192 tokens prefill on the ANE
#                                (engine default 4096); above 4096 the ANE->Metal K/V import has no hardware parity test
#   UZU_KERNEL_CHECK=race        load-time bit check and race of the new kernels (ADR-022); a failed check falls back to
#                                the old path; adds about 4 s to load
#   UZU_KV_LAYOUT=int8_wht       KV cache layout (default: int8_wht). Set UZU_KV_LAYOUT=paged (K8V4) to activate 4-stream
#                                continuous batching (or paged_bf16 for lossless 16-bit KV, paged_nvfp4 for compact KV)
#   UZU_MAX_CONCURRENT_SEQS=4    concurrent primary streams when a paged KV layout is active (default 4 on paged, 1 else; max 6)
#   UZU_MAX_CONTEXT_LENGTH=524288  optional context cap (up to 512K) propagated to both solo DFlash2 and BatchScheduler
#   UZU_MAX_PHYSICAL_BLOCKS=1280 optional override for sparse KV pool blocks (auto-sized >= 1024 at 512K)
#   UZU_PREFILL_CHUNK_TOKENS=1024  chunked prefill step size interleaved between batched decode ticks (default: 1024)
#   UZU_RADIX_CACHE_DIR=<dir>    optional NVMe directory for persistent radix + DFlash2 checkpoints (off when unset;
#                                capped by UZU_RADIX_CACHE_MAX_GB, default 8 GiB; use 24 for 400K sessions)
#   UZU_TIER2_CHECKPOINT_MAX_MB=4096  optional Tier-2 host checkpoint RAM budget in MiB (default: 1024)
#   UZU_HIGH_CTX_CHECKPOINT_INTERVAL=65536  periodic checkpoint spacing above 64K tokens (default: 65536)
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

enable_sidecar="${M4_CODER_ENABLE_SIDECAR:-1}"
enable_ane="${M4_CODER_ENABLE_ANE:-0}"
if [[ "$enable_sidecar" == "0" ]]; then
  enable_ane="0"
fi

ollama_lib="/Users/Shared/ollama/manifests/registry.ollama.ai/library"
default_base_manifest="$ollama_lib/qwen4/35b-a3b-nvfp4"
default_bundled_manifest="$ollama_lib/qwen4/35b-a3b-dflash2-nvfp4"
if [[ -n "${M4_CODER_MODEL_MANIFEST:-}" ]]; then
  model_manifest="$M4_CODER_MODEL_MANIFEST"
elif [[ -n "${QWEN4_MANIFEST:-}" ]]; then
  model_manifest="$QWEN4_MANIFEST"
elif [[ -f "$default_base_manifest" ]]; then
  model_manifest="$default_base_manifest"
else
  model_manifest="$default_bundled_manifest"
fi
drafter_manifest="${M4_CODER_DRAFTER_MANIFEST:-$default_bundled_manifest}"

args=(
  server
  --model "$model_manifest"
)
# Only pass --drafter-model when explicitly set or when using a local manifest path (not a Mirai catalog ID
# like `trymirai/Qwen4-35B-A3B-M`, which bundles its own `speculator/` directory).
if [[ -n "${M4_CODER_DRAFTER_MANIFEST:-}" && "$M4_CODER_DRAFTER_MANIFEST" != "$model_manifest" && -f "$M4_CODER_DRAFTER_MANIFEST" ]]; then
  args+=(--drafter-model "$M4_CODER_DRAFTER_MANIFEST")
elif [[ "$model_manifest" == /* && -n "$drafter_manifest" && "$drafter_manifest" != "$model_manifest" && -f "$drafter_manifest" ]]; then
  args+=(--drafter-model "$drafter_manifest")
fi

if [[ "$enable_sidecar" != "0" ]]; then
  args+=(--sidecar-model /Users/Shared/ollama/manifests/registry.ollama.ai/library/lfm3/1.7b-mxfp8)
fi

if [[ "$enable_ane" == "1" ]]; then
  args+=(--enable-ane-lfm3)
fi

args+=(
  --host 127.0.0.1
  --port 8000
  # Stability fix, not a speedup: quoted <tool_call>/<function=> tags stay text and drifted Qwen4 calls are
  # recovered. Deleting this line is the kill switch.
  --tool-call-recovery
)

# Output-identical speedups: prompt-lookup drafting (verified by the target model) and, when ANE is enabled,
# which chip runs sidecar prefill (omitting --sidecar-routing auto avoids spurious warnings when ANE is off).
if [[ "${M4_CODER_LOSSLESS_SPEEDUPS:-1}" != "0" ]]; then
  args+=(--prompt-lookup)
  if [[ "$enable_ane" == "1" ]]; then
    args+=(--sidecar-routing auto)
  fi
fi

# ANE sidecar prefill settings (only exported when M4_CODER_ENABLE_ANE=1).
# Accelerate attention: 3-19x faster ANE prefill, relative error ~7e-6 vs the scalar path (gate6c 16/16 tokens).
# Battery rule: with auto routing and the coder idle, prompts of >= UZU_SIDECAR_BATTERY_MIN_TOKENS (2048) use the
# ANE while unplugged; on AC nothing changes.
ane_flags=()
if [[ "$enable_ane" == "1" ]]; then
  export UZU_ANE_ATTN_ACCELERATE="${UZU_ANE_ATTN_ACCELERATE:-1}"
  export UZU_SIDECAR_ANE_ON_BATTERY="${UZU_SIDECAR_ANE_ON_BATTERY:-1}"
  ane_flags+=(UZU_ANE_ATTN_ACCELERATE UZU_SIDECAR_ANE_ON_BATTERY)
fi

# Engine flags: defaults only, a value already in the environment wins. Kill switch: M4_CODER_ENGINE_FLAGS=0.
engine_flags=()
if [[ "${M4_CODER_ENGINE_FLAGS:-1}" != "0" ]]; then
  export UZU_LOOKUP_DEEP_VERIFY="${UZU_LOOKUP_DEEP_VERIFY:-63}"
  export UZU_LOOKUP_DEEP_ADAPTIVE="${UZU_LOOKUP_DEEP_ADAPTIVE:-1}"
  export UZU_SCREENED_HEAD="${UZU_SCREENED_HEAD:-1}"
  export UZU_KERNEL_CHECK="${UZU_KERNEL_CHECK:-race}"
  # The pre-warm reads 10.7 GiB into the page cache and pushed memory pressure into the red on 48 GiB (ADR-021).
  export UZU_PLE_PREWARM="${UZU_PLE_PREWARM:-0}"
  export UZU_PLE_BACKING="${UZU_PLE_BACKING:-pread}"
  export UZU_HOT_GPU_SLOTS="${UZU_HOT_GPU_SLOTS:-4}"
  export M4_CODER_TOOL_FILTER_THRESHOLD="${M4_CODER_TOOL_FILTER_THRESHOLD:-5000}"
  engine_flags+=(UZU_LOOKUP_DEEP_VERIFY UZU_LOOKUP_DEEP_ADAPTIVE UZU_SCREENED_HEAD UZU_KERNEL_CHECK \
    UZU_PLE_PREWARM UZU_PLE_BACKING UZU_HOT_GPU_SLOTS M4_CODER_TOOL_FILTER_THRESHOLD)
  if [[ -n "${UZU_KV_LAYOUT:-}" ]]; then
    export UZU_KV_LAYOUT
    engine_flags+=(UZU_KV_LAYOUT)
  fi
  if [[ -n "${UZU_RADIX_CACHE_DIR:-}" ]]; then
    export UZU_RADIX_CACHE_DIR
    export UZU_RADIX_CACHE_MAX_GB="${UZU_RADIX_CACHE_MAX_GB:-8}"
    engine_flags+=(UZU_RADIX_CACHE_DIR UZU_RADIX_CACHE_MAX_GB)
  fi
  if [[ -n "${UZU_MAX_CONCURRENT_SEQS:-}" ]]; then
    export UZU_MAX_CONCURRENT_SEQS
    engine_flags+=(UZU_MAX_CONCURRENT_SEQS)
  fi
  if [[ -n "${UZU_MAX_CONTEXT_LENGTH:-}" ]]; then
    export UZU_MAX_CONTEXT_LENGTH
    engine_flags+=(UZU_MAX_CONTEXT_LENGTH)
  fi
  if [[ -n "${UZU_MAX_PHYSICAL_BLOCKS:-}" ]]; then
    export UZU_MAX_PHYSICAL_BLOCKS
    engine_flags+=(UZU_MAX_PHYSICAL_BLOCKS)
  fi
  if [[ -n "${UZU_TIER2_CHECKPOINT_MAX_MB:-}" ]]; then
    export UZU_TIER2_CHECKPOINT_MAX_MB
    engine_flags+=(UZU_TIER2_CHECKPOINT_MAX_MB)
  fi
  if [[ -n "${UZU_HIGH_CTX_CHECKPOINT_INTERVAL:-}" ]]; then
    export UZU_HIGH_CTX_CHECKPOINT_INTERVAL
    engine_flags+=(UZU_HIGH_CTX_CHECKPOINT_INTERVAL)
  fi
  export UZU_PREFILL_CHUNK_TOKENS="${UZU_PREFILL_CHUNK_TOKENS:-1024}"
  engine_flags+=(UZU_PREFILL_CHUNK_TOKENS)
  if [[ "$enable_ane" == "1" ]]; then
    export UZU_ANE_PREFILL_MAX_TOKENS="${UZU_ANE_PREFILL_MAX_TOKENS:-8192}"
    engine_flags+=(UZU_ANE_PREFILL_MAX_TOKENS)
  fi
fi

if [[ "${M4_CODER_DRY_RUN:-0}" == "1" ]]; then
  for name in ${ane_flags[@]+"${ane_flags[@]}"} ${engine_flags[@]+"${engine_flags[@]}"}; do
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
