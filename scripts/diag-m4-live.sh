#!/usr/bin/env bash
# Live A/B diagnostics for the local M4 coder server. The server is restarted
# for each configuration, and each configuration is probed with the same prompt.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="$REPO_ROOT/scripts/run-m4-coder-server.sh"
CLI_BIN="$REPO_ROOT/target/release/cli"
PORT=8000
BASE_URL="http://127.0.0.1:$PORT"
LOG_DIR="${DIAG_LOG_DIR:-$HOME/Code/m4-coder-rs-logs/diag-m4-live}"
SERVER_TIMEOUT="${DIAG_SERVER_TIMEOUT:-900}"
SERVER_PID=""
SERVER_LOG=""

QWEN4_MANIFEST="/Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-nvfp4"
QWEN4_DFLASH2_MANIFEST="/Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-dflash2-nvfp4"
LFM3_MANIFEST="/Users/Shared/ollama/manifests/registry.ollama.ai/library/lfm3/1.7b-mxfp8"

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

api() {
  if [[ -n "${M4_CODER_API_KEY:-}" ]]; then
    curl -sS -K <(printf 'header = "Authorization: Bearer %s"\n' "$M4_CODER_API_KEY") "$@"
  else
    curl -sS "$@"
  fi
}

json_get() {
  python3 -I -c 'import json,sys
try:
    d=json.load(open(sys.argv[1]))
    v=eval(sys.argv[2])
    print("" if v is None else v)
except Exception:
    print("")' "$1" "$2"
}

memory_pressure_status() {
  memory_pressure -Q 2>/dev/null |
    sed -n 's/^System-wide memory free percentage: /% free: /p' |
    tail -n 1
}

start_server() {
  local variant="$1"
  SERVER_LOG="$LOG_DIR/$variant.server.log"
  : >"$SERVER_LOG"

  if [[ "$variant" == "A" ]]; then
    UZU_KV_LAYOUT=int8_wht \
      M4_CODER_ENABLE_ANE=1 \
      M4_CODER_ENABLE_SIDECAR=1 \
      UZU_PLE_BACKING=mmap \
      UZU_HOT_GPU_SLOTS=16 \
      "$LAUNCHER" >"$SERVER_LOG" 2>&1 &
  elif [[ "$variant" == "B" ]]; then
    UZU_KV_LAYOUT=int8_wht \
      M4_CODER_ENABLE_ANE=0 \
      M4_CODER_ENABLE_SIDECAR=1 \
      UZU_PLE_BACKING=pread \
      UZU_HOT_GPU_SLOTS=4 \
      "$LAUNCHER" >"$SERVER_LOG" 2>&1 &
  else
    UZU_KV_LAYOUT=int8_wht \
      M4_CODER_ENABLE_ANE=0 \
      M4_CODER_ENABLE_SIDECAR=0 \
      UZU_PLE_BACKING=pread \
      UZU_HOT_GPU_SLOTS=4 \
      "$LAUNCHER" >"$SERVER_LOG" 2>&1 &
  fi
  SERVER_PID=$!

  local elapsed=0
  while ((elapsed < SERVER_TIMEOUT)); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      printf 'ERROR: server %s exited during startup.\n' "$variant" >&2
      tail -n 80 "$SERVER_LOG" >&2
      exit 1
    fi
    if api --max-time 2 "$BASE_URL/v1/models" >/dev/null 2>&1; then
      return
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done

  printf 'ERROR: server %s did not become ready within %ss.\n' "$variant" "$SERVER_TIMEOUT" >&2
  tail -n 80 "$SERVER_LOG" >&2
  exit 1
}

stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}

make_request_body() {
  local preset="$1" outfile="$2"
  python3 -I -c 'import json,sys
preset=sys.argv[1]
code="\n".join(
    "fn helper_%d(x: u64) -> u64 { x.wrapping_mul(%d).rotate_left(%d) }" %
    (i, i*7+3, i%13)
    for i in range(90)
)
prompt=("Review this Rust file. Identify the most important correctness and performance "
        "issues, then propose concrete fixes with code examples.\n\n```rust\n" +
        code +
        "\n```\n\nReturn a concise implementation plan.")
b={"model":"qwen4-coder-fast","stream":False,"max_tokens":256,
   "messages":[{"role":"user","content":prompt}]}
if preset=="greedy":
    b["temperature"]=0
else:
    b["temperature"]=0.7
    b["top_p"]=0.95
    b["presence_penalty"]=1.5
print(json.dumps(b))' "$preset" >"$outfile"
}

run_check() {
  local variant="$1" preset="$2"
  local body="$LOG_DIR/$variant-$preset.body.json"
  local out="$LOG_DIR/$variant-$preset.out.json"
  local before res http time_total completion decode_tps
  local spec_toks spec_passes spec_accepted rss_mib phys_mib vm_wired_mib pressure

  make_request_body "$preset" "$body"
  before="$(wc -l <"$SERVER_LOG" | tr -d ' ')"
  res="$(api -o "$out" -w '%{http_code} %{time_total}\n' --max-time 600 \
    -H 'Content-Type: application/json' --data @"$body" \
    "$BASE_URL/v1/chat/completions" || true)"
  http="${res%% *}"
  time_total="${res##* }"

  if [[ "$http" != "200" ]]; then
    printf 'ERROR: %s/%s request failed (HTTP %s).\n' "$variant" "$preset" "$http" >&2
    tail -n 20 "$out" >&2 || true
    exit 1
  fi

  decode_tps="$(tail -n +$((before + 1)) "$SERVER_LOG" |
    sed -nE 's/.*decode [0-9]+ tok @ ([0-9.]+) tok\/s.*/\1/p' |
    tail -n 1)"
  completion="$(json_get "$out" 'd["usage"]["completion_tokens"]')"
  if [[ -z "$decode_tps" && -n "$completion" ]]; then
    decode_tps="$(awk -v n="$completion" -v t="$time_total" 'BEGIN { if (t > 0) printf "%.2f~", n/t }')"
  fi
  [[ -n "$decode_tps" ]] || decode_tps="-"

  spec_toks="$(json_get "$out" 'd["usage"].get("spec_tokens_per_pass")')"
  spec_passes="$(json_get "$out" 'd["usage"].get("spec_lookup_passes")')"
  spec_accepted="$(json_get "$out" 'd["usage"].get("spec_lookup_accepted")')"
  [[ -n "$spec_toks" ]] || spec_toks="-"
  [[ -n "$spec_passes" ]] || spec_passes="-"
  [[ -n "$spec_accepted" ]] || spec_accepted="-"

  rss_mib="$(ps -o rss= -p "$SERVER_PID" | awk '{printf "%.1f", $1/1024}')"
  phys_mib="$(footprint --format bytes -p "$SERVER_PID" 2>/dev/null |
    awk '/^[[:space:]]*phys_footprint:[[:space:]]*[0-9]+[[:space:]]*B/ {printf "%.1f", $2/1048576; exit}')"
  [[ -n "$phys_mib" ]] || phys_mib="-"
  vm_wired_mib="$(vm_stat 2>/dev/null |
    awk '/page size of [0-9]+ bytes/ {for (i=1; i<=NF; i++) if ($i ~ /^[0-9]+$/) ps=$i}
         /^Pages wired down:/ {gsub(/\./, "", $4); wired=$4}
         END {if (ps > 0 && wired != "") printf "%.1f", (wired * ps)/1048576}')"
  [[ -n "$vm_wired_mib" ]] || vm_wired_mib="-"
  pressure="$(memory_pressure_status)"
  [[ -n "$pressure" ]] || pressure="unknown"

  printf '%-7s %-8s %12s %18s %18s %18s %10s %10s %12s %16s\n' \
    "$variant" "$preset" "$decode_tps" "$spec_toks" "$spec_passes" \
    "$spec_accepted" "$rss_mib" "$phys_mib" "$vm_wired_mib" "$pressure"
}

mkdir -p "$LOG_DIR"
[[ -x "$LAUNCHER" ]] || die "$LAUNCHER is not executable"
[[ -x "$CLI_BIN" ]] || die "$CLI_BIN not found; build cli with --features ane"
command -v curl >/dev/null 2>&1 || die "curl not found"
command -v python3 >/dev/null 2>&1 || die "python3 not found"
command -v footprint >/dev/null 2>&1 || die "footprint not found"
if api --max-time 1 "$BASE_URL/v1/models" >/dev/null 2>&1; then
  die "port $PORT is already in use; stop the current server before running this diagnostic"
fi

printf 'Host: '
pmset -g batt 2>/dev/null | sed -n '1p'
printf 'iogpu.wired_limit_mb: %s\n' "$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo unknown)"
printf 'memory_pressure: %s\n' "$(memory_pressure_status)"
printf 'Variants: A=(int8_wht, ANE=1, mmap, 16 slots)  B=(int8_wht, ANE=0, pread, 4 slots)  C=(int8_wht, no sidecar, pread, 4 slots)\n'
printf 'Logs: %s\n\n' "$LOG_DIR"

printf '%-7s %-8s %12s %18s %18s %18s %10s %10s %12s %16s\n' \
  "RUN" "PRESET" "DECODE TOK/S" "SPEC TOK/PASS" "LOOKUP PASSES" \
  "LOOKUP ACCEPTED" "RSS MiB" "PHYS MiB" "VM WIRED MiB" "MEMORY PRESSURE"

start_server A
run_check A greedy
run_check A hermes
stop_server

start_server B
run_check B greedy
run_check B hermes
stop_server

start_server C
run_check C greedy
run_check C hermes
stop_server
