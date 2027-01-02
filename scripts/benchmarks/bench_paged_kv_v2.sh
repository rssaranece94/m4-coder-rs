#!/usr/bin/env bash
# Reproducible AC-power live Variant B desktop A/B benchmark for paged_kv v2.
# Compares UZU_KV_LAYOUT=int8_wht, auto (D=256 K8V4 / D=128 int8_wht), and paged_nvfp4
# (D=256 Nvfp4Wht w/ boundary K8V4 / D=128 int8_wht) on:
#   M4_CODER_ENABLE_ANE=0 M4_CODER_ENABLE_SIDECAR=1 UZU_PLE_BACKING=pread UZU_HOT_GPU_SLOTS=4
#
# Usage:
#   scripts/benchmarks/bench_paged_kv_v2.sh
#   BENCH_LAYOUTS="int8_wht auto" scripts/benchmarks/bench_paged_kv_v2.sh
#   BENCH_LOG_DIR=/tmp/bench-paged-kv-v2 scripts/benchmarks/bench_paged_kv_v2.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LAUNCHER="$REPO_ROOT/scripts/run-m4-coder-server.sh"
CLI_BIN="$REPO_ROOT/target/release/cli"
PORT=8000
BASE_URL="http://127.0.0.1:$PORT"
LOG_DIR="${BENCH_LOG_DIR:-$HOME/Code/m4-coder-rs-logs/bench-paged-kv-v2}"
SERVER_TIMEOUT="${BENCH_SERVER_TIMEOUT:-900}"
OLLAMA_LIB="/Users/Shared/ollama/manifests/registry.ollama.ai/library"
if [[ -n "${M4_CODER_MODEL_MANIFEST:-}" ]]; then
  MODEL_MANIFEST="$M4_CODER_MODEL_MANIFEST"
elif [[ -n "${QWEN4_MANIFEST:-}" ]]; then
  MODEL_MANIFEST="$QWEN4_MANIFEST"
elif [[ -f "$OLLAMA_LIB/qwen4/35b-a3b-nvfp4" ]]; then
  MODEL_MANIFEST="$OLLAMA_LIB/qwen4/35b-a3b-nvfp4"
else
  MODEL_MANIFEST="$OLLAMA_LIB/qwen4/35b-a3b-dflash2-nvfp4"
fi
LAYOUTS="${BENCH_LAYOUTS:-int8_wht auto paged_nvfp4}"
SERVER_PID=""
SERVER_LOG=""

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -INT "$SERVER_PID" 2>/dev/null || true
    sleep 3
    kill -0 "$SERVER_PID" 2>/dev/null && kill -KILL "$SERVER_PID" 2>/dev/null || true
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

memory_pressure_pct() {
  memory_pressure -Q 2>/dev/null |
    sed -n 's/^System-wide memory free percentage: //p' |
    tail -n 1
}

start_server() {
  local layout="$1"
  SERVER_LOG="$LOG_DIR/$layout.server.log"
  : >"$SERVER_LOG"

  M4_CODER_MODEL_MANIFEST="$MODEL_MANIFEST" \
    UZU_KV_LAYOUT="$layout" \
    M4_CODER_ENABLE_ANE=0 \
    M4_CODER_ENABLE_SIDECAR=1 \
    UZU_PLE_BACKING=pread \
    UZU_HOT_GPU_SLOTS=4 \
    "$LAUNCHER" >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!

  local elapsed=0
  while ((elapsed < SERVER_TIMEOUT)); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      printf 'ERROR: server (%s) exited during startup.\n' "$layout" >&2
      tail -n 80 "$SERVER_LOG" >&2
      exit 1
    fi
    if api --max-time 2 "$BASE_URL/v1/models" >/dev/null 2>&1; then
      return
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done

  printf 'ERROR: server (%s) did not become ready within %ss.\n' "$layout" "$SERVER_TIMEOUT" >&2
  tail -n 80 "$SERVER_LOG" >&2
  exit 1
}

stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -INT "$SERVER_PID" 2>/dev/null || true
    sleep 3
    kill -0 "$SERVER_PID" 2>/dev/null && kill -KILL "$SERVER_PID" 2>/dev/null || true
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
  local layout="$1" preset="$2"
  local body="$LOG_DIR/$layout-$preset.body.json"
  local out="$LOG_DIR/$layout-$preset.out.json"
  local before res http time_total completion decode_tps
  local spec_toks ms_pass spec_passes spec_accepted rss_mib phys_mib vm_wired_mib free_pct

  make_request_body "$preset" "$body"
  before="$(wc -l <"$SERVER_LOG" | tr -d ' ')"
  res="$(api -o "$out" -w '%{http_code} %{time_total}\n' --max-time 600 \
    -H 'Content-Type: application/json' --data @"$body" \
    "$BASE_URL/v1/chat/completions" || true)"
  http="${res%% *}"
  time_total="${res##* }"

  if [[ "$http" != "200" ]]; then
    printf 'ERROR: %s/%s request failed (HTTP %s).\n' "$layout" "$preset" "$http" >&2
    tail -n 20 "$out" >&2 || true
    exit 1
  fi

  decode_tps="$(tail -n +$((before + 1)) "$SERVER_LOG" |
    sed -nE 's/.*decode [0-9]+ tok @ ([0-9.]+) tok\/s.*/\1/p' |
    tail -n 1)"
  completion="$(json_get "$out" 'd["usage"]["completion_tokens"]')"
  if [[ -z "$decode_tps" && -n "$completion" ]]; then
    decode_tps="$(awk -v n="$completion" -v t="$time_total" 'BEGIN { if (t > 0) printf "%.2f", n/t }')"
  fi
  [[ -n "$decode_tps" ]] || decode_tps="-"

  spec_toks="$(json_get "$out" 'd["usage"].get("spec_tokens_per_pass")')"
  spec_passes="$(json_get "$out" 'd["usage"].get("spec_lookup_passes")')"
  spec_accepted="$(json_get "$out" 'd["usage"].get("spec_lookup_accepted")')"
  if [[ -n "$spec_toks" && "$decode_tps" != "-" ]]; then
    ms_pass="$(awk -v tps="$decode_tps" -v tpp="$spec_toks" 'BEGIN { if (tps > 0) printf "%.2f", 1000.0 * tpp / tps; else print "-" }')"
  else
    ms_pass="-"
  fi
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
  free_pct="$(memory_pressure_pct)"
  [[ -n "$free_pct" ]] || free_pct="unknown"

  printf '%-12s %-7s %10s %10s %9s %8s %8s %9s %9s %10s %8s\n' \
    "$layout" "$preset" "$decode_tps" "$spec_toks" "$ms_pass" \
    "$spec_passes" "$spec_accepted" "$rss_mib" "$phys_mib" "$vm_wired_mib" "$free_pct"
}

mkdir -p "$LOG_DIR"
[[ -x "$LAUNCHER" ]] || die "$LAUNCHER is not executable"
[[ -x "$CLI_BIN" ]] || die "$CLI_BIN not found; build cli with --features ane"
command -v curl >/dev/null 2>&1 || die "curl not found"
command -v python3 >/dev/null 2>&1 || die "python3 not found"
command -v footprint >/dev/null 2>&1 || die "footprint not found"
if api --max-time 1 "$BASE_URL/v1/models" >/dev/null 2>&1; then
  die "port $PORT is already in use; stop the current server before running this benchmark"
fi

printf 'Host: '
pmset -g batt 2>/dev/null | sed -n '1p'
printf 'iogpu.wired_limit_mb: %s\n' "$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo unknown)"
printf 'swap: %s\n' "$(sysctl -n vm.swapusage 2>/dev/null || echo unknown)"
printf 'Model manifest: %s\n' "$MODEL_MANIFEST"
printf 'Profile: Variant B (M4_CODER_ENABLE_ANE=0, sidecar=1, UZU_PLE_BACKING=pread, UZU_HOT_GPU_SLOTS=4)\n'
printf 'Layouts: %s\n' "$LAYOUTS"
printf 'Logs: %s\n\n' "$LOG_DIR"

printf '%-12s %-7s %10s %10s %9s %8s %8s %9s %9s %10s %8s\n' \
  "LAYOUT" "PRESET" "TOK/S" "TOK/PASS" "MS/PASS" \
  "LKP_PASS" "LKP_ACC" "RSS MiB" "PHYS MiB" "WIRED MiB" "% FREE"

for layout in $LAYOUTS; do
  start_server "$layout"
  # Warmup request discarded so first timed pass measures steady-state decode.
  make_request_body "greedy" "$LOG_DIR/$layout-warmup.body.json"
  api -o /dev/null --max-time 600 -H 'Content-Type: application/json' \
    --data @"$LOG_DIR/$layout-warmup.body.json" "$BASE_URL/v1/chat/completions" || true
  run_check "$layout" greedy
  run_check "$layout" hermes
  stop_server
done
