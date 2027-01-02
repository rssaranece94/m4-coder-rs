#!/usr/bin/env bash
# Hardware verification for changes that could not be checked on the dev machine (no Metal toolchain, no models).
# Run on the M4 Pro (48 GB). Nothing is downloaded: model paths are checked and steps SKIP when they are missing.
#
#   scripts/verify-m4.sh                       run every step
#   scripts/verify-m4.sh --list                list steps
#   scripts/verify-m4.sh --only unit           run one step (repeat the flag or use a comma list)
#   scripts/verify-m4.sh --only metal-build,unit
#
# Environment:
#   M4_CODER_API_KEY          forwarded to the server and used as a Bearer token only when set (never printed)
#   VERIFY_LOG_DIR            where per-step logs go. Default: ~/Code/m4-coder-rs-logs/<YYYYmmdd-HHMMSS>, one folder
#                             per run, with ~/Code/m4-coder-rs-logs/latest linked to it; falls back to a mktemp dir
#                             when that folder cannot be created. The path is printed at start and in the summary.
#   VERIFY_SERVER_TIMEOUT     seconds to wait for the server to load models (default 900)
#   VERIFY_CODER_MODEL        coder alias for chat requests (default qwen4-coder-fast)
#   VERIFY_GATE7_SPEEDUP=0    run gate7 without UZU_GATE7_REQUIRE_SPEEDUP=1 (parity only)
#   VERIFY_DOUBLE_SERVER=1    governor-double-load: also start a second server (loads a second model set; opt-in)
#   VERIFY_MAX_DROP_PCT       compactor-contention: FAIL if coder tok/s drops by more than this percent (default 10)
#   VERIFY_UNIT_HEAVY=1       unit: also run the heavy model tests (real_weights, gate5-8); by default the real-weights
#                             and gate7-lookup steps run them, one at a time
#   VERIFY_PROGRESS_SECS      seconds between progress lines while a cargo command runs (default 60)
#   VERIFY_REQUIRE_DROP=1     compactor-contention: assert the drop limit on battery too (also sets UZU_GATE6C_REQUIRE_DROP=1)
#   VERIFY_ENGINE_FEATURES    cargo features for every uzu-engine test run (default "ane", so gate6c ANE tests compile)
#   UZU_GATE6B_MIN_TOKS       force the gate6b tok/s floor (default 75 on AC; on battery the speed assert is skipped unless this is set)
#   UZU_GATE9_LENS            ane-long: comma-separated prompt lengths (default 4096,6144,8192,12288,16384); the step raises
#                             UZU_ANE_PREFILL_MAX_TOKENS to the longest for that run only
#   UZU_GOVERNOR_PER_ENGINE=1 kill switch: isolated per-engine governor (do not set when verifying the governor)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="$REPO_ROOT/scripts/run-m4-coder-server.sh"
CLI_BIN="$REPO_ROOT/target/release/cli"

# Same paths as scripts/run-m4-coder-server.sh and crates/uzu-engine/unit/real_weights_smoke_test.rs.
OLLAMA_LIB="/Users/Shared/ollama/manifests/registry.ollama.ai/library"
QWEN4_BASE_MANIFEST="$OLLAMA_LIB/qwen4/35b-a3b-nvfp4"
QWEN4_DFLASH2_MANIFEST="$OLLAMA_LIB/qwen4/35b-a3b-dflash2-nvfp4"
if [[ -n "${M4_CODER_MODEL_MANIFEST:-}" ]]; then
  QWEN4_MANIFEST="$M4_CODER_MODEL_MANIFEST"
elif [[ -n "${QWEN4_MANIFEST:-}" ]]; then
  QWEN4_MANIFEST="$QWEN4_MANIFEST"
elif [[ -f "$QWEN4_BASE_MANIFEST" ]]; then
  QWEN4_MANIFEST="$QWEN4_BASE_MANIFEST"
else
  QWEN4_MANIFEST="$QWEN4_DFLASH2_MANIFEST"
fi
LFM3_MANIFEST="$OLLAMA_LIB/lfm3/1.7b-mxfp8"

ENGINE_FEATURES="${VERIFY_ENGINE_FEATURES-ane}"
PORT=8000 # hard-coded by the launcher
BASE_URL="http://127.0.0.1:$PORT"
CODER_MODEL="${VERIFY_CODER_MODEL:-qwen4-coder-fast}"
SIDECAR_MODEL="lfm3-sidecar"
SERVER_TIMEOUT="${VERIFY_SERVER_TIMEOUT:-900}"
export RUSTC_BOOTSTRAP="${RUSTC_BOOTSTRAP:-1}"

STEPS="metal-build unit server-crates real-weights gate7-lookup ane-cap ane-long server-smoke governor-double-load compactor-contention"
describe_step() {
  case "$1" in
    metal-build) echo "Metal compile of cli (--features ane) + engine test binary (icb.rs removal)";;
    unit) echo "uzu-engine test suite without the heavy model tests, default features + ane (VERIFY_UNIT_HEAVY=1 adds them)";;
    server-crates) echo "server, chat-format and token-stream tests: cargo test -p cli -p nagare -p hanashi";;
    real-weights) echo "real-weight tests serial: real_weights, gate5, gate6, gate7, gate8 (lookup deep verify)";;
    gate7-lookup) echo "prompt-lookup greedy/stochastic parity + speedup (UZU_GATE7_REQUIRE_SPEEDUP=1)";;
    ane-cap) echo "ANE prefill cap: 4096 inclusive on ANE, 4097 and ~4920 fall back to Metal";;
    ane-long) echo "ANE prefill above 4096 (gate9): multi-range K/V import greedy parity + ANE vs Metal prefill speed";;
    server-smoke) echo "server: blocking/stream/stop, usage spec fields, 2nd-turn prefix-cache reuse, sidecar routing, SIGINT shutdown";;
    governor-double-load) echo "process-wide governor: unit tests (+ opt-in second server)";;
    compactor-contention) echo "coder decode tok/s with and without a concurrent sidecar request";;
  esac
}

SKIP_RC=77
RES_NAMES=(); RES_STATUS=(); RES_NOTE=()
LOG_ROOT="$HOME/Code/m4-coder-rs-logs"
LOG_DIR="${VERIFY_LOG_DIR:-}"
SERVER_PID=""
TICKER_PID=""
PROGRESS_SECS="${VERIFY_PROGRESS_SECS:-60}"

say() { printf '%s\n' "$*"; }
note() { printf '  - %s\n' "$*"; }
# power_source: AC, battery or unknown (pmset). Throughput limits are only judged on AC.
power_source() {
  local line; line="$(pmset -g batt 2>/dev/null | head -n 1 || true)"
  case "$line" in
    *"AC Power"*) echo AC;;
    *"Battery Power"*) echo battery;;
    *) echo unknown;;
  esac
}
# ane_cap_expect_fallback <target> <prompt_tokens>: yes/no. Use the actual count when numeric,
# because the prompt generator may not hit the target exactly; otherwise fall back to the target.
ane_cap_expect_fallback() {
  local n="$2"
  [[ "$n" =~ ^[0-9]+$ ]] || n="$1"
  n=$((10#$n))
  if ((n > 4096)); then echo yes; else echo no; fi
}
skip() { note "SKIP: $*"; return "$SKIP_RC"; }

cleanup() {
  if [[ -n "$TICKER_PID" ]]; then { kill "$TICKER_PID"; wait "$TICKER_PID"; } 2>/dev/null || true; fi
  local pid="$SERVER_PID"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill -INT "$pid" 2>/dev/null || true
    sleep 5
    kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
  SERVER_PID=""
  rm -f "${LOG_DIR:-/nonexistent}/.contention-run" 2>/dev/null || true
}
trap cleanup EXIT

usage() { awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"; }

# ---------------------------------------------------------------- helpers

need_models() { # args: path...
  local missing="" p
  for p in "$@"; do
    [[ -e "$p" ]] || missing="${missing:+$missing }$p"
  done
  if [[ -n "$missing" ]]; then
    skip "model files not found (nothing is downloaded): $missing"
    return "$SKIP_RC"
  fi
}

need_macos() {
  [[ "$(uname -s)" == "Darwin" ]] || { skip "not macOS"; return "$SKIP_RC"; }
}

need_python() {
  command -v python3 >/dev/null 2>&1 || { skip "python3 not found (used for JSON handling)"; return "$SKIP_RC"; }
}

# progress_note <logfile> <start-epoch>: one line on how a running cargo command is doing.
progress_note() {
  local logfile="$1" start="$2" ok failed current rss secs
  secs=$(( $(date +%s) - start ))
  ok="$(grep -c ' \.\.\. ok$' "$logfile" 2>/dev/null || true)"
  failed="$(grep -c ' \.\.\. FAILED$' "$logfile" 2>/dev/null || true)"
  current="$(grep -E '^test .* \.\.\. *$' "$logfile" 2>/dev/null | tail -n 1 | awk '{print $2}' || true)"
  rss="$(ps -Ao rss=,command= | awk '/deps\/uzu_engine-/ && !/awk/ {s += $1} END {printf "%.1f", s / 1048576}')"
  if [[ "${ok:-0}" == 0 && "${failed:-0}" == 0 && -z "$current" ]]; then
    note "... $((secs / 60))m$((secs % 60))s elapsed: $(tail -n 1 "$logfile" 2>/dev/null | cut -c1-100)"
  else
    note "... $((secs / 60))m$((secs % 60))s elapsed: ${ok:-0} ok, ${failed:-0} failed, test RSS ${rss} GiB${current:+, running: $current}"
  fi
}

# run_logged <logfile> cmd...: output goes to the file only; a progress line is printed every PROGRESS_SECS.
# The command stays in the foreground so Ctrl-C reaches it.
run_logged() {
  local logfile="$1"; shift
  note "\$ $*"
  local start rc=0
  start="$(date +%s)"
  : >"$logfile"
  ( while sleep "$PROGRESS_SECS"; do kill -0 $$ 2>/dev/null || exit 0; progress_note "$logfile" "$start"; done ) &
  TICKER_PID=$!
  ( cd "$REPO_ROOT" && "$@" ) >"$logfile" 2>&1 || rc=$?
  { kill "$TICKER_PID"; wait "$TICKER_PID"; } 2>/dev/null || true
  TICKER_PID=""
  return "$rc"
}

# curl against the local server; the Bearer token (if any) goes through a curl config on an fd, not argv/ps.
api() {
  if [[ -n "${M4_CODER_API_KEY:-}" ]]; then
    curl -sS -K <(printf 'header = "Authorization: Bearer %s"\n' "$M4_CODER_API_KEY") "$@"
  else
    curl -sS "$@"
  fi
}

json_get() { # json_get <file> <python expr over d>; prints empty on error
  python3 -I -c 'import json,sys
try:
    d=json.load(open(sys.argv[1]))
    v=eval(sys.argv[2])
    print("" if v is None else v)
except Exception:
    print("")' "$1" "$2"
}

port_free() { ! lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }

# start_server <logfile> [env K=V ...] -- [extra cli args]
start_server() {
  local logfile="$1"; shift
  local envs=() has_envs=0
  while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); has_envs=1; shift; done
  [[ "${1:-}" == "--" ]] && shift
  : >"$logfile"
  note "starting server: ${envs[*]:-} scripts/run-m4-coder-server.sh $* (log: $logfile)"
  # env + launcher both exec, so $! is the cli process itself.
  if ((has_envs)); then
    env "${envs[@]}" "$LAUNCHER" "$@" >"$logfile" 2>&1 &
  else
    "$LAUNCHER" "$@" >"$logfile" 2>&1 &
  fi
  SERVER_PID=$!
}

wait_ready() { # wait until /v1/models answers 200 or the process dies
  local logfile="$1" waited=0 code state
  while ((waited < SERVER_TIMEOUT)); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      note "server exited while loading; last log lines:"; tail -n 15 "$logfile" | sed 's/^/      /'
      SERVER_PID=""; return 1
    fi
    state="$(ps -o stat= -p "$SERVER_PID" 2>/dev/null || true)"
    if [[ -z "$state" || "$state" == Z* ]]; then
      note "server exited while loading; last log lines:"; tail -n 15 "$logfile" | sed 's/^/      /'
      wait "$SERVER_PID" 2>/dev/null || true
      SERVER_PID=""; return 1
    fi
    code="$(api -o /dev/null -w '%{http_code}' --max-time 3 "$BASE_URL/v1/models" 2>/dev/null || true)"
    [[ "$code" == "200" ]] && { note "server ready after ${waited}s"; return 0; }
    sleep 3; waited=$((waited + 3))
  done
  note "server not ready after ${SERVER_TIMEOUT}s"; return 1
}

rss_gib() { ps -o rss= -p "$1" 2>/dev/null | awk '{printf "%.2f", $1/1048576}'; }

# stop_server <logfile>: SIGINT, wait, report. Returns 0 on a clean exit with the shutdown log lines present.
stop_server() {
  local logfile="$1" waited=0 rc=0 state
  [[ -n "$SERVER_PID" ]] || return 0
  local pid="$SERVER_PID" rss
  rss="$(rss_gib "$pid")"
  note "server RSS before shutdown: ${rss:-?} GiB"
  kill -INT "$pid" 2>/dev/null || true
  while ((waited < 120)); do
    state="$(ps -o stat= -p "$pid" 2>/dev/null || true)"
    [[ -z "$state" || "$state" == Z* ]] && break
    sleep 1
    waited=$((waited + 1))
  done
  if [[ -n "$state" && "$state" != Z* ]]; then
    note "FAIL: process still alive 120s after SIGINT (RSS $(rss_gib "$pid") GiB); sending SIGKILL"
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    SERVER_PID=""; return 1
  fi
  wait "$pid" 2>/dev/null || rc=$?
  SERVER_PID=""
  note "process exited ${waited}s after SIGINT (exit code $rc); memory is returned to the OS on exit"
  local ok=0
  # The uzu crate's own "shared engines released" line is filtered out of the server log
  # (cli/src/server/log/mod.rs keeps only cli/hanashi/nagare), so check the cli line, which is
  # written right after UzuLlmBackend::shutdown_shared_engines() returns and carries its count.
  local done_line
  done_line="$(grep "server shutdown complete: sessions and engines released" "$logfile" | tail -1 || true)"
  if [[ -n "$done_line" ]]; then
    note "log: 'server shutdown complete: sessions and engines released' present ($(grep -oE 'shared_engines=[0-9]+' <<<"$done_line" || echo 'shared_engines=?'))"
  else
    note "FAIL: log line 'server shutdown complete: sessions and engines released' missing"; ok=1
  fi
  if ! port_free "$PORT"; then note "FAIL: port $PORT still bound after exit"; ok=1; fi
  return "$ok"
}

chat_body() { # chat_body <model> <stream true|false> <max_tokens> <prompt> [stop-json]
  python3 -I -c 'import json,sys
m,s,n,p=sys.argv[1:5]
b={"model":m,"stream":s=="true","max_tokens":int(n),"temperature":0,"messages":[{"role":"user","content":p}]}
if len(sys.argv)>5: b["stop"]=json.loads(sys.argv[5])
print(json.dumps(b))' "$@"
}

post_chat() { # post_chat <bodyfile> <outfile> [extra curl args]; prints "http_code time_total"
  local body="$1" out="$2"; shift 2
  api -o "$out" -w '%{http_code} %{time_total}\n' --max-time 600 \
    -H 'Content-Type: application/json' --data @"$body" "$BASE_URL/v1/chat/completions" "$@"
}

# ---------------------------------------------------------------- steps

step_metal_build() {
  if ! xcrun -f metal >/dev/null 2>&1; then
    skip "Metal toolchain not found (xcrun -f metal failed). Install it with: xcodebuild -downloadComponent MetalToolchain"
    return "$SKIP_RC"
  fi
  command -v cargo >/dev/null 2>&1 || { skip "cargo not found"; return "$SKIP_RC"; }
  local icb
  icb="$(find "$REPO_ROOT/crates" -path '*backends/metal/kernel/moe/icb.rs' 2>/dev/null | head -n1)"
  if [[ -n "$icb" ]]; then note "FAIL: $icb still exists (expected deleted)"; return 1; fi
  note "backends/metal/kernel/moe/icb.rs is absent (expected)"
  run_logged "$LOG_DIR/metal-build.cli.log" cargo build --release -p cli --features ane || {
    tail -n 25 "$LOG_DIR/metal-build.cli.log" | sed 's/^/      /'; return 1; }
  note "cli release build OK (metal default + ane)"
  run_logged "$LOG_DIR/metal-build.tests.log" cargo test -p uzu-engine --features "$ENGINE_FEATURES" --lib --no-run || {
    tail -n 25 "$LOG_DIR/metal-build.tests.log" | sed 's/^/      /'; return 1; }
  note "engine test binary compiles"
}

step_unit() {
  command -v cargo >/dev/null 2>&1 || { skip "cargo not found"; return "$SKIP_RC"; }
  # Heavy tests load the real models (tens of GiB, minutes each); real-weights and gate7-lookup run them alone.
  local heavy_skip="--skip real_weights --skip gate5 --skip gate6 --skip gate7 --skip gate8 --skip gate9"
  if [[ "${VERIFY_UNIT_HEAVY:-0}" == "1" ]]; then heavy_skip=""; note "VERIFY_UNIT_HEAVY=1: heavy model tests included"
  else note "heavy model tests skipped here (real-weights and gate7-lookup run them); VERIFY_UNIT_HEAVY=1 includes them"; fi
  # shellcheck disable=SC2086 # heavy_skip is a fixed list of words
  run_logged "$LOG_DIR/unit.log" cargo test -p uzu-engine --features "$ENGINE_FEATURES" -- $heavy_skip || {
    grep -E "FAILED|failed|panicked|error" "$LOG_DIR/unit.log" | head -n 30 | sed 's/^/      /'; return 1; }
  grep -E "test result|tests? (passed|failed)" "$LOG_DIR/unit.log" | tail -n 5 | sed 's/^/      /' || true
}

# libtest-mimic takes one filter per run, so loop.
# Real-weight tests are named uzu_engine::safetensors_ollama::tests::<fn>, so filter on the function-name prefix.
run_filters() { # run_filters [--release] <logprefix> <filter>...
  local is_release=0
  if [[ "${1:-}" == "--release" ]]; then
    is_release=1
    shift
  fi
  local prefix="$1"; shift
  local f rc=0
  for f in "$@"; do
    local test_ok=0
    if ((is_release)); then
      run_logged "$LOG_DIR/${prefix}.${f}.log" cargo test --release -p uzu-engine --features "$ENGINE_FEATURES" --lib -- "$f" --test-threads=1 --nocapture && test_ok=1
    else
      run_logged "$LOG_DIR/${prefix}.${f}.log" cargo test -p uzu-engine --features "$ENGINE_FEATURES" --lib -- "$f" --test-threads=1 --nocapture && test_ok=1
    fi
    if ((test_ok)); then
      note "filter '$f': PASS"
    else
      note "filter '$f': FAIL (log: $LOG_DIR/${prefix}.${f}.log)"
      grep -E "panicked|FAILED|failed|expected" "$LOG_DIR/${prefix}.${f}.log" | head -n 8 | sed 's/^/      /'
      rc=1
    fi
    grep -E "^\[(gate|real_weights|qwen4|lfm3|gate6c)[^]]*\]|tok/s" "$LOG_DIR/${prefix}.${f}.log" | head -n 12 | sed 's/^/      /' || true
    # A filter that matches nothing "passes" with 0 tests; treat that as a failure,
    # without misreporting a real failure (0 passed; N failed) as "ran no tests".
    if [[ "$(grep -oE '[0-9]+ (passed|failed)' "$LOG_DIR/${prefix}.${f}.log" | awk '{s += $1} END {print s + 0}')" == 0 ]]; then
      note "FAIL: filter '$f' ran no tests"
      rc=1
    fi
    if grep -q "skipped:" "$LOG_DIR/${prefix}.${f}.log"; then
      note "WARNING: a test reported 'skipped' for filter '$f' (should not happen with UZU_REQUIRE_REAL_WEIGHTS=1)"
      rc=1
    fi
  done
  return "$rc"
}

step_real_weights() {
  need_macos || return "$SKIP_RC"
  need_models "$QWEN4_MANIFEST" "$QWEN4_DFLASH2_MANIFEST" "$LFM3_MANIFEST" || return "$SKIP_RC"
  command -v cargo >/dev/null 2>&1 || { skip "cargo not found"; return "$SKIP_RC" ; }
  export UZU_REQUIRE_REAL_WEIGHTS=1
  local rc=0
  run_filters real-weights real_weights gate5 || rc=$?
  run_filters --release real-weights gate6 gate7 gate8 || rc=$?
  return "$rc"
}

step_server_crates() {
  command -v cargo >/dev/null 2>&1 || { skip "cargo not found"; return "$SKIP_RC"; }
  run_logged "$LOG_DIR/server-crates.log" cargo test -p cli -p nagare -p hanashi || {
    grep -E "FAILED|failed|panicked|error\[" "$LOG_DIR/server-crates.log" | head -n 30 | sed 's/^/      /'; return 1; }
  grep -E "^test result" "$LOG_DIR/server-crates.log" | sed 's/^/      /' || true
}

step_gate7_lookup() {
  need_macos || return "$SKIP_RC"
  need_models "$QWEN4_MANIFEST" "$QWEN4_DFLASH2_MANIFEST" || return "$SKIP_RC"
  command -v cargo >/dev/null 2>&1 || { skip "cargo not found"; return "$SKIP_RC"; }
  export UZU_REQUIRE_REAL_WEIGHTS=1
  if [[ "${VERIFY_GATE7_SPEEDUP:-1}" != "0" ]]; then
    export UZU_GATE7_REQUIRE_SPEEDUP=1
    note "UZU_GATE7_REQUIRE_SPEEDUP=1 (speedup is asserted); set VERIFY_GATE7_SPEEDUP=0 for parity only"
  fi
  # All gate7* tests (greedy parity+speed, stochastic parity) match the 'gate7' filter.
  local rc=0
  run_filters --release gate7 gate7 || rc=$?
  grep -h "\[gate7\]" "$LOG_DIR"/gate7.gate7.log 2>/dev/null | sed 's/^/      /' || true
  return "$rc"
}

# Builds a sidecar prompt body with N filler words and a unique nonce (defeats prefix-cache reuse).
sidecar_prompt_tokens() { # sidecar_prompt_tokens <words> <logfile> -> echoes "<http> <prompt_tokens>"
  local words="$1" logfile="$2" body="$LOG_DIR/ane-body.json" out="$LOG_DIR/ane-out.json" res
  python3 -I -c 'import json,sys,uuid
n=int(sys.argv[1])
print(json.dumps({"model":sys.argv[2],"max_tokens":8,"temperature":0,"stream":False,
 "messages":[{"role":"user","content":"nonce "+uuid.uuid4().hex+" "+"alpha "*n+"\nReply with OK."}]}))' \
    "$words" "$SIDECAR_MODEL" >"$body"
  res="$(post_chat "$body" "$out" || true)"
  echo "${res%% *} $(json_get "$out" 'd["usage"]["prompt_tokens"]')"
}

# Finds a word count whose request has exactly <target> prompt tokens (linear in the filler word count).
words_for_target() { # words_for_target <target> <logfile> -> echoes "<words> <tokens>"
  local target="$1" logfile="$2" w=$((target - 20)) i tok
  for i in 1 2 3 4 5 6; do
    tok="$(sidecar_prompt_tokens "$w" "$logfile" | awk '{print $2}')"
    [[ -n "$tok" ]] || { echo "$w "; return; }
    ((tok == target)) && { echo "$w $tok"; return; }
    w=$((w + target - tok))
  done
  echo "$w $tok"
}

step_ane_cap() {
  need_macos || return "$SKIP_RC"
  local rc=0
  # Part 1 (no models): the pure cap logic. 4096 accepted (inclusive), 4097 rejected, env override parsing.
  command -v cargo >/dev/null 2>&1 || { skip "cargo not found"; return "$SKIP_RC"; }
  if run_logged "$LOG_DIR/ane-cap.unit.log" cargo test -p uzu-engine --features "$ENGINE_FEATURES" --lib -- prefill_limit --test-threads=1; then
    note "unit: prefill_limit_check_rejects_only_above_max + prefill_limit_env_parsing PASS (4096 inclusive, 4097 rejected)"
  else
    note "FAIL: prefill_limit unit tests (log: $LOG_DIR/ane-cap.unit.log)"; rc=1
  fi
  # Part 2 (models): end-to-end through the sidecar. Static routing so ANE is used whenever eligible
  # (auto routing sends sidecar prefill to Metal while the GPU is idle).
  if ! need_models "$LFM3_MANIFEST" "$QWEN4_MANIFEST" "$QWEN4_DFLASH2_MANIFEST"; then
    [[ "$rc" -eq 0 ]] && return "$SKIP_RC"
    return "$rc"
  fi
  need_python || {
    [[ "$rc" -eq 0 ]] && return "$SKIP_RC"
    return "$rc"
  }
  [[ -x "$CLI_BIN" ]] || { note "FAIL: $CLI_BIN missing; run the metal-build step first"; return 1; }
  port_free "$PORT" || { note "FAIL: port $PORT busy"; return 1; }
  local log="$LOG_DIR/ane-cap.server.log"
  start_server "$log" M4_CODER_ENABLE_ANE=1 UZU_ANE_PREFILL_MAX_TOKENS=4096 M4_CODER_LOSSLESS_SPEEDUPS=0 -- --sidecar-routing static
  wait_ready "$log" || { stop_server "$log" || true; return 1; }

  local target label want_fallback words tok before after
  for target in 4096 4097 4920; do
    read -r words tok <<<"$(words_for_target "$target" "$log")"
    before="$(grep -cF 'lfm3 prefill fallback' "$log" || true)"
    local res http ptok
    res="$(sidecar_prompt_tokens "$words" "$log")"
    http="${res%% *}"
    ptok="${res##* }"
    sleep 1
    after="$(grep -cF 'lfm3 prefill fallback' "$log" || true)"
    want_fallback="$(ane_cap_expect_fallback "$target" "$ptok")"
    note "target=$target words=$words prompt_tokens=$ptok http=$http new-fallback-log-lines=$((after - before)) (expect fallback: $want_fallback)"
    [[ "$http" == "200" ]] || { note "FAIL: HTTP $http for ~$target tokens"; rc=1; }
    kill -0 "$SERVER_PID" 2>/dev/null || { note "FAIL: server crashed at ~$target tokens"; rc=1; break; }
    [[ "$ptok" == "$target" ]] || note "WARN: could not hit exactly $target tokens (got $ptok); boundary conclusion is approximate"
    if [[ "$want_fallback" == yes && $((after - before)) -lt 1 ]]; then note "FAIL: no ANE fallback message for $ptok tokens"; rc=1; fi
    if [[ "$want_fallback" == no && $((after - before)) -gt 0 ]]; then note "FAIL: unexpected ANE fallback for $ptok tokens"; rc=1; fi
  done
  grep "lfm3 prefill fallback" "$log" | sort | uniq -c | sed 's/^/      /' || true
  stop_server "$log" || rc=1
  return "$rc"
}

# gate9 is opt-in inside the test (it skips unless the ANE cap covers its lengths), so this step raises the cap for
# its own cargo run only; the server and every other step keep the default 4096.
step_ane_long() {
  need_macos || return "$SKIP_RC"
  need_models "$LFM3_MANIFEST" || return "$SKIP_RC"
  command -v cargo >/dev/null 2>&1 || { skip "cargo not found"; return "$SKIP_RC"; }
  local lens="${UZU_GATE9_LENS:-4096,6144,8192,12288,16384}" longest
  [[ "$lens" =~ ^[0-9]+(,[0-9]+)*$ ]] || { note "FAIL: UZU_GATE9_LENS='$lens' is not a comma-separated list of numbers"; return 1; }
  longest="$(tr ',' '\n' <<<"$lens" | sort -n | tail -n 1)"
  note "lengths: $lens (UZU_ANE_PREFILL_MAX_TOKENS=$longest for this run)"
  UZU_REQUIRE_REAL_WEIGHTS=1 UZU_GATE9_LENS="$lens" UZU_ANE_PREFILL_MAX_TOKENS="$longest" run_filters ane-long gate9
}

step_server_smoke() {
  need_macos || return "$SKIP_RC"
  need_models "$QWEN4_MANIFEST" "$QWEN4_DFLASH2_MANIFEST" "$LFM3_MANIFEST" || return "$SKIP_RC"
  need_python || return "$SKIP_RC"
  command -v curl >/dev/null 2>&1 || { skip "curl not found"; return "$SKIP_RC"; }
  [[ -x "$CLI_BIN" ]] || { skip "$CLI_BIN not built (run the metal-build step first)"; return "$SKIP_RC"; }
  port_free "$PORT" || { skip "port $PORT already in use"; return "$SKIP_RC"; }

  local log="$LOG_DIR/server-smoke.server.log" rc=0 body out res http
  start_server "$log" M4_CODER_ENABLE_ANE=1 --
  wait_ready "$log" || { stop_server "$log" || true; return 1; }
  [[ -n "${M4_CODER_API_KEY:-}" ]] && note "auth: using M4_CODER_API_KEY from the environment (value not shown)"

  note "checks on startup log:"
  grep -q 'sidecar prefill routing' "$log" && grep 'sidecar prefill routing' "$log" | grep -q 'auto' \
    && note "  log: 'sidecar prefill routing' mode=auto present" || { note "  FAIL: 'sidecar prefill routing' mode=auto not in log"; rc=1; }
  grep -qi 'prompt.lookup' "$log" && note "  log: prompt-lookup config line present" || note "  WARN: no prompt-lookup line in log"
  grep -q 'ANE LFM3 enabled for sidecar model' "$log" && note "  log: 'ANE LFM3 enabled for sidecar model' present" || note "  WARN: ANE LFM3 not enabled for the sidecar (check the [ane] lines in the log)"

  body="$LOG_DIR/smoke.body.json"; out="$LOG_DIR/smoke.out.json"
  # 1. blocking
  chat_body "$CODER_MODEL" false 64 "Write a Rust function that reverses a string." >"$body"
  res="$(post_chat "$body" "$out" || true)"; http="${res%% *}"
  # Qwen4 thinks by default, so a short reply can be all reasoning_content; either field counts as an answer.
  local answer_field=""
  if [[ -n "$(json_get "$out" 'd["choices"][0]["message"]["content"]')" ]]; then answer_field=content
  elif [[ -n "$(json_get "$out" 'd["choices"][0]["message"].get("reasoning_content")')" ]]; then answer_field=reasoning_content; fi
  if [[ "$http" == "200" && -n "$answer_field" ]]; then
    note "blocking: PASS (HTTP 200, ${res##* }s, completion tokens=$(json_get "$out" 'd["usage"]["completion_tokens"]'), text in $answer_field)"
  else note "blocking: FAIL (HTTP $http, no content or reasoning_content)"; rc=1; fi
  local spt; spt="$(json_get "$out" 'd["usage"].get("spec_tokens_per_pass")')"
  if [[ -n "$spt" ]]; then note "usage.spec_tokens_per_pass=$spt: PASS"; else note "usage.spec_tokens_per_pass missing: FAIL"; rc=1; fi
  note "usage: $(json_get "$out" 'json.dumps(d["usage"])')"

  # 2. streaming (SSE ends with [DONE]; keep-alive comments are ': keep-alive')
  chat_body "$CODER_MODEL" true 64 "Write a Rust function that reverses a string." >"$body"
  res="$(post_chat "$body" "$LOG_DIR/smoke.stream.txt" -N || true)"; http="${res%% *}"
  # SSE allows "data:" with or without a space; the server sends "data:{...}".
  if [[ "$http" == "200" ]] && grep -qE '^data: ?\[DONE\]' "$LOG_DIR/smoke.stream.txt" && grep -qE '^data: ?\{' "$LOG_DIR/smoke.stream.txt"; then
    note "streaming: PASS (HTTP 200, [DONE] seen, $(grep -cE '^data: ?\{' "$LOG_DIR/smoke.stream.txt") chunks, keep-alive comments: $(grep -c 'keep-alive' "$LOG_DIR/smoke.stream.txt"))"
  else note "streaming: FAIL (HTTP $http)"; rc=1; fi

  # 3. stop sequence: output must end before "10" and finish_reason must be "stop"
  chat_body "$CODER_MODEL" false 128 "Count from 1 to 20 as digits separated by commas. Output only the numbers." '["10"]' >"$body"
  res="$(post_chat "$body" "$out" || true)"; http="${res%% *}"
  local content finish; content="$(json_get "$out" 'd["choices"][0]["message"]["content"]')"; finish="$(json_get "$out" 'd["choices"][0]["finish_reason"]')"
  if [[ "$http" == "200" && "$finish" == "stop" && "$content" != *"10"* && "$content" == *"9"* ]]; then
    note "stop sequence: PASS (finish_reason=stop, output truncated before '10': '${content:0:60}')"
  else note "stop sequence: FAIL (HTTP $http finish_reason='$finish' content='${content:0:80}')"; rc=1; fi

  # 3b. second turn must reuse the first turn's prefix (Hermes shape: history + assistant content + new user).
  #     A short system prompt keeps the C0 checkpoint small, so a full re-prefill cannot pass by restoring C0.
  local t1="$LOG_DIR/smoke.turn1.json" t2="$LOG_DIR/smoke.turn2.json" p1 cached p2
  python3 -I -c 'import json,sys
code="\n".join("fn helper_%d(x: u64) -> u64 { x.wrapping_mul(%d).rotate_left(%d) }" % (i, i*7+3, i%13) for i in range(60))
print(json.dumps({"model":sys.argv[1],"stream":False,"max_tokens":48,"temperature":0,"messages":[
 {"role":"system","content":"You are a coding assistant."},
 {"role":"user","content":"Here is a Rust file:\n```rust\n"+code+"\n```\nName one helper in one sentence."}]}))' "$CODER_MODEL" >"$body"
  res="$(post_chat "$body" "$t1" || true)"; http="${res%% *}"
  p1="$(json_get "$t1" 'd["usage"]["prompt_tokens"]')"
  if [[ "$http" != "200" || -z "$p1" ]]; then
    note "prefix cache 2nd turn: FAIL (turn 1 HTTP $http)"; rc=1
  else
    python3 -I -c 'import json,sys
b=json.load(open(sys.argv[1])); r=json.load(open(sys.argv[2]))
b["messages"].append({"role":"assistant","content":r["choices"][0]["message"]["content"] or ""})
b["messages"].append({"role":"user","content":"Now name a different one."})
print(json.dumps(b))' "$body" "$t1" >"$LOG_DIR/smoke.body2.json"
    res="$(post_chat "$LOG_DIR/smoke.body2.json" "$t2" || true)"; http="${res%% *}"
    cached="$(json_get "$t2" 'd["usage"]["prompt_tokens_details"]["cached_tokens"]')"
    p2="$(json_get "$t2" 'd["usage"]["prompt_tokens"]')"
    if [[ "$http" != "200" ]]; then note "prefix cache 2nd turn: FAIL (turn 2 HTTP $http)"; rc=1
    elif [[ -z "$cached" ]]; then note "prefix cache 2nd turn: FAIL (usage.prompt_tokens_details missing: prefix cache off?)"; rc=1
    elif ((cached * 10 >= p1 * 9)); then note "prefix cache 2nd turn: PASS (turn1 prompt=$p1, turn2 prompt=$p2 cached=$cached)"
    else
      note "prefix cache 2nd turn: FAIL (turn1 prompt=$p1, turn2 prompt=$p2 cached=$cached; want >= 90% of turn 1)"; rc=1
      grep -E "Reprefill|state_reset|mismatch" "$log" | tail -n 4 | sed 's/^/      /' || true
    fi
  fi

  # 4. sidecar request while the GPU is idle -> auto routing sends prefill to Metal
  local sidecar_prompt
  sidecar_prompt="$(python3 -I -c 'print("the quick brown fox jumps over the lazy dog " * 20, end="")')"
  chat_body "$SIDECAR_MODEL" false 16 "Summarize in one line: $sidecar_prompt" >"$body"
  res="$(post_chat "$body" "$out" || true)"; http="${res%% *}"
  [[ "$http" == "200" ]] && note "sidecar request: PASS (HTTP 200)" || { note "sidecar request: FAIL (HTTP $http)"; rc=1; }
  sleep 1
  if grep -q 'lfm3 prefill routed to Metal: GPU idle (auto routing)' "$log"; then
    note "routing log: 'routed to Metal: GPU idle (auto routing)' present (idle sidecar -> Metal): PASS"
  else note "routing log: idle-GPU decision line not found: WARN (sidecar prompt may be under the ANE minimum batch)"; fi

  # 5. SIGINT shutdown
  stop_server "$log" || rc=1
  return "$rc"
}

step_governor_double_load() {
  command -v cargo >/dev/null 2>&1 || { skip "cargo not found"; return "$SKIP_RC"; }
  local rc=0 f
  [[ -z "${UZU_GOVERNOR_PER_ENGINE:-}" ]] || note "WARN: UZU_GOVERNOR_PER_ENGINE is set in your shell; it disables process-wide accounting"
  for f in process_shared_governors_see_each_others_reservations dropping_process_shared_governor_returns_orphaned_reservations per_engine_env_value_parsing; do
    if run_logged "$LOG_DIR/governor.${f}.log" cargo test -p uzu-engine --features "$ENGINE_FEATURES" --lib -- "$f" --test-threads=1; then
      note "unit $f: PASS"
    else note "unit $f: FAIL (log: $LOG_DIR/governor.${f}.log)"; rc=1; fi
  done
  if [[ "${VERIFY_DOUBLE_SERVER:-0}" != "1" ]]; then
    note "second-server check not run (opt-in: VERIFY_DOUBLE_SERVER=1; it tries to load a second 40 GB model set)."
    note "manual: start the launcher, then in another shell run the launcher's command with --port 8001"
    note "        (M4_CODER_DRY_RUN=1 scripts/run-m4-coder-server.sh prints it). Expected: the second process is refused by the"
    note "        governor (log mentions 'memory reservation ... refused above critical') or exits; the first keeps serving."
    note "        Kill switch for comparison: UZU_GOVERNOR_PER_ENGINE=1 restores isolated per-engine accounting."
    return "$rc"
  fi
  need_macos || {
    [[ "$rc" -eq 0 ]] && return "$SKIP_RC"
    return "$rc"
  }
  need_models "$QWEN4_MANIFEST" "$QWEN4_DFLASH2_MANIFEST" "$LFM3_MANIFEST" || {
    [[ "$rc" -eq 0 ]] && return "$SKIP_RC"
    return "$rc"
  }
  [[ -x "$CLI_BIN" ]] || { note "FAIL: $CLI_BIN missing"; return 1; }
  port_free "$PORT" || { note "FAIL: port $PORT busy"; return 1; }
  port_free 8001 || { note "FAIL: port 8001 busy"; return 1; }
  local log="$LOG_DIR/governor.server-a.log" logb="$LOG_DIR/governor.server-b.log"
  start_server "$log" --
  wait_ready "$log" || { stop_server "$log" || true; return 1; }
  # The CLI rejects --port given twice, so rewrite the launcher's own --port instead of appending one.
  local cmd; cmd="$(M4_CODER_DRY_RUN=1 "$LAUNCHER" | sed "s/--port $PORT/--port 8001/")"
  note "starting second server on :8001"
  # shellcheck disable=SC2086 # the dry-run output is a %q-quoted command line
  eval "$cmd" >"$logb" 2>&1 &
  local bpid=$! waited=0 b_exited=0
  while kill -0 "$bpid" 2>/dev/null && ((waited < SERVER_TIMEOUT)); do
    if api -o /dev/null --max-time 3 "http://127.0.0.1:8001/v1/models" >/dev/null 2>&1; then
      break
    fi
    local bstate
    bstate="$(ps -o stat= -p "$bpid" 2>/dev/null || true)"
    if [[ "$bstate" == Z* ]]; then
      b_exited=1
      break
    fi
    sleep 3; waited=$((waited + 3))
  done
  if kill -0 "$bpid" 2>/dev/null && [[ "$b_exited" -eq 0 ]]; then
    if api -o /dev/null --max-time 3 "http://127.0.0.1:8001/v1/models" >/dev/null 2>&1; then
      note "FAIL: second server came up and serves requests; it was not refused (RSS A=$(rss_gib "$SERVER_PID") B=$(rss_gib "$bpid") GiB)"; rc=1
    else note "second server neither ready nor exited after ${waited}s (inspect $logb)"; rc=1; fi
    kill -INT "$bpid" 2>/dev/null || true
    sleep 10
    kill -KILL "$bpid" 2>/dev/null || true
    wait "$bpid" 2>/dev/null || true
  elif grep -qE "^error: |Usage: cli" "$logb"; then
    note "FAIL: second server exited on a command-line error, not a governor refusal:"
    head -n 3 "$logb" | sed 's/^/      /'; rc=1
    wait "$bpid" 2>/dev/null || true
  else
    note "PASS: second server exited (refused); reason lines:"
    grep -iE "refus|governor|memory reservation|wired|exceed" "$logb" | head -n 5 | sed 's/^/      /' || true
    wait "$bpid" 2>/dev/null || true
  fi
  api -o /dev/null --max-time 5 "$BASE_URL/v1/models" && note "first server still healthy: PASS" || { note "FAIL: first server unhealthy"; rc=1; }
  stop_server "$log" || rc=1
  return "$rc"
}

# coder_toks <label> -> echoes tok/s from a blocking 256-token greedy request (includes a tiny prefill)
coder_toks() {
  local body="$LOG_DIR/contention.body.json" out="$LOG_DIR/contention.out.json" res n t
  chat_body "$CODER_MODEL" false 256 "Write a long, well-documented Rust implementation of a binary search tree with insert, delete and iterators." >"$body"
  res="$(post_chat "$body" "$out" || true)"
  n="$(json_get "$out" 'd["usage"]["completion_tokens"]')"; t="${res##* }"
  [[ -n "$n" && "${res%% *}" == "200" ]] || { echo ""; return; }
  awk -v n="$n" -v t="$t" 'BEGIN{if (t > 0) printf "%.2f", n/t}'
}

step_compactor_contention() {
  need_macos || return "$SKIP_RC"
  need_models "$QWEN4_MANIFEST" "$QWEN4_DFLASH2_MANIFEST" "$LFM3_MANIFEST" || return "$SKIP_RC"
  need_python || return "$SKIP_RC"
  [[ -x "$CLI_BIN" ]] || { skip "$CLI_BIN not built (run the metal-build step first)"; return "$SKIP_RC"; }
  port_free "$PORT" || { skip "port $PORT already in use"; return "$SKIP_RC"; }
  local log="$LOG_DIR/contention.server.log" rc=0 i solo conc s1=0 c1=0 n=3 v
  start_server "$log" M4_CODER_ENABLE_ANE=1 --
  wait_ready "$log" || { stop_server "$log" || true; return 1; }
  coder_toks warmup >/dev/null
  for i in $(seq "$n"); do
    v="$(coder_toks solo)"
    [[ -n "$v" ]] || { note "FAIL: solo request failed"; stop_server "$log" || true; return 1; }
    note "solo run $i: $v tok/s"
    s1="$(awk -v a="$s1" -v b="$v" 'BEGIN{print a+b}')"
  done
  solo="$(awk -v a="$s1" -v n="$n" 'BEGIN{printf "%.2f", a/n}')"

  # Background sidecar load: ~3000-word compactor-sized prompts in a loop until the flag file is removed.
  local flag="$LOG_DIR/.contention-run" sbody="$LOG_DIR/contention.sidecar.json"
  : >"$flag"
  python3 -I -c 'import json,sys
print(json.dumps({"model":sys.argv[1],"max_tokens":64,"temperature":0,"stream":False,
 "messages":[{"role":"user","content":"Summarize this log:\n"+"alpha beta gamma delta "*750}]}))' "$SIDECAR_MODEL" >"$sbody"
  ( while [[ -e "$flag" ]]; do
      api -o /dev/null --max-time 300 -H 'Content-Type: application/json' --data @"$sbody" "$BASE_URL/v1/chat/completions" >/dev/null 2>&1 || true
    done ) &
  local bg=$!
  sleep 2
  for i in $(seq "$n"); do
    v="$(coder_toks concurrent)"
    [[ -n "$v" ]] || { note "FAIL: concurrent request failed"; rc=1; v=0; }
    note "with sidecar run $i: $v tok/s"
    c1="$(awk -v a="$c1" -v b="$v" 'BEGIN{print a+b}')"
  done
  rm -f "$flag"
  wait "$bg" 2>/dev/null || true
  conc="$(awk -v a="$c1" -v n="$n" 'BEGIN{printf "%.2f", a/n}')"
  local drop max="${VERIFY_MAX_DROP_PCT:-10}"
  drop="$(awk -v s="$solo" -v c="$conc" 'BEGIN{if (s > 0) printf "%.1f", (s-c)/s*100; else print "0"}')"
  note "RESULT coder decode tok/s: solo=$solo concurrent-with-sidecar=$conc drop=${drop}% (limit ${max}%)"
  grep -c "compactor sidecar job running now" "$log" | sed 's/^/  - log: compactor run-now lines: /' || true
  local power; power="$(power_source)"
  local judged=1
  if [[ "$power" == battery && "${VERIFY_REQUIRE_DROP:-0}" != "1" ]]; then
    judged=0
    note "on battery: drop not judged (GPU and ANE share a throttled power budget); rerun on AC or set VERIFY_REQUIRE_DROP=1"
  elif awk -v d="$drop" -v m="$max" 'BEGIN{exit !(d>m)}'; then
    note "FAIL: drop exceeds ${max}%"; rc=1
  fi
  stop_server "$log" || rc=1
  # Ran fine but the throughput limit was not judged: report SKIP, not PASS.
  if [[ "$rc" -eq 0 && "$judged" -eq 0 ]]; then return "$SKIP_RC"; fi
  return "$rc"
}

# ---------------------------------------------------------------- driver

SELECTED=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --list) for s in $STEPS; do printf '%-22s %s\n' "$s" "$(describe_step "$s")"; done; exit 0;;
    --only) [[ $# -ge 2 ]] || { echo "--only needs a step name" >&2; exit 2; }
            case "$2" in ""|,*|*,|*,,*) echo "--only needs non-empty step names" >&2; exit 2;; esac
            IFS=',' read -r -a _parts <<<"$2"
            for part in "${_parts[@]}"; do
              SELECTED="${SELECTED:+$SELECTED }$part"
            done
            shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "unknown argument: $1 (try --list)" >&2; exit 2;;
  esac
done

if [[ -n "$SELECTED" ]]; then
  for s in $SELECTED; do
    [[ " $STEPS " == *" $s "* ]] || { echo "unknown step: $s (try --list)" >&2; exit 2; }
  done
else
  SELECTED="$STEPS"
fi

if [[ -z "$LOG_DIR" ]]; then
  LOG_DIR="$LOG_ROOT/$(date +%Y%m%d-%H%M%S)"
  if mkdir -p "$LOG_DIR" 2>/dev/null && [[ -w "$LOG_DIR" ]]; then
    ln -sfn "$LOG_DIR" "$LOG_ROOT/latest" 2>/dev/null || true
  else
    LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/verify-m4.XXXXXX")"
    say "note: $LOG_ROOT is not writable; logging to $LOG_DIR"
  fi
fi
mkdir -p "$LOG_DIR" || { echo "cannot create log dir: $LOG_DIR" >&2; exit 2; }
say "verify-m4: repo=$REPO_ROOT logs=$LOG_DIR"
say "host: $(uname -sm), chip: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown), wired_limit_mb: $(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo n/a), power: $(power_source)"
if [[ "$(power_source)" == battery ]]; then
  say "note: on battery, throughput limits (gate6b speed, gate6c and compactor-contention drop) are reported but not judged; plug in for a full run"
fi
[[ "${VERIFY_REQUIRE_DROP:-0}" == "1" ]] && export UZU_GATE6C_REQUIRE_DROP=1

for s in $SELECTED; do
  say ""
  say "=== $s: $(describe_step "$s")"
  fn="step_${s//-/_}"
  rc=0
  "$fn" || rc=$?
  case "$rc" in
    0) st=PASS;;
    "$SKIP_RC") st=SKIP;;
    *) st=FAIL;;
  esac
  say "--- $s: $st"
  RES_NAMES+=("$s"); RES_STATUS+=("$st")
done

say ""
say "================ summary ================"
printf '%-24s %s\n' STEP RESULT
failed=0
for i in "${!RES_NAMES[@]}"; do
  printf '%-24s %s\n' "${RES_NAMES[$i]}" "${RES_STATUS[$i]}"
  [[ "${RES_STATUS[$i]}" == FAIL ]] && failed=1
done
say "logs: $LOG_DIR"
exit "$failed"
