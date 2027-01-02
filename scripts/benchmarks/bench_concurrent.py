#!/usr/bin/env python3
"""Phase 3C-2 live concurrent benchmark for m4-coder-rs on M4 Pro.

Measures N = 1, 2, 4 simultaneous streaming /v1/chat/completions requests on
qwen4/35b-a3b-dflash2-nvfp4 with UZU_KV_LAYOUT=paged, UZU_MAX_CONCURRENT_SEQS=4,
and UZU_PREFILL_CHUNK_TOKENS=1024 across:
  - Scenario A (Shared Coding Context): ~8K shared coding system prompt + N distinct questions
  - Scenario B (Unrelated Prompts): N distinct ~2K coding prompts
  - Disconnect Safety Check: 4 streams started, 2 aborted after 16 chunks, verify remaining 2
    finish cleanly and post-run kv_pool_alloc == 0.
"""

import argparse
import concurrent.futures
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MANIFEST = "/Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-dflash2-nvfp4"
DEFAULT_BIN = "/Users/saran/Code/m4-coder-rs/target/release/cli"
DEFAULT_PORT = 8018


def build_code_block(seed: str, target_chars: int) -> str:
    unit = (
        f"// Module {seed}: concurrent scheduler and KV cache utilities\n"
        f"pub fn compute_metric_{seed}(xs: &[f32], scale: f32) -> f32 {{\n"
        f"    let mut acc = 0.0f32;\n"
        f"    for (i, &x) in xs.iter().enumerate() {{\n"
        f"        let w = ((i % 7) as f32 + 1.0) * scale;\n"
        f"        acc += x.mul_add(w, -(x * 0.125));\n"
        f"    }}\n"
        f"    acc / (xs.len().max(1) as f32)\n"
        f"}}\n\n"
    )
    parts = []
    total = 0
    idx = 0
    while total < target_chars:
        chunk = unit.replace(f"_{seed}", f"_{seed}_{idx}")
        parts.append(chunk)
        total += len(chunk)
        idx += 1
    return "".join(parts)[:target_chars]


def get_free_mem_pct() -> str:
    try:
        out = subprocess.check_output(["memory_pressure", "-Q"], text=True, stderr=subprocess.DEVNULL)
        m = re.search(r"System-wide memory free percentage:\s*(\d+%)", out)
        return m.group(1) if m else "?"
    except Exception:
        return "?"


def get_phys_gib(pid: int) -> float:
    try:
        out = subprocess.check_output(["footprint", str(pid)], text=True, stderr=subprocess.DEVNULL)
        m = re.search(r"(?:phys_footprint|Physical footprint):\s*([0-9.]+)\s*(GiB|MiB|KB|B)", out)
        if m:
            val = float(m.group(1))
            unit = m.group(2)
            if unit == "GiB":
                return val
            if unit == "MiB":
                return val / 1024.0
            if unit == "KB":
                return val / (1024.0 * 1024.0)
            return val / (1024.0 ** 3)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
        return int(out.strip()) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def wait_ready(port: int, timeout: float = 90.0) -> bool:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def stream_request(
    port: int,
    messages: list,
    max_tokens: int,
    abort_after_chunks: int | None = None,
) -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "reasoning_effort": "low",
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    completion_tokens = 0
    prompt_tokens = 0
    cached_tokens = 0
    finish_reason = None
    text_parts = []
    aborted = False
    error = None
    t_last = t0
    token_times = []

    try:
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                if "error" in obj:
                    error = str(obj["error"])
                    break
                if obj.get("usage"):
                    u = obj["usage"]
                    completion_tokens = int(u.get("completion_tokens") or completion_tokens)
                    prompt_tokens = int(u.get("prompt_tokens") or prompt_tokens)
                    details = u.get("prompt_tokens_details") or {}
                    cached_tokens = int(details.get("cached_tokens") or cached_tokens)
                choices = obj.get("choices") or []
                if choices:
                    c = choices[0]
                    delta = c.get("delta") or {}
                    content = delta.get("content") or ""
                    reasoning = delta.get("reasoning_content") or ""
                    if content or reasoning:
                        now = time.perf_counter()
                        if ttft is None:
                            ttft = now - t0
                        t_last = now
                        token_times.append(now)
                        chunks += 1
                        if content:
                            text_parts.append(content)
                        elif reasoning:
                            text_parts.append(reasoning)
                        if abort_after_chunks is not None and chunks >= abort_after_chunks:
                            aborted = True
                            break
                    if c.get("finish_reason"):
                        finish_reason = c["finish_reason"]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    elapsed = time.perf_counter() - t0
    if completion_tokens == 0:
        completion_tokens = chunks
    decode_s = max(t_last - (t0 + (ttft or 0.0)), 1e-6)
    stream_tps = (completion_tokens - 1) / decode_s if completion_tokens > 1 and ttft is not None else 0.0
    return {
        "ttft_s": ttft,
        "elapsed_s": elapsed,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "chunks": chunks,
        "stream_tps": stream_tps,
        "token_times": token_times,
        "finish_reason": finish_reason,
        "aborted": aborted,
        "empty": (len("".join(text_parts).strip()) == 0 and not aborted),
        "error": error,
    }


def parse_log_stats(log_text: str) -> dict:
    # Strip ANSI escape codes.
    clean = re.sub(r"\x1b\[[0-9;]*m", "", log_text)
    drained = re.findall(
        r"kv_pool_alloc=(\d+).*?kv_pool_free=(\d+).*?kv_pool_shared=(\d+).*?"
        r"shared_prefix_pages_forked=(\d+).*?peak_active_seqs=(\d+).*?disconnected_aborts=(\d+)",
        clean,
    )
    cfg = re.search(r"batch_scheduler:\s*(.*)", clean)
    return {
        "config": cfg.group(1).strip() if cfg else "not logged",
        "drained": drained[-1] if drained else None,
        "fork_events": len(re.findall(r"fork_prefix reusing|captured shared prefix donor", clean)),
    }


def run_scenario(
    port: int,
    pid: int,
    log_path: Path,
    name: str,
    n: int,
    requests_msgs: list,
    max_tokens: int,
) -> dict:
    log_start = log_path.stat().st_size if log_path.exists() else 0
    peak_phys = [get_phys_gib(pid)]
    min_free = [get_free_mem_pct()]
    stop_mon = threading.Event()

    def monitor():
        while not stop_mon.is_set():
            g = get_phys_gib(pid)
            if g > peak_phys[0]:
                peak_phys[0] = g
            min_free[0] = get_free_mem_pct()
            time.sleep(0.5)

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()

    t_wall0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(stream_request, port, m, max_tokens, None) for m in requests_msgs]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t_wall0
    stop_mon.set()
    mon.join(timeout=2.0)

    # Give scheduler a brief moment to emit drained log line.
    time.sleep(0.4)
    log_tail = ""
    if log_path.exists():
        with open(log_path, "r", errors="replace") as f:
            f.seek(log_start)
            log_tail = f.read()
    stats = parse_log_stats(log_tail)

    ttfts = sorted(r["ttft_s"] for r in results if r["ttft_s"] is not None)
    p50_ttft = statistics.median(ttfts) if ttfts else 0.0
    p95_ttft = ttfts[min(len(ttfts) - 1, int(round(0.95 * (len(ttfts) - 1))))] if ttfts else 0.0
    total_out = sum(r["completion_tokens"] for r in results)
    # Aggregate decode window: from earliest first token to latest completion.
    earliest_ttft = min(ttfts) if ttfts else 0.0
    decode_wall = max(wall_s - earliest_ttft, 1e-6)
    agg_tps = total_out / decode_wall
    per_stream_tps = statistics.mean(r["stream_tps"] for r in results) if results else 0.0
    failures = sum(1 for r in results if r["error"] is not None or r["empty"])
    shared_pages = 0
    if stats["drained"]:
        alloc_after, _free, _shared, forked_total, _peak, _aborts = map(int, stats["drained"])
        shared_pages = forked_total
    else:
        alloc_after = -1

    # Delta of shared pages for this scenario uses regex on log_tail.
    clean_tail = re.sub(r"\x1b\[[0-9;]*m", "", log_tail)
    forked_vals = [int(x) for x in re.findall(r"shared_pages=(\d+)", clean_tail)]
    shared_pages_delta = sum(forked_vals)
    # Also compute pure concurrent decode tok/s (from latest TTFT to wall end) for staggered prefills.
    latest_ttft = max(ttfts) if ttfts else 0.0
    t_max_ttft = t_wall0 + latest_ttft
    t_wall_end = t_wall0 + wall_s
    pure_tail_s = max(t_wall_end - t_max_ttft, 1e-6)
    tokens_after_max_ttft = 0
    for r in results:
        tt = r.get("token_times") or []
        if not tt:
            continue
        # Scale chunk counts to reported completion_tokens in case SSE coalesces deltas.
        after_chunks = sum(1 for ts in tt if ts >= t_max_ttft)
        scale = r["completion_tokens"] / len(tt) if len(tt) > 0 else 1.0
        tokens_after_max_ttft += after_chunks * scale
    steady_decode_tps = tokens_after_max_ttft / pure_tail_s if pure_tail_s > 0 else 0.0
    end_to_end_tok_s = total_out / max(wall_s, 1e-6)
    prompt_toks = [r["prompt_tokens"] for r in results]
    cached_toks = [r["cached_tokens"] for r in results]
    # Strip raw timestamp arrays before JSON serialization.
    for r in results:
        r.pop("token_times", None)

    return {
        "scenario": name,
        "n": n,
        "wall_s": wall_s,
        "agg_tps": agg_tps,
        "steady_decode_tps": steady_decode_tps,
        "end_to_end_tok_s": end_to_end_tok_s,
        "per_stream_tps": per_stream_tps,
        "p50_ttft": p50_ttft,
        "p95_ttft": p95_ttft,
        "shared_pages": shared_pages_delta,
        "shared_pages_cum": shared_pages,
        "prompt_toks": prompt_toks,
        "cached_toks": cached_toks,
        "pure_tail_s": pure_tail_s,
        "peak_phys_gib": peak_phys[0],
        "free_mem_pct": min_free[0],
        "failures": failures,
        "alloc_after": alloc_after,
        "results": results,
        "stats": stats,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--log", default="/tmp/m4_concurrent_server.log")
    ap.add_argument("--out", default="/tmp/m4_concurrent_results.json")
    args = ap.parse_args()

    log_path = Path(args.log)
    if log_path.exists():
        log_path.unlink()

    env = os.environ.copy()
    env.update({
        "UZU_KV_LAYOUT": "paged",
        "UZU_MAX_CONCURRENT_SEQS": "4",
        "UZU_PREFILL_CHUNK_TOKENS": "1024",
        "UZU_PLE_PREWARM": "0",
        "UZU_PLE_BACKING": "pread",
        "UZU_HOT_GPU_SLOTS": "4",
        "UZU_SCREENED_HEAD": "1",
        "UZU_KERNEL_CHECK": "off",
        "UZU_RADIX_CACHE_DIR": "",
    })

    cmd = [
        args.bin,
        "server",
        "--model",
        args.manifest,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    print(f"Starting server: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    try:
        if not wait_ready(args.port, timeout=120.0):
            print("ERROR: server failed to become ready", file=sys.stderr)
            return 1
        print(f"Server ready (pid={proc.pid}, phys={get_phys_gib(proc.pid):.2f} GiB, free={get_free_mem_pct()})", flush=True)

        # Warmup 1 tiny solo request.
        warm = stream_request(args.port, [{"role": "user", "content": "Reply with OK."}], 16)
        print(f"Warmup done: {warm['completion_tokens']} tok, ttft={warm['ttft_s']}, err={warm['error']}", flush=True)
        time.sleep(0.5)

        # Scenario A: Shared ~8K-token coding system prompt + N distinct follow-ups.
        # Code tokenizes at ~2.5 chars/token -> ~20K chars ≈ 8K tokens.
        shared_sys = "You are a Rust systems engineer. Analyze this codebase carefully:\n\n" + build_code_block("shared", 20_000)
        questions_a = [
            "Write a concise Rust function that computes a moving average over a slice of f32 values with unit test.",
            "Write a concise Rust function that checks whether a sorted Vec<u32> has duplicates and returns the first duplicate.",
            "Write a concise Rust function that partitions a slice in place by a predicate without extra allocation.",
            "Write a concise Rust struct RingBuf<T> with push and pop methods using VecDeque.",
        ]

        # Scenario B: N unrelated ~2K-token coding prompts (~5K chars each).
        prompts_b = [
            build_code_block(f"uniq_{i}", 5_000)
            + f"\nSummarize the pattern in module uniq_{i} and write one concise Rust helper function for it."
            for i in range(4)
        ]

        rows = []
        base_tps_a = None
        base_tps_b = None

        for n in [1, 2, 4]:
            msgs_a = [
                [{"role": "system", "content": shared_sys}, {"role": "user", "content": questions_a[i]}]
                for i in range(n)
            ]
            r = run_scenario(args.port, proc.pid, log_path, "A (Shared 8K)", n, msgs_a, args.max_tokens)
            if n == 1:
                base_tps_a = r["agg_tps"]
            r["scaling"] = r["agg_tps"] / base_tps_a if base_tps_a else 1.0
            rows.append(r)
            print(
                f"[A N={n}] wall={r['wall_s']:.2f}s agg={r['agg_tps']:.2f} tok/s ({r['scaling']:.2f}x) "
                f"steady={r['steady_decode_tps']:.2f} e2e={r['end_to_end_tok_s']:.2f} "
                f"per={r['per_stream_tps']:.2f} ttft p50={r['p50_ttft']:.2f}s p95={r['p95_ttft']:.2f}s "
                f"shared_pages={r['shared_pages']} phys={r['peak_phys_gib']:.2f}G free={r['free_mem_pct']} "
                f"fail={r['failures']} alloc_after={r['alloc_after']}",
                flush=True,
            )

        for n in [1, 2, 4]:
            msgs_b = [[{"role": "user", "content": prompts_b[i]}] for i in range(n)]
            r = run_scenario(args.port, proc.pid, log_path, "B (Unrelated 2K)", n, msgs_b, args.max_tokens)
            if n == 1:
                base_tps_b = r["agg_tps"]
            r["scaling"] = r["agg_tps"] / base_tps_b if base_tps_b else 1.0
            rows.append(r)
            print(
                f"[B N={n}] wall={r['wall_s']:.2f}s agg={r['agg_tps']:.2f} tok/s ({r['scaling']:.2f}x) "
                f"steady={r['steady_decode_tps']:.2f} e2e={r['end_to_end_tok_s']:.2f} "
                f"per={r['per_stream_tps']:.2f} ttft p50={r['p50_ttft']:.2f}s p95={r['p95_ttft']:.2f}s "
                f"shared_pages={r['shared_pages']} phys={r['peak_phys_gib']:.2f}G free={r['free_mem_pct']} "
                f"fail={r['failures']} alloc_after={r['alloc_after']}",
                flush=True,
            )

        # Disconnect safety check: start 4 streams on shared ~2K prompt, abort 2 after 16 chunks.
        log_start = log_path.stat().st_size if log_path.exists() else 0
        disc_sys = "Analyze the following Rust module:\n\n" + build_code_block("disc", 8_000)
        disc_msgs = [
            [{"role": "system", "content": disc_sys}, {"role": "user", "content": questions_a[i]}]
            for i in range(4)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(stream_request, args.port, disc_msgs[i], args.max_tokens, 16 if i < 2 else None)
                for i in range(4)
            ]
            disc_res = [f.result() for f in futs]
        time.sleep(0.8)
        with open(log_path, "r", errors="replace") as f:
            f.seek(log_start)
            disc_log = f.read()
        disc_stats = parse_log_stats(disc_log)
        survivors_ok = all(
            (not r["error"] and not r["empty"] and r["finish_reason"] in ("length", "stop"))
            for r in disc_res[2:]
        )
        aborted_ok = all(r["aborted"] for r in disc_res[:2])
        disc_alloc_after = int(disc_stats["drained"][0]) if disc_stats["drained"] else -1
        print(
            f"[Disconnect] aborted_2_ok={aborted_ok} survivors_2_ok={survivors_ok} "
            f"alloc_after={disc_alloc_after} drained={disc_stats['drained']}",
            flush=True,
        )

        # Print Markdown summary table.
        print("\n| Scenario | N | Wall (s) | Agg tok/s | Scaling | Steady Decode tok/s | E2E tok/s | Per-stream tok/s | p50 TTFT (s) | p95 TTFT (s) | Shared Pages (`fork_prefix`) | Peak Phys (GiB) | Free Mem % | Failures | Post-Run Blocks |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| {r['scenario']} | {r['n']} | {r['wall_s']:.2f} | {r['agg_tps']:.2f} | {r['scaling']:.2f}x | "
                f"{r['steady_decode_tps']:.2f} | {r['end_to_end_tok_s']:.2f} | {r['per_stream_tps']:.2f} | "
                f"{r['p50_ttft']:.2f} | {r['p95_ttft']:.2f} | "
                f"{r['shared_pages']} | {r['peak_phys_gib']:.2f} | {r['free_mem_pct']} | "
                f"{r['failures']} | {r['alloc_after']} |"
            )

        out_data = {
            "rows": rows,
            "disconnect_check": {
                "aborted_2_ok": aborted_ok,
                "survivors_2_ok": survivors_ok,
                "alloc_after": disc_alloc_after,
                "drained": disc_stats["drained"],
                "results": disc_res,
            },
        }
        Path(args.out).write_text(json.dumps(out_data, indent=2))
        return 0
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    raise SystemExit(main())
