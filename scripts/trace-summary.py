#!/usr/bin/env python3
"""Summarise UZU_TRACE Chrome-trace files that are too large to open in a viewer.

The engine writes one numbered file per stream (request) when UZU_TRACE=<path> is set. Each line holds one JSON
event; CPU spans are on tid 1, GPU spans on tid 2, and args.path is the full nested span name. Files cut short by a
crash or Ctrl-C are read up to the last complete line.

  scripts/trace-summary.py ~/Code/m4-coder-rs-logs/trace*.json          one line per file (find the slow request)
  scripts/trace-summary.py --detail ~/Code/m4-coder-rs-logs/trace.7.json  where the time before the first decode went

Standard library only. Prints names and timings, nothing from prompts.
"""

import argparse
import json
import sys
from collections import defaultdict

CPU, GPU = 1, 2


def load_events(path):
    events = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip().lstrip("[").rstrip("]").rstrip(",").strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # a truncated last line
            if event.get("ph") == "M" or "dur" not in event or "ts" not in event:
                continue
            events.append(event)
    events.sort(key=lambda event: event["ts"])
    return events


def path_of(event):
    return (event.get("args") or {}).get("path") or event.get("name", "?")


def is_decode(event):
    return path_of(event).split("/", 1)[0].startswith("decode")


def ms(micros):
    return f"{micros / 1000.0:9.1f} ms"


def overview(path, events):
    if not events:
        return f"{path}: no complete events"
    start = events[0]["ts"]
    end = max(event["ts"] + event["dur"] for event in events)
    first_decode = next((event["ts"] for event in events if is_decode(event)), None)
    decodes = len({path_of(event).split("/", 1)[0] for event in events if is_decode(event)})
    before = "-" if first_decode is None else ms(first_decode - start).strip()
    return (
        f"{path}: {len(events)} spans, {ms(end - start).strip()} total, "
        f"first decode after {before}, {decodes} decode passes"
    )


def aggregate(events, track, limit, top_level_only):
    totals = defaultdict(lambda: [0.0, 0])
    for event in events:
        if event.get("tid") != track:
            continue
        name = path_of(event)
        if top_level_only:
            name = name.split("/", 1)[0]
            if name.startswith("decode"):
                name = "decode:*"
        totals[name][0] += event["dur"]
        totals[name][1] += 1
    rows = sorted(totals.items(), key=lambda item: -item[1][0])[:limit]
    return [f"  {ms(total)}  x{count:<6} {name}" for name, (total, count) in rows]


def detail(path, events, limit):
    print(overview(path, events))
    if not events:
        return
    start = events[0]["ts"]
    first_decode = next((event["ts"] for event in events if is_decode(event)), None)
    window_end = first_decode if first_decode is not None else max(e["ts"] + e["dur"] for e in events)
    window = [event for event in events if event["ts"] < window_end]

    print(f"\nBefore the first decode pass ({ms(window_end - start).strip()}):")
    print(" CPU, top-level spans in time order (>= 1 ms):")
    for event in window:
        if event.get("tid") == CPU and "/" not in path_of(event) and event["dur"] >= 1000:
            print(f"  +{ms(event['ts'] - start)}  {ms(event['dur'])}  {path_of(event)}")
    print(" CPU, by path:")
    print("\n".join(aggregate(window, CPU, limit, False)) or "  (none)")
    print(" GPU, by path:")
    print("\n".join(aggregate(window, GPU, limit, False)) or "  (none)")

    cpu = sorted((e for e in window if e.get("tid") == CPU and "/" not in path_of(e)), key=lambda e: e["ts"])
    gaps, cursor = [], start
    for event in cpu:
        if event["ts"] - cursor >= 20_000:
            gaps.append((cursor - start, event["ts"] - cursor, path_of(event)))
        cursor = max(cursor, event["ts"] + event["dur"])
    if window_end - cursor >= 20_000:
        gaps.append((cursor - start, window_end - cursor, "first decode"))
    print(" CPU gaps >= 20 ms (time outside any recorded top-level span):")
    for at, length, following in sorted(gaps, key=lambda gap: -gap[1])[:limit]:
        print(f"  +{ms(at)}  {ms(length)}  before {following}")
    if not gaps:
        print("  (none)")

    print("\nWhole file, top-level totals:")
    print(" CPU:")
    print("\n".join(aggregate(events, CPU, limit, True)) or "  (none)")
    print(" GPU:")
    print("\n".join(aggregate(events, GPU, limit, True)) or "  (none)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--detail", action="store_true", help="break down one file (the first given)")
    parser.add_argument("--top", type=int, default=15, help="rows per table (default 15)")
    args = parser.parse_args()
    if args.detail:
        detail(args.files[0], load_events(args.files[0]), args.top)
        return 0
    for path in args.files:
        try:
            print(overview(path, load_events(path)))
        except OSError as error:
            print(f"{path}: {error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
