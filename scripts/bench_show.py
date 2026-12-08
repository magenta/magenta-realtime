#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Display benchmark history from JSONL log files.

Usage:
    python scripts/bench_show.py              # non-a2a latency table
    python scripts/bench_show.py --a2a        # a2a latency table
    python scripts/bench_show.py --samples    # also show last-10 audio samples
    python scripts/bench_show.py --last 5     # only last 5 runs
    python scripts/bench_show.py --log path/to/custom_log.jsonl
"""

import json
import argparse
import os

LOG_FILE = "outputs/bench_track/benchmark_log.jsonl"
LOG_FILE_A2A = "outputs/bench_track_a2a/benchmark_log.jsonl"


def main():
    p = argparse.ArgumentParser(description="Show benchmark history")
    p.add_argument("--a2a", action="store_true", help="Show A2A benchmark log")
    p.add_argument("--log", default=None, help="Path to a custom JSONL log file")
    p.add_argument("--samples", action="store_true", help="Show last-10 audio samples")
    p.add_argument("--last", type=int, default=None, help="Show only last N runs")
    args = p.parse_args()

    log_file = args.log or (LOG_FILE_A2A if args.a2a else LOG_FILE)

    if not os.path.exists(log_file):
        print(f"No benchmark log found at {log_file}")
        return

    with open(log_file) as f:
        records = [json.loads(line) for line in f if line.strip()]

    if not records:
        print("No benchmark records found.")
        return

    if args.last:
        records = records[-args.last:]

    # ── Header ────────────────────────────────────────────────────────────
    model_w = max(48, max(len(r["model_name"]) for r in records) + 1)
    rule_w = 72 + model_w
    print(f"\n{'═' * rule_w}")
    print(f"  Benchmark History ({len(records)} run{'s' if len(records) != 1 else ''})")
    print(f"{'═' * rule_w}")

    hdr = (
        f"  {'Date':<20}"
        f"{'Model':<{model_w}}"
        f"{'SHA':<9}"
        f"{'Avg':>7}"
        f"{'Med':>7}"
        f"{'P95':>7}"
        f"{'P99':>7}"
        f"{'St/s':>7}"
        f"  Status"
    )
    print(hdr)
    print(
        f"  {'─' * 19} "
        f"{'─' * (model_w - 1)} "
        f"{'─' * 8} "
        f"{'─' * 6} "
        f"{'─' * 6} "
        f"{'─' * 6} "
        f"{'─' * 6} "
        f"{'─' * 6} "
        f" {'─' * 16}"
    )

    for r in records:
        lat = r.get("latency", {})
        status_icon = "✅" if r.get("status") == "WITHIN BUDGET" else "❌"
        line = (
            f"  {r['timestamp']:<20}"
            f"{r['model_name']:<{model_w}}"
            f"{r['git_sha']:<9}"
            f"{lat.get('avg_ms', 0):>6.1f} "
            f"{lat.get('median_ms', 0):>6.1f} "
            f"{lat.get('p95_ms', 0):>6.1f} "
            f"{lat.get('p99_ms', 0):>6.1f} "
            f"{lat.get('steps_per_sec', 0):>6.1f} "
            f" {status_icon} {r.get('status', '')}"
        )
        print(line)

        # Optional info lines
        chip = r.get("chip", "")
        note = r.get("note", "")
        mlx_py = r.get("mlx_python")
        mlx_cpp = r.get("mlx_cpp")
        parts = []
        if chip:
            parts.append(f"[{chip}]")
        if mlx_py or mlx_cpp:
            parts.append(f"mlx py {mlx_py or '?'} / cpp {mlx_cpp or '?'}")
        else:
            parts.append("mlx: not logged")
        if note:
            parts.append(note)
        if parts:
            print(f"  {'':>20}↳ {'  '.join(parts)}")

        if args.samples:
            s = r.get("last_10_samples", {})
            l_vals = s.get("L", [])
            r_vals = s.get("R", [])
            if l_vals:
                l_str = ", ".join(f"{v: .8f}" for v in l_vals)
                print(f"  {'':>20}L: [{l_str}]")
            if r_vals:
                r_str = ", ".join(f"{v: .8f}" for v in r_vals)
                print(f"  {'':>20}R: [{r_str}]")

    print(f"{'═' * rule_w}\n")


if __name__ == "__main__":
    main()
