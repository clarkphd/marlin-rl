#!/usr/bin/env python3
"""Per-site summary of the held-out benchmark records in output/benchmark_cur5 (15 Nov 2026).

Prints, for each record with 100 episodes at each site, the episodes captured (%) by site, over all nine sites, and
the median steps to capture over captured episodes. Interim policies are the checkpoints named in
output/benchmark_cur5/models/<label>.json.
Usage: python3 benchmark_cur5_summary.py [label-substring ...]
"""
import json
import statistics
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "output" / "benchmark_cur5"
SITES = ["atl3", "ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia", "north_sea", "yellow_sea", "persian_gulf"]
SHORT = ["ATL3", "NEPac", "Indian", "Celtic", "GrandB", "NWAus", "NorthS", "Yellow", "Persian"]

print(f"{'label':24s} {'n':>4s} " + " ".join(f"{s:>7s}" for s in SHORT) + f" {'all':>5s} {'median':>6s}")
for f in sorted(DATA.glob("*__ch6.json")):
    label = f.name[:-len("__ch6.json")]
    if sys.argv[1:] and not any(a in label for a in sys.argv[1:]):
        continue
    eps = json.loads(f.read_text())["episodes"]
    by = {s: [e for e in eps if e["site"] == s] for s in SITES}
    cells = " ".join(f"{100 * sum(e['success'] for e in by[s]) / len(by[s]):7.0f}" if by[s] else f"{'-':>7s}" for s in SITES)
    cap = [e["steps"] for e in eps if e["success"]]
    print(f"{label:24s} {len(eps):4d} {cells} {100 * len(cap) / max(len(eps), 1):5.1f} {statistics.median(cap) if cap else float('nan'):6.0f}")
