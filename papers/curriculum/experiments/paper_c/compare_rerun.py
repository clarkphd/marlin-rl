#!/usr/bin/env python
"""Compare re-run benchmark episodes with the stored record, episode by episode.

  python compare_rerun.py STORED.json RERUN.json

Every episode of RERUN (site and episode index) is looked up in STORED. Compared: the seed, the start and source
positions, the profile draw, the outcome (success, reason), the steps to the end and to the first detection, and the
track (largest distance between the two tracks, in metres). Exit status 0 when every re-run episode matches.
"""
from __future__ import annotations

import json
import sys

import numpy as np

FIELDS = ["seed", "success", "reason", "steps", "first_detection_step", "n_detected"]


def main() -> int:
    stored, rerun = (json.load(open(p)) for p in sys.argv[1:3])
    ref = {(e["site"], e["episode"]): e for e in stored["episodes"]}
    bad = 0
    for e in rerun["episodes"]:
        k = (e["site"], e["episode"])
        r = ref.get(k)
        if r is None:
            print(f"{k}: not in the stored record")
            bad += 1
            continue
        diff = [f"{f} {r.get(f)!r} -> {e.get(f)!r}" for f in FIELDS if r.get(f) != e.get(f)]
        for f in ("start_m", "source_m"):
            if not np.allclose(r[f], e[f], atol=1e-6):
                diff.append(f"{f} differs")
        if r.get("profile_draw") != e.get("profile_draw"):
            diff.append("profile draw differs")
        gap = None
        if r.get("pos") and e.get("pos"):
            a, b = np.asarray(r["pos"], float), np.asarray(e["pos"], float)
            n = min(len(a), len(b))
            gap = float(np.max(np.linalg.norm(a[:n] - b[:n], axis=1))) if n else 0.0
            if len(a) != len(b) or gap > 1e-3:
                diff.append(f"track: {len(a)} vs {len(b)} points, largest gap {gap:.3g} m")
        status = "same" if not diff else "DIFFERENT: " + "; ".join(diff)
        print(f"{k[0]:13s} episode {k[1]:3d}  {'captured' if e['success'] else 'missed  '} in {e['steps']:3d} steps  {status}")
        bad += bool(diff)
    n = len(rerun["episodes"])
    print(f"\n{n - bad} of {n} re-run episodes match the stored record.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
