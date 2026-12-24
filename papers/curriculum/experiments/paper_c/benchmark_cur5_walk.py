#!/usr/bin/env python
"""Sensitivity of the correlated random walk of the held-out benchmark to its turn probabilities (21 Nov 2026).

The reference walk (benchmark_cur5.py --method crw, record output/benchmark_cur5/crw__ch6.json; class CRWPolicy of
evaluate_tracks.py) changes its heading bin each step by 0, +-1, +-2 bins of 22.5 degrees with probabilities 0.5,
0.2 each, 0.05 each. This script runs the same walk on the same episodes (same environment, seeds, starts, sources, and
the same generator seed per episode) with other probabilities:

  --variant straighter   0.7, 0.125 each, 0.025 each
  --variant turning      0.3, 0.25 each, 0.1 each
  --variant reference    the reference probabilities through this code path (a check: --check-against the stored record)

The walk never reads the sonar, so the propagation is stubbed as in benchmark_cur5.py (run_chunk of that script is
called unchanged). The probabilities enter through the optional argument turn_probs of CRWPolicy in
experiments/paper_c/evaluate_tracks.py of the main repository; benchmark_cur5.py itself imports the copy of that file
in the simulator worktree, which is untouched, so this script loads the main-repository copy by path in every worker.

Usage
  python benchmark_cur5_walk.py --variant straighter --workers 6
  python benchmark_cur5_walk.py --variant reference --episodes 3 --workers 1 --check-against output/benchmark_cur5/crw__ch6.json
Output: output/benchmark_cur5/crw_<variant>__ch6.json (record format of crw__ch6.json: every position of every episode;
the header adds the turn probabilities and the turn frequencies measured from the recorded tracks). The reference
variant writes output/benchmark_cur5_walk/crw_reference_check__ch6.json and never the stored reference record.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import benchmark_cur5 as B

HERE = Path(__file__).resolve().parent
TRACKS_PY = HERE / "evaluate_tracks.py"
OUT_CHECK = HERE / "output" / "benchmark_cur5_walk"
REFERENCE = B.OUT / "crw__ch6.json"
BINS = [-2, -1, 0, 1, 2]
REFERENCE_PROBS = [0.05, 0.2, 0.5, 0.2, 0.05]
VARIANTS = {"reference": None, "straighter": [0.025, 0.125, 0.7, 0.125, 0.025], "turning": [0.1, 0.25, 0.3, 0.25, 0.1]}
EQUAL_KEYS = ("seed", "success", "reason", "steps", "start_m", "source_m", "profile_draw", "pos")
PAIR_KEYS = ("seed", "start_m", "source_m", "profile_draw")

for _name, _p in VARIANTS.items():          # at import, so that the spawned workers hold the variants too
    if _p is not None:
        B.METHODS[f"crw_{_name}"] = ("crw", {"turn_probs": _p}, False, False)
        B.SEEDED.add(f"crw_{_name}")


def run_chunk(job: dict) -> list[dict]:
    import importlib.util
    import inspect

    os.chdir(B.REPO)
    sys.path.insert(0, str(B.REPO / "src"))
    if "evaluate_tracks" not in sys.modules:
        # the main-repository copy (with turn_probs); its "import sites" resolves to the worktree's, as for the worktree copy
        sys.path.insert(0, str(B.REPO / "experiments" / "paper_b" / "configs"))
        spec = importlib.util.spec_from_file_location("evaluate_tracks", TRACKS_PY)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["evaluate_tracks"] = mod
        spec.loader.exec_module(mod)
    et = sys.modules["evaluate_tracks"]
    assert Path(et.__file__).resolve() == TRACKS_PY and "crw" in et.SEEDED_BASELINES, et.__file__
    assert "turn_probs" in inspect.getsource(et._baseline_classes), "CRWPolicy without turn_probs"
    return B.run_chunk(job)


def turn_frequencies(recs: list[dict]) -> dict:
    """Frequencies of the heading change between consecutive full steps, from the recorded positions."""
    import numpy as np

    counts = {b: 0 for b in BINS}
    other = total = 0
    for r in recs:
        p = np.asarray(r["pos"], float)[:, :2]
        d = np.diff(p, axis=0)
        length = np.hypot(d[:, 0], d[:, 1])
        if len(length) < 2:
            continue
        full = length > 0.99 * np.median(length)                 # not shortened at a wall
        hb = np.round(np.degrees(np.arctan2(d[:, 1], d[:, 0])) / 22.5).astype(int) % 16
        ch = (hb[1:] - hb[:-1] + 8) % 16 - 8
        for c in ch[full[1:] & full[:-1]]:
            total += 1
            if int(c) in counts:
                counts[int(c)] += 1
            else:
                other += 1
    return {"steps_counted": total, "bins": BINS, "frequency": [counts[b] / max(total, 1) for b in BINS],
            "larger_changes": other / max(total, 1),
            "note": "consecutive full-length steps; a heading redrawn at a wall counts where both steps are full"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--sites", default="all")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check-against", default=None, help="a stored record that every episode must equal (positions too): exit 2 otherwise")
    a = ap.parse_args()
    reference = a.variant == "reference"
    method = "crw" if reference else f"crw_{a.variant}"
    label = "crw_reference_check" if reference else method
    probs = REFERENCE_PROBS if reference else VARIANTS[a.variant]
    assert abs(sum(probs) - 1.0) < 1e-12 and probs == probs[::-1], probs
    out = Path(a.out) if a.out else (OUT_CHECK if reference else B.OUT)
    path = out / f"{label}__ch6.json"
    assert path.resolve() != REFERENCE.resolve(), "the stored reference record is never written"
    out.mkdir(parents=True, exist_ok=True)
    sites = B.SITES if a.sites == "all" else a.sites.split(",")
    ref = {(r["site"], r["episode"]): r for r in json.loads(REFERENCE.read_text())["episodes"]}
    done = {}
    if path.exists():
        old = json.loads(path.read_text())
        assert old["method"] == method and old["turn_probabilities"] == probs, (path, old["method"], old["turn_probabilities"])
        for r in old["episodes"]:
            done[(r["site"], r["episode"])] = r
    jobs = []
    for site in sites:
        todo = [e for e in range(a.episodes) if (site, e) not in done]
        jobs += [{"site": site, "method": method, "model": None, "observed": "ch6", "label": label,
                  "episodes": todo[i: i + a.chunk]} for i in range(0, len(todo), a.chunk)]
    t0 = time.time()

    def save():
        recs = sorted(done.values(), key=lambda r: (B.SITES.index(r["site"]), r["episode"]))
        for r in recs:                                           # the episodes of the reference walk
            for f in PAIR_KEYS:
                assert r[f] == ref[(r["site"], r["episode"])][f], ("not the episode of the reference record", r["site"], r["episode"], f)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"label": label, "method": method, "model": None, "observed": "ch6",
                                   "environment": "cur5_s4a.json stage 4 with held-out pools (_eval_tb, _ch6_volume_eval_my)",
                                   "blind_stub": True, "seed_base": B.SEED_BASE, "max_steps": B.MAX_STEPS,
                                   "params": B.METHODS[method][1], "variant": a.variant,
                                   "turn_bins": BINS, "turn_probabilities": probs, "reference_turn_probabilities": REFERENCE_PROBS,
                                   "policy": f"CRWPolicy of {TRACKS_PY}", "paired_with": str(REFERENCE),
                                   "turn_frequencies_from_tracks": turn_frequencies(recs),
                                   "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "episodes": recs}))
        tmp.replace(path)

    if jobs:
        with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
            for recs in pool.imap_unordered(run_chunk, jobs):
                for r in recs:
                    done[(r["site"], r["episode"])] = r
                save()
    save()
    n, k = len(done), sum(r["success"] for r in done.values())
    freq = turn_frequencies(list(done.values()))
    print(f"{label}: {k}/{n} captured ({sum(ref[key]['success'] for key in done)} by the reference walk on these episodes), "
          f"turn frequencies {[round(x, 3) for x in freq['frequency']]} for probabilities {probs}, {time.time() - t0:.0f}s, wrote {path}")
    if freq["steps_counted"] >= 20000:                           # the walk that ran is the walk that was asked for
        assert max(abs(x - y) for x, y in zip(freq["frequency"], probs)) < 0.03, (freq, probs)
    if a.check_against:
        other = {(r["site"], r["episode"]): r for r in json.loads(Path(a.check_against).read_text())["episodes"]}
        bad = [(k_, f) for k_, r in done.items() for f in EQUAL_KEYS if r[f] != other[k_][f]]
        if bad:
            print(f"CHECK FAILED: {len(bad)} fields differ from {a.check_against}: {bad[:10]}")
            return 2
        print(f"CHECK PASSED: {n} episodes equal {a.check_against} ({', '.join(EQUAL_KEYS)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
