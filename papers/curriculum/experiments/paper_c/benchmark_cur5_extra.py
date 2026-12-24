#!/usr/bin/env python
"""Held-out benchmark (benchmark_cur5.py, unchanged) with the published search methods of belief_baselines.py:
infotaxis, space-aware infotaxis and extremum seeking. Same environment, seeds, step limit and record format.

Usage:
  python benchmark_cur5_extra.py --method infotaxis --sites all --episodes 100 --workers 6
Output: output/benchmark_cur5_extra/<label>__<observed>.json
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import benchmark_cur5 as b  # noqa: E402

# name: (baseline, params, reads the sonar, uses the true source position)
EXTRA = {
    "infotaxis":          ("infotaxis", {}, True, False),
    "infotaxis_sa":       ("infotaxis_sa", {}, True, False),
    "infotaxis_level":    ("infotaxis", {"level_only": True}, True, False),
    "infotaxis_sa_level": ("infotaxis_sa", {"level_only": True}, True, False),
    "extremum_seeking":   ("extremum_seeking", {}, True, False),
    # Koopman random search with legs long against the sweep width (20 km, as in the MARLIN paper)
    "random_search_20km": ("random_search", {"leg_m": 20000.0}, False, False),
}
b.METHODS.update(EXTRA)
b.SEEDED.add("random_search_20km")
b.OUT = HERE / "output" / "benchmark_cur5_extra"
_make_method = b.make_method


def make_method(name: str, env, ep_seed: int, radius: float):
    if name not in EXTRA or EXTRA[name][0] not in ("infotaxis", "infotaxis_sa", "extremum_seeking"):
        return _make_method(name, env, ep_seed, radius)
    sys.path.insert(0, str(HERE))
    import belief_baselines as bb
    kind, params, _, _ = EXTRA[name]
    if kind == "extremum_seeking":
        return bb.ExtremumSeekingPolicy(env, seed=ep_seed, **params)
    cls = bb.InfotaxisPolicy if kind == "infotaxis" else bb.SpaceAwareInfotaxisPolicy
    return cls(env, **params)


_run_chunk = b.run_chunk


def run_chunk(job: dict) -> list[dict]:
    return _run_chunk(job)


b.make_method = make_method
b.run_chunk = run_chunk

if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", str(b.OUT)]
    sys.exit(b.main())
