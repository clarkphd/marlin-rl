#!/usr/bin/env python
"""Held-out benchmark of the autonomous nested search (nested_search.py; Branch et al. 2018, PlanRob) through
benchmark_cur5_extra.py, which is imported unchanged. Same environment, seeds, step limit and record format.

  nested_search          survey depth = the start depth, as the other constant-depth patterns
  nested_search_profile  survey depth from the trigger profile, as Branch et al.

Usage: python benchmark_cur5_nested.py --method nested_search --sites all --episodes 100 --workers 4 --chunk 5
Output: output/benchmark_cur5_extra/<method>__ch6.json
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import benchmark_cur5_extra as x  # noqa: E402  (applies its own additions to benchmark_cur5)

b = x.b
NESTED = {
    "nested_search":         ("nested_search", {"survey_depth": "start"}, True, False),
    "nested_search_profile": ("nested_search", {"survey_depth": "profile"}, True, False),
}
b.METHODS.update(NESTED)
_make = b.make_method


def make_method(name: str, env, ep_seed: int, radius: float):
    if name not in NESTED:
        return _make(name, env, ep_seed, radius)
    sys.path.insert(0, str(HERE))
    import nested_search as ns
    return ns.NestedSearchPolicy(env, track_spacing_m=b.SPACING_M, **NESTED[name][1])


b.make_method = make_method

if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", str(b.OUT)]
    sys.exit(b.main())
