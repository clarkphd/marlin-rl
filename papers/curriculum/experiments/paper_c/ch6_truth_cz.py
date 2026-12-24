#!/usr/bin/env python
"""Convergence-zone check of the chapter-6 truth (4 Nov 2026): at the deep sites' held-out blocks, the number of truth
days whose profile regains its surface sound speed below the axis (a convergence-zone depth), with the truth as the
centre-cell column held constant below its deepest native level ('column', the selected-set files' truth_sim) and as
the pool profile of the same date ('pool', the water of every other stage and of ch6_truth = 'pool').
Writes output/ch6_truth_cz.json. Run with the venv python from the repository root."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
import sites  # noqa: E402
import paths  # noqa: E402  (every location; see paths.py)
CH6 = paths.CACHE
POOLS = HERE.parent / "paper_b" / "cache"


def has_cz(c, z, h):
    """A convergence-zone depth within the water column (z <= the box's median depth h)."""
    w = z <= h
    c = np.asarray(c)[w]
    i = int(np.argmin(c))
    return bool((c[i:] >= c[0]).any())


out = {}
for site in ("atl3", "ne_pacific", "indian_ocean"):
    f = np.load(CH6 / f"{site}_ch6_selected_eval.npz", allow_pickle=True)
    pool = np.load(sites.SITES[site]["pool_eval"], allow_pickle=True)
    by = {str(d)[:10]: k for k, d in enumerate(pool["dates"])}
    h = float(sites.site_report(site)["seabed"]["median_depth_m"])
    zs, zp = np.asarray(f["depth_sim"], float), np.asarray(pool["depths"], float)
    col = [has_cz(f["truth_sim"][i], zs, h) for i in range(len(f["truth_dates"]))]
    pl = [has_cz(pool["profiles"][by[str(d)[:10]]], zp, h) for d in f["truth_dates"]]
    out[site] = {"n": len(col), "column_cz": int(sum(col)), "pool_cz": int(sum(pl)), "deepest_native_m": float(f["depth_native"][-1]), "median_depth_m": h}
    print(site, out[site])
(HERE / "output" / "ch6_truth_cz.json").write_text(json.dumps(out, indent=1))
