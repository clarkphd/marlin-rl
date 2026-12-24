#!/usr/bin/env python3
"""Macros for the difference between the water profile of an episode and the reference column of its estimate set.

In a Stage 4 episode the observed profile is c_obs = c_true + (c_cand - c_ref) (src/marlin/ocean/mismatch.py,
_draw_ch6_pair with ch6_truth = 'pool'). c_true is the domain-mean analysis profile of the reference date on the
simulator grid (the pool file of sites.py); c_ref is the column of the reference date at the cell nearest the site
centre, of the data product of the candidates (truth_sim of the selected-set file). This script measures c_true - c_ref
for every reference date, as a root-mean-square over the depths of the reference column, in units of sigma_target.

Reads the selected sets as installed for training (worktree prog-v2, cache/<site>_ch6_selected_{train,eval}_<variant>.npz)
and the pool files of sites.py. Writes the paper's numbers_refgap.tex and output/refgap_numbers.json.

Usage: python3 experiments/paper_c/refgap_macros.py [--paper <dir>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spacetime_macros as ST  # noqa: E402  (paths, site names, write_atomic)

#: variant suffix of the selected-set files -> macro stem (space-and-time: Stage 4b; time-only: Stage 4a and benchmark)
VARIANTS = {"corrected": "St", "timeonly_my": "To"}


def gap(site: str, block: str, variant: str, pool_file: str) -> dict:
    d = np.load(ST.SETS / f"{site}_ch6_selected_{block}_{variant}.npz", allow_pickle=False)
    p = np.load(pool_file, allow_pickle=False)
    sigma = float(json.loads(str(d["attrs_json"]))["sigma_target"])
    row = {str(x)[:10]: i for i, x in enumerate(p["dates"])}
    idx = [row[str(x)[:10]] for x in d["truth_dates"]]  # every reference date is a date of the pool
    assert np.allclose(p["depths"], d["depth_sim"])
    diff = np.asarray(p["profiles"], dtype=np.float64)[idx] - np.asarray(d["truth_sim"], dtype=np.float64)
    # the depths of the reference column: below its deepest defined level the simulator holds the deviation constant
    deepest = np.nanmax(np.where(np.isfinite(d["truth_native"]), d["depth_native"][None, :], np.nan), axis=1)
    diff = np.where(d["depth_sim"][None, :] <= deepest[:, None], diff, np.nan)
    rms = np.sqrt(np.nanmean(diff**2, axis=1))
    return {"dates": len(idx), "sigma_target": sigma, "rms_median": float(np.median(rms)), "rms_max": float(rms.max()),
            "mean_median": float(np.median(np.nanmean(diff, axis=1))), "ratio": float(np.median(rms) / sigma)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", type=Path, default=ST.PAPER)
    args = ap.parse_args()
    import sites

    out, m = {}, {}
    for variant, stem in VARIANTS.items():
        rows = {(s, b): gap(s, b, variant, sites.SITES[s][f"pool_{b}"]) for s in ST.SITES for b in ST.BLOCKS}
        out[variant] = {f"{s}_{b}": r for (s, b), r in rows.items()}
        ratio = {k: r["ratio"] for k, r in rows.items()}
        top = max(ratio, key=ratio.get)
        rest = [v for k, v in ratio.items() if k[0] != top[0]]
        m[f"pgRefGap{stem}Lo"] = f"{min(ratio.values()):.2f}"
        m[f"pgRefGap{stem}Hi"] = f"{max(ratio.values()):.2f}"
        m[f"pgRefGap{stem}HiSite"] = ST.NAMES[top[0]]
        m[f"pgRefGap{stem}OtherHi"] = f"{max(rest):.2f}"
    lines = ["% Water profile of an episode minus the reference column of the estimate set (refgap_macros.py).",
             "% Root-mean-square over depth, median over reference dates, as a fraction of sigma_target, by site and block."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    ST.write_atomic(args.paper / "numbers_refgap.tex", "\n".join(lines) + "\n")
    (HERE / "output" / "refgap_numbers.json").write_text(json.dumps({"macros": m, "sets": out}, indent=1) + "\n")
    print(json.dumps(m, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
