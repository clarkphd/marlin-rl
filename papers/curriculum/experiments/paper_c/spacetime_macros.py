#!/usr/bin/env python3
"""Macros for the forecast-error estimates drawn in space and time (the 'corrected' sets), 10 Nov 2026.

Stage 4b (range-independent) observes these estimates; Stage 4a (range-dependent) observes the time-only sets, whose
macros (\\pgChCorr*, \\pgChAge*, \\pgChSeason*) come from prog3_macros.py. Writes the paper's numbers_spacetime.tex,
the supplementary table body table_ch6_spacetime.tex, and output/spacetime_numbers.json. Every macro is computed here from:

* the validation record of the space-and-time sets (worktree ch6-ssp,
  experiments/paper_c/output/ch6_validation_corrected.json, K = 200, written by validate_ch6.py --variant corrected);
* the validation record of the time-only sets (ch6_validation_timeonly_my.json beside it), for the number of candidate
  columns per reference date only (\\pgCandTo*);
* the 18 selected sets as installed for training (worktree prog-v2,
  experiments/paper_c/cache/<site>_ch6_selected_{train,eval}_corrected.npz): offsets of every selected member in
  distance (sel_dx_km) and time (sel_dt_days).

Usage: python3 experiments/paper_c/spacetime_macros.py [--paper <dir>]
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VALID = paths.CH6_BUILD / "experiments" / "paper_c" / "output" / "ch6_validation_corrected.json"
SETS = paths.CACHE
PAPER = paths.PAPER
SITES = ["atl3", "ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia", "north_sea", "yellow_sea",
         "persian_gulf"]
NAMES = {"atl3": "ATL3", "ne_pacific": "the Northeast Pacific", "indian_ocean": "the Central Indian Ocean",
         "celtic_sea": "the Celtic Sea", "grand_banks": "the Grand Banks", "nw_australia": "Northwest Australia",
         "north_sea": "the North Sea", "yellow_sea": "the Yellow Sea", "persian_gulf": "the Persian Gulf"}
BLOCKS = {"train": "training", "eval": "held-out"}
#: site names of the supplementary validation tables (as in table_ch6_corrected.tex, written by prog3_macros.py)
TABLE_NAMES = {"atl3": "ATL3", "ne_pacific": "North-east Pacific", "indian_ocean": "Central Indian Ocean",
               "celtic_sea": "Celtic Sea", "grand_banks": "Grand Banks", "nw_australia": "North-west Australia",
               "north_sea": "Southern North Sea", "yellow_sea": "Yellow Sea", "persian_gulf": "Persian Gulf"}


def write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def rng(lo: float, hi: float, fmt: str) -> str:
    a, b = format(lo, fmt), format(hi, fmt)
    return a if a == b else f"{a} to {b}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", type=Path, default=PAPER)
    args = ap.parse_args()

    rec = json.loads(VALID.read_text())
    assert rec["_variant"] == "corrected" and rec["_K"] == 200, (rec["_variant"], rec["_K"])
    assert sorted(rec["sites"]) == sorted(SITES), sorted(rec["sites"])

    n_truth = within = repl = 0
    shares, across, mean_u, beyond = {}, {}, {}, {}
    for s in SITES:
        for b in BLOCKS:
            r = rec["sites"][s][b]
            st = r["standardised"]
            assert r["verdict"] == "PASS", (s, b, r["verdict"])
            n_truth += r["n_truth"]
            within += st["within_3pct"]
            repl += r["fallbacks"]["replacement"]
            shares[(s, b)] = 100.0 * st["within_3pct"] / r["n_truth"]
            across[(s, b)] = st["across_sets_rms_u"]
            mean_u[(s, b)] = st["across_sets_mean_u"]
            beyond[(s, b)] = 100.0 * st["beyond4_share"]
    # the text states that no selection repeats a candidate and that every site and block is inside the 3 % margin
    assert repl == 0, repl
    assert all(abs(v - 1.0) <= 0.03 for v in across.values()), across
    worst = min(shares, key=shares.get)

    dx_med, dt_max, dx_max = {}, {}, {}
    for s in SITES:
        for b in BLOCKS:
            z = np.load(SETS / f"{s}_ch6_selected_{b}_corrected.npz")
            dx, dt = np.asarray(z["sel_dx_km"], float), np.asarray(z["sel_dt_days"], float)
            assert dx.shape == dt.shape and dx.shape[-1] == 200, (s, b, dx.shape)
            dx_med[(s, b)] = float(np.median(dx))
            dx_max[(s, b)] = float(dx.max())
            dt_max[(s, b)] = float(np.abs(dt).max())
    assert max(dx_max.values()) <= 60.0 + 1e-6 and max(dt_max.values()) <= 600.0 + 1e-6, (dx_max, dt_max)

    # candidate columns per reference date: drawn (raw) and passing the pre-filter, in both estimate sets
    cand = {(s, b): rec["sites"][s][b]["candidates_per_truth"] for s in SITES for b in BLOCKS}
    rec_to = json.loads(VALID.with_name("ch6_validation_timeonly_my.json").read_text())
    assert rec_to["_variant"] == "timeonly_my" and rec_to["_K"] == 200, (rec_to["_variant"], rec_to["_K"])
    cand_to = {(s, b): rec_to["sites"][s][b]["candidates_per_truth"] for s in SITES for b in BLOCKS}
    to_days = {b: {round(cand_to[(s, b)]["raw_median"]) for s in SITES} for b in BLOCKS}
    # the text gives one number of candidate days per block: every site spans the same reanalysis record
    assert all(len(v) == 1 for v in to_days.values()), to_days
    assert all(c["raw_min"] == c["raw_median"] for c in cand_to.values()), cand_to
    st_med = [c["raw_median"] for c in cand.values()]
    st_pool_min = min(c["filtered_min"] for c in cand.values())
    # the text states that every space-and-time draw exceeds the 3000 kept after the pre-filter
    assert min(c["raw_min"] for c in cand.values()) >= 3000, cand

    m = {
        "pgCandStRange": rng(min(st_med), max(st_med), ".0f"),
        "pgCandStPoolMin": f"{st_pool_min:.0f}",
        "pgCandToTrain": f"{to_days['train'].pop():.0f}",
        "pgCandToEval": f"{to_days['eval'].pop():.0f}",
        "pgCandToPoolMin": f"{min(c['filtered_min'] for c in cand_to.values()):.0f}",
        "pgCandToPoolMinSite": NAMES[min(cand_to, key=lambda k: cand_to[k]['filtered_min'])[0]],
        "pgStSetsN": str(n_truth),
        "pgStSetsWithinN": str(within),
        "pgStSetsWithinPct": f"{100.0 * within / n_truth:.1f}",
        "pgStWorstWithin": f"{shares[worst]:.1f}",
        "pgStWorstSite": NAMES[worst[0]],
        "pgStWorstBlock": BLOCKS[worst[1]],
        "pgStAcrossRange": rng(min(across.values()), max(across.values()), ".3f"),
        "pgStMeanUAbsMax": f"{max(abs(v) for v in mean_u.values()):.2f}",
        "pgStBeyondMax": f"{max(beyond.values()):.2f}",
        "pgStDxMedRange": rng(min(dx_med.values()), max(dx_med.values()), ".0f"),
        "pgStDxMax": f"{max(dx_max.values()):.0f}",
        "pgStDtMaxTrain": f"{max(v for (s, b), v in dt_max.items() if b == 'train'):.0f}",
        "pgStDtMaxEval": f"{max(v for (s, b), v in dt_max.items() if b == 'eval'):.0f}",
    }
    lines = ["% Generated by experiments/paper_c/spacetime_macros.py: do not edit.",
             "% Forecast-error estimates drawn in space and time (variant corrected), observed in Stage 4b.",
             f"% Sources: {VALID.name}; <site>_ch6_selected_{{train,eval}}_corrected.npz"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    write_atomic(args.paper / "numbers_spacetime.tex", "\n".join(lines) + "\n")
    # per-site validation table of the supplementary (table_ch6_spacetime.tex), columns as table_ch6_corrected.tex
    # plus the median distance of a selected column from the reference
    f2 = lambda x: "--" if x is None else f"{x:.2f}"  # noqa: E731
    rows = []
    for s in SITES:
        for b in BLOCKS:
            r = rec["sites"][s][b]
            u = r["standardised"]
            bd = u["bands"]
            rows.append(f"{TABLE_NAMES[s]} & {'training' if b == 'train' else 'held out'} & {u['within_3pct']}/{r['n_truth']} & "
                        f"{u['per_set_rms_u']['median']:.3f} & {u['per_set_rms_u']['max']:.2f} & {u['across_sets_rms_u']:.3f} & "
                        f"{100 * u['beyond4_share']:.2f} & {f2(bd.get('0-200'))} & {f2(bd.get('200-1000'))} & {f2(bd.get('>1000'))} & "
                        f"{u['random_rms_u_median']:.2f} & {dx_med[(s, b)]:.0f} \\\\")
    write_atomic(args.paper / "table_ch6_spacetime.tex",
                 f"% generated by experiments/paper_c/spacetime_macros.py from {VALID.name}; do not edit\n"
                 + "\n".join(rows) + "\n")
    (HERE / "output" / "spacetime_numbers.json").write_text(json.dumps(
        {"macros": m, "within_share_pct": {f"{s}/{b}": v for (s, b), v in shares.items()},
         "across_sets_rms_u": {f"{s}/{b}": v for (s, b), v in across.items()},
         "across_sets_mean_u": {f"{s}/{b}": v for (s, b), v in mean_u.items()},
         "median_dx_km": {f"{s}/{b}": v for (s, b), v in dx_med.items()}}, indent=1) + "\n")
    for k, v in m.items():
        print(f"{k:22s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
