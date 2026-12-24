#!/usr/bin/env python3
"""Macros for the volume estimates of the range-dependent setting (Stage 4a and the benchmark), 13 Nov 2026.

In a range-dependent mismatch episode the water is the three-dimensional CMEMS analysis field of the reference date
and the estimate is a whole GLORYS12 reanalysis volume of another day, observed at the position of the vehicle
(src/marlin/ocean/mismatch.py, observed_profile 'volume'). One set of K = 200 volumes is selected per reference date
(worktree ch6-ssp, experiments/paper_c/build_ch6_volume_my.py) so that u = (c_obs - c_true) / sigma_c(z), over every
column and native level with water, follows N(0, 1). Reference dates whose set has a root-mean-square of u further
than TOL from 1 are not drawn (volume_rms_tolerance of build_cur5_configs.py). Since 13 Nov 2026 the sets of the
dates that missed TOL with reanalysis fields alone hold CMEMS analysis fields as well (worktree ch6-ssp,
expand_ch6_selected_volume.py), and every reference date is within TOL.

Reads the 18 sets as installed for training (worktree prog-v2, cache/<site>_ch6_volume_{train,eval}_my.npz).
Writes the paper's numbers_volume.tex and output/volume_numbers.json.

Usage: python3 experiments/paper_c/volume_macros.py [--paper <dir>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spacetime_macros as ST  # noqa: E402  (paths, site names, write_atomic, rng)

TOL = 0.03  # VOLUME_RMS_TOLERANCE of experiments/paper_b/configs/build_cur5_configs.py
REGIMES = {"Deep": ["atl3", "ne_pacific", "indian_ocean"], "Shelf": ["celtic_sea", "grand_banks", "nw_australia"],
           "Shallow": ["north_sea", "yellow_sea", "persian_gulf"]}
STEM = {"train": "Train", "eval": "Eval"}


def names(sites: list[str]) -> str:
    n = [ST.NAMES[s] for s in sites]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " and " + n[-1]


def one(site: str, block: str) -> dict:
    d = np.load(ST.SETS / f"{site}_ch6_volume_{block}_my.npz", allow_pickle=False)
    attrs = json.loads(str(d["attrs_json"]))
    assert int(attrs["K"]) == 200, attrs["K"]
    rms = np.asarray(d["stat_rms_u"], dtype=np.float64)
    ok = np.abs(rms - 1.0) <= TOL
    lag = np.abs(np.asarray(d["lag_days"], dtype=np.float64)[ok]) / 365.25
    return {"dates": int(rms.size), "used": int(ok.sum()), "rms_max_all": float(rms.max()),
            # over the dates used, every set has the same number of values, so the block value is the root-mean-square of the set values
            "rms_used": float(np.sqrt(np.mean(rms[ok] ** 2))),
            "rms_unused_min": float(rms[~ok].min()) if (~ok).any() else None,
            "mean_u_used": float(np.mean(d["stat_mean_u"][ok])), "mean_u_min": float(np.min(d["stat_mean_u"][ok])),
            "same_day_rms_u": float(np.median(d["stat_same_day_rms_u"])),
            "nearest_rms_unused": float(np.min(d["stat_nearest_rms"][~ok])) if (~ok).any() else None,
            "col_rms_min": float(np.median(d["stat_col_rms_min"][ok])), "col_rms_max": float(np.median(d["stat_col_rms_max"][ok])),
            "std_volume_mean_u": float(np.median(d["stat_std_volume_mean_u"][ok])),
            "kept_median": float(np.median(d["stat_kept"])), "kept_min": float(np.min(d["stat_kept"][ok])),
            "candidate_days": int(len(d["used_dates"])), "age_median_years": float(np.median(lag)),
            "fallback_used": int(np.sum(np.asarray(d["fallback"])[ok])),
            "expanded": int(np.sum(d["expanded"])), "analysis_members": float(np.sum(d["analysis_share"]) * 200),
            "share_min": float(np.min(d["analysis_share"][d["expanded"]])) if np.any(d["expanded"]) else None,
            "narrow": int(np.sum(d["alpha_used"] < 2.5)) if "alpha_used" in d.files else 0,
            "fine": int(np.sum(d["fine_displacement"])) if "fine_displacement" in d.files else 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", type=Path, default=ST.PAPER)
    args = ap.parse_args()
    rows = {(s, b): one(s, b) for s in ST.SITES for b in ST.BLOCKS}
    m = {}
    for b, stem in STEM.items():
        r = {s: rows[(s, b)] for s in ST.SITES}
        used, total = sum(x["used"] for x in r.values()), sum(x["dates"] for x in r.values())
        low = min(x["used"] for x in r.values())
        m[f"pgVol{stem}UsedN"], m[f"pgVol{stem}N"] = str(used), str(total)
        m[f"pgVol{stem}UsedPct"] = f"{100.0 * used / total:.0f}"
        m[f"pgVol{stem}DatesPerSite"] = str(next(iter(r.values()))["dates"])
        assert len({x["dates"] for x in r.values()}) == 1
        m[f"pgVol{stem}UsedMin"] = str(low)
        m[f"pgVol{stem}UsedMinSites"] = names([s for s in ST.SITES if r[s]["used"] == low])
        m[f"pgVol{stem}UsedOtherMin"] = str(min(x["used"] for s, x in r.items()
                                              if s not in ("grand_banks", "yellow_sea", "indian_ocean", "atl3")))
        m[f"pgVol{stem}MeanU"] = ST.rng(min(x["mean_u_used"] for x in r.values()), max(x["mean_u_used"] for x in r.values()), "+.2f")
        m[f"pgVol{stem}MeanUNegN"] = str(sum(x["mean_u_used"] < 0 for x in r.values()))
        m[f"pgVol{stem}AgeMed"] = ST.rng(min(x["age_median_years"] for x in r.values()), max(x["age_median_years"] for x in r.values()), ".0f")
        m[f"pgVol{stem}FallbackUsedN"] = str(sum(x["fallback_used"] for x in r.values()))
        for reg, sites in REGIMES.items():
            m[f"pgVol{stem}Used{reg}"] = ST.rng(min(r[s]["used"] for s in sites), max(r[s]["used"] for s in sites), "d")
    used, total = sum(x["used"] for x in rows.values()), sum(x["dates"] for x in rows.values())
    m["pgVolUsedN"], m["pgVolN"] = str(used), str(total)
    m["pgVolUsedPct"], m["pgVolUnusedPct"] = f"{100.0 * used / total:.0f}", f"{100.0 * (total - used) / total:.0f}"
    m["pgVolAcrossRange"] = ST.rng(min(x["rms_used"] for x in rows.values()), max(x["rms_used"] for x in rows.values()), ".2f")
    unused = [x["rms_unused_min"] for x in rows.values() if x["rms_unused_min"] is not None]
    assert not unused, "a reference date is outside the margin: the text states that every date is within 3 %"
    # the dates whose candidates include analysis fields (expand_ch6_selected_volume.py)
    for b, stem in STEM.items():
        m[f"pgVolExp{stem}N"] = str(sum(rows[(s, b)]["expanded"] for s in ST.SITES))
    exp = {s: sum(rows[(s, b)]["expanded"] for b in ST.BLOCKS) for s in ST.SITES}
    n_exp = sum(exp.values())
    m["pgVolExpN"], m["pgVolExpPct"] = str(n_exp), f"{100.0 * n_exp / total:.0f}"
    big = [s for s in ST.SITES if exp[s] >= 30]
    m["pgVolExpBigSites"] = names(big)
    m["pgVolExpBigN"] = str(sum(exp[s] for s in big))
    m["pgVolExpOtherMax"] = str(max(exp[s] for s in ST.SITES if s not in big))
    members = sum(x["analysis_members"] for x in rows.values())
    m["pgVolAnalysisPct"] = f"{100.0 * members / (200.0 * total):.0f}"
    m["pgVolReanPct"] = f"{100.0 - 100.0 * members / (200.0 * total):.0f}"
    m["pgVolExpShareMinPct"] = f"{100.0 * min(x['share_min'] for x in rows.values() if x['share_min'] is not None):.0f}"
    narrow = {k: x["narrow"] for k, x in rows.items() if x["narrow"]}
    assert set(narrow) == {("grand_banks", "train")} and rows[("grand_banks", "train")]["fine"] == 1, narrow
    m["pgVolNarrowN"] = str(sum(narrow.values()))
    m["pgVolFineNWord"] = "one"  # asserted above: one date with third-of-a-cell displacements
    for b, stem in STEM.items():  # magnitudes, for text that writes the sign itself
        mu = [rows[(s, b)]["mean_u_used"] for s in ST.SITES]
        assert min(mu) < 0 < max(mu)
        m[f"pgVol{stem}MeanUNeg"], m[f"pgVol{stem}MeanUPos"] = f"{-min(mu):.2f}", f"{max(mu):.2f}"
    assert m["pgVolTrainMeanUNegN"] == m["pgVolEvalMeanUNegN"]
    r = {s: rows[(s, "train")] for s in ST.SITES}
    sd = {s: x["same_day_rms_u"] for s, x in r.items()}
    top = max(sd, key=sd.get)
    m["pgVolSameDayLo"], m["pgVolSameDayHi"] = f"{min(sd.values()):.2f}", f"{max(sd.values()):.2f}"
    m["pgVolSameDayHiSite"] = ST.NAMES[top]
    m["pgVolSameDayAboveOneSites"] = names([s for s in ST.SITES if sd[s] > 1.0])
    m["pgVolColRmsLo"] = ST.rng(min(x["col_rms_min"] for x in r.values()), max(x["col_rms_min"] for x in r.values()), ".2f")
    m["pgVolColRmsHi"] = ST.rng(min(x["col_rms_max"] for x in r.values()), max(x["col_rms_max"] for x in r.values()), ".2f")
    m["pgVolBulkStd"] = ST.rng(min(x["std_volume_mean_u"] for x in r.values()), max(x["std_volume_mean_u"] for x in r.values()), ".2f")
    m["pgVolCandTrain"] = ST.rng(min(x["candidate_days"] for x in r.values()), max(x["candidate_days"] for x in r.values()), "d")
    m["pgVolKeptMin"] = f"{min(x['kept_min'] for x in rows.values()):.0f}"
    lines = ["% Volume estimates of the range-dependent setting, Stage 4a and the benchmark (volume_macros.py).",
             f"% Reference dates used: root-mean-square of u within {TOL} of 1 over all columns, levels and 200 members."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    ST.write_atomic(args.paper / "numbers_volume.tex", "\n".join(lines) + "\n")
    (HERE / "output" / "volume_numbers.json").write_text(
        json.dumps({"macros": m, "sets": {f"{s}_{b}": v for (s, b), v in rows.items()}}, indent=1) + "\n")
    print(json.dumps(m, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
