#!/usr/bin/env python3
"""Grids of the two estimate constructions of Paper C, read from the sets as installed for the runs (21 Nov 2026).

Section III of the manuscript states on which grid the standardised difference u is computed. Every count of that
text comes from this script; nothing is typed in the manuscript.

Field construction (Stage 4a, the benchmark, the sensitivity test; ssp_mismatch.observed_profile = "volume"):
  cache/<site>_ch6_volume_{train,eval}_my.npz of the prog-v2 worktree: depth_native (the model levels), water_mask
  (column, level pairs with water on every day of the reanalysis record), lat, lon (the model columns of the field),
  stat_rms_u, fallback, alpha_used, fine_displacement; cache/<site>_field3d.npz: depths (the simulator levels).
Profile construction (Stage 4b; observed_profile = "ch6", ch6_truth = "pool"):
  cache/<site>_ch6_selected_{train,eval}_corrected.npz: depth_native (the levels of the reference column), rms_u,
  n_filtered, replacement_fallback, cand_native (NaN below a candidate's own deepest level).
Member of the propagation figure (fig:modes): output/cur5_modes_fields_<site>.npz (member, estimate_date); the level
L of that member is computed here on the grid of the selection, as the manuscript defines it.

Writes <paper>/numbers_paper_estgrid.tex (macros, prefix peg) and output/paper_estgrid.json. No arguments.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = paths.PAPER
CACHE = paths.CACHE
SITES = ["atl3", "ne_pacific", "indian_ocean", "grand_banks", "celtic_sea", "nw_australia", "north_sea", "persian_gulf", "yellow_sea"]
DEEP = SITES[:3]
MODES_DATE = "2025-08-24"
TOL = 0.03
WORDS = "zero one two three four five six seven eight nine ten".split()


def fmt_int(n: int) -> str:
    # 22 Nov 2026 (seventh review): one convention for the paper: no separator below 10000, a thin space from 10000
    return f"{n:,}".replace(",", "" if abs(n) < 10000 else "\\,")


def member_level(site: str) -> dict:
    """Level L of the member drawn in fig:modes: rms of u over the columns and levels with water of the set."""
    f = np.load(HERE / "output" / f"cur5_modes_fields_{site}.npz", allow_pickle=False)
    v = np.load(CACHE / f"{site}_ch6_volume_eval_my.npz", allow_pickle=False)
    f3 = np.load(CACHE / f"{site}_field3d.npz", allow_pickle=False)
    rec = np.load(CACHE / f"{site}_ch6_volume_eval_my.npy", mmap_mode="r")
    i = [str(x)[:10] for x in v["truth_dates"]].index(MODES_DATE)
    row = int(v["sel"][i, int(f["member"])])
    assert str(v["used_dates"][row])[:10] == str(f["estimate_date"]), "the stored fields are not of the installed set"
    assert int(v["used_source"][row]) == 0 and not bool(v["expanded"][i])
    mask, dn = v["water_mask"], v["depth_native"].astype(float)
    water = f3["c"][[str(x)[:10] for x in f3["dates"]].index(MODES_DATE)].astype(float)
    zs = f3["depths"].astype(float)
    tr = np.empty(mask.shape)
    for a in range(mask.shape[0]):
        for b in range(mask.shape[1]):
            tr[a, b] = np.interp(dn, zs, water[a, b])
    scale = np.broadcast_to(v["sigma_c_native"].astype(float), mask.shape)[mask]
    u = (np.asarray(rec[row], dtype=float)[mask] - tr[mask]) / scale
    all_u = np.array([np.sqrt(np.mean(((np.asarray(rec[int(r)], dtype=float)[mask] - tr[mask]) / scale) ** 2)) for r in v["sel"][i]])
    return {"level": float(np.sqrt(np.mean(u**2))), "mean_u": float(u.mean()), "set_rms_u": float(v["stat_rms_u"][i]),
            "set_level_median": float(np.median(all_u)), "level_simulator_grid": float(f["member_rms_u"]),
            "estimate_date": str(f["estimate_date"])}


def main() -> int:
    R: dict = {"sites": {}}
    for s in SITES:
        r: dict = {}
        f3 = np.load(CACHE / f"{s}_field3d.npz", allow_pickle=False)
        zs = f3["depths"].astype(float)
        assert np.allclose(np.diff(zs), zs[1] - zs[0])
        r["sim_levels"], r["sim_step_m"], r["sim_deepest_m"] = int(zs.size), float(zs[1] - zs[0]), float(zs[-1])
        for blk in ("train", "eval"):
            v = np.load(CACHE / f"{s}_ch6_volume_{blk}_my.npz", allow_pickle=False)
            m, dn = v["water_mask"], v["depth_native"].astype(float)
            assert np.allclose(v["lat"], f3["lat"], atol=1e-3) and np.allclose(v["lon"], f3["lon"], atol=1e-3)
            wet_lev = np.flatnonzero(m.any(axis=(0, 1)))
            g = {"model_levels": int(dn.size), "level_top_m": float(dn[0]), "level_bottom_m": float(dn[-1]),
                 "columns": int(m.shape[0] * m.shape[1]), "columns_lat_lon": [int(m.shape[0]), int(m.shape[1])],
                 "columns_with_water": int(m.any(axis=2).sum()), "levels_with_water": int(wet_lev.size),
                 "deepest_level_with_water_m": float(dn[wet_lev.max()]), "values": int(m.sum()),
                 "levels_upper_100m": int((dn <= 100.0).sum())}
            if "field" in r:
                assert g == r["field"], f"{s}: the two blocks are on different grids"
            r["field"] = g
            rms = v["stat_rms_u"]
            r[f"field_{blk}"] = {"dates": int(rms.size), "within": int((np.abs(rms - 1) <= TOL).sum()),
                                 "repeated_members": int(v["fallback"].sum()), "kept_min": int(v["stat_kept"].min()),
                                 "threshold_two": int((v["alpha_used"] == 2.0).sum()) if "alpha_used" in v else 0,
                                 "third_cell": int(v["fine_displacement"].sum()) if "fine_displacement" in v else 0,
                                 "expanded": int(v["expanded"].sum()),
                                 "repeated_selection": int((v["rounds"] > 0).sum()) if "rounds" in v else 0}
            d = np.load(CACHE / f"{s}_ch6_selected_{blk}_corrected.npz", allow_pickle=False)
            a = json.loads(str(d["attrs_json"]))
            assert a["variant"] == "corrected" and a["K"] == 200 and a["alpha"] == 2.5
            pn = d["depth_native"].astype(float)
            assert np.allclose(pn, dn[: pn.size]), f"{s}: the reference column is not on the model levels"
            p = {"levels": int(pn.size), "deepest_m": float(pn[-1]), "shallowest_m": float(pn[0])}
            if "profile" in r:
                assert p == r["profile"]
            r["profile"] = p
            ru = d["rms_u"]
            r[f"profile_{blk}"] = {"dates": int(ru.size), "within": int((np.abs(ru - 1) <= TOL).sum()), "rms_max": float(ru.max()),
                                   "repeated_members": int(d["replacement_fallback"].sum()),
                                   "prefilter_fallback": int(d["prefilter_fallback"].sum()), "kept_min": int(d["n_filtered"].min())}
        R["sites"][s] = r
    S = R["sites"]
    f = {s: S[s]["field"] for s in SITES}
    assert len({(g["model_levels"], round(g["level_top_m"], 3), round(g["level_bottom_m"], 1)) for g in f.values()}) == 1
    assert all(S[s]["sim_step_m"] == 10.0 for s in SITES)
    assert all(g["columns_with_water"] == g["columns"] for g in f.values())
    beyond = {s: sum(S[s][f"profile_{b}"]["dates"] - S[s][f"profile_{b}"]["within"] for b in ("train", "eval")) for s in SITES}
    R["modes"] = {s: member_level(s) for s in ("atl3", "celtic_sea")}
    g0 = f["atl3"]
    M = {
        "pegModelLevels": g0["model_levels"],
        "pegLevelTopM": f"{g0['level_top_m']:.1f}",
        "pegLevelBottomM": f"{g0['level_bottom_m']:.0f}",
        "pegColumnsMin": min(g["columns"] for g in f.values()),
        "pegColumnsMax": max(g["columns"] for g in f.values()),
        "pegColumnsAtl": g0["columns"],
        "pegWetLevelsDeepMin": min(f[s]["levels_with_water"] for s in DEEP),
        "pegWetLevelsDeepMax": max(f[s]["levels_with_water"] for s in DEEP),
        "pegWetLevelsShelfMin": min(f[s]["levels_with_water"] for s in SITES if s not in DEEP),
        "pegWetLevelsShelfMax": max(f[s]["levels_with_water"] for s in SITES if s not in DEEP),
        "pegValuesMin": fmt_int(min(g["values"] for g in f.values())),
        "pegValuesMax": fmt_int(max(g["values"] for g in f.values())),
        "pegValuesAtl": fmt_int(g0["values"]),
        "pegSimStepM": f"{S['atl3']['sim_step_m']:.0f}",
        "pegSimDeepestMin": f"{min(S[s]['sim_deepest_m'] for s in SITES):.0f}",
        "pegSimDeepestMax": f"{max(S[s]['sim_deepest_m'] for s in SITES):.0f}",
        "pegProfLevelsMin": min(S[s]["profile"]["levels"] for s in SITES),
        "pegProfLevelsMax": max(S[s]["profile"]["levels"] for s in SITES),
        "pegProfDeepestMin": f"{min(S[s]['profile']['deepest_m'] for s in SITES):.0f}",
        "pegProfDeepestMax": f"{max(S[s]['profile']['deepest_m'] for s in SITES):.0f}",
        "pegProfLevelsAtl": S["atl3"]["profile"]["levels"],
        "pegProfDeepestAtl": f"{S['atl3']['profile']['deepest_m']:.0f}",
        "pegProfSets": fmt_int(sum(S[s][f"profile_{b}"]["dates"] for s in SITES for b in ("train", "eval"))),
        "pegProfSetsBeyond": WORDS[sum(beyond.values())] if sum(beyond.values()) <= 10 else sum(beyond.values()),
        "pegProfSetsBeyondAtl": WORDS[beyond["atl3"]],
        "pegProfSetsBeyondInd": WORDS[beyond["indian_ocean"]],
        "pegProfRmsMax": f"{max(S[s][f'profile_{b}']['rms_max'] for s in SITES for b in ('train', 'eval')):.2f}",
        "pegProfKeptMin": fmt_int(min(S[s][f"profile_{b}"]["kept_min"] for s in SITES for b in ("train", "eval"))),
        "pegFieldSets": fmt_int(sum(S[s][f"field_{b}"]["dates"] for s in SITES for b in ("train", "eval"))),
        "pegFieldRepeatDates": WORDS[sum(S[s][f"field_{b}"]["repeated_members"] for s in SITES for b in ("train", "eval"))],
        "pegFieldKeptMin": min(S[s][f"field_{b}"]["kept_min"] for s in SITES for b in ("train", "eval")),
        "pegFieldThresholdTwoDates": WORDS[sum(S[s][f"field_{b}"]["threshold_two"] for s in SITES for b in ("train", "eval"))],
        "pegFieldThirdCellDates": WORDS[sum(S[s][f"field_{b}"]["third_cell"] for s in SITES for b in ("train", "eval"))],
        "pegLevelsUpperHundred": g0["levels_upper_100m"],
        "pegFieldRepeatSelectionDates": WORDS[sum(S[s][f"field_{b}"]["repeated_selection"] for s in SITES for b in ("train", "eval"))],
        "pegModesLevelAtl": f"{R['modes']['atl3']['level']:.2f}",
        "pegModesLevelCeltic": f"{R['modes']['celtic_sea']['level']:.2f}",
    }
    # statements of the manuscript that must hold as written
    assert set(s for s in SITES if beyond[s]) <= {"atl3", "indian_ocean"}
    assert all(S[s][f"field_{b}"]["within"] == S[s][f"field_{b}"]["dates"] for s in SITES for b in ("train", "eval"))
    assert all(S[s][f"profile_{b}"]["repeated_members"] == 0 and S[s][f"profile_{b}"]["prefilter_fallback"] == 0
               for s in SITES for b in ("train", "eval"))
    assert [s for s in SITES for b in ("train", "eval") if S[s][f"field_{b}"]["repeated_members"]] == ["yellow_sea"]
    assert S["yellow_sea"]["field_eval"]["repeated_members"] > 0
    assert [s for s in SITES for b in ("train", "eval") if S[s][f"field_{b}"]["threshold_two"]] == ["grand_banks"]
    assert S["grand_banks"]["field_train"]["threshold_two"] > 0
    assert all(S[s]["field_eval"]["repeated_selection"] == 0 for s in SITES)  # "training dates" in the text
    lev = {s: S[s]["profile"]["levels"] for s in SITES}
    assert min(lev, key=lev.get) == "north_sea" and max(lev, key=lev.get) == "indian_ocean"  # sites named in the text
    assert S["north_sea"]["profile"]["deepest_m"] == min(S[s]["profile"]["deepest_m"] for s in SITES)
    assert S["indian_ocean"]["profile"]["deepest_m"] == max(S[s]["profile"]["deepest_m"] for s in SITES)
    assert all(S[s]["profile_eval"]["within"] == S[s]["profile_eval"]["dates"] for s in SITES)  # "training sets" in the text
    (HERE / "output" / "paper_estgrid.json").write_text(json.dumps(R, indent=1) + "\n")
    lines = ["% Generated by experiments/paper_c/paper_estgrid.py; do not edit by hand.",
             "% Grids of the field estimates (Stage 4a, benchmark) and of the profile estimates (Stage 4b), from the sets as installed."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(M.items())]
    tmp = PAPER / "numbers_paper_estgrid.tex.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, PAPER / "numbers_paper_estgrid.tex")
    print("\n".join(lines))
    for s in SITES:
        print(s, json.dumps(S[s]))
    print(json.dumps(R["modes"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
