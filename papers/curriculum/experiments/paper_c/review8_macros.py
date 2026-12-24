#!/usr/bin/env python3
"""Review 8 macros (22 Nov 2026): solver-grid convergence (prefix rvg) and potential against in situ temperature
(prefix rvt). Reads output/review8_grid.json (review8_grid.py) and output/review8_ptemp.json (review8_ptemp.py);
writes <manuscript>/numbers_paper_review8_grid.tex and numbers_paper_review8_ptemp.tex. Every macro is recomputed
from the JSON and asserted against the written string."""
import paths  # noqa: E402  (every location; see paths.py)
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = paths.PAPER
g = json.loads((HERE / "output" / "review8_grid.json").read_text())
t = json.loads((HERE / "output" / "review8_ptemp.json").read_text())

GROUPS = {"Deep": ["atl3", "ne_pacific"], "Grb": ["grand_banks"], "Cel": ["celtic_sea"], "Nse": ["north_sea"]}
SITES = ["atl3", "ne_pacific", "grand_banks", "celtic_sea", "north_sea"]
assert sorted(g) == sorted(SITES), sorted(g)


def tr(sites):
    return [x for s in sites for x in g[s]["transects"]]


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def fm(x):  # grid step in metres
    return f"{x:.2f}".rstrip("0").rstrip(".") if x >= 1 else f"{x:.2f}"


m, src = {}, {}


def put(k, v, s):
    m[k] = v
    src[k] = s


ALL = tr(SITES)
put("rvgNSites", str(len(SITES)), "sites in review8_grid.json")
put("rvgNTransects", str(len(ALL)), "transects over all sites")
lim = {g[s]["limit_db"] for s in SITES}
assert lim == {90.0}
put("rvgLimitDb", "90", "limit_db = source level - noise - threshold, read from the environment config")
put("rvgMarginDb", "20", "margin_db: evaluation cells below limit + margin in the reference")
put("rvgTolDb", "0.5", "review8_grid.TOL_DB, successive-refinement stop")
for gname, ss in GROUPS.items():
    T = tr(ss)
    L0 = [x["comparisons"]["level0_vs_ref"] for x in T]
    L1 = [x["comparisons"]["level1_vs_ref"] for x in T]
    put(f"rvg{gname}TrainDzM", fm(T[0]["training_dz_m"]), "training depth step (simulator rule)")
    put(f"rvg{gname}TrainDrM", fm(T[0]["training_dr_m"]), "training range step (simulator rule)")
    assert len({(x["training_dz_m"], x["training_dr_m"]) for x in T}) == 1
    put(f"rvg{gname}NTransects", str(len(T)), "transects in the group")
    put(f"rvg{gname}TrainRmsMin", f1(min(c["rms_db"] for c in L0)), "level0_vs_ref rms_db, min over transects")
    put(f"rvg{gname}TrainRmsMax", f1(max(c["rms_db"] for c in L0)), "level0_vs_ref rms_db, max over transects")
    put(f"rvg{gname}TrainMedMax", f1(max(c["median_abs_db"] for c in L0)), "level0_vs_ref median_abs_db, max")
    put(f"rvg{gname}TrainFlipMin", f1(min(c["detect_differs_pct"] for c in L0)), "level0_vs_ref detect_differs_pct, min")
    put(f"rvg{gname}TrainFlipMax", f1(max(c["detect_differs_pct"] for c in L0)), "level0_vs_ref detect_differs_pct, max")
    put(f"rvg{gname}HalfRmsMax", f1(max(c["rms_db"] for c in L1)), "level1_vs_ref rms_db (both steps halved), max")
    put(f"rvg{gname}HalfFlipMax", f1(max(c["detect_differs_pct"] for c in L1)), "level1_vs_ref detect_differs_pct, max")
    put(f"rvg{gname}LastChangeMax", f2(max(x["chain"][-1]["rms_change_db"] for x in T)), "last successive change, max")
    fine = min(T, key=lambda x: x["ref_dz_m"])
    coarse = max(T, key=lambda x: x["ref_dz_m"])
    put(f"rvg{gname}RefDzFineM", fm(fine["ref_dz_m"]), "finest reference depth step in the group")
    put(f"rvg{gname}RefDrFineM", fm(fine["ref_dr_m"]), "finest reference range step in the group")
    put(f"rvg{gname}RefDzCoarseM", fm(coarse["ref_dz_m"]), "coarsest reference depth step in the group")
    put(f"rvg{gname}RefDrCoarseM", fm(coarse["ref_dr_m"]), "coarsest reference range step in the group")
    put(f"rvg{gname}NConverged", str(sum(x["converged"] for x in T)), "transects whose last change < 0.5 dB")
    for npp in (4, 6, 10):
        put(f"rvg{gname}Pade{ {4: 'Four', 6: 'Six', 10: 'Ten'}[npp]}Max",
            f2(max(x["pade"][f"np{npp}_vs_np8_training"]["rms_db"] for x in T)), f"np{npp} vs np8 on the training grid, rms max")
    put(f"rvg{gname}PadeTenRefMax", f2(max(x["pade"]["np10_vs_np8_ref"]["rms_db"] for x in T)), "np10 vs np8 on the reference grid, rms max")
    put(f"rvg{gname}MinCells", str(min(c["n_cells"] for c in L0)), "fewest evaluation cells on one transect")
# the Celtic Sea transect that did not converge
nc = [x for x in tr(["celtic_sea"]) if not x["converged"]]
assert len(nc) == 1 and nc[0]["name"] == "ri_corner"
put("rvgCelNotConvLastChange", f1(nc[0]["chain"][-1]["rms_change_db"]), "Celtic Sea range-independent transect, last change at the finest grid")
put("rvgCelNotConvDzM", fm(nc[0]["ref_dz_m"]), "its finest depth step (budget MAX_POINTS reached)")
put("rvgCelNotConvDrM", fm(nc[0]["ref_dr_m"]), "its finest range step")
assert sum(x["converged"] for x in ALL) == len(ALL) - 1

# potential temperature
pc = t["pool_convention_rms_m_s"]
assert pc["atl3"]["potential"] < 1e-6 and pc["atl3"]["insitu"] > 1.0
assert pc["celtic_sea"]["insitu"] < 1e-6 and pc["celtic_sea"]["potential"] > 0.01
an = t["field3d_anchor_rms_m_s"]
others = [v["median"] for k, v in an.items() if k != "atl3"]
put("rvtPoolInsituRms", f2(pc["atl3"]["insitu"]), "ATL3 pool vs Mackenzie(in situ T), rms over dates and depths (pool vs potential: 0.00)")
put("rvtAnchorAtl", f2(an["atl3"]["median"]), "ATL3 field3d anchor rms, median over dates")
put("rvtAnchorOthersMax", f"{max(others):.3f}", "field3d anchor rms median, max over the other eight sites")
dc = t["delta_c"]
put("rvtDcMax", f1(dc["max_m_s"]), "max over depth of the training-block mean of c(in situ) - c(potential)")
put("rvtDcMaxDepthM", f"{dc['depth_of_max_m']:.0f}", "depth of that maximum")
put("rvtDcAxis", f2(dc["at_axis_m_s"]), "at the sound channel axis (minimum of the training median)")
put("rvtAxisDepthM", f"{dc['axis_depth_m']:.0f}", "sound channel axis depth")
put("rvtDcSeabed", f1(dc["at_seabed_m_s"]), "at 4920 m, nearest grid level to the 4924 m flat seabed")
put("rvtDcThousand", f2(dc["at_1000_m_s"]), "at 1000 m")
put("rvtDcRms", f1(dc["rms_over_depth_to_seabed_m_s"]), "rms over depth to the seabed")
put("rvtDcDateSpread", f2(dc["spread_over_dates_max_m_s"]), "max over depth of the date-to-date range of the difference")
sig = dc["sigma_target_m_s"][0]
put("rvtSigmaTarget", f2(sig), "sigma_target of the ATL3 sets (attrs_json)")
put("rvtDcMaxOverSigma", f1(dc["max_m_s"] / sig), "max difference over sigma_target")
v = t["volume_sets"]
put("rvtExpDates", str(v["train"]["n_dates_expanded"]), "training dates whose field-estimate set was expanded with in situ analysis fields")
put("rvtNDates", str(v["train"]["n_dates"]), "training reference dates")
put("rvtExpMembersPct", f1(v["train"]["members_from_insitu_analysis_pct"]), "share of training-set members from the in situ analysis record (%)")
assert v["eval"]["n_dates_expanded"] == 0 and v["eval"]["members_from_insitu_analysis_pct"] == 0.0
pl = t["pl"]
rms = [x["rms_db"] for x in pl["transects"]]
fl = [x["detect_differs_pct"] for x in pl["transects"]]
md = [x["median_abs_db"] for x in pl["transects"]]
put("rvtNTransects", str(len(rms)), "ATL3 transects on the training grid")
put("rvtPlRmsMin", f1(min(rms)), "propagation loss difference rms, min over transects")
put("rvtPlRmsMax", f1(max(rms)), "propagation loss difference rms, max over transects")
put("rvtPlRmsAll", f1(pl["rms_all_db"]), "rms over all evaluation cells of the four transects")
put("rvtPlMedMax", f1(max(md)), "median |difference|, max over transects")
put("rvtFlipMin", f1(min(fl)), "share of cells where detection differs, min (%)")
put("rvtFlipMax", f1(max(fl)), "share of cells where detection differs, max (%)")
put("rvtFlipAll", f1(pl["detect_differs_all_pct"]), "over all evaluation cells (%)")

# assertions: recompute a sample independently
assert m["rvgDeepTrainRmsMax"] == f1(max(x["comparisons"]["level0_vs_ref"]["rms_db"] for s in ("atl3", "ne_pacific") for x in g[s]["transects"]))
assert abs(float(m["rvtPlRmsAll"]) - np.sqrt(sum(x["sum_sq"] for x in pl["transects"]) / sum(x["n_cells"] for x in pl["transects"]))) < 0.051
assert abs(float(m["rvtFlipAll"]) - 100 * sum(x["n_flip"] for x in pl["transects"]) / sum(x["n_cells"] for x in pl["transects"])) < 0.051

for fname, pre, srcf in (("numbers_paper_review8_grid.tex", "rvg", "output/review8_grid.json (review8_grid.py)"),
                         ("numbers_paper_review8_ptemp.tex", "rvt", "output/review8_ptemp.json (review8_ptemp.py)")):
    lines = [f"% Written by experiments/paper_c/review8_macros.py from {srcf}. Do not edit."]
    for k, val in m.items():
        if k.startswith(pre):
            lines.append(f"\\newcommand{{\\{k}}}{{{val}\\xspace}}  % {src[k]}")
    (P / fname).write_text("\n".join(lines) + "\n")
    back = (P / fname).read_text()
    for k, val in m.items():
        if k.startswith(pre):
            assert f"\\newcommand{{\\{k}}}{{{val}\\xspace}}" in back, k
    print(back)
