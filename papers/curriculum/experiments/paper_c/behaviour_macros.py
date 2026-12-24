#!/usr/bin/env python
"""Macros for the training-curve, behaviour, path and SSP-fit figures of Paper C (3 Nov 2026).

Reads the numbers files the figure scripts write next to their PDFs (figures/generated/pcv4_{learning,behaviour,paths,
ssp_fit}_numbers.json) and writes the manuscript's numbers_behaviour.tex. A file that is missing leaves its macros
as \\pending{} boxes, so the manuscript builds at every stage. No number in the text is typed by hand.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
import math
from pathlib import Path

PAPER = paths.PAPER
GEN = PAPER / "figures" / "generated"
OUT = PAPER / "numbers_behaviour.tex"


def load(name: str) -> dict | None:
    p = GEN / f"{name}_numbers.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(x) -> str:
    return "\\pending{?}" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.0f}"


def num(x, dp=0) -> str:
    return "\\pending{?}" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{dp}f}"


num_ = num


def main() -> None:
    m: dict[str, str] = {}
    learn = load("pcv4_learning")
    if learn:
        s = learn["stages"]
        for tag, w in (("S3", "Sthree"), ("C3", "Cthree"), ("C4lag", "Cfourlag"), ("C2", "Ctwo"), ("C1", "Cone")):
            m[f"pcvTrainCap{w}First"] = pct(s[tag]["train_capture_first"])
            m[f"pcvTrainCap{w}Last"] = pct(s[tag]["train_capture_last"])
            m[f"pcvTrainLen{w}First"] = num(s[tag]["train_length_first"])
            m[f"pcvTrainLen{w}Last"] = num(s[tag]["train_length_last"])
        b = s["Single-Stage"]
        m["pcvTrainCapBaseLast"] = pct(b["train_capture_last"])
        m["pcvTrainLenBaseLast"] = num(b["train_length_last"])
        rd = learn["range_dependent"]
        m["pcvTrainCapRDCurrOneM"] = pct(rd["curriculum_capture_1M"])
        m["pcvTrainCapRDCurrTwentyM"] = pct(rd["curriculum_capture_20M"])
        m["pcvTrainCapRDBaseOneM"] = pct(rd["baseline_capture_1M"])
        m["pcvTrainCapRDBaseTwentyM"] = pct(rd["baseline_capture_20M"])
        m["pcvTrainCapRDBaseMax"] = pct(rd["baseline_capture_max"])
    beh = load("pcv4_behaviour")
    if beh:
        a = beh["arrival"]
        for tag, w in (("S3", "Sthree"), ("C2", "Ctwo"), ("C3", "Cthree"), ("C4lag", "Cfourlag"), ("D18M", "DeighteenM")):
            for reg, rw in (("deep", "Deep"), ("shelf", "Shelf"), ("shallow", "Shallow")):
                m[f"pcvArrive{w}{rw}TwoHundred"] = pct(a[tag][reg]["captured_by_200"])
        dp = beh["directness_paired"]
        m["pcvPairedDeepN"] = str(dp["deep"]["n_paired"])
        m["pcvPairedShelfN"] = str(dp["shelf"]["n_paired"])
        m["pcvPairedShallowN"] = str(dp["shallow"]["n_paired"])
        meds = [v["median"] for k, v in dp["deep"].items() if isinstance(v, dict)]
        m["pcvDirectDeepMin"] = num(min(meds), 2)
        m["pcvDirectDeepMax"] = num(max(meds), 2)
        ov = beh["overlap_with_S3"]
        for tag, w in (("C1", "Cone"), ("C2", "Ctwo"), ("C3", "Cthree"), ("C4lag", "Cfourlag"), ("D18M", "DeighteenM")):
            for reg, rw in (("deep", "Deep"), ("shelf", "Shelf"), ("shallow", "Shallow")):
                m[f"pcvOverlap{w}{rw}"] = pct(ov[tag][reg]["share"])
                m[f"pcvCapN{w}{rw}"] = str(ov[tag][reg]["n_captured"])
        # share of each curriculum policy's deep-site captures that happen in the first half of the battery
        half = [a[t]["deep"]["captured_by_432"] / a[t]["deep"]["captured_by_end"] for t in ("S3", "C1", "C2", "C3", "C4lag")]
        m["pcvArriveHalfDeepRange"] = f"{100 * min(half):.0f} to {100 * max(half):.0f}"
    paths = load("pcv4_paths")
    if paths:
        m["pcvPathsAvailable"] = "1"
        rows = paths["rows"]
        assert paths["all_matched"] and all(r["matched_cell"] for r in rows)
        curr = ("S3", "C2", "C3", "C4lag")
        cap = [r for r in rows if r["outcome"] == "captured"]
        straight = [r for r in cap if r["path_over_straight"] <= 1.2]
        assert all(r["episode"] == 0 for r in straight)
        other = [r for r in cap if r["path_over_straight"] > 1.2]
        fail = [r for r in rows if r["policy"] in curr and r["outcome"] != "captured"]
        wall = [r for r in fail if r["frac_positions_within_250m_of_edge"] >= 0.5]
        circ = [r for r in fail if r["frac_positions_within_250m_of_edge"] < 0.5]
        assert {(r["policy"], r["site"]) for r in wall} == {("C3", "north_sea")}
        base = [r for r in rows if r["policy"] == "D18M"]
        assert not any(r["outcome"] == "captured" for r in base)
        short = [r for r in base if r["path_length_km"] < 200]
        long_ = [r for r in base if r["path_length_km"] >= 200]
        box_cells = {"atl3": 44 * 44, "celtic_sea": 43 * 45, "north_sea": 44 * 44}

        def rr(vals, dp=0):
            return f"{min(vals):.{dp}f} to {max(vals):.{dp}f}"
        m["pcvPathsN"] = str(len(rows))
        m["pcvPathsMatched"] = str(sum(r["matched_cell"] for r in rows))
        m["pcvPathsCapN"] = str(len(cap))
        m["pcvPathsStraightN"] = str(len(straight))
        m["pcvPathsStraightRange"] = rr([r["path_over_straight"] for r in straight], 2)
        m["pcvPathsEpZeroKm"] = f"{min(r['start_to_source_km'] for r in rows if r['episode'] == 0):.0f}"
        m["pcvPathsOtherCapRange"] = rr([r["path_over_straight"] for r in other], 0)
        m["pcvPathsCurrFailN"] = str(len(fail))
        m["pcvPathsCircuitN"] = str(len(circ))
        km = sorted(r["path_length_km"] for r in circ)
        m["pcvPathsCircuitKm"] = f"{10 * round(km[len(km) // 2] / 10):.0f}"  # median, to the nearest 10 km"
        m["pcvPathsCircuitEdgeMax"] = f"{100 * max(r['frac_positions_within_250m_of_edge'] for r in circ):.0f}"
        m["pcvPathsCircuitCellsPctRange"] = rr([100 * r["cells_1km_visited"] / box_cells[r["site"]] for r in circ])
        m["pcvPathsCircuitClosestRange"] = rr([r["closest_approach_km"] for r in circ], 1)
        m["pcvPathsWallN"] = str(len(wall))
        m["pcvPathsWallEdgeRange"] = rr([100 * r["frac_positions_within_250m_of_edge"] for r in wall])
        m["pcvPathsWallKmRange"] = rr([r["path_length_km"] for r in wall])
        m["pcvPathsBaseN"] = str(len(base))
        m["pcvPathsBaseEdgeRange"] = rr([100 * r["frac_positions_within_250m_of_edge"] for r in base])
        m["pcvPathsBaseShortN"] = str(len(short))
        m["pcvPathsBaseShortKmRange"] = rr([r["path_length_km"] for r in short])
        m["pcvPathsBaseLongKmRange"] = rr([r["path_length_km"] for r in long_])
    fit = load("pcv4_ssp_fit")
    if fit:
        m["pcvSspFitAvailable"] = "1"
        S = fit["sites"]
        word = {"atl3": "Atl", "ne_pacific": "Nep", "indian_ocean": "Ind", "celtic_sea": "Cel", "grand_banks": "Grb",
                "nw_australia": "Nwa", "north_sea": "Nsea", "yellow_sea": "Ysea", "persian_gulf": "Pgulf"}
        reg = {"deep": ["atl3", "ne_pacific", "indian_ocean"], "shelf": ["celtic_sea", "grand_banks", "nw_australia"],
               "shallow": ["north_sea", "yellow_sea", "persian_gulf"]}

        def ratio(site, model):
            return S[site]["models"][model]["std_over_sigma_target"]

        def rng(vals, dp=2):
            return f"{min(vals):.{dp}f} to {max(vals):.{dp}f}"
        for site, w in word.items():
            for model, mw in (("selected", "Sel"), ("latency", "Lat"), ("random", "Rnd")):
                m[f"pcvFit{mw}{w}"] = num(ratio(site, model), 2)
        within = [s for s in word if abs(ratio(s, "selected") - 1) <= 0.10]
        m["pcvFitWithinTenN"] = str(len(within))
        m["pcvFitSelGrbPct"] = f"{100 * (ratio('grand_banks', 'selected') - 1):.0f}"
        for r, rw in (("deep", "Deep"), ("shelf", "Shelf"), ("shallow", "Shallow")):
            m[f"pcvFitSel{rw}Range"] = rng([ratio(s, "selected") for s in reg[r]])
            m[f"pcvFitLat{rw}Range"] = rng([ratio(s, "latency") for s in reg[r]])
            m[f"pcvFitRnd{rw}Range"] = rng([ratio(s, "random") for s in reg[r]])
        kd = [S[s]["models"]["selected"]["excess_kurtosis"] for s in reg["deep"]]
        ks = [S[s]["models"]["selected"]["excess_kurtosis"] for s in reg["shelf"] + reg["shallow"]]
        m["pcvFitKurtDeepRange"] = rng(kd, 0)
        m["pcvFitKurtShelfShallowMax"] = num(max(ks), 1)
        ld = [S[s]["models"]["selected"]["l1_to_target"] for s in reg["deep"]]
        ls = [S[s]["models"]["selected"]["l1_to_target"] for s in reg["shelf"] + reg["shallow"]]
        m["pcvFitLoneDeepRange"] = rng(ld)
        m["pcvFitLoneShelfShallowRange"] = rng(ls)
        lev = [S[s]["wet_levels"] for s in reg["deep"]]
        m["pcvFitDeepLevelsRange"] = f"{min(lev)} to {max(lev)}"
        m["pcvFitNTruths"] = str(S["atl3"]["n_truths"])
    # ── how episodes end (output/typology_numbers.json, typology_numbers.py) ──
    OUTDIR = Path(__file__).resolve().parent / "output"
    ty = json.loads((OUTDIR / "typology_numbers.json").read_text()) if (OUTDIR / "typology_numbers.json").exists() else None
    if ty:
        bm = ty["benchmark"]
        learned = ["S3", "C1", "C2", "C3", "C4lag", "C2single", "C4true", "C4clim"]

        def share(tag, g, k):
            return 100 * bm[tag][g][k]

        def det(tag, g):
            v = bm[tag][g]["contact_failures_median_detected_fraction"]
            return 100 * v if v is not None else float("nan")
        m["pcvTypoDeepNoContactMax"] = f"{max(share(t, 'deep', 'share_fail_no_contact') for t in learned):.0f}"
        m["pcvTypoDeepDetRange"] = f"{min(det(t, 'deep') for t in learned):.0f} to {max(det(t, 'deep') for t in learned):.0f}"
        m["pcvTypoCfourlagDeepDet"] = f"{det('C4lag', 'deep'):.0f}"
        m["pcvTypoCfourlagShelfDet"] = f"{det('C4lag', 'shelf'):.0f}"
        m["pcvTypoShallowNoContactRange"] = (f"{min(share(t, 'shallow', 'share_fail_no_contact') for t in learned):.0f} to "
                                            f"{max(share(t, 'shallow', 'share_fail_no_contact') for t in learned):.0f}")
        m["pcvTypoShelfNoContactRange"] = (f"{min(share(t, 'shelf', 'share_fail_no_contact') for t in learned):.0f} to "
                                          f"{max(share(t, 'shelf', 'share_fail_no_contact') for t in learned):.0f}")
        m["pcvTypoShelfContactRange"] = (f"{min(share(t, 'shelf', 'share_fail_contact') for t in learned):.0f} to "
                                        f"{max(share(t, 'shelf', 'share_fail_contact') for t in learned):.0f}")
        m["pcvTypoCfourlagShallowNoContact"] = f"{share('C4lag', 'shallow', 'share_fail_no_contact'):.0f}"
        m["pcvTypoBaseDeepContact"] = f"{share('D18M', 'deep', 'share_fail_contact'):.0f}"
        m["pcvTypoBaseDeepDet"] = f"{det('D18M', 'deep'):.0f}"
        m["pcvTypoBaseShallowNoContact"] = f"{share('D18M', 'shallow', 'share_fail_no_contact'):.0f}"
        tr = ty.get("tracks") or {}
        for tag, w in (("C4lag", "Cfourlag"), ("D18M", "DeighteenM"), ("C2", "Ctwo"), ("C3", "Cthree"), ("S3", "Sthree")):
            s = (tr.get("summary") or {}).get(tag, {}).get("all")
            if s:
                fails = s["n"] - s["captured"]
                m[f"pcvTrk{w}N"] = str(s["n"])
                m[f"pcvTrk{w}Fail"] = str(fails)
                m[f"pcvTrk{w}Edge"] = str(s["edge"])
                m[f"pcvTrk{w}Interior"] = str(s["interior"])
                m[f"pcvTrk{w}InteriorContact"] = str(s["interior_contact"])
    # how the estimate-age deviation grows (figures/generated/pcv4_mismatch_summary_numbers.json)
    ms = load("pcv4_mismatch_summary")
    if ms:
        sat = ms["panel_a"]["saturation_check_not_plotted"]["per_regime"]
        ss = sat["shelf"]["peak_over_46_60_range"] + sat["shallow"]["peak_over_46_60_range"]
        sy = sat["shelf"]["331_365_over_peak_range"] + sat["shallow"]["331_365_over_peak_range"]
        m["pcvSatShelfShallowPeakRange"] = f"{min(ss):.1f} to {max(ss):.1f}"
        m["pcvSatShelfShallowYearRange"] = f"{min(sy):.2f} to {max(sy):.2f}"
        dp = sat["deep"]["peak_over_46_60_range"]
        m["pcvSatDeepPeakPctRange"] = f"{100 * (min(dp) - 1):.0f} to {100 * (max(dp) - 1):.0f}"
        m["pcvSatAtlRatioRand"] = f"{ms['panel_a']['per_site']['atl3']['ratio_31_90_over_random']:.2f}"
        # the yearly cycle of (a): the deviation at one, two and three years over the half-year age before each
        yc = ms.get("panel_a_year_cycle")
        if yc:
            d, ss = yc["range"]["deep"], yc["range"]["shelf_shallow"]
            m["pcvYearDipDeepRange"] = f"{100 * d[0]:.0f} to {100 * d[1]:.0f}"
            m["pcvYearDipShelfShallowRange"] = f"{100 * ss[0]:.0f} to {100 * ss[1]:.0f}"
    # propagation along one radial per regime (figures/generated/pcv4_sites_pl_numbers.json, fig_pcv4_sites_pl.py)
    sp = load("pcv4_sites_pl")
    if sp:
        S2 = sp["sites"]
        for site, w in (("atl3", "Atl"), ("celtic_sea", "Cel"), ("north_sea", "Nsea")):
            v = S2[site]
            pl = v["platform_line"]["within_0_44km"]
            m[f"pcvSl{w}DetKm"] = num(pl["last_detectable_range_km"], 1)
            m[f"pcvSl{w}LineDetPct"] = pct(pl["detectable_fraction"])
            m[f"pcvSl{w}CellsPct"] = pct(v["field"]["detectable_fraction_of_water_cells_0_44km"])
            m[f"pcvSl{w}SrcDepth"] = num(v["source"]["depth_m"], 0)
            m[f"pcvSl{w}Date"] = v["profile"]["date"]
        segs = S2["atl3"]["platform_line"]["whole_radial"]["detectable_segments_km"]
        m["pcvSlAtlReturnKm"] = num(segs[1][0], 1) if len(segs) > 1 else "\\pending{?}"
        m["pcvSlAtlCminDepth"] = num(S2["atl3"]["sound_speed"]["c_min_depth_m"], 0)
        m["pcvSlPlStar"] = num(sp["pl_star_db"], 0)
    # discount arithmetic of the reward (gamma 0.95, capture bonus 1000)
    m["pcvGammaFiftyBonus"] = f"{1000 * 0.95 ** 50:.0f}"
    m["pcvGammaHundredBonus"] = f"{1000 * 0.95 ** 100:.1f}"
    # Single-Stage Baseline throughput and what a MARLIN full budget would cost at it
    pnum = json.loads((OUTDIR / "pcv4_numbers.json").read_text())
    dr = pnum["direct"]["44"]
    m["pcvDirectTwoHundredMDays"] = f"{2e8 / dr['rate_steps_per_s'] / 86400:.0f}"
    # the stopped replication of this programme (seeds 42 and 45 reached the Multi-Site Flat stage)
    for seed, sw in ((42, "Sfortytwo"), (45, "Sfortyfive")):
        for g, gw in (("all", "All"), ("deep", "Deep"), ("heldout", "Heldout")):
            p = [x for x in pnum["pooled"] if x["seed"] == seed and x["tag"] == "C2" and x["group"] == g and x["complete"]]
            if p:
                m[f"pcvRepCtwo{gw}{sw}"] = pct(p[0]["p"])
        st = [x for x in pnum["stages"] if x["seed"] == seed and x["tag"] == "C2"]
        if st:
            m[f"pcvRepCtwoGate{sw}"] = pct(st[0]["gate_final_success"])
            m[f"pcvRepCtwoCap{sw}"] = f"{st[0]['cap_timesteps'] / 1e6:.0f}M"
            m[f"pcvRepCtwoPromoted{sw}"] = "passed" if st[0]["promoted"] else "not passed"
    # ── classical search patterns on the benchmark (output/baselines_numbers.json, baseline_numbers.py) ──
    bp = OUTDIR / "baselines_numbers.json"
    bn = json.loads(bp.read_text()) if bp.exists() else None
    if bn:
        words = {"lawnmower": "Lawn", "spiral": "Spiral", "expanding_square": "Square", "crw": "Crw", "random": "Rand",
                 "lawnmower_gradient": "LawnGrad"}
        for bid, w in words.items():
            rec = bn["baselines"].get(bid)
            if not rec or not rec.get("complete"):
                continue
            for g, gw in (("all", "All"), ("deep", "Deep"), ("shelf", "Shelf"), ("shallow", "Shallow"),
                          ("training", "Training"), ("heldout", "Heldout")):
                gr = rec["groups"][g]
                m[f"pcvBase{w}{gw}"] = pct(gr["p"])
            ga = rec["groups"]["all"]
            m[f"pcvBase{w}MeanSteps"] = num_(ga["mean_steps_success"])
            m[f"pcvBase{w}MedianSteps"] = num_(ga["median_steps_success"])
            m[f"pcvBase{w}ByTwoHundredDeep"] = pct(rec["groups"]["deep"]["captured_by_200"])
            m[f"pcvBase{w}ByTwoHundredAll"] = pct(rec["groups"]["all"]["captured_by_200"])
            m[f"pcvBase{w}MeanAllSteps"] = num_(ga["mean_steps_all"])
            for t, tw in (("C4lag", "Cfourlag"), ("C2", "Ctwo"), ("S3", "Sthree")):
                v = rec["vs"][t]["all"]
                m[f"pcvBase{w}Minus{tw}"] = f"{100 * v['diff']:+.1f}"
                m[f"pcvBase{w}Minus{tw}P"] = ("$p<10^{-4}$" if v["mcnemar_p"] < 1e-4 else f"$p={v['mcnemar_p']:.2g}$")
        for t, tw in (("C4lag", "Cfourlag"), ("C2", "Ctwo"), ("S3", "Sthree"), ("D18M", "DeighteenM")):
            pa = bn["policies"][t]["all"]
            m[f"pcvPol{tw}MeanSteps"] = num_(pa["mean_steps_success"])
            m[f"pcvPol{tw}MedianSteps"] = num_(pa["median_steps_success"])
            m[f"pcvPol{tw}ByTwoHundredDeep"] = pct(bn["policies"][t]["deep"]["captured_by_200"])
            m[f"pcvPol{tw}ByTwoHundredAll"] = pct(pa["captured_by_200"])
            m[f"pcvPol{tw}MeanAllSteps"] = num_(pa["mean_steps_all"])
    lines = ["% Generated by experiments/paper_c/behaviour_macros.py from figures/generated/pcv4_*_numbers.json. Do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(m)} macros)")


if __name__ == "__main__":
    main()
