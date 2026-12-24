#!/usr/bin/env python3
"""Macros for the revised programme (prog2 pilot runs, cluster throughput, chapter-6 validation), 4 Nov 2026.

Writes the paper's numbers_prog3.tex and output/prog3_numbers.json. Every macro is computed here from:

* the prog2 runs on the cluster (3-4 Nov 2026, 143-value observation, original reward), copied by
  hex/hex_sync_loop.sh: <LIVE_RECORD>/<node>/results_prog2/<exp>/seed_<s>/stage_<i>_<name>/
  (rollout_history.csv for throughput, eval_history.csv and stage_state.json for gate results);
* the exact chapter-6 selection at the nine sites (worktree ch6-ssp, experiments/paper_c/output/ch6_validation.json,
  K = 200, alpha = 1.5, written by validate_ch6.py);
* the chapter's own validation box (31 N, 44 W), quoted from the chapter and reproduced index for index by
  tests/spec/test_ch6_selection.py::test_golden_chapter_validation in the same worktree.

Throughput is per training run (8 environment workers, 4096 steps each, evaluation time included) on nodes shared
with other runs, from consecutive rollout-log rows (gaps over an hour, e.g. restarts, excluded).

Usage: python3 experiments/paper_c/prog3_macros.py [--paper <dir>]
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T7 = paths.LIVE_RECORD
CH6 = paths.CH6_BUILD / "experiments" / "paper_c" / "output" / "ch6_validation.json"
#: The corrected construction (4 Nov 2026): standardised mismatch u = dc / sigma_c(z), RMS pre-filter at 2.5, tail bins,
#: no extension, second-moment polish (validate_ch6.py --variant corrected).
CH6_CORR = CH6.with_name("ch6_validation_timeonly_my.json")
#: the time-only selected sets (build_ch6_selected.py --variant timeonly_my), as installed for training
SETS = paths.CACHE
PAPER = paths.PAPER
REGIMES = {"deep": ["atl3", "ne_pacific", "indian_ocean"], "shelf": ["celtic_sea", "grand_banks", "nw_australia"],
           "shallow": ["north_sea", "yellow_sea", "persian_gulf"]}
# The chapter's validation box: random -> selected pooled std (m/s) on its two reference dates, sigma_target 1.3375.
GOLDEN = {"sigma": 1.3375, "randone": 6.15, "selone": 1.37, "randtwo": 4.50, "seltwo": 1.33}


def rate(stage_dir: str) -> tuple[float, float, float] | None:
    f = os.path.join(stage_dir, "rollout_history.csv")
    if not os.path.exists(f):
        return None
    rows = [(float(r["wall_time_s"]), int(float(r["global_step"]))) for r in csv.DictReader(open(f))]
    ds = dt = 0.0
    for (t0, s0), (t1, s1) in zip(rows, rows[1:]):
        if t1 > t0 and s1 > s0 and t1 - t0 < 3600:
            ds += s1 - s0
            dt += t1 - t0
    return (ds / dt, ds, dt) if dt > 600 else None


def evals(stage_dir: str) -> list[dict]:
    f = os.path.join(stage_dir, "eval_history.csv")
    return list(csv.DictReader(open(f))) if os.path.exists(f) else []


def stage_dirs(exp: str, stage_glob: str) -> list[tuple[str, int, str]]:
    out = []
    for p in sorted(glob.glob(str(T7 / "*" / "results_prog2" / exp / "seed_*" / stage_glob))):
        parts = Path(p).parts
        out.append((parts[-5], int(parts[-2].split("_")[1]), p))
    return out


def fmt_int(x: float, step: int = 10) -> str:
    return f"{int(round(x / step) * step):,}".replace(",", "{,}")


def rng(lo: float, hi: float, f) -> str:
    a, b = f(lo), f(hi)
    return a if a == b else f"{a}--{b}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=str(PAPER))
    args = ap.parse_args()
    M: dict[str, str] = {}
    J: dict = {}

    # ── throughput ────────────────────────────────────────────────────
    kinds = {"sph": ("prog2_e0[bc]", "stage_*_S[123]_*"), "rione": ("prog2_e0[abc]", "stage_*_P1_atl3_ri_true"),
             "rinine": ("prog2_e1b", "stage_*_P2_ninesite_ri_true"), "rd": ("prog2_e2c", "stage_*_P3_ninesite_rd_true")}
    J["throughput"] = {}
    for k, (eg, sg) in kinds.items():
        rows = []
        for exp_dir in sorted(glob.glob(str(T7 / "*" / "results_prog2" / eg))):
            for p in sorted(glob.glob(os.path.join(exp_dir, "seed_*", sg))):
                r = rate(p)
                if r:
                    rows.append({"node": Path(p).parts[-5], "run": "/".join(Path(p).parts[-3:]), "steps_per_s": r[0],
                                 "steps": r[1], "hours": r[2] / 3600})
        J["throughput"][k] = rows
    def node_rates(k, nodes):
        return [r["steps_per_s"] for r in J["throughput"][k] if r["node"] in nodes]
    sd = ("shine", "death")
    name = {"sph": "Sph", "rione": "RIone", "rinine": "RInine", "rd": "RD"}
    for k in kinds:
        v = node_rates(k, sd)
        M[f"pgRate{name[k]}Range"] = rng(min(v), max(v), fmt_int)
        dib = node_rates(k, ("dibbler",))
        if dib:
            M[f"pgRate{name[k]}Dibbler"] = rng(min(dib), max(dib), fmt_int if min(dib) > 100 else (lambda x: f"{x:.0f}"))
    med = {k: statistics.median(node_rates(k, sd)) for k in kinds}
    M["pgRDSlowdown"] = f"{med['rinine'] / med['rd']:.0f}"
    M["pgSphOverRIPct"] = f"{(med['sph'] / med['rinine'] - 1) * 100:.0f}"
    rd = node_rates("rd", sd)
    M["pgRDTenMHoursRange"] = rng(1e7 / max(rd) / 3600, 1e7 / min(rd) / 3600, lambda x: f"{x:.0f}")
    M["pgRDThirtyMDaysRange"] = rng(3e7 / max(rd) / 86400, 3e7 / min(rd) / 86400, lambda x: f"{x:.1f}")
    M["pgRDTwoHundredMDaysRange"] = rng(2e8 / max(rd) / 86400, 2e8 / min(rd) / 86400, lambda x: f"{x:.0f}")
    rin = node_rates("rinine", sd)
    M["pgRInineTwoHundredMHoursRange"] = rng(2e8 / max(rin) / 3600, 2e8 / min(rin) / 3600, lambda x: f"{x:.0f}")
    # The square the battery can sweep with a lawnmower: 864 nominal steps of 500 m at a track spacing of twice the
    # 3 km capture radius (the pilot's lawnmower spacing is at most that), side = sqrt(track length x spacing).
    import math
    M["pgSweepSideKm"] = f"{round(math.sqrt(864 * 0.5 * 6.0) / 5) * 5:.0f}"
    rdd = node_rates("rd", ("dibbler",))
    M["pgRDThirtyMDaysDibbler"] = f"{3e7 / statistics.median(rdd) / 86400:.0f}"

    # ── prog2 pilot results (original reward, 143-value observation) ──
    def summarise(exp: str, sg: str) -> list[dict]:
        out = []
        for node, seed, p in stage_dirs(exp, sg):
            e = evals(p)
            st = json.load(open(os.path.join(p, "stage_state.json"))) if os.path.exists(os.path.join(p, "stage_state.json")) else {}
            if not e:
                continue
            succ = [float(x["success_rate"]) for x in e]
            prom = [int(float(x["stage_step"])) for x in e if x.get("promoted") == "True"]
            out.append({"node": node, "seed": seed, "evals": len(e), "last_step": int(float(e[-1]["stage_step"])),
                        "final": succ[-1], "best": max(succ), "first": succ[0], "first_step": int(float(e[0]["stage_step"])),
                        "promoted_step": prom[0] if prom else None, "completed": st.get("completed")})
        return out
    J["pilot"] = {
        "e0a": summarise("prog2_e0a", "stage_0_P1_atl3_ri_true"),
        "e0b_s3": summarise("prog2_e0b", "stage_0_S3_random_random"),
        "e0b_p1": summarise("prog2_e0b", "stage_1_P1_atl3_ri_true"),
        "e0c_s1": summarise("prog2_e0c", "stage_0_S1_fixed_fixed"),
        "e0c_s2": summarise("prog2_e0c", "stage_1_S2_fixed_random"),
        "e1b": summarise("prog2_e1b", "stage_0_P2_ninesite_ri_true"),
        "e2c": summarise("prog2_e2c", "stage_0_P3_ninesite_rd_true"),
    }
    P = J["pilot"]
    pct = lambda x: f"{100 * x:.0f}"
    mst = lambda x: f"{x / 1e6:.0f}"
    mst1 = lambda x: f"{x / 1e6:.1f}"
    for key, tag in (("e0a", "EzeroA"), ("e1b", "EoneB"), ("e2c", "EtwoC")):
        rows = P[key]
        M[f"pg{tag}N"] = str(len(rows))
        M[f"pg{tag}StepsRange"] = rng(min(r["last_step"] for r in rows), max(r["last_step"] for r in rows), mst1 if key == "e2c" else mst)
        M[f"pg{tag}BestRange"] = rng(min(r["best"] for r in rows), max(r["best"] for r in rows), pct)
        M[f"pg{tag}FinalRange"] = rng(min(r["final"] for r in rows), max(r["final"] for r in rows), pct)
        M[f"pg{tag}Promoted"] = str(sum(r["promoted_step"] is not None for r in rows))
    passed = [r for r in P["e0b_s3"] if r["promoted_step"]]
    notp = [r for r in P["e0b_s3"] if not r["promoted_step"]]
    M["pgEzeroBN"] = str(len(P["e0b_s3"]))
    M["pgEzeroBPassedN"] = str(len(passed))
    if passed:
        M["pgEzeroBGateSteps"] = rng(min(r["promoted_step"] for r in passed), max(r["promoted_step"] for r in passed), mst1)
    if notp:
        M["pgEzeroBNotPassedStepsRange"] = rng(min(r["last_step"] for r in notp), max(r["last_step"] for r in notp), mst)
        M["pgEzeroBNotPassedBestRange"] = rng(min(r["best"] for r in notp), max(r["best"] for r in notp), pct)
    if P["e0b_p1"]:
        r = P["e0b_p1"][0]
        M["pgEzeroBJumpstart"] = pct(r["first"])
        M["pgEzeroBJumpstartSteps"] = mst(r["first_step"])
        M["pgEzeroBJumpstartSeed"] = str(r["seed"])
    if P["e0c_s1"]:
        M["pgEzeroCSoneGateSteps"] = mst1(P["e0c_s1"][0]["promoted_step"] or P["e0c_s1"][0]["last_step"])
    if P["e0c_s2"]:
        r = P["e0c_s2"][0]
        M["pgEzeroCStwoBest"] = pct(r["best"])
        M["pgEzeroCStwoFinal"] = pct(r["final"])
        M["pgEzeroCStwoCap"] = mst(r["last_step"])
        M["pgEzeroCSeed"] = str(r["seed"])

    # ── chapter-6 selection at the nine sites (exact chapter, K = 200) ──
    if CH6.exists():
        V = json.load(open(CH6))["sites"]
        J["ch6"] = {}
        for reg, sites in REGIMES.items():
            per = [V[s]["train"]["per_set"]["std_over_sigma"]["median"] for s in sites]
            acr = [V[s]["train"]["across_sets"]["std_over_sigma"] for s in sites]
            win = [V[s]["train"]["per_set"]["within_3pct_share"] for s in sites]
            rnd = [V[s]["train"]["per_set"]["random_std_over_sigma_median"] for s in sites]
            sig = [V[s]["train"]["sigma_target_m_s"] for s in sites]
            J["ch6"][reg] = {"per_set_median": per, "across": acr, "within_3pct_share": win, "random": rnd, "sigma": sig}
            R = reg.capitalize()
            M[f"pgChPerSet{R}Range"] = rng(min(per), max(per), lambda x: f"{x:.2f}")
            M[f"pgChAcross{R}Range"] = rng(min(acr), max(acr), lambda x: f"{x:.2f}")
            M[f"pgChWithin{R}Range"] = rng(min(win), max(win), pct)
            M[f"pgChRandom{R}Range"] = rng(min(rnd), max(rnd), lambda x: f"{x:.1f}")
            M[f"pgChSigma{R}Range"] = rng(min(sig), max(sig), lambda x: f"{x:.2f}")
            if reg == "deep":  # ATL3's own value, quoted against its latency deviation (Section VI-B)
                M["pgChSigmaAtl"] = f"{V['atl3']['train']['sigma_target_m_s']:.2f}"
            inr = [V[s_]["train"]["across_sets"]["in_range_std_over_sigma"] for s_ in sites]
            oor = [V[s_]["train"]["across_sets"]["out_of_range_share"] for s_ in sites]
            p90 = [V[s_]["train"]["per_set"]["std_over_sigma"]["p90"] for s_ in sites]
            M[f"pgChInRange{R}Range"] = rng(min(inr), max(inr), lambda x: f"{x:.2f}")
            M[f"pgChBeyond{R}Range"] = rng(min(oor), max(oor), lambda x: f"{100 * x:.1f}")
            M[f"pgChPninety{R}Range"] = rng(min(p90), max(p90), lambda x: f"{x:.2f}")
            thick = [V[s_]["train"]["per_set"]["thickness_weighted_std_over_sigma_median"] for s_ in sites]
            grid = [V[s_]["train"]["per_set"]["sim_grid_wet_std_over_sigma_median"] for s_ in sites]
            acr_eval = [V[s_]["eval"]["across_sets"]["std_over_sigma"] for s_ in sites]
            M[f"pgChThick{R}Range"] = rng(min(thick), max(thick), lambda x: f"{x:.2f}")
            M[f"pgChGrid{R}Range"] = rng(min(grid), max(grid), lambda x: f"{x:.2f}")
            M[f"pgChAcrossEval{R}Range"] = rng(min(acr_eval), max(acr_eval), lambda x: f"{x:.2f}")
        M["pgChReplacementN"] = str(sum(V[s_][b_]["fallbacks"]["replacement"] for s_ in V for b_ in V[s_]))
        allv = [V[s][b]["verdict"] for s in V for b in V[s]]
        M["pgChSitesPassN"] = str(sum(all(V[s][b]["verdict"] != "FAIL" for b in V[s]) for s in V))
        M["pgChSitesN"] = str(len(V))
        J["ch6"]["verdicts"] = allv
    # ── the corrected construction at the nine sites (K = 200; acceptance: per-set rms(u) within 3 % of 1) ──
    if CH6_CORR.exists():
        C = json.load(open(CH6_CORR))["sites"]
        J["ch6_corrected"] = {}
        U = lambda s_, b_: C[s_][b_]["standardised"]  # noqa: E731
        for reg, sites in REGIMES.items():
            R = reg.capitalize()
            win = [U(s_, "train")["within_3pct_share"] for s_ in sites]
            win_e = [U(s_, "eval")["within_3pct_share"] for s_ in sites]
            acr = [U(s_, "train")["across_sets_rms_u"] for s_ in sites]
            rnd = [U(s_, "train")["random_rms_u_median"] for s_ in sites]
            scal = [C[s_]["train"]["per_set"]["std_over_sigma"]["median"] for s_ in sites]
            up = [U(s_, "train")["bands"]["0-200"] for s_ in sites]
            J["ch6_corrected"][reg] = {"within_train": win, "within_eval": win_e, "across_rms_u": acr, "random_rms_u": rnd,
                                       "scalar_std_over_sigma": scal, "band_0_200": up}
            M[f"pgChCorrWithin{R}Range"] = rng(min(win), max(win), pct)
            M[f"pgChCorrWithinEval{R}Range"] = rng(min(win_e), max(win_e), pct)
            M[f"pgChCorrAcross{R}Range"] = rng(min(acr), max(acr), lambda x: f"{x:.2f}")
            M[f"pgChCorrRandom{R}Range"] = rng(min(rnd), max(rnd), lambda x: f"{x:.1f}")
            M[f"pgChCorrScalar{R}Range"] = rng(min(scal), max(scal), lambda x: f"{x:.2f}")
            M[f"pgChCorrUpper{R}Range"] = rng(min(up), max(up), lambda x: f"{x:.2f}")
        deep = REGIMES["deep"]
        mid = [U(s_, "train")["bands"]["200-1000"] for s_ in deep]
        low = [U(s_, "train")["bands"][">1000"] for s_ in deep]
        M["pgChCorrMidDeepRange"] = rng(min(mid), max(mid), lambda x: f"{x:.2f}")
        M["pgChCorrLowDeepRange"] = rng(min(low), max(low), lambda x: f"{x:.2f}")
        upe = [U(s_, "eval")["bands"]["0-200"] for s_ in deep]
        mide = [U(s_, "eval")["bands"]["200-1000"] for s_ in deep]
        lowe = [U(s_, "eval")["bands"][">1000"] for s_ in deep]
        M["pgChCorrUpperDeepEvalRange"] = rng(min(upe), max(upe), lambda x: f"{x:.2f}")
        M["pgChCorrMidDeepEvalRange"] = rng(min(mide), max(mide), lambda x: f"{x:.2f}")
        M["pgChCorrLowDeepEvalRange"] = rng(min(lowe), max(lowe), lambda x: f"{x:.2f}")
        sb = [U(s_, b_)["within_set_depth_bias_rms"]["median"] for s_ in C for b_ in C[s_]]
        pb = [U(s_, b_)["pooled_depth_bias_max_abs"] for s_ in C for b_ in C[s_]]
        M["pgChCorrSetBiasRange"] = rng(min(sb), max(sb), lambda x: f"{x:.2f}")
        M["pgChCorrPooledBiasMax"] = f"{max(pb):.2f}"
        J["ch6_corrected"]["depth_bias"] = {"within_set_median_rms": sb, "pooled_max_abs": pb}
        n_in = sum(U(s_, b_)["within_3pct"] for s_ in C for b_ in C[s_])
        n_all = sum(C[s_][b_]["n_truth"] for s_ in C for b_ in C[s_])
        M["pgChCorrSetsWithinN"], M["pgChCorrSetsN"] = str(n_in), str(n_all)
        M["pgChCorrSetsWithinPct"] = f"{100 * n_in / n_all:.1f}"
        M["pgChCorrBeyondMax"] = f"{100 * max(U(s_, b_)['beyond4_share'] for s_ in C for b_ in C[s_]):.2f}"
        M["pgChCorrPassN"] = str(sum(all(C[s_][b_]["verdict"] == "PASS" for b_ in C[s_]) for s_ in C))
        M["pgChCorrSitesN"] = str(len(C))
        M["pgChCorrReplacementN"] = str(sum(C[s_][b_]["fallbacks"]["replacement"] for s_ in C for b_ in C[s_]))
        worst = min(((U(s_, b_)["within_3pct_share"], s_, b_) for s_ in C for b_ in C[s_]))
        M["pgChCorrWorstWithin"] = pct(worst[0])
        J["ch6_corrected"]["worst"] = {"share": worst[0], "site": worst[1], "block": worst[2]}
        J["ch6_corrected"]["verdicts"] = {s_: {b_: C[s_][b_]["verdict"] for b_ in C[s_]} for s_ in C}
        # per-site validation table of the supplementary (table_ch6_corrected.tex, \\input by supplementary.tex)
        names = {"atl3": "ATL3", "ne_pacific": "North-east Pacific", "indian_ocean": "Central Indian Ocean",
                 "celtic_sea": "Celtic Sea", "grand_banks": "Grand Banks", "nw_australia": "North-west Australia",
                 "north_sea": "Southern North Sea", "yellow_sea": "Yellow Sea", "persian_gulf": "Persian Gulf"}
        f2 = lambda x: "--" if x is None else f"{x:.2f}"  # noqa: E731
        rows = []
        for reg, sites in REGIMES.items():
            for s_ in sites:
                for b_ in ("train", "eval"):
                    u = U(s_, b_)
                    bd = u["bands"]
                    rows.append(f"{names[s_]} & {'training' if b_ == 'train' else 'held out'} & {u['within_3pct']}/{C[s_][b_]['n_truth']} & "
                                f"{u['per_set_rms_u']['median']:.3f} & {u['per_set_rms_u']['max']:.2f} & {u['across_sets_rms_u']:.3f} & "
                                f"{100 * u['beyond4_share']:.2f} & {f2(bd.get('0-200'))} & {f2(bd.get('200-1000'))} & {f2(bd.get('>1000'))} & "
                                f"{u['random_rms_u_median']:.2f} \\\\")
        (Path(args.paper) / "table_ch6_corrected.tex").write_text(
            "% generated by experiments/paper_c/prog3_macros.py from ch6_validation_timeonly_my.json; do not edit\n" + "\n".join(rows) + "\n")
        # held-out blocks, the mean error and the sites with the lowest share of dates inside the margin
        acr_e = {s_: U(s_, "eval")["across_sets_rms_u"] for s_ in C}
        s_max = max(acr_e, key=acr_e.get)
        if s_max != "yellow_sea":
            raise SystemExit(f"the text names the Yellow Sea as the largest held-out RMS(u); it is now {s_max}")
        acr_t = max(U(s_, "train")["across_sets_rms_u"] for s_ in C)
        others = max(v for s_, v in acr_e.items() if s_ != s_max)
        if not (acr_e[s_max] > 1.03 and others <= 1.03 and acr_t <= 1.03):
            raise SystemExit(f"the text places only the Yellow Sea held-out block outside the 3 % margin: {acr_e}, training max {acr_t}")
        M["pgChCorrAcrossEvalMax"] = f"{acr_e[s_max]:.2f}"
        M["pgChCorrAcrossEvalOtherMax"] = f"{max(v for s_, v in acr_e.items() if s_ != s_max):.2f}"
        mu = [U(s_, b_)["across_sets_mean_u"] for s_ in C for b_ in C[s_]]
        if max(mu) >= 0:
            raise SystemExit("the text says the mean standardised error is negative in every block")
        M["pgChCorrMeanUMin"] = f"{-min(mu):.2f}"
        low2 = sorted({s_ for _, s_, _ in sorted((U(s_, b_)["within_3pct_share"], s_, b_) for s_ in C for b_ in C[s_])[:3]})
        if low2 != ["grand_banks", "yellow_sea"]:
            raise SystemExit(f"the text names the Yellow Sea and the Grand Banks as the lowest shares; they are now {low2}")
        rep = {(s_, b_): C[s_][b_]["fallbacks"]["replacement"] for s_ in C for b_ in C[s_] if C[s_][b_]["fallbacks"]["replacement"]}
        if {s_ for s_, _ in rep} - {"yellow_sea"}:
            raise SystemExit(f"the text places every selection with replacement at the Yellow Sea: {rep}")
        J["ch6_corrected"]["across_eval"] = acr_e
        J["ch6_corrected"]["mean_u"] = mu
    # ── age and season of the selected estimates (time-only sets: site-centre column, 1993 to 2025) ──
    sets = sorted(SETS.glob("*_ch6_selected_*_timeonly_my.npz"))
    if len(sets) == 18:
        import numpy as np
        age_med, age_max, season, bias = [], [], [], []
        for p in sets:
            z = np.load(p, allow_pickle=False)
            dt = z["sel_dt_days"].astype(float)  # candidate date minus reference date (days)
            if float(np.abs(z["sel_dx_km"]).max()) != 0.0:
                raise SystemExit(f"{p.name}: an estimate is not the site-centre column")
            age_med.append(float(np.median(-dt)) / 365.25)
            age_max.append(float((-dt).max()) / 365.25)
            cal = np.abs((dt + 365.25 / 2) % 365.25 - 365.25 / 2)  # days from the calendar day of the reference date
            season.append(float((cal <= 60).mean()))
            dev = z["cand_native"][z["sel"]] - z["truth_native"][:, None, :]
            u = dev / z["sigma_c_native"][None, None, :]
            m = np.nanmean(u.reshape(-1, u.shape[-1]), axis=0)
            k = int(np.nanargmax(np.abs(m)))
            bias.append((abs(float(m[k])), float(m[k]), float(z["depth_native"][k]), p.name))
        J["estimate_age"] = {"sets": [p.name for p in sets], "median_years": age_med, "max_years": age_max,
                             "share_within_60_calendar_days": season, "largest_depth_mean_u": bias}
        M["pgChAgeMedRange"] = rng(min(age_med), max(age_med), lambda x: f"{x:.0f}")
        M["pgChAgeMax"] = f"{max(age_max):.0f}"
        M["pgChSeasonPctRange"] = rng(min(season), max(season), lambda x: f"{100 * x:.0f}")
        M["pgChSeasonUniformPct"] = f"{100 * 120 / 365.25:.0f}"
        worst_b = max(bias)
        if not (worst_b[3].startswith("indian_ocean") and "_eval_" in worst_b[3] and worst_b[1] < 0):
            raise SystemExit(f"the text places the largest depth mean in the Central Indian Ocean held-out block: {worst_b}")
        M["pgChBiasMaxDepth"] = fmt_int(worst_b[2], 100)
    # ── rise of the upper 200 m sound speed over the reanalysis record (build_ch6_timeseries.py): 2016-2025 against 1993-2002 ──
    series = sorted((CH6.parents[1] / "cache").glob("*_ch6_timeseries.npz"))
    if len(series) == 9:
        import numpy as np
        rise = {}
        for p in series:
            z = np.load(p, allow_pickle=False)
            yr = np.array([int(str(t)[:4]) for t in z["times"]])
            c = z["c"][:, 0, 0, :][:, z["depth"] < 200]
            rise[p.name.split("_ch6_")[0]] = float(np.nanmean(c[yr >= 2016]) - np.nanmean(c[yr <= 2002]))
        if min(rise.values()) <= 0:
            raise SystemExit(f"the text says the upper 200 m sound speed rose over the record at every site: {rise}")
        J["reanalysis_upper_200m_rise_m_s"] = rise
        M["pgChRiseUpperRange"] = rng(min(rise.values()), max(rise.values()), lambda x: f"{x:.1f}")
    # ── the origin figure (figures/fig_cur5_estimate_origin.py): the 200 estimates of one ATL3 held-out date ──
    orn = PAPER / "figures" / "generated" / "cur5_estimate_origin_numbers.json"
    if orn.exists():
        O = json.load(open(orn))
        J["estimate_origin"] = O
        M["pgOrSeasonN"] = str(O["within_60_calendar_days"])
        M["pgOrAgeMed"] = f"{O['age_years_median']:.0f}"
        M["pgOrYearsUsed"] = str(O["years_used"])
        M["pgOrCandidatesN"] = fmt_int(O["candidates_before_filter"], 1)
    # ── the forecast-error estimate figure (figures/fig_pcv4_ssp_sampling.py): ATL3 field change of a typical member ──
    ssn = PAPER / "figures" / "generated" / "pcv4_ssp_sampling_numbers.json"
    if ssn.exists():
        SS = json.load(open(ssn))
        J["ssp_sampling"] = SS
        # one loss change per setting: range-independent (one profile, flat seabed) and range-dependent (3-D field)
        for key, stem in (("ri", "Ri"), ("rd", "Rd")):
            M[f"pgSs{stem}DeltaSixPct"] = f"{100 * SS['delta_pl'][key]['share_gt6db']:.1f}"
            M[f"pgSs{stem}DeltaMedDb"] = f"{SS['delta_pl'][key]['median_abs_db']:.1f}"
    # ── the ATL3 search (output/hpo_atl3_summary.json, exported from the study journal when it was stopped) ──
    hs = HERE / "output" / "hpo_atl3_summary.json"
    if hs.exists():
        H = json.load(open(hs))
        J["hpo_atl3"] = H
        M["pgHpoStartedN"] = str(H["n_started"])
        M["pgHpoFinishedN"] = str(H["n_complete"] + H["n_pruned"])
        M["pgHpoCompleteN"] = str(H["n_complete"])
        M["pgHpoPrunedN"] = str(H["n_pruned"])
        M["pgHpoStoppedN"] = str(H["n_stopped_running"])
        M["pgHpoAtMaxN"] = str(H["n_at_max"])
        M["pgHpoMarlinPct"] = f"{100 * H['enqueued']['0']:.1f}"
        M["pgHpoMarlinNoDetPct"] = f"{100 * H['enqueued']['1']:.1f}"
        M["pgHpoMarlinNoDetGammaPct"] = f"{100 * H['enqueued']['2']:.1f}"
        if "enqueued_states" in H:
            M["pgHpoMarlinNoDetPrunedM"] = f"{H['enqueued_states']['1']['steps'] / 1e6:.0f}"
    # ── the selected configuration (hex/reeval_select.py, written only when all 25 re-evaluation runs have finished):
    #    Table I's "Selected" column; a red pending box until then ──
    sel_f, top_f = HERE / "hex" / "reeval_specs" / "reeval_selection.json", HERE / "hex" / "reeval_specs" / "top5_params.json"
    sel = json.load(open(sel_f)) if sel_f.exists() else None
    P = json.load(open(top_f))[str(sel["selected_trial"])] if sel else {}

    def sci(x: float) -> str:
        e = math.floor(math.log10(abs(x)))
        return f"${x / 10 ** e:.1f}\\times10^{{{e}}}$"

    SEL = {"pgSelBonus": ("terminal_bonus", lambda x: f"{x:,.0f}".replace(",", "{,}")),
           "pgSelTimeCost": ("step_penalty", lambda x: "0" if x == 0 else f"${x:g}$"),
           "pgSelDetReward": ("detection_reward", lambda x: f"{x:g}"),
           "pgSelScale": ("reward_scale", lambda x: f"{x:g}"),
           "pgSelOneMinusGamma": ("one_minus_gamma", lambda x: f"{x:.{1 - math.floor(math.log10(x))}f}"),  # two significant figures
           "pgSelLambda": ("gae_lambda", lambda x: f"{x:.2f}"),
           "pgSelLr": ("learning_rate", sci),
           "pgSelEnt": ("ent_coef", sci),
           "pgSelNSteps": ("n_steps", lambda x: f"{int(x)}"),
           "pgSelBatch": ("batch_size", lambda x: f"{int(x)}"),
           "pgSelEpochs": ("n_epochs", lambda x: f"{int(x)}"),
           "pgSelClip": ("clip_range", lambda x: f"{x:g}"),
           "pgSelVf": ("vf_coef", lambda x: f"{x:.2f}"),
           "pgSelNet": ("net_arch", lambda a: f"${len(a.split('-'))}\\times{a.split('-')[0]}$")}
    for name, (key, fmt) in SEL.items():
        M[name] = fmt(P[key]) if sel else "\\pending{}"
    M["pgSelTrial"] = str(sel["selected_trial"]) if sel else "\\pending{}"
    M["pgSelGamma"] = f"{1 - P['one_minus_gamma']:.4f}" if sel else "\\pending{}"
    M["pgSelHorizon"] = f"{1 / P['one_minus_gamma']:.0f}" if sel else "\\pending{}"  # effective horizon 1/(1-gamma), steps
    if sel:
        J["selected"] = {"selection": sel, "params": P}
        rows = sel["rows"]  # ranked: the selected configuration first
        first, second = rows[0], rows[1]
        assert first["trial"] == sel["selected_trial"]
        M["pgSelIqm"] = f"{first['iqm_objective']:.3f}"
        M["pgSelMinSeed"] = f"{min(p_['objective'] for p_ in first['per_seed']):.2f}"
        M["pgSelSecondTrial"] = str(second["trial"])
        M["pgSelSecondIqm"] = f"{second['iqm_objective']:.3f}"
        M["pgSelSecondMinSeed"] = f"{min(p_['objective'] for p_ in second['per_seed']):.2f}"
        dec = sel.get("decision")
        if dec:
            M["pgSelRunsDone"] = str(dec["runs_finished"])
            M["pgSelRuns"] = str(dec["runs"])
            left = [p_["last_step"] for r in rows for p_ in r["per_seed"] if not p_["done"]]
            M["pgSelMinStepsM"] = f"{min(left) / 1e6:.0f}" if left else "20"
    # ── the cost model of the results figures and table (figures/cur5_results_schema.py SECONDS_PER_STEP): a route's
    #    wall-clock cost is its steps in each setting at one fixed rate per setting, inside the measured ranges ──
    try:
        sys.path.insert(0, str(HERE / "figures"))
        from cur5_results_schema import SECONDS_PER_STEP
        for key, name in (("sph", "Sph"), ("ri1", "RIone"), ("ri9", "RInine"), ("rd", "RD")):
            M[f"pgCostRate{name}"] = f"{1 / SECONDS_PER_STEP[key]:,.0f}".replace(",", "{,}")
    except ImportError as exc:
        print(f"note: cost model not read ({exc})", file=sys.stderr)
    # ── the corrected estimate against two random training days below 500 m (ch6_band_vs_random.py): at the
    #    North-east Pacific the estimate changes more of the loss field than two random days ──
    bvr = HERE / "output" / "ch6_band_vs_random.json"
    if bvr.exists():
        B = json.load(open(bvr))["sites"]["ne_pacific"]["500-7000"]
        J["band_vs_random_nep_below_500m"] = B
        if B["estimate_rms_m_s"] <= B["random_rms_m_s"]:
            raise SystemExit("the text says the North-east Pacific estimate error below 500 m exceeds the random-day difference")
        M["pgChNepBelowFiveEst"] = f"{B['estimate_rms_m_s']:.2f}"
        M["pgChNepBelowFiveRnd"] = f"{B['random_rms_m_s']:.2f}"
    # ── construction trials (ch6_construction_trials.py): why the levels are not weighted by thickness ──
    trials = CH6.with_name("ch6_construction_trials.json")
    if trials.exists():
        T = json.load(open(trials))["sites"]
        deep = REGIMES["deep"]
        tw = [T[s_]["summary"]["ABCZW"]["band_0-200"] for s_ in deep]
        tr = [T[s_]["summary"]["random"]["band_0-200"] for s_ in deep]
        M["pgChThickUpperDeepRange"] = rng(min(tw), max(tw), lambda x: f"{x:.1f}")
        M["pgChThickRandomUpperDeepRange"] = rng(min(tr), max(tr), lambda x: f"{x:.1f}")
        J["ch6_trials"] = {"thickness_weighted_upper_deep": tw, "random_upper_deep": tr}
    # ── Stage 0 contact geometry (output/stage0_contact.json, 3000 resets of the spherical stage) ──
    sc = HERE / "output" / "stage0_contact.json"
    if sc.exists():
        S0 = json.load(open(sc))
        J["stage0_contact"] = S0
        M["pgSzeroDistMedian"] = f"{S0['dist_km']['median']:.1f}"
        M["pgSzeroDistMin"] = f"{S0['dist_km']['min']:.0f}"
        M["pgSzeroDistMax"] = f"{S0['dist_km']['max']:.0f}"
        for sl, w in (("190", "OneNinety"), ("187", "OneEightySeven"), ("185", "OneEightyFive"), ("183", "OneEightyThree")):
            M[f"pgSzeroHeard{w}"] = f"{S0['levels'][sl]['heard_km']:.1f}"
            M[f"pgSzeroOut{w}"] = f"{100 * S0['levels'][sl]['out_of_contact']:.0f}"
    # ── site acoustics at 15 Hz (output/site_acoustics.json, site_acoustics.py) ──
    sa = HERE / "output" / "site_acoustics.json"
    if sa.exists():
        A = json.load(open(sa))
        J["site_acoustics"] = {k: {kk: vv for kk, vv in v.items() if kk != "profile"} for k, v in A.items()}
        f1 = lambda x: f"{x:.1f}"
        f0 = lambda x: f"{x:.0f}"
        at, ce, nw, gb, ns = A["atl3"], A["celtic_sea"], A["nw_australia"], A["grand_banks"], A["north_sea"]
        M["pgAcProfileDate"] = at["date"]
        M["pgAcLambda"] = f0(round(at["wavelength_m"], -1))
        M["pgAcAtlSurfC"] = f0(at["profile"]["surface_c"]); M["pgAcAtlAxisC"] = f0(at["profile"]["min_c"])
        M["pgAcAtlAxisDepth"] = f0(at["profile"]["min_depth_m"])
        M["pgAcAtlConjDepth"] = f0(round(at["conjugate_depth_m"], -1)); M["pgAcAtlExcess"] = f0(round(at["depth_excess_m"], -1))
        M["pgAcIndExcess"] = f0(round(A["indian_ocean"]["depth_excess_m"], -1))
        dax = [A[s_]["profile"]["min_depth_m"] for s_ in ("atl3", "ne_pacific", "indian_ocean")]
        M["pgAcDeepAxisRange"] = rng(min(dax), max(dax), f0)
        dg = [A[s_]["profile"]["deep_gradient_per_s"] for s_ in ("atl3", "ne_pacific", "indian_ocean")]
        M["pgAcDeepGradRange"] = rng(min(dg), max(dg), lambda x: f"{x:.3f}")
        M["pgAcNepSurfC"] = f0(A["ne_pacific"]["profile"]["surface_c"]); M["pgAcNepDepth"] = f0(A["ne_pacific"]["depth_m"]["median"])
        M["pgAcCelThermo"] = f0(ce["profile"]["thermocline_depth_m"]); M["pgAcCelSurfC"] = f0(ce["profile"]["surface_c"])
        M["pgAcCelBotC"] = f0(ce["profile"]["bottom_c"]); M["pgAcCelRange"] = f0(ce["profile"]["column_range_m_s"])
        M["pgAcCelCut"] = f1(ce["cutoff_hz"]["median"]); M["pgAcNwaCut"] = f1(nw["cutoff_hz"]["median"])
        M["pgAcNwaCutMax"] = f1(nw["cutoff_hz"]["at_shallowest"]); M["pgAcNwaRange"] = f1(nw["profile"]["column_range_m_s"])
        M["pgAcGrbCut"] = f1(gb["cutoff_hz"]["median"]); M["pgAcGrbCutRange"] = rng(gb["cutoff_hz"]["at_deepest"], gb["cutoff_hz"]["at_shallowest"], f1)
        M["pgAcGrbRange"] = f0(gb["profile"]["column_range_m_s"])
        M["pgAcNseaCut"] = f1(ns["cutoff_hz"]["median"]); M["pgAcNseaCutRange"] = rng(ns["cutoff_hz"]["at_deepest"], ns["cutoff_hz"]["at_shallowest"], f1)
        M["pgAcNseaMedDepth"] = f0(ns["depth_m"]["median"]); M["pgAcNseaHcut"] = f0(ns["depth_for_cutoff_at_15hz_m"])
        M["pgAcNseaRange"] = f0(ns["profile"]["column_range_m_s"])
        M["pgAcGravelSsr"] = f"{ce['sediment']['ssr']:.2f}"; M["pgAcSandSsr"] = f"{ns['sediment']['ssr']:.2f}"
        M["pgAcClaySsr"] = f"{A['yellow_sea']['sediment']['ssr']:.2f}"; M["pgAcSiltSsr"] = f"{A['persian_gulf']['sediment']['ssr']:.2f}"
        M["pgAcGravelCrit"] = f0(ce["critical_angle_deg"]); M["pgAcSandCrit"] = f0(ns["critical_angle_deg"])
    # ── convergence zones of the chapter-6 truth (output/ch6_truth_cz.json, ch6_truth_cz.py) ──
    cz = HERE / "output" / "ch6_truth_cz.json"
    if cz.exists():
        Z = json.load(open(cz))
        J["ch6_truth_cz"] = Z
        M["pgChCzN"] = str(Z["atl3"]["n"])
        M["pgChCzAtlColumn"], M["pgChCzAtlPool"] = str(Z["atl3"]["column_cz"]), str(Z["atl3"]["pool_cz"])
        M["pgChCzNepColumn"], M["pgChCzNepPool"] = str(Z["ne_pacific"]["column_cz"]), str(Z["ne_pacific"]["pool_cz"])
        M["pgChAtlNativeDeep"] = f"{round(Z['atl3']['deepest_native_m'], -1):.0f}"
    for k, v in GOLDEN.items():
        M["pgChGolden" + {"sigma": "Sigma", "randone": "RandOne", "selone": "SelOne", "randtwo": "RandTwo", "seltwo": "SelTwo"}[k]] = f"{v:.4f}" if k == "sigma" else f"{v:.2f}"

    # ── write ─────────────────────────────────────────────────────────
    lines = ["% Generated by experiments/paper_c/prog3_macros.py; do not edit by hand.",
             "% Revised programme: prog2 pilot runs on the cluster (3-4 Nov 2026), throughput, chapter-6 validation."]
    for k in sorted(M):
        lines.append(f"\\newcommand{{\\{k}}}{{{M[k]}\\xspace}}")
    Path(args.paper, "numbers_prog3.tex").write_text("\n".join(lines) + "\n")
    (HERE / "output").mkdir(exist_ok=True)
    (HERE / "output" / "prog3_numbers.json").write_text(json.dumps({"macros": M, "data": J}, indent=1))
    for k in sorted(M):
        print(f"{k:32s} {M[k]}")


if __name__ == "__main__":
    main()
