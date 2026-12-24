#!/usr/bin/env python3
"""Result numbers that the Paper C revision text had typed into the prose, as macros (prefix prv; 1 Dec 2026).

No arguments. Reads only stored records (never trains or benchmarks):
  output/paper_sitespec.json, paper_compute.json, paper_justify.json, paper_sites.json, paper_uncertainty.json,
  paper_forecastcheck.json, paper_mismatch.json, sigma_target_ch6.json, paper_estgrid.json, hpo_atl3_summary.json,
  hpo_atl3/reeval_final_ranking.json
  ../paper_a/output/transfer_sites/transfer_sites.json      (the MARLIN study: ATL3 policies at the nine sites)
  the held-out field sets and profile sets of the prog-v2 cache (<site>_ch6_volume_eval_my.npz,
    <site>_ch6_selected_{train,eval}_corrected.npz)
  <paper>/numbers_paper_bench.tex, numbers_paper_budget.tex, numbers_paper_sites.tex, numbers_pcv4.tex,
    numbers_paper_sitespec.tex, numbers_paper_forecastcheck.tex, numbers_paper_uncertainty.tex (macros quoted, never
    recomputed; each is generated from its own record)
Writes <paper>/numbers_paper_revision.tex. Every value is asserted against its source; qualitative phrases that stay as
words in the text ("about a quarter", "about threefold", ...) are asserted here too and listed in the file header.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
PAPER_A = HERE.parent / "paper_a" / "output"
CACHE = paths.CACHE
PAPER = paths.PAPER
MACROS = PAPER / "numbers_paper_revision.tex"

SITES = ["atl3", "ne_pacific", "indian_ocean", "grand_banks", "celtic_sea", "nw_australia", "north_sea",
         "persian_gulf", "yellow_sea"]
DEEP = ["atl3", "ne_pacific", "indian_ocean"]
SHELF_SHALLOW = [s for s in SITES if s not in DEEP]
WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def load(name: str):
    return json.loads((OUT / name).read_text())


def tex_macros() -> dict:
    """Every \\newcommand{\\name}{value} of the paper's numbers_*.tex files, value without \\xspace."""
    M = {}
    for f in sorted(PAPER.glob("numbers_*.tex")):
        if f.name == MACROS.name:
            continue
        for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{([^{}\n]*)\}", f.read_text()):
            M[m.group(1)] = m.group(2).replace("\\xspace", "").strip()
    return M


def num(s: str) -> float:
    return float(s.replace("$-$", "-").replace("\\ensuremath{-}", "-").replace("+", ""))


def rng(s: str) -> tuple[float, float]:
    a, b = s.split(" to ")
    return num(a), num(b)


def main() -> None:
    T = tex_macros()
    out: list[tuple[str, str, str]] = []          # (name, value, source)
    words: list[str] = []                         # qualitative phrases kept as words, with the check

    def add(name, value, source):
        out.append((name, str(value), source))

    # --- MARLIN study (Introduction, VI-H): capture at the six shelf and shallow-sea sites, ATL3-trained policies
    tr = json.loads((PAPER_A / "transfer_sites" / "transfer_sites.json").read_text())
    caps = [100 * tr[s]["success"] for s in SHELF_SHALLOW]
    assert all(tr[s]["n_rollouts"] == 100 for s in SHELF_SHALLOW)
    add("prvMarlinShelfCapMin", f"{min(caps):.0f}", "paper_a/output/transfer_sites/transfer_sites.json: lowest success x 100 over the six shelf and shallow-sea sites")
    add("prvMarlinShelfCapMax", f"{max(caps):.0f}", "the same, highest")
    assert (round(min(caps)), round(max(caps))) == (2, 7)

    # --- domain-specific suites: training hours as a multiple of one multi-site policy (paper_sitespec.json)
    ss = load("paper_sitespec.json")
    fam = ss["cost"]["family"]
    lo = min(min(fam[f]["hours_ratio"]) for f in ("three", "foura", "fourb"))
    hi = max(max(fam[f]["hours_ratio"]) for f in ("three", "foura", "fourb"))
    assert f"{lo:.1f}" == rng(T["psxStageFourBHoursRatio"])[0].__format__(".1f")
    assert f"{hi:.1f}" == rng(T["psxStageThreeHoursRatio"])[1].__format__(".1f")
    add("prvSuiteHoursRatioMin", f"{lo:.1f}", "paper_sitespec.json cost.family.*.hours_ratio: lowest over Stages 3, 4A, 4B (= low end of psxStageFourBHoursRatio)")
    add("prvSuiteHoursRatioMax", f"{hi:.1f}", "the same, highest (= high end of psxStageThreeHoursRatio)")

    # --- cross-site test (VI-G): largest capture gain over the walk that was not significant (Holm over 72 pairs)
    pw = ss["cross"]["paired_walk"]["off_diagonal"]
    assert pw["tests"] == 72 and ss["cross"]["paired_walk"]["alpha"] == 0.05
    ns = [r for r in pw["rows"] if r["p_holm"] >= 0.05 and r["difference_points"] > 0]
    top = max(ns, key=lambda r: r["difference_points"])
    assert (top["trained"], top["tested"]) == ("grand_banks", "nw_australia")     # "as for the Grand Banks policy on the gravel shelves"
    add("prvCrossNotSigMaxGain", f"{top['difference_points']:.0f}",
        "paper_sitespec.json cross.paired_walk.off_diagonal.rows: largest positive difference_points with p_holm >= 0.05 (Grand Banks policy at North-west Australia)")

    # --- deep water: suites against multi-site policies, mean capture difference, paired and unpaired
    deep = [num(T[f"psx{k}Stage{s}Deep"]) for k in ("Gain", "Welch") for s in ("Three", "FourA", "FourB")]
    add("prvSuiteDeepMaxDiff", f"{max(abs(x) for x in deep):.1f}",
        "numbers_paper_sitespec.tex psxGainStage*Deep and psxWelchStage*Deep: largest |mean difference| in deep water")
    assert max(abs(x) for x in deep) < 1.5

    # --- promotion threshold reached within the drawn budget (Fig. compute stars; paper_compute.json)
    pc = load("paper_compute.json")
    budget = {"S2": 250e6, "S3": 30.1e6, "S4a": num(T["pgBudSfourAM"]) * 1e6 + 1e5, "S4b": num(T["pgBudSfourBM"]) * 1e6}
    n_pro = {}
    for arm in ("S2", "S3", "S4a", "S4b"):
        seeds = pc["training"][arm]["seeds"]
        assert len(seeds) == 5
        n_pro[arm] = sum(1 for v in seeds.values() if v["threshold_step"] is not None and v["threshold_step"] <= budget[arm])
    for arm in ("S0", "S1"):
        assert all(v["threshold_step"] is not None for v in pc["pretraining"][arm]["seeds"].values())   # "every seed"
    for arm, stem in (("S2", "Stwo"), ("S3", "Sthree"), ("S4a", "SfourA"), ("S4b", "SfourB")):
        n = n_pro[arm]
        add(f"prvPromoted{stem}", f"{WORDS[n]} seed{'s' if n != 1 else ''}",
            f"paper_compute.json training.{arm}.seeds.*.threshold_step within the drawn budget: {n} of 5")
    assert n_pro["S3"] == 1                       # "the one seed promoted in Stage 3"
    add("prvPromotedSthreeWord", WORDS[n_pro["S3"]], "the same count for Stage 3, as a word")

    # --- Stage 2 evaluations rescored at 60 % and 80 % (paper_justify.json): words "all seeds" and "none" kept
    pj = load("paper_justify.json")["other"]["promotion"]["arms"]["S2"]
    assert pj["60"]["seeds_passed"] == 5 and pj["80"]["seeds_passed"] == 0
    words.append("'on all seeds at 60 % and on none at 80 %': paper_justify.json other.promotion.arms.S2 seeds_passed 5 and 0")

    # --- benchmark: 20 multi-site policies
    npol = sum(int(T[f"pb{s}N"]) for s in ("Stwo", "Sthree", "Sfoura", "Sfourb"))
    add("prvMultiSitePolicies", npol, "numbers_paper_bench.tex pbStwoN + pbSthreeN + pbSfouraN + pbSfourbN")

    # --- hours per seed of the stages after Stage 2 (numbers_paper_budget.tex)
    hrs = [rng(T[k]) for k in ("pgHrsSthree", "pgHrsSfourA", "pgHrsSfourB")]
    add("prvHrsLaterMin", f"{min(h[0] for h in hrs):.0f}", "numbers_paper_budget.tex: lowest of pgHrsSthree, pgHrsSfourA, pgHrsSfourB")
    add("prvHrsLaterMax", f"{max(h[1] for h in hrs):.0f}", "the same, highest")

    # --- sites (paper_sites.json)
    ps = load("paper_sites.json")["sites"]
    above = ps["north_sea"]["area_above_cutoff_pct"]
    assert f"{above:.0f}" == T["pstNseAboveCut"]
    add("prvNseShallowerPct", f"{100 - above:.0f}", "paper_sites.json sites.north_sea: 100 - area_above_cutoff_pct")
    det = ps["grand_banks"]["policies"]["steps_with_detection_pct"]["mean"]
    assert f"{det:.1f}" == T["pstGrbDet"]
    add("prvGrbStepsBelowPct", f"{100 - det:.0f}", "paper_sites.json sites.grand_banks.policies: 100 - steps_with_detection_pct.mean")
    ys = load("paper_sites.json")["contrasts"]["yellow_sea"]
    km = None
    for b in ys["sand"]["by_range"]:
        if b["snr_q25_q50_q75_db"][1] >= float(T["dvThresholdDb"]):
            km = b["km"][1]
        else:
            break
    assert all(b["snr_q25_q50_q75_db"][1] < float(T["dvThresholdDb"]) for b in ys["clay"]["by_range"])    # "below it at every range over clay"
    add("prvYseSandSnrKm", f"{km:.0f}", "paper_sites.json contrasts.yellow_sea.sand.by_range: far edge of the last range bin with median SNR >= 10 dB")
    cel, grb = ps["celtic_sea"]["depth_m"]["median"], ps["grand_banks"]["depth_m"]["median"]
    assert 1.7 < cel / grb < 2.3
    words.append(f"'about twice as deep': Celtic Sea / Grand Banks median depth {cel:.0f} / {grb:.0f} = {cel / grb:.2f}")

    # --- forecast-sized error: share of the water where detection changed, shelf and shallow sites (numbers_pcv4.tex)
    flips = [num(T[f"pcvFlipFc{k}"]) for k in ("Cel", "Nwa", "Grb", "Nsea", "Ysea", "Pgulf")]
    add("prvFlipShelfShallowMax", f"{max(flips):.1f}", "numbers_pcv4.tex: highest of pcvFlipFc at the six shelf and shallow-sea sites")
    assert max(flips) < 1

    # --- published one- and five-day errors against the three-day error (paper_uncertainty.json)
    doc = load("paper_uncertainty.json")["documented_by_site"]
    dev = max(abs(doc[s][k]["level"] - 1) for s in SITES for k in ("dash_global_fc01", "dash_global_fc05"))
    add("prvPubOneFiveWithinPct", f"{100 * dev:.0f}", "paper_uncertainty.json documented_by_site.*.dash_global_fc01/fc05.level: largest |L - 1| x 100 (L = 1 is the three-day error)")
    assert f"{min(doc[s]['dash_global_fc01']['level'] for s in SITES):.2f}" == T["punLGlobalOneMin"]

    # --- sensitivity test: largest change in capture over all nine sites, one Stage 3 policy (paper_mismatch.json)
    fs = load("paper_mismatch.json")["five_seed"]
    assert fs["arm"] == "s3" and len(fs["seeds"]) == 5
    t = fs["conditions"]["truth"]["all"]["capture"]
    ch = [a - b for c in ("nominal", "farthest", "median") for a, b in zip(fs["conditions"][c]["all"]["capture"], t)]
    add("prvPmmMaxAbsChange", f"{max(abs(x) for x in ch):.1f}",
        "paper_mismatch.json five_seed.conditions: largest |capture change| over all nine sites, any Stage 3 policy, forecast-sized, largest-error field or site median profile")
    assert max(abs(x) for x in ch) < 3

    # --- Stage 1 search (hpo_atl3_summary.json) and the final ranking
    h = load("hpo_atl3_summary.json")
    assert h["n_complete"] + h["n_pruned"] + h["n_stopped_running"] == h["n_started"]
    add("prvHpoStarted", h["n_started"], "hpo_atl3_summary.json n_started")
    add("prvHpoComplete", h["n_complete"], "hpo_atl3_summary.json n_complete")
    add("prvHpoPruned", h["n_pruned"], "hpo_atl3_summary.json n_pruned")
    add("prvHpoStopped", h["n_stopped_running"], "hpo_atl3_summary.json n_stopped_running")
    rk = load("hpo_atl3/reeval_final_ranking.json")
    rows = {r["trial"]: r for r in rk["rows"]}
    a, b = rk["tied_on_objective"]
    assert rows[a]["iqm_objective"] == rows[b]["iqm_objective"] and rk["selected_trial"] == a
    add("prvRankSelObjPct", f"{100 * rows[a]['iqm_objective']:.1f}", "hpo_atl3/reeval_final_ranking.json: iqm_objective x 100 of the selected trial (tied with the second)")

    # --- reference dates and the training period
    eg = load("paper_estgrid.json")["sites"]
    ntr = {eg[s]["field_train"]["dates"] for s in SITES} | {eg[s]["profile_train"]["dates"] for s in SITES}
    nev = {eg[s]["field_eval"]["dates"] for s in SITES} | {eg[s]["profile_eval"]["dates"] for s in SITES}
    assert len(ntr) == 1 and len(nev) == 1
    ntr, nev = ntr.pop(), nev.pop()
    dates = []
    for blk in ("train", "eval"):
        d = np.load(CACHE / f"atl3_ch6_volume_{blk}_my.npz", allow_pickle=False)
        dates.append([str(x)[:10] for x in d["truth_dates"]])
    assert (len(dates[0]), len(dates[1])) == (ntr, nev)
    assert (dates[0][0], dates[0][-1], dates[1][-1]) == ("2022-06-03", "2025-04-11", "2025-12-31"), (dates[0][0], dates[0][-1], dates[1][-1])
    gaps = set(np.diff(np.array(dates[0] + dates[1], dtype="datetime64[D]")).astype(int))
    assert gaps <= {5, 6}, gaps
    add("prvRefDates", ntr + nev, "paper_estgrid.json sites.*.{field,profile}_{train,eval}.dates, the sum (same at all nine sites)")
    add("prvTrainDates", ntr, "paper_estgrid.json training dates")
    add("prvHeldDates", nev, "paper_estgrid.json held-out dates")
    sg = load("sigma_target_ch6.json")
    days = {sg[s]["n_train_days_in_mean"] for s in SITES}
    assert len(days) == 1
    add("prvTrainDays", days.pop(), "sigma_target_ch6.json <site>.n_train_days_in_mean (same at all nine sites)")

    # --- Table XII: sigma_target, deepest model level, model levels (sigma_target_ch6.json)
    stem = {"atl3": "Atl", "ne_pacific": "Nep", "indian_ocean": "Ind", "grand_banks": "Grb", "celtic_sea": "Cel",
            "nw_australia": "Nwa", "north_sea": "Nse", "persian_gulf": "Pgu", "yellow_sea": "Yse"}
    for s in SITES:
        add(f"prvSigTarget{stem[s]}", f"{sg[s]['sigma_target_m_s']:.3f}", f"sigma_target_ch6.json {s}.sigma_target_m_s")
        add(f"prvDeepestLevel{stem[s]}", f"{sg[s]['valid_column_m']:.1f}", f"sigma_target_ch6.json {s}.valid_column_m")
        add(f"prvModelLevels{stem[s]}", sg[s]["n_levels"], f"sigma_target_ch6.json {s}.n_levels")

    # --- profile sets with fewer than 3000 candidates (prog-v2 cache, as paper_estgrid.py reads them)
    ncand = int(T["dvEstCandidates"])
    short = total = 0
    for s in SITES:
        for blk in ("train", "eval"):
            d = np.load(CACHE / f"{s}_ch6_selected_{blk}_corrected.npz", allow_pickle=False)
            k = d["n_filtered"]
            total += k.size
            short += int((k < ncand).sum())
    assert total == int(T["pegProfSets"])
    add("prvProfShortPairs", short, "prog-v2 cache <site>_ch6_selected_{train,eval}_corrected.npz: dates with n_filtered < 3000, over all sites")

    # --- analysis fields in the held-out field sets (prog-v2 cache, the sets as installed)
    n_ex = an = tot = an_all = 0
    for s in SITES:
        v = np.load(CACHE / f"{s}_ch6_volume_eval_my.npz", allow_pickle=False)
        sel, ex, us = v["sel"], v["expanded"].astype(bool), v["used_source"]
        for i in range(sel.shape[0]):
            a_i = int((us[sel[i]] != 0).sum())
            an_all += a_i
            if ex[i]:
                n_ex += 1
                an += a_i
                tot += sel.shape[1]
                assert a_i > 0
    assert an == an_all                           # analysis fields occur only in the expanded sets
    add("prvHeldExpandedSets", n_ex, "prog-v2 cache <site>_ch6_volume_eval_my.npz: held-out sets with analysis fields added (expanded)")
    add("prvHeldAnalysisSharePct", f"{100 * an / tot:.0f}", "the same sets: members with used_source != 0 over all members, x 100")

    # --- measured forecast error by depth at the deep-water sites (paper_forecastcheck.json)
    fk = load("paper_forecastcheck.json")
    peaks, both = [], []
    for s in DEEP:
        z = fk["sites"][s]["depth_m"]
        sc = fk["sites"][s]["sigma_c"]
        m = fk["class4"]["sites"][s]["fc_obs"]["rms_by_level"]
        e = fk["paper_fields"][s]["rms_by_level"]
        idx = [i for i in range(len(z)) if m[i] is not None and e[i] is not None]
        peaks.append(z[max(idx, key=lambda i: m[i])])
        if s in ("atl3", "ne_pacific"):
            j = len(idx)
            while j > 0 and m[idx[j - 1]] < sc[idx[j - 1]] and e[idx[j - 1]] < sc[idx[j - 1]]:
                j -= 1
            both.append(z[idx[j]])
    add("prvFkPeakMinM", f"{min(peaks):.0f}", "paper_forecastcheck.json: shallowest depth of the largest measured error (class4 fc_obs rms_by_level) at the three deep-water sites")
    add("prvFkPeakMaxM", f"{max(peaks):.0f}", "the same, deepest")
    add("prvFkBothBelowM", f"{max(both):.0f}", "paper_forecastcheck.json: depth below which measured and estimate error both stay below sigma_c to the deepest level, deeper of ATL3 and NE Pacific")
    yr = num(T["pfkYelRatio"])
    assert 1.7 < yr < 2.3
    words.append(f"'about twice' / 'about half the measured error' (Yellow Sea): pfkYelRatio {yr}")

    # --- qualitative ratios kept as words
    r = num(T["pbDeepPolMed"]) / num(T["pbDeepSpiralMed"])
    assert 0.2 < r < 0.3
    words.append(f"'about a quarter of the spiral's median search time' (deep water): pbDeepPolMed / pbDeepSpiralMed = {r:.2f}")
    r = num(T["pbAllPolMed"]) / num(T["pbAllSpiralMed"])
    assert 0.25 < r < 0.4
    words.append(f"'about a third of the search time of the spiral' (all nine sites): pbAllPolMed / pbAllSpiralMed = {r:.2f}")
    r = num(T["pgLvlStwoFull"]) / num(T["pgLvlStwoDFull"])
    assert 2.5 < r < 3.5
    words.append(f"'about threefold': pgLvlStwoFull / pgLvlStwoDFull = {r:.2f}")
    c = (num(T["pbAllStageCapMin"]), num(T["pbAllStageCapMax"]))
    assert 65 < c[0] and c[1] < 80
    words.append(f"'About three quarters of the sources': pbAllStageCapMin to Max = {c[0]} to {c[1]} %")

    lines = ["% Generated by experiments/paper_c/paper_revision_macros.py; do not edit by hand.",
             "% Result numbers once typed in the revision prose (prefix prv). Source of each value in the comment.",
             "% Qualitative phrases kept as words, checked against their sources:"]
    lines += [f"%   {w}" for w in words]
    for name, value, src in out:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}\\xspace}}  % {src}")
    MACROS.write_text("\n".join(lines) + "\n")
    print(f"wrote {MACROS} ({len(out)} macros)")
    for name, value, _ in out:
        print(f"  {name} = {value}")


if __name__ == "__main__":
    main()
