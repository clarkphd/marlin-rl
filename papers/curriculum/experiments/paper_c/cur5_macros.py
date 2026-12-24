#!/usr/bin/env python3
"""Macros and tables for the cur5 curriculum's training record (9 Nov 2026; state branches for Stage 2, 10 Nov).

Writes, into the paper directory:

* numbers_cur5.tex            every training-record number the text quotes (prefix \\cf), and the \\ifcf... state flags
                              the prose branches on while arms are still running;
* table_cur5_status.tex       one row per arm: start, state, steps, first / latest / best evaluation;
* table_cur5_persite.tex      one row per site: detectable area of the domain, per-site Stage 1 and its follow-on stages;
* table_cur5_selections.tex   the change-point hyperparameter selections and their searches;
* table_cur5_reeval.tex       the final ranking of the five retrained Stage 1 configurations;
* table_cur5_stage5.tex       the classifier-routed ensemble against the correct policy at every site (empty until a result exists);

and output/cur5_numbers.json (the macros and the per-seed values behind them). Sources:

* the tracker export (hex/tracker_export.py, every ten minutes), snapshotted by figures/cur5_live.py so that the
  macros and the figures of one build come from the same instant: periodic evaluations of 100 episodes each;
* configs/cur5_stage_hp.json (the selections) and the snapshot's searches.json (the trial counts);
* output/hpo_atl3/reeval_final_ranking.json (hex/reeval_select.py on the 25 finished retraining runs);
* output/cur5_audible_area.json (20 episodes per site in the Stage 2 fields);
* hex/logs/stage5/<level>_seed<seed>.json (hex/cur5_stage5.py), when present.

Success is in per cent and steps are in millions unless a macro's name says otherwise. Ranges are over seeds.
Everything about an unfinished arm is interim. \\cfAsOf carries the instant of the export for comments and logs only:
the paper prints no timestamp (CLAUDE.md, Section 1).

Usage: python3 experiments/paper_c/cur5_macros.py [--paper <dir>] [--no-snapshot]
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "figures"))
import cur5_live as L  # noqa: E402

PAPER = paths.PAPER
STAGE_HP = paths.SIM / "experiments/paper_b/configs/cur5_stage_hp.json"
AUDIBLE = HERE / "output" / "cur5_audible_area.json"
RANKING = HERE / "output" / "hpo_atl3" / "reeval_final_ranking.json"
STAGE5 = HERE / "hex" / "logs" / "stage5"
BOX_KM, CAPTURE_KM = 44.0, 3.0

#: arm -> macro stem (TeX names take no digits)
STEM = {"S0": "Zero", "S1": "One", "S1d": "OneD", "S2": "Two", "S2d": "TwoD", "S3": "Three", "S3f2d": "ThreeFromTwoD",
        "S3d": "ThreeD", "S4a": "FourA", "S4b": "FourB"}
ARM_NAME = {"S0": "Stage~0", "S1": "Stage~1", "S1d": "Stage~1d", "S2": "Stage~2", "S2d": "Stage~2d", "S3": "Stage~3",
            "S3f2d": "Stage~3 (from Stage~2d)", "S3d": "Stage~3d", "S4a": "Stage~4a", "S4b": "Stage~4b"}
ARM_START = {"S0": "random initialisation", "S1": "Stage~0", "S1d": "random initialisation", "S2": "Stage~1", "S2d": "random initialisation", "S3": "Stage~2",
             "S3f2d": "Stage~2d", "S3d": "random initialisation", "S4a": "Stage~3", "S4b": "Stage~2"}
SITE_NAME = {"atl3": "ATL3", "ne_pacific": "North-east Pacific", "indian_ocean": "Central Indian Ocean",
             "celtic_sea": "Celtic Sea", "grand_banks": "Grand Banks", "nw_australia": "North-west Australia",
             "north_sea": "Southern North Sea", "yellow_sea": "Yellow Sea", "persian_gulf": "Persian Gulf"}
#: as the sites read inside a sentence
SITE_PROSE = {"atl3": "ATL3", "ne_pacific": "the North-east Pacific", "indian_ocean": "the Central Indian Ocean",
              "celtic_sea": "the Celtic Sea", "grand_banks": "the Grand Banks", "nw_australia": "North-west Australia",
              "north_sea": "the southern North Sea", "yellow_sea": "the Yellow Sea", "persian_gulf": "the Persian Gulf"}
SITE_STEM = {"atl3": "AtlThree", "ne_pacific": "NePacific", "indian_ocean": "IndianOcean", "celtic_sea": "CelticSea",
             "grand_banks": "GrandBanks", "nw_australia": "NwAustralia", "north_sea": "NorthSea",
             "yellow_sea": "YellowSea", "persian_gulf": "PersianGulf"}
SITE_REGIME = {"atl3": "deep", "ne_pacific": "deep", "indian_ocean": "deep", "celtic_sea": "shelf",
               "grand_banks": "shelf", "nw_australia": "shelf", "north_sea": "shallow", "yellow_sea": "shallow",
               "persian_gulf": "shallow"}
SITE_ORDER = ("atl3", "ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia", "north_sea",
              "yellow_sea", "persian_gulf")
LEVEL_STEM = {"s1x": "ChainOne", "s3f1x": "ChainThree", "s4bf1x": "ChainFourB", "s4af1x": "ChainFourA"}
LEVEL_NAME = {"s1x": "Stage~1 at one site", "s3f1x": "Stage~3 from it", "s4bf1x": "Stage~4b from it",
              "s4af1x": "Stage~4a from that Stage~3"}
#: Stage 4b runs of the single-site curricula (site, seed) held out of the macros and the table. Empty: Stage 4b trains
#: on the space-and-time estimates by design (Stage 4a on the time-only sets), so every Stage 4b run is reported.
S4B_SPACETIME = set()
PANEL_ARMS = {"b": ("S2", "S2d"), "c": ("S3", "S3f2d", "S3d"), "d": ("S4a", "S4b")}
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four twenty-five").split()


def word(n: int) -> str:
    return WORDS[n] if 0 <= n < len(WORDS) else str(n)


def msteps(x: float) -> str:
    """Millions of steps: whole numbers bare, otherwise one decimal."""
    return f"{x:.0f}" if abs(x - round(x)) < 0.05 else f"{x:.1f}"


def pct(x: float) -> str:
    return f"{x:.0f}"


def rng(vals, f=pct, sep=" to ") -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    a, b = f(min(vals)), f(max(vals))
    return a if a == b else f"{a}{sep}{b}"


def sci(x: float) -> str:
    mant, exp = f"{x:.1e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def sci_steps(x: float) -> str:
    """A step count: as sci(), with a whole mantissa bare (9 x 10^5, not 9.0 x 10^5)."""
    mant, exp = f"{x:.1e}".split("e")
    mant = mant[:-2] if mant.endswith(".0") else mant
    return f"${mant}\\times10^{{{int(exp)}}}$"


def listing(items) -> str:
    items = list(items)
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def frac(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", type=Path, default=PAPER)
    ap.add_argument("--no-snapshot", action="store_true", help="read the existing snapshot instead of copying the export")
    a = ap.parse_args()
    if not a.no_snapshot:
        L.snapshot()
    D = L.load()
    curves, runs, persite, pcurves = D["curves"], D["runs"], dict(D["persite"]), D["persite_curves"]
    for (level, site, s), r in list(persite.items()):
        if level == "s4bf1x" and (site, s) in S4B_SPACETIME:
            persite[(level, site, s)] = {**r, "state": "queued", "steps_m": 0.0, "success": None, "best_success": None,
                                         "evals": 0, "promoted_by": None, "promoted_at_m": None}
    M: dict[str, str] = {}
    F: dict[str, bool] = {}
    J: dict = {"generated_at": D["generated_at"], "arms": {}, "persite": {}}
    thr = L.THRESHOLD_PCT

    M["cfAsOf"] = L.as_of(D["generated_at"])
    M["cfThresholdPct"] = str(thr)

    # ---- per-arm statistics -------------------------------------------------------------------------------------
    stats = {}
    for arm in L.ARMS:
        per = {}
        for s in L.SEEDS:
            r = runs.get((arm, s))
            c = curves.get((arm, s), [])
            per[s] = {"state": r["state"] if r else "queued", "steps": r["steps_m"] if r else 0.0,
                      "stop": r["stop_reason"] if r else None,
                      "promoted_at": r["promoted_at_m"] if r else None,
                      "first": c[0][2] if c else None, "first_at": c[0][0] if c else None,
                      "latest": c[-1][2] if c else None, "best": max(p[2] for p in c) if c else None,
                      "n_evals": len(c),
                      "last_ten": sum(p[2] for p in c[-10:]) / len(c[-10:]) if len(c) >= 10 else None,
                      "above": sum(p[2] >= thr for p in c),
                      "twice": any(x[2] >= thr and y[2] >= thr for x, y in zip(c, c[1:])),
                      "first_70": next((p[0] for p in c if p[2] >= 70), None)}
        stats[arm] = per
        J["arms"][arm] = per
        st = STEM[arm]
        seeds_eval = [s for s in L.SEEDS if per[s]["n_evals"]]
        F[f"cf{st}Started"] = any(per[s]["steps"] > 0 for s in L.SEEDS)
        F[f"cf{st}Done"] = all(per[s]["state"] == "finished" for s in L.SEEDS)
        F[f"cf{st}Evals"] = bool(seeds_eval)
        # steps of the seeds the success values are from: evaluated seeds, else started seeds
        seeds_steps = seeds_eval or [s for s in L.SEEDS if per[s]["steps"] > 0] or list(L.SEEDS)
        M[f"cf{st}Steps"] = rng([per[s]["steps"] for s in seeds_steps], msteps)
        M[f"cf{st}First"] = rng([per[s]["first"] for s in seeds_eval])
        M[f"cf{st}FirstAt"] = rng([per[s]["first_at"] for s in seeds_eval], msteps)
        M[f"cf{st}Latest"] = rng([per[s]["latest"] for s in seeds_eval])
        M[f"cf{st}Best"] = rng([per[s]["best"] for s in seeds_eval])
        M[f"cf{st}SeedsEval"] = word(len(seeds_eval))
        M[f"cf{st}SeedsDone"] = word(sum(per[s]["state"] == "finished" for s in L.SEEDS))

    # Stages 0, 1 and 1d end at the promotion threshold: steps to it, and the route's cumulative steps.
    for arm in ("S0", "S1", "S1d"):
        if not all(stats[arm][s]["stop"] == "gate" for s in L.SEEDS):
            raise SystemExit(f"{arm}: the text says every seed met the promotion rule; the record disagrees")
    to_thr = {arm: [stats[arm][s]["promoted_at"] for s in L.SEEDS] for arm in ("S0", "S1", "S1d")}
    total_one = [stats["S0"][s]["promoted_at"] + stats["S1"][s]["promoted_at"] for s in L.SEEDS]
    for st, v in (("Zero", to_thr["S0"]), ("One", to_thr["S1"]), ("OneD", to_thr["S1d"]), ("OneTotal", total_one)):
        M[f"cf{st}ToThreshold"] = rng(v, msteps)
        M[f"cf{st}ToThresholdIqm"] = f"{L.iqm(v):.1f}"
    J["one_total_steps"] = total_one
    if not L.iqm(total_one) > L.iqm(to_thr["S1d"]):
        raise SystemExit("Stage 1: the text says spherical pretraining did not reduce total steps; the record disagrees")
    rate = {}
    for ln in (a.paper / "numbers_prog3.tex").read_text().splitlines():
        for k in ("pgCostRateSph", "pgCostRateRIone"):
            if ln.startswith(f"\\newcommand{{\\{k}}}"):
                rate[k] = float(ln.split("}{", 1)[1].split("\\xspace")[0].replace("{,}", ""))
    wall_one = [stats["S0"][s]["promoted_at"] / rate["pgCostRateSph"] + stats["S1"][s]["promoted_at"] / rate["pgCostRateRIone"]
                for s in L.SEEDS]
    if not L.iqm(wall_one) > L.iqm(to_thr["S1d"]) / rate["pgCostRateRIone"]:
        raise SystemExit("Stage 1: the text says spherical pretraining did not reduce wall-clock time; the record disagrees")

    # Stages 2 and 2d. The text has one branch for runs still training (cfTwoInterim) and one for the outcome it was
    # written for (cfTwoAtCap): every seed at the step cap, no seed with two consecutive evaluations at the threshold,
    # and Stage 2 above Stage 2d from the first evaluation to the last ten. Any other ending prints a red note
    # (cfTwoOther) until the text is written for it. cfTwoMixed (13 Nov): Stage 2 at the threshold on some seeds and at
    # the step cap on the others, Stage 2d at the cap on every seed. cfTwoCompared holds for both endings: the
    # Stage 2 against Stage 2d comparison over the last ten evaluations.
    two = [stats[arm][s] for arm in ("S2", "S2d") for s in L.SEEDS]
    for arm in ("S2", "S2d"):
        M[f"cf{STEM[arm]}Budget"] = msteps(max(runs[(arm, s)]["cap_m"] for s in L.SEEDS))
    lt2 = [stats["S2"][s]["last_ten"] for s in L.SEEDS]
    lt2d = [stats["S2d"][s]["last_ten"] for s in L.SEEDS]
    f70 = [stats["S2"][s]["first_70"] for s in L.SEEDS]
    all_eval = all(p["n_evals"] for p in two)
    F["cfTwoInterim"] = any(p["state"] != "finished" for p in two)
    # Stage 2 trains past the threshold to the plateau, so a seed at the threshold has a threshold step, not a stop
    F["cfTwoNonePromoted"] = not any(p["stop"] == "gate" or p["promoted_at"] is not None for p in two)
    for arm in ("S2", "S2d"):
        thr_at = [stats[arm][s]["promoted_at"] for s in L.SEEDS if stats[arm][s]["promoted_at"] is not None]
        M[f"cf{STEM[arm]}SeedsThreshold"] = word(len(thr_at)) if thr_at else "none"
        M[f"cf{STEM[arm]}ThresholdAt"] = rng(thr_at, msteps)
    F["cfTwoSeedAtThreshold"] = any(stats["S2"][s]["promoted_at"] is not None for s in L.SEEDS)
    # typed comparison of the interim branch: the latest evaluation of every Stage 2 seed above the best of Stage 2d
    F["cfTwoAhead"] = (F["cfTwoInterim"] and all_eval and min(stats["S2"][s]["latest"] for s in L.SEEDS)
                       > max(stats["S2d"][s]["best"] for s in L.SEEDS))
    two_d = [stats["S2d"][s] for s in L.SEEDS]
    two_i = [stats["S2"][s] for s in L.SEEDS]
    F["cfTwoCompared"] = (not F["cfTwoInterim"] and all(p["stop"] == "cap" and not p["twice"] for p in two_d)
                          and None not in lt2 + lt2d + f70
                          and min(lt2) > max(lt2d)
                          and min(stats["S2"][s]["first"] for s in L.SEEDS) > max(stats["S2d"][s]["first"] for s in L.SEEDS)
                          and max(stats["S2d"][s]["best"] for s in L.SEEDS) < 70)
    F["cfTwoAtCap"] = F["cfTwoCompared"] and all(p["stop"] == "cap" and not p["twice"] for p in two_i)
    F["cfTwoMixed"] = (F["cfTwoCompared"] and not F["cfTwoAtCap"] and any(p["promoted_at"] is not None for p in two_i)
                       and all(p["promoted_at"] is not None or (p["stop"] == "cap" and not p["twice"]) for p in two_i))
    F["cfTwoOther"] = not (F["cfTwoInterim"] or F["cfTwoAtCap"] or F["cfTwoMixed"])
    M["cfTwoSeedsCap"] = word(sum(p["promoted_at"] is None and p["stop"] == "cap" for p in two_i))
    if F["cfTwoCompared"]:
        # the last ten evaluations of each seed (1,000 episodes)
        for arm in ("S2", "S2d"):
            st = STEM[arm]
            per = stats[arm]
            lt = [per[s]["last_ten"] for s in L.SEEDS]
            M[f"cf{st}LastTen"] = rng(lt)
            M[f"cf{st}LastTenIqm"] = pct(L.iqm(lt))
            M[f"cf{st}AboveEvals"] = word(sum(per[s]["above"] for s in L.SEEDS))
            M[f"cf{st}AboveSeeds"] = word(sum(per[s]["above"] > 0 for s in L.SEEDS))
            M[f"cf{st}EvalsPerSeed"] = rng([per[s]["n_evals"] for s in L.SEEDS], str)
            M[f"cf{st}Max"] = pct(max(per[s]["best"] for s in L.SEEDS))
        M["cfTwoGap"] = pct(L.iqm(lt2) - L.iqm(lt2d))
        M["cfTwoSeventySteps"] = rng(f70, msteps)
        M["cfTwoPrefixPct"] = str(math.ceil(100 * max(total_one) / float(M["cfTwoBudget"])))

    # ---- per-site chains ----------------------------------------------------------------------------------------
    def site_runs(level, site):
        return [persite[(level, site, s)] for s in L.PERSITE_SEEDS if (level, site, s) in persite]

    def site_curve_latest(level, site, s):
        c = pcurves.get((level, site, s), [])
        return c[-1][2] if c else None

    s1 = {site: site_runs("s1x", site) for site in L.PERSITE_SITES}
    by_thr = {site: [r["promoted_by"] == "threshold" for r in rs] for site, rs in s1.items()}
    all_thr = [s for s in L.PERSITE_SITES if all(by_thr[s])]
    none_thr = [s for s in L.PERSITE_SITES if not any(by_thr[s])]
    some_thr = [s for s in L.PERSITE_SITES if s not in all_thr and s not in none_thr]
    if not all_thr:
        raise SystemExit("per-site Stage 1: no site with every seed at the threshold; the text assumes at least one")
    F["cfSiteSome"], F["cfSiteNone"] = bool(some_thr), bool(none_thr)
    F["cfSiteRunning"] = any(r["state"] != "finished" for rs in s1.values() for r in rs)
    F["cfSiteNoneAtCap"] = bool(none_thr) and all(r["state"] == "finished" for s in none_thr for r in s1[s])
    M["cfSiteSeeds"] = word(len(L.PERSITE_SEEDS))
    M["cfSiteAllN"], M["cfSiteNoneN"], M["cfSiteSomeN"] = word(len(all_thr)), word(len(none_thr)), word(len(some_thr))
    M["cfSiteAllList"] = listing(SITE_PROSE[s] for s in all_thr)
    M["cfSiteNoneList"] = listing(SITE_PROSE[s] for s in none_thr) if none_thr else "no site"
    M["cfSiteSomeList"] = listing(SITE_PROSE[s] for s in some_thr) if some_thr else "no site"
    M["cfSiteAllToThreshold"] = rng([r["promoted_at_m"] for s in all_thr for r in s1[s]], msteps)
    rest = [r for s in none_thr + some_thr for r in s1[s] if r["promoted_by"] != "threshold"]
    M["cfSiteRestSteps"] = rng([r["steps_m"] for r in rest], msteps)
    M["cfSiteRestLatest"] = rng([100 * r["success"] for r in rest if r["success"] is not None])
    M["cfSiteRestBest"] = rng([100 * r["best_success"] for r in rest if r["best_success"] is not None])
    M["cfSiteCap"] = msteps(max(r["cap_m"] for rs in s1.values() for r in rs))
    below = [r for s in none_thr for r in s1[s]]
    M["cfSiteNoneSteps"] = rng([r["steps_m"] for r in below], msteps)
    M["cfSiteNoneLatest"] = rng([100 * r["success"] for r in below if r["success"] is not None])
    M["cfSiteNoneBest"] = rng([100 * r["best_success"] for r in below if r["best_success"] is not None])

    def thr_steps(sites):
        return [r["promoted_at_m"] for s in sites for r in s1[s] if r["promoted_by"] == "threshold"]

    def passed(n):
        k = word(len(L.PERSITE_SEEDS))
        return f"all {k} seeds" if n == len(L.PERSITE_SEEDS) else f"{word(n)} of the {k} seeds"

    # sites where some seeds are at the threshold and others are not
    part_rest = [r for s in some_thr for r in s1[s] if r["promoted_by"] != "threshold"]
    counts = {sum(by_thr[s]) for s in some_thr}
    n_met = counts.pop() if len(counts) == 1 else None
    M["cfSiteSomeMet"] = f"it was reached on {passed(n_met)}" if n_met else "it was reached on some seeds"
    M["cfSiteSomeToThreshold"] = rng(thr_steps(some_thr), msteps)
    M["cfSiteSomeRest"] = "not on the other" if len(part_rest) == 1 else "not on the others"
    M["cfSiteSomeRestSteps"] = rng([r["steps_m"] for r in part_rest], msteps)
    for site in L.PERSITE_SITES:
        M[f"cfSite{SITE_STEM[site]}Passed"] = passed(sum(by_thr[site]))
        M[f"cfSite{SITE_STEM[site]}ToThreshold"] = rng(thr_steps([site]), msteps)
    F["cfSiteNwAustraliaAny"] = any(by_thr["nw_australia"])
    # Wording guards: the paper's typed comparisons about arms that are still training sit inside these flags, and a
    # false flag prints a red note in their place, so a refresh cannot leave a sentence the record no longer supports.
    # cfSiteStory (10 Nov, after the Celtic Sea and North-west Australia each passed on one seed): the two other deep
    # sites and the Grand Banks at the threshold on every seed, the three shallow sites on none, and the Celtic Sea and
    # North-west Australia each on at least one seed, every one later than every seed at those sites and at ATL3.
    quick = ("ne_pacific", "indian_ocean", "grand_banks")
    slow = ("celtic_sea", "nw_australia")
    F["cfSiteStory"] = (set(quick) <= set(all_thr)
                        and {"north_sea", "yellow_sea", "persian_gulf"} <= set(none_thr)
                        and all(any(by_thr[s]) for s in slow)
                        and all(v > max(thr_steps(quick) + [stats["S1"][s]["steps"] for s in L.SEEDS])
                                for v in thr_steps(slow)))
    first3 = [stats["S3"][s]["first"] for s in L.SEEDS if stats["S3"][s]["first"] is not None]
    latest3d = [stats["S3d"][s]["latest"] for s in L.SEEDS if stats["S3d"][s]["latest"] is not None]
    F["cfFidelityStory"] = (F["cfTwoCompared"] and len(first3) == len(L.SEEDS) == len(latest3d)
                            and min(first3) > max(latest3d))
    # cfThreeAhead (15 Nov): the first Stage 3 evaluation of every seed above the best Stage 3d evaluation of every seed
    best3d = [stats["S3d"][s]["best"] for s in L.SEEDS if stats["S3d"][s]["best"] is not None]
    F["cfThreeAhead"] = len(first3) == len(L.SEEDS) == len(best3d) and min(first3) > max(best3d)
    F["cfLaterEvals"] = F["cfThreeEvals"] and F["cfFourBEvals"]
    interim = [f"\\subref{{fig:training_{k}}}" for k, arms in PANEL_ARMS.items()
               if not all(F[f"cf{STEM[arm]}Done"] for arm in arms)]
    M["cfInterimPanelsNote"] = (f"Runs in {', '.join(interim[:-1])}{' and ' if len(interim) > 1 else ''}{interim[-1]} are interim."
                                if interim else "")
    for level in L.LEVELS:
        st = LEVEL_STEM[level]
        rs = [r for site in L.PERSITE_SITES for r in site_runs(level, site)]
        started = [r for r in rs if r["steps_m"] > 0]
        with_eval = [r for r in rs if r["evals"]]
        F[f"cf{st}Started"], F[f"cf{st}Evals"] = bool(started), bool(with_eval)
        F[f"cf{st}Done"] = bool(rs) and all(r["state"] == "finished" for r in rs)
        M[f"cf{st}Runs"] = word(len(rs))
        M[f"cf{st}RunsStarted"] = word(len(started))
        M[f"cf{st}RunsDone"] = word(sum(r["state"] == "finished" for r in rs))
        M[f"cf{st}RunsEval"] = word(len(with_eval))
        M[f"cf{st}Steps"] = rng([r["steps_m"] for r in started], msteps)
        M[f"cf{st}Latest"] = rng([100 * r["success"] for r in with_eval])
        M[f"cf{st}Best"] = rng([100 * r["best_success"] for r in with_eval])
        J["persite"][level] = {f"{r['site']}/{r['seed']}": {k: r[k] for k in ("state", "steps_m", "success", "best_success", "promoted_by", "promoted_at_m", "evals")} for r in rs}

    # ---- detectable area of the domain-----------------------------------------------------------------------------
    aud = json.loads(AUDIBLE.read_text())["sites"]
    for site, v in aud.items():
        st = SITE_STEM[site]
        M[f"cfAud{st}Best"] = f"{v['best_depth_pct']:.1f}" if v["best_depth_pct"] < 99.95 else "100"
        M[f"cfAud{st}Start"] = f"{v['start_depth_pct']:.1f}" if v["start_depth_pct"] < 99.95 else "100"
        M[f"cfAud{st}Range"] = f"{v['max_range_km']:.1f}"
    M["cfAudDeepStart"] = rng([aud[s]["start_depth_pct"] for s in ("atl3", "ne_pacific", "indian_ocean")])
    M["cfAudCaptureDisc"] = f"{100 * math.pi * CAPTURE_KM**2 / BOX_KM**2:.1f}"
    M["cfAudEpisodes"] = str(aud["north_sea"]["episodes"])
    J["audible"] = aud

    # ---- final ranking of the retrained Stage 1 configurations ----------------------------------------------------
    rk = json.loads(RANKING.read_text())
    rows = rk["rows"]
    if not all(p["done"] for r in rows for p in r["per_seed"]):
        raise SystemExit("re-evaluation: a retraining run is unfinished; the text calls the ranking final")
    sel = next(r for r in rows if r["trial"] == rk["selected_trial"])
    others = [r for r in rows if r is not sel]
    second = others[0]
    for st, r in (("Sel", sel), ("Second", second)):
        obj = [p["objective"] for p in r["per_seed"]]
        ts = [p["threshold_step"] for p in r["per_seed"]]
        M[f"cfRank{st}Trial"] = str(r["trial"])
        M[f"cfRank{st}Iqm"] = frac(r["iqm_objective"])
        M[f"cfRank{st}Mean"] = frac(r["mean_objective"])
        M[f"cfRank{st}MinSeed"] = frac(min(obj), 2)
        M[f"cfRank{st}MaxSeed"] = frac(max(obj), 2)
        M[f"cfRank{st}Steps"] = f"{r['iqm_threshold_steps'] / 1e6:.1f}"
        M[f"cfRank{st}SeedsAtThreshold"] = word(sum(t is not None for t in ts))
    F["cfRankTie"] = len(rk.get("tied_on_objective", [])) > 1
    M["cfRankRuns"] = str(sum(len(r["per_seed"]) for r in rows))
    J["ranking"] = rk

    # ---- change-point searches ------------------------------------------------------------------------------------
    hp = json.loads(STAGE_HP.read_text())
    searches = D["searches"]
    M["cfSearchThreeTrialSteps"] = sci_steps(1e6 * searches["cur5_hpo_s3"]["trial_budget_m"])
    M["cfSearchThreeDTrialSteps"] = sci_steps(1e6 * searches["cur5_hpo_s3d"]["trial_budget_m"])
    M["cfSearchTwoTrialSteps"] = sci_steps(1e6 * searches["cur5_hpo_s2"]["trial_budget_m"])
    F["cfFourASelected"] = "s4a" in hp
    J["selections"] = {k: v for k, v in hp.items() if "_" not in k or k in ("s3f2d",)}

    # ---- Stage 5 --------------------------------------------------------------------------------------------------
    s5 = {}
    for f in sorted(STAGE5.glob("*_seed*.json")):
        d = json.loads(f.read_text())
        if d.get("rc") == 0 and d.get("rows"):
            s5[(d["level"], d["seed"])] = d
    F["cfStageFive"] = bool(s5)
    M["cfStageFiveResults"] = word(len(s5))
    # the Stage 1 level, for the results text: accuracy, nine-site success with the classifier and with the correct
    # policy, and success by regime; cfFiveOneAllCorrect when every evaluation episode was labelled with its own site
    one = [d for (lv, _), d in sorted(s5.items()) if lv == "s1x"]
    held = [d["classifier_accuracy"] for d in one]
    held = [a["held_out"] if isinstance(a, dict) else a for a in held]
    F["cfFiveOne"] = bool(one)
    F["cfFiveOneAllCorrect"] = bool(one) and all(set(r["classified_as"]) == {r["site"]} for d in one for r in d["rows"])
    M["cfFiveOneSeeds"] = word(len(one))
    M["cfFiveOneAccuracy"] = rng([100 * a for a in held])
    M["cfFiveOneRouted"] = rng([100 * d["mixture_mean"] for d in one])
    M["cfFiveOneCorrect"] = rng([100 * d["experts_home_mean"] for d in one])
    for regime in ("deep", "shelf", "shallow"):
        M[f"cfFiveOne{regime.capitalize()}"] = rng([100 * r["mixture"] for d in one for r in d["rows"]
                                                    if SITE_REGIME[r["site"]] == regime])
    J["stage5"] = {f"{lv}/{s}": d for (lv, s), d in s5.items()}

    # ---- write the macros -----------------------------------------------------------------------------------------
    paper = a.paper
    lines = ["% Generated by experiments/paper_c/cur5_macros.py; do not edit by hand.",
             f"% The cur5 training record at {D['generated_at']} (tracker export); unfinished arms are interim."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(M.items())]
    lines += [f"\\newif\\if{k}\\{k}{'true' if v else 'false'}" for k, v in sorted(F.items())]
    (paper / "numbers_cur5.tex").write_text("\n".join(lines) + "\n")

    # ---- table: state of every arm --------------------------------------------------------------------------------
    def state_cell(arm):
        per = stats[arm]
        n = len(L.SEEDS)
        # a seed trained past the threshold to the plateau counts at the threshold
        gate = sum(per[s]["stop"] == "gate" or (per[s]["state"] == "finished" and per[s]["promoted_at"] is not None)
                   for s in L.SEEDS)
        cap = sum(per[s]["stop"] == "cap" and per[s]["promoted_at"] is None for s in L.SEEDS)
        if gate == n:
            return "threshold"
        if cap == n:
            return "step cap"
        if gate + cap == n:
            return f"threshold {gate}, step cap {cap}"
        if not F[f"cf{STEM[arm]}Started"]:
            return "pending"
        done = sum(per[s]["state"] == "finished" for s in L.SEEDS)
        return "interim" + (f" ({done} of {n} ended)" if done else "")

    def cell(arm, key, f=pct):
        v = [stats[arm][s][key] for s in L.SEEDS if stats[arm][s][key] is not None]
        return rng(v, f, "--") if v else "--"

    def last_ten_cell(arm):
        """The last-ten mean: not for an arm that ended at the threshold (its evaluations are a climb, not a level),
        and only when every seed has ten evaluations."""
        per = stats[arm]
        if any(per[s]["stop"] == "gate" for s in L.SEEDS) or any(per[s]["last_ten"] is None for s in L.SEEDS):
            return "--"
        return cell(arm, "last_ten")

    def seeds_cell(arm):
        n = sum(stats[arm][s]["n_evals"] > 0 for s in L.SEEDS)
        return str(n) if n else "--"

    t = ["% Generated by experiments/paper_c/cur5_macros.py; do not edit by hand.",
         "\\begin{tabular}{@{}llllccccc@{}}", "\\toprule",
         "Stage & Starts from & Ended at & Steps ($10^{6}$) & Seeds & First (\\%) & Latest (\\%) & Best (\\%) & Last ten (\\%) \\\\",
         "\\midrule"]
    for arm in L.ARMS:
        t.append(" & ".join([ARM_NAME[arm], ARM_START[arm], state_cell(arm), cell(arm, "steps", msteps), seeds_cell(arm),
                             cell(arm, "first"), cell(arm, "latest"), cell(arm, "best"), last_ten_cell(arm)]) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (paper / "table_cur5_status.tex").write_text("\n".join(t) + "\n")

    # ---- table: per site ------------------------------------------------------------------------------------------
    def trio(level, site, what):
        out = []
        for s in L.PERSITE_SEEDS:
            if site == "atl3":
                if level != "s1x":
                    return "--"
                p = stats["S1"][s]
                out.append(f"\\textbf{{{msteps(p['promoted_at'])}}}" if what == "steps" else pct(p["latest"]))
                continue
            r = persite.get((level, site, s))
            if r is None or (what == "steps" and r["steps_m"] <= 0):
                out.append("--")
            elif what == "steps":
                thr_met = r["promoted_by"] == "threshold"
                v = msteps(r["promoted_at_m"] if thr_met else r["steps_m"])
                out.append(f"\\textbf{{{v}}}" if thr_met else v)
            else:
                out.append(pct(100 * r["success"]) if r["success"] is not None else "--")
        return " / ".join(out) if any(o != "--" for o in out) else "--"

    def aud_cell(site, key):
        v = aud[site][key]
        return "100" if v >= 99.95 else f"{v:.1f}"

    t = ["% Generated by experiments/paper_c/cur5_macros.py; do not edit by hand.",
         "\\begin{tabular}{@{}llccccccc@{}}", "\\toprule",
         " & & \\multicolumn{2}{c}{Detectable area (\\%)} & & \\multicolumn{2}{c}{Stage~1 at the site} & Stage~3 from it & Stage~4b from it \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}\\cmidrule(l){9-9}",
         "Site & Regime & Best depth & 100~m depth & Detection range (km) & Steps ($10^{6}$) & Success (\\%) & Success (\\%) & Success (\\%) \\\\",
         "\\midrule"]
    for site in SITE_ORDER:
        t.append(" & ".join([SITE_NAME[site] + ("$^{\\dagger}$" if site == "atl3" else ""), SITE_REGIME[site],
                             aud_cell(site, "best_depth_pct"), aud_cell(site, "start_depth_pct"),
                             f"{aud[site]['max_range_km']:.1f}", trio("s1x", site, "steps"), trio("s1x", site, "success"),
                             trio("s3f1x", site, "success"), trio("s4bf1x", site, "success")]) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (paper / "table_cur5_persite.tex").write_text("\n".join(t) + "\n")

    # ---- table: change-point selections ---------------------------------------------------------------------------
    rows_sel = [("s2", "Stage~2", "Stage~1"), ("s2d", "Stage~2d", "random initialisation"), ("s3", "Stage~3", "Stage~2"),
                ("s3d", "Stage~3d", "random initialisation"), ("s4b", "Stage~4b", "Stage~2"), ("s4a", "Stage~4a", "Stage~3")]
    t = ["% Generated by experiments/paper_c/cur5_macros.py; do not edit by hand.",
         "\\begin{tabular}{@{}llcccccccc@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{Search} & \\multicolumn{5}{c}{Selected trial} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(l){6-10}",
         "Stage & Trials start from & Steps per trial & Finished & Stopped early & Learning rate & Entropy coefficient & Epochs & Clip & Objective \\\\",
         "\\midrule"]
    for key, name, start in rows_sel:
        if key not in hp:
            t.append(f"{name} & {start} & \\multicolumn{{8}}{{c}}{{{'Stage~3 selection' if key == 's4a' else 'pending'}}} \\\\")
            continue
        h, src = hp[key], hp[key]["_source"]
        se = searches[src["study"]]
        finished = str(se["complete"]) + (f" ({src['n_complete']})" if src["n_complete"] != se["complete"] else "")
        t.append(" & ".join([name, start, sci_steps(1e6 * se["trial_budget_m"]), finished, str(se["pruned"]),
                             sci(h["learning_rate"]), sci(h["ent_coef"]), str(h["ppo_n_epochs"]),
                             f"{h['clip_range']:g}", f"{src['value']:.3f}".rstrip("0").rstrip(".")]) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (paper / "table_cur5_selections.tex").write_text("\n".join(t) + "\n")
    F_bound = {k: hp[k]["_source"]["n_complete"] != searches[hp[k]["_source"]["study"]]["complete"] for k, _, _ in rows_sel if k in hp}
    J["selection_filtered"] = F_bound

    # ---- table: final ranking -------------------------------------------------------------------------------------
    t = ["% Generated by experiments/paper_c/cur5_macros.py; do not edit by hand.",
         "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Objective over five seeds} & \\multicolumn{2}{c}{Promotion threshold} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(l){5-6}",
         "Trial & Interquartile mean & Mean & Lowest seed & Seeds reaching it & Steps ($10^{6}$) \\\\", "\\midrule"]
    for r in rows:
        obj = [p["objective"] for p in r["per_seed"]]
        n_thr = sum(p["threshold_step"] is not None for p in r["per_seed"])
        name = f"\\textbf{{{r['trial']}}}" if r["trial"] == rk["selected_trial"] else str(r["trial"])
        t.append(" & ".join([name, frac(r["iqm_objective"]), frac(r["mean_objective"]), frac(min(obj), 2),
                             f"{n_thr} of {len(obj)}", f"{r['iqm_threshold_steps'] / 1e6:.1f}"]) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    (paper / "table_cur5_reeval.tex").write_text("\n".join(t) + "\n")

    # ---- table: Stage 5 -------------------------------------------------------------------------------------------
    t = ["% Generated by experiments/paper_c/cur5_macros.py; do not edit by hand."]
    if s5:
        t += ["\\begin{tabular}{@{}llccc@{}}", "\\toprule",
              "Policies & Seed & Classifier accuracy (\\%) & Classifier-routed (\\%) & Correct policy (\\%) \\\\", "\\midrule"]
        for level in L.LEVELS:
            for s in L.PERSITE_SEEDS:
                d = s5.get((level, s))
                if d:
                    acc = d["classifier_accuracy"]  # stage5_mixture.py: {"train": ..., "held_out": ...}; the table reports held-out
                    acc = acc["held_out"] if isinstance(acc, dict) else acc
                    t.append(" & ".join([LEVEL_NAME[level], str(s), pct(100 * acc),
                                         pct(100 * d["mixture_mean"]), pct(100 * d["experts_home_mean"])]) + " \\\\")
        t += ["\\bottomrule", "\\end{tabular}"]
    (paper / "table_cur5_stage5.tex").write_text("\n".join(t) + "\n")

    out = HERE / "output" / "cur5_numbers.json"
    out.write_text(json.dumps({"macros": M, "flags": F, "data": J}, indent=1, default=str) + "\n")
    for k, v in sorted(M.items()):
        print(f"  \\{k:32s} {v}")
    print("  flags:", ", ".join(f"{k}={'T' if v else 'F'}" for k, v in sorted(F.items())))
    print("wrote", paper / "numbers_cur5.tex", "and five tables; data in", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
