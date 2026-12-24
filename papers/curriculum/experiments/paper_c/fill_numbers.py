#!/usr/bin/env python
"""Fill the manuscript's number slots from the campaign's outputs.

Writes PaperC_CurriculumSimToReal/numbers.tex, one \\newcommand per slot. A slot whose data have not arrived is
defined as \\pending{<what is missing>}, so the manuscript compiles at every point of the campaign and a red box
marks exactly what is still owed. after_ladder.sh runs this before compiling; it can be re-run at any time.

Usage: fill_numbers.py [--seeds 42 43 44] [--heldout-dir DIR] [--results-root DIR] [--out FILE]
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PAPER_B = REPO / "experiments" / "paper_b"
PAPER = paths.PAPER
DELTA_POINTS = 5  # non-inferiority tolerance in percentage points for H2 and H4, fixed before the campaign ran
GATE = 0.7
SIGMA_TARGET = 1.44  # m/s, forecast table at ATL3 (output/sigma_target.json)
SIGMA_PL = 5.8  # m/s of upper-200 m deviation, the acoustic-significance level of Section IV.B (pilot, 10 % of the field by 6 dB)

LADDER = ["S1_fixed_fixed", "S2_fixed_random", "S3_random_random", "S4_atl3_real", "S5_atl3_day",
          "R1_atl3_lag7", "R2_atl3_lag30", "R3_atl3_lag90", "M1_multisite_lag90", "M2_shelf_rd_lag90"]
SHORT = {s: s.split("_")[0] for s in LADDER}
SITES = {  # key -> (name as in Table tab:sites, class)
    "north_sea": ("Southern North Sea", "shallow"), "yellow_sea": ("Yellow Sea", "shallow"),
    "persian_gulf": ("Persian Gulf", "shallow"), "celtic_sea": ("Celtic Sea", "shelf"),
    "grand_banks": ("Grand Banks", "shelf"), "nw_australia": ("North West Shelf", "shelf"),
    "atl3": ("ATL3", "deep"), "ne_pacific": ("North-East Pacific", "deep"), "indian_ocean": ("Central Indian Ocean", "deep"),
}
try:  # prefer the names the site table itself uses
    import sys
    sys.path.insert(0, str(HERE))
    import sites as _sites  # noqa: E402
    for k, v in SITES.items():
        s = _sites.SITES.get(k, {})
        nm = (s.get("name") or s.get("label") or "").split(" (")[0] if isinstance(s, dict) else None
        if nm:
            SITES[k] = (nm, v[1])
except Exception:  # the fallback names above are those of the manuscript table
    pass
ART = {  # site names as they read after "at" or "on"
    "north_sea": "the Southern North Sea", "yellow_sea": "the Yellow Sea", "persian_gulf": "the Persian Gulf",
    "celtic_sea": "the Celtic Sea", "grand_banks": "the Grand Banks", "nw_australia": "North-west Australia",
    "atl3": "ATL3", "ne_pacific": "the North-east Pacific", "indian_ocean": "the Central Indian Ocean",
}
DEEP_HELDOUT = "indian_ocean"
SHELF_HELDOUT = "grand_banks"
SHELF_TRAIN = ["celtic_sea", "nw_australia"]
SHALLOW = [k for k, v in SITES.items() if v[1] == "shallow"]
WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
REASON = {"battery_exhausted": "battery exhaustion", "hit_seafloor": "seafloor contact", "hit_surface": "surfacing",
          "out_of_bounds": "leaving the domain", "max_steps": "the step limit", "reached_source": "arrival"}


def pending(what: str) -> str:
    return r"\pending{" + what + "}"


def pendingpar(what: str) -> str:
    return r"\pendingpar{" + what + "}"


def pct(x: float) -> str:
    return f"{100 * x:.0f}\\,\\%"


def num(x: float) -> str:
    return f"{100 * x:.0f}"


def msteps(n: float) -> str:
    s = f"{n / 1e6:.1f}"
    return (s[:-2] if s.endswith(".0") else s) + "M"


def hours(s: float) -> str:
    return f"{s / 3600:.1f}~h"


def wilson(c: dict) -> str:
    lo, hi = c["wilson95"]
    return f"(Wilson {num(lo)} to {num(hi)})"


def words(n: int) -> str:
    return WORDS.get(n, str(n))


def join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def separated(a: dict, b: dict) -> bool:
    """True when the Wilson intervals of two cells do not overlap."""
    return a["wilson95"][0] > b["wilson95"][1] or b["wilson95"][0] > a["wilson95"][1]


# --------------------------------------------------------------------------------------------- run bookkeeping
def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def stage_info(run: Path, name: str) -> dict | None:
    d = next(iter(run.glob(f"stage_*_{name}")), None)
    if d is None:
        return None
    st = json.loads((d / "stage_state.json").read_text()) if (d / "stage_state.json").exists() else {}
    wall = gate_step = gate_success = None
    if (d / "eval_history.csv").exists():
        rows = read_csv(d / "eval_history.csv")
        if rows:
            # the wall clock restarts when a stage resumes from a checkpoint: sum the monotonic segments
            wall, prev = 0.0, 0.0
            for r in rows:
                w = float(r["wall_time_s"])
                if w < prev:
                    wall += prev
                prev = w
            wall += prev
            for r in rows:  # the first evaluation at which the gate was passed (stages may train on past it)
                if r.get("promoted", "") == "True":
                    gate_step, gate_success = float(r["stage_step"]), float(r["success_rate"])
                    break
    done = (d / "model.zip").exists() and bool(st.get("completed"))
    steps = st.get("timesteps_used")
    return {"done": done, "promoted": bool(st.get("promoted")) if done else None, "steps": steps,
            "success": st.get("success_rate"), "best": st.get("best_success_rate"), "wall_s": wall,
            "gate_step": gate_step if gate_step is not None else steps, "gate_success": gate_success if gate_success is not None else st.get("success_rate")}


def gates(runs: dict[int, Path], name: str) -> list[tuple[int, dict]]:
    out = []
    for seed, run in runs.items():
        info = stage_info(run, name)
        if info and info["done"] and info["promoted"]:
            out.append((seed, info))
    return out


def trained_on(i: dict) -> bool:
    """True when the stage trained past its gate to a fixed budget (early_stop off)."""
    return i["steps"] is not None and i["gate_step"] is not None and i["steps"] > 1.05 * i["gate_step"]


def gate_phrase(short: str, g: list[tuple[int, dict]]) -> str:
    if len(g) == 1:
        seed, i = g[0]
        if trained_on(i):
            return (f"{short} passed its gate at {msteps(i['gate_step'])} steps with {pct(i['gate_success'])} success for the campaign's seed {seed} "
                    f"and trained on to its full {msteps(i['steps'])} budget, ending at {pct(i['success'])}")
        return f"{short} gated at {msteps(i['steps'])} steps with {pct(i['success'])} success for the campaign's seed {seed}"
    return (f"{short} passed its gate at {join([msteps(i['gate_step']) for _, i in g])} steps for seeds {join([str(s) for s, _ in g])}, "
            f"with {join([pct(i['gate_success']) for _, i in g])} success")


def ceiling_phrase(short: str, i: dict, what: str) -> str:
    return (f"{short} ran its full budget of {msteps(i['steps'])} {what} without reaching its gate, "
            f"ending at {pct(i['success'])} success (best {pct(i['best'])})" if i.get("best") is not None else
            f"{short} ran its full budget of {msteps(i['steps'])} {what} without reaching its gate, ending at {pct(i['success'])} success")


def first_gate(rows: list[dict]) -> tuple[float | None, float | None, float | None]:
    """(first step at or above the gate, first step the gate was sustained, wall-clock seconds at the sustained gate)."""
    look = sustained = wall = None
    for r in rows:
        step, succ = float(r["global_step"]), float(r["success_rate"])
        if look is None and succ >= GATE:
            look = step
        passes = r.get("consecutive_passes", "")
        if sustained is None and passes not in ("", None) and int(float(passes)) >= 2:
            sustained, wall = step, float(r["wall_time_s"])
    return look, sustained, wall


# --------------------------------------------------------------------------------------------- held-out cells
class Cells:
    def __init__(self, root: Path):
        self.root = root

    def get(self, label: str) -> dict | None:
        p = self.root / f"{label}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def atl3(self, seed: int, pol: str, age: str) -> dict | None:
        return self.get(f"s{seed}_{pol}_atl3_eval_{age}")

    def site(self, seed: int, pol: str, site: str, setting: str = "rd") -> dict | None:
        return self.get(f"s{seed}_{pol}_{site}_eval_{setting}_lag90")


def failure_mix(c: dict) -> str:
    fails = [e["reason"] for e in c["episodes"] if not e["success"]]
    if not fails:
        return "no failures"
    counts = {}
    for r in fails:
        counts[r] = counts.get(r, 0) + 1
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:2]
    return join([f"{REASON.get(r, r)} in {num(n / len(fails))}\\,\\% of the failed episodes" for r, n in top])


# --------------------------------------------------------------------------------------------- the slots
def build(seeds: list[int], results_root: Path, cells: Cells, experiment: str = "paperc_ladder",
          ablation_experiment: str = "paperc_ladder_obs51_plainent", second_seed: int | None = None,
          second_experiment: str = "paperc_ladder") -> dict[str, str]:
    m: dict[str, str] = {}
    runs = {s: results_root / experiment / f"seed_{s}" for s in seeds if (results_root / experiment / f"seed_{s}").exists()}
    complete = [s for s, r in runs.items() if all((i := stage_info(r, n)) and i["done"] for n in LADDER)]
    n_complete = len(complete)
    seed0 = seeds[0]

    m["deltatol"] = str(DELTA_POINTS)
    m["nseeds"] = words(n_complete) if n_complete else pending(r"$n_{\mathrm{seeds}}$")
    m["seedsNote"] = (f"for the {words(n_complete)} completed campaign seed{'s' if n_complete > 1 else ''}" if n_complete
                      else pending("multi-seed statistics"))
    if n_complete:
        m["introCampaignSentence"] = (f"The cross-site transfer of the first step and the robustness of the second are reported for "
                                      f"{words(n_complete)} seed{'s' if n_complete > 1 else ''} of the run campaign in Section~\\ref{{sec:results}}, "
                                      "and the between-seed statistics follow as the remaining seeds complete.")
    else:
        m["introCampaignSentence"] = ("Multi-seed statistics, the cross-site transfer of the first step, and the robustness on held-out profiles "
                                      "of the second are " + pending(r"reported from the run campaign of Section~\ref{sec:results}") + ".")

    # episode counts, read from the cells themselves
    any_atl3 = next((c for pol in ("S5", "R3", "S4", "NOMM") for s in seeds if (c := cells.atl3(s, pol, "matched"))), None)
    any_site = next((c for pol in ("R3", "M1", "M2", "DIRECT") for s in seeds for site in SITES if (c := cells.site(s, pol, site))), None)
    m["Neval"] = str(any_atl3["n_episodes"]) if any_atl3 else pending(r"$N_{\mathrm{eval}}$")
    m["Nsite"] = str(any_site["n_episodes"]) if any_site else pending(r"$N_{\mathrm{site}}$")

    # spatial stages, S4, the ramp, M1, M2
    g = {n: gates(runs, n) for n in LADDER}
    if all(g[n] for n in LADDER[:3]):
        parts = []
        for seed in sorted(set(s for n in LADDER[:3] for s, _ in g[n])):
            info = {n: dict(g[n])[seed] for n in LADDER[:3] if seed in dict(g[n])}
            if len(info) == 3:
                cum = sum(i["gate_step"] for i in info.values())
                parts.append(f"seed {seed} passed S1 at {msteps(info[LADDER[0]]['gate_step'])}, S2 at {msteps(info[LADDER[1]]['gate_step'])} "
                             f"and S3 at {msteps(info[LADDER[2]]['gate_step'])} steps, {msteps(cum)} cumulative")
        m["gatesSpatial"] = "(the campaign's " + join(parts) + ")" if parts else pending("multi-seed statistics, S1 to S3")
    else:
        m["gatesSpatial"] = pending("multi-seed statistics, S1 to S3")
    m["gateSfour"] = "(" + gate_phrase("S4", g["S4_atl3_real"]) + ")" if g["S4_atl3_real"] else pending("multi-seed statistics, S4")
    if all(g[n] for n in LADDER[5:8]):
        m["gatesRamp"] = "(" + join([gate_phrase(SHORT[n], g[n]).replace(" for the campaign's seed " + str(g[n][0][0]), "") for n in LADDER[5:8]]) + \
                         f", for the campaign's seed {g[LADDER[7]][0][0]})"
    else:
        m["gatesRamp"] = pending("multi-seed statistics, estimate-age ramp")

    # wall-clock of the curriculum path against the direct Range-independent run of the same seed
    direct_dir = results_root / "atl3_cached_direct" / f"seed_{seed0}" / "stage_0_atl3_cached_direct"
    direct_rows = read_csv(direct_dir / "eval_history.csv") if (direct_dir / "eval_history.csv").exists() else []
    d_look, d_sust, d_wall = first_gate(direct_rows) if direct_rows else (None, None, None)
    run0 = runs.get(seed0)
    infos = {n: stage_info(run0, n) for n in LADDER[:4]} if run0 else {}
    if run0 and all(i and i["done"] and i["promoted"] and i["wall_s"] for i in infos.values()) and d_wall:
        sph = sum(infos[n]["wall_s"] for n in LADDER[:3])
        m["wallclockCompare"] = (f"on seed {seed0} the three Spherical stages took {hours(sph)} of wall-clock and S4 {hours(infos[LADDER[3]]['wall_s'])}, "
                                 f"{hours(sph + infos[LADDER[3]]['wall_s'])} to the S4 gate, against {hours(d_wall)} for the direct Range-independent run "
                                 f"of the same seed to sustain the gate at {msteps(d_sust)} steps")
    else:
        m["wallclockCompare"] = pending("wall-clock comparison, curriculum path against direct Range-independent")
    if run0 and infos.get(LADDER[3]) and infos[LADDER[3]]["done"] and infos[LADDER[3]]["promoted"] and d_look:
        m["gateCompareNote"] = (f"On the campaign's seed {seed0} the direct run first reached the gate at {msteps(d_look)} steps and sustained it from "
                                f"{msteps(d_sust)}, and S4 passed at {msteps(infos[LADDER[3]]['steps'])}.")
    else:
        m["gateCompareNote"] = pending("multi-seed statistics")

    # the direct Range-independent seeds of the MARLIN paper, as archived here
    looks, susts = [], []
    for d in sorted((results_root / "atl3_cached_direct").glob("seed_*/stage_0_atl3_cached_direct/eval_history.csv")):
        lk, su, _ = first_gate(read_csv(d))
        if lk:
            looks.append(lk)
        if su:
            susts.append(su)
    if len(susts) >= 2:
        m["gateDirectRI"] = (f"{msteps(statistics.median(susts))} steps (median of {words(len(susts))} policies, "
                             f"{msteps(min(susts))} to {msteps(max(susts))})")
    else:
        m["gateDirectRI"] = pending("gate step, ten seeds")

    # zero-shot S4 on the final task
    s4m, s4l = cells.atl3(seed0, "S4", "matched"), cells.atl3(seed0, "S4", "lag90")
    if s4m and s4l:
        m["zeroshotSfour"] = (f"{pct(s4m['success_rate'])} with the matched estimate and {pct(s4l['success_rate'])} with estimates up to 90 days old "
                              f"on the ATL3 held-out block")
    else:
        m["zeroshotSfour"] = pending("zero-shot success on the final task at S4 completion")

    # degradation (H1)
    ages = [("matched", "the matched estimate"), ("lag7", "7"), ("lag30", "30"), ("lag90", "90")]
    s5 = {a: cells.atl3(seed0, "S5", a) for a, _ in ages}
    s4 = {a: cells.atl3(seed0, "S4", a) for a, _ in ages}
    if all(s5.values()):
        n = s5["matched"]["n_episodes"]
        drop = 100 * (s5["matched"]["success_rate"] - s5["lag90"]["success_rate"])
        pts = f"{drop:.0f} point{'' if round(drop) == 1 else 's'}"
        h1 = (f"H1 is supported: the loss of {pts} from the matched estimate to the 90-day estimate exceeds the tolerance and the Wilson intervals separate"
              if drop >= DELTA_POINTS and separated(s5["matched"], s5["lag90"]) else
              f"H1 is weakly supported: success is {pts} lower at 90 days than matched, beyond the tolerance, but the Wilson intervals overlap"
              if drop >= DELTA_POINTS else
              f"H1 is not supported: the S5 policy loses only {pts} from the matched estimate to the 90-day estimate, within the {DELTA_POINTS}-point tolerance and the Wilson width, so ageing the estimate it observes does not degrade it")
        txt = (f"On the ATL3 held-out block the S5 policy of seed {seed0}, trained with the day's profile observed and never with a mismatch, "
               f"succeeded in {pct(s5['matched']['success_rate'])} of {n} episodes with the matched estimate {wilson(s5['matched'])}, "
               f"and in {num(s5['lag7']['success_rate'])}, {num(s5['lag30']['success_rate'])} and {pct(s5['lag90']['success_rate'])} "
               f"with estimates up to 7, 30 and 90 days old {wilson(s5['lag90']).replace('(Wilson', '(Wilson at 90 days')}.\n{h1}.")
        if all(s4.values()):
            txt += (f"\nThe S4 policy, which observed only the median profile, scored {pct(s4['matched']['success_rate'])} with the matched estimate "
                    f"and {pct(s4['lag90']['success_rate'])} at 90 days, so the estimate it never used neither helps nor hurts it beyond the Wilson width.")
        m["parDegradation"] = txt
    else:
        m["parDegradation"] = pendingpar("Degradation: success of the S5 policy on the ATL3 held-out block with the matched estimate and with estimates up to 7, 30 and 90 days old, with the H1 outcome.")

    # recovery (H2)
    r3 = {a: cells.atl3(seed0, "R3", a) for a, _ in ages}
    nomm = {a: cells.atl3(seed0, "NOMM", a) for a, _ in ages}
    if all(r3.values()):
        txt = (f"The mismatch-trained R3 policy scored {pct(r3['matched']['success_rate'])} with the matched estimate and "
               f"{num(r3['lag7']['success_rate'])}, {num(r3['lag30']['success_rate'])} and {pct(r3['lag90']['success_rate'])} at 7, 30 and 90 days "
               f"{wilson(r3['lag90']).replace('(Wilson', '(Wilson at 90 days')}.")
        if all(nomm.values()):
            better = all(r3[a]["success_rate"] > nomm[a]["success_rate"] for a in ("lag7", "lag30", "lag90"))
            tol = r3["matched"]["success_rate"] >= nomm["matched"]["success_rate"] - DELTA_POINTS / 100
            gap90 = 100 * (r3["lag90"]["success_rate"] - nomm["lag90"]["success_rate"])
            txt += (f"\nThe no-mismatch ablation, S5 continued for the ramp's realised budget with the day's profile observed, scored "
                    f"{pct(nomm['matched']['success_rate'])} matched and {num(nomm['lag7']['success_rate'])}, {num(nomm['lag30']['success_rate'])} and "
                    f"{pct(nomm['lag90']['success_rate'])} at 7, 30 and 90 days, a difference of {gap90:+.0f} points at 90 days"
                    f"{' with separated Wilson intervals' if separated(r3['lag90'], nomm['lag90']) else ' within the Wilson width'}.")
            if better and tol:
                txt += f"\nH2 is supported: R3 exceeds the ablation at every age and gives up no more than {DELTA_POINTS} points with the matched estimate."
            elif better:
                txt += f"\nH2 holds under aged estimates but R3 gives up more than {DELTA_POINTS} points with the matched estimate, so the tolerance clause fails."
            else:
                txt += "\nH2 is not supported: the ablation matches or exceeds R3 at one or more ages."
        else:
            txt += "\n" + pending("the no-mismatch ablation at equal budget under the same ages, with the H2 outcome")
        if all(s4.values()):
            txt += (f"\nBoth stand against the S4 policy's {pct(s4['matched']['success_rate'])} matched and {pct(s4['lag90']['success_rate'])} at 90 days.")
        m["parRecovery"] = txt
    else:
        m["parRecovery"] = pendingpar("Recovery: the R3 policy against the no-mismatch ablation at equal budget under the same ages, with the H2 outcome, and both against the S4 policy.")

    sig_pl_reached = None  # set by the growth-curve block when the record is available
    # where the reference deviations fall on the age axis, through the growth curve of Section IV.C
    dev_path = HERE / "output" / "deviation_atl3_record.json"
    if dev_path.exists():
        dev = json.loads(dev_path.read_text())
        centres, means_full, means_up = dev["lag_bin_centres_days"], dev["temporal_full_mean"], dev["temporal_upper200_mean"]

        def crossing(level: float, means: list[float]) -> float | None:
            for k in range(1, len(centres)):
                if means[k - 1] < level <= means[k]:
                    f = (level - means[k - 1]) / (means[k] - means[k - 1])
                    return math.exp(math.log(centres[k - 1]) + f * (math.log(centres[k]) - math.log(centres[k - 1])))
            return None if means[0] < level else centres[0]

        def success_at(lag: float, pol: dict) -> str:
            xs, ys = [0.0, 7.0, 30.0, 90.0], [pol[a]["success_rate"] for a, _ in ages]
            if lag > xs[-1]:
                return f"beyond the oldest estimate tested, where success was {pct(ys[-1])}"
            for i in range(1, 4):
                if lag <= xs[i]:
                    f = (lag - xs[i - 1]) / (xs[i] - xs[i - 1])
                    return f"about {pct(ys[i - 1] + f * (ys[i] - ys[i - 1]))} by interpolation between the cells at {xs[i - 1]:.0f} and {xs[i]:.0f} days"
            return pct(ys[-1])

        lt, lp = crossing(SIGMA_TARGET, means_full), crossing(SIGMA_PL, means_up)
        sig_pl_reached = lp is not None
        txt = "Read through the growth curve of Section~\\ref{sec:mismatch_growth}, the mean full-column deviation between two ATL3 states "
        txt += (f"reaches \\sigtarget{{}} ({SIGMA_TARGET:.2f}~$\\mathrm{{m\\,s^{{-1}}}}$) at a lag of about {lt:.0f} days" if lt else
                f"stays below \\sigtarget{{}} ({SIGMA_TARGET:.2f}~$\\mathrm{{m\\,s^{{-1}}}}$) at every lag in the record")
        txt += (f", and the upper-200~m deviation reaches \\sigacc{{}} ({SIGMA_PL:.1f}~$\\mathrm{{m\\,s^{{-1}}}}$) at about {lp:.0f} days." if lp else
                f", and the upper-200~m deviation does not reach \\sigacc{{}} ({SIGMA_PL:.1f}~$\\mathrm{{m\\,s^{{-1}}}}$) within the record, "
                f"levelling at {max(means_up):.1f}~$\\mathrm{{m\\,s^{{-1}}}}$ beyond a year.")
        if lt and all(s5.values()) and all(r3.values()):
            txt += f"\nAt the age of \\sigtarget{{}} the S5 policy's success is {success_at(lt, s5)}, and the R3 policy's {success_at(lt, r3)}."
        elif lt:
            txt += "\n" + pending("success of the S5 and R3 policies at that age")
        m["parSigmaAges"] = txt
    else:
        m["parSigmaAges"] = pendingpar(r"Where \sigtarget{} and \sigacc{} fall on the age axis, read through the growth curve of Section~\ref{sec:mismatch_growth}, and success at those ages.")

    # M1 (H4)
    sc = lambda pol, site, setting="rd": cells.site(seed0, pol, site, setting)  # noqa: E731
    if g["M1_multisite_lag90"] or stage_info(run0, "M1_multisite_lag90") if run0 else False:
        i = stage_info(run0, "M1_multisite_lag90")
        head = ("On its four-site task, " + gate_phrase("M1", g["M1_multisite_lag90"]) if g["M1_multisite_lag90"] else
                "On its four-site task, " + ceiling_phrase("M1", i, "steps") if i and i["done"] else
                pending("M1 gate statistics"))
        m1a, r3a, m1i, r3i = sc("M1", "atl3"), sc("R3", "atl3"), sc("M1", DEEP_HELDOUT), sc("R3", DEEP_HELDOUT)
        if all((m1a, r3a, m1i, r3i)):
            exceeds = m1i["success_rate"] > r3i["success_rate"]
            tol = m1a["success_rate"] >= r3a["success_rate"] - DELTA_POINTS / 100
            h4 = ("H4 is supported" if exceeds and tol else "H4 holds at the held-out deep site but M1 gives up more than the tolerance at ATL3"
                  if exceeds else "H4 is not supported: M1 does not exceed R3 at the held-out deep site")
            body = (f"In the Range-dependent setting with estimates up to 90 days old, M1 scored {pct(m1a['success_rate'])} on the ATL3 held-out block "
                    f"against {pct(r3a['success_rate'])} for R3, and {pct(m1i['success_rate'])} on {ART[DEEP_HELDOUT]} held-out block "
                    f"against {pct(r3i['success_rate'])} {wilson(m1i).replace('(Wilson', '(Wilson for M1')}.\n{h4}"
                    f"{' with separated Wilson intervals at the held-out site' if exceeds and separated(m1i, r3i) else ''}.")
        else:
            body = pending("the M1 policy on the ATL3 and Central Indian Ocean held-out blocks, with the H4 outcome")
        m["parMone"] = head + ".\n" + body
    else:
        m["parMone"] = pendingpar("M1 gate statistics, and the M1 policy on the ATL3 and Central Indian Ocean held-out blocks, with the H4 outcome.")

    # M2 (H5)
    if run0 and stage_info(run0, "M2_shelf_rd_lag90"):
        i = stage_info(run0, "M2_shelf_rd_lag90")
        head = ("On the two shelf training sites, " + gate_phrase("M2", g["M2_shelf_rd_lag90"]) if g["M2_shelf_rd_lag90"] else
                "On the two shelf training sites, " + ceiling_phrase("M2", i, "Range-dependent steps") if i["done"] else pending("M2 gate statistics"))
        cellsM2 = {s: (sc("M2", s), sc("DIRECT", s)) for s in SHELF_TRAIN + [SHELF_HELDOUT]}
        if all(a and b for a, b in cellsM2.values()):
            beats = all(a["success_rate"] > b["success_rate"] for a, b in cellsM2.values())
            body = ("On the shelf training sites M2 scored " + join([f"{pct(cellsM2[s][0]['success_rate'])} at {ART[s]}" for s in SHELF_TRAIN]) +
                    " against " + join([pct(cellsM2[s][1]["success_rate"]) for s in SHELF_TRAIN]) + " for the direct ATL3 policy, and on the held-out "
                    f"{SITES[SHELF_HELDOUT][0]} block {pct(cellsM2[SHELF_HELDOUT][0]['success_rate'])} against {pct(cellsM2[SHELF_HELDOUT][1]['success_rate'])} "
                    f"{wilson(cellsM2[SHELF_HELDOUT][0]).replace('(Wilson', '(Wilson for M2')}.\n"
                    + ("H5 is supported: M2 exceeds the direct policy at all three shelf sites." if beats else
                       "H5 is not supported: the direct policy matches or exceeds M2 at one or more shelf sites."))
        else:
            body = pending("the M2 policy on the shelf training sites and the Grand Banks held-out block against the direct policy, with the H5 outcome")
        m["parMtwo"] = head + ".\n" + body
    else:
        m["parMtwo"] = pendingpar("M2 gate statistics on the two shelf training sites, and the M2 policy on the Grand Banks held-out block, with the H5 outcome.")

    # the nine-site matrix (H6)
    pols = ["DIRECT", "R3", "M1", "M2"]
    names = {"DIRECT": "the direct ATL3 policy", "R3": "R3", "M1": "M1", "M2": "M2"}
    mat = {p: {s: sc(p, s) for s in SITES} for p in pols}
    have = [p for p in pols if all(mat[p].values())]
    if len(have) >= 2 and "DIRECT" in have:
        def row(p: str, cls: str) -> str:
            return join([f"{num(mat[p][s]['success_rate'])}" for s in SITES if SITES[s][1] == cls])
        lines = [f"Figure~\\ref{{fig:crosssite}} gives the matrix for seed {seed0}."]
        for cls, label in (("deep", "deep sites (ATL3, North-East Pacific, Central Indian Ocean)"), ("shelf", "shelf sites (Celtic Sea, Grand Banks, North West Shelf)"),
                           ("shallow", "shallow sites (Southern North Sea, Yellow Sea, Persian Gulf)")):
            lines.append("On the " + label + " success was " + join([f"{row(p, cls)}\\,\\% for {names[p]}" for p in have]) + ".")
        best_shallow = max((mat[p][s]["success_rate"], p, s) for p in have if p != "DIRECT" for s in SHALLOW)
        floor = max(mat["DIRECT"][s]["success_rate"] for s in SHALLOW)
        h6 = (f"H6 holds: no ladder policy exceeds the direct policy's best shallow-site score of {pct(floor)} by more than {DELTA_POINTS} points, the best being "
              f"{names[best_shallow[1]]} at {pct(best_shallow[0])} on the {SITES[best_shallow[2]][0]}." if best_shallow[0] <= floor + DELTA_POINTS / 100 else
              f"H6 does not hold: {names[best_shallow[1]]} reaches {pct(best_shallow[0])} on the {SITES[best_shallow[2]][0]}, against the direct policy's best shallow-site score of {pct(floor)}.")
        lines.append(h6)
        for p in have:
            failing = [s for s in SITES if mat[p][s]["success_rate"] < 0.5]
            if failing:
                pooled = {"episodes": [e for s in failing for e in mat[p][s]["episodes"]]}
                lines.append(f"Where {names[p]} fails ({join([SITES[s][0] for s in failing])}), the failures are {failure_mix(pooled)}.")
        m["parSiteMatrix"] = "\n".join(lines)
    else:
        m["parSiteMatrix"] = pendingpar("The nine-site matrix: the MARLIN direct policies, R3, M1 and M2, scored in the Range-dependent setting over the real seabed of each site, with the shallow-row floor and the H6 outcome, and what the policies do at the sites where they fail.")

    # retention audit: after each promotion the runner scores the policy on every earlier stage's task
    def retention(run: Path, name: str) -> dict | None:
        d = next(iter(run.glob(f"stage_*_{name}")), None) if run else None
        f = d / "retention.json" if d else None
        return json.loads(f.read_text()) if f and f.exists() else None

    r4 = retention(run0, LADDER[3]) if run0 else None
    if r4 and LADDER[2] in r4:
        m["retentionSfour"] = (f"the S4 policy keeps {pct(r4[LADDER[2]]['success_rate'])} on the S3 task and "
                               f"{pct(r4[LADDER[1]]['success_rate'])} on S2's" if LADDER[1] in r4 else
                               f"the S4 policy keeps {pct(r4[LADDER[2]]['success_rate'])} on the S3 task")
    else:
        m["retentionSfour"] = pending("retention of spatial-stage performance after S4")
    audits = [(n, retention(run0, n)) for n in LADDER[1:]] if run0 else []
    audits = [(n, a) for n, a in audits if a]
    if len(audits) >= 2:
        tasks = [n for n in LADDER if any(n in a for _, a in audits)]
        rows = []
        for n, a in audits:
            row_cells = [f"{num(a[t]['success_rate'])}" if t in a else "--" for t in tasks]
            rows.append(SHORT[n] + " & " + " & ".join(row_cells) + r" \\")
        complete = all(n in dict(audits) for n in LADDER[1:])
        table = ("\\begin{table}[!t]\n  \\centering\n  \\caption{Retention audit of the campaign's seed " + str(seed0) + ": success of each promoted policy (rows) "
                 "on the task of every earlier stage (columns), 100 episodes per cell" + ("" if complete else ", for the stages completed so far") +
                 ".}\n  \\label{tab:retention}\n  \\small\n  \\begin{tabular}{l" + "c" * len(tasks) + "}\n  \\toprule\n  Policy & " +
                 " & ".join(SHORT[t] + " task" for t in tasks) + r" \\" + "\n  \\midrule\n  " + "\n  ".join(rows) + "\n  \\bottomrule\n  \\end{tabular}\n\\end{table}")
        spatial = [(n, a[LADDER[2]]["success_rate"]) for n, a in audits if LADDER[2] in a]
        if spatial:
            lo_n, lo_v = min(spatial, key=lambda kv: kv[1])
            summary = (f"Table~\\ref{{tab:retention}} gives the audit: after each promotion the policy was re-evaluated on every earlier stage's task.\n"
                       f"The spatial task of S3 is retained at {pct(lo_v)} or better by every later policy" +
                       (f", the lowest being {SHORT[lo_n]}." if len(spatial) > 1 else "."))
        else:
            summary = "Table~\\ref{tab:retention} gives the audit for the stages completed so far."
        m["parRetentionMatrix"] = summary + "\n" + table
    else:
        m["parRetentionMatrix"] = pendingpar("Retention matrix across the full ladder including M1 and M2.")

    deep = [s_ for s_ in SITES if SITES[s_][1] == "deep"]
    shelf3 = SHELF_TRAIN + [SHELF_HELDOUT]
    # the sensitivity probe: the policy handed a profile unrelated to the truth (Munk, encoded as zeros; or a random pool profile)
    probes = {pol: {k: cells.get(f"s{seed0}_{pol}_atl3_eval_probe_{k}") for k in ("munk", "shuffled")} for pol in ("S5", "R3", "NOMM", "M1")}
    matched_of = {"S5": s5.get("matched"), "R3": r3.get("matched"), "NOMM": nomm.get("matched"), "M1": cells.get(f"s{seed0}_M1_atl3_eval_matched")}
    lines = []
    for pol in ("S5", "R3", "NOMM", "M1"):
        mt, pm, ps_ = matched_of.get(pol), probes[pol]["munk"], probes[pol]["shuffled"]
        if mt and pm and ps_:
            who = {"S5": "the S5 policy", "R3": "the R3 policy", "NOMM": "the no-mismatch ablation", "M1": "the M1 policy"}[pol]
            lines.append(f"{who} scored {pct(mt['success_rate'])} with its own estimate, "
                         f"{pct(ps_['success_rate'])} handed a random profile from the record, and {pct(pm['success_rate'])} handed the Munk reference")
    shelf_probe = {s_: (cells.get(f"s{seed0}_M2_{s_}_eval_rd_matched"), cells.get(f"s{seed0}_M2_{s_}_eval_rd_probe_munk")) for s_ in shelf3}
    if lines:
        txt = "A sensitivity probe asks whether any policy reads the profile it is given: " + join(lines).replace("the the ", "the ") + "."
        r3m, r3p = matched_of.get("R3"), probes["R3"]
        if r3m and r3p["munk"] and r3p["shuffled"]:
            if abs(r3m["success_rate"] - r3p["shuffled"]["success_rate"]) < DELTA_POINTS / 100 and r3m["success_rate"] - r3p["munk"]["success_rate"] >= DELTA_POINTS / 100:
                txt += ("\nThe R3 policy is therefore indifferent to which real profile of the site it is handed and falls to the S5 level only when the profile is not one of the site's at all, "
                        "so it reads the profile as a label of the ocean it is in and not as the state of that ocean, which is what the acoustics of this site at 15~Hz would lead a policy to learn.")
            elif r3m["success_rate"] - r3p["shuffled"]["success_rate"] >= DELTA_POINTS / 100:
                txt += "\nThe R3 policy loses success when handed the wrong real profile, so it does read the estimate it is given."
            else:
                txt += "\nNo probe moves the R3 policy, so it does not use the profile component at all."
        if all(a and b for a, b in shelf_probe.values()):
            txt += ("\nOn the shelf the M2 policy scored " + join([f"{num(a['success_rate'])} against {num(b['success_rate'])}\\,\\% at {ART[s_]}" for s_, (a, b) in shelf_probe.items()])
                    + " with its own estimate against the Munk reference, under the Range-dependent setting.")
        m["parProbe"] = txt
    else:
        m["parProbe"] = pendingpar("The sensitivity probe: each policy handed a random profile of the site and the Munk reference, against its own estimate.")

    # the curriculum against training alone: the direct runs on the R3, M1 and M2 tasks (goal c)
    def direct_rows(exp: str, stage_name: str):
        d = next(iter((results_root / exp / f"seed_{seed0}").glob(f"stage_*_{stage_name}")), None)
        return read_csv(d / "eval_history.csv") if d and (d / "eval_history.csv").exists() else []

    def at_step(rows, step):  # success at the last evaluation at or before `step` stage steps
        best = None
        for r in rows:
            if float(r["stage_step"]) <= step:
                best = r
        return best

    parts = []
    for short, stage_name, dexp, dstage, budget in (("R3", LADDER[7], "paperc_direct_r3", "direct_R3_atl3_lag90", 40e6), ("M1", LADDER[8], "paperc_direct_m1", "direct_M1_multisite_lag90", 40e6), ("M2", LADDER[9], "paperc_direct_m2", "direct_M2_shelf_rd_lag90", 10e6)):
        rows = direct_rows(dexp, dstage)
        lad = stage_info(run0, stage_name) if run0 else None
        if not rows or not lad or not lad["done"]:
            continue
        last = rows[-1]; reached = float(last["stage_step"]) >= budget
        gate_row = next((r for r in rows if r.get("promoted") == "True"), None)
        atb = at_step(rows, budget)
        txt = f"On the {short} task the policy trained from scratch "
        if gate_row:
            txt += f"passed the gate at {msteps(float(gate_row['stage_step']))} steps"
        else:
            txt += f"had not passed the gate by {msteps(float(last['stage_step']))} steps (best {pct(max(float(r['success_rate']) for r in rows))})"
        if atb and reached:
            txt += f", scored {pct(float(atb['success_rate']))} at the ladder's stage budget of {msteps(budget)}"
        txt += f", and the ladder's stage, warm-started after {msteps(stage_info(run0, stage_name)['steps'] and sum((stage_info(run0, n_) or {}).get('steps') or 0 for n_ in LADDER[:LADDER.index(stage_name)]))} steps of earlier stages, " + (f"passed its gate at {msteps(lad['gate_step'])} steps and ended at {pct(lad['success'])}" if lad["promoted"] else f"ended at {pct(lad['success'])} without passing the gate") + "."
        if not reached:
            txt += f" The direct run is at {msteps(float(last['stage_step']))} of its {msteps(float(last['stage_step']) if False else budget)} matched budget."
        parts.append(txt)
    m["parDirect"] = "\n".join(parts) if parts else pendingpar("The direct baselines on the R3, M1 and M2 tasks against the ladder's stages: gate, success at the matched budget, and at the full budget.")

    # success against the realised mismatch: the flip-fraction bins of robustness_curve.py at ATL3
    rb = HERE / "output" / "robustness_atl3_15hz_sl190.json"
    if rb.exists():
        d = json.loads(rb.read_text()); g = d["groups"]
        def ends(name):
            bins = [b for b in g[name]["by_flip"] if b["n"] >= 8 and b["lo"] >= 0]
            return (bins[0], bins[-1]) if bins else (None, None)
        s5a, s5b = ends("S5") if "S5" in g else (None, None); r3a, r3b = ends("R3") if "R3" in g else (None, None)
        if s5a and r3a:
            txt = (f"Binned instead by the fraction of the field on which detection flips between the day's profile and the estimate (Fig.~\\ref{{fig:robustness_curve}}), "
                   f"the S5 policy's success falls from {pct(s5a['success'])} where fewer than {s5a['hi']*100:.0f}\\,\\% of the field flips to {pct(s5b['success'])} where {s5b['lo']*100:.0f} to {s5b['hi']*100:.0f}\\,\\% does "
                   f"(Wilson {num(s5b['wilson95'][0])} to {num(s5b['wilson95'][1])}, {s5b['n']} episodes), while the R3 policy stays between {pct(min(b['success'] for b in g['R3']['by_flip'] if b['n'] >= 8 and b['lo'] >= 0))} and {pct(max(b['success'] for b in g['R3']['by_flip'] if b['n'] >= 8 and b['lo'] >= 0))} in every bin.")
            if "NOMM" in g:
                nb = [b for b in g["NOMM"]["by_flip"] if b["n"] >= 8 and b["lo"] >= 0]
                if nb:
                    txt += f"\nThe no-mismatch ablation at equal budget stays between {pct(min(b['success'] for b in nb))} and {pct(max(b['success'] for b in nb))}, so the flatness is a property of the longer-trained policies and not of the mismatch stages."
            txt += "\nThe age of the estimate is therefore a coarse proxy for the mismatch: what degrades the untrained policy is how much of the field the mismatch moves, which at this site exceeds a tenth of the field in a few percent of episodes."
            m["parRobustnessBins"] = txt
        else:
            m["parRobustnessBins"] = pendingpar("Success against the realised mismatch (flip-fraction bins).")
    else:
        m["parRobustnessBins"] = pendingpar("Success against the realised mismatch (flip-fraction bins).")

    # the mismatch test where the variability is large: the shelf sites, matched estimate against one up to 90 days old
    m2m = {s_: cells.get(f"s{seed0}_M2_{s_}_eval_rd_matched") for s_ in shelf3}
    m2l = {s_: cells.site(seed0, "M2", s_, "rd") for s_ in shelf3}
    m1m = {s_: cells.get(f"s{seed0}_M1_{s_}_eval_ri_matched") for s_ in shelf3}
    m1l = {s_: cells.get(f"s{seed0}_M1_{s_}_eval_ri_lag90") for s_ in shelf3}
    if all(m2m.values()) and all(m2l.values()):
        diffs = {s_: 100 * (m2m[s_]["success_rate"] - m2l[s_]["success_rate"]) for s_ in shelf3}
        worst = max(diffs.items(), key=lambda kv: kv[1])
        sep = [s_ for s_ in shelf3 if separated(m2m[s_], m2l[s_])]
        lines = ["On the shelf, where the site's own variability is three to ten times ATL3's (Table~\\ref{tab:sites}), the M2 policy scored "
                 + join([f"{num(m2m[s_]['success_rate'])}\\,\\% with the matched estimate against {num(m2l[s_]['success_rate'])}\\,\\% with one up to 90 days old at {ART[s_]}" for s_ in shelf3]) + "."]
        if worst[1] >= DELTA_POINTS and sep:
            lines.append(f"The age of the estimate costs up to {worst[1]:.0f} points, at the {SITES[worst[0]][0]}, with separated Wilson intervals at {join([SITES[s_][0] for s_ in sep])}, so on the shelf the mismatch does reach the policy.")
        elif worst[1] >= DELTA_POINTS:
            lines.append(f"The age of the estimate costs up to {worst[1]:.0f} points, at the {SITES[worst[0]][0]}, but within the Wilson width at every site, so the shelf test needs more episodes before it can separate the ages.")
        else:
            lines.append(f"The age of the estimate changes success by at most {abs(worst[1]):.0f} points at any of the three sites, within the Wilson width, so even on the shelf the estimate's age does not move success at this episode count.")
        if all(m1m.values()) and all(m1l.values()):
            lines.append("The Range-independent M1 policy on the same sites scored " + join([f"{num(m1m[s_]['success_rate'])} against {num(m1l[s_]['success_rate'])}\\,\\% at {ART[s_]}" for s_ in shelf3]) + ".")
        lines.append("This test is confounded by the encoding of Section~\\ref{sec:obs}: on the shelf most profile samples saturate, so the policy can see that its estimate is a shelf profile but not which one, and a mismatch it cannot read cannot change what it does.")
        m["parShelfMismatch"] = "\n".join(lines)
    else:
        m["parShelfMismatch"] = pendingpar("The mismatch test on the shelf sites: the M2 and M1 policies with the matched estimate against estimates up to 90 days old.")

    # the observation ablation (H7): the same ladder with the 51-D vector, same seed
    def pcts(vals: list[float]) -> str:
        return join([num(v) for v in vals]) + "\\,\\%"

    ab_run = results_root / ablation_experiment / f"seed_{seed0}"
    ab = {p_: {s_: cells.site(seed0, p_ + "obs51", s_) for s_ in SITES} for p_ in ("R3", "M1", "M2")}
    have_ab = [p_ for p_ in ("M1", "M2") if all(ab[p_][s_] and mat[p_][s_] for s_ in SHELF_TRAIN + [SHELF_HELDOUT, DEEP_HELDOUT])]
    if have_ab:
        lines = []
        s4_ab, s4_full = (stage_info(ab_run, LADDER[3]) if ab_run.exists() else None), (stage_info(run0, LADDER[3]) if run0 else None)
        if s4_ab and s4_ab["done"] and s4_full and s4_full["done"] and s4_ab["gate_step"] and s4_full["gate_step"]:
            how = ("faster" if s4_ab["gate_step"] < s4_full["gate_step"] else "more slowly" if s4_ab["gate_step"] > s4_full["gate_step"] else "at the same step")
            lines.append(f"The observation ablation, the same ladder on seed {seed0} with the 51-dimensional vector of the MARLIN policies, settled into the "
                         f"real environment {how}, passing S4 at {msteps(s4_ab['gate_step'])} steps against {msteps(s4_full['gate_step'])} with the expanded vector.")
        for st_name, short_ in ((LADDER[8], "M1"), (LADDER[9], "M2")):
            i_ab = stage_info(ab_run, st_name) if ab_run.exists() else None
            if i_ab and i_ab["done"] and i_ab["promoted"] is False:
                lines.append(f"Its {short_} ran its full budget without reaching the gate, ending at {pct(i_ab['success'])} (best {pct(i_ab['best'])}), and the ladder continued regardless so that the comparison could be made.")
        ok_all = True
        for p_ in have_ab:
            full = [mat[p_][s_]["success_rate"] for s_ in SHELF_TRAIN + [SHELF_HELDOUT]]; abl = [ab[p_][s_]["success_rate"] for s_ in SHELF_TRAIN + [SHELF_HELDOUT]]
            fd, ad = mat[p_][DEEP_HELDOUT]["success_rate"], ab[p_][DEEP_HELDOUT]["success_rate"]
            beats = all(f_ > a_ for f_, a_ in zip(full, abl)) and fd > ad
            ok_all = ok_all and beats
            shelf_names = join([SITES[s_][0] for s_ in SHELF_TRAIN + [SHELF_HELDOUT]])
            lines.append(f"On the shelf sites ({shelf_names}) {names[p_]} scored {pcts(full)} with the expanded observation against "
                         f"{pcts(abl)} without it, and on the held-out deep site {pct(fd)} against {pct(ad)}.")
        deep_full = [mat[p_][s_]["success_rate"] for p_ in have_ab for s_ in deep if mat[p_][s_]]
        deep_ab = [ab[p_][s_]["success_rate"] for p_ in have_ab for s_ in deep if ab[p_][s_]]
        if ok_all:
            lines.append("H7 is supported: the environmental features, not the site set alone, carry the transfer.")
        else:
            lines.append("H7 is not supported: the ablation matches or exceeds the expanded observation on the shelf, so the shelf capability comes from training across sites and not from the features.")
            if deep_full and deep_ab and sum(deep_full) / len(deep_full) > sum(deep_ab) / len(deep_ab) + DELTA_POINTS / 100:
                lines.append(f"What the features do buy is the deep sites: across the three deep sites the policies with the expanded observation average {pct(sum(deep_full) / len(deep_full))} against {pct(sum(deep_ab) / len(deep_ab))} without it, "
                             "so a policy that can see the water depth keeps its deep-water behaviour while learning the shelf, and one that cannot gives it up.")
        m["parObsAblation"] = "\n".join(lines)
    else:
        m["parObsAblation"] = pendingpar("The observation ablation (H7): the same ladder with the 51-dimensional vector on the shelf sites and the held-out deep site.")

    # a second seed of the ladder, possibly the warm-up variant, for the between-seed statement
    if second_seed is not None:
        s2 = second_seed
        run2 = results_root / second_experiment / f"seed_{s2}"
        c2 = lambda pol, site: cells.site(s2, pol, site)  # noqa: E731
        a2 = {a: cells.atl3(s2, "S5", a) for a, _ in ages}; r2 = {a: cells.atl3(s2, "R3", a) for a, _ in ages}; n2 = {a: cells.atl3(s2, "NOMM", a) for a, _ in ages}
        m2_2 = {s_: c2("M2", s_) for s_ in SITES}; m1_2 = {s_: c2("M1", s_) for s_ in SITES}
        done2 = run2.exists() and all((i2 := stage_info(run2, n_)) and i2["done"] for n_ in LADDER)
        if done2 and all(a2.values()) and all(r2.values()) and all(m2_2[s_] for s_ in SHELF_TRAIN + [SHELF_HELDOUT] + SHALLOW):
            variant = " trained with the S1 to S2 entropy warm-up of Section~\\ref{sec:hyperparams}" if second_experiment != experiment else ""
            i_m2 = stage_info(run2, LADDER[9])
            lines = [f"A second seed ({s2}{variant}) ran the same ladder, ending its shelf stage at {pct(i_m2['success'])} on the training shelves."]
            lines.append(f"On the ATL3 held-out block its S5 policy scored {pct(a2['matched']['success_rate'])} with the matched estimate and {pct(a2['lag90']['success_rate'])} at 90 days, "
                         f"its R3 policy {pct(r2['matched']['success_rate'])} and {pct(r2['lag90']['success_rate'])}"
                         + (f", and its no-mismatch ablation {pct(n2['matched']['success_rate'])} and {pct(n2['lag90']['success_rate'])}" if all(n2.values()) else "") + ".")
            shelf2 = [m2_2[s_]["success_rate"] for s_ in SHELF_TRAIN]; shal2 = [m2_2[s_]["success_rate"] for s_ in SHALLOW]
            lines.append(f"Its M2 policy scored {pcts(shelf2)} on the shelf training sites, {pct(m2_2[SHELF_HELDOUT]['success_rate'])} on the held-out shelf site and "
                         f"{num(min(shal2))} to {pct(max(shal2))} in the shallow seas"
                         + (f", and its M1 policy {pcts([m1_2[s_]['success_rate'] for s_ in SHELF_TRAIN])} on the training shelves" if all(m1_2[s_] for s_ in SHELF_TRAIN) else "") + ".")
            d2 = {s_: (c2("DIRECT", s_) or mat["DIRECT"][s_]) for s_ in SITES}  # that seed's own direct policy where it was scored
            same_dir = all(m2_2[s_]["success_rate"] > d2[s_]["success_rate"] for s_ in SHELF_TRAIN + [SHELF_HELDOUT] + SHALLOW if d2[s_])
            lines.append("The shelf and shallow gains over the direct policy hold on both seeds" + (", at a smaller size on the second." if sum(shelf2) < sum(mat["M2"][s_]["success_rate"] for s_ in SHELF_TRAIN if mat["M2"][s_]) else ".")
                         if same_dir else "The second seed does not reproduce the shelf and shallow gains at every site, so the transfer result is not yet established across seeds.")
            m["parSecondSeed"] = "\n".join(lines)
        else:
            m["parSecondSeed"] = pendingpar(f"The second seed ({s2}): its ATL3 cells and nine-site rows, against the first.")
    else:
        m["parSecondSeed"] = pendingpar("A second seed of the ladder, for the between-seed statement.")

    # headlines for the abstract and the conclusions
    dm, m1r, m2r = mat["DIRECT"], mat["M1"], mat["M2"]
    needed = SHELF_TRAIN + [SHELF_HELDOUT] + SHALLOW
    transfer = None
    if all(dm[s_] and m2r[s_] for s_ in needed):
        shelf_dir = [dm[s_]["success_rate"] for s_ in SHELF_TRAIN]; shelf_m2 = [m2r[s_]["success_rate"] for s_ in SHELF_TRAIN]
        shal_dir = [dm[s_]["success_rate"] for s_ in SHALLOW]; shal_m2 = [m2r[s_]["success_rate"] for s_ in SHALLOW]
        transfer = (f"On the campaign's seed {seed0}, the Range-dependent shelf stage raised success on the shelf training sites from {pcts(shelf_dir)} to "
                    f"{pcts(shelf_m2)}, carried {pct(m2r[SHELF_HELDOUT]['success_rate'])} to the held-out shelf site where the direct policy scored "
                    f"{pct(dm[SHELF_HELDOUT]['success_rate'])}, and {num(min(shal_m2))} to {pct(max(shal_m2))} to the shallow seas where it scored at most {pct(max(shal_dir))}")
        deep_pairs = [(dm[s_]["success_rate"], m2r[s_]["success_rate"]) for s_ in deep if dm[s_] and m2r[s_]]
        if deep_pairs:
            cost = [100 * (d_ - m_) for d_, m_ in deep_pairs]
            transfer += f", at a cost of {min(cost):.0f} to {max(cost):.0f} points at the deep sites"
        if all(m1r[s_] for s_ in SHELF_TRAIN + [SHELF_HELDOUT]):
            transfer += (f", while the four-site Range-independent stage alone reached {pcts([m1r[s_]['success_rate'] for s_ in SHELF_TRAIN])} on the training shelves "
                         f"and {pct(m1r[SHELF_HELDOUT]['success_rate'])} on the held-out one")
        transfer += "."
    m["transferHeadline"] = transfer or pending("transfer headline")
    robustness = None
    if all(s5.values()) and all(r3.values()) and all(nomm.values()):
        drop = 100 * (s5["matched"]["success_rate"] - s5["lag90"]["success_rate"])
        pts = f"{drop:.0f} point{'' if round(drop) == 1 else 's'}"
        both = [c["success_rate"] for pol in (r3, nomm) for c in pol.values()]
        physics = (" at a site whose profile variability stays below the level at which the propagation loss field changes (Section~\\ref{sec:mismatch_scales})"
                   if sig_pl_reached is False else "")
        verdict = ("H1 and H2 are not supported" if drop < DELTA_POINTS and not all(r3[a]["success_rate"] > nomm[a]["success_rate"] for a in ("lag7", "lag30", "lag90"))
                   else "H1 is not supported" if drop < DELTA_POINTS else "H2 is not supported" if not all(r3[a]["success_rate"] > nomm[a]["success_rate"] for a in ("lag7", "lag30", "lag90"))
                   else "H1 and H2 are supported")
        robustness = (f"At ATL3 the age of the estimate did not matter on seed {seed0}: the S5 policy lost {pts} from the matched estimate to one 90 days old, "
                      f"and the mismatch-trained R3 policy and the no-mismatch ablation at equal budget both held {num(min(both))} to {pct(max(both))} at every age, so {verdict}{physics}."
                      if drop < DELTA_POINTS else
                      f"At ATL3 the S5 policy lost {pts} from the matched estimate to one 90 days old on seed {seed0}, the mismatch-trained R3 policy held {num(min(r3[a]['success_rate'] for a in r3))} to "
                      f"{pct(max(r3[a]['success_rate'] for a in r3))} and the no-mismatch ablation {num(min(nomm[a]['success_rate'] for a in nomm))} to {pct(max(nomm[a]['success_rate'] for a in nomm))}, so {verdict}{physics}.")
    m["robustnessHeadline"] = robustness or pending("robustness headline")
    if n_complete and transfer and robustness:
        m["introCampaignSentence"] = (f"For the {words(n_complete)} completed seed{'s' if n_complete > 1 else ''}, training over real shelf seabeds in the Range-dependent setting raised shelf success "
                                      f"from {pcts(shelf_dir)} to {pcts(shelf_m2)} and reached {num(min(shal_m2))} to {pct(max(shal_m2))} in the shallow seas where the MARLIN policies scored at most "
                                      f"{pct(max(shal_dir))}, while at ATL3 the age of the profile estimate did not change success and training against the mismatch gave no advantage over an "
                                      f"ablation at equal budget{', at a site whose variability stays below the level at which the propagation loss field changes' if sig_pl_reached is False else ''}.\n"
                                      "The between-seed statistics follow as further seeds complete.")

    # fidelity check: Range-dependent against Range-independent on the deep held-out blocks, same episode seeds
    deep = [s for s in SITES if SITES[s][1] == "deep"]
    pairs = {(p, s): (sc(p, s, "rd"), sc(p, s, "ri")) for p in ("R3", "M1") for s in deep}
    if all(a and b for a, b in pairs.values()):
        diffs = {k: 100 * (a["success_rate"] - b["success_rate"]) for k, (a, b) in pairs.items()}
        worst = max(diffs.items(), key=lambda kv: abs(kv[1]))
        lines = ["On the deep held-out blocks, with the same episode seeds and estimates up to 90 days old, " + join(
            [f"{names[p]} scored {num(pairs[(p, s)][0]['success_rate'])}\\,\\% Range-dependent against {num(pairs[(p, s)][1]['success_rate'])}\\,\\% Range-independent at {ART[s]}"
             for p in ("R3", "M1") for s in deep]) + "."]
        lines.append(f"The largest difference is {worst[1]:+.0f} points for {names[worst[0][0]]} at {ART[worst[0][1]]}, "
                     + ("within the Wilson width of either cell." if not separated(*pairs[worst[0]]) else "with separated Wilson intervals."))
        lines.append("The Range-independent stages therefore trained the behaviour the Range-dependent evaluation scores at the deep sites" +
                     (", to within the episode-count resolution." if abs(worst[1]) < 10 else ", with a setting difference that the shelf stage addresses."))
        m["parFidelity"] = "\n".join(lines)
    else:
        m["parFidelity"] = pendingpar("R3 and M1 re-evaluated in the Range-dependent setting on the deep held-out blocks against their Range-independent scores on the same episodes, which checks that the Range-independent stages trained the behaviour the Range-dependent evaluation scores.")
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--heldout-dir", type=Path, default=HERE / "output" / "heldout")
    ap.add_argument("--results-root", type=Path, default=PAPER_B / "results" / "v32")
    ap.add_argument("--out", type=Path, default=PAPER / "numbers.tex")
    ap.add_argument("--experiment", default="paperc_ladder", help="results/v32/<experiment>/seed_<s> holds the ladder run")
    ap.add_argument("--ablation-experiment", default="paperc_ladder_obs51_plainent", help="the 51-D observation ablation's run, same seed")
    ap.add_argument("--second-seed", type=int, default=None, help="a second seed of the ladder for the between-seed statement")
    ap.add_argument("--second-experiment", default="paperc_ladder", help="the experiment the second seed ran under")
    args = ap.parse_args()
    m = build(args.seeds, args.results_root, Cells(args.heldout_dir), args.experiment, args.ablation_experiment, args.second_seed, args.second_experiment)
    lines = ["% Generated by experiments/paper_c/fill_numbers.py from the campaign outputs. Do not edit by hand.",
             f"% seeds {args.seeds} of {args.experiment}, held-out cells from {args.heldout_dir}"]
    for k, v in m.items():
        lines.append(f"\\newcommand{{\\{k}}}{{%\n{v}%\n}}")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    filled = sum(1 for v in m.values() if r"\pending" not in v)
    print(f"wrote {args.out}: {filled} of {len(m)} slots filled")
    for k, v in m.items():
        print(f"  {'filled ' if chr(92) + 'pending' not in v else 'PENDING'} {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
