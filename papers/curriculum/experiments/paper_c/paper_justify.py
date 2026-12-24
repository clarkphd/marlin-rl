#!/usr/bin/env python3
"""Justification of the design values of Paper C from the existing records (20 Nov 2026).

Question answered for every challenged value: is the value adequate for the purpose of the paper, and what in the
record shows it? Nothing here says how a value was chosen; each block measures what the value satisfies.

Reads   the training record frozen for the paper (paths.RECORD, frozen on 22 Nov 2026: eval_history.csv,
        rollout_history.csv, stage_state.json), through the loaders of paper_budget.py (copies, lineage, grid);
        the benchmark records through paper_records.py (output/benchmark_cur5, output/benchmark_cur5_mismatch);
        the configurations and the simulator source as run (prog-v2 worktree), as text.
Writes  output/paper_justify.json and <manuscript>/numbers_paper_justify.tex (macros, prefix pj, then \\newif flags,
        prefix ifpj). Calls nothing else.
Run     python paper_justify.py      (no arguments, one process)

Definitions (the same words are used in sections_new/justification_*.tex)

  training success      one evaluation: 100 episodes, most probable action, in the environment of the stage.
  level                 mean of the last LEVEL_EVALS = 4 evaluations at or before a step (400 episodes, two from each
                        of the two fixed sets of a seed). Its 95 % half-width is 1.96 sqrt(p (1 - p) / 400): the
                        "resolution" (4.5 points at 70 %).
  rollout capture rate  rollout_history.csv holds, about every 30 s, the share of the last 100 training episodes
                        with a positive sum of rewards. With the reward of the paper a captured episode always has a
                        positive sum and an episode without capture a negative one (checked below from the
                        configuration), so this share is the capture rate of the training episodes, with sampled
                        actions. It is binned over 1/50 of the budget: thousands of episodes per bin.
  final level           mean over the last fifth of the budget (evaluations, or rollout bins).
  convergence step      the first step from which the level (or the rollout bin) stays within a margin of the final
                        level up to the budget. Margins: the resolution of the level, and 3 and 5 points; for the
                        rollout bins 2, 3 and 5 points. The budget divided by this step is the "multiple".
  second-half change    final part minus the part that ends at half the budget, per seed; mean over seeds with the
                        95 % t interval, the 90 % interval and the two one-sided tests (TOST) at EQ_MARGIN = 5 points
                        (and at 3). Shown for several window lengths and as a fitted slope, so that no statement
                        rests on one window.
  comparison            two starting policies of one stage on the same seed are evaluated on the same two episode
                        sets: per-seed difference of the level at each tenth of the budget, mean and 95 % t interval;
                        "holds from" is the earliest tenth from which the interval excludes zero at every later tenth.
  benchmark             900 held-out episodes (100 per site); capture within T hours is the share of episodes
                        captured at a step <= floor(T * 3600 / 500) of a 120 h episode.

  reading               capture rate under every nine-site policy record against one pattern in one site group: "above"
                        or "below" where every record lies on that side and every exact McNemar test is significant
                        after the Holm correction over the records, "not resolved" otherwise.
  records               policies through paper_records.policies() (the final record where it is complete, the interim
                        record otherwise); capture radius, detection threshold and the 30 dB limit need every position
                        and the ratio at every step, which only the interim records benchmark_cur5/*__ch6.json hold.
  interim against final where both records of one policy exist, benchmark capture at the stage steps of the interim
                        checkpoint (policy_costs.json) and at the budget.

Published values that the text quotes (fin whale call level and band, noise under shipping, speed and range of a
long-range vehicle, glider speed) are typed below as constants, each with the source and the place; the sources were
opened on 20 Nov 2026 and the quotations checked against the downloaded text. They are the only numbers of the macro
file that do not come from a record or a configuration.

Every qualitative statement typed in the three text files is printed at the end as a test on the record ("holds" or
"DOES NOT HOLD"); a failed test means the text must be changed by hand. Statements that depend on which benchmark
records exist are never typed: they print from macros and from \\newif flags (prefix \\ifpj, always declared, written
after the value macros), so the text follows the records as they arrive:

  readings              phrase macros pjRead<Group><Hours>, table cells pjReadCell<Group><Hours>, flags LimMonotone,
                        LimNinetySixSame, RadAllSame, SensLimitOnly.
  half the budget       benchmark_cur5_mismatch/cur5_s3_seed<S>_at15M__nominal.json, cur5_s2_seed<S>_at125M__nominal.json,
                        cur5_s4b_seed<S>_at100M__nominal.json against the final record of the same seed
                        (..._final__nominal.json, ..._cap200__nominal.json), same 900 episodes; the stage steps of the
                        checkpoint from models/<label>.json (stage_state.checkpoint_stage_steps). Per seed and site
                        group: capture difference with the Newcombe interval for paired proportions and the exact
                        McNemar test; mean paired difference of the time multiple with a percentile interval of 10,000
                        bootstrap resamples within site. Two or more seeds: mean within-seed difference with a t
                        interval over seeds. Equivalent: the 90 % interval lies within EQ_MARGIN points. Flags
                        Mid<Arm>Any, Several, All, Equiv, Differs, TimeDiffers, GroupDiffers and MidAny; values pjMid...
  battery input held    benchmark_cur5_mismatch/cur5_s3_seed45_final__battery_full.json against ...__nominal.json. Flags
                        HaveBattery, BatLateRiseNominal, BatLateRiseHeld, BatLateLower, BatLateRiseGone with the criterion
                        of paper_mismatch.battery() over all nine sites (the script prints whether its flags agree with
                        numbers_paper_mismatch.tex), BatReadingsSame, BatCaptureDiff; values pjBat...
  limited gradient      output/benchmark_gradient_limited/gradient_limited30__ch6.json (benchmark_gradient_limited.py)
                        against benchmark_cur5/gradient__ch6.json on the same 200 episodes. Flags HaveGradLimited,
                        GradLimitedLower (exact McNemar p < 0.05 and fewer captures), GradLimitedEquiv; values pjGradLim...

A macro or flag used in the text and absent from the macro file is printed (a value macro of a record that has not
arrived stands inside a false flag and is not reported).
Test hook: PAPER_JUSTIFY_TEST=<dir> reads the records of benchmark_cur5_mismatch and the limited gradient record from
<dir> and writes the JSON and the macro file into <dir>; the manuscript folder is not written.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import csv
import glob
import json
import math
import os
import re
import statistics as S
from pathlib import Path

import numpy as np
from scipy import stats

import paper_budget as PB
import paper_records as R

HERE = Path(__file__).resolve().parent
PAPER = PB.PAPER
T7 = PB.T7
WT = paths.SIM
CFG = WT / "experiments" / "paper_b" / "configs"
SRC = WT / "src" / "marlin"
# Test hook: PAPER_JUSTIFY_TEST=<dir> reads the records of output/benchmark_cur5_mismatch (final policies, policies at
# half the budget, battery input held) and the limited gradient climb from <dir> instead, and writes the JSON and the
# macro file into <dir>. Nothing in the manuscript folder is written in that mode.
TEST = os.environ.get("PAPER_JUSTIFY_TEST")
if TEST:
    R.MM = Path(TEST)
OUT_JSON = (Path(TEST) if TEST else HERE / "output") / "paper_justify.json"
OUT_TEX = (Path(TEST) if TEST else PAPER) / "numbers_paper_justify.tex"
GRAD_LIMITED = (Path(TEST) if TEST else HERE / "output" / "benchmark_gradient_limited") / "gradient_limited30__ch6.json"
PMM_TEX = PAPER / "numbers_paper_mismatch.tex"
BOOT_N, BOOT_SEED = 10_000, 20261120
PRIMARY = "cur5_s3_seed45_final"        # the policy of the battery test, as in paper_mismatch.py (Stage 3, primary seed 45)
# policies saved at half the budget: arm -> (macro code, label tag of the record, suffix of the final record, arm of the budget)
MID = {"s3": ("Three", "at15M", "final", "S3"), "s2": ("Two", "at125M", "final", "S2"), "s4b": ("FourB", "at100M", "cap200", "S4b")}

SEEDS = PB.SEEDS
LEVEL_EVALS = 4                 # evaluations per level (two from each fixed set)
EQ_MARGIN = 5.0                 # equivalence margin of the second-half change, points (reasons: block "margin")
EQ_MARGIN_TIGHT = 3.0
EVAL_MARGINS = ("res", 3.0, 5.0)
ROLL_MARGINS = (2.0, 3.0, 5.0)
ROLL_BINS = 50                  # rollout bins per budget
FINAL_PART = 0.2                # the final level is the mean over this last part of the budget
TENTHS = [round(0.1 * k, 1) for k in range(1, 11)]
LIMIT = R.LIMIT                 # 865: step at which an episode without capture ends
STEP_S = 500.0
HOURS = (24, 48, 72, 96, 120)
RADII_KM = (3.0, 4.0, 5.0, 6.0)
THRESHOLDS_DB = (0.0, 6.0, 10.0, 13.0)
PROMO_LEVELS = (0.60, 0.70, 0.80)
Z975 = 1.959963984540054

PB.ARMS.update(PB.NO_STAGE0)    # in this process only: the two arms without Stage 0 are read like the others
ARM_NAMES = {"S0": "Stage 0", "S1": "Stage 1", "S1d": "Stage 1d", "S2": "Stage 2", "S2d": "Stage 2d", "S3": "Stage 3",
             "S3f2d": "S3 (from S2d)", "S3d": "Stage 3d", "S4a": "Stage 4a", "S4b": "Stage 4b",
             "S2n": "Stage 2 without Stage 0", "S3n": "Stage 3 without Stage 0"}


# ----------------------------------------------------------------------------------------------- small statistics
def tint(xs, conf: float = 0.95) -> dict | None:
    """Mean of the values with a t interval (None for fewer than two values)."""
    xs = [float(x) for x in xs]
    n = len(xs)
    if n < 2:
        return None
    m, sd = S.mean(xs), S.stdev(xs)
    se = sd / math.sqrt(n)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * se
    return {"n": n, "mean": m, "sd": sd, "se": se, "half_width": h, "lo": m - h, "hi": m + h, "values": xs}


def tost(xs, margin: float) -> dict | None:
    """Two one-sided t tests of the mean of the values against -margin and +margin (alpha 0.05 each)."""
    xs = [float(x) for x in xs]
    n = len(xs)
    if n < 2:
        return None
    m, se = S.mean(xs), S.stdev(xs) / math.sqrt(n)
    if se == 0:
        return {"margin": margin, "p": 0.0 if abs(m) < margin else 1.0, "equivalent": abs(m) < margin}
    p_low = 1 - stats.t.cdf((m + margin) / se, n - 1)       # H0: mean <= -margin
    p_high = stats.t.cdf((m - margin) / se, n - 1)          # H0: mean >= +margin
    p = max(p_low, p_high)
    return {"margin": margin, "p": p, "equivalent": bool(p < 0.05)}


def change_stats(xs) -> dict | None:
    """A change over seeds: mean, 95 % and 90 % t intervals, TOST at both margins, test against zero."""
    a = tint(xs)
    if a is None:
        return None
    b = tint(xs, 0.90)
    p0 = 2 * (1 - stats.t.cdf(abs(a["mean"]) / a["se"], a["n"] - 1)) if a["se"] > 0 else (1.0 if a["mean"] == 0 else 0.0)
    return {**a, "lo90": b["lo"], "hi90": b["hi"], "p_zero": p0, "tost": tost(xs, EQ_MARGIN), "tost_tight": tost(xs, EQ_MARGIN_TIGHT)}


def wilson(k: int, n: int, z: float = Z975) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def wilson_captures(level: float, n: int = 100) -> int:
    """Smallest capture count of n whose 95 % Wilson score lower limit reaches the level."""
    for k in range(n + 1):
        if wilson(k, n)[0] >= level:
            return k
    return n


def binom_half(p: float, n: int) -> float:
    """95 % half-width (normal approximation) of a proportion p in per cent over n episodes, in points."""
    q = min(max(p / 100.0, 0.0), 1.0)
    return 100 * Z975 * math.sqrt(q * (1 - q) / n)


def mcnemar(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    return 1.0 if n == 0 else float(stats.binomtest(a_only, n, 0.5).pvalue)


# ----------------------------------------------------------------------------------------------- training record
def rollout_rows(path: Path, resume_points: list[int]) -> np.ndarray | None:
    """Rows (stage step, capture share of the last 100 training episodes, mean episode length) on the lineage."""
    if not path.exists():
        return None
    rows = []
    for r in csv.DictReader(open(path)):
        try:
            rows.append((float(r["wall_time_s"]), int(r["stage_step"]), float(r["frac_positive"]), float(r["ep_len_mean"]),
                         float(r["n_episodes"])))
        except (ValueError, KeyError):
            continue
    if len(rows) < 3:
        return None
    segs, cur = [], [rows[0]]
    for a, b in zip(rows, rows[1:]):
        if b[0] < a[0] or b[1] < a[1]:
            segs.append(cur)
            cur = [b]
        else:
            cur.append(b)
    segs.append(cur)
    starts = []
    for sg in segs[1:]:
        below = [c for c in resume_points if c <= sg[0][1]]
        starts.append(max(below) if below else sg[0][1])
    keep = []
    for k, sg in enumerate(segs):
        later = starts[k:]
        limit = min(later) if later else math.inf
        keep += [(s, 100 * f, ln, ne) for (_, s, f, ln, ne) in sg if s <= limit]
    keep.sort(key=lambda t: t[0])
    return np.array(keep, float)


def load_run(arm: str, seed: int, sc: dict, budget: int) -> dict | None:
    got = PB.pick(arm, seed)
    if got is None:
        return None
    ln = PB.lineage(got["rows"], sc["n_envs"])
    grid = PB.on_grid(ln["rows"], sc["eval_freq"])
    steps, sr = np.array(list(grid), float), np.array(list(grid.values()), float)
    sets = {r["step"]: r["set"] for r in ln["rows"] if r["step"] in grid and not r["resume"]}
    roll = rollout_rows(Path(got["path"]).with_name("rollout_history.csv"), ln["resume_steps"])
    return {"node": got["node"], "path": got["path"], "steps": steps, "sr": sr, "sets": [sets.get(int(s), "?") for s in steps],
            "reached": max(r["step"] for r in ln["rows"]), "threshold": next((r["step"] for r in ln["rows"] if r["promoted"]), None),
            "resume_steps": ln["resume_steps"], "plateau_stops": ln["plateau_stops"], "roll": roll, "at_budget": max(r["step"] for r in ln["rows"]) >= budget}


def load_arms() -> dict:
    const = PB.builder_constants()
    arms = {}
    for arm in ARM_NAMES:
        sc = PB.stage_config(arm)
        budget = const["RI_CAP"] if arm == "S4b" else sc["timesteps"]
        runs = {}
        for seed in SEEDS:
            r = load_run(arm, seed, sc, budget)
            if r is not None:
                runs[seed] = r
        arms[arm] = {"name": ARM_NAMES[arm], "budget": budget, "eval_freq": sc["eval_freq"], "rollout": sc["rollout"],
                     "n_envs": sc["n_envs"], "n_steps": sc["n_steps"], "early_stop": sc["early_stop"],
                     "threshold_level": sc["success_threshold"], "runs": runs}
    return {"arms": arms, "const": const}


def level_at(run: dict, step: float, n: int = LEVEL_EVALS) -> float | None:
    """Mean of the last n evaluations at or before the step, for a run that reached the step."""
    if run["reached"] < step:
        return None
    v = run["sr"][run["steps"] <= step + 1e-6]
    return float(v[-n:].mean()) if len(v) >= n else None


def window_mean(run: dict, end: float, n: int) -> float | None:
    v = run["sr"][run["steps"] <= end + 1e-6]
    return float(v[-n:].mean()) if len(v) >= n else None


def running_level(run: dict, upto: float, n: int = LEVEL_EVALS) -> tuple[np.ndarray, np.ndarray]:
    m = run["steps"] <= upto + 1e-6
    st, v = run["steps"][m], run["sr"][m]
    if len(v) < n:
        return np.array([]), np.array([])
    c = np.convolve(v, np.ones(n) / n, mode="valid")
    return st[n - 1:], c


def roll_bins(run: dict, budget: int, upto: float | None = None) -> dict | None:
    """Rollout capture rate in bins of budget / ROLL_BINS: bin end steps, mean share, episodes in the bin."""
    ro = run["roll"]
    if ro is None:
        return None
    ro = ro[ro[:, 0] >= 100 * LIMIT]            # before that the 100-episode buffer can hold episodes of the stage before
    width = budget / ROLL_BINS
    last = min(run["reached"], upto if upto is not None else run["reached"])
    nb = int(last // width)
    ends, vals, eps = [], [], []
    for b in range(nb):
        lo, hi = b * width, (b + 1) * width
        m = (ro[:, 0] > lo) & (ro[:, 0] <= hi)
        if m.sum() < 2:
            ends.append(hi); vals.append(float("nan")); eps.append(0.0)
            continue
        ends.append(hi)
        vals.append(float(ro[m, 1].mean()))
        eps.append(float(width / ro[m, 2].mean()))
    return {"ends": np.array(ends), "vals": np.array(vals), "episodes": np.array(eps)}


def conv_step(steps: np.ndarray, vals: np.ndarray, final: float, margin: float) -> float | None:
    """First step from which every later value lies within the margin of the final value (None: the last one does not)."""
    ok = np.abs(vals - final) <= margin
    ok = np.where(np.isnan(vals), True, ok)
    if len(ok) == 0 or not ok[-1]:
        return None
    i = len(ok) - 1
    while i > 0 and ok[i - 1]:
        i -= 1
    return float(steps[i])


def slope_per_budget(x: np.ndarray, y: np.ndarray, budget: float) -> float | None:
    """Least-squares slope of y against x, in points per budget."""
    m = ~np.isnan(y)
    if m.sum() < 3:
        return None
    return float(np.polyfit(x[m], y[m], 1)[0] * budget)


def even(n: float) -> int:
    k = int(n)
    return max(2, k - (k % 2))


# ----------------------------------------------------------------------------------------------- A. budgets
def budgets(D: dict) -> dict:
    A = D["arms"]
    out: dict = {"arms": {}}

    # ---- per arm: final level, convergence step, second-half change (evaluations and rollout)
    for arm, a in A.items():
        B, ef = a["budget"], a["eval_freq"]
        full = {s: r for s, r in a["runs"].items() if r["at_budget"] and not a["early_stop"]}
        rec: dict = {"name": a["name"], "budget": B, "eval_freq": ef, "seeds": sorted(a["runs"]), "seeds_at_budget": sorted(full),
                     "reached": {s: r["reached"] for s, r in a["runs"].items()}, "threshold_step": {s: r["threshold"] for s, r in a["runs"].items()},
                     "ended_at_threshold": a["early_stop"]}
        if a["early_stop"]:
            used = [r["reached"] for r in a["runs"].values()]
            rec["steps_used"] = used
            rec["budget_over_steps_used"] = [B / max(used), B / min(used)]
            rec["share_of_budget_used_max"] = max(used) / B
            out["arms"][arm] = rec
            continue
        if len(full) < 2:
            out["arms"][arm] = rec
            continue
        n_final = even(FINAL_PART * B / ef)
        per_seed = {}
        for s, r in full.items():
            final = window_mean(r, B, n_final)
            res = binom_half(final, 100 * LEVEL_EVALS)
            st, lv = running_level(r, B)
            cs = {}
            for m in EVAL_MARGINS:
                mv = res if m == "res" else m
                cs[str(m)] = conv_step(st, lv, final, mv)
            rb = roll_bins(r, B, B)
            rconv, rfinal = {}, None
            if rb is not None and len(rb["vals"]) >= ROLL_BINS:
                nfb = int(round(FINAL_PART * ROLL_BINS))
                rfinal = float(np.nanmean(rb["vals"][-nfb:]))
                for m in ROLL_MARGINS:
                    rconv[str(m)] = conv_step(rb["ends"], rb["vals"], rfinal, m)
            per_seed[s] = {"final_level": final, "resolution": res, "conv_step": cs, "first_level_step": float(st[0]) if len(st) else None,
                           "first_evaluation": float(r["sr"][0]), "level_at_half": window_mean(r, B / 2, n_final),
                           "roll_final": rfinal, "roll_conv_step": rconv,
                           "roll_episodes_per_bin": float(np.nanmean(rb["episodes"])) if rb is not None else None,
                           "roll_episodes_per_bin_min": float(np.nanmin(rb["episodes"][rb["episodes"] > 0])) if rb is not None else None,
                           "roll_episodes_in_budget": float(np.nansum(rb["episodes"])) if rb is not None else None,
                           "roll_first_bin": float(rb["vals"][0]) if rb is not None and len(rb["vals"]) else None}
        rec["n_final_evals"] = n_final
        rec["per_seed"] = per_seed
        rec["final_level"] = tint([v["final_level"] for v in per_seed.values()])
        rec["resolution_mean"] = S.mean(v["resolution"] for v in per_seed.values())
        rec["first_level_step"] = min(v["first_level_step"] for v in per_seed.values())
        conv = {}
        for m in EVAL_MARGINS:
            vals = [v["conv_step"][str(m)] for v in per_seed.values()]
            ok = [x for x in vals if x is not None]
            conv[str(m)] = {"by_seed": vals, "n_converged": len(ok), "median": float(np.median(ok)) if ok else None,
                            "max": max(ok) if ok else None, "min": min(ok) if ok else None,
                            "multiple_median": B / float(np.median(ok)) if ok else None, "multiple_min": B / max(ok) if ok else None,
                            "multiple_max": B / min(ok) if ok else None, "all_converged": len(ok) == len(vals)}
        rec["convergence_eval"] = conv
        rconv = {}
        if all(v["roll_final"] is not None for v in per_seed.values()):
            rec["roll_final"] = tint([v["roll_final"] for v in per_seed.values()])
            for m in ROLL_MARGINS:
                vals = [v["roll_conv_step"][str(m)] for v in per_seed.values()]
                ok = [x for x in vals if x is not None]
                rconv[str(m)] = {"by_seed": vals, "n_converged": len(ok), "median": float(np.median(ok)) if ok else None,
                                 "max": max(ok) if ok else None, "min": min(ok) if ok else None,
                                 "multiple_median": B / float(np.median(ok)) if ok else None, "multiple_min": B / max(ok) if ok else None,
                                 "multiple_max": B / min(ok) if ok else None, "all_converged": len(ok) == len(vals)}
            rec["roll_episodes_per_bin"] = [min(v["roll_episodes_per_bin_min"] for v in per_seed.values()),
                                            S.mean(v["roll_episodes_per_bin"] for v in per_seed.values())]
            rec["roll_episodes_in_budget"] = tint([v["roll_episodes_in_budget"] for v in per_seed.values()])
        rec["convergence_roll"] = rconv

        # second-half change, several windows (evaluations): windows of an even number of evaluations
        halves = {}
        n_half = int((B / 2) / ef)
        for frac in (0.05, 0.10, 0.20, 0.25):
            n = even(frac * B / ef)
            if n > n_half or any(k["n_evals"] == n for k in halves.values()):
                continue
            d = [window_mean(r, B, n) - window_mean(r, B / 2, n) for r in full.values()]
            halves[f"{frac:.2f}"] = {"n_evals": n, "episodes": 100 * n, "share_of_budget": n * ef / B, **change_stats(d)}
        sl = [slope_per_budget(r["steps"][(r["steps"] > B / 2) & (r["steps"] <= B)], r["sr"][(r["steps"] > B / 2) & (r["steps"] <= B)], B) for r in full.values()]
        rec["second_half_eval"] = halves
        rec["second_half_slope_eval"] = change_stats([0.5 * x for x in sl])       # change over half a budget at the fitted slope
        rec["rate_per_budget_eval"] = tint(sl)
        # the same on the rollout bins
        rh = {}
        rbs = {s: roll_bins(r, B, B) for s, r in full.items()}
        if all(v is not None and len(v["vals"]) >= ROLL_BINS for v in rbs.values()):
            for frac in (0.10, 0.20, 0.25):
                nb = int(round(frac * ROLL_BINS))
                d = [float(np.nanmean(v["vals"][-nb:]) - np.nanmean(v["vals"][ROLL_BINS // 2 - nb:ROLL_BINS // 2])) for v in rbs.values()]
                rh[f"{frac:.2f}"] = {"bins": nb, "share_of_budget": nb / ROLL_BINS, **change_stats(d)}
            sl = [slope_per_budget(v["ends"][ROLL_BINS // 2:], v["vals"][ROLL_BINS // 2:], B) for v in rbs.values()]
            rec["second_half_slope_roll"] = change_stats([0.5 * x for x in sl])
            rec["rate_per_budget_roll"] = tint(sl)
            first = [float(np.nanmean(v["vals"][:5])) for v in rbs.values()]
            rec["roll_first_tenth"] = tint(first)
            rec["roll_total_change"] = change_stats([float(np.nanmean(v["vals"][-10:]) - np.nanmean(v["vals"][:5])) for v in rbs.values()])
            rec["roll_curve_mean"] = [float(np.nanmean([v["vals"][i] for v in rbs.values()])) for i in range(ROLL_BINS)]
        rec["second_half_roll"] = rh
        allw = [("eval " + k, v) for k, v in halves.items()] + [("eval slope", rec["second_half_slope_eval"])]
        allw += [("rollout " + k, v) for k, v in rh.items()] + ([("rollout slope", rec["second_half_slope_roll"])] if rec.get("second_half_slope_roll") else [])
        ev = [v for k, v in allw if k.startswith("eval")]
        ro = [v for k, v in allw if k.startswith("rollout")]

        def count(vs: list, key: str) -> int:
            return sum(1 for v in vs if v[key]["equivalent"])
        rec["windows"] = {"n": len(allw), "n_eval": len(ev), "n_roll": len(ro),
                          "equivalent": count([v for _, v in allw], "tost"), "equivalent_eval": count(ev, "tost"), "equivalent_roll": count(ro, "tost"),
                          "equivalent_tight": count([v for _, v in allw], "tost_tight"), "equivalent_tight_eval": count(ev, "tost_tight"),
                          "equivalent_tight_roll": count(ro, "tost_tight"),
                          "differs_from_zero": sum(1 for _, v in allw if v["lo"] > 0 or v["hi"] < 0),
                          "differs_from_zero_eval": sum(1 for v in ev if v["lo"] > 0 or v["hi"] < 0),
                          "mean_min": min(v["mean"] for _, v in allw), "mean_max": max(v["mean"] for _, v in allw),
                          "mean_min_eval": min(v["mean"] for v in ev), "mean_max_eval": max(v["mean"] for v in ev),
                          "mean_min_roll": min(v["mean"] for v in ro) if ro else None, "mean_max_roll": max(v["mean"] for v in ro) if ro else None,
                          "hi_max": max(v["hi"] for _, v in allw), "lo_min": min(v["lo"] for _, v in allw),
                          "hi90_max": max(v["hi90"] for _, v in allw), "lo90_min": min(v["lo90"] for _, v in allw)}
        # total change within the stage (evaluations): final level minus the first level
        rec["total_change_eval"] = change_stats([window_mean(r, B, n_final) - float(r["sr"][:LEVEL_EVALS].mean()) for r in full.values()])
        out["arms"][arm] = rec

    # ---- the equivalence margin and what it is set against
    s2, s2d = out["arms"]["S2"], out["arms"]["S2d"]
    thr = PB.wilson_captures(A["S2"]["threshold_level"], 100)
    gap_seed = [s2["per_seed"][s]["final_level"] - s2d["per_seed"][s]["final_level"] for s in s2["per_seed"] if s in s2d["per_seed"]]
    out["margin"] = {"points": EQ_MARGIN, "tight": EQ_MARGIN_TIGHT, "resolution_at_70": binom_half(70, 100 * LEVEL_EVALS),
                     "resolution_one_evaluation_at_70": binom_half(70, 100),
                     "stage2_final_level": s2["final_level"]["mean"], "promotion_captures": thr,
                     "distance_stage2_to_promotion": thr - s2["final_level"]["mean"],
                     "smallest_stage2_gap_seed": min(gap_seed), "margin_share_of_smallest_gap": EQ_MARGIN / min(gap_seed)}

    # ---- comparisons between starting policies at each tenth of the budget
    def compare(a: str, b: str) -> dict:
        B = A[a]["budget"]
        seeds = sorted(set(A[a]["runs"]) & set(A[b]["runs"]))
        rows = {}
        for f in TENTHS:
            la = {s: level_at(A[a]["runs"][s], f * B) for s in seeds}
            lb = {s: level_at(A[b]["runs"][s], f * B) for s in seeds}
            if any(la[s] is None or lb[s] is None for s in seeds):
                continue
            d = [la[s] - lb[s] for s in seeds]
            rows[f"{f:.1f}"] = {"a": S.mean(la.values()), "b": S.mean(lb.values()), "diff": tint(d), "all_positive": all(x > 0 for x in d),
                                "all_negative": all(x < 0 for x in d), "min_seed": min(d), "max_seed": max(d)}
        fr = sorted(rows, key=float)
        excl = [rows[f]["diff"]["lo"] > 0 or rows[f]["diff"]["hi"] < 0 for f in fr]
        sign = [1 if rows[f]["diff"]["mean"] > 0 else -1 for f in fr]
        holds_from = None
        for i in range(len(fr)):
            if all(excl[i:]) and len(set(sign[i:])) == 1:
                holds_from = float(fr[i])
                break
        means = [rows[f]["diff"]["mean"] for f in fr]
        return {"a": a, "b": b, "seeds": seeds, "budget": B, "tenths": rows, "last_fraction": float(fr[-1]) if fr else None,
                "holds_from": holds_from, "includes_zero_everywhere": not any(excl), "n_tenths": len(fr),
                "diff_min": min(means) if means else None, "diff_max": max(means) if means else None,
                "lo_min": min(rows[f]["diff"]["lo"] for f in fr) if fr else None, "hi_max": max(rows[f]["diff"]["hi"] for f in fr) if fr else None,
                "excludes_zero_at": [float(f) for f, e in zip(fr, excl) if e]}

    out["comparisons"] = {"S2_S2d": compare("S2", "S2d"), "S3_S3d": compare("S3", "S3d"), "S3_S3f2d": compare("S3", "S3f2d"),
                          "S3f2d_S3d": compare("S3f2d", "S3d"), "S2_S2n": compare("S2", "S2n"), "S3_S3n": compare("S3", "S3n"),
                          "S2n_S2d": compare("S2n", "S2d"), "S3n_S3d": compare("S3n", "S3d"), "S4b_S2": None}
    # the comparison at half and at the full budget, and at the MARLIN budget (Stage 2 only)
    c = out["comparisons"]["S2_S2d"]["tenths"]
    out["comparisons"]["S2_S2d"]["half_minus_full"] = c["0.5"]["diff"]["mean"] - c["1.0"]["diff"]["mean"]

    # Stage 1 against Stage 1d (both end at the threshold): steps to the threshold, per-seed difference
    t1 = {s: A["S1"]["runs"][s]["threshold"] for s in SEEDS}
    t1d = {s: A["S1d"]["runs"][s]["threshold"] for s in SEEDS}
    t0 = {s: A["S0"]["runs"][s]["threshold"] for s in SEEDS}
    out["threshold_single_site"] = {"stage0": tint(list(t0.values())), "stage1": tint(list(t1.values())), "stage1d": tint(list(t1d.values())),
                                    "stage1_minus_stage1d": tint([t1[s] - t1d[s] for s in SEEDS]),
                                    "stage0_plus_stage1_minus_stage1d": tint([t0[s] + t1[s] - t1d[s] for s in SEEDS])}

    # ---- arms from random initialisation: rate of rise over the second half of the steps trained and the bound
    rising = {}
    for arm, ref in (("S2d", "S2"), ("S3d", "S3"), ("S3f2d", "S3")):
        a, r = A[arm], A[ref]
        B = a["budget"]
        common = min(min(x["reached"] for x in a["runs"].values()), B)
        common = int(common // a["eval_freq"] * a["eval_freq"])
        seeds = sorted(set(a["runs"]) & set(r["runs"]))
        rate, gap, rate_roll = [], [], []
        for s in seeds:
            run = a["runs"][s]
            m = (run["steps"] > common / 2) & (run["steps"] <= common)
            rate.append(slope_per_budget(run["steps"][m], run["sr"][m], B))
            gap.append(level_at(r["runs"][s], common) - level_at(run, common))
            rb = roll_bins(run, B, common)
            if rb is not None:
                mm = rb["ends"] > common / 2
                rate_roll.append(slope_per_budget(rb["ends"][mm], rb["vals"][mm], B))
        rt, gp = tint(rate), tint(gap)
        rr = tint(rate_roll) if len(rate_roll) == len(seeds) and all(x is not None for x in rate_roll) else None
        best = max(rt["hi"], rr["hi"] if rr else -1e9)       # the faster of the two upper limits
        first_step = LEVEL_EVALS * a["eval_freq"]
        rising[arm] = {"reference": ref, "common_step": common, "common_fraction": common / B, "rate_per_budget": rt, "rate_per_budget_roll": rr,
                       "level_first": S.mean(level_at(a["runs"][s], first_step) for s in seeds), "level_common": S.mean(level_at(a["runs"][s], common) for s in seeds),
                       "first_step": first_step,
                       "gap": gp, "rate_excludes_zero": bool(rt["lo"] > 0), "rate_roll_excludes_zero": bool(rr and rr["lo"] > 0),
                       "budgets_to_close_at_mean": gp["mean"] / rt["mean"] if rt["mean"] > 0 else None,
                       "budgets_to_close_at_upper": gp["mean"] / best if best > 0 else None,
                       "budgets_to_close_at_upper_low_gap": gp["lo"] / best if best > 0 else None}
    out["rising"] = rising

    # ---- Stage 4b beyond the budget (seeds trained at least to twice the budget; the fifth seed apart)
    a = A["S4b"]
    B, ef = a["budget"], a["eval_freq"]
    n20 = even(FINAL_PART * B / ef)
    ext: dict = {"budget": B, "window_evals": n20, "reached": {s: r["reached"] for s, r in a["runs"].items()}}
    long_ = {s: r for s, r in a["runs"].items() if r["reached"] >= 2 * B}
    ext["seeds_to_twice"] = sorted(long_)
    ext["further_range"] = [min(r["reached"] for r in long_.values()) - B, max(r["reached"] for r in long_.values()) - B] if long_ else None
    ext["other"] = {s: r["reached"] - B for s, r in a["runs"].items() if s not in long_}
    marks = {}
    for mult in (1.25, 1.5, 1.75, 2.0):
        d = [window_mean(r, mult * B, n20) - window_mean(r, B, n20) for r in long_.values()]
        marks[f"{mult:.2f}"] = change_stats(d) if len(d) >= 2 else None
    ext["at_multiples"] = marks
    d_all = [float(r["sr"][r["steps"] > B].mean()) - window_mean(r, B, n20) for r in long_.values()]
    ext["all_beyond"] = change_stats(d_all) if len(d_all) >= 2 else None
    rb_d = []
    for r in long_.values():
        rb = roll_bins(r, B, 2 * B)
        if rb is not None and len(rb["vals"]) >= 2 * ROLL_BINS:
            rb_d.append(float(np.nanmean(rb["vals"][int(1.8 * ROLL_BINS):2 * ROLL_BINS]) - np.nanmean(rb["vals"][int(0.8 * ROLL_BINS):ROLL_BINS])))
    ext["roll_twice_minus_budget"] = change_stats(rb_d) if len(rb_d) >= 2 else None
    ext["best_seed_gain"] = max(marks["2.00"]["values"]) if marks.get("2.00") else None
    out["stage4b_extension"] = ext
    return out


# ----------------------------------------------------------------------------------------------- A2. other runs of the record
def all_runs() -> list[dict]:
    """Every stage of every experiment in the frozen record (the copy chosen as in paper_budget.pick), on its lineage."""
    keys = set()
    for f in glob.glob(str(T7 / "*" / "results_cur5" / "cur5_*" / "seed_*" / "stage_*" / "eval_history.csv")):
        p = Path(f)
        keys.add((p.parts[-4], int(p.parts[-3].split("_")[1]), p.parts[-2]))
    runs = []
    for exp, seed, stage in sorted(keys):
        PB.ARMS["_tmp"] = dict(exp=exp, pat=stage, cfg=None, name=exp)
        try:
            got = PB.pick("_tmp", seed)
        finally:
            del PB.ARMS["_tmp"]
        if got is None or Path(got["path"]).stat().st_mtime < PB.RESTART:
            continue
        ln = PB.lineage(got["rows"], 8)
        steps = sorted({r["step"] for r in ln["rows"]})
        diffs = [b - a for a, b in zip(steps, steps[1:]) if (b - a) % 500_000 == 0 and b > a]
        if not diffs:
            continue
        ef = S.mode(diffs)
        grid = PB.on_grid(ln["rows"], ef)
        state = {}
        sp = Path(got["path"]).with_name("stage_state.json")
        if sp.exists():
            try:
                state = json.loads(sp.read_text())
            except ValueError:
                state = {}
        runs.append({"exp": exp, "family": re.sub(rf"_({PB.SITE_SLUGS})$", "", exp),
                     "site": (re.search(rf"_({PB.SITE_SLUGS})$", exp) or [None, None])[1], "seed": seed, "stage": stage,
                     "eval_freq": ef, "steps": np.array(list(grid), float), "sr": np.array(list(grid.values()), float),
                     "reached": max(r["step"] for r in ln["rows"]), "threshold": next((r["step"] for r in ln["rows"] if r["promoted"]), None),
                     "plateau_stops": ln["plateau_stops"], "state": state, "rows": ln["rows"]})
    return runs


def first_pass(sr: np.ndarray, steps: np.ndarray, k: int) -> float | None:
    """First step at which two consecutive evaluations hold at least k captures of 100."""
    ok = sr >= k - 1e-9
    for i in range(1, len(ok)):
        if ok[i] and ok[i - 1]:
            return float(steps[i])
    return None


def other_runs(D: dict, runs: list[dict]) -> dict:
    A = D["arms"]
    out: dict = {}

    # ---- Stage 1 at one site (budget S1X_CAP; ATL3 from the main record): threshold step, or the level at the budget
    BX = D["const"]["S1X_CAP"]
    # Stage 1 at one of the eight sites other than ATL3 (the ATL3 runs carry the budget of Stage 1 of the curriculum)
    s1 = [r for r in runs if r["family"] in ("cur5_s1x", "cur5_s0x") and r["stage"].startswith("stage_1_") and r["site"] != "atl3"]
    assert all(r["state"].get("max_timesteps") in (None, BX) for r in s1), "a Stage 1 run at one site with another budget"
    at_thr = [r for r in s1 if r["threshold"] is not None and r["threshold"] <= BX and r["reached"] < BX]
    at_bud = [r for r in s1 if r["reached"] >= BX]
    rows = []
    for r in at_bud:
        n = even(FINAL_PART * BX / r["eval_freq"])
        m = (r["steps"] > BX / 2) & (r["steps"] <= BX)
        rows.append({"exp": r["exp"], "site": r["site"], "seed": r["seed"], "final": window_mean(r, BX, n), "half": window_mean(r, BX / 2, n),
                     "change": window_mean(r, BX, n) - window_mean(r, BX / 2, n),
                     "rate_per_budget": slope_per_budget(r["steps"][m], r["sr"][m], BX),
                     "roll_none": True})
    thr_steps = sorted(r["threshold"] for r in at_thr)
    k79 = wilson_captures(0.70)
    ch = [x["change"] for x in rows]
    # ATL3 Stage 1 (after the homogeneous Stage 0) is the main record
    atl = [A["S1"]["runs"][s]["threshold"] for s in SEEDS]
    out["stage1_one_site"] = {
        "budget": BX, "runs": len(s1), "at_threshold": len(at_thr), "at_budget": len(at_bud),
        "other": len(s1) - len(at_thr) - len(at_bud),
        "threshold_steps": thr_steps, "threshold_max": max(thr_steps) if thr_steps else None,
        "threshold_median": float(np.median(thr_steps)) if thr_steps else None,
        "share_reached_by_half_budget": sum(1 for x in thr_steps if x <= BX / 2) / len(thr_steps) if thr_steps else None,
        "reached_in_second_half": sum(1 for x in thr_steps if x > BX / 2),
        "sites_at_budget": sorted({r["site"] for r in at_bud}), "sites_at_threshold": sorted({r["site"] for r in at_thr}),
        "at_budget_rows": rows, "at_budget_final_range": [min(x["final"] for x in rows), max(x["final"] for x in rows)] if rows else None,
        "at_budget_change": change_stats(ch) if len(ch) >= 2 else None,
        "at_budget_change_range": [min(ch), max(ch)] if ch else None,
        "at_budget_rising_runs": sum(1 for x in ch if x >= EQ_MARGIN), "at_budget_falling_runs": sum(1 for x in ch if x <= -EQ_MARGIN),
        "at_budget_distance_to_threshold": [k79 - max(x["final"] for x in rows), k79 - min(x["final"] for x in rows)] if rows else None,
        "budget_over_atl3_mean": BX / S.mean(atl), "budget_over_longest_threshold": BX / max(thr_steps) if thr_steps else None,
        "threshold_by_site": {site: sorted(r["threshold"] for r in at_thr if r["site"] == site) for site in sorted({r["site"] for r in at_thr})},
    }

    # ---- the five-evaluation rule: runs it ended, and runs it stopped that were then trained further
    sv = PB.stop_survey()
    ended = sv["plateau_runs"]
    out["rule_ended"] = {"runs": len(ended), "success_min": 100 * min(r["success"] for r in ended), "success_max": 100 * max(r["success"] for r in ended),
                         "headroom_max": 100 - 100 * min(r["success"] for r in ended),
                         "steps_min": min(r["steps"] for r in ended), "steps_max": max(r["steps"] for r in ended),
                         "one_site_total": sv["one_site_last_stage_total"]}
    # level of the last evaluations of every run the rule ended (mean of the last ten evaluations, 1000 episodes)
    lvl10 = []
    for e in ended:
        seed = int(e["seed"].split("_")[1])
        cand = [r for r in runs if r["exp"] == e["experiment"] and r["seed"] == seed]
        if cand:
            r = max(cand, key=lambda x: int(x["stage"].split("_")[1]))
            if len(r["sr"]) >= 10:
                lvl10.append(float(r["sr"][-10:].mean()))
    lvl5 = []
    for e in ended:
        seed = int(e["seed"].split("_")[1])
        cand = [r for r in runs if r["exp"] == e["experiment"] and r["seed"] == seed]
        if cand:
            r = max(cand, key=lambda x: int(x["stage"].split("_")[1]))
            if len(r["sr"]) >= 5:
                lvl5.append(float(r["sr"][-5:].mean()))
    out["rule_ended"]["last_five_mean_min"] = min(lvl5) if lvl5 else None
    out["rule_ended"]["last_ten_mean_range"] = [min(lvl10), max(lvl10)] if lvl10 else None
    out["rule_ended"]["last_ten_n"] = len(lvl10)
    cont = []
    for r in runs:
        for ps in r["plateau_stops"]:
            stop = ps["stop_step"]
            before = r["sr"][r["steps"] <= stop + 1e-6]
            after = r["sr"][r["steps"] > stop + 1e-6]
            if len(before) < 5 or len(after) < 5:
                continue
            cont.append({"exp": r["exp"], "family": r["family"], "seed": r["seed"], "stop_step": stop, "further_steps": r["reached"] - stop,
                         "further_evals": int(len(after)), "before": float(before[-5:].mean()), "after_all": float(after.mean()),
                         "after_end": float(after[-5:].mean()), "change_all": float(after.mean() - before[-5:].mean()),
                         "change_end": float(after[-5:].mean() - before[-5:].mean())})
    one = [c for c in cont if c["family"] in PB.ONE_SITE_LAST]                      # last stages trained at one site
    nine = [c for c in cont if c not in one]                                       # nine-site stages (curriculum, and from a single-site Stage 1)
    main_nine = [c for c in nine if c["family"] in ("cur5_s2", "cur5_s3", "cur5_s4a", "cur5_s4b")]

    def summ(cs: list[dict]) -> dict | None:
        if len(cs) < 2:
            return {"runs": len(cs), "rows": cs}
        return {"runs": len(cs), "rows": cs, "change_all": change_stats([c["change_all"] for c in cs]), "change_end": change_stats([c["change_end"] for c in cs]),
                "further_steps": [min(c["further_steps"] for c in cs), max(c["further_steps"] for c in cs)],
                "before": [min(c["before"] for c in cs), max(c["before"] for c in cs)],
                "gain_max": max(c["change_all"] for c in cs), "gain_min": min(c["change_all"] for c in cs),
                "runs_gaining_margin": sum(1 for c in cs if c["change_all"] >= EQ_MARGIN_TIGHT)}
    out["rule_continued"] = {"nine_site": summ(nine), "one_site": summ(one), "all": summ(cont), "nine_site_curriculum": summ(main_nine),
                             "curriculum_stops": sum(len(r["plateau_stops"]) for r in runs if r["exp"] in ("cur5_s2", "cur5_s3", "cur5_s4a", "cur5_s4b")),
                             "stops_in_record": sum(len(r["plateau_stops"]) for r in runs)}

    # ---- promotion level: the step of the hand-over if the level were 60, 70 or 80 %
    promo = {"captures": {f"{int(100 * L)}": wilson_captures(L) for L in PROMO_LEVELS}, "arms": {}}
    for arm in ("S0", "S1", "S1d", "S2", "S2n", "S3", "S4b", "S2d"):
        a = A[arm]
        B = a["budget"]
        rec = {}
        for L in PROMO_LEVELS:
            k = wilson_captures(L)
            st = {}
            for s, r in a["runs"].items():
                m = r["steps"] <= B
                st[s] = first_pass(r["sr"][m], r["steps"][m], k)
            got = [v for v in st.values() if v is not None]
            lv = [level_at(a["runs"][s], v) for s, v in st.items() if v is not None]
            lv = [x for x in lv if x is not None]
            rec[f"{int(100 * L)}"] = {"captures": k, "step": st, "seeds_passed": len(got), "step_range": [min(got), max(got)] if got else None,
                                      "level_at_pass": [min(lv), max(lv)] if lv else None}
        # the recorded hand-over (the promoted flag of the run, as it ran) for reference
        rec["recorded"] = {s: r["threshold"] if (r["threshold"] is not None and r["threshold"] <= B) else None for s, r in a["runs"].items()}
        promo["arms"][arm] = rec
    # level of a promoted nine-site policy over all later evaluations of the stage (what the rule delivered)
    after = []
    for arm in ("S2", "S3", "S4b"):
        for s, r in A[arm]["runs"].items():
            t = r["threshold"]
            if t is not None and t <= A[arm]["budget"]:
                v = r["sr"][(r["steps"] > t) & (r["steps"] <= A[arm]["budget"])]
                if len(v) >= 4:
                    after.append({"arm": arm, "seed": s, "step": t, "level_after": float(v.mean()), "evals": int(len(v))})
    promo["promoted_level_after"] = after
    promo["promoted_level_after_range"] = [min(x["level_after"] for x in after), max(x["level_after"] for x in after)] if after else None
    p79 = float(1 - stats.binom.cdf(wilson_captures(0.70) - 1, 100, 0.70))
    promo["p_one_evaluation_at_true_70"] = p79
    promo["p_two_in_a_row_at_true_70"] = p79 ** 2
    promo["wilson_lower_of_two_sets"] = 100 * wilson(2 * wilson_captures(0.70), 200)[0]
    out["promotion"] = promo

    # ---- two fixed sets: mean on set A minus mean on set B over the second half of the budget, per run
    setd = []
    for arm in ("S2", "S2d", "S3", "S4b"):
        a = A[arm]
        for s, r in a["runs"].items():
            if not r["at_budget"]:
                continue
            m = (r["steps"] > a["budget"] / 2) & (r["steps"] <= a["budget"])
            sa = [v for v, t, ok in zip(r["sr"], r["sets"], m) if ok and t == "A"]
            sb = [v for v, t, ok in zip(r["sr"], r["sets"], m) if ok and t == "B"]
            if len(sa) >= 3 and len(sb) >= 3:
                setd.append({"arm": arm, "seed": s, "a_minus_b": S.mean(sa) - S.mean(sb), "sd_within_a": S.stdev(sa), "sd_within_b": S.stdev(sb)})
    out["sets"] = {"rows": setd, "a_minus_b_range": [min(x["a_minus_b"] for x in setd), max(x["a_minus_b"] for x in setd)],
                   "abs_max": max(abs(x["a_minus_b"]) for x in setd),
                   "sd_within_range": [min(min(x["sd_within_a"], x["sd_within_b"]) for x in setd), max(max(x["sd_within_a"], x["sd_within_b"]) for x in setd)],
                   "binomial_sd_at_70": 100 * math.sqrt(0.7 * 0.3 / 100)}

    # ---- budgets in other units
    ref = S.mean(atl)
    units = {}
    for arm in ("S0", "S1", "S1d", "S2", "S2d", "S3", "S4a", "S4b"):
        a = A[arm]
        B = a["budget"]
        eps = []
        for s, r in a["runs"].items():
            if r["at_budget"] and not a["early_stop"]:
                ro = PB.rollout_stats(Path(r["path"]).with_name("rollout_history.csv"), r["resume_steps"], a["eval_freq"], B)
                if ro:
                    eps.append(ro["episodes"])
        nine = arm not in ("S0", "S1", "S1d")
        units[arm] = {"steps": B, "updates": math.ceil(B / a["rollout"]), "steps_per_update": a["rollout"],
                      "episodes": S.mean(eps) if eps else None, "episodes_seeds": len(eps), "episodes_lower_bound": B / LIMIT,
                      "episodes_per_site": (S.mean(eps) / 9 if nine else S.mean(eps)) if eps else None,
                      "steps_per_site": B / 9 if nine else B, "multiple_of_stage1": B / ref,
                      "multiple_of_stage1_per_site": (B / 9 if nine else B) / ref,
                      "evaluations": B // a["eval_freq"], "evaluation_episodes": 100 * (B // a["eval_freq"]),
                      "simulated_years": B * STEP_S / (365.25 * 86400), "sweeps": B / 622.0}
    units["S1X"] = {"steps": BX, "updates": math.ceil(BX / 32768), "multiple_of_stage1": BX / ref, "episodes_lower_bound": BX / LIMIT}
    units["stage1_mean_steps"] = ref
    units["full_episodes_per_update"] = 32768 / LIMIT
    units["full_episodes_per_environment_per_update"] = 4096 / LIMIT
    out["units"] = units
    return out


# ----------------------------------------------------------------------------------------------- B, C. benchmark records
GROUPS = {"all": list(R.SITES), **{g: list(s) for g, s in R.GROUPS.items()}}
GROUP_ORDER = ["deep", "grand_banks", "gravel", "shallow", "all"]
N_SITE = 100
KEYS = [(s, i) for s in R.SITES for i in range(N_SITE)]
SITE_IDX = np.repeat(np.arange(len(R.SITES)), N_SITE)
GMASK = {g: np.isin(SITE_IDX, [R.SITES.index(s) for s in ss]) for g, ss in GROUPS.items()}
STEP_LAST = int(math.floor(96 * 3600 / STEP_S)) + 1            # 692: the first step that ends within the last 24 h


def holm(p: list[float]) -> list[float]:
    order = sorted(range(len(p)), key=lambda i: p[i])
    adj, run = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


class Rec:
    """One benchmark record on the 900 common episodes: capture, steps (LIMIT where not captured), raw episodes."""

    def __init__(self, label: str, path, meta: dict | None = None):
        ep = R.load(path)
        missing = [k for k in KEYS if k not in ep]
        assert not missing, (label, len(missing))
        self.label, self.meta, self.ep = label, meta or {}, [ep[k] for k in KEYS]
        self.cap = np.array([bool(e["success"]) for e in self.ep])
        self.steps = np.array([e["steps"] if e["success"] else LIMIT for e in self.ep], float)
        self.has_pos = self.ep[0].get("pos") is not None
        self.has_snr = self.ep[0].get("snr") is not None

    def within(self, t_steps: float) -> np.ndarray:
        return self.cap & (self.steps <= t_steps)

    def radius_steps(self, r_m: float) -> np.ndarray:
        """Step of the first position within r_m of the source (three-dimensional range), LIMIT if never."""
        out = np.full(len(self.ep), float(LIMIT))
        for i, e in enumerate(self.ep):
            p = np.asarray(e["pos"], float)
            d = np.sqrt(((p - np.asarray(e["source_m"], float)) ** 2).sum(axis=1))
            hit = np.nonzero(d[1:] < r_m)[0]
            if len(hit):
                out[i] = hit[0] + 1
        return out


def complete(path: Path) -> bool:
    """True for a record that exists and holds the 900 episodes (a record still being written is skipped)."""
    try:
        return path.exists() and len(json.loads(path.read_text())["episodes"]) >= 900
    except (ValueError, KeyError, OSError):
        return False


def t_steps(hours: float) -> int:
    return LIMIT if hours >= 120 else int(math.floor(hours * 3600 / STEP_S))


def read_reading(rates: list[float], ref: float, padj: list[float]) -> str:
    """How every policy record reads against one reference: 'above', 'below' (all, each resolved) or 'not resolved'."""
    if all(r > ref for r in rates) and all(p < 0.05 for p in padj):
        return "above"
    if all(r < ref for r in rates) and all(p < 0.05 for p in padj):
        return "below"
    return "not resolved"


def benchmark() -> dict:
    pols = [p for p in R.policies() if p["arm"] in ("s2", "s3", "s4a", "s4b")]
    recs = [Rec(p["label"], p["path"], p) for p in pols]
    refs = {m: Rec(m, R.BENCH / f"{m}__ch6.json") for m in ("spiral", "lawnmower", "crw", "oracle", "gradient", "contact_investigation")}
    direct = refs["oracle"].steps
    out: dict = {"policies": [{"label": r.label, "arm": r.meta["arm"], "seed": r.meta["seed"], "final": r.meta["final"]} for r in recs],
                 "n_policies": len(recs), "n_final": sum(r.meta["final"] for r in recs)}

    # ---- B1. capture within T hours of a 120 h episode
    limit: dict = {}
    for g in GROUP_ORDER:
        m = GMASK[g]
        rows = {}
        for h in HOURS:
            ts = t_steps(h)
            rates = [100 * r.within(ts)[m].mean() for r in recs]
            row = {"policies_min": min(rates), "policies_max": max(rates), "policies_mean": S.mean(rates), "steps": ts}
            for name in ("spiral", "lawnmower", "crw"):
                ref = refs[name]
                rr = 100 * ref.within(ts)[m].mean()
                ps = []
                for r in recs:
                    a, b = r.within(ts)[m], ref.within(ts)[m]
                    ps.append(mcnemar(int((a & ~b).sum()), int((~a & b).sum())))
                pa = holm(ps)
                row[name] = {"rate": rr, "above": sum(1 for x in rates if x > rr), "below": sum(1 for x in rates if x < rr),
                             "resolved": sum(1 for p in pa if p < 0.05), "reading": read_reading(rates, rr, pa),
                             "diff_min": min(rates) - rr, "diff_max": max(rates) - rr}
            rows[str(h)] = row
        limit[g] = rows
    out["limit"] = limit
    lawn = refs["lawnmower"]
    out["sweep"] = {"lawnmower_longest_capture_steps": float(lawn.steps[lawn.cap].max()), "spiral_longest_capture_steps": float(refs["spiral"].steps[refs["spiral"].cap].max()),
                    "sweep_steps": 622, "sweep_hours": 622 * STEP_S / 3600, "limit_over_sweep": 864 / 622,
                    "lawnmower_within": {str(h): 100 * lawn.within(t_steps(h)).mean() for h in HOURS},
                    "lawnmower_share_of_sweep": {str(h): 100 * min(1.0, t_steps(h) / 622) for h in HOURS}}
    # headline readings at the limit and at shorter times: how many (group, pattern) readings equal the reading at 120 h
    same = {str(h): sum(1 for g in ("deep", "grand_banks", "gravel", "shallow") for nm in ("spiral", "lawnmower")
                        if limit[g][str(h)][nm]["reading"] == limit[g]["120"][nm]["reading"]) for h in HOURS}
    out["limit_readings_equal_to_120h"] = same

    # ---- B2. time multiple at the deep sites when the limit is T (a failed episode counted at the step of T)
    mult = {}
    m = GMASK["deep"]
    for h in HOURS:
        ts = t_steps(h)
        row = {}
        for name, rr in [("policies", recs), ("spiral", [refs["spiral"]]), ("lawnmower", [refs["lawnmower"]])]:
            med = [float(np.median(np.minimum(r.steps, ts)[m] / direct[m])) for r in rr]
            row[name] = [min(med), max(med)]
        mult[str(h)] = row
    out["deep_time_multiple_by_limit"] = mult

    # ---- B3. the battery input: captures from step 692 on (the first step with an input below 1)
    late = {}
    for g in GROUP_ORDER:
        m = GMASK[g]
        n = int(m.sum())
        pts = [100 * ((r.cap & (r.steps >= STEP_LAST))[m]).sum() / n for r in recs]
        at96 = [100 * r.within(STEP_LAST - 1)[m].mean() for r in recs]
        at120 = [100 * r.cap[m].mean() for r in recs]
        late[g] = {"late_points_min": min(pts), "late_points_max": max(pts), "late_points_mean": S.mean(pts),
                   "at96_min": min(at96), "at96_max": max(at96), "at120_min": min(at120), "at120_max": max(at120),
                   "spiral_at96": 100 * refs["spiral"].within(STEP_LAST - 1)[m].mean(), "lawnmower_at96": 100 * refs["lawnmower"].within(STEP_LAST - 1)[m].mean(),
                   "crw_late_points": 100 * ((refs["crw"].cap & (refs["crw"].steps >= STEP_LAST))[m]).sum() / n}
    out["battery_input"] = {"first_step": STEP_LAST, "groups": late,
                            "deep_late_captures_total": int(sum(((r.cap & (r.steps >= STEP_LAST))[GMASK["deep"]]).sum() for r in recs)),
                            "deep_episodes_total": int(GMASK["deep"].sum()) * len(recs),
                            "deep_longest_capture_steps": float(max(r.steps[GMASK["deep"] & r.cap].max() for r in recs))}
    # the evaluation with the battery input held at 1.0 (in the queue): used when the record is complete
    bf = {}
    for p in pols:
        if not p["final"]:
            continue
        path = R.MM / f"{p['label']}__battery_full.json"
        if complete(path):
            a, b = Rec(p["label"], p["path"]), Rec(p["label"] + "/battery_full", path)
            row = {}
            for g in GROUP_ORDER:
                m = GMASK[g]
                row[g] = {"nominal": 100 * a.cap[m].mean(), "held": 100 * b.cap[m].mean(), "nominal_at96": 100 * a.within(STEP_LAST - 1)[m].mean(),
                          "held_at96": 100 * b.within(STEP_LAST - 1)[m].mean(),
                          "nominal_late": int((a.cap & (a.steps >= STEP_LAST))[m].sum()), "held_late": int((b.cap & (b.steps >= STEP_LAST))[m].sum()),
                          "mcnemar_p": mcnemar(int((a.cap & ~b.cap)[m].sum()), int((~a.cap & b.cap)[m].sum())),
                          "identical_before_692": int(((np.minimum(a.steps, STEP_LAST - 1) == np.minimum(b.steps, STEP_LAST - 1)))[m].sum()), "n": int(m.sum())}
            bf[p["label"]] = row
    out["battery_full_test"] = bf

    # ---- B4. the 30 dB limit of the signal-to-noise ratio input (records that hold the ratio at every step)
    # records that hold every position and the ratio at every step: the interim records of the nine-site arms
    snr_recs = [Rec(p.name.split("__")[0], p, {"arm": "interim"}) for p in sorted(R.BENCH.glob("cur5_s[234]*_seed*__ch6.json"))
                if re.match(r"cur5_s(2|3|4a|4b)_seed\d+__ch6", p.name)]
    assert all(r.has_snr and r.has_pos for r in snr_recs) and snr_recs
    clip = {}
    thr: dict = {g: {str(t): {"steps": [], "episodes": []} for t in THRESHOLDS_DB} for g in GROUP_ORDER}
    for g in GROUP_ORDER:
        m = GMASK[g]
        share, rng30 = [], []
        for r in snr_recs:
            tot = hi = 0
            ranges = []
            cnt = {t: 0 for t in THRESHOLDS_DB}
            epi = {t: 0 for t in THRESHOLDS_DB}
            ne = 0
            for e, ok in zip(r.ep, m):
                if not ok:
                    continue
                s = np.asarray(e["snr"], float)
                p = np.asarray(e["pos"], float)[1:len(s) + 1]
                tot += len(s)
                sel = s >= 30.0
                hi += int(sel.sum())
                if sel.any():
                    src = np.asarray(e["source_m"], float)
                    ranges.append(np.sqrt(((p[sel] - src) ** 2).sum(axis=1)))
                ne += 1
                for t in THRESHOLDS_DB:
                    cnt[t] += int((s > t).sum())
                    epi[t] += int((s > t).any())
            share.append(100 * hi / tot)
            if ranges:
                rng30.append(np.concatenate(ranges))
            for t in THRESHOLDS_DB:
                thr[g][str(t)]["steps"].append(100 * cnt[t] / tot)
                thr[g][str(t)]["episodes"].append(100 * epi[t] / ne)
        allr = np.concatenate(rng30) if rng30 else np.array([])
        clip[g] = {"share_min": min(share), "share_max": max(share), "share_mean": S.mean(share),
                   "range_median_km": float(np.median(allr)) / 1000 if len(allr) else None,
                   "range_p90_km": float(np.percentile(allr, 90)) / 1000 if len(allr) else None,
                   "share_within_10km": 100 * float((allr < 10_000).mean()) if len(allr) else None}
    out["snr_limit"] = {"records": [r.label for r in snr_recs], "n_records": len(snr_recs), "groups": clip,
                        "gradient_capture": {g: 100 * refs["gradient"].cap[GMASK[g]].mean() for g in GROUP_ORDER},
                        "interim_policy_capture": {g: [min(100 * r.cap[GMASK[g]].mean() for r in snr_recs), max(100 * r.cap[GMASK[g]].mean() for r in snr_recs)] for g in GROUP_ORDER}}
    for g in GROUP_ORDER:      # the scripted gradient climb reads the ratio without the limit: paired test against every policy record
        ps = [mcnemar(int((refs["gradient"].cap & ~r.cap)[GMASK[g]].sum()), int((~refs["gradient"].cap & r.cap)[GMASK[g]].sum())) for r in snr_recs]
        out["snr_limit"].setdefault("gradient_reading", {})[g] = read_reading([-100 * r.cap[GMASK[g]].mean() for r in snr_recs], -out["snr_limit"]["gradient_capture"][g], holm(ps))
    out["threshold"] = {"records": len(snr_recs), "groups": {g: {t: {"steps_min": min(v["steps"]), "steps_max": max(v["steps"]), "steps_mean": S.mean(v["steps"]),
                                                                    "episodes_min": min(v["episodes"]), "episodes_max": max(v["episodes"]), "episodes_mean": S.mean(v["episodes"])}
                                                                for t, v in d.items()} for g, d in thr.items()}}
    # the same on a pattern track that reads the sonar (lawnmower with a local square at each detection)
    ci = refs["contact_investigation"]
    pat = {}
    for g in GROUP_ORDER:
        m = GMASK[g]
        tot, cnt = 0, {t: 0 for t in THRESHOLDS_DB}
        for e, ok in zip(ci.ep, m):
            if ok:
                s = np.asarray(e["snr"], float)
                tot += len(s)
                for t in THRESHOLDS_DB:
                    cnt[t] += int((s > t).sum())
        pat[g] = {str(t): 100 * cnt[t] / tot for t in THRESHOLDS_DB}
    out["threshold"]["pattern_track"] = pat

    # ---- C. capture radius: the first step within r of the source on the recorded tracks (records with every position)
    pos_recs = snr_recs
    rad: dict = {"records": [r.label for r in pos_recs], "n_records": len(pos_recs), "radii": {}}
    check = []
    for r_km in RADII_KM:
        st = {r.label: r.radius_steps(1000 * r_km) for r in pos_recs}
        rs = {n: refs[n].radius_steps(1000 * r_km) for n in ("spiral", "lawnmower", "crw", "oracle")}
        if r_km == RADII_KM[0]:
            for r in pos_recs + [refs[n] for n in ("spiral", "lawnmower", "crw", "oracle")]:
                s3 = st[r.label] if r.label in st else rs[r.label]
                check.append({"label": r.label, "identical": int((s3 == r.steps).sum()), "n": len(s3), "max_abs": float(np.abs(s3 - r.steps).max())})
        row = {}
        for g in GROUP_ORDER:
            m = GMASK[g]
            cap = [100 * (s[m] < LIMIT).mean() for s in st.values()]
            med = [float(np.median(s[m] / rs["oracle"][m])) for s in st.values()]
            ent = {"policies_min": min(cap), "policies_max": max(cap), "policies_mean": S.mean(cap), "multiple_min": min(med), "multiple_max": max(med)}
            for n in ("spiral", "lawnmower", "crw"):
                rr = 100 * (rs[n][m] < LIMIT).mean()
                ps = [mcnemar(int(((s[m] < LIMIT) & ~(rs[n][m] < LIMIT)).sum()), int((~(s[m] < LIMIT) & (rs[n][m] < LIMIT)).sum())) for s in st.values()]
                ent[n] = {"rate": rr, "multiple": float(np.median(rs[n][m] / rs["oracle"][m])), "reading": read_reading(cap, rr, holm(ps))}
            ent["direct_median_steps"] = float(np.median(rs["oracle"][m]))
            row[g] = ent
        rad["radii"][f"{r_km:g}"] = row
    rad["check_at_3km"] = check
    rad["check_all_identical"] = all(c["identical"] == c["n"] for c in check)
    rad["readings_equal_to_3km"] = {f"{r:g}": sum(1 for g in ("deep", "grand_banks", "gravel", "shallow") for n in ("spiral", "lawnmower")
                                                   if rad["radii"][f"{r:g}"][g][n]["reading"] == rad["radii"]["3"][g][n]["reading"]) for r in RADII_KM}
    out["radius"] = rad

    # ---- benchmark resolution: 95 % half-widths, and the smallest differences the text rests on
    out["resolution"] = {"evaluation_100_at_70": binom_half(70, 100), "level_400_at_70": binom_half(70, 400), "benchmark_900_at_70": binom_half(70, 900),
                         "benchmark_900_at_50": binom_half(50, 900), "group_300_at_50": binom_half(50, 300), "group_200_at_50": binom_half(50, 200),
                         "site_100_at_50": binom_half(50, 100), "deep_300_wilson_low_at_296": 100 * wilson(296, 300)[0]}

    # ---- interim against final record of the same policy (benchmark at part of the budget and at the budget)
    costs = {c["label"]: c for c in json.loads((R.BENCH / "policy_costs.json").read_text())}
    pairs = []
    for p in pols:
        if not p["final"]:
            continue
        ip = R.BENCH / f"cur5_{p['arm']}_seed{p['seed']}__ch6.json"
        lab = f"cur5_{p['arm']}_seed{p['seed']}"
        if not ip.exists() or lab not in costs or "stage_steps" not in costs[lab]:
            continue
        a, b = Rec(lab, ip), Rec(p["label"], p["path"])
        budget = {"s2": 250e6, "s3": 30e6, "s4a": 30e6, "s4b": 200e6}[p["arm"]]
        row = {"arm": p["arm"], "seed": p["seed"], "interim_stage_steps": costs[lab]["stage_steps"], "interim_fraction": costs[lab]["stage_steps"] / budget, "groups": {}}
        for g in GROUP_ORDER:
            m = GMASK[g]
            lo, hi = wilson(int(b.cap[m].sum()), int(m.sum()))
            row["groups"][g] = {"interim": 100 * a.cap[m].mean(), "final": 100 * b.cap[m].mean(), "change": 100 * (b.cap[m].mean() - a.cap[m].mean()),
                                "mcnemar_p": mcnemar(int((b.cap & ~a.cap)[m].sum()), int((~b.cap & a.cap)[m].sum())),
                                "interim_multiple": float(np.median(a.steps[m] / direct[m])), "final_multiple": float(np.median(b.steps[m] / direct[m]))}
        pairs.append(row)
    out["interim_vs_final"] = pairs

    # ---- F. estimate sets as drawn in the benchmark: root-mean-square u of the set of the date, and of the member drawn
    src = recs[0]
    set_rms = np.array([e["profile_draw"].get("set_rms_u", np.nan) for e in refs["spiral"].ep], float)
    mem = np.array([e["profile_draw"].get("realised_rms", np.nan) for e in refs["spiral"].ep], float)
    out["estimates"] = {"set_rms_min": float(np.nanmin(set_rms)), "set_rms_max": float(np.nanmax(set_rms)),
                        "set_rms_max_departure_pct": 100 * float(np.nanmax(np.abs(set_rms - 1))),
                        "member_rms_sd": float(np.nanstd(mem)), "member_rms_p05": float(np.nanpercentile(mem, 5)), "member_rms_p95": float(np.nanpercentile(mem, 95)),
                        "member_rms_median": float(np.nanmedian(mem)), "member_spread_over_margin": float((np.nanpercentile(mem, 95) - np.nanpercentile(mem, 5)) / 2 / 0.03),
                        "distinct_dates": len({(e["site"], e["profile_draw"].get("true_index")) for e in refs["spiral"].ep}),
                        "distinct_members": len({(e["site"], e["profile_draw"].get("true_index"), e["profile_draw"].get("member")) for e in refs["spiral"].ep})}
    lev_member = None
    for p in pols:
        path = R.MM / f"{p['label']}__truth.json"
        if p["final"] and complete(path):
            eps = json.loads(path.read_text())["episodes"]
            v = [e["profile_draw"].get("benchmark_member_rms_u") for e in eps]
            v = np.array([x for x in v if x is not None], float)
            if len(v) >= 900:
                lev_member = {"record": path.name, "median": float(np.median(v)), "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                              "sd": float(v.std()), "half_spread_over_margin": float((np.percentile(v, 95) - np.percentile(v, 5)) / 2 / 0.03)}
                break
    out["estimates"]["member_level"] = lev_member
    # capture against the size of the error observed, final policies with the conditions that are complete
    cond = {}
    for p in pols:
        if not p["final"]:
            continue
        row = {}
        for c in ("truth", "nominal", "sigma1", "sigma2", "sigma3", "farthest"):
            path = R.MM / f"{p['label']}__{c}.json"
            if complete(path):
                rr = Rec(p["label"] + "/" + c, path)
                lev = [e["profile_draw"].get("level_rms_u") for e in rr.ep if e["profile_draw"].get("level_rms_u") is not None]
                row[c] = {"capture": 100 * rr.cap.mean(), "level_median": float(np.median(lev)) if lev else (0.0 if c == "truth" else None)}
        if "truth" in row and len(row) >= 3:
            cond[p["label"]] = row
    out["estimates"]["capture_by_condition"] = cond
    _ = src
    return out


# ----------------------------------------------------------------------------------------------- B5. records that arrive later
FIVE = None        # mask of the five other sites, set on first use


def newcombe_paired(both: int, a_only: int, b_only: int, neither: int, z: float = Z975) -> tuple[float, float]:
    """Interval of the difference of two paired proportions, a minus b, in points (Newcombe 1998, method 10)."""
    n = both + a_only + b_only + neither
    p1, p2 = (both + a_only) / n, (both + b_only) / n
    l1, u1 = wilson(both + a_only, n, z)
    l2, u2 = wilson(both + b_only, n, z)
    a = (both + a_only) * (b_only + neither) * (both + b_only) * (a_only + neither)
    if a == 0:
        phi = 0.0
    else:
        num = both * neither - a_only * b_only
        num = num - n / 2 if num > n / 2 else (0.0 if num >= 0 else num)
        phi = num / math.sqrt(a)
    lo = (p1 - p2) - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = (p1 - p2) + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return 100 * lo, 100 * hi


def newcombe_indep(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Interval of p1 - p2 for two independent proportions (Newcombe 1998, hybrid score), as fractions."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    return p1 - p2 - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), p1 - p2 + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


_BOOT: dict = {}


def boot_idx(g: str) -> np.ndarray:
    """Episode indices resampled within each site of the group (one fixed draw per group)."""
    if g not in _BOOT:
        rng = np.random.default_rng([BOOT_SEED, list(GROUPS).index(g) if g in GROUPS else 99])
        sites = GROUPS[g] if g in GROUPS else GROUPS["gravel"] + GROUPS["shallow"]
        _BOOT[g] = np.concatenate([R.SITES.index(s_) * N_SITE + rng.integers(0, N_SITE, size=(BOOT_N, N_SITE), dtype=np.int32) for s_ in sites], axis=1)
    return _BOOT[g]


def pair_stats(full: "Rec", part: "Rec", direct: np.ndarray, g: str) -> dict:
    """Record `full` minus record `part` on the same episodes of one site group: capture rate and time multiple."""
    m = GMASK[g]
    a, b = full.cap[m], part.cap[m]
    both, a_only, b_only, neither = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum())
    lo, hi = newcombe_paired(both, a_only, b_only, neither)
    lo90, hi90 = newcombe_paired(both, a_only, b_only, neither, float(stats.norm.ppf(0.95)))
    dt = full.steps / direct - part.steps / direct
    bt = dt[boot_idx(g)].mean(axis=1)
    tlo, thi = np.percentile(bt, [2.5, 97.5])
    return {"n": int(m.sum()), "cap_part": 100 * float(b.mean()), "cap_full": 100 * float(a.mean()), "d": 100 * (a_only - b_only) / int(m.sum()),
            "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90, "p": mcnemar(a_only, b_only), "gained": a_only, "lost": b_only,
            "med_part": float(np.median(part.steps[m] / direct[m])), "med_full": float(np.median(full.steps[m] / direct[m])),
            "dt": float(dt[m].mean()), "dt_lo": float(tlo), "dt_hi": float(thi)}


def midpoint(D: dict) -> dict:
    """The benchmark under the policy saved at half the budget against that under the policy at the budget, same seed.

    Per seed and site group: paired difference in capture rate (Newcombe interval for paired proportions, exact
    McNemar) and mean paired difference of the time multiple (percentile interval of bootstrap resamples within site).
    Over seeds (two or more): mean of the per-seed differences with a t interval. Equivalence at EQ_MARGIN points: the
    90 % interval lies within the margin (one seed: the Newcombe interval; several seeds: the t interval over seeds).
    """
    direct = Rec("oracle", R.BENCH / "oracle__ch6.json").steps
    out: dict = {}
    for arm, (code, tag, suffix, big) in MID.items():
        budget = D["arms"][big]["budget"]
        pairs, fracs = {}, {}
        for seed in SEEDS:
            part = R.MM / f"cur5_{arm}_seed{seed}_{tag}__nominal.json"
            full = R.MM / f"cur5_{arm}_seed{seed}_{suffix}__nominal.json"
            if not (complete(part) and complete(full)):
                continue
            a, b = Rec(full.name, full), Rec(part.name, part)
            pairs[seed] = {g: pair_stats(a, b, direct, g) for g in GROUP_ORDER}
            steps = None
            prov = R.MM / "models" / f"cur5_{arm}_seed{seed}_{tag}.json"
            if prov.exists():
                try:
                    pj = json.loads(prov.read_text())
                    steps = (pj.get("stage_state") or {}).get("checkpoint_stage_steps")
                    if steps is None and str(pj.get("kind", "")).startswith("at:"):
                        steps = float(str(pj["kind"]).split(":")[1])
                except (ValueError, OSError):
                    steps = None
            if steps is None:
                steps = 1e6 * float(re.fullmatch(r"at(\d+)M", tag).group(1))
            fracs[seed] = float(steps) / budget
        rec: dict = {"code": code, "arm": arm, "seeds": sorted(pairs), "n_seeds": len(pairs), "fraction_by_seed": fracs,
                     "fraction": S.mean(fracs.values()) if fracs else None, "pairs": pairs, "summary": {}}
        for g in GROUP_ORDER:
            if not pairs:
                break
            rows = [pairs[s_][g] for s_ in sorted(pairs)]
            sm = {"cap_part": S.mean(r["cap_part"] for r in rows), "cap_full": S.mean(r["cap_full"] for r in rows),
                  "med_part": S.mean(r["med_part"] for r in rows), "med_full": S.mean(r["med_full"] for r in rows)}
            if len(rows) == 1:
                r = rows[0]
                sm.update(d=r["d"], lo=r["lo"], hi=r["hi"], lo90=r["lo90"], hi90=r["hi90"], p=r["p"], dt=r["dt"], dt_lo=r["dt_lo"], dt_hi=r["dt_hi"],
                          interval="Newcombe interval over the episodes of one seed")
            else:
                c = change_stats([r["d"] for r in rows])
                t = tint([r["dt"] for r in rows])
                sm.update(d=c["mean"], lo=c["lo"], hi=c["hi"], lo90=c["lo90"], hi90=c["hi90"], p=None, dt=t["mean"], dt_lo=t["lo"], dt_hi=t["hi"],
                          interval="t interval over seeds", per_seed=[r["d"] for r in rows])
            sm["equivalent"] = bool(-EQ_MARGIN < sm["lo90"] and sm["hi90"] < EQ_MARGIN)
            sm["differs"] = bool(sm["lo"] > 0 or sm["hi"] < 0)
            sm["time_differs"] = bool(sm["dt_lo"] > 0 or sm["dt_hi"] < 0)
            rec["summary"][g] = sm
        out[arm] = rec
    return out


def window_rates(r: "Rec", m: np.ndarray) -> dict:
    """Captures in hours 72 to 96 and in the last 24 h per 100 episodes that reach the window (as paper_mismatch.py)."""
    cap = np.where(r.cap[m], r.steps[m], 10 ** 6)
    win = LIMIT - STEP_LAST
    prev = int(((cap >= STEP_LAST - win) & (cap < STEP_LAST)).sum())
    late = int(((cap >= STEP_LAST) & r.cap[m]).sum())
    reach_prev, reach_late = int((cap >= STEP_LAST - win).sum()), int((cap >= STEP_LAST).sum())
    out = {"prev": prev, "late": late, "reach_prev": reach_prev, "reach_late": reach_late, "capture": 100 * float(r.cap[m].mean()),
           "capture_96h": 100 * float((cap < STEP_LAST).mean())}
    if reach_prev and reach_late:
        lo, hi = newcombe_indep(late, reach_late, prev, reach_prev)
        out.update(prev_per100=100 * prev / reach_prev, late_per100=100 * late / reach_late, rise_lo=100 * lo, rise_hi=100 * hi, rise_resolved=bool(lo > 0))
    return out


def battery_test() -> dict | None:
    """The battery input held at 1.0 against the benchmark input, one policy (PRIMARY), same 900 episodes.

    The criterion of the rise in the last 24 h is that of paper_mismatch.battery(): the rise is resolved where the
    rate of the last 24 h exceeds that of hours 72 to 96 (Newcombe interval above zero); late_lower where, on the
    episodes that reach the last 24 h in both runs, captures are fewer with the input held (exact McNemar, p < 0.05);
    rise_gone = resolved with the benchmark input, not resolved with the input held, and late_lower. All nine sites.
    """
    nom, held = R.MM / f"{PRIMARY}__nominal.json", R.MM / f"{PRIMARY}__battery_full.json"
    if not (complete(nom) and complete(held)):
        return None
    a, b = Rec(PRIMARY, nom), Rec(PRIMARY + "/battery_full", held)
    five = GMASK["gravel"] | GMASK["shallow"]
    out: dict = {"policy": PRIMARY, "groups": {}}
    for g, m in list(GMASK.items()) + [("five", five)]:
        x, y = b.cap[m], a.cap[m]                        # held, nominal
        both, x_only, y_only, neither = int((x & y).sum()), int((x & ~y).sum()), int((~x & y).sum()), int((~x & ~y).sum())
        lo, hi = newcombe_paired(both, x_only, y_only, neither)
        out["groups"][g] = {"nominal": 100 * float(y.mean()), "held": 100 * float(x.mean()), "d": 100 * (x_only - y_only) / int(m.sum()),
                            "lo": lo, "hi": hi, "p": mcnemar(x_only, y_only), "differs": bool(lo > 0 or hi < 0),
                            "nominal_late": int((a.cap & (a.steps >= STEP_LAST))[m].sum()), "held_late": int((b.cap & (b.steps >= STEP_LAST))[m].sum()),
                            "same_steps_before": int((np.minimum(a.steps, STEP_LAST - 1) == np.minimum(b.steps, STEP_LAST - 1))[m].sum()), "n": int(m.sum())}
    m = GMASK["all"]
    wa, wb = window_rates(a, m), window_rates(b, m)
    cn, ch = np.where(a.cap, a.steps, 10 ** 6), np.where(b.cap, b.steps, 10 ** 6)
    reach = (cn >= STEP_LAST) & (ch >= STEP_LAST)
    ln, lh = a.cap & reach, b.cap & reach
    p_late = mcnemar(int((ln & ~lh).sum()), int((lh & ~ln).sum()))
    late_lower = bool(p_late < 0.05 and lh.sum() < ln.sum())
    out.update(window_nominal=wa, window_held=wb, p_late=p_late, late_lower=late_lower,
               rise_nominal=bool(wa.get("rise_resolved", False)), rise_held=bool(wb.get("rise_resolved", False)),
               rise_gone=bool(wa.get("rise_resolved") and not wb.get("rise_resolved", True) and late_lower))
    # readings of this one policy against the two patterns, with the benchmark input and with the input held
    pats = {n: Rec(n, R.BENCH / f"{n}__ch6.json") for n in ("spiral", "lawnmower")}
    same, rows = 0, {}
    for g in ("deep", "grand_banks", "gravel", "shallow"):
        mm = GMASK[g]
        for n, pr in pats.items():
            ref = 100 * float(pr.cap[mm].mean())
            rd = {}
            for key, rr in (("nominal", a), ("held", b)):
                p = mcnemar(int((rr.cap & ~pr.cap)[mm].sum()), int((~rr.cap & pr.cap)[mm].sum()))
                rd[key] = read_reading([100 * float(rr.cap[mm].mean())], ref, [p])
            rows[f"{g}/{n}"] = rd
            same += rd["nominal"] == rd["held"]
    out.update(readings=rows, readings_same=same, readings_n=len(rows))
    return out


def gradient_limited() -> dict | None:
    """Gradient climb with the ratio limited to 30 dB against the gradient climb of the benchmark, same episodes.

    Record of benchmark_gradient_limited.py: 100 episodes at each of the Celtic Sea and North-west Australia sites.
    """
    try:
        if not GRAD_LIMITED.exists():
            return None
        lim = R.load(GRAD_LIMITED)
    except (ValueError, KeyError, OSError):
        return None
    sites = GROUPS["gravel"]
    keys = [(s_, i) for s_ in sites for i in range(N_SITE)]
    if any(k not in lim for k in keys):
        return None
    base = R.load(R.BENCH / "gradient__ch6.json")
    x = np.array([bool(lim[k]["success"]) for k in keys])           # limited
    y = np.array([bool(base[k]["success"]) for k in keys])          # benchmark gradient climb
    both, x_only, y_only, neither = int((x & y).sum()), int((x & ~y).sum()), int((~x & y).sum()), int((~x & ~y).sum())
    lo, hi = newcombe_paired(both, x_only, y_only, neither)
    lo90, hi90 = newcombe_paired(both, x_only, y_only, neither, float(stats.norm.ppf(0.95)))
    p = mcnemar(x_only, y_only)
    over = [100 * float(np.mean([v >= 30.0 for v in lim[k]["snr"]])) for k in keys if lim[k].get("snr")]
    same_track = sum(1 for k in keys if lim[k]["steps"] == base[k]["steps"] and bool(lim[k]["success"]) == bool(base[k]["success"]))
    return {"n": len(keys), "unlimited": 100 * float(y.mean()), "limited": 100 * float(x.mean()), "d": 100 * (x_only - y_only) / len(keys),
            "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90, "p": p, "lower": bool(p < 0.05 and x.sum() < y.sum()),
            "equivalent": bool(-EQ_MARGIN < lo90 and hi90 < EQ_MARGIN), "share_of_steps_at_limit_mean": S.mean(over) if over else None,
            "episodes_with_the_same_outcome_and_steps": same_track}


# ----------------------------------------------------------------------------------------------- D, E. derived values
def derived(D: dict, B: dict) -> dict:
    out: dict = {}
    cfg = json.loads((CFG / "cur5_s0s1.json").read_text())
    rw = cfg["curriculum"]["stages"][1]["env_overrides"]["reward"]
    scale = 0.01
    Rr, p, d, c = rw["terminal_bonus"] / scale, rw["step_penalty"] / scale, rw["detection_reward"] / scale, rw["coverage_reward"] / scale
    hp = cfg["hyperparams"]
    # the stages of the main record all carry this reward
    for name in ("cur5_s2", "cur5_s3", "cur5_s4a", "cur5_s4b", "cur5_s2d", "cur5_s3d"):
        for st in json.loads((CFG / f"{name}.json").read_text())["curriculum"]["stages"]:
            r2 = st["env_overrides"].get("reward")
            assert r2 is None or all(abs(r2[k] - rw[k]) < 1e-12 for k in ("terminal_bonus", "step_penalty", "detection_reward", "coverage_reward")), (name, st["name"])
    squares = 225
    out["reward"] = {
        "capture": Rr, "time_penalty": p, "detection_bonus": d, "coverage_bonus": c,
        "net_step_with_detection": p + d, "net_step_new_square": p + c,
        "capture_sum_min": Rr + LIMIT * p,                               # capture at the last step, no bonus
        "no_capture_sum_max": LIMIT * (p + max(d, c)),                   # every step with the larger bonus
        "sign_separates_capture": bool(Rr + LIMIT * p > 0 > LIMIT * (p + max(d, c))),
        "path_length_ratio_with_detection": 1 / (1 - d / abs(p)),        # a path with a detection at every step is preferred up to this length ratio
        "coverage_total": squares * c, "coverage_total_share_of_capture_pct": 100 * squares * c / Rr,
        "detection_total_max": LIMIT * d, "detection_total_max_share_of_capture_pct": 100 * LIMIT * d / Rr,
        "search_detection_values": json.loads((HERE / "hex" / "hpo_specs" / "prog3_hpo_atl3_shine.json").read_text())["space"]["detection_reward"],
    }
    # the detection threshold enters the detector, the reward and the reference methods; the policy input is the ratio itself
    sensor = (SRC / "entities" / "sensor.py").read_text()
    comps = (SRC / "observation" / "components.py").read_text()
    out["threshold_code"] = {"detector_compares_ratio": "detected = snr > self.threshold_db" in sensor,
                             "input_is_ratio_scaled": 'arr = normalise(arr, "snr", ranges)' in comps and "threshold" not in comps[comps.find("def extract_snr"):comps.find("def extract_snr") + 400]}
    spec = json.loads((HERE / "hex" / "hpo_specs" / "prog3_hpo_atl3_shine.json").read_text())
    sp = spec["space"]
    ref = S.mean(D["arms"]["S1"]["runs"][s]["threshold"] for s in SEEDS)
    refd = S.mean(D["arms"]["S1d"]["runs"][s]["threshold"] for s in SEEDS)
    out["learning"] = {
        "n_envs": cfg["n_envs"], "n_steps": hp["ppo_n_steps"], "steps_per_update": cfg["n_envs"] * hp["ppo_n_steps"], "batch": hp["batch_size"], "epochs": hp["ppo_n_epochs"],
        "minibatches_per_update": cfg["n_envs"] * hp["ppo_n_steps"] // hp["batch_size"], "gradient_steps_per_update": hp["ppo_n_epochs"] * cfg["n_envs"] * hp["ppo_n_steps"] // hp["batch_size"],
        "full_episodes_per_env_per_update": hp["ppo_n_steps"] / LIMIT, "full_episodes_per_update": cfg["n_envs"] * hp["ppo_n_steps"] / LIMIT,
        "n_steps_searched": sp["n_steps"], "n_steps_is_largest_searched": hp["ppo_n_steps"] == max(sp["n_steps"]),
        "net_arch": hp["net_arch"], "net_arch_searched": sp["net_arch"], "net_arch_is_smallest_searched": hp["net_arch"] == [256, 256],
        "batch_searched": sp["batch_size"], "epochs_searched": sp["n_epochs"],
        "search_trials": spec["n_trials"], "search_trial_steps": spec["max_steps"], "trial_over_stage1_steps": spec["max_steps"] / ref,
        "trial_over_stage1d_steps": spec["max_steps"] / refd, "search_capture_range": sp["terminal_bonus"], "search_discount_range": sp["one_minus_gamma"],
        "selected_one_minus_gamma": 1 - hp["gamma"], "selected_capture": Rr,
        "capture_inside_range": bool(sp["terminal_bonus"][0] < Rr < sp["terminal_bonus"][1]),
        "discount_inside_range": bool(sp["one_minus_gamma"][0] < 1 - hp["gamma"] < sp["one_minus_gamma"][1]),
        "capture_log_position": (math.log(Rr) - math.log(sp["terminal_bonus"][0])) / (math.log(sp["terminal_bonus"][1]) - math.log(sp["terminal_bonus"][0])),
        "discount_log_position": (math.log(1 - hp["gamma"]) - math.log(sp["one_minus_gamma"][0])) / (math.log(sp["one_minus_gamma"][1]) - math.log(sp["one_minus_gamma"][0])),
        "evals_per_trial": spec["max_steps"] // spec["eval_freq"],
    }
    # five seeds: spread over seeds against the differences the text rests on; smallest difference detectable with five
    bud = B["arms"]
    c2 = B["comparisons"]["S2_S2d"]["tenths"]["1.0"]["diff"]
    c3 = B["comparisons"]["S3_S3d"]
    last3 = c3["tenths"][f"{c3['last_fraction']:.1f}"]["diff"]

    def detectable(n: int, paired: bool) -> float:
        """Smallest difference in units of the standard deviation found with 80 % power, alpha 0.05 two-sided."""
        df = n - 1 if paired else 2 * n - 2
        scale_ = math.sqrt(1 / n) if paired else math.sqrt(2 / n)
        tc = stats.t.ppf(0.975, df)
        lo, hi = 0.0, 20.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            power = 1 - stats.nct.cdf(tc, df, mid / scale_) + stats.nct.cdf(-tc, df, mid / scale_)
            lo, hi = (mid, hi) if power < 0.8 else (lo, mid)
        return hi
    out["seeds"] = {"n": len(SEEDS), "sd_final": {a: bud[a]["final_level"]["sd"] for a in ("S2", "S2d", "S3", "S4b")},
                    "sd_final_max": max(bud[a]["final_level"]["sd"] for a in ("S2", "S2d", "S3", "S4b")),
                    "stage2_gap": c2["mean"], "stage2_gap_sd": c2["sd"], "stage2_gap_in_sd": c2["mean"] / c2["sd"],
                    "stage3_gap": last3["mean"], "stage3_gap_sd": last3["sd"], "stage3_gap_in_sd": last3["mean"] / last3["sd"],
                    "detectable_paired_in_sd": detectable(len(SEEDS), True), "detectable_unpaired_in_sd": detectable(len(SEEDS), False),
                    "detectable_paired_points_stage2": detectable(len(SEEDS), True) * c2["sd"],
                    "half_width_in_sd": float(stats.t.ppf(0.975, len(SEEDS) - 1) / math.sqrt(len(SEEDS))),
                    "smallest_p_sign_test": 2 * 0.5 ** len(SEEDS)}
    # noise level against the fit of the Wenz curves coded in the simulator (heaviest shipping, f in kHz)
    fk = 0.015
    ns = 40 + 20 * (1.0 - 0.5) + 26 * math.log10(fk) - 60 * math.log10(fk + 0.03)
    nt = 17 - 30 * math.log10(fk)
    nw = 50 + 7.5 * math.sqrt(0.0) + 20 * math.log10(fk) - 40 * math.log10(fk + 0.4)
    nth = -15 + 20 * math.log10(fk)
    wenz = 10 * math.log10(sum(10 ** (x / 10) for x in (ns, nt, nw, nth)))
    models = (SRC / "noise" / "models.py").read_text()
    out["scenario"] = {"wenz_fit_heaviest_shipping_15hz": wenz, "noise_level": 90.0, "noise_above_fit": 90.0 - wenz,
                       "wenz_formula_in_code": all(t in models for t in ("26", "60", "0.03")),
                       "source_level": 190.0, "threshold": 10.0, "loss_limit": 190.0 - 90.0 - 10.0,
                       "speed": 1.0, "battery_h": 120.0, "track_km": 1.0 * 120 * 3600 / 1000, "step_s": STEP_S, "step_m": STEP_S * 1.0,
                       "capture_radius_m": 3000.0, "steps_per_capture_radius": 3000.0 / (STEP_S * 1.0),
                       "domain_km": 44.0, "domain_crossing_steps": 44000 / 500, "domain_crossings_in_battery": 432 / 44.0,
                       "capture_disc_share_of_domain_pct": 100 * math.pi * 3.0 ** 2 / 44.0 ** 2,
                       "start_separation_over_capture_radius": 11.0 / 3.0,
                       "tethys_range_km": 1800.0, "track_share_of_tethys_range_pct": 100 * 432 / 1800.0,
                       "whale_level_mean_db": 189.0, "whale_band_hz": [15, 28]}
    return out


# ----------------------------------------------------------------------------------------------- macros
class _Words(list):
    """Number words of paper_budget.py; a count beyond the list prints as digits (16 policy records, 20 Nov 2026)."""

    def __getitem__(self, i):
        try:
            return list.__getitem__(self, i)
        except IndexError:
            return str(i)


WORDS = _Words(PB.WORDS)
GNAME = {"deep": "Deep", "grand_banks": "Banks", "gravel": "Gravel", "shallow": "Shallow", "all": "All"}
HNAME = {24: "TwentyFour", 48: "FortyEight", 72: "SeventyTwo", 96: "NinetySix", 120: "OneTwenty"}
RNAME = {3.0: "Three", 4.0: "Four", 5.0: "Five", 6.0: "Six"}
TNAME = {0.0: "Zero", 6.0: "Six", 10.0: "Ten", 13.0: "Thirteen"}
# noise spectral density levels at 15 to 20 Hz under shipping, from sources opened on 20 Nov 2026 (typed, with the place):
#   80 dB at 20 Hz, ship traffic, Tasman Sea: National Research Council (2003), Ocean Noise and Marine Mammals, p. 75;
#   about 85 dB, mean at 10 to 50 Hz, Northeast Pacific 2003: McDonald, Hildebrand, Wiggins (2006), JASA 120(2), p. 714.
NOISE_PUBLISHED_DB = (80.0, 85.0)
# fin whale calls: 189 +/- 4 dB re 1 uPa at 1 m over 15 to 28 Hz: Sirovic, Hildebrand, Wiggins (2007), JASA 122(2), abstract
WHALE = {"level": 189, "sd": 4, "band": (15, 28), "depth_m": (20, 50)}
# Tethys long-range vehicle: 1800 km at 1 m/s in three weeks, speed range 0.5 to 1.2 m/s: Hobson et al. (2012), abstract
TETHYS = {"range_km": 1800, "speed": (0.5, 1.2)}
# buoyancy gliders: horizontal speed 0.25 m/s: Rudnick, Davis, Sherman (2016), J. Atmos. Oceanic Technol. 33(6), p. 1113
GLIDER_SPEED = 0.25


def num(x: float, nd: int = 1) -> str:
    return PB.num(x, nd)


def sg(x: float, nd: int = 1) -> str:
    return PB.signed(x, nd)


def rg(lo: float, hi: float, nd: int = 0) -> str:
    a, b = f"{lo:.{nd}f}", f"{hi:.{nd}f}"
    return a if a == b else f"{a} to {b}"


def rgs(lo: float, hi: float, nd: int = 1) -> str:
    a, b = sg(lo, nd), sg(hi, nd)
    return a if a == b else f"{a} to {b}"


def macros(Z: dict) -> dict[str, str]:
    Bg, O, Bn, Dv = Z["budgets"], Z["other"], Z["bench"], Z["derived"]
    A = Bg["arms"]
    M: dict[str, str] = {}
    mg = Bg["margin"]
    M["Margin"], M["MarginTight"] = f"{EQ_MARGIN:g}", f"{EQ_MARGIN_TIGHT:g}"
    M["ResLevel"], M["ResEval"] = f"{mg['resolution_at_70']:.1f}", f"{mg['resolution_one_evaluation_at_70']:.0f}"
    M["PromoDistance"] = f"{mg['distance_stage2_to_promotion']:.1f}"
    M["MarginPromoPct"] = f"{100 * EQ_MARGIN / mg['distance_stage2_to_promotion']:.0f}"
    M["SmallestGapSeed"] = f"{mg['smallest_stage2_gap_seed']:.0f}"
    M["MarginGapPct"] = f"{100 * mg['margin_share_of_smallest_gap']:.0f}"
    binmin = min(A[a]["roll_episodes_per_bin"][0] for a in ("S2", "S3", "S4b"))
    M["RollBinMin"] = PB.thousands(math.floor(binmin / 100) * 100)
    M["RollBins"] = str(ROLL_BINS)
    M["LevelEvals"], M["LevelEpisodes"] = WORDS[LEVEL_EVALS], str(100 * LEVEL_EVALS)
    M["BudRI"], M["BudTwo"], M["BudThree"] = PB.sci(A["S0"]["budget"]), PB.sci(A["S2"]["budget"]), PB.sci(A["S3"]["budget"])
    M["BudOneX"] = PB.sci(O["stage1_one_site"]["budget"])
    M["BudTwoOverRI"] = f"{A['S2']['budget'] / A['S0']['budget']:g}"

    # Stage 0, Stage 1, S1d: the budget never reached
    used = [x for a in ("S0", "S1", "S1d") for x in A[a]["steps_used"]]
    M["PreRuns"] = str(len(used))
    M["PreUsedMin"], M["PreUsedMax"] = PB.millions(min(used)), PB.millions(max(used))
    M["PreUsedPct"] = f"{100 * max(used) / A['S0']['budget']:.0f}"
    M["PreMultMin"] = f"{A['S0']['budget'] / max(used):.0f}"

    # per stage at the budget
    for arm, c in (("S2", "Two"), ("S2d", "TwoD"), ("S3", "Three"), ("S4b", "FourB")):
        a = A[arm]
        B = a["budget"]
        M[f"Final{c}"] = f"{a['final_level']['mean']:.1f}"
        M[f"Final{c}Roll"] = f"{a['roll_final']['mean']:.1f}"
        M[f"SeedSd{c}"] = f"{a['final_level']['sd']:.1f}"
        for tag, mk, src in (("", "5.0", "convergence_roll"), ("Tight", "3.0", "convergence_roll"), ("Eval", "5.0", "convergence_eval")):
            cv = a[src][mk]
            if cv["median"] is not None:
                M[f"Conv{c}{tag}M"] = PB.millions(cv["median"]) if cv["median"] >= 1e6 else f"{cv['median'] / 1e6:.1f}"
                M[f"Conv{c}{tag}Mult"] = f"{cv['multiple_median']:.1f}" if cv["multiple_median"] < 10 else f"{cv['multiple_median']:.0f}"
                M[f"Conv{c}{tag}MultMin"] = f"{cv['multiple_min']:.1f}" if cv["multiple_min"] < 10 else f"{cv['multiple_min']:.0f}"
                M[f"Conv{c}{tag}Seeds"] = WORDS[cv["n_converged"]]
        he, hr = a["second_half_eval"]["0.20"], a["second_half_roll"]["0.20"]
        M[f"Half{c}Eval"], M[f"Half{c}EvalLo"], M[f"Half{c}EvalHi"] = sg(he["mean"]), sg(he["lo90"]), sg(he["hi90"])
        M[f"Half{c}Roll"], M[f"Half{c}RollLo"], M[f"Half{c}RollHi"] = sg(hr["mean"]), sg(hr["lo90"]), sg(hr["hi90"])
        def mark(v: dict) -> str:
            m = ("*" if v["tost"]["equivalent"] else "") + (r"\dagger" if (v["lo"] > 0 or v["hi"] < 0) else "")
            return f"$^{{{m}}}$" if m else ""
        M[f"Half{c}EvalMark"], M[f"Half{c}RollMark"] = mark(he), mark(hr)
        w = a["windows"]
        M[f"Half{c}EvalMin"], M[f"Half{c}EvalMax"] = sg(w["mean_min_eval"]), sg(w["mean_max_eval"])
        M[f"Half{c}RollMin"], M[f"Half{c}RollMax"] = sg(w["mean_min_roll"]), sg(w["mean_max_roll"])
        M[f"Half{c}Min"], M[f"Half{c}Max"] = sg(w["mean_min"]), sg(w["mean_max"])
        M[f"Half{c}HiMax"] = sg(w["hi_max"])
        M[f"Win{c}N"], M[f"Win{c}Eq"], M[f"Win{c}TightEq"] = WORDS[w["n"]], WORDS[w["equivalent"]], WORDS[w["equivalent_tight"]]
        M[f"Win{c}EvalN"], M[f"Win{c}EvalEq"] = WORDS[w["n_eval"]], WORDS[w["equivalent_eval"]]
        M[f"Win{c}RollN"], M[f"Win{c}RollEq"] = WORDS[w["n_roll"]], WORDS[w["equivalent_roll"]]
        M[f"Win{c}EvalDiffer"] = WORDS[w["differs_from_zero_eval"]]
        M[f"RollTotal{c}"] = sg(a["roll_total_change"]["mean"])
        M[f"RollTotal{c}Lo"], M[f"RollTotal{c}Hi"] = sg(a["roll_total_change"]["lo"]), sg(a["roll_total_change"]["hi"])
        M[f"RollFirst{c}"] = f"{a['roll_first_tenth']['mean']:.1f}"
    M["ConvThreeEvalFirstM"] = PB.millions(A["S3"]["first_level_step"])

    # comparisons at every tenth
    for key, c in (("S2_S2d", "Two"), ("S3_S3d", "ThreeD"), ("S3_S3f2d", "ThreeF"), ("S3f2d_S3d", "ThreeFD"), ("S2_S2n", "TwoN"), ("S3_S3n", "ThreeN")):
        cp = Bg["comparisons"][key]
        M[f"Gap{c}Min"], M[f"Gap{c}Max"] = num(cp["diff_min"], 0), num(cp["diff_max"], 0)
        M[f"Gap{c}LoMin"], M[f"Gap{c}HiMax"] = num(cp["lo_min"], 0), num(cp["hi_max"], 0)
        if cp["holds_from"] is not None:
            M[f"Gap{c}FromPct"] = f"{100 * cp['holds_from']:.0f}"
        M[f"Gap{c}LastPct"] = f"{100 * cp['last_fraction']:.0f}"
        M[f"Gap{c}Tenths"] = WORDS[cp["n_tenths"]] if cp["n_tenths"] <= 10 else str(cp["n_tenths"])
        M[f"Gap{c}ExclTenths"] = WORDS[len(cp["excludes_zero_at"])]
    c2 = Bg["comparisons"]["S2_S2d"]["tenths"]
    M["GapTwoHalf"], M["GapTwoHalfPm"] = f"{c2['0.5']['diff']['mean']:.0f}", f"{c2['0.5']['diff']['half_width']:.0f}"
    M["GapTwoFull"], M["GapTwoFullPm"] = f"{c2['1.0']['diff']['mean']:.0f}", f"{c2['1.0']['diff']['half_width']:.0f}"
    M["GapTwoFirst"], M["GapTwoFirstPm"] = f"{c2['0.1']['diff']['mean']:.0f}", f"{c2['0.1']['diff']['half_width']:.0f}"

    # arms from random initialisation
    for arm, c in (("S2d", "TwoD"), ("S3d", "ThreeD"), ("S3f2d", "ThreeF")):
        r = Bg["rising"][arm]
        M[f"Rate{c}"], M[f"Rate{c}Lo"], M[f"Rate{c}Hi"] = sg(r["rate_per_budget"]["mean"]), sg(r["rate_per_budget"]["lo"]), sg(r["rate_per_budget"]["hi"])
        if r["rate_per_budget_roll"]:
            M[f"Rate{c}Roll"] = sg(r["rate_per_budget_roll"]["mean"])
            M[f"Rate{c}RollLo"], M[f"Rate{c}RollHi"] = sg(r["rate_per_budget_roll"]["lo"]), sg(r["rate_per_budget_roll"]["hi"])
        M[f"Behind{c}"] = f"{r['gap']['mean']:.0f}"
        if r["budgets_to_close_at_upper"]:
            M[f"Close{c}"] = f"{math.floor(10 * r['budgets_to_close_at_upper']) / 10:.1f}"       # a lower bound: rounded down
        if r["budgets_to_close_at_mean"]:
            M[f"Close{c}Mean"] = f"{r['budgets_to_close_at_mean']:.1f}"
        M[f"First{c}"], M[f"Last{c}"] = f"{r['level_first']:.0f}", f"{r['level_common']:.0f}"
        M[f"FirstStep{c}M"], M[f"Common{c}M"] = PB.millions(r["first_step"]), PB.millions(r["common_step"])
        M[f"Common{c}Pct"] = f"{100 * r['common_fraction']:.0f}"
    # the Stage 2 level against the promotion threshold: budgets needed at the upper limit of the measured rate
    rate2 = A["S2"]["rate_per_budget_eval"]
    M["RateTwo"], M["RateTwoHi"] = sg(rate2["mean"]), sg(rate2["hi"])
    M["CloseTwoPromo"] = f"{math.floor(10 * mg['distance_stage2_to_promotion'] / rate2['hi']) / 10:.1f}"

    # Stage 4b beyond the budget
    e = Bg["stage4b_extension"]
    M["ExtSeeds"] = WORDS[len(e["seeds_to_twice"])]
    M["ExtFurtherMin"], M["ExtFurtherMax"] = PB.millions(e["further_range"][0]), PB.millions(e["further_range"][1])
    mm = [v["mean"] for v in e["at_multiples"].values()]
    M["ExtMin"], M["ExtMax"] = sg(min(mm)), sg(max(mm))
    t2 = e["at_multiples"]["2.00"]
    M["ExtTwice"], M["ExtTwiceLo"], M["ExtTwiceHi"] = sg(t2["mean"]), sg(t2["lo"]), sg(t2["hi"])
    M["ExtTwiceLoNinety"], M["ExtTwiceHiNinety"] = sg(t2["lo90"]), sg(t2["hi90"])
    M["ExtTwiceMark"] = "$^{*}$" if t2["tost"]["equivalent"] else ""
    M["ExtBestGain"] = f"{max(0.0, e['best_seed_gain']):.1f}"
    M["ExtRoll"], M["ExtRollLo"], M["ExtRollHi"] = sg(e["roll_twice_minus_budget"]["mean"]), sg(e["roll_twice_minus_budget"]["lo"]), sg(e["roll_twice_minus_budget"]["hi"])
    M["ExtOtherM"] = " and ".join(PB.millions(v) for v in e["other"].values())

    # units
    U = O["units"]
    for arm, c in (("S2", "Two"), ("S3", "Three"), ("S4b", "FourB")):
        u = U[arm]
        M[f"Upd{c}"] = PB.thousands(u["updates"])
        M[f"EpK{c}"] = f"{u['episodes'] / 1000:.0f}"
        M[f"EpSiteK{c}"] = f"{u['episodes_per_site'] / 1000:.0f}" if u["episodes_per_site"] >= 10000 else f"{u['episodes_per_site'] / 1000:.1f}"
        M[f"Mult{c}"] = f"{u['multiple_of_stage1']:.0f}" if u["multiple_of_stage1"] >= 10 else f"{u['multiple_of_stage1']:.1f}"
        M[f"MultSite{c}"] = f"{u['multiple_of_stage1_per_site']:.1f}"
    M["UpdRI"] = PB.thousands(U["S0"]["updates"])
    M["OneXMult"] = f"{U['S1X']['multiple_of_stage1']:g}"
    M["StageOneMeanM"] = f"{U['stage1_mean_steps'] / 1e6:.1f}"

    # Stage 1 at one site
    x = O["stage1_one_site"]
    M["OneXRuns"], M["OneXThr"], M["OneXBud"] = str(x["runs"]), str(x["at_threshold"]), str(x["at_budget"])
    M["OneXThrHalf"] = str(x["at_threshold"] - x["reached_in_second_half"])
    M["OneXThrLate"] = WORDS[x["reached_in_second_half"]]
    M["OneXThrMax"] = PB.millions(x["threshold_max"])
    M["OneXThrMaxPct"] = f"{100 * x['threshold_max'] / x['budget']:.0f}"
    M["OneXFinalMin"], M["OneXFinalMax"] = f"{x['at_budget_final_range'][0]:.0f}", f"{x['at_budget_final_range'][1]:.0f}"
    M["OneXChange"], M["OneXChangeLo"], M["OneXChangeHi"] = sg(x["at_budget_change"]["mean"]), sg(x["at_budget_change"]["lo"]), sg(x["at_budget_change"]["hi"])
    M["OneXRising"] = WORDS[x["at_budget_rising_runs"]] if x["at_budget_rising_runs"] <= 10 else str(x["at_budget_rising_runs"])
    M["OneXBudSites"] = WORDS[len(x["sites_at_budget"])]

    # the five-evaluation rule
    r = O["rule_ended"]
    M["RuleEnded"] = str(r["runs"])
    M["RuleEndedMin"], M["RuleEndedMax"] = f"{r['success_min']:.0f}", f"{r['success_max']:.0f}"
    M["RuleHeadroom"] = f"{r['headroom_max']:.0f}"
    c1, c9 = O["rule_continued"]["one_site"], O["rule_continued"]["nine_site"]
    M["ContOneRuns"], M["ContNineRuns"] = str(c1["runs"]), (WORDS[c9["runs"]] if c9["runs"] <= 10 else str(c9["runs"]))
    cm = O["rule_continued"]["nine_site_curriculum"]
    M["ContMainRuns"] = WORDS[cm["runs"]]
    M["ContMain"], M["ContMainLo"], M["ContMainHi"] = sg(cm["change_all"]["mean"]), sg(cm["change_all"]["lo"]), sg(cm["change_all"]["hi"])
    M["ContNineMax"] = f"{c9['gain_max']:.1f}"
    M["ContOne"], M["ContOneLo"], M["ContOneHi"] = sg(c1["change_all"]["mean"]), sg(c1["change_all"]["lo"]), sg(c1["change_all"]["hi"])
    M["ContOneMax"] = f"{c1['gain_max']:.0f}"
    M["ContNine"], M["ContNineLo"], M["ContNineHi"] = sg(c9["change_all"]["mean"]), sg(c9["change_all"]["lo"]), sg(c9["change_all"]["hi"])
    M["ContBeforeMax"] = f"{max(c1['before'][1], c9['before'][1]):.0f}"
    M["ContFurtherMin"], M["ContFurtherMax"] = PB.millions(round(O["rule_continued"]["all"]["further_steps"][0], -6)), PB.millions(round(O["rule_continued"]["all"]["further_steps"][1], -6))

    # promotion level
    pr = O["promotion"]
    M["PromoSixtyCaptures"], M["PromoEightyCaptures"] = str(pr["captures"]["60"]), str(pr["captures"]["80"])
    s2 = pr["arms"]["S2"]
    M["PromoSixtySeeds"], M["PromoSeventySeeds"], M["PromoEightySeeds"] = (WORDS[s2[k]["seeds_passed"]] for k in ("60", "70", "80"))
    M["PromoSixtyMin"], M["PromoSixtyMax"] = PB.millions(s2["60"]["step_range"][0]), PB.millions(s2["60"]["step_range"][1])
    M["PromoSixtyLvlMin"], M["PromoSixtyLvlMax"] = f"{s2['60']['level_at_pass'][0]:.0f}", f"{s2['60']['level_at_pass'][1]:.0f}"
    M["PromoSeventyM"] = " and ".join(PB.millions(v) for v in sorted(v for v in s2["70"]["step"].values() if v is not None))
    M["PromoAfterMin"], M["PromoAfterMax"] = f"{pr['promoted_level_after_range'][0]:.0f}", f"{pr['promoted_level_after_range'][1]:.0f}"
    M["PromoAfterRuns"] = WORDS[len(pr["promoted_level_after"])]
    M["PromoOnePct"] = f"{100 * pr['p_one_evaluation_at_true_70']:.1f}"
    M["PromoPairPct"] = f"{100 * pr['p_two_in_a_row_at_true_70']:.2f}"
    for arm, c in (("S3", "Three"), ("S4b", "FourB")):
        q = pr["arms"][arm]
        M[f"PromoSixty{c}Seeds"], M[f"PromoSeventy{c}Seeds"], M[f"PromoEighty{c}Seeds"] = (WORDS[q[k]["seeds_passed"]] for k in ("60", "70", "80"))
    M["SetDiffMax"] = f"{O['sets']['abs_max']:.1f}"

    # benchmark: capture within T hours, by site group
    L = Bn["limit"]
    for g, gn in GNAME.items():
        for h, hn in HNAME.items():
            row = L[g][str(h)]
            M[f"Lim{gn}{hn}Pol"] = rg(row["policies_min"], row["policies_max"])
            M[f"Lim{gn}{hn}Spiral"], M[f"Lim{gn}{hn}Lawn"] = f"{row['spiral']['rate']:.0f}", f"{row['lawnmower']['rate']:.0f}"
    M["LimPolicies"] = WORDS[Bn["n_policies"]]
    M["LimFinal"] = WORDS[Bn["n_final"]]
    M["LimSameNinetySix"] = WORDS[Bn["limit_readings_equal_to_120h"]["96"]]
    M["LimSameSeventyTwo"] = WORDS[Bn["limit_readings_equal_to_120h"]["72"]]
    M["LimReadings"] = "eight"
    sw = Bn["sweep"]
    M["SweepH"] = f"{sw['sweep_hours']:.0f}"
    M["SweepSteps"] = str(sw["sweep_steps"])
    M["LimitSweeps"] = f"{sw['limit_over_sweep']:.1f}"
    M["SpiralLongest"], M["LawnLongest"] = f"{sw['spiral_longest_capture_steps']:.0f}", f"{sw['lawnmower_longest_capture_steps']:.0f}"
    M["SpiralLongestH"] = f"{sw['spiral_longest_capture_steps'] * STEP_S / 3600:.0f}"
    dm = Bn["deep_time_multiple_by_limit"]
    M["DeepMultMin"] = f"{min(v['policies'][0] for v in dm.values()):.1f}"      # over the policies and over every limit
    M["DeepMultMax"] = f"{max(v['policies'][1] for v in dm.values()):.1f}"
    M["DeepSpiralMult"] = f"{dm['120']['spiral'][0]:.1f}"
    M["DeepMultMinDay"], M["DeepMultMaxDay"] = f"{dm['24']['policies'][0]:.1f}", f"{dm['24']['policies'][1]:.1f}"
    bi = Bn["battery_input"]
    M["BatteryStep"] = str(bi["first_step"])
    M["DeepLate"], M["DeepEpisodes"] = str(bi["deep_late_captures_total"]), PB.thousands(bi["deep_episodes_total"])
    M["DeepLatePtsMax"] = f"{bi['groups']['deep']['late_points_max']:.1f}"
    for g, gn in GNAME.items():
        q = bi["groups"][g]
        M[f"Late{gn}Min"], M[f"Late{gn}Max"] = f"{q['late_points_min']:.0f}", f"{q['late_points_max']:.0f}"
    M["LateFiveMin"] = f"{min(bi['groups']['gravel']['late_points_min'], bi['groups']['shallow']['late_points_min']):.0f}"
    M["LateFiveMax"] = f"{max(bi['groups']['gravel']['late_points_max'], bi['groups']['shallow']['late_points_max']):.0f}"

    # capture radius
    rad = Bn["radius"]
    for rk, rn in RNAME.items():
        for g, gn in GNAME.items():
            q = rad["radii"][f"{rk:g}"][g]
            M[f"Rad{gn}{rn}Pol"] = rg(q["policies_min"], q["policies_max"])
            M[f"Rad{gn}{rn}Spiral"], M[f"Rad{gn}{rn}Lawn"] = f"{q['spiral']['rate']:.0f}", f"{q['lawnmower']['rate']:.0f}"
            M[f"Rad{gn}{rn}Mult"] = rg(q["multiple_min"], q["multiple_max"], 1)
            M[f"Rad{gn}{rn}SpiralMult"] = f"{q['spiral']['multiple']:.1f}"
    M["RadSame"] = WORDS[min(rad["readings_equal_to_3km"].values())]
    M["RadRecords"] = WORDS[rad["n_records"]]
    M["RadCheckSame"] = str(min(c["identical"] for c in rad["check_at_3km"]))
    M["RadMaxKm"] = f"{max(RADII_KM):g}"

    # detection threshold and the 30 dB limit
    th = Bn["threshold"]["groups"]
    for g, gn in GNAME.items():
        for t, tn in TNAME.items():
            q = th[g][str(t)]
            M[f"Thr{gn}{tn}"] = rg(q["steps_min"], q["steps_max"], 0 if q["steps_max"] >= 10 else 1)
            M[f"ThrEp{gn}{tn}"] = rg(q["episodes_min"], q["episodes_max"])
    M["ThrShallowMaxAny"] = f"{max(th['shallow'][str(t)]['steps_max'] for t in THRESHOLDS_DB):.1f}"
    M["ThrGravelMinAny"] = f"{min(th['gravel'][str(t)]['steps_min'] for t in THRESHOLDS_DB):.0f}"
    M["ThrLimitLo"], M["ThrLimitHi"] = f"{190 - 90 - max(THRESHOLDS_DB):g}", f"{190 - 90 - min(THRESHOLDS_DB):g}"
    M["ThrLo"], M["ThrHi"] = f"{min(THRESHOLDS_DB):g}", f"{max(THRESHOLDS_DB):g}"
    sn = Bn["snr_limit"]["groups"]
    M["SnrRecords"] = WORDS[Bn["snr_limit"]["n_records"]]
    M["SnrDeep"] = rg(sn["deep"]["share_min"], sn["deep"]["share_max"])
    M["SnrDeepRangeMed"], M["SnrDeepRangeNinety"] = f"{sn['deep']['range_median_km']:.1f}", f"{sn['deep']['range_p90_km']:.1f}"
    M["SnrBanks"] = rg(sn["grand_banks"]["share_min"], sn["grand_banks"]["share_max"])
    M["SnrBanksRangeNinety"] = f"{sn['grand_banks']['range_p90_km']:.1f}"
    M["SnrGravel"] = rg(sn["gravel"]["share_min"], sn["gravel"]["share_max"])
    M["SnrGravelRangeMed"] = f"{sn['gravel']['range_median_km']:.0f}"
    M["SnrShallowMax"] = f"{sn['shallow']['share_max']:.1f}"
    M["SnrSevenRangeNinety"] = f"{max(sn[g]['range_p90_km'] for g in ('deep', 'grand_banks', 'shallow')):.0f}"
    M["GradGravel"] = f"{Bn['snr_limit']['gradient_capture']['gravel']:.0f}"
    M["PolGravel"] = rg(*Bn["snr_limit"]["interim_policy_capture"]["gravel"])
    M["GradDeep"] = f"{Bn['snr_limit']['gradient_capture']['deep']:.0f}"

    # resolution and seeds
    rs = Bn["resolution"]
    M["ResBench"], M["ResGroup"], M["ResSite"] = f"{rs['benchmark_900_at_50']:.1f}", f"{rs['group_300_at_50']:.1f}", f"{rs['site_100_at_50']:.1f}"
    sd = Dv["seeds"]
    M["SeedSdMax"] = f"{sd['sd_final_max']:.1f}"
    M["GapTwoInSd"], M["GapThreeInSd"] = f"{sd['stage2_gap_in_sd']:.1f}", f"{sd['stage3_gap_in_sd']:.0f}"
    M["DetectSd"], M["HalfWidthSd"] = f"{sd['detectable_paired_in_sd']:.1f}", f"{sd['half_width_in_sd']:.2f}"
    M["DetectTwoPts"] = f"{sd['detectable_paired_points_stage2']:.0f}"

    # reward and learning
    rw, ln = Dv["reward"], Dv["learning"]
    M["NetDet"], M["NetCov"] = num(rw["net_step_with_detection"], 1), num(rw["net_step_new_square"], 2)
    M["CapMin"], M["NoCapMax"] = f"{rw['capture_sum_min']:.0f}", num(rw["no_capture_sum_max"], 1)
    M["PathRatio"] = f"{rw['path_length_ratio_with_detection']:g}"
    M["DetMaxPct"] = f"{rw['detection_total_max_share_of_capture_pct']:.0f}"
    M["FullEpEnv"], M["FullEpUpdate"] = f"{ln['full_episodes_per_env_per_update']:.1f}", f"{ln['full_episodes_per_update']:.0f}"
    M["GradSteps"] = str(ln["gradient_steps_per_update"])
    M["TrialMult"] = f"{ln['trial_over_stage1_steps']:g}"
    M["TrialEvals"] = WORDS[ln["evals_per_trial"]]

    # scenario anchors (published values typed above, with the source) and derived equivalents
    sc = Dv["scenario"]
    M["WenzFit"] = f"{sc['wenz_fit_heaviest_shipping_15hz']:.1f}"
    M["NoiseAboveFit"] = f"{sc['noise_above_fit']:.1f}"
    # a straight track sampled every step has a position inside the capture radius if it passes within r - this distance
    M["StepMissM"] = f"{math.ceil(sc['capture_radius_m'] - math.sqrt(sc['capture_radius_m'] ** 2 - (sc['step_m'] / 2) ** 2)):.0f}"
    M["TwoNSeeds"] = WORDS[len(Bg["comparisons"]["S2_S2n"]["seeds"])]
    # smallest capture radius for which one lawnmower sweep of the central 39.6 km fits within the battery life: n tracks
    # 39.6 / n apart, sweep n * 39.6 + (n - 1) * 39.6 / n km, plus the longest transit to the first corner in the record
    transit_km = (Bn["sweep"]["lawnmower_longest_capture_steps"] - Bn["sweep"]["sweep_steps"]) * sc["step_m"] / 1000
    n_max = max(n for n in range(1, 40) if n * 39.6 + (n - 1) * 39.6 / n + transit_km <= sc["track_km"])
    M["RadiusMinKm"] = f"{math.sqrt((39.6 / n_max / 2) ** 2 + 0.4 ** 2):.1f}"
    M["RadiusMinTracks"] = WORDS[n_max]
    M["SweepBatteryPct"] = f"{100 * (Bn['sweep']['sweep_steps'] * sc['step_m'] / 1000 + transit_km) / sc['track_km']:.0f}"
    three = [Bg["comparisons"][k] for k in ("S2_S2d", "S3_S3d", "S3_S3f2d")]
    M["GapAllMin"], M["GapAllMax"] = num(min(c["diff_min"] for c in three), 0), num(max(c["diff_max"] for c in three), 0)
    M["NoisePubLo"], M["NoisePubHi"] = f"{min(NOISE_PUBLISHED_DB):g}", f"{max(NOISE_PUBLISHED_DB):g}"
    M["NoiseAboveLo"], M["NoiseAboveHi"] = f"{90 - max(NOISE_PUBLISHED_DB):g}", f"{90 - min(NOISE_PUBLISHED_DB):g}"
    M["WhaleLevel"], M["WhaleSd"] = str(WHALE["level"]), str(WHALE["sd"])
    M["WhaleBandLo"], M["WhaleBandHi"] = str(WHALE["band"][0]), str(WHALE["band"][1])
    M["WhaleDepthLo"], M["WhaleDepthHi"] = str(WHALE["depth_m"][0]), str(WHALE["depth_m"][1])
    M["TethysKm"] = PB.thousands(TETHYS["range_km"])
    M["TethysSpeedLo"], M["TethysSpeedHi"] = f"{TETHYS['speed'][0]:g}", f"{TETHYS['speed'][1]:g}"
    M["TrackSharePct"] = f"{100 * sc['track_km'] / TETHYS['range_km']:.0f}"
    M["GliderSpeed"] = f"{GLIDER_SPEED:g}"
    M["DiscPct"] = f"{sc['capture_disc_share_of_domain_pct']:.1f}"
    M["CrossSteps"], M["Crossings"] = f"{sc['domain_crossing_steps']:.0f}", f"{sc['domain_crossings_in_battery']:.1f}"
    M["SepRadii"] = f"{sc['start_separation_over_capture_radius']:.1f}"

    # estimate sets
    es = Bn["estimates"]
    M["SetDepartMax"] = f"{es['set_rms_max_departure_pct']:.1f}"
    if es["member_level"]:
        M["MemberLo"], M["MemberHi"] = f"{es['member_level']['p05']:.2f}", f"{es['member_level']['p95']:.2f}"
        M["MemberOverMargin"] = f"{es['member_level']['half_spread_over_margin']:.0f}"
    cc = es["capture_by_condition"]
    if cc:
        lab = sorted(cc, key=lambda k: -len(cc[k]))[0]
        row = cc[lab]
        caps = [v["capture"] for v in row.values()]
        M["EstCapMin"], M["EstCapMax"] = f"{min(caps):.0f}", f"{max(caps):.0f}"
        M["EstConditions"] = WORDS[len(row)]
        if "farthest" in row:
            M["EstFarLevel"] = f"{row['farthest']['level_median']:.1f}"
            M["EstCapFar"], M["EstCapTruth"] = f"{row['farthest']['capture']:.1f}", f"{row['truth']['capture']:.1f}"

    # benchmark at part of the budget and at the budget (records of the same policy)
    for q in Bn["interim_vs_final"]:
        c = {"s2": "Two", "s3": "Three", "s4a": "FourA", "s4b": "FourB"}[q["arm"]]
        if f"Ivf{c}Frac" in M:
            continue                      # the first seed with both records per arm; all pairs are in the JSON
        M[f"Ivf{c}Frac"] = f"{100 * q['interim_fraction']:.0f}"
        M[f"Ivf{c}Part"], M[f"Ivf{c}Full"] = f"{q['groups']['all']['interim']:.1f}", f"{q['groups']['all']['final']:.1f}"
        M[f"Ivf{c}Change"] = sg(q["groups"]["all"]["change"])
    M["IvfPairs"] = WORDS[len(Bn["interim_vs_final"])]
    return M


# ----------------------------------------------------------------------------------------------- flags (records that arrive later)
GROUP_PHRASE = {"deep": "the three deep-water sites", "grand_banks": "the Grand Banks",
                "gravel": "the Celtic Sea and North-west Australia sites", "shallow": "the North Sea, Persian Gulf and Yellow Sea sites"}


def pval(p_: float) -> str:
    return "$<$0.001" if p_ < 0.001 else f"{p_:.3f}"


def join_names(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def later(Z: dict) -> tuple[dict[str, str], dict[str, bool]]:
    """Values (only where the record exists) and flags (always declared) of the half-budget benchmark, the battery test
    and the limited gradient climb. The text prints by itself from the flags: no sentence is edited by hand."""
    M: dict[str, str] = {}
    F: dict[str, bool] = {}
    four = ("deep", "grand_banks", "gravel", "shallow")
    for arm, (code, *_rest) in MID.items():
        rec = Z["mid"][arm]
        n = rec["n_seeds"]
        sm = rec["summary"].get("all")
        gd = [g for g in four if rec["summary"].get(g, {}).get("differs")]
        F[f"Mid{code}Any"], F[f"Mid{code}Several"], F[f"Mid{code}All"] = n >= 1, n >= 2, n == len(SEEDS)
        F[f"Mid{code}Equiv"] = bool(sm and sm["equivalent"])
        F[f"Mid{code}Differs"] = bool(sm and sm["differs"])
        F[f"Mid{code}TimeDiffers"] = bool(sm and sm["time_differs"])
        F[f"Mid{code}GroupDiffers"] = bool(gd)
        if not n:
            continue
        M[f"Mid{code}Seeds"] = WORDS[n]
        M[f"Mid{code}SeedsText"] = "one seed" if n == 1 else f"{WORDS[n]} seeds"
        M[f"Mid{code}IntervalText"] = "a 95\\,\\% interval" if n == 1 else "a 95\\,\\% interval over seeds"
        M[f"Mid{code}Frac"] = f"{100 * rec['fraction']:.0f}"
        M[f"Mid{code}CapPart"], M[f"Mid{code}CapFull"] = f"{sm['cap_part']:.1f}", f"{sm['cap_full']:.1f}"
        M[f"Mid{code}D"], M[f"Mid{code}DLo"], M[f"Mid{code}DHi"] = sg(sm["d"]), sg(sm["lo"]), sg(sm["hi"])
        M[f"Mid{code}DLoNinety"], M[f"Mid{code}DHiNinety"] = sg(sm["lo90"]), sg(sm["hi90"])
        M[f"Mid{code}MedPart"], M[f"Mid{code}MedFull"] = f"{sm['med_part']:.1f}", f"{sm['med_full']:.1f}"
        M[f"Mid{code}DT"], M[f"Mid{code}DTLo"], M[f"Mid{code}DTHi"] = sg(sm["dt"], 2), sg(sm["dt_lo"], 2), sg(sm["dt_hi"], 2)
        if sm.get("p") is not None:
            M[f"Mid{code}P"] = pval(sm["p"])
        if gd:
            M[f"Mid{code}GroupNames"] = join_names([GROUP_PHRASE[g] for g in gd])
        for g in four:
            q = rec["summary"][g]
            gn = GNAME[g]
            M[f"Mid{code}{gn}CapPart"], M[f"Mid{code}{gn}CapFull"] = f"{q['cap_part']:.1f}", f"{q['cap_full']:.1f}"
            M[f"Mid{code}{gn}D"], M[f"Mid{code}{gn}DLo"], M[f"Mid{code}{gn}DHi"] = sg(q["d"]), sg(q["lo"]), sg(q["hi"])
    F["MidAny"] = any(Z["mid"][a]["n_seeds"] for a in MID)

    # readings of the policies against the two patterns: phrases and table cells, so that no reading is typed in the text
    L, rad = Z["bench"]["limit"], Z["bench"]["radius"]
    order = {"below": 0, "not resolved": 1, "above": 2}
    sym = {"above": "$+$", "below": "$-$", "not resolved": "$\\circ$"}

    def phrase(a: str, b: str) -> str:
        if a == b:
            return {"above": "above both patterns", "below": "below both patterns", "not resolved": "no statistically significant difference from either pattern"}[a]
        pair = {a, b}
        if pair == {"above", "not resolved"}:
            return "above one pattern, with no statistically significant difference from the other"
        if pair == {"below", "not resolved"}:
            return "below one pattern, with no statistically significant difference from the other"
        return "above one pattern and below the other"
    for g in four:
        for h, hn in HNAME.items():
            a, b = L[g][str(h)]["spiral"]["reading"], L[g][str(h)]["lawnmower"]["reading"]
            M[f"Read{GNAME[g]}{hn}"] = phrase(a, b)
            M[f"ReadCell{GNAME[g]}{hn}"] = f"{sym[a]}\\,{sym[b]}"
        for rk, rn in RNAME.items():
            q = rad["radii"][f"{rk:g}"][g]
            M[f"ReadRad{GNAME[g]}{rn}"] = phrase(q["spiral"]["reading"], q["lawnmower"]["reading"])
    toward = sum(1 for g in four for n in ("spiral", "lawnmower") for h in HOURS if order[L[g][str(h)][n]["reading"]] < order[L[g]["120"][n]["reading"]])
    same96 = Z["bench"]["limit_readings_equal_to_120h"]["96"]
    same24 = Z["bench"]["limit_readings_equal_to_120h"]["24"]
    radsame = min(rad["readings_equal_to_3km"].values())

    def of_eight(k: int) -> str:
        return "All eight readings" if k == 8 else ("None of the eight readings" if k == 0 else f"{WORDS[k].capitalize()} of the eight readings")
    F["LimMonotone"] = toward == 0
    F["LimNinetySixSame"] = same96 == 8
    F["RadAllSame"] = radsame == 8
    F["SensLimitOnly"] = same96 == 8 and radsame == 8 and same24 < 8
    M["LimTowardText"] = f"{WORDS[toward].capitalize() if toward <= 20 else toward} of the 32 readings at a shorter limit"
    M["LimSameNinetySixText"], M["RadSameText"] = of_eight(same96), of_eight(radsame)
    M["LimChangedDayText"] = of_eight(8 - same24)

    bt = Z["battery"]
    F["HaveBattery"] = bt is not None
    F["BatReadingsSame"] = bool(bt and bt["readings_same"] == bt["readings_n"])
    F["BatLateRiseNominal"] = bool(bt and bt["rise_nominal"])
    F["BatLateRiseHeld"] = bool(bt and bt["rise_held"])
    F["BatLateLower"] = bool(bt and bt["late_lower"])
    F["BatLateRiseGone"] = bool(bt and bt["rise_gone"])
    F["BatCaptureDiff"] = bool(bt and bt["groups"]["all"]["differs"])
    if bt:
        for g, gn in (("all", "All"), ("five", "Five"), ("deep", "Deep"), ("grand_banks", "Banks")):
            q = bt["groups"][g]
            M[f"Bat{gn}Nominal"], M[f"Bat{gn}Held"] = f"{q['nominal']:.1f}", f"{q['held']:.1f}"
            M[f"Bat{gn}D"], M[f"Bat{gn}DLo"], M[f"Bat{gn}DHi"] = sg(q["d"]), sg(q["lo"]), sg(q["hi"])
            M[f"Bat{gn}LateNominal"], M[f"Bat{gn}LateHeld"] = str(q["nominal_late"]), str(q["held_late"])
        M["BatReadingsChanged"] = WORDS[bt["readings_n"] - bt["readings_same"]].capitalize()
        M["BatReadingsChangedLower"] = WORDS[bt["readings_n"] - bt["readings_same"]]
        M["BatPLate"] = pval(bt["p_late"])

    gl = Z["gradient_limited"]
    F["HaveGradLimited"] = gl is not None
    F["GradLimitedLower"] = bool(gl and gl["lower"])
    F["GradLimitedEquiv"] = bool(gl and gl["equivalent"])
    if gl:
        M["GradLimCap"], M["GradLimBase"] = f"{gl['limited']:.0f}", f"{gl['unlimited']:.0f}"
        M["GradLimD"], M["GradLimDLo"], M["GradLimDHi"] = sg(gl["d"]), sg(gl["lo"]), sg(gl["hi"])
        M["GradLimP"] = pval(gl["p"])
        M["GradLimEpisodes"] = str(gl["n"])
    return M, F


def mismatch_flags() -> dict[str, bool]:
    """Flags of the battery test as written by paper_mismatch.py (empty where the file or a flag is absent)."""
    if TEST or not PMM_TEX.exists():
        return {}
    txt = PMM_TEX.read_text()
    out = {}
    for k in ("HaveBattery", "BatLateRiseGone", "BatLateLower", "BatLateRiseNominal", "BatLateRiseHeld"):
        m = re.search(rf"\\newif\\ifpmm{k}\\pmm{k}(true|false)", txt)
        if m:
            out[k] = m.group(1) == "true"
    return out


# ----------------------------------------------------------------------------------------------- statements of the text
def statements(Z: dict) -> list[dict]:
    """Every qualitative statement typed in sections_new/justification_*.tex, as a test on the record."""
    Bg, O, Bn, Dv = Z["budgets"], Z["other"], Z["bench"], Z["derived"]
    A, C = Bg["arms"], Bg["comparisons"]
    L, rad, th = Bn["limit"], Bn["radius"], Bn["threshold"]["groups"]
    ext = Bg["stage4b_extension"]
    pr = O["promotion"]["arms"]
    x = O["stage1_one_site"]
    c1, c9 = O["rule_continued"]["one_site"], O["rule_continued"]["nine_site"]
    T = [
        ("Stage 0, Stage 1 and S1d: all 15 runs ended at the threshold below 10 % of the budget",
         all(A[a]["ended_at_threshold"] and A[a]["share_of_budget_used_max"] < 0.10 for a in ("S0", "S1", "S1d"))),
        ("Stage 2 minus S2d: every 95 % interval excludes zero at each of the ten tenths, from the first tenth",
         C["S2_S2d"]["holds_from"] == 0.1 and C["S2_S2d"]["n_tenths"] == 10),
        ("Stage 2 rollout change over the second half: equivalent at 5 points in every rollout test",
         A["S2"]["windows"]["equivalent_roll"] == A["S2"]["windows"]["n_roll"]),
        ("Stage 2 evaluations: equivalence at 5 points in some and not all evaluation tests; no evaluation test differs from zero",
         0 < A["S2"]["windows"]["equivalent_eval"] < A["S2"]["windows"]["n_eval"] and A["S2"]["windows"]["differs_from_zero_eval"] == 0),
        ("S2d rose over the second half: the mean change is positive in every test and differs from zero in most evaluation tests",
         A["S2d"]["windows"]["mean_min"] > 0 and A["S2d"]["windows"]["differs_from_zero_eval"] >= 3),
        ("S2d: budgets to close at the upper limit of the rate is at least 2",
         Bg["rising"]["S2d"]["budgets_to_close_at_upper"] >= 2),
        ("Stage 3 training success within 5 points of the final level from the first level on at least three of five seeds (median = first level step)",
         A["S3"]["convergence_eval"]["5.0"]["median"] == A["S3"]["first_level_step"]),
        ("Stage 3: equivalence at 5 points in every test of the second half; at 3 points in most",
         A["S3"]["windows"]["equivalent"] == A["S3"]["windows"]["n"] and A["S3"]["windows"]["equivalent_tight"] > A["S3"]["windows"]["n"] / 2),
        ("Stage 3 rollout capture rate rose over the second half (fifth window: 95 % interval above zero)",
         A["S3"]["second_half_roll"]["0.20"]["lo"] > 0),
        ("Stage 3 minus S3d and Stage 3 minus S3 (from S2d): hold from 20 % to the last common tenth, 60 %",
         C["S3_S3d"]["holds_from"] == 0.2 and C["S3_S3f2d"]["holds_from"] == 0.2 and C["S3_S3d"]["last_fraction"] == 0.6 and C["S3_S3f2d"]["last_fraction"] == 0.6),
        ("S3d success rose within the steps trained (rate above zero on evaluations and on rollouts)",
         Bg["rising"]["S3d"]["rate_excludes_zero"] and Bg["rising"]["S3d"]["rate_roll_excludes_zero"]),
        ("S3d: at least one further budget to close the difference at the upper limit of the rate",
         Bg["rising"]["S3d"]["budgets_to_close_at_upper"] >= 1),
        ("Stage 4a at the budget on one seed only", len(A["S4a"]["seeds_at_budget"]) == 1),
        ("Stage 4b: four seeds trained beyond twice the budget", len(ext["seeds_to_twice"]) == 4),
        ("Stage 4b beyond the budget: equivalent to zero at 5 and at 3 points at 1.25, 1.5, 1.75 and 2 budgets",
         all(v["tost"]["equivalent"] and v["tost_tight"]["equivalent"] for v in ext["at_multiples"].values())),
        ("Stage 4b beyond the budget: no mean difference above zero", all(v["mean"] < 0 for v in ext["at_multiples"].values())),
        ("Stage 4b within the budget: equivalence at 3 points in every test of the second half",
         A["S4b"]["windows"]["equivalent_tight"] == A["S4b"]["windows"]["n"]),
        ("Stage 1 at one site: runs at the budget rose over the second half (95 % interval above zero); budget not shown sufficient",
         x["at_budget_change"]["lo"] > 0 and x["reached_in_second_half"] > 0),
        ("the rule ended runs only at a training success of 95 % or more (single evaluation and mean of the last five)",
         O["rule_ended"]["success_min"] >= 95 and O["rule_ended"]["last_five_mean_min"] >= 95),
        ("every run the rule stopped and that was trained on stood below 95 % at the stop",
         max(c1["before"][1], c9["before"][1]) < 95),
        ("runs at one site trained on after a stop: mean rise above 2 points, and more than 5 points in at least one run",
         c1["change_all"]["mean"] > 2 and c1["gain_max"] > 5),
        ("five nine-site runs of the curriculum were stopped by the rule; four have at least five later evaluations; interval of the change includes zero",
         O["rule_continued"]["curriculum_stops"] == 5 and O["rule_continued"]["nine_site_curriculum"]["runs"] == 4
         and O["rule_continued"]["nine_site_curriculum"]["change_all"]["lo"] < 0 < O["rule_continued"]["nine_site_curriculum"]["change_all"]["hi"]),
        ("promotion level 60 %: all five Stage 2 seeds pass within the budget; 80 %: none; 70 %: one",
         pr["S2"]["60"]["seeds_passed"] == 5 and pr["S2"]["80"]["seeds_passed"] == 0 and pr["S2"]["70"]["seeds_passed"] == 1),
        ("promotion level 60 %: the level at the hand-over is within 5 points of the Stage 2 final level",
         all(abs(v - A["S2"]["final_level"]["mean"]) <= EQ_MARGIN for v in pr["S2"]["60"]["level_at_pass"])),
        ("promotion level 60 % in Stage 3 and Stage 4b: all five seeds; 80 %: none",
         all(pr[a]["60"]["seeds_passed"] == 5 and pr[a]["80"]["seeds_passed"] == 0 for a in ("S3", "S4b"))),
        ("promoted nine-site policies: level over all later evaluations above 70 %", O["promotion"]["promoted_level_after_range"][0] > 70),
        ("lawnmower: one sweep ends before 96 h; the longest spiral capture lies in the last 24 h",
         Bn["sweep"]["sweep_hours"] < 96 and Bn["sweep"]["spiral_longest_capture_steps"] >= STEP_LAST),
        ("capture radius: recomputed steps at 3 km equal the recorded steps in at least 899 of 900 episodes of every record",
         all(c["identical"] >= 899 and c["max_abs"] <= 1 for c in rad["check_at_3km"])),
        ("detection threshold 0 to 13 dB: detection on under 5 % of steps at the three shallow sites, and on over 90 % at the two gravel sites",
         max(th["shallow"][str(t)]["steps_max"] for t in THRESHOLDS_DB) < 5 and min(th["gravel"][str(t)]["steps_min"] for t in THRESHOLDS_DB) > 90),
        ("detection threshold: the share at the deep-water sites stays above 80 % from 0 to 13 dB",
         min(th["deep"][str(t)]["steps_min"] for t in THRESHOLDS_DB) > 80),
        ("the threshold is no input of the policy: the detector compares the ratio, and the input is the scaled ratio",
         Dv["threshold_code"]["detector_compares_ratio"] and Dv["threshold_code"]["input_is_ratio_scaled"]),
        ("30 dB limit: at the deep-water sites, the Grand Banks and the three shallow sites 90 % of the steps at the limit lie within 10 km of the source",
         all(Bn["snr_limit"]["groups"][g]["range_p90_km"] < 10 for g in ("deep", "grand_banks", "shallow"))),
        ("30 dB limit: at the two gravel sites the input is at the limit on over 40 % of steps in every record",
         Bn["snr_limit"]["groups"]["gravel"]["share_min"] > 40),
        ("gradient climb at the two gravel sites: capture rate at or above that of every policy record",
         Bn["snr_limit"]["gradient_capture"]["gravel"] >= Bn["snr_limit"]["interim_policy_capture"]["gravel"][1] - 1e-9),
        ("reward: a captured episode has a positive sum and an episode without capture a negative one; every step is net negative",
         Dv["reward"]["sign_separates_capture"] and Dv["reward"]["net_step_with_detection"] < 0 and Dv["reward"]["net_step_new_square"] < 0),
        ("selected capture reward and discount lie inside the search ranges; rollout length is the largest value searched",
         Dv["learning"]["capture_inside_range"] and Dv["learning"]["discount_inside_range"] and Dv["learning"]["n_steps_is_largest_searched"]),
        ("five seeds: both stage differences exceed the difference detectable with 80 % power",
         Dv["seeds"]["stage2_gap_in_sd"] > Dv["seeds"]["detectable_paired_in_sd"] and Dv["seeds"]["stage3_gap_in_sd"] > Dv["seeds"]["detectable_paired_in_sd"]),
        ("noise level above the fit of the Wenz curves coded in the simulator and above both published values",
         90 > Dv["scenario"]["wenz_fit_heaviest_shipping_15hz"] and 90 > max(NOISE_PUBLISHED_DB) and Dv["scenario"]["wenz_formula_in_code"]),
        ("estimate sets: root-mean-square u of every set drawn in the benchmark within 3 % of 1", Bn["estimates"]["set_rms_max_departure_pct"] < 3.0),
        ("the four nine-site policies at the threshold: level over all later evaluations between 70 and 80 %",
         len(O["promotion"]["promoted_level_after"]) == 4 and 70 < O["promotion"]["promoted_level_after_range"][0] and O["promotion"]["promoted_level_after_range"][1] <= 80),
        ("vehicle speed inside the published range of the long-range vehicle and above the glider speed",
         TETHYS["speed"][0] <= Dv["scenario"]["speed"] <= TETHYS["speed"][1] and Dv["scenario"]["speed"] > GLIDER_SPEED and Dv["scenario"]["track_km"] < TETHYS["range_km"]),
        ("source frequency and level inside the published fin whale values (band, mean plus or minus one standard deviation)",
         WHALE["band"][0] <= 15 <= WHALE["band"][1] and WHALE["level"] - WHALE["sd"] <= Dv["scenario"]["source_level"] <= WHALE["level"] + WHALE["sd"]),
        ("no Stage 0: the Stage 2 difference includes zero at nine or more of ten tenths",
         len(C["S2_S2n"]["excludes_zero_at"]) <= 1),
    ]
    if Bn["estimates"]["capture_by_condition"]:
        cc = Bn["estimates"]["capture_by_condition"]
        lab = sorted(cc, key=lambda k: -len(cc[k]))[0]
        caps = [v["capture"] for v in cc[lab].values()]
        T.append(("capture rate within 5 points over every error size evaluated on one policy", max(caps) - min(caps) <= 5.0))
    return [{"statement": s_, "holds": bool(ok)} for s_, ok in T]


def write_macros(M: dict[str, str], F: dict[str, bool]) -> None:
    taken = set()
    for f in PAPER.glob("numbers_*.tex"):
        if f.name != OUT_TEX.name:
            taken |= set(re.findall(r"\\newcommand\{\\(pj[A-Za-z]+)\}", f.read_text()))
    clash = sorted(k for k in M if "pj" + k in taken)
    assert not clash, f"macro names already defined elsewhere: {clash}"
    lines = ["% Generated by experiments/paper_c/paper_justify.py; do not edit by hand.",
             "% Justification of the design values: tests of the step budgets on the frozen training record, sensitivities on the",
             "% benchmark records, derived equivalents. Published values (noise, whale calls, vehicle range) are typed in the script",
             "% with the source and the place."]
    for k in sorted(M):
        assert re.fullmatch(r"[A-Za-z]+", k), k
        lines.append(f"\\newcommand{{\\pj{k}}}{{{M[k]}\\xspace}}")
    lines.append("% Flags of records that arrive later (always declared): the policies at half the budget (Mid...), the battery")
    lines.append("% input held at one (HaveBattery, Bat...), the gradient climb with the ratio limited to 30 dB (GradLimited...).")
    for k in sorted(F):
        assert re.fullmatch(r"[A-Za-z]+", k) and k not in M, k
        lines.append(f"\\newif\\ifpj{k}\\pj{k}{'true' if F[k] else 'false'}")
    tmp = OUT_TEX.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT_TEX)


def check_text_macros(M: dict[str, str], F: dict[str, bool]) -> list[str]:
    """Macros and flags with the prefix pj used in the text files and absent from the macro file.

    A value macro of a record that has not arrived (names Mid..., Bat... except BatteryStep, GradLim...) stands inside a
    false flag and may be absent.
    """
    missing = []
    for name in ("justification_budgets.tex", "justification_design_values.tex", "justification_sensitivity.tex",
                 "justification_followup_edits.tex"):
        f = PAPER / "sections_new" / name
        if not f.exists():
            continue
        txt = re.sub(r"(?m)^%.*$", "", f.read_text())
        for m in sorted(set(re.findall(r"\\ifpj([A-Za-z]+)", txt))):
            if m not in F:
                missing.append(f"{name}: flag \\ifpj{m}")
        for m in sorted(set(re.findall(r"(?<!\\if)\\pj([A-Za-z]+)", re.sub(r"\\ifpj[A-Za-z]+", " ", txt)))):
            later_value = m.startswith(("Mid", "GradLim")) or (m.startswith("Bat") and m != "BatteryStep")
            if m not in M and not later_value:
                missing.append(f"{name}: \\pj{m}")
    return missing


def main() -> int:
    D = load_arms()
    runs = all_runs()
    Z = {"record": str(T7), "budgets": budgets(D), "other": other_runs(D, runs), "bench": benchmark()}
    Z["derived"] = derived(D, Z["budgets"])
    Z["mid"], Z["battery"], Z["gradient_limited"] = midpoint(D), battery_test(), gradient_limited()
    M = macros(Z)
    ML, F = later(Z)
    assert not set(ML) & set(M), sorted(set(ML) & set(M))
    M.update(ML)
    Z["macros"], Z["flags"] = M, F
    Z["mismatch_flags"] = mismatch_flags()
    Z["statements"] = statements(Z)
    Z["published_values_typed"] = {"noise_db": NOISE_PUBLISHED_DB, "whale": WHALE, "tethys": TETHYS, "glider_speed": GLIDER_SPEED}
    OUT_JSON.write_text(json.dumps(Z, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else None))
    write_macros(M, F)
    for k in sorted(M):
        print(f"  pj{k} = {M[k]}")
    for k in sorted(F):
        print(f"  flag pj{k} = {'true' if F[k] else 'false'}")
    for arm, rec in Z["mid"].items():
        for seed, by in rec["pairs"].items():
            q = by["all"]
            print(f"  half budget, {arm} seed {seed} at {100 * rec['fraction_by_seed'][seed]:.0f} %: capture {q['cap_part']:.1f} -> {q['cap_full']:.1f} "
                  f"({q['d']:+.1f} [{q['lo']:+.1f}, {q['hi']:+.1f}], p {q['p']:.3f}); time multiple {q['dt']:+.2f} [{q['dt_lo']:+.2f}, {q['dt_hi']:+.2f}]")
    for g in ("deep", "grand_banks", "gravel", "shallow"):
        print(f"  readings {g:12s} " + "  ".join(f"{h} h: {Z['bench']['limit'][g][str(h)]['spiral']['reading']} / {Z['bench']['limit'][g][str(h)]['lawnmower']['reading']}" for h in HOURS))
    pm = Z["mismatch_flags"]
    mine = {"HaveBattery": F["HaveBattery"], "BatLateRiseGone": F["BatLateRiseGone"], "BatLateLower": F["BatLateLower"],
            "BatLateRiseNominal": F["BatLateRiseNominal"], "BatLateRiseHeld": F["BatLateRiseHeld"]}
    if pm and pm.get("HaveBattery") and F["HaveBattery"]:
        bad_flags = [k for k in mine if k in pm and pm[k] != mine[k]]
        print("  battery flags " + ("agree with numbers_paper_mismatch.tex" if not bad_flags else
                                    f"DISAGREE WITH numbers_paper_mismatch.tex: {bad_flags}"))
    elif F["HaveBattery"] and pm and not pm.get("HaveBattery"):
        print("  battery record present here; numbers_paper_mismatch.tex has no battery record yet (re-run paper_mismatch.py)")
    bad = 0
    for st in Z["statements"]:
        print(("  holds          " if st["holds"] else "  DOES NOT HOLD  ") + st["statement"])
        bad += not st["holds"]
    miss = check_text_macros(M, F)
    for m in miss:
        print("  MACRO USED IN THE TEXT AND NOT DEFINED:", m)
    print(f"  statements: {len(Z['statements']) - bad} of {len(Z['statements'])} hold; battery_full record: "
          f"{'present' if Z['bench']['battery_full_test'] else 'absent'}; final policy records: {Z['bench']['n_final']} of {Z['bench']['n_policies']}")
    print("wrote", OUT_JSON)
    print("wrote", OUT_TEX, f"({len(M)} macros)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
