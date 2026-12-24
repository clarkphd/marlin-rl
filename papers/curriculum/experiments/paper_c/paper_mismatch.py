#!/usr/bin/env python3
"""Sensitivity of the trained policies to the observed sound speed (Paper C revision, 20 Nov 2026).

Reads the records of the designed test (benchmark_cur5_mismatch.py): output/benchmark_cur5_mismatch/<label>__<condition>.json,
conditions nominal, truth, nearest, sigma1, sigma2, sigma3, farthest, median, zero_ssp, zero_env. Every condition is
run on the 900 benchmark episodes, so conditions are compared episode by episode. Runs with no arguments on whatever
records exist and is re-run as records arrive; nothing that is missing appears in the output.

A condition of a policy enters a site group when all 100 episodes of every site of the group are present, in the
condition and in the reference of a paired comparison. Site groups: the four of paper_records.GROUPS and all nine sites.

Per policy label, condition and site group
  capture     benchmark capture rate (%), Wilson 95 % interval
  time        time as a multiple of the direct transit of the same episode (the `oracle` record), a failed episode
              counted at the 865-step limit: median and mean, each with a bootstrap interval (episodes resampled
              within site)
  level       realised mismatch level, rms u over the domain in forecast standard deviations: median, quartiles, range.
              truth: 0. nearest, sigma, farthest: profile_draw.level_rms_u. nominal: the level of the drawn member,
              levels_<site>.npz[reference_index, estimate_index]. median, zero_ssp, zero_env: no level.
  vs_truth    paired difference from the truth condition over the same episodes. Capture: difference in points with
              the Newcombe (1998, method 10) 95 % interval for paired proportions and the exact McNemar test. Time: the
              ratio of the two times of an episode (the direct transit cancels), given as the geometric mean over
              episodes in per cent, with a paired bootstrap 95 % interval and the bootstrap p value. A mean of raw
              time differences is not used for inference: a handful of failures at the limit carries it. The
              difference of the medians and the mean difference are kept as descriptions.
              Also the share of episodes whose outcome differs, and the share whose track is identical (positions every
              fourth step). A different track shows that the changed inputs changed an action only if a repeated run
              gives the same track; that is tested, not assumed (repeat check below).
  vs_nominal  the same against the nominal condition (the reference of zero_ssp and zero_env).
  vs_median   zero_ssp and zero_env against the median condition: neither holds the information of the day, so the
              difference is the site profile and the marker values below the seabed in the sound-speed inputs.
Two decisions per comparison: `differs` (the 95 % interval excludes zero, as asked) and `sig` (p below 0.05 after the
Holm correction over the four site groups; over all nine sites, and for a single site, the single p). The text and the
table marks use `sig`. Flags per question: ...Diff and ...Sig per site group, ...None, ...Mixed and ...AllFour over the
four groups (from `sig`), ...Quiet when nothing is resolved in any group or over all nine sites, capture or time,
and ...Strong over all nine sites when p is below 0.0025 (Bonferroni over the twenty paired tests of one policy): the
level asked of a sentence that says an observation changed capture rate or time. Direction: ...Worse (a resolved lower
capture rate or longer time in any group or over all nine sites), ...Better, ...CaptureLossNone, <group>...CaptureOnlyLoss,
...CaptureLossSeveral, ...CaptureLossAllFour. Levels taken together: <policy>LevelsQuiet (nothing resolved at any level),
<policy>LevelsNoLoss (nothing worse at any level), with the counts LevelsN, LevelsNWorse, LevelsNBetter.
Dose response (per label and group): slope of capture (points) and of log time (given in per cent) against the
realised level over all level conditions present, within episode (each episode is its own control: the slope is the
sum over episodes of the within-episode covariance of outcome and level divided by the within-episode variance of the
level); interval from a cluster bootstrap over episodes. Also given without the farthest condition, and for raw time.
Training contrast (seed 45): the change from truth to farthest (and to the other conditions) under the Stage 4a policy
minus the change under the Stage 3 policy, per episode, bootstrap interval (capture in points, time as a ratio in %).
Seeds: the paired differences of every seed of an arm, with the range, the mean and a t interval over seeds.
Observational check (nominal records): slope of capture and log time against the level of the drawn member, within site.
Repeat check: the site-specific policies were benchmarked twice by benchmark_cur5.py, routed by the site classifier and
with the site given (benchmark_cur5/cur5_*cls_seed*__ch6.json and *_own__ch6.json). Where the classifier routes an
episode to its own site the same policy runs the same episode with the same inputs in both records; the script counts
those episodes and how many have the same positions at every step, the same step count and the same outcome. The
sentence that reads a different track as an effect of the inputs is printed only when all of them are identical (flag
RepeatAllSame). Scope: these are runs of benchmark_cur5.py, whose environment and stepping code the mismatch runner
shares; no condition of the mismatch runner itself has been run twice.
Battery input (record <label>__battery_full.json: the battery input of the policy held at 1.0, everything else as
nominal), against nominal on the same episodes, per site group: capture rate at the limit and at 96 h (captures at steps
<= 691), captures in hours 72 to 96 (steps 519 to 691) and in the last 24 h (steps >= 692) as counts and per 100
episodes that reach the window (definitions of paper_bench.py), the paired difference in capture at the limit (Newcombe
interval, exact McNemar), and the share of episodes whose track is identical before step 692 and after it. Flag
BatLateRiseGone: see battery().
Level of the site median profile: rms u of the median profile of the benchmark pool against the water of each reference
date (median_levels); it gives the `median` condition a level.
Source of the estimate fields: share of episodes whose field is a CMEMS analysis field instead of a reanalysis field
(used_source of <site>_ch6_volume_eval_my.npz in the prog-v2 cache; left out if the cache is not mounted).

Records in use: those of the policy at the end of training (label suffix _final; _cap200 for Stage 4b, as in
paper_records.ARMS). A record of an earlier checkpoint in the same folder (cur5_<arm>_seed<S>_at<N>M__nominal.json, the
benchmarks at part of a step budget) is left out here and listed under part_budget_records_left_out: it belongs to
paper_bench.py and the budget analysis.
Status of the test (macro pmmStatusSentences): which observations are complete for which policies and seeds when the
script runs, as plain sentences of at most 25 words. The seed of the full test is called "one seed", the others "other
seeds"; policies with the forecast-sized estimate alone are counted in one closing sentence. pmmShownPolicies names the
policies of the table and the figure, and the two row heads of the table (pmmRowHeadSThree, pmmRowHeadSFourA) are
written here so that they say the same; main.tex keeps \\providecommand fallbacks, which no longer take effect.
Five-seed block (21 Nov 2026; arm FIVE_ARM, seeds FIVE_SEEDS): for every condition with complete records under all
five Stage 3 seeds, per site group the mean over seeds of the capture rate and of the median time multiple (the
per-policy values of the one-seed rows), with the seed range: macros <policy>Seeds<Group><Condition>CaptureMean, ...Min,
...Max, ...TimeMedMean, ...TimeMedMin, ...TimeMedMax and the flag <policy>SeedsHave<Condition> (five seeds, and for a
condition other than the water also the water under the same five). The paired difference from the water is in the
seeds macros (<policy>Seeds<Group><Name>DCaptureMean ...); for the two zeroed conditions, whose seeds macros are
against the forecast-sized estimate, the difference from the water is under the names ZeroVsTruth and ZeroEnvVsTruth
(SEED_EXTRA, Stage 3 only). Decision per seeds comparison of the arm: ...Diff (the 95 % t interval over seeds excludes
zero, as before) and ...Sig (two-sided t test over seeds, Holm over the four site groups; over all nine sites the
interval). Direction flags over all nine sites: <policy>SeedsAll<Name>TimeLonger, TimeShorter, CaptureLower,
CaptureHigher, <policy>SeedsAll<Name>Quiet (neither interval excludes zero) and <policy>Seeds<Name>Quiet (nothing
resolved in any site group or over all nine sites). The rows of the block are written to table_pmm_fiveseed.tex in the
manuscript folder (rows only, the column layout of the table of the text; a row per condition with five seeds; marks
from ...Sig against the reference of the condition, as in the one-seed rows) and as the macro pmmFiveSeedRows.
Writes output/paper_mismatch.json and numbers_paper_mismatch.tex in the manuscript folder (prefix \\pmm; \\newif flags,
every flag always declared; value macros only where the records exist). Calls nothing else.
Test hook: PAPER_MISMATCH_TEST=<dir> reads records from <dir> instead and writes both files into <dir>.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

import paper_records as P

TEST = os.environ.get("PAPER_MISMATCH_TEST")
MM = Path(TEST) if TEST else P.MM
PAPER = paths.PAPER
CACHE = paths.CACHE
OUT_JSON = (Path(TEST) if TEST else P.HERE / "output") / "paper_mismatch.json"
OUT_TEX = (Path(TEST) if TEST else PAPER) / "numbers_paper_mismatch.tex"
OUT_ROWS = (Path(TEST) if TEST else PAPER) / "table_pmm_fiveseed.tex"      # rows of the five-seed block of the table

CONDS = ["truth", "nearest", "sigma1", "nominal", "sigma2", "sigma3", "farthest", "median", "zero_ssp", "zero_env"]
LEVEL_CONDS = ["truth", "nearest", "sigma1", "nominal", "sigma2", "sigma3", "farthest"]
DRAWN = ["nearest", "sigma1", "sigma2", "sigma3", "farthest"]          # the level is stored in the record
EXTRA = ["battery_full"]             # read with the conditions, analysed apart (battery input held at 1.0, else nominal)
COND_TAG = {"truth": "Truth", "nearest": "Nearest", "sigma1": "SigmaOne", "nominal": "Nominal", "sigma2": "SigmaTwo",
            "sigma3": "SigmaThree", "farthest": "Far", "median": "Median", "zero_ssp": "Zero", "zero_env": "ZeroEnv"}
REF = {c: "truth" for c in CONDS} | {"zero_ssp": "nominal", "zero_env": "nominal"}   # reference of the paired macros
SITES = list(P.SITES)
GROUPS = {**P.GROUPS, "all": SITES}
GROUP_TAG = {"deep": "Deep", "grand_banks": "Banks", "gravel": "Gravel", "shallow": "Shallow", "all": "All"}
FOUR = ["deep", "grand_banks", "gravel", "shallow"]
SITE_TAG = {"atl3": "Atl", "ne_pacific": "NePacific", "indian_ocean": "IndianOcean", "grand_banks": "GrandBanks",
            "celtic_sea": "CelticSea", "nw_australia": "NwAustralia", "north_sea": "NorthSea", "yellow_sea": "YellowSea",
            "persian_gulf": "PersianGulf"}
ARM_TAG = {"s2": "STwo", "s3": "SThree", "s4a": "SFourA", "s4b": "SFourB"}
PRIMARY_SEED = 45
FINAL_SUFFIX = {arm: suffix for arm, (_, suffix) in P.ARMS.items() if suffix}     # label suffix of the policy at the end of training
STAGE_NAME = {"s2": "Stage~2", "s3": "Stage~3", "s4a": "Stage~3B", "s4b": "Stage~2B"}   # 6 Dec 2026: 4A -> 3B, 4B -> 2B # names of 26 Nov 2026 (23 Nov: Stage 4 range-dependent / range-independent)
LEFT_OUT: set = set()                # labels of earlier checkpoints found in the folder (not part of this analysis)
COMPARISONS = {"Nominal": ("nominal", "truth"), "Far": ("farthest", "truth"), "Median": ("median", "truth"),
               "Zero": ("zero_ssp", "nominal"), "ZeroEnv": ("zero_env", "nominal"),
               # both lack the information of the day; they differ in the site profile and the values below the seabed
               "ZeroVsMedian": ("zero_ssp", "median"),
               # the other observed fields with a level
               "Nearest": ("nearest", "truth"), "SigmaOne": ("sigma1", "truth"), "SigmaTwo": ("sigma2", "truth"),
               "SigmaThree": ("sigma3", "truth")}
# seeds of one arm only (FIVE_ARM): the two zeroed conditions against the water (their COMPARISONS are against the estimate)
SEED_EXTRA = {"ZeroVsTruth": ("zero_ssp", "truth"), "ZeroEnvVsTruth": ("zero_env", "truth")}
FIVE_ARM, FIVE_SEEDS = "s3", (42, 43, 44, 45, 46)     # the five-seed block of the table: Stage 3 policies of the five seeds
#: header comment of table_pmm_fiveseed.tex
ROWS_HEAD = ["% Generated by experiments/paper_c/paper_mismatch.py; do not edit by hand.",
             f"% Five-seed block of the table of observed sound speed conditions: Stage 3 policies of seeds {', '.join(map(str, FIVE_SEEDS))}.",
             "% Rows only, eleven columns; a row per condition with complete records under all five seeds. Cells: mean over the seeds of",
             "% the capture rate (%) and of the median oracle time percentage (%) of each policy. Mark: mean paired difference from the water (zeroed",
             "% inputs: from the forecast-sized estimate) resolved over seeds, t test, Holm over the four site groups.",
             "% In a tabular, read it with the primitive (\\@@input) or use the macro \\pmmFiveSeedRows: \\input{} before \\multicolumn fails."]
SEED_NAME = {"truth": None, "zero_ssp": "Zero", "zero_env": "ZeroEnv"}   # seeds comparison that marks a row (else COND_TAG)
LEVEL_NAMES = ["Nearest", "SigmaOne", "Nominal", "SigmaTwo", "SigmaThree", "Far"]     # comparisons of a level against the water
EP = 100
N = EP * len(SITES)
LIMIT = P.LIMIT
N_BOOT = 10000
ALPHA = 0.05
# the last 24 h, as in paper_bench.py: the battery input is 1.0 until 24 h remain (96 h = 691.2 steps of 500 s); step 692
# is the first step that ends in the last 24 h, and the observation after it is the first with a lower battery input
STEP_S, EPISODE_H, LAST_H = 500.0, 120.0, 24.0
STEP_LAST = int(math.floor((EPISODE_H - LAST_H) * 3600.0 / STEP_S)) + 1     # 692
WINDOW = LIMIT - STEP_LAST                                                  # 173 steps: 692..864, and 519..691 before
ALPHA_STRONG = ALPHA / 20      # an interpretive sentence over all nine sites: Bonferroni over the twenty paired tests of one
#                                policy (ten observations against their reference, capture rate and time)
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
Z = 1.959963984540054
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262]   # t quantile, 1 to 9 degrees of freedom


# ------------------------------------------------------------------------------------------------ statistics
def wilson(k: int, n: int) -> tuple[float, float]:
    p = k / n
    den = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def newcombe_paired(e: int, f: int, g: int, h: int) -> tuple[float, float]:
    """Interval of p1 - p2 for paired proportions (Newcombe 1998, method 10). e: both, f: first only, g: second only."""
    n = e + f + g + h
    p1, p2 = (e + f) / n, (e + g) / n
    l1, u1 = wilson(e + f, n)
    l2, u2 = wilson(e + g, n)
    a = (e + f) * (g + h) * (e + g) * (f + h)
    if a == 0:
        phi = 0.0
    else:
        num = e * h - f * g
        num = num - n / 2 if num > n / 2 else (0.0 if num >= 0 else num)
        phi = num / math.sqrt(a)
    th = p1 - p2
    lo = th - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = th + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return lo, hi


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(b, c) + 1)) / 2 ** n)


def pct(v: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def boot_p(b: np.ndarray) -> float:
    """Two-sided bootstrap p value of a statistic whose null value is zero."""
    n = len(b)
    return float(min(1.0, 2 * min((np.sum(b <= 0) + 1) / (n + 1), (np.sum(b >= 0) + 1) / (n + 1))))


def t_two_sided(t: float, df: int) -> float:
    """Two-sided p value of Student's t with df degrees of freedom (finite series for integer df, Abramowitz and
    Stegun 26.7.3 and 26.7.4)."""
    if not math.isfinite(t):
        return 0.0 if t == t else 1.0
    th = math.atan(abs(t) / math.sqrt(df))
    s_, c_ = math.sin(th), math.cos(th)
    if df % 2:
        term, acc = 1.0, 0.0
        for j in range(1, (df - 1) // 2 + 1):          # cos, (2/3) cos^3, (2 4)/(3 5) cos^5, ...
            term = c_ if j == 1 else term * c_ * c_ * (2 * j - 2) / (2 * j - 1)
            acc += term
        a = 2 / math.pi * (th + s_ * acc)
    else:
        term, acc = 1.0, 1.0
        for j in range(1, (df - 2) // 2 + 1):          # 1, (1/2) cos^2, (1 3)/(2 4) cos^4, ...
            term *= c_ * c_ * (2 * j - 1) / (2 * j)
            acc += term
        a = s_ * acc
    return float(min(1.0, max(0.0, 1.0 - a)))


def excludes_zero(lo: float, hi: float) -> bool:
    return bool(lo > 0 or hi < 0)


def holm(by: dict, pkey: str, name: str) -> None:
    """Add <name>_p_holm and <name>_sig to the entries of by: Holm over the four site groups, the single p elsewhere."""
    ps = {g: by[g][pkey] for g in FOUR if g in by}
    run = 0.0
    for j, g in enumerate(sorted(ps, key=ps.get)):
        run = max(run, min(1.0, (len(FOUR) - j) * ps[g]))
        by[g][f"{name}_p_holm"] = run
        by[g][f"{name}_sig"] = bool(run < ALPHA)
    for g in by:
        if g not in FOUR:
            by[g][f"{name}_sig"] = bool(by[g][pkey] < ALPHA)


# ------------------------------------------------------------------------------------------------ records
def index_of(site: str, ep: int) -> int:
    return SITES.index(site) * EP + ep


def gidx(sites) -> np.ndarray:
    return np.concatenate([np.arange(EP) + SITES.index(s) * EP for s in sites])


def median_levels() -> dict | None:
    """Level of the site median profile against the water of every held-out reference date: site -> (n_dates,).

    rms u over the model columns and depth levels with water, as benchmark_cur5_mismatch.build_levels computes it for
    a stored field (the same formula reproduces levels_<site>.npz to 1e-6 on the stored fields). The profile is the
    `median` of the benchmark pool <site>_eval_tb.npz, which is what the `median` condition observes at every position;
    it equals the median of the training pool, the Stage 1 profile. None if the cache is not mounted.
    """
    out = {}
    try:
        for site in SITES:
            pool = next(q for q in (CACHE / f"{site}_eval_tb.npz", CACHE.parents[1] / "paper_b" / "cache" / f"{site}_eval_tb.npz") if q.exists())
            z = np.load(pool, allow_pickle=True)
            d = np.load(CACHE / f"{site}_ch6_volume_eval_my.npz", allow_pickle=False)
            f3 = np.load(CACHE / f"{site}_field3d.npz", allow_pickle=False)
            mask, dn = d["water_mask"], d["depth_native"].astype(np.float64)
            scale = np.broadcast_to(d["sigma_c_native"], mask.shape)[mask]
            zs = f3["depths"].astype(np.float64)
            index = {str(x)[:10]: k for k, x in enumerate(f3["dates"])}
            med = np.broadcast_to(np.interp(dn, np.asarray(z["depths"], np.float64), np.asarray(z["median"], np.float64)), mask.shape)[mask]
            lv = np.empty(len(d["truth_dates"]))
            for i, date in enumerate(str(x)[:10] for x in d["truth_dates"]):
                fa = f3["c"][index[date]].astype(np.float64)
                tr = np.empty(mask.shape)
                for a in range(mask.shape[0]):
                    for b in range(mask.shape[1]):
                        tr[a, b] = np.interp(dn, zs, fa[a, b])
                lv[i] = np.sqrt((((med - tr[mask]) / scale) ** 2).mean())
            out[site] = lv
    except (StopIteration, FileNotFoundError, OSError, KeyError) as exc:
        print(f"  level of the site median profile left out ({type(exc).__name__}: {exc})")
        return None
    return out


def read_records() -> dict:
    """label -> condition -> arrays over the 900 episodes (NaN or False where an episode is absent)."""
    direct = P.direct_transit()
    oracle = P.method("oracle")
    levels = {}
    medlev = median_levels()
    out: dict = {}
    for f in sorted(MM.glob("cur5_*__*.json")):
        label, tag = f.name[:-5].split("__")
        if tag not in CONDS + EXTRA:
            continue
        if not is_final(label):          # a checkpoint before the end of training (for example ..._at20M)
            LEFT_OUT.add(label)
            continue
        try:
            eps = list(P.load(f).values())
        except (json.JSONDecodeError, KeyError):
            print(f"  unreadable, left out: {f.name}")
            continue
        a = {"have": np.zeros(N, bool), "ok": np.zeros(N, bool), "t": np.full(N, np.nan), "level": np.full(N, np.nan),
             "member": np.full(N, np.nan), "rms": np.full(N, np.nan), "ref": np.full(N, -1), "row": np.full(N, -1),
             "date": [""] * N, "steps": np.full(N, -1), "track": [None] * N}
        for r in eps:
            if r["site"] not in SITES or not 0 <= r["episode"] < EP:
                continue
            k = (r["site"], r["episode"])
            i = index_of(*k)
            o = oracle[k]
            assert max(abs(x - y) for x, y in zip(r["start_m"] + r["source_m"], o["start_m"] + o["source_m"])) < 1.0, \
                f"{f.name} {k}: start or source differs from the benchmark episode"
            d = r["profile_draw"]
            a["have"][i] = True
            a["ok"][i] = bool(r["success"])
            a["t"][i] = (r["steps"] if r["success"] else LIMIT) / direct[k]
            a["steps"][i] = int(r["steps"])
            if r.get("pos4"):
                a["track"][i] = np.asarray(r["pos4"], dtype=np.int32)       # every fourth position, to the metre
            elif r.get("pos"):
                a["track"][i] = np.rint(np.asarray(r["pos"][::4], dtype=np.float64)).astype(np.int32)
            a["ref"][i] = int(d["reference_index"])
            a["date"][i] = str(d.get("truth_date", ""))
            a["rms"][i] = float(d.get("realised_rms", np.nan))
            if r["site"] not in levels:
                lf = P.MM / f"levels_{r['site']}.npz"
                levels[r["site"]] = np.load(lf, allow_pickle=False)["rms_u"] if lf.exists() else None
            lv = levels[r["site"]]
            # the member of the benchmark set drawn for the episode (what `nominal` observes); nominal records keep its
            # index only, the other conditions also keep its level
            if tag in ("nominal", "zero_ssp", "zero_env", "battery_full"):
                a["row"][i] = int(d["estimate_index"])
                if lv is not None:
                    a["member"][i] = float(lv[a["ref"][i], a["row"][i]])
            elif "benchmark_member_rms_u" in d:
                a["member"][i] = float(d["benchmark_member_rms_u"])
            if tag == "truth":
                a["level"][i] = 0.0
            elif tag in DRAWN:
                a["level"][i] = float(d["level_rms_u"])
                a["row"][i] = int(d["estimate_index"])
            elif tag == "nominal":
                a["level"][i] = a["member"][i]
            elif tag == "median" and medlev is not None:
                a["level"][i] = float(medlev[r["site"]][a["ref"][i]])
        a["lt"] = np.log(a["t"])
        out.setdefault(label, {})[tag] = a
    # the water of an episode and the member drawn for the benchmark are the same in every record
    date: dict = {}
    member: dict = {}
    for label, cs in out.items():
        for tag, a in cs.items():
            for i in np.flatnonzero(a["have"]):
                assert date.setdefault(i, a["date"][i]) == a["date"][i], f"{label} {tag}: reference date of episode {i} differs"
                if np.isfinite(a["member"][i]):
                    assert abs(member.setdefault(i, a["member"][i]) - a["member"][i]) < 1e-4, f"{label} {tag}: member level of episode {i} differs"
    return out


def parse(label: str):
    m = re.fullmatch(r"cur5_(s\d[a-z]?)_seed(\d+)(?:_(\w+))?", label)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def is_final(label: str) -> bool:
    """True for the record label of a policy at the end of training (cur5_s3_seed45_final, cur5_s4b_seed45_cap200)."""
    m = re.fullmatch(r"cur5_(s\d[a-z]?)_seed(\d+)_(\w+)", label)
    return bool(m and FINAL_SUFFIX.get(m.group(1)) == m.group(3))


class Boot:
    """Episode resamples within site, shared by every statistic (common random numbers keep comparisons paired)."""

    def __init__(self, n_boot: int = N_BOOT, seed: int = 20261120):
        rng = np.random.default_rng(seed)
        self.site = {s: (rng.integers(0, EP, (n_boot, EP)) + SITES.index(s) * EP).astype(np.int16) for s in SITES}
        self._g: dict = {}

    def idx(self, sites) -> np.ndarray:
        key = tuple(sites)
        if key not in self._g:
            self._g[key] = np.concatenate([self.site[s] for s in sites], axis=1)
        return self._g[key]


def complete(a: dict | None, sites) -> bool:
    return a is not None and bool(a["have"][gidx(sites)].all())


def describe(a: dict, tag: str, sites, boot: Boot, cache: dict, key) -> dict:
    gi, bi = gidx(sites), boot.idx(sites)
    ok, t = a["ok"][gi], a["t"][gi]
    k, n = int(ok.sum()), len(gi)
    lo, hi = wilson(k, n)
    tb = a["t"][bi]
    med_b, mean_b = np.median(tb, axis=1), tb.mean(axis=1)
    cache[key] = med_b
    out = {"n": n, "captured": k, "capture": 100 * k / n, "capture_lo": 100 * lo, "capture_hi": 100 * hi,
           "time_median": float(np.median(t)), "time_median_lo": pct(med_b)[0], "time_median_hi": pct(med_b)[1],
           "time_mean": float(t.mean()), "time_mean_lo": pct(mean_b)[0], "time_mean_hi": pct(mean_b)[1]}
    if (tag in LEVEL_CONDS or tag == "median") and np.isfinite(a["level"][gi]).all():
        lv = a["level"][gi]
        out.update({"level_median": float(np.median(lv)), "level_min": float(lv.min()), "level_max": float(lv.max()),
                    "level_q25": float(np.percentile(lv, 25)), "level_q75": float(np.percentile(lv, 75))})
    if tag in ["nominal", "median"] + DRAWN and np.isfinite(a["rms"][gi]).all():
        out["rms_ms_median"] = float(np.median(a["rms"][gi]))        # rms of observed minus water on the simulation grid
    return out


def repeat_check() -> dict | None:
    """Run-to-run reproducibility of the benchmark: episodes run twice with the same policy and the same inputs."""
    pairs = []
    for fa in sorted(P.BENCH.glob("cur5_*cls_seed*__ch6.json")):
        fb = fa.with_name(fa.name.replace("__ch6.json", "_own__ch6.json"))
        if fa.name.endswith("_own__ch6.json") or not fb.exists():
            continue
        try:
            A, B = P.load(fa), P.load(fb)
        except (json.JSONDecodeError, KeyError):
            continue
        n = same = other = other_same = 0
        for k, r in A.items():
            o = B.get(k)
            if o is None or "routed_to" not in r:
                continue
            eq = r["pos"] == o["pos"] and r["steps"] == o["steps"] and r["success"] == o["success"]
            if r["routed_to"] == k[0] and o.get("routed_to", k[0]) == k[0]:
                n, same = n + 1, same + int(eq)
            else:                      # another policy ran in the routed record: not a repeat
                other, other_same = other + 1, other_same + int(eq)
        if n:
            pairs.append({"routed": fa.name, "site_given": fb.name, "repeated_episodes": n, "identical": same,
                          "other_policy_episodes": other, "other_policy_identical": other_same})
    if not pairs:
        return None
    return {"pairs": pairs, "repeated_episodes": sum(p_["repeated_episodes"] for p_ in pairs),
            "identical": sum(p_["identical"] for p_ in pairs), "runner": "benchmark_cur5.py"}


def tracks(a: dict, r: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """Per episode: is the track of a identical to that of r, and the first recorded step at which they part.

    Nothing but the observed sound speed differs between two conditions. Whether a different track then shows that
    the inputs changed an action depends on repeated runs giving the same track: see repeat_check. Positions are kept
    every fourth step.
    """
    same, first = np.zeros(N, bool), np.full(N, np.nan)
    for i in range(N):
        ta, tr = a["track"][i], r["track"][i]
        if not (a["have"][i] and r["have"][i]):
            continue
        if ta is None or tr is None:
            return None
        m = min(len(ta), len(tr))
        d = np.flatnonzero((ta[:m] != tr[:m]).any(axis=1))
        if d.size == 0 and len(ta) == len(tr) and a["steps"][i] == r["steps"][i]:
            same[i] = True
        else:
            first[i] = 4 * (int(d[0]) if d.size else m)
    return same, first


def paired(a: dict, r: dict, sites, boot: Boot, cache: dict, ka, kr, trk=None) -> dict:
    """Condition a minus reference r over the same episodes."""
    gi, bi = gidx(sites), boot.idx(sites)
    x, y = a["ok"][gi], r["ok"][gi]
    e, f, g, h = int((x & y).sum()), int((x & ~y).sum()), int((~x & y).sum()), int((~x & ~y).sum())
    lo, hi = newcombe_paired(e, f, g, h)
    dl = a["lt"] - r["lt"]                         # log of the time ratio of an episode
    lb = dl[bi].mean(axis=1)
    dt = a["t"] - r["t"]
    db = dt[bi].mean(axis=1)
    dmed = cache[ka] - cache[kr]
    out = {"n": len(gi), "lost": g, "gained": f, "d_capture": 100 * (f - g) / len(gi), "d_capture_lo": 100 * lo,
           "d_capture_hi": 100 * hi, "p_mcnemar": mcnemar(g, f),
           "time_ratio_pct": 100 * math.expm1(float(dl[gi].mean())), "time_ratio_pct_lo": 100 * math.expm1(pct(lb)[0]),
           "time_ratio_pct_hi": 100 * math.expm1(pct(lb)[1]), "p_time": boot_p(lb),
           "d_time_median": float(np.median(a["t"][gi]) - np.median(r["t"][gi])), "d_time_median_lo": pct(dmed)[0],
           "d_time_median_hi": pct(dmed)[1], "d_time_mean": float(dt[gi].mean()), "d_time_mean_lo": pct(db)[0],
           "d_time_mean_hi": pct(db)[1]}
    out["capture_differs"] = excludes_zero(out["d_capture_lo"], out["d_capture_hi"])
    out["time_differs"] = excludes_zero(out["time_ratio_pct_lo"], out["time_ratio_pct_hi"])
    out["outcome_differs_pct"] = 100 * (f + g) / len(gi)
    if trk is not None:
        same, first = trk
        out["same_track_pct"] = 100 * float(same[gi].mean())
        if np.isfinite(first[gi]).any():
            out["first_parting_step_median"] = float(np.nanmedian(first[gi]))
    return out


def newcombe_indep(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Interval of p1 - p2 for two independent proportions (Newcombe 1998, hybrid score)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    return p1 - p2 - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), p1 - p2 + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def window_stats(a: dict, gi: np.ndarray) -> dict:
    """Captures in hours 72 to 96 and in the last 24 h, per 100 episodes that reach the window (as paper_bench.py)."""
    ok = a["ok"][gi]
    cap = np.where(ok, a["steps"][gi], 10 ** 6)                # a failed episode is never captured
    n, k = len(gi), int(ok.sum())
    lo, hi = wilson(k, n)
    prev = int(((cap >= STEP_LAST - WINDOW) & (cap < STEP_LAST)).sum())         # captures at steps 519..691
    late = int(((cap >= STEP_LAST) & ok).sum())                                 # captures at steps >= 692
    reach_prev, reach_late = int((cap >= STEP_LAST - WINDOW).sum()), int((cap >= STEP_LAST).sum())
    out = {"n": n, "capture": 100 * k / n, "capture_lo": 100 * lo, "capture_hi": 100 * hi, "capture_96h": 100 * float((cap < STEP_LAST).mean()),
           "points_after_96h": 100 * late / n, "prev_captures": prev, "prev_reach": reach_prev, "late_captures": late, "late_reach": reach_late}
    if reach_prev and reach_late:
        rlo, rhi = newcombe_indep(late, reach_late, prev, reach_prev)
        out.update({"prev_per100": 100 * prev / reach_prev, "late_per100": 100 * late / reach_late,
                    "rise_per100": 100 * (late / reach_late - prev / reach_prev), "rise_lo": 100 * rlo, "rise_hi": 100 * rhi,
                    "rise_resolved": bool(rlo > 0)})
    return out


def battery(nom: dict, held: dict) -> dict:
    """The battery input held at 1.0 against the benchmark input on the same episodes, per site group.

    The two runs have the same inputs until the battery input first falls, so the tracks must be identical up to
    step 692; that is counted, not assumed. Criterion for "the rise in the last 24 h is absent with the input held"
    (rise_gone): (1) with the benchmark input the rate of the last 24 h exceeds that of hours 72 to 96 (95 % interval of
    the difference above zero); (2) with the input held it does not (interval includes zero or lies below); (3) on
    the episodes that reach the last 24 h in both runs, captures are fewer with the input held (exact McNemar,
    p < 0.05). late_lower is (3) alone.
    """
    before = STEP_LAST // 4               # track entries 0..172 are the positions at steps 0..688, before step 692
    same_before, same_after, first = np.zeros(N, bool), np.zeros(N, bool), np.full(N, np.nan)
    have_tracks = True
    for i in range(N):
        if not (nom["have"][i] and held["have"][i]):
            continue
        ta, tb = nom["track"][i], held["track"][i]
        if ta is None or tb is None:
            have_tracks = False
            break
        m = min(len(ta), len(tb))
        d = np.flatnonzero((ta[:m] != tb[:m]).any(axis=1))
        whole = d.size == 0 and len(ta) == len(tb) and nom["steps"][i] == held["steps"][i] and nom["ok"][i] == held["ok"][i]
        part = 4 * (int(d[0]) if d.size else m)                 # first recorded step at which the two tracks part
        same_after[i] = whole
        same_before[i] = whole or part >= 4 * before
        if not whole:
            first[i] = part
    out = {}
    for g, sites in GROUPS.items():
        if not (complete(nom, sites) and complete(held, sites)):
            continue
        gi = gidx(sites)
        a, b = window_stats(nom, gi), window_stats(held, gi)
        x, y = held["ok"][gi], nom["ok"][gi]
        e, f, g_, h = int((x & y).sum()), int((x & ~y).sum()), int((~x & y).sum()), int((~x & ~y).sum())
        lo, hi = newcombe_paired(e, f, g_, h)
        d = {"nominal": a, "held": b, "d_capture": 100 * (f - g_) / len(gi), "d_capture_lo": 100 * lo, "d_capture_hi": 100 * hi,
             "p_mcnemar": mcnemar(g_, f), "lost": g_, "gained": f}
        d["capture_differs"] = excludes_zero(d["d_capture_lo"], d["d_capture_hi"])
        # the last 24 h on the episodes that reach it in both runs
        cn, ch = np.where(nom["ok"][gi], nom["steps"][gi], 10 ** 6), np.where(held["ok"][gi], held["steps"][gi], 10 ** 6)
        both = (cn >= STEP_LAST) & (ch >= STEP_LAST)
        ln, lh = nom["ok"][gi] & both, held["ok"][gi] & both
        d.update({"reach_both": int(both.sum()), "late_nominal_only": int((ln & ~lh).sum()), "late_held_only": int((lh & ~ln).sum()),
                  "p_late": mcnemar(int((ln & ~lh).sum()), int((lh & ~ln).sum()))})
        d["late_lower"] = bool(d["p_late"] < ALPHA and lh.sum() < ln.sum())
        d["rise_gone"] = bool(a.get("rise_resolved") and not b.get("rise_resolved", True) and d["late_lower"])
        if have_tracks:
            d["same_before_pct"] = 100 * float(same_before[gi].mean())
            d["same_before_n"] = int(same_before[gi].sum())
            if both.any():
                d["same_after_pct"] = 100 * float(same_after[gi][both].mean())
            if np.isfinite(first[gi]).any():
                d["first_parting_step_min"] = float(np.nanmin(first[gi]))
        out[g] = d
    holm(out, "p_mcnemar", "capture")
    return out


def slope_stats(point: float, b: np.ndarray, log: bool = False) -> dict:
    lo, hi = pct(b)
    f = (lambda v: 100 * math.expm1(v)) if log else (lambda v: v)
    return {"slope": f(point), "lo": f(lo), "hi": f(hi), "p": boot_p(b), "differs": excludes_zero(lo, hi)}


def within_slope(x: np.ndarray, y: np.ndarray, gi: np.ndarray, bi: np.ndarray, log: bool = False) -> dict:
    """Slope of y on x within episode. x, y: (900, k) over k conditions; the cluster is the episode."""
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    num, den = np.nan_to_num((xc * yc).sum(axis=1)), np.nan_to_num((xc * xc).sum(axis=1))
    return slope_stats(float(num[gi].sum() / den[gi].sum()), num[bi].sum(axis=1) / den[bi].sum(axis=1), log)


def site_slope(x: np.ndarray, y: np.ndarray, sites, boot: Boot, log: bool = False) -> dict:
    """Slope of y on x within site (site means removed in every resample). x, y over the 900 episodes."""
    def fit(xs, ys):          # (..., n_sites, 100)
        sxy = (xs * ys).sum(-1) - xs.sum(-1) * ys.sum(-1) / EP
        sxx = (xs * xs).sum(-1) - xs.sum(-1) ** 2 / EP
        return sxy.sum(-1) / sxx.sum(-1)
    gi, bi = gidx(sites), boot.idx(sites)
    b = fit(x[bi].reshape(len(bi), len(sites), EP), y[bi].reshape(len(bi), len(sites), EP))
    return slope_stats(float(fit(x[gi].reshape(len(sites), EP), y[gi].reshape(len(sites), EP))), b, log)


def holm_slopes(by: dict) -> None:
    """by: group -> {"capture": slope dict, "time": slope dict, ...}."""
    for key in ("capture", "time"):
        sub = {g: d[key] for g, d in by.items() if key in d}
        holm(sub, "p", "holm")
        for d in sub.values():
            d["sig"] = d.pop("holm_sig")
            if "holm_p_holm" in d:
                d["p_holm"] = d.pop("holm_p_holm")


# ------------------------------------------------------------------------------------------------ analysis
def analyse() -> dict:
    t0 = time.time()
    recs = read_records()
    boot = Boot()
    units = {**{g: s for g, s in GROUPS.items()}, **{s: [s] for s in SITES}}
    res: dict = {"limit_steps": LIMIT, "n_boot": N_BOOT, "alpha": ALPHA, "alpha_strong": ALPHA_STRONG, "test_records": bool(TEST),
                 "records": {lab: {c: int(a["have"].sum()) for c, a in cs.items()} for lab, cs in recs.items()},
                 "part_budget_records_left_out": sorted(LEFT_OUT), "policies": {}}
    for label, cs in recs.items():
        arm, seed = parse(label)
        pol = {"arm": arm, "seed": seed, "conditions": {}, "dose": {}}
        cache: dict = {}
        for tag in CONDS:
            if tag not in cs:
                continue
            for u, sites in units.items():
                if complete(cs[tag], sites):
                    pol["conditions"].setdefault(tag, {})[u] = describe(cs[tag], tag, sites, boot, cache, (tag, u))
        for tag in CONDS:
            for ref in ("truth", "nominal", "median"):
                if tag == ref or tag not in cs or ref not in cs or (ref == "nominal" and tag == "truth") or \
                        (ref == "median" and tag not in ("zero_ssp", "zero_env")):
                    continue
                by = {}
                trk = tracks(cs[tag], cs[ref])
                for u, sites in units.items():
                    if complete(cs[tag], sites) and complete(cs[ref], sites):
                        by[u] = paired(cs[tag], cs[ref], sites, boot, cache, (tag, u), (ref, u), trk)
                holm(by, "p_mcnemar", "capture")
                holm(by, "p_time", "time")
                for u, v in by.items():
                    pol["conditions"][tag][u][f"vs_{ref}"] = v
        # dose response over the level conditions present
        for name in ("all", "without_farthest"):
            by = {}
            for g, sites in GROUPS.items():
                use = [c for c in LEVEL_CONDS if c in cs and complete(cs[c], sites) and np.isfinite(cs[c]["level"][gidx(sites)]).all()
                       and (name == "all" or c != "farthest")]
                if "truth" not in use or len(use) < 3:
                    continue
                gi, bi = gidx(sites), boot.idx(sites)
                x = np.stack([cs[c]["level"] for c in use], axis=1)
                by[g] = {"conditions": use,
                         "capture": within_slope(x, np.stack([100.0 * cs[c]["ok"] for c in use], axis=1), gi, bi),
                         "time": within_slope(x, np.stack([cs[c]["lt"] for c in use], axis=1), gi, bi, log=True),
                         "time_raw": within_slope(x, np.stack([cs[c]["t"] for c in use], axis=1), gi, bi)}
            holm_slopes(by)
            for g, d in by.items():
                pol["dose"].setdefault(g, {})[name] = d
        if not pol["dose"]:
            del pol["dose"]
        # observational check: nominal outcome against the level of the drawn member, within site
        if "nominal" in cs and complete(cs["nominal"], SITES) and np.isfinite(cs["nominal"]["member"]).all():
            a = cs["nominal"]
            pol["nominal_check"] = {g: {"capture": site_slope(a["member"], 100.0 * a["ok"], sites, boot),
                                        "time": site_slope(a["member"], a["lt"], sites, boot, log=True)} for g, sites in GROUPS.items()}
            holm_slopes(pol["nominal_check"])
        if pol["conditions"]:
            res["policies"][label] = pol

    def primary(arm: str):
        labs = [lab for lab in recs if parse(lab) == (arm, PRIMARY_SEED) and lab in res["policies"]]
        return labs[0] if labs else None

    res["primary"] = {arm: lab for arm in ARM_TAG if (lab := primary(arm))}

    # realised levels (the same for every policy): first complete record of each condition
    lev: dict = {}
    for tag in LEVEL_CONDS + ["median"]:
        for label in list(res["primary"].values()) + list(recs):
            a = recs[label].get(tag)
            if a is None:
                continue
            for u, sites in units.items():
                if u in lev.get(tag, {}) or not complete(a, sites) or not np.isfinite(a["level"][gidx(sites)]).all():
                    continue
                lv = a["level"][gidx(sites)]
                lev.setdefault(tag, {})[u] = {"median": float(np.median(lv)), "min": float(lv.min()), "max": float(lv.max()),
                                              "q25": float(np.percentile(lv, 25)), "q75": float(np.percentile(lv, 75)), "from": label}
    res["levels"] = lev

    # source of the fields: reanalysis (0) or analysis (1), from the cache of the estimate sets
    src: dict = {}
    try:
        used = {s: np.load(CACHE / f"{s}_ch6_volume_eval_my.npz", allow_pickle=False)["used_source"] for s in SITES}
        src["stored_fields"] = {s: {"n": int(len(v)), "analysis": int((v == 1).sum())} for s, v in used.items()}
        src["sites_with_analysis_fields"] = [s for s, v in used.items() if (v == 1).any()]
        for tag in ["nominal"] + DRAWN:
            for label in list(res["primary"].values()) + list(recs):
                a = recs[label].get(tag)
                if a is None or tag in src.get("conditions", {}) or not complete(a, SITES):
                    continue
                is_an = np.array([used[SITES[i // EP]][a["row"][i]] == 1 for i in range(N)])
                src.setdefault("conditions", {})[tag] = {"analysis_pct": {u: 100 * float(is_an[gidx(s)].mean()) for u, s in units.items()},
                                                        "from": label}
    except (FileNotFoundError, OSError, KeyError) as exc:
        print(f"  source of the fields left out ({type(exc).__name__}: {exc})")
    if src:
        res["field_source"] = src
    rc = repeat_check()
    if rc:
        res["repeat_check"] = rc
    bat = {lab: b for lab, cs in recs.items() if "battery_full" in cs and "nominal" in cs and (b := battery(cs["nominal"], cs["battery_full"]))}
    if bat:
        res["battery"] = {"first_step_of_last_24h": STEP_LAST, "window_steps": WINDOW, "policies": bat}

    # training contrast, seed 45: change under the Stage 4a policy minus change under the Stage 3 policy
    s3, s4 = res["primary"].get("s3"), res["primary"].get("s4a")
    if s3 and s4:
        tr: dict = {}
        for name, (tag, ref) in COMPARISONS.items():
            if not all(c in recs[lab] for lab in (s3, s4) for c in (tag, ref)):
                continue
            by = {}
            for g, sites in GROUPS.items():
                if not all(complete(recs[lab][c], sites) for lab in (s3, s4) for c in (tag, ref)):
                    continue
                gi, bi = gidx(sites), boot.idx(sites)
                dc = 100.0 * ((recs[s4][tag]["ok"].astype(float) - recs[s4][ref]["ok"]) - (recs[s3][tag]["ok"].astype(float) - recs[s3][ref]["ok"]))
                dl = (recs[s4][tag]["lt"] - recs[s4][ref]["lt"]) - (recs[s3][tag]["lt"] - recs[s3][ref]["lt"])
                cb, lb = dc[bi].mean(axis=1), dl[bi].mean(axis=1)
                by[g] = {"n": len(gi), "d_capture": float(dc[gi].mean()), "d_capture_lo": pct(cb)[0], "d_capture_hi": pct(cb)[1],
                         "p_capture": boot_p(cb), "time_ratio_pct": 100 * math.expm1(float(dl[gi].mean())),
                         "time_ratio_pct_lo": 100 * math.expm1(pct(lb)[0]), "time_ratio_pct_hi": 100 * math.expm1(pct(lb)[1]),
                         "p_time": boot_p(lb), "capture_differs": excludes_zero(*pct(cb)), "time_differs": excludes_zero(*pct(lb))}
            holm(by, "p_capture", "capture")
            holm(by, "p_time", "time")
            if by:
                tr[name] = by
        if tr:
            res["training_contrast"] = {"minuend": s4, "subtrahend": s3, "comparisons": tr}

    # seeds of one arm: the paired differences of every seed
    seeds: dict = {}
    for arm in ARM_TAG:
        labs = sorted(lab for lab in res["policies"] if parse(lab)[0] == arm)
        for name, (tag, ref) in (COMPARISONS | (SEED_EXTRA if arm == FIVE_ARM else {})).items():
            for g in GROUPS:
                rows = {}
                for lab in labs:
                    v = res["policies"][lab]["conditions"].get(tag, {}).get(g, {}).get(f"vs_{ref}")
                    if v:
                        rows[str(parse(lab)[1])] = {k: v[k] for k in ("d_capture", "d_capture_lo", "d_capture_hi", "p_mcnemar", "time_ratio_pct",
                                                                         "time_ratio_pct_lo", "time_ratio_pct_hi", "p_time", "capture_sig", "time_sig")}
                if len(rows) < 2:
                    continue
                d = {"seeds": rows, "n_seeds": len(rows)}
                for key, short in (("d_capture", "d_capture"), ("time_ratio_pct", "time_ratio_pct")):
                    v = np.array([r[key] for r in rows.values()])
                    d.update({f"{short}_mean": float(v.mean()), f"{short}_min": float(v.min()), f"{short}_max": float(v.max())})
                    if 3 <= len(v) <= 10:
                        half = T975[len(v) - 2] * float(v.std(ddof=1)) / math.sqrt(len(v))
                        d.update({f"{short}_mean_lo": float(v.mean()) - half, f"{short}_mean_hi": float(v.mean()) + half,
                                  f"{short}_mean_differs": excludes_zero(float(v.mean()) - half, float(v.mean()) + half)})
                        sd = float(v.std(ddof=1))
                        d[f"{short}_p"] = (t_two_sided(float(v.mean()) / (sd / math.sqrt(len(v))), len(v) - 1) if sd > 0
                                           else (1.0 if float(v.mean()) == 0 else 0.0))
                d["n_capture_sig"] = int(sum(r["capture_sig"] for r in rows.values()))
                d["n_time_sig"] = int(sum(r["time_sig"] for r in rows.values()))
                seeds.setdefault(arm, {}).setdefault(name, {})[g] = d
            # resolved over seeds: t test, Holm over the four site groups; over all nine sites the interval decides
            by = seeds.get(arm, {}).get(name, {})
            for short in ("d_capture", "time_ratio_pct"):
                if by and all(f"{short}_p" in d for d in by.values()):
                    holm(by, f"{short}_p", short)
                    for g, d in by.items():
                        if g not in FOUR:
                            d[f"{short}_sig"] = bool(d[f"{short}_mean_differs"])
    if seeds:
        res["seeds"] = seeds

    # five-seed block: conditions with complete records under every seed of FIVE_SEEDS, in every site group
    labs5 = {parse(lab)[1]: lab for lab in res["policies"] if parse(lab)[0] == FIVE_ARM}
    five: dict = {}
    if all(s in labs5 for s in FIVE_SEEDS):
        for tag in CONDS:
            by = {}
            for g in GROUPS:
                cs = [res["policies"][labs5[s]]["conditions"].get(tag, {}).get(g) for s in FIVE_SEEDS]
                if not all(cs):
                    continue
                cap, tm = np.array([c["capture"] for c in cs]), np.array([c["time_median"] for c in cs])
                by[g] = {"capture": [float(x) for x in cap], "time_median": [float(x) for x in tm],
                         "capture_mean": float(cap.mean()), "capture_min": float(cap.min()), "capture_max": float(cap.max()),
                         "time_median_mean": float(tm.mean()), "time_median_min": float(tm.min()), "time_median_max": float(tm.max())}
            if len(by) == len(GROUPS):
                five[tag] = by
    if five:
        res["five_seed"] = {"arm": FIVE_ARM, "seeds": list(FIVE_SEEDS), "labels": [labs5[s] for s in FIVE_SEEDS], "conditions": five}

    # observational check over every complete nominal record: mean outcome of an episode over the policies (the member
    # level of an episode is the same in every record), cluster = episode
    noms = [lab for lab in res["policies"] if "nominal_check" in res["policies"][lab]]
    if noms:
        x = recs[noms[0]]["nominal"]["member"]
        ok = np.mean([100.0 * recs[lab]["nominal"]["ok"] for lab in noms], axis=0)
        lt = np.mean([recs[lab]["nominal"]["lt"] for lab in noms], axis=0)
        chk: dict = {"labels": noms, "groups": {}}
        for g, sites in GROUPS.items():
            d = {"capture": site_slope(x, ok, sites, boot), "time": site_slope(x, lt, sites, boot, log=True)}
            third = np.zeros(N, int)            # thirds of the member level within site
            for s in sites:
                i = gidx([s])
                third[i] = np.searchsorted(np.quantile(x[i], [1 / 3, 2 / 3]), x[i])
            gi = gidx(sites)
            d["thirds"] = [{"level_median": float(np.median(x[gi][third[gi] == k])), "capture": float(ok[gi][third[gi] == k].mean()),
                            "n": int((third[gi] == k).sum())} for k in range(3)]
            chk["groups"][g] = d
        holm_slopes(chk["groups"])
        res["nominal_check"] = chk
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------------------------------------ macros
def f1(v: float) -> str:
    return f"{v:.1f}"


def ft(v: float) -> str:
    """A time multiple t_c/t_d as the oracle time percentage 100 t_c/t_d, whole percent."""
    return f"{100.0 * v:.0f}"


def sg(v: float, nd: int = 1) -> str:
    s = f"{abs(v):.{nd}f}"
    return s if float(s) == 0 else (r"\ensuremath{-}" if v < 0 else "+") + s


def fp(p: float) -> str:
    return r"\ensuremath{<}0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")


def word(n: int) -> str:
    return WORDS[n] if 0 <= n < len(WORDS) else str(n)


def listing(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def n_words(sentence: str) -> int:
    """Words as check_prose.py counts them: inline mathematics is one word, a tie is a space."""
    text = re.sub(r"\$[^$]*\$", "M", sentence).replace("~", " ")
    return sum(1 for w in text.split() if re.search(r"\w", w))


def observations(conds) -> tuple[list, list]:
    """Names of the observed sound speed conditions as the manuscript gives them: the graded fields in order of level,
    then the three observations without the field of the day."""
    graded = [name for c, name in (("truth", "true water"), ("nearest", "the nearest field"), ("nominal", "the simulated forecast")) if c in conds]
    near = [c[-1] for c in ("sigma1", "sigma2", "sigma3") if c in conds]
    if near:
        graded.append(("the field near " if len(near) == 1 else "the fields near ") + "$L = " + near[0] + "$"
                      + ("" if len(near) == 1 else f" and ${near[1]}$" if len(near) == 2 else f", ${near[1]}$ and ${near[2]}$"))
    if "farthest" in conds:
        graded.append("the largest-error field")
    other = [name for c, name in (("median", "the site median profile"), ("zero_ssp", "sound speed observations set to zero"),
                                  ("zero_env", "seabed, sound speed and date observations set to zero")) if c in conds]
    return graded, other


def status_sentences(res: dict) -> tuple[list, dict]:
    """Which observations are complete (900 episodes) for which policies and seeds, as plain sentences of at most 25 words.

    The seed of the full test (PRIMARY_SEED) is "one seed", then "that seed"; the others are "other seeds". Policies of
    one stage with the same observations share a sentence; policies with the forecast-sized estimate alone are counted in the
    last sentence. Returns the sentences and the grouping they were written from (kept in the JSON)."""
    done: dict = {}
    for lab, cs in res["records"].items():
        arm, seed = parse(lab)
        if arm in STAGE_NAME:
            done.setdefault(arm, {})[seed] = frozenset(c for c in CONDS if cs.get(c) == N)
    order = ["s3", "s4a", "s2", "s4b"]

    def group(who: str, conds) -> list:
        graded, other = observations(conds)
        one = f"Under {who}, {listing(graded + other)} {'was' if len(conds) == 1 else 'were'} tested."
        if n_words(one) <= 25:
            return [one]
        out = [f"Under {who}, {word(len(conds))} observations were tested."]
        if graded:
            out.append(f"The graded fields were {listing(graded)}." if len(graded) > 1 else f"The graded field was {graded[0]}.")
        if other:
            out.append(f"The other observations were {listing(other)}." if len(other) > 1 else f"The other observation was {other[0]}.")
        return out

    sentences, groups = [], []
    # the seed of the full test: stages with the same observations in one sentence, the fullest first
    first: dict = {}
    for arm in order:
        cs = done.get(arm, {}).get(PRIMARY_SEED)
        if cs and cs != frozenset({"nominal"}):
            first.setdefault(cs, []).append(arm)
    for k, (cs, arms) in enumerate(sorted(first.items(), key=lambda kv: -len(kv[0]))):
        who = f"the {listing(STAGE_NAME[a] for a in arms)} {'policy' if len(arms) == 1 else 'policies'} of {'that' if k else 'one'} seed"
        sentences += group(who, cs)
        groups.append({"stages": arms, "seeds": [PRIMARY_SEED], "observations": sorted(cs)})
    s3 = res.get("primary", {}).get("s3")
    if s3 and res["records"].get(s3, {}).get("battery_full") == N:
        sentences.append("Under the Stage~3 policy of that seed, the simulated forecast was also tested with the battery observation held at one.")
        groups.append({"stages": ["s3"], "seeds": [PRIMARY_SEED], "observations": ["battery_full"]})
    # the other seeds of each stage
    rest: dict = {}
    for arm in order:
        by: dict = {}
        for seed, cs in sorted(done.get(arm, {}).items()):
            if seed != PRIMARY_SEED and cs and cs != frozenset({"nominal"}):
                by.setdefault(cs, []).append(seed)
        for cs, seeds in by.items():
            rest.setdefault((cs, tuple(seeds)), []).append(arm)
    for (cs, seeds), arms in sorted(rest.items(), key=lambda kv: (-len(kv[0][0]), order.index(kv[1][0]))):
        n = len(seeds)
        who = (f"the {listing(STAGE_NAME[a] for a in arms)} {'policy' if n == 1 and len(arms) == 1 else 'policies'} of {word(n)} "
               f"{'other ' if first else ''}seed{'' if n == 1 else 's'}{' each' if len(arms) > 1 else ''}")
        sentences += group(who, cs)
        groups.append({"stages": arms, "seeds": list(seeds), "observations": sorted(cs)})
    alone = sorted(f"{arm}/{seed}" for arm in order for seed, cs in done.get(arm, {}).items() if cs == frozenset({"nominal"}))
    if alone:
        if sentences:
            sentences.append(f"Under the other {len(alone) if len(alone) > 9 else word(len(alone))} benchmarked "
                             f"{'policy' if len(alone) == 1 else 'policies'}, the simulated forecast alone was tested.")
        else:
            sentences.append("Under every benchmarked policy, the simulated forecast alone was tested.")
        groups.append({"benchmark_estimate_alone": alone})
    long = [x for x in sentences if n_words(x) > 25]
    assert not long, long
    return sentences, {"groups": groups, "part_budget_records_left_out": res.get("part_budget_records_left_out", [])}


def macros(res: dict) -> str:
    val: dict[str, str] = {}
    flag: dict[str, bool] = {}
    text: dict[str, str] = {}          # whole sentences and row heads: no \xspace
    pols, prim = res["policies"], res.get("primary", {})

    def shade(sig: bool, change: float, worse_if_negative: bool) -> str:
        """Cell shading of the table: only a statistically significant change is shaded, red where capture is lower or search
        longer than in the reference row, blue otherwise. The shading carries no information beyond the asterisk and
        the sign of the change; \\pmmCellWorse and \\pmmCellBetter are defined in this file and expand to nothing
        without colortbl.
        """
        if not sig or change == 0:
            return ""
        worse = (change < 0) if worse_if_negative else (change > 0)
        return r"\pmmCellWorse{}" if worse else r"\pmmCellBetter{}"
    sentences, res["status"] = status_sentences(res)
    text["StatusSentences"] = "\n".join(sentences)

    def cond(arm, tag, g="all"):
        lab = prim.get(arm)
        return pols[lab]["conditions"].get(tag, {}).get(g) if lab else None

    def cmp(arm, name, g="all"):
        tag, ref = COMPARISONS[name]
        c = cond(arm, tag, g)
        return c.get(f"vs_{ref}") if c else None

    def family(prefix: str, get, have_all: bool) -> None:
        """Flags of one question over the site groups. get(g) -> (differs, sig) or None."""
        hits = []
        for g in GROUPS:
            v = get(g)
            flag[f"{prefix[0]}{GROUP_TAG[g]}{prefix[1]}Diff"] = bool(v and v[0])
            flag[f"{prefix[0]}{GROUP_TAG[g]}{prefix[1]}Sig"] = bool(v and v[1])
            if g in FOUR:
                hits.append(bool(v and v[1]))
        k = f"{prefix[0]}{prefix[1]}"
        flag[k + "None"] = have_all and not any(hits)
        flag[k + "AllFour"] = have_all and all(hits)
        flag[k + "Mixed"] = have_all and any(hits) and not all(hits)
        if have_all:
            val[k + "NSig"] = word(sum(hits))

    # ---- levels and the source of the fields
    for tag, by in res.get("levels", {}).items():
        if tag == "truth":
            continue
        for g in GROUPS:
            if g in by:
                val[f"Level{GROUP_TAG[g]}{COND_TAG[tag]}Med"] = f1(by[g]["median"])
                val[f"Level{GROUP_TAG[g]}{COND_TAG[tag]}Min"] = f1(by[g]["min"])
                val[f"Level{GROUP_TAG[g]}{COND_TAG[tag]}Max"] = f1(by[g]["max"])
        if tag == "farthest":
            for s in SITES:
                if s in by:
                    val[f"Level{SITE_TAG[s]}FarMin"] = f1(by[s]["min"])
                    val[f"Level{SITE_TAG[s]}FarMax"] = f1(by[s]["max"])
    flag["HaveLevelNominal"] = all(g in res.get("levels", {}).get("nominal", {}) for g in GROUPS)
    flag["HaveLevelFar"] = all(g in res.get("levels", {}).get("farthest", {}) for g in GROUPS)
    flag["HaveLevelMedian"] = all(g in res.get("levels", {}).get("median", {}) for g in GROUPS)
    fs = res.get("field_source", {})
    flag["HaveFieldStore"] = bool(fs)                       # the cache of the estimate sets was read
    flag["HaveFieldSource"] = all(t in fs.get("conditions", {}) for t in ("nearest", "farthest"))
    if fs:
        val["AnalysisSitesN"] = word(len(fs["sites_with_analysis_fields"]))
        for tag, d in fs.get("conditions", {}).items():
            val[f"AnalysisPct{COND_TAG[tag]}"] = f"{d['analysis_pct']['all']:.0f}"

    rc = res.get("repeat_check")
    flag["HaveRepeat"] = bool(rc)
    flag["RepeatAllSame"] = bool(rc and rc["identical"] == rc["repeated_episodes"])
    if rc:
        val["RepeatN"], val["RepeatSame"], val["RepeatPairs"] = str(rc["repeated_episodes"]), str(rc["identical"]), word(len(rc["pairs"]))

    # ---- the policies of the primary seed
    for arm, P_ in ARM_TAG.items():
        have = {tag: cond(arm, tag) is not None for tag in CONDS}
        for tag in CONDS:
            flag[f"Have{P_}{COND_TAG[tag]}"] = have[tag] and (tag == "truth" or (have["truth"] and have[REF[tag]]))
        flag[f"Have{P_}Inputs"] = all(flag[f"Have{P_}{COND_TAG[t]}"] for t in ("truth", "nominal", "median", "zero_ssp"))
        flag[f"Have{P_}AllLevels"] = all(flag[f"Have{P_}{COND_TAG[t]}"] for t in LEVEL_CONDS)
        lab = prim.get(arm)
        for tag in CONDS:
            for g in GROUPS:
                c = cond(arm, tag, g)
                if not c:
                    continue
                k = f"{P_}{GROUP_TAG[g]}{COND_TAG[tag]}"
                val[k + "Capture"], val[k + "CaptureLo"], val[k + "CaptureHi"] = f1(c["capture"]), f1(c["capture_lo"]), f1(c["capture_hi"])
                val[k + "TimeMed"], val[k + "TimeMedLo"], val[k + "TimeMedHi"] = ft(c["time_median"]), ft(c["time_median_lo"]), ft(c["time_median_hi"])
                val[k + "TimeMean"] = ft(c["time_mean"])
                if "rms_ms_median" in c:
                    val[k + "Rms"] = f"{c['rms_ms_median']:.2f}"
                v = c.get(f"vs_{REF[tag]}")
                if v:
                    val[k + "DCapture"], val[k + "DCaptureLo"], val[k + "DCaptureHi"] = sg(v["d_capture"]), sg(v["d_capture_lo"]), sg(v["d_capture_hi"])
                    val[k + "PCapture"] = fp(v["p_mcnemar"])
                    val[k + "Lost"], val[k + "Gained"] = str(v["lost"]), str(v["gained"])
                    val[k + "DTimePct"], val[k + "DTimePctLo"], val[k + "DTimePctHi"] = sg(v["time_ratio_pct"]), sg(v["time_ratio_pct_lo"]), sg(v["time_ratio_pct_hi"])
                    val[k + "PTime"] = fp(v["p_time"])
                    val[k + "DTimeMed"] = sg(100.0 * v["d_time_median"], 0)   # oracle time percentage points
                    val[k + "OutcomeDiffPct"] = f1(v["outcome_differs_pct"])
                    if "same_track_pct" in v:
                        val[k + "SameTrackPct"] = f1(v["same_track_pct"])
                    if "capture_p_holm" in v:
                        val[k + "PCaptureAdj"], val[k + "PTimeAdj"] = fp(v["capture_p_holm"]), fp(v["time_p_holm"])
        flag[f"Have{P_}ZeroVsMedian"] = bool(cmp(arm, "ZeroVsMedian"))
        for g in GROUPS:
            v = cmp(arm, "ZeroVsMedian", g)
            if v:
                k = f"{P_}{GROUP_TAG[g]}ZeroVsMedian"
                val[k + "DCapture"], val[k + "DCaptureLo"], val[k + "DCaptureHi"] = sg(v["d_capture"]), sg(v["d_capture_lo"]), sg(v["d_capture_hi"])
                val[k + "DTimePct"], val[k + "DTimePctLo"], val[k + "DTimePctHi"] = sg(v["time_ratio_pct"]), sg(v["time_ratio_pct_lo"]), sg(v["time_ratio_pct_hi"])
                val[k + "PCapture"], val[k + "PTime"] = fp(v["p_mcnemar"]), fp(v["p_time"])
                val[k + "OutcomeDiffPct"] = f1(v["outcome_differs_pct"])
                if "same_track_pct" in v:
                    val[k + "SameTrackPct"] = f1(v["same_track_pct"])
        for name in COMPARISONS:
            full = all(cmp(arm, name, g) for g in GROUPS)
            for meas, key in (("Capture", "capture"), ("Time", "time")):
                family((P_, name + meas), lambda g: (v[f"{key}_differs"], v[f"{key}_sig"]) if (v := cmp(arm, name, g)) else None, full)
            # nothing resolved, in any of the four site groups or over all nine sites, for capture or for time
            flag[f"{P_}{name}Quiet"] = (flag[f"{P_}{name}CaptureNone"] and flag[f"{P_}{name}TimeNone"]
                                        and not flag[f"{P_}All{name}CaptureSig"] and not flag[f"{P_}All{name}TimeSig"])
            # tracks: recorded in both records; identical in every episode or not
            v = cmp(arm, name, "all")
            flag[f"Have{P_}{name}Tracks"] = bool(v and "same_track_pct" in v)
            flag[f"{P_}{name}TracksDiffer"] = bool(v and v.get("same_track_pct", 100.0) < 100.0)
            # the level asked of a sentence that says the observation changed the outcome over all nine sites
            flag[f"{P_}All{name}CaptureStrong"] = bool(v and v["p_mcnemar"] < ALPHA_STRONG)
            flag[f"{P_}All{name}TimeStrong"] = bool(v and v["p_time"] < ALPHA_STRONG)
        # direction of what is resolved: a lower capture rate or a longer time is a loss
        for name in COMPARISONS:
            vs = {g: cmp(arm, name, g) for g in GROUPS}
            full = all(vs.values())
            loss = {g: bool(v and v["capture_sig"] and v["d_capture"] < 0) for g, v in vs.items()}
            gain = {g: bool(v and v["capture_sig"] and v["d_capture"] > 0) for g, v in vs.items()}
            slower = {g: bool(v and v["time_sig"] and v["time_ratio_pct"] > 0) for g, v in vs.items()}
            faster = {g: bool(v and v["time_sig"] and v["time_ratio_pct"] < 0) for g, v in vs.items()}
            flag[f"{P_}{name}Worse"] = full and (any(loss.values()) or any(slower.values()))
            flag[f"{P_}{name}Better"] = full and (any(gain.values()) or any(faster.values()))
            n_loss = sum(loss[g] for g in FOUR)
            flag[f"{P_}{name}CaptureLossNone"] = full and n_loss == 0
            flag[f"{P_}{name}CaptureLossSeveral"] = full and n_loss in (2, 3)
            flag[f"{P_}{name}CaptureLossAllFour"] = full and n_loss == 4
            for g in FOUR:
                flag[f"{P_}{GROUP_TAG[g]}{name}CaptureLoss"] = loss[g]
                flag[f"{P_}{GROUP_TAG[g]}{name}CaptureOnlyLoss"] = full and n_loss == 1 and loss[g]
            if full:
                val[f"{P_}{name}CaptureNLoss"] = word(n_loss)
        # the observed fields above level zero taken together (resolved: Holm in a site group, p < 0.05 over all nine sites)
        done_ = [n for n in LEVEL_NAMES if all(cmp(arm, n, g) for g in GROUPS)]
        flag[f"Have{P_}Levels"] = "Nominal" in done_ and "Far" in done_
        n_worse = sum(flag[f"{P_}{n}Worse"] for n in done_)
        n_better = sum(flag[f"{P_}{n}Better"] for n in done_)
        flag[f"{P_}LevelsQuiet"] = flag[f"Have{P_}Levels"] and all(flag[f"{P_}{n}Quiet"] for n in done_)
        flag[f"{P_}LevelsNoLoss"] = flag[f"Have{P_}Levels"] and n_worse == 0
        flag[f"{P_}LevelsAnyBetter"] = flag[f"Have{P_}Levels"] and n_better > 0
        if flag[f"Have{P_}Levels"]:
            val[f"{P_}LevelsN"], val[f"{P_}LevelsNWorse"], val[f"{P_}LevelsNBetter"] = word(len(done_)), word(n_worse), word(n_better)
            val[f"{P_}LevelsNChanged"] = word(sum(not flag[f"{P_}{n}Quiet"] for n in done_))
        flag[f"Have{P_}Core"] = all(flag[f"Have{P_}{COND_TAG[t]}"] for t in ("truth", "nominal", "farthest", "median", "zero_ssp"))
        # dose response
        dose = pols[lab].get("dose", {}) if lab else {}
        full = all("all" in dose.get(g, {}) for g in GROUPS)
        ncond = min((len(dose[g]["all"]["conditions"]) for g in dose if "all" in dose[g]), default=0)
        flag[f"Have{P_}Dose"] = bool(full and ncond >= 4 and "farthest" in dose["all"]["all"]["conditions"])
        if full:
            val[f"{P_}DoseNConds"] = word(ncond)
        for meas, key, nd in (("Capture", "capture", 2), ("Time", "time", 2)):
            family((P_, "Slope" + meas), lambda g: (d[key]["differs"], d[key]["sig"]) if (d := dose.get(g, {}).get("all")) else None, full)
            for g in GROUPS:
                for variant, name in (("all", "Slope"), ("without_farthest", "SlopeNear")):
                    d = dose.get(g, {}).get(variant)
                    if d:
                        k = f"{P_}{GROUP_TAG[g]}{name}{meas}"
                        val[k], val[k + "Lo"], val[k + "Hi"] = sg(d[key]["slope"], nd), sg(d[key]["lo"], nd), sg(d[key]["hi"], nd)
        # observational check of the nominal record of this policy
        chk = pols[lab].get("nominal_check") if lab else None
        if chk:
            for g in GROUPS:
                for meas, key in (("Capture", "capture"), ("Time", "time")):
                    k = f"{P_}{GROUP_TAG[g]}Check{meas}"
                    val[k], val[k + "Lo"], val[k + "Hi"] = sg(chk[g][key]["slope"], 2), sg(chk[g][key]["lo"], 2), sg(chk[g][key]["hi"], 2)

    # ---- battery input held at 1.0 (Stage 3 policy of the primary seed) against the benchmark input
    b = res.get("battery", {}).get("policies", {}).get(prim.get("s3"), {})
    flag["HaveBattery"] = all(g in b for g in GROUPS)
    for g in GROUPS:
        d, T = b.get(g), f"Bat{GROUP_TAG[g]}"
        ok_ = bool(d) and "late_per100" in d["nominal"] and "late_per100" in d["held"]
        flag[T + "CaptureDiff"] = bool(d and d["capture_differs"])
        flag[T + "CaptureSig"] = bool(d and d["capture_sig"])
        flag[T + "LateRiseNominal"] = bool(ok_ and d["nominal"]["rise_resolved"])
        flag[T + "LateRiseHeld"] = bool(ok_ and d["held"]["rise_resolved"])
        flag[T + "LateLower"] = bool(d and d["late_lower"])
        flag[T + "LateRiseGone"] = bool(d and d["rise_gone"])
        flag[T + "SameBeforeAll"] = bool(d and d.get("same_before_pct") == 100.0)
        if not d:
            continue
        for run, R_ in (("nominal", "Nominal"), ("held", "Held")):
            w = d[run]
            val[T + "Capture" + R_], val[T + "CaptureNinetySix" + R_], val[T + "PtsLate" + R_] = f1(w["capture"]), f1(w["capture_96h"]), f1(w["points_after_96h"])
            val[T + "PrevCount" + R_], val[T + "LateCount" + R_] = str(w["prev_captures"]), str(w["late_captures"])
            val[T + "PrevReach" + R_], val[T + "LateReach" + R_] = str(w["prev_reach"]), str(w["late_reach"])
            if "late_per100" in w:
                val[T + "Prev" + R_], val[T + "Late" + R_] = f1(w["prev_per100"]), f1(w["late_per100"])
                val[T + "Rise" + R_], val[T + "Rise" + R_ + "Lo"], val[T + "Rise" + R_ + "Hi"] = sg(w["rise_per100"]), sg(w["rise_lo"]), sg(w["rise_hi"])
        val[T + "DCapture"], val[T + "DCaptureLo"], val[T + "DCaptureHi"] = sg(d["d_capture"]), sg(d["d_capture_lo"]), sg(d["d_capture_hi"])
        val[T + "PCapture"], val[T + "PLate"], val[T + "ReachBoth"] = fp(d["p_mcnemar"]), fp(d["p_late"]), str(d["reach_both"])
        if "same_before_pct" in d:
            val[T + "SameBeforePct"] = f1(d["same_before_pct"])
        if "same_after_pct" in d:
            val[T + "SameAfterPct"] = f1(d["same_after_pct"])
    # the flags of the text: over all nine sites
    for k in ("LateRiseNominal", "LateRiseHeld", "LateLower", "LateRiseGone", "SameBeforeAll"):
        flag["Bat" + k] = flag["BatAll" + k]
    if b.get("all", {}).get("first_parting_step_min") is not None:
        val["BatFirstPartingStep"] = f"{b['all']['first_parting_step_min']:.0f}"

    # ---- training contrast (Stage 4a minus Stage 3, seed 45)
    tr = res.get("training_contrast", {}).get("comparisons", {})
    for name in COMPARISONS:
        full = all(g in tr.get(name, {}) for g in GROUPS)
        flag[f"HaveTrain{name}"] = full
        for meas, key, d_ in (("Capture", "capture", "d_capture"), ("Time", "time", "time_ratio_pct")):
            family(("", f"Train{name}{meas}"), lambda g: (v[f"{key}_differs"], v[f"{key}_sig"]) if (v := tr.get(name, {}).get(g)) else None, full)
            for g in GROUPS:
                v = tr.get(name, {}).get(g)
                if v:
                    k = f"{GROUP_TAG[g]}Train{name}D{meas}"
                    val[k], val[k + "Lo"], val[k + "Hi"] = sg(v[d_]), sg(v[d_ + "_lo"]), sg(v[d_ + "_hi"])
        flag[f"Train{name}Quiet"] = (flag[f"Train{name}CaptureNone"] and flag[f"Train{name}TimeNone"]
                                     and not flag[f"AllTrain{name}CaptureSig"] and not flag[f"AllTrain{name}TimeSig"])
        v = tr.get(name, {}).get("all")
        flag[f"AllTrain{name}CaptureStrong"] = bool(v and v["p_capture"] < ALPHA_STRONG)
        flag[f"AllTrain{name}TimeStrong"] = bool(v and v["p_time"] < ALPHA_STRONG)

    # ---- seeds
    for arm, P_ in ARM_TAG.items():
        for name in list(COMPARISONS) + (list(SEED_EXTRA) if arm == FIVE_ARM else []):
            by = res.get("seeds", {}).get(arm, {}).get(name, {})
            n = min(by[g]["n_seeds"] for g in GROUPS) if all(g in by for g in GROUPS) else 0
            flag[f"Have{P_}Seeds{name}"] = n >= 3
            flag[f"Have{P_}SeedsFive{name}"] = n >= 5
            for meas, key in (("Capture", "d_capture"), ("Time", "time_ratio_pct")):
                for g in GROUPS:
                    flag[f"{P_}Seeds{GROUP_TAG[g]}{name}{meas}Diff"] = bool(n >= 3 and by[g].get(f"{key}_mean_differs"))
            if arm == FIVE_ARM:
                # resolved over seeds (Holm over the four site groups) and the direction over all nine sites
                for meas, key in (("Capture", "d_capture"), ("Time", "time_ratio_pct")):
                    for g in GROUPS:
                        flag[f"{P_}Seeds{GROUP_TAG[g]}{name}{meas}Sig"] = bool(n >= 3 and by[g].get(f"{key}_sig"))
                a = by.get("all", {}) if n >= 3 else {}
                dc, dt = bool(a.get("d_capture_mean_differs")), bool(a.get("time_ratio_pct_mean_differs"))
                flag[f"{P_}SeedsAll{name}CaptureLower"] = dc and a["d_capture_mean"] < 0
                flag[f"{P_}SeedsAll{name}CaptureHigher"] = dc and a["d_capture_mean"] > 0
                flag[f"{P_}SeedsAll{name}TimeLonger"] = dt and a["time_ratio_pct_mean"] > 0
                flag[f"{P_}SeedsAll{name}TimeShorter"] = dt and a["time_ratio_pct_mean"] < 0
                flag[f"{P_}SeedsAll{name}Quiet"] = n >= 3 and not dc and not dt
                flag[f"{P_}Seeds{name}Quiet"] = n >= 3 and not any(
                    flag[f"{P_}Seeds{GROUP_TAG[g]}{name}{meas}Sig"] for g in GROUPS for meas in ("Capture", "Time"))
            if n >= 2:
                val[f"{P_}Seeds{name}N"] = word(n)
                for g in GROUPS:
                    d, k = by[g], f"{P_}Seeds{GROUP_TAG[g]}{name}"
                    for meas, key in (("DCapture", "d_capture"), ("DTimePct", "time_ratio_pct")):
                        val[k + meas + "Min"], val[k + meas + "Max"], val[k + meas + "Mean"] = sg(d[key + "_min"]), sg(d[key + "_max"]), sg(d[key + "_mean"])
                        if key + "_mean_lo" in d:
                            val[k + meas + "MeanLo"], val[k + meas + "MeanHi"] = sg(d[key + "_mean_lo"]), sg(d[key + "_mean_hi"])
                        val[k + meas + "Each"] = listing(sg(d["seeds"][q][key]) for q in sorted(d["seeds"], key=int))   # in seed order
                    val[k + "CaptureNSig"], val[k + "TimeNSig"] = word(d["n_capture_sig"]), word(d["n_time_sig"])

    # ---- five-seed block (FIVE_ARM): mean over the seeds of the per-policy capture rate and median time multiple
    P5 = ARM_TAG[FIVE_ARM]
    five = res.get("five_seed", {}).get("conditions", {})
    for tag in CONDS:
        flag[f"{P5}SeedsHave{COND_TAG[tag]}"] = tag in five and "truth" in five
        if tag not in five:
            continue
        for g in GROUPS:
            d, k = five[tag][g], f"{P5}Seeds{GROUP_TAG[g]}{COND_TAG[tag]}"
            new = {k + "CaptureMean": f1(d["capture_mean"]), k + "CaptureMin": f1(d["capture_min"]), k + "CaptureMax": f1(d["capture_max"]),
                   k + "TimeMedMean": ft(d["time_median_mean"]), k + "TimeMedMin": ft(d["time_median_min"]), k + "TimeMedMax": ft(d["time_median_max"])}
            assert not set(new) & set(val), sorted(set(new) & set(val))
            val.update(new)
    val[f"{P5}SeedsBlockN"] = word(len(FIVE_SEEDS))

    def five_cells(tag):
        by = res.get("seeds", {}).get(FIVE_ARM, {}).get(SEED_NAME.get(tag, COND_TAG[tag]) or "", {})
        out = []
        for g in GROUPS:
            d, v = five[tag][g], by.get(g, {})
            assert not v or v["n_seeds"] == len(FIVE_SEEDS), (tag, g, v["n_seeds"])
            out.append(shade(bool(v.get("d_capture_sig")), v.get("d_capture_mean", 0.0), True)
                       + f1(d["capture_mean"]) + (star if v.get("d_capture_sig") else ""))
            out.append(shade(bool(v.get("time_ratio_pct_sig")), v.get("time_ratio_pct_mean", 0.0), False)
                       + ft(d["time_median_mean"]) + (star if v.get("time_ratio_pct_sig") else ""))
        return " & ".join(out)

    star = r"\rlap{\ensuremath{^{*}}}"
    five_rows = [rf"\pmmRow{COND_TAG[tag]} & {five_cells(tag)} \\" for tag in ("truth", "nominal", "farthest", "median", "zero_ssp", "zero_env")
                 if flag[f"{P5}SeedsHave{COND_TAG[tag]}"]]
    flag["HaveFiveSeedRows"] = len(five_rows) >= 2
    if flag["HaveFiveSeedRows"]:
        five_rows = [r"\multicolumn{11}{l}{\pmmRowHeadSThreeSeeds} \\"] + five_rows + [r"\addlinespace"]
    else:
        five_rows = []
    res["five_seed_rows"] = five_rows
    val["FiveSeedRows"] = "%\n" + "\n".join(five_rows) + "\n" if five_rows else ""
    text["RowHeadSThreeSeeds"] = rf"\emph{{Stage~3 policies trained with the true sound speed observed, mean over {word(len(FIVE_SEEDS))} seeds}}"

    # ---- observational check over every nominal record
    chk = res.get("nominal_check")
    flag["HaveCheck"] = bool(chk)
    if chk:
        val["CheckNPolicies"] = word(len(chk["labels"]))
        val["CheckNEpisodes"] = str(N * len(chk["labels"]))
    for meas, key in (("Capture", "capture"), ("Time", "time")):
        family(("", "Check" + meas), lambda g: (d[key]["differs"], d[key]["sig"]) if chk and (d := chk["groups"][g]) else None, bool(chk))
        for g in GROUPS:
            if chk:
                d, k = chk["groups"][g][key], f"{GROUP_TAG[g]}Check{meas}"
                val[k], val[k + "Lo"], val[k + "Hi"] = sg(d["slope"], 2), sg(d["lo"], 2), sg(d["hi"], 2)
    if chk:
        for g in GROUPS:
            th = chk["groups"][g]["thirds"]
            val[f"{GROUP_TAG[g]}CheckCaptureLowThird"], val[f"{GROUP_TAG[g]}CheckCaptureHighThird"] = f1(th[0]["capture"]), f1(th[2]["capture"])
            val[f"{GROUP_TAG[g]}CheckLevelLowThird"], val[f"{GROUP_TAG[g]}CheckLevelHighThird"] = f1(th[0]["level_median"]), f1(th[2]["level_median"])

    # ---- table rows (the row labels are macros defined beside the tables in sections_new/res_mismatch.tex)
    star = r"\rlap{\ensuremath{^{*}}}"

    def cells(arm, tag):
        out = []
        for g in GROUPS:
            c = cond(arm, tag, g)
            v = c.get(f"vs_{REF[tag]}") if c else None
            out.append((shade(v["capture_sig"], v["d_capture"], True) if v else "") + f1(c["capture"]) + (star if v and v["capture_sig"] else ""))
            out.append((shade(v["time_sig"], v["time_ratio_pct"], False) if v else "") + ft(c["time_median"]) + (star if v and v["time_sig"] else ""))
        return " & ".join(out)

    rows = []
    lev = res.get("levels", {})
    for tag, name in (("nominal", "LevelNominal"), ("farthest", "LevelFar"), ("median", "Median")):
        if all(g in lev.get(tag, {}) for g in GROUPS):
            rows.append(rf"\pmmRow{name} & " + " & ".join(
                rf"\multicolumn{{2}}{{c}}{{{f1(lev[tag][g]['min'])} to {f1(lev[tag][g]['max'])}}}" for g in GROUPS) + r" \\")
    if rows:
        rows = [r"\multicolumn{11}{l}{\pmmRowHeadLevel} \\"] + rows
    n_pol = 0
    for arm in ("s3", "s4a"):
        body = [rf"\pmmRow{COND_TAG[tag]} & {cells(arm, tag)} \\" for tag in ("truth", "nominal", "farthest", "median", "zero_ssp", "zero_env")
                if flag[f"Have{ARM_TAG[arm]}{COND_TAG[tag]}"]]
        if len(body) >= 2:
            rows += ([r"\addlinespace"] if rows else []) + [rf"\multicolumn{{11}}{{l}}{{\pmmRowHead{ARM_TAG[arm]}}} \\"] + body
            n_pol += 1
    flag["HaveInputsTable"] = n_pol >= 1
    val["InputsRows"] = "%\n" + "\n".join(rows) + "\n" if n_pol else ""

    mark = r"\ensuremath{^{*}}"

    # ---- the one table of the curated text: levels, each policy with its slope row, the training contrast
    def slope_cells(dose):
        out = []
        for g in GROUPS:
            d = dose[g]["all"]
            out += [shade(d["capture"]["sig"], d["capture"]["slope"], True) + sg(d["capture"]["slope"], 2) + (star if d["capture"]["sig"] else ""),
                    shade(d["time"]["sig"], d["time"]["slope"], False) + sg(d["time"]["slope"], 2) + (star if d["time"]["sig"] else "")]
        return " & ".join(out)

    rows = []
    for tag, name in (("nominal", "LevelNominal"), ("farthest", "LevelFar"), ("median", "Median")):
        if all(g in lev.get(tag, {}) for g in GROUPS):
            rows.append(rf"\pmmRow{name} & " + " & ".join(
                rf"\multicolumn{{2}}{{c}}{{{f1(lev[tag][g]['min'])} to {f1(lev[tag][g]['max'])}}}" for g in GROUPS) + r" \\")
    if rows:
        rows = [r"\multicolumn{11}{l}{\pmmRowHeadLevel} \\"] + rows
    n_pol = 0
    for arm in ("s3", "s4a"):
        P_ = ARM_TAG[arm]
        body = [rf"\pmmRow{COND_TAG[tag]} & {cells(arm, tag)} \\" for tag in ("truth", "nominal", "farthest", "median", "zero_ssp", "zero_env")
                if flag[f"Have{P_}{COND_TAG[tag]}"]]
        if len(body) >= 2:
            if flag[f"Have{P_}Dose"]:
                body.append(rf"\pmmRowSlope & {slope_cells(pols[prim[arm]]['dose'])} \\")
            rows += ([r"\addlinespace"] if rows else []) + [rf"\multicolumn{{11}}{{l}}{{\pmmRowHead{P_}}} \\"] + body
            n_pol += 1
    if flag["HaveTrainFar"] and n_pol:
        t = tr["Far"]
        cells_t = " & ".join(x for g in GROUPS for x in (
            shade(t[g]["capture_sig"], t[g]["d_capture"], True) + sg(t[g]["d_capture"]) + (star if t[g]["capture_sig"] else ""),
            shade(t[g]["time_sig"], t[g]["time_ratio_pct"], False) + sg(t[g]["time_ratio_pct"]) + (star if t[g]["time_sig"] else "")))
        rows += [r"\addlinespace", r"\multicolumn{11}{l}{\pmmRowHeadTrain} \\", rf"\pmmRowTrainFar & {cells_t} \\"]
    flag["HaveSummaryTable"] = n_pol >= 1
    val["SummaryRows"] = "%\n" + "\n".join(rows) + "\n" if n_pol else ""
    # the policies with rows in the table: both are of the seed of the full test, so the heads say "one seed" and "the same seed"
    shown = [a for a in ("s3", "s4a") if sum(flag[f"Have{ARM_TAG[a]}{COND_TAG[t]}"] for t in ("truth", "nominal", "farthest", "median", "zero_ssp", "zero_env")) >= 2]
    res["shown_policies"] = {a: prim[a] for a in shown}
    flag["ShownSThree"], flag["ShownSFourA"] = "s3" in shown, "s4a" in shown
    if shown:
        val["ShownPolicies"] = f"the multi-site {listing(STAGE_NAME[a] for a in shown)} {'policy' if len(shown) == 1 else 'policies'} of one seed"
    text["RowHeadSThree"] = r"\emph{Stage~3 policy of one seed, trained with the true sound speed observed}"
    text["RowHeadSFourA"] = (r"\emph{Stage~3B policy of " + ("the same" if "s3" in shown else "one") + " seed, trained with a generated field observed}")

    def ci(v, d_, nd, sig):
        return rf"{sg(v[d_], nd)}{mark if sig else ''} [{sg(v[d_ + '_lo'], nd)}, {sg(v[d_ + '_hi'], nd)}]"

    def sl(d):
        return rf"{sg(d['slope'], 2)}{mark if d['sig'] else ''} [{sg(d['lo'], 2)}, {sg(d['hi'], 2)}]"

    rows, n_pol = [], 0
    for arm in ("s3", "s4a"):
        P_ = ARM_TAG[arm]
        body = []
        if all(cmp(arm, "Far", g) for g in GROUPS):
            body.append(r"\pmmRowFarCapture & " + " & ".join(ci(v := cmp(arm, "Far", g), "d_capture", 1, v["capture_sig"]) for g in GROUPS) + r" \\")
            body.append(r"\pmmRowFarTime & " + " & ".join(ci(v := cmp(arm, "Far", g), "time_ratio_pct", 1, v["time_sig"]) for g in GROUPS) + r" \\")
        dose = pols[prim[arm]].get("dose", {}) if arm in prim else {}
        if flag[f"Have{P_}Dose"]:
            body.append(r"\pmmRowSlopeCapture & " + " & ".join(sl(dose[g]["all"]["capture"]) for g in GROUPS) + r" \\")
            body.append(r"\pmmRowSlopeTime & " + " & ".join(sl(dose[g]["all"]["time"]) for g in GROUPS) + r" \\")
        if body:
            rows += ([r"\addlinespace"] if rows else []) + [rf"\multicolumn{{6}}{{l}}{{\pmmRowHead{P_}}} \\"] + body
            n_pol += 1
    if flag["HaveTrainFar"] and n_pol:
        t = tr["Far"]
        rows += [r"\addlinespace", r"\multicolumn{6}{l}{\pmmRowHeadTrain} \\",
                 r"\pmmRowFarCapture & " + " & ".join(ci(t[g], "d_capture", 1, t[g]["capture_sig"]) for g in GROUPS) + r" \\",
                 r"\pmmRowFarTime & " + " & ".join(ci(t[g], "time_ratio_pct", 1, t[g]["time_sig"]) for g in GROUPS) + r" \\"]
    flag["HaveChangeTable"] = n_pol >= 1
    val["ChangeRows"] = "%\n" + "\n".join(rows) + "\n" if n_pol else ""
    flag["HaveExtras"] = all(flag[k] for k in ("HaveSThreeDose", "HaveSFourADose", "HaveSThreeSeedsFar", "HaveSTwoInputs", "HaveSFourBInputs"))
    # a figure needs the water-observed record of one of the two policies and one more level condition
    flag["HaveFigure"] = any(flag[f"Have{ARM_TAG[a]}Truth"] and any(flag[f"Have{ARM_TAG[a]}{COND_TAG[t]}"] for t in LEVEL_CONDS[1:])
                             for a in ("s3", "s4a"))

    n_rec = sum(1 for cs in res["records"].values() for n in cs.values() if n == N)
    lines = ["% Generated by experiments/paper_c/paper_mismatch.py; do not edit by hand.",
             f"% Sensitivity of the trained policies to the observed sound speed: {n_rec} complete records of 900 episodes.",
             "% Flags: every flag is declared; a flag is true only when the records behind it exist. Values: defined only where the records exist."]
    if TEST:
        lines.append("% TEST RECORDS: synthetic input, not results.")
    lines += ["% Cell shading of the table rows: statistically significant changes only; red lower capture or longer search, blue the",
              "% reverse. Needs colortbl (\\usepackage{colortbl} after xcolor); without it the shading macros expand to nothing.",
              r"\definecolor{pmmWorse}{HTML}{FBC9AE}",
              r"\definecolor{pmmBetter}{HTML}{BBDAEC}",
              r"\ifdefined\cellcolor\newcommand{\pmmCellWorse}{\cellcolor{pmmWorse}}\newcommand{\pmmCellBetter}{\cellcolor{pmmBetter}}"
              r"\else\newcommand{\pmmCellWorse}{}\newcommand{\pmmCellBetter}{}\fi"]
    for k in sorted(flag):
        lines.append(rf"\newif\ifpmm{k}\pmm{k}{'true' if flag[k] else 'false'}")
    for k in sorted(val):
        if k.endswith("Rows"):
            if val[k]:
                lines.append(rf"\newcommand{{\pmm{k}}}{{{val[k]}}}")
        else:
            lines.append(rf"\newcommand{{\pmm{k}}}{{{val[k]}\xspace}}")
    lines.append("% Sentences and row heads (no \\xspace). StatusSentences: the observations complete for each policy and seed at the run.")
    lines.append("% RowHeadSThree, RowHeadSFourA: defined here, before the \\providecommand fallbacks of main.tex, so that the table names its policies.")
    for k in sorted(text):
        assert k not in val, k
        lines.append(rf"\newcommand{{\pmm{k}}}{{{text[k]}}}")
    res["flags"] = dict(sorted(flag.items()))
    return "\n".join(lines) + "\n"


def report(res: dict) -> None:
    for label, pol in res["policies"].items():
        print(f"\n{label}")
        for g in GROUPS:
            rows = [(tag, pol["conditions"][tag][g]) for tag in CONDS if g in pol["conditions"].get(tag, {})]
            if not rows:
                continue
            print(f"  {g}")
            for tag, c in rows:
                lv = f"{c['level_median']:.1f} ({c['level_min']:.1f}-{c['level_max']:.1f})" if "level_median" in c else "-"
                s = f"    {tag:9s} n {c['n']:3d} level {lv:>15s} capture {c['capture']:5.1f} [{c['capture_lo']:.1f}, {c['capture_hi']:.1f}]  time median {c['time_median']:5.2f} mean {c['time_mean']:5.2f}"
                v = c.get(f"vs_{REF[tag]}")
                if v:
                    s += (f"  vs {REF[tag]}: {v['d_capture']:+.1f} [{v['d_capture_lo']:+.1f}, {v['d_capture_hi']:+.1f}] p {v['p_mcnemar']:.3f}{'*' if v['capture_sig'] else ''}"
                          f"  time {v['time_ratio_pct']:+.1f} % [{v['time_ratio_pct_lo']:+.1f}, {v['time_ratio_pct_hi']:+.1f}] p {v['p_time']:.3f}{'*' if v['time_sig'] else ''}")
                print(s)
            d = pol.get("dose", {}).get(g, {}).get("all")
            if d:
                print(f"    slope over {len(d['conditions'])} level conditions: capture {d['capture']['slope']:+.2f} [{d['capture']['lo']:+.2f}, {d['capture']['hi']:+.2f}] points"
                      f" per unit level{'*' if d['capture']['sig'] else ''}, time {d['time']['slope']:+.2f} % [{d['time']['lo']:+.2f}, {d['time']['hi']:+.2f}]{'*' if d['time']['sig'] else ''}")
    for name, by in res.get("training_contrast", {}).get("comparisons", {}).items():
        for g, v in by.items():
            print(f"training contrast {name} {g}: capture {v['d_capture']:+.1f} [{v['d_capture_lo']:+.1f}, {v['d_capture_hi']:+.1f}]{'*' if v['capture_sig'] else ''}"
                  f" time {v['time_ratio_pct']:+.1f} % [{v['time_ratio_pct_lo']:+.1f}, {v['time_ratio_pct_hi']:+.1f}]{'*' if v['time_sig'] else ''}")
    for arm, by in res.get("seeds", {}).items():
        for name, gs in by.items():
            d = gs.get("all")
            if d:
                print(f"seeds {arm} {name} all nine sites ({d['n_seeds']} seeds): capture {d['d_capture_min']:+.1f} to {d['d_capture_max']:+.1f}, mean {d['d_capture_mean']:+.1f};"
                      f" time {d['time_ratio_pct_min']:+.1f} to {d['time_ratio_pct_max']:+.1f} %")
    fv = res.get("five_seed", {})
    for tag, by in fv.get("conditions", {}).items():
        print(f"five seeds {fv['arm']} {tag:9s} " + "  ".join(
            f"{g}: capture {d['capture_mean']:.1f} ({d['capture_min']:.1f}-{d['capture_max']:.1f}) time {d['time_median_mean']:.2f} ({d['time_median_min']:.2f}-{d['time_median_max']:.2f})"
            for g, d in by.items()))
    for name, gs in res.get("seeds", {}).get(FIVE_ARM, {}).items():
        for g, d in gs.items():
            if "d_capture_p" in d:
                print(f"seeds {FIVE_ARM} {name} {g:12s} ({d['n_seeds']} seeds): capture {d['d_capture_mean']:+.1f} [{d['d_capture_mean_lo']:+.1f}, {d['d_capture_mean_hi']:+.1f}] p {d['d_capture_p']:.3f}"
                      f" holm {d.get('d_capture_p_holm', float('nan')):.3f}{'*' if d['d_capture_sig'] else ''}  time {d['time_ratio_pct_mean']:+.1f} % [{d['time_ratio_pct_mean_lo']:+.1f}, {d['time_ratio_pct_mean_hi']:+.1f}]"
                      f" p {d['time_ratio_pct_p']:.3f} holm {d.get('time_ratio_pct_p_holm', float('nan')):.3f}{'*' if d['time_ratio_pct_sig'] else ''}")
    chk = res.get("nominal_check")
    if chk:
        print(f"\nobservational check over {len(chk['labels'])} nominal record(s): slope against the member level, within site")
        for g, d in chk["groups"].items():
            print(f"  {g:12s} capture {d['capture']['slope']:+.2f} [{d['capture']['lo']:+.2f}, {d['capture']['hi']:+.2f}]{'*' if d['capture']['sig'] else ''}"
                  f"  time {d['time']['slope']:+.2f} % [{d['time']['lo']:+.2f}, {d['time']['hi']:+.2f}]{'*' if d['time']['sig'] else ''}"
                  f"  thirds capture {', '.join(f'{t['capture']:.1f}' for t in d['thirds'])}")
    fs = res.get("field_source", {}).get("conditions", {})
    for tag, d in fs.items():
        print(f"analysis fields among the estimates of {tag}: {d['analysis_pct']['all']:.0f} % of episodes")
    for lab, by in res.get("battery", {}).get("policies", {}).items():
        for g, d in by.items():
            a, h = d["nominal"], d["held"]
            print(f"battery input held, {lab} {g:12s}: capture {a['capture']:.1f} -> {h['capture']:.1f} ({d['d_capture']:+.1f} [{d['d_capture_lo']:+.1f}, {d['d_capture_hi']:+.1f}] p {d['p_mcnemar']:.3f}); "
                  f"at 96 h {a['capture_96h']:.1f} / {h['capture_96h']:.1f}; per 100 reaching: hours 72-96 {a.get('prev_per100', float('nan')):.1f} / {h.get('prev_per100', float('nan')):.1f}, "
                  f"last 24 h {a.get('late_per100', float('nan')):.1f} / {h.get('late_per100', float('nan')):.1f} (captures {a['late_captures']} of {a['late_reach']} / {h['late_captures']} of {h['late_reach']}); "
                  f"same track before step {STEP_LAST}: {d.get('same_before_pct', float('nan')):.1f} %, after: {d.get('same_after_pct', float('nan')):.1f} %; rise gone {d['rise_gone']}, late lower {d['late_lower']}")
    rc = res.get("repeat_check")
    if rc:
        print(f"repeat check ({rc['runner']}): {rc['identical']} of {rc['repeated_episodes']} episodes run twice with the same policy and inputs "
              f"are identical, in {len(rc['pairs'])} pairs of records")


def main() -> int:
    if "--from-json" in sys.argv[1:]:  # macros and rows only, from the stored output/paper_mismatch.json (no records are read)
        res = json.loads(OUT_JSON.read_text())
        tex = macros(res)
        for path, text in ((OUT_TEX, tex), (OUT_ROWS, "\n".join(ROWS_HEAD + res["five_seed_rows"]) + "\n")):
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(text)
            tmp.replace(path)
        print(f"wrote {OUT_TEX} and {OUT_ROWS} from {OUT_JSON}")
        return 0
    res = analyse()
    tex = macros(res)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    rows = list(ROWS_HEAD)
    if TEST:
        rows.append("% TEST RECORDS: synthetic input, not results.")
    for path, text in ((OUT_JSON, json.dumps(res, indent=1) + "\n"), (OUT_TEX, tex), (OUT_ROWS, "\n".join(rows + res["five_seed_rows"]) + "\n")):
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text)
        tmp.replace(path)
    report(res)
    done = {lab: [c for c, n in cs.items() if n == N] for lab, cs in res["records"].items()}
    part = {lab: {c: n for c, n in cs.items() if n != N} for lab, cs in res["records"].items() if any(n != N for n in cs.values())}
    print(f"\ncomplete records: {done}\npartial records: {part}")
    print(f"flags true: {[k for k, v in res['flags'].items() if v]}")
    print(f"wrote {OUT_JSON}\nwrote {OUT_TEX} ({tex.count(chr(10))} lines) in {res['seconds']} s")
    print(f"wrote {OUT_ROWS} ({len(res['five_seed_rows'])} lines of rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
