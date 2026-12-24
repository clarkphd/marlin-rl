#!/usr/bin/env python3
"""Paper C revision of 20 Nov 2026, topic "bench": the held-out benchmark against classical search.

Reads the benchmark records through paper_records.py (final policy record where it exists, interim record otherwise,
flagged) and writes
    output/paper_bench.json                      everything below, per record, stage, site, site group and pair
    <manuscript>/numbers_paper_bench.tex         the macros (prefix \\pb): \\newcommand, and the \\newif flags of the
                                                 Stage 4a records before the end of training
Re-runnable with no arguments: every number follows from whatever records exist when it runs. Analysis only.

Definitions (the same in the manuscript, sections_new/meth_measures.tex) benchmark capture rate share of the
benchmark episodes of a scope that end in capture (%); Wilson 95 % interval over the episodes of one record. time
multiple steps to capture of an episode divided by the steps of the direct transit of the same episode (record of
the method `oracle`). 7 Dec 2026: the median and the mean are over the episodes of a scope that end in capture (NaN
when none does). The earlier form, failed episodes counted at the 865-step limit, is kept as
median_multiple_censored / mean_multiple_censored. Paired time differences are over the episodes that both methods
capture. capture curve share of the episodes of a scope captured within t steps, t = 0..865 (%). overtake step for a
learned policy against the spiral or the lawnmower: the first step from which the curve of the pattern stays above
the curve of the policy up to the limit (None: the pattern is not above at the limit). last 24 h the battery input
of the policy is scaled over 0 to 24 h (src/marlin/constants.py, NORM_BOUNDS["battery"]) and is 1.0 until 24 h
remain: 96 h = 691.2 steps of 500 s. Step 692 is the first step that ends inside the last 24 h. "Capture rate at 96
h" counts captures at steps <= 691; "late captures" are captures at steps >= 692. The observation after step 692 is
the first with a battery input below 1.0 (0.995). new squares the domain is divided into 3 km squares (15 x 15; the
side equals the capture distance). For an episode that ends at the limit without capture: the number of squares
entered for the first time in hours 72 to 96 and in the last 24 h, from every fourth position (steps 516, 688, 864).
stage over seeds mean over the seeds of a stage and a 95 % t interval over seeds (n stated; n = 1: the Wilson
interval of the one record for the capture rate, no interval otherwise). "pol" is the set of all Stage 2, 3, 4a and
4b policies: ranges and counts over policies. paired tests same 900 episodes, same-seed pairs (Stage 3 against Stage
2, Stage 4a against Stage 3, Stage 4b against Stage 2) and every learned policy against the correlated random walk,
the spiral and the lawnmower: exact McNemar test on capture (two-sided binomial test on the discordant episodes);
mean paired difference of the time multiple with a 95 % percentile interval from 10 000 bootstrap resamples of the
episodes within each site. The capture difference of one pair carries the Newcombe (1998, method 10) interval for
paired proportions. Holm correction of the McNemar p-values within one scope over the tests of one family (the
nine-site policies against one reference; the same-seed pairs of stages). Stage 4a, part budget records
<PART>/cur5_s4a_seed<S>_at<N>M__nominal.json: a Stage 4a checkpoint before the end of training (stage steps and
budget in <PART>/models/<label>.json: stage_state. checkpoint_stage_steps and max_timesteps). Each is paired with
the final Stage 3 record of the same seed, the policy that Stage 4a started from, on the same 900 episodes: exact
McNemar test (Holm within a scope over these pairs alone), Newcombe interval, paired difference of the time
multiple; then the mean within-seed difference with a 95 % t interval over the seeds (two or more). These records
enter nothing else: not the Stage 4a row of the table, not the set "pol", not the pairs at the budget, which keep
the one seed trained to the budget apart (macros \\pbPairSfouraSthree...). Macros \\pbPartSfoura..., flags
\\ifpbHavePartSfoura, \\ifpbPartSfouraSeveral, \\ifpbPartSfouraCapResolved, \\ifpbPartSfouraTimeResolved. Scopes:
all nine sites, the four site groups of paper_records.GROUPS and each site.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
import math
import re
import time
from pathlib import Path

import numpy as np
from scipy import stats

import paper_records as R

HERE = Path(__file__).resolve().parent
PAPER = paths.PAPER
OUT_JSON = HERE / "output" / "paper_bench.json"
MACROS = PAPER / "numbers_paper_bench.tex"

LIMIT = R.LIMIT                      # 865: a failed episode ends here (battery exhausted)
STEP_S = 500.0                       # seconds per step
EPISODE_H = 120.0
LAST_H = 24.0                        # envelope of the battery input (constants.py NORM_BOUNDS["battery"])
STEP_LAST = int(math.floor((EPISODE_H - LAST_H) * 3600.0 / STEP_S)) + 1     # 692: first step that ends in the last 24 h
WINDOW = LIMIT - STEP_LAST           # 173 steps: the last 24 h (steps 692..864) and the 24 h before (519..691)
HOURS = (12, 24, 48, 72, 96)         # readings of the capture curve
BOOT_N, BOOT_SEED = 10_000, 20261120
ALPHA = 0.05
SQUARE_M, N_SQ = 3000.0, 15          # 3 km squares of the 44 km domain (side = capture distance)
SQ_I72, SQ_I96 = 516 // 4, 688 // 4  # every fourth position: the last index at or before 72 h (step 518) and 96 h (step 691)

N_EP = 100
KEYS = [(s, i) for s in R.SITES for i in range(N_EP)]
SITE_OF = np.repeat(np.arange(len(R.SITES)), N_EP)
GROUP_SCOPES = ["all", "deep", "grand_banks", "gravel", "shallow"]
SCOPES = {"all": list(R.SITES), **{g: list(ss) for g, ss in R.GROUPS.items()}, **{s: [s] for s in R.SITES}}
MASK = {sc: np.isin(SITE_OF, [R.SITES.index(s) for s in ss]) for sc, ss in SCOPES.items()}

STAGE_ARMS = ["s2", "s3", "s4a", "s4b"]          # the nine-site policies of the curriculum
OTHER_ARMS = ["s2d", "s3d"]                      # trained without the earlier stages (capture and time only, not in "pol")
METHODS = [m for m in R.METHODS if m != "oracle"]
PATTERNS = ["spiral", "lawnmower"]
PAIRS = [("s3", "s2"), ("s4a", "s3"), ("s4b", "s2")]
PART = R.MM                          # folder of the part-budget Stage 4a records and of models/<label>.json (a test may point it at stand-ins)
PART_RE = re.compile(r"cur5_s4a_seed(\d+)_at(\d+)M")

# macro name parts
SCOPE_TAG = {"all": "All", "deep": "Deep", "grand_banks": "Gb", "gravel": "CelNwa", "shallow": "NsPgYs",
             "atl3": "Atl", "ne_pacific": "Nep", "indian_ocean": "Ind", "celtic_sea": "Cel", "nw_australia": "Nwa",
             "north_sea": "Ns", "yellow_sea": "Ys", "persian_gulf": "Pg"}
ROW_TAG = {"s2": "Stwo", "s3": "Sthree", "s4a": "Sfoura", "s4b": "Sfourb", "pol": "Pol", "s2d": "Stwod", "s3d": "Sthreed", "spiral": "Spiral",
           "lawnmower": "Lawn", "expanding_square": "Square", "gradient": "Grad", "lawnmower_gradient": "LawnGrad",
           "contact_investigation": "LawnSquare", "crw": "Crw", "random_search": "RandLegs", "random": "RandHead"}
HOUR_TAG = {12: "Twelve", 24: "TwentyFour", 48: "FortyEight", 72: "SeventyTwo", 96: "NinetySix"}


# ------------------------------------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval of a proportion, in per cent."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * max(0.0, mid - half), 100 * min(1.0, mid + half)


def over_seeds(values, clip: tuple[float, float] | None = None) -> dict:
    """Mean over seeds with a 95 % t interval (n >= 2), and the range."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    out = {"n": int(len(v)), "per_seed": [None if x is None else float(x) for x in values]}
    if len(v) == 0:
        return {**out, "mean": None, "lo": None, "hi": None, "min": None, "max": None, "sd": None}
    out.update(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), lo=None, hi=None, sd=None)
    if len(v) >= 2:
        sd = float(v.std(ddof=1))
        half = float(stats.t.ppf(0.975, len(v) - 1)) * sd / math.sqrt(len(v))
        lo, hi = out["mean"] - half, out["mean"] + half
        if clip is not None:
            lo, hi = max(clip[0], lo), min(clip[1], hi)
        out.update(lo=lo, hi=hi, sd=sd)
    return out


def newcombe_paired(both: int, a_only: int, b_only: int, neither: int) -> tuple[float, float]:
    """95 % interval of the difference of two paired proportions, a minus b, in points (Newcombe 1998, method 10)."""
    n = both + a_only + b_only + neither
    p1, p2 = (both + a_only) / n, (both + b_only) / n
    (l1, u1), (l2, u2) = (tuple(v / 100 for v in wilson(both + a_only, n)), tuple(v / 100 for v in wilson(both + b_only, n)))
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


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar test: binomial test on the discordant episodes."""
    n = a_only + b_only
    return 1.0 if n == 0 else float(stats.binomtest(min(a_only, b_only), n, 0.5).pvalue)


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m, adj, running = len(pvals), [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


_BOOT_IDX: dict[str, np.ndarray] = {}


def boot_index(scope: str) -> np.ndarray:
    """Resampled episode indices of a scope, episodes resampled within each site; one fixed draw per scope."""
    if scope not in _BOOT_IDX:
        rng = np.random.default_rng([BOOT_SEED, list(SCOPES).index(scope)])
        parts = [R.SITES.index(s) * N_EP + rng.integers(0, N_EP, size=(BOOT_N, N_EP), dtype=np.int32) for s in SCOPES[scope]]
        _BOOT_IDX[scope] = np.concatenate(parts, axis=1)
    return _BOOT_IDX[scope]


def paired_bootstrap(diff: np.ndarray, scope: str) -> dict:
    """Mean paired difference over the episodes of a scope with a 95 % percentile bootstrap interval. 7 Dec 2026: NaN
    marks an episode left out (not captured by both methods); means are over the episodes that remain."""
    n_ok = int(np.isfinite(diff[MASK[scope]]).sum())
    if n_ok == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_boot": 1.0, "excludes_zero": False, "n_pairs": 0}
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            boot = np.nanmean(diff[boot_index(scope)], axis=1)
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return {"mean": float(np.nanmean(diff[MASK[scope]])), "lo": float(lo), "hi": float(hi),
            "p_boot": float(min(1.0, max(p, 1.0 / BOOT_N))), "excludes_zero": bool(lo > 0 or hi < 0), "n_pairs": n_ok}


# ------------------------------------------------------------------------------------------------ records
class Rec:
    """One 900-episode record as arrays in the order of KEYS."""

    def __init__(self, label: str, episodes: dict, direct: np.ndarray | None, meta: dict):
        missing = [k for k in KEYS if k not in episodes]
        if missing:
            raise ValueError(f"{label}: {len(missing)} of {len(KEYS)} episodes missing")
        self.label, self.meta = label, meta
        self.succ = np.array([bool(episodes[k]["success"]) for k in KEYS])
        self.steps = np.array([int(episodes[k]["steps"]) for k in KEYS])
        self.T = np.where(self.succ, self.steps, LIMIT).astype(float)
        self.n_det = np.array([int(episodes[k].get("n_detected") or 0) for k in KEYS])
        self.geom = np.array([float(episodes[k]["start_range_m"]) for k in KEYS])
        self.date = [str(episodes[k]["profile_draw"].get("truth_date")) for k in KEYS]
        clip = np.full(len(KEYS), np.nan)          # steps with the signal-to-noise ratio input at the 30 dB clip
        for j, k in enumerate(KEYS):
            snr = episodes[k].get("snr")
            if snr:
                clip[j] = float(np.sum(np.asarray(snr, dtype=float) >= 30.0))
        self.n_clip = clip
        self.mult = None if direct is None else self.T / direct
        sq = np.full((len(KEYS), 4), np.nan)        # failed episodes: squares by 72 h, by 96 h, at the limit, and entered at all
        for j, k in enumerate(KEYS):
            if self.succ[j]:
                continue
            e = episodes[k]
            xy = np.asarray(e["pos4"] if "pos4" in e else e["pos"][::4], dtype=float)[:, :2]
            code = (np.clip(xy[:, 0] // SQUARE_M, 0, N_SQ - 1) * N_SQ + np.clip(xy[:, 1] // SQUARE_M, 0, N_SQ - 1)).astype(int)
            assert len(code) == LIMIT // 4 + 1, (label, k, len(code))
            sq[j, :3] = [len(set(code[:i + 1].tolist())) for i in (SQ_I72, SQ_I96, len(code) - 1)]
        self.sq = sq
        t = np.arange(LIMIT + 1)
        self._cap_step = np.where(self.succ, self.steps, LIMIT + 10)
        self._t = t

    def curve(self, scope: str) -> np.ndarray:
        """Share of the episodes of the scope captured within t steps (%), t = 0..LIMIT."""
        cs = np.sort(self._cap_step[MASK[scope]])
        return 100.0 * np.searchsorted(cs, self._t, side="right") / MASK[scope].sum()


def scope_stats(r: Rec, scope: str) -> dict:
    m = MASK[scope]
    n, k = int(m.sum()), int(r.succ[m].sum())
    lo, hi = wilson(k, n)
    mult, succ, steps = r.mult[m], r.succ[m], r.steps[m]
    ms = mult[succ]                                                      # 7 Dec 2026: successful episodes only
    med = float(np.median(ms)) if len(ms) else float("nan")
    med_c = float(np.median(mult))                                       # the censored form (failures at the limit)
    cur = r.curve(scope)
    at_h = {h: float(cur[int(math.floor(h * 3600.0 / STEP_S))]) for h in HOURS}
    cap = np.where(succ, steps, 10 ** 6)
    late = int((cap >= STEP_LAST).sum() - (~succ).sum())                 # captures at steps >= 692
    prev = int(((cap >= STEP_LAST - WINDOW) & (cap < STEP_LAST)).sum())   # captures at steps 519..691
    risk_prev, risk_last = int((cap >= STEP_LAST - WINDOW).sum()), int((cap >= STEP_LAST).sum())
    out = {
        "n": n, "captured": k, "capture_pct": 100.0 * k / n, "wilson_lo": lo, "wilson_hi": hi,
        "median_multiple": med, "median_is_lower_bound": False, "n_timed": int(len(ms)),
        "mean_multiple": float(ms.mean()) if len(ms) else float("nan"),
        "median_multiple_censored": med_c, "median_censored_is_lower_bound": bool((~succ & (mult <= med_c)).any()),
        "mean_multiple_censored": float(mult.mean()), "ratio_of_total_steps": float(r.T[m].sum() / (r.T[m] / mult).sum()),
        "median_steps": float(np.median(r.T[m])), "mean_steps": float(r.T[m].mean()),
        "capture_pct_at_h": at_h,
        "last24h": {
            "capture_pct_at_96h": at_h[96], "capture_pct_at_limit": 100.0 * k / n, "points_after_96h": 100.0 * k / n - at_h[96],
            "late_captures": late, "late_share_of_captures_pct": 100.0 * late / k if k else None,
            "captures_24h_before": prev, "at_risk_24h_before": risk_prev, "at_risk_last_24h": risk_last,
            "per100_at_risk_24h_before": 100.0 * prev / risk_prev if risk_prev else None,
            "per100_at_risk_last_24h": 100.0 * late / risk_last if risk_last else None,
        },
        "failed_episodes_squares": (None if succ.all() else {
            "n_failed": int((~succ).sum()), "of_squares": N_SQ * N_SQ,
            "entered_by_72h": float(np.nanmean(r.sq[m][:, 0])), "entered_by_96h": float(np.nanmean(r.sq[m][:, 1])),
            "entered_by_limit": float(np.nanmean(r.sq[m][:, 2])),
            "new_in_hours_72_to_96": float(np.nanmean(r.sq[m][:, 1] - r.sq[m][:, 0])),
            "new_in_last_24h": float(np.nanmean(r.sq[m][:, 2] - r.sq[m][:, 1]))}),
        "steps_with_detection_pct": 100.0 * float(r.n_det[m].sum()) / float(steps.sum()),
        "episodes_without_detection_pct": 100.0 * float((r.n_det[m] == 0).mean()),
        "steps_at_30dB_clip_pct": (100.0 * float(np.nansum(r.n_clip[m])) / float(steps[np.isfinite(r.n_clip[m])].sum())
                                   if np.isfinite(r.n_clip[m]).any() else None),
    }
    return out


def overtake(pattern: np.ndarray, policy: np.ndarray) -> dict:
    """First step from which the curve of the pattern stays above the curve of the policy up to the limit."""
    above = pattern > policy + 1e-9
    lead = policy - pattern
    j = int(np.argmax(lead))
    out = {"step": None, "hours": None, "capture_pct_at_step": None,
           "policy_lead_max_points": float(lead[j]), "policy_lead_max_step": j, "policy_lead_max_hours": j * STEP_S / 3600.0}
    if above[-1]:
        not_above = np.nonzero(~above)[0]
        step = int(not_above[-1]) + 1 if len(not_above) else 0
        out.update(step=step, hours=step * STEP_S / 3600.0, capture_pct_at_step=float(pattern[step]))
    return out


def compare(a: Rec, b: Rec, scope: str) -> dict:
    """a against b on the same episodes of a scope: capture (exact McNemar) and time multiple (paired bootstrap)."""
    m = MASK[scope]
    a_only, b_only = int((a.succ & ~b.succ & m).sum()), int((b.succ & ~a.succ & m).sum())
    both, neither = int((a.succ & b.succ & m).sum()), int((~a.succ & ~b.succ & m).sum())
    lo, hi = newcombe_paired(both, a_only, b_only, neither)
    out = {"n": int(m.sum()), "capture_diff_points": 100.0 * (a_only - b_only) / int(m.sum()), "newcombe_lo": lo, "newcombe_hi": hi,
           "both": both, "a_only": a_only, "b_only": b_only, "neither": neither, "mcnemar_p": mcnemar_exact(a_only, b_only)}
    if scope in GROUP_SCOPES:
        out["time_multiple_diff"] = paired_bootstrap(np.where(a.succ & b.succ, a.mult - b.mult, np.nan), scope)   # 7 Dec 2026
    return out


# ------------------------------------------------------------------------------------------------ analysis
def _read(fn, *args):
    """Call a loader of paper_records; a record that the benchmark queue is writing at that moment is read again."""
    for _ in range(5):
        try:
            return fn(*args)
        except json.JSONDecodeError:
            time.sleep(3.0)
    return fn(*args)


def analyse() -> dict:
    direct_rec = R.method("oracle")
    direct = np.array([float(direct_rec[k]["steps"]) for k in KEYS])
    assert all(direct_rec[k]["success"] for k in KEYS), "a direct transit failed"
    ref = Rec("oracle", direct_rec, direct, {"kind": "method"})

    recs: dict[str, Rec] = {"oracle": ref}
    for name in METHODS:
        recs[name] = Rec(name, R.method(name), direct, {"kind": "method", "method": name})
    pols = _read(R.policies)
    for p in pols:
        recs[p["label"]] = Rec(p["label"], _read(R.load, p["path"]), direct,
                               {"kind": "policy", "arm": p["arm"], "stage": p["stage"], "seed": p["seed"],
                                "final": bool(p["final"]), "path": p["path"]})
    for lab, r in recs.items():                       # every record holds the same episodes
        assert np.allclose(r.geom, ref.geom) and r.date == ref.date, f"{lab}: episodes differ from the direct transit record"
        assert set(r.steps[~r.succ]) <= {LIMIT}, f"{lab}: a failed episode ended before the limit"

    by_arm = {arm: sorted((r for r in recs.values() if r.meta.get("arm") == arm), key=lambda r: r.meta["seed"])
              for arm in STAGE_ARMS + OTHER_ARMS}
    nine = [r for arm in STAGE_ARMS for r in by_arm[arm]]

    res: dict = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "limit_steps": LIMIT, "step_s": STEP_S, "first_step_in_last_24h": STEP_LAST, "window_steps": WINDOW,
        "bootstrap": {"resamples": BOOT_N, "seed": BOOT_SEED, "stratified_by": "site"},
        "scopes": {sc: {"sites": ss, "episodes": int(MASK[sc].sum())} for sc, ss in SCOPES.items()},
        "direct_transit": {sc: {"median_steps": float(np.median(direct[m])), "mean_steps": float(direct[m].mean()),
                                "min_steps": float(direct[m].min()), "max_steps": float(direct[m].max()),
                                "median_hours": float(np.median(direct[m])) * STEP_S / 3600.0}
                           for sc, m in MASK.items()},
        "records": {}, "stages": {}, "pairs": {}, "curves": {},
    }

    # ---- every record, every scope
    for lab, r in recs.items():
        if lab == "oracle":
            continue
        entry = {**r.meta, "scopes": {sc: scope_stats(r, sc) for sc in SCOPES}}
        if r.meta["kind"] == "policy":
            for sc in SCOPES:
                vs = {}
                for pat in PATTERNS:
                    vs[pat] = {**compare(r, recs[pat], sc), "overtake": overtake(recs[pat].curve(sc), r.curve(sc))}
                vs["crw"] = compare(r, recs["crw"], sc)
                entry["scopes"][sc]["against"] = vs
        res["records"][lab] = entry

    # Holm over the nine-site policies of one scope, for each reference
    for sc in SCOPES:
        for other in PATTERNS + ["crw"]:
            ps = [res["records"][r.label]["scopes"][sc]["against"][other]["mcnemar_p"] for r in nine]
            for r, p_adj in zip(nine, holm(ps) if ps else []):
                res["records"][r.label]["scopes"][sc]["against"][other]["mcnemar_p_holm"] = p_adj

    # ---- stages over seeds
    def stage_block(rs: list[Rec]) -> dict:
        blk = {"seeds": [r.meta["seed"] for r in rs], "labels": [r.label for r in rs], "n": len(rs),
               "n_final": sum(r.meta["final"] for r in rs), "n_interim": sum(not r.meta["final"] for r in rs), "scopes": {}}
        for sc in SCOPES:
            S = [res["records"][r.label]["scopes"][sc] for r in rs]
            d = {
                "capture_pct": over_seeds([s["capture_pct"] for s in S], clip=(0.0, 100.0)),
                "median_multiple": over_seeds([s["median_multiple"] for s in S]),
                "median_is_lower_bound": bool(any(s["median_is_lower_bound"] for s in S)),
                "mean_multiple": over_seeds([s["mean_multiple"] for s in S]),
                "capture_pct_at_h": {h: over_seeds([s["capture_pct_at_h"][h] for s in S], clip=(0.0, 100.0)) for h in HOURS},
                "points_after_96h": over_seeds([s["last24h"]["points_after_96h"] for s in S]),
                "late_share_of_captures_pct": over_seeds([s["last24h"]["late_share_of_captures_pct"] for s in S]),
                "new_squares_hours_72_to_96": over_seeds([(s["failed_episodes_squares"] or {}).get("new_in_hours_72_to_96") for s in S]),
                "new_squares_last_24h": over_seeds([(s["failed_episodes_squares"] or {}).get("new_in_last_24h") for s in S]),
                "squares_by_96h": over_seeds([(s["failed_episodes_squares"] or {}).get("entered_by_96h") for s in S]),
                "steps_with_detection_pct": over_seeds([s["steps_with_detection_pct"] for s in S]),
                "steps_at_30dB_clip_pct": over_seeds([s["steps_at_30dB_clip_pct"] for s in S]),
            }
            tot = {k: sum(s["last24h"][k] for s in S) for k in ("late_captures", "captures_24h_before", "at_risk_24h_before", "at_risk_last_24h")}
            tot["captured"] = sum(s["captured"] for s in S)
            tot["per100_at_risk_24h_before"] = 100.0 * tot["captures_24h_before"] / tot["at_risk_24h_before"] if tot["at_risk_24h_before"] else None
            tot["per100_at_risk_last_24h"] = 100.0 * tot["late_captures"] / tot["at_risk_last_24h"] if tot["at_risk_last_24h"] else None
            tot["rate_ratio"] = (tot["per100_at_risk_last_24h"] / tot["per100_at_risk_24h_before"]
                                 if tot["per100_at_risk_24h_before"] and tot["per100_at_risk_last_24h"] is not None else None)
            d["last24h_totals_over_seeds"] = tot
            if rs and len(S) == 1:      # one seed: the interval over episodes
                d["capture_pct"].update(lo=S[0]["wilson_lo"], hi=S[0]["wilson_hi"], interval="wilson, one seed")
            for other in PATTERNS + ["crw"]:
                A = [s["against"][other] for s in S]
                d[f"against_{other}"] = {
                    "capture_diff_points": over_seeds([a["capture_diff_points"] for a in A]),
                    "n_below_holm": sum(a["mcnemar_p_holm"] < ALPHA and a["capture_diff_points"] < 0 for a in A if "mcnemar_p_holm" in a),
                    "n_above_holm": sum(a["mcnemar_p_holm"] < ALPHA and a["capture_diff_points"] > 0 for a in A if "mcnemar_p_holm" in a),
                }
                if sc in GROUP_SCOPES:
                    d[f"against_{other}"]["time_multiple_diff"] = over_seeds([a["time_multiple_diff"]["mean"] for a in A])
                    d[f"against_{other}"]["n_time_below"] = sum(a["time_multiple_diff"]["hi"] < 0 for a in A)
                    d[f"against_{other}"]["n_time_above"] = sum(a["time_multiple_diff"]["lo"] > 0 for a in A)
                if other in PATTERNS:
                    st = [a["overtake"]["step"] for a in A]
                    d[f"against_{other}"]["overtake_step_per_seed"] = st
                    d[f"against_{other}"]["n_overtaken"] = sum(s is not None for s in st)
                    d[f"against_{other}"]["overtake_hours_min"] = min((s * STEP_S / 3600.0 for s in st if s is not None), default=None)
                    d[f"against_{other}"]["overtake_hours_max"] = max((s * STEP_S / 3600.0 for s in st if s is not None), default=None)
                    if rs:
                        mean_curve = np.mean([r.curve(sc) for r in rs], axis=0)
                        d[f"against_{other}"]["overtake_of_mean_curve"] = overtake(recs[other].curve(sc), mean_curve)
            blk["scopes"][sc] = d
        return blk

    for arm in STAGE_ARMS:
        res["stages"][arm] = {"stage": R.ARMS[arm][0], **stage_block(by_arm[arm])}
    res["stages"]["pol"] = {"stage": "Stage 2, 3, 4a and 4b policies", **stage_block(nine)}
    for arm in OTHER_ARMS:                            # trained from random initialisation, without the earlier stages
        res["stages"][arm] = {"stage": R.ARMS[arm][0], **stage_block(by_arm[arm])}

    # ---- same-seed pairs of stages
    for a, b in PAIRS:
        seeds = sorted({r.meta["seed"] for r in by_arm[a]} & {r.meta["seed"] for r in by_arm[b]})
        blk = {"a": a, "b": b, "seeds": seeds, "n": len(seeds), "per_seed": {}, "over_seeds": {}}
        for seed in seeds:
            ra = next(r for r in by_arm[a] if r.meta["seed"] == seed)
            rb = next(r for r in by_arm[b] if r.meta["seed"] == seed)
            blk["per_seed"][seed] = {"a_label": ra.label, "b_label": rb.label, "both_final": bool(ra.meta["final"] and rb.meta["final"]),
                                     "scopes": {sc: compare(ra, rb, sc) for sc in SCOPES}}
        res["pairs"][f"{a}_vs_{b}"] = blk
    for sc in SCOPES:                                 # Holm within a scope over every same-seed pair of the three comparisons
        cells = [blk["per_seed"][seed]["scopes"][sc] for blk in res["pairs"].values() for seed in blk["seeds"]]
        for c, p_adj in zip(cells, holm([c["mcnemar_p"] for c in cells]) if cells else []):
            c["mcnemar_p_holm"] = p_adj
    for blk in res["pairs"].values():
        blk["all_final"] = bool(blk["seeds"]) and all(v["both_final"] for v in blk["per_seed"].values())
        for sc in SCOPES:
            C = [blk["per_seed"][seed]["scopes"][sc] for seed in blk["seeds"]]
            d = {"capture_diff_points": over_seeds([c["capture_diff_points"] for c in C]),
                 "mcnemar_p_min": min((c["mcnemar_p"] for c in C), default=None),
                 "mcnemar_p_holm_min": min((c["mcnemar_p_holm"] for c in C), default=None),
                 "n_capture_significant_holm": sum(c["mcnemar_p_holm"] < ALPHA for c in C),
                 "n_capture_significant_raw": sum(c["mcnemar_p"] < ALPHA for c in C)}
            if sc in GROUP_SCOPES:
                d["time_multiple_diff"] = over_seeds([c["time_multiple_diff"]["mean"] for c in C])
                d["n_time_interval_excludes_zero"] = sum(c["time_multiple_diff"]["excludes_zero"] for c in C)
            blk["over_seeds"][sc] = d

    # ---- Stage 4a before the end of training, against the final Stage 3 policy of the same seed
    # a seed whose Stage 4a policy at the step budget is benchmarked is left out: the checkpoint record stood in for it
    res["s4a_part_budget"] = part_budget({r.meta["seed"]: r for r in by_arm["s3"] if r.meta["final"]}, direct, ref,
                                         at_budget={r.meta["seed"] for r in by_arm["s4a"] if r.meta["final"]})

    # ---- capture curves of the site groups, for the figure (per step 0..LIMIT, %)
    for sc in GROUP_SCOPES:
        cv = {"methods": {m: np.round(recs[m].curve(sc), 3).tolist() for m in ["oracle"] + METHODS}, "stages": {}, "policies": {}}
        for arm in STAGE_ARMS + OTHER_ARMS:
            rs = by_arm[arm]
            if not rs:
                continue
            C = np.array([r.curve(sc) for r in rs])
            cv["stages"][arm] = {"n": len(rs), "mean": np.round(C.mean(axis=0), 3).tolist(), "min": np.round(C.min(axis=0), 3).tolist(),
                                 "max": np.round(C.max(axis=0), 3).tolist()}
            for r in rs:
                cv["policies"][r.label] = np.round(r.curve(sc), 3).tolist()
        res["curves"][sc] = cv

    res["claim_checks"] = claim_checks(res)
    return res


def part_budget(s3_final: dict, direct: np.ndarray, ref: Rec, at_budget: set = frozenset()) -> dict:
    """Stage 4a checkpoints before the end of training against the final Stage 3 policy of the same seed (docstring)."""
    found, skipped = {}, []
    for f in sorted(PART.glob("cur5_s4a_seed*_at*M__nominal.json")):
        label = f.name.split("__")[0]
        m = PART_RE.fullmatch(label)
        meta = PART / "models" / f"{label}.json"
        if not m or not meta.exists():
            skipped.append(f"{label}: no provenance file models/{label}.json")
            continue
        seed = int(m.group(1))
        if seed in at_budget:
            skipped.append(f"{label}: the Stage 4a policy of seed {seed} at the step budget is benchmarked")
            continue
        state = json.loads(meta.read_text()).get("stage_state", {})
        steps, budget = state.get("checkpoint_stage_steps"), state.get("max_timesteps")
        if not steps or not budget or steps >= budget:
            skipped.append(f"{label}: no checkpoint below the step budget in the provenance (steps {steps}, budget {budget})")
            continue
        if seed not in s3_final:
            skipped.append(f"{label}: no final Stage 3 record of seed {seed}")
            continue
        try:
            r = Rec(label, _read(R.load, f), direct, {"kind": "part_budget", "arm": "s4a", "seed": seed, "final": False, "path": str(f),
                                                     "stage_steps": int(steps), "budget_steps": int(budget)})
        except (ValueError, KeyError, json.JSONDecodeError) as exc:      # a record that the queue has not finished
            skipped.append(f"{label}: not complete ({exc})")
            continue
        assert np.allclose(r.geom, ref.geom) and r.date == ref.date, f"{label}: episodes differ from the direct transit record"
        if seed in found and found[seed].meta["stage_steps"] >= steps:
            skipped.append(f"{label}: a later checkpoint of seed {seed} is used")
            continue
        found[seed] = r
    out = {"definition": "Stage 4a checkpoint before the end of training minus the final Stage 3 policy of the same seed, same 900 episodes",
           "seeds": sorted(found), "n": len(found), "skipped": skipped, "per_seed": {}, "over_seeds": {}}
    if not found:
        return out
    for seed in out["seeds"]:
        ra, rb = found[seed], s3_final[seed]
        out["per_seed"][seed] = {"a_label": ra.label, "b_label": rb.label, "stage_steps": ra.meta["stage_steps"], "budget_steps": ra.meta["budget_steps"],
                                 "share_of_budget_pct": 100.0 * ra.meta["stage_steps"] / ra.meta["budget_steps"],
                                 "a": {sc: scope_stats(ra, sc) for sc in GROUP_SCOPES}, "b_capture_pct": {sc: scope_stats(rb, sc)["capture_pct"] for sc in GROUP_SCOPES},
                                 "scopes": {sc: compare(ra, rb, sc) for sc in SCOPES}}
    for sc in SCOPES:                                 # Holm within a scope over the part-budget pairs alone
        C = [out["per_seed"][seed]["scopes"][sc] for seed in out["seeds"]]
        for c, p_adj in zip(C, holm([c["mcnemar_p"] for c in C])):
            c["mcnemar_p_holm"] = p_adj
        d = {"capture_diff_points": over_seeds([c["capture_diff_points"] for c in C]),
             "mcnemar_p_min": min(c["mcnemar_p"] for c in C), "mcnemar_p_holm_min": min(c["mcnemar_p_holm"] for c in C),
             "n_capture_significant_holm": sum(c["mcnemar_p_holm"] < ALPHA for c in C),
             "n_capture_significant_raw": sum(c["mcnemar_p"] < ALPHA for c in C)}
        if sc in GROUP_SCOPES:
            d["time_multiple_diff"] = over_seeds([c["time_multiple_diff"]["mean"] for c in C])
            d["n_time_interval_excludes_zero"] = sum(c["time_multiple_diff"]["excludes_zero"] for c in C)
            d["capture_pct"] = over_seeds([out["per_seed"][seed]["a"][sc]["capture_pct"] for seed in out["seeds"]], clip=(0.0, 100.0))
            d["stage3_capture_pct"] = over_seeds([out["per_seed"][seed]["b_capture_pct"][sc] for seed in out["seeds"]], clip=(0.0, 100.0))
        out["over_seeds"][sc] = d
    return out


# ------------------------------------------------------------------------------------------------ claims of the text
def claim_checks(res: dict) -> list[dict]:
    """Statements tested on the records at every run.

    kind "text": a qualitative statement of sections_new/res_benchmark.tex that no macro can carry. If one stops holding
    after new records arrive, main() prints it and the sentence must be changed.
    kind "plan": a statement of items 2 and 3 of the revision plan of 20 Nov 2026, as a check of the plan.
    """
    out = []
    pol, rec, st = res["stages"]["pol"], res["records"], res["stages"]
    n = pol["n"]

    def add(kind: str, name: str, ok, detail: str) -> None:
        out.append({"kind": kind, "claim": name, "holds": bool(ok), "detail": detail})

    def g(sc: str, m: str) -> dict:
        return rec[m]["scopes"][sc]

    def f(v, nd: int = 0) -> str:
        return "none" if v is None else f"{v:.{nd}f}"

    if n == 0:
        return out
    P = lambda sc: pol["scopes"][sc]          # noqa: E731
    others = ["grand_banks", "celtic_sea", "nw_australia", "north_sea", "persian_gulf", "yellow_sea"]
    d = P("deep")

    # ---- statements of the text
    ref_med = min(g("deep", m)["median_multiple"] for m in METHODS)
    add("text", "deep sites: the source was reached sooner under every policy than with any search pattern",
        d["against_spiral"]["n_time_below"] == n and d["against_lawnmower"]["n_time_below"] == n and d["median_multiple"]["max"] < ref_med,
        f"time multiple below the spiral for {d['against_spiral']['n_time_below']} and below the lawnmower for "
        f"{d['against_lawnmower']['n_time_below']} of {n}; median up to {d['median_multiple']['max']:.1f}, lowest reference {ref_med:.1f}")
    bad = [s for s in others if P(s)["capture_pct"]["max"] >= g(s, "spiral")["capture_pct"]]
    add("text", "at each of the other six sites the capture rate under every policy is below that of the spiral", not bad, f"sites where it fails: {bad}")
    add("text", "over all nine sites the spiral and the lawnmower give the highest capture rates",
        max([P("all")["capture_pct"]["max"]] + [g("all", m)["capture_pct"] for m in METHODS if m not in PATTERNS])
        < min(g("all", m)["capture_pct"] for m in PATTERNS), f"policies up to {P('all')['capture_pct']['max']:.1f} %")
    add("text", "sonar input added to the lawnmower lowers capture at the Celtic Sea and North-west Australia sites",
        max(g("gravel", m)["capture_pct"] for m in ("contact_investigation", "lawnmower_gradient")) < g("gravel", "lawnmower")["capture_pct"], "")
    gb_ref = min(g("grand_banks", m)["median_multiple"] for m in PATTERNS)
    add("text", "Grand Banks: the median time multiple under every policy is below that of the spiral and the lawnmower",
        P("grand_banks")["median_multiple"]["max"] < gb_ref, f"policies up to {P('grand_banks')['median_multiple']['max']:.1f}, patterns from {gb_ref:.1f}")
    a = P("grand_banks")["against_spiral"]
    add("text", "Grand Banks: the spiral curve overtakes every policy curve", a["n_overtaken"] == n, f"{a['n_overtaken']} of {n}")
    for pat in PATTERNS:
        a = P("all")[f"against_{pat}"]
        add("text", f"all nine sites: the {pat} curve overtakes every policy curve", a["n_overtaken"] == n,
            f"{a['n_overtaken']} of {n}; {f(a['overtake_hours_min'])} to {f(a['overtake_hours_max'])} h")
    for sc in ("all", "shallow"):
        t = P(sc)["last24h_totals_over_seeds"]
        add("text", f"capture per episode still running rises in the last 24 h ({sc})", (t["rate_ratio"] or 0) > 1.5,
            f"{t['late_captures']} of {t['at_risk_last_24h']} against {t['captures_24h_before']} of {t['at_risk_24h_before']}")
    add("text", "North Sea, Persian Gulf, Yellow Sea: more new squares in the last 24 h than in hours 72 to 96 under the policies",
        (P("shallow")["new_squares_last_24h"]["mean"] or 0) > 2 * (P("shallow")["new_squares_hours_72_to_96"]["mean"] or 0),
        f"{f(P('shallow')['new_squares_hours_72_to_96']['mean'], 1)} and {f(P('shallow')['new_squares_last_24h']['mean'], 1)}")
    for name, lo, hi in (("s3_vs_s2", 2, 5), ("s4b_vs_s2", 2, 5), ("s4a_vs_s3", 1, 1)):
        k = res["pairs"][name]["n"]
        add("text", f"the paragraph on paired tests is written for {lo} to {hi} same-seed pair(s) ({name})", lo <= k <= hi, f"{k} pair(s)")
    add("text", "one Stage 4a policy (the text says 'the Stage 4a policy')", st["s4a"]["n"] == 1, f"{st['s4a']['n']}")
    add("text", "Stage 2, Stage 3 and Stage 4b each have two or more policies (the text says 'policies')",
        min(st[a]["n"] for a in ("s2", "s3", "s4b")) >= 2, ", ".join(f"{st[a]['stage']} {st[a]['n']}" for a in ("s2", "s3", "s4b")))

    # ---- items 2 and 3 of the revision plan
    add("plan", "item 2: nine-site policies capture 98.7 to 100 % at the three deep-water sites",
        abs(d["capture_pct"]["min"] - 98.7) < 0.05 and abs(d["capture_pct"]["max"] - 100.0) < 0.05,
        f"range over {n} policies {d['capture_pct']['min']:.1f} to {d['capture_pct']['max']:.1f} %")
    add("plan", "item 2: about twice the direct-transit time at the deep sites (median multiple of every policy 1.5 to 2.5)",
        d["median_multiple"]["min"] >= 1.5 and d["median_multiple"]["max"] <= 2.5,
        f"median multiple {d['median_multiple']['min']:.2f} to {d['median_multiple']['max']:.2f}; mean multiple "
        f"{d['mean_multiple']['min']:.2f} to {d['mean_multiple']['max']:.2f}")
    add("plan", "item 2: a spiral takes about seven times (median multiple 6.5 to 7.5 at the deep sites)",
        6.5 <= g("deep", "spiral")["median_multiple"] <= 7.5,
        f"spiral median {g('deep', 'spiral')['median_multiple']:.2f}, mean {g('deep', 'spiral')['mean_multiple']:.2f}, total steps over "
        f"total direct steps {g('deep', 'spiral')['ratio_of_total_steps']:.2f}; lawnmower median {g('deep', 'lawnmower')['median_multiple']:.2f}")
    for sc in ("grand_banks", "gravel", "shallow"):
        best = max(g(sc, m)["capture_pct"] for m in PATTERNS)
        add("plan", f"item 3: no policy has a higher capture rate than the better pattern ({sc})", P(sc)["capture_pct"]["max"] <= best,
            f"policies {P(sc)['capture_pct']['min']:.1f} to {P(sc)['capture_pct']['max']:.1f} %, better pattern {best:.1f} %")
        add("plan", f"item 3: no policy is faster than the spiral ({sc})",
            P(sc)["against_spiral"]["n_time_below"] == 0 and P(sc)["median_multiple"]["min"] >= g(sc, "spiral")["median_multiple"],
            f"median multiple of the policies {P(sc)['median_multiple']['min']:.1f} to {P(sc)['median_multiple']['max']:.1f}, spiral "
            f"{g(sc, 'spiral')['median_multiple']:.1f}; paired mean multiple below the spiral for {P(sc)['against_spiral']['n_time_below']}, "
            f"above for {P(sc)['against_spiral']['n_time_above']} of {n}")
    for sc in ("gravel", "shallow", "celtic_sea", "nw_australia", "north_sea", "persian_gulf", "yellow_sea"):
        a = P(sc)["against_crw"]
        add("plan", f"item 3: policies at the level of the correlated random walk ({sc}): none differs (exact McNemar, Holm)",
            a["n_below_holm"] == 0 and a["n_above_holm"] == 0,
            f"policies {P(sc)['capture_pct']['min']:.1f} to {P(sc)['capture_pct']['max']:.1f} %, random walk {g(sc, 'crw')['capture_pct']:.1f} %; "
            f"{a['n_below_holm']} below, {a['n_above_holm']} above, of {n}")
    for s_ in ("north_sea", "persian_gulf", "yellow_sea", "celtic_sea", "nw_australia"):
        dt, cl = P(s_)["steps_with_detection_pct"], P(s_)["steps_at_30dB_clip_pct"]
        rare = s_ in SCOPES["shallow"]
        add("plan", f"item 3: detection {'rare' if rare else 'saturated'} at {s_}", dt["max"] < 10 if rare else dt["min"] > 75,
            f"steps with a detection {dt['min']:.1f} to {dt['max']:.1f} %; steps with the input at the 30 dB clip "
            + (f"{cl['min']:.1f} to {cl['max']:.1f} % ({cl['n']} records with the series)" if cl["n"] else "not in the final records"))
    add("plan", "every nine-site policy record is of a final policy", pol["n_interim"] == 0, f"{pol['n_interim']} interim of {n}")
    for arm, want in (("s2", 5), ("s3", 5), ("s4a", 1), ("s4b", 5)):
        add("plan", f"{st[arm]['stage']}: {want} final policies benchmarked", st[arm]["n_final"] == want, f"{st[arm]['n_final']} final, {st[arm]['n_interim']} interim")
    return out


# ------------------------------------------------------------------------------------------------ macros
def num(v, nd: int = 1) -> str:
    """A number for the text: fixed decimals, 100 without decimals, a minus sign that LaTeX sets in text mode."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        raise ValueError("no value")
    s = f"{v:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    if nd and float(s) == 100:
        s = "100"
    return s.replace("-", "$-$")


def signed(v, nd: int = 1) -> str:
    s = f"{v:+.{nd}f}"
    if float(s) == 0:
        return f"{0:.{nd}f}"
    return "$" + s[0] + "$" + s[1:]


def pct(v) -> str:
    """A time multiple t_c/t_d as the oracle time percentage p = 100 t_c/t_d, in whole percent. 7 Dec 2026: no successful
    episode, no time: a dash.
    """
    if v is None or not np.isfinite(v):
        return "--"
    return num(100.0 * v, 0)


def signed_pct(v) -> str:
    """A difference of time multiples as a difference of oracle time percentages (whole percentage points)."""
    return signed(100.0 * v, 0)


def pval(p: float) -> str:
    if p < 0.001:
        return "$p < 0.001$"
    return f"$p = {p:.3f}$" if p < 0.1 else f"$p = {p:.2f}$"


def words(n: int) -> str:
    return ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
            "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"][n] if 0 <= n <= 20 else str(n)


def write_macros(res: dict) -> int:
    M: list[tuple[str, str, str]] = []       # name, body, comment

    def put(name: str, body, comment: str = "") -> None:
        if body is None:
            return                           # a value that does not exist is left out (the text carries a \pending)
        M.append((name, str(body), comment))

    def try_num(v, nd=1):
        try:
            return num(v, nd)
        except (ValueError, TypeError):
            return None

    rec, st, pairs = res["records"], res["stages"], res["pairs"]

    # ---- counts and flags
    for arm in STAGE_ARMS + ["pol"] + OTHER_ARMS:
        s, tag = st[arm], ROW_TAG[arm]
        put(f"{tag}N", s["n"], "seeds (policies) with a 900-episode benchmark record")
        put(f"{tag}NWord", words(s["n"]), "the same, as a word")
        put(f"{tag}NFinal", s["n_final"], "of these, records of the final policy")
        put(f"{tag}NInterim", s["n_interim"], "of these, records of an interim checkpoint")
        if arm != "pol" and s["n"]:
            note = f"{s['n']} seed{'s' if s['n'] != 1 else ''}"
            if s["n_interim"] == s["n"]:
                note += ", interim"
            elif s["n_interim"]:
                note += f", {s['n_interim']} interim"
            put(f"{tag}SeedNote", note, "row label of the table")
    put("InterimNote", "Rows marked interim hold policies benchmarked before the end of training." if st["pol"]["n_interim"] else "",
        "caption sentence; empty when every record is of a final policy")
    put("Episodes", 900, "benchmark episodes per record")
    put("LimitSteps", LIMIT, "steps at which a failed episode is counted")
    put("LastStep", STEP_LAST, "first step that ends inside the last 24 h")
    put("LastStepBefore", STEP_LAST - 1, "last step with 24 h or more of battery left")
    put("BootN", f"{BOOT_N // 1000}\\,000", "bootstrap resamples")
    for sc in GROUP_SCOPES:
        d = res["direct_transit"][sc]
        put(f"{SCOPE_TAG[sc]}DirectMedH", num(d["median_hours"], 1), "median direct-transit time (h)")
        put(f"{SCOPE_TAG[sc]}Episodes", res["scopes"][sc]["episodes"], "benchmark episodes of the scope")
    put("DirectMaxH", num(res["direct_transit"]["all"]["max_steps"] * STEP_S / 3600.0, 1), "longest direct transit (h)")
    put("DirectMinH", num(res["direct_transit"]["all"]["min_steps"] * STEP_S / 3600.0, 1), "shortest direct transit (h)")
    have = [a for a in STAGE_ARMS if st[a]["n"]]
    if have:
        v = [st[a]["scopes"]["all"]["capture_pct"]["mean"] for a in have]
        put("AllStageCapSpan", num(max(v) - min(v)), "largest difference between the stage means of the capture rate, all nine sites (points)")
        put("AllStageCapMin", num(min(v)), "lowest stage mean, all nine sites (%)"); put("AllStageCapMax", num(max(v)), "highest stage mean (%)")
        w = [max(st[a]["scopes"][sc]["capture_pct"]["mean"] for sc in GROUP_SCOPES[1:]) - min(st[a]["scopes"][sc]["capture_pct"]["mean"] for sc in GROUP_SCOPES[1:]) for a in have]
        put("GroupCapSpanMin", num(min(w)), "difference between the highest and lowest site group mean of one stage: smallest over stages (points)")
        put("GroupCapSpanMax", num(max(w)), "the same: largest over stages (points)")
    put("DirectMedSteps", num(res["direct_transit"]["all"]["median_steps"], 0), "median direct transit (steps)")
    put("DirectMinSteps", num(res["direct_transit"]["all"]["min_steps"], 0), "shortest direct transit (steps)")
    put("DirectMaxSteps", num(res["direct_transit"]["all"]["max_steps"], 0), "longest direct transit (steps)")

    groups = [sc for sc in GROUP_SCOPES if sc != "all"]
    put("PatternCapMin", num(min(rec[m]["scopes"][sc]["capture_pct"] for m in PATTERNS for sc in groups)),
        "lowest capture rate of the spiral and the lawnmower over the four site groups (%)")
    put("PatternLateMax", num(max(rec[m]["scopes"][sc]["last24h"]["late_share_of_captures_pct"] for m in PATTERNS for sc in groups)),
        "largest share of captures in the last 24 h, spiral and lawnmower, over the four site groups (%)")
    for m in METHODS:
        v = [rec[m]["scopes"][sc]["capture_pct"] for sc in groups]
        put(f"{ROW_TAG[m]}CapMin", num(min(v)), "lowest capture rate over the four site groups (%)")
        put(f"{ROW_TAG[m]}CapMax", num(max(v)), "highest capture rate over the four site groups (%)")
        v = [x for x in (rec[m]["scopes"][sc]["median_multiple"] for sc in groups) if np.isfinite(x)] or [float("nan")]
        put(f"{ROW_TAG[m]}MedMin", pct(min(v)), "lowest median oracle time percentage over the four site groups (%)")
        put(f"{ROW_TAG[m]}MedMax", pct(max(v)), "highest median oracle time percentage over the four site groups (%)")

    def med_cell(v: float, lower: bool) -> str:
        """One form for every cell of the Time columns: mathematics, the digits in the text font of the table so that
        they match the Capture columns; a median that is a lower bound carries the relation sign in front."""
        digits = pct(v)
        if digits == "--":                    # 7 Dec 2026: no successful episode
            return "--"
        assert "$" not in digits, digits
        return "$" + ("{\\geq}\\," if lower else "") + "\\text{" + digits + "}$"

    # ---- one block per scope and row
    for sc in SCOPES:
        full = sc in GROUP_SCOPES
        S = SCOPE_TAG[sc]
        for arm in STAGE_ARMS + ["pol"] + OTHER_ARMS:
            s = st[arm]
            if not s["n"]:
                continue
            d, T = s["scopes"][sc], f"{S}{ROW_TAG[arm]}"
            c = d["capture_pct"]
            put(f"{T}Cap", num(c["mean"]), "benchmark capture rate (%), mean over seeds")
            put(f"{T}CapMin", num(c["min"]), "lowest seed"); put(f"{T}CapMax", num(c["max"]), "highest seed")
            if arm == "pol":
                put(f"{T}MissMin", num(100.0 - c["max"]), "episodes without capture (%), lowest policy")
                put(f"{T}MissMax", num(100.0 - c["min"]), "episodes without capture (%), highest policy")
            if c["lo"] is not None and arm != "pol":
                put(f"{T}CapLo", num(c["lo"]), "95 % interval, lower (t over seeds; Wilson over episodes for one seed)")
                put(f"{T}CapHi", num(c["hi"]), "95 % interval, upper")
                put(f"{T}CapCI", f"{num(c['lo'])}--{num(c['hi'])}", "95 % interval for the table")
            m = d["median_multiple"]
            put(f"{T}Med", pct(m["mean"]), "median oracle time percentage (%), mean over seeds")
            put(f"{T}MedMin", pct(m["min"]), "lowest seed"); put(f"{T}MedMax", pct(m["max"]), "highest seed")
            if arm != "pol":
                put(f"{T}MedCell", med_cell(m["mean"], d["median_is_lower_bound"]), "the same for the table; >= marks a lower bound")
            if not full:
                continue
            if arm in OTHER_ARMS:        # trained without the earlier stages: capture and time only
                put(f"{T}Mean", pct(d["mean_multiple"]["mean"]), "mean oracle time percentage (%), mean over seeds")
                continue
            mm = d["mean_multiple"]
            put(f"{T}Mean", pct(mm["mean"]), "mean oracle time percentage (%), mean over seeds")
            put(f"{T}MeanMin", pct(mm["min"]), "lowest seed"); put(f"{T}MeanMax", pct(mm["max"]), "highest seed")
            for h in (24, 48, 96):
                a = d["capture_pct_at_h"][h]
                put(f"{T}CapH{HOUR_TAG[h]}", num(a["mean"]), f"capture rate at {h} h (%), mean over seeds")
                put(f"{T}CapH{HOUR_TAG[h]}Min", num(a["min"]), "lowest seed"); put(f"{T}CapH{HOUR_TAG[h]}Max", num(a["max"]), "highest seed")
            put(f"{T}LatePts", num(d["points_after_96h"]["mean"]), "points of capture rate gained in the last 24 h, mean over seeds")
            put(f"{T}LatePtsMin", num(d["points_after_96h"]["min"]), "lowest seed"); put(f"{T}LatePtsMax", num(d["points_after_96h"]["max"]), "highest seed")
            put(f"{T}Late", try_num(d["late_share_of_captures_pct"]["mean"]), "share of captures in the last 24 h (%), mean over seeds")
            t = d["last24h_totals_over_seeds"]
            put(f"{T}RatePrev", try_num(t["per100_at_risk_24h_before"]), "captures per 100 episodes still running, hours 72 to 96, all seeds")
            put(f"{T}RateLast", try_num(t["per100_at_risk_last_24h"]), "the same in the last 24 h")
            put(f"{T}RateRatio", try_num(t["rate_ratio"]), "ratio of the two rates")
            put(f"{T}LateCount", t["late_captures"], "captures in the last 24 h, all seeds"); put(f"{T}PrevCount", t["captures_24h_before"], "captures in hours 72 to 96, all seeds")
            put(f"{T}NewPrev", try_num(d["new_squares_hours_72_to_96"]["mean"]), "failed episodes: 3 km squares first entered in hours 72 to 96, mean over seeds")
            put(f"{T}NewLast", try_num(d["new_squares_last_24h"]["mean"]), "the same in the last 24 h")
            put(f"{T}SqNinetySix", try_num(d["squares_by_96h"]["mean"], 0), "failed episodes: squares entered by 96 h, of 225")
            put(f"{T}Det", try_num(d["steps_with_detection_pct"]["mean"]), "steps with a detection (%), mean over seeds")
            put(f"{T}DetMin", try_num(d["steps_with_detection_pct"]["min"]), "lowest seed"); put(f"{T}DetMax", try_num(d["steps_with_detection_pct"]["max"]), "highest seed")
            for other, otag in (("spiral", "Spiral"), ("lawnmower", "Lawn"), ("crw", "Crw")):
                a = d[f"against_{other}"]
                put(f"{T}Below{otag}", a["n_below_holm"], f"policies with a capture rate below the {other} (exact McNemar, Holm, p < 0.05)")
                put(f"{T}Above{otag}", a["n_above_holm"], "policies above")
                put(f"{T}Level{otag}", s["n"] - a["n_below_holm"] - a["n_above_holm"], "policies not distinguished")
                put(f"{T}Faster{otag}", a["n_time_below"], f"policies with a lower time multiple than the {other} (bootstrap interval below zero)")
                put(f"{T}Slower{otag}", a["n_time_above"], "policies with a higher time multiple")
                if other in PATTERNS:
                    put(f"{T}{otag}CrossN", a["n_overtaken"], f"policies whose capture curve the {other} curve overtakes")
                    if a["overtake_hours_min"] is not None:
                        put(f"{T}{otag}CrossMin", num(a["overtake_hours_min"], 0), "earliest overtaking (h)")
                        put(f"{T}{otag}CrossMax", num(a["overtake_hours_max"], 0), "latest overtaking (h)")
                    o = a.get("overtake_of_mean_curve")
                    if o and o["hours"] is not None:
                        put(f"{T}{otag}Cross", num(o["hours"], 0), "overtaking of the mean curve over seeds (h)")
                        put(f"{T}{otag}CrossCap", num(o["capture_pct_at_step"]), "capture rate of the pattern at that time (%)")
        for m in METHODS:
            d, T = rec[m]["scopes"][sc], f"{S}{ROW_TAG[m]}"
            put(f"{T}Cap", num(d["capture_pct"]), "benchmark capture rate (%)")
            put(f"{T}CapLo", num(d["wilson_lo"]), "Wilson 95 % interval, lower"); put(f"{T}CapHi", num(d["wilson_hi"]), "upper")
            put(f"{T}CapCI", f"{num(d['wilson_lo'])}--{num(d['wilson_hi'])}", "Wilson 95 % interval for the table")
            put(f"{T}Med", pct(d["median_multiple"]), "median oracle time percentage (%)")
            put(f"{T}MedCell", med_cell(d["median_multiple"], d["median_is_lower_bound"]), "the same for the table; >= marks a lower bound")
            if not full:
                continue
            put(f"{T}Mean", pct(d["mean_multiple"]), "mean oracle time percentage (%)")
            for h in (24, 48, 96):
                put(f"{T}CapH{HOUR_TAG[h]}", num(d["capture_pct_at_h"][h]), f"capture rate at {h} h (%)")
            L = d["last24h"]
            put(f"{T}LatePts", num(L["points_after_96h"]), "points of capture rate gained in the last 24 h")
            put(f"{T}Late", try_num(L["late_share_of_captures_pct"]), "share of captures in the last 24 h (%)")
            put(f"{T}RatePrev", try_num(L["per100_at_risk_24h_before"]), "captures per 100 episodes still running, hours 72 to 96")
            put(f"{T}RateLast", try_num(L["per100_at_risk_last_24h"]), "the same in the last 24 h")
            if m in ("gradient", "lawnmower_gradient", "contact_investigation"):
                put(f"{T}Det", num(d["steps_with_detection_pct"]), "steps with a detection (%)")
            F = d["failed_episodes_squares"]
            if F:
                put(f"{T}NewPrev", num(F["new_in_hours_72_to_96"]), "failed episodes: 3 km squares first entered in hours 72 to 96")
                put(f"{T}NewLast", num(F["new_in_last_24h"]), "the same in the last 24 h")
                put(f"{T}SqNinetySix", num(F["entered_by_96h"], 0), "failed episodes: squares entered by 96 h, of 225")

    # ---- same-seed pairs of stages
    for name, blk in pairs.items():
        a, b = name.split("_vs_")
        P = f"Pair{ROW_TAG[a]}{ROW_TAG[b]}"
        put(f"{P}N", blk["n"], "same-seed pairs with both records")
        put(f"{P}NWord", words(blk["n"]), "the same, as a word")
        if not blk["n"]:
            continue
        put(f"{P}Note", "" if blk["all_final"] else " (interim)", "empty when both records of every pair are final")
        for sc in GROUP_SCOPES:
            o, T = blk["over_seeds"][sc], f"{P}{SCOPE_TAG[sc]}"
            c = o["capture_diff_points"]
            put(f"{T}Cap", signed(c["mean"]), "capture rate difference a minus b (points), mean over seeds")
            put(f"{T}CapMin", signed(c["min"]), "lowest seed"); put(f"{T}CapMax", signed(c["max"]), "highest seed")
            if c["lo"] is not None:
                put(f"{T}CapLo", signed(c["lo"]), "95 % t interval over seeds, lower"); put(f"{T}CapHi", signed(c["hi"]), "upper")
            put(f"{T}CapSig", o["n_capture_significant_holm"], "pairs with exact McNemar p < 0.05 after Holm correction")
            put(f"{T}CapSigWord", words(o["n_capture_significant_holm"]), "the same, as a word")
            put(f"{T}CapSigRaw", o["n_capture_significant_raw"], "pairs with exact McNemar p < 0.05 before correction")
            put(f"{T}PMin", pval(o["mcnemar_p_holm_min"]), "smallest Holm-corrected exact McNemar p over the pairs")
            put(f"{T}PRawMin", pval(o["mcnemar_p_min"]), "smallest uncorrected p")
            t = o["time_multiple_diff"]
            put(f"{T}Time", signed_pct(t["mean"]), "oracle time percentage difference a minus b (points), mean over seeds")
            put(f"{T}TimeMin", signed_pct(t["min"]), "lowest seed"); put(f"{T}TimeMax", signed_pct(t["max"]), "highest seed")
            if t["lo"] is not None:
                put(f"{T}TimeLo", signed_pct(t["lo"]), "95 % t interval over seeds, lower"); put(f"{T}TimeHi", signed_pct(t["hi"]), "upper")
            put(f"{T}TimeSig", o["n_time_interval_excludes_zero"], "pairs whose bootstrap interval of the time difference excludes zero")
            put(f"{T}TimeSigWord", words(o["n_time_interval_excludes_zero"]), "the same, as a word")
            if blk["n"] == 1:             # one pair: the intervals over episodes
                c1 = blk["per_seed"][blk["seeds"][0]]["scopes"][sc]
                put(f"{T}CapLo", signed(c1["newcombe_lo"]), "Newcombe 95 % interval over episodes, lower (one pair)")
                put(f"{T}CapHi", signed(c1["newcombe_hi"]), "upper")
                put(f"{T}TimeLo", signed_pct(c1["time_multiple_diff"]["lo"]), "bootstrap 95 % interval over episodes, lower (one pair)")
                put(f"{T}TimeHi", signed_pct(c1["time_multiple_diff"]["hi"]), "upper")

    # ---- Stage 4a before the end of training against the final Stage 3 policy of the same seed (flags always declared)
    part = res["s4a_part_budget"]
    flags = {"HavePartSfoura": part["n"] >= 1, "PartSfouraSeveral": part["n"] >= 2, "PartSfouraCapResolved": False, "PartSfouraTimeResolved": False}
    if part["n"]:
        per = [part["per_seed"][seed] for seed in part["seeds"]]

        def span(values, nd: int = 0) -> str:
            lo, hi = num(min(values), nd), num(max(values), nd)
            return lo if lo == hi else f"{lo} to {hi}"

        put("PartSfouraN", part["n"], "seeds with a Stage 4a record before the end of training and a final Stage 3 record")
        put("PartSfouraNWord", words(part["n"]), "the same, as a word")
        put("PartSfouraSteps", span([q["stage_steps"] / 1e6 for q in per]), "Stage 4a steps of the benchmarked checkpoints (millions)")
        put("PartSfouraBudget", span([q["budget_steps"] / 1e6 for q in per]), "step budget of Stage 4a (millions)")
        put("PartSfouraSharePct", span([q["share_of_budget_pct"] for q in per]), "steps of the checkpoints as a share of the budget (%)")
        for sc in GROUP_SCOPES:
            o, T = part["over_seeds"][sc], f"PartSfoura{SCOPE_TAG[sc]}"
            c, t = o["capture_diff_points"], o["time_multiple_diff"]
            put(f"{T}CapRate", num(o["capture_pct"]["mean"]), "benchmark capture rate of the Stage 4a checkpoints (%), mean over seeds")
            put(f"{T}CapRateSthree", num(o["stage3_capture_pct"]["mean"]), "the same for the final Stage 3 policies of those seeds (%)")
            put(f"{T}Cap", signed(c["mean"]), "capture rate difference, Stage 4a checkpoint minus final Stage 3, same seed (points), mean over seeds")
            put(f"{T}CapMin", signed(c["min"]), "lowest seed"); put(f"{T}CapMax", signed(c["max"]), "highest seed")
            put(f"{T}CapSig", o["n_capture_significant_holm"], "seeds with exact McNemar p < 0.05 after Holm correction over these pairs")
            put(f"{T}CapSigWord", words(o["n_capture_significant_holm"]), "the same, as a word")
            put(f"{T}CapSigRaw", o["n_capture_significant_raw"], "seeds with exact McNemar p < 0.05 before correction")
            put(f"{T}PMin", pval(o["mcnemar_p_holm_min"]), "smallest Holm-corrected exact McNemar p over the seeds")
            put(f"{T}PRawMin", pval(o["mcnemar_p_min"]), "smallest uncorrected p")
            put(f"{T}Time", signed_pct(t["mean"]), "oracle time percentage difference, Stage 4a checkpoint minus final Stage 3 (points), mean over seeds")
            put(f"{T}TimeMin", signed_pct(t["min"]), "lowest seed"); put(f"{T}TimeMax", signed_pct(t["max"]), "highest seed")
            put(f"{T}TimeSig", o["n_time_interval_excludes_zero"], "seeds whose bootstrap interval of the time difference excludes zero")
            put(f"{T}TimeSigWord", words(o["n_time_interval_excludes_zero"]), "the same, as a word")
            if part["n"] >= 2:
                ci_c, ci_t, how = (c["lo"], c["hi"]), (t["lo"], t["hi"]), "95 % t interval over seeds"
            else:                          # one seed: the intervals over episodes
                c1 = per[0]["scopes"][sc]
                ci_c, ci_t = (c1["newcombe_lo"], c1["newcombe_hi"]), (c1["time_multiple_diff"]["lo"], c1["time_multiple_diff"]["hi"])
                how = "95 % interval over episodes (one seed: Newcombe for capture, bootstrap for time)"
            put(f"{T}CapLo", signed(ci_c[0]), how + ", lower"); put(f"{T}CapHi", signed(ci_c[1]), "upper")
            put(f"{T}TimeLo", signed_pct(ci_t[0]), how + ", lower"); put(f"{T}TimeHi", signed_pct(ci_t[1]), "upper")
            if sc == "all":
                flags["PartSfouraCapResolved"] = bool(ci_c[0] > 0 or ci_c[1] < 0)
                flags["PartSfouraTimeResolved"] = bool(ci_t[0] > 0 or ci_t[1] < 0)

    names = [n for n, _, _ in M]
    assert len(names) == len(set(names)), [n for n in names if names.count(n) > 1][:5]
    lines = ["% Generated by experiments/paper_c/paper_bench.py; do not edit by hand.",
             "% Held-out benchmark against classical search. Records: " + ", ".join(
                 f"{st[a]['stage']} {st[a]['n_final']} final + {st[a]['n_interim']} interim" for a in STAGE_ARMS) + ".",
             "% Names: \\pb<Scope><Row><Measure>. Scope: All, Deep (ATL3, NE Pacific, Indian Ocean), Gb (Grand Banks), CelNwa (Celtic Sea,",
             "% North-west Australia), NsPgYs (North Sea, Persian Gulf, Yellow Sea), or one site (Atl, Nep, Ind, Cel, Nwa, Ns, Ys, Pg).",
             "% Row: Stwo, Sthree, Sfoura, Sfourb (mean over seeds), Pol (all of these policies), Stwod, Sthreed (trained without the earlier stages), Spiral, Lawn, Square, Grad, LawnGrad, LawnSquare,",
             "% Crw (correlated random walk), RandLegs, RandHead. Oracle time percentage: 100 times the time to capture over the direct-transit time, failures at the limit."]
    for name, body, comment in M:
        lines.append(f"\\newcommand{{\\pb{name}}}{{{body}\\xspace}}" + (f"  % {comment}" if comment else ""))
    lines.append("% Flags of the Stage 4a records before the end of training: HavePartSfoura = at least one seed; PartSfouraSeveral = two or more")
    lines.append("% (mean with a t interval over seeds); ...CapResolved, ...TimeResolved = the interval over all nine sites excludes zero.")
    for name, value in flags.items():
        lines.append(f"\\newif\\ifpb{name}\\pb{name}{'true' if value else 'false'}")
    tmp = MACROS.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(MACROS)
    return len(M)


# ------------------------------------------------------------------------------------------------ the shaded table
TABLE = PAPER / "figures" / "generated" / "paper_bench_table.tex"
TABLE_ROWS = [("Multi-site policies (trained at all nine sites)", [("s2", "Stage~2"), ("s3", "Stage~3"), ("s4a", "Stage~4A"),
                                                                   ("s4b", "Stage~4B")]),
              ("Search patterns", [("spiral", "Spiral"), ("lawnmower", "Lawnmower")]),   # 1 Dec 2026: the start-centred square dropped (its datum is never near the source)
              ("Sonar-guided rules", [("contact_investigation", "Expanding square on contact"), ("lawnmower_gradient", "Lawnmower-to-gradient"),
                                      ("gradient", "Gradient climb")]),
              ("Baseline", [("crw", "Correlated random walk")])]
SHADE_RGB = (0.80, 0.89, 0.96)        # light blue; black digits on it keep a contrast ratio above 15


def write_table(res: dict) -> dict:
    """tab:benchmark as a file, 24 Nov 2026.

    The cells are the macros of numbers_paper_bench.tex, exactly as in the hand-written table of main.tex, so the file
    shows the same numbers. In each site group the highest capture rate and the lowest median time multiple over all
    eleven rows are shaded. Values are compared as printed (one decimal), so a tie shades every tied cell. A median that
    is only a lower bound (>=, failed episodes at or below the median) is never shaded as the lowest. Returns what was
    shaded, for the report.
    """
    st, rec = res["stages"], res["records"]
    groups = [sc for sc in GROUP_SCOPES if sc != "all"]

    def values(key: str, sc: str) -> tuple[float, float, bool] | None:
        if key in STAGE_ARMS:
            if not st[key]["n"]:
                return None
            d = st[key]["scopes"][sc]
            t = pct(d["median_multiple"]["mean"])
            return float(num(d["capture_pct"]["mean"])), (float(t) if t != "--" else math.inf), bool(d["median_is_lower_bound"])
        d = rec[key]["scopes"][sc]
        t = pct(d["median_multiple"])
        return float(num(d["capture_pct"])), (float(t) if t != "--" else math.inf), bool(d["median_is_lower_bound"])

    keys = [k for _, rows in TABLE_ROWS for k, _ in rows]
    best = {}
    for sc in GROUP_SCOPES:       # 6 Dec 2026: "all" too, for the All-sites columns of write_table_proposal; this table prints the four groups only
        v = {k: values(k, sc) for k in keys}
        v = {k: x for k, x in v.items() if x is not None}
        cap_max = max(x[0] for x in v.values())
        med_min = min(x[1] for x in v.values() if not x[2])
        best[sc] = {"capture": [k for k, x in v.items() if x[0] == cap_max], "capture_value": cap_max,
                    "time": [k for k, x in v.items() if x[1] == med_min and not x[2]], "time_value": med_min}
    r, g, b = SHADE_RGB
    L = ["% generated by experiments/paper_c/paper_bench.py (write_table); do not edit. Cells: the macros of numbers_paper_bench.tex.",
         "\\begin{table*}[!t]", "\\centering",
         "\\caption{Held-out benchmark by site group (\\pbDeepEpisodes, \\pbGbEpisodes, \\pbCelNwaEpisodes and \\pbNsPgYsEpisodes episodes per policy or method in the four groups).",
         "  Capture: benchmark capture rate (\\%) with 95\\,\\% interval ($t$ interval over seeds for multi-seed rows; Wilson interval over episodes otherwise).",
         "  $P_{\\mathrm{o}}$: median oracle time percentage from~(\\ref{eq:multiple}), with episodes without capture censored at 120~h ($\\geq$: lower bound).",
         "  Shaded: the highest capture and the lowest oracle time percentage in each site group.",
         "  \\pbInterimNote}",
         "\\label{tab:benchmark}",
         f"\\definecolor{{pbBest}}{{rgb}}{{{r:.2f},{g:.2f},{b:.2f}}}",
         "\\footnotesize\\setlength{\\tabcolsep}{3pt}",          # 25 Nov 2026: natural size, no shrinking
         "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{1.22in} rr rr rr rr@{}}",
         "\\toprule",
         " & \\multicolumn{2}{c}{\\textbf{ATL3, NE Pacific,}} & \\multicolumn{2}{c}{\\textbf{Grand Banks}} & \\multicolumn{2}{c}{\\textbf{Celtic Sea,}} & \\multicolumn{2}{c}{\\textbf{North Sea, Persian Gulf,}} \\\\",
         " & \\multicolumn{2}{c}{\\textbf{Indian Ocean}} & & & \\multicolumn{2}{c}{\\textbf{North-west Australia}} & \\multicolumn{2}{c}{\\textbf{Yellow Sea}} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
         "\\textbf{Method} & Capture (\\%) & $P_{\\mathrm{o}}$ (\\%) & Capture (\\%) & $P_{\\mathrm{o}}$ (\\%) & Capture (\\%) & $P_{\\mathrm{o}}$ (\\%) & Capture (\\%) & $P_{\\mathrm{o}}$ (\\%) \\\\"]
    for head, rows in TABLE_ROWS:
        L += ["\\midrule", f"\\multicolumn{{9}}{{l}}{{\\emph{{{head}}}}} \\\\"]
        for k, name in rows:
            if k in STAGE_ARMS and not st[k]["n"]:
                continue
            T = ROW_TAG[k]
            label = f"{name} (\\pb{T}SeedNote)" if k in STAGE_ARMS else name
            cells = [label]
            for sc in groups:
                S = SCOPE_TAG[sc]
                cap = f"\\pb{S}{T}Cap (\\pb{S}{T}CapCI)"
                med = f"\\pb{S}{T}MedCell"
                cells.append(("\\cellcolor{pbBest}" if k in best[sc]["capture"] else "") + cap)
                cells.append(("\\cellcolor{pbBest}" if k in best[sc]["time"] else "") + med)
            L.append(" & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(L) + "\n")
    return best


TABLE_PROPOSAL = PAPER / "figures" / "generated" / "paper_bench_table_proposal.tex"
# The rows, cells and shading are those of write_table; only the words and the layout differ. 6 Dec 2026: the policy
# rows name the training path (cur5_common.path_label, put in by write_table_proposal; the names below are only keys of
# the stages), an All-sites column pair is added for the cross-check with Fig. "computebench", and the caption says that
# lower P_o is faster and how unsuccessful episodes enter. The words of the table as it stood in the manuscript on 6 Dec
# ("success", "site", "normalised search time") are kept.
TABLE_ROWS_PROPOSAL = [("Multi-site policies ({n} seeds)", [("s2", "Stage~2"), ("s3", "Stage~3"), ("s4a", "Stage~4A"), ("s4b", "Stage~4B")]),
                       ("Systematic search patterns", [("spiral", "Spiral"), ("lawnmower", "Lawnmower")]),
                       ("Sonar-guided rules", [("contact_investigation", "Expanding square after detection"),
                                               ("lawnmower_gradient", "Lawnmower to gradient"), ("gradient", "Gradient climb")]),
                       ("Baseline", [("crw", "Correlated random walk")])]


def write_table_proposal(res: dict, best: dict) -> None:
    """tab:benchmark for main_proposal.tex: the cells and shading of write_table (best), the words of the proposal.

    6 Dec 2026: columns are the four site groups and then all nine sites ("all": the 900 episodes pooled, per seed, then
    the mean over seeds for the policies; the same definition as the group columns and as the all-site markers of
    Fig. "computebench", which draws the per-seed values). The cells are the existing macros \\pbAll<row>Cap and
    \\pbAll<row>MedCell; best (write_table) holds the shading of "all" too. Policy rows: the training path."""
    import sys as _sys
    _sys.path.insert(0, str(HERE / "figures"))
    from cur5_common import path_label            # one naming of the training paths for every figure and table
    path_arm = {"s2": "S2", "s3": "S3", "s4a": "S4a", "s4b": "S4b"}
    st, rec = res["stages"], res["records"]
    groups = [sc for sc in GROUP_SCOPES if sc != "all"] + ["all"]        # the All-sites pair last
    assert all(sc in best for sc in groups), "write_table gave no shading for a column"
    ncol = 1 + 2 * len(groups)
    seeds = {st[k]["n"] for _, rows in TABLE_ROWS_PROPOSAL for k, _ in rows if k in STAGE_ARMS and st[k]["n"]}
    assert len(seeds) == 1, f"the stages have different seed counts {seeds}: the heading names one"

    def cap_shade(k: str, sc: str) -> str:
        val = st[k]["scopes"][sc]["capture_pct"]["mean"] if k in STAGE_ARMS else rec[k]["scopes"][sc]["capture_pct"]
        t = max(0.0, min(1.0, float(val) / 100.0))
        return f"\\cellcolor[rgb]{{{1.0 - 0.30 * t:.3f},{1.0 - 0.16 * t:.3f},{1.0 - 0.04 * t:.3f}}}"

    L = ["% generated by experiments/paper_c/paper_bench.py (write_table_proposal); do not edit. Cells: the macros of numbers_paper_bench.tex.",
         "\\begin{table*}[!t]", "\\centering",
         "\\caption{Benchmark performance on unseen dates by acoustic regime and across all \\pbEpisodes{} episodes of the nine sites (Stage~3B range-dependent forecast-error conditions, \\dvCaptureKm~km capture radius, \\dvBatteryH~h battery).",
         "  Wilson 95\\,\\% half-widths on success rate are at most \\pjResBench\\,\\% over all sites, \\pjResGroup\\,\\% in three-site regimes, \\pjResTwo\\,\\% on gravel shelves and \\pjResSite\\,\\% on the sand shelf.",
         "  Normalised search time $P_{\\mathrm{o}}$~(\\ref{eq:multiple}) is the median search time as a percentage of direct transit time across successful episodes only, where lower values indicate faster search.",
         "  Multi-site policy rows average across five random seeds.",
         "  Success columns are shaded by success rate (0 to 100\\,\\%, darker for higher values), and bold entries mark the highest success rate and lowest $P_{\\mathrm{o}}$ in each column.}",
         "\\label{tab:benchmark}",
         "\\footnotesize\\setlength{\\tabcolsep}{5pt}",          # 6 Dec 2026: with the All-sites pair the table is 6.5 in of the 7.14 in text width (test build)
         "\\begin{tabular}{@{}l " + " ".join(["rr"] * len(groups)) + "@{}}",
         "\\toprule",
         " & \\multicolumn{2}{c}{\\textbf{Deep water}} & \\multicolumn{2}{c}{\\textbf{Sand shelf}} & \\multicolumn{2}{c}{\\textbf{Gravel shelves}} & \\multicolumn{2}{c}{\\textbf{Shallow seas}} & \\multicolumn{2}{c}{\\textbf{All sites}} \\\\",
         " & \\multicolumn{2}{c}{(3 sites)} & \\multicolumn{2}{c}{(Grand Banks)} & \\multicolumn{2}{c}{(2 sites)} & \\multicolumn{2}{c}{(3 sites)} & \\multicolumn{2}{c}{(9 sites)} \\\\",
         "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(groups))),
         "\\textbf{Method}" + " & Success & $P_{\\mathrm{o}}$" * len(groups) + " \\\\",
         " " + " & (\\%) & (\\%)" * len(groups) + " \\\\"]
    for head, rows in TABLE_ROWS_PROPOSAL:
        L += ["\\midrule", f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\emph{{{head.format(n=next(iter(seeds)))}}}}} \\\\"]
        for k, name in rows:
            if k in STAGE_ARMS and not st[k]["n"]:
                continue
            T = ROW_TAG[k]
            cells = [path_label(path_arm[k], tex=True) if k in path_arm else name]
            for sc in groups:
                S = SCOPE_TAG[sc]
                cap_tex = f"\\textbf{{\\pb{S}{T}Cap}}" if k in best[sc]["capture"] else f"\\pb{S}{T}Cap"
                med_tex = f"{{\\boldmath\\textbf{{\\pb{S}{T}MedCell}}}}" if k in best[sc]["time"] else f"\\pb{S}{T}MedCell"
                cells.append(cap_shade(k, sc) + cap_tex)
                cells.append(med_tex)
            L.append(" & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    TABLE_PROPOSAL.write_text("\n".join(L) + "\n")


def main() -> int:
    import sys
    if "--table-only" in sys.argv:            # 24 Nov 2026: the shaded table from the stored analysis, nothing re-analysed
        res_ = json.loads(OUT_JSON.read_text())
        best = write_table(res_)
        write_table_proposal(res_, best)
        print("wrote", TABLE_PROPOSAL)
        for sc, b in best.items():
            print(f"  {sc:12s} highest capture {b['capture_value']:.1f} %: {', '.join(b['capture'])}; lowest median oracle time percentage {b['time_value']:.0f} %: {', '.join(b['time'])}")
        print("wrote", TABLE)
        return 0
    if "--macros-from-json" in sys.argv:      # 25 Nov 2026: macros and table from the stored analysis, nothing re-analysed
        def fix(o):                           # JSON turned the integer keys (hours, seeds) into strings
            if isinstance(o, dict):
                return {(int(k) if isinstance(k, str) and k.isdigit() else k): fix(v) for k, v in o.items()}
            return [fix(v) for v in o] if isinstance(o, list) else o
        res = fix(json.loads(OUT_JSON.read_text()))
        n = write_macros(res)
        write_table_proposal(res, write_table(res))
        print(f"wrote {MACROS} ({n} macros) and {TABLE} from {OUT_JSON}")
        return 0
    t0 = time.time()
    res = analyse()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(OUT_JSON)
    n = write_macros(res)
    write_table_proposal(res, write_table(res))
    defined = set(re.findall(r"\\newcommand\{\\(pb[A-Za-z]+)\}", MACROS.read_text()))
    for name in ("res_benchmark.tex", "meth_measures.tex"):          # the text of this topic uses defined macros only
        f = PAPER / "sections_new" / name
        if f.exists():
            used = set(re.findall(r"\\(pb[A-Za-z]+)", f.read_text()))
            for u in sorted(used - defined):
                print(f"  MISSING MACRO in sections_new/{name}: \\{u} (no record gives this value)")
    st = res["stages"]
    print("records:", ", ".join(f"{st[a]['stage']} {st[a]['n_final']} final + {st[a]['n_interim']} interim" for a in STAGE_ARMS))
    for sc in GROUP_SCOPES:
        row = [f"{sc:12s}"]
        for arm in STAGE_ARMS:
            if st[arm]["n"]:
                d = st[arm]["scopes"][sc]
                row.append(f"{st[arm]['stage']} {d['capture_pct']['mean']:5.1f} % x{d['median_multiple']['mean']:4.1f}")
        for m in ("spiral", "lawnmower", "crw"):
            d = res["records"][m]["scopes"][sc]
            row.append(f"{m} {d['capture_pct']:5.1f} % x{d['median_multiple']:4.1f}")
        print("  " + " | ".join(row))
    part = res["s4a_part_budget"]
    print(f"  Stage 4a before the end of training: {part['n']} seed(s) {part['seeds']}" + ("" if part["n"] else " (no complete record with its provenance)"))
    for line in part["skipped"]:
        print(f"    left out: {line}")
    for seed in part["seeds"]:
        q = part["per_seed"][seed]
        c = q["scopes"]["all"]
        print(f"    seed {seed}: {q['a_label']} ({q['stage_steps'] / 1e6:.0f} of {q['budget_steps'] / 1e6:.0f} M steps) minus {q['b_label']}: capture "
              f"{c['capture_diff_points']:+.1f} points [{c['newcombe_lo']:+.1f}, {c['newcombe_hi']:+.1f}], McNemar p {c['mcnemar_p']:.3f} (Holm {c['mcnemar_p_holm']:.3f}); "
              f"time multiple {c['time_multiple_diff']['mean']:+.2f} [{c['time_multiple_diff']['lo']:+.2f}, {c['time_multiple_diff']['hi']:+.2f}]")
    if part["n"] >= 2:
        c, t = part["over_seeds"]["all"]["capture_diff_points"], part["over_seeds"]["all"]["time_multiple_diff"]
        print(f"    mean over {part['n']} seeds: capture {c['mean']:+.1f} points [{c['lo']:+.1f}, {c['hi']:+.1f}]; time multiple {t['mean']:+.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}] (95 % t interval)")
    for kind, head in (("text", "statements of sections_new/res_benchmark.tex"), ("plan", "statements of the revision plan, items 2 and 3")):
        print(f"  {head}:")
        for c in res["claim_checks"]:
            if c["kind"] == kind:
                print(("    holds  " if c["holds"] else "    FAILS  ") + c["claim"] + (" :: " + c["detail"] if c["detail"] else ""))
    bad = [c for c in res["claim_checks"] if not c["holds"] and c["kind"] == "text"]
    print(f"wrote {OUT_JSON} and {MACROS} ({n} macros) in {time.time() - t0:.0f} s; "
          f"{len(bad)} statement(s) of the text do not hold" + (": CHANGE THE SENTENCES" if bad else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
