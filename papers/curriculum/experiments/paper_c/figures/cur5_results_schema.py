"""Data contract of the multi-stage curriculum results (cur5), and a SYNTHETIC stand-in for laying out the paper.

REAL DATA   experiments/paper_c/output/cur5_results.json, written by the aggregation script (not this module) from the
            cur5 runs on the cluster (training curves) and the benchmark evaluations. fig_cur5_results.py, fig_cur5_mismatch.py
            and make_cur5_table.py read it through ``load_results(mock=False)``.
MOCK DATA   ``mock_results()`` returns the same structure filled with INVENTED numbers whose shapes follow
            MOCK_ASSUMPTIONS (5 Nov 2026, before any cur5 run finished). They exist only so that the figure and table
            layout can be settled before the training ends; they are not results, estimates or predictions. A mock
            dict carries "mock": true, "_WARNING" and "_mock_assumptions"; ``load_results(mock=False)`` refuses a file
            that carries any of them, and every figure drawn from mock data is watermarked.
            ``python cur5_results_schema.py --dump`` writes output/cur5_results_mock.json for inspection.

Schema "cur5_results/1" (JSON; every mapping key is a string, seeds included; steps are environment steps)
------------------------------------------------------------------------------------------------------------
{
 "schema": "cur5_results/1",
 "mock": false,                      # true only in mock data
 "created": "<ISO 8601 time>",       # when the aggregation ran
 "source": "<free text>",            # aggregation script and the run roots / evaluation files it read
 "seeds": ["42", "43", "44", "45", "46"],
 "episode": {"max_steps": 865,       # battery limit; a failed episode counts at 865 steps in every time measure
             "step_seconds": 500, "capture_radius_m": 3000.0},
 "evaluation": {                     # training-time evaluations on the stage's own gate sets
   "episodes": 100, "sets": ["A", "B"],                       # deterministic; the sets alternate
   "interval_steps": {"sph": 500000, "ri1": 2000000, "ri9": 2000000, "rd": 1000000},
   "promotion": {"wilson_lcb_min": 0.70, "consecutive": 2}},  # Wilson 95 % lower bound; 79/100 twice
 "cost_model": {"seconds_per_step": {"sph": 1/2300, "ri1": 1/1650, "ri9": 1/1950, "rd": 1/100},
                "note": "<how the rates were measured>"},     # wall-clock per environment step of one run (seed)
 "sites": {"<site>": {"name": "ATL3", "regime": "deep"}, ...}, # the nine benchmark sites, SITES below
 "arms": {                           # every training arm, ARMS below
   "<arm>": {
     "setting": "sph" | "ri1" | "ri9" | "rd",
     "parent": "<arm>" | null,        # the arm whose checkpoint this one continues; null = from scratch
     "handover": "promotion" | "end" | null,   # which checkpoint of the parent: its promotion or its last step
     "seeds": {
       "<seed>": {
         "start_step": int,           # cumulative steps of the route at this arm's start: the parent's handover step
                                      # (its promotion_step or end_step for the same seed), 0 from scratch
         "end_step": int,             # cumulative steps at this arm's last step
         "end_reason": "promotion" | "plateau" | "cap",
         "promotion_step": int | null,# cumulative step of the second of two consecutive evaluations that meet the
                                      # promotion rule; null if never met (or not applicable, ARMS[...]["promotion"])
         "curve": [[step, success, set], ...]   # every evaluation in step order; step cumulative (start_step + own
                                                # steps, earlier stages included), success = captures / episodes,
                                                # set "A" or "B"
       }, ...}}, ...},
 "benchmark": {                      # frozen benchmark: RD propagation, 100 held-out episodes per site
   "episodes": {"<site>": {"n": 100, "start_range_m": [r0, ...]}},
                                      # the episodes are identical for every policy, seed, condition and pattern:
                                      # index i is the same start and source everywhere; r0 = 3-D start-source range
   "policies": {"<policy>": {"<seed>": {"<site>": {"estimate": CELL, "true": CELL}}}},
                                      # every final policy (POLICIES); "estimate": the forecast-error estimate is
                                      # observed (main benchmark); "true": the true profile is observed (secondary)
   "patterns": {"<pattern>": {"name": "Lawnmower", "sites": {"<site>": CELL}}}
                                      # classical patterns (PATTERNS), flown once on the same episodes; they do not
                                      # observe the profile, so one cell serves both conditions
 }
}
CELL = {"n": 100, "captures": int,
        "success": [0 | 1, ...],      # per episode, in benchmark episode order
        "length":  [int, ...]}        # per episode, steps (500 s each) to capture or to the end of the episode

Derived measures (cur5_common.py): success = captures / n; time to capture of an episode = length if captured, else
max_steps; captures within 200 steps; cumulative share captured against elapsed steps. Seeds are the unit of analysis:
interquartile mean (IQM) over seeds with stratified bootstrap 95 % intervals. Wall-clock cost of a route = every
step of the route (earlier stages up to the hand-over checkpoints included) x the seconds per step of its setting.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER_C = HERE.parent
REAL_PATH = PAPER_C / "output" / "cur5_results.json"
MOCK_DUMP_PATH = PAPER_C / "output" / "cur5_results_mock.json"
SCHEMA = "cur5_results/1"
MOCK_WARNING = "ILLUSTRATIVE SYNTHETIC DATA — NOT RESULTS"
MOCK_SEED = 20261105

SEEDS = ("42", "43", "44", "45", "46")
MAX_STEPS = 865
STEP_SECONDS = 500
CAPTURE_RADIUS_M = 3000.0
EVAL_EPISODES = 100
EVAL_INTERVAL = {"sph": 500_000, "ri1": 2_000_000, "ri9": 2_000_000, "rd": 1_000_000}
WILSON_LCB_MIN = 0.70
CONSECUTIVE = 2
SECONDS_PER_STEP = {"sph": 1 / 2300, "ri1": 1 / 1650, "ri9": 1 / 1950, "rd": 1 / 100}
SETTING_NAME = {"sph": "Spherical", "ri1": "Range-independent, ATL3", "ri9": "Range-independent, nine sites",
                "rd": "Range-dependent, nine sites"}

#: the nine benchmark sites in display order (deep, shelf, shallow), as sites.NINE_SITES and the site table; "short" is the
#: label a figure shows (5 Nov 2026: the full name, never an abbreviation)
SITES = {
    "atl3": {"name": "ATL3", "short": "ATL3", "regime": "deep"},
    "ne_pacific": {"name": "North-east Pacific", "short": "North-east Pacific", "regime": "deep"},
    "indian_ocean": {"name": "Central Indian Ocean", "short": "Central Indian Ocean", "regime": "deep"},
    "celtic_sea": {"name": "Celtic Sea", "short": "Celtic Sea", "regime": "shelf"},
    "grand_banks": {"name": "Grand Banks", "short": "Grand Banks", "regime": "shelf"},
    "nw_australia": {"name": "North-west Australia", "short": "North-west Australia", "regime": "shelf"},
    "north_sea": {"name": "Southern North Sea", "short": "Southern North Sea", "regime": "shallow"},
    "yellow_sea": {"name": "Yellow Sea", "short": "Yellow Sea", "regime": "shallow"},
    "persian_gulf": {"name": "Persian Gulf", "short": "Persian Gulf", "regime": "shallow"},
}
REGIMES = ("deep", "shelf", "shallow")
REGIME_SITES = {r: tuple(s for s, v in SITES.items() if v["regime"] == r) for r in REGIMES}
#: sites where the profile can change detection (main text, Section VI): a design property, not a result
PROFILE_SENSITIVE = ("atl3", "ne_pacific", "indian_ocean", "grand_banks")

#: training arms: setting, parent arm and its hand-over checkpoint, whether the promotion rule applies, and
#: whether the arm's last checkpoint is a final policy scored on the benchmark (main text, Fig. 1)
ARMS = {
    "S0": {"setting": "sph", "parent": None, "handover": None, "promotion": True, "final": False,
           "desc": "Stage 0, spherical pretraining, to its promotion threshold"},
    "S1": {"setting": "ri1", "parent": "S0", "handover": "promotion", "promotion": True, "final": False,
           "desc": "Stage 1, single-site flat PE at ATL3 (RI), to its threshold"},
    "S1d": {"setting": "ri1", "parent": None, "handover": None, "promotion": True, "final": False,
            "desc": "Stage 1 from scratch, to its threshold"},
    "S2": {"setting": "ri9", "parent": "S1", "handover": "promotion", "promotion": True, "final": True,
           "desc": "Stage 2, multi-site flat PE (RI), past its threshold to the plateau"},
    "S2d": {"setting": "ri9", "parent": None, "handover": None, "promotion": True, "final": True,
            "desc": "Stage 2 from scratch, to the plateau"},
    "S3": {"setting": "rd", "parent": "S2", "handover": "promotion", "promotion": True, "final": True,
           "desc": "Stage 3, multi-site bathymetric PE (RD), from S2's threshold checkpoint, to the plateau or cap"},
    "S3f2d": {"setting": "rd", "parent": "S2d", "handover": "promotion", "promotion": True, "final": True,
              "desc": "Stage 3 from S2d's threshold checkpoint"},
    "S3d": {"setting": "rd", "parent": None, "handover": None, "promotion": True, "final": True,
            "desc": "Stage 3 from scratch: the Single-Stage Baseline"},
    "S4a": {"setting": "rd", "parent": "S3", "handover": "end", "promotion": False, "final": True,
            "desc": "Stage 4a, forecast-mismatch PE (RD), from S3's threshold checkpoint"},
    "S4b": {"setting": "ri9", "parent": "S2", "handover": "end", "promotion": False, "final": True,
            "desc": "Stage 4b, forecast-mismatch PE (RI), from S2's threshold checkpoint"},
}
POLICIES = tuple(a for a, v in ARMS.items() if v["final"])          # S2 S2d S3 S3f2d S3d S4a S4b
CONDITIONS = ("estimate", "true")
#: classical patterns, ids as in output/baselines_numbers.json
PATTERNS = {"lawnmower": "Lawnmower", "spiral": "Spiral", "expanding_square": "Expanding square",
            "lawnmower_gradient": "Lawnmower, then gradient climb"}

# ======================================================================================================== mock
#: Every synthetic assumption behind mock_results(). The numbers are invented to look plausible; none is a result.
MOCK_ASSUMPTIONS = {
    "status": MOCK_WARNING + ": every number below is invented (5 Nov 2026) so that the figures and the table can be "
              "laid out before the cur5 training ends; the shapes follow the brief, not any run.",
    "rng": f"numpy default_rng, one stream per component seeded by SeedSequence([{MOCK_SEED}, crc32(component)])",
    "evaluations": "binomial(100, p(t)) captures at every evaluation, p(t) the latent curve below; sets alternate "
                   "A, B, A, ... from each arm's first evaluation; no evaluation at an arm's step 0",
    "promotion": "the real rule applied to the mock evaluations: Wilson 95 % lower bound >= 0.70 (79/100) at two "
                 "consecutive evaluations",
    "plateau": "S2, S2d, S4a, S4b stop at the first evaluation k >= 20 whose best success is >= 5 evaluations old "
               "(S2 and S2d only after promotion); the Range-dependent arms S3, S3f2d, S3d run to the 30M-step cap",
    "curves": {
        "S0": "logistic 0.03 -> 0.90 (width 4M steps), p = 0.84 at a target drawn uniformly in 27-41M steps",
        "S1": "0.35 + 0.57 (1 - exp(-t/tau)), p = 0.85 at a target drawn in 8.5-13.5M own steps",
        "S1d": "logistic 0.02 -> 0.92 (width 2.2M), p = 0.85 at a target drawn in 13-19M steps",
        "S2": "0.50 + 0.40 (1 - exp(-t/tau)) (plateau 0.90), p = 0.85 at a target drawn in 13-27M own steps",
        "S2d": "logistic 0.02 -> 0.88 (width 4.5M), p = 0.83 at a target drawn in 24-46M steps",
        "S3": "a + 0.22 (1 - exp(-t/12M)), a = 0.60 + N(0, 0.015): about 0.60 at its start, 0.80 at 30M",
        "S3f2d": "a + 0.22 (1 - exp(-t/13M)), a = 0.58 + N(0, 0.015)",
        "S3d": "0.02 + b (1 - exp(-(t/14M)^1.6)), b = 0.50 + N(0, 0.03): about 0.5 at 30M",
        "S4a": "S3's final latent p - 0.02, rising by 0.02 with time constant 6M (stays near S3's level)",
        "S4b": "S2's final latent p - 0.02, rising by 0.02 with time constant 10M (stays near S2's level)",
    },
    "benchmark_success_estimate_observed": {
        "S2": {"deep": 0.89, "shelf": 0.65, "shallow": 0.35}, "S2d": {"deep": 0.87, "shelf": 0.64, "shallow": 0.34},
        "S3": {"deep": 0.92, "shelf": 0.90, "shallow": 0.50}, "S3f2d": {"deep": 0.91, "shelf": 0.89, "shallow": 0.49},
        "S3d": {"deep": 0.62, "shelf": 0.55, "shallow": 0.33}, "S4a": {"deep": 0.92, "shelf": 0.90, "shallow": 0.50},
        "S4b": {"deep": 0.90, "shelf": 0.66, "shallow": 0.36},
        "_note": "regime level of the latent success with the estimate observed; deep for S2, S2d and S4b and every "
                 "value for S3d are assumptions beyond the brief",
    },
    "site_offsets": {"atl3": 0.01, "ne_pacific": 0.02, "indian_ocean": -0.03, "celtic_sea": 0.03, "grand_banks": -0.04,
                     "nw_australia": 0.01, "north_sea": 0.05, "yellow_sea": 0.02, "persian_gulf": -0.07},
    "seed_spread": "per policy and seed N(0, 0.025) shared by its nine sites, plus N(0, 0.015) per site",
    "mismatch_effect_points": "estimate minus true observed, in points: at the deep sites U(-6, -2) per site for the "
                              "policies trained without mismatch (S2, S2d, S3, S3f2d, S3d), N(0, 0.7) for S4a and S4b; "
                              "N(0, 0.7) for every policy at the shelf and shallow sites (Grand Banks included); "
                              "plus N(0, 1) per seed",
    "episode_pairing": "an episode's outcome is a latent quantile Phi(0.55 z + 0.835 e), z its difficulty (start range "
                       "and noise), e per policy and seed; the estimate condition re-uses e with correlation 0.96, so the "
                       "two conditions differ in a few per cent of the episodes",
    "time_to_capture": "a captured episode takes the straight run ceil((r0 - 3 km) / 0.5 km) steps plus a detour "
                       "m exp(0.6 N(0,1)) (0.7 + 0.6 q), q its latent quantile, capped at 864 steps; m (steps): "
                       "S3, S3f2d, S4a 70 / 100 / 300 (deep / shelf / shallow); S2, S2d, S4b 80 / 140 / 320; "
                       "S3d 160 / 220 / 360. Failures last 865 steps",
    "patterns": {
        "lawnmower": "success 1.0 everywhere; straight run + 720 U(0, 1) steps (median about 400)",
        "spiral": "success 1.0 everywhere; straight run + 700 Beta(1.5, 1.5) steps (median about 400)",
        "expanding_square": "success 0.97; straight run + 760 Beta(1.4, 1.3) steps, capped at 864",
        "lawnmower_gradient": "success 0.98 at deep and shelf sites (straight run + 90 exp(0.5 N) steps), 1.0 at "
                              "shallow sites (lawnmower times); an assumption beyond the brief",
    },
    "episodes": "one set of 100 start ranges for all nine sites: source and start uniform in a 1-43 km square, "
                "kept if 11 km <= r0 <= 42 km (the range of the earlier held-out benchmark)",
    "cost": "the real cost model (seconds per step of each setting) applied to the mock step counts",
}


def _rng(component: str) -> np.random.Generator:
    """An independent, reproducible stream per mock component, so adding a component changes no other."""
    return np.random.default_rng(np.random.SeedSequence([MOCK_SEED, zlib.crc32(component.encode())]))


def wilson_lcb(k: int, n: int, z: float = 1.959963984540054) -> float:
    """Wilson 95 % lower bound on k successes in n trials (79/100 is the smallest count with a bound >= 0.70)."""
    if n <= 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d


def _logistic_through(p_lo: float, p_hi: float, t_at: float, p_at: float, width: float):
    """A logistic curve from p_lo to p_hi that passes through p_at at t_at."""
    s = (p_at - p_lo) / (p_hi - p_lo)
    t_mid = t_at - width * math.log(s / (1 - s))
    return lambda t: p_lo + (p_hi - p_lo) / (1 + math.exp(-(t - t_mid) / width))


def _simulate_arm(rng, setting: str, start: int, p_of_t, stop: str, cap_own: int, promotion: bool) -> dict:
    """Mock evaluations of one arm and seed until promotion, plateau or cap (MOCK_ASSUMPTIONS 'promotion', 'plateau')."""
    interval = EVAL_INTERVAL[setting]
    curve, passes, promo, best, best_k = [], 0, None, -1.0, 0
    k = 0
    while True:
        k += 1
        own = k * interval
        caps = int(rng.binomial(EVAL_EPISODES, min(max(p_of_t(own), 0.0), 1.0)))
        s = caps / EVAL_EPISODES
        curve.append([start + own, s, "A" if k % 2 else "B"])
        passes = passes + 1 if wilson_lcb(caps, EVAL_EPISODES) >= WILSON_LCB_MIN else 0
        if promotion and promo is None and passes >= CONSECUTIVE:
            promo = start + own
        if s > best:
            best, best_k = s, k
        reason = None
        if stop == "promotion" and promo is not None:
            reason = "promotion"
        elif stop == "plateau" and k >= 20 and k - best_k >= 5 and (promo is not None or not promotion):
            reason = "plateau"
        elif own + interval > cap_own:
            reason = "cap"
        if reason:
            return {"start_step": start, "end_step": start + own, "end_reason": reason, "promotion_step": promo,
                    "curve": curve}


def _mock_arms() -> dict:
    M = 1_000_000
    arms = {a: {"setting": v["setting"], "parent": v["parent"], "handover": v["handover"], "seeds": {}} for a, v in ARMS.items()}
    latent_end = {}   # arm -> latent p at its end for the current seed (S4a and S4b continue from the end)
    for seed in SEEDS:
        def sim(arm, start, p, stop, cap):
            r = _simulate_arm(_rng(f"curve/{arm}/{seed}"), ARMS[arm]["setting"], start, p, stop, cap, ARMS[arm]["promotion"])
            arms[arm]["seeds"][seed] = r
            latent_end[arm] = p(r["end_step"] - start)
            return r

        g = _rng(f"params/{seed}")
        s0 = sim("S0", 0, _logistic_through(0.03, 0.90, g.uniform(27, 41) * M, 0.84, 4 * M), "promotion", 150 * M)
        tau1 = g.uniform(8.5, 13.5) * M / math.log(0.57 / 0.07)
        s1 = sim("S1", s0["end_step"], lambda t, tau=tau1: 0.35 + 0.57 * (1 - math.exp(-t / tau)), "promotion", 100 * M)
        sim("S1d", 0, _logistic_through(0.02, 0.92, g.uniform(13, 19) * M, 0.85, 2.2 * M), "promotion", 100 * M)
        tau2 = g.uniform(13, 27) * M / math.log(0.40 / 0.05)
        s2 = sim("S2", s1["end_step"], lambda t, tau=tau2: 0.50 + 0.40 * (1 - math.exp(-t / tau)), "plateau", 200 * M)
        p2_end = latent_end["S2"]
        s2d = sim("S2d", 0, _logistic_through(0.02, 0.88, g.uniform(24, 46) * M, 0.83, 4.5 * M), "plateau", 200 * M)
        a3, a3f = 0.60 + g.normal(0, 0.015), 0.58 + g.normal(0, 0.015)
        s3 = sim("S3", s2["promotion_step"], lambda t, a=a3: a + 0.22 * (1 - math.exp(-t / (12 * M))), "cap", 30 * M)
        p3_end = latent_end["S3"]
        sim("S3f2d", s2d["promotion_step"], lambda t, a=a3f: a + 0.22 * (1 - math.exp(-t / (13 * M))), "cap", 30 * M)
        b3d = 0.50 + g.normal(0, 0.03)
        sim("S3d", 0, lambda t, b=b3d: 0.02 + b * (1 - math.exp(-((t / (14 * M)) ** 1.6))), "cap", 30 * M)
        sim("S4a", s3["end_step"], lambda t, p0=p3_end: p0 - 0.02 + 0.02 * (1 - math.exp(-t / (6 * M))), "plateau", 30 * M)
        sim("S4b", s2["end_step"], lambda t, p0=p2_end: p0 - 0.02 + 0.02 * (1 - math.exp(-t / (10 * M))), "plateau", 200 * M)
    return arms


def _norm_cdf(x):
    from scipy.special import ndtr
    return ndtr(x)


def straight_steps(r0_m) -> np.ndarray:
    """Steps of a straight run from the start to the capture radius (500 m per step): a lower bound on any capture."""
    r0 = np.asarray(r0_m, dtype=float)
    return np.maximum(1, np.ceil(np.maximum(r0 - CAPTURE_RADIUS_M, 0.0) / 500.0)).astype(int)


def _mock_episodes() -> np.ndarray:
    g = _rng("episodes")
    r0 = []
    while len(r0) < EVAL_EPISODES:
        src, start = g.uniform(1000, 43000, 2), g.uniform(1000, 43000, 2)
        r = float(np.hypot(*(start - src)))
        if 11000 <= r <= 42000:
            r0.append(r)
    return np.array(r0)


def _cell(success: np.ndarray, length: np.ndarray) -> dict:
    success = success.astype(int)
    length = np.where(success == 1, length, MAX_STEPS).astype(int)
    return {"n": int(success.size), "captures": int(success.sum()), "success": success.tolist(), "length": length.tolist()}


def _mock_benchmark(r0: np.ndarray) -> dict:
    A = MOCK_ASSUMPTIONS
    base = A["benchmark_success_estimate_observed"]
    detour = {"S3": (70, 100, 300), "S3f2d": (70, 100, 300), "S4a": (70, 100, 300),
              "S2": (80, 140, 320), "S2d": (80, 140, 320), "S4b": (80, 140, 320), "S3d": (160, 220, 360)}
    trained_with_mismatch = ("S4a", "S4b")
    straight = straight_steps(r0)
    gz = _rng("episode_difficulty")
    z = 0.6 * (r0 - r0.mean()) / r0.std() + 0.8 * gz.normal(size=r0.size)
    z = (z - z.mean()) / z.std()
    rho = 0.55
    policies = {}
    for pol in POLICIES:
        g_eff = _rng(f"mismatch/{pol}")
        effect = {s: (g_eff.uniform(-6, -2) if (SITES[s]["regime"] == "deep" and pol not in trained_with_mismatch)
                      else g_eff.normal(0, 0.7)) / 100 for s in SITES}
        policies[pol] = {}
        for seed in SEEDS:
            g = _rng(f"bench/{pol}/{seed}")
            seed_off = g.normal(0, 0.025)
            policies[pol][seed] = {}
            for site, sv in SITES.items():
                ri = REGIMES.index(sv["regime"])
                p_est = float(np.clip(base[pol][sv["regime"]] + A["site_offsets"][site] + seed_off + g.normal(0, 0.015), 0.02, 0.995))
                p_true = float(np.clip(p_est - effect[site] - g.normal(0, 0.01), 0.02, 0.995))
                e = g.normal(size=r0.size)
                e_est = 0.96 * e + 0.28 * g.normal(size=r0.size)
                q_true = _norm_cdf(rho * z + math.sqrt(1 - rho**2) * e)
                q_est = _norm_cdf(rho * z + math.sqrt(1 - rho**2) * e_est)
                spread = np.exp(0.6 * g.normal(size=r0.size))
                cells = {}
                for cond, q, p in (("true", q_true, p_true), ("estimate", q_est, p_est)):
                    succ = q < p
                    length = np.minimum(straight + np.round(detour[pol][ri] * spread * (0.7 + 0.6 * q)), MAX_STEPS - 1)
                    cells[cond] = _cell(succ, length)
                policies[pol][seed][site] = {"estimate": cells["estimate"], "true": cells["true"]}
    patterns = {}
    for pid, name in PATTERNS.items():
        patterns[pid] = {"name": name, "sites": {}}
        for site, sv in SITES.items():
            g = _rng(f"pattern/{pid}/{site}")
            n = r0.size
            if pid == "lawnmower":
                succ, length = np.ones(n, bool), straight + np.round(720 * g.uniform(size=n))
            elif pid == "spiral":
                succ, length = np.ones(n, bool), straight + np.round(700 * g.beta(1.5, 1.5, size=n))
            elif pid == "expanding_square":
                succ = g.uniform(size=n) < 0.97
                length = straight + np.round(760 * g.beta(1.4, 1.3, size=n))
            else:   # gradient lawnmower: homes once in contact; contact is short-range at the shallow sites
                if sv["regime"] == "shallow":
                    succ, length = np.ones(n, bool), straight + np.round(720 * g.uniform(size=n))
                else:
                    succ = g.uniform(size=n) < 0.98
                    length = straight + np.round(90 * np.exp(0.5 * g.normal(size=n)))
            patterns[pid]["sites"][site] = _cell(succ, np.minimum(length, MAX_STEPS - 1))
    return {"episodes": {s: {"n": int(r0.size), "start_range_m": [round(float(v), 1) for v in r0]} for s in SITES},
            "policies": policies, "patterns": patterns}


def mock_results(seed: int = MOCK_SEED) -> dict:
    """SYNTHETIC data in the cur5_results/1 structure (MOCK_ASSUMPTIONS). Not results."""
    if seed != MOCK_SEED:
        raise ValueError(f"the mock is defined for seed {MOCK_SEED} only (one fixed, documented synthetic data set)")
    data = {
        "_WARNING": MOCK_WARNING,
        "schema": SCHEMA,
        "mock": True,
        "created": "2026-11-05 (synthetic)",
        "source": "experiments/paper_c/figures/cur5_results_schema.py mock_results(): SYNTHETIC, not results",
        "seeds": list(SEEDS),
        "episode": {"max_steps": MAX_STEPS, "step_seconds": STEP_SECONDS, "capture_radius_m": CAPTURE_RADIUS_M},
        "evaluation": {"episodes": EVAL_EPISODES, "sets": ["A", "B"], "interval_steps": dict(EVAL_INTERVAL),
                       "promotion": {"wilson_lcb_min": WILSON_LCB_MIN, "consecutive": CONSECUTIVE}},
        "cost_model": {"seconds_per_step": dict(SECONDS_PER_STEP),
                       "note": "per-run throughput of each setting (main text, Section IV-G), applied to every step"},
        "sites": {s: {"name": v["name"], "regime": v["regime"]} for s, v in SITES.items()},
        "arms": _mock_arms(),
        "benchmark": _mock_benchmark(_mock_episodes()),
        "_mock_assumptions": MOCK_ASSUMPTIONS,
    }
    return json.loads(json.dumps(data))   # exactly the structure json.load returns for the real file


# ======================================================================================================== load
def is_mock(results: dict) -> bool:
    return bool(results.get("mock")) or "_mock_assumptions" in results or "_WARNING" in results


def validate(results: dict) -> list[str]:
    """Check the structure; raise ValueError on a contract violation, return warnings for incomplete data."""
    warn: list[str] = []

    def fail(msg):
        raise ValueError(f"cur5 results: {msg}")

    if results.get("schema") != SCHEMA:
        fail(f"schema {results.get('schema')!r}, expected {SCHEMA!r}")
    for key in ("seeds", "episode", "evaluation", "cost_model", "sites", "arms", "benchmark"):
        if key not in results:
            fail(f"missing top-level key {key!r}")
    if set(results["sites"]) != set(SITES):
        fail(f"sites {sorted(results['sites'])} are not the nine benchmark sites")
    mx = int(results["episode"]["max_steps"])
    for arm, spec in ARMS.items():
        a = results["arms"].get(arm)
        if a is None:
            warn.append(f"arm {arm} absent")
            continue
        if (a["setting"], a["parent"], a["handover"]) != (spec["setting"], spec["parent"], spec["handover"]):
            fail(f"arm {arm}: setting/parent/handover {a['setting'], a['parent'], a['handover']} differ from ARMS")
        missing = [s for s in results["seeds"] if s not in a["seeds"]]
        if missing:
            warn.append(f"arm {arm}: no data for seeds {missing}")
        for seed, r in a["seeds"].items():
            steps = [c[0] for c in r["curve"]]
            if not steps or any(b <= a for a, b in zip(steps, steps[1:])) or steps[0] < r["start_step"]:
                fail(f"arm {arm} seed {seed}: curve steps must increase strictly from start_step on")
            if r["end_step"] < r["start_step"]:
                fail(f"arm {arm} seed {seed}: end_step before start_step")
            if any(c[2] not in ("A", "B") or not 0 <= c[1] <= 1 for c in r["curve"]):
                fail(f"arm {arm} seed {seed}: curve entries must be [step, success in [0, 1], 'A' or 'B']")
            if r["promotion_step"] is not None and r["promotion_step"] not in steps:
                fail(f"arm {arm} seed {seed}: promotion_step is not an evaluation step")
            if r["end_reason"] not in ("promotion", "plateau", "cap"):
                fail(f"arm {arm} seed {seed}: end_reason {r['end_reason']!r}")
            if spec["parent"]:
                p = results["arms"].get(spec["parent"], {}).get("seeds", {}).get(seed)
                if p is None:
                    fail(f"arm {arm} seed {seed}: parent {spec['parent']} has no data for this seed")
                hand = p["promotion_step"] if spec["handover"] == "promotion" else p["end_step"]
                if hand != r["start_step"]:
                    fail(f"arm {arm} seed {seed}: start_step {r['start_step']} != parent's {spec['handover']} step {hand}")
            elif r["start_step"] != 0:
                fail(f"arm {arm} seed {seed}: an arm from scratch starts at step 0")
    b = results["benchmark"]
    n_ep = {s: int(b["episodes"][s]["n"]) for s in SITES}
    for s in SITES:
        if len(b["episodes"][s]["start_range_m"]) != n_ep[s]:
            fail(f"benchmark episodes {s}: start_range_m has not n entries")

    def check_cell(c, where):
        if c["n"] != n_ep[site] or len(c["success"]) != c["n"] or len(c["length"]) != c["n"]:
            fail(f"{where}: n, success and length must cover the site's {n_ep[site]} episodes")
        if c["captures"] != sum(c["success"]):
            fail(f"{where}: captures != sum(success)")
        if any(not 1 <= v <= mx for v in c["length"]):
            fail(f"{where}: an episode length outside 1..{mx}")

    for pol in POLICIES:
        if pol not in b["policies"]:
            warn.append(f"benchmark: policy {pol} absent")
            continue
        absent = {}
        for seed, cells in b["policies"][pol].items():
            for site in SITES:
                if site not in cells:
                    fail(f"benchmark {pol} seed {seed}: site {site} missing")
                for cond in CONDITIONS:
                    if cond not in cells[site]:
                        absent.setdefault(cond, set()).add(seed)
                        continue
                    check_cell(cells[site][cond], f"benchmark {pol} seed {seed} {site} {cond}")
        for cond, seeds in absent.items():
            warn.append(f"benchmark {pol}: condition {cond!r} absent at some or all sites for seeds {sorted(seeds)}")
        missing = [s for s in results["seeds"] if s not in b["policies"][pol]]
        if missing:
            warn.append(f"benchmark {pol}: no data for seeds {missing}")
    for pid in PATTERNS:
        if pid not in b["patterns"]:
            warn.append(f"benchmark: pattern {pid} absent")
            continue
        for site in SITES:
            check_cell(b["patterns"][pid]["sites"][site], f"benchmark pattern {pid} {site}")
    return warn


def load_results(mock: bool, path: Path | str | None = None) -> dict:
    """The cur5 results: SYNTHETIC mock data when ``mock``, else the real JSON (``path`` overrides REAL_PATH)."""
    if mock:
        data = mock_results()
    else:
        p = Path(path) if path else REAL_PATH
        if not p.exists():
            raise SystemExit(f"{p} does not exist yet: the cur5 aggregation has not run. Use --mock for the synthetic layout.")
        data = json.loads(p.read_text())
        if is_mock(data):
            raise SystemExit(f"{p} carries the mock flag or mock assumptions: refusing to treat synthetic data as results")
    for w in validate(data):
        print("  data warning:", w)
    return data


def compact_json(obj) -> str:
    """indent=1 JSON with every list of numbers or short strings on one line (fig_pcv4_search.compact_json)."""
    s = json.dumps(obj, indent=1, ensure_ascii=False)
    num = r'-?\d+(?:\.\d+)?(?:e[-+]?\d+)?|null|true|false|"[AB]"'
    s = re.sub(r"\[\s*((?:" + num + r")(?:,\s*(?:" + num + r"))*)\s*\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", s)
    s = re.sub(r"\[\s*((?:\[[^\[\]]*\])(?:,\s*\[[^\[\]]*\])*)\s*\]", lambda m: "[" + re.sub(r"\s+", "", m.group(1)) + "]", s)
    return s


def write_mock_dump(path: Path = MOCK_DUMP_PATH) -> Path:
    """Write the mock data next to the real path, for inspection (never at REAL_PATH)."""
    if Path(path).resolve() == REAL_PATH.resolve():
        raise ValueError("the mock dump must not be written at the real results path")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(compact_json(mock_results()) + "\n")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", action="store_true", help=f"write the SYNTHETIC data to {MOCK_DUMP_PATH}")
    ap.add_argument("--check", metavar="JSON", help="validate a real results file")
    args = ap.parse_args()
    if args.check:
        load_results(False, args.check)
        print("ok:", args.check)
    if args.dump:
        print("wrote", write_mock_dump(), "(" + MOCK_WARNING + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
