#!/usr/bin/env python
"""Numbers for the PCv4 programme (Paper C, design of 24 Oct 2026): the high-fidelity yardstick, paired contrasts,
the stage table and the direct baseline's clock.

Reads
  experiments/paper_c/output/heldout/hf_s<seed>_<tag>_<site>_eval_rd_lag90.json   one cell per (seed, policy, site)
  experiments/paper_b/results/v32/pcv4_<exp>/seed_<s>/stage_<i>_<name>/{stage_state.json,eval_history.csv}
  experiments/paper_b/results/v32/pcv4_<exp>/seed_<s>/results_summary.json          elapsed_hours of the experiment's new stage
and writes experiments/paper_c/output/pcv4_numbers.json plus a readable summary on stdout.

Every policy is scored in the same frozen environment (full mode, 15 Hz, 190 dB, real seabed, an estimate 1-90 d old
observed, the 2025 held-out block, 100 episodes per site with identical episode seeds), so contrasts between policies
are paired at the episode level: exact two-sided McNemar p-values and Newcombe (1998, method 10) score intervals for
the difference. Pooled rates carry Wilson 95 % intervals on the pooled counts, and the mean of the site rates is
reported beside them. Deterministic: the output depends only on the files present. Cells, seeds and direct
checkpoints that have not arrived are listed in the "status" block and skipped everywhere else, so the script can be
re-run as the campaign fills in.

Usage: pcv4_numbers.py [--heldout-dir DIR] [--results-root DIR] [--out FILE] [--quiet]
The figure scripts import build() from here rather than re-deriving anything.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HELDOUT = HERE / "output" / "heldout"
RESULTS = REPO / "experiments" / "paper_b" / "results" / "v32"
OUT = HERE / "output" / "pcv4_numbers.json"

Z95 = 1.959963984540054

#: slug, short name, regime, trained on (one of the four training sites). Order: deep, shelf, shallow; training sites first.
SITES = [
    ("atl3", "ATL3", "deep", True),
    ("ne_pacific", "NE Pacific", "deep", True),
    ("indian_ocean", "C. Indian Ocean", "deep", False),
    ("celtic_sea", "Celtic Sea", "shelf", True),
    ("nw_australia", "NW Australia", "shelf", True),
    ("grand_banks", "Grand Banks", "shelf", False),
    ("north_sea", "S. North Sea", "shallow", False),
    ("yellow_sea", "Yellow Sea", "shallow", False),
    ("persian_gulf", "Persian Gulf", "shallow", False),
]
SITE_ORDER = [s[0] for s in SITES]
SITE_INFO = {slug: {"name": name, "regime": regime, "trained_on": trained} for slug, name, regime, trained in SITES}
REGIMES = ["deep", "shelf", "shallow"]
GROUPS = {
    "all": SITE_ORDER,
    "deep": [s for s in SITE_ORDER if SITE_INFO[s]["regime"] == "deep"],
    "shelf": [s for s in SITE_ORDER if SITE_INFO[s]["regime"] == "shelf"],
    "shallow": [s for s in SITE_ORDER if SITE_INFO[s]["regime"] == "shallow"],
    "training": [s for s in SITE_ORDER if SITE_INFO[s]["trained_on"]],
    "heldout": [s for s in SITE_ORDER if not SITE_INFO[s]["trained_on"]],
}

#: The curriculum in order, the control arms with the stage they branch from, and the direct checkpoints.
CURRICULUM = ["S1", "S2", "S3", "C1", "C2", "C3", "C4lag"]
CONTROLS = {"C2single": "C2", "C4true": "C4lag", "C4clim": "C4lag"}
DIRECT_CHECKPOINT_TAGS = ["D2M", "D3M", "D11M", "D18M", "D28M"]
EXPECTED_TAGS = CURRICULUM + list(CONTROLS) + DIRECT_CHECKPOINT_TAGS
EXPECTED_SEEDS = [42, 44, 45]
STAGE_LABEL = {
    "S1": "S1 spherical, fixed start and source", "S2": "S2 spherical, random source", "S3": "S3 spherical, random start and source",
    "C1": "C1 median mode, ATL3, true profile observed", "C2": "C2 median mode, four sites, true profile observed",
    "C2single": "C2single: C1 continued at ATL3 alone for C2's steps", "C3": "C3 full mode, four sites, true profile observed",
    "C4lag": "C4lag full mode, four sites, estimate 1-90 d old observed", "C4true": "C4true full mode, four sites, true profile observed",
    "C4clim": "C4clim full mode, four sites, site training median observed", "D": "D: PPO from scratch, full mode, four sites, estimate 1-90 d old",
}
#: tag -> (experiment directory, stage directory prefix). The spherical stages were reused across the pcv4 experiments.
STAGE_DIRS = {
    "S1": ("pcv4_c1", "stage_0_S1_"), "S2": ("pcv4_c1", "stage_1_S2_"), "S3": ("pcv4_c1", "stage_2_S3_"),
    "C1": ("pcv4_c1", "stage_3_C1_"), "C2": ("pcv4_c2", "stage_4_C2_"), "C2single": ("pcv4_c2single", "stage_4_C2single_"),
    "C3": ("pcv4_c3", "stage_5_C3_"), "C4lag": ("pcv4_c4lag", "stage_6_C4lag_"), "C4true": ("pcv4_c4true", "stage_6_C4true_"),
    "C4clim": ("pcv4_c4clim", "stage_6_C4clim_"), "D": ("pcv4_direct", "stage_0_D_"),
}
#: The spherical stages S1-S3 were reused and their logged times are contaminated by machine sharing; the design states
#: their clock as nominal: 69M steps (seed 44) at the idle spherical rate plus gates, 3.4 h (chain_pcv4.log, 27 Oct 2026).
#: Another seed's spherical stages are scaled by their steps.
SPHERICAL_NOMINAL_H = 3.4
SPHERICAL_NOMINAL_STEPS = 69_000_000
SPHERICAL_IDLE_RATE = 6659.0  # steps/s
GATE_LCB = 0.6  # promotion gate on the Wilson lower bound at n = 50 for the pcv4 stages
GATE_N = 50
GATE_N_BY_TAG = {"C1": 100, "C2": 100, "C2single": 100}  # the Range-independent stages gated on 100 episodes; the full-mode stages on 50
#: The design's equal-clock pairs (hf_direct44.sh, 30 Oct 2026): curriculum stage end -> direct checkpoint tag.
CLOCK_MATCHES = {"S3": "D2M", "C2": "D3M", "C3": "D11M", "C4lag": "D18M"}
#: Clock convention: stage hours are taken as logged to 0.1 h ("Results saved ... (13.4 hours)") and summed, which is
#: how the design states the curriculum clock (30.7 h). The precise sums are reported beside them.
CLOCK_DP = 1

#: Paired contrasts (A, B, label). "claim" marks the one the manuscript's claim C rests on.
CONTRASTS = [
    ("C2", "C2single", "four sites vs ATL3 alone at equal steps (claim C)"),
    ("C4lag", "C4true", "mismatch observed vs true profile observed in training"),
    ("C4lag", "C4clim", "mismatch observed vs site median observed in training"),
    ("C4clim", "C4true", "site median observed vs true profile observed in training"),
    ("C4lag", "C3", "the mismatch stage's gain over its parent"),
    ("C4lag", "D18M", "curriculum vs direct at equal clock (30.7 h)"),
    ("C4lag", "D28M", "curriculum (30.7 h) vs direct's end (47.8 h)"),
    ("C2", "S3", "the median-mode stages' gain over the spherical policy"),
    ("C1", "S3", "the first median-mode stage against the spherical policy"),
    ("C3", "C2", "full mode (true profile) against median mode"),
    ("C4lag", "C2", "the full-mode stages' gain over median mode"),
    ("C3", "D11M", "curriculum vs direct at equal clock (18 h)"),
    ("C4lag", "S3", "the final policy against the spherical policy"),
    ("C4lag", "C2single", "the final policy against the single-site control"),
]


# ───────────────────────────── statistics ─────────────────────────────
def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts (A only, B only)."""
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail = Fraction(sum(math.comb(m, i) for i in range(k + 1)), 2 ** m)
    return float(min(Fraction(1), 2 * tail))


def newcombe10(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """Newcombe (1998) method 10: score interval for the paired difference p_A - p_B.

    a both succeed, b only A succeeds, c only B succeeds, d both fail. The Wilson intervals of the two marginal rates are
    combined with the phi coefficient of the 2x2 table (continuity-corrected when positive, zero when a margin is empty).
    """
    n = a + b + c + d
    if n == 0:
        return (float("nan"), float("nan"))
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    B = (a + b) * (c + d) * (a + c) * (b + d)
    if B == 0:
        phi = 0.0
    else:
        A = a * d - b * c
        phi = (A - n / 2) / math.sqrt(B) if A > 0 else A / math.sqrt(B)
        phi = max(-1.0, min(1.0, phi))
    diff = p1 - p2
    dl1, du1, dl2, du2 = p1 - l1, u1 - p1, p2 - l2, u2 - p2
    lo = diff - math.sqrt(max(0.0, dl1 * dl1 - 2 * phi * dl1 * du2 + du2 * du2))
    hi = diff + math.sqrt(max(0.0, du1 * du1 - 2 * phi * du1 * dl2 + dl2 * dl2))
    return (max(-1.0, lo), min(1.0, hi))


def paired_stats(a: int, b: int, c: int, d: int) -> dict:
    """Everything a paired contrast reports, from the 2x2 table of episode outcomes."""
    n = a + b + c + d
    lo, hi = newcombe10(a, b, c, d)
    return {
        "n": n, "both": a, "a_only": b, "b_only": c, "neither": d,
        "p_a": (a + b) / n if n else float("nan"), "p_b": (a + c) / n if n else float("nan"),
        "diff": (b - c) / n if n else float("nan"), "diff_lo": lo, "diff_hi": hi,
        "mcnemar_p": mcnemar_exact(b, c), "ci_method": "newcombe10", "test": "mcnemar_exact_two_sided",
    }


def r6(x):
    """Round floats for a tidy, stable file (NaN -> None so the JSON stays standard)."""
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 6)
    if isinstance(x, dict):
        return {k: r6(v) for k, v in x.items()}
    if isinstance(x, list):
        return [r6(v) for v in x]
    return x


# ───────────────────────────── tags and cells ─────────────────────────────
def direct_steps(tag: str) -> int | None:
    m = re.fullmatch(r"D(\d+)M", tag)
    return int(m.group(1)) * 1_000_000 if m else None


def tag_sort_key(tag: str) -> tuple:
    if tag in CURRICULUM:
        return (0, CURRICULUM.index(tag), tag)
    if tag in CONTROLS:
        return (1, list(CONTROLS).index(tag), tag)
    if direct_steps(tag) is not None:
        return (2, direct_steps(tag), tag)
    return (3, 0, tag)


def parse_cell_name(path: Path) -> tuple[int, str, str] | None:
    m = re.fullmatch(r"hf_s(\d+)_([A-Za-z0-9]+)_([a-z0-9_]+)_eval_rd_lag90\.json", path.name)
    if not m or m.group(3) not in SITE_INFO:
        return None
    return int(m.group(1)), m.group(2), m.group(3)


def load_cells(heldout: Path) -> dict[tuple[int, str, str], dict]:
    cells = {}
    for p in sorted(heldout.glob("hf_s*_eval_rd_lag90.json")):
        key = parse_cell_name(p)
        if key is None:
            continue
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue  # a cell still being written
        eps = r.get("episodes") or []
        if not eps or r.get("n_episodes") != len(eps):
            continue
        cells[key] = {"file": p, "raw": r, "outcomes": [bool(e["success"]) for e in eps],
                      "episode_seeds": [int(e["seed"]) for e in eps], "episodes": eps}
    return cells


def cell_record(seed: int, tag: str, site: str, c: dict) -> dict:
    r = c["raw"]
    n, k = len(c["outcomes"]), sum(c["outcomes"])
    lo, hi = wilson(k, n)
    reasons: dict[str, int] = {}
    for e in c["episodes"]:
        reasons[e.get("reason", "unknown")] = reasons.get(e.get("reason", "unknown"), 0) + 1
    steps_succ = [e["steps"] for e in c["episodes"] if e["success"]]
    return {
        "seed": seed, "tag": tag, "site": site, "site_name": SITE_INFO[site]["name"], "regime": SITE_INFO[site]["regime"],
        "trained_on": SITE_INFO[site]["trained_on"], "n": n, "successes": k, "p": k / n, "wilson_lo": lo, "wilson_hi": hi,
        "mean_steps": float(sum(e["steps"] for e in c["episodes"]) / n),
        "mean_steps_success": float(sum(steps_succ) / len(steps_succ)) if steps_succ else float("nan"),
        "reasons": dict(sorted(reasons.items())), "lag_days_max": r.get("lag_days_max"), "freq_hz": r.get("freq_hz"),
        "file": str(c["file"].relative_to(REPO)),
    }


def pooled_record(seed: int, tag: str, group: str, members: list[dict]) -> dict:
    n = sum(m["n"] for m in members)
    k = sum(m["successes"] for m in members)
    rates = [m["p"] for m in members]
    lo, hi = wilson(k, n)
    mean = sum(rates) / len(rates)
    sd = math.sqrt(sum((x - mean) ** 2 for x in rates) / (len(rates) - 1)) if len(rates) > 1 else float("nan")
    return {
        "seed": seed, "tag": tag, "group": group, "sites": [m["site"] for m in members], "n_sites": len(members),
        "complete": len(members) == len(GROUPS[group]), "n": n, "successes": k, "p": k / n, "wilson_lo": lo, "wilson_hi": hi,
        "mean_site_rate": mean, "sd_site_rate": sd, "min_site_rate": min(rates), "max_site_rate": max(rates),
        # mean steps of the captured episodes, weighted by each site's captures (NaN-safe: a site with none adds none)
        "mean_steps_success": (sum(m["mean_steps_success"] * m["successes"] for m in members if m["successes"]) / k) if k else float("nan"),
        "mean_steps": sum(m["mean_steps"] * m["n"] for m in members) / n,
    }


def contrast_record(seed: int, a_tag: str, b_tag: str, label: str, group: str, cells: dict) -> dict | None:
    a = b = c = d = 0
    sites, identical, site_diffs = [], True, []
    for site in GROUPS[group]:
        ca, cb = cells.get((seed, a_tag, site)), cells.get((seed, b_tag, site))
        if ca is None or cb is None:
            continue
        if ca["episode_seeds"] != cb["episode_seeds"]:
            identical = False
        sa, sb = ca["outcomes"], cb["outcomes"]
        a += sum(x and y for x, y in zip(sa, sb)); b += sum(x and not y for x, y in zip(sa, sb))
        c += sum((not x) and y for x, y in zip(sa, sb)); d += sum((not x) and (not y) for x, y in zip(sa, sb))
        sites.append(site)
        site_diffs.append((sum(sa) - sum(sb)) / len(sa))
    if not sites:
        return None
    rec = {"seed": seed, "a": a_tag, "b": b_tag, "label": label, "group": group, "sites": sites, "n_sites": len(sites),
           "complete": len(sites) == len(GROUPS[group]), "episodes_identical": identical}
    rec.update(paired_stats(a, b, c, d))
    rec["mean_site_rate_diff"] = sum(site_diffs) / len(site_diffs)
    return rec


# ───────────────────────────── stages and clock ─────────────────────────────
def read_eval_history(stage_dir: Path) -> list[dict]:
    p = stage_dir / "eval_history.csv"
    if not p.exists():
        return []
    rows = []
    with p.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({"stage_step": int(float(r["stage_step"])), "global_step": int(float(r["global_step"])),
                         "wall_time_s": float(r["wall_time_s"]), "success": float(r["success_rate"]),
                         "lcb95": float(r["wilson_lcb95"]), "promoted": r.get("promoted") == "True"})
    return rows


def stage_dir_for(results: Path, seed: int, tag: str, completed_only: bool = True) -> Path | None:
    """The stage directory, or None if it does not exist or (by default) the stage is still running."""
    exp, prefix = STAGE_DIRS[tag]
    run = results / exp / f"seed_{seed}"
    hits = sorted(run.glob(prefix + "*")) if run.exists() else []
    if not hits or not (hits[0] / "stage_state.json").exists():
        return None
    if completed_only:
        try:
            if not json.loads((hits[0] / "stage_state.json").read_text()).get("completed"):
                return None
        except ValueError:
            return None
    return hits[0]


def experiment_hours(results: Path, seed: int, exp: str) -> float | None:
    p = results / exp / f"seed_{seed}" / "results_summary.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text())["elapsed_hours"])  # json accepts the NaN literals the file contains
    except (ValueError, KeyError, TypeError):
        return None


def build_stages(results: Path, seed: int) -> tuple[list[dict], dict, dict[str, list[dict]]]:
    """The stage table for one seed, the direct block, and the per-stage gate curves."""
    stages, curves = [], {}
    clock_end: dict[str, float] = {}
    spherical = [t for t in ("S1", "S2", "S3") if stage_dir_for(results, seed, t) is not None]
    spherical_steps = {t: json.loads((stage_dir_for(results, seed, t) / "stage_state.json").read_text())["timesteps_used"] for t in spherical}
    total_sph = sum(spherical_steps.values()) or 1
    sph_nominal = SPHERICAL_NOMINAL_H * total_sph / SPHERICAL_NOMINAL_STEPS  # the whole spherical block, as the design states it
    cum = cum_precise = 0.0
    clock_end_precise: dict[str, float] = {}
    for tag in CURRICULUM + list(CONTROLS):
        d = stage_dir_for(results, seed, tag)
        if d is None:
            continue
        st = json.loads((d / "stage_state.json").read_text())
        hist = read_eval_history(d)
        curves[tag] = hist
        gate_step = next((h["stage_step"] for h in hist if h["promoted"]), None)
        exp, _ = STAGE_DIRS[tag]
        if tag in spherical_steps:
            hours = sph_nominal * spherical_steps[tag] / total_sph
            hours_design = hours  # the block's 3.4 h is split by steps; only the block total is a design quantity
            source = (f"nominal: {SPHERICAL_NOMINAL_H} h per {SPHERICAL_NOMINAL_STEPS / 1e6:.0f}M spherical steps "
                      f"(idle rate {SPHERICAL_IDLE_RATE:.0f} steps/s plus gates), {sph_nominal:.2f} h for this seed's S1-S3, split by steps")
        else:
            hours = experiment_hours(results, seed, exp)
            hours_design = round(hours, CLOCK_DP) if hours is not None else None
            source = f"results/v32/{exp}/seed_{seed}/results_summary.json elapsed_hours" if hours is not None else "missing"
        parent = CONTROLS.get(tag)
        if tag in CURRICULUM:
            start_clock = cum
            if hours is not None:
                cum += hours_design
                cum_precise += hours
            end_clock, end_precise = (cum, cum_precise) if hours is not None else (None, None)
            clock_end[tag], clock_end_precise[tag] = cum, cum_precise
            if tag == "S3":  # the spherical block ends on the design's nominal figure exactly
                cum = clock_end[tag] = round(sph_nominal, CLOCK_DP)
                end_clock = cum
        else:  # a control arm branches from the stage before its parent
            before = CURRICULUM[CURRICULUM.index(parent) - 1] if parent in CURRICULUM else None
            start_clock = clock_end.get(before)
            end_clock = start_clock + hours_design if (start_clock is not None and hours is not None) else None
            end_precise = clock_end_precise.get(before) + hours if (before in clock_end_precise and hours is not None) else None
        stages.append({
            "seed": seed, "tag": tag, "label": STAGE_LABEL.get(tag, tag), "stage_name": st["stage_name"], "experiment": exp,
            "stage_index": st["stage_index"], "stage_start_timesteps": st["stage_start_timesteps"], "timesteps_used": st["timesteps_used"],
            "final_global_timesteps": st["final_global_timesteps"], "cap_timesteps": st["max_timesteps"],
            "gate_final_success": st["success_rate"], "gate_best_success": st["best_success_rate"], "promoted": bool(st["promoted"]),
            "gate_passed_at_stage_step": gate_step, "gate_n_episodes": GATE_N_BY_TAG.get(tag, GATE_N), "gate_lcb_threshold": GATE_LCB,
            "hours": hours, "hours_logged_1dp": hours_design, "hours_source": source,
            "clock_start_h": start_clock, "clock_end_h": end_clock, "clock_end_h_precise": end_precise,
            "in_curriculum": tag in CURRICULUM, "control_of": parent, "stage_dir": str(d.relative_to(REPO)),
        })
    direct: dict = {"seed": seed, "available": False}
    dd = stage_dir_for(results, seed, "D")
    if dd is not None:
        st = json.loads((dd / "stage_state.json").read_text())
        hours = experiment_hours(results, seed, "pcv4_direct")
        hist = read_eval_history(dd)
        rate = st["timesteps_used"] / (hours * 3600.0) if hours else None
        for h in hist:
            h["clock_h_design"] = h["stage_step"] / rate / 3600.0 if rate else None
            h["wall_time_logged_h"] = h["wall_time_s"] / 3600.0
        checkpoints = []
        for tag in DIRECT_CHECKPOINT_TAGS:
            k = direct_steps(tag)
            steps = st["timesteps_used"] if k >= (st["timesteps_used"] // 1_000_000) * 1_000_000 else k
            logged = next((h["wall_time_s"] / 3600.0 for h in hist if h["global_step"] == steps), None)
            ck = dd / ("model.zip" if steps == st["timesteps_used"] else f"checkpoints/ckpt_{steps}_steps.zip")
            checkpoints.append({"tag": tag, "steps": steps, "clock_h_design": steps / rate / 3600.0 if rate else None,
                                "wall_time_logged_h": logged, "checkpoint_exists": ck.exists(),
                                "gate_success_at_step": next((h["success"] for h in hist if h["global_step"] == steps), None)})
        direct = {"seed": seed, "available": True, "stage_name": st["stage_name"], "timesteps_used": st["timesteps_used"],
                  "cap_timesteps": st["max_timesteps"], "elapsed_h": hours, "rate_steps_per_s": rate,
                  "gate_final_success": st["success_rate"], "gate_best_success": st["best_success_rate"],
                  "gate_min_success": min(h["success"] for h in hist) if hist else None,
                  "gate_max_success": max(h["success"] for h in hist) if hist else None,
                  "gate_n_episodes": GATE_N, "promoted": bool(st["promoted"]), "checkpoints": checkpoints, "gate_curve": hist,
                  "clock_note": "clock_h_design maps steps to hours at the run's mean rate (the design's 163 steps/s); "
                                "wall_time_logged_h is the logged time, contaminated by machine sharing"}
    # the design's equal-clock pairs: curriculum stage end against the direct checkpoint mapped to that clock
    matches = []
    if direct.get("available"):
        for s in stages:
            if s["in_curriculum"] and s["clock_end_h"] is not None and s["tag"] in CLOCK_MATCHES:
                ck = next(c for c in direct["checkpoints"] if c["tag"] == CLOCK_MATCHES[s["tag"]])
                matches.append({"curriculum_tag": s["tag"], "curriculum_clock_h": s["clock_end_h"], "direct_tag": ck["tag"],
                                "direct_clock_h": ck["clock_h_design"], "direct_steps": ck["steps"]})
    direct["clock_matches"] = matches
    return stages, direct, curves


# ───────────────────────────── assembly ─────────────────────────────
def build(heldout: Path = HELDOUT, results: Path = RESULTS) -> dict:
    cells = load_cells(heldout)
    seeds = sorted({k[0] for k in cells} | {s for s in EXPECTED_SEEDS if (results / "pcv4_c1" / f"seed_{s}").exists()})
    tags_present = sorted({k[1] for k in cells}, key=tag_sort_key)
    out: dict = {
        "design": {
            "yardstick": "full mode (PE solved every step over the real seabed), 15 Hz, source level 190 dB, 83-D split observation, "
                         "an estimate 1-90 d old observed, nine sites, 2025 held-out block, 100 episodes per site, identical episode seeds",
            "sites": [{"slug": s, "name": SITE_INFO[s]["name"], "regime": SITE_INFO[s]["regime"], "trained_on": SITE_INFO[s]["trained_on"]} for s in SITE_ORDER],
            "groups": GROUPS, "curriculum": CURRICULUM, "controls": CONTROLS, "direct_checkpoint_tags": DIRECT_CHECKPOINT_TAGS,
            "stage_labels": STAGE_LABEL, "expected_seeds": EXPECTED_SEEDS,
            "spherical_nominal_h": SPHERICAL_NOMINAL_H, "spherical_idle_rate_steps_per_s": SPHERICAL_IDLE_RATE,
            "gate": {"lcb95_threshold": GATE_LCB, "n_episodes": GATE_N, "note": "promotion gates are scored in the stage's own training environment"},
            "clock": {"convention": f"stage hours as logged to {CLOCK_DP} dp and summed (the design's 30.7 h); clock_end_h_precise sums the exact elapsed_hours",
                      "equal_clock_pairs": CLOCK_MATCHES},
            "statistics": {"interval": "Wilson 95 %", "paired_difference_ci": "Newcombe (1998) method 10, 95 %",
                           "paired_test": "exact two-sided McNemar on the discordant pairs"},
        },
        "seeds": seeds, "tags_present": tags_present,
        "cells": [], "pooled": [], "contrasts": [], "stages": [], "direct": {}, "gate_curves": {}, "status": {},
    }
    for seed in seeds:
        for tag in tags_present:
            for site in SITE_ORDER:
                c = cells.get((seed, tag, site))
                if c is not None:
                    out["cells"].append(cell_record(seed, tag, site, c))
    by_key = {(c["seed"], c["tag"], c["site"]): c for c in out["cells"]}
    for seed in seeds:
        for tag in tags_present:
            for group, members in GROUPS.items():
                ms = [by_key[(seed, tag, s)] for s in members if (seed, tag, s) in by_key]
                if ms:
                    out["pooled"].append(pooled_record(seed, tag, group, ms))
    for seed in seeds:
        for a_tag, b_tag, label in CONTRASTS:
            for group in ("all", "deep", "shelf", "shallow", "training", "heldout"):
                rec = contrast_record(seed, a_tag, b_tag, label, group, cells)
                if rec is not None:
                    out["contrasts"].append(rec)
    for seed in seeds:
        stages, direct, curves = build_stages(results, seed)
        out["stages"].extend(stages)
        out["direct"][str(seed)] = direct
        out["gate_curves"][str(seed)] = curves
    # status: what is still owed, per seed
    status = {}
    for seed in sorted(set(seeds) | set(EXPECTED_SEEDS)):
        complete, partial, absent = [], {}, []
        for tag in EXPECTED_TAGS:
            have = [s for s in SITE_ORDER if (seed, tag, s) in cells]
            if len(have) == len(SITE_ORDER):
                complete.append(tag)
            elif have:
                partial[tag] = {"have": have, "missing": [s for s in SITE_ORDER if s not in have]}
            else:
                absent.append(tag)
        extra = sorted({k[1] for k in cells if k[0] == seed and k[1] not in EXPECTED_TAGS}, key=tag_sort_key)
        stage_tags = [s["tag"] for s in out["stages"] if s["seed"] == seed]
        running = [t for t in CURRICULUM + list(CONTROLS) if t not in stage_tags
                   and stage_dir_for(results, seed, t, completed_only=False) is not None]
        if not out["direct"].get(str(seed), {}).get("available") and stage_dir_for(results, seed, "D", completed_only=False) is not None:
            running.append("D")
        status[str(seed)] = {"hf_complete": complete, "hf_partial": partial, "hf_absent": absent, "hf_unexpected_tags": extra,
                             "stages_found": stage_tags, "stages_in_progress": running,
                             "stages_missing": [t for t in CURRICULUM + list(CONTROLS) if t not in stage_tags and t not in running],
                             "direct_run_found": bool(out["direct"].get(str(seed), {}).get("available")),
                             "n_cells": sum(1 for k in cells if k[0] == seed)}
    out["status"] = status
    return r6(out)


# ───────────────────────────── stdout summary ─────────────────────────────
def pct(p) -> str:
    return "  --" if p is None else f"{100 * p:4.0f}"


def print_summary(num: dict) -> None:
    short = {s: SITE_INFO[s]["name"] for s in SITE_ORDER}
    short["indian_ocean"] = "Indian Ocean"
    for seed in num["seeds"]:
        cells = {(c["tag"], c["site"]): c for c in num["cells"] if c["seed"] == seed}
        pooled = {(p["tag"], p["group"]): p for p in num["pooled"] if p["seed"] == seed}
        tags = [t for t in num["tags_present"] if any(k[0] == t for k in cells)]
        if not tags:
            continue
        print(f"\n=== seed {seed}: high-fidelity success (%), 100 episodes per site; pooled columns are Wilson 95 % on pooled counts ===")
        head = f"{'policy':9s}" + "".join(f"{short[s][:12]:>13s}" for s in SITE_ORDER) + "".join(f"{g:>17s}" for g in ("deep", "shelf", "shallow", "all"))
        print(head)
        print(f"{'':9s}" + "".join(f"{('train' if SITE_INFO[s]['trained_on'] else 'held out'):>13s}" for s in SITE_ORDER)
              + "".join(f"{'(n=300)' if g != 'all' else '(n=900)':>17s}" for g in ("deep", "shelf", "shallow", "all")))
        for t in tags:
            row = f"{t:9s}"
            for s in SITE_ORDER:
                c = cells.get((t, s))
                row += f"{pct(c['p'] if c else None):>13s}"
            for g in ("deep", "shelf", "shallow", "all"):
                p = pooled.get((t, g))
                cell = (f"{pct(p['p'])} [{pct(p['wilson_lo']).strip():>2s},{pct(p['wilson_hi']).strip():>3s}]" + ("" if p["complete"] else "*")) if p else "--"
                row += f"{cell:>17s}"
            print(row)
        print("  (* pooled over the sites present only)")
        print(f"\n--- seed {seed}: paired contrasts, difference in percentage points [Newcombe 95 %], exact McNemar p ---")
        print(f"{'A vs B':20s}{'group':9s}{'n':>5s}{'A':>6s}{'B':>6s}{'diff':>7s}{'95 % CI':>16s}{'p':>9s}  discordant A+/B+")
        for a_tag, b_tag, label in CONTRASTS:
            rows = [c for c in num["contrasts"] if c["seed"] == seed and c["a"] == a_tag and c["b"] == b_tag]
            if not rows:
                print(f"{a_tag + ' vs ' + b_tag:20s} pending ({label})")
                continue
            print(f"  {label}")
            for c in rows:
                if c["group"] in ("training", "heldout") and c["group"] != "all":
                    pass
                print(f"{a_tag + ' vs ' + b_tag:20s}{c['group']:9s}{c['n']:5d}{100 * c['p_a']:6.1f}{100 * c['p_b']:6.1f}{100 * c['diff']:+7.1f}"
                      f"   [{100 * c['diff_lo']:+5.1f}, {100 * c['diff_hi']:+5.1f}]{c['mcnemar_p']:9.4f}  {c['a_only']:3d}/{c['b_only']:3d}"
                      + ("" if c["complete"] else "   (incomplete: " + ", ".join(c["sites"]) + ")") + ("" if c["episodes_identical"] else "   EPISODES DIFFER"))
        stages = [s for s in num["stages"] if s["seed"] == seed]
        if stages:
            print(f"\n--- seed {seed}: stage table (gate: own training environment, n = {GATE_N}, promotion on lcb95 >= {GATE_LCB}) ---")
            print(f"{'stage':9s}{'steps(M)':>9s}{'cum(M)':>8s}{'cap(M)':>7s}{'final':>6s}{'best':>5s}{'gate@M':>8s}{'promoted':>9s}{'hours':>7s}{'clock_end':>10s}{'(precise)':>10s}  note")
            for s in stages:
                g = f"{s['gate_passed_at_stage_step'] / 1e6:.0f}" if s["gate_passed_at_stage_step"] else "no"
                note = "nominal" if s["hours_source"].startswith("nominal") else ("control of " + s["control_of"] if s["control_of"] else "")
                nan = float("nan")
                print(f"{s['tag']:9s}{s['timesteps_used'] / 1e6:9.1f}{s['final_global_timesteps'] / 1e6:8.1f}{s['cap_timesteps'] / 1e6:7.0f}"
                      f"{pct(s['gate_final_success']):>6s}{pct(s['gate_best_success']):>5s}{g:>8s}{str(s['promoted']):>9s}"
                      f"{(s['hours'] if s['hours'] is not None else nan):7.2f}{(s['clock_end_h'] if s['clock_end_h'] is not None else nan):10.1f}"
                      f"{(s['clock_end_h_precise'] if s['clock_end_h_precise'] is not None else nan):10.2f}  {note}")
        d = num["direct"].get(str(seed), {})
        if d.get("available"):
            print(f"\n--- seed {seed}: direct baseline, {d['timesteps_used'] / 1e6:.1f}M steps in {d['elapsed_h']:.1f} h ({d['rate_steps_per_s']:.0f} steps/s); "
                  f"gate {100 * d['gate_min_success']:.0f}-{100 * d['gate_max_success']:.0f} %, final {100 * d['gate_final_success']:.0f} % ---")
            for c in d["checkpoints"]:
                hf = [x for x in num["pooled"] if x["seed"] == seed and x["tag"] == c["tag"] and x["group"] == "all"]
                print(f"  {c['tag']:5s} {c['steps'] / 1e6:5.1f}M  clock {c['clock_h_design']:5.1f} h (logged {c['wall_time_logged_h'] or float('nan'):5.1f} h)"
                      f"  gate {pct(c['gate_success_at_step'])} %  HF pooled: " + (f"{pct(hf[0]['p'])} % (n={hf[0]['n']})" if hf else "pending"))
            for m in d["clock_matches"]:
                print(f"  equal clock: {m['curriculum_tag']} at {m['curriculum_clock_h']:.1f} h <-> {m['direct_tag']} at {m['direct_clock_h']:.1f} h")
    print("\n--- status ---")
    for seed, st in num["status"].items():
        print(f"seed {seed}: {st['n_cells']} cells; complete {st['hf_complete'] or '-'}; partial {list(st['hf_partial']) or '-'}; absent {st['hf_absent'] or '-'};"
              f" stages found {st['stages_found'] or '-'}; in progress {st['stages_in_progress'] or '-'}; direct run {'yes' if st['direct_run_found'] else 'no'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--heldout-dir", type=Path, default=HELDOUT)
    ap.add_argument("--results-root", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    num = build(args.heldout_dir, args.results_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(num, indent=1) + "\n")
    if not args.quiet:
        print_summary(num)
    print(f"\nwrote {args.out} ({len(num['cells'])} cells, {len(num['contrasts'])} contrast rows, {len(num['stages'])} stage rows)")


if __name__ == "__main__":
    main()
