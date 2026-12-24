#!/usr/bin/env python
"""Numbers for the PCv5 programme (Paper C, fixed encoding, design of 31 Oct / 1 Nov 2026): the high-fidelity yardstick
under two deployment conditions, the paired contrasts, the pre-registered claim family across seeds, the stage table
with the measured clock, and the two direct baselines with their equal-clock checkpoints.

Reads
  experiments/paper_c/output/heldout/hf5_s<seed>_<tag>_<site>_eval_rd_<cond>.json   one cell per (seed, policy, condition, site)
      cond = sel      the selection-based forecast-error estimate observed (the primary deployment condition)
      cond = obstrue  the true profile observed (for H7 and the cross-condition contrasts)
  experiments/paper_b/results/v32/pcv5_<exp>/seed_<s>/stage_<i>_<name>/{stage_state.json,eval_history.csv,checkpoints/}
  experiments/paper_b/results/v32/pcv5_<exp>/seed_<s>/results_summary.json          elapsed_hours of the experiment's new stage
  experiments/paper_b/configs/pcv5_<exp>.json                                        gate threshold and n per stage
and writes experiments/paper_c/output/pcv5_numbers.json (everything) plus pcv5_numbers_<cond>.json (one condition each,
in the pcv4_numbers.json layout so the pcv4 figure and macro scripts can be pointed at them) and a summary on stdout.

Statistics follow PREREG_statistics_2026-11-01.md: within a seed, exact two-sided McNemar and Newcombe (1998, method 10)
intervals on identical episodes; across seeds, the stratified (Cochran-Mantel-Haenszel for matched pairs) test with the
per-seed differences and their sign agreement; the seven pre-registered claims Holm-corrected together. H4 and H7 are
paired differences of means (not of two binary outcomes) and use a sign-flip permutation test (fixed RNG) with a normal
interval on the paired mean. Deterministic: the output depends only on the files present. Missing cells, seeds and
checkpoints are listed in "status" and skipped everywhere else, so the script can be re-run as the campaign fills in.

Usage: pcv5_numbers.py [--heldout-dir DIR] [--results-root DIR] [--configs DIR] [--out FILE] [--quiet]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

import pcv4_numbers as p4
from pcv4_numbers import GROUPS, SITE_INFO, SITE_ORDER, mcnemar_exact, paired_stats, pct, r6, read_eval_history, wilson

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HELDOUT = HERE / "output" / "heldout"
RESULTS = REPO / "experiments" / "paper_b" / "results" / "v32"
CONFIGS = REPO / "experiments" / "paper_b" / "configs"
OUT = HERE / "output" / "pcv5_numbers.json"

CONDITIONS = ["sel", "obstrue"]
COND_LABEL = {"sel": "forecast-error estimate observed (chapter 6 selection at sigma_target)", "obstrue": "true profile observed"}
PRIMARY_COND = "sel"

#: The curriculum in order, the control arms with the stage they branch from, and the two direct baselines.
CURRICULUM = ["S1", "S2", "S3", "C1", "C2", "C3", "C4sel"]
RI_END = "C2"  # the Range-independent block ends here; the direct_ri baseline is matched to its clock
CONTROLS = {"C2single": "C2", "C2sNEP": "C2", "C2sCEL": "C2", "C2sNWA": "C2", "C2dDEEP": "C2", "C2dMIX": "C2",
            "C4true": "C4sel", "C4clim": "C4sel", "C4fc": "C4sel", "C4lag": "C4sel"}
SITE_SPECIFIC = {"C2single": "atl3", "C2sNEP": "ne_pacific", "C2sCEL": "celtic_sea", "C2sNWA": "nw_australia"}
DOSE = {"C2single": 1, "C2dDEEP": 2, "C2dMIX": 2, "C2": 4}
DIRECT_ARMS = {"D": ("pcv5_direct", "stage_0_D_", "full"), "DRI": ("pcv5_direct_ri", "stage_0_Dri_", "median")}
STAGE_LABEL = {
    "S1": "S1 spherical, fixed start and source", "S2": "S2 spherical, random source", "S3": "S3 spherical, random start and source",
    "C1": "C1 median mode, ATL3, true profile observed", "C2": "C2 median mode, four sites, true profile observed",
    "C2single": "C2single: C1 continued at ATL3 alone for C2's steps", "C2sNEP": "C2single at NE Pacific alone",
    "C2sCEL": "C2single at the Celtic Sea alone", "C2sNWA": "C2single at NW Australia alone",
    "C2dDEEP": "C2 dose arm: two deep sites", "C2dMIX": "C2 dose arm: one deep and one shelf site",
    "C3": "C3 full mode, four sites, true profile observed",
    "C4sel": "C4sel full mode, four sites, the forecast-error estimate (selection) observed",
    "C4true": "C4true full mode, four sites, true profile observed", "C4clim": "C4clim full mode, four sites, site training median observed",
    "C4fc": "C4fc full mode, four sites, scaled-anomaly forecast error observed", "C4lag": "C4lag full mode, four sites, estimate 1-90 d old observed",
    "D": "D: PPO from scratch, full mode, four sites, the forecast-error estimate observed",
    "DRI": "DRI: PPO from scratch, median mode, four sites, the forecast-error estimate observed",
}
#: tag -> (experiment directory, stage directory prefix). S1-S3 are trained once (pcv5_s123) and copied into the others.
STAGE_DIRS = {
    "S1": ("pcv5_s123", "stage_0_S1_"), "S2": ("pcv5_s123", "stage_1_S2_"), "S3": ("pcv5_s123", "stage_2_S3_"),
    "C1": ("pcv5_c1", "stage_3_C1_"), "C2": ("pcv5_c2", "stage_4_C2_"),
    "C2single": ("pcv5_c2single", "stage_4_C2single_atl3"), "C2sNEP": ("pcv5_c2single_nepac", "stage_4_C2single_ne_pacific"),
    "C2sCEL": ("pcv5_c2single_celtic", "stage_4_C2single_celtic"), "C2sNWA": ("pcv5_c2single_nwaus", "stage_4_C2single_nw_australia"),
    "C2dDEEP": ("pcv5_c2dose_deep2", "stage_4_C2dose_deep2"), "C2dMIX": ("pcv5_c2dose_mixed2", "stage_4_C2dose_mixed2"),
    "C3": ("pcv5_c3", "stage_5_C3_"), "C4sel": ("pcv5_c4sel", "stage_6_C4sel_"), "C4true": ("pcv5_c4true", "stage_6_C4true_"),
    "C4clim": ("pcv5_c4clim", "stage_6_C4clim_"), "C4fc": ("pcv5_c4fc", "stage_6_C4fc_"), "C4lag": ("pcv5_c4lag", "stage_6_C4lag_"),
    "D": ("pcv5_direct", "stage_0_D_"), "DRI": ("pcv5_direct_ri", "stage_0_Dri_"),
}
SPHERICAL_EXP = "pcv5_s123"
FULL_SEEDS = [42, 44, 45]          # the full-mode contrasts (H1, H2, H5, H6, H7)
RI_SEEDS = [42, 43, 44, 45, 46]    # the Range-independent contrasts (H3, H4, the dose curve)
EXPECTED_SEEDS = RI_SEEDS
CLOCK_NOTE = ("measured: results_summary.json elapsed_hours of the experiment that trained the stage, one training job on the "
              "machine (scoring evaluations of finished stages may run alongside, one process at a time)")

#: Paired binary contrasts (A, B, label, condition(s)). Groups all/deep/shelf/shallow/training/heldout are reported for each.
CONTRASTS = [
    ("C2", "C2single", "four sites vs ATL3 alone at equal steps (H3)", CONDITIONS),
    ("C2", "C2dDEEP", "four sites vs two deep sites (dose)", CONDITIONS),
    ("C2", "C2dMIX", "four sites vs one deep and one shelf site (dose)", CONDITIONS),
    ("C2dDEEP", "C2single", "two deep sites vs one (dose)", CONDITIONS),
    ("C2dMIX", "C2single", "one deep and one shelf site vs one deep site (dose)", CONDITIONS),
    ("C4sel", "C4true", "forecast-error estimate vs true profile observed in training (H5)", CONDITIONS),
    ("C4sel", "C4clim", "forecast-error estimate vs site median observed in training (H6)", CONDITIONS),
    ("C4sel", "C4fc", "selection vs scaled-anomaly realisation of the forecast error (realisation check)", CONDITIONS),
    ("C4sel", "C4lag", "forecast-error estimate vs dated estimate in training", CONDITIONS),
    ("C4clim", "C4true", "site median observed vs true profile observed in training", CONDITIONS),
    ("C4sel", "C3", "the mismatch stage's gain over its parent", CONDITIONS),
    ("C3", "C2", "full mode (true profile) against median mode", CONDITIONS),
    ("C4sel", "C2", "the full-mode stages' gain over median mode", CONDITIONS),
    ("C2", "S3", "the median-mode stages' gain over the spherical policy", CONDITIONS),
    ("C1", "S3", "the first median-mode stage against the spherical policy", CONDITIONS),
    ("C2", "C1", "four sites against ATL3 alone (C2 against its parent)", CONDITIONS),
]
#: Direct contrasts are generated against every direct checkpoint present; the equal-clock ones are flagged from the clock.

#: The pre-registered family (PREREG section 2). kind: "binary" (A vs B, McNemar/CMH) or "mean" (paired mean, sign-flip test).
FAMILY = [
    {"id": "H1", "kind": "binary_equal_clock", "a": "C4sel", "arm": "D", "match": "C4sel", "cond": "sel", "sided": "greater", "seeds": FULL_SEEDS,
     "label": "C4sel vs the full-mode direct run at the curriculum's clock (Part 1)"},
    {"id": "H2", "kind": "binary_direct_final", "a": "C4sel", "arm": "DRI", "cond": "sel", "sided": "two", "seeds": FULL_SEEDS,
     "label": "C4sel vs the Range-independent direct run at its cap (Part 1)"},
    {"id": "H3", "kind": "binary", "a": "C2", "b": "C2single", "cond": "sel", "sided": "greater", "seeds": RI_SEEDS, "group": "all",
     "label": "C2 vs C2single at ATL3 (Part 3)"},
    {"id": "H4", "kind": "mean_vs_site_specific", "a": "C2", "cond": "sel", "sided": "greater", "seeds": RI_SEEDS, "group": "heldout",
     "label": "C2 vs the mean of the four site-specific policies at the five held-out sites (Part 3)"},
    {"id": "H5", "kind": "binary", "a": "C4sel", "b": "C4true", "cond": "sel", "sided": "greater", "seeds": FULL_SEEDS, "group": "all",
     "label": "C4sel vs C4true, deployed with the forecast-error estimate (Part 3)"},
    {"id": "H6", "kind": "binary", "a": "C4sel", "b": "C4clim", "cond": "sel", "sided": "greater", "seeds": FULL_SEEDS, "group": "all",
     "label": "C4sel vs C4clim, deployed with the forecast-error estimate (Part 3)"},
    {"id": "H7", "kind": "drop_difference", "a": "C4true", "b": "C4sel", "sided": "greater", "seeds": FULL_SEEDS, "group": "all",
     "label": "the drop from true to forecast observation for C4true minus the same drop for C4sel (Part 2/3)"},
]
PERM_FLIPS = 20000
PERM_SEED = 0


# ───────────────────────────── statistics beyond pcv4_numbers ─────────────────────────────
def chi2_sf_1df(x: float) -> float:
    return math.erfc(math.sqrt(max(0.0, x) / 2.0))


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def one_sided(p_two: float, est: float, sided: str) -> float:
    """Turn a two-sided p into the stated one-sided p (half if the estimate has the claimed sign, else 1 - half)."""
    if sided == "two":
        return p_two
    half = p_two / 2.0
    agrees = est > 0 if sided == "greater" else est < 0
    return half if agrees else 1.0 - half


def stratified_mcnemar(tables: list[tuple[int, int, int, int]]) -> dict:
    """Matched-pairs CMH across strata (seeds): chi-square on the summed discordant counts, exact binomial beside it,
    the pooled difference with a Newcombe interval on the pooled table (equal strata sizes make this the MH average)."""
    a = sum(t[0] for t in tables); b = sum(t[1] for t in tables); c = sum(t[2] for t in tables); d = sum(t[3] for t in tables)
    m = b + c
    chi2 = (b - c) ** 2 / m if m else 0.0
    rec = paired_stats(a, b, c, d)
    rec.update({"strata": len(tables), "cmh_chi2": chi2, "cmh_p_two_sided": chi2_sf_1df(chi2) if m else 1.0,
                "exact_p_two_sided": mcnemar_exact(b, c), "test": "stratified_mcnemar_cmh_matched_pairs"})
    return rec


def paired_mean(diffs: list[float], sided: str, rng_seed: int = PERM_SEED) -> dict:
    """Mean of paired per-episode differences with a normal interval and a sign-flip permutation p (fixed RNG)."""
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_two_sided": float("nan"), "p": float("nan")}
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else float("nan")
    rng = random.Random(rng_seed)
    obs = abs(sum(diffs))
    hits = 0
    nz = [x for x in diffs if x != 0.0]
    for _ in range(PERM_FLIPS):
        s = sum(x if rng.random() < 0.5 else -x for x in nz)
        if abs(s) >= obs - 1e-12:
            hits += 1
    p_two = (hits + 1) / (PERM_FLIPS + 1)
    return {"n": n, "mean": mean, "se": se, "lo": mean - p4.Z95 * se, "hi": mean + p4.Z95 * se,
            "p_two_sided": p_two, "p": one_sided(p_two, mean, sided), "n_nonzero": len(nz),
            "test": f"sign-flip permutation, {PERM_FLIPS} flips, RNG seed {rng_seed}; normal 95 % interval on the paired mean"}


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down over the family members with a p-value; the others are reported as pending."""
    items = sorted((p, k) for k, p in pvals.items() if p is not None and not math.isnan(p))
    m = len(items)
    out, running, rejected = {}, 0.0, True
    for i, (p, k) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        rejected = rejected and adj <= alpha
        out[k] = {"p": p, "p_holm": adj, "reject": rejected, "rank": i + 1, "m": m}
    return out


# ───────────────────────────── cells ─────────────────────────────
CELL_RE = re.compile(r"hf5_s(\d+)_([A-Za-z0-9]+)_([a-z0-9_]+)_eval_rd_(sel|obstrue)\.json")


def load_cells(heldout: Path) -> dict[tuple[int, str, str, str], dict]:
    cells = {}
    for p in sorted(heldout.glob("hf5_s*_eval_rd_*.json")):
        m = CELL_RE.fullmatch(p.name)
        if not m or m.group(3) not in SITE_INFO:
            continue
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue  # a cell still being written
        eps = r.get("episodes") or []
        if not eps or r.get("n_episodes") != len(eps):
            continue
        key = (int(m.group(1)), m.group(2), m.group(4), m.group(3))
        cells[key] = {"file": p, "raw": r, "episodes": eps, "by_seed": {int(e["seed"]): bool(e["success"]) for e in eps},
                      "outcomes": [bool(e["success"]) for e in eps]}
    return cells


def aligned(ca: dict, cb: dict) -> tuple[list[bool], list[bool], bool]:
    """Outcomes of two cells on their common episode seeds (identical manifests give the full 100)."""
    common = [s for s in ca["by_seed"] if s in cb["by_seed"]]
    same = len(common) == len(ca["by_seed"]) == len(cb["by_seed"])
    return [ca["by_seed"][s] for s in common], [cb["by_seed"][s] for s in common], same


def cell_record(seed: int, tag: str, cond: str, site: str, c: dict) -> dict:
    r = c["raw"]
    n, k = len(c["outcomes"]), sum(c["outcomes"])
    lo, hi = wilson(k, n)
    reasons: dict[str, int] = {}
    for e in c["episodes"]:
        reasons[e.get("reason", "unknown")] = reasons.get(e.get("reason", "unknown"), 0) + 1
    steps_succ = [e["steps"] for e in c["episodes"] if e["success"]]
    return {
        "seed": seed, "tag": tag, "cond": cond, "site": site, "site_name": SITE_INFO[site]["name"], "regime": SITE_INFO[site]["regime"],
        "trained_on": SITE_INFO[site]["trained_on"], "n": n, "successes": k, "p": k / n, "wilson_lo": lo, "wilson_hi": hi,
        "mean_steps": float(sum(e["steps"] for e in c["episodes"]) / n),
        "mean_steps_success": float(sum(steps_succ) / len(steps_succ)) if steps_succ else float("nan"),
        "reasons": dict(sorted(reasons.items())), "observed": r.get("observed") or r.get("observed_profile"),
        "sigma_target": r.get("sigma_target"), "freq_hz": r.get("freq_hz"), "file": rel(c["file"]),
    }


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def pooled_record(seed: int, tag: str, cond: str, group: str, members: list[dict]) -> dict:
    rec = p4.pooled_record(seed, tag, group, members)
    rec["cond"] = cond
    return rec


def table_for(seed: int, a_tag: str, a_cond: str, b_tag: str, b_cond: str, group: str, cells: dict) -> dict | None:
    """The paired 2x2 table of A against B over a site group, with per-site differences."""
    a = b = c = d = 0
    sites, identical, site_diffs = [], True, {}
    for site in GROUPS[group]:
        ca, cb = cells.get((seed, a_tag, a_cond, site)), cells.get((seed, b_tag, b_cond, site))
        if ca is None or cb is None:
            continue
        sa, sb, same = aligned(ca, cb)
        if not same:
            identical = False
        if not sa:
            continue
        a += sum(x and y for x, y in zip(sa, sb)); b += sum(x and not y for x, y in zip(sa, sb))
        c += sum((not x) and y for x, y in zip(sa, sb)); d += sum((not x) and (not y) for x, y in zip(sa, sb))
        sites.append(site)
        site_diffs[site] = (sum(sa) - sum(sb)) / len(sa)
    if not sites:
        return None
    return {"table": (a, b, c, d), "sites": sites, "complete": len(sites) == len(GROUPS[group]), "identical": identical, "site_diffs": site_diffs}


def contrast_record(seed: int, a_tag: str, a_cond: str, b_tag: str, b_cond: str, label: str, group: str, cells: dict) -> dict | None:
    t = table_for(seed, a_tag, a_cond, b_tag, b_cond, group, cells)
    if t is None:
        return None
    rec = {"seed": seed, "a": a_tag, "a_cond": a_cond, "b": b_tag, "b_cond": b_cond, "cond": a_cond if a_cond == b_cond else f"{a_cond}/{b_cond}",
           "label": label, "group": group, "sites": t["sites"], "n_sites": len(t["sites"]), "complete": t["complete"], "episodes_identical": t["identical"]}
    rec.update(paired_stats(*t["table"]))
    rec["mean_site_rate_diff"] = sum(t["site_diffs"].values()) / len(t["site_diffs"])
    rec["site_diffs"] = t["site_diffs"]
    return rec


# ───────────────────────────── stages, gates and clock ─────────────────────────────
def load_gate_params(configs: Path, exp: str, stage_name: str) -> dict:
    p = configs / f"{exp}.json"
    try:
        cfg = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    stages = cfg.get("curriculum", {}).get("stages", cfg.get("stages", []))
    st = next((s for s in stages if s.get("name") == stage_name), None)
    if st is None:
        return {}
    return {"gate_lcb_threshold": st.get("success_threshold"), "gate_n_episodes": st.get("n_eval_episodes"),
            "gate_min_timesteps": st.get("min_timesteps"), "gate_rule": st.get("promotion_rule"), "gate_min_reward": st.get("min_reward")}


def stage_dir_for(results: Path, seed: int, tag: str, completed_only: bool = True) -> Path | None:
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


def build_stages(results: Path, configs: Path, seed: int) -> tuple[list[dict], dict[str, list[dict]], dict[str, float]]:
    """The stage table for one seed (measured clock), the gate curves, and the curriculum's clock ends."""
    stages, curves = [], {}
    clock_end: dict[str, float] = {}
    spherical = [t for t in ("S1", "S2", "S3") if stage_dir_for(results, seed, t) is not None]
    sph_steps = {t: json.loads((stage_dir_for(results, seed, t) / "stage_state.json").read_text())["timesteps_used"] for t in spherical}
    total_sph = sum(sph_steps.values()) or 1
    sph_hours = p4.experiment_hours(results, seed, SPHERICAL_EXP) if len(spherical) == 3 else None
    cum = 0.0
    for tag in CURRICULUM + list(CONTROLS):
        d = stage_dir_for(results, seed, tag)
        if d is None:
            continue
        st = json.loads((d / "stage_state.json").read_text())
        hist = read_eval_history(d)
        curves[tag] = hist
        gate_step = next((h["stage_step"] for h in hist if h["promoted"]), None)
        exp, _ = STAGE_DIRS[tag]
        if tag in sph_steps:
            hours = sph_hours * sph_steps[tag] / total_sph if sph_hours is not None else None
            source = (f"measured block: {SPHERICAL_EXP} elapsed_hours {sph_hours:.2f} h for S1-S3, split by steps" if sph_hours is not None
                      else "spherical block incomplete")
        else:
            hours = p4.experiment_hours(results, seed, exp)
            source = f"results/v32/{exp}/seed_{seed}/results_summary.json elapsed_hours" if hours is not None else "missing"
        parent = CONTROLS.get(tag)
        if tag in CURRICULUM:
            start_clock = cum
            if hours is not None:
                cum += hours
                clock_end[tag] = cum
            end_clock = cum if hours is not None else None
        else:
            before = CURRICULUM[CURRICULUM.index(parent) - 1] if parent in CURRICULUM else None
            start_clock = clock_end.get(before)
            end_clock = start_clock + hours if (start_clock is not None and hours is not None) else None
        gate = load_gate_params(configs, exp, st["stage_name"])
        stages.append({
            "seed": seed, "tag": tag, "label": STAGE_LABEL.get(tag, tag), "stage_name": st["stage_name"], "experiment": exp,
            "stage_index": st["stage_index"], "stage_start_timesteps": st["stage_start_timesteps"], "timesteps_used": st["timesteps_used"],
            "final_global_timesteps": st["final_global_timesteps"], "cap_timesteps": st["max_timesteps"], "hit_cap": st["timesteps_used"] >= st["max_timesteps"],
            "gate_final_success": st["success_rate"], "gate_best_success": st["best_success_rate"], "promoted": bool(st["promoted"]),
            "gate_passed_at_stage_step": gate_step, **gate,
            "hours": hours, "hours_source": source, "clock_start_h": start_clock, "clock_end_h": end_clock,
            "rate_steps_per_s": (st["timesteps_used"] / (hours * 3600.0)) if hours else None,
            "in_curriculum": tag in CURRICULUM, "control_of": parent, "stage_dir": str(d.relative_to(REPO)),
        })
    return stages, curves, clock_end


def direct_block(results: Path, configs: Path, seed: int, arm: str, clock_end: dict[str, float]) -> dict:
    """One direct baseline: its run, every checkpoint with its design clock, and the equal-clock matches."""
    exp, prefix, mode = DIRECT_ARMS[arm]
    out: dict = {"seed": seed, "arm": arm, "experiment": exp, "mode": mode, "available": False, "completed": False, "clock_matches": []}
    d = stage_dir_for(results, seed, arm, completed_only=False)
    if d is None:
        return out
    st = json.loads((d / "stage_state.json").read_text())
    hist = read_eval_history(d)
    used = st.get("timesteps_used")  # written at completion; a running stage reports its progress file instead
    if used is None:
        try:
            used = int(json.loads((d / "progress.json").read_text())["stage_step"])
        except (OSError, ValueError, KeyError, TypeError):
            used = hist[-1]["stage_step"] if hist else 0
    hours = p4.experiment_hours(results, seed, exp) if st.get("completed") else None
    if hours:
        rate = used / (hours * 3600.0)
        rate_source = "results_summary elapsed_hours"
    elif hist:
        rate = hist[-1]["stage_step"] / hist[-1]["wall_time_s"]
        rate_source = "eval_history wall_time_s (run in progress)"
    else:
        rate, rate_source = None, "unknown"
    ckpts = []
    ck_dir = d / "checkpoints"
    files = {int(m.group(1)): p for p in (sorted(ck_dir.glob("ckpt_*_steps.zip")) if ck_dir.exists() else [])
             if (m := re.fullmatch(r"ckpt_(\d+)_steps\.zip", p.name))}
    if st.get("completed") and (d / "model.zip").exists():
        files[used] = d / "model.zip"
    for steps, path in sorted(files.items()):
        tag = f"{arm}{steps // 1_000_000}M" if steps % 1_000_000 == 0 else None
        ckpts.append({"tag": tag, "steps": steps, "clock_h_design": steps / rate / 3600.0 if rate else None,
                      "wall_time_logged_h": next((h["wall_time_s"] / 3600.0 for h in hist if h["stage_step"] == steps), None),
                      "gate_success_at_step": next((h["success"] for h in hist if h["stage_step"] == steps), None),
                      "file": str(path.relative_to(REPO)), "is_final": path.name == "model.zip"})
    gate = load_gate_params(configs, exp, st["stage_name"])
    out.update({"available": True, "completed": bool(st.get("completed")), "stage_name": st["stage_name"], "timesteps_used": used,
                "cap_timesteps": st["max_timesteps"], "elapsed_h": hours, "rate_steps_per_s": rate, "rate_source": rate_source,
                "gate_final_success": st.get("success_rate"), "gate_best_success": st.get("best_success_rate"), "promoted": bool(st.get("promoted")),
                "gate_min_success": min((h["success"] for h in hist), default=None), "gate_max_success": max((h["success"] for h in hist), default=None),
                **gate, "checkpoints": ckpts, "gate_curve": hist, "stage_dir": str(d.relative_to(REPO)),
                "clock_note": "clock_h_design maps steps to hours at the run's mean rate; the curriculum clock is the measured sum of its stages"})
    # equal-clock matches: the checkpoint at or below the curriculum's clock, plus the nearest
    match_tags = CURRICULUM[2:] if arm == "D" else CURRICULUM[2:CURRICULUM.index(RI_END) + 1]
    for ctag in match_tags:
        if ctag not in clock_end or not rate:
            continue
        target = clock_end[ctag] * 3600.0 * rate
        below = [c for c in ckpts if c["steps"] <= target]
        nearest = min(ckpts, key=lambda c: abs(c["steps"] - target)) if ckpts else None
        out["clock_matches"].append({
            "curriculum_tag": ctag, "curriculum_clock_h": clock_end[ctag], "equal_clock_steps": target,
            "checkpoint_below": below[-1]["tag"] if below else None, "checkpoint_nearest": nearest["tag"] if nearest else None,
            "checkpoint_below_steps": below[-1]["steps"] if below else None, "checkpoint_nearest_steps": nearest["steps"] if nearest else None,
            "run_reaches_equal_clock": used >= target,
            "shortfall_steps": max(0.0, target - used),
        })
    return out


# ───────────────────────────── the pre-registered family ─────────────────────────────
def direct_tags_present(cells: dict, seed: int, arm: str, cond: str) -> list[str]:
    return sorted({k[1] for k in cells if k[0] == seed and k[2] == cond and re.fullmatch(arm + r"\d+M", k[1])},
                  key=lambda t: int(re.fullmatch(arm + r"(\d+)M", t).group(1)))


def equal_clock_tag(direct: dict, ctag: str) -> str | None:
    m = next((x for x in direct.get("clock_matches", []) if x["curriculum_tag"] == ctag), None)
    return (m or {}).get("checkpoint_below")


def final_direct_tag(direct: dict) -> str | None:
    if not direct.get("completed"):
        return None
    fin = next((c for c in direct["checkpoints"] if c["is_final"]), None)
    return fin["tag"] if fin else None


def family_member(h: dict, seeds_present: list[int], cells: dict, directs: dict) -> dict:
    """One claim: per-seed estimates and the across-seed test, from whatever seeds have the cells."""
    rec = {"id": h["id"], "label": h["label"], "kind": h["kind"], "sided": h["sided"], "planned_seeds": h["seeds"], "per_seed": [], "note": ""}
    tables, diffs_all = [], []
    for seed in seeds_present:
        if h["kind"] in ("binary", "binary_equal_clock", "binary_direct_final"):
            if h["kind"] == "binary":
                b_tag = h["b"]
            elif h["kind"] == "binary_equal_clock":
                b_tag = equal_clock_tag(directs.get(str(seed), {}).get(h["arm"], {}), h["match"])
            else:
                b_tag = final_direct_tag(directs.get(str(seed), {}).get(h["arm"], {}))
            if b_tag is None:
                continue
            t = table_for(seed, h["a"], h["cond"], b_tag, h["cond"], h.get("group", "all"), cells)
            if t is None or not t["complete"]:
                continue
            a, b, c, d = t["table"]
            ps = paired_stats(a, b, c, d)
            rec["per_seed"].append({"seed": seed, "b": b_tag, "diff": ps["diff"], "lo": ps["diff_lo"], "hi": ps["diff_hi"],
                                    "p_two_sided": ps["mcnemar_p"], "p": one_sided(ps["mcnemar_p"], ps["diff"], h["sided"]), "n": ps["n"]})
            tables.append(t["table"])
        elif h["kind"] == "mean_vs_site_specific":
            diffs = []
            ok = True
            for site in GROUPS[h["group"]]:
                ca = cells.get((seed, h["a"], h["cond"], site))
                singles = [cells.get((seed, t, h["cond"], site)) for t in SITE_SPECIFIC]
                if ca is None or any(s is None for s in singles):
                    ok = False
                    break
                for ep, ya in ca["by_seed"].items():
                    ys = [s["by_seed"].get(ep) for s in singles]
                    if any(y is None for y in ys):
                        ok = False
                        break
                    diffs.append(float(ya) - sum(float(y) for y in ys) / len(ys))
            if not ok or not diffs:
                continue
            pm = paired_mean(diffs, h["sided"])
            rec["per_seed"].append({"seed": seed, "diff": pm["mean"], "lo": pm["lo"], "hi": pm["hi"], "p_two_sided": pm["p_two_sided"], "p": pm["p"], "n": pm["n"]})
            diffs_all.extend(diffs)
        elif h["kind"] == "drop_difference":
            diffs = []
            ok = True
            for site in GROUPS[h["group"]]:
                cs = {(t, c): cells.get((seed, t, c, site)) for t in (h["a"], h["b"]) for c in CONDITIONS}
                if any(v is None for v in cs.values()):
                    ok = False
                    break
                for ep in cs[(h["a"], "obstrue")]["by_seed"]:
                    try:
                        drop_a = float(cs[(h["a"], "obstrue")]["by_seed"][ep]) - float(cs[(h["a"], "sel")]["by_seed"][ep])
                        drop_b = float(cs[(h["b"], "obstrue")]["by_seed"][ep]) - float(cs[(h["b"], "sel")]["by_seed"][ep])
                    except KeyError:
                        ok = False
                        break
                    diffs.append(drop_a - drop_b)
            if not ok or not diffs:
                continue
            pm = paired_mean(diffs, h["sided"])
            rec["per_seed"].append({"seed": seed, "diff": pm["mean"], "lo": pm["lo"], "hi": pm["hi"], "p_two_sided": pm["p_two_sided"], "p": pm["p"], "n": pm["n"]})
            diffs_all.extend(diffs)
    rec["seeds_present"] = [r["seed"] for r in rec["per_seed"]]
    rec["n_seeds"] = len(rec["per_seed"])
    rec["all_planned_seeds_present"] = all(s in rec["seeds_present"] for s in h["seeds"])
    if not rec["per_seed"]:
        rec["status"] = "pending"
        return rec
    signs = [r["diff"] > 0 if h["sided"] != "less" else r["diff"] < 0 for r in rec["per_seed"]]
    rec["per_seed_sign_agreement"] = all(signs) if h["sided"] != "two" else len({r["diff"] > 0 for r in rec["per_seed"]}) == 1
    rec["mean_of_seed_diffs"] = sum(r["diff"] for r in rec["per_seed"]) / len(rec["per_seed"])
    k = sum(signs)
    rec["sign_test_p_one_sided"] = sum(math.comb(len(signs), i) for i in range(k, len(signs) + 1)) / 2 ** len(signs)
    if tables:
        s = stratified_mcnemar(tables)
        rec["across_seeds"] = {**s, "p": one_sided(s["cmh_p_two_sided"], s["diff"], h["sided"]), "p_exact": one_sided(s["exact_p_two_sided"], s["diff"], h["sided"])}
    else:
        pm = paired_mean(diffs_all, h["sided"])
        rec["across_seeds"] = {**pm, "strata": len(rec["per_seed"]), "diff": pm["mean"], "diff_lo": pm["lo"], "diff_hi": pm["hi"]}
    rec["status"] = "complete" if rec["all_planned_seeds_present"] else f"interim ({rec['n_seeds']} of {len(h['seeds'])} seeds)"
    return rec


def verdicts(family: list[dict]) -> None:
    pv = {f["id"]: f["across_seeds"]["p"] for f in family if f.get("across_seeds")}
    hm = holm(pv)
    for f in family:
        if f["id"] not in hm:
            f["holm"] = None
            f["verdict"] = "pending"
            continue
        f["holm"] = hm[f["id"]]
        if f["holm"]["reject"] and f.get("per_seed_sign_agreement"):
            f["verdict"] = "supported"
        elif f["holm"]["reject"]:
            f["verdict"] = "replicated but heterogeneous"
        else:
            f["verdict"] = "not supported"
        if not f["all_planned_seeds_present"]:
            f["verdict"] += " (interim)"


# ───────────────────────────── assembly ─────────────────────────────
def build(heldout: Path = HELDOUT, results: Path = RESULTS, configs: Path = CONFIGS) -> dict:
    cells = load_cells(heldout)
    seeds = sorted({k[0] for k in cells} | {s for s in EXPECTED_SEEDS if (results / SPHERICAL_EXP / f"seed_{s}").exists()})
    out: dict = {
        "design": {
            "programme": "pcv5 (fixed encoding: 24 depths x 3 channels, idealised stages observe zeros)",
            "yardstick": "full mode (PE solved every step over the real seabed), 15 Hz, source level 190 dB, nine sites, 2025 held-out "
                         "block, 100 episodes per site, identical episode seeds, deterministic actions, final checkpoint of each stage",
            "conditions": COND_LABEL, "primary_condition": PRIMARY_COND,
            "sites": [{"slug": s, "name": SITE_INFO[s]["name"], "regime": SITE_INFO[s]["regime"], "trained_on": SITE_INFO[s]["trained_on"]} for s in SITE_ORDER],
            "groups": GROUPS, "curriculum": CURRICULUM, "ri_block_end": RI_END, "controls": CONTROLS, "site_specific": SITE_SPECIFIC, "dose": DOSE,
            "direct_arms": {k: {"experiment": v[0], "mode": v[2]} for k, v in DIRECT_ARMS.items()},
            "stage_labels": STAGE_LABEL, "full_mode_seeds": FULL_SEEDS, "range_independent_seeds": RI_SEEDS,
            "clock": CLOCK_NOTE,
            "statistics": {"interval": "Wilson 95 %", "paired_difference_ci": "Newcombe (1998) method 10, 95 %",
                           "paired_test": "exact two-sided McNemar on the discordant pairs",
                           "across_seeds": "matched-pairs CMH (stratified McNemar) with per-seed sign agreement; Holm over H1-H7",
                           "mean_contrasts": f"sign-flip permutation ({PERM_FLIPS} flips, RNG seed {PERM_SEED}), normal interval"},
            "prereg": "PREREG_statistics_2026-11-01.md",
        },
        "seeds": seeds, "cells": [], "pooled": [], "contrasts": [], "cross_condition": [], "home_site": [], "family": [],
        "stages": [], "gate_curves": {}, "clock_end": {}, "direct": {}, "status": {},
    }
    tags_present = sorted({k[1] for k in cells}, key=tag_sort_key)
    out["tags_present"] = tags_present
    for seed in seeds:
        for tag in tags_present:
            for cond in CONDITIONS:
                for site in SITE_ORDER:
                    c = cells.get((seed, tag, cond, site))
                    if c is not None:
                        out["cells"].append(cell_record(seed, tag, cond, site, c))
    by_key = {(c["seed"], c["tag"], c["cond"], c["site"]): c for c in out["cells"]}
    for seed in seeds:
        for tag in tags_present:
            for cond in CONDITIONS:
                for group, members in GROUPS.items():
                    ms = [by_key[(seed, tag, cond, s)] for s in members if (seed, tag, cond, s) in by_key]
                    if ms:
                        out["pooled"].append(pooled_record(seed, tag, cond, group, ms))
    # stages, clock and the direct arms first: the direct contrasts need the equal-clock tags
    for seed in seeds:
        stages, curves, clock_end = build_stages(results, configs, seed)
        out["stages"].extend(stages)
        out["gate_curves"][str(seed)] = curves
        out["clock_end"][str(seed)] = clock_end
        out["direct"][str(seed)] = {arm: direct_block(results, configs, seed, arm, clock_end) for arm in DIRECT_ARMS}
    groups6 = ("all", "deep", "shelf", "shallow", "training", "heldout")
    for seed in seeds:
        for a_tag, b_tag, label, conds in CONTRASTS:
            for cond in conds:
                for group in groups6:
                    rec = contrast_record(seed, a_tag, cond, b_tag, cond, label, group, cells)
                    if rec is not None:
                        out["contrasts"].append(rec)
        # against every direct checkpoint scored, flagged when it is the equal-clock one
        for arm in DIRECT_ARMS:
            dblk = out["direct"][str(seed)][arm]
            eq = {m["checkpoint_below"]: m["curriculum_tag"] for m in dblk.get("clock_matches", []) if m["checkpoint_below"]}
            fin = final_direct_tag(dblk)
            for dtag in direct_tags_present(cells, seed, arm, PRIMARY_COND):
                a_tags = ["C4sel", "C3", "C2"] if arm == "D" else ["C2", "C4sel"]
                for a_tag in a_tags:
                    note = []
                    if eq.get(dtag) == a_tag:
                        note.append("equal clock")
                    if dtag == fin:
                        note.append("direct run's end")
                    label = f"{a_tag} vs {dtag} ({'; '.join(note) if note else 'checkpoint'})"
                    for group in groups6:
                        rec = contrast_record(seed, a_tag, PRIMARY_COND, dtag, PRIMARY_COND, label, group, cells)
                        if rec is not None:
                            rec["equal_clock_for"] = eq.get(dtag)
                            rec["direct_arm"] = arm
                            out["contrasts"].append(rec)
        # the same policy under the two deployment conditions: what the estimate costs against the truth
        for tag in tags_present:
            for group in groups6:
                rec = contrast_record(seed, tag, "obstrue", tag, "sel", f"{tag}: true profile observed vs forecast-error estimate observed", group, cells)
                if rec is not None:
                    out["cross_condition"].append(rec)
        # site-specific policies on their home site against the generalised policy, and away from home
        for stag, home in SITE_SPECIFIC.items():
            for cond in CONDITIONS:
                ca, cb = cells.get((seed, "C2", cond, home)), cells.get((seed, stag, cond, home))
                if ca is None or cb is None:
                    continue
                sa, sb, same = aligned(ca, cb)
                a = sum(x and y for x, y in zip(sa, sb)); b = sum(x and not y for x, y in zip(sa, sb))
                c = sum((not x) and y for x, y in zip(sa, sb)); d = sum((not x) and (not y) for x, y in zip(sa, sb))
                rec = {"seed": seed, "cond": cond, "site_specific": stag, "home": home, "a": "C2", "b": stag, "where": "home", "episodes_identical": same}
                rec.update(paired_stats(a, b, c, d))
                out["home_site"].append(rec)
                away = contrast_record(seed, "C2", cond, stag, cond, f"C2 vs {stag} at the held-out sites", "heldout", cells)
                if away is not None:
                    out["home_site"].append({**away, "site_specific": stag, "home": home, "where": "heldout"})
    # the pre-registered family across seeds
    out["family"] = [family_member(h, seeds, cells, out["direct"]) for h in FAMILY]
    verdicts(out["family"])
    # status: what is still owed, per seed
    status = {}
    all_tags = CURRICULUM + list(CONTROLS)
    for seed in sorted(set(seeds) | set(EXPECTED_SEEDS)):
        hf = {}
        for cond in CONDITIONS:
            complete, partial, absent = [], {}, []
            for tag in all_tags:
                have = [s for s in SITE_ORDER if (seed, tag, cond, s) in cells]
                if len(have) == len(SITE_ORDER):
                    complete.append(tag)
                elif have:
                    partial[tag] = {"have": have, "missing": [s for s in SITE_ORDER if s not in have]}
                else:
                    absent.append(tag)
            direct_done = {arm: [t for t in direct_tags_present(cells, seed, arm, cond)
                                 if all((seed, t, cond, s) in cells for s in SITE_ORDER)] for arm in DIRECT_ARMS}
            hf[cond] = {"complete": complete, "partial": partial, "absent": absent, "direct_checkpoints_complete": direct_done}
        stage_tags = [s["tag"] for s in out["stages"] if s["seed"] == seed]
        running = [t for t in all_tags if t not in stage_tags and stage_dir_for(results, seed, t, completed_only=False) is not None]
        dstat = {arm: ("complete" if out["direct"].get(str(seed), {}).get(arm, {}).get("completed") else
                       "running" if out["direct"].get(str(seed), {}).get(arm, {}).get("available") else "absent") for arm in DIRECT_ARMS}
        status[str(seed)] = {"hf": hf, "stages_found": stage_tags, "stages_in_progress": running,
                             "stages_missing": [t for t in all_tags if t not in stage_tags and t not in running], "direct": dstat,
                             "n_cells": sum(1 for k in cells if k[0] == seed)}
    out["status"] = status
    return r6(out)


def tag_sort_key(tag: str) -> tuple:
    if tag in CURRICULUM:
        return (0, CURRICULUM.index(tag), tag)
    if tag in CONTROLS:
        return (1, list(CONTROLS).index(tag), tag)
    m = re.fullmatch(r"(D|DRI)(\d+)M", tag)
    if m:
        return (2 if m.group(1) == "D" else 3, int(m.group(2)), tag)
    return (4, 0, tag)


def condition_view(num: dict, cond: str) -> dict:
    """One condition in the pcv4_numbers.json layout (tags only), for the pcv4 figure and macro scripts."""
    cells = [c for c in num["cells"] if c["cond"] == cond]
    tags = sorted({c["tag"] for c in cells}, key=tag_sort_key)
    return {"design": {**num["design"], "condition": cond, "condition_label": COND_LABEL[cond], "expected_seeds": EXPECTED_SEEDS},
            "seeds": num["seeds"], "tags_present": tags, "cells": cells,
            "pooled": [p for p in num["pooled"] if p["cond"] == cond],
            "contrasts": [c for c in num["contrasts"] if c["cond"] == cond],
            "stages": num["stages"], "direct": num["direct"], "gate_curves": num["gate_curves"], "clock_end": num["clock_end"],
            "family": num["family"], "status": num["status"]}


# ───────────────────────────── stdout summary ─────────────────────────────
def fmt_ci(lo, hi) -> str:
    return f"[{100 * lo:+5.1f}, {100 * hi:+5.1f}]" if lo is not None and hi is not None else "[  --  ,  --  ]"


def print_summary(num: dict) -> None:
    short = {s: SITE_INFO[s]["name"] for s in SITE_ORDER}
    short["indian_ocean"] = "Indian Ocean"
    for seed in num["seeds"]:
        for cond in CONDITIONS:
            cells = {(c["tag"], c["site"]): c for c in num["cells"] if c["seed"] == seed and c["cond"] == cond}
            pooled = {(p["tag"], p["group"]): p for p in num["pooled"] if p["seed"] == seed and p["cond"] == cond}
            tags = [t for t in num["tags_present"] if any(k[0] == t for k in cells)]
            if not tags:
                continue
            print(f"\n=== seed {seed}, {COND_LABEL[cond]}: high-fidelity success (%), 100 episodes per site; pooled columns Wilson 95 % ===")
            print(f"{'policy':9s}" + "".join(f"{short[s][:12]:>13s}" for s in SITE_ORDER) + "".join(f"{g:>17s}" for g in ("deep", "shelf", "shallow", "all")))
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
        rows = [c for c in num["contrasts"] if c["seed"] == seed and c["group"] == "all"]
        if rows:
            print(f"\n--- seed {seed}: paired contrasts pooled over the nine sites, percentage points [Newcombe 95 %], exact McNemar p ---")
            print(f"{'A vs B':22s}{'cond':8s}{'n':>5s}{'A':>6s}{'B':>6s}{'diff':>7s}{'95 % CI':>16s}{'p':>9s}  A+/B+  label")
            for c in rows:
                print(f"{c['a'] + ' vs ' + c['b']:22s}{c['cond']:8s}{c['n']:5d}{100 * c['p_a']:6.1f}{100 * c['p_b']:6.1f}{100 * c['diff']:+7.1f}"
                      f"   {fmt_ci(c['diff_lo'], c['diff_hi'])}{c['mcnemar_p']:9.4f}  {c['a_only']:3d}/{c['b_only']:3d}  {c['label']}"
                      + ("" if c["complete"] else "   (incomplete)") + ("" if c["episodes_identical"] else "   EPISODES DIFFER"))
            xs = [c for c in num["cross_condition"] if c["seed"] == seed and c["group"] == "all"]
            if xs:
                print(f"\n--- seed {seed}: the same policy, true profile observed minus forecast-error estimate observed (all sites) ---")
                for c in xs:
                    print(f"{c['a']:9s} true {100 * c['p_a']:5.1f}  estimate {100 * c['p_b']:5.1f}  drop {100 * c['diff']:+6.1f} {fmt_ci(c['diff_lo'], c['diff_hi'])}  p={c['mcnemar_p']:.4f}")
            hs = [h for h in num["home_site"] if h["seed"] == seed and h["cond"] == PRIMARY_COND]
            if hs:
                print(f"\n--- seed {seed}: site-specific policies against C2 (estimate observed): at home, and at the five held-out sites ---")
                for h in hs:
                    print(f"C2 vs {h['b']:9s} {h['where']:8s} C2 {100 * h['p_a']:5.1f}  {h['b']} {100 * h['p_b']:5.1f}  diff {100 * h['diff']:+6.1f} {fmt_ci(h['diff_lo'], h['diff_hi'])}  p={h['mcnemar_p']:.4f}")
        stages = [s for s in num["stages"] if s["seed"] == seed]
        if stages:
            print(f"\n--- seed {seed}: stage table (gate in the stage's own environment; measured clock) ---")
            print(f"{'stage':9s}{'steps(M)':>9s}{'cap(M)':>7s}{'final':>6s}{'best':>5s}{'gate@M':>8s}{'promoted':>9s}{'thr':>5s}{'n':>4s}{'hours':>7s}{'rate':>7s}{'clock_end':>10s}  note")
            for s in stages:
                g = f"{s['gate_passed_at_stage_step'] / 1e6:.1f}" if s["gate_passed_at_stage_step"] else "no"
                note = ("control of " + s["control_of"]) if s["control_of"] else ("HIT CAP" if s["hit_cap"] else "")
                nan = float("nan")
                print(f"{s['tag']:9s}{s['timesteps_used'] / 1e6:9.1f}{s['cap_timesteps'] / 1e6:7.0f}{pct(s['gate_final_success']):>6s}{pct(s['gate_best_success']):>5s}"
                      f"{g:>8s}{str(s['promoted']):>9s}{(s.get('gate_lcb_threshold') or nan):5.2f}{str(s.get('gate_n_episodes') or '--'):>4s}"
                      f"{(s['hours'] if s['hours'] is not None else nan):7.2f}{(s['rate_steps_per_s'] or nan):7.0f}{(s['clock_end_h'] if s['clock_end_h'] is not None else nan):10.2f}  {note}")
        for arm, d in num["direct"].get(str(seed), {}).items():
            if d.get("available"):
                print(f"\n--- seed {seed}: direct baseline {arm} ({d['mode']} mode), {d['timesteps_used'] / 1e6:.1f}M of {d['cap_timesteps'] / 1e6:.0f}M steps, "
                      f"{'complete' if d['completed'] else 'RUNNING'}, {(d['elapsed_h'] or float('nan')):.1f} h, {(d['rate_steps_per_s'] or float('nan')):.0f} steps/s ({d['rate_source']}) ---")
                for m in d["clock_matches"]:
                    print(f"  equal clock for {m['curriculum_tag']:6s} at {m['curriculum_clock_h']:5.1f} h = {m['equal_clock_steps'] / 1e6:5.1f}M steps -> checkpoint {m['checkpoint_below'] or '--'}"
                          + ("" if m["run_reaches_equal_clock"] else f"   RUN SHORT BY {m['shortfall_steps'] / 1e6:.1f}M"))
                scored = [c for c in d["checkpoints"] if c["tag"] and any(p["seed"] == seed and p["tag"] == c["tag"] and p["group"] == "all" for p in num["pooled"])]
                for c in scored:
                    hf = [p for p in num["pooled"] if p["seed"] == seed and p["tag"] == c["tag"] and p["group"] == "all"]
                    print(f"  {c['tag']:8s} {c['steps'] / 1e6:5.1f}M  clock {(c['clock_h_design'] or float('nan')):5.1f} h  gate {pct(c['gate_success_at_step'])} %  HF pooled: "
                          + ", ".join(f"{p['cond']} {pct(p['p'])} %" for p in hf))
    print("\n=== pre-registered family (Holm over the members with data; one-sided unless stated) ===")
    for f in num["family"]:
        a = f.get("across_seeds") or {}
        est = a.get("diff", a.get("mean"))
        print(f"{f['id']} {f['verdict']:34s} seeds {f.get('seeds_present') or '-'}  est {100 * est:+6.1f} pp  {fmt_ci(a.get('diff_lo', a.get('lo')), a.get('diff_hi', a.get('hi')))}"
              f"  p={a.get('p', float('nan')):.4f}  Holm p={(f.get('holm') or {}).get('p_holm', float('nan')):.4f}  signs agree={f.get('per_seed_sign_agreement')}  {f['label']}"
              if est is not None else f"{f['id']} pending  {f['label']}")
    print("\n--- status ---")
    for seed, st in num["status"].items():
        sel = st["hf"][PRIMARY_COND]
        print(f"seed {seed}: {st['n_cells']} cells; [sel] complete {sel['complete'] or '-'}; partial {list(sel['partial']) or '-'};"
              f" stages found {st['stages_found'] or '-'}; in progress {st['stages_in_progress'] or '-'}; direct {st['direct']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--heldout-dir", type=Path, default=HELDOUT)
    ap.add_argument("--results-root", type=Path, default=RESULTS)
    ap.add_argument("--configs", type=Path, default=CONFIGS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    num = build(args.heldout_dir, args.results_root, args.configs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(num, indent=1) + "\n")
    for cond in CONDITIONS:
        (args.out.parent / f"{args.out.stem}_{cond}.json").write_text(json.dumps(condition_view(num, cond), indent=1) + "\n")
    if not args.quiet:
        print_summary(num)
    print(f"\nwrote {args.out} ({len(num['cells'])} cells, {len(num['contrasts'])} contrast rows, {len(num['stages'])} stage rows, "
          f"{sum(1 for f in num['family'] if f['verdict'] != 'pending')} of {len(num['family'])} claims with data)")


if __name__ == "__main__":
    main()
