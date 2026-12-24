#!/usr/bin/env python3
"""Single-site training curves and the two curriculum-construction tests of Paper C (21 Nov 2026; topic "sitecurves").

Question: how fast was training at each site alone, and does the record hold a negative result of training "in the
wrong site 0"? The record holds two tests that sentence could mean; both are analysed, neither is assumed.

  Test A  Stage 0 in the wrong water. Stage 1 at one site alone (range-independent, median profile, flat seabed) after
          Stage 0 under spherical spreading in the water of that site with a flat seabed at the site depth
          (cur5_s0x_<site>), against the same Stage 1 after Stage 0 in the homogeneous 3900 m domain (cur5_s1x_<site>;
          ATL3: cur5_s0s1). The two arms differ in the water of Stage 0 alone (build_cur5_configs.py, comment of
          11 Nov 2026). Seeds 42 to 44; a seed number is the only link between the two starts of a pair.
  Test B  The single-site stage at the wrong site. Nine-site training started from the final Stage 1 policy of one of
          the eight other sites in place of ATL3, with no Stage 2: cur5_s3f1x_<site> (range-dependent, the Stage 3
          environment and PPO selection, 30 M budget) and cur5_s4bf1x_<site> (range-independent with the estimate
          observed, the Stage 4b environment and PPO selection, 200 M budget). The start is the Stage 1 policy of
          cur5_s1x_<site> at promotion, or at the 10^8-step cap where promotion was not reached (stage_state.json
          "promoted_by": budget). The start sites are compared with each other at equal stage steps (the designed
          contrast: one factor). The record holds NO run of either arm from Stage 1 at ATL3, so every ATL3 reference
          differs in a second factor, named in "test_b.references" and on the console.

Rules (unchanged from the scripts they come from; nothing is run, only records are read):
  run of record   paper_sitespec.run_of_record (lineage, restart, moved);
  lineage, grid, level, time   paper_budget.lineage, on_grid, level (mean of the last four grid evaluations at or
                  before a step, for a run that reached it) and elapsed (wall time between consecutive evaluations of
                  one process, summed along the lineage; a lower bound on wall-clock time; node and load dependent);
  Stage 1 result  paper_sitespec.stage_one_record: steps to the promotion threshold (stop_reason "gate"), or the mean
                  training success of the last ten grid evaluations of a run that ended at the step cap;
  chain hours     hours of a stage plus the hours of every earlier stage up to the step at which the next one started
                  (global step minus stage step of the first evaluation), as fig_paper_compute.py;
  intervals       two-sided 95 % t intervals. Test A, steps: the unit is the SITE (log ratio of steps, site depth over
                  homogeneous, averaged over the seeds on which both starts reached the threshold; sites with all three
                  pairs); per site the unit is the seed (2 degrees of freedom). Test A, success below the threshold:
                  the unit is the site (three sites), per site the seed. Test B: the unit is the SEED (the runs of one
                  seed share the two evaluation episode sets across start sites), differences taken within a seed.
                  "Resolved" means the interval excludes zero (a ratio: excludes one).

Reads   the frozen training record (MARLIN_RECORD_ROOT overrides), the configurations as run (cur5_*.json),
        output/paper_sitespec.json (single-site Stage 3 state and set hours) and output/paper_budget.json (checks).
Writes  output/paper_sitecurves.json (every number and every drawn curve; read by figures/fig_paper_sitecurves.py) and
        <manuscript>/numbers_paper_sitecurves.tex (prefix psc; \\newcommand with \\xspace and \\newif flags only).
Prints  every tested statement with HOLDS or FAILS; a FAILS means sections_new/fig_sitecurves.tex must be revised.
Usage   python3 paper_sitecurves.py        (no arguments)
"""
from __future__ import annotations

import json
import math
import statistics as S
from pathlib import Path

import paper_budget as B
import paper_records as R
import paper_sitespec as PS

HERE = Path(__file__).resolve().parent
PAPER = PS.PAPER
CFG = B.CFG
OUT_JSON = HERE / "output" / "paper_sitecurves.json"
OUT_TEX = PAPER / "numbers_paper_sitecurves.tex"
SEEDS = (42, 43, 44)
SITES = list(PS.SITE_ORDER)                       # order of the text and the figure
OTHER = [s for s in SITES if s != "atl3"]
GROUPS = {"deep": ["atl3", "ne_pacific", "indian_ocean"], "banks": ["grand_banks"], "gravel": ["celtic_sea", "nw_australia"],
          "highloss": ["north_sea", "persian_gulf", "yellow_sea"]}
GROUP_STEM = {"deep": "Deep", "banks": "Banks", "gravel": "Gravel", "highloss": "HighLoss"}
RD_BUDGET, RI_BUDGET = 30_000_000, 200_000_000
WORDS = PS.WORDS
REF_STEM = {"stage3": "StageThree", "stage3_no_stage0": "StageThreeNoStageZero", "stage3d": "StageThreeD", "stage3_from_2d": "StageThreeFromTwoD",
            "stage2": "StageTwo", "stage4b": "StageFourB", "stage2d": "StageTwoD"}


# ------------------------------------------------------------------------------------------------ records
_RUNS: dict = {}


def run(exp: str, seed: int, idx: int) -> dict | None:
    """One run of the record with the lineage, grid and time rules of paper_budget.py."""
    key = (exp, seed, idx)
    if key in _RUNS:
        return _RUNS[key]
    c = PS.run_of_record(exp, seed, idx)
    if c is None:
        _RUNS[key] = None
        return None
    cfg = json.loads((CFG / f"{exp}.json").read_text())
    st = cfg["curriculum"]["stages"][idx]
    n_envs = int(st.get("n_envs") or cfg["n_envs"])
    rows = B.read_eval(str(c["dir"] / "eval_history.csv"))
    ln = B.lineage(rows, n_envs)
    grid = B.on_grid(ln["rows"], int(st["eval_freq"]))
    state = c["state"]
    _RUNS[key] = {"exp": exp, "seed": seed, "idx": idx, "dir": str(c["dir"]), "node": c["node"], "stage": st["name"],
                  "eval_freq": int(st["eval_freq"]), "budget": int(st["timesteps"]), "early_stop": bool(st.get("early_stop")),
                  "threshold": float(st["success_threshold"]), "n_eval": int(st["n_eval_episodes"]), "lineage": ln, "grid": grid,
                  "prior": rows[0]["gstep"] - rows[0]["step"], "reached": max(r["step"] for r in ln["rows"]),
                  "stop_reason": state.get("stop_reason"), "completed": bool(state.get("completed")),
                  "steps_used": state.get("timesteps_used"), "promoted_by": state.get("promoted_by"),
                  "gate_row_step": next((r["step"] for r in ln["rows"] if r["promoted"]), None)}
    return _RUNS[key]


def hours(r: dict, step: float) -> float:
    """Recorded hours of one stage up to a stage step (cut at the budget for a stage trained to a budget)."""
    upto = step if r["early_stop"] else min(step, r["budget"])
    return B.elapsed(r["lineage"]["intervals"], upto)["seconds"] / 3600


def curve(r: dict, before_h: float, upto: float | None = None) -> dict:
    """Grid evaluations of a run with cumulative hours (hours of the earlier stages added)."""
    steps = [st for st in r["grid"] if upto is None or st <= upto]
    return {"steps": steps, "success": [r["grid"][st] for st in steps], "hours": [before_h + hours(r, st) for st in steps]}


def t_int(v) -> dict | None:
    v = [float(x) for x in v]
    if len(v) < 2:
        return {"n": len(v), "mean": v[0] if v else None, "lo": None, "hi": None, "values": v}
    d = PS.t_interval(v)                       # two-sided 95 % t interval, n - 1 degrees of freedom (scipy quantile)
    return {"n": d["n"], "mean": d["mean"], "lo": d["lo"], "hi": d["hi"], "values": v}


def resolved(d: dict | None, null: float = 0.0) -> bool:
    return bool(d and d.get("lo") is not None and (d["lo"] > null or d["hi"] < null))


def exp_int(d: dict) -> dict:
    """A t interval of log ratios, returned as a ratio."""
    out = {"n": d["n"], "ratio": math.exp(d["mean"]), "values": [math.exp(x) for x in d["values"]]}
    out["lo"], out["hi"] = (math.exp(d["lo"]), math.exp(d["hi"])) if d["lo"] is not None else (None, None)
    return out


# ------------------------------------------------------------------------------------------------ single-site chains
def single_site() -> dict:
    """Per site, start and seed: Stage 0, Stage 1 (and the single-site Stage 3) with steps, hours and curves."""
    one = PS.stage_one_record()
    out = {}
    for site in SITES:
        out[site] = {}
        for start in ("site_depth", "homogeneous"):
            exp1 = f"cur5_s0x_{site}" if start == "site_depth" else ("cur5_s0s1" if site == "atl3" else f"cur5_s1x_{site}")
            exp0 = f"cur5_s0x_{site}" if start == "site_depth" else "cur5_s0s1"
            runs = []
            for rec in one[site][start]:
                seed = rec["seed"]
                r1, r0 = run(exp1, seed, 1), run(exp0, seed, 0)
                assert r1 is not None and r0 is not None, (exp1, exp0, seed)
                hand0 = r1["prior"] - r0["prior"]                       # Stage 0 steps handed to Stage 1
                assert 0 < hand0 <= r0["reached"], (exp1, seed, hand0, r0["reached"])
                h0 = hours(r0, hand0)
                end1 = rec["steps"] if rec["at_threshold"] else min(r1["reached"], r1["budget"])
                if rec["at_threshold"]:
                    assert r1["gate_row_step"] == rec["steps"], (exp1, seed, r1["gate_row_step"], rec["steps"])
                h1 = hours(r1, end1)
                e = {"seed": seed, "experiment": exp1, "stage0_experiment": exp0, "node": r1["node"], "stage0_node": r0["node"],
                     "at_threshold": bool(rec["at_threshold"]), "stop_reason": rec["stop_reason"], "stage1_steps": int(rec["steps"]),
                     "stage0_steps": int(hand0), "chain_steps": int(hand0 + rec["steps"]), "stage0_hours": h0, "stage1_hours": h1,
                     "chain_hours": h0 + h1, "success_last_ten": rec["success_last_ten"], "evaluation_interval": r1["eval_freq"],
                     "cap": r1["budget"], "stage0_curve": curve(r0, 0.0, hand0), "stage1_curve": curve(r1, h0, end1)}
                if start == "site_depth":
                    r3 = run(f"cur5_s3x0_{site}", seed, 2)
                    if r3 is not None:
                        hand1 = r3["prior"] - r1["prior"]
                        last = min(r3["reached"], r3["budget"])
                        e["stage3"] = {"node": r3["node"], "steps": int(last), "budget": r3["budget"], "at_budget": bool(r3["reached"] >= r3["budget"]),
                                       "completed": r3["completed"], "stop_reason": r3["stop_reason"], "stage1_steps_handed_over": int(hand1),
                                       "threshold_step": r3["gate_row_step"], "hours": hours(r3, last), "chain_hours": h0 + hours(r1, hand1) + hours(r3, last),
                                       "level_at_end": B.level(r3["grid"], last, reached=r3["reached"]),
                                       "success_last_ten": S.mean(list(r3["grid"].values())[-10:]),
                                       "curve": curve(r3, h0 + hours(r1, hand1), r3["budget"])}
                runs.append(e)
            out[site][start] = runs
    return out


def summarise_sites(D: dict) -> dict:
    """Per site and start: runs, runs at the threshold, ranges of steps and hours, last-ten success below the threshold."""
    out = {}
    for site in SITES:
        out[site] = {}
        for start, runs in D[site].items():
            at = [r for r in runs if r["at_threshold"]]
            below = [r for r in runs if not r["at_threshold"]]
            out[site][start] = {"runs": len(runs), "at_threshold": len(at),
                                "steps_to_threshold_M": sorted(r["stage1_steps"] / 1e6 for r in at),
                                "stage1_hours_to_threshold": sorted(r["stage1_hours"] for r in at),
                                "chain_hours_to_threshold": sorted(r["chain_hours"] for r in at),
                                "stage0_steps_M": sorted(r["stage0_steps"] / 1e6 for r in runs),
                                "success_last_ten_below": sorted(r["success_last_ten"] for r in below),
                                "hours_at_cap": sorted(r["chain_hours"] for r in below)}
    return out


# ------------------------------------------------------------------------------------------------ Test A
def test_a(D: dict) -> dict:
    per_site, both_sites, neither_sites = {}, [], []
    for site in SITES:
        a = {r["seed"]: r for r in D[site]["site_depth"]}
        b = {r["seed"]: r for r in D[site]["homogeneous"]}
        seeds = sorted(set(a) & set(b))
        both = [s for s in seeds if a[s]["at_threshold"] and b[s]["at_threshold"]]
        neither = [s for s in seeds if not a[s]["at_threshold"] and not b[s]["at_threshold"]]
        mixed = [s for s in seeds if s not in both and s not in neither]
        e = {"pairs": len(seeds), "both_at_threshold": both, "neither_at_threshold": neither, "one_at_threshold": mixed,
             "one_at_threshold_detail": [{"seed": s, "at_threshold_start": "site_depth" if a[s]["at_threshold"] else "homogeneous"} for s in mixed]}
        if both:
            logs = [math.log(a[s]["stage1_steps"] / b[s]["stage1_steps"]) for s in both]
            e["steps_ratio"] = exp_int(t_int(logs))
            e["steps_ratio_resolved"] = resolved(t_int(logs))
            e["steps_site_depth_M"] = [a[s]["stage1_steps"] / 1e6 for s in both]
            e["steps_homogeneous_M"] = [b[s]["stage1_steps"] / 1e6 for s in both]
            logs_c = [math.log(a[s]["chain_steps"] / b[s]["chain_steps"]) for s in both]
            e["chain_steps_ratio"] = exp_int(t_int(logs_c))
            e["chain_steps_ratio_resolved"] = resolved(t_int(logs_c))
            e["chain_hours_ratio_note"] = "hours are not compared between starts: the two starts ran on different nodes at most sites"
        if neither:
            diffs = [a[s]["success_last_ten"] - b[s]["success_last_ten"] for s in neither]
            e["success_difference"] = t_int(diffs)
            e["success_difference_resolved"] = resolved(e["success_difference"])
        per_site[site] = e
        if len(both) == len(seeds) == len(SEEDS):
            both_sites.append(site)
        if len(neither) == len(seeds) == len(SEEDS):
            neither_sites.append(site)
    site_logs = [math.log(per_site[s]["steps_ratio"]["ratio"]) for s in both_sites]
    site_logs_chain = [math.log(per_site[s]["chain_steps_ratio"]["ratio"]) for s in both_sites]
    all_pairs = [math.log(v) for s in SITES if "steps_ratio" in per_site[s] for v in per_site[s]["steps_ratio"]["values"]]
    site_diffs = [per_site[s]["success_difference"]["mean"] for s in neither_sites]
    all_diffs = [v for s in neither_sites for v in per_site[s]["success_difference"]["values"]]
    # runs at the threshold by start, all sites
    count = {st: sum(r["at_threshold"] for s in SITES for r in D[s][st]) for st in ("site_depth", "homogeneous")}
    out = {"per_site": per_site, "sites_all_pairs_at_threshold": both_sites, "sites_no_run_at_threshold": neither_sites,
           "steps_ratio_over_sites": exp_int(t_int(site_logs)), "steps_ratio_over_sites_resolved": resolved(t_int(site_logs)),
           "chain_steps_ratio_over_sites": exp_int(t_int(site_logs_chain)), "chain_steps_ratio_over_sites_resolved": resolved(t_int(site_logs_chain)),
           "steps_ratio_all_pairs_sensitivity": exp_int(t_int(all_pairs)),
           "success_difference_over_sites": t_int(site_diffs), "success_difference_over_sites_resolved": resolved(t_int(site_diffs)),
           "success_difference_all_pairs_sensitivity": t_int(all_diffs),
           "runs_at_threshold": count, "runs_per_start": {st: sum(len(D[s][st]) for s in SITES) for st in ("site_depth", "homogeneous")},
           "unit": "site for the summary intervals (t interval over sites); seed within a site (2 degrees of freedom)",
           "ratio": "steps to the threshold after Stage 0 at the site depth over steps after Stage 0 in the homogeneous domain",
           "difference": "last-ten training success after Stage 0 at the site depth minus after Stage 0 in the homogeneous domain (points)"}
    out["sites_resolved_steps"] = [s for s in SITES if per_site[s].get("steps_ratio_resolved")]
    out["sites_resolved_success"] = [s for s in SITES if per_site[s].get("success_difference_resolved")]
    return out


# ------------------------------------------------------------------------------------------------ Test B
ARMS_B = {
    "rd": {"family": "cur5_s3f1x_{site}", "idx": 2, "budget": RD_BUDGET, "setting": "nine sites, range-dependent, true profile observed (the Stage 3 environment and PPO selection)",
           "references": {
               "stage3": ("cur5_s3", 3, "Stage 3 of the curriculum: Stage 1 at ATL3, THEN 250 M steps of nine-site Stage 2 (hand-over at promotion or budget), then the same Stage 3. Differs in the start site AND in a nine-site range-independent stage before it."),
               "stage3_no_stage0": ("cur5_s3f1d", 2, "Stage 3 from Stage 2 from Stage 1 at ATL3 trained from random initialisation: differs as Stage 3 does, and has no Stage 0."),
               "stage3d": ("cur5_s3d", 0, "S3d: the same environment from random initialisation, with its own PPO selection (no earlier stage at all)."),
               "stage3_from_2d": ("cur5_s3f2d", 1, "S3 (from S2d): the same Stage 3 from nine-site range-independent training with no single-site stage.")}},
    "ri": {"family": "cur5_s4bf1x_{site}", "idx": 2, "budget": RI_BUDGET, "setting": "nine sites, range-independent, forecast-error estimate observed (the Stage 4b environment and PPO selection)",
           "references": {
               "stage2": ("cur5_s2", 2, "Stage 2 of the curriculum: from Stage 1 at ATL3, nine sites, range-independent. Differs in the start site AND in the observed profile (true, not the estimate) AND in the PPO selection (Stage 2: learning rate 6.8e-5, clip 0.2; these runs: the Stage 4b selection, 2.3e-5, clip 0.1) and in the evaluation episodes (true profile observed)."),
               "stage4b": ("cur5_s4b", 3, "Stage 4b of the curriculum: the same environment, PPO selection and evaluation, started from the nine-site Stage 2 policy (Stage 1 at ATL3 before it). Differs in the start site AND in 250 M steps of nine-site training before it."),
               "stage2d": ("cur5_s2d", 0, "S2d: nine sites, range-independent, true profile observed, from random initialisation with its own PPO selection.")}},
}


def test_b() -> dict:
    out = {}
    for key, A in ARMS_B.items():
        runs = {}
        for site in OTHER:
            for seed in SEEDS:
                r = run(A["family"].format(site=site), seed, A["idx"])
                if r is not None:
                    p = PS.run_of_record(f"cur5_s1x_{site}", seed, 1)
                    runs[(site, seed)] = (r, p["state"])
        ef = next(iter(runs.values()))[0]["eval_freq"]
        common = int(min(min(r["reached"] for r, _ in runs.values()) // ef * ef, A["budget"]))
        level = {}
        E = {"experiment": A["family"], "setting": A["setting"], "budget": A["budget"], "runs": len(runs), "common_step": common,
             "steps_reached_M": sorted({(site, seed): min(r["reached"], A["budget"]) / 1e6 for (site, seed), (r, _) in runs.items()}.values()),
             "runs_at_budget": sum(r["reached"] >= A["budget"] for r, _ in runs.values()), "by_site": {}}
        for site in OTHER:
            per = {}
            for seed in SEEDS:
                if (site, seed) not in runs:
                    continue
                r, pst = runs[(site, seed)]
                lv = B.level(r["grid"], common, reached=r["reached"])
                level[(site, seed)] = lv
                steps = [st for st in r["grid"] if st <= A["budget"]]
                per[seed] = {"node": r["node"], "level_at_common_step": lv, "steps_reached": int(min(r["reached"], A["budget"])),
                             "first_evaluation": r["grid"][steps[0]], "start_at_promotion": pst.get("stop_reason") == "gate",
                             "stage1_steps": pst.get("timesteps_used"), "promotion_step": r["gate_row_step"] if (r["gate_row_step"] or 1e18) <= common else None,
                             "hours_at_common_step": hours(r, common), "curve": {"steps": steps, "success": [r["grid"][st] for st in steps]}}
            E["by_site"][site] = {"seeds": per, "level": t_int([v["level_at_common_step"] for v in per.values()]),
                                  "starts_at_promotion": sum(v["start_at_promotion"] for v in per.values())}
        # start-site groups, within a seed
        grp = {g: [s for s in ss if s != "atl3"] for g, ss in GROUPS.items()}
        gl = {g: {seed: S.mean(level[(s, seed)] for s in ss) for seed in SEEDS} for g, ss in grp.items()}
        E["by_group"] = {g: {"sites": grp[g], "level": t_int(list(gl[g].values())), "by_seed": gl[g]} for g in grp}
        E["group_differences"] = {}
        for g in ("banks", "gravel", "highloss"):
            d = t_int([gl[g][s] - gl["deep"][s] for s in SEEDS])
            E["group_differences"][f"{g}_minus_deep"] = dict(d, resolved=resolved(d))
        d = t_int([gl["highloss"][s] - S.mean([gl["deep"][s], gl["banks"][s]]) for s in SEEDS])
        E["group_differences"]["highloss_minus_deep_and_banks"] = dict(d, resolved=resolved(d))
        prom = [k for k in level if runs[k][1].get("stop_reason") == "gate"]
        cap = [k for k in level if k not in prom]
        E["by_stage1_end"] = {"at_promotion": {"runs": len(prom), "mean": S.mean(level[k] for k in prom), "range": [min(level[k] for k in prom), max(level[k] for k in prom)]},
                              "at_step_cap": {"runs": len(cap), "mean": S.mean(level[k] for k in cap), "range": [min(level[k] for k in cap), max(level[k] for k in cap)]}}
        site_means = {s: E["by_site"][s]["level"]["mean"] for s in OTHER}
        E["site_mean_range"] = [min(site_means.values()), max(site_means.values())]
        E["best_site"], E["worst_site"] = max(site_means, key=site_means.get), min(site_means, key=site_means.get)
        E["all_runs_range"] = [min(level.values()), max(level.values())]
        d = t_int([level[(E["best_site"], s)] - level[(E["worst_site"], s)] for s in SEEDS])
        E["best_minus_worst_site"] = dict(d, resolved=resolved(d), note="the extreme pair chosen after the fact from eight sites: an upper bound on any site contrast, not a test")
        # references from ATL3 (each differs in a second factor)
        E["references"] = {}
        for name, (exp, idx, differs) in A["references"].items():
            lv = {}
            for seed in SEEDS:
                r = run(exp, seed, idx)
                if r is not None:
                    v = B.level(r["grid"], common, reached=r["reached"])
                    if v is not None:
                        lv[seed] = v
            ref = {"experiment": exp, "differs": differs, "seeds": sorted(lv), "level_by_seed": lv, "level": t_int(list(lv.values())) if lv else None}
            if len(lv) == len(SEEDS):
                allm = t_int([S.mean(level[(s, seed)] for s in OTHER) - lv[seed] for seed in SEEDS])
                ref["all_start_sites_minus_reference"] = dict(allm, resolved=resolved(allm))
                ref["group_minus_reference"] = {}
                for g in grp:
                    d = t_int([gl[g][seed] - lv[seed] for seed in SEEDS])
                    ref["group_minus_reference"][g] = dict(d, resolved=resolved(d))
                ref["site_minus_reference"] = {}
                for s in OTHER:
                    d = t_int([level[(s, seed)] - lv[seed] for seed in SEEDS])
                    ref["site_minus_reference"][s] = dict(d, resolved=resolved(d))
                ref["sites_resolved_below"] = [s for s in OTHER if ref["site_minus_reference"][s]["resolved"] and ref["site_minus_reference"][s]["mean"] < 0]
                ref["sites_resolved_above"] = [s for s in OTHER if ref["site_minus_reference"][s]["resolved"] and ref["site_minus_reference"][s]["mean"] > 0]
            E["references"][name] = ref
        out[key] = E
    out["unit"] = "seed (three seeds; runs of one seed share the two evaluation episode sets); differences within a seed, 95 % t interval, 2 degrees of freedom"
    out["no_atl3_run"] = "the record and build_cur5_configs.py hold no cur5_s3f1x_atl3 or cur5_s4bf1x_atl3 (arms built for site != atl3 only)"
    f4a = {f"{s}/{seed}": run(f"cur5_s4af1x_{s}", seed, 3)["reached"] for s in OTHER for seed in SEEDS if run(f"cur5_s4af1x_{s}", seed, 3) is not None}
    out["stage4a_follow_on"] = {"runs": len(f4a), "steps_reached": f4a, "note": "cur5_s4af1x: too few runs and steps for a comparison; not analysed"}
    return out


# ------------------------------------------------------------------------------------------------ Stage 2 before Stage 3
DEEP_STARTS = ("ne_pacific", "indian_ocean")


def deep_direct() -> dict:
    """What nine-site Stage 2 adds to Stage 3 (21 Nov 2026, review 5, item 4).

    Nine-site Stage 3 started from Stage 1 of a deep-water site other than ATL3 with no Stage 2 (cur5_s3f1x_ne_pacific,
    cur5_s3f1x_indian_ocean) against Stage 3 of the curriculum (cur5_s3: Stage 1 at ATL3, then 250 M steps of nine-site
    Stage 2), same seeds, same Stage 3 environment, PPO selection and evaluation episode sets. The two arms differ in
    Stage 2 AND in the deep-water site of Stage 1 (the record holds no Stage 3 from Stage 1 at ATL3 without Stage 2).
    Training success by the level rule of paper_budget.py at the largest Stage 3 step that all nine runs reached; the
    unit is the seed (the two start sites averaged within a seed), 95 % t interval with 2 degrees of freedom."""
    direct = {(site, seed): run(f"cur5_s3f1x_{site}", seed, 2) for site in DEEP_STARTS for seed in SEEDS}
    ref = {seed: run("cur5_s3", seed, 3) for seed in SEEDS}
    if any(r is None for r in direct.values()) or any(r is None for r in ref.values()):
        return {"available": False}
    every = list(direct.values()) + list(ref.values())
    ef = max(r["eval_freq"] for r in every)
    common = int(min(min(r["reached"] for r in every) // ef * ef, RD_BUDGET))
    lv = {k: B.level(r["grid"], common, reached=r["reached"]) for k, r in direct.items()}
    lr = {seed: B.level(r["grid"], common, reached=r["reached"]) for seed, r in ref.items()}
    by_seed = {seed: S.mean(lv[(site, seed)] for site in DEEP_STARTS) - lr[seed] for seed in SEEDS}
    d = t_int(list(by_seed.values()))
    out = {"available": True, "common_step": common, "window_evaluations": B.WINDOW,
           "steps_reached": {f"{site}/{seed}": int(min(r["reached"], RD_BUDGET)) for (site, seed), r in direct.items()},
           "reference_steps_reached": {str(seed): int(min(r["reached"], RD_BUDGET)) for seed, r in ref.items()},
           "nodes": {f"{site}/{seed}": r["node"] for (site, seed), r in direct.items()}, "reference_nodes": {str(seed): r["node"] for seed, r in ref.items()},
           "level_direct": {f"{site}/{seed}": v for (site, seed), v in lv.items()}, "level_reference": {str(seed): v for seed, v in lr.items()},
           "level_direct_mean": S.mean(lv.values()), "level_reference_mean": S.mean(lr.values()),
           "difference_by_seed": {str(seed): v for seed, v in by_seed.items()}, "difference": dict(d, resolved=resolved(d)),
           "difference_by_site": {}, "differs": "Stage 2 (250 M nine-site range-independent steps) and the deep-water site of Stage 1"}
    for site in DEEP_STARTS:
        ds = t_int([lv[(site, seed)] - lr[seed] for seed in SEEDS])
        out["difference_by_site"][site] = dict(ds, resolved=resolved(ds))
    # the same difference at every 5 M Stage 3 steps up to the common step (the verdict is not that of one step alone)
    out["difference_by_step"] = {}
    for step in sorted({*range(5_000_000, common + 1, 5_000_000), common}):
        a = {k: B.level(r["grid"], step, reached=r["reached"]) for k, r in direct.items()}
        b = {seed: B.level(r["grid"], step, reached=r["reached"]) for seed, r in ref.items()}
        if any(v is None for v in a.values()) or any(v is None for v in b.values()):
            continue
        ds = t_int([S.mean(a[(site, seed)] for site in DEEP_STARTS) - b[seed] for seed in SEEDS])
        out["difference_by_step"][str(step)] = dict(ds, resolved=resolved(ds), level_direct=S.mean(a.values()), level_reference=S.mean(b.values()))
    # recorded hours of Stage 2 that the direct start does not spend (the time rule of paper_budget.py)
    s2 = {seed: run("cur5_s2", seed, 2) for seed in SEEDS}
    h2 = {seed: hours(r, r["budget"]) for seed, r in s2.items()}
    out["stage2_hours_by_seed"] = {str(seed): v for seed, v in h2.items()}
    out["stage2_hours_mean"] = S.mean(h2.values())
    out["stage2_steps"] = [int(r["budget"]) for r in s2.values()]
    out["stage3_hours_at_common_step"] = {"direct": {f"{site}/{seed}": hours(r, common) for (site, seed), r in direct.items()},
                                          "reference": {str(seed): hours(r, common) for seed, r in ref.items()},
                                          "note": "node and load dependent; the runs of the two arms were on different nodes"}
    return out


# ------------------------------------------------------------------------------------------------ output
def f0(x) -> str:
    return f"{x:.0f}"


def f1(x) -> str:
    return f"{x:.1f}".replace("-", "$-$")


def f2(x) -> str:
    return f"{x:.2f}"


def rng(v, fmt=f0) -> str:
    lo, hi = fmt(min(v)), fmt(max(v))
    return lo if lo == hi else f"{lo} to {hi}"


def ci(d: dict, fmt=f1) -> str:
    return f"{fmt(d['lo'])} to {fmt(d['hi'])}"


def main() -> int:
    if not B.T7.exists():
        raise SystemExit(f"the training record {B.T7} is not mounted; nothing written")
    D = single_site()
    SUM = summarise_sites(D)
    A = test_a(D)
    Bt = test_b()
    spec = json.loads((HERE / "output" / "paper_sitespec.json").read_text())
    out = {"record": str(B.T7), "sites": SITES, "groups": GROUPS, "single_site": D, "summary": SUM, "test_a": A, "test_b": Bt,
           "duplicates": PS.duplicates_record()}
    DD = deep_direct()
    out["stage2_before_stage3"] = DD
    # single-site Stage 3 per site (the runs of the domain-specific sets)
    st3 = {}
    for site in SITES:
        rs = [r["stage3"] for r in D[site]["site_depth"] if "stage3" in r]
        st3[site] = {"runs": len(rs), "at_budget": sum(r["at_budget"] for r in rs), "steps_M": sorted(r["steps"] / 1e6 for r in rs),
                     "at_threshold": sum(r["threshold_step"] is not None for r in rs),
                     "threshold_steps_M": sorted(r["threshold_step"] / 1e6 for r in rs if r["threshold_step"] is not None),
                     "level_at_end": sorted(r["level_at_end"] for r in rs), "chain_hours": sorted(r["chain_hours"] for r in rs)}
    out["single_site_stage3"] = st3

    # ---- macros --------------------------------------------------------------------------------------------------------
    M: dict = {}
    F: dict = {}
    stem = PS.SITE_STEM
    for site in SITES:
        for start, sn in (("site_depth", "SiteDepth"), ("homogeneous", "Homogeneous")):
            s = SUM[site][start]
            M[f"pscOne{stem[site]}{sn}AtThreshold"] = str(s["at_threshold"])
            M[f"pscOne{stem[site]}{sn}Runs"] = str(s["runs"])
            if s["steps_to_threshold_M"]:
                M[f"pscOne{stem[site]}{sn}Hours"] = rng(s["chain_hours_to_threshold"], f1)
            if s["success_last_ten_below"]:
                M[f"pscOne{stem[site]}{sn}CapSuccess"] = rng(s["success_last_ten_below"])
        e = A["per_site"][site]
        if "steps_ratio" in e and e["steps_ratio"]["lo"] is not None:
            M[f"pscA{stem[site]}Ratio"] = f2(e["steps_ratio"]["ratio"])
            M[f"pscA{stem[site]}RatioCI"] = ci(e["steps_ratio"], f2)
        if "success_difference" in e and e["success_difference"]["lo"] is not None:
            M[f"pscA{stem[site]}Diff"] = f1(e["success_difference"]["mean"])
            M[f"pscA{stem[site]}DiffCI"] = ci(e["success_difference"])
        M[f"pscThree{stem[site]}StepsM"] = rng(st3[site]["steps_M"])
        M[f"pscThree{stem[site]}AtBudget"] = str(st3[site]["at_budget"])
        M[f"pscThree{stem[site]}AtThreshold"] = str(st3[site]["at_threshold"])
    for g, ss in GROUPS.items():
        hrs = [h for s in ss for st in ("site_depth", "homogeneous") for h in SUM[s][st]["chain_hours_to_threshold"]]
        if hrs:
            M[f"pscOne{GROUP_STEM[g]}Hours"] = rng(hrs, f1)
        cap = [h for s in ss for st in ("site_depth", "homogeneous") for h in SUM[s][st]["hours_at_cap"]]
        if cap:
            M[f"pscOne{GROUP_STEM[g]}CapHours"] = rng(cap)
        t3 = [r for s in ss for r in D[s]["site_depth"] if "stage3" in r]
        M[f"pscThree{GROUP_STEM[g]}AtThreshold"] = str(sum(r["stage3"]["threshold_step"] is not None for r in t3))
        M[f"pscThree{GROUP_STEM[g]}Runs"] = str(len(t3))
    M["pscThreeRuns"] = str(sum(v["runs"] for v in st3.values()))
    M["pscThreeAtBudget"] = str(sum(v["at_budget"] for v in st3.values()))
    M["pscThreeAtThreshold"] = str(sum(v["at_threshold"] for v in st3.values()))
    M["pscOneAllAtThresholdSiteDepth"] = str(A["runs_at_threshold"]["site_depth"])
    M["pscOneAllAtThresholdHomogeneous"] = str(A["runs_at_threshold"]["homogeneous"])
    M["pscOneAllRunsPerStart"] = str(A["runs_per_start"]["site_depth"])
    # Test A
    M["pscASites"] = WORDS[len(A["sites_all_pairs_at_threshold"])]
    M["pscARatio"] = f2(A["steps_ratio_over_sites"]["ratio"])
    M["pscARatioCI"] = ci(A["steps_ratio_over_sites"], f2)
    M["pscAChainRatio"] = f2(A["chain_steps_ratio_over_sites"]["ratio"])
    M["pscAChainRatioCI"] = ci(A["chain_steps_ratio_over_sites"], f2)
    M["pscACapSites"] = WORDS[len(A["sites_no_run_at_threshold"])]
    M["pscADiff"] = f1(A["success_difference_over_sites"]["mean"])
    M["pscADiffCI"] = ci(A["success_difference_over_sites"])
    M["pscASitesResolved"] = WORDS[len(A["sites_resolved_steps"]) + len(A["sites_resolved_success"])]
    F["pscAStepsResolved"] = A["steps_ratio_over_sites_resolved"]
    F["pscASuccessResolved"] = A["success_difference_over_sites_resolved"]
    F["pscAAnySiteResolved"] = bool(A["sites_resolved_steps"] or A["sites_resolved_success"])
    nwa = A["per_site"]["nw_australia"]
    M["pscANwAustraliaBoth"] = WORDS[len(nwa["both_at_threshold"])]
    M["pscANwAustraliaOne"] = WORDS[len(nwa["one_at_threshold"])]
    # Test B
    for key, kn in (("rd", "Rd"), ("ri", "Ri")):
        E = Bt[key]
        M[f"pscB{kn}Runs"] = str(E["runs"])
        M[f"pscB{kn}CommonM"] = f0(E["common_step"] / 1e6)
        M[f"pscB{kn}AtBudget"] = str(E["runs_at_budget"])
        M[f"pscB{kn}SiteRange"] = rng(E["site_mean_range"])
        M[f"pscB{kn}RunRange"] = rng(E["all_runs_range"])
        for g, gs in GROUP_STEM.items():
            M[f"pscB{kn}{gs}"] = f0(E["by_group"][g]["level"]["mean"])
        for name, gd in E["group_differences"].items():
            nm = "".join(w.capitalize() for w in name.split("_"))
            M[f"pscB{kn}{nm}"] = f1(gd["mean"])
            M[f"pscB{kn}{nm}CI"] = ci(gd)
            F[f"pscB{kn}{nm}Resolved"] = gd["resolved"]
        M[f"pscB{kn}CapStartRuns"] = str(E["by_stage1_end"]["at_step_cap"]["runs"])
        M[f"pscB{kn}CapStart"] = f0(E["by_stage1_end"]["at_step_cap"]["mean"])
        M[f"pscB{kn}PromotedStart"] = f0(E["by_stage1_end"]["at_promotion"]["mean"])
        for name, ref in E["references"].items():
            nm = REF_STEM[name]                     # no digits in a macro name
            if ref["level"] is None or len(ref["seeds"]) < len(SEEDS):
                continue
            M[f"pscB{kn}Ref{nm}"] = f0(ref["level"]["mean"])
            d = ref["all_start_sites_minus_reference"]
            M[f"pscB{kn}Ref{nm}Diff"] = f1(d["mean"])
            M[f"pscB{kn}Ref{nm}DiffCI"] = ci(d)
            F[f"pscB{kn}Ref{nm}Resolved"] = d["resolved"]
            M[f"pscB{kn}Ref{nm}SitesBelow"] = WORDS[len(ref["sites_resolved_below"])]
            M[f"pscB{kn}Ref{nm}SitesAbove"] = WORDS[len(ref["sites_resolved_above"])]
    M["pscBStartSites"] = WORDS[len(OTHER)]
    # Stage 2 before Stage 3: the deep-water starts without Stage 2 against Stage 3 of the curriculum (review 5, item 4)
    F["pscDirDeepAvailable"] = bool(DD.get("available"))
    if DD.get("available"):
        M["pscDirDeepRuns"] = WORDS[len(DD["level_direct"])]
        M["pscDirDeepCommonM"] = f0(DD["common_step"] / 1e6)
        M["pscDirDeepLevel"] = f0(DD["level_direct_mean"])
        M["pscDirDeepLevelRange"] = rng(DD["level_direct"].values())
        M["pscDirDeepRefLevel"] = f0(DD["level_reference_mean"])
        M["pscDirDeepRefLevelRange"] = rng(DD["level_reference"].values())
        M["pscDirDeepDiff"] = f1(DD["difference"]["mean"])
        M["pscDirDeepDiffCI"] = ci(DD["difference"])
        M["pscDirDeepDiffSeedRange"] = rng(DD["difference_by_seed"].values(), f1)
        F["pscDirDeepResolved"] = DD["difference"]["resolved"]
        for site, nm in (("ne_pacific", "NePacific"), ("indian_ocean", "IndianOcean")):
            M[f"pscDirDeep{nm}Diff"] = f1(DD["difference_by_site"][site]["mean"])
            M[f"pscDirDeep{nm}DiffCI"] = ci(DD["difference_by_site"][site])
            F[f"pscDirDeep{nm}Resolved"] = DD["difference_by_site"][site]["resolved"]
        bs = DD["difference_by_step"]
        M["pscDirDeepStepsTested"] = WORDS[len(bs)]
        M["pscDirDeepStepsTestedM"] = rng([int(k) / 1e6 for k in bs])
        M["pscDirDeepDiffStepRange"] = rng([v["mean"] for v in bs.values()], f1)
        M["pscDirDeepStepsResolved"] = WORDS[sum(v["resolved"] for v in bs.values())]
        M["pscDirDeepStepsBelow"] = WORDS[sum(v["mean"] < 0 for v in bs.values())]
        M["pscDirDeepStageTwoHours"] = rng(DD["stage2_hours_by_seed"].values())
        M["pscDirDeepStageTwoHoursMean"] = f0(DD["stage2_hours_mean"])
        M["pscDirDeepStageTwoStepsM"] = rng([x / 1e6 for x in DD["stage2_steps"]])
    out["macros"] = M
    out["flags"] = F

    # ---- statements made in words in sections_new/fig_sitecurves.tex ------------------------------------------------------
    checks = []

    def add(statement: str, holds: bool, detail: str = "") -> None:
        checks.append({"statement": statement, "holds": bool(holds), "detail": detail})

    deep = [r for s in GROUPS["deep"] + GROUPS["banks"] for st in ("site_depth", "homogeneous") for r in D[s][st]]
    add("every Stage 1 run at the deep-water sites and the Grand Banks reached promotion", all(r["at_threshold"] for r in deep),
        f"{sum(r['at_threshold'] for r in deep)}/{len(deep)}")
    hl = [r for s in GROUPS["highloss"] for st in ("site_depth", "homogeneous") for r in D[s][st]]
    add("no Stage 1 run at the North Sea, Persian Gulf or Yellow Sea reached promotion", not any(r["at_threshold"] for r in hl), f"0/{len(hl)}")
    add("Test A: the ratio of steps to promotion over sites has an interval that includes one (no resolved difference)",
        not A["steps_ratio_over_sites_resolved"], f"{M['pscARatio']} ({M['pscARatioCI']}), {len(A['sites_all_pairs_at_threshold'])} sites")
    add("Test A: the same holds with the Stage 0 steps included", not A["chain_steps_ratio_over_sites_resolved"], f"{M['pscAChainRatio']} ({M['pscAChainRatioCI']})")
    add("Test A: the difference in last-ten success at the sites without promotion has an interval that includes zero",
        not A["success_difference_over_sites_resolved"], f"{M['pscADiff']} ({M['pscADiffCI']}), {len(A['sites_no_run_at_threshold'])} sites")
    add("Test A: no single site shows a resolved difference between the two starts", not F["pscAAnySiteResolved"],
        f"resolved: steps {A['sites_resolved_steps']}, success {A['sites_resolved_success']}")
    add("Test A: both starts reached promotion in the same number of runs", A["runs_at_threshold"]["site_depth"] == A["runs_at_threshold"]["homogeneous"],
        str(A["runs_at_threshold"]))
    add("Test A: no site where Stage 1 reached promotion after one start and in no run after the other",
        all((SUM[s]["site_depth"]["at_threshold"] > 0) == (SUM[s]["homogeneous"]["at_threshold"] > 0) for s in SITES))
    for key, kn in (("rd", "range-dependent"), ("ri", "range-independent")):
        E = Bt[key]
        for name, gd in E["group_differences"].items():
            add(f"Test B {kn}: start-site group difference {name} at {E['common_step'] / 1e6:.0f} M steps", True,
                f"{gd['mean']:+.1f} points ({gd['lo']:+.1f} to {gd['hi']:+.1f}); {'RESOLVED' if gd['resolved'] else 'not resolved'}")
        for name, ref in E["references"].items():
            if "all_start_sites_minus_reference" in ref:
                d = ref["all_start_sites_minus_reference"]
                add(f"Test B {kn}: mean over the eight start sites minus the ATL3 reference {name} ({ref['experiment']})", True,
                    f"{d['mean']:+.1f} points ({d['lo']:+.1f} to {d['hi']:+.1f}); {'RESOLVED' if d['resolved'] else 'not resolved'}; "
                    f"sites resolved below {ref['sites_resolved_below']}, above {ref['sites_resolved_above']}")
            else:
                add(f"Test B {kn}: reference {name} ({ref['experiment']}) lacks a seed at the common step; not compared", True, f"seeds {ref['seeds']}")
    out["text_checks"] = checks
    # the typed statements of the text, tied to the flags (each must hold for the text as written)
    gri, grd = Bt["ri"]["group_differences"], Bt["rd"]["group_differences"]
    typed = [
        ("Test B range-independent: starts from the three high-loss sites ended BELOW the deep-water starts, resolved",
         gri["highloss_minus_deep"]["resolved"] and gri["highloss_minus_deep"]["mean"] < 0),
        ("Test B range-independent: Grand Banks and gravel-shelf starts are NOT resolved from the deep-water starts",
         not gri["banks_minus_deep"]["resolved"] and not gri["gravel_minus_deep"]["resolved"]),
        ("Test B range-dependent: no start-site group is resolved from the deep-water starts",
         not any(grd[k]["resolved"] for k in ("banks_minus_deep", "gravel_minus_deep", "highloss_minus_deep"))),
        ("Test B range-independent: every run from another start site is above every S2d seed (random initialisation)",
         Bt["ri"]["all_runs_range"][0] > max(Bt["ri"]["references"]["stage2d"]["level_by_seed"].values())),
        ("Test B range-dependent: every run from another start site is above every S3d seed (random initialisation)",
         Bt["rd"]["all_runs_range"][0] > max(Bt["rd"]["references"]["stage3d"]["level_by_seed"].values())),
        ("Test B: every Stage 1 at the North Sea, Persian Gulf and Yellow Sea handed over at the step cap, every one at the deep sites and the Grand Banks at promotion",
         all(Bt["ri"]["by_site"][s]["starts_at_promotion"] == 0 for s in GROUPS["highloss"])
         and all(Bt["ri"]["by_site"][s]["starts_at_promotion"] == 3 for s in ("ne_pacific", "indian_ocean", "grand_banks"))),
        ("single-site Stage 3 reached the threshold in every run at the deep-water sites and the Grand Banks and in none at the three high-loss sites",
         all(st3[s]["at_threshold"] == st3[s]["runs"] for s in GROUPS["deep"] + GROUPS["banks"]) and all(st3[s]["at_threshold"] == 0 for s in GROUPS["highloss"])),
    ]
    for stt, ok in typed:
        add(stt, ok)

    OUT_JSON.write_text(json.dumps(out, indent=1, default=str) + "\n")
    lines = ["% Written by experiments/paper_c/paper_sitecurves.py from the frozen training record; do not edit.",
             "% Single-site training curves, Test A (Stage 0 at the site depth against the homogeneous domain) and Test B",
             "% (nine-site training from Stage 1 at another site). Prefix psc."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(M.items())]
    lines += [f"\\newif\\if{k}\\{k}{'true' if v else 'false'}" for k, v in sorted(F.items())]
    OUT_TEX.write_text("\n".join(lines) + "\n")

    # ---- console ---------------------------------------------------------------------------------------------------------
    print("Single-site Stage 1 (steps to promotion in M, or last-ten success at the 100 M cap), per site and start")
    for site in SITES:
        for start in ("site_depth", "homogeneous"):
            s = SUM[site][start]
            print(f"  {site:13s} {start:11s} {s['at_threshold']}/{s['runs']} at promotion; steps {s['steps_to_threshold_M']} M; chain hours "
                  f"{[round(h, 1) for h in s['chain_hours_to_threshold']]}; below: {[round(v, 1) for v in s['success_last_ten_below']]} %; Stage 0 {s['stage0_steps_M']} M")
    print("Test A per site (ratio of steps, site depth over homogeneous; or difference in last-ten success)")
    for site in SITES:
        e = A["per_site"][site]
        if "steps_ratio" in e:
            r = e["steps_ratio"]
            print(f"  {site:13s} ratio {r['ratio']:.2f} ({r['lo'] if r['lo'] is None else round(r['lo'], 2)} to {r['hi'] if r['hi'] is None else round(r['hi'], 2)}), "
                  f"n={r['n']} pairs, resolved={e['steps_ratio_resolved']}; one-sided pairs {e['one_at_threshold_detail']}")
        if "success_difference" in e:
            d = e["success_difference"]
            print(f"  {site:13s} success difference {d['mean']:+.1f} ({d['lo']} to {d['hi']}), n={d['n']}, resolved={e['success_difference_resolved']}")
    print(f"  over sites: ratio {M['pscARatio']} ({M['pscARatioCI']}), {A['sites_all_pairs_at_threshold']}; with Stage 0 steps {M['pscAChainRatio']} ({M['pscAChainRatioCI']})")
    print(f"  over sites: success difference {M['pscADiff']} ({M['pscADiffCI']}), {A['sites_no_run_at_threshold']}")
    for key in ("rd", "ri"):
        E = Bt[key]
        print(f"Test B {key}: {E['runs']} runs, common step {E['common_step'] / 1e6:.0f} M, at budget {E['runs_at_budget']}, steps reached {E['steps_reached_M'][0]:.0f} to {E['steps_reached_M'][-1]:.0f} M")
        for site in OTHER:
            v = E["by_site"][site]
            print(f"  {site:13s} level {v['level']['mean']:.1f} ({v['level']['lo']:.1f} to {v['level']['hi']:.1f}) seeds {[round(x, 1) for x in v['level']['values']]} "
                  f"starts at promotion {v['starts_at_promotion']}/3")
        for g, v in E["by_group"].items():
            print(f"  group {g:9s} {v['level']['mean']:.1f} ({v['level']['lo']:.1f} to {v['level']['hi']:.1f})")
        print(f"  by end of Stage 1: {E['by_stage1_end']}")
        for name, ref in E["references"].items():
            print(f"  reference {name}: seeds {ref['seeds']} level {ref['level_by_seed']}\n      differs: {ref['differs']}")
    print("\nStatements made in words")
    for c in checks:
        print(f"  {'HOLDS' if c['holds'] else 'FAILS'}  {c['statement']}" + (f"  [{c['detail']}]" if c["detail"] else ""))
    print(f"\nwrote {OUT_JSON}\nwrote {OUT_TEX} ({len(M)} macros, {len(F)} flags)")
    return 0 if all(c["holds"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
