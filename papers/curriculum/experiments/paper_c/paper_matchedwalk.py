#!/usr/bin/env python3
"""Paper C revision (22 Nov 2026), topic "matchedwalk": two referee checks on the held-out benchmark. Analysis only.

Part 1. Domain-specific Stage 3 policies at matched range-dependent steps per site.
  The generalised Stage 3 policy of a seed had 30 million range-dependent steps over nine sites (3.3 million per site on
  average); each domain-specific Stage 3 policy had 20 to 30 million at its one site. The records
      output/benchmark_cur5/cur5_s3x0at3M_seed<S>_own__ch6.json      (S = 42, 43, 44; site given)
  hold the same 27 domain-specific policies at the saved checkpoint nearest 3.3 million Stage 3 steps (3.0 million for
  every policy; experts/s3x0_seed<S>_at3M/sources.json). Measures, by site group and over all nine sites, seeds paired:
    capture             share of episodes with the source reached, mean over three seeds
    gain                set minus the generalised Stage 3 policy of the same seed; mean over the three seeds with the
                        two-sided 95 % t interval (paper_sitespec.t_interval). The final-set gain is recomputed first and
                        asserted equal to the macros \\psxGainStageThree... of numbers_paper_sitespec.tex
    final minus matched the gain of the final set minus the gain at matched steps (= capture of the final set minus
                        capture at matched steps, same seed), t interval over seeds
    share               matched gain over final gain (%), given only where the final gain is resolved (its interval
                        excludes zero) or larger than the 95 % half-width of a capture rate of 50 % over the episodes
                        of the scope (Wilson, the resolution of Section sec:yardstick); otherwise both gains side by side
    cost                steps and recorded hours of each chain by paper_sitespec.chain_cost (the "time" rule of
                        paper_budget.py, a lower bound on wall-clock time) on the frozen training record; the final sets and
                        the generalised policies from output/paper_sitespec.json (the same rule)
    caveat              range-independent steps per site before the range-dependent stage: the generalised chain,
                        Stage 2 steps over nine sites; the domain-specific chain, Stage 1 steps at the site (the chains of
                        the final sets, which the matched-step policies share), by site group
Part 2. Sensitivity of the reference walk.
  The correlated random walk without sonar (benchmark_cur5/crw__ch6.json; heading change 0, +-22.5, +-45 deg with
  probabilities 0.5, 0.2 each, 0.05 each) against two variants on the same 900 episodes:
      crw_straighter__ch6.json  (0.7, 0.125 each, 0.025 each)      crw_turning__ch6.json  (0.3, 0.25 each, 0.1 each)
  Per site group and over all nine sites: capture (Wilson), median normalised time multiple (paper_bench.Rec), paired
  difference from the reference walk (exact McNemar, Newcombe interval; Holm over the four site groups per variant), and
  the share of the domain within the capture radius of the track at the episode limit (paper_sites.coverage: mean over
  the episodes without capture; group value = mean over its sites). Then every statement of the paper that compares a
  policy with the walk is recomputed with each variant in place of the reference:
    paper_bench    counts \\pb<Scope><Row>{Below,Above}Crw (exact McNemar, Holm over the nine-site policies of a scope) and
                   \\pb<Scope><Row>{Faster,Slower}Crw (paired bootstrap of the time multiple), every scope and row
    paper_sites    \\pstFive{Cap,Crw,BelowN,LevelN,AboveN} and the statements of paper_sites.claims() that involve the walk
    paper_sitespec \\psxWalkGain<Family><Group> (t interval over seeds of the set minus the walk) and the cross-site counts
                   against the walk (exact McNemar, Holm within the families outside / deep_at_shelf / off_diagonal)
  With the reference walk every count is asserted equal to the macro in the manuscript, so the recomputation is the
  computation of the paper. Every count that changes with a variant is printed and listed in the JSON.
Writes output/paper_matchedwalk.json and <manuscript>/numbers_paper_matchedwalk.tex (prefix \\pmw: \\newcommand with
\\xspace, \\newif flags). Prints each tested statement with HOLDS or FAILS.
Run: python paper_matchedwalk.py   (no arguments)
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np

import paper_records as R
import paper_bench as PB
import paper_sitespec as PS
import paper_sites as PT

HERE = Path(__file__).resolve().parent
PAPER = PS.PAPER
OUT_JSON = HERE / "output" / "paper_matchedwalk.json"
OUT_TEX = PAPER / "numbers_paper_matchedwalk.tex"
BENCH = R.BENCH
SEEDS = PS.SEEDS
GROUPS = PS.GROUPS                      # deep, grand_banks, gravel, shallow, all
GSTEM = PS.GROUP_STEM                   # Deep, Banks, Gravel, Shallow, All
WALKS = {"ref": "crw", "straighter": "crw_straighter", "turning": "crw_turning"}
WSTEM = {"ref": "Ref", "straighter": "Straighter", "turning": "Turning"}
ALPHA = PB.ALPHA

STATEMENTS: list[dict] = []


def statement(part: str, text: str, ok: bool, detail: str = "") -> bool:
    STATEMENTS.append({"part": part, "statement": text, "holds": bool(ok), "detail": detail})
    return bool(ok)


def macros_of(path: Path) -> dict:
    out = {}
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\\xspace\}", path.read_text()):
        out[m.group(1)] = m.group(2)
    return out


def jdefault(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


# ================================================================================================ part 1
def load_matched(seed: int) -> dict:
    f = BENCH / f"cur5_s3x0at3M_seed{seed}_own__ch6.json"
    d = json.loads(f.read_text())
    rec = {(r["site"], r["episode"]): r for r in d["episodes"]}
    assert PS.complete(rec), f"{f.name}: not 900 episodes"
    assert all(r.get("routed_to") == r["site"] for r in rec.values()), f"{f.name}: an episode not routed to its own site"
    experts = Path(d["experts"])
    return {"label": f.name[:-len("__ch6.json")], "rec": rec, "experts": str(experts), "file": str(f),
            "sources": json.loads((experts / "sources.json").read_text())}


def same_episodes(a: dict, b: dict, label: str) -> None:
    for k, r in a.items():
        w = b[k]
        assert r["seed"] == w["seed"] and r["start_m"] == w["start_m"] and r["source_m"] == w["source_m"], (label, k)


def part1(sx_macros: dict) -> dict:
    dt = R.direct_transit()
    oracle = R.method("oracle")
    nine = {}
    for p in R.policies():
        if p["arm"] == "s3" and p["seed"] in SEEDS:
            rec = R.load(p["path"])
            assert PS.complete(rec)
            nine[p["seed"]] = {"label": p["label"], "final": p["final"], "rec": rec, "units": PS.all_units(rec, dt)}
    assert sorted(nine) == list(SEEDS), f"generalised Stage 3 records of seeds {sorted(nine)}"
    final, matched = {}, {}
    for s in SEEDS:
        f = PS.load_latest_set("s3x0", s, "own")
        assert f is not None and f["final"], f"final Stage 3 set of seed {s} missing"
        f["units"] = PS.all_units(f["rec"], dt)
        final[s] = f
        m = load_matched(s)
        m["units"] = PS.all_units(m["rec"], dt)
        matched[s] = m
        for lab, rec in ((f["label"], f["rec"]), (m["label"], m["rec"]), (nine[s]["label"], nine[s]["rec"])):
            same_episodes(rec, oracle, lab)
    # checkpoints of the matched-step policies
    steps = {s: {site: v["stage_step"] for site, v in matched[s]["sources"]["sites"].items()} for s in SEEDS}
    req = {matched[s]["sources"]["at_stage_steps"] for s in SEEDS}
    all_steps = sorted({x for d in steps.values() for x in d.values()})
    assert all(sorted(d) == sorted(R.SITES) for d in steps.values())

    out = {"seeds": list(SEEDS), "labels": {s: {"final": final[s]["label"], "matched": matched[s]["label"], "generalised": nine[s]["label"],
                                                 "generalised_final": nine[s]["final"]} for s in SEEDS},
           "matched_stage_steps": steps, "requested_stage_steps": sorted(req), "distinct_stage_steps": all_steps, "group": {}}
    for g in GROUPS:
        cap_f = np.array([final[s]["units"]["group"][g]["capture_pct"] for s in SEEDS])
        cap_m = np.array([matched[s]["units"]["group"][g]["capture_pct"] for s in SEEDS])
        cap_n = np.array([nine[s]["units"]["group"][g]["capture_pct"] for s in SEEDS])
        n_ep = matched[SEEDS[0]]["units"]["group"][g]["n"]
        lo, hi = PS.wilson(n_ep // 2, n_ep)
        half = (hi - lo) / 2
        Gf, Gm, Dfm = PS.t_interval(cap_f - cap_n), PS.t_interval(cap_m - cap_n), PS.t_interval(cap_f - cap_m)
        resolved_f = Gf["lo"] > 0 or Gf["hi"] < 0
        large_f = abs(Gf["mean"]) > half
        share = 100.0 * Gm["mean"] / Gf["mean"] if (resolved_f or large_f) and Gf["mean"] != 0 else None
        # paired episodes per seed: matched set against the generalised policy, and the final set against the matched set
        pe = {}
        for s in SEEDS:
            ks = [k for k in matched[s]["rec"] if k[0] in GROUPS[g]]
            a, b, c = matched[s]["rec"], nine[s]["rec"], final[s]["rec"]
            ma = sum(a[k]["success"] and not b[k]["success"] for k in ks)
            mb = sum(b[k]["success"] and not a[k]["success"] for k in ks)
            fa = sum(c[k]["success"] and not a[k]["success"] for k in ks)
            fb = sum(a[k]["success"] and not c[k]["success"] for k in ks)
            pe[s] = {"n": len(ks), "matched_only": ma, "generalised_only": mb, "matched_vs_generalised_p": PB.mcnemar_exact(ma, mb),
                     "final_only": fa, "matched_only_vs_final": fb, "final_vs_matched_p": PB.mcnemar_exact(fa, fb)}
        out["group"][g] = {
            "episodes": n_ep, "capture_halfwidth_at_50pct": half,
            "final_capture": cap_f.tolist(), "matched_capture": cap_m.tolist(), "generalised_capture": cap_n.tolist(),
            "final_capture_mean": float(cap_f.mean()), "matched_capture_mean": float(cap_m.mean()), "generalised_capture_mean": float(cap_n.mean()),
            "matched_time_median": [matched[s]["units"]["group"][g]["time_median"] for s in SEEDS],
            "final_time_median": [final[s]["units"]["group"][g]["time_median"] for s in SEEDS],
            "generalised_time_median": [nine[s]["units"]["group"][g]["time_median"] for s in SEEDS],
            "gain_final": Gf, "gain_matched": Gm, "final_minus_matched": Dfm,
            "final_gain_resolved": bool(resolved_f), "final_gain_large": bool(large_f), "share_pct": share,
            "verdict_final": PS.verdict(Gf), "verdict_matched": PS.verdict(Gm), "verdict_final_minus_matched": PS.verdict(Dfm),
            "paired_episodes": pe}
        # the final-set gain of the paper, reproduced
        st = GSTEM[g]
        for key, val in ((f"psxGainStageThree{st}", PS.signed(Gf["mean"])), (f"psxGainStageThree{st}CI", f"{PS.signed(Gf['lo'])} to {PS.signed(Gf['hi'])}"),
                         (f"psxGainStageThree{st}Verdict", PS.verdict(Gf))):
            assert sx_macros.get(key) == val, f"\\{key}: macro {sx_macros.get(key)!r}, recomputed {val!r}"
    statement("1", "final-set Stage 3 gains reproduce \\psxGainStageThree{Deep,Banks,Gravel,Shallow,All} and their intervals", True)

    # ---- cost
    prev = json.loads((HERE / "output" / "paper_sitespec.json").read_text())["cost"]
    have_t7 = PS.T7.is_dir()
    cost = {"have_hours": False, "t7": str(PS.T7), "sets": {}, "note": prev["hours_note"]}
    hours_ok = have_t7
    for s in SEEDS:
        per = {}
        fin = prev["sets"][f"three/{s}"]["site"]
        for site, v in matched[s]["sources"]["sites"].items():
            entry = {"stage_step": v["stage_step"], "global_step": v["global_step"], "source": v["source"]}
            if have_t7:
                try:
                    c = PS.chain_cost(v["source"], v["global_step"], [f"cur5_s0x_{site}"])
                    entry.update(steps=c["steps"], hours=c["hours"], last_stage_steps=c["last_stage_steps"],
                                 stage_steps=[x["steps"] for x in c["stages"]], stage_hours=[x["hours"] for x in c["stages"]],
                                 extended=[x["extended_past_last_evaluation"] for x in c["stages"]], is_run_of_record=c["is_run_of_record"])
                    assert c["last_stage_steps"] == v["stage_step"], (s, site, c["last_stage_steps"], v["stage_step"])
                    # the earlier stages are the same runs as those of the final set
                    assert entry["stage_steps"][:2] == fin[site]["stage_steps"][:2], (s, site, entry["stage_steps"], fin[site]["stage_steps"])
                    assert all(abs(a - b) < 1e-6 for a, b in zip(entry["stage_hours"][:2], fin[site]["stage_hours"][:2])), (s, site)
                    assert not any(entry["extended"]), (s, site, "checkpoint past the last evaluation")
                except (FileNotFoundError, KeyError, AssertionError) as exc:
                    entry["hours_error"] = repr(exc)
                    hours_ok = False
            per[site] = entry
        cost["sets"][s] = per
    nine_cost = {s: prev["nine_site"][f"s3/{s}"] for s in SEEDS}
    set_final = {s: prev["sets"][f"three/{s}"] for s in SEEDS}
    cost["final_set_hours"] = {s: set_final[s]["hours"] for s in SEEDS}
    cost["final_set_steps"] = {s: set_final[s]["steps"] for s in SEEDS}
    cost["generalised_hours"] = {s: nine_cost[s]["hours"] for s in SEEDS}
    cost["generalised_steps"] = {s: nine_cost[s]["steps"] for s in SEEDS}
    if hours_ok:
        cost["have_hours"] = True
        mh = {s: sum(v["hours"] for v in cost["sets"][s].values()) for s in SEEDS}
        ms = {s: sum(v["steps"] for v in cost["sets"][s].values()) for s in SEEDS}
        cost["matched_set_hours"], cost["matched_set_steps"] = mh, ms
        cost["matched_over_final_hours"] = {s: mh[s] / set_final[s]["hours"] for s in SEEDS}
        cost["matched_over_generalised_hours"] = {s: mh[s] / nine_cost[s]["hours"] for s in SEEDS}
        cost["matched_over_generalised_steps"] = {s: ms[s] / nine_cost[s]["steps"] for s in SEEDS}
        cost["matched_stage3_hours_per_policy"] = [v["stage_hours"][2] for s in SEEDS for v in cost["sets"][s].values()]
    else:
        ms = {s: sum(set_final[s]["site"][site]["stage_steps"][0] + set_final[s]["site"][site]["stage_steps"][1] + steps[s][site]
                     for site in R.SITES) for s in SEEDS}
        cost["matched_set_steps"] = ms
        cost["matched_over_generalised_steps"] = {s: ms[s] / nine_cost[s]["steps"] for s in SEEDS}
    out["cost"] = cost

    # ---- caveat: range-independent steps per site before the range-dependent stage
    s2_per_site = {s: nine_cost[s]["stage_steps"]["S2"] / 9 for s in SEEDS}
    s1_nine = {s: nine_cost[s]["stage_steps"]["S1"] for s in SEEDS}
    one = {g: [set_final[s]["site"][site]["stage_steps"][1] for s in SEEDS for site in ss] for g, ss in GROUPS.items()}
    zero = {g: [set_final[s]["site"][site]["stage_steps"][0] for s in SEEDS for site in ss] for g, ss in GROUPS.items()}
    at_thr = {g: int(sum(set_final[s]["site"][site]["stage_one_at_threshold"] for s in SEEDS for site in ss)) for g, ss in GROUPS.items()}
    out["caveat"] = {"generalised_stage2_steps_per_site": s2_per_site, "generalised_stage1_steps_at_atl3": s1_nine,
                     "domain_specific_stage1_steps_at_site": one, "domain_specific_stage0_steps_at_site": zero,
                     "domain_specific_stage1_at_threshold": at_thr,
                     "note": "Stage 2 is range-independent at all nine sites; Stage 1 of a domain-specific chain is range-independent "
                             "at its site, after Stage 0 at the site depth"}
    return out


# ================================================================================================ part 2
def site_grid() -> dict:
    """The x and y node coordinates of each site (paper_sites.json grid: nodes and node spacing), all that
    paper_sites.coverage needs; built without the simulator."""
    S = json.loads((HERE / "output" / "paper_sites.json").read_text())["sites"]
    return {s: {"x": np.arange(S[s]["grid"]["nodes"][0]) * S[s]["grid"]["node_spacing_m"],
                "y": np.arange(S[s]["grid"]["nodes"][1]) * S[s]["grid"]["node_spacing_m"]} for s in R.SITES}


def walk_coverage(run: dict, M: dict) -> dict:
    site = {s: PT.coverage(run, s, M) for s in R.SITES}
    out = {"site": {s: {n: site[s][n] for n in ("200", "400", "865")} for s in R.SITES}, "group": {}}
    for g, ss in list(R.GROUPS.items()) + [("five", R.GROUPS["gravel"] + R.GROUPS["shallow"]), ("all", R.SITES)]:
        out["group"][g] = {}
        for n in ("200", "400", "865"):
            v = [site[s][n]["mean_pct"] for s in ss if site[s][n]["mean_pct"] is not None and site[s][n]["episodes"] >= 5]
            out["group"][g][n] = float(np.mean(v)) if len(v) == len(ss) else None
    return out


def bench_counts(pols: list, walk: PB.Rec) -> dict:
    """\\pb<Scope><Row>{Below,Above}Crw and {Faster,Slower}Crw as paper_bench.analyse computes them."""
    comp = {p.label: {sc: PB.compare(p, walk, sc) for sc in PB.SCOPES} for p in pols}
    for sc in PB.SCOPES:
        adj = PB.holm([comp[p.label][sc]["mcnemar_p"] for p in pols])
        for p, a in zip(pols, adj):
            comp[p.label][sc]["mcnemar_p_holm"] = a
    rows = {arm: [p for p in pols if p.meta["arm"] == arm] for arm in PB.STAGE_ARMS}
    rows["pol"] = list(pols)
    out = {}
    for sc in PB.SCOPES:
        for arm, rs in rows.items():
            if not rs:
                continue
            A = [comp[p.label][sc] for p in rs]
            T = f"{PB.SCOPE_TAG[sc]}{PB.ROW_TAG[arm]}"
            out[f"pb{T}BelowCrw"] = sum(a["mcnemar_p_holm"] < ALPHA and a["capture_diff_points"] < 0 for a in A)
            out[f"pb{T}AboveCrw"] = sum(a["mcnemar_p_holm"] < ALPHA and a["capture_diff_points"] > 0 for a in A)
            out[f"pb{T}LevelCrw"] = len(A) - out[f"pb{T}BelowCrw"] - out[f"pb{T}AboveCrw"]
            if sc in PB.GROUP_SCOPES:
                out[f"pb{T}FasterCrw"] = sum(a["time_multiple_diff"]["hi"] < 0 for a in A)
                out[f"pb{T}SlowerCrw"] = sum(a["time_multiple_diff"]["lo"] > 0 for a in A)
    return out


def sites_claims(runs: dict, walk: dict, cov: dict, ST: dict) -> dict:
    """The quantities of paper_sites.py that involve the walk, and its statements that involve the walk."""
    labels = list(runs)
    five = R.GROUPS["gravel"] + R.GROUPS["shallow"]
    G = {}
    for g, ss in list(R.GROUPS.items()) + [("five", five), ("all", R.SITES)]:
        keys = [(s, i) for s in ss for i in range(100)]
        each = []
        for lab in labels:
            b = sum(walk[k]["success"] and not runs[lab][k]["success"] for k in keys)
            c = sum(runs[lab][k]["success"] and not walk[k]["success"] for k in keys)
            each.append({"label": lab, "walk_only": b, "policy_only": c, "p": PT.mcnemar_p(b, c)})
        for q, a in zip(each, PT.holm([q["p"] for q in each])):
            q["p_holm"] = a
        below = sum(q["p_holm"] < 0.05 and q["walk_only"] > q["policy_only"] for q in each)
        above = sum(q["p_holm"] < 0.05 and q["policy_only"] > q["walk_only"] for q in each)
        pol_cap = [100.0 * sum(runs[lab][k]["success"] for k in keys) / len(keys) for lab in labels]
        ok = [walk[k] for k in keys if walk[k]["success"]]
        G[g] = {"policies_capture_mean": float(np.mean(pol_cap)), "walk_capture_pct": 100.0 * len(ok) / len(keys),
                "below": below, "above": above, "level": len(each) - below - above,
                "walk_captures_24h_before_step_692": sum(PT.BAT_STEP - PT.BAT_WINDOW <= r["steps"] < PT.BAT_STEP for r in ok),
                "walk_captures_from_step_692": sum(r["steps"] >= PT.BAT_STEP for r in ok)}
    site_min = {s: min(100.0 * sum(runs[lab][(s, i)]["success"] for i in range(100)) / 100 for lab in labels) for s in R.SITES}
    site_walk = {s: 100.0 * sum(walk[(s, i)]["success"] for i in range(100)) / 100 for s in R.SITES}
    pg = ST["groups"]
    c = {
        "three deep sites and Grand Banks: every nine-site policy above the correlated random walk at every site":
            all(site_min[s] > site_walk[s] for s in R.GROUPS["deep"] + ["grand_banks"]),
        "each of the other five sites: at least one nine-site policy at or below the correlated random walk":
            all(site_min[s] <= site_walk[s] for s in five),
        "five sites: no nine-site policy significantly above the correlated random walk": G["five"]["above"] == 0,
        "five sites: mean capture of the nine-site policies below the correlated random walk":
            G["five"]["policies_capture_mean"] < G["five"]["walk_capture_pct"],
        "three sites: coverage of the policies below the lawnmower and the random walk after 400 steps":
            pg["shallow"]["policies"]["coverage_400_pct"] < min(pg["shallow"]["methods"]["lawnmower"]["coverage_400_pct"], cov["group"]["shallow"]["400"]),
        "three sites: coverage of the policies below the random walk at the episode limit":
            pg["shallow"]["policies"]["coverage_865_pct"] < cov["group"]["shallow"]["865"],
        "Celtic Sea, North-west Australia: coverage of the policies below the random walk at the episode limit":
            pg["gravel"]["policies"]["coverage_865_pct"] < cov["group"]["gravel"]["865"],
        "five sites: fewer captures from step 692 than in the 24 h before it for the correlated random walk":
            G["five"]["walk_captures_from_step_692"] < G["five"]["walk_captures_24h_before_step_692"],
    }
    return {"groups": G, "site_policy_min": site_min, "site_walk": site_walk, "claims": c,
            "macros": {"pstFiveCap": PT.num(G["five"]["policies_capture_mean"]), "pstFiveCrw": PT.num(G["five"]["walk_capture_pct"]),
                       "pstFiveBelowN": PT.WORDS[G["five"]["below"]], "pstFiveLevelN": PT.WORDS[G["five"]["level"]],
                       "pstFiveAboveN": PT.WORDS[G["five"]["above"]],
                       "pstThreeCrwCovEnd": PT.num(cov["group"]["shallow"]["865"]), "pstTwoCrwCovEnd": PT.num(cov["group"]["gravel"]["865"])}}


def sitespec_walk(sets: dict, walk: dict) -> dict:
    """\\psxWalkGain<Family><Group>: the set with the site given minus the walk, per seed, t interval over the seeds."""
    out = {}
    for fam, F in PS.FAMILIES.items():
        stem = F["stem"]
        for g, ss in GROUPS.items():
            per, ps = [], []
            for s in SEEDS:
                a = sets[(fam, s)]["rec"]
                ks = [k for k in a if k[0] in ss]
                only_a = sum(a[k]["success"] and not walk[k]["success"] for k in ks)
                only_b = sum(walk[k]["success"] and not a[k]["success"] for k in ks)
                per.append(100 * (only_a - only_b) / len(ks))
                ps.append((only_a, only_b, PS.mcnemar(only_a, only_b)))
            W = PS.t_interval(per)
            out[f"psxWalkGain{stem}{GSTEM[g]}"] = PS.signed(W["mean"])
            out[f"psxWalkGain{stem}{GSTEM[g]}CI"] = f"{PS.signed(W['lo'])} to {PS.signed(W['hi'])}"
            out[f"psxWalkGain{stem}{GSTEM[g]}Verdict"] = PS.verdict(W)
            out[f"_seedsAbove{stem}{GSTEM[g]}"] = sum(p < ALPHA and a > b for a, b, p in ps)   # per seed, uncorrected
            adj = PB.holm([p for _, _, p in ps])                                              # per seed, Holm over the seeds
            out[f"_seedsAboveHolm{stem}{GSTEM[g]}"] = sum(q < ALPHA and a > b for (a, b, _), q in zip(ps, adj))
            out[f"_seedsBelowHolm{stem}{GSTEM[g]}"] = sum(q < ALPHA and a < b for (a, b, _), q in zip(ps, adj))
    return out


def cross_counts(recs: dict, walk: dict) -> dict:
    """Cross-site counts against the walk as paper_sitespec.main computes them (one seed of the test)."""
    deep = R.GROUPS["deep"]
    rest = [s for s in R.SITES if s not in deep]
    P = {}
    for tr in R.SITES:
        for te in R.SITES:
            ks = [(te, i) for i in range(100)]
            po = sum(bool(recs[tr][q]["success"]) and not walk[q]["success"] for q in ks)
            wo = sum(bool(walk[q]["success"]) and not recs[tr][q]["success"] for q in ks)
            P[(tr, te)] = {"policy_only": po, "walk_only": wo, "p": PS.mcnemar(po, wo),
                           "cap": 100.0 * sum(bool(recs[tr][q]["success"]) for q in ks) / 100,
                           "walk": 100.0 * sum(bool(walk[q]["success"]) for q in ks) / 100}
    fams = {"Outside": [(tr, te) for tr in rest for te in R.SITES if te != tr], "DeepAway": [(tr, te) for tr in deep for te in rest],
            "OffDiagonal": [(tr, te) for tr in R.SITES for te in R.SITES if te != tr]}
    out, above_pairs = {}, {}
    for stem, pairs in fams.items():
        adj = PB.holm([P[c]["p"] for c in pairs])
        up = [c for c, a in zip(pairs, adj) if a < ALPHA and P[c]["policy_only"] > P[c]["walk_only"]]
        dn = [c for c, a in zip(pairs, adj) if a < ALPHA and P[c]["policy_only"] < P[c]["walk_only"]]
        out[f"psxCross{stem}PairedAboveHolm"] = len(up)
        out[f"psxCross{stem}PairedBelowHolm"] = len(dn)
        upu = [c for c in pairs if P[c]["p"] < ALPHA and P[c]["policy_only"] > P[c]["walk_only"]]
        dnu = [c for c in pairs if P[c]["p"] < ALPHA and P[c]["policy_only"] < P[c]["walk_only"]]
        out[f"psxCross{stem}PairedAboveUncorr"] = len(upu)
        out[f"psxCross{stem}PairedBelowUncorr"] = len(dnu)
        above_pairs[stem] = [f"{a}>{b}" for a, b in up]
        out[f"_{stem}AbovePairsHolm"] = above_pairs[stem]
    raw = [(P[c]["cap"], P[c]["walk"]) for c in fams["Outside"]]
    out["psxCrossOutsideRawAbove"] = sum(a > b for a, b in raw)
    out["psxCrossOutsideRawEqual"] = sum(a == b for a, b in raw)
    out["psxCrossOutsideRawBelow"] = sum(a < b for a, b in raw)
    out["psxCrossDeepAwayRawBelow"] = sum(P[c]["cap"] < P[c]["walk"] for c in fams["DeepAway"])
    dw = [f"{a}>{b}" for a in deep for b in deep if a != b]
    out["psxCrossDeepWithinPairedAboveHolm"] = sum(p in dw for p in above_pairs["OffDiagonal"])
    group_of = {s: g for g, ss in R.GROUPS.items() for s in ss}
    # main.tex: "Outside the site group of training, ... resolved above the random walk in no cell" (off-diagonal family, Holm)
    out["_aboveOutsideGroupHolm"] = sum(group_of[p.split(">")[0]] != group_of[p.split(">")[1]] for p in above_pairs["OffDiagonal"])
    out["_aboveOutsideGroupUncorr"] = sum(group_of[a] != group_of[b] and P[(a, b)]["p"] < ALPHA and P[(a, b)]["policy_only"] > P[(a, b)]["walk_only"]
                                          for a, b in fams["OffDiagonal"])
    return out


def word_or_int(v) -> str:
    return PS.WORDS[v] if isinstance(v, int) and v < len(PS.WORDS) else str(v)


def part2() -> dict:
    oracle = R.method("oracle")
    direct = np.array([float(oracle[k]["steps"]) for k in PB.KEYS])
    raw = {w: R.method(name) for w, name in WALKS.items()}
    meta = {w: {k: v for k, v in json.loads((BENCH / f"{name}__ch6.json").read_text()).items() if k != "episodes"} for w, name in WALKS.items()}
    for w, run in raw.items():
        same_episodes(run, raw["ref"], w)
        assert all(r["snr"] is None and not r["n_detected"] for r in run.values()), f"{w}: a walk record with sonar input"
    recs = {w: PB.Rec(name, raw[w], direct, {"kind": "method"}) for w, name in WALKS.items()}
    M = site_grid()
    out = {"turn_probabilities": {w: (meta[w].get("turn_probabilities") or [0.05, 0.2, 0.5, 0.2, 0.05]) for w in WALKS},
           "turn_frequencies_from_tracks": {w: meta[w].get("turn_frequencies_from_tracks") for w in WALKS}, "walk": {}, "vs_ref": {}}
    assert meta["straighter"]["reference_turn_probabilities"] == out["turn_probabilities"]["ref"] == meta["turning"]["reference_turn_probabilities"]
    cov = {}
    for w in WALKS:
        cov[w] = walk_coverage(raw[w], M)
        out["walk"][w] = {"scopes": {sc: PB.scope_stats(recs[w], sc) for sc in PB.GROUP_SCOPES}, "coverage": cov[w]}
        for sc in PB.GROUP_SCOPES:
            out["walk"][w]["scopes"][sc].pop("failed_episodes_squares", None)
    # the reference walk reproduces paper_sites.json coverage
    ST = json.loads((HERE / "output" / "paper_sites.json").read_text())
    for s in R.SITES:
        for n in ("200", "400", "865"):
            a, b = cov["ref"]["site"][s][n], ST["sites"][s]["methods"]["crw"]["coverage_pct"][n]
            assert abs(a["mean_pct"] - b["mean_pct"]) < 1e-9 and a["episodes"] == b["episodes"], (s, n, a, b)
    for g in ("gravel", "shallow", "five", "all"):
        assert abs(cov["ref"]["group"][g]["865"] - ST["groups"][g]["methods"]["crw"]["coverage_865_pct"]) < 1e-9
    statement("2", "reference walk coverage reproduces output/paper_sites.json", True)
    for w in ("straighter", "turning"):
        C = {sc: PB.compare(recs[w], recs["ref"], sc) for sc in PB.GROUP_SCOPES}
        groups = [sc for sc in PB.GROUP_SCOPES if sc != "all"]
        for sc, a in zip(groups, PB.holm([C[sc]["mcnemar_p"] for sc in groups])):
            C[sc]["mcnemar_p_holm_over_groups"] = a
        C["all"]["mcnemar_p_holm_over_groups"] = None
        out["vs_ref"][w] = C

    # ---- the statements of the paper against the walk, with each walk in place of the reference
    pb_macros = macros_of(PAPER / "numbers_paper_bench.tex")
    pst_macros = macros_of(PAPER / "numbers_paper_sites.tex")
    psx_macros = macros_of(PAPER / "numbers_paper_sitespec.tex")
    pols = []
    for p in R.policies():
        if p["arm"] in PB.STAGE_ARMS:
            pols.append(PB.Rec(p["label"], R.load(p["path"]), direct, {"kind": "policy", "arm": p["arm"], "seed": p["seed"]}))
    runs = {p["label"]: R.load(p["path"]) for p in R.policies() if p["arm"] in PT.ARMS}
    sets = {}
    for fam, F in PS.FAMILIES.items():
        for s in SEEDS:
            sets[(fam, s)] = PS.load_latest_set(F["tag"], s, "own")
    X = json.loads((HERE / "output" / "paper_sitespec.json").read_text())["cross"]
    cross = {}
    for s in X["seeds"]:
        names = X["matrix"][str(s)]["records"]          # the records paper_sitespec read, in the order of R.SITES
        assert len(names) == len(R.SITES) and all(f"_from_{tr}__" in n for tr, n in zip(R.SITES, names)), names
        cross[s] = {tr: R.load(PS.CROSS / n) for tr, n in zip(R.SITES, names)}
    assert len(X["seeds"]) == 1, "the cross-site counts below are written for one seed of the test"

    counts = {}
    for w in WALKS:
        b = bench_counts(pols, recs[w])
        stc = sites_claims(runs, raw[w], cov[w], ST)
        sx = sitespec_walk(sets, raw[w])
        cx = cross_counts(cross[X["seeds"][0]], raw[w])
        counts[w] = {"bench": b, "sites": stc, "sitespec": sx, "cross": cx}
    # with the reference walk every recomputed value equals the macro of the manuscript
    ref = counts["ref"]
    bad = [k for k, v in ref["bench"].items() if k in pb_macros and pb_macros[k] != str(v)]
    assert not bad, f"paper_bench counts differ from the macros: {bad[:6]}"
    n_checked = sum(k in pb_macros for k in ref["bench"])
    assert n_checked > 100, n_checked
    for k, v in ref["sites"]["macros"].items():
        assert pst_macros[k] == v, (k, pst_macros[k], v)
    assert all(ST["claims"][c] == v for c, v in ref["sites"]["claims"].items()), "paper_sites claims differ"
    for k, v in ref["sitespec"].items():
        if not k.startswith("_"):
            assert psx_macros[k] == v, (k, psx_macros[k], v)
    for k, v in ref["cross"].items():
        if not k.startswith("_") and k in psx_macros:
            assert psx_macros[k] == word_or_int(v), (k, psx_macros[k], v)
    statement("2", f"reference walk reproduces {n_checked} paper_bench counts, the pstFive macros, the paper_sites claims, "
                   "the psxWalkGain macros and the cross-site counts", True)
    # changes
    changes = {}
    for w in ("straighter", "turning"):
        ch = []
        for part in ("bench", "sitespec", "cross"):
            for k, v in counts[w][part].items():
                if counts["ref"][part][k] != v:
                    ch.append({"what": k, "ref": counts["ref"][part][k], "variant": v})
        for k, v in counts[w]["sites"]["macros"].items():
            if counts["ref"]["sites"]["macros"][k] != v:
                ch.append({"what": k, "ref": counts["ref"]["sites"]["macros"][k], "variant": v})
        for k, v in counts[w]["sites"]["claims"].items():
            if counts["ref"]["sites"]["claims"][k] != v:
                ch.append({"what": "claim: " + k, "ref": counts["ref"]["sites"]["claims"][k], "variant": v})
        changes[w] = ch
    out["counts"] = {w: {"bench": c["bench"], "sites": {k: v for k, v in c["sites"].items()}, "sitespec": c["sitespec"], "cross": c["cross"]}
                     for w, c in counts.items()}
    out["changes"] = changes
    # the statements of main.tex about the walk
    main_claims = {}
    for w in WALKS:
        c = counts[w]
        b = c["bench"]
        main_claims[w] = {
            "l.258/2042/2161: North Sea, Persian Gulf, Yellow Sea: no generalised policy resolved above the walk (group and each site)":
                b["pbNsPgYsPolAboveCrw"] == 0 and all(b[f"pb{t}PolAboveCrw"] == 0 for t in ("Ns", "Ys", "Pg")),
            "l.1367: Celtic Sea, North-west Australia: counts above and below the walk (Pol)": (b["pbCelNwaPolAboveCrw"], b["pbCelNwaPolBelowCrw"]),
            "l.1370: North Sea, Persian Gulf, Yellow Sea: counts below and above the walk (Pol)": (b["pbNsPgYsPolBelowCrw"], b["pbNsPgYsPolAboveCrw"]),
            "l.1365: five sites: mean capture of the generalised policies no better than the walk (mean below, none resolved above)":
                c["sites"]["claims"]["five sites: mean capture of the nine-site policies below the correlated random walk"] and c["sites"]["groups"]["five"]["above"] == 0,
            "l.1451/2045: failed-episode coverage of the policies below the walk at the limit (three high-loss sites and gravel shelves)":
                c["sites"]["claims"]["three sites: coverage of the policies below the random walk at the episode limit"]
                and c["sites"]["claims"]["Celtic Sea, North-west Australia: coverage of the policies below the random walk at the episode limit"],
            "l.1674/2042: domain-specific Stage 3 and Stage 4b sets at the three high-loss sites: interval of the difference from the walk includes zero":
                c["sitespec"]["psxWalkGainStageThreeShallowVerdict"] == "includes zero" and c["sitespec"]["psxWalkGainStageFourBShallowVerdict"] == "includes zero",
            "l.2042: no domain-specific set of any seed resolved above the walk at the three high-loss sites (exact McNemar per seed, uncorrected)":
                c["sitespec"]["_seedsAboveStageThreeShallow"] == 0 and c["sitespec"]["_seedsAboveStageFourBShallow"] == 0,
            "l.2042: no domain-specific set of any seed resolved above the walk at the three high-loss sites (exact McNemar per seed, Holm over the three seeds)":
                c["sitespec"]["_seedsAboveHolmStageThreeShallow"] == 0 and c["sitespec"]["_seedsAboveHolmStageFourBShallow"] == 0,
            "replacement l.1365: five sites: mean capture of the generalised policies below that of the walk":
                c["sites"]["groups"]["five"]["policies_capture_mean"] < c["sites"]["groups"]["five"]["walk_capture_pct"],
            "replacement l.1370: Celtic Sea, North-west Australia and the three high-loss seas: at most one generalised policy resolved above the walk":
                max(b["pbCelNwaPolAboveCrw"], b["pbNsPgYsPolAboveCrw"]) <= 1,
            "l.1681: deep-water policies at the other deep sites: cells resolved above the walk (Holm, off-diagonal)": c["cross"]["psxCrossDeepWithinPairedAboveHolm"],
            "l.1682/1684: deep-water policies at the six shelf sites: all 18 cells below the walk (raw and Holm)":
                c["cross"]["psxCrossDeepAwayRawBelow"] == 18 and c["cross"]["psxCrossDeepAwayPairedBelowHolm"] == 18,
            "l.1691-1696: six shelf policies away from home: raw above, equal, below; Holm below, above":
                (c["cross"]["psxCrossOutsideRawAbove"], c["cross"]["psxCrossOutsideRawEqual"], c["cross"]["psxCrossOutsideRawBelow"],
                 c["cross"]["psxCrossOutsidePairedBelowHolm"], c["cross"]["psxCrossOutsidePairedAboveHolm"]),
            "l.2069: outside the site group of training, no cell resolved above the walk (Holm, off-diagonal family)": c["cross"]["_aboveOutsideGroupHolm"] == 0,
        }
    out["main_tex_claims"] = main_claims
    for k in main_claims["ref"]:
        for w in ("straighter", "turning"):
            r, v = main_claims["ref"][k], main_claims[w][k]
            if isinstance(r, bool):
                statement("2", f"[{w}] {k}", v, "" if v == r else f"reference {r}, variant {v}")
            else:
                statement("2", f"[{w}] {k}: unchanged", v == r, f"reference {r}, variant {v}")
    return out


# ================================================================================================ macros
def write_tex(P1: dict, P2: dict) -> int:
    M: dict = {}
    F: dict = {}
    f1, signed, rng, f0 = PS.f1, PS.signed, PS.rng, PS.f0
    # ---- part 1
    F["pmwHaveMatched"] = True                    # part1() stops on any incomplete record
    M["pmwMatchedSteps"] = rng([x / 1e6 for x in P1["distinct_stage_steps"]])
    M["pmwRequestedSteps"] = rng([x / 1e6 for x in P1["requested_stage_steps"]])
    M["pmwMatchedPolicies"] = str(sum(len(v) for v in P1["matched_stage_steps"].values()))
    M["pmwMatchedSeeds"] = PS.WORDS[len(P1["seeds"])]
    for g, st in GSTEM.items():
        E = P1["group"][g]
        M[f"pmwMatchedCap{st}"] = f1(E["matched_capture_mean"])
        M[f"pmwMatchedCap{st}Range"] = rng(E["matched_capture"])
        M[f"pmwFinalCap{st}"] = f1(E["final_capture_mean"])
        M[f"pmwNineCap{st}"] = f1(E["generalised_capture_mean"])
        M[f"pmwMatchedTime{st}"] = rng(E["matched_time_median"])
        for key, G in (("MatchedGain", E["gain_matched"]), ("FinalGain", E["gain_final"]), ("FinalMinusMatched", E["final_minus_matched"])):
            M[f"pmw{key}{st}"] = signed(G["mean"])
            M[f"pmw{key}{st}CI"] = f"{signed(G['lo'])} to {signed(G['hi'])}"
            M[f"pmw{key}{st}Verdict"] = PS.verdict(G)
            F[f"pmw{key}{st}Resolved"] = PS.verdict(G) != "includes zero"
        F[f"pmwHaveShare{st}"] = E["share_pct"] is not None
        if E["share_pct"] is not None:
            M[f"pmwShare{st}"] = f0(E["share_pct"])
    C = P1["cost"]
    F["pmwHaveHours"] = C["have_hours"]
    M["pmwMatchedSetSteps"] = rng([v / 1e6 for v in C["matched_set_steps"].values()], f0)
    M["pmwMatchedStepsRatioNine"] = rng(list(C["matched_over_generalised_steps"].values()))
    M["pmwFinalSetSteps"] = rng([v / 1e6 for v in C["final_set_steps"].values()], f0)
    M["pmwNineSteps"] = rng([v / 1e6 for v in C["generalised_steps"].values()], f0)
    if C["have_hours"]:
        M["pmwMatchedSetHours"] = rng(list(C["matched_set_hours"].values()), f0)
        M["pmwFinalSetHours"] = rng(list(C["final_set_hours"].values()), f0)
        M["pmwNineHours"] = rng(list(C["generalised_hours"].values()), f0)
        M["pmwMatchedHoursRatioFinal"] = rng(list(C["matched_over_final_hours"].values()), lambda x: f"{x:.2f}")
        M["pmwMatchedHoursRatioNine"] = rng(list(C["matched_over_generalised_hours"].values()))
    K = P1["caveat"]
    M["pmwNineRiPerSite"] = rng([v / 1e6 for v in K["generalised_stage2_steps_per_site"].values()])
    for g, st in GSTEM.items():
        M[f"pmwOneSteps{st}"] = rng([v / 1e6 for v in K["domain_specific_stage1_steps_at_site"][g]], f0)
        M[f"pmwOneAtThreshold{st}"] = str(K["domain_specific_stage1_at_threshold"][g])
        M[f"pmwOnePolicies{st}"] = str(len(K["domain_specific_stage1_steps_at_site"][g]))
    # ---- part 2
    tp = P2["turn_probabilities"]
    for w, st in WSTEM.items():
        p = tp[w]
        M[f"pmwTurn{st}Zero"], M[f"pmwTurn{st}Small"], M[f"pmwTurn{st}Large"] = (f"{p[2]:g}", f"{p[1]:g}", f"{p[0]:g}")
        for sc in PB.GROUP_SCOPES:
            gs = {"all": "All", "deep": "Deep", "grand_banks": "Banks", "gravel": "Gravel", "shallow": "Shallow"}[sc]
            d = P2["walk"][w]["scopes"][sc]
            M[f"pmwWalk{st}Cap{gs}"] = f1(d["capture_pct"])
            M[f"pmwWalk{st}Cap{gs}CI"] = f"{f1(d['wilson_lo'])} to {f1(d['wilson_hi'])}"
            M[f"pmwWalk{st}Med{gs}"] = f1(d["median_multiple"])
            F[f"pmwWalk{st}Med{gs}LowerBound"] = d["median_is_lower_bound"]
            cg = P2["walk"][w]["coverage"]["group"]["all" if sc == "all" else sc]["865"]
            if cg is not None:
                M[f"pmwWalk{st}Cov{gs}"] = f0(cg)
            if w != "ref":
                c = P2["vs_ref"][w][sc]
                M[f"pmwWalk{st}Diff{gs}"] = signed(c["capture_diff_points"])
                M[f"pmwWalk{st}Diff{gs}CI"] = f"{signed(c['newcombe_lo'])} to {signed(c['newcombe_hi'])}"
                p_use = c["mcnemar_p_holm_over_groups"] if sc != "all" else c["mcnemar_p"]
                M[f"pmwWalk{st}P{gs}"] = PB.pval(p_use)
                F[f"pmwWalk{st}Resolved{gs}"] = p_use < ALPHA
        if w != "ref":
            groups = [sc for sc in PB.GROUP_SCOPES if sc != "all"]
            F[f"pmwWalk{st}AnyGroupResolved"] = any(P2["vs_ref"][w][sc]["mcnemar_p_holm_over_groups"] < ALPHA for sc in groups)
            caps = [P2["walk"][w]["scopes"][sc]["capture_pct"] for sc in groups]
            M[f"pmwWalk{st}CapGroupMin"], M[f"pmwWalk{st}CapGroupMax"] = f1(min(caps)), f1(max(caps))
            diffs = [P2["vs_ref"][w][sc]["capture_diff_points"] for sc in groups]
            M[f"pmwWalk{st}DiffGroupMin"], M[f"pmwWalk{st}DiffGroupMax"] = signed(min(diffs)), signed(max(diffs))
            n = len(P2["changes"][w])
            M[f"pmwWalk{st}Changes"] = word_or_int(n)
            F[f"pmwWalk{st}NoChange"] = n == 0
            # the counts of main.tex lines 1367 and 1370 under the variant
            b = P2["counts"][w]["bench"]
            for k in ("CelNwaPolAboveCrw", "CelNwaPolBelowCrw", "NsPgYsPolAboveCrw", "NsPgYsPolBelowCrw"):
                M[f"pmwWalk{st}{k}"] = str(b["pb" + k])
            M[f"pmwWalk{st}FiveCrw"] = P2["counts"][w]["sites"]["macros"]["pstFiveCrw"]
    allw = list(WALKS)
    C2 = P2["counts"]
    five_cap = C2["ref"]["sites"]["groups"]["five"]["policies_capture_mean"]
    five_walk = {w: C2[w]["sites"]["groups"]["five"]["walk_capture_pct"] for w in allw}
    M["pmwFiveCrwOtherMin"] = PT.num(min(five_walk[w] for w in ("straighter", "turning")))
    M["pmwFiveCrwOtherMax"] = PT.num(max(five_walk[w] for w in ("straighter", "turning")))
    F["pmwFiveCapBelowAllWalks"] = all(five_cap < v for v in five_walk.values())
    M["pmwFiveAboveMax"] = PT.WORDS[max(C2[w]["sites"]["groups"]["five"]["above"] for w in allw)]
    F["pmwHaveWalkVariants"] = True
    for tag in ("CelNwa", "NsPgYs"):            # over the two variant walks
        below = [C2[w]["bench"][f"pb{tag}PolBelowCrw"] for w in ("straighter", "turning")]
        above = [C2[w]["bench"][f"pb{tag}PolAboveCrw"] for w in ("straighter", "turning")]
        M[f"pmw{tag}BelowMin"], M[f"pmw{tag}BelowMax"] = str(min(below)), str(max(below))
        M[f"pmw{tag}AboveMax"] = PB.words(max(above))
        M[f"pmw{tag}AboveMin"] = PB.words(min(above))
    for w in ("straighter", "turning"):
        st = WSTEM[w]
        cx = C2[w]["cross"]
        M[f"pmwWalk{st}OutsideBelowHolm"] = str(cx["psxCrossOutsidePairedBelowHolm"])
        M[f"pmwWalk{st}OutsideAboveHolm"] = word_or_int(cx["psxCrossOutsidePairedAboveHolm"])
        F[f"pmwWalk{st}OutsideAnyAboveHolm"] = cx["psxCrossOutsidePairedAboveHolm"] > 0
        pairs = [p.split(">") for p in cx["_OutsideAbovePairsHolm"]]
        if pairs:
            M[f"pmwWalk{st}OutsideAbovePairs"] = PS.listing([f"the {R.SITE_NAMES[a]} policy at {PS.SITE_PROSE[b]}" for a, b in pairs])
        sx = C2[w]["sitespec"]
        n_up = sx["_seedsAboveHolmStageThreeShallow"] + sx["_seedsAboveHolmStageFourBShallow"]
        M[f"pmwWalk{st}SetsShallowAboveHolm"] = PB.words(n_up)
    F["pmwSetsShallowMeanIncludesZeroAllWalks"] = all(C2[w]["sitespec"][f"psxWalkGain{f}ShallowVerdict"] == "includes zero"
                                                      for w in allw for f in ("StageThree", "StageFourB"))
    F["pmwNineShallowNoneAboveVariants"] = all(C2[w]["bench"]["pbNsPgYsPolAboveCrw"] == 0 for w in ("straighter", "turning"))
    F["pmwNineShallowNoneAboveAllWalks"] = all(C2[w]["bench"]["pbNsPgYsPolAboveCrw"] == 0 and
                                               all(C2[w]["bench"][f"pb{t}PolAboveCrw"] == 0 for t in ("Ns", "Ys", "Pg")) for w in allw)
    F["pmwPolicyCoverageBelowAllWalks"] = all(C2[w]["sites"]["claims"]["three sites: coverage of the policies below the random walk at the episode limit"]
                                              and C2[w]["sites"]["claims"]["Celtic Sea, North-west Australia: coverage of the policies below the random walk at the episode limit"]
                                              for w in allw)
    F["pmwDeepBanksAboveAllWalks"] = all(C2[w]["sites"]["claims"]["three deep sites and Grand Banks: every nine-site policy above the correlated random walk at every site"] for w in allw)
    covs = [P2["walk"][w]["coverage"]["group"][g]["865"] for w in allw for g in ("gravel", "shallow")]
    M["pmwWalkCovShelfMin"], M["pmwWalkCovShelfMax"] = f0(min(covs)), f0(max(covs))
    main_ok = all(all(v == P2["main_tex_claims"]["ref"][k] for k, v in P2["main_tex_claims"][w].items()) for w in ("straighter", "turning"))
    F["pmwWalkMainClaimsHold"] = main_ok
    F["pmwWalkNoChange"] = all(len(P2["changes"][w]) == 0 for w in ("straighter", "turning"))
    names = list(M) + list(F)
    assert len(names) == len(set(names))
    assert all(re.fullmatch(r"pmw[A-Za-z]+", n) for n in names), [n for n in names if not re.fullmatch(r"pmw[A-Za-z]+", n)]
    lines = ["% Generated by experiments/paper_c/paper_matchedwalk.py; do not edit by hand.",
             "% Part 1: domain-specific Stage 3 sets at matched range-dependent steps per site (benchmark_cur5/cur5_s3x0at3M_seed<S>_own),",
             "% gains over the generalised Stage 3 policy of the same seed (points, 95 % t interval over three seeds).",
             "% Part 2: correlated random walk variants (crw_straighter, crw_turning) against the reference walk (crw), same 900 episodes."]
    for k, v in M.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}")
    for k, v in F.items():
        lines.append(f"\\newif\\if{k}\\{k}{'true' if v else 'false'}")
    tmp = OUT_TEX.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT_TEX)
    return len(M) + len(F)


def main() -> int:
    t0 = time.time()
    sx_macros = macros_of(PS.OUT_TEX)
    P1 = part1(sx_macros)
    P2 = part2()
    # ---- statements of part 1
    for g in GROUPS:
        E = P1["group"][g]
        statement("1", f"{g}: gain of the matched-step set over the generalised policy {E['verdict_matched']}",
                  True, f"{E['gain_matched']['mean']:+.1f} [{E['gain_matched']['lo']:+.1f}, {E['gain_matched']['hi']:+.1f}] points; "
                        f"final {E['gain_final']['mean']:+.1f} [{E['gain_final']['lo']:+.1f}, {E['gain_final']['hi']:+.1f}]")
        statement("1", f"{g}: matched-step gain resolved in the direction of the final gain",
                  (E["gain_matched"]["lo"] > 0 and E["gain_final"]["mean"] > 0) or (E["gain_matched"]["hi"] < 0 and E["gain_final"]["mean"] < 0),
                  E["verdict_matched"])
        statement("1", f"{g}: final minus matched {E['verdict_final_minus_matched']}", True,
                  f"{E['final_minus_matched']['mean']:+.1f} [{E['final_minus_matched']['lo']:+.1f}, {E['final_minus_matched']['hi']:+.1f}]"
                  + (f"; share at matched steps {E['share_pct']:.0f} %" if E["share_pct"] is not None else "; no share (final gain neither resolved nor large)"))
    res = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "part1_matched_steps": P1, "part2_walk": P2, "statements": STATEMENTS}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1, default=jdefault))
    tmp.replace(OUT_JSON)
    n = write_tex(P1, P2)

    # ---- report
    print("Part 1: Stage 3 capture (%), mean over seeds 42-44; gains in points with 95 % t interval")
    print(f"  matched checkpoints: {P1['distinct_stage_steps']} stage steps (requested {P1['requested_stage_steps']})")
    for g in GROUPS:
        E = P1["group"][g]
        sh = f"{E['share_pct']:.0f} %" if E["share_pct"] is not None else "-"
        print(f"  {g:12s} generalised {E['generalised_capture_mean']:5.1f} | final {E['final_capture_mean']:5.1f} gain {E['gain_final']['mean']:+5.1f} "
              f"[{E['gain_final']['lo']:+.1f},{E['gain_final']['hi']:+.1f}] | matched {E['matched_capture_mean']:5.1f} gain {E['gain_matched']['mean']:+5.1f} "
              f"[{E['gain_matched']['lo']:+.1f},{E['gain_matched']['hi']:+.1f}] | final-matched {E['final_minus_matched']['mean']:+5.1f} "
              f"[{E['final_minus_matched']['lo']:+.1f},{E['final_minus_matched']['hi']:+.1f}] | share {sh} | time {E['matched_time_median']}")
    C = P1["cost"]
    print(f"  cost: hours available {C['have_hours']}; matched set steps {C['matched_set_steps']}, final {C['final_set_steps']}, generalised {C['generalised_steps']}")
    if C["have_hours"]:
        print(f"  hours: matched set {C['matched_set_hours']}, final set {C['final_set_hours']}, generalised {C['generalised_hours']}")
    K = P1["caveat"]
    print(f"  caveat: generalised Stage 2 steps per site {K['generalised_stage2_steps_per_site']}; domain-specific Stage 1 at site "
          + ", ".join(f"{g} {min(v) / 1e6:.0f}-{max(v) / 1e6:.0f} M" for g, v in K["domain_specific_stage1_steps_at_site"].items()))
    print("Part 2: walks (capture %, Wilson; median time multiple; failed-episode coverage at the limit %)")
    for sc in PB.GROUP_SCOPES:
        row = [f"{sc:12s}"]
        for w in WALKS:
            d = P2["walk"][w]["scopes"][sc]
            cg = P2["walk"][w]["coverage"]["group"][sc]["865"]
            row.append(f"{w} {d['capture_pct']:5.1f} [{d['wilson_lo']:.1f},{d['wilson_hi']:.1f}] x{d['median_multiple']:.1f} cov {cg:.1f}")
            if w != "ref":
                c = P2["vs_ref"][w][sc]
                ph = c["mcnemar_p_holm_over_groups"]
                row.append(f"d {c['capture_diff_points']:+.1f} [{c['newcombe_lo']:+.1f},{c['newcombe_hi']:+.1f}] p {c['mcnemar_p']:.3f}"
                           + (f" Holm {ph:.3f}" if ph is not None else ""))
        print("  " + " | ".join(row))
    for w in ("straighter", "turning"):
        print(f"  counts that change with the {w} walk: {len(P2['changes'][w])}")
        for c in P2["changes"][w]:
            print(f"    {c['what']}: {c['ref']} -> {c['variant']}")
    print("Statements:")
    for s in STATEMENTS:
        print(("  HOLDS  " if s["holds"] else "  FAILS  ") + f"[{s['part']}] {s['statement']}" + (f" :: {s['detail']}" if s["detail"] else ""))
    print(f"wrote {OUT_JSON} and {OUT_TEX} ({n} macros and flags) in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
