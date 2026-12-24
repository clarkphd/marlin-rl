#!/usr/bin/env python3
"""Step cost by stage setting and node, and the same-node ratios (21 Nov 2026; review 5, item 5; topic "nodecost").

The recorded hours of the paper come from shared nodes of different speed, and paper_budget.py compares a
range-dependent stage on one node with a range-independent stage on another (Stage 3 on shine or death over Stage 2 on
dibbler; S3d on shine or death over S2d on binky). This script gives the step rate of every stage setting on every node
and, for each node that ran more than one setting, the ratio of seconds per step on that node alone.

Rule (nothing is run; only the frozen training record is read):
  runs        every stage folder <node>/results_cur5/<experiment>/seed_<n>/stage_<i>_<name>/eval_history.csv written
              after the restart in the corrected environment (paper_budget.RESTART);
  one node    a run with copies on more than one node after the restart is left out (a job moved between nodes carries
              the rows of the first node in the copy of the second), and counted;
  time        paper_budget.lineage and paper_budget.elapsed: wall time between consecutive evaluations of one process,
              summed along the lineage that produced the latest policy; evaluations included; a lower bound;
  rate        steps over seconds of a run; per node and setting the MEDIAN over runs (range also stored);
  setting     from the stage name: spherical, range-independent (_ri_), range-dependent (_rd_); nine sites
              (ninesite) or one site; every configuration has eight environments (asserted);
  ratio       seconds per step of setting A over setting B on one node = median rate of B over median rate of A.
The rate of a run depends on the other jobs on the node at the time (the nodes are shared and were packed with several
runs); the same-node ratio removes the hardware difference, not the load difference.

Node hardware: as stated in the laboratory's node list (snapshot of 3 Nov 2026); values not stated there are left out.

Reads   the frozen record (MARLIN_RECORD_ROOT overrides) and the configurations as run (n_envs).
Writes  output/paper_nodecost.json and <manuscript>/numbers_paper_nodecost.tex (prefix pnc).
Usage   python3 paper_nodecost.py
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import glob
import json
import re
import statistics as S
from collections import defaultdict
from pathlib import Path

import paper_budget as B

HERE = Path(__file__).resolve().parent
PAPER = paths.PAPER
OUT_JSON = HERE / "output" / "paper_nodecost.json"
OUT_TEX = PAPER / "numbers_paper_nodecost.tex"
MIN_SECONDS = 3600.0          # a run with under one timed hour is left out of the medians
# processors, hardware threads and memory as stated in the node list (3 Nov 2026); None: not stated there
HARDWARE = {
    "dibbler": {"processors": "2 $\\times$ AMD EPYC 9454", "threads": 192, "cores": 96, "memory": "1.5 TB"},
    "shine": {"processors": "2 $\\times$ AMD EPYC 7643", "threads": 96, "cores": 96, "memory": "1 TB"},
    "death": {"processors": "2 $\\times$ AMD EPYC 7443", "threads": 96, "cores": 48, "memory": "504 GB"},
    "binky": {"processors": None, "threads": 96, "cores": None, "memory": "504 GB"},
    "cheery": {"processors": None, "threads": 32, "cores": None, "memory": "251 GB"},
    "parkin": {"processors": None, "threads": 32, "cores": None, "memory": "125 GB"},
    "garlick": {"processors": None, "threads": 32, "cores": None, "memory": "125 GB"},
    "ogg": {"processors": None, "threads": 32, "cores": None, "memory": "125 GB"},
}
SETTINGS = ("spherical", "ri", "rd")
NAMES = {"spherical": "Spherical", "ri": "Ri", "rd": "Rd"}


def setting_of(stage: str) -> str | None:
    if "spherical" in stage:
        return "spherical"
    if "_rd_" in stage:
        return "rd"
    if "_ri_" in stage:
        return "ri"
    return None


def main() -> int:
    if not B.T7.exists():
        raise SystemExit(f"the training record {B.T7} is not mounted; nothing written")
    copies = defaultdict(list)
    for f in sorted(glob.glob(str(B.T7 / "*" / "results_cur5" / "*" / "seed_*" / "stage_*" / "eval_history.csv"))):
        p = Path(f)
        node, _, exp, seed, stage = p.relative_to(B.T7).parts[:5]
        if p.stat().st_mtime < B.RESTART:
            continue
        copies[(exp, seed, stage)].append((node, p))
    runs, moved, short, unknown = [], 0, 0, 0
    for (exp, seed, stage), cs in copies.items():
        if len(cs) > 1:
            moved += 1
            continue
        node, p = cs[0]
        st = setting_of(stage)
        if st is None:
            unknown += 1
            continue
        cfg = json.loads((B.CFG / f"{exp}.json").read_text())
        idx = int(re.match(r"stage_(\d+)_", stage).group(1))
        n_envs = int(cfg["curriculum"]["stages"][idx].get("n_envs") or cfg["n_envs"])
        assert n_envs == 8, (exp, stage, n_envs)
        rows = B.read_eval(str(p))
        if len(rows) < 2:
            short += 1
            continue
        ln = B.lineage(rows, n_envs)
        el = B.elapsed(ln["intervals"], max(r["step"] for r in ln["rows"]))
        if el["seconds"] < MIN_SECONDS or el["steps"] <= 0:
            short += 1
            continue
        runs.append({"node": node, "experiment": exp, "seed": seed, "stage": stage, "setting": st,
                     "scope": "nine" if "ninesite" in stage else "single", "steps": el["steps"], "seconds": el["seconds"],
                     "rate": el["steps"] / el["seconds"]})
    table: dict = {}
    for node in sorted({r["node"] for r in runs}):
        table[node] = {}
        for scope in ("nine", "single", "all"):
            table[node][scope] = {}
            for st in SETTINGS:
                v = [r["rate"] for r in runs if r["node"] == node and r["setting"] == st and (scope == "all" or r["scope"] == scope)]
                if v:
                    table[node][scope][st] = {"runs": len(v), "median": S.median(v), "min": min(v), "max": max(v),
                                              "hours": sum(r["seconds"] for r in runs if r["node"] == node and r["setting"] == st
                                                           and (scope == "all" or r["scope"] == scope)) / 3600}
    ratios: dict = {}
    for node, t in table.items():
        ratios[node] = {}
        for scope in ("nine", "single", "all"):
            g, out = t[scope], {}
            if "rd" in g and "ri" in g:
                out["rd_over_ri"] = g["ri"]["median"] / g["rd"]["median"]
            if "ri" in g and "spherical" in g:
                out["ri_over_spherical"] = g["spherical"]["median"] / g["ri"]["median"]
            if "rd" in g and "spherical" in g:
                out["rd_over_spherical"] = g["spherical"]["median"] / g["rd"]["median"]
            ratios[node][scope] = out
    # like-for-like pairs on one node: the range-dependent stage over the range-independent stage of the same arm family
    SITE = r"_(atl3|ne_pacific|indian_ocean|grand_banks|celtic_sea|nw_australia|north_sea|yellow_sea|persian_gulf)$"
    fam = lambda e: re.sub(SITE, "", e)      # noqa: E731
    PAIRS = {"ChainNoStageZero": ("cur5_s3f1d", "cur5_s2f1d", "Stage 3 over Stage 2 of the chain without Stage 0"),
             "FromTwoD": ("cur5_s3f2d", "cur5_s2d", "Stage 3 from S2d over S2d"),
             "OtherStart": ("cur5_s3f1x", "cur5_s4bf1x", "nine-site range-dependent over nine-site range-independent training from Stage 1 of another site")}
    pairs: dict = {}
    for name, (rd, ri, what) in PAIRS.items():
        pairs[name] = {"what": what, "by_node": {}}
        for node in table:
            by_seed = {}
            for seed in sorted({r["seed"] for r in runs}):
                a = [r["rate"] for r in runs if r["node"] == node and r["seed"] == seed and r["scope"] == "nine" and r["setting"] == "rd" and fam(r["experiment"]) == rd]
                b = [r["rate"] for r in runs if r["node"] == node and r["seed"] == seed and r["scope"] == "nine" and r["setting"] == "ri" and fam(r["experiment"]) == ri]
                if a and b:
                    by_seed[seed] = {"rd_rate": S.median(a), "ri_rate": S.median(b), "rd_runs": len(a), "ri_runs": len(b), "ratio": S.median(b) / S.median(a)}
            if by_seed:
                pairs[name]["by_node"][node] = {"by_seed": by_seed, "ratio": S.mean(v["ratio"] for v in by_seed.values())}
        allv = [v["ratio"] for n in pairs[name]["by_node"].values() for v in n["by_seed"].values()]
        pairs[name]["range"] = [min(allv), max(allv)] if allv else None
    # the same arm on different nodes: the nine-site range-dependent runs from Stage 1 of another site, and Stage 0
    arm = {node: S.median([r["rate"] for r in runs if r["node"] == node and r["setting"] == "rd" and r["scope"] == "nine" and fam(r["experiment"]) == "cur5_s3f1x"])
           for node in table if any(r["node"] == node and fam(r["experiment"]) == "cur5_s3f1x" and r["setting"] == "rd" and r["scope"] == "nine" for r in runs)}
    sph = {node: t["all"]["spherical"]["median"] for node, t in table.items() if "spherical" in t["all"]}
    res = {"same_node_pairs": pairs, "same_arm_rd_rate_by_node": arm, "spherical_rate_by_node": sph, "record": str(B.T7), "rule": __doc__.split("Rule")[1].split("Node hardware")[0], "runs": len(runs),
           "left_out": {"copies_on_two_nodes": moved, "under_one_timed_hour_or_one_row": short, "setting_not_in_name": unknown},
           "by_node": table, "same_node_ratios": ratios, "hardware": HARDWARE, "run_list": runs}
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n")

    # ---- macros ------------------------------------------------------------------------------------------------------
    M: dict = {}

    def rng(v, d=0) -> str:
        lo, hi = f"{min(v):.{d}f}", f"{max(v):.{d}f}"
        return lo if lo == hi else f"{lo} to {hi}"

    M["pncRuns"] = str(len(runs))
    M["pncMovedRuns"] = str(moved)
    for scope, sn in (("nine", "Nine"), ("single", "Single")):
        for key, kn in (("rd_over_ri", "RdOverRi"), ("ri_over_spherical", "RiOverSpherical")):
            have = {n: r[scope][key] for n, r in ratios.items() if key in r[scope]}
            if not have:
                continue
            M[f"pnc{sn}{kn}Nodes"] = B.WORDS[len(have)] if hasattr(B, "WORDS") and len(have) < len(B.WORDS) else str(len(have))
            M[f"pnc{sn}{kn}Range"] = rng(have.values(), 0 if key == "rd_over_ri" else 1)
            for n, v in have.items():
                M[f"pnc{sn}{kn}{n.capitalize()}"] = f"{v:.0f}" if key == "rd_over_ri" else f"{v:.1f}"
    for name, P in pairs.items():
        if not P["range"]:
            continue
        M[f"pncPair{name}Range"] = rng(P["range"], 0)
        M[f"pncPair{name}Nodes"] = ", ".join(n.capitalize() for n in P["by_node"])
        for n, v in P["by_node"].items():
            M[f"pncPair{name}{n.capitalize()}"] = f"{v['ratio']:.0f}"
    every = [x for P in pairs.values() if P["range"] for x in P["range"]]
    M["pncPairAllRange"] = rng(every, 0)
    if "dibbler" in arm:
        for n in ("shine", "death", "binky"):
            if n in arm:
                M[f"pncRdRate{n.capitalize()}OverDibbler"] = f"{arm[n] / arm['dibbler']:.1f}"
            if n in sph and "dibbler" in sph:
                M[f"pncSphericalRate{n.capitalize()}OverDibbler"] = f"{sph[n] / sph['dibbler']:.1f}"
    rows = []
    for node in ("dibbler", "shine", "death", "binky"):
        if node not in table:
            continue
        h, g = HARDWARE[node], table[node]["nine"]
        cell = lambda st: f"{g[st]['median']:.0f}" if st in g else "--"      # noqa: E731
        sph = table[node]["all"].get("spherical")
        r = ratios[node]["nine"].get("rd_over_ri")
        rows.append(f"{node.capitalize()} & {h['processors'] or '--'} & {h['threads']} & {h['memory']} & "
                    f"{sph['median']:.0f} & {cell('ri')} & {cell('rd')} & {f'{r:.0f}' if r else '--'} \\\\")
    lines = ["% Generated by experiments/paper_c/paper_nodecost.py; do not edit by hand.",
             "% Step rate by stage setting and node from the frozen training record, and the same-node ratios of seconds per step.",
             "% pnc<Scope><Ratio><Node>: Scope Nine (nine-site stages) or Single (single-site stages); Ratio RdOverRi (range-dependent",
             "% over range-independent) or RiOverSpherical. pncNodeRows: node, processors, hardware threads, memory (node list of",
             "% 3 Nov 2026), median steps per second under spherical spreading (all stages), nine-site range-independent and",
             "% range-dependent stages, and the range-dependent over range-independent ratio of that node."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(M.items())]
    lines.append("\\newcommand{\\pncNodeRows}{%\n" + "\n".join(rows) + "%\n}")
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_JSON} and {OUT_TEX} ({len(M)} macros); runs {len(runs)}, left out: {res['left_out']}")
    for node, t in table.items():
        for scope in ("nine", "single"):
            for st, v in t[scope].items():
                print(f"  {node:8s} {scope:6s} {st:9s} runs {v['runs']:3d}  median {v['median']:8.1f} steps/s  ({v['min']:.1f} to {v['max']:.1f}; {v['hours']:.0f} h)")
        print(f"  {node:8s} ratios nine {ratios[node]['nine']}  single {ratios[node]['single']}")
    for name, P in pairs.items():
        print(f"  pair {name}: {P['what']}: " + "; ".join(f"{n} {v['ratio']:.1f} ({', '.join(f'{s_}: {x['ratio']:.1f}' for s_, x in v['by_seed'].items())})" for n, v in P["by_node"].items()))
    print("  same arm (range-dependent, from Stage 1 of another site) median rate by node:", {k: round(v, 1) for k, v in arm.items()})
    print("  spherical median rate by node:", {k: round(v, 1) for k, v in sph.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
