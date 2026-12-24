#!/usr/bin/env python3
"""One policy per site against one policy for nine sites (Paper C revision, 20 Nov 2026; topic "sitespec").

Question: is capture higher with nine policies, each trained at one site, than with one policy trained at all nine,
what does it cost, what is lost when the site is not given, and where does a policy trained at one site still capture?

Records read (nothing is run, nothing else is called):
  output/benchmark_cur5/cur5_{s3,s4b}x0cls_seed{42,43,44}[_own]__ch6.json   site-specific policy sets on the held-out
        benchmark, with the site given (_own) and under the site classifier (episodes carry routed_to); INTERIM policies
  output/benchmark_cur5/cur5_{s3,s4b,s4a}x0ended_seed{42,43,44}_{own,cls}__ch6.json   model.zip of every completed run of the
        family (25 Nov 2026: family "foura", the domain-specific Stage 4 range-dependent suites cur5_s4ax0_{site}, against
        the multi-site Stage 4 range-dependent policy, arm s4a, of the same seeds)
  output/benchmark_cur5/cur5_{s3,s4b}x0final_seed{42,43,44}_{own,cls}__ch6.json   the same for the FINAL policies (the
        latest state of every run). Per family and seed, a complete (900-episode) final record replaces the interim
        one; the classifier is always compared within one kind (final with final, or interim with interim)
  output/benchmark_cur5/experts/<set>/sources.json                         the checkpoint of every policy of a set (the
        folder named in the record; s3x0_seed42 for the interim set, s3x0_seed42_final for the final one)
  output/benchmark_cur5/site_classifier.json                               kept-out accuracy of the classifier
  output/benchmark_cur5_cross/cur5_s3x0_seed<seed>_from_<site>__ch6.json     each range-dependent site policy at all sites
        (interim policies), and cur5_s3x0final_seed<seed>_from_<site>__ch6.json for the FINAL policies of that seed. Per
        seed, the nine final records replace the nine interim ones when all nine are complete (900 episodes each);
        flag psxCrossFinal, and the state of the policies in the sentence macro psxCrossStateSentences
  paper_records.policies()                                                 nine-site policies (final record where it
        exists, interim otherwise), reference methods, direct transit
  <RECORD>/<node>/results_cur5/<experiment>/seed_<s>/stage_*/eval_history.csv   steps and wall time

Measures
  benchmark capture rate   share of episodes with the source reached, 95 % Wilson score interval over episodes
  time                     steps of an episode (865, the limit, for a failure) divided by the steps of the direct transit
                           of the same episode; the median over ALL episodes, with a bootstrap interval over episodes
  gain                     site-specific set (site given) minus the nine-site policy of the same stage and seed; where
                           that seed has no benchmark record, minus the mean of the benchmarked seeds; mean over the
                           three seeds with a two-sided 95 % t interval (2 degrees of freedom). The same seed number
                           is the only link between the two policies, so the unpaired difference (Welch interval over
                           all benchmarked nine-site seeds) is kept beside it as a check (gain_own_unpaired, macros psxWelch...)
  family difference        Stage 3 set minus Stage 4b set of the same seed: both start from the same Stage 0 and Stage 1
                           policy at every site, so this pair is a true one
  classifier               episodes whose first observation is assigned to another site, and the paired change in
                           captures against the same set with the site given (identical episodes)
  cost                     training steps of every stage up to the benchmarked checkpoint, and recorded hours by the
                           "time" rule of paper_budget.py, applied to BOTH sides of every ratio: wall_time_s restarts
                           at every process; elapsed time is summed over the intervals between consecutive evaluations
                           of one process, along the lineage that produced the policy (a branch discarded at a resume
                           is not counted), linear inside an interval, and cut at the budget of the stage (the closing
                           evaluation after the budget is not counted). Time between the last evaluation and an
                           interruption is not in the record, so the hours are a LOWER bound on the wall-clock time
                           spent. They include the periodic evaluations and depend on the node and its load. Where
                           output/paper_budget.json holds the same quantity (a nine-site chain at the budget), the two
                           values are compared at every run (cost.budget_json_check)
  Stage 1 at each site     steps to the promotion threshold, or mean training success over the last ten evaluations of a
                           run that ended at the step cap, for Stage 1 after Stage 0 at the site depth (cur5_s0x) and
                           after Stage 0 in the homogeneous domain (cur5_s1x; ATL3: cur5_s0s1)
  inventory                runs of every family in the training record: started, and with at least one evaluation
  run of record            a run may have copies on two nodes. Of the copies that hold an evaluation history, the run
                           of record is chosen in this order, and every duplicated run is listed in "duplicates":
                           1. lineage: the copy whose policy the later stages of that seed started from. Evidence in the
                              record: the stage_state.json that the hand-over copied from the parent into the run
                              directory of the later stage (queue plan hex/cur5_jobs.py: PARENT, PUBLISH), and the
                              steps before the first evaluation of the later stage (global step minus stage step),
                              which equal the end or the promotion checkpoint of the parent copy;
                           2. restart: where no later stage settles it, a copy of the retired environment is not the
                              record: one last written before the restart of 10 Nov 2026 10:40 UTC, or one whose stored
                              configuration has no action sizes in the observation (the two agree for every copy);
                           3. moved: of two copies written after the restart, the longer one if its history begins with
                              every row of the other (a job continued on another node);
                           4. otherwise the case is NOT SETTLED: both outcomes are listed, the longer history is used
                              for the numbers and the run is flagged ("settled": false; a text check fails).
                           The policy of a benchmark record is always costed from the directory named in its
                           sources.json; a check tests that this directory is the run of record

Sentence macros (plain sentences, no parentheses, each under 25 words): psx<Family>StateSentences (how many policies of
the sets were benchmarked at how many steps of what budget), psxCrossStateSentences (the same for the policies of the
cross-site test), psx<Family>ClsStateSentence (the policies of the classifier test where they are older than the sets of
the table; empty otherwise). The terms are those of the manuscript: generalised policy, domain-specific policies.
Writes output/paper_sitespec.json and <manuscript>/numbers_paper_sitespec.tex (prefix \\psx; \\newcommand and \\newif flags).
The run ends with the list "Statements made in words": every sentence of sections_new/res_sitespecific.tex and
disc_sitespecific.tex that states a direction or an interval in words is re-tested there; "FAILS" means the text must be
revised. If the record (paths.RECORD) is absent, the cost of a policy is taken from the previous output/paper_sitespec.json.
Usage: python3 paper_sitespec.py        (no arguments; re-run when new nine-site records arrive)
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import csv
import json
import os
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

import paper_records as R
# 21 Nov 2026 (referee: the cross-site cells are paired episodes): the Holm step-down correction, the exact McNemar test and
# the level of Section sec:yardstick, taken from the benchmark analysis so that both use one implementation
from paper_bench import ALPHA, holm, mcnemar_exact

HERE = Path(__file__).resolve().parent
PAPER = paths.PAPER
# The training record as frozen for the paper (copy made 20 Nov 2026 about 11:25 UTC of the sync of 10:42 UTC); the
# the record frozen on 22 Nov 2026 (paths.RECORD; override with MARLIN_RECORD_ROOT)
T7 = paths.RECORD
OUT_JSON = HERE / "output" / "paper_sitespec.json"
OUT_TEX = PAPER / "numbers_paper_sitespec.tex"
SETS = R.BENCH                      # records of the site-specific sets and experts/ (a test may point this at stand-in files)
CROSS = R.CROSS                     # records of the cross-site test (a test may point this at stand-in files)
BUDGET_JSON = HERE / "output" / "paper_budget.json"
RESTART = datetime(2026, 11, 10, 10, 40, tzinfo=timezone.utc).timestamp()   # copies written before it are from the retired environment
RI_BUDGET = 200_000_000             # Stage 4b budget of the paper; the nine-site configuration holds no cap
SEED_WORD = {42: "FortyTwo", 43: "FortyThree", 44: "FortyFour", 45: "FortyFive", 46: "FortySix"}
STATES = ("budget", "plateau", "stopped", "interim")   # state of a site policy when it was benchmarked
# (experiment, stage trained) -> (experiment, stage) it starts from: the queue plan hex/cur5_jobs.py (PARENT, PUBLISH)
# and the stage lists of the configurations; {site} is the same site in child and parent
LINEAGE = {
    ("cur5_s0s1", 1): ("cur5_s0s1", 0), ("cur5_s2", 2): ("cur5_s0s1", 1), ("cur5_s3", 3): ("cur5_s2", 2), ("cur5_s4b", 3): ("cur5_s2", 2),
    ("cur5_s4a", 4): ("cur5_s3", 3), ("cur5_s3f2d", 1): ("cur5_s2d", 0), ("cur5_s2f1d", 1): ("cur5_s1d", 0), ("cur5_s3f1d", 2): ("cur5_s2f1d", 1),
    ("cur5_s1x_{site}", 1): ("cur5_s0s1", 0), ("cur5_s3f1x_{site}", 2): ("cur5_s1x_{site}", 1), ("cur5_s4bf1x_{site}", 2): ("cur5_s1x_{site}", 1),
    ("cur5_s4af1x_{site}", 3): ("cur5_s3f1x_{site}", 2), ("cur5_s0x_{site}", 1): ("cur5_s0x_{site}", 0), ("cur5_s3x0_{site}", 2): ("cur5_s0x_{site}", 1),
    ("cur5_s4bx0_{site}", 2): ("cur5_s0x_{site}", 1), ("cur5_s4ax0_{site}", 3): ("cur5_s3x0_{site}", 2),
}
# families of runs in the training record: experiment (per site where it holds {site}), index of the stage trained, seeds
RUN_FAMILIES = {
    "nine_stage0": ("cur5_s0s1", 0, 5), "nine_stage1": ("cur5_s0s1", 1, 5), "nine_stage2": ("cur5_s2", 2, 5),
    "nine_stage3": ("cur5_s3", 3, 5), "nine_stage4a": ("cur5_s4a", 4, 5), "nine_stage4b": ("cur5_s4b", 3, 5),
    "stage1d": ("cur5_s1d", 0, 5), "stage2d": ("cur5_s2d", 0, 5), "stage3d": ("cur5_s3d", 0, 5), "stage3_from_2d": ("cur5_s3f2d", 1, 5),
    "site_stage0": ("cur5_s0x_{site}", 0, 3), "site_stage1": ("cur5_s0x_{site}", 1, 3), "site_stage3": ("cur5_s3x0_{site}", 2, 3),
    "site_stage4a": ("cur5_s4ax0_{site}", 3, 3), "site_stage4b": ("cur5_s4bx0_{site}", 2, 3),
    "other_start_stage1": ("cur5_s1x_{site}", 1, 3), "nine_from_site_stage3": ("cur5_s3f1x_{site}", 2, 3),
    "nine_from_site_stage4a": ("cur5_s4af1x_{site}", 3, 3), "nine_from_site_stage4b": ("cur5_s4bf1x_{site}", 2, 3),
    # Stage 2 and Stage 3 from the Stage 1d policy, seeds 42 to 44 (the row the budget section adds to Table tab:runs)
    "stage2_from_1d": ("cur5_s2f1d", 1, 3), "stage3_from_1d": ("cur5_s3f1d", 2, 3),
}
PLANNED_IN_OLD_TABLE = 281          # the count of the run table before the revision (it left out the six runs from Stage 1d)

SEEDS = (42, 43, 44)
# experiments that hold the evaluation histories of the stages before the last one of a nine-site arm
NINE_EARLIER = {"s2": ["cur5_s0s1", "cur5_s2"], "s3": ["cur5_s0s1", "cur5_s2"], "s4b": ["cur5_s0s1", "cur5_s2"],
                "s4a": ["cur5_s0s1", "cur5_s2", "cur5_s3"]}
# family key: benchmark tag, experiment stem of the last stage, nine-site counterpart arm, stem of the macro names
FAMILIES = {
    "three": {"tag": "s3x0", "last": "cur5_s3x0_{site}", "nine": "s3", "stem": "StageThree", "stage": "Stage~3",
              "earlier": ["cur5_s0x_{site}"],
              "name": "single-site range-dependent training (Stage 0, Stage 1 and Stage 3 at the site)"},
    # 25 Nov 2026: Stage 4 range-dependent at the site after the Stage 3 policy of the same site and seed (LINEAGE:
    # cur5_s4ax0 stage 3 from cur5_s3x0 stage 2); the earlier stages are in cur5_s0x_{site} (0, 1) and cur5_s3x0_{site} (2)
    "foura": {"tag": "s4ax0", "last": "cur5_s4ax0_{site}", "nine": "s4a", "stem": "StageFourA", "stage": "Stage~3B",
              "earlier": ["cur5_s0x_{site}", "cur5_s3x0_{site}"],
              "name": "single-site range-dependent training with estimates (Stage 0, Stage 1, Stage 3 and Stage 4a at the site)"},
    # 26 Nov 2026: the paper's terms are "Stage 4A" (range-dependent) and "Stage 4B" (range-independent), defined once
    # in the text; until then the label of the state sentences was "Stage~4-profile"
    "fourb": {"tag": "s4bx0", "last": "cur5_s4bx0_{site}", "nine": "s4b", "stem": "StageFourB", "stage": "Stage~2B",
              "earlier": ["cur5_s0x_{site}"],
              "name": "single-site range-independent training with estimates (Stage 0, Stage 1 and Stage 4b at the site)"},
}
GROUPS = dict(R.GROUPS) | {"all": list(R.SITES)}
GROUP_STEM = {"deep": "Deep", "grand_banks": "Banks", "gravel": "Gravel", "shallow": "Shallow", "all": "All"}
SITE_STEM = {"atl3": "Atl", "ne_pacific": "NePacific", "indian_ocean": "Indian", "grand_banks": "Banks", "celtic_sea": "Celtic",
             "nw_australia": "NwAustralia", "north_sea": "NorthSea", "yellow_sea": "YellowSea", "persian_gulf": "PersianGulf"}
SITE_PROSE = {"atl3": "ATL3", "ne_pacific": "the NE Pacific", "indian_ocean": "the Indian Ocean",
              "grand_banks": "the Grand Banks", "celtic_sea": "the Celtic Sea", "nw_australia": "North-west Australia",
              "north_sea": "the North Sea", "yellow_sea": "the Yellow Sea", "persian_gulf": "the Persian Gulf"}
SITE_GROUP = {s: g for g, ss in R.GROUPS.items() for s in ss}
# Order of the sites wherever a reader sees one (table rows, listings, the axes of the cross-site matrix): the order of the
# text and of fig_paper_sites.py, with the last group as North Sea, Persian Gulf, Yellow Sea. paper_records.SITES keeps its
# own order, which every analysis loop and bootstrap stream below follows, so no number depends on this list.
SITE_ORDER = ["atl3", "ne_pacific", "indian_ocean", "grand_banks", "celtic_sea", "nw_australia", "north_sea", "persian_gulf", "yellow_sea"]
assert sorted(SITE_ORDER) == sorted(R.SITES)
BOOT, BOOT_SEED = 2000, 20261120
Z = 1.959963984540054
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


# ------------------------------------------------------------------------------------------------ statistics
def wilson(k: int, n: int) -> tuple[float, float]:
    """95 % Wilson score interval of a proportion, in per cent."""
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def t_interval(v) -> dict:
    """Mean with the two-sided 95 % t interval over the values (the seeds)."""
    v = np.asarray(v, float)
    n = len(v)
    m = float(v.mean())
    if n < 2:
        return {"mean": m, "lo": None, "hi": None, "n": n, "values": v.tolist()}
    h = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n))
    return {"mean": m, "lo": m - h, "hi": m + h, "n": n, "values": v.tolist()}


def welch(a, b) -> dict:
    """Unpaired difference of means (a minus b) with the 95 % Welch interval; a check on the paired gain."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(a.mean() - b.mean())
    if len(a) < 2 or len(b) < 2:
        return {"diff": d, "lo": None, "hi": None, "n": [len(a), len(b)]}
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if va + vb < 1e-12:
        return {"diff": d, "lo": d, "hi": d, "n": [len(a), len(b)]}
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = float(stats.t.ppf(0.975, df) * math.sqrt(va + vb))
    return {"diff": d, "lo": d - h, "hi": d + h, "df": float(df), "n": [len(a), len(b)]}


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar probability for b and c discordant pairs."""
    return 1.0 if b + c == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5)))


def unit_stats(rec: dict, sites: list, dt: dict, rng: np.random.Generator) -> dict:
    """Capture rate (Wilson) and time as a multiple of the direct transit over the sites. 7 Dec 2026: the time median, its
    bootstrap interval and the mean are over the captured episodes (NaN when none); the earlier form, failures at
    the limit, is kept as time_median_censored.
    """
    keys = sorted(k for k in rec if k[0] in sites)
    ok = np.array([bool(rec[k]["success"]) for k in keys])
    mult = np.array([(rec[k]["steps"] if rec[k]["success"] else R.LIMIT) / dt[k] for k in keys])
    n, k = len(keys), int(ok.sum())
    lo, hi = wilson(k, n)
    ms = mult[ok]
    nan = float("nan")
    med = np.median(ms[rng.integers(0, k, size=(BOOT, k))], axis=1) if k else np.array([nan])
    return {"n": n, "captures": k, "capture_pct": 100 * k / n, "capture_lo": lo, "capture_hi": hi,
            "time_median": float(np.median(ms)) if k else nan, "time_median_lo": float(np.percentile(med, 2.5)),
            "time_median_hi": float(np.percentile(med, 97.5)), "time_mean": float(ms.mean()) if k else nan,
            "time_median_censored": float(np.median(mult)), "time_mean_censored": float(mult.mean()),
            "time_median_is_a_failure": False}


def all_units(rec: dict, dt: dict) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    out = {"group": {g: unit_stats(rec, ss, dt, rng) for g, ss in GROUPS.items()},
           "site": {s: unit_stats(rec, [s], dt, rng) for s in R.SITES}}
    return out


def complete(rec: dict) -> bool:
    return all((s, i) in rec for s in R.SITES for i in range(100)) and len(rec) == 900


# ------------------------------------------------------------------------------------------------ training record
def read_history(path: Path) -> list[tuple[float, int, int]]:
    """(wall_time_s, global_step, stage_step) of every evaluation, in file order."""
    with open(path) as f:
        return [(float(r["wall_time_s"]), int(r["global_step"]), int(r["stage_step"])) for r in csv.DictReader(f)]


_COPIES: dict = {}      # (experiment, seed, stage index) -> copies with an evaluation history
_RECORD: dict = {}      # (experiment, seed, stage index) -> the copy that is the run of record
DUPLICATES: list = []   # one entry per run with more than one copy, with the rule that chose


def _pattern(exp: str) -> tuple[str, str | None]:
    for site in R.SITES:
        if exp.endswith("_" + site):
            return exp[:-len(site)] + "{site}", site
    return exp, None


def copies_of(exp: str, seed: int, index: int) -> list[dict]:
    """Every copy of one run (experiment, seed, stage trained) that holds an evaluation history."""
    key = (exp, seed, index)
    if key not in _COPIES:
        out = []
        for h in sorted(T7.glob(f"*/results_cur5/{exp}/seed_{seed}/stage_{index}_*/eval_history.csv")):
            rows = read_history(h)
            if not rows:
                continue
            d = h.parent
            st = json.loads((d / "stage_state.json").read_text()) if (d / "stage_state.json").exists() else {}
            env = json.loads((d / "env_config.effective.json").read_text()) if (d / "env_config.effective.json").exists() else None
            # the environment of the paper has the action sizes in the observation; the one retired on 10 Nov 2026 has not
            corrected = None if env is None else bool(env.get("env_config", env).get("observation", {}).get("components", {}).get("action_sizes"))
            out.append({"dir": d, "node": d.relative_to(T7).parts[0], "rows": rows, "n": len(rows), "last": max(r[2] for r in rows),
                        "prior": rows[0][1] - rows[0][2], "stale": h.stat().st_mtime < RESTART or corrected is False, "state": st,
                        "corrected": corrected,
                        "written": datetime.fromtimestamp(h.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")})
        _COPIES[key] = out
    return _COPIES[key]


def run_of_record(exp: str, seed: int, index: int) -> dict | None:
    """The copy of a run that the paper reports (rule in the module docstring: lineage, restart, moved, else not settled)."""
    key = (exp, seed, index)
    if key in _RECORD:
        return _RECORD[key]
    cands = copies_of(exp, seed, index)
    if not cands:
        _RECORD[key] = None
        return None
    if len(cands) == 1:
        _RECORD[key] = cands[0]
        return cands[0]
    _RECORD[key] = max(cands, key=lambda c: (not c["stale"], c["last"], c["n"]))     # provisional, replaced below
    pat, site = _pattern(exp)
    votes: dict = {i: [] for i in range(len(cands))}
    for (cpat, cidx), (ppat, pidx) in LINEAGE.items():
        if ppat != pat or pidx != index:
            continue
        for cs in ([site] if site else (R.SITES if "{site}" in cpat else [None])):
            cexp = cpat.format(site=cs) if "{site}" in cpat else cpat
            child = run_of_record(cexp, seed, cidx)
            if child is None:
                continue
            copied = sorted(child["dir"].parent.glob(f"stage_{index}_*/stage_state.json"))    # copied at the hand-over
            cst = json.loads(copied[0].read_text()) if copied else {}
            for i, c in enumerate(cands):
                st = c["state"]
                same_state = bool(cst.get("completed") and st.get("completed") and cst.get("timesteps_used") == st.get("timesteps_used")
                                  and cst.get("final_global_timesteps") == st.get("final_global_timesteps"))
                same_step = child["prior"] in {st.get("final_global_timesteps"), st.get("gate_global_step")} - {None}
                if same_state or same_step:
                    votes[i].append(f"{cexp} ({child['node']})")
    voted = [i for i, v in votes.items() if v]
    fresh = [c for c in cands if not c["stale"]]
    settled = True
    if len(voted) == 1:
        chosen, rule = cands[voted[0]], "lineage: the later stages started from this copy: " + ", ".join(sorted(set(votes[voted[0]]))[:4])
    elif len(fresh) == 1:
        chosen, rule = fresh[0], "restart: the other copy was last written before the restart of 10 Nov 2026 (retired environment)"
    else:
        pool = fresh or cands
        chosen = max(pool, key=lambda c: (c["last"], c["n"]))
        if all(c is chosen or c["rows"] == chosen["rows"][:c["n"]] for c in pool):
            rule = "moved: the longer history begins with every row of the other copy (the job continued on another node)"
        else:
            settled, rule = False, "NOT SETTLED by the record: the longer history is used; both outcomes are listed"

    def outcome(c: dict) -> str:
        st = c["state"]
        end = (f"ended at the threshold at {st.get('timesteps_used', 0) / 1e6:.0f} M" if st.get("stop_reason") == "gate" else
               f"ended by the plateau rule at {st.get('timesteps_used', 0) / 1e6:.0f} M" if st.get("stop_reason") == "plateau" else
               f"ended at the step cap ({st.get('timesteps_used', 0) / 1e6:.0f} M)" if st.get("stop_reason") == "cap" else
               f"not complete, {c['last'] / 1e6:.0f} M steps evaluated")
        env = "" if c["corrected"] is None else ", environment of the paper" if c["corrected"] else ", retired environment (no action sizes observed)"
        return f"{c['node']}: {end}, {c['n']} evaluations, written {c['written']}" + (", before the restart" if c["stale"] else "") + env

    DUPLICATES.append({"experiment": exp, "seed": seed, "stage_index": index, "chosen": chosen["node"], "rule": rule, "settled": settled,
                       "record_in_environment_of_the_paper": chosen["corrected"],
                       "other_copies_in_retired_environment": [c["corrected"] is False for c in cands if c is not chosen],
                       "copies": [outcome(c) for c in cands]})
    _RECORD[key] = chosen
    return chosen


def find_history(experiments: list[str], seed: int, index: int, need_steps: float, prefer: Path | None = None):
    """The evaluation history of stage <index> of a run: the directory the policy came from if one is given and holds
    a history, otherwise the run of record of that experiment and seed (module docstring)."""
    if prefer is not None and (prefer / "eval_history.csv").exists():
        return prefer, read_history(prefer / "eval_history.csv")
    best = None
    for exp in experiments:
        c = run_of_record(exp, seed, index)
        if c is None:
            continue
        key = (c["last"] >= need_steps - 1, c["last"], c["n"])
        if best is None or key > best[0]:
            best = (key, c)
    if best is None:
        raise FileNotFoundError(f"no eval_history.csv for stage {index} of {experiments} seed {seed}")
    return best[1]["dir"], best[1]["rows"]


def branch_seconds(rows: list, upto: float) -> tuple[float, int, bool]:
    """Recorded seconds from the start of the stage to stage step <upto> on the branch that continued.

    wall_time_s restarts at zero whenever a run is resumed, so the history is cut into uninterrupted segments where it
    decreases. Segment k counts from its own start to the step at which segment k+1 took over (a later segment replaces
    the steps it repeats), the last one to <upto>. Inside a segment the time at a step is linear between evaluations.
    Returns (seconds, segments used, True if <upto> lies past the last evaluation and the last rate was extended)."""
    segs, cur = [], [rows[0]]
    for prev, row in zip(rows, rows[1:]):
        if row[0] < prev[0]:
            segs.append(cur)
            cur = []
        cur.append(row)
    segs.append(cur)
    total, used, extended = 0.0, 0, False
    for k, seg in enumerate(segs):
        start = 0 if k == 0 else seg[0][2]
        hi = min(upto, segs[k + 1][0][2]) if k + 1 < len(segs) else upto
        if hi <= start and k > 0:
            continue
        w = np.array([r[0] for r in seg])
        s = np.array([r[2] for r in seg], float)
        used += 1
        if hi >= s[-1]:
            total += float(w[-1])
            if hi > s[-1] + 1 and k + 1 == len(segs):       # the checkpoint is later than the last evaluation
                rate = (w[-1] - w[-2]) / (s[-1] - s[-2]) if len(seg) > 1 and s[-1] > s[-2] else w[-1] / max(s[-1] - start, 1)
                total += float(rate * (hi - s[-1]))
                extended = True
        elif hi <= s[0]:
            total += float(w[0] * (hi - start) / max(s[0] - start, 1)) if k == 0 else float(w[0])
        else:
            j = int(np.searchsorted(s, hi, side="left"))          # s[j-1] < hi <= s[j]
            total += float(w[j - 1] + (w[j] - w[j - 1]) * (hi - s[j - 1]) / (s[j] - s[j - 1]))
    return total, used, extended


def stage_budget(state: dict) -> float:
    """Step budget of a stage from its stage_state.json; the nine-site Stage 4b configuration holds no cap (2e9)."""
    m = state.get("max_timesteps")
    return float(RI_BUDGET) if m is None or m >= 1_000_000_000 else float(m)


def status_of(c: dict, completed: bool, final: bool) -> str:
    """State of a site policy when it was benchmarked, from its cost entry: at the step budget of the last stage; from a
    completed run that ended below the budget (the plateau rule); the latest state of a run that had not completed, below
    the budget (a final record); or an interim checkpoint."""
    if c["last_stage_steps"] >= 0.99 * c["last_stage_budget"]:
        return "budget"
    if completed:
        return "plateau"
    return "stopped" if final else "interim"


def parse_source(src: str) -> dict:
    m = re.search(r"marlin3_hex/([^/]+)/results_cur5/([^/]+)/seed_(\d+)/(stage_(\d+)_[^/]+)/", src)
    if not m:       # a source named by its node path, "<node>:/.../results/cur5/..."
        m = re.search(r"^([a-z]+)(?:\.[\w.]+)?:\S*/results/cur5/([^/]+)/seed_(\d+)/(stage_(\d+)_[^/\s]+)/", src)
    if not m:
        raise ValueError(f"unexpected policy source {src}")
    ck = re.search(r"(?:ckpt|model_cap|model_plateau)_(\d+)", src)
    return {"node": m.group(1), "experiment": m.group(2), "seed": int(m.group(3)), "stage_dir": m.group(4),
            "stage_index": int(m.group(5)), "checkpoint_global": int(ck.group(1)) if ck else None,
            "dir": T7 / m.group(1) / "results_cur5" / m.group(2) / f"seed_{m.group(3)}" / m.group(4)}


def chain_cost(src: str, global_step: int | None, earlier: list[str]) -> dict:
    """Steps and recorded hours of every stage of the chain that ends in the checkpoint <src>.

    earlier: experiments that hold the evaluation histories of the stages before the last one."""
    ps = parse_source(src)
    g = ps["checkpoint_global"] if ps["checkpoint_global"] is not None else global_step
    d_last, rows_last = find_history([ps["experiment"]], ps["seed"], ps["stage_index"], 0, prefer=ps["dir"])
    prior = rows_last[0][1] - rows_last[0][2]                 # global steps before the last stage
    last_steps = g - prior
    stages, remaining = [], prior
    seed_dir = ps["dir"].parent
    names = sorted((p.name for p in seed_dir.glob("stage_*") if int(p.name.split("_")[1]) < ps["stage_index"]),
                   key=lambda n: int(n.split("_")[1]))
    for j, name in enumerate(names):
        idx = int(name.split("_")[1])
        st = json.loads((seed_dir / name / "stage_state.json").read_text())
        steps = remaining if j == len(names) - 1 else int(st["timesteps_used"])   # the last earlier stage: the remainder
        remaining -= steps
        d, rows = find_history(earlier, ps["seed"], idx, steps)
        sh = json.loads((d / "stage_state.json").read_text()) if (d / "stage_state.json").exists() else {}
        sec, nseg, ext = branch_seconds(rows, min(steps, stage_budget(sh)))
        stages.append({"stage": name.split("_", 2)[2], "steps": int(steps), "hours": sec / 3600, "segments": nseg,
                       "extended_past_last_evaluation": ext, "node": d.relative_to(T7).parts[0], "history": str(d),
                       "promoted": sh.get("promoted"), "stop_reason": sh.get("stop_reason")})
    assert remaining == 0 and all(s["steps"] > 0 for s in stages), (src, prior, stages)
    st_last = json.loads((ps["dir"] / "stage_state.json").read_text()) if (ps["dir"] / "stage_state.json").exists() else {}
    budget = stage_budget(st_last)
    sec, nseg, ext = branch_seconds(rows_last, min(last_steps, budget))
    stages.append({"stage": ps["stage_dir"].split("_", 2)[2], "steps": int(last_steps), "hours": sec / 3600, "segments": nseg,
                   "extended_past_last_evaluation": ext, "node": d_last.relative_to(T7).parts[0], "history": str(d_last)})
    rec = run_of_record(ps["experiment"], ps["seed"], ps["stage_index"])
    return {"source": src, "global_step": int(g), "steps": int(g), "hours": sum(s["hours"] for s in stages), "stages": stages,
            "last_stage_steps": int(last_steps), "last_stage_budget": int(budget), "is_run_of_record": bool(rec and rec["dir"] == d_last),
            "run_now": {k: st_last.get(k) for k in ("completed", "stop_reason", "timesteps_used", "max_timesteps")}}


def nine_site_checkpoint(p: dict) -> tuple[str, int | None]:
    """Source file and global step of the benchmarked nine-site policy p (an entry of paper_records.policies())."""
    base = (R.MM if p["final"] else R.BENCH) / "models"
    meta = json.loads((base / f"{p['label']}.json").read_text())
    g = None
    if meta.get("stage_state", {}).get("final_global_timesteps") and not meta.get("interim") and "model.zip" in meta["source"]:
        g = int(meta["stage_state"]["final_global_timesteps"])
    else:
        prog = meta.get("progress_at_copy")
        pf = base / f"{p['label']}.progress.json"
        if prog is None and pf.exists():
            prog = json.loads(pf.read_text())
        g = int(prog["global_step"]) if prog else None
    if g is None and "model.zip" in meta["source"]:   # 25 Nov 2026: no state in the metadata (S4a seed 45): the end of the stage in the record
        st = parse_source(meta["source"])["dir"] / "stage_state.json"
        if st.exists() and json.loads(st.read_text()).get("completed"):
            g = int(json.loads(st.read_text())["final_global_timesteps"])
    return meta["source"], g


def stage_one_record() -> dict:
    """Stage 1 at each site alone, three seeds, for both starts: after Stage 0 at the site depth (the runs of the
    site-specific sets) and after Stage 0 in the homogeneous 3900 m domain (ATL3: Stage 1 of the nine-site curriculum).

    A run ended at the promotion threshold (stop_reason "gate": steps to the threshold) or at the step cap below it
    (mean training success over the last ten evaluations on the evaluation grid, 1000 episodes)."""
    out = {}
    for site in R.SITES:
        out[site] = {}
        for start, exp in (("site_depth", f"cur5_s0x_{site}"), ("homogeneous", "cur5_s0s1" if site == "atl3" else f"cur5_s1x_{site}")):
            runs = []
            for seed in SEEDS:
                try:
                    d, _ = find_history([exp], seed, 1, 0)
                except FileNotFoundError:
                    continue
                st = json.loads((d / "stage_state.json").read_text())
                with open(d / "eval_history.csv") as f:
                    ev = [(int(r["stage_step"]), 100 * float(r["success_rate"])) for r in csv.DictReader(f)]
                gaps = sorted(b - a for (a, _), (b, _) in zip(ev, ev[1:]) if b > a)
                step = gaps[len(gaps) // 2] if gaps else 1                             # the evaluation interval
                grid = [sr for stp, sr in ev if stp % step == 0] or [sr for _, sr in ev]   # without the closing evaluation
                runs.append({"seed": seed, "completed": bool(st.get("completed")), "stop_reason": st.get("stop_reason"),
                             "at_threshold": st.get("stop_reason") == "gate", "steps": int(st.get("timesteps_used") or ev[-1][0]),
                             "cap": st.get("max_timesteps"), "success_last_ten": float(np.mean(grid[-10:])),
                             "success_best": max(sr for _, sr in ev), "evaluations": len(ev), "node": d.relative_to(T7).parts[0]})
            out[site][start] = runs
    return out


def inventory() -> dict:
    """Runs of every family in the training record (stale copies from before the restart are not counted):
    started = a progress file or an evaluation history of the stage trained; evaluated = at least one evaluation."""
    out = {}
    for fam, (exp, idx, nseeds) in RUN_FAMILIES.items():
        sites = [s for s in R.SITES if not (fam.startswith(("other_start", "nine_from_site")) and s == "atl3")] if "{site}" in exp else [None]
        started = evaluated = 0
        for site in sites:
            for seed in range(42, 42 + nseeds):
                dirs = [d for d in T7.glob(f"*/results_cur5/{exp.format(site=site)}/seed_{seed}/stage_{idx}_*")
                        if any((d / n).exists() and (d / n).stat().st_mtime >= RESTART for n in ("progress.json", "eval_history.csv"))]
                ev = False
                for d in dirs:
                    h = d / "eval_history.csv"
                    if h.exists() and h.stat().st_mtime >= RESTART:
                        with open(h) as f:
                            ev = ev or sum(1 for _ in f) > 1
                started += bool(dirs)
                evaluated += ev
                if ev:
                    run_of_record(exp.format(site=site), seed, idx)      # lists the run under "duplicates" if it has two copies
        out[fam] = {"experiment": exp, "planned": len(sites) * nseeds, "started": started, "evaluated": evaluated}
    out["total"] = {k: sum(v[k] for v in out.values()) for k in ("planned", "started", "evaluated")}
    return out


def duplicates_record() -> list:
    return sorted(DUPLICATES, key=lambda d: (d["experiment"], d["seed"], d["stage_index"]))


def load_latest_set(tag: str, seed: int, routing: str) -> dict | None:
    """The record of a set that the tables use: that of the ended runs where both routings are complete (the rule of
    main), else that of the final policies, else the earlier one. For the scripts that read the sets directly."""
    if all(load_set(tag, seed, r, True, ended=True) is not None for r in ("own", "classifier")):
        return load_set(tag, seed, routing, True, ended=True)
    return load_set(tag, seed, routing, True) or load_set(tag, seed, routing, False)


def load_set(tag: str, seed: int, routing: str, final: bool, ended: bool = False) -> dict | None:
    """One 900-episode record of a site-specific set, or None if it is absent or incomplete.

    interim: cur5_<tag>cls_seed<seed>_own (site given) and cur5_<tag>cls_seed<seed> (classifier);
    final:   cur5_<tag>final_seed<seed>_own and cur5_<tag>final_seed<seed>_cls;
    ended:   cur5_<tag>ended_seed<seed>_own and cur5_<tag>ended_seed<seed>_cls (22 Nov 2026: model.zip of every
             completed run, experts/<tag>_seed<seed>_ended; read as a final record, see main)."""
    if ended:
        f = SETS / f"cur5_{tag}ended_seed{seed}_{'own' if routing == 'own' else 'cls'}__ch6.json"
    elif final:
        f = SETS / f"cur5_{tag}final_seed{seed}_{'own' if routing == 'own' else 'cls'}__ch6.json"
    else:
        f = SETS / f"cur5_{tag}cls_seed{seed}{'_own' if routing == 'own' else ''}__ch6.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    rec = {(r["site"], r["episode"]): r for r in d["episodes"]}
    if not complete(rec):
        return None
    experts = Path(d.get("experts") or "")
    if not (experts / "sources.json").exists():
        experts = SETS / "experts" / (f"{tag}_seed{seed}_ended" if ended else f"{tag}_seed{seed}_final" if final else f"{tag}_seed{seed}")
    return {"label": f.name[:-len("__ch6.json")], "rec": rec, "experts": str(experts), "final": final, "file": str(f)}


# ------------------------------------------------------------------------------------------------ analysis
def main() -> int:
    if "--macros-from-json" in __import__("sys").argv[1:]:      # 25 Nov 2026: the macro file from the stored analysis, no record is read
        write_macros(json.loads(OUT_JSON.read_text()))
        return 0
    dt = R.direct_transit()
    prev = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    have_t7 = T7.is_dir()
    D: dict = {"limit_steps": R.LIMIT, "sites": SITE_ORDER, "groups": GROUPS, "families": {k: v["name"] for k, v in FAMILIES.items()},
               "bootstrap": {"resamples": BOOT, "seed": BOOT_SEED}}

    # ---- reference methods ------------------------------------------------------------------------------------------
    D["reference"] = {m: all_units(R.method(m), dt) for m in ("crw", "spiral", "lawnmower")}

    # ---- nine-site policies -------------------------------------------------------------------------------------------
    nine = {}
    for p in R.policies():
        rec = R.load(p["path"])
        if not complete(rec):
            continue
        nine[(p["arm"], p["seed"])] = {"label": p["label"], "final": p["final"], "rec": rec, "units": all_units(rec, dt), "p": p}
    D["nine_site"] = {f"{a}/{s}": {"label": v["label"], "final": v["final"], **v["units"]} for (a, s), v in nine.items()}

    # ---- site-specific sets ---------------------------------------------------------------------------------------------
    # In use per family and seed: the final record with the site given if it is complete, otherwise the interim one. The
    # classifier is compared within one kind only: the final pair if both final records are complete, else the interim pair.
    sets, pairs, interim_own = {}, {}, {}
    for fam, F in FAMILIES.items():
        for seed in SEEDS:
            got = {(r, fin): load_set(F["tag"], seed, r, fin) for r in ("own", "classifier") for fin in (True, False)}
            # 22 Nov 2026: the records of the ended runs replace the final pair of a seed only when BOTH of them (site given,
            # classifier) are complete, so the pair stays within one set; otherwise the final records are read as before
            ended = {r: load_set(F["tag"], seed, r, True, ended=True) for r in ("own", "classifier")}
            if ended["own"] is not None and ended["classifier"] is not None:
                got[("own", True)], got[("classifier", True)] = ended["own"], ended["classifier"]
            own = got[("own", True)] or got[("own", False)]
            if own is None:
                continue
            own["units"] = all_units(own["rec"], dt)
            sets[(fam, seed, "own")] = own
            if got[("own", False)] is not None:
                interim_own[(fam, seed)] = got[("own", False)]
            for fin in (True, False):
                if got[("own", fin)] is not None and got[("classifier", fin)] is not None:
                    cls = got[("classifier", fin)]
                    cls["units"] = all_units(cls["rec"], dt)
                    sets[(fam, seed, "classifier")] = cls
                    pairs[(fam, seed)] = {"own": got[("own", fin)], "classifier": cls, "final": fin}
                    break
    D["sets"] = {f"{fam}/{seed}/{routing}": {"label": v["label"], "final": v["final"], **v["units"]} for (fam, seed, routing), v in sets.items()}
    D["state"] = {fam: {"own_final": {s: sets[(fam, s, "own")]["final"] for s in SEEDS if (fam, s, "own") in sets},
                        "classifier_pair_final": {s: pairs[(fam, s)]["final"] for s in SEEDS if (fam, s) in pairs}}
                  for fam in FAMILIES}
    for fam in FAMILIES:
        st = D["state"][fam]
        st["all_final"] = bool(st["own_final"]) and all(st["own_final"].values())
        st["any_final"] = any(st["own_final"].values())
        st["classifier_all_final"] = bool(st["classifier_pair_final"]) and all(st["classifier_pair_final"].values())
        st["classifier_lagging"] = any(st["own_final"].get(s) and not fin for s, fin in st["classifier_pair_final"].items())

    # ---- result with the site given, and the gain over the nine-site policy -------------------------------------------
    D["family"] = {}
    for fam, F in FAMILIES.items():
        seeds = [s for s in SEEDS if (fam, s, "own") in sets]
        nseeds = sorted(s for (a, s) in nine if a == F["nine"])
        E = {"seeds": seeds, "nine_site_arm": F["nine"], "nine_site_seeds": nseeds,
             "nine_site_final": {s: nine[(F["nine"], s)]["final"] for s in nseeds},
             "paired_seeds": [s for s in seeds if s in nseeds], "group": {}, "site": {}}
        for level, units in (("group", list(GROUPS)), ("site", list(R.SITES))):
            for u in units:
                row = {}
                for routing in ("own", "classifier"):
                    cap = [sets[(fam, s, routing)]["units"][level][u]["capture_pct"] for s in seeds if (fam, s, routing) in sets]
                    tim = [sets[(fam, s, routing)]["units"][level][u]["time_median"] for s in seeds if (fam, s, routing) in sets]
                    row[routing] = {"capture": cap, "capture_mean": float(np.mean(cap)), "time_median": tim}
                ncap = {s: nine[(F["nine"], s)]["units"][level][u]["capture_pct"] for s in nseeds}
                ntim = {s: nine[(F["nine"], s)]["units"][level][u]["time_median"] for s in nseeds}
                row["nine_site"] = {"capture": ncap, "capture_mean": float(np.mean(list(ncap.values()))) if ncap else None,
                                    "time_median": ntim}
                if ncap:
                    base = [ncap.get(s, float(np.mean(list(ncap.values())))) for s in seeds]
                    tbase = [ntim.get(s, float(np.mean(list(ntim.values())))) for s in seeds]
                    row["counterpart"] = {"capture": base, "capture_mean": float(np.mean(base)), "time_median": tbase}
                    for routing in ("own", "classifier"):
                        if len(row[routing]["capture"]) == len(seeds):
                            row[f"gain_{routing}"] = t_interval(np.array(row[routing]["capture"]) - np.array(base))
                    row["time_ratio_own"] = (np.array(row["own"]["time_median"]) / np.array(tbase)).tolist()
                    row["gain_own_unpaired"] = welch(row["own"]["capture"], list(ncap.values()))
                E[level][u] = row
        # paired episodes, same seed
        E["paired_episodes"] = {}
        for s in E["paired_seeds"]:
            a, b = sets[(fam, s, "own")]["rec"], nine[(F["nine"], s)]["rec"]
            E["paired_episodes"][s] = {}
            for g, ss in GROUPS.items():
                ks = [k for k in a if k[0] in ss]
                only_a = sum(a[k]["success"] and not b[k]["success"] for k in ks)
                only_b = sum(b[k]["success"] and not a[k]["success"] for k in ks)
                E["paired_episodes"][s][g] = {"n": len(ks), "site_specific_only": only_a, "nine_site_only": only_b,
                                              "difference_points": 100 * (only_a - only_b) / len(ks), "mcnemar_p": mcnemar(only_a, only_b)}
        # every set with the site given against the correlated random walk without sonar, same episodes
        walk = R.method("crw")
        E["against_random_walk"] = {}
        for s in seeds:
            a = sets[(fam, s, "own")]["rec"]
            E["against_random_walk"][s] = {}
            for g, ss in GROUPS.items():
                ks = [k for k in a if k[0] in ss]
                only_a = sum(a[k]["success"] and not walk[k]["success"] for k in ks)
                only_b = sum(walk[k]["success"] and not a[k]["success"] for k in ks)
                E["against_random_walk"][s][g] = {"n": len(ks), "set_only": only_a, "walk_only": only_b,
                                                  "difference_points": 100 * (only_a - only_b) / len(ks), "mcnemar_p": mcnemar(only_a, only_b)}
        for g in GROUPS:
            E["group"][g]["gain_over_random_walk"] = t_interval([E["against_random_walk"][s][g]["difference_points"] for s in seeds])
        D["family"][fam] = E

    # ---- between the two families: the same Stage 0 and Stage 1 policy per site and seed, another last stage ----------------
    both = [s for s in SEEDS if all((fam, s, "own") in sets for fam in ("three", "fourb"))]
    # 25 Nov 2026: the Stage 4 range-dependent suites against the other two of the same seed (site given). Against Stage 3:
    # each policy starts from the Stage 3 policy of its site and seed; against Stage 4b: the same Stage 0 and Stage 1 policy
    D["family_difference_foura"] = {}
    for other in ("three", "fourb"):
        sd = [s for s in SEEDS if ("foura", s, "own") in sets and (other, s, "own") in sets]
        D["family_difference_foura"][other] = {"seeds": sd, "definition": f"Stage 4a sets minus {other} sets, site given, paired by seed",
                                               "group": {g: t_interval([sets[("foura", s, "own")]["units"]["group"][g]["capture_pct"]
                                                                        - sets[(other, s, "own")]["units"]["group"][g]["capture_pct"] for s in sd])
                                                         for g in GROUPS} if len(sd) > 1 else {}}
    D["family_difference"] = {"seeds": both, "definition": "Stage 3 sets minus Stage 4b sets, site given, paired by seed", "group": {
        g: t_interval([sets[("three", s, "own")]["units"]["group"][g]["capture_pct"] - sets[("fourb", s, "own")]["units"]["group"][g]["capture_pct"]
                       for s in both]) for g in GROUPS}} if len(both) > 1 else {"seeds": both, "group": {}}

    # ---- the site classifier ----------------------------------------------------------------------------------------------
    cj = json.loads((SETS / "site_classifier.json").read_text())
    C = {"kept_out_accuracy_pct": 100 * cj["kept_out_accuracy"], "kept_out_observations": cj["kept_out_observations"],
         "kept_out_correct": round(cj["kept_out_accuracy"] * cj["kept_out_observations"]), "observations": cj["observations"],
         "network": cj["network"], "source": cj["source"], "sets": {}}
    for (fam, seed), pr in pairs.items():
        cls, own = pr["classifier"]["rec"], pr["own"]["rec"]
        mis = sorted(k for k in cls if cls[k]["routed_to"] != k[0])
        routes: dict = {}
        for k in mis:
            routes[f"{k[0]}>{cls[k]['routed_to']}"] = routes.get(f"{k[0]}>{cls[k]['routed_to']}", 0) + 1
        lost = sum(own[k]["success"] and not cls[k]["success"] for k in cls)
        gained = sum(cls[k]["success"] and not own[k]["success"] for k in cls)
        same = all(cls[k]["success"] == own[k]["success"] and cls[k]["steps"] == own[k]["steps"] for k in cls if k not in mis)
        C["sets"][f"{fam}/{seed}"] = {
            "final": pr["final"], "labels": [pr["own"]["label"], pr["classifier"]["label"]],
            "episodes": len(cls), "misrouted": len(mis), "misrouted_pct": 100 * len(mis) / len(cls), "pairs": routes,
            "misrouted_by_site": {s: sum(k[0] == s for k in mis) for s in R.SITES},
            "captures_lost": lost, "captures_gained": gained, "difference_points": 100 * (gained - lost) / len(cls),
            "mcnemar_p": mcnemar(lost, gained), "captured_of_misrouted_own": sum(own[k]["success"] for k in mis),
            "captured_of_misrouted_classifier": sum(cls[k]["success"] for k in mis),
            "other_episodes_identical": bool(same)}
    D["classifier"] = C

    # ---- cost -----------------------------------------------------------------------------------------------------------
    cache = prev.get("cost", {}).get("policies", {})
    costs: dict = {}

    def cost_of(key: str, src: str, g: int | None, earlier: list[str]) -> dict:
        if have_t7:
            costs[key] = chain_cost(src, g, earlier)
        elif key in cache and cache[key]["source"] == src:
            costs[key] = cache[key]
        elif any(v["source"] == src for v in cache.values()):      # the same checkpoint, costed under another key (a set and the cross-site test)
            costs[key] = next(v for v in cache.values() if v["source"] == src)
        else:
            raise SystemExit(f"{T7} is not mounted and the cost of {key} is not in {OUT_JSON}; nothing written")
        return costs[key]

    set_cost = {}
    for fam, F in FAMILIES.items():
        for seed in SEEDS:
            if (fam, seed, "own") not in sets:
                continue
            use = sets[(fam, seed, "own")]
            src = json.loads((Path(use["experts"]) / "sources.json").read_text())["sites"]
            per = {}
            for site in R.SITES:
                c = cost_of(f"{fam}/{seed}/{'final' if use['final'] else 'interim'}/{site}", src[site]["source"], src[site]["global_step"],
                            [e.format(site=site) for e in F["earlier"]])
                budget = c["last_stage_budget"]
                status = status_of(c, bool(src[site]["completed"]), use["final"])
                per[site] = {"steps": c["steps"], "hours": c["hours"], "last_stage_steps": c["last_stage_steps"],
                             "stage_steps": [s["steps"] for s in c["stages"]], "stage_hours": [s["hours"] for s in c["stages"]],
                             "stage_one_at_threshold": c["stages"][1]["stop_reason"] == "gate", "last_stage_budget": budget,
                             "complete_when_benchmarked": bool(src[site]["completed"]), "status_when_benchmarked": status,
                             "run_now": c["run_now"]}
            set_cost[(fam, seed)] = {"steps": sum(v["steps"] for v in per.values()), "hours": sum(v["hours"] for v in per.values()),
                                     "last_stage_steps": sum(v["last_stage_steps"] for v in per.values()), "site": per,
                                     "final": use["final"], "sources": str(Path(use["experts"]) / "sources.json")}
    # a classifier pair older than the set of the table (the final sets not run under the classifier): state of its policies
    cls_state = {}
    for (fam, seed), pr in pairs.items():
        if (fam, seed, "own") not in sets or pr["final"] == sets[(fam, seed, "own")]["final"]:
            continue
        src = json.loads((Path(pr["own"]["experts"]) / "sources.json").read_text())["sites"]
        rows = []
        for site in R.SITES:
            c = cost_of(f"{fam}/{seed}/{'final' if pr['final'] else 'interim'}/{site}", src[site]["source"], src[site]["global_step"],
                        [e.format(site=site) for e in FAMILIES[fam]["earlier"]])
            rows.append([status_of(c, bool(src[site]["completed"]), pr["final"]), c["last_stage_steps"], c["last_stage_budget"]])
        cls_state[f"{fam}/{seed}"] = rows
    nine_cost, nine_cost_missing = {}, {}
    for (arm, seed), v in nine.items():
        if arm not in NINE_EARLIER:
            continue
        src, g = nine_site_checkpoint(v["p"])
        try:
            c = cost_of(f"nine/{arm}/{seed}", src, g, NINE_EARLIER[arm])
        except (KeyError, AssertionError, ValueError, FileNotFoundError, TypeError) as e:
            # 25 Nov 2026: S4a seed 45 is a chain whose earlier stage states hold no step counts (Stage 2 and Stage 3 not
            # completed in the record); it is outside the three seeds of the suites, so its cost is listed as missing
            if arm != "s4a" or seed in SEEDS:
                raise
            nine_cost_missing[f"nine/{arm}/{seed}"] = f"{type(e).__name__}: {e}"
            continue
        by = {s["stage"].split("_")[0]: s for s in c["stages"]}
        shared = sum(s["steps"] for k, s in by.items() if k not in ("S0", "S1"))
        nine_cost[(arm, seed)] = {"steps": c["steps"], "hours": c["hours"], "last_stage_steps": c["last_stage_steps"],
                                  "stage_steps": {k: s["steps"] for k, s in by.items()}, "stage_hours": {k: s["hours"] for k, s in by.items()},
                                  "nine_site_steps_per_site": shared / 9, "final": v["final"]}
    K = {"policies": costs,
         "sets": {f"{fam}/{seed}": v for (fam, seed), v in set_cost.items()},
         "nine_site": {f"{a}/{s}": v for (a, s), v in nine_cost.items()}, "nine_site_not_costed": nine_cost_missing,
         "family": {}, "classifier_pair_policies": cls_state,
         "hours_note": "the time rule of paper_budget.py on both sides: wall time between consecutive evaluations of one process, "
                       "summed along the lineage of the policy, cut at the budget of each stage; a lower bound on the time "
                       "spent; includes evaluations; depends on node and load"}
    # the same quantity in the budget agent's record, where it exists: a nine-site chain whose last stage is at the budget
    K["budget_json_check"] = {}
    if BUDGET_JSON.exists():
        B = json.loads(BUDGET_JSON.read_text()).get("compute", {})
        ch, arms = B.get("chain_hours", {}), B.get("arms", {})
        for (arm, seed), v in nine_cost.items():
            s, theirs = str(seed), None
            at_budget = v["last_stage_steps"] >= 0.999 * costs[f"nine/{arm}/{seed}"]["last_stage_budget"]
            try:
                if arm == "s3" and at_budget:
                    theirs = ch[s]["hours_at_stage3_budget"]
                elif arm == "s4b" and at_budget:
                    theirs = ch[s]["hours_before_stage3"] + arms["S4b"]["hours_by_seed"][s]
                elif arm == "s2" and at_budget:
                    theirs = arms["S0"]["hours_by_seed"][s] + arms["S1"]["hours_by_seed"][s] + arms["S2"]["hours_by_seed"][s]
            except KeyError:
                theirs = None
            if theirs is not None:
                K["budget_json_check"][f"{arm}/{seed}"] = {"here": v["hours"], "paper_budget": theirs, "difference": v["hours"] - theirs}
    for fam, F in FAMILIES.items():
        seeds = [s for s in SEEDS if (fam, s) in set_cost]
        ns = sorted(s for (a, s) in nine_cost if a == F["nine"])
        if not seeds or not ns:
            continue
        nsteps = {s: nine_cost[(F["nine"], s)]["steps"] for s in ns}
        nhours = {s: nine_cost[(F["nine"], s)]["hours"] for s in ns}
        rs = [set_cost[(fam, s)]["steps"] / nsteps.get(s, float(np.mean(list(nsteps.values())))) for s in seeds]
        rh = [set_cost[(fam, s)]["hours"] / nhours.get(s, float(np.mean(list(nhours.values())))) for s in seeds]
        per_site = {g: [set_cost[(fam, s)]["site"][site]["steps"] for s in seeds for site in ss] for g, ss in GROUPS.items()}
        last = {g: [set_cost[(fam, s)]["site"][site]["last_stage_steps"] for s in seeds for site in ss] for g, ss in GROUPS.items()}
        K["family"][fam] = {
            "set_steps": [set_cost[(fam, s)]["steps"] for s in seeds], "set_hours": [set_cost[(fam, s)]["hours"] for s in seeds],
            "nine_site_steps": nsteps, "nine_site_hours": nhours, "steps_ratio": rs, "hours_ratio": rh,
            "steps_at_one_site": per_site, "last_stage_steps_at_one_site": last,
            "nine_site_steps_per_site": {s: nine_cost[(F["nine"], s)]["nine_site_steps_per_site"] for s in ns},
            "nine_site_last_stage_steps": {s: nine_cost[(F["nine"], s)]["last_stage_steps"] for s in ns},
            "complete_when_benchmarked": int(sum(set_cost[(fam, s)]["site"][site]["complete_when_benchmarked"] for s in seeds for site in R.SITES)),
            "policies": len(seeds) * len(R.SITES),
            "status_when_benchmarked": {r: int(sum(set_cost[(fam, s)]["site"][site]["status_when_benchmarked"] == r for s in seeds for site in R.SITES))
                                        for r in STATES},
            "last_stage_steps_by_status": {r: [set_cost[(fam, s)]["site"][site]["last_stage_steps"] for s in seeds for site in R.SITES
                                               if set_cost[(fam, s)]["site"][site]["status_when_benchmarked"] == r] for r in STATES},
            "last_stage_budget": sorted({set_cost[(fam, s)]["site"][site]["last_stage_budget"] for s in seeds for site in R.SITES}),
            "last_stage_budget_by_status": {r: [set_cost[(fam, s)]["site"][site]["last_stage_budget"] for s in seeds for site in R.SITES
                                                if set_cost[(fam, s)]["site"][site]["status_when_benchmarked"] == r] for r in STATES},
            "plateau_stop_reasons": sorted({str(set_cost[(fam, s)]["site"][site]["run_now"]["stop_reason"]) for s in seeds for site in R.SITES
                                            if set_cost[(fam, s)]["site"][site]["status_when_benchmarked"] == "plateau"}),
            "stage_one_steps_at_one_site": {g: [set_cost[(fam, s)]["site"][site]["stage_steps"][1] for s in seeds for site in ss] for g, ss in GROUPS.items()},
            "stage_one_at_threshold": {g: int(sum(set_cost[(fam, s)]["site"][site]["stage_one_at_threshold"] for s in seeds for site in ss)) for g, ss in GROUPS.items()},
            "last_stage_set_steps": [set_cost[(fam, s)]["last_stage_steps"] for s in seeds],
            "nine_site_last_stage_steps_per_site": {s: nine_cost[(F["nine"], s)]["last_stage_steps"] / 9 for s in ns},
            "stop_reason_now": {r: int(sum(set_cost[(fam, s)]["site"][site]["run_now"]["stop_reason"] == r for s in seeds for site in R.SITES))
                                for r in ("plateau", "cap", None)}}
    D["cost"] = K

    # ---- Stage 1 at each site alone, and the runs in the training record ------------------------------------------------------
    if have_t7:
        D["stage_one"], D["inventory"] = stage_one_record(), inventory()
        D["duplicates"] = duplicates_record()
    elif "stage_one" in prev and "inventory" in prev and "duplicates" in prev:
        D["stage_one"], D["inventory"], D["duplicates"] = prev["stage_one"], prev["inventory"], prev["duplicates"]
    else:
        raise SystemExit(f"{T7} is not mounted and the Stage 1 record is not in {OUT_JSON}; nothing written")

    # ---- cross-site test ----------------------------------------------------------------------------------------------------
    X: dict = {"seeds": [], "matrix": {}}
    for seed in SEEDS:
        # the nine records of the final policies of the seed if every one is complete, otherwise those of the interim policies
        fs = recs = final_x = None
        for final_x in (True, False):
            fs = {s: CROSS / f"cur5_s3x0{'final' if final_x else ''}_seed{seed}_from_{s}__ch6.json" for s in R.SITES}
            if not all(f.exists() for f in fs.values()):
                recs = None
                continue
            try:
                recs = {s: R.load(f) for s, f in fs.items()}
            except (json.JSONDecodeError, KeyError):          # a record that the evaluation queue is writing
                recs = None
                continue
            if all(complete(r) for r in recs.values()):
                break
            recs = None
        if recs is None:
            continue
        # 22 Nov 2026: where the table uses the records of the ended runs of this seed (both routings complete), a row
        # re-run with the ended policy (cur5_s3x0ended_seed<seed>_from_<site>) replaces the row of the earlier checkpoint
        ended_rows = set()
        if final_x and all(load_set("s3x0", seed, r, True, ended=True) is not None for r in ("own", "classifier")):
            for s in R.SITES:
                f = CROSS / f"cur5_s3x0ended_seed{seed}_from_{s}__ch6.json"
                if not f.exists():
                    continue
                try:
                    r2 = R.load(f)
                except (json.JSONDecodeError, KeyError):      # a record that the evaluation queue is writing
                    continue
                if complete(r2):
                    recs[s] = r2
                    fs[s] = f
                    ended_rows.add(s)
        X["seeds"].append(seed)
        M = {}
        for tr in R.SITES:
            M[tr] = {}
            for te in R.SITES:
                ks = [(te, i) for i in range(100)]
                k = sum(bool(recs[tr][q]["success"]) for q in ks)
                lo, hi = wilson(k, len(ks))
                mult = [(recs[tr][q]["steps"] if recs[tr][q]["success"] else R.LIMIT) / dt[q] for q in ks]
                M[tr][te] = {"n": len(ks), "captures": k, "capture_pct": 100 * k / len(ks), "lo": lo, "hi": hi,
                             "time_median": float(np.median(mult))}
        # 21 Nov 2026: every cell against the correlated random walk without sonar on the same episodes, exact McNemar test
        # on the discordant episodes (captured under the policy only, under the walk only)
        walk_x = R.method("crw")
        P = {}
        for tr in R.SITES:
            P[tr] = {}
            for te in R.SITES:
                ks = [(te, i) for i in range(100)]
                for q in ks:                    # the pairing: same site, episode index, episode seed, start and source position
                    a, w = recs[tr][q], walk_x[q]
                    assert (a["site"], a["episode"]) == (w["site"], w["episode"]) == q, (tr, q)
                    assert a["seed"] == w["seed"] and a["start_m"] == w["start_m"] and a["source_m"] == w["source_m"], (tr, q)
                pol_only = sum(bool(recs[tr][q]["success"]) and not walk_x[q]["success"] for q in ks)
                walk_only = sum(bool(walk_x[q]["success"]) and not recs[tr][q]["success"] for q in ks)
                p = mcnemar(pol_only, walk_only)
                assert abs(p - mcnemar_exact(pol_only, walk_only)) < 1e-9, (tr, te, p)
                assert M[tr][te]["captures"] - sum(bool(walk_x[q]["success"]) for q in ks) == pol_only - walk_only
                P[tr][te] = {"policy_only": pol_only, "walk_only": walk_only,
                             "difference_points": 100 * (pol_only - walk_only) / len(ks), "mcnemar_p": p}
        def diagonal_is(ref) -> bool:           # every policy at its own site against a record with the site given
            return ref is not None and all(recs[s][(s, i)]["success"] == ref["rec"][(s, i)]["success"] and
                                           recs[s][(s, i)]["steps"] == ref["rec"][(s, i)]["steps"] for s in R.SITES for i in range(100))

        # the policies of the test: the folder named in the records (the interim set of that seed), and their Stage 3 steps
        with open(fs[R.SITES[0]]) as f:
            m = re.search(r'"model":\s*"([^"]+)"', f.read(8192))
        folder = Path(m.group(1)).parent if m else SETS / "experts" / (f"s3x0_seed{seed}_final" if final_x else f"s3x0_seed{seed}")
        srcs = json.loads((folder / "sources.json").read_text())["sites"]
        if ended_rows:                           # the policies of the replaced rows are those of the ended runs
            srcs_e = json.loads((SETS / "experts" / f"s3x0_seed{seed}_ended" / "sources.json").read_text())["sites"]
            for s in ended_rows:
                assert srcs_e[s]["completed"], (seed, s)
                srcs[s] = srcs_e[s]
        cc = {s: cost_of(f"cross/{seed}/{s}", srcs[s]["source"], srcs[s]["global_step"], [f"cur5_s0x_{s}"]) for s in R.SITES}
        last = {s: cc[s]["last_stage_steps"] for s in R.SITES}
        X["matrix"][seed] = {"cells": M, "paired_walk": P, "policies": str(folder), "policies_complete": int(sum(bool(srcs[s]["completed"]) for s in R.SITES)),
                             "last_stage_steps": last, "final": bool(final_x), "records": [fs[s].name for s in R.SITES],
                             "rows_of_ended_runs": sorted(ended_rows),
                             "policy_state": {s: [status_of(cc[s], bool(srcs[s]["completed"]), bool(final_x)), cc[s]["last_stage_steps"],
                                                  cc[s]["last_stage_budget"]] for s in R.SITES},
                             "diagonal_equals_interim_set_with_site_given": diagonal_is(interim_own.get(("three", seed))),
                             "diagonal_equals_set_in_table": diagonal_is(sets.get(("three", seed, "own")))}
    X["final"] = bool(X["seeds"]) and all(X["matrix"][s]["final"] for s in X["seeds"])
    if X["seeds"]:
        def block(cells: list) -> dict:
            k, n = sum(c["captures"] for c in cells), sum(c["n"] for c in cells)
            lo, hi = wilson(k, n)
            v = [c["capture_pct"] for c in cells]
            return {"cells": len(cells), "n": n, "captures": k, "capture_pct": 100 * k / n, "lo": lo, "hi": hi, "min": min(v), "max": max(v)}

        def cells(trs, tes, cond=lambda a, b: True) -> list:
            return [X["matrix"][s]["cells"][a][b] for s in X["seeds"] for a in trs for b in tes if cond(a, b)]

        S = {}
        for g, ss in R.GROUPS.items():
            others = [s for s in R.SITES if s not in ss]
            S[g] = {"home": block(cells(ss, ss, lambda a, b: a == b)), "other_groups": block(cells(ss, others))}
            if len(ss) > 1:
                S[g]["same_group"] = block(cells(ss, ss, lambda a, b: a != b))
            S[g]["at_group"] = {h: block(cells(ss, hs, lambda a, b: a != b)) for h, hs in R.GROUPS.items() if h != g}
        X["trained_group"] = S
        X["trained_site"] = {tr: {"home": block(cells([tr], [tr])), "elsewhere": block(cells([tr], [s for s in R.SITES if s != tr])),
                                  "at_group": {h: block(cells([tr], [s for s in hs if s != tr])) for h, hs in R.GROUPS.items()
                                               if [s for s in hs if s != tr]}}
                             for tr in R.SITES}
        X["random_walk_by_site"] = {s: D["reference"]["crw"]["site"][s] for s in R.SITES}
        # cells of each policy away from home that lie above the interval of the correlated random walk without sonar
        # cells away from home against the 95 % interval of the correlated random walk without sonar at the test site
        # (above: the intervals do not overlap and the policy is higher; below likewise; a conservative reading)
        wk = D["reference"]["crw"]["site"]
        X["above_random_walk"] = {tr: [te for te in R.SITES if te != tr and all(
            X["matrix"][s]["cells"][tr][te]["lo"] > wk[te]["capture_hi"] for s in X["seeds"])] for tr in R.SITES}
        X["below_random_walk"] = {tr: [te for te in R.SITES if te != tr and all(
            X["matrix"][s]["cells"][tr][te]["hi"] < wk[te]["capture_lo"] for s in X["seeds"])] for tr in R.SITES}
        deep = R.GROUPS["deep"]
        rest = [s for s in R.SITES if s not in deep]
        X["policies_outside_deep"] = {
            "cells_away": len(rest) * (len(R.SITES) - 1),
            "above": sum(len(X["above_random_walk"][tr]) for tr in rest), "below": sum(len(X["below_random_walk"][tr]) for tr in rest),
            "below_at_all_deep_sites": [tr for tr in rest if all(te in X["below_random_walk"][tr] for te in deep)],
            "within_everywhere": [tr for tr in rest if not X["above_random_walk"][tr] and not X["below_random_walk"][tr]]}
        X["policies_outside_deep"]["within_at_home_too"] = [
            tr for tr in X["policies_outside_deep"]["within_everywhere"]
            if all(X["matrix"][s]["cells"][tr][tr]["lo"] <= wk[tr]["capture_hi"] and X["matrix"][s]["cells"][tr][tr]["hi"] >= wk[tr]["capture_lo"]
                   for s in X["seeds"])]
        X["policies_outside_deep"]["above_cells"] = [f"{tr}>{te}" for tr in rest for te in X["above_random_walk"][tr]]
        low = X["policies_outside_deep"]["below_at_all_deep_sites"]
        if low:
            X["policies_outside_deep"]["below_at_deep_block"] = block(cells(low, deep))
        X["deep_policies"] = {"cells_away": len(deep) * len(rest),
                              "below": sum(te in X["below_random_walk"][tr] for tr in deep for te in rest),
                              "above_within_deep": sum(te in X["above_random_walk"][tr] for tr in deep for te in deep)}
        # 21 Nov 2026 (referee): the episodes of a cell and of the walk are paired, so non-overlapping Wilson intervals of the
        # two marginal rates discard the pairing and are stricter than a 5 % test. Paired test: exact McNemar per cell, Holm
        # correction within each of three families of cells (every seed of the test counts as its own test of a cell):
        #   outside        the six policies trained outside deep water, at the eight sites other than the site of training (48)
        #   deep_at_shelf  the three deep-water policies at the six sites outside deep water (18)
        #   off_diagonal   every policy at every site other than the site of training (72)
        families = {"outside": [(tr, te) for tr in rest for te in R.SITES if te != tr],
                    "deep_at_shelf": [(tr, te) for tr in deep for te in rest],
                    "off_diagonal": [(tr, te) for tr in R.SITES for te in R.SITES if te != tr]}
        assert [len(v) for v in families.values()] == [48, 18, 72]
        X["paired_walk"] = {"alpha": ALPHA, "test": "exact McNemar, two-sided; Holm within each family"}
        for fk, pairs in families.items():
            tests = [(s, tr, te, X["matrix"][s]["paired_walk"][tr][te]) for s in X["seeds"] for tr, te in pairs]
            adj = holm([c["mcnemar_p"] for *_, c in tests])
            rows = [{"seed": s, "trained": tr, "tested": te, **c, "p_holm": pa} for (s, tr, te, c), pa in zip(tests, adj)]

            def resolved(key: str, sign: int) -> list:
                return [r for r in rows if r[key] < ALPHA and np.sign(r["policy_only"] - r["walk_only"]) == sign]

            fam_out = {"cells": len(pairs), "tests": len(rows), "rows": rows}
            for key, name in (("p_holm", "holm"), ("mcnemar_p", "uncorrected")):
                up, dn = resolved(key, 1), resolved(key, -1)
                fam_out[name] = {"above": len(up), "below": len(dn), "not_resolved": len(rows) - len(up) - len(dn),
                                 "above_pairs": [f"{r['trained']}>{r['tested']}" for r in up],
                                 "below_pairs": [f"{r['trained']}>{r['tested']}" for r in dn]}
            fam_out["raw"] = {"above": sum(r["policy_only"] > r["walk_only"] for r in rows),
                              "equal": sum(r["policy_only"] == r["walk_only"] for r in rows),
                              "below": sum(r["policy_only"] < r["walk_only"] for r in rows)}
            # the Wilson-interval criterion on the same cells, kept beside the paired test
            fam_out["wilson"] = {"above": sum(te in X["above_random_walk"][tr] for tr, te in pairs),
                                 "below": sum(te in X["below_random_walk"][tr] for tr, te in pairs)}
            fam_out["smallest_p_above"] = min((r["mcnemar_p"] for r in rows if r["policy_only"] > r["walk_only"]), default=None)
            fam_out["largest_p_holm_below"] = max((r["p_holm"] for r in resolved("p_holm", -1)), default=None)
            X["paired_walk"][fk] = fam_out
        X["widest_half_interval"] = max((c["hi"] - c["lo"]) / 2 for s in X["seeds"] for row in X["matrix"][s]["cells"].values() for c in row.values())
        X["nine_site_same_seed"] = {str(s): (D["nine_site"].get(f"s3/{s}") or {}).get("site") for s in X["seeds"]}
    D["cross"] = X
    D["text_checks"] = text_checks(D)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(D, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.replace(OUT_JSON)
    print("wrote", OUT_JSON)
    write_macros(D)
    report(D)
    return 0


# ------------------------------------------------------------------------------------------------ checks, macros, report
def verdict(G) -> str:
    """Where a 95 % interval lies; the text prints this phrase, so no sentence depends on the sign of a result."""
    if not G or G.get("lo") is None:
        return "is not available"
    lo, hi = round(G["lo"], 1), round(G["hi"], 1)          # as printed, so that the phrase and the numbers agree
    return "lies above zero" if lo > 0 else "lies below zero" if hi < 0 else "includes zero"


def text_checks(D: dict) -> list:
    """Statements that the text files make in words (sections_new/res_sitespecific.tex, disc_sitespecific.tex,
    res_sitespecific_stage1.tex). Directions and intervals of the gains are printed through macros (numbers and the
    phrases of verdict()), so they follow the record. What is left in words is re-tested here on every run."""
    out = []

    def add(statement: str, holds: bool, detail: str = "") -> None:
        out.append({"statement": statement, "holds": bool(holds), "detail": detail})

    def note(statement: str, detail: str = "") -> None:
        out.append({"statement": "note: " + statement, "holds": True, "detail": detail})

    def gi(fam: str, g: str):
        return D["family"][fam]["group"][g].get("gain_own")

    def span(G) -> str:
        return "no interval" if not G or G.get("lo") is None else f"{G['mean']:+.1f} [{G['lo']:+.1f}, {G['hi']:+.1f}]"

    t, b = "three", "fourb"
    g3, g4 = gi(t, "all"), gi(b, "all")
    add("Discussion: capture over nine sites higher with one policy per site (both mean gains above zero)",
        bool(g3 and g4 and g3["mean"] > 0 and g4["mean"] > 0), f"Stage 3 sets {span(g3)}; Stage 4b sets {span(g4)}")
    # 25 Nov 2026: statements of Section VI-D and the Discussion on the three kinds of suite (sections_new/review16/edits_main.json)
    fams3 = [f for f in ("three", "foura", "fourb") if f in D["family"]]
    shelf = ("grand_banks", "gravel", "shallow")
    add("VI-D: mean capture higher with the domain-specific suites than with the multi-site policies at the six shelf sites "
        "(Grand Banks, gravel shelves, shallow seas), for each of the three last stages",
        len(fams3) == 3 and all((gi(f, g) or {}).get("mean", -1) > 0 for f in fams3 for g in shelf),
        "; ".join(f"{f}: " + ", ".join(f"{g} {span(gi(f, g))}" for g in shelf) for f in fams3))
    FA = D.get("family_difference_foura", {})
    fa_b, fa_t = FA.get("fourb", {}).get("group", {}).get("gravel"), FA.get("three", {}).get("group", {}).get("gravel")
    t_b = D["family_difference"]["group"].get("gravel")
    add("VI-D: gravel shelves, capture with Stage 4 range-independent as the last stage lower than with either range-dependent last stage "
        "(Stage 4a minus Stage 4b and Stage 3 minus Stage 4b both lie above zero)",
        verdict(fa_b) == "lies above zero" and verdict(t_b) == "lies above zero", f"Stage 4a minus 4b {span(fa_b)}; Stage 3 minus 4b {span(t_b)}")
    add("VI-D: gravel shelves, Stage 4a suites minus Stage 3 suites includes zero", verdict(fa_t) == "includes zero", span(fa_t))
    add("Discussion: gravel shelves, neither the Stage 3 nor the Stage 4a gain over the multi-site policies is statistically significant over three seeds",
        verdict(gi(t, "gravel")) == "includes zero" and verdict(gi("foura", "gravel")) == "includes zero",
        f"Stage 3 {span(gi(t, 'gravel'))}; Stage 4a {span(gi('foura', 'gravel'))}")
    wk = [D["family"][f]["group"]["shallow"]["gain_over_random_walk"] for f in fams3]
    add("VI-D: shallow seas, capture with the suites of every last stage not significantly above that of the random walk",
        all(verdict(w) != "lies above zero" for w in wk), "; ".join(f"{f} {span(w)}" for f, w in zip(fams3, wk)))
    cs = list(D["classifier"]["sets"].values())
    add("classifier: the same episodes are sent to another policy in every set", bool(cs) and all(c["pairs"] == cs[0]["pairs"] for c in cs),
        f"{[c['misrouted'] for c in cs]}")
    add("classifier: episodes sent to the policy of the site are identical to the run with the site given",
        bool(cs) and all(c["other_episodes_identical"] for c in cs))
    X = D["cross"]
    if X["seeds"]:
        ms = list(X["matrix"].values())
        add("cross-site test: one training seed", len(X["seeds"]) == 1, f"seeds {X['seeds']}")
        if X["final"]:
            note("cross-site test: the records of the final policies are in use (flag psxCrossFinal)", f"{[m['policies'] for m in ms]}")
            add("cross-site test: the diagonal equals the set of the table of that seed with the site given",
                all(m["diagonal_equals_set_in_table"] for m in ms))
        else:
            add("cross-site test: the policies are interim checkpoints (none of a completed run)", all(m["policies_complete"] == 0 for m in ms),
                f"{[m['policies'] for m in ms]}")
            add("cross-site test: the diagonal equals the interim set of that seed with the site given",
                all(m["diagonal_equals_interim_set_with_site_given"] for m in ms))
        dp, po = X["deep_policies"], X["policies_outside_deep"]
        add("cross-site test: deep-water policies, 95 % interval below that of the random walk at all six other sites", dp["below"] == dp["cells_away"],
            f"{dp['below']} of {dp['cells_away']} cells")
        add("cross-site test: Grand Banks, Celtic Sea and Yellow Sea policies, interval below that of the random walk at every deep-water site",
            po["below_at_all_deep_sites"] == ["grand_banks", "celtic_sea", "yellow_sea"], str(po["below_at_all_deep_sites"]))
        add("cross-site test: North Sea and Persian Gulf policies, interval overlaps that of the random walk at all nine sites",
            po["within_everywhere"] == ["north_sea", "persian_gulf"] and po["within_at_home_too"] == ["north_sea", "persian_gulf"],
            f"away {po['within_everywhere']}, also at the site of training {po['within_at_home_too']}")
        add("cross-site test: for the six policies trained elsewhere, one cell with the interval above that of the random walk "
            "(Grand Banks policy at the Celtic Sea)", po["above_cells"] == ["grand_banks>celtic_sea"],
            f"{po['above_cells']}; {po['above']} of {po['cells_away']} cells above, {po['below']} below")
        # 21 Nov 2026: the paired test against the walk (sections_new/cross_site_paired.tex); counts reach the text through
        # macros, the statements below are those made in words or chosen by a flag
        PW = X["paired_walk"]
        o, d, c = PW["outside"], PW["deep_at_shelf"], PW["off_diagonal"]
        add("cross-site paired test: episodes of every cell paired with those of the walk (site, episode, seed, start, source)", True,
            "asserted for every episode when the matrix is built")
        add("cross-site paired test: deep-water policies resolved below the walk in all 18 shelf cells (Holm over the 18)",
            d["holm"]["below"] == d["tests"] == 18, f"{d['holm']['below']} of {d['tests']}; uncorrected {d['uncorrected']['below']}; "
            f"largest Holm p {d['largest_p_holm_below']:.1e}")
        add("cross-site paired test: no shelf-policy cell away from the site of training resolved above the walk (Holm over the 48)",
            o["holm"]["above"] == 0, f"Holm: {o['holm']['above']} above, {o['holm']['below']} below, {o['holm']['not_resolved']} not resolved; "
            f"uncorrected: {o['uncorrected']['above']} above {o['uncorrected']['above_pairs']}, {o['uncorrected']['below']} below; "
            f"Wilson criterion: {o['wilson']['above']} above, {o['wilson']['below']} below")
        add("cross-site paired test: every cell resolved above the walk over all 72 off-diagonal cells lies between two deep-water sites (Holm)",
            bool(c["holm"]["above_pairs"]) and all(p.split(">")[0] in R.GROUPS["deep"] and p.split(">")[1] in R.GROUPS["deep"]
                                                   for p in c["holm"]["above_pairs"]),
            f"{c['holm']['above_pairs']}; {c['holm']['below']} below, {c['holm']['not_resolved']} not resolved")
        holm_low = [tr for tr in R.SITES if tr not in R.GROUPS["deep"] and all(
            any(r["trained"] == tr and r["tested"] == te and r["p_holm"] < ALPHA and r["policy_only"] < r["walk_only"] for r in o["rows"])
            for te in R.GROUPS["deep"])]
        add("cross-site paired test: the policies trained outside deep water that are below the walk at every deep-water site are the same "
            "under the paired test (Holm over the 48) as under the interval criterion (flag psxCrossLowAtDeep, its site list)",
            holm_low == po["below_at_all_deep_sites"], f"paired {holm_low}; intervals {po['below_at_all_deep_sites']}")
        holm_cells = {(r["trained"], r["tested"]) for r in o["rows"] if r["p_holm"] < ALPHA}
        wil_cells = {(tr, te) for tr in R.SITES if tr not in R.GROUPS["deep"]
                     for te in X["below_random_walk"][tr] + X["above_random_walk"][tr]}
        note("cross-site paired test: cells outside deep-water policies resolved by the interval criterion but not by the paired test "
             "(Holm over the 48), and the reverse",
             f"{sorted(f'{a}>{b}' for a, b in wil_cells - holm_cells)}; reverse {sorted(f'{a}>{b}' for a, b in holm_cells - wil_cells)}")
    for fam, name in ((t, "Stage 3"), ("foura", "Stage 4a"), (b, "Stage 4b")):
        k = D["cost"]["family"].get(fam)
        if k and k["status_when_benchmarked"]["plateau"]:
            add(f"{name} sets: every policy of a completed run below the budget was ended by the plateau rule (the state sentence says so)",
                k["plateau_stop_reasons"] == ["plateau"], f"stop reasons in the training record: {k['plateau_stop_reasons']}")
    S1 = D["stage_one"]

    def at(sites) -> tuple[int, int]:
        runs = [r for s in sites for st in S1[s].values() for r in st]
        return sum(r["at_threshold"] for r in runs), len(runs)

    for name, sites, want in (("ATL3, NE Pacific, Indian Ocean: threshold reached in all 18 runs", R.GROUPS["deep"], (18, 18)),
                              ("Grand Banks: threshold reached in all 6 runs", ["grand_banks"], (6, 6)),
                              ("Celtic Sea: threshold reached in all 6 runs", ["celtic_sea"], (6, 6)),
                              ("North-west Australia: threshold reached in 4 of 6 runs", ["nw_australia"], (4, 6)),
                              ("North Sea, Persian Gulf, Yellow Sea: threshold reached in none of 18 runs", R.GROUPS["shallow"], (0, 18))):
        add("Stage 1 at one site, " + name, at(sites) == want, f"{at(sites)[0]} of {at(sites)[1]}")
    add("Stage 1 at one site: every run of the record is complete", all(r["completed"] for v in S1.values() for st in v.values() for r in st))

    def steps(site: str, start: str) -> list:
        return [r["steps"] for r in S1[site][start] if r["at_threshold"]]

    a, c = steps("celtic_sea", "site_depth"), steps("celtic_sea", "homogeneous")
    add("Stage 1 at the Celtic Sea: fewer steps on every seed after Stage 0 at the site depth", len(a) == 3 and len(c) == 3 and max(a) < min(c),
        f"{[x / 1e6 for x in a]} against {[x / 1e6 for x in c]}")
    others = [s for s in R.SITES if s != "celtic_sea" and steps(s, "site_depth") and steps(s, "homogeneous")]
    add("Stage 1 at the other sites: the step ranges of the two starts overlap",
        all(min(steps(s, "site_depth")) <= max(steps(s, "homogeneous")) and min(steps(s, "homogeneous")) <= max(steps(s, "site_depth")) for s in others),
        f"sites with runs at the threshold from both starts: {others}")
    # ---- notes: nothing in the text depends on these, they say which state the record is in -------------------------------
    for fam, name in ((t, "Stage 3"), ("foura", "Stage 4a"), (b, "Stage 4b")):
        if fam not in D["family"]:
            continue
        E, st = D["family"][fam], D["state"][fam]
        note(f"{name} sets with the site given: final record in use for seeds {[s for s, f in st['own_final'].items() if f] or 'none'}, "
             f"interim for {[s for s, f in st['own_final'].items() if not f] or 'none'}; classifier pairs final for "
             f"{[s for s, f in st['classifier_pair_final'].items() if f] or 'none'}",
             "the classifier lags the table (flag ClsLagging)" if st["classifier_lagging"] else "")
        note(f"{name} sets paired with the nine-site policy of the same seed on {len(E['paired_seeds'])} of {len(E['seeds'])} seeds",
             f"nine-site records final: {E['nine_site_final']}")
        W = E["group"]["all"].get("gain_own_unpaired")
        note(f"{name} sets, gain over nine sites: paired {span(gi(fam, 'all'))} ({verdict(gi(fam, 'all'))}); unpaired "
             + ("no interval" if not W or W["lo"] is None else f"{W['diff']:+.1f} [{W['lo']:+.1f}, {W['hi']:+.1f}]"))
    chk = D["cost"].get("budget_json_check", {})
    if chk:
        worst = max(abs(v["difference"]) for v in chk.values())
        add("hours: nine-site chains at the budget agree with output/paper_budget.json within 0.5 h (one definition on both sides)",
            worst <= 0.5, f"largest difference {worst:.2f} h over {len(chk)} policies")
    else:
        note("hours: no nine-site chain at the budget to compare with output/paper_budget.json (or the file is absent)")
    inv = D["inventory"]["total"]
    note(f"training record: {inv['started']} runs started, {inv['evaluated']} with an evaluation; planned {inv['planned']} "
         f"({PLANNED_IN_OLD_TABLE} in the run table before the revision plus the six runs from the Stage 1d policy)")
    dup = D["duplicates"]
    open_ = [d for d in dup if not d["settled"]]
    add(f"runs with copies on two nodes: every one of the {len(dup)} is settled by the record (lineage, restart or moved job)", not open_,
        "; ".join(f"{d['experiment']} seed {d['seed']}: {' | '.join(d['copies'])}" for d in open_))
    add("runs with copies on two nodes: the copy of record is in the environment of the paper, and every copy written before the restart "
        "is in the retired one (configuration stored with each copy)",
        all(d["record_in_environment_of_the_paper"] is not False for d in dup)
        and all(ok for d in dup if "moved" not in d["rule"] for ok in d["other_copies_in_retired_environment"]),
        f"{sum(d['rule'].startswith('lineage') for d in dup)} settled by lineage, {sum(d['rule'].startswith('restart') for d in dup)} by the restart, "
        f"{sum(d['rule'].startswith('moved') for d in dup)} moved")
    add("every benchmarked policy and every cross-site policy comes from the run of record",
        all(c.get("is_run_of_record", True) for c in D["cost"]["policies"].values()),
        ", ".join(k for k, c in D["cost"]["policies"].items() if not c.get("is_run_of_record", True)))
    return out


def f1(x: float) -> str:
    """One decimal (100 without one); a minus sign in mathematics."""
    s = f"{abs(x):.1f}"
    s = "100" if s == "100.0" else s
    return f"$-${s}" if x < 0 and float(s) != 0 else s


def f0(x: float) -> str:
    return f"{x:.0f}"


def fpct(x: float) -> str:
    """A time multiple t_c/t_d as the oracle time percentage 100 t_c/t_d, whole percent. 7 Dec 2026: no captured episode,
    no time: a dash.
    """
    if x is None or not math.isfinite(x):
        return "--"
    return f"{100.0 * x:.0f}"


def signed(x: float) -> str:
    s = f"{abs(x):.1f}"
    return ("$-$" if x < 0 and float(s) != 0 else "+" if float(s) != 0 else "") + s


def rng(v, fmt=f1, sep: str = " to ") -> str:
    v = [x for x in v if x is None or not isinstance(x, float) or math.isfinite(x)] or [float("nan")]   # 7 Dec 2026
    lo, hi = fmt(min(v)), fmt(max(v))
    return lo if lo == hi else f"{lo}{sep}{hi}"


def listing(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def state_sentences(noun: str, stage: str, rows: list) -> str:
    """The state of a set of site policies when they were benchmarked, as one to three plain sentences (each under 25
    words, no parentheses): how many policies, at how many steps of the last stage, of what step budget.

    rows: (status, steps of the last stage, step budget of the last stage) of every policy; status as in status_of().
    A policy below the budget from a run that had not completed (a final record or an interim checkpoint) is stated by
    its steps and its budget alone."""
    n = len(rows)

    def count(k: int) -> str:
        return WORDS[k] if k < 10 else str(k)

    def steps(keys) -> str:
        return rng([x[1] / 1e6 for x in rows if x[0] in keys], f0)

    def budget(keys) -> str:
        v = sorted({f0(x[2] / 1e6) for x in rows if x[0] in keys}, key=float)
        return v[0] if len(v) == 1 else f"{v[0]} or {v[1]}" if len(v) == 2 else f"{v[0]} to {v[-1]}"

    short = ("stopped", "interim")
    k_budget, k_plateau, k_short = (sum(x[0] in keys for x in rows) for keys in (("budget",), ("plateau",), short))
    if k_budget == n:
        return f"All {count(n)} {noun} were benchmarked at the step budget of {budget(('budget',))} million {stage} steps."
    if k_short == n:
        return f"The {count(n)} {noun} were benchmarked before the end of training, at {steps(short)} million of {budget(short)} million {stage} steps."
    parts = []          # (number of policies, lead-dependent sentence)
    if k_budget:
        parts.append((k_budget, lambda lead, m: f"{lead} {'was' if m == 1 else 'were'} benchmarked at the step budget of {budget(('budget',))} million {stage} steps."))
    if k_plateau:
        parts.append((k_plateau, lambda lead, m: f"{lead} {'was' if m == 1 else 'were'} benchmarked at {steps(('plateau',))} million steps, after training was halted under the plateau rule."))
    if k_short:
        parts.append((k_short, lambda lead, m: f"{lead} {'was' if m == 1 else 'were'} benchmarked before the end of training, at {steps(short)} million of {budget(short)} million steps."))
    out = []
    for i, (m, sentence) in enumerate(parts):
        lead = (f"Of the {count(n)} {noun}, {count(m)}" if i == 0 else f"The remaining {count(m)}" if i == len(parts) - 1 else f"A further {count(m)}")
        out.append(sentence(lead, m))
    return "\n".join(out)


def write_macros(D: dict) -> None:
    M: dict = {}      # \newcommand{\name}{value\xspace}
    T: dict = {}      # \newcommand{\name}{text}: whole sentences or table rows, no \xspace
    F: dict = {}      # \newif\ifname with its value
    crw = D["reference"]["crw"]["group"]
    for g, st in GROUP_STEM.items():
        M[f"psxWalk{st}"] = f1(crw[g]["capture_pct"])
        M[f"psxWalk{st}CI"] = f"{f1(crw[g]['capture_lo'])} to {f1(crw[g]['capture_hi'])}"
    M["psxSpiralAll"] = f1(D["reference"]["spiral"]["group"]["all"]["capture_pct"])
    prose = {"deep": "the three deep-water sites", "grand_banks": "the Grand Banks", "gravel": "the Celtic Sea and North-west Australia",
             "shallow": "the North Sea, the Persian Gulf and the Yellow Sea"}

    # ---- capture, time and gain by family and site group ---------------------------------------------------------------
    for fam, F_ in FAMILIES.items():
        E, stem, st_ = D["family"][fam], F_["stem"], D["state"][fam]
        if not E["seeds"]:
            continue
        M[f"psx{stem}Seeds"] = WORDS[len(E["seeds"])]
        M[f"psx{stem}PairedSeeds"] = WORDS[len(E["paired_seeds"])]
        M[f"psxNine{stem}Seeds"] = WORDS[len(E["nine_site_seeds"])]
        F[f"psx{stem}Final"], F[f"psx{stem}AnyFinal"] = st_["all_final"], st_["any_final"]
        F[f"psx{stem}ClsFinal"], F[f"psx{stem}ClsLagging"] = st_["classifier_all_final"], st_["classifier_lagging"]
        for s in SEEDS:
            F[f"psx{stem}Final{SEED_WORD[s]}"] = bool(st_["own_final"].get(s) or st_["own_final"].get(str(s)))
        F[f"psxNine{stem}Final"] = bool(E["nine_site_final"]) and all(E["nine_site_final"].values())
        for g, st in GROUP_STEM.items():
            row = E["group"][g]
            M[f"psx{stem}Own{st}"] = f1(row["own"]["capture_mean"])
            M[f"psx{stem}Own{st}Range"] = rng(row["own"]["capture"])
            M[f"psx{stem}Own{st}Time"] = rng(row["own"]["time_median"], fmt=fpct)
            if row["nine_site"]["capture"]:
                # the value beside a set is the reference of the gain (the same seed, or the mean of the benchmarked seeds),
                # so that set minus reference equals the gain; the range and the time cover every benchmarked nine-site seed
                M[f"psxNine{stem}{st}"] = f1(row["counterpart"]["capture_mean"])
                M[f"psxNine{stem}{st}Range"] = rng(list(row["nine_site"]["capture"].values()))
                M[f"psxNine{stem}{st}Time"] = rng(list(row["nine_site"]["time_median"].values()), fmt=fpct)
            G = row.get("gain_own")
            if G and G["lo"] is not None:
                M[f"psxGain{stem}{st}"] = signed(G["mean"])
                M[f"psxGain{stem}{st}CI"] = f"{signed(G['lo'])} to {signed(G['hi'])}"
                M[f"psxGain{stem}{st}Verdict"] = verdict(G)
            # 23 Nov 2026 (ninth review): per-seed paired differences on the same episodes and the largest exact McNemar p
            # over the seeds, so that a wide t interval over three seeds can be read against the seed-by-seed result
            PE = E.get("paired_episodes") or {}
            per = [PE[sd][g] for sd in PE if g in PE[sd]]
            if per:
                M[f"psxSeedGain{stem}{st}Min"] = signed(min(x["difference_points"] for x in per))
                M[f"psxSeedGain{stem}{st}Max"] = signed(max(x["difference_points"] for x in per))
                M[f"psxSeedGain{stem}{st}N"] = WORDS[len(per)]
                pmax = max(x["mcnemar_p"] for x in per)
                mant, ex = f"{pmax:.0e}".split("e")
                M[f"psxSeedGain{stem}{st}PMax"] = f"${mant}\\times10^{{{int(ex)}}}$" if pmax < 1e-3 else f"{pmax:.3f}"
                F[f"psxSeedGain{stem}{st}AllPositiveSig"] = all(x["difference_points"] > 0 and x["mcnemar_p"] < 0.05 for x in per)
            W = row["gain_over_random_walk"]
            if W["lo"] is not None:
                M[f"psxWalkGain{stem}{st}"] = signed(W["mean"])
                M[f"psxWalkGain{stem}{st}CI"] = f"{signed(W['lo'])} to {signed(W['hi'])}"
                M[f"psxWalkGain{stem}{st}Verdict"] = verdict(W)
            U = row.get("gain_own_unpaired")
            if U and U["lo"] is not None:
                M[f"psxWelch{stem}{st}"] = signed(U["diff"])
                M[f"psxWelch{stem}{st}CI"] = f"{signed(U['lo'])} to {signed(U['hi'])}"
        gains = {g: E["group"][g]["gain_own"]["mean"] for g in R.GROUPS if E["group"][g].get("gain_own")}
        if gains:
            M[f"psxGain{stem}LargestGroup"] = prose[max(gains, key=gains.get)]
        row = E["group"]["all"]
        if row["classifier"]["capture"]:
            M[f"psx{stem}RoutedAll"] = f1(row["classifier"]["capture_mean"])
            M[f"psx{stem}RoutedAllRange"] = rng(row["classifier"]["capture"])
    for g, st in GROUP_STEM.items():
        FD = D["family_difference"]["group"].get(g)
        if FD and FD["lo"] is not None:
            M[f"psxFamilyDiff{st}"] = signed(FD["mean"])
            M[f"psxFamilyDiff{st}CI"] = f"{signed(FD['lo'])} to {signed(FD['hi'])}"
            M[f"psxFamilyDiff{st}Verdict"] = verdict(FD)
    for other, ost in (("three", "Three"), ("fourb", "FourB")):
        for g, st in GROUP_STEM.items():
            FD = D.get("family_difference_foura", {}).get(other, {}).get("group", {}).get(g)
            if FD and FD["lo"] is not None:
                M[f"psxFourAMinus{ost}{st}"] = signed(FD["mean"])
                M[f"psxFourAMinus{ost}{st}CI"] = f"{signed(FD['lo'])} to {signed(FD['hi'])}"
                M[f"psxFourAMinus{ost}{st}Verdict"] = verdict(FD)
    E3, E4 = D["family"]["three"], D["family"]["fourb"]
    all_paired = all(len(E["paired_seeds"]) == len(E["seeds"]) for E in (E3, E4))
    F["psxAllPaired"] = all_paired
    T["psxPairingSentences"] = "That policy was benchmarked for every seed of both kinds of suite." if all_paired else (
        f"That policy was benchmarked for {WORDS[len(E3['paired_seeds'])]} of the {WORDS[len(E3['seeds'])]} Stage~3 seeds and "
        f"{WORDS[len(E4['paired_seeds'])]} of the {WORDS[len(E4['seeds'])]} Stage~2B seeds.\n"
        "For a seed without that record, the mean over the benchmarked multi-site policies is the reference.")

    # ---- rows of the table: capture, then time, by site group --------------------------------------------------------------
    label = {"deep": "ATL3, NE Pacific, Indian Ocean", "grand_banks": "Grand Banks",
             "gravel": "Celtic Sea, North-west Australia", "shallow": "North Sea, Persian Gulf, Yellow Sea", "all": "All nine sites"}
    cap_rows, time_rows = [], []
    for g in GROUP_STEM:
        c, t = [label[g]], [label[g]]
        for fam in FAMILIES:
            row = D["family"][fam]["group"][g]
            c.append(f1(row["own"]["capture_mean"]))                 # the seeds are drawn one by one in the figure
            t.append(rng(row["own"]["time_median"], fmt=fpct, sep="--"))
            if row["nine_site"]["capture"]:
                c.append(f1(row["counterpart"]["capture_mean"]))
                G = row.get("gain_own")
                c.append(f"\\begin{{tabular}}{{@{{}}c@{{}}}}{signed(G['mean'])}\\\\\\relax[{signed(G['lo'])}, {signed(G['hi'])}]\\end{{tabular}}" if G and G["lo"] is not None else "--")  # two lines, so the appendix table fits without shrinking
                # 25 Nov 2026: the time of the multi-site policies over the same matched seeds as the capture cells (the
                # "counterpart" entries: the seeds of the domain-specific suites), not over every benchmarked seed
                t += [rng(row["counterpart"]["time_median"], fmt=fpct, sep="--"), ""]
            else:
                c += ["--", "--"]
                t += ["--", ""]
        c.append(f1(crw[g]["capture_pct"]))
        t.append(fpct(crw[g]["time_median"]))
        pre = "\\addlinespace\n" if g == "all" else ""
        cap_rows.append(pre + " & ".join(c) + r" \\")
        time_rows.append(pre + " & ".join(t) + r" \\")
    T["psxCaptureRows"] = "%\n" + "\n".join(cap_rows) + "%\n"
    T["psxTimeRows"] = "%\n" + "\n".join(time_rows) + "%\n"

    # ---- the site classifier --------------------------------------------------------------------------------------------------
    C = D["classifier"]
    M["psxClsKeptOutAccuracy"] = f1(C["kept_out_accuracy_pct"])
    M["psxClsKeptOutN"] = str(C["kept_out_observations"])
    M["psxClsKeptOutCorrect"] = str(C["kept_out_correct"])
    M["psxClsObservations"] = str(C["observations"])
    # 21 Nov 2026 (review 5, item 7): the observations the classifier was fitted on, and the episodes they come from
    M["psxClsFitN"] = str(C["observations"] - C["kept_out_observations"])
    cls_data = HERE / "output" / "benchmark_cur5" / "site_classifier_data.npz"
    if cls_data.exists():
        zc = np.load(cls_data)
        per_site = {int(np.unique(zc["episode"][zc["y"] == j]).size) for j in np.unique(zc["y"])}
        per_ep = {int(v) for v in np.unique(np.unique(np.stack([zc["y"], zc["episode"]]), axis=1, return_counts=True)[1])}
        assert len(zc["y"]) == C["observations"] and int((zc["episode"] % 5 == 0).sum()) == C["kept_out_observations"]
        if len(per_site) == 1 and len(per_ep) == 1:
            M["psxClsEpisodesPerSite"] = str(per_site.pop())
            n_obs = per_ep.pop()
            M["psxClsObsPerEpisode"] = WORDS[n_obs] if n_obs < len(WORDS) else str(n_obs)
            M["psxClsRandomSteps"] = WORDS[n_obs - 1]
    cs = list(C["sets"].values())
    if cs:
        M["psxClsSets"] = WORDS[len(cs)]
        M["psxClsEpisodes"] = str(cs[0]["episodes"])
        M["psxClsMisrouted"] = rng([c["misrouted"] for c in cs], f0)
        M["psxClsMisroutedPct"] = rng([c["misrouted_pct"] for c in cs])
        M["psxClsLost"] = rng([c["captures_lost"] for c in cs], f0)
        M["psxClsGained"] = rng([c["captures_gained"] for c in cs], f0)
        M["psxClsLossPoints"] = rng([-c["difference_points"] for c in cs])
        by = {s: max(c["misrouted_by_site"][s] for c in cs) for s in R.SITES}
        M["psxClsMisSites"] = listing(SITE_PROSE[s] for s in SITE_ORDER if by[s] > 0)
        M["psxClsCleanSites"] = listing(SITE_PROSE[s] for s in SITE_ORDER if by[s] == 0)

    # ---- cost ------------------------------------------------------------------------------------------------------------------
    def mil(v) -> list:
        return [x / 1e6 for x in v]

    for fam, F_ in FAMILIES.items():
        if fam not in D["cost"]["family"]:
            continue
        stem, k = F_["stem"], D["cost"]["family"][fam]
        stage = F_["stage"]
        M[f"psx{stem}SetSteps"] = rng(mil(k["set_steps"]), f0)
        M[f"psx{stem}SetLastSteps"] = rng(mil(k["last_stage_set_steps"]), f0)
        M[f"psx{stem}SetHours"] = rng(k["set_hours"], f0)
        M[f"psxNine{stem}Steps"] = rng(mil(k["nine_site_steps"].values()), f0)
        M[f"psxNine{stem}Hours"] = rng(list(k["nine_site_hours"].values()), f0)
        M[f"psx{stem}StepsRatio"] = rng(k["steps_ratio"])
        M[f"psx{stem}HoursRatio"] = rng(k["hours_ratio"])
        for g, st in GROUP_STEM.items():
            M[f"psx{stem}SiteSteps{st}"] = rng(mil(k["steps_at_one_site"][g]), f0)
            M[f"psx{stem}LastSteps{st}"] = rng(mil(k["last_stage_steps_at_one_site"][g]), f0)
        M[f"psxNine{stem}StepsPerSite"] = rng(mil(k["nine_site_steps_per_site"].values()), f0)
        M[f"psxNine{stem}LastSteps"] = rng(mil(k["nine_site_last_stage_steps"].values()), f0)
        M[f"psxNine{stem}LastStepsPerSite"] = rng(mil(k["nine_site_last_stage_steps_per_site"].values()))
        # 21 Nov 2026 (review 5, item 3): steps of the last stage at one site, a domain-specific policy against the mean share
        # of one site in the last stage of a generalised policy (last-stage steps over nine sites), and the ratio per policy
        own_last = list(k["last_stage_steps_at_one_site"]["all"])
        nine_per = float(np.mean(list(k["nine_site_last_stage_steps_per_site"].values())))
        M[f"psx{stem}LastStepsAll"] = rng(mil(own_last), f0)
        M[f"psx{stem}PerSiteStepsRatio"] = rng([x / nine_per for x in own_last])
        M[f"psx{stem}PerSiteStepsRatioMean"] = f1(float(np.mean(own_last)) / nine_per)
        M[f"psx{stem}Policies"] = str(k["policies"])
        M[f"psx{stem}Budget"] = rng(mil(k["last_stage_budget"]), f0)
        for status, st in (("budget", "AtBudget"), ("plateau", "Plateau"), ("stopped", "Stopped"), ("interim", "Interim")):
            M[f"psx{stem}{st}N"] = str(k["status_when_benchmarked"][status])
            if k["last_stage_steps_by_status"][status]:
                M[f"psx{stem}{st}Steps"] = rng(mil(k["last_stage_steps_by_status"][status]), f0)
        rows = [(status, steps, bud) for status in STATES for steps, bud in zip(k["last_stage_steps_by_status"][status], k["last_stage_budget_by_status"][status])]
        T[f"psx{stem}StateSentences"] = state_sentences(f"domain-specific {stage} policies", stage, rows)
        # the classifier pairs of the family where they are older than the sets of the table: one sentence, else empty
        lag = [r for key, rr in D["cost"]["classifier_pair_policies"].items() if key.startswith(fam + "/") for r in rr]
        T[f"psx{stem}ClsStateSentence"] = (f"The site classifier was tested with {stage} policies saved before the end of training, at {rng([r[1] / 1e6 for r in lag], f0)} million "
                                           f"of {rng([r[2] / 1e6 for r in lag], f0)} million {stage} steps." if lag else "")
    k = D["cost"]["family"].get("three")
    if k:  # Stage 1 at the site is shared by both families
        M["psxStageOneStepsShallow"] = rng(mil(k["stage_one_steps_at_one_site"]["shallow"]), f0)
        M["psxStageOneThresholdShallowN"] = str(k["stage_one_at_threshold"]["shallow"])
        M["psxStageOneRunsShallow"] = str(len(k["stage_one_steps_at_one_site"]["shallow"]))
        other = [g for g in R.GROUPS if g != "shallow"]
        M["psxStageOneThresholdOtherN"] = str(sum(k["stage_one_at_threshold"][g] for g in other))
        M["psxStageOneRunsOther"] = str(sum(len(k["stage_one_steps_at_one_site"][g]) for g in other))
        M["psxStageOneStepsOther"] = rng([x / 1e6 for g in other for x in k["stage_one_steps_at_one_site"][g]], f0)

    # ---- cross-site test ---------------------------------------------------------------------------------------------------------
    X = D["cross"]
    if X["seeds"]:
        n = len(X["seeds"])
        ms = list(X["matrix"].values())
        M["psxCrossSeedPhrase"] = "one training seed" if n == 1 else f"{WORDS[n]} training seeds"
        M["psxCrossCellEpisodes"] = str(100 * n)
        M["psxCrossHalfInterval"] = f0(X["widest_half_interval"])
        M["psxCrossLastSteps"] = rng([v / 1e6 for m in ms for v in m["last_stage_steps"].values()], f0)
        F["psxCrossPoliciesInTable"] = all(m["diagonal_equals_set_in_table"] for m in ms)
        F["psxCrossFinal"] = bool(X["final"])
        T["psxCrossStateSentences"] = state_sentences("Stage~3 policies of the cross-site test", "Stage~3",
                                                      [tuple(m["policy_state"][s]) for m in ms for s in R.SITES])
        Tg, S = X["trained_group"], X["trained_site"]

        def r0(b: dict) -> str:
            return rng([b["min"], b["max"]], f0)

        for g, st in (("deep", "Deep"), ("gravel", "Gravel"), ("shallow", "Shallow")):
            M[f"psxCross{st}HomeRange"] = r0(Tg[g]["home"])
            M[f"psxCross{st}Within"] = f1(Tg[g]["same_group"]["capture_pct"])
            M[f"psxCross{st}WithinRange"] = r0(Tg[g]["same_group"])
            M[f"psxCross{st}Away"] = f1(Tg[g]["other_groups"]["capture_pct"])
            M[f"psxCross{st}AwayRange"] = r0(Tg[g]["other_groups"])
        M["psxCrossDeepAwayCells"] = str(X["deep_policies"]["cells_away"])
        M["psxCrossDeepAwayBelowWalk"] = str(X["deep_policies"]["below"])
        rest = [s for s in R.SITES if s not in R.GROUPS["deep"]]
        M["psxCrossWalkOtherSixRange"] = rng([X["random_walk_by_site"][s]["capture_pct"] for s in rest], f0)
        M["psxCrossWalkRange"] = rng([X["random_walk_by_site"][s]["capture_pct"] for s in R.SITES], f0)
        M["psxCrossBanksHome"] = r0(S["grand_banks"]["home"])
        for h, hs in (("deep", "Deep"), ("gravel", "Gravel"), ("shallow", "Shallow")):
            M[f"psxCrossBanksAt{hs}Range"] = r0(S["grand_banks"]["at_group"][h])
        cell = ms[0]["cells"]
        if n == 1:
            M["psxCrossCelticAtNwAustralia"] = f0(cell["celtic_sea"]["nw_australia"]["capture_pct"])
            M["psxCrossNwAustraliaAtCeltic"] = f0(cell["nw_australia"]["celtic_sea"]["capture_pct"])
        M["psxCrossCelticRestRange"] = rng([cell["celtic_sea"][s]["capture_pct"] for s in R.SITES if s not in ("celtic_sea", "nw_australia")], f0)
        M["psxCrossNwAustraliaAtDeepRange"] = r0(S["nw_australia"]["at_group"]["deep"])
        M["psxCrossNwAustraliaRestRange"] = rng([cell["nw_australia"][s]["capture_pct"] for s in ["grand_banks"] + R.GROUPS["shallow"]], f0)
        M["psxCrossNorthSeaElsewhereRange"] = r0(S["north_sea"]["elsewhere"])
        M["psxCrossNorthSeaHome"] = r0(S["north_sea"]["home"])
        M["psxCrossPersianGulfElsewhereRange"] = r0(S["persian_gulf"]["elsewhere"])
        M["psxCrossPersianGulfHome"] = r0(S["persian_gulf"]["home"])
        M["psxCrossYellowSeaAtDeepRange"] = r0(S["yellow_sea"]["at_group"]["deep"])
        M["psxCrossYellowSeaRestRange"] = rng([cell["yellow_sea"][s]["capture_pct"] for s in rest if s != "yellow_sea"], f0)
        po = X["policies_outside_deep"]
        M["psxCrossOutsideCells"] = str(po["cells_away"])
        M["psxCrossOutsideAboveWalk"] = WORDS[po["above"]] if po["above"] < len(WORDS) else str(po["above"])
        M["psxCrossOutsideBelowWalk"] = str(po["below"])
        # 21 Nov 2026 (review 5, item 8): the same 48 cells by the capture rates alone (mean over the seeds of the test),
        # without the interval criterion
        raw = [(float(np.mean([m["cells"][tr][te]["capture_pct"] for m in ms])), X["random_walk_by_site"][te]["capture_pct"])
               for tr in rest for te in R.SITES if te != tr]
        assert len(raw) == po["cells_away"]

        def count_word(q: int) -> str:
            return WORDS[q] if q < len(WORDS) else str(q)

        M["psxCrossOutsideRawAbove"] = count_word(sum(a > b for a, b in raw))
        M["psxCrossOutsideRawEqual"] = count_word(sum(a == b for a, b in raw))
        M["psxCrossOutsideRawBelow"] = str(sum(a < b for a, b in raw))
        M["psxCrossOutsideWithinWalk"] = str(po["cells_away"] - po["above"] - po["below"])
        # 21 Nov 2026 (referee): the paired test of every cell against the random walk on the same episodes (exact McNemar,
        # Holm within a family; see X["paired_walk"]). Family stems: Outside (48 cells), DeepAway (18), OffDiagonal (72).
        # <stem>Paired{Above,Below,NotResolved}{Holm,Uncorr}: counts of cells; <stem>PairedAbovePairs{Holm,Uncorr}: the
        # cells resolved above the walk as a phrase ("the Grand Banks policy at the Celtic Sea"), empty if none; flags
        # psx<stem>PairedAnyAbove{Holm,Uncorr}. Counts below 13 are words (no sentence may begin with one).
        PW = X["paired_walk"]
        assert PW["outside"]["raw"] == {"above": sum(a > b for a, b in raw), "equal": sum(a == b for a, b in raw),
                                        "below": sum(a < b for a, b in raw)} or n > 1
        assert PW["outside"]["wilson"] == {"above": po["above"], "below": po["below"]}
        assert PW["deep_at_shelf"]["wilson"]["below"] == X["deep_policies"]["below"]

        def pair_phrase(pairs: list) -> str:
            """Cells as a phrase grouped by test site: "the Grand Banks and Celtic Sea policies at North-west Australia"."""
            order = {s: j for j, s in enumerate(SITE_ORDER)}
            pp = sorted(dict.fromkeys(tuple(p.split(">")) for p in pairs), key=lambda p: (order[p[1]], order[p[0]]))
            by_test = {}
            for a, b in pp:
                by_test.setdefault(b, []).append(R.SITE_NAMES[a])
            return listing([f"the {listing(tr)} polic{'ies' if len(tr) > 1 else 'y'} at {SITE_PROSE[b]}"
                            for b, tr in by_test.items()]) if pp else ""

        for fk, stem in (("outside", "Outside"), ("deep_at_shelf", "DeepAway"), ("off_diagonal", "OffDiagonal")):
            fm = PW[fk]
            M[f"psxCross{stem}PairedTests"] = count_word(fm["tests"])
            for name, tag in (("holm", "Holm"), ("uncorrected", "Uncorr")):
                M[f"psxCross{stem}PairedAbove{tag}"] = count_word(fm[name]["above"])
                M[f"psxCross{stem}PairedBelow{tag}"] = count_word(fm[name]["below"])
                M[f"psxCross{stem}PairedNotResolved{tag}"] = count_word(fm[name]["not_resolved"])
                T[f"psxCross{stem}PairedAbovePairs{tag}"] = pair_phrase(fm[name]["above_pairs"])
                F[f"psxCross{stem}PairedAnyAbove{tag}"] = bool(fm[name]["above"])
                F[f"psxCross{stem}PairedAllBelow{tag}"] = fm[name]["below"] == fm["tests"]
        M["psxCrossOffDiagonalCells"] = str(PW["off_diagonal"]["cells"])
        M["psxCrossDeepAwayRawBelow"] = count_word(PW["deep_at_shelf"]["raw"]["below"])
        M["psxCrossDeepAwayRawAbove"] = count_word(PW["deep_at_shelf"]["raw"]["above"])
        M["psxCrossDeepAwayRawEqual"] = count_word(PW["deep_at_shelf"]["raw"]["equal"])
        M["psxCrossPairedAlpha"] = f"{ALPHA:.2f}"
        # the cells between two deep-water sites appear only in the family of all off-diagonal cells
        dw = [f"{a}>{b}" for a in R.GROUPS["deep"] for b in R.GROUPS["deep"] if a != b]
        up_c = PW["off_diagonal"]["holm"]["above_pairs"]
        M["psxCrossDeepWithinCells"] = count_word(len(dw) * n)
        M["psxCrossDeepWithinPairedAboveHolm"] = count_word(sum(p in dw for p in up_c))
        F["psxCrossOffDiagonalPairedAboveHolmOnlyDeep"] = bool(up_c) and all(p in dw for p in up_c)
        # the policies trained outside deep water whose interval lies below that of the random walk at every deep-water site
        F["psxCrossLowAtDeep"] = "below_at_deep_block" in po
        if "below_at_deep_block" in po:
            M["psxCrossLowAtDeepRange"] = r0(po["below_at_deep_block"])
            M["psxCrossLowAtDeepMin"], M["psxCrossLowAtDeepMax"] = f0(po["below_at_deep_block"]["min"]), f0(po["below_at_deep_block"]["max"])
            names = [R.SITE_NAMES[x] for x in SITE_ORDER if x in po["below_at_all_deep_sites"]]
            M["psxCrossLowAtDeepSites"] = listing(names)
            M["psxCrossLowAtDeepN"] = WORDS[len(names)]

    # ---- Stage 1 at each site alone (the table of sections_new/res_sitespecific_stage1.tex) -------------------------------------
    S1 = D["stage_one"]
    name = {"atl3": "ATL3", "ne_pacific": "NE Pacific", "indian_ocean": "Indian Ocean", "grand_banks": "Grand Banks",
            "celtic_sea": "Celtic Sea", "nw_australia": "North-west Australia", "north_sea": "North Sea", "yellow_sea": "Yellow Sea",
            "persian_gulf": "Persian Gulf"}

    def cells_of(runs: list) -> str:
        return " / ".join(f0(r["steps"] / 1e6) if r["at_threshold"] else f"\\textit{{{f0(r['success_last_ten'])}}}" for r in runs) or "--"

    rows, prev_group = [], None
    for s in SITE_ORDER:
        pre = "\\addlinespace\n" if prev_group not in (None, SITE_GROUP[s]) else ""
        prev_group = SITE_GROUP[s]
        rows.append(pre + f"{name[s]} & {cells_of(S1[s]['site_depth'])} & {cells_of(S1[s]['homogeneous'])}" + r" \\")
    T["psxStageOneRows"] = "%\n" + "\n".join(rows) + "%\n"

    def runs_of(sites, start=None) -> list:
        return [r for s in sites for k, v in S1[s].items() if start in (None, k) for r in v]

    def steps_of(sites, start=None) -> list:
        return [r["steps"] / 1e6 for r in runs_of(sites, start) if r["at_threshold"]]

    for st, sites in (("Deep", R.GROUPS["deep"]), ("Banks", ["grand_banks"]), ("Celtic", ["celtic_sea"]), ("NwAustralia", ["nw_australia"]),
                      ("Shallow", R.GROUPS["shallow"])):
        rr = runs_of(sites)
        M[f"psxOne{st}Runs"] = str(len(rr))
        M[f"psxOne{st}AtThreshold"] = str(sum(r["at_threshold"] for r in rr))
        if steps_of(sites):
            M[f"psxOne{st}Steps"] = rng(steps_of(sites), f0)
        capped = [r["success_last_ten"] for r in rr if not r["at_threshold"]]
        if capped:
            M[f"psxOne{st}CapSuccess"] = rng(capped, f0)
    for start, stn in (("site_depth", "SiteDepth"), ("homogeneous", "Homogeneous")):
        if steps_of(["celtic_sea"], start):
            M[f"psxOneCelticSteps{stn}"] = rng(steps_of(["celtic_sea"], start), f0)
    allruns = runs_of(R.SITES)
    M["psxOneRuns"] = str(len(allruns))
    M["psxOneAtThreshold"] = str(sum(r["at_threshold"] for r in allruns))

    # ---- runs in the training record (replacement rows of Table tab:runs) -----------------------------------------------------------
    I = D["inventory"]
    stemI = {"site_stage0": "SiteStageZero", "site_stage1": "SiteStageOne", "site_stage3": "SiteStageThree", "site_stage4a": "SiteStageFourA",
             "site_stage4b": "SiteStageFourB", "other_start_stage1": "OtherStartStageOne", "nine_from_site_stage3": "NineFromSiteStageThree",
             "nine_from_site_stage4a": "NineFromSiteStageFourA", "nine_from_site_stage4b": "NineFromSiteStageFourB"}
    for fam, st in stemI.items():
        M[f"psxRuns{st}"] = str(I[fam]["started"])
        M[f"psxRuns{st}Planned"] = str(I[fam]["planned"])
    nine_c = sum(I[f]["started"] for f in ("nine_stage0", "nine_stage1", "nine_stage2", "nine_stage3", "nine_stage4a", "nine_stage4b"))
    abl = sum(I[f]["started"] for f in ("stage1d", "stage2d", "stage3d", "stage3_from_2d"))
    # 25 Nov 2026: the domain-specific Stage 4 range-dependent runs (site_stage4a) are on the benchmark (family "foura")
    not_bench = sum(I[f]["started"] for f in ("nine_from_site_stage3", "nine_from_site_stage4a", "nine_from_site_stage4b"))
    M["psxRunsNineCurriculum"], M["psxRunsAblations"] = str(nine_c), str(abl)
    M["psxRunsFromStageOneD"] = str(I["stage2_from_1d"]["started"] + I["stage3_from_1d"]["started"])
    M["psxRunsDuplicated"] = str(len(D["duplicates"]))
    M["psxRunsSiteStageZeroOne"] = str(I["site_stage0"]["started"] + I["site_stage1"]["started"])
    M["psxRunsNineFromSite"] = str(sum(I[f]["started"] for f in ("nine_from_site_stage3", "nine_from_site_stage4a", "nine_from_site_stage4b")))
    M["psxRunsNotOnBenchmark"] = str(not_bench)
    M["psxRunsTied"] = str(I["total"]["started"] - not_bench)
    M["psxRunsTotal"], M["psxRunsPlanned"], M["psxRunsEvaluated"] = str(I["total"]["started"]), str(I["total"]["planned"]), str(I["total"]["evaluated"])
    M["psxRunsSiteStageFourAEvaluated"] = str(I["site_stage4a"]["evaluated"])

    lines = ["% Generated by experiments/paper_c/paper_sitespec.py; do not edit by hand.",
             "% One policy per site against one policy for nine sites: held-out benchmark, site classifier, cost, cross-site test,",
             "% Stage 1 at each site, runs in the training record.",
             "% Capture rates in per cent; gains in percentage points with a 95 % t interval over the seeds; steps in millions;",
             "% hours as recorded (a lower bound); time as the median oracle time percentage (100 times the time to capture over the direct transit, %), failures at the limit.",
             "% Flags: ...Final = every seed of the family uses the record of the final policies; ...AnyFinal = at least one;",
             "% ...Final<Seed> = that seed; ...ClsFinal = the classifier was run with the final sets; ...ClsLagging = the table is",
             "% final and the classifier values are interim; psxCrossPoliciesInTable = the cross-site policies are those of the table;",
             "% psxCrossFinal = the cross-site records are those of the final policies; psxCrossLowAtDeep = at least one policy trained",
             "% outside deep water has its interval below that of the random walk at every deep-water site (psxCrossLowAtDeep... macros)."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(M.items())]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(T.items())]
    lines += [f"\\newif\\if{k}\\{k}{'true' if v else 'false'}" for k, v in sorted(F.items())]
    tmp = OUT_TEX.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT_TEX)
    print("wrote", OUT_TEX, f"({len(M) + len(T)} macros, {len(F)} flags)")


def report(D: dict) -> None:
    nan = float("nan")
    print("\nRecords in use:", {f"{fam}/{s}": ("final" if f else "interim") for fam in FAMILIES for s, f in D["state"][fam]["own_final"].items()},
          "| classifier pairs:", {f"{fam}/{s}": ("final" if f else "interim") for fam in FAMILIES for s, f in D["state"][fam]["classifier_pair_final"].items()})
    print("\nCapture rate with the site given, mean of the seeds (range); nine-site counterpart; gain [95 % t interval]")
    for fam in FAMILIES:
        E = D["family"][fam]
        print(f" {fam}: seeds {E['seeds']}, nine-site {E['nine_site_arm']} seeds {E['nine_site_seeds']} (final: {E['nine_site_final']}), paired {E['paired_seeds']}")
        for g in GROUPS:
            r = E["group"][g]
            G = r.get("gain_own") or {"mean": nan, "lo": nan, "hi": nan}
            W = r.get("gain_own_unpaired") or {"diff": nan, "lo": nan, "hi": nan}
            nt = list(r["nine_site"]["time_median"].values()) or [nan]
            lo, hi = (nan, nan) if G["lo"] is None else (G["lo"], G["hi"])
            wlo, whi = (nan, nan) if W["lo"] is None else (W["lo"], W["hi"])
            print(f"   {g:12s} {r['own']['capture_mean']:5.1f} ({min(r['own']['capture']):.1f}-{max(r['own']['capture']):.1f})  "
                  f"nine {nan if r['nine_site']['capture_mean'] is None else r['nine_site']['capture_mean']:5.1f}  "
                  f"gain {G['mean']:+5.1f} [{lo:+.1f}, {hi:+.1f}]  unpaired {W['diff']:+.1f} [{wlo:+.1f}, {whi:+.1f}]  "
                  f"time {min(r['own']['time_median']):.2f}-{max(r['own']['time_median']):.2f} vs {min(nt):.2f}-{max(nt):.2f}")
    print("\nClassifier:", {k: (v["misrouted"], v["captures_lost"], v["captures_gained"], "final" if v["final"] else "interim") for k, v in D["classifier"]["sets"].items()},
          f"kept-out accuracy {D['classifier']['kept_out_accuracy_pct']:.1f} % of {D['classifier']['kept_out_observations']}")
    print("\nCost (steps in millions; recorded hours by the time rule of paper_budget.py, a lower bound):")
    for fam, k in D["cost"]["family"].items():
        print(f" {fam}: set steps {[round(v / 1e6) for v in k['set_steps']]}, hours {[round(v) for v in k['set_hours']]}; nine-site steps "
              f"{ {s: round(v / 1e6) for s, v in k['nine_site_steps'].items()} }, hours { {s: round(v) for s, v in k['nine_site_hours'].items()} }; "
              f"ratio steps {[round(v, 2) for v in k['steps_ratio']]}, hours {[round(v, 2) for v in k['hours_ratio']]}; "
              f"state when benchmarked {k['status_when_benchmarked']}")
    for kk, v in D["cost"].get("budget_json_check", {}).items():
        print(f"   paper_budget.json, nine-site {kk}: here {v['here']:.2f} h, there {v['paper_budget']:.2f} h, difference {v['difference']:+.2f} h")
    if D["cross"]["seeds"]:
        print("\nCross-site test, seeds", D["cross"]["seeds"])
        for s, m in D["cross"]["matrix"].items():
            for tr in SITE_ORDER:
                print("  ", tr.ljust(13), " ".join(f"{m['cells'][tr][te]['capture_pct']:4.0f}" for te in SITE_ORDER))
        for g, b in D["cross"]["trained_group"].items():
            print(f"   trained at {g:12s} home {b['home']['capture_pct']:.1f}  within "
                  f"{b['same_group']['capture_pct'] if 'same_group' in b else nan:.1f}  other groups {b['other_groups']['capture_pct']:.1f} "
                  f"({b['other_groups']['min']:.0f}-{b['other_groups']['max']:.0f})")
        print("   against the random walk on the same episodes, exact McNemar (above / below / not resolved at p < 0.05):")
        for fk, fm in D["cross"]["paired_walk"].items():
            if isinstance(fm, dict):
                h, u, w, r = fm["holm"], fm["uncorrected"], fm["wilson"], fm["raw"]
                print(f"     {fk:14s} {fm['tests']:2d} tests  Holm {h['above']}/{h['below']}/{h['not_resolved']}  "
                      f"uncorrected {u['above']}/{u['below']}/{u['not_resolved']}  Wilson intervals {w['above']}/{w['below']}  "
                      f"raw higher/equal/lower {r['above']}/{r['equal']}/{r['below']}  above (Holm) {h['above_pairs'] or 'none'}")
    inv = D["inventory"]
    print("\nRuns in the training record (planned / started / with an evaluation):",
          {k: (v["planned"], v["started"], v["evaluated"]) for k, v in inv.items() if v["planned"] != v["started"] or k == "total"})
    print(f"\nRuns with copies on two nodes ({len(D['duplicates'])}); the run of record and the rule that chose it:")
    for d in D["duplicates"]:
        print(f"   {d['experiment']} seed {d['seed']} stage {d['stage_index']}: {d['chosen']}  [{d['rule'].split(':')[0]}]" + ("" if d["settled"] else "  NOT SETTLED"))
        for c in d["copies"]:
            print(f"        {c}")
    print("\nStatements made in words by the text files (numbers, directions and intervals of the gains come through macros):")
    for c in D["text_checks"]:
        print(f"  [{'ok' if c['holds'] else 'FAILS: REVISE THE TEXT'}] {c['statement']}" + (f" ({c['detail']})" if c["detail"] else ""))


if __name__ == "__main__":
    raise SystemExit(main())
