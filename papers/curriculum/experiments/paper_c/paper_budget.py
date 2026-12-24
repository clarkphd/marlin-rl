#!/usr/bin/env python3
"""Step budgets, stopping, compute and the curriculum comparisons of Paper C, from the training record.

Revision of 20 Nov 2026. No budget was derived; each is stated with its recorded origin, every stage after Stage 1
is trained for a fixed budget, and every comparison is given at 25, 50, 75 and 100 % of the budget. This script
replaces the plateau labels of cur5_cap_analysis.py (not edited).

Reads   <RECORD>/<node>/results_cur5/<experiment>/seed_<s>/stage_*/eval_history.csv and
        rollout_history.csv, the configurations as run (cur5_*.json) and, for the origins, build_cur5_configs.py,
        CHANGES_2026-11-01.md, PLAN_revised_programme_2026-11-03.md and the MARLIN study manuscript.
Writes  output/paper_budget.json and <manuscript>/numbers_paper_budget.tex (macros, prefix pg). Calls nothing else.
Run     python3 paper_budget.py          (no arguments)

The JSON holds, besides the numbers behind every macro: the grid series of every seed and the mean curves (read by
figures/fig_paper_budget.py), the file and line of every recorded statement on a budget ("origins"), the end state of
every run in the record ("stop_survey", with the last stages at one site by stage kind and stopping rule carried),
the nine-site runs stopped by that rule and re-opened ("reopened"), the runs without Stage 0 ("no_stage0") and
"text_assumptions": the statements typed in sections_new/{meth_budget,meth_compute,res_curriculum}.tex that are not
macros, each tested against the record. A line "TEXT ASSUMPTION NO LONGER HOLDS" on the console means the text must
be changed by hand.

Rules applied to an evaluation history (stated here once; the JSON repeats them under "rules"):

  copies      A run may exist on several nodes. Copies last written before the restart of 10 Nov 2026 10:40 UTC are
              from the retired environment and are skipped; of the rest the longest history is taken (greatest stage
              step, then most rows).
  lineage     Rows are read in file order. A row whose wall time or stage step is lower than that of the row before
              starts a new process (a resume from a checkpoint at step c; the first row is a re-evaluation at
              c + n_envs). Rows of earlier processes beyond c belong to a discarded branch and are dropped.
  grid        The evaluations used are those on the evaluation grid of the stage (stage step a multiple of the
              evaluation interval), the last row per stage step. Off-grid rows are the re-evaluation at a resume and
              the closing evaluation of a process within one policy update of the budget; both re-evaluate a policy
              already on the grid. A sensitivity value with the closing evaluation included is in the JSON.
  level       Training success at a fraction f of the budget B is the mean of the last WINDOW = 4 grid evaluations at
              or before f B (400 episodes, two from each of the two evaluation sets), for a run that reached f B.
  difference  The two arms of one seed are evaluated on the same two episode sets, so arms are compared by the
              per-seed difference: mean over seeds with a 95 % t interval (n - 1 degrees of freedom). A Welch
              interval is in the JSON beside it.
  time        wall_time_s restarts at every process. Elapsed time is summed over the intervals between consecutive
              rows of one process (from zero at the start of the process), along the lineage; it includes the
              evaluations. An interval cut by the checkpoint of a later resume counts in proportion to its steps.
              No rate is assumed anywhere. Speed is steps over that elapsed time.
  episodes    rollout_history.csv gives the mean length of the last 100 training episodes about every 30 s; the
              number of episodes in a budget is the sum of steps over that length (an estimate; the lower bound from
              the episode limit is beside it in the JSON).
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import csv
import glob
import json
import os
import math
import re
import statistics as S
from datetime import datetime, timezone
from pathlib import Path

from paper_records import LIMIT  # steps of an episode at the battery limit (shared with the benchmark analyses)

HERE = Path(__file__).resolve().parent
# The training record as frozen for the paper (copy made 20 Nov 2026 about 11:25 UTC of the sync of 10:42 UTC); the
# the record frozen on 22 Nov 2026 (paths.RECORD; override with MARLIN_RECORD_ROOT)
T7 = paths.RECORD
CFG = paths.SIM / "experiments/paper_b/configs"
PAPER = paths.PAPER
PAPER_A = paths.REFERENCE.parent / "PaperA_JOE" / "main.tex"   # not in the release: that statement is left unmatched
OUT_JSON = HERE / "output" / "paper_budget.json"
OUT_TEX = PAPER / "numbers_paper_budget.tex"

SEEDS = [42, 43, 44, 45, 46]
FRACTIONS = {"Quarter": 0.25, "Half": 0.50, "ThreeQ": 0.75, "Full": 1.00}
WINDOW = 4                       # evaluations per level: two from each evaluation set
WINDOW_SENSITIVITY = [2, 6, 10]  # other window lengths, reported in the JSON only
EXT_BASE_EVALS = 20              # Stage 4b: evaluations before the budget that give the level at the budget (a fifth of it)
EXT_MIN_FURTHER = 100e6          # Stage 4b: a seed counts as a test of the budget from this many further steps
RESTART = datetime(2026, 11, 10, 10, 40, tzinfo=timezone.utc).timestamp()
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

# arm: experiment folder, stage folder pattern, configuration file, name in the paper
ARMS = {
    "S0":    dict(exp="cur5_s0s1",  pat="stage_0_*", cfg="cur5_s0s1",  name="Stage 0"),
    "S1":    dict(exp="cur5_s0s1",  pat="stage_1_*", cfg="cur5_s0s1",  name="Stage 1"),
    "S1d":   dict(exp="cur5_s1d",   pat="stage_0_*", cfg="cur5_s1d",   name="Stage 1d"),
    "S2":    dict(exp="cur5_s2",    pat="stage_2_*", cfg="cur5_s2",    name="Stage 2"),
    "S2d":   dict(exp="cur5_s2d",   pat="stage_0_*", cfg="cur5_s2d",   name="Stage 2d"),
    "S3":    dict(exp="cur5_s3",    pat="stage_3_*", cfg="cur5_s3",    name="Stage 3"),
    "S3f2d": dict(exp="cur5_s3f2d", pat="stage_1_*", cfg="cur5_s3f2d", name="Stage 3 (from Stage 2d)"),
    "S3d":   dict(exp="cur5_s3d",   pat="stage_0_*", cfg="cur5_s3d",   name="Stage 3d"),
    "S4a":   dict(exp="cur5_s4a",   pat="stage_4_*", cfg="cur5_s4a",   name="Stage 4a"),
    "S4b":   dict(exp="cur5_s4b",   pat="stage_3_*", cfg="cur5_s4b",   name="Stage 4b"),
}
# The curriculum without Stage 0 (build_cur5_configs.py, 11 Nov 2026): Stage 2 from the Stage 1d policy and Stage 3 from
# that Stage 2, seeds 42 to 44, with the update settings of Stage 2 and Stage 3. Each is compared with the stage of the
# curriculum ("ref") on the same seeds. The direct test of whether Stage 0 matters to nine-site training.
NO_STAGE0 = {
    "S2n": dict(exp="cur5_s2f1d", pat="stage_1_*", cfg="cur5_s2f1d", name="Stage 2 without Stage 0", ref="S2", rand="S2d"),
    "S3n": dict(exp="cur5_s3f1d", pat="stage_2_*", cfg="cur5_s3f1d", name="Stage 3 without Stage 0", ref="S3", rand="S3d"),
}
# last stages trained at one site (site-specific curricula): experiment family -> stage kind
ONE_SITE_LAST = {"cur5_s3x0": "Three", "cur5_s4ax0": "FourA", "cur5_s4bx0": "FourB"}
SITE_SLUGS = "atl3|celtic_sea|grand_banks|indian_ocean|ne_pacific|north_sea|nw_australia|persian_gulf|yellow_sea"


# ----------------------------------------------------------------------------------------------- small statistics
def tci(xs: list[float]) -> dict | None:
    """Mean with a 95 % t interval over the values (None for fewer than two)."""
    xs = [float(x) for x in xs]
    if len(xs) < 2:
        return None
    m, sd = S.mean(xs), S.stdev(xs)
    h = T975[len(xs) - 1] * sd / math.sqrt(len(xs))
    return {"n": len(xs), "mean": m, "sd": sd, "half_width": h, "lo": m - h, "hi": m + h, "values": xs}


def welch(a: list[float], b: list[float]) -> dict | None:
    """Difference of means a - b with the Welch 95 % interval (t quantile by linear interpolation in 1/df)."""
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = S.variance(a) / len(a), S.variance(b) / len(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return {"mean": S.mean(a) - S.mean(b), "half_width": 0.0, "df": float("inf")}
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    lo, hi = max(1, min(9, math.floor(df))), max(1, min(9, math.ceil(df)))
    t = T975[lo] if lo == hi else T975[lo] + (T975[hi] - T975[lo]) * (1 / df - 1 / lo) / (1 / hi - 1 / lo)
    d = S.mean(a) - S.mean(b)
    return {"mean": d, "half_width": t * se, "lo": d - t * se, "hi": d + t * se, "df": df}


# ----------------------------------------------------------------------------------------------- configurations
def stage_config(arm: str) -> dict:
    """Budget, evaluation interval and rollout size of the arm, from the configuration as run (stage index of the folder)."""
    cfg = json.loads((CFG / f"{ARMS[arm]['cfg']}.json").read_text())
    stages = cfg["curriculum"]["stages"]
    idx = int(ARMS[arm]["pat"].split("_")[1])
    st = stages[idx]
    hp = cfg["hyperparams"]
    n_envs = int(st.get("n_envs") or cfg["n_envs"])
    n_steps = int(st.get("ppo_n_steps") or hp["ppo_n_steps"])
    return {"stage_name": st["name"], "timesteps": int(st["timesteps"]), "eval_freq": int(st["eval_freq"]), "n_envs": n_envs,
            "n_steps": n_steps, "rollout": n_envs * n_steps, "n_eval_episodes": int(st["n_eval_episodes"]),
            "early_stop": bool(st.get("early_stop")), "plateau_patience": st.get("plateau_patience", "absent"),
            "success_threshold": st["success_threshold"], "required_consecutive": st["required_consecutive"]}


def builder_constants() -> dict:
    txt = (CFG / "build_cur5_configs.py").read_text()
    m = re.search(r"^RI_CAP, RD_CAP = ([\d_]+), ([\d_]+)", txt, flags=re.M)
    out = {"RI_CAP": int(m.group(1).replace("_", "")), "RD_CAP": int(m.group(2).replace("_", ""))}
    for k in ("NO_CAP", "S2_CAP", "S1X_CAP"):
        out[k] = int(re.search(rf"^{k} = ([\d_]+)", txt, flags=re.M).group(1).replace("_", ""))
    return out


def wilson_captures(threshold: float, n: int) -> int:
    """Smallest capture count of n whose 95 % Wilson score lower bound reaches the threshold."""
    z = 1.959963984540054
    for k in range(n + 1):
        p = k / n
        lcb = (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
        if lcb >= threshold:
            return k
    return n


# ----------------------------------------------------------------------------------------------- records
def read_eval(path: str) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append({"wall": float(r["wall_time_s"]), "gstep": int(r["global_step"]), "step": int(r["stage_step"]),
                     "sr": 100.0 * float(r["success_rate"]), "promoted": r["promoted"] == "True", "set": r["gate_set"],
                     "eval_seed": int(r["eval_seed"]), "plateau": r.get("plateau_reached") == "True"})
    return rows


def pick(arm: str, seed: int) -> dict | None:
    """The record of the run: stale copies skipped, then the longest history."""
    a = ARMS[arm]
    cands = []
    for f in sorted(glob.glob(str(T7 / "*" / "results_cur5" / a["exp"] / f"seed_{seed}" / a["pat"] / "eval_history.csv"))):
        p = Path(f)
        rows = read_eval(f)
        if rows:
            cands.append({"node": p.relative_to(T7).parts[0], "path": f, "mtime": p.stat().st_mtime, "rows": rows,
                          "last_step": max(r["step"] for r in rows)})
    if not cands:
        return None
    fresh = [c for c in cands if c["mtime"] >= RESTART] or cands
    best = max(fresh, key=lambda c: (c["last_step"], len(c["rows"])))
    best["other_copies"] = [{"node": c["node"], "rows": len(c["rows"]), "last_step": c["last_step"], "stale": c["mtime"] < RESTART}
                            for c in cands if c is not best]
    return best


def lineage(rows: list[dict], n_envs: int) -> dict:
    """Processes, resumes and the rows of the lineage that produced the latest policy; timed intervals along it."""
    segs, cur = [], [rows[0]]
    for a, b in zip(rows, rows[1:]):
        if b["wall"] < a["wall"] or b["step"] < a["step"]:
            segs.append(cur)
            cur = [b]
        else:
            cur.append(b)
    segs.append(cur)
    starts, notes = [0], []
    for sg in segs[1:]:
        first = sg[0]["step"]
        c = first - n_envs
        if c % 500_000:  # not a re-evaluation just after a checkpoint: take the row itself as the start
            notes.append(f"resume row at stage step {first} is not a checkpoint step plus {n_envs}")
            c = first
        starts.append(c)
    # a resume after a stop under the five-evaluation rule: the process before it ended on rows flagged plateau_reached
    plateau_stops = []
    for k in range(1, len(segs)):
        prev = segs[k - 1]
        if prev[-1]["plateau"]:
            stop = max(r["step"] for r in prev)
            plateau_stops.append({"stop_step": stop, "resume_step": starts[k], "repeated_steps": stop - starts[k]})
    kept, intervals = [], []
    for k, sg in enumerate(segs):
        later = starts[k + 1:]
        limit = min(later) if later else math.inf   # rows beyond a later resume point were discarded by that resume
        prev = (starts[k], 0.0)
        for r in sg:
            ok = r["step"] <= limit
            intervals.append({"seg": k, "s0": prev[0], "s1": r["step"], "dt": r["wall"] - prev[1], "lineage": ok, "limit": limit})
            prev = (r["step"], r["wall"])
            if ok:
                kept.append(dict(r, seg=k, resume=(k > 0 and r is sg[0])))
    return {"rows": kept, "intervals": intervals, "n_processes": len(segs), "resume_steps": starts[1:],
            "rows_discarded": len(rows) - len(kept), "notes": notes, "plateau_stops": plateau_stops}


def on_grid(kept: list[dict], eval_freq: int) -> dict[int, float]:
    """Stage step -> success (%), grid evaluations only, the last row per step."""
    g = {}
    for r in kept:
        if r["step"] % eval_freq == 0 and not r["resume"]:
            g[r["step"]] = r["sr"]
    return dict(sorted(g.items()))


def level(grid: dict[int, float], upto: float, n: int = WINDOW, reached: int | None = None) -> float | None:
    """Mean of the last n grid evaluations at or before the step, for a run that reached it."""
    last = reached if reached is not None else (max(grid) if grid else 0)
    if last < upto:
        return None
    v = [sr for st, sr in grid.items() if st <= upto]
    return S.mean(v[-n:]) if len(v) >= n else None


def elapsed(intervals: list[dict], upto: float) -> dict:
    """Seconds and steps along the lineage up to a stage step; seconds spent on branches discarded by a resume.

    An interval cut by the step asked for, or by the checkpoint of a later resume, counts in proportion to its steps
    (the recorded time between two rows, divided by step).
    """
    secs = steps = lost = 0.0
    for i in intervals:
        end = min(i["s1"], i["limit"], upto)
        span = i["s1"] - i["s0"]
        if end >= i["s1"]:
            part = 1.0
        elif span > 0 and end > i["s0"]:
            part = (end - i["s0"]) / span
        else:
            part = 0.0
        if i["s1"] <= i["limit"] or part > 0:
            secs += part * i["dt"]
            steps += part * span
        if i["s1"] > i["limit"]:
            lost += (1 - (part if i["limit"] < upto else 0.0)) * i["dt"] if span > 0 else i["dt"]
    return {"seconds": secs, "steps": steps, "seconds_discarded": lost}


def rollout_stats(path: Path, resume_points: list[int], eval_freq: int, upto: float) -> dict | None:
    """Episodes within the budget (sum of steps over the recorded mean episode length) and the training-only rate.

    rollout_history.csv holds one row about every 30 s: stage step, wall time of the process and the mean length of
    the last 100 training episodes. Rows of a branch discarded by a resume are dropped as in the evaluation history.
    The training-only rate is steps over seconds in the intervals that hold no evaluation step.
    """
    if not path.exists():
        return None
    rows = [(float(r["wall_time_s"]), int(r["stage_step"]), float(r["ep_len_mean"])) for r in csv.DictReader(open(path))]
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
    episodes = steps_tr = secs_tr = 0.0
    longest = 0.0
    for k, sg in enumerate(segs):
        later = starts[k:]
        limit = min(later) if later else math.inf
        for (w0, s0, _), (w1, s1, ln) in zip(sg, sg[1:]):
            if s1 > limit or s1 > upto or s1 <= s0:
                continue
            episodes += (s1 - s0) / ln
            longest = max(longest, ln)
            if s0 // eval_freq == s1 // eval_freq:      # no evaluation between the two rows
                steps_tr += s1 - s0
                secs_tr += w1 - w0
    return {"episodes": episodes, "training_rate": steps_tr / secs_tr if secs_tr else None, "longest_mean_episode": longest,
            "n_processes": len(segs)}


def stop_survey() -> dict:
    """End state of the last stage of every experiment in the record (stage_state.json, newest copy after the restart).

    Used for one statement of the methods: which runs ended under the plateau rule that was in force until 14 Nov 2026
    (stop reason "plateau"), with the training success and steps at which they ended.
    """
    newest: dict = {}
    for f in glob.glob(str(T7 / "*" / "results_cur5" / "cur5_*" / "seed_*" / "stage_*" / "stage_state.json")):
        p = Path(f)
        if p.stat().st_mtime < RESTART:
            continue
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        exp, seed, stage = p.parts[-4], p.parts[-3], p.parts[-2]
        key = (exp, seed, stage)
        if key not in newest or p.stat().st_mtime > newest[key][0]:
            newest[key] = (p.stat().st_mtime, d)
    last_idx: dict = {}
    for exp, seed, stage in newest:
        i = int(stage.split("_")[1])
        last_idx[(exp, seed)] = max(last_idx.get((exp, seed), -1), i)
    families: dict = {}
    plateau = []
    one_site = {k: {"runs": 0, "completed": 0, "rule_carried": 0, "rule_ended": 0, "rule_budget": 0, "no_rule_budget": 0,
                    "part_of_budget": 0, "rule_ended_steps": [], "rule_ended_success": [], "part_steps": []}
                for k in ONE_SITE_LAST.values()}
    for (exp, seed, stage), (_, d) in sorted(newest.items()):
        if int(stage.split("_")[1]) != last_idx[(exp, seed)]:
            continue
        fam = re.sub(rf"_({SITE_SLUGS})$", "", exp)
        done = bool(d.get("completed"))
        reason = d.get("stop_reason") if done else "not completed"
        rule = done and d.get("plateau_patience") is not None      # a stage state written at the end of a run names the rule it carried
        families.setdefault(fam, {}).setdefault(reason, 0)
        families[fam][reason] += 1
        if reason == "plateau":
            plateau.append({"experiment": exp, "seed": seed, "steps": d.get("timesteps_used"), "success": d.get("success_rate")})
        if fam in ONE_SITE_LAST:
            o = one_site[ONE_SITE_LAST[fam]]
            o["runs"] += 1
            if not done:
                o["part_of_budget"] += 1
            else:
                o["completed"] += 1
                o["rule_carried"] += rule
                if reason == "plateau":
                    assert rule, (exp, seed)
                    o["rule_ended"] += 1
                    o["rule_ended_steps"].append(d.get("timesteps_used"))
                    o["rule_ended_success"].append(d.get("success_rate"))
                elif reason == "cap":
                    o["rule_budget" if rule else "no_rule_budget"] += 1
                else:
                    raise AssertionError(("unexpected end of a last stage at one site", exp, seed, reason))
    keys = ("runs", "completed", "rule_carried", "rule_ended", "rule_budget", "no_rule_budget", "part_of_budget")
    total = {k: sum(o[k] for o in one_site.values()) for k in keys}
    return {"by_family": families, "plateau_runs": plateau, "one_site_last_stage": one_site, "one_site_last_stage_total": total,
            "plateau_in_paper_arms": [r for r in plateau if re.sub(rf"_({SITE_SLUGS})$", "", r["experiment"]).replace("cur5_", "")
                                      in ("s0s1", "s1d", "s2", "s2d", "s2f1d", "s3", "s3d", "s3f2d", "s3f1d", "s4a", "s4b")]}


# ----------------------------------------------------------------------------------------------- analysis
def analyse() -> dict:
    const = builder_constants()
    out: dict = {"rules": {"window_evaluations": WINDOW, "fractions": FRACTIONS, "interval": "95 % t interval over seeds",
                           "copies": "copies written before 10 Nov 2026 10:40 UTC skipped, then the longest history",
                           "grid": "evaluations on the stage grid only, last row per stage step",
                           "time": "sum of wall-time differences between consecutive rows of one process along the lineage"},
                 "builder_constants": const, "arms": {}}

    # --- per arm and seed: record, lineage, grid series, threshold, time
    for arm in ARMS:
        sc = stage_config(arm)
        budget = const["RI_CAP"] if arm == "S4b" else sc["timesteps"]   # the Stage 4b file holds NO_CAP since 16 Nov
        rec = {"name": ARMS[arm]["name"], "config": sc, "budget": budget, "seeds": {}}
        if arm == "S4b":
            rec["budget_note"] = (f"configuration holds {sc['timesteps']} (cap removed); the budget of the paper is RI_CAP = {budget}, "
                                  "the value in force until 16 Nov and the step of the saved model_cap files")
        for seed in SEEDS:
            got = pick(arm, seed)
            if got is None:
                continue
            ln = lineage(got["rows"], sc["n_envs"])
            grid = on_grid(ln["rows"], sc["eval_freq"])
            reached = max(r["step"] for r in ln["rows"])
            prom = next((r["step"] for r in ln["rows"] if r["promoted"]), None)
            closing = [r for r in ln["rows"] if budget < r["step"] <= budget + sc["rollout"] and r["step"] % sc["eval_freq"]]
            el = elapsed(ln["intervals"], min(budget, reached) if not sc["early_stop"] else math.inf)
            ro = rollout_stats(Path(got["path"]).with_name("rollout_history.csv"), ln["resume_steps"], sc["eval_freq"],
                               budget if not sc["early_stop"] else math.inf)
            srec = {"node": got["node"], "path": got["path"], "other_copies": got["other_copies"], "rows_in_file": len(got["rows"]),
                    "n_processes": ln["n_processes"], "resume_steps": ln["resume_steps"], "rows_discarded": ln["rows_discarded"],
                    "notes": ln["notes"], "plateau_stops": ln["plateau_stops"], "reached_step": reached, "at_budget": reached >= budget,
                    "threshold_step": prom,
                    "eval_seeds": sorted({r["eval_seed"] for r in ln["rows"]}),
                    "grid_steps": list(grid), "grid_success": list(grid.values()),
                    "closing_evaluation": closing[-1]["sr"] if closing else None,
                    "seconds": el["seconds"], "hours": el["seconds"] / 3600, "steps_timed": el["steps"],
                    "seconds_discarded": el["seconds_discarded"],
                    "rate_elapsed": el["steps"] / el["seconds"] if el["seconds"] else None,
                    "rollout": ro}
            srec["levels"] = {k: level(grid, f * budget, reached=reached) for k, f in FRACTIONS.items()}
            rec["seeds"][seed] = srec
        out["arms"][arm] = rec

    A = out["arms"]

    def lv(arm: str, seed: int, step: float, n: int = WINDOW) -> float | None:
        s = A[arm]["seeds"].get(seed)
        if s is None:
            return None
        return level(dict(zip(s["grid_steps"], s["grid_success"])), step, n, reached=s["reached_step"])

    def compare(a: str, b: str, step: float, n: int = WINDOW) -> dict:
        """Arm a minus arm b at a stage step: levels per seed, mean of each arm, per-seed difference with its interval."""
        pa = {s: lv(a, s, step, n) for s in SEEDS}
        pb = {s: lv(b, s, step, n) for s in SEEDS}
        both = [s for s in SEEDS if pa[s] is not None and pb[s] is not None]
        res = {"step": step, "seeds": both, "a": {s: pa[s] for s in SEEDS}, "b": {s: pb[s] for s in SEEDS},
               "mean_a": S.mean(pa[s] for s in both) if both else None, "mean_b": S.mean(pb[s] for s in both) if both else None,
               "range_a": [min(pa[s] for s in both), max(pa[s] for s in both)] if both else None,
               "range_b": [min(pb[s] for s in both), max(pb[s] for s in both)] if both else None,
               "difference": tci([pa[s] - pb[s] for s in both]) if len(both) >= 2 else None,
               "welch": welch([pa[s] for s in both], [pb[s] for s in both]) if len(both) >= 2 else None,
               "complete": len(both) == len(SEEDS)}
        return res

    def common_step(arms: list[str]) -> int:
        """Largest stage step reached on every seed of every arm, on the coarsest evaluation grid of the arms."""
        low = min(s["reached_step"] for a in arms for s in A[a]["seeds"].values())
        g = max(A[a]["config"]["eval_freq"] for a in arms)
        return int(low // g * g)

    # --- (a) comparisons at fractions of the budget
    comp = {}
    for key, a, b in (("sites", "S2", "S2d"), ("fidelity_random", "S3", "S3d"), ("fidelity_from2d", "S3", "S3f2d"),
                      ("from2d_random", "S3f2d", "S3d")):
        B = A[a]["budget"]
        c = {"a": a, "b": b, "budget": B, "fractions": {k: compare(a, b, f * B) for k, f in FRACTIONS.items()}}
        cs = min(common_step([a, b]), B)
        c["common_step"], c["common_fraction"] = cs, cs / B
        c["common"] = compare(a, b, cs)
        c["window_sensitivity"] = {str(n): {k: (compare(a, b, f * B, n)["difference"] or {}).get("mean")
                                            for k, f in FRACTIONS.items()} for n in WINDOW_SENSITIVITY}
        comp[key] = c
    comp["sites"]["at_marlin_budget"] = compare("S2", "S2d", const["RI_CAP"])
    # one common step for the three range-dependent arms
    cs3 = min(common_step(["S3", "S3d", "S3f2d"]), A["S3"]["budget"])
    comp["fidelity_common_step"] = cs3
    comp["fidelity_common_fraction"] = cs3 / A["S3"]["budget"]
    for key in ("fidelity_random", "fidelity_from2d", "from2d_random"):
        comp[key]["common3"] = compare(comp[key]["a"], comp[key]["b"], cs3)
    # closing-evaluation sensitivity of the level at the budget (grid evaluations plus the closing one, last WINDOW)
    sens = {}
    for arm in ("S2", "S2d", "S3"):
        v = []
        for s in A[arm]["seeds"].values():
            g = [sr for st, sr in zip(s["grid_steps"], s["grid_success"]) if st <= A[arm]["budget"]]
            if s["closing_evaluation"] is not None and s["at_budget"]:
                v.append(S.mean((g + [s["closing_evaluation"]])[-WINDOW:]))
        sens[arm] = S.mean(v) if v else None
    comp["closing_evaluation_sensitivity"] = {"note": "mean level at the budget with the closing evaluation counted", "levels": sens}
    # Stage 3 within the stage: level at the budget minus the first WINDOW evaluations
    first, last = [], []
    for s in A["S3"]["seeds"].values():
        if s["at_budget"]:
            first.append(S.mean(s["grid_success"][:WINDOW]))
            last.append(level(dict(zip(s["grid_steps"], s["grid_success"])), A["S3"]["budget"], reached=s["reached_step"]))
    comp["stage3_within"] = {"first_window": first, "at_budget": last, "change": tci([b - a for a, b in zip(first, last)]),
                             "first_evaluation": [s["grid_success"][0] for s in A["S3"]["seeds"].values()]}
    # Stage 1 against Stage 1d: both end at the threshold, so the comparison is at equal Stage 1 steps
    ef = A["S1"]["config"]["eval_freq"]
    shared = common_step(["S1", "S1d"])
    comp["pretrain"] = {"shared_step": shared, "steps": {}}
    for st in range(ef, shared + 1, ef):
        a = {s: dict(zip(A["S1"]["seeds"][s]["grid_steps"], A["S1"]["seeds"][s]["grid_success"])).get(st) for s in SEEDS}
        b = {s: dict(zip(A["S1d"]["seeds"][s]["grid_steps"], A["S1d"]["seeds"][s]["grid_success"])).get(st) for s in SEEDS}
        both = [s for s in SEEDS if a[s] is not None and b[s] is not None]
        comp["pretrain"]["steps"][str(st)] = {"a": a, "b": b, "mean_a": S.mean(a[s] for s in both), "mean_b": S.mean(b[s] for s in both),
                                              "difference": tci([a[s] - b[s] for s in both]), "complete": len(both) == len(SEEDS)}
    # the mean curve of each arm for the figure: at every grid step that all five seeds reached, the mean over seeds
    # of the level defined above (last WINDOW evaluations at or before the step)
    curves = {}
    for arm in ("S2", "S2d", "S3", "S3f2d", "S3d"):
        ss = A[arm]["seeds"]
        if len(ss) < len(SEEDS):
            continue
        ef, B = A[arm]["config"]["eval_freq"], A[arm]["budget"]
        last = min(min(s["reached_step"] for s in ss.values()) // ef * ef, B)
        steps, mean = [], []
        for st in range(WINDOW * ef, int(last) + 1, ef):
            v = [lv(arm, s, st) for s in SEEDS]
            if all(x is not None for x in v):
                steps.append(st)
                mean.append(S.mean(v))
        curves[arm] = {"steps": steps, "mean": mean}
    comp["mean_curves"] = curves
    out["comparisons"] = comp

    # --- (d) steps to the promotion threshold
    thr = {}
    for arm in ARMS:
        B = A[arm]["budget"]
        steps = {s: r["threshold_step"] for s, r in A[arm]["seeds"].items()}
        within = {s: v for s, v in steps.items() if v is not None and v <= B}
        late = {s: v for s, v in steps.items() if v is not None and v > B}
        thr[arm] = {"by_seed": steps, "within_budget": within, "after_budget": late, "n_seeds": len(steps),
                    "evaluations_within_budget": B // A[arm]["config"]["eval_freq"]}
    s0, s1, s1d = (thr[k]["by_seed"] for k in ("S0", "S1", "S1d"))
    total = {s: s0[s] + s1[s] for s in SEEDS}
    thr["pretrain"] = {"stage0": tci(list(s0.values())), "stage1": tci(list(s1.values())), "stage1_total": tci(list(total.values())),
                       "stage1d": tci(list(s1d.values())),
                       "stage1_minus_stage1d": tci([s1[s] - s1d[s] for s in SEEDS]),
                       "total_minus_stage1d": tci([total[s] - s1d[s] for s in SEEDS]),
                       "hours_stage0_stage1": tci([A["S0"]["seeds"][s]["hours"] + A["S1"]["seeds"][s]["hours"] for s in SEEDS]),
                       "hours_stage1d": tci([A["S1d"]["seeds"][s]["hours"] for s in SEEDS]),
                       "hours_difference": tci([A["S0"]["seeds"][s]["hours"] + A["S1"]["seeds"][s]["hours"] - A["S1d"]["seeds"][s]["hours"]
                                                for s in SEEDS])}
    thr["S2"]["between_marlin_budget_and_budget"] = [s for s, v in thr["S2"]["by_seed"].items() if v is not None and v > const["RI_CAP"]]
    out["threshold"] = thr

    # --- (b) budgets in interpretable units
    ref = thr["pretrain"]["stage1"]            # Stage 1 steps to the threshold at ATL3, five seeds
    bud = {}
    for arm in ARMS:
        B, sc = A[arm]["budget"], A[arm]["config"]
        eps = [s["rollout"]["episodes"] for s in A[arm]["seeds"].values() if s["rollout"] and s["at_budget"] and not sc["early_stop"]]
        longest = max((s["rollout"]["longest_mean_episode"] for s in A[arm]["seeds"].values() if s["rollout"]), default=None)
        bud[arm] = {"steps": B, "policy_updates": math.ceil(B / sc["rollout"]), "steps_per_update": sc["rollout"],
                    "steps_per_site": B / 9 if arm not in ("S0", "S1", "S1d") else B,
                    "episodes_recorded_mean": S.mean(eps) if eps else None, "episodes_recorded_range": [min(eps), max(eps)] if eps else None,
                    "episodes_recorded_seeds": len(eps), "episodes_lower_bound": B / LIMIT,
                    "longest_recorded_mean_episode": longest,
                    "multiple_of_stage1_mean": B / ref["mean"], "multiple_of_stage1_range": [B / max(ref["values"]), B / min(ref["values"])],
                    "ended_at_threshold": sc["early_stop"]}
    out["budgets"] = bud
    out["budgets_note"] = ("episodes_recorded: sum over the rollout record of steps divided by the mean length of the last 100 training "
                           "episodes, seeds at the budget; episodes_lower_bound: budget over the episode limit (paper_records.LIMIT steps); "
                           "policy_updates: budget over n_envs x n_steps, rounded up (the run ends at the first rollout boundary past the budget)")

    # --- (c) Stage 4b beyond the budget
    B = A["S4b"]["budget"]
    ext = {"budget": B, "base_evaluations": EXT_BASE_EVALS, "by_seed": {}}
    for seed, s in A["S4b"]["seeds"].items():
        g = dict(zip(s["grid_steps"], s["grid_success"]))
        before = [v for st, v in g.items() if st <= B][-EXT_BASE_EVALS:]
        after = [v for st, v in g.items() if st > B]
        if len(before) < EXT_BASE_EVALS or not after:
            continue
        ext["by_seed"][seed] = {"further_steps": s["reached_step"] - B, "evaluations_after": len(after), "before": S.mean(before),
                                "after": S.mean(after), "change": S.mean(after) - S.mean(before),
                                "end": S.mean(after[-EXT_BASE_EVALS:]), "change_end": S.mean(after[-EXT_BASE_EVALS:]) - S.mean(before),
                                "test_seed": s["reached_step"] - B >= EXT_MIN_FURTHER}
    test = [v for v in ext["by_seed"].values() if v["test_seed"]]
    ext["test_seeds"] = [s for s, v in ext["by_seed"].items() if v["test_seed"]]
    ext["change_test_seeds"] = tci([v["change"] for v in test])
    ext["change_end_test_seeds"] = tci([v["change_end"] for v in test])
    ext["change_all_seeds"] = tci([v["change"] for v in ext["by_seed"].values()])
    ext["further_steps_test_range"] = [min(v["further_steps"] for v in test), max(v["further_steps"] for v in test)] if test else None
    ext["further_steps_other"] = [v["further_steps"] for v in ext["by_seed"].values() if not v["test_seed"]]
    out["stage4b_extension"] = ext

    # --- (e) recorded compute
    cmp_: dict = {"arms": {}}
    for arm in ARMS:
        ss = A[arm]["seeds"]
        full = {s: r for s, r in ss.items() if r["at_budget"] or A[arm]["config"]["early_stop"]}
        rates = {s: r["rate_elapsed"] for s, r in ss.items() if r["rate_elapsed"]}
        tr = {s: r["rollout"]["training_rate"] for s, r in ss.items() if r["rollout"] and r["rollout"]["training_rate"]}
        cmp_["arms"][arm] = {
            "nodes": {s: r["node"] for s, r in ss.items()},
            "rate_elapsed_by_seed": rates, "rate_elapsed_range": [min(rates.values()), max(rates.values())],
            "rate_training_by_seed": tr, "rate_training_range": [min(tr.values()), max(tr.values())] if tr else None,
            "hours_by_seed": {s: r["hours"] for s, r in ss.items()}, "steps_by_seed": {s: r["steps_timed"] for s, r in ss.items()},
            "seeds_complete": sorted(full), "hours_complete_range": [min(r["hours"] for r in full.values()), max(r["hours"] for r in full.values())] if full else None,
            "hours_complete_mean": S.mean(r["hours"] for r in full.values()) if full else None,
            "hours_discarded_by_seed": {s: r["seconds_discarded"] / 3600 for s, r in ss.items() if r["seconds_discarded"]},
            "evaluation_share_of_time": {s: 1 - (r["steps_timed"] / tr[s]) / r["seconds"] for s, r in ss.items() if s in tr and r["seconds"]},
        }
    # cost of a range-dependent step over a range-independent step, as recorded (seconds per step, same seed)
    ratio = {}
    for key, rd, ri in (("stage3_over_stage2", "S3", "S2"), ("stage4a_over_stage4b", "S4a", "S4b"), ("stage3d_over_stage2d", "S3d", "S2d"),
                        ("stage3from2d_over_stage2d", "S3f2d", "S2d")):
        v = {s: cmp_["arms"][ri]["rate_elapsed_by_seed"][s] / cmp_["arms"][rd]["rate_elapsed_by_seed"][s] for s in SEEDS
             if s in cmp_["arms"][ri]["rate_elapsed_by_seed"] and s in cmp_["arms"][rd]["rate_elapsed_by_seed"]}
        ratio[key] = {"by_seed": v, "range": [min(v.values()), max(v.values())], "mean": S.mean(v.values())}
    allv = [x for r in ratio.values() for x in r["by_seed"].values()]
    ratio["all"] = {"range": [min(allv), max(allv)]}
    cmp_["step_cost_ratio"] = ratio
    # hours along the curriculum to a Stage 3 step, earlier stages included; and the from-random arms at the same step
    cs3 = comp["fidelity_common_step"]

    def hours_to(arm: str, seed: int, step: float) -> float:
        got = pick(arm, seed)
        return elapsed(lineage(got["rows"], A[arm]["config"]["n_envs"])["intervals"], step)["seconds"] / 3600

    chain = {}
    for s in SEEDS:
        hand2 = thr["S2"]["within_budget"].get(s, A["S2"]["budget"])       # Stage 3 starts from the threshold policy or the budget policy
        pre = A["S0"]["seeds"][s]["hours"] + A["S1"]["seeds"][s]["hours"] + hours_to("S2", s, hand2)
        ef3 = A["S3"]["config"]["eval_freq"]
        chain[s] = {"stage2_handover_step": hand2, "hours_before_stage3": pre, "hours_at_first_stage3_evaluation": pre + hours_to("S3", s, ef3),
                    "hours_at_common_step": pre + hours_to("S3", s, cs3), "hours_at_stage3_budget": pre + hours_to("S3", s, A["S3"]["budget"]),
                    "stage3d_hours_at_common_step": hours_to("S3d", s, cs3),
                    "stage3from2d_hours_at_common_step": A["S2d"]["seeds"][s]["hours"] + hours_to("S3f2d", s, cs3)}
    cmp_["chain_hours"] = chain
    # seconds per step of Stage 3d over Stage 3 on the same node (mean rate of the seeds on that node)
    same = {}
    for node in sorted(set(cmp_["arms"]["S3"]["nodes"].values()) & set(cmp_["arms"]["S3d"]["nodes"].values())):
        r3 = [cmp_["arms"]["S3"]["rate_elapsed_by_seed"][s] for s, n in cmp_["arms"]["S3"]["nodes"].items() if n == node]
        rd = [cmp_["arms"]["S3d"]["rate_elapsed_by_seed"][s] for s, n in cmp_["arms"]["S3d"]["nodes"].items() if n == node]
        same[node] = {"stage3_rate": S.mean(r3), "stage3d_rate": S.mean(rd), "ratio": S.mean(r3) / S.mean(rd)}
    cmp_["stage3d_over_stage3_same_node"] = same
    lo3, hi3 = cmp_["arms"]["S3"]["rate_elapsed_range"]
    cmp_["marlin_budget_at_stage3_rate_days"] = [const["RI_CAP"] / hi3 / 86400, const["RI_CAP"] / lo3 / 86400]
    out["compute"] = cmp_

    # steps of the earlier stages as a share of the Stage 2 budget (the comparison at equal Stage 2 steps leaves them out)
    out["prefix_share_of_stage2_budget"] = max(total.values()) / A["S2"]["budget"]

    # the curriculum without Stage 0: Stage 2 from the Stage 1d policy and Stage 3 from that Stage 2, against the stage of
    # the curriculum on the same seeds (reference minus the run without Stage 0, per seed, 95 % t interval)
    nz = {}
    for arm, spec in NO_STAGE0.items():
        ARMS[arm] = spec
        try:
            sc = stage_config(arm)
            ref, B = spec["ref"], sc["timesteps"]
            assert B == A[ref]["budget"] and sc["eval_freq"] == A[ref]["config"]["eval_freq"], arm
            seeds = {}
            for seed in SEEDS:
                got = pick(arm, seed)
                if got is None:
                    continue
                ln = lineage(got["rows"], sc["n_envs"])
                g = on_grid(ln["rows"], sc["eval_freq"])
                reached = max(r["step"] for r in ln["rows"])
                el = elapsed(ln["intervals"], min(B, reached))
                assert sorted({r["eval_seed"] for r in ln["rows"]}) == A[ref]["seeds"][seed]["eval_seeds"], (arm, seed)   # same evaluation sets
                seeds[seed] = {"node": got["node"], "path": got["path"], "reached_step": reached, "at_budget": reached >= B,
                               "threshold_step": next((r["step"] for r in ln["rows"] if r["promoted"]), None),
                               "n_processes": ln["n_processes"], "grid_steps": list(g), "grid_success": list(g.values()),
                               "hours": el["seconds"] / 3600, "rate_elapsed": el["steps"] / el["seconds"]}
            ss = sorted(seeds)

            def at(step: float, arm_seeds=seeds, ss=ss, ref=ref, rand=spec["rand"]) -> dict:
                a = {s: lv(ref, s, step) for s in ss}
                b = {s: level(dict(zip(arm_seeds[s]["grid_steps"], arm_seeds[s]["grid_success"])), step, reached=arm_seeds[s]["reached_step"]) for s in ss}
                r = {s: lv(rand, s, step) for s in ss}       # the same stage from random initialisation, same seeds
                ok = all(a[s] is not None and b[s] is not None for s in ss)
                okr = ok and all(r[s] is not None for s in ss)
                return {"step": step, "complete": ok, "reference": a, "run": b, "random": r, "complete_random": okr,
                        "mean_reference": S.mean(a.values()) if ok else None, "mean_run": S.mean(b.values()) if ok else None,
                        "range_run": [min(b.values()), max(b.values())] if ok else None,
                        "reference_minus_run": tci([a[s] - b[s] for s in ss]) if ok and len(ss) > 1 else None,
                        "run_minus_random": tci([b[s] - r[s] for s in ss]) if okr and len(ss) > 1 else None}

            last = int(min(min(v["reached_step"] for v in seeds.values()), B) // sc["eval_freq"] * sc["eval_freq"])
            steps = list(range(WINDOW * sc["eval_freq"], last + 1, sc["eval_freq"]))
            curve = {"steps": steps, "mean": [at(st)["mean_run"] for st in steps]}
            nz[arm] = {"name": spec["name"], "reference": ref, "budget": B, "seeds": seeds, "n_seeds": len(ss),
                       "fractions": {k: at(f * B) for k, f in FRACTIONS.items()},
                       "common_step": last, "common_fraction": last / B, "common": at(last),
                       "at_fidelity_common": at(comp["fidelity_common_step"]) if ref == "S3" else None,
                       "mean_curve": curve}
        finally:
            del ARMS[arm]
    out["no_stage0"] = nz

    # nine-site runs stopped under the five-evaluation rule and resumed from a checkpoint
    out["reopened"] = [{"arm": arm, "seed": seed, **ps, "stop_share_of_budget": ps["stop_step"] / A[arm]["budget"],
                        "at_budget_now": s["at_budget"]}
                       for arm in A for seed, s in A[arm]["seeds"].items() for ps in s["plateau_stops"]]
    out["stop_survey"] = stop_survey()

    newest = max(Path(s["path"]).stat().st_mtime for a in A.values() for s in a["seeds"].values())
    out["record_newest_file_utc"] = datetime.fromtimestamp(newest, tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")  # JSON only, never in the text
    out["threshold_captures"] = wilson_captures(A["S2"]["config"]["success_threshold"], A["S2"]["config"]["n_eval_episodes"])
    out["plateau_patience_in_configs"] = {arm: A[arm]["config"]["plateau_patience"] for arm in ARMS}
    return out


# ----------------------------------------------------------------------------------------------- macros
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def num(x: float, nd: int = 1) -> str:
    """A number for the text: a negative sign in maths mode, no negative zero."""
    s = f"{abs(x):.{nd}f}"
    if float(s) == 0:
        return s
    return f"$-${s}" if x < 0 else s


def whole(x: float) -> bool:
    return abs(x - round(x)) < 1e-9


def signed(x: float, nd: int = 1) -> str:
    s = f"{abs(x):.{nd}f}"
    return s if float(s) == 0 else (f"$-${s}" if x < 0 else f"$+${s}")


def thousands(x: float) -> str:
    # 22 Nov 2026 (seventh review): one convention for the paper: no separator below 10000, a thin space from 10000
    return f"{int(round(x)):,}".replace(",", "" if abs(int(round(x))) < 10000 else "\\,")


def millions(x: float) -> str:
    v = x / 1e6
    return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


def rng(lo: float, hi: float, nd: int = 0) -> str:
    a, b = f"{lo:.{nd}f}", f"{hi:.{nd}f}"
    return a if a == b else f"{a} to {b}"


def rng_th(lo: float, hi: float) -> str:
    a, b = thousands(lo), thousands(hi)
    return a if a == b else f"{a} to {b}"


def sci(x: int) -> str:
    e = int(math.floor(math.log10(x)))
    m = x / 10 ** e
    ms = f"{m:g}"
    return f"$10^{{{e}}}$" if ms == "1" else f"${ms}\\times10^{{{e}}}$"


def macros(R: dict) -> dict[str, str]:
    A, C, T, Bd, X, K = R["arms"], R["comparisons"], R["threshold"], R["budgets"], R["stage4b_extension"], R["compute"]
    M: dict[str, str] = {}
    code = {"S0": "Szero", "S1": "Sone", "S1d": "SoneD", "S2": "Stwo", "S2d": "StwoD", "S3": "Sthree", "S3f2d": "SthreeF", "S3d": "SthreeD",
            "S4a": "SfourA", "S4b": "SfourB"}

    # budgets and their units
    for arm in ARMS:
        b = Bd[arm]
        M[f"Bud{code[arm]}"] = sci(b["steps"])
        M[f"Bud{code[arm]}M"] = millions(b["steps"])
    for arm in ("S2", "S3", "S4b"):
        b = Bd[arm]
        M[f"BudUpd{code[arm]}"] = thousands(b["policy_updates"])
        M[f"BudSite{code[arm]}"] = f"{b['steps_per_site'] / 1e6:.1f}"
        M[f"BudMult{code[arm]}"] = f"{b['multiple_of_stage1_mean']:.0f}" if b["multiple_of_stage1_mean"] >= 10 else f"{b['multiple_of_stage1_mean']:.1f}"
        lo, hi = b["multiple_of_stage1_range"]
        M[f"BudMultRange{code[arm]}"] = rng(lo, hi, 0 if lo >= 10 or (whole(lo) and whole(hi)) else 1)
        M[f"BudEpMin{code[arm]}"] = thousands(round(b["episodes_lower_bound"], -2))
    for arm in ("S2", "S2d", "S3", "S4b"):
        b = Bd[arm]
        if b["episodes_recorded_mean"] is not None and b["episodes_recorded_seeds"] == len(SEEDS):
            M[f"BudEp{code[arm]}"] = thousands(round(b["episodes_recorded_mean"], -3))
        if b["episodes_recorded_mean"] is not None and b["episodes_recorded_seeds"] == len(SEEDS):
            M[f"BudEpK{code[arm]}"] = f"{b['episodes_recorded_mean'] / 1000:.0f}"
    M["BudSoneX"] = sci(R["builder_constants"]["S1X_CAP"])
    # first evaluation of each seed, and the highest single evaluation of the arms from random initialisation
    for arm in ("S2", "S2d", "S3", "S3d", "S3f2d"):
        first = [s["grid_success"][0] for s in A[arm]["seeds"].values()]
        M[f"First{code[arm]}"] = rng(min(first), max(first), 0)
        M[f"Best{code[arm]}"] = f"{max(max(s['grid_success']) for s in A[arm]['seeds'].values()):.0f}"
    M["FirstAtStwoM"] = millions(A["S2"]["seeds"][SEEDS[0]]["grid_steps"][0])
    M["FirstAtSthreeM"] = millions(A["S3"]["seeds"][SEEDS[0]]["grid_steps"][0])
    sc = A["S2"]["config"]
    M["BudEnvs"], M["BudNsteps"], M["BudRollout"] = str(sc["n_envs"]), thousands(sc["n_steps"]), thousands(sc["rollout"])
    M["ThrCaptures"] = str(R["threshold_captures"])
    M["WinEvals"], M["WinEpisodes"] = WORDS[WINDOW], str(WINDOW * sc["n_eval_episodes"])

    # steps to the promotion threshold: Stage 0, Stage 1, Stage 1d (millions of steps)
    P = T["pretrain"]
    for key, name in (("stage0", "Szero"), ("stage1", "Sone"), ("stage1_total", "SoneTotal"), ("stage1d", "SoneD")):
        v = [x / 1e6 for x in P[key]["values"]]
        M[f"Thr{name}Range"] = " to ".join(millions(x * 1e6) for x in (min(v), max(v)))
        M[f"Thr{name}Mean"] = f"{S.mean(v):.1f}"
    for key, name in (("stage1_minus_stage1d", "PreDiffStage"), ("total_minus_stage1d", "PreDiffTotal")):
        d = P[key]
        M[f"Thr{name}"], M[f"Thr{name}Lo"], M[f"Thr{name}Hi"] = signed(d["mean"] / 1e6), signed(d["lo"] / 1e6), signed(d["hi"] / 1e6)
        M[f"Thr{name}Pm"] = f"{d['half_width'] / 1e6:.1f}"
    M["HrsPreCur"], M["HrsPreRand"] = f"{P['hours_stage0_stage1']['mean']:.1f}", f"{P['hours_stage1d']['mean']:.1f}"
    M["HrsPreCurRange"] = rng(min(P["hours_stage0_stage1"]["values"]), max(P["hours_stage0_stage1"]["values"]), 1)
    M["HrsPreRandRange"] = rng(min(P["hours_stage1d"]["values"]), max(P["hours_stage1d"]["values"]), 1)
    hd = P["hours_difference"]
    M["HrsPreDiff"], M["HrsPreDiffLo"], M["HrsPreDiffHi"] = signed(hd["mean"]), signed(hd["lo"]), signed(hd["hi"])
    M["HrsPreDiffPm"] = f"{hd['half_width']:.1f}"
    last = max(max(P[k]["values"]) for k in ("stage0", "stage1", "stage1d"))
    M["PreEndPct"] = f"{100 * last / A['S1']['budget']:.0f}"       # largest share of the Stage 0 and Stage 1 limit used by any run
    M["EvalStepSoneM"] = millions(A["S1"]["config"]["eval_freq"])
    # Stage 1 against Stage 1d at equal Stage 1 steps
    names = {2_000_000: "TwoM", 4_000_000: "FourM", 6_000_000: "SixM", 8_000_000: "EightM"}
    for st, c in C["pretrain"]["steps"].items():
        if c["complete"] and int(st) in names:
            n = names[int(st)]
            M[f"PreSone{n}"], M[f"PreSoneD{n}"] = f"{c['mean_a']:.0f}", f"{c['mean_b']:.0f}"
            M[f"PreGap{n}"], M[f"PreGap{n}Pm"] = num(c["difference"]["mean"], 0), f"{c['difference']['half_width']:.0f}"
    M["PreSharedM"] = millions(C["pretrain"]["shared_step"])

    # later stages: seeds at the threshold within the budget, and when
    for arm in ("S2", "S2d", "S3", "S3d", "S3f2d", "S4a", "S4b"):
        w = T[arm]["within_budget"]
        M[f"Thr{code[arm]}Seeds"] = WORDS[len(w)]
        if w:
            M[f"Thr{code[arm]}At"] = " and ".join(millions(v) for v in sorted(w.values()))
    if T["S4b"]["after_budget"]:
        M["ThrSfourBLateSeeds"] = WORDS[len(T["S4b"]["after_budget"])]
        M["ThrSfourBLateAt"] = " and ".join(millions(v) for v in sorted(T["S4b"]["after_budget"].values()))
    M["ThrStwoLateSeeds"] = WORDS[len(T["S2"]["between_marlin_budget_and_budget"])]
    for arm in ("S2", "S3", "S4b"):
        M[f"Evals{code[arm]}"] = str(T[arm]["evaluations_within_budget"])

    # levels and differences at fractions of the budget
    def put_levels(arm_key: str, comp: dict, side: str, fr: str, tag: str) -> None:
        c = comp["fractions"][fr] if fr in comp["fractions"] else comp[fr]
        if c["complete"]:
            M[f"Lvl{arm_key}{tag}"] = f"{c['mean_' + side]:.0f}"
            lo, hi = c["range_" + side]
            M[f"Lvl{arm_key}{tag}Range"] = rng(lo, hi, 0)

    def put_gap(prefix: str, comp: dict, fr: str, tag: str) -> None:
        c = comp["fractions"][fr] if fr in comp["fractions"] else comp[fr]
        if c["complete"]:
            d = c["difference"]
            M[f"{prefix}{tag}"], M[f"{prefix}{tag}Pm"] = f"{d['mean']:.0f}", f"{d['half_width']:.0f}"
            M[f"{prefix}{tag}Lo"], M[f"{prefix}{tag}Hi"] = num(d["lo"], 0), num(d["hi"], 0)

    sites = C["sites"]
    for fr in FRACTIONS:
        put_levels("Stwo", sites, "a", fr, fr)
        put_levels("StwoD", sites, "b", fr, fr)
        put_gap("Gap", sites, fr, fr)
    gaps = [sites["fractions"][fr]["difference"]["mean"] for fr in FRACTIONS if sites["fractions"][fr]["complete"]]
    if len(gaps) == len(FRACTIONS):
        M["GapRange"] = rng(min(gaps), max(gaps), 0)
        M["GapMinLo"] = f"{min(sites['fractions'][fr]['difference']['lo'] for fr in FRACTIONS):.0f}"
        la = [sites["fractions"][fr]["mean_a"] for fr in FRACTIONS]
        M["LvlStwoMin"], M["LvlStwoMax"] = f"{min(la):.0f}", f"{max(la):.0f}"
        allw = gaps + [v for w in sites["window_sensitivity"].values() for v in w.values() if v is not None]
        M["GapSensRange"] = rng(min(allw), max(allw), 0)
        M["GapSensWindows"] = f"{WORDS[min(WINDOW_SENSITIVITY + [WINDOW])]} to {WORDS[max(WINDOW_SENSITIVITY + [WINDOW])]}"
    mb = sites["at_marlin_budget"]
    if mb["complete"]:
        M["GapMarlin"], M["GapMarlinPm"] = f"{mb['difference']['mean']:.0f}", f"{mb['difference']['half_width']:.0f}"
        M["LvlStwoMarlin"], M["LvlStwoDMarlin"] = f"{mb['mean_a']:.0f}", f"{mb['mean_b']:.0f}"
    M["FidCommonM"] = millions(C["fidelity_common_step"])
    M["FidCommonPct"] = f"{100 * C['fidelity_common_fraction']:.0f}"
    for key, pa, pb, gp in (("fidelity_random", "Sthree", "SthreeD", "FidGapD"), ("fidelity_from2d", "Sthree", "SthreeF", "FidGapF"),
                            ("from2d_random", "SthreeF", "SthreeD", "FidGapFD")):
        for fr, tag in list(zip(FRACTIONS, FRACTIONS)) + [("common3", "Common")]:
            put_levels(pa, C[key], "a", fr, tag)
            put_levels(pb, C[key], "b", fr, tag)
            put_gap(gp, C[key], fr, tag)
    for key, gp in (("fidelity_random", "FidGapD"), ("fidelity_from2d", "FidGapF"), ("from2d_random", "FidGapFD")):
        cs = [C[key]["fractions"][fr] for fr in FRACTIONS if C[key]["fractions"][fr]["complete"]] + [C[key]["common3"]]
        if all(c["complete"] for c in cs):
            M[f"{gp}MinLo"] = num(min(c["difference"]["lo"] for c in cs), 0)
    # Stage 3 at its own fractions (five seeds at the budget) and its change within the stage
    for fr, f in FRACTIONS.items():
        v = [s["levels"][fr] for s in A["S3"]["seeds"].values()]
        if all(x is not None for x in v) and len(v) == len(SEEDS):
            M[f"LvlSthree{fr}"], M[f"LvlSthree{fr}Range"] = f"{S.mean(v):.0f}", rng(min(v), max(v), 0)
    w3 = C["stage3_within"]
    if w3["change"] and w3["change"]["n"] == len(SEEDS):
        M["SthreeChange"], M["SthreeChangePm"] = signed(w3["change"]["mean"]), f"{w3['change']['half_width']:.1f}"
        M["SthreeChangeLo"], M["SthreeChangeHi"] = signed(w3["change"]["lo"]), signed(w3["change"]["hi"])
        M["SthreeRiseMax"] = num(w3["change"]["hi"])
    # arms short of the budget: steps reached
    for arm in ("S3d", "S3f2d", "S4a"):
        r = [s["reached_step"] for s in A[arm]["seeds"].values()]
        M[f"Reached{code[arm]}M"] = rng(min(r) / 1e6, max(r) / 1e6, 0)
        M[f"AtBudget{code[arm]}Seeds"] = WORDS[sum(s["at_budget"] for s in A[arm]["seeds"].values())]

    # Stage 4b beyond the budget
    if X["change_test_seeds"]:
        d = X["change_test_seeds"]
        M["ExtSeeds"] = WORDS[d["n"]]
        M["ExtChange"], M["ExtChangePm"] = signed(d["mean"]), f"{d['half_width']:.1f}"
        M["ExtChangeLo"], M["ExtChangeHi"] = signed(d["lo"]), signed(d["hi"])
        lo, hi = X["further_steps_test_range"]
        M["ExtStepsRange"] = rng(lo / 1e6, hi / 1e6, 0)
        ch = sorted(v["change"] for v in X["by_seed"].values() if v["test_seed"])
        M["ExtChangeSeedLo"], M["ExtChangeSeedHi"] = signed(ch[0]), signed(ch[-1])
        e = X["change_end_test_seeds"]
        M["ExtEndChange"], M["ExtEndChangePm"] = signed(e["mean"]), f"{e['half_width']:.1f}"
    if X["change_all_seeds"] and X["change_all_seeds"]["n"] == len(SEEDS):
        d = X["change_all_seeds"]
        M["ExtChangeAll"], M["ExtChangeAllLo"], M["ExtChangeAllHi"] = signed(d["mean"]), signed(d["lo"]), signed(d["hi"])
    if X["further_steps_other"]:
        M["ExtStepsOther"] = " and ".join(millions(v) for v in X["further_steps_other"])
        M["ExtOtherSeeds"] = WORDS[len(X["further_steps_other"])]
    M["ExtBaseEvals"] = str(EXT_BASE_EVALS)
    M["ExtBaseM"] = millions(EXT_BASE_EVALS * A["S4b"]["config"]["eval_freq"])

    # recorded compute: steps per second (elapsed, evaluations included), hours per seed
    for arm in ARMS:
        c = K["arms"][arm]
        lo, hi = c["rate_elapsed_range"]
        M[f"Sps{code[arm]}"] = rng_th(round(lo, -1), round(hi, -1)) if lo >= 200 else rng(lo, hi, 0)
        if c["hours_complete_range"] and len(c["seeds_complete"]) == len(SEEDS):
            lo, hi = c["hours_complete_range"]
            M[f"Hrs{code[arm]}"] = rng(lo, hi, 1 if hi < 10 else 0)
            M[f"Hrs{code[arm]}Mean"] = f"{c['hours_complete_mean']:.1f}" if hi < 10 else f"{c['hours_complete_mean']:.0f}"
    for arm in ("S3d", "S3f2d"):
        h = list(K["arms"][arm]["hours_by_seed"].values())
        M[f"Hrs{code[arm]}Reached"] = rng(min(h), max(h), 0)
    h4 = [K["arms"]["S4a"]["hours_by_seed"][s] for s in K["arms"]["S4a"]["seeds_complete"]]
    if h4:
        M["HrsSfourAAtBudget"] = rng(min(h4), max(h4), 0)
    lo, hi = K["arms"]["S3"]["hours_complete_range"]
    M["DaysSthree"] = rng(lo / 24, hi / 24, 1)
    lo, hi = K["arms"]["S2"]["hours_complete_range"]
    M["DaysStwo"] = rng(lo / 24, hi / 24, 1)
    r0, r1 = (S.mean(K["arms"][a]["rate_elapsed_by_seed"].values()) for a in ("S0", "S1"))
    M["SzeroFasterPct"] = num(100 * (r0 / r1 - 1), 0)
    for key, name in (("stage3_over_stage2", "Cur"), ("stage4a_over_stage4b", "Mis"), ("stage3d_over_stage2d", "Rand"), ("all", "All")):
        lo, hi = K["step_cost_ratio"][key]["range"]
        M[f"StepCost{name}"] = rng(lo, hi, 0)
    cur = [K["step_cost_ratio"][k]["range"] for k in ("stage3_over_stage2", "stage4a_over_stage4b")]
    M["StepCostCurriculum"] = rng(min(r[0] for r in cur), max(r[1] for r in cur), 0)    # the two stage pairs of the curriculum only
    ev = [v for arm in ("S3", "S3d", "S3f2d", "S4a") for v in K["arms"][arm]["evaluation_share_of_time"].values()]
    M["EvalShareRd"] = rng(100 * min(ev), 100 * max(ev), 0)
    ev = [v for arm in ("S2", "S2d", "S4b") for v in K["arms"][arm]["evaluation_share_of_time"].values()]
    M["EvalShareRi"] = rng(100 * min(ev), 100 * max(ev), 0)
    M["PrefixPct"] = f"{100 * R['prefix_share_of_stage2_budget']:.0f}"
    lo, hi = K["marlin_budget_at_stage3_rate_days"]
    M["DaysMarlinRd"] = rng(lo, hi, 0)
    sm = [v["ratio"] for v in K["stage3d_over_stage3_same_node"].values()]
    if sm:
        M["SlowRand"] = rng(min(sm), max(sm), 1)
    # last stages trained at one site: the five-evaluation rule carried, runs ended by it, runs at the budget, runs short of it
    SV = R["stop_survey"]
    sv, tot = SV["plateau_runs"], SV["one_site_last_stage_total"]
    assert not SV["plateau_in_paper_arms"], "a nine-site run has a last stage ended by the plateau rule"
    assert len(sv) == tot["rule_ended"], "a run ended by the rule lies outside the last stages at one site"
    M["SiteLastRuns"], M["SiteLastDone"] = str(tot["runs"]), str(tot["completed"])
    M["SiteRuleRuns"], M["EarlyRuns"], M["SiteRuleBudget"] = str(tot["rule_carried"]), str(tot["rule_ended"]), str(tot["rule_budget"])
    M["SiteNoRuleRuns"], M["SitePartRuns"] = str(tot["no_rule_budget"]), str(tot["part_of_budget"])
    M["SiteBudgetRuns"] = str(tot["rule_budget"] + tot["no_rule_budget"])
    for kind, o in SV["one_site_last_stage"].items():
        M[f"SiteRuns{kind}"], M[f"SiteRule{kind}"] = str(o["runs"]), str(o["rule_carried"])
        M[f"Early{kind}"], M[f"SiteRuleBudget{kind}"] = str(o["rule_ended"]), str(o["rule_budget"])
        M[f"SiteNoRule{kind}"], M[f"SitePart{kind}"] = str(o["no_rule_budget"]), str(o["part_of_budget"])
        M[f"SiteBudget{kind}"] = str(o["rule_budget"] + o["no_rule_budget"])
        if o["rule_ended_steps"]:
            M[f"EarlySteps{kind}"] = rng(min(o["rule_ended_steps"]) / 1e6, max(o["rule_ended_steps"]) / 1e6, 0)
    if sv:
        M["EarlySuccess"] = rng(100 * min(r["success"] for r in sv), 100 * max(r["success"] for r in sv), 0)
        M["EarlySteps"] = rng(min(r["steps"] for r in sv) / 1e6, max(r["steps"] for r in sv) / 1e6, 0)
    # nine-site runs stopped by the rule and resumed from a checkpoint
    ro = R["reopened"]
    M["ReopenRuns"] = WORDS[len(ro)]
    again = sorted(r["repeated_steps"] for r in ro if r["repeated_steps"] > 0)
    M["ReopenRepeatRuns"] = WORDS[len(again)]
    if again:
        M["ReopenRepeatM"] = " and ".join(millions(x) for x in again)
        M["ReopenRepeatMaxM"] = millions(max(again))
    if ro:
        M["ReopenStopPct"] = rng(100 * min(r["stop_share_of_budget"] for r in ro), 100 * max(r["stop_share_of_budget"] for r in ro), 0)
    other4a = [s["reached_step"] for s in A["S4a"]["seeds"].values() if not s["at_budget"]]
    if other4a:
        M["ReachedSfourAOtherM"] = rng(min(other4a) / 1e6, max(other4a) / 1e6, 0)
    # the curriculum without Stage 0 (seeds of those runs): levels, and the curriculum stage minus the run without Stage 0
    for arm, cd, gp in (("S2n", "StwoN", "NzGap"), ("S3n", "SthreeN", "NzFidGap")):
        z = R["no_stage0"].get(arm)
        if not z or z["n_seeds"] < 2:
            continue
        M["NzSeeds"] = WORDS[z["n_seeds"]]
        M["NzRuns"] = str(sum(v["n_seeds"] for v in R["no_stage0"].values()))
        cols = dict(z["fractions"])
        if z["at_fidelity_common"]:
            cols["Common"] = z["at_fidelity_common"]
        cols["Last"] = z["common"]
        los, his, means, rmeans, rlos = [], [], [], [], []
        for tag, c in cols.items():
            if not c["complete"]:
                continue
            d = c["reference_minus_run"]
            M[f"Lvl{cd}{tag}"], M[f"Lvl{cd}{tag}Range"] = f"{c['mean_run']:.0f}", rng(*c["range_run"], 0)
            M[f"Lvl{cd}Ref{tag}"] = f"{c['mean_reference']:.0f}"
            M[f"{gp}{tag}"], M[f"{gp}{tag}Pm"] = num(d["mean"], 0), f"{d['half_width']:.0f}"
            M[f"{gp}{tag}Lo"], M[f"{gp}{tag}Hi"] = num(d["lo"], 0), num(d["hi"], 0)
            M[f"{gp}{tag}Abs"] = f"{abs(d['mean']):.0f}"
            if tag in FRACTIONS:
                los.append(d["lo"]); his.append(d["hi"]); means.append(d["mean"])
            if c["complete_random"]:
                e = c["run_minus_random"]
                M[f"{gp}Rand{tag}"], M[f"{gp}Rand{tag}Pm"] = num(e["mean"], 0), f"{e['half_width']:.0f}"
                rmeans.append(e["mean"]); rlos.append(e["lo"])
        if means:
            M[f"{gp}Min"], M[f"{gp}Max"] = num(min(means), 0), num(max(means), 0)
            M[f"{gp}LoMin"], M[f"{gp}HiMax"] = num(min(los), 0), num(max(his), 0)
            M[f"{gp}Bound"] = f"{max(abs(min(los)), abs(max(his))):.0f}"     # largest difference, either sign, inside the intervals
        if rmeans:
            M[f"{gp}RandMin"], M[f"{gp}RandMax"], M[f"{gp}RandLoMin"] = num(min(rmeans), 0), num(max(rmeans), 0), num(min(rlos), 0)
        reached = [s["reached_step"] for s in z["seeds"].values()]
        M[f"Reached{cd}M"] = rng(min(reached) / 1e6, max(reached) / 1e6, 0)
        M[f"Last{cd}Pct"] = f"{100 * z['common_fraction']:.0f}"
        M[f"Thr{cd}Seeds"] = WORDS[sum(s["threshold_step"] is not None and s["threshold_step"] <= z["budget"] for s in z["seeds"].values())]
        M[f"AtBudget{cd}Seeds"] = WORDS[sum(s["at_budget"] for s in z["seeds"].values())]
        hrs = [s["hours"] for s in z["seeds"].values()]
        M[f"Hrs{cd}"] = rng(min(hrs), max(hrs), 0)
        rates = [s["rate_elapsed"] for s in z["seeds"].values()]
        M[f"Sps{cd}"] = rng_th(round(min(rates), -1), round(max(rates), -1)) if min(rates) >= 200 else rng(min(rates), max(rates), 0)
    ch = K["chain_hours"]
    M["HrsChainFirst"] = rng(min(v["hours_at_first_stage3_evaluation"] for v in ch.values()), max(v["hours_at_first_stage3_evaluation"] for v in ch.values()), 0)
    M["HrsChainCommon"] = rng(min(v["hours_at_common_step"] for v in ch.values()), max(v["hours_at_common_step"] for v in ch.values()), 0)
    M["HrsChainBudget"] = rng(min(v["hours_at_stage3_budget"] for v in ch.values()), max(v["hours_at_stage3_budget"] for v in ch.values()), 0)
    M["HrsRandCommon"] = rng(min(v["stage3d_hours_at_common_step"] for v in ch.values()), max(v["stage3d_hours_at_common_step"] for v in ch.values()), 0)
    M["HrsFromTwoDCommon"] = rng(min(v["stage3from2d_hours_at_common_step"] for v in ch.values()),
                                 max(v["stage3from2d_hours_at_common_step"] for v in ch.values()), 0)
    return M


def text_assumptions(R: dict) -> list[dict]:
    """Statements typed in sections_new/*.tex (not macros). Each is tested here; a False means the text must change."""
    A, C, T, X = R["arms"], R["comparisons"], R["threshold"], R["stage4b_extension"]
    Z, TOT, KIND = R["no_stage0"], R["stop_survey"]["one_site_last_stage_total"], R["stop_survey"]["one_site_last_stage"]
    n = len(SEEDS)
    at_budget = {a: sum(s["at_budget"] for s in A[a]["seeds"].values()) for a in ARMS}
    sep = all(c["complete"] and c["range_a"][0] > c["range_b"][1] for c in C["sites"]["fractions"].values())
    checks = [
        ("threshold reached on all five seeds of Stage 0, Stage 1 and Stage 1d", all(len(T[a]["within_budget"]) == n for a in ("S0", "S1", "S1d"))),
        ("Stage 2 and Stage 2d at the budget on five seeds, all four fractions complete", at_budget["S2"] == n and at_budget["S2d"] == n),
        ("lowest Stage 2 seed above the highest Stage 2d seed at every fraction", sep),
        ("promotion threshold reached on one Stage 2 seed; every Stage 2d seed below it", len(T["S2"]["within_budget"]) == 1 and not T["S2d"]["by_seed"] == {} and all(v is None for v in T["S2d"]["by_seed"].values())),
        ("no further Stage 2 seed at the threshold beyond the MARLIN budget", not T["S2"]["between_marlin_budget_and_budget"]),
        ("Stage 2 success rose during the first quarter of the budget", all(s["levels"]["Quarter"] > s["grid_success"][0] for s in A["S2"]["seeds"].values())),
        ("Stage 3 at the budget on five seeds", at_budget["S3"] == n),
        ("Stage 3d and Stage 3 (from Stage 2d) short of the budget on every seed, compared at 25 %, 50 % and one common fraction below 75 %",
         at_budget["S3d"] == 0 and at_budget["S3f2d"] == 0 and 0.5 < C["fidelity_common_fraction"] < 0.75),
        ("threshold reached on one Stage 3 seed and on no seed of Stage 3d or Stage 3 (from Stage 2d)",
         len(T["S3"]["within_budget"]) == 1 and all(v is None for a in ("S3d", "S3f2d") for v in T[a]["by_seed"].values())),
        ("Stage 3 exceeds both other arms at every compared fraction (answer of the fidelity subsection)",
         all(c["difference"]["lo"] > 0 for k in ("fidelity_random", "fidelity_from2d") for c in
             [C[k]["fractions"]["Quarter"], C[k]["fractions"]["Half"], C[k]["common3"]])),
        ("Stage 4a at the budget on one seed, four seeds short of it", at_budget["S4a"] == 1 and len(A["S4a"]["seeds"]) == n),
        ("Stage 4b: four seeds trained at least 100 million steps further and one seed less", len(X["test_seeds"]) == 4 and len(X["further_steps_other"]) == 1),
        ("Stage 4b threshold: two seeds within the budget and one beyond it", len(T["S4b"]["within_budget"]) == 2 and len(T["S4b"]["after_budget"]) == 1),
        ("Stage 4b change beyond the budget: 95 % interval includes or lies below zero (no rise)", X["change_test_seeds"]["lo"] < 0),
        ("total steps with Stage 0 exceed Stage 1d steps (pretraining did not shorten training)", T["pretrain"]["total_minus_stage1d"]["mean"] > 0),
        ("interval of the Stage 1 step difference includes zero", T["pretrain"]["stage1_minus_stage1d"]["lo"] < 0 < T["pretrain"]["stage1_minus_stage1d"]["hi"]),
        ("training success higher after pretraining at 2, 4 and 6 million Stage 1 steps",
         C["pretrain"]["shared_step"] == 6_000_000 and all(c["difference"]["mean"] > 0 for c in C["pretrain"]["steps"].values())),
        ("no last stage of a nine-site arm ended by the plateau rule", not R["stop_survey"]["plateau_in_paper_arms"]),
        ("five nine-site runs were stopped by the rule and resumed; each is at the budget; two of them repeated steps; "
         "they are one run each of Stage 2, Stage 3 and Stage 4a and two of Stage 4b",
         len(R["reopened"]) == 5 and all(r["at_budget_now"] for r in R["reopened"]) and sum(r["repeated_steps"] > 0 for r in R["reopened"]) == 2
         and sorted(r["arm"] for r in R["reopened"]) == ["S2", "S3", "S4a", "S4b", "S4b"]),
        ("the step-time ratio over the three stage pairs named in the text spans the same range as over all pairs",
         R["compute"]["step_cost_ratio"]["all"]["range"] == [
             min(R["compute"]["step_cost_ratio"][k]["range"][0] for k in ("stage3_over_stage2", "stage4a_over_stage4b", "stage3d_over_stage2d")),
             max(R["compute"]["step_cost_ratio"][k]["range"][1] for k in ("stage3_over_stage2", "stage4a_over_stage4b", "stage3d_over_stage2d"))]),
        ("last stages at one site: 81 runs; ended by the rule plus rule at the budget equals rule carried; no Stage 4b run short of the budget",
         TOT["runs"] == 81 and TOT["rule_ended"] + TOT["rule_budget"] == TOT["rule_carried"]
         and TOT["completed"] == TOT["rule_carried"] + TOT["no_rule_budget"] and KIND["FourB"]["part_of_budget"] == 0
         and all(KIND[k]["rule_ended"] > 0 for k in KIND) and KIND["Three"]["part_of_budget"] > 0 and KIND["FourA"]["part_of_budget"] > 0),
        ("Stage 2 without Stage 0: three seeds, all at the budget, none at the threshold; every interval of the difference from Stage 2 includes zero",
         Z["S2n"]["n_seeds"] == 3 and all(s["at_budget"] and s["threshold_step"] is None for s in Z["S2n"]["seeds"].values())
         and all(c["complete"] and c["reference_minus_run"]["lo"] < 0 < c["reference_minus_run"]["hi"] for c in Z["S2n"]["fractions"].values())),
        ("Stage 3 without Stage 0: three seeds, trained past 75 % and short of the budget; above Stage 3 at 25 % (interval excludes zero); "
         "intervals include zero at 50 %, 75 % and the common fraction of the table",
         Z["S3n"]["n_seeds"] == 3 and not any(s["at_budget"] for s in Z["S3n"]["seeds"].values())
         and Z["S3n"]["fractions"]["Quarter"]["complete"] and Z["S3n"]["fractions"]["Quarter"]["reference_minus_run"]["hi"] < 0
         and all(c["complete"] and c["reference_minus_run"]["lo"] < 0 < c["reference_minus_run"]["hi"]
                 for c in (Z["S3n"]["fractions"]["Half"], Z["S3n"]["fractions"]["ThreeQ"], Z["S3n"]["at_fidelity_common"]))
         and not Z["S3n"]["fractions"]["Full"]["complete"]),
        ("without Stage 0, both stages stay above training from random initialisation on the same seeds (lower limit above zero)",
         all(c["complete_random"] and c["run_minus_random"]["lo"] > 0 for c in Z["S2n"]["fractions"].values())
         and all(c["complete_random"] and c["run_minus_random"]["lo"] > 0 for c in
                 (Z["S3n"]["fractions"]["Quarter"], Z["S3n"]["fractions"]["Half"], Z["S3n"]["at_fidelity_common"]))),
    ]
    return [{"statement": s, "holds": bool(ok)} for s, ok in checks]


def write_macros(M: dict[str, str]) -> None:
    taken = set()
    for f in PAPER.glob("numbers_*.tex"):
        if f.name != OUT_TEX.name:
            taken |= set(re.findall(r"\\newcommand\{\\(pg[A-Za-z]+)\}", f.read_text()))
    clash = sorted(k for k in M if "pg" + k in taken)
    assert not clash, f"macro names already defined elsewhere: {clash}"
    lines = ["% Generated by experiments/paper_c/paper_budget.py; do not edit by hand.",
             "% Step budgets, stopping, recorded compute and the curriculum comparisons, from the training record."]
    for k in sorted(M):
        assert re.fullmatch(r"[A-Za-z]+", k), k
        lines.append(f"\\newcommand{{\\pg{k}}}{{{M[k]}\\xspace}}")
    tmp = OUT_TEX.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT_TEX)


def main() -> int:
    R = analyse()
    M = macros(R)
    R["macros"] = M
    R["text_assumptions"] = text_assumptions(R)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(R, indent=1, default=lambda o: None))
    write_macros(M)
    for k in sorted(M):
        print(f"  pg{k} = {M[k]}")
    for a in R["text_assumptions"]:
        if not a["holds"]:
            print("  TEXT ASSUMPTION NO LONGER HOLDS (sections_new must change):", a["statement"])
    print(f"  text assumptions: {sum(a['holds'] for a in R['text_assumptions'])} of {len(R['text_assumptions'])} hold")
    print("wrote", OUT_JSON)
    print("wrote", OUT_TEX, f"({len(M)} macros)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
