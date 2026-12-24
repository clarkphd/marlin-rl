"""Training success and benchmark capture rate against recorded training hours (Paper C, Fig. "compute"; 20 Nov 2026).

The companion of Fig. "budget" (fig_paper_budget.py): the same runs, the same evaluations, the same colours and dash
patterns, with recorded hours in place of the share of the step budget.

25 Nov 2026: the training panel described under (a) below is drawn as two panels on the same axes, (a) the
curriculum (Stage 0, Stage 1, Stage 2, Stage 3, Stage 4a, Stage 4b) and (b) the ablations (S2d, S3d, S3 from S2d;
and S4-ablation, Stage 4A from random initialisation, once its record is loaded by training(): style and name place
are set in CURVES_LATER and ablation_labels), each with its legend inside the axes. Stage 4a and Stage 4b are named
Stage 4A and Stage 4B in the figure; the benchmark panel described under (b) is now panel (c) (fig:compute_c).
--from-json draws the figure from output/paper_compute.json alone (no record read, nothing but the figure files and
paper_compute_panels.tex written).

26 Nov 2026: the legend entries of the mean curves in (a) and (b) begin with "Mean", beside the entry "One seed" for
the thin lines. Nothing else is changed; drawn with --from-json. Second revision of 26 Nov 2026: the two mean
entries of the legend of (b) show the lines as drawn there, in their colours and dash patterns (range-independent:
the thin dotted line of S2-ablation; range-dependent: the bold dotted line of S3-ablation beside the bold broken
line of S3 from S2-ablation), in place of two solid grey lines.

(a) Training success (%) against cumulative recorded hours on a logarithmic axis (21 Nov 2026: the linear axis hid
    Stage 0 and Stage 1 in a band at the left edge), one thin line per seed (100 evaluation episodes per point) and a
    mean. Hours accumulate along the chain of earlier stages of each run:
      curriculum      Stage 0 from its first evaluation, Stage 1 after the Stage 0 hours of that seed, each drawn to
                      the step at which the next stage started (the hand-over, here the promotion step), then Stage 2,
                      then Stage 3 from the hand-over of that seed;
      S2d, S3d        nine-site training from random initialisation, range-independent and range-dependent, from their
                      own first evaluation;
      S3 (from S2d)   Stage 3 from the final S2d policy; its hours begin where S2d ends;
      Stage 4a        (22 Nov 2026) range-dependent, nine sites, estimate observed, from Stage 3 of the same seed at the
                      step where it started (hours of Stage 0 to Stage 3 before it), budget 30 million steps; the mean
                      is over the four seeds that reached the budget (seed 46 stopped at 16 million steps);
      Stage 4b        (22 Nov 2026) range-independent, nine sites, estimate observed, from Stage 2 of the same seed,
                      drawn to its step budget (RI_CAP, 200 million steps) although the record runs on past it.
    Stage 4a and Stage 4b are not in Fig. "budget": they keep the convention of this panel (blue, solid: the curriculum)
    in a dark navy (Stage 4a, bold) and the sky blue of Stage 4b in Fig. "benchmark" (thin), each with a direct label.
    Their configuration holds the threshold rule of Stage 2 and Stage 3 (success_threshold 0.7, two consecutive
    evaluations, early_stop false: training goes on to the budget), so no line of their own is drawn; a star marks a
    seed where the record flags the threshold within the budget, as for Stage 2 and Stage 3. Their stage hours at the
    last drawn step are checked against output/paper_budget.json (arms.<arm>.seeds.<seed>.hours), and the drawn values
    are in output/paper_compute.json under "training" and "last_stages".
    Every stage is evaluated in its own acoustic setting, so the panel holds no common measure: Stage 0 under spherical
    spreading in the homogeneous domain, Stage 1 range-independent at ATL3, Stage 2 and S2d range-independent at nine
    sites, Stage 3, S3d and S3 (from S2d) range-dependent at nine sites. The change of measure is drawn: Stage 0 and
    Stage 1 in two grey tones with a thin dashed mean (a dash pattern each, named with the setting in the legend),
    range-independent nine-site stages with pale seed lines and a thin mean, range-dependent stages with saturated seed
    lines and a bold mean; a marker sits at every hand-over (a star where the stage handed over at promotion, a ring
    where it handed over at the budget) and the lines of a chain are not joined. Every mean curve is named beside it.
    No curve is drawn past its record. The mean of the nine-site stages is the level of paper_budget.py (last four
    evaluations at or before a step), averaged at equal steps over the seeds that reached the step budget (all five,
    four for Stage 4a; all five to their last common step where fewer than three reached it) and drawn at the median
    hours of those seeds at that step (22 Nov 2026; was the mean hours). Stage 0 and Stage 1 hold too few evaluations for that level
    (Stage 1: three common steps): their mean is the mean over the five seeds of the single evaluations at each step
    all five seeds reached, at the median hours. A seed whose Stage 0 or Stage 1 record is missing or does not hold the
    hand-over step is not drawn and is named on the console. The promotion threshold of each stage is read from its
    configuration; a threshold that differs from the one of the nine-site stages is drawn as its own line.
(b) Benchmark capture rate over all nine sites (%, 900 episodes, 95 % Wilson interval) against the recorded training
    hours of the policy that was benchmarked, earlier stages included, on a logarithmic axis, one marker per seed:
      generalised policies    paper_records.policies(): the final record where it exists, otherwise the record of
                              an earlier checkpoint. Filled marker: the benchmarked policy is at the step budget of
                              its last stage; open marker: it is short of the budget (an earlier checkpoint);
                              S2d and S3d: the record of the final policy
                              (benchmark_cur5_mismatch/cur5_<arm>_seed<S>_final__nominal.json) when complete, in place
                              of the earlier record (policy_list; 22 Nov 2026);
      half of the step budget records cur5_<arm>_seed<S>_at<N>M__nominal.json, drawn half-filled when they exist;
      a second legend in the lower right shows a grey marker for each fill drawn (filled, half-filled, open);
      domain-specific sets    nine policies, one per site, with the site given: the record of the final policies
                              (cur5_s3x0final_seed<S>_own) when it is complete, otherwise the earlier one
                              (cur5_s3x0cls_seed<S>_own, open marker); hours summed over the nine policies by
                              paper_sitespec.chain_cost;
      spiral, correlated random walk   horizontal lines (no training).
    Marker colours: Stage 2, Stage 3, Stage 4a and Stage 4b in the stage colours of Fig. "benchmark" (ARM_STYLE), with
    the marker shapes of that figure (Stage 4b: an up-pointing triangle, MARKER); S2d and S3d in the vermilion of panel (a). Colour by starting point, as in
    Fig. "budget", holds for the lines of panel (a) only.

Hours (the "time" rule of paper_budget.py, used unchanged through its functions pick, lineage and elapsed): wall time
between consecutive evaluations of one process, summed over the processes of a run along the lineage that produced
the policy, cut at the step budget of each stage, evaluations included, plus the same for every earlier stage up to
the step at which the next stage started (global step minus stage step of the first evaluation). Nothing is
extrapolated: a policy whose checkpoint lies beyond the frozen training record is not drawn and is named on the console.

1 Dec 2026: the legend names the propagation model ("range-independent model", "range-dependent model"); the hour
axis of Fig. "computebench" is the cube-root axis of the training panels (one scale for training time in both
figures), from BENCH_X0 h; panel (b) of Fig. "computebench" starts at 100 % with a line at 100 % named "Direct
transit to the source"; tick labels at 8 pt. No value is changed.

6 Dec 2026: Fig. "compute": Stage 4A and Stage 4B are named Stage 3B and Stage 2B (cur5_common.STAGE_NAME); the
curves of (b) are named by their training path (cur5_common.path_label: "Stage 2 only", "Stages 2 -> 3", "Stage 3
only", "Stage 3B only"); no "Single seed" legend entry (the caption names the thin lines). Fig. "computebench" is
redesigned (draw_benchmark_pair): no S2-ablation or S3-ablation points; one value per policy and site group, colour
= policy (ARM_STYLE; the site-specific suites black), shape = site group (REGIME_MARKER, as in the map), the
all-sites value a filled ALL_SITES_MARKER and the four site groups hollow; the reference lines are named in the
legend. Values: the mean over seeds of Table "benchmark" (paper_bench.json, stages.<arm>.scopes.<scope>:
capture_pct.mean and 100 x median_multiple.mean) for the multi-site policies, the same statistic of
paper_sitespec.json for the suites.

Reads   the frozen training record (default of paper_budget.py; MARLIN_RECORD_ROOT overrides), the benchmark records
        under output/benchmark_cur5 and output/benchmark_cur5_mismatch with their provenance files, and
        output/paper_budget.json for a check of the hours (chain_hours) where it exists.
Writes  figures/generated/paper_compute.{pdf,png}, the panels paper_compute_{a,b,c}.{pdf,png} and
        paper_compute_panels.tex in the manuscript folder; <manuscript>/numbers_paper_figcompute.tex (prefix pfc);
        output/paper_compute.json (every drawn value and the checks of the statements on time).
Run     python experiments/paper_c/figures/fig_paper_compute.py        (no arguments; re-run when records arrive)
"""
from __future__ import annotations

import json
import math
import re
import statistics as S
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# hour axis of the two training panels (26 Nov 2026): cube root, between linear and logarithmic
HOUR_FWD = np.cbrt
HOUR_INV = lambda x: np.power(x, 3)  # noqa: E731
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from style import COLUMN_WIDTH_IN, INK, MUTED, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

import paper_budget as B  # noqa: E402   (loaders and the time rule; importing runs nothing)
import paper_records as R  # noqa: E402
from cur5_common import (ABLATION_COLOR, ALL_SITES_LABEL, ALL_SITES_MARKER, ARM_STYLE, CRW_COLOR, CRW_DASH,  # noqa: E402
                         PATTERN_GREY, PATTERN_STYLE, REGIME_LABEL, REGIME_MARKER, STAGE_NAME, SUITE_COLOR, TRANSIT_COLOR,
                         label_color, msize, path_label)

NAME = "paper_compute"
PAPER = OUT.parents[1]
OUT_JSON = PAPER_C / "output" / "paper_compute.json"
OUT_TEX = PAPER / "numbers_paper_figcompute.tex"
BUDGET_JSON = PAPER_C / "output" / "paper_budget.json"

# Colours and dash patterns of Fig. "budget": one colour per starting point. 1 Dec 2026: panel (a) no longer colours by
# starting point (one blue for Stages 2 and 3, a navy and a sky blue for 4A and 4B). Every arm takes its colour from the
# one palette of cur5_common.py (ARM_STYLE, ABLATION_COLOR), the same as in Figs. "benchmark", "sitedep", "budget" and
# panel (b); the line width (bold range-dependent, thin range-independent) and the dash pattern are unchanged. The notes
# below describe the earlier colours.
S2C, S3C, S4AC, S4BC = (ARM_STYLE[a]["color"] for a in ("S2", "S3", "S4a", "S4b"))
F2DC = ARM_STYLE["S3f2d"]["color"]
# Stage 4a and Stage 4b (22 Nov 2026): Fig. "budget" does not draw them, so they keep the convention of this panel
# (the curriculum is blue, solid; bold range-dependent, thin range-independent) in two other shades of that blue, with
# a direct label each: a dark navy for Stage 4a (bold, beside the bold mid-blue of Stage 3) and the sky blue of Stage 4b
# in Fig. "benchmark" (ARM_STYLE["S4b"], also its marker colour in panel (b)) for Stage 4b (thin, beside Stage 2).
# 27 Nov 2026 (reviewer): the Stage 4B mean ran under the bold Stage 3 mean and could not be traced; it is dashed and drawn on top
ARM_DASH = {"S2": "-", "S3": "-", "S4a": "-", "S4b": (0, (4.0, 1.6)), "S3f2d": (0, (3.2, 1.0)), "S2d": (0, (1.0, 0.9)),
            "S3d": (0, (1.0, 0.9)), "S4ad": (0, (3.6, 1.0, 1.0, 1.0))}
# arm: colour, range-dependent evaluation, name in the paper
# 6 Dec 2026: stages by STAGE_NAME (Stage 4A is Stage 3B, Stage 4B is Stage 2B), the other runs by their training path
CURVES = {"S2": (S2C, False, STAGE_NAME["S2"]), "S3": (S3C, True, STAGE_NAME["S3"]), "S2d": (ABLATION_COLOR, False, path_label("S2d")),
          "S3d": (ARM_STYLE["S3d"]["color"], True, path_label("S3d")), "S3f2d": (F2DC, True, path_label("S3f2d")),
          "S4a": (S4AC, True, STAGE_NAME["S4a"]), "S4b": (S4BC, False, STAGE_NAME["S4b"])}
# 25 Nov 2026: "Stage 4 range-dependent" is named Stage 4A and "Stage 4 range-independent" Stage 4B. An arm drawn in the
# ablation panel once its record exists (training() does not load it yet): S4-ablation, Stage 4A from random
# initialisation (five seeds prepared; NOT launched as of 26 Nov 2026), the comparison for Stage 4A in panel (a). Its
# colour differs from the vermilion of S2d and S3d because its seed lines would run over those of S3d; its name goes in
# the empty lower right corner of panel (b), reserved for it (ablation_labels).
CURVES_LATER = {"S4ad": (ARM_STYLE["S4ad"]["color"], True, path_label("S4ad"))}   # 1 Dec 2026: the ablation colour, its own dash (ARM_DASH)
LAST_STAGES = ("S4a", "S4b")     # drawn since 22 Nov 2026; the arms before them are unchanged
PARENT = {"S1": "S0", "S2": "S1", "S3": "S2", "S4a": "S3", "S4b": "S2", "S3f2d": "S2d"}
# Stage 0 and Stage 1 of the curriculum, each evaluated in its own setting: colour (a grey tone), dash pattern of the
# mean, the stage that follows (the hand-over), name in the paper, setting as named in the legend
PRE = {"S0": (ARM_STYLE["S0"]["color"], (0, (4.2, 1.1, 1.0, 1.1)), "S1", "Stage 0", "spherical spreading"),
       "S1": (ARM_STYLE["S1"]["color"], (0, (6.0, 1.6)), "S2", "Stage 1", "range-independent model, ATL3")}
PRE_LABEL = {"S0": "#6B6B6B", "S1": "#3F3F3F"}      # direct labels: the tone of Stage 0 darkened for 8 pt text (contrast 5:1 on white)
# benchmark arm of paper_records -> arm of paper_budget, colour, name in the paper. Panel (b), 21 Nov 2026: one blue for
# the four curriculum stages left a cluster between 60 and 200 h that was told apart by marker shape alone. The markers
# of Stage 2, Stage 3, Stage 4a and Stage 4b now carry the stage colours of Fig. "benchmark" (ARM_STYLE of cur5_common.py,
# as read by fig_paper_bench.py), so that one stage has one colour and one marker in both figures; Stage 3 keeps the
# blue of panel (a). S2d and S3d are not in Fig. "benchmark" and keep the vermilion of random initialisation of panel
# (a). Panel (a) (CURVES, PRE) is untouched: there colour is the starting point, as in Fig. "budget".
def stage_color(arm: str) -> str:
    return ARM_STYLE[arm]["color"]


# Marker shapes of panel (b), those of Fig. "benchmark" (fig_paper_bench.MARKER, the same override): ARM_STYLE of
# cur5_common.py except Stage 4b, whose plus ("P") cannot be told filled from half-filled or open (referee, 22 Nov 2026);
# Stage 4b takes the up-pointing triangle, which no other marker of the two figures uses.
MARKER = {**{a: v["marker"] for a, v in ARM_STYLE.items()}, "S4b": "^"}


BENCH = {"s2": ("S2", stage_color("S2"), STAGE_NAME["S2"]), "s3": ("S3", stage_color("S3"), STAGE_NAME["S3"]),
         "s4a": ("S4a", stage_color("S4a"), STAGE_NAME["S4a"]), "s4b": ("S4b", stage_color("S4b"), STAGE_NAME["S4b"]),
         "s2d": ("S2d", ABLATION_COLOR, path_label("S2d")), "s3d": ("S3d", ARM_STYLE["S3d"]["color"], path_label("S3d"))}
assert all(stage_color(a) == CURVES[a][0] for a in ("S2", "S3", "S4a", "S4b")), "a stage has two colours in panels (a) and (b)"
SET_TAG, SET_SEEDS, SET_MARKER = "s3x0", (42, 43, 44), "h"
Z = 1.959963984540054
RAW = {"SetsNote"}      # macros written without \\xspace (a note appended to a word)
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def tint(color: str, keep: float = 0.5) -> str:
    """The colour mixed with white (range-independent stages are drawn pale)."""
    return to_hex(1 - (1 - np.array(to_rgb(color))) * keep)


def wilson(k: int, n: int) -> tuple[float, float]:
    p, d = k / n, 1 + Z * Z / n
    c, h = (p + Z * Z / (2 * n)) / d, Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


# ------------------------------------------------------------------------------------------------ training record
class Record:
    """Runs of the frozen training record with the lineage and time rules of paper_budget.py."""

    def __init__(self) -> None:
        if not B.T7.exists():
            raise SystemExit(f"the training record {B.T7} is not mounted; nothing written")
        self.const = B.builder_constants()
        self._runs: dict = {}

    def run(self, arm: str, seed: int) -> dict | None:
        key = (arm, seed)
        if key not in self._runs:
            got = B.pick(arm, seed)
            if got is None:
                self._runs[key] = None
            else:
                sc = B.stage_config(arm)
                ln = B.lineage(got["rows"], sc["n_envs"])
                self._runs[key] = {
                    "node": got["node"], "config": sc, "lineage": ln, "threshold_step": next((r["step"] for r in ln["rows"] if r["promoted"]), None),
                    "budget": self.const["RI_CAP"] if arm == "S4b" else sc["timesteps"],      # as paper_budget.analyse
                    "prior": got["rows"][0]["gstep"] - got["rows"][0]["step"],                 # global steps before this stage
                    "reached": max(r["step"] for r in ln["rows"]), "grid": B.on_grid(ln["rows"], sc["eval_freq"])}
        return self._runs[key]

    def stage_hours(self, arm: str, seed: int, step: float) -> float:
        """Recorded hours of one stage up to a stage step (a stage that ends at promotion has no budget cut)."""
        r = self.run(arm, seed)
        upto = step if r["config"]["early_stop"] else min(step, r["budget"])
        return B.elapsed(r["lineage"]["intervals"], upto)["seconds"] / 3600

    def prefix(self, arm: str, seed: int) -> float:
        """Recorded hours of every earlier stage, each up to the step at which the next stage started."""
        par = PARENT.get(arm)
        if par is None:
            return 0.0
        steps = self.run(arm, seed)["prior"] - self.run(par, seed)["prior"]
        assert 0 < steps <= self.run(par, seed)["reached"], (arm, seed, steps)
        return self.prefix(par, seed) + self.stage_hours(par, seed, steps)

    def handover_step(self, arm: str, seed: int) -> int:
        """Step of the parent stage at which this stage started."""
        return self.run(arm, seed)["prior"] - self.run(PARENT[arm], seed)["prior"]

    def hours(self, arm: str, seed: int, step: float) -> float:
        return self.prefix(arm, seed) + self.stage_hours(arm, seed, step)


def training(rec: Record) -> dict:
    """Per arm and seed: evaluations on the grid with cumulative hours; the mean curve at equal steps."""
    out = {}
    for arm, (_, rd, name) in CURVES.items():
        seeds = {}
        for seed in B.SEEDS:
            r = rec.run(arm, seed)
            if r is None:
                continue
            steps = [st for st in r["grid"] if st <= r["budget"]]
            pre = rec.prefix(arm, seed)
            thr = r["threshold_step"] if r["threshold_step"] is not None and r["threshold_step"] <= r["budget"] else None
            seeds[seed] = {"node": r["node"], "hours_before": pre, "steps": steps, "success": [r["grid"][st] for st in steps],
                           "hours": [pre + rec.stage_hours(arm, seed, st) for st in steps], "reached_step": r["reached"],
                           "threshold_step": thr, "handover_step": rec.handover_step(arm, seed) if arm in PARENT else None}
        ef, bud = rec.run(arm, B.SEEDS[0])["config"]["eval_freq"], rec.run(arm, B.SEEDS[0])["budget"]
        mean = {"steps": [], "hours": [], "level": [], "seeds": []}
        if len(seeds) == len(B.SEEDS):
            # 22 Nov 2026: the seeds that reached the step budget, to the budget, when at least three did (Stage 4a: four,
            # as in Table "stages"); otherwise all seeds to their last common step. The curve is drawn at the MEDIAN hours
            # of those seeds: a seed whose earlier stage handed over at promotion (seed 45 in Stage 2 and Stage 3) starts
            # far earlier, and the mean of the hours placed the curve away from every other seed.
            full = [sd for sd, s in seeds.items() if s["reached_step"] >= bud]
            use = full if len(full) >= 3 else list(seeds)
            last = min(min(seeds[sd]["reached_step"] for sd in use) // ef * ef, bud)
            mean["seeds"] = use
            for st in range(B.WINDOW * ef, int(last) + 1, ef):
                lv = [B.level(dict(zip(seeds[sd]["steps"], seeds[sd]["success"])), st, reached=seeds[sd]["reached_step"]) for sd in use]
                if all(v is not None for v in lv):
                    mean["steps"].append(st)
                    mean["level"].append(S.mean(lv))
                    mean["hours"].append(S.median(rec.hours(arm, sd, st) for sd in use))
        out[arm] = {"name": name, "range_dependent": rd, "budget": bud, "eval_freq": ef, "seeds": seeds, "mean": mean}
    return out


def pretraining(rec: Record) -> dict:
    """Stage 0 and Stage 1 per seed: grid evaluations up to the hand-over with cumulative hours; the mean at equal steps.

    The mean is over the single evaluations of the five seeds at each step all five reached (no window: the stages
    hold too few evaluations for the level of the nine-site stages). A seed that cannot be placed on the chain is
    left out and named; without all five seeds no mean is drawn.
    """
    out = {}
    for arm, (_, _, child, name, setting) in PRE.items():
        seeds = {}
        for seed in B.SEEDS:
            r, c = rec.run(arm, seed), rec.run(child, seed)
            if r is None or c is None:
                print(f"  NOT DRAWN {name} seed {seed}: no record of {'the stage' if r is None else 'the stage that follows'}")
                continue
            hand = rec.handover_step(child, seed)
            if not 0 < hand <= r["reached"]:
                print(f"  NOT DRAWN {name} seed {seed}: the next stage started at step {hand:,}, outside the record ({r['reached']:,} steps)")
                continue
            steps = [st for st in r["grid"] if st <= hand]
            pre = rec.prefix(arm, seed)
            thr = r["threshold_step"] if r["threshold_step"] is not None and r["threshold_step"] <= hand else None
            seeds[seed] = {"node": r["node"], "hours_before": pre, "steps": steps, "success": [r["grid"][st] for st in steps],
                           "hours": [pre + rec.stage_hours(arm, seed, st) for st in steps], "reached_step": r["reached"],
                           "threshold_step": thr, "handover_step": hand, "hours_to_handover": rec.stage_hours(arm, seed, hand),
                           "handed_over_at_promotion": thr is not None and thr == hand}
        mean = {"steps": [], "hours": [], "level": []}
        if len(seeds) == len(B.SEEDS):
            for st in sorted(set.intersection(*(set(s["steps"]) for s in seeds.values()))):
                mean["steps"].append(st)
                mean["level"].append(S.mean(s["success"][s["steps"].index(st)] for s in seeds.values()))
                mean["hours"].append(S.median(s["hours"][s["steps"].index(st)] for s in seeds.values()))
        sc = rec.run(arm, B.SEEDS[0])["config"]
        out[arm] = {"name": name, "setting": setting, "eval_freq": sc["eval_freq"], "seeds": seeds, "mean": mean,
                    "mean_rule": "mean over the five seeds of the single evaluations at each common step",
                    "threshold_captures": B.wilson_captures(sc["success_threshold"], sc["n_eval_episodes"])}
    return out


def pre_share(rec: Record, P: dict) -> dict:
    """Per seed: hours of Stage 0 plus Stage 1 as a share of the hours of the whole chain to the Stage 3 budget."""
    out = {}
    for seed in B.SEEDS:
        r3 = rec.run("S3", seed)
        if r3 is None or r3["reached"] < r3["budget"] or any(seed not in P[a]["seeds"] for a in PRE):
            continue
        pre = sum(P[a]["seeds"][seed]["hours_to_handover"] for a in PRE)
        chain = rec.hours("S3", seed, r3["budget"])
        out[seed] = {"stage0_stage1_hours": pre, "chain_hours_at_stage3_budget": chain, "share_pct": 100 * pre / chain}
    return out


def check_pre_against_budget_json(P: dict) -> str:
    """Stage 0 and Stage 1 as drawn against output/paper_budget.json, the source of the macros pgHrsSzero, pgHrsSone,
    pgThrSzeroRange, pgThrSoneRange and pgHrsPreCurRange that the text of the figure uses (so they must agree)."""
    if not BUDGET_JSON.exists():
        return "output/paper_budget.json is absent: no check of Stage 0 and Stage 1"
    J = json.loads(BUDGET_JSON.read_text())
    worst = 0.0
    for arm in PRE:
        for seed, s in P[arm]["seeds"].items():
            worst = max(worst, abs(s["hours_to_handover"] - J["compute"]["arms"][arm]["hours_by_seed"][str(seed)]))
            assert s["handover_step"] == J["threshold"][arm]["by_seed"][str(seed)], (arm, seed, "hand-over is not the promotion step of paper_budget.json")
    assert worst < 0.01, f"Stage 0 or Stage 1 hours differ from output/paper_budget.json by {worst:.3f} h"
    return (f"Stage 0 and Stage 1: hand-over at the promotion step and hours as in output/paper_budget.json "
            f"({sum(len(P[a]['seeds']) for a in PRE)} runs, largest difference {worst:.4f} h)")


def check_last_stages_against_budget_json(rec: Record, T: dict) -> dict:
    """Stage 4a and Stage 4b as drawn against output/paper_budget.json (arms.<arm>.seeds.<seed>.hours: the hours of the
    stage alone, to min(budget, reached step)). The hours of the stage at the last drawn step (drawn hours minus the
    hours of the earlier stages) must equal them when that step is the step of paper_budget.json; otherwise a seed at
    the budget is compared at the budget. A disagreement stops the script (no tolerance beyond 0.01 h)."""
    out: dict = {"source": str(BUDGET_JSON), "rule": "stage hours at the last drawn step against arms.<arm>.seeds.<seed>.hours; "
                 "at the budget where the steps differ", "by_arm": {}}
    if not BUDGET_JSON.exists():
        out["note"] = "output/paper_budget.json is absent: no check of Stage 4a and Stage 4b"
        return out
    J = json.loads(BUDGET_JSON.read_text())
    bad = []
    for arm in LAST_STAGES:
        A, ja = T[arm], J["arms"][arm]
        assert ja["budget"] == A["budget"], (arm, ja["budget"], A["budget"])
        rows = {}
        for seed, s in A["seeds"].items():
            js = ja["seeds"].get(str(seed))
            if js is None:
                bad.append(f"{arm} seed {seed}: not in paper_budget.json")
                continue
            their_step = min(A["budget"], js["reached_step"])
            last = s["steps"][-1]
            if last == their_step:
                mine, how = s["hours"][-1] - s["hours_before"], "last drawn step"
            elif js["at_budget"] and s["reached_step"] >= A["budget"]:
                mine, how = rec.stage_hours(arm, seed, A["budget"]), "at the budget"
            else:
                bad.append(f"{arm} seed {seed}: last drawn step {last:,} and step {their_step:,} of paper_budget.json differ, seed short of the budget")
                continue
            rows[seed] = {"compared": how, "last_drawn_step": last, "budget_json_step": their_step, "stage_hours": mine,
                          "budget_json_hours": js["hours"], "difference_hours": mine - js["hours"],
                          "cumulative_hours_at_last_drawn_step": s["hours"][-1], "at_budget": s["reached_step"] >= A["budget"]}
            if abs(mine - js["hours"]) >= 0.01:
                bad.append(f"{arm} seed {seed}: {mine:.4f} h here, {js['hours']:.4f} h in paper_budget.json ({how})")
        out["by_arm"][arm] = rows
    assert not bad, "Stage 4a or Stage 4b disagree with output/paper_budget.json: " + "; ".join(bad)
    worst = max(abs(v["difference_hours"]) for r in out["by_arm"].values() for v in r.values())
    out["summary"] = (f"Stage 4a and Stage 4b: stage hours as in output/paper_budget.json "
                      f"({sum(len(r) for r in out['by_arm'].values())} runs, largest difference {worst:.4f} h)")
    return out


def check_against_budget_json(rec: Record) -> str:
    """The hours of this script against output/paper_budget.json (the same rule, so they must agree)."""
    if not BUDGET_JSON.exists():
        return "output/paper_budget.json is absent: no check of the hours"
    J = json.loads(BUDGET_JSON.read_text())
    ch, cs = J["compute"]["chain_hours"], J["comparisons"]["fidelity_common_step"]
    worst = 0.0
    for seed in B.SEEDS:
        c = ch[str(seed)]
        for mine, theirs in ((rec.prefix("S3", seed), c["hours_before_stage3"]), (rec.hours("S3", seed, cs), c["hours_at_common_step"]),
                             (rec.hours("S3", seed, rec.run("S3", seed)["budget"]), c["hours_at_stage3_budget"]),
                             (rec.hours("S3d", seed, cs), c["stage3d_hours_at_common_step"]),
                             (rec.hours("S3f2d", seed, cs), c["stage3from2d_hours_at_common_step"])):
            worst = max(worst, abs(mine - theirs))
    assert worst < 0.01, f"hours differ from output/paper_budget.json by {worst:.3f} h: re-run paper_budget.py on the same record"
    return f"hours agree with output/paper_budget.json (chain_hours, 25 values, largest difference {worst:.4f} h)"


# ------------------------------------------------------------------------------------------------ benchmark
def checkpoint_global(meta: dict, label: str, prior: int) -> tuple[int | None, str]:
    """Global step of a benchmarked checkpoint from its provenance file, and the field that gave it."""
    src = str(meta.get("source", ""))
    m = re.search(r"(?:ckpt|model_cap|model_plateau)_(\d+)", src)
    if m:
        return int(m.group(1)), "step in the file name of the checkpoint"
    st = meta.get("stage_state") or {}
    if st.get("final_global_timesteps") and "model.zip" in src:
        return int(st["final_global_timesteps"]), "stage_state.final_global_timesteps"
    if meta.get("progress_at_copy"):
        return int(meta["progress_at_copy"]["global_step"]), "progress_at_copy.global_step"
    m = re.search(r'"global_step":\s*(\d+)', str(meta.get("node_state", "")))
    if m:
        return int(m.group(1)), "node_state.global_step"
    m = re.search(r"_at(\d+)M$", label)
    if m:
        return prior + int(m.group(1)) * 1_000_000, "step in the label"
    return None, "no step in the provenance file"


def policy_point(rec: Record, arm_key: str, seed: int, label: str, path: Path, models: Path, kind: str) -> dict | None:
    """One benchmarked generalised policy: captures of 900 episodes and the recorded hours of its checkpoint."""
    arm, _, name = BENCH[arm_key]
    d = R.load(path)
    if len(d) < 900:
        return None
    r = rec.run(arm, seed)
    meta = {}
    if (models / f"{label}.json").exists():
        meta = json.loads((models / f"{label}.json").read_text())
    if not meta.get("progress_at_copy") and (models / f"{label}.progress.json").exists():
        meta["progress_at_copy"] = json.loads((models / f"{label}.progress.json").read_text())
    if r is None:
        print(f"  NOT DRAWN {label}: no run of {arm} seed {seed} in the training record")
        return None
    g, how = checkpoint_global(meta, label, r["prior"])
    if g is None:
        print(f"  NOT DRAWN {label}: {how}")
        return None
    step = g - r["prior"]
    if step <= 0 or min(step, r["budget"]) > r["reached"] + r["config"]["rollout"]:
        print(f"  NOT DRAWN {label}: checkpoint at stage step {step:,} lies outside the training record of the run ({r['reached']:,} steps); "
              "hours are not extrapolated (set MARLIN_RECORD_ROOT to a later copy of the record)")
        return None
    k = sum(1 for e in d.values() if e["success"])
    lo, hi = wilson(k, len(d))
    if kind != "part":       # at the step budget of the last stage (within one policy update), or short of it
        kind = "final" if step >= r["budget"] - r["config"]["rollout"] else "earlier"
    return {"kind": kind, "arm": arm_key, "name": name, "seed": seed, "label": label, "record": str(path), "episodes": len(d), "captures": k,
            "capture_pct": 100 * k / len(d), "lo": lo, "hi": hi, "stage_step": int(step), "step_from": how, "node": r["node"],
            "hours_before": rec.prefix(arm, seed), "hours": rec.hours(arm, seed, step)}


RANDOM_INIT = ("s2d", "s3d")    # arms whose final record paper_records.policies() does not look up (ARMS suffix None)


def complete(path: Path) -> int:
    """Episodes in a benchmark record; 0 when it is absent or still being written (not yet valid JSON)."""
    try:
        return len(json.loads(path.read_text())["episodes"]) if path.exists() else 0
    except (ValueError, KeyError):
        return 0


def policy_list() -> list[dict]:
    """paper_records.policies(), plus the record of the final policy of S2d and S3d where it is complete (900 episodes):
    benchmark_cur5_mismatch/cur5_<arm>_seed<S>_final__nominal.json, which replaces the earlier record of that seed
    (benchmark_cur5/cur5_<arm>_seed<S>__ch6.json). Whether a policy is drawn filled or open is decided by policy_point
    from the step of its checkpoint, not from the file name."""
    out = list(R.policies())
    for arm in RANDOM_INIT:
        for seed in range(42, 47):
            f = R.MM / f"cur5_{arm}_seed{seed}_final__nominal.json"
            n = complete(f)
            if n < 900:
                continue
            q = {"arm": arm, "stage": R.ARMS[arm][0], "seed": seed, "label": f.name.split("__")[0], "path": str(f), "final": True, "n": n}
            i = next((k for k, p in enumerate(out) if p["arm"] == arm and p["seed"] == seed), None)
            if i is None:
                out.append(q)
            else:
                print(f"  {q['label']}: final record replaces {out[i]['label']}")
                out[i] = q
    return out


def benchmark(rec: Record) -> dict:
    pts = []
    for p in policy_list():
        models = (R.MM if p["final"] else R.BENCH) / "models"
        q = policy_point(rec, p["arm"], p["seed"], p["label"], Path(p["path"]), models, "")
        if q:
            q["final_record"] = bool(p["final"])
            pts.append(q)
    # policies at a fixed part of the step budget (half of it): picked up when their records exist
    for f in sorted(R.MM.glob("cur5_s*_seed*_at*M__nominal.json")):
        # half-budget records only (15 M of Stage 3, 125 M of Stage 2, 100 M of Stage 4b); the Stage 4a records at
        # two thirds of the budget (cur5_s4a_seed*_at20M, 20 Nov 2026) are reported in the text, not drawn as "half"
        m = re.fullmatch(r"cur5_(s2|s3|s4b)_seed(\d+)_at(15|125|100)M__nominal\.json", f.name)
        if not m:
            continue
        q = policy_point(rec, m.group(1), int(m.group(2)), f.name.split("__")[0], f, R.MM / "models", "part")
        if q:
            q["label_steps_M"] = int(m.group(3))
            pts.append(q)
    # sets of nine domain-specific policies, the site given
    import paper_sitespec as PS   # noqa: PLC0415  (imports scipy; the cost rule of the site-specific section)

    def load_sets(tag: str) -> list:
        """Sets of nine policies of one family: the record of the final policies if complete, else the earlier one."""
        sets = []
        for seed in SET_SEEDS:
            st = PS.load_latest_set(tag, seed, "own")
            if st is None:
                continue
            src = json.loads((Path(st["experts"]) / "sources.json").read_text())["sites"]
            per, extended = {}, []
            for site in R.SITES:
                c = PS.chain_cost(src[site]["source"], src[site]["global_step"], [f"cur5_s0x_{site}"])
                per[site] = {"hours": c["hours"], "steps": c["steps"], "last_stage_steps": c["last_stage_steps"], "last_stage_budget": c["last_stage_budget"]}
                extended += [f"{site}/{x['stage']}" for x in c["stages"] if x["extended_past_last_evaluation"]]
            if extended:
                print(f"  NOT USED {st['label']}: checkpoints beyond the last evaluation of the training record ({', '.join(extended)}); "
                      "hours are not extrapolated (set MARLIN_RECORD_ROOT to a later copy of the record)")
                continue
            k = sum(1 for e in st["rec"].values() if e["success"])
            lo, hi = wilson(k, len(st["rec"]))
            last = [v["last_stage_steps"] for v in per.values()]
            sets.append({"kind": "final" if st["final"] else "earlier", "seed": seed, "label": st["label"], "record": st["file"], "episodes": len(st["rec"]),
                         "captures": k, "capture_pct": 100 * k / len(st["rec"]), "lo": lo, "hi": hi, "hours": sum(v["hours"] for v in per.values()),
                         "steps": sum(v["steps"] for v in per.values()), "site": per, "last_stage_steps_range": [min(last), max(last)]})
        return sets

    refs = {}
    for key in ("spiral", "crw"):
        d = R.method(key)
        k = sum(1 for e in d.values() if e["success"])
        refs[key] = {"episodes": len(d), "captures": k, "capture_pct": 100 * k / len(d)}
    return {"policies": pts, "sets": load_sets(SET_TAG), "sets_stage4b": load_sets("s4bx0"), "references": refs}


# ------------------------------------------------------------------------------------------------ statements on time
def statements(rec: Record, T: dict, Bm: dict) -> dict:
    """The numbers behind the three statements on time in the text (reported, and written to the JSON)."""
    out: dict = {}
    # 1. chain against S3d at the largest Stage 3 step common to S3, S3d and S3 (from S2d)
    cs = int(min(min(s["reached_step"] for a in ("S3", "S3d", "S3f2d") for s in T[a]["seeds"].values()) // T["S3"]["eval_freq"] * T["S3"]["eval_freq"],
                 T["S3"]["budget"]))
    lvl = lambda arm, seed, st: B.level(dict(zip(T[arm]["seeds"][seed]["steps"], T[arm]["seeds"][seed]["success"])), st,  # noqa: E731
                                        reached=T[arm]["seeds"][seed]["reached_step"])
    per = {}
    for seed in B.SEEDS:
        hc, hd = rec.hours("S3", seed, cs), rec.hours("S3d", seed, cs)
        # the chain at the hours at which the S3d record of the same seed ends: last grid evaluation at or before them
        end_d = T["S3d"]["seeds"][seed]["hours"][-1]
        st_eq = max([st for st, h in zip(T["S3"]["seeds"][seed]["steps"], T["S3"]["seeds"][seed]["hours"]) if h <= end_d], default=None)
        per[seed] = {"chain_hours": hc, "random_hours": hd, "chain_minus_random_hours": hc - hd, "chain_level": lvl("S3", seed, cs),
                     "random_level": lvl("S3d", seed, cs), "nodes": [T["S3"]["seeds"][seed]["node"], T["S3d"]["seeds"][seed]["node"]],
                     "random_record_end_hours": end_d, "random_level_at_end": lvl("S3d", seed, T["S3d"]["seeds"][seed]["steps"][-1]),
                     "chain_step_at_those_hours": st_eq, "chain_level_at_those_hours": lvl("S3", seed, st_eq) if st_eq else None,
                     "chain_first_evaluation_hours": T["S3"]["seeds"][seed]["hours"][0], "chain_first_evaluation": T["S3"]["seeds"][seed]["success"][0]}
    out["chain_against_random"] = {
        "common_step": cs, "by_seed": per, "difference_hours": B.tci([v["chain_minus_random_hours"] for v in per.values()]),
        "chain_hours_range": [min(v["chain_hours"] for v in per.values()), max(v["chain_hours"] for v in per.values())],
        "random_hours_range": [min(v["random_hours"] for v in per.values()), max(v["random_hours"] for v in per.values())],
        "chain_level_mean": S.mean(v["chain_level"] for v in per.values()), "random_level_mean": S.mean(v["random_level"] for v in per.values()),
        "seeds_chain_faster": sum(v["chain_minus_random_hours"] < 0 for v in per.values()),
        "lowest_chain_evaluation": min(min(s["success"]) for s in T["S3"]["seeds"].values()),
        "highest_random_evaluation": max(max(s["success"]) for s in T["S3d"]["seeds"].values())}
    # 2. the final Stage 3 policy against the final Stage 2 policy of the same seed, on the benchmark
    fin = {(p["arm"], p["seed"]): p for p in Bm["policies"] if p["kind"] == "final"}
    pairs = {}
    for seed in B.SEEDS:
        a, b = fin.get(("s3", seed)), fin.get(("s2", seed))
        if a and b:
            pairs[seed] = {"capture_difference": a["capture_pct"] - b["capture_pct"], "hours_difference": a["hours"] - b["hours"],
                           "stage3_hours": rec.stage_hours("S3", seed, rec.run("S3", seed)["budget"]), "stage3_policy_hours": a["hours"],
                           "stage2_policy_hours": b["hours"], "stage2_handover_step": rec.handover_step("S3", seed),
                           "stage2_policy_step": b["stage_step"]}
    if len(pairs) >= 2:
        out["stage3_against_stage2"] = {"by_seed": pairs, "capture_difference": B.tci([v["capture_difference"] for v in pairs.values()]),
                                        "hours_difference": B.tci([v["hours_difference"] for v in pairs.values()]),
                                        "seeds_stage3_from_the_benchmarked_stage2_policy":
                                            sum(abs(v["stage2_handover_step"] - v["stage2_policy_step"]) < 1e6 for v in pairs.values())}
    # 3. one generalised Stage 3 policy against the set of nine domain-specific policies of the same seed
    for key, sets, arm in (("sets_against_generalised", Bm["sets"], "s3"), ("sets_against_generalised_stage4b", Bm["sets_stage4b"], "s4b")):
        ratio = {}
        for s in text_sets(sets):
            g = fin.get((arm, s["seed"]))
            if g:
                ratio[s["seed"]] = {"set_hours": s["hours"], "generalised_hours": g["hours"], "ratio": s["hours"] / g["hours"],
                                    "generalised_share_pct": 100 * g["hours"] / s["hours"], "set_kind": s["kind"],
                                    "set_steps": s["steps"], "capture_difference": s["capture_pct"] - g["capture_pct"]}
        out[key] = ratio
    return out


# ------------------------------------------------------------------------------------------------ macros
def text_sets(sets: list) -> list:
    """The sets a sentence describes: those of final policies when any exist, otherwise the earlier ones (never a mixture)."""
    return [s for s in sets if s["kind"] == "final"] or list(sets)


def rng(v, nd: int = 0) -> str:
    a, b = f"{min(v):.{nd}f}", f"{max(v):.{nd}f}"
    return a if a == b else f"{a} to {b}"


def macros(T: dict, Bm: dict, C: dict) -> tuple[dict, dict]:
    M: dict[str, str] = {}
    F: dict[str, bool] = {}
    by = lambda arm, kind="final": [p for p in Bm["policies"] if p["arm"] == arm and p["kind"] == kind]  # noqa: E731
    for arm, stem in (("s2", "Stwo"), ("s3", "Sthree"), ("s4a", "SfourA"), ("s4b", "SfourB")):
        ps = by(arm)
        if ps:
            M[f"{stem}Hours"], M[f"{stem}Cap"], M[f"{stem}N"] = rng([p["hours"] for p in ps]), rng([p["capture_pct"] for p in ps]), WORDS[len(ps)]
    for arm, stem in (("s2d", "StwoD"), ("s3d", "SthreeD")):
        ps = by(arm, "earlier") + by(arm)
        if ps:
            M[f"{stem}Hours"], M[f"{stem}Cap"], M[f"{stem}N"] = rng([p["hours"] for p in ps]), rng([p["capture_pct"] for p in ps]), WORDS[len(ps)]
    part = [p for p in Bm["policies"] if p["kind"] == "part"]
    F["HavePart"] = bool(part)
    for arm, stem in (("s2", "StwoPart"), ("s3", "SthreePart")):
        ps = [p for p in part if p["arm"] == arm]
        if ps:
            M[f"{stem}Hours"], M[f"{stem}Cap"], M[f"{stem}N"] = rng([p["hours"] for p in ps]), rng([p["capture_pct"] for p in ps]), WORDS[len(ps)]
    use = text_sets(Bm["sets"])
    F["HaveSets"] = bool(use)
    F["SetsFinal"] = bool(use) and use[0]["kind"] == "final"
    F["SetsAllFinal"] = bool(Bm["sets"]) and all(s["kind"] == "final" for s in Bm["sets"])
    if use:
        M["SetHours"], M["SetCap"] = rng([s["hours"] for s in use]), rng([s["capture_pct"] for s in use])
        M["SetSeeds"] = "one seed" if len(use) == 1 else f"{WORDS[len(use)]} seeds"
        M["SetsNote"] = "" if F["SetsFinal"] else " (interim)"      # appended to a noun without a space; no \\xspace
    sg, sb = C["sets_against_generalised"], C["sets_against_generalised_stage4b"]
    if sg:
        M["SetRatio"] = rng([v["ratio"] for v in sg.values()], 1)
        M["GenSharePct"] = rng([v["generalised_share_pct"] for v in sg.values()])
        M["SetGainPts"] = rng([v["capture_difference"] for v in sg.values()])
    if sb:
        M["SetRatioFourB"] = rng([v["ratio"] for v in sb.values()], 1)
        M["GenSharePctFourB"] = rng([v["generalised_share_pct"] for v in sb.values()])
    if sg and sb:
        M["GenSharePctBoth"] = rng([v["generalised_share_pct"] for v in list(sg.values()) + list(sb.values())])
    if "stage3_against_stage2" in C:
        P = C["stage3_against_stage2"]
        M["SthreeExtraHours"] = rng([v["hours_difference"] for v in P["by_seed"].values()])
        M["SthreeExtraHoursMean"] = f"{P['hours_difference']['mean']:.0f}"
        M["PairN"] = WORDS[len(P["by_seed"])]
    K = C["chain_against_random"]
    M["ChainFasterSeeds"] = WORDS[K["seeds_chain_faster"]]
    M["ChainMinusRand"], M["ChainMinusRandPm"] = B.signed(K["difference_hours"]["mean"], 0), f"{K['difference_hours']['half_width']:.0f}"
    M["ChainMinEval"], M["RandMaxEval"] = f"{K['lowest_chain_evaluation']:.0f}", f"{K['highest_random_evaluation']:.0f}"
    M["RandEndHours"] = rng([v["random_record_end_hours"] for v in K["by_seed"].values()])
    M["RandEndLevel"] = rng([v["random_level_at_end"] for v in K["by_seed"].values()])
    M["ChainLevelAtRandEnd"] = rng([v["chain_level_at_those_hours"] for v in K["by_seed"].values()])
    # Stage 0 plus Stage 1 as a share of the hours of the whole chain to the Stage 3 budget (panel (a)). The hours and
    # steps of Stage 0 and of Stage 1 themselves are the macros pgHrsSzero, pgHrsSone, pgHrsPreCurRange, pgThrSzeroRange
    # and pgThrSoneRange of numbers_paper_budget.tex (checked against that record by check_pre_against_budget_json).
    sh = C.get("stage0_stage1_share") or {}
    if sh:
        M["PreSharePct"], M["PreShareN"] = rng([v["share_pct"] for v in sh.values()], 1), WORDS[len(sh)]
    return M, F


def write_macros(M: dict, F: dict) -> None:
    lines = ["% Generated by experiments/paper_c/figures/fig_paper_compute.py; do not edit by hand.",
             "% Recorded training hours of the benchmarked policies and the numbers of Fig. compute (prefix pfc)."]
    for k in sorted(F):
        lines += [f"\\newif\\ifpfc{k}", f"\\pfc{k}{'true' if F[k] else 'false'}"]
    for k in sorted(M):
        assert re.fullmatch(r"[A-Za-z]+", k), k
        lines.append(f"\\newcommand{{\\pfc{k}}}{{{M[k]}{'' if k in RAW else chr(92) + 'xspace'}}}")
    tmp = OUT_TEX.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT_TEX)
    print("wrote", OUT_TEX, f"({len(M)} macros, {len(F)} flags)")


# ------------------------------------------------------------------------------------------------ drawing
def halo(lw: float = 2.2) -> list:
    return [pe.Stroke(linewidth=lw, foreground="white"), pe.Normal()]


HANDOVERS = (("S3", "S2"), ("S3f2d", "S2d"), ("S4a", "S3"), ("S4b", "S2"))     # (stage, the nine-site stage it started from)


def handover_marker(T: dict, child: str, parent: str, seed: int) -> tuple[str, int]:
    """The marker of the hand-over of one seed: "star" where the parent handed over at promotion (within one evaluation
    interval of its threshold step), else "ring" on the last drawn evaluation of the parent at or before the hand-over."""
    s, p = T[child]["seeds"][seed], T[parent]["seeds"][seed]
    if p["threshold_step"] is not None and abs(s["handover_step"] - p["threshold_step"]) < T[parent]["eval_freq"]:
        return "star", p["steps"].index(p["threshold_step"])
    return "ring", max(k for k, st in enumerate(p["steps"]) if st <= s["handover_step"])


# 25 Nov 2026: panel (a) of training success is split in two panels on the same axes: (a) the curriculum from Stage 0 to
# Stage 4, (b) the ablations. Every curve, mean and marker is drawn as before, in the panel of its arm; the benchmark
# panel becomes (c). 19 Dec 2026 (independent review, Fig. 5: Stage 2B and Stage 3 curves tangled between 50 and 300 h):
# Stage 2B, the range-independent ending, is drawn in panel (b) beside the shortened sequences; panel (a) keeps the
# chain to Stage 3B. 20 Dec 2026: Stage 2B back in panel (a) with the curriculum; panel (b) holds only the runs from
# random weights.
CURRICULUM = ("S2", "S3", "S4a", "S4b")
ABLATION = ("S2d", "S3d", "S3f2d")
# 19 Dec 2026: shading spans the lowest to highest seed level at each step of a mean (B.level of every seed in the mean)
SEED_BAND = True
# 7 Dec 2026: one figure, (a) training success against hours with the curriculum and the ablation means, (b) and (c) the
# step panels of fig_paper_budget.py. The ablation seeds are not drawn in (a); they are in (b), (c).
MERGE_BUDGET = False
# 7 Dec 2026 (figure review): Fig. "computebench" keeps the success panel only. P_o is now over successful episodes, so
# its gravel and shallow markers looked fast for the wrong reason; the values are in Table "benchmark". 7 Dec 2026:
# two-panel Fig. "computebench": (a) concurrent wall-clock training time (h) where the nine independent policies of a
# site-specific suite run concurrently (x = slowest site, ~211 h) rather than summed sequentially, and (b) total
# environment steps (millions) across all stages and policies (showing Stages 0->1->2->2B takes more total steps than
# Stages 0->1->2->3->3B in roughly half the time).
BENCH_TIME_PANEL = False
BENCH_STEPS_PAIR = True


def draw_training(ax, T: dict, P: dict, thr: int, part: str = "curriculum") -> None:
    cur = part == "curriculum"
    arms = CURRICULUM if cur else ABLATION + tuple(a for a in CURVES_LATER if a in T)
    ax.axhline(thr, color=INK, ls=(0, (1, 1.5)), lw=0.9, zorder=3)
    star = dict(ls="none", marker="*", ms=8.5, mec="white", mew=0.6, zorder=8, clip_on=False)
    # Stage 0 and Stage 1: grey tones, thin seed lines to the hand-over, a thin dashed mean
    for arm, (col, ls, *_rest) in (PRE.items() if cur else ()):
        A = P[arm]
        for s in A["seeds"].values():
            ax.plot(s["hours"], s["success"], color=col, lw=0.5, alpha=0.7, zorder=1)
            if s["threshold_step"] is not None:
                i = s["steps"].index(s["threshold_step"])
                ax.plot(s["hours"][i], s["success"][i], mfc=col, **star)
        if A["mean"]["hours"]:
            ax.plot(A["mean"]["hours"], A["mean"]["level"], color=col, lw=1.0, ls=ls, zorder=4, path_effects=halo(2.2))
        if A["threshold_captures"] != thr and A["seeds"]:      # a stage with its own threshold: its own line over its hours
            h = [x for s in A["seeds"].values() for x in s["hours"]]
            ax.plot([min(h), max(h)], [A["threshold_captures"]] * 2, color=col, ls=(0, (1, 1.5)), lw=0.9, zorder=3)
    for arm, (col, rd, _) in {**CURVES, **CURVES_LATER}.items():
        if arm not in arms:
            continue
        A = T[arm]
        thin = dict(color=col if rd else tint(col, 0.55), lw=0.6 if rd else 0.4, alpha=0.6 if rd else 0.55, zorder=2 if rd else 1)
        for s in A["seeds"].values():
            ax.plot(s["hours"], s["success"], **thin)
            if s["threshold_step"] is not None:
                i = s["steps"].index(s["threshold_step"])
                ax.plot(s["hours"][i], s["success"][i], mfc=col, **star)
        m = A["mean"]
        if SEED_BAND and m["steps"]:
            runs = {str(k): v for k, v in A["seeds"].items()}      # keys are numbers when computed, text when read back
            lv = [[B.level(dict(zip(runs[sd]["steps"], runs[sd]["success"])), st, reached=runs[sd]["reached_step"])
                   for sd in (str(x) for x in m["seeds"])] for st in m["steps"]]
            assert all(v is not None for row in lv for v in row)
            assert all(abs(sum(row) / len(row) - L) < 1e-6 for row, L in zip(lv, m["level"])), "seed levels do not reproduce the stored mean"
            ax.fill_between(m["hours"], [min(r) for r in lv], [max(r) for r in lv], color=col, alpha=0.16, lw=0, zorder=1.5)
        ax.plot(m["hours"], m["level"], color=col, lw=2.1 if rd else (1.5 if arm == "S4b" else 1.0), ls=ARM_DASH[arm],
                zorder=5 if rd else (6 if arm == "S4b" else 4), solid_capstyle="round", path_effects=halo(3.4 if rd else 2.2))
    # hand-over to a range-dependent stage at the budget of the stage before: a ring on the last evaluation of that stage
    for child, parent in HANDOVERS:
        if child not in arms or parent not in arms:
            continue
        col = CURVES[parent][0]
        for seed in T[child]["seeds"]:
            kind, i = handover_marker(T, child, parent, seed)
            if kind == "star":
                continue        # handed over at promotion: the star marks it
            p = T[parent]["seeds"][seed]
            ax.plot(p["hours"][i], p["success"][i], ls="none", marker="o", ms=3.8, mfc="white", mec=col, mew=1.0, zorder=7)
    # a logarithmic hour axis from the first evaluation of the earliest run to the last evaluation drawn in either panel
    # (the two panels share the axis)
    drawn = [h for A in list(T.values()) + list(P.values()) for s in A["seeds"].values() for h in s["hours"]]
    # 26 Nov 2026: a cube-root hour axis, between the logarithmic axis (Stage 0 and Stage 1, the first 3 h, took a third
    # of the width) and the linear axis (they took 1 %): here they take about a seventh, and the axis starts at 0 h
    x0, x1 = 0.0, max(drawn) * 1.03
    ax.set_xscale("function", functions=(HOUR_FWD, HOUR_INV))
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ticks = [t for t in (0, 1, 5, 10, 25, 50, 100, 200, 300, 400) if t <= x1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.grid(axis="x", color="#D9D9D9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Cumulative training time (h)")
    ax.set_ylabel("Training success (%)")

    # direct labels: the name of each mean curve, in the colour of the curve, beside it (positions in log hours)
    def label(name: str, col: str, x: float, y: float, bold: bool = False, ha: str = "center", va: str = "bottom") -> None:
        ax.text(x, y, name, color=label_color(col), ha=ha, va=va, fontsize=8, fontweight="bold" if bold else "normal", zorder=9, path_effects=halo())

    def at(A: dict, f: float) -> float:
        """The hour a fraction f of the way along the mean curve of an arm, measured along the hour axis (cube root)."""
        h = A["mean"]["hours"] or sorted(x for s in A["seeds"].values() for x in s["hours"])
        return float(HOUR_INV((1 - f) * HOUR_FWD(h[0]) + f * HOUR_FWD(h[-1])))

    def span(A: dict, x: float, w: float, fn=max, default: float | None = None) -> float:
        """Highest (or lowest) evaluation of any seed of an arm within a factor w of the hour x (the threshold, or the
        default given, where the arm has no evaluation there)."""
        return fn((v for s in A["seeds"].values() for h, v in zip(s["hours"], s["success"]) if x / w <= h <= x * w),
                  default=float(thr) if default is None else default)

    if not cur:
        ablation_labels(ax, T, thr, x1, label, at, span)
        return
    # Stage 0: left of its promotion stars; Stage 1: right of its promotion stars, above the first Stage 2 evaluations
    if P["S0"]["seeds"]:
        ends = [s["hours"][-1] for s in P["S0"]["seeds"].values()]
        label(PRE["S0"][3], PRE_LABEL["S0"], min(ends) / 1.28, 91.0, ha="right", va="center")
    if P["S1"]["seeds"]:
        ends = [s["hours"][-1] for s in P["S1"]["seeds"].values()]
        label(PRE["S1"][3], PRE_LABEL["S1"], max(ends) * 1.2, 93.0, ha="left", va="center")
    # the curriculum from Stage 2 on (Stage 2, Stage 3, Stage 4a, Stage 4b) shares one band of hours and success, so the
    # labels of that band clear the seed lines of all four (22 Nov 2026): Stage 2 and Stage 3 above the band, Stage 4b
    # above the Stage 3 label, Stage 4a below the band at the right edge, where only its own seed lines run. The
    # S3 (from S2d) label keeps its place at the right edge but now sits above its own seed lines: the S2d term below
    # had no evaluation in its window and took the threshold as its value, which put the label in this band.
    blues = [T[a] for a in ("S2", "S3", "S4a", "S4b") if a in arms]
    x2 = at(T["S2"], 0.38)
    label("Stage 2", S2C, x2, max(span(T["S2"], x2, 1.45), thr) + 2.5)
    x3 = at(T["S3"], 0.6)
    y3 = max([span(A, x3, 1.6, default=0.0) for A in blues] + [thr]) + 2.5
    label("Stage 3", S3C, x3, y3, bold=True)
    if "S4b" in arms and T["S4b"]["mean"]["hours"]:
        x4b = at(T["S4b"], 0.3)        # over the first third of its mean, above the Stage 3 label (the sky-blue mean runs above
                                       # the Stage 3 mean there, so the order of the labels is the order of the curves)
        label(STAGE_NAME["S4b"], S4BC, x4b, max([span(A, x4b, 1.7, default=0.0) + 2.5 for A in blues] + [y3 + 6.5]))
    if T["S4a"]["mean"]["hours"]:
        xa = x1 / 1.04
        label(STAGE_NAME["S4a"], S4AC, xa, min(span(A, xa / 1.8, 1.8, min, default=100.0) for A in blues) - 2.0, bold=True, ha="right", va="top")
    # the legend inside the panel, in its empty lower right: below the nine-site stages, right of Stage 0 and Stage 1
    # (asserted below)
    hs = [Line2D([], [], color=PRE[a][0], lw=1.0, ls=PRE[a][1], label=f"Mean, {PRE[a][3]}: {PRE[a][4]}") for a in PRE if P[a]["seeds"]]
    hs += legend_lines(thr)
    hs.insert(len(hs) - 1, Line2D([], [], ls="none", marker="*", ms=8.5, mfc=MUTED, mec="white", mew=0.6, label="Promotion threshold reached"))
    if MERGE_BUDGET:
        ablation_means(ax, T, label, at)
        # the legend above the axes (the ablation means now run through the lower right, where it was), from the left
        # edge of the page so that its three columns fit the text width
        fig_ = ax.figure
        W_, H_ = fig_.get_size_inches()
        leg = ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.04 / W_, ax.get_position().y1 + 0.06 / H_),
                        bbox_transform=fig_.transFigure, ncol=3, frameon=False, handlelength=2.2, columnspacing=1.4,
                        handletextpad=0.5, borderaxespad=0.0, labelspacing=0.3)
        fig_.canvas.draw()
        bb = leg.get_window_extent()
        assert bb.x0 >= fig_.bbox.x0 and bb.x1 <= fig_.bbox.x1 and bb.y1 <= fig_.bbox.y1, f"the legend of (a) leaves the page: {bb}"
        return
    leg = ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=2, frameon=False, handlelength=2.2, columnspacing=1.2,
                    handletextpad=0.5, borderaxespad=0.3, labelspacing=0.3)
    legend_clear(ax, leg, [s for a in CURRICULUM for s in T[a]["seeds"].values()] + [s for a in PRE for s in P[a]["seeds"].values()])


def ablation_means(ax, T: dict, label, at) -> None:
    """MERGE_BUDGET: the ablation means on the axes of the curriculum, without single seeds or markers, each named beside
    it in its colour (the names of panel (b) of before)."""
    allc = {**CURVES, **CURVES_LATER}
    for arm in [a for a in ABLATION + tuple(CURVES_LATER) if a in T]:
        col, rd, _ = allc[arm]
        m = T[arm]["mean"]
        ax.plot(m["hours"], m["level"], color=col, lw=2.1 if rd else 1.0, ls=ARM_DASH[arm], zorder=5 if rd else 4,
                solid_capstyle="round", path_effects=halo(3.4 if rd else 2.2))

    def lvl(arm: str, x: float) -> float:
        m = T[arm]["mean"]
        return float(np.interp(x, m["hours"], m["level"]))

    def top(arm: str, x: float, w: float = 1.9) -> float:
        """The highest point of the mean within a factor w of the hour x (the label clears the whole word)."""
        m = T[arm]["mean"]
        return max(v for h, v in zip(m["hours"], m["level"]) if x / w <= h <= x * w)

    x = at(T["S2d"], 0.42)
    label(CURVES["S2d"][2], ABLATION_COLOR, x, top("S2d", x) + 2.5)
    x = at(T["S3f2d"], 0.45)
    label(CURVES["S3f2d"][2], F2DC, x, top("S3f2d", x, 1.4) + 2.5, bold=True)
    x = at(T["S3d"], 0.5)
    below = min([lvl("S3d", x)] + [lvl(a, x) for a in CURVES_LATER if a in T])
    label(CURVES["S3d"][2], CURVES["S3d"][0], x, below - 3.0, bold=True, va="top")
    for arm, (col, _, name) in CURVES_LATER.items():
        if arm in T:
            label(name, col, ax.get_xlim()[1] / 1.04, 4.5, bold=True, ha="right", va="center")


def legend_lines(thr: int) -> list:
    """The legend entries the two training panels share: line widths, the threshold, the hand-over ring. 6 Dec 2026: no
    "Single seed" entry; the caption names the thin lines.
    """
    return [Line2D([], [], color=MUTED, lw=1.0, label="Mean, range-independent model, nine sites"),   # 26 Nov 2026: the statistic is named
            Line2D([], [], color=MUTED, lw=2.1, label="Mean, range-dependent model, nine sites"),
            Line2D([], [], color=INK, ls=(0, (1, 1.5)), lw=0.9, label=f"Promotion threshold, {thr} %"),
            Line2D([], [], ls="none", marker="o", ms=3.8, mfc="white", mec=MUTED, mew=1.0, label="Next stage started at the budget")]


def legend_clear(ax, leg, seeds: list) -> None:
    """Assert that no evaluation of the seeds drawn in the panel lies inside the legend box."""
    ax.figure.canvas.draw()
    bb = leg.get_window_extent().transformed(ax.transData.inverted())
    hit = [(h, v) for s in seeds for h, v in zip(s["hours"], s["success"]) if bb.x0 <= h <= bb.x1 and bb.y0 <= v <= bb.y1]
    assert not hit, f"evaluations inside the legend: {hit[:5]}"


def ablation_labels(ax, T: dict, thr: int, x1: float, label, at, span) -> None:
    """Panel (b): the names of the three ablation curves (positions unchanged from the single panel of before) and the
    legend in the empty band between the ablation curves and the promotion threshold."""
    x2d = at(T["S2d"], 0.42)
    label(CURVES["S2d"][2], ABLATION_COLOR, x2d, span(T["S2d"], x2d, 1.35) + 2.0)        # 6 Dec 2026: training paths
    # S3 (from S2d): above its seed lines (and any S2d seed line below them), ending at the right edge of the axis
    xf = x1 / 1.04
    label(CURVES["S3f2d"][2], F2DC, xf, max(span(T["S3f2d"], xf, 5.0), span(T["S2d"], xf / 3.2, 1.5, default=0.0)) + 1.5, bold=True, ha="right")
    # S3d: left of its first evaluations, below the S2d seed lines, centred clear of the horizontal axis
    xd = min(s["hours"][0] for s in T["S3d"]["seeds"].values()) / 1.1
    label(CURVES["S3d"][2], CURVES["S3d"][0], xd, min(span(T["S2d"], xd / 1.3, 1.45, min) - 5.0, 4.5), bold=True, ha="right", va="center")
    # 19 Dec 2026: Stage 2B, now in this panel, named above its seed lines
    if "S4b" in ABLATION and T["S4b"]["mean"]["hours"]:
        x4b = at(T["S4b"], 0.45)
        label(STAGE_NAME["S4b"], S4BC, x4b, span(T["S4b"], x4b, 1.3) + 2.0)
    # S4-ablation, once drawn: its name in the lower right corner, kept free for it
    for arm, (col, _, name) in CURVES_LATER.items():
        if arm in T:
            label(name, col, x1 / 1.04, 4.5, bold=True, ha="right", va="center")
    # 26 Nov 2026: the two mean entries carry the lines as drawn in this panel (colour, width and dash pattern of every
    # ablation mean of the setting, side by side), not the solid grey lines of panel (a)
    from matplotlib.legend_handler import HandlerTuple
    generic = legend_lines(thr)
    drawn = [(arm, col, rd) for arm, (col, rd, _) in {**CURVES, **CURVES_LATER}.items() if arm in ABLATION + tuple(a for a in CURVES_LATER if a in T)]
    groups = [tuple(Line2D([], [], color=col, lw=2.1 if rd else 1.0, ls=ARM_DASH[arm]) for arm, col, rd in drawn if rd == want) for want in (False, True)]
    assert all(groups), "an ablation setting without a drawn mean"
    # 19 Dec 2026: Stage 2B fills the band above the legend; the threshold and ring entries are those of the legend of (a)
    hs = groups
    labels = [h.get_label() for h in generic[:2]]
    leg = ax.legend(handles=hs, labels=labels, loc="upper left", bbox_to_anchor=(0.0, 61.0 / 102.0), ncol=2, frameon=False,
                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)}, handlelength=2.1 * max(len(g) for g in groups),
                    columnspacing=1.2, handletextpad=0.5, borderaxespad=0.3, labelspacing=0.3)
    # the legend stays clear of the direct labels of the curves
    ax.figure.canvas.draw()
    lb = leg.get_window_extent()
    for t in ax.texts:
        tb = t.get_window_extent()
        assert not (lb.x0 < tb.x1 and tb.x0 < lb.x1 and lb.y0 < tb.y1 and tb.y0 < lb.y1), f"the legend of (b) covers the label {t.get_text()!r}"
    assert lb.x1 <= ax.get_window_extent().x1, "the legend of (b) leaves the axes"
    legend_clear(ax, leg, [s for a in ABLATION + tuple(CURVES_LATER) if a in T for s in T[a]["seeds"].values()])


def marker_kw(mk: str, col: str, kind: str, scale: float = 1.1) -> dict:
    """Filled: final policy. Open: benchmarked before the end of training. Half-filled: a fixed part of the step budget."""
    kw = dict(ls="none", marker=mk, ms=msize(mk, scale), mec=col, mew=0.9)
    if kind == "final":
        return {**kw, "mfc": col, "mec": "white", "mew": 0.5}
    if kind == "part":
        return {**kw, "mfc": col, "markerfacecoloralt": "white", "fillstyle": "bottom"}
    return {**kw, "mfc": "white"}


def draw_benchmark(ax, Bm: dict, ncol: int = 4) -> None:
    refs = Bm["references"]
    hours = [p["hours"] for p in Bm["policies"]] + [s["hours"] for s in Bm["sets"]]
    # a logarithmic hour axis: one generalised policy and a set of nine policies trained to the budget differ by a factor of ten
    x0, x1 = min(hours) / 1.4, max(hours) * 1.4
    for key, lab, col, ls in (("spiral", "Spiral", PATTERN_GREY, PATTERN_STYLE["spiral"]["ls"]),
                              ("crw", "Correlated random walk", CRW_COLOR, CRW_DASH)):
        y = refs[key]["capture_pct"]
        ax.axhline(y, color=col, ls=ls, lw=1.1, zorder=2)
        ax.text(x1 / 1.04, y - 1.6, lab, ha="right", va="top", fontsize=8, color=label_color(col), zorder=3, path_effects=halo())
    seen = []
    for p in Bm["policies"]:
        arm, col, name = BENCH[p["arm"]]
        mk = MARKER[arm]
        ax.plot([p["hours"]] * 2, [p["lo"], p["hi"]], color=col, lw=0.8, zorder=4, solid_capstyle="butt")
        ax.plot(p["hours"], p["capture_pct"], zorder=5, **marker_kw(mk, col, p["kind"]))
        if (p["arm"], p["kind"]) not in seen:
            seen.append((p["arm"], p["kind"]))
    for s in Bm["sets"]:
        ax.plot([s["hours"]] * 2, [s["lo"], s["hi"]], color=INK, lw=0.8, zorder=4, solid_capstyle="butt")
        ax.plot(s["hours"], s["capture_pct"], zorder=5, **marker_kw(SET_MARKER, SUITE_COLOR, s["kind"], 1.2))
    ax.set_xscale("log")
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ticks = [t for t in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if x0 <= t <= x1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:d}" for t in ticks])
    ax.set_xticks([m * d for d in (10, 100, 1000) for m in range(1, 10) if x0 <= m * d <= x1 and m * d not in ticks], minor=True)
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.grid(axis="x", color="#D9D9D9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Cumulative training time (h)")
    ax.set_ylabel("Benchmark success rate (%)")
    # legend: one entry per stage (the fill of a marker is explained in the sub-caption)
    hs = []
    for key, (arm, col, name) in BENCH.items():
        kinds = [k for a, k in seen if a == key and k != "part"]
        if kinds:
            hs.append(Line2D([], [], label=name, **marker_kw(MARKER[arm], col, "final" if "final" in kinds else "earlier")))
    if Bm["sets"]:
        kind = "final" if all(s["kind"] == "final" for s in Bm["sets"]) else "earlier"
        hs.append(Line2D([], [], label="Nine site-specific\nStage 3 policies", **marker_kw(SET_MARKER, SUITE_COLOR, kind, 1.2)))
    # the fill of a marker (22 Nov 2026, referee): grey sample markers for each fill drawn in the panel, in the empty
    # lower right of the axes (added as an artist, so that the stage legend above stays the legend of the axes and is
    # counted in the bounding box of the panel by save_panels)
    drawn = {p["kind"] for p in Bm["policies"]} | {s["kind"] for s in Bm["sets"]}
    fills = [(k, lab) for k, lab in (("final", "Policy at the step budget"), ("part", "Policy at half of the step budget"), ("earlier", "Policy saved before training ended"))
             if k in drawn]
    # one column wide (ncol 2): the key sits in the empty band between the ablations and the random walk line
    ax.add_artist(ax.legend(handles=[Line2D([], [], label=lab, **marker_kw("o", MUTED, k)) for k, lab in fills], loc="lower right",
                            bbox_to_anchor=(1.0, 0.27 if ncol == 2 else 0.02), frameon=False, handlelength=1.0, handletextpad=0.4, borderaxespad=0.3, labelspacing=0.3))
    # two columns since 22 Nov 2026: the longer stage names (Stage 4-profile, S3-ablation) made three columns too wide
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=ncol, frameon=False, handlelength=1.2, columnspacing=1.6,
              handletextpad=0.4, borderaxespad=0.0, labelspacing=0.3)


BENCH_JSON = PAPER_C / "output" / "paper_bench.json"
SITESPEC_JSON = PAPER_C / "output" / "paper_sitespec.json"
# 6 Dec 2026: the time axis of Fig. "computebench" is logarithmic, from the direct transit (100 %) to above the lower bounds
# of the gravel shelves and shallow seas (up to about 1500 %)
TIME_LIM, TIME_TICKS = (88.0, 2600.0), [100, 200, 500, 1000, 2000]
# 7 Dec 2026: P_o over the successful episodes is at most about 900 % (the correlated random walk), so the axis ends at
# 1300 %
TIME_LIM, TIME_TICKS = (80.0, 1300.0), [100, 200, 500, 1000]
SEED_BAR_LW = 0.9        # 7 Dec 2026: bars from the lowest to the highest seed
BENCH_X0 = 40.0          # left end of the cube-root hour axis of Fig. "computebench" (6 Dec 2026: first policy at about 70 h)
# 6 Dec 2026: the multi-site policies of Fig. "computebench", without S2-ablation and S3-ablation
BENCH_PAIR_ARMS = ("s2", "s4b", "s3", "s4a")
# scopes of paper_bench.json (site groups) -> keys of REGIME_MARKER / REGIME_LABEL; "all" is the all-sites value
SCOPE_REGIME = {"deep": "deep", "grand_banks": "sand", "gravel": "gravel", "shallow": "shallow"}
SUITE_LABEL = "Site-specific policies"
ALL_MS, NEUTRAL = 8.6, "#555555"      # size of the filled all-sites marker; colour of the shape legend
#: sideways offset (points) of the hollow site-group markers from the all-sites marker of the same policy, so that two
#: site groups with nearly the same value stay apart (deep water 99 % and sand shelf 99 % of the suites; the lower bounds
#: of the gravel shelves and shallow seas in (b)); the all-sites marker sits at the hours of the policy
DODGE_PT = {"deep": -3.2, "sand": 3.2, "gravel": -3.2, "shallow": 3.2}


def regime_kw(regime: str | None, col: str) -> dict:
    """Marker of one value: the all-sites value (regime None) a filled pentagon, a site group a hollow marker of its shape
    (white fill, edge in the colour of the policy). 6 Dec 2026.
    """
    if regime is None:
        return dict(ls="none", marker=ALL_SITES_MARKER, ms=ALL_MS, mfc=col, mec="white", mew=0.6)
    mk = REGIME_MARKER[regime]
    return dict(ls="none", marker=mk, ms=msize(mk, 1.12), mfc="white", mec=col, mew=1.1)


def suite_lower_bounds(sets: list, XS: dict) -> dict:
    """Per scope: whether the median time of the suites is a lower bound, by the rule of Table "benchmark"
    (paper_bench.scope_stats: an unsuccessful episode at or below the median, in any seed). paper_sitespec.json holds the
    medians but not this flag, so it is recomputed from the records of the suites; the recomputed medians are asserted
    equal to those of paper_sitespec.json (family.three.group.<scope>.own.time_median)."""
    dt = R.direct_transit()
    fam = XS["family"]["three"]
    out = {}
    for sc, sites in list(R.GROUPS.items()) + [("all", list(R.SITES))]:
        flags = []
        for s_ in sets:
            rec = R.load(s_["record"])
            keys = sorted(k for k in rec if k[0] in sites)
            ok = np.array([bool(rec[k]["success"]) for k in keys])
            mult = np.array([(rec[k]["steps"] if rec[k]["success"] else R.LIMIT) / dt[k] for k in keys])
            med = float(np.median(mult))
            assert abs(med - fam["group"][sc]["own"]["time_median"][fam["seeds"].index(s_["seed"])]) < 1e-9, (sc, s_["seed"], "suite median")
            flags.append(bool((~ok & (mult <= med)).any()))
        out[sc] = any(flags)
    return out


def bench_values(Bm: dict, PB: dict, XS: dict, P: dict | None = None, T: dict | None = None) -> list[dict]:
    """One row per multi-site policy and one for the site-specific suites: median/mean wall-clock hours, total
    environment steps (millions), and per scope the benchmark success rate and median normalised search time P_o.

    When P and T are supplied (training and pretraining records from paper_compute.json), cumulative total steps across
    all preceding stages are computed exactly for every seed. For site-specific suites, concurrent_hours is the slowest
    of the nine independent site policies (wall-clock time on 9 concurrent nodes), while hours is the nine-policy sum
    (aggregate node-hours) and steps is the nine-policy sum of environment steps."""
    rows = []
    for key in BENCH_PAIR_ARMS:
        arm, col, _ = BENCH[key]
        ps = [p for p in Bm["policies"] if p["arm"] == key and p["kind"] == "final"]
        st = PB["stages"][key]
        assert sorted(p["label"] for p in ps) == sorted(st["labels"]), (key, "benchmarked policies differ between the records")
        for p in ps:
            i = st["labels"].index(p["label"])
            assert abs(st["scopes"]["all"]["capture_pct"]["per_seed"][i] - p["capture_pct"]) < 1e-9, (p["label"], "capture differs between the records")
        scopes = {}
        for sc in ("all",) + tuple(SCOPE_REGIME):
            d = st["scopes"][sc]
            scopes[sc] = {"success": d["capture_pct"]["mean"], "po": 100 * d["median_multiple"]["mean"], "po_lower_bound": bool(d["median_is_lower_bound"]),
                          "success_seeds": [float(c) for c in d["capture_pct"]["per_seed"]],
                          "po_seeds": [100 * float(t) for t in d["median_multiple"]["per_seed"] if t is not None and np.isfinite(t)]}
        hrs = [float(p["hours"]) for p in ps]
        steps_m = []
        if P is not None and T is not None:
            for p in ps:
                sd = str(p["seed"])
                s0 = P["S0"]["seeds"][sd]["handover_step"]
                s1 = P["S1"]["seeds"][sd]["handover_step"]
                if arm == "S2":
                    tot = s0 + s1 + p["stage_step"]
                elif arm == "S4b":
                    tot = s0 + s1 + T["S4b"]["seeds"][sd]["handover_step"] + p["stage_step"]
                elif arm == "S3":
                    tot = s0 + s1 + T["S3"]["seeds"][sd]["handover_step"] + p["stage_step"]
                elif arm == "S4a":
                    tot = s0 + s1 + T["S3"]["seeds"][sd]["handover_step"] + T["S4a"]["seeds"][sd]["handover_step"] + p["stage_step"]
                else:
                    tot = p["stage_step"]
                steps_m.append(float(tot) / 1e6)
        rows.append({"key": key, "arm": arm, "color": col, "label": path_label(arm), "n_seeds": len(ps),
                     "hours": float(np.mean(hrs)), "hours_median": float(np.median(hrs)), "hours_range": [min(hrs), max(hrs)],
                     "concurrent_hours": float(np.median(hrs)), "concurrent_hours_range": [min(hrs), max(hrs)],
                     "steps_m": float(np.median(steps_m)) if steps_m else 0.0,
                     "steps_m_mean": float(np.mean(steps_m)) if steps_m else 0.0,
                     "steps_m_range": [min(steps_m), max(steps_m)] if steps_m else [0.0, 0.0],
                     "scopes": scopes})
    sets = Bm["sets"]
    if sets:
        fam = XS["family"]["three"]
        assert sorted(s_["seed"] for s_ in sets) == sorted(fam["seeds"]), "suites differ between the records"
        for s_ in sets:
            i = fam["seeds"].index(s_["seed"])
            assert abs(fam["group"]["all"]["own"]["capture"][i] - s_["capture_pct"]) < 1e-9, (s_["seed"], "suite capture differs between the records")
        scopes = {}          # 7 Dec 2026: P_o over successful episodes (paper_sitespec.unit_stats), never a lower bound
        for sc in ("all",) + tuple(SCOPE_REGIME):
            o = fam["group"][sc]["own"]
            tm = [100 * float(t) for t in o["time_median"] if t is not None and np.isfinite(t)]
            scopes[sc] = {"success": float(np.mean(o["capture"])), "po": float(np.mean(tm)), "po_lower_bound": False,
                          "success_seeds": [float(c) for c in o["capture"]], "po_seeds": tm}
        agg_h = [float(s_["hours"]) for s_ in sets]
        con_h = [float(max(v["hours"] for v in s_["site"].values())) for s_ in sets]
        agg_s = [float(s_["steps"]) / 1e6 for s_ in sets]
        con_s = [float(max(v["steps"] for v in s_["site"].values())) / 1e6 for s_ in sets]
        rows.append({"key": "suites", "arm": None, "color": SUITE_COLOR, "label": SUITE_LABEL, "n_seeds": len(sets),
                     "hours": float(np.mean(agg_h)), "hours_median": float(np.median(agg_h)), "hours_range": [min(agg_h), max(agg_h)],
                     "concurrent_hours": float(np.median(con_h)), "concurrent_hours_mean": float(np.mean(con_h)),
                     "concurrent_hours_range": [min(con_h), max(con_h)],
                     "steps_m": float(np.median(agg_s)), "steps_m_mean": float(np.mean(agg_s)), "steps_m_range": [min(agg_s), max(agg_s)],
                     "max_site_steps_m": float(np.median(con_s)), "max_site_steps_m_range": [min(con_s), max(con_s)],
                     "scopes": scopes})
    return rows


def draw_benchmark_steps_pair(ax_h, ax_s, Bm: dict, P: dict, T: dict) -> dict:
    """Two-panel full-width Fig. "computebench":
      (a) Benchmark success rate against concurrent wall-clock training time (h, linear scale): site-specific suites sit
          at the slowest of their nine concurrent site policies (~211 h) rather than summed sequentially.
      (b) Benchmark success rate against total training steps across all stages and policies (millions, log scale):
          shows Stages 0->1->2->2B takes more total steps (~464 M) than Stages 0->1->2->3->3B (~324 M) in far less time."""
    from matplotlib.transforms import offset_copy

    PB = json.loads(BENCH_JSON.read_text())
    XS = json.loads(SITESPEC_JSON.read_text())
    refs = Bm["references"]
    rows = bench_values(Bm, PB, XS, P=P, T=T)
    ref_style = {"spiral": ("Spiral", PATTERN_GREY, PATTERN_STYLE["spiral"]["ls"]), "crw": ("Correlated random walk", CRW_COLOR, CRW_DASH)}
    drawn: dict = {}
    for key, (lab, col, ls) in ref_style.items():
        y = refs[key]["capture_pct"]
        assert abs(PB["records"][key]["scopes"]["all"]["capture_pct"] - y) < 1e-9, key
        for ax in (ax_h, ax_s):
            ax.axhline(y, color=col, ls=ls, lw=1.1, zorder=2)
        drawn[f"{key}|success"] = y

    def shifted(ax, dx: float, dy: float = 0.0):
        return offset_copy(ax.transData, fig=ax.figure, x=dx, y=dy, units="points")

    # 19 Dec 2026 (independent review, Fig. 6: stacked regime markers and seed bars overlapped): four distinct offsets
    dodge_h = {"deep": -6.0, "sand": -2.0, "gravel": 2.0, "shallow": 6.0}
    dodge_s = {"deep": -6.0, "sand": -2.0, "gravel": 2.0, "shallow": 6.0}
    for r in rows:
        col = r["color"]
        for ax, x, dg, xr in ((ax_h, r["concurrent_hours"], dodge_h, r["concurrent_hours_range"]),
                              (ax_s, r["steps_m"], dodge_s, r["steps_m_range"])):
            # 19 Dec 2026 (independent review: no horizontal spread shown): the seed range of the cost, through the
            # all-sites marker (the cost is one value per seed, shared by every site group)
            assert xr[0] <= x <= xr[1], (r["key"], x, xr)
            ax.plot(xr, [r["scopes"]["all"]["success"]] * 2, color=col, lw=SEED_BAR_LW, solid_capstyle="butt", zorder=5)
            for sc, regime in list(SCOPE_REGIME.items()) + [("all", None)]:
                v = r["scopes"][sc]
                z = 6 if regime is None else 5
                dx = 0.0 if regime is None else dg[regime]
                vs = v.get("success_seeds") or []
                if len(vs) >= 2:
                    ax.plot([x, x], [min(vs), max(vs)], color=col, lw=SEED_BAR_LW, solid_capstyle="butt", zorder=z - 1,
                            transform=shifted(ax, dx))
                ax.plot(x, v["success"], zorder=z, transform=shifted(ax, dx), **regime_kw(regime, col))
        drawn[r["key"]] = {"concurrent_hours_median": r["concurrent_hours"], "concurrent_hours_range": r["concurrent_hours_range"],
                           "aggregate_hours_mean": r["hours"], "steps_m_median": r["steps_m"], "steps_m_range": r["steps_m_range"],
                           "all_success": r["scopes"]["all"]["success"]}

    # Panel (a): linear concurrent wall-clock time (seed median)
    ax_h.set_xlim(40.0, 340.0)
    ax_h.set_xticks([50, 100, 150, 200, 250, 300])
    ax_h.set_xlabel("Concurrent elapsed time (h)")
    ax_h.set_ylabel("Benchmark success rate (%)")
    # Panel (b): log total environment steps across all stages and policies (seed median)
    ax_s.set_xscale("log")
    ax_s.set_xlim(125.0, 860.0)
    st_ticks = [150, 200, 300, 400, 500, 800]
    ax_s.set_xticks(st_ticks)
    ax_s.set_xticklabels([f"{t:d}" for t in st_ticks])
    ax_s.minorticks_off()
    ax_s.set_xlabel("Total training steps (millions)")
    for ax in (ax_h, ax_s):
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="both", color="#E3E3E3", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    ax_s.set_yticklabels([])

    # Shared legends across the full top width (attached to ax_h so save_panels captures them cleanly)
    colour = [Line2D([], [], color=r["color"], lw=4.8, solid_capstyle="butt", label=r["label"]) for r in rows]
    shape = [Line2D([], [], label=ALL_SITES_LABEL, **regime_kw(None, NEUTRAL))]
    shape += [Line2D([], [], label=REGIME_LABEL[g], **regime_kw(g, NEUTRAL)) for g in SCOPE_REGIME.values()]
    lines = [Line2D([], [], color=PATTERN_GREY, ls=PATTERN_STYLE["spiral"]["ls"], lw=1.1, label="Spiral"),
             Line2D([], [], color=CRW_COLOR, ls=CRW_DASH, lw=1.1, label="Correlated random walk"),
             Line2D([], [], ls="none", marker="+", ms=8.0, mew=1.1, color=NEUTRAL, label="Seed range (min\N{EN DASH}max)")]
    kw = dict(frameon=False, handletextpad=0.45, borderaxespad=0.0, labelspacing=0.22, columnspacing=1.0, alignment="left")
    fig_ = ax_h.figure
    rr = fig_.canvas.get_renderer()
    W_, H_ = fig_.get_size_inches()
    col_leg = fig_.legend(handles=colour, loc="upper left", bbox_to_anchor=(0.06 / W_, 1.0 - 0.02 / H_),
                          bbox_transform=fig_.transFigure, ncol=2, handlelength=1.1, title="Colour: policy", **kw)
    fig_.canvas.draw()
    cb = col_leg.get_window_extent(rr)
    shp_leg = fig_.legend(handles=shape, loc="upper left", bbox_to_anchor=((cb.x1 + 0.34 * fig_.dpi) / fig_.bbox.width, 1.0 - 0.02 / H_),
                          bbox_transform=fig_.transFigure, ncol=2, handlelength=1.1, title="Shape: acoustic regime", **kw)
    ln_leg = ax_h.legend(handles=lines, loc="lower left", bbox_to_anchor=(0.02, 0.03), ncol=1, handlelength=2.2, **kw)
    for lg in (col_leg, shp_leg):
        lg.get_title().set_fontweight("bold")
    fig_.canvas.draw()
    for lg in (col_leg, shp_leg):
        bb = lg.get_window_extent(rr)
        assert bb.x0 >= fig_.bbox.x0 and bb.x1 <= fig_.bbox.x1 and bb.y1 <= fig_.bbox.y1, f"a legend leaves the page: {bb}"
        assert bb.y0 >= ax_h.get_window_extent(rr).y1, "the legend above (a) reaches into the axes"
    lb = ln_leg.get_window_extent(rr).transformed(ax_h.transData.inverted())
    assert all(not (lb.y0 <= r["scopes"][sc]["success"] <= lb.y1 and lb.x0 <= r["concurrent_hours"] <= lb.x1)
               for r in rows for sc in r["scopes"]), "a value under the line legend of (a)"
    assert lb.y1 < min(refs[k]["capture_pct"] for k in refs), "the line legend of (a) reaches a reference line"
    return {"drawn": drawn, "rows": rows, "left_out_of_time_panel": []}


def layout_bench_steps_pair():
    """Full-width two-panel Fig. "computebench": (a) concurrent wall-clock time beside (b) total steps, shared top legend."""
    W = TEXT_WIDTH_IN
    left, right, gap = 0.54, 0.10, 0.22
    top, leg, ha, xlab = 0.02, 0.78, 1.95, 0.40
    H = xlab + ha + leg + top
    pw = (W - left - right - gap) / 2.0
    fig = plt.figure(figsize=(W, H))
    ax_h = fig.add_axes([left / W, xlab / H, pw / W, ha / H])
    ax_s = fig.add_axes([(left + pw + gap) / W, xlab / H, pw / W, ha / H])
    return fig, ax_h, ax_s


def draw_benchmark_pair(ax_c, ax_t, Bm: dict) -> dict:
    """Fig. "computebench": (a) benchmark success and (b) median normalised search time P_o against cumulative training
    time. Redesign of 6 Dec 2026:
      * one value per policy (mean over seeds, bench_values), at the mean cumulative training hours of its seeds;
      * colour = policy (ARM_STYLE; the site-specific suites black, SUITE_COLOR); shape = site group (REGIME_MARKER, as in
        the map of the sites figure); the all-sites value a filled ALL_SITES_MARKER (emphasised), the four site groups
        hollow (white fill, edge in the colour of the policy);
      * no S2-ablation or S3-ablation points (the ablations are covered by Figs. "budget" and "compute");
      * the reference lines (spiral, correlated random walk, direct transit) are named in the legend, not on the axes, so
        that no black line is read as the black markers of the suites;
      * in (b) a median that is a lower bound (an unsuccessful episode at or below it, the rule of Table "benchmark") is
        drawn at its value with an upward arrow; the correlated random walk, whose median over all sites is such a lower
        bound, is drawn in (a) only.
    The legend above (a): colours (policies, named by training path) and shapes (site groups) in two blocks, then the
    reference lines.
    """
    from matplotlib.transforms import offset_copy

    PB = json.loads(BENCH_JSON.read_text())
    XS = json.loads(SITESPEC_JSON.read_text())
    refs = Bm["references"]
    rows = bench_values(Bm, PB, XS)
    hours = [r["hours"] for r in rows]
    x0, x1 = BENCH_X0, max(hours) * 1.15
    assert min(hours) > x0 * 1.5, "a policy lies near the left end of the hour axis"
    drawn: dict = {}
    # reference lines (no training), named in the legend only
    ref_style = {"spiral": ("Spiral", PATTERN_GREY, PATTERN_STYLE["spiral"]["ls"]), "crw": ("Correlated random walk", CRW_COLOR, CRW_DASH)}
    left_out = []
    for key, (lab, col, ls) in ref_style.items():
        y = refs[key]["capture_pct"]
        rec = PB["records"][key]["scopes"]["all"]
        assert abs(rec["capture_pct"] - y) < 1e-9, key
        ax_c.axhline(y, color=col, ls=ls, lw=1.1, zorder=2)
        drawn[f"{key}|success"] = y
        if rec["median_is_lower_bound"]:
            left_out.append(key)
        else:
            t = 100 * rec["median_multiple"]
            assert TIME_LIM[0] < t < TIME_LIM[1], (key, t)
            if ax_t is not None:
                ax_t.axhline(t, color=col, ls=ls, lw=1.1, zorder=2)
            drawn[f"{key}|po"] = t
    if ax_t is not None:
        ax_t.axhline(100.0, color=TRANSIT_COLOR, ls="-", lw=0.8, zorder=2)      # the direct transit to the source, P_o = 100 %
    # the values: hollow site groups first, the filled all-sites value on top
    def shifted(ax, dx: float, dy: float = 0.0):
        return offset_copy(ax.transData, fig=ax.figure, x=dx, y=dy, units="points")

    for r in rows:
        x, col = r["hours"], r["color"]
        for sc, regime in list(SCOPE_REGIME.items()) + [("all", None)]:
            v = r["scopes"][sc]
            z = 6 if regime is None else 5
            dx = 0.0 if regime is None else DODGE_PT[regime]
            # 7 Dec 2026: vertical bar from the lowest to the highest seed; the all-sites marker also carries the range of
            # the training hours over seeds (one per policy, so drawn once)
            for ax, key_ in [(a_, k_) for a_, k_ in ((ax_c, "success_seeds"), (ax_t, "po_seeds")) if a_ is not None]:
                vs = v.get(key_) or []
                if len(vs) >= 2:
                    ax.plot([x, x], [min(vs), max(vs)], color=col, lw=SEED_BAR_LW, solid_capstyle="butt", zorder=z - 1,
                            transform=shifted(ax, dx))
                if regime is None and r["hours_range"][1] > r["hours_range"][0]:
                    y_ = v["success"] if ax is ax_c else v["po"]
                    ax.plot(r["hours_range"], [y_, y_], color=col, lw=SEED_BAR_LW, solid_capstyle="butt", zorder=z - 1)
            ax_c.plot(x, v["success"], zorder=z, transform=shifted(ax_c, dx), **regime_kw(regime, col))
            if ax_t is not None:
                ax_t.plot(x, v["po"], zorder=z, transform=shifted(ax_t, dx), **regime_kw(regime, col))
            assert TIME_LIM[0] < v["po"] < TIME_LIM[1] / 1.4, (r["label"], sc, v["po"])
            if v["po_lower_bound"] and ax_t is not None:      # an upward arrow just above the marker
                ax_t.plot(x, v["po"], ls="none", marker=r"$\uparrow$", ms=6.0, color=col, transform=shifted(ax_t, dx, 6.6), zorder=z,
                          clip_on=False)
            drawn[f"{r['key']}|{sc}"] = {"hours": x, "success": v["success"], "po": v["po"], "po_lower_bound": v["po_lower_bound"],
                                         "sideways_offset_pt": dx}
    ticks = [t for t in (50, 100, 200, 300, 500, 1000, 1500) if x0 <= t <= x1]
    for ax in [a for a in (ax_c, ax_t) if a is not None]:
        # 1 Dec 2026: the cube-root axis of Fig. "compute"
        ax.set_xscale("function", functions=(HOUR_FWD, HOUR_INV))
        ax.set_xlim(x0, x1)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:d}" for t in ticks])
        ax.minorticks_off()
        ax.grid(axis="both", color="#E3E3E3", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel("Cumulative training time (h)")
    ax_c.set_ylim(0, 102)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_ylabel("Benchmark success rate (%)")
    if ax_t is not None:
        ax_t.set_yscale("log")
        ax_t.set_ylim(*TIME_LIM)
        ax_t.set_yticks(TIME_TICKS)
        ax_t.set_yticklabels([f"{t:d}" for t in TIME_TICKS])
        ax_t.minorticks_off()
        ax_t.set_ylabel("Median normalised search time\n$P_{\\mathrm{o}}$ when found (%)", linespacing=1.0)
    # the legend above (a): colour = policy and shape = site group, side by side; the reference lines and the
    # lower-bound arrow in the empty lower band of (a), where no value lies
    colour = [Line2D([], [], color=r["color"], lw=5.0, solid_capstyle="butt", label=r["label"]) for r in rows]
    shape = [Line2D([], [], label=ALL_SITES_LABEL, **regime_kw(None, NEUTRAL))]
    shape += [Line2D([], [], label=REGIME_LABEL[g], **regime_kw(g, NEUTRAL)) for g in SCOPE_REGIME.values()]
    lines = [Line2D([], [], color=PATTERN_GREY, ls=PATTERN_STYLE["spiral"]["ls"], lw=1.1, label="Spiral"),
             Line2D([], [], color=CRW_COLOR, ls=CRW_DASH, lw=1.1, label="Correlated random walk"),
             Line2D([], [], color=TRANSIT_COLOR, lw=0.8, label="Direct transit to the source")]
    if ax_t is None:     # the direct transit is drawn in the time panel only
        lines = lines[:-1]
    if any(r["scopes"][sc]["po_lower_bound"] for r in rows for sc in r["scopes"]):     # 7 Dec 2026: none since P_o is over successes
        lines.append(Line2D([], [], ls="none", marker=r"$\uparrow$", ms=6.0, color=NEUTRAL, label="Lower bound"))
    kw = dict(frameon=False, handletextpad=0.5, borderaxespad=0.0, labelspacing=0.25, alignment="left")
    fig_ = ax_c.figure
    rr = fig_.canvas.get_renderer()
    W_, H_ = fig_.get_size_inches()
    # legends of the axes of (a) (so that save_panels counts them with panel (a)), placed from the top left of the page
    col_leg = ax_c.legend(handles=colour, loc="upper left", bbox_to_anchor=(0.03 / W_, 1.0 - 0.03 / H_), bbox_transform=fig_.transFigure,
                          ncol=1, handlelength=1.2, title="Colour: policy", **kw)
    ax_c.add_artist(col_leg)
    fig_.canvas.draw()
    cb = col_leg.get_window_extent(rr)
    # in figure coordinates (a display anchor would move when save_panels crops the page or the dpi changes)
    shp_leg = ax_c.legend(handles=shape, loc="upper left", bbox_to_anchor=((cb.x1 + 0.16 * fig_.dpi) / fig_.bbox.width, 1.0 - 0.03 / H_),
                          bbox_transform=fig_.transFigure, ncol=1, handlelength=1.2, title="Shape: acoustic regime", **kw)
    ax_c.add_artist(shp_leg)
    ln_leg = ax_c.legend(handles=lines, loc="lower left", bbox_to_anchor=(0.02, 0.03), ncol=1, handlelength=2.2, **kw)
    for lg in (col_leg, shp_leg):
        lg.get_title().set_fontweight("bold")
    fig_.canvas.draw()
    for lg in (col_leg, shp_leg):
        bb = lg.get_window_extent(rr)
        assert bb.x0 >= fig_.bbox.x0 and bb.x1 <= fig_.bbox.x1 and bb.y1 <= fig_.bbox.y1, "a legend leaves the page"
        assert bb.y0 >= ax_c.get_window_extent(rr).y1, "the legend above (a) reaches into the axes"
    # no value inside the line legend of (a)
    lb = ln_leg.get_window_extent(rr).transformed(ax_c.transData.inverted())
    assert all(not (lb.y0 <= r["scopes"][sc]["success"] <= lb.y1) for r in rows for sc in r["scopes"]), "a value under the line legend of (a)"
    assert lb.y1 < min(refs[k]["capture_pct"] for k in refs), "the line legend of (a) reaches a reference line"
    return {"drawn": drawn, "rows": rows, "left_out_of_time_panel": left_out,
            "definition": "policies: mean over seeds of paper_bench.json stages.<arm>.scopes.<scope> capture_pct and 100 x "
                          "median_multiple (Table benchmark; all sites = 900 episodes per seed pooled); suites: the same statistic of "
                          "paper_sitespec.json family.three.group.<scope>.own; x: mean recorded hours over seeds (paper_compute.json)"}


def panels_tex(sizes: dict, Bm: dict, P: dict, T: dict) -> str:
    """The subfigures with their sub-captions."""
    cap_a = r"Curriculum ending in Stage~3B or Stage~2B."     # 20 Dec 2026: Stage 2B is in this panel again # 26 Nov 2026: sub-captions as short as possible; the rest is in the caption
    SHORT_CAPS = True
    cap_a_long = r" Stage~2B is drawn to its step budget of \pgBudSfourBM~million steps."
    pre =[s for a in PRE for s in P[a]["seeds"].values()]
    if pre and all(s["handed_over_at_promotion"] for s in pre):
        cap_a_long += r" Stage~0 and Stage~1 are drawn to the promotion step, where the next stage began."
    elif pre:
        cap_a_long += r" Stage~0 and Stage~1 are drawn to the step at which the next stage began."
    if not SHORT_CAPS:
        cap_a = r"Curriculum: training success in the acoustic setting of each stage." + cap_a_long
    cap_ab = r"Runs started from random weights, without Stages~0 and~1."
    if not SHORT_CAPS:
        cap_ab = (r"Ablations, on the axes of~\subref{fig:compute_a}: nine-site training from random initialisation, range-independent"
                  r" (S2-ablation) and range-dependent (S3-ablation), and Stage~3 from the final S2-ablation policy.")
        if "S4ad" in T:
            cap_ab += r" Stage~3B from random initialisation."
    kinds = {p["kind"] for p in Bm["policies"]} | {s["kind"] for s in Bm["sets"]}
    cap_b = r"Benchmark success rate over all nine sites with 95\,\% Wilson interval, one marker per seed."
    if "earlier" in kinds:
        cap_b += r" Open markers: policies benchmarked before the end of training."
    if "part" in kinds:
        cap_b += r" Half-filled markers: policies at half of the step budget."
    if "b" not in sizes:      # MERGE_BUDGET: panel (a) only; the paper sets the step panels of Fig. "budget" below it
        return "\n".join([
            "% generated by experiments/paper_c/figures/fig_paper_compute.py; do not edit (7 Dec 2026: panel (a) of the merged figure)",
            rf"\begin{{subfigure}}[t]{{{sizes['a'][0]:.2f}in}}\centering",
            rf"  \includegraphics{{figures/generated/{NAME}_a.pdf}}",
            r"  \caption{Training success against cumulative training hours.}\label{fig:compute_a}",
            r"\end{subfigure}",
            ""])
    return "\n".join([
        "% generated by experiments/paper_c/figures/fig_paper_compute.py; do not edit",
        rf"\begin{{subfigure}}[t]{{{sizes['a'][0]:.2f}in}}\centering",
        rf"  \includegraphics{{figures/generated/{NAME}_a.pdf}}",
        rf"  \caption{{{cap_a}}}\label{{fig:compute_a}}",
        r"\end{subfigure}",
        "",
        rf"\begin{{subfigure}}[t]{{{sizes['b'][0]:.2f}in}}\centering",
        rf"  \includegraphics{{figures/generated/{NAME}_b.pdf}}",
        rf"  \caption{{{cap_ab}}}\label{{fig:compute_b}}",
        r"\end{subfigure}",
        ""])


def report(T: dict, Bm: dict, C: dict, P: dict) -> None:
    print("\nPanel (a), Stage 0 and Stage 1: cumulative hours of the first and last evaluation drawn, hand-over step (millions), "
          "success at the hand-over, node per seed")
    for arm, A in P.items():
        print(f"  {A['name']:14s}", {s: (round(v["hours"][0], 2), round(v["hours"][-1], 2), v["handover_step"] / 1e6, v["success"][-1], v["node"])
                                     for s, v in A["seeds"].items()},
              f"| threshold {A['threshold_captures']} of 100 | mean at {len(A['mean']['steps'])} common steps to", round(A["mean"]["hours"][-1], 2) if A["mean"]["hours"] else None, "h")
    for s, v in C.get("stage0_stage1_share", {}).items():
        print(f"  seed {s}: Stage 0 plus Stage 1 {v['stage0_stage1_hours']:.2f} h of {v['chain_hours_at_stage3_budget']:.1f} h to the Stage 3 budget ({v['share_pct']:.2f} %)")
    print("Panel (a): cumulative recorded hours (start of the stage, last evaluation drawn) and node per seed")
    for arm, A in T.items():
        print(f"  {A['name']:14s}", {s: (round(v["hours_before"], 1), round(v["hours"][-1], 1), v["steps"][-1] // 1_000_000, v["node"]) for s, v in A["seeds"].items()},
              "| mean to", round(A["mean"]["hours"][-1], 1) if A["mean"]["hours"] else None, "h")
    print("Panel (b): hours, capture rate (%), Wilson interval, stage step (millions)")
    for p in Bm["policies"]:
        print(f"  {p['label']:26s} {p['kind']:8s} {p['hours']:6.1f} h  {p['capture_pct']:5.1f}  [{p['lo']:.1f}, {p['hi']:.1f}]  {p['stage_step'] / 1e6:6.1f}  ({p['step_from']})")
    for s in Bm["sets"]:
        print(f"  {s['label']:26s} {s['kind']:8s} {s['hours']:6.1f} h  {s['capture_pct']:5.1f}  [{s['lo']:.1f}, {s['hi']:.1f}]  last stage "
              f"{s['last_stage_steps_range'][0] / 1e6:.0f} to {s['last_stage_steps_range'][1] / 1e6:.0f} M")
    print("  references:", {k: round(v["capture_pct"], 1) for k, v in Bm["references"].items()})
    K = C["chain_against_random"]
    print(f"\nStatement 1 (chain against S3d at {K['common_step'] / 1e6:.0f} M Stage 3 steps): chain {K['chain_hours_range'][0]:.0f} to {K['chain_hours_range'][1]:.0f} h "
          f"for {K['chain_level_mean']:.1f} %, S3d {K['random_hours_range'][0]:.0f} to {K['random_hours_range'][1]:.0f} h for {K['random_level_mean']:.1f} %")
    for s, v in K["by_seed"].items():
        print(f"  seed {s}: chain {v['chain_hours']:.1f} h ({v['chain_level']:.1f} %, {v['nodes'][0]}), S3d {v['random_hours']:.1f} h ({v['random_level']:.1f} %, {v['nodes'][1]}), "
              f"difference {v['chain_minus_random_hours']:+.1f} h; first Stage 3 evaluation {v['chain_first_evaluation']:.0f} % at {v['chain_first_evaluation_hours']:.1f} h; "
              f"S3d record ends at {v['random_record_end_hours']:.1f} h with {v['random_level_at_end']:.1f} %, chain at those hours {v['chain_level_at_those_hours']:.1f} %")
    d = K["difference_hours"]
    print(f"  chain minus S3d: {d['mean']:+.1f} h, 95 % t interval {d['lo']:+.1f} to {d['hi']:+.1f} h; chain faster on {K['seeds_chain_faster']} of {d['n']} seeds; "
          f"lowest Stage 3 evaluation {K['lowest_chain_evaluation']:.0f} %, highest S3d evaluation {K['highest_random_evaluation']:.0f} %")
    if "stage3_against_stage2" in C:
        P = C["stage3_against_stage2"]
        print("Statement 2 (final Stage 3 policy against final Stage 2 policy of the same seed):")
        for s, v in P["by_seed"].items():
            print(f"  seed {s}: capture {v['capture_difference']:+.1f} points, hours {v['stage2_policy_hours']:.1f} -> {v['stage3_policy_hours']:.1f} ({v['hours_difference']:+.1f} h; "
                  f"Stage 3 alone {v['stage3_hours']:.1f} h; Stage 3 started from Stage 2 step {v['stage2_handover_step'] / 1e6:.0f} M, benchmarked Stage 2 policy at {v['stage2_policy_step'] / 1e6:.0f} M)")
        c, h = P["capture_difference"], P["hours_difference"]
        print(f"  capture {c['mean']:+.1f} points (95 % t interval {c['lo']:+.1f} to {c['hi']:+.1f}); hours {h['mean']:+.0f} h ({min(h['values']):.0f} to {max(h['values']):.0f})")
    print("Statement 3 (set of nine domain-specific policies against the generalised Stage 3 policy of the same seed):")
    for key, name in (("sets_against_generalised", "Stage 3"), ("sets_against_generalised_stage4b", "Stage 4b (not drawn)")):
        for s, v in C[key].items():
            print(f"  {name}, seed {s}: set {v['set_hours']:.0f} h ({v['set_kind']}, {v['set_steps'] / 1e6:.0f} M steps), generalised {v['generalised_hours']:.0f} h, "
                  f"ratio {v['ratio']:.2f}, generalised share {v['generalised_share_pct']:.0f} %, capture {v['capture_difference']:+.1f} points")


def layout():
    """The page: 25 Nov 2026: the panels are stacked, each across the full text width. 25 Nov 2026: three panels, (a) the
    curriculum, (b) the ablations on the same axes, (c) the benchmark; the legends of (a) and (b) are inside their
    axes, the legend of (c) above its axes.
    """
    W = TEXT_WIDTH_IN
    left, right = 0.50, 0.08                     # vertical-axis labels; right edge
    top, ha, hab, xlab, gap = 0.10, 1.70, 1.60, 0.42, 0.10   # 1 Dec 2026: shorter (page limit); was 2.15, 1.60
    H = top + ha + xlab + gap + hab + xlab
    fig = plt.figure(figsize=(W, H))
    yb = xlab
    ya = yb + hab + gap + xlab
    ax_a = fig.add_axes([left / W, ya / H, (W - left - right) / W, ha / H])
    ax_ab = fig.add_axes([left / W, yb / H, (W - left - right) / W, hab / H])
    # an invisible strip that carries the saved page of panel (a) to the top of the figure (the stars at 100 %)
    from matplotlib.patches import Rectangle
    top_a = fig.add_artist(Rectangle((left / W, ya / H), 0.1 / W, (ha + top) / H, transform=fig.transFigure, fill=False, ec="none", lw=0))
    return fig, ax_a, ax_ab, top_a


def layout_merged():
    """MERGE_BUDGET: panel (a) alone, full text width, the legend above the axes."""
    W = TEXT_WIDTH_IN
    left, right, top, leg, ha, xlab = 0.50, 0.08, 0.02, 0.52, 1.80, 0.42
    H = xlab + ha + leg + top
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, xlab / H, (W - left - right) / W, ha / H])
    return fig, ax


def layout_bench_one():
    """BENCH_TIME_PANEL False: the success panel alone, as panel (a) of layout_bench_pair."""
    W = COLUMN_WIDTH_IN
    left, right, top, leg, ha, xlab = 0.62, 0.06, 0.02, 0.98, 1.75, 0.40
    H = xlab + ha + leg + top
    fig = plt.figure(figsize=(W, H))
    ax_c = fig.add_axes([left / W, xlab / H, (W - left - right) / W, ha / H])
    return fig, ax_c


def layout_bench_pair():
    """Fig. "computebench" (27 Nov 2026): one text column, (a) capture rate above (b) median oracle time percentage, both
    on the same hour axis; the legend above (a). 6 Dec 2026: a taller legend (colour, shape and line blocks)."""
    W = COLUMN_WIDTH_IN
    left, right, top, leg, ha, hb, xlab, gap = 0.62, 0.06, 0.02, 0.98, 1.75, 1.55, 0.40, 0.14
    H = xlab + hb + gap + xlab + ha + leg + top
    fig = plt.figure(figsize=(W, H))
    ax_t = fig.add_axes([left / W, xlab / H, (W - left - right) / W, hb / H])
    ax_c = fig.add_axes([left / W, (xlab + hb + gap + xlab) / H, (W - left - right) / W, ha / H])
    return fig, ax_c, ax_t


def layout_bench():
    """The benchmark panel as a one-column figure of its own: the stage legend above the axes in two columns."""
    W = COLUMN_WIDTH_IN
    left, right, top, leg, hb, xlab = 0.50, 0.06, 0.02, 0.86, 2.10, 0.40
    H = xlab + hb + leg + top
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, xlab / H, (W - left - right) / W, hb / H])
    return fig, ax


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Fig. compute (Paper C)")
    ap.add_argument("--from-json", action="store_true",
                    help="draw from the stored output/paper_compute.json (training, pretraining, benchmark, threshold); "
                         "no training or benchmark record is read and no macro or JSON file is written (25 Nov 2026)")
    if ap.parse_args().from_json:
        apply_style()
        plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})  # 1 Dec 2026: all text at least 8 pt
        D = json.loads(OUT_JSON.read_text())
        T, P, Bm, thr = D["training"], D["pretraining"], D["benchmark"], D["threshold_captures"]
        draw_figure(T, P, Bm, thr)
        print("drawn from", OUT_JSON, "(no macro or JSON written)")
        return 0
    apply_style()
    plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})  # 1 Dec 2026: all text at least 8 pt
    rec = Record()
    T = training(rec)
    P = pretraining(rec)
    print(" ", check_against_budget_json(rec))
    print(" ", check_pre_against_budget_json(P))
    K4 = check_last_stages_against_budget_json(rec, T)
    print(" ", K4.get("summary") or K4.get("note"))
    Bm = benchmark(rec)
    C = statements(rec, T, Bm)
    C["stage0_stage1_share"] = pre_share(rec, P)
    thr = B.wilson_captures(rec.run("S2", B.SEEDS[0])["config"]["success_threshold"], rec.run("S2", B.SEEDS[0])["config"]["n_eval_episodes"])

    # Drawn as --from-json draws it: in JSON the keys of the seeds are text, and here they are numbers.
    draw_figure(*json.loads(json.dumps([T, P, Bm, thr], default=lambda o: None)))

    M, F = macros(T, Bm, C)
    write_macros(M, F)
    L = last_stages(T)
    L["check_against_budget_json"] = K4
    OUT_JSON.write_text(json.dumps({"record": str(B.T7), "rules": "hours: paper_budget.py (pick, lineage, elapsed), earlier stages to the hand-over step; "
                                    "sets: paper_sitespec.chain_cost; nothing extrapolated", "threshold_captures": thr, "training": T, "pretraining": P,
                                    "benchmark": Bm,
                                    "statements": C, "macros": M, "flags": F, "last_stages": L}, indent=1, default=lambda o: None))
    print("wrote", OUT_JSON)
    report(T, Bm, C, P)
    report_last_stages(L)
    return 0


def draw_figure(T: dict, P: dict, Bm: dict, thr: int) -> None:
    """The figure, its panels and paper_compute_panels.tex from the drawn values (from the records, or --from-json)."""
    from matplotlib.legend import Legend
    if MERGE_BUDGET:
        fig, ax_a = layout_merged()
        draw_training(ax_a, T, P, thr, "curriculum")
        save(fig, NAME, exts=("pdf", "png"))
        sizes = save_panels(fig, [("a", [ax_a] + [a for a in ax_a.get_children() if isinstance(a, Legend)])], NAME)
    else:
        fig, ax_a, ax_ab, top_a = layout()
        draw_training(ax_a, T, P, thr, "curriculum")
        draw_training(ax_ab, T, P, thr, "ablation")
        assert ax_a.get_xlim() == ax_ab.get_xlim() and ax_a.get_ylim() == ax_ab.get_ylim(), "the two training panels share the axes"
        save(fig, NAME, exts=("pdf", "png"))
        sizes = save_panels(fig, [("a", [ax_a, top_a]), ("b", [ax_ab])], NAME)
    assert max(v[0] for v in sizes.values()) <= TEXT_WIDTH_IN + 0.01, "a panel is wider than the text width"
    plt.close(fig)
    if BENCH_STEPS_PAIR:
        fig_c, ax_h, ax_s = layout_bench_steps_pair()
        info = draw_benchmark_steps_pair(ax_h, ax_s, Bm, P, T)
        r = fig_c.canvas.get_renderer()
        w_c, h_c = fig_c.get_size_inches()
        for ax in (ax_h, ax_s):
            bb = ax.get_tightbbox(r).transformed(fig_c.dpi_scale_trans.inverted())
            assert bb.x0 >= -0.01 and bb.x1 <= w_c + 0.01 and bb.y0 >= -0.01 and bb.y1 <= h_c + 0.01, f"a benchmark panel leaves its page: {bb}"
        save(fig_c, f"{NAME}_bench", exts=("pdf", "png"))
        bsizes = save_panels(fig_c, [("bench_legend", list(fig_c.legends)), ("bench_a", [ax_h]), ("bench_b", [ax_s])], NAME)
        total_w = bsizes["bench_a"][0] + bsizes["bench_b"][0]
        print(f"  benchmark pair widths: a={bsizes['bench_a'][0]:.3f} in, b={bsizes['bench_b'][0]:.3f} in, sum={total_w:.3f} in of {TEXT_WIDTH_IN:.3f} in")
        assert total_w <= TEXT_WIDTH_IN - 0.02, f"benchmark panels too wide for one row: {bsizes}"
        plt.close(fig_c)
        (OUT / f"{NAME}_bench_numbers.json").write_text(json.dumps(info, indent=1) + "\n")
        tex = OUT / f"{NAME}_panels.tex"
        tex.write_text(panels_tex(sizes, Bm, P, T))
        print("wrote", tex)
        wa, wb = bsizes["bench_a"][0], bsizes["bench_b"][0]
        (OUT / f"{NAME}_bench.tex").write_text(
            "% generated by experiments/paper_c/figures/fig_paper_compute.py; do not edit (8 Dec 2026: concurrent hours and total steps)\n"
            f"\\includegraphics{{figures/generated/{NAME}_bench_legend.pdf}}\n\n\\smallskip\n"
            f"\\begin{{subfigure}}[t]{{{wa:.2f}in}}\\centering\\includegraphics{{figures/generated/{NAME}_bench_a.pdf}}"
            f"\\caption{{}}\\label{{fig:computebench_a}}\\end{{subfigure}}\\hfill\n"
            f"\\begin{{subfigure}}[t]{{{wb:.2f}in}}\\centering\\includegraphics{{figures/generated/{NAME}_bench_b.pdf}}"
            f"\\caption{{}}\\label{{fig:computebench_b}}\\end{{subfigure}}\n")
        print("wrote", OUT / f"{NAME}_bench.tex")
        return
    if BENCH_TIME_PANEL:
        fig_c, ax_c, ax_t = layout_bench_pair()       # the benchmark: one text column, two panels (fig:computebench)
    else:
        (fig_c, ax_c), ax_t = layout_bench_one(), None
    info = draw_benchmark_pair(ax_c, ax_t, Bm)
    r = fig_c.canvas.get_renderer()
    w_c, h_c = fig_c.get_size_inches()
    for ax in [a for a in (ax_c, ax_t) if a is not None]:
        bb = ax.get_tightbbox(r).transformed(fig_c.dpi_scale_trans.inverted())
        assert bb.x0 >= -0.01 and bb.x1 <= w_c + 0.01 and bb.y0 >= -0.01 and bb.y1 <= h_c + 0.01, f"a benchmark panel leaves its page: {bb}"
    save(fig_c, f"{NAME}_bench", exts=("pdf", "png"))
    # invisible marks at both page edges: the two stacked panels are cropped to one width, so their axes line up
    def edges(ax):
        y = (ax.get_position().y0 + ax.get_position().height / 2)
        return [fig_c.text(xx, y, ".", alpha=0.0, fontsize=1) for xx in (0.004, 0.996)]
    # 6 Dec 2026: the legends above (a) are artists of its axes placed outside them; they are named so that the saved
    # page of (a) includes them
    legs_a = [a for a in ax_c.get_children() if isinstance(a, Legend)]
    if ax_t is not None:
        bsizes = save_panels(fig_c, [("bench_a", [ax_c] + edges(ax_c) + legs_a), ("bench_b", [ax_t] + edges(ax_t))], NAME, pad_pt=0.0)
        assert abs(bsizes["bench_a"][0] - bsizes["bench_b"][0]) < 0.005, bsizes
    else:
        bsizes = save_panels(fig_c, [("bench_a", [ax_c] + edges(ax_c) + legs_a)], NAME, pad_pt=0.0)
    assert max(v[0] for v in bsizes.values()) <= COLUMN_WIDTH_IN + 0.01, bsizes
    plt.close(fig_c)
    print("  benchmark panels:", {k: [round(x, 2) for x in v] for k, v in bsizes.items()}, "left out of (b):", info["left_out_of_time_panel"])
    (OUT / f"{NAME}_bench_numbers.json").write_text(json.dumps(info, indent=1) + "\n")
    tex = OUT / f"{NAME}_panels.tex"
    tex.write_text(panels_tex(sizes, Bm, P, T))
    print("wrote", tex)
    # 26 Nov 2026: the benchmark panel is a figure of its own (main.tex, fig:computebench); its caption is in main.tex
    if not BENCH_TIME_PANEL:
        (OUT / f"{NAME}_bench.tex").write_text("% generated by experiments/paper_c/figures/fig_paper_compute.py; do not edit (7 Dec 2026: the success panel only)\n"
                                              f"\\includegraphics{{figures/generated/{NAME}_bench_a.pdf}}\n")
        print("wrote", OUT / f"{NAME}_bench.tex")
        return
    (OUT / f"{NAME}_bench.tex").write_text("% generated by experiments/paper_c/figures/fig_paper_compute.py; do not edit (27 Nov 2026: two panels)\n"
                                          f"\\begin{{subfigure}}[t]{{\\columnwidth}}\\centering\n"
                                          f"  \\includegraphics{{figures/generated/{NAME}_bench_a.pdf}}\n"
                                          f"  \\caption{{Success rate.}}\\label{{fig:computebench_a}}\n"
                                          f"\\end{{subfigure}}\n\\par\\medskip\n"
                                          f"\\begin{{subfigure}}[t]{{\\columnwidth}}\\centering\n"
                                          f"  \\includegraphics{{figures/generated/{NAME}_bench_b.pdf}}\n"
                                          f"  \\caption{{Search time.}}\\label{{fig:computebench_b}}\n"
                                          f"\\end{{subfigure}}\n")
    print("wrote", OUT / f"{NAME}_bench.tex")


def last_stages(T: dict) -> dict:
    """Stage 4a and Stage 4b as drawn: per seed the last drawn step and its hours, the hand-over marker, the threshold
    star; the last step of the mean (the last grid step all five seeds reached, cut at the budget)."""
    out = {}
    for arm in LAST_STAGES:
        A, parent = T[arm], PARENT[arm]
        seeds = {}
        for seed, s in A["seeds"].items():
            kind, i = handover_marker(T, arm, parent, seed)
            p = T[parent]["seeds"][seed]
            seeds[seed] = {"last_drawn_step": s["steps"][-1], "hours_at_last_drawn_step": s["hours"][-1], "hours_before": s["hours_before"],
                           "reached_step": s["reached_step"], "at_budget": s["reached_step"] >= A["budget"],
                           "drawn_past_budget": s["steps"][-1] > A["budget"], "handover_step": s["handover_step"],
                           "handover_marker": kind, "handover_marker_at": [p["hours"][i], p["success"][i]],
                           "threshold_step_within_budget": s["threshold_step"]}
        m = A["mean"]
        out[arm] = {"name": A["name"], "parent": parent, "budget": A["budget"], "colour": CURVES[arm][0], "range_dependent": CURVES[arm][1],
                    "seeds": seeds, "seeds_at_budget": [s for s, v in seeds.items() if v["at_budget"]],
                    "seeds_short_of_budget": {s: v["reached_step"] for s, v in seeds.items() if not v["at_budget"]},
                    "mean_last_step": m["steps"][-1] if m["steps"] else None, "mean_last_hours": m["hours"][-1] if m["hours"] else None,
                    "mean_last_level": m["level"][-1] if m["level"] else None, "mean_points": len(m["steps"]),
                    "mean_seeds": m.get("seeds", [])}
    return out


def report_last_stages(L: dict) -> None:
    print("\nPanel (a), Stage 4a and Stage 4b: per seed last drawn step (millions), cumulative hours there, hand-over marker "
          "(on the parent stage), threshold step within the budget")
    for arm in LAST_STAGES:
        A = L[arm]
        print(f"  {A['name']} (from {PARENT[arm]}, budget {A['budget'] / 1e6:.0f} M): seeds at the budget {A['seeds_at_budget']}, "
              f"short of it {({s: f'{v / 1e6:.1f} M' for s, v in A['seeds_short_of_budget'].items()})}")
        for seed, v in A["seeds"].items():
            t = v["threshold_step_within_budget"]
            print(f"    seed {seed}: last drawn {v['last_drawn_step'] / 1e6:6.1f} M at {v['hours_at_last_drawn_step']:6.1f} h (stage from {v['hours_before']:.1f} h, "
                  f"record to {v['reached_step'] / 1e6:.1f} M); hand-over at parent step {v['handover_step'] / 1e6:.1f} M: {v['handover_marker']}; "
                  f"threshold {'-' if t is None else f'{t / 1e6:.0f} M (star)'}")
        print(f"    mean of seeds {A['mean_seeds']}: {A['mean_points']} points to step {A['mean_last_step'] / 1e6:.0f} M ({A['mean_last_hours']:.1f} h, {A['mean_last_level']:.1f} %)")
    print(" ", L["check_against_budget_json"].get("summary") or L["check_against_budget_json"].get("note"))


if __name__ == "__main__":
    raise SystemExit(main())
