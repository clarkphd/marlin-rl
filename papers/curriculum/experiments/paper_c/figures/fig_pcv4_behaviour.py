"""Behaviour change along the curriculum (Paper C, main text; 3 Nov 2026).

(a-c) Cumulative share of benchmark episodes captured against elapsed steps, per regime, for every curriculum stage and
      the Single-Stage Baseline at the curriculum's wall clock (the arrival-curve presentation of the MARLIN paper's
      search comparison). Source: the seed-44 benchmark cells hf_s44_<tag>_<site>_eval_rd_lag90.json (100 episodes per
      site, identical episode seeds for every policy), i.e. the same episodes as Table III.
(d)   Directness on PAIRED episodes: for each regime, the benchmark episodes captured by every policy from the Spherical
      Baseline to the Delayed-Estimate stage (S3, C1, C2, C3, C4lag); directness is the fewest steps that could have
      reached the capture radius, ceil((r0 - 3 km) / 500 m) with r0 the 3-D start range, divided by the steps taken
      (1 = a straight run). Restricting to episodes all five captured removes the selection effect of comparing the
      captured episodes of policies that capture different, easier or harder, subsets. Only the deep sites have a paired
      set large enough to summarise; S1, S2 and the Single-Stage Baseline capture too few episodes and are omitted.
(e)   Overlap of captured episodes: for each later policy and regime, the share of its captured benchmark episodes that the
      Spherical Baseline (S3) also captured, on the same episode seeds.
Writes figures/generated/pcv4_behaviour.{pdf,png} and pcv4_behaviour_numbers.json. No training or evaluation is run.

Subfigures: the (a)-(e) panel letters are no longer drawn, and each panel heading keeps its text without the letter.
Each panel is also saved on its own by style.save_panels (pcv4_behaviour_a... _e), for a LaTeX subfigure whose
sub-caption carries the letter, and the legend of the arrival curves as the strip pcv4_behaviour_legend. The layout
is unchanged.
"""
from __future__ import annotations

import glob
import json
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style  # noqa: F401
from style import (CLASS_COLORS, CLASS_LABEL, COLORS, DIRECT_COLOR, INK, MIN_TEXT_PT, MUTED, OUT, PAPER_B, PAPER_C, TEXT_WIDTH_IN,
                   apply_style, save, save_panels)
from pcv4_macros import display_code  # noqa: E402  (the codes shown: P1-P7; 4 Nov 2026)

SEED = 44
HELD = PAPER_C / "output" / "heldout"
R = PAPER_B / "results" / "v32"
SITES = {"deep": ["atl3", "ne_pacific", "indian_ocean"], "shelf": ["celtic_sea", "nw_australia", "grand_banks"],
         "shallow": ["north_sea", "yellow_sea", "persian_gulf"]}
#: policies drawn, in curriculum order, with the colour ramp from light (early) to dark (late); the baseline in red
POLICIES = [("S1", "Spherical-Fixed"), ("S2", "Spherical Random-Start"), ("S3", "Spherical Baseline"), ("C1", "Single-Site Flat"),
            ("C2", "Multi-Site Flat"), ("C3", "Multi-Site Bathymetric"), ("C4lag", "Delayed-Estimate"),
            ("D18M", "Single-Stage (18M)")]
RAMP = {"S1": "#d9d9d9", "S2": "#b5b5b5", "S3": "#8c8c8c", "C1": "#8fd3c1", "C2": COLORS["success"], "C3": "#4f7f7f",
        "C4lag": "#1c3434", "D18M": DIRECT_COLOR}
LS = {"S1": ":", "S2": "--", "S3": "-", "C1": ":", "C2": "-", "C3": "--", "C4lag": "-", "D18M": "-"}
STAGE_DIRS = [
    ("S1", R / "paperc_ladder_plainent" / f"seed_{SEED}" / "stage_0_S1_fixed_fixed", "sph"),
    ("S2", R / "paperc_ladder_plainent" / f"seed_{SEED}" / "stage_1_S2_fixed_random", "sph"),
    ("S3", R / "paperc_ladder_plainent" / f"seed_{SEED}" / "stage_2_S3_random_random", "sph"),
    ("C1", R / "pcv4_c1" / f"seed_{SEED}" / "stage_3_C1_atl3_median_true", "ri"),
    ("C2", R / "pcv4_c2" / f"seed_{SEED}" / "stage_4_C2_multisite_median_true", "ri"),
    ("C3", R / "pcv4_c3" / f"seed_{SEED}" / "stage_5_C3_multisite_full_true", "rd"),
    ("C4lag", R / "pcv4_c4lag" / f"seed_{SEED}" / "stage_6_C4lag_multisite_full", "rd"),
]
BASE_DIR = R / "pcv4_direct" / f"seed_{SEED}" / "stage_0_D_multisite_full_lag90"
SET_COLOR = {"sph": "#6C757D", "ri": COLORS["success"], "rd": "#2F4F4F"}
CAPTURE_M, STEP_M, MAX_STEPS = 3000.0, 500.0, 865  # battery ends an episode at step 865 (864 + 1 from float rounding)


def panel_heading(ax, text: str, y: float) -> None:
    """The panel's bold heading at its top left, where the lettered panel label was; the letter is now the sub-caption's."""
    ax.text(0.0, y, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=MIN_TEXT_PT, fontweight="bold", color=INK)


def oracle_steps(r0: float) -> int:
    return max(1, math.ceil(max(r0 - CAPTURE_M, 0.0) / STEP_M))


def cells(tag: str, regime: str) -> list[dict]:
    eps = []
    for site in SITES[regime]:
        d = json.loads((HELD / f"hf_s{SEED}_{tag}_{site}_eval_rd_lag90.json").read_text())
        eps += [dict(e, key=(site, int(e["seed"]))) for e in d["episodes"]]  # seeds repeat across sites
    return eps


def arrival_curve(eps: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0, MAX_STEPS + 1)
    caught = np.array([e["steps"] for e in eps if e["success"]])
    return t, np.array([(caught <= k).sum() for k in t]) / len(eps)


def gate_directness(stage_dir) -> tuple[np.ndarray, np.ndarray]:
    st = json.loads((stage_dir / "stage_state.json").read_text())
    g0 = st["final_global_timesteps"] - st["timesteps_used"]
    xs, ys = [], []
    for f in sorted(glob.glob(str(stage_dir / "eval_episodes" / "step_*.json"))):
        if "/._" in f:
            continue
        step = int(f.split("step_")[-1].split(".")[0])
        for e in json.loads(open(f).read())["episodes"]:
            if not e.get("success"):
                continue
            s0 = np.array(e["track_m"][0], float)
            src = np.array(e["source_m"], float)
            r0 = float(np.linalg.norm(s0 - src))
            xs.append((g0 + step) / 1e6)
            ys.append(oracle_steps(r0) / max(int(e["steps"]), 1))
    return np.array(xs), np.array(ys)


def main() -> None:
    apply_style()
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 4.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.85], hspace=0.62, wspace=0.30, left=0.075, right=0.985, top=0.84, bottom=0.10)
    axes_a = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax_d = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1:])
    nums = {"seed": SEED, "arrival": {}, "directness_paired": {}}

    # (a-c) arrival curves
    for ax, regime in zip(axes_a, ("deep", "shelf", "shallow")):
        orc = []
        for tag, name in POLICIES:
            eps = cells(tag, regime)
            t, c = arrival_curve(eps)
            ax.plot(t, 100 * c, color=RAMP[tag], ls=LS[tag], lw=1.3 if tag in ("C4lag", "D18M", "S3", "C2") else 1.0, zorder=3)
            nums["arrival"].setdefault(tag, {})[regime] = {"captured_by_200": float(c[200]), "captured_by_432": float(c[432]),
                                                         "captured_by_end": float(c[-1])}
            if tag == "C4lag":
                orc = [oracle_steps(e["start_range_m"]) for e in eps]
        t = np.arange(0, MAX_STEPS + 1)
        ax.plot(t, 100 * np.array([(np.array(orc) <= k).mean() for k in t]), color=MUTED, lw=0.8, ls="-.", zorder=2)
        ax.set_xlim(0, MAX_STEPS)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 200, 400, 600, 865])
        ax.set_xlabel("Elapsed steps")
        if regime == "deep":
            ax.set_ylabel("Episodes captured (%)")
        panel_heading(ax, f"{CLASS_LABEL[regime]} sites", y=1.03)

    # (d) directness on the deep-site episodes every stage from S3 to C4lag captured
    paired_tags = ["S3", "C1", "C2", "C3", "C4lag"]
    for regime in ("deep", "shelf", "shallow"):
        per = {tag: {e["key"]: e for e in cells(tag, regime)} for tag in paired_tags}
        common = sorted(set.intersection(*[{s for s, e in per[tag].items() if e["success"]} for tag in paired_tags]))
        nums["directness_paired"][regime] = {"n_paired": len(common)}
        if regime != "deep":
            continue
        for j, tag in enumerate(paired_tags):
            vals = np.array([oracle_steps(per[tag][s]["start_range_m"]) / per[tag][s]["steps"] for s in common])
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            ax_d.plot([j, j], [q1, q3], color=RAMP[tag], lw=3.0, solid_capstyle="butt", zorder=3)
            ax_d.plot([j], [med], marker="o", ms=4.0, color="white", mec=INK, mew=0.9, zorder=4)
            nums["directness_paired"][regime][tag] = {"median": float(med), "q1": float(q1), "q3": float(q3)}
        n_deep = len(common)
    ax_d.set_xticks(range(len(paired_tags)))
    ax_d.set_xticklabels([display_code(t) for t in paired_tags])
    ax_d.set_xlim(-0.6, len(paired_tags) - 0.4)
    ax_d.set_ylim(0, 1.0)
    ax_d.set_ylabel("Directness\n(median, quartiles)")
    panel_heading(ax_d, f"Deep sites, {n_deep} shared episodes", y=1.03)

    # (e) share of each policy's captured episodes that the Spherical Baseline also captured
    later = ["C1", "C2", "C3", "C4lag", "D18M"]
    w = 0.26
    for k, regime in enumerate(("deep", "shelf", "shallow")):
        s3 = {e["key"] for e in cells("S3", regime) if e["success"]}
        for j, tag in enumerate(later):
            caught = {e["key"] for e in cells(tag, regime) if e["success"]}
            share = len(caught & s3) / len(caught) if caught else float("nan")
            x = j + (k - 1) * w
            ax_e.bar(x, 100 * share, width=w * 0.92, color=CLASS_COLORS[regime], alpha=0.85, zorder=3)
            if share == 0:  # a zero bar is otherwise indistinguishable from a missing one
                ax_e.text(x, 1.5, "0", ha="center", va="bottom", fontsize=8, color=INK, zorder=4)
            nums.setdefault("overlap_with_S3", {}).setdefault(tag, {})[regime] = {"share": share, "n_captured": len(caught),
                                                                                "n_S3": len(s3)}
    ax_e.set_xticks(range(len(later)))
    ax_e.set_xticklabels([display_code(t) for t in later])
    ax_e.set_ylim(0, 100)
    ax_e.set_ylabel(f"Also captured by\n{display_code('S3')} (% of captures)")
    from matplotlib.patches import Patch
    ax_e.legend(handles=[Patch(color=CLASS_COLORS[r], alpha=0.85, label=CLASS_LABEL[r]) for r in ("deep", "shelf", "shallow")],
                loc="upper right", fontsize=8, frameon=False, ncol=3, handlelength=1.2)
    panel_heading(ax_e, "Captured episodes shared with the Spherical Baseline", y=1.03)

    handles = [Line2D([], [], color=RAMP[t], ls=LS[t], lw=1.4, label=f"{n} ({display_code(t)})") for t, n in POLICIES]
    handles.append(Line2D([], [], color=MUTED, ls="-.", lw=1.0, label="straight run to success radius (bound)"))
    legend = fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.0),
                        handlelength=2.2, columnspacing=1.2)
    (OUT / "pcv4_behaviour_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print("wrote", OUT / "pcv4_behaviour_numbers.json")
    save(fig, "pcv4_behaviour", exts=("pdf", "png"))
    # The legend of the arrival curves (a)-(c), whose codes (d) and (e) also use, is a strip above them.
    save_panels(fig, [("a", [axes_a[0]]), ("b", [axes_a[1]]), ("c", [axes_a[2]]), ("d", [ax_d]), ("e", [ax_e]),
                      ("legend", [legend])], "pcv4_behaviour")


if __name__ == "__main__":
    main()
