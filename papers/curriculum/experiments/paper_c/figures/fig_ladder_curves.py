"""Learning along the ladder: stage success and target-task success against cumulative steps, with the direct baseline.

Data: the archived v31 seed-42 ladder (S1–S4 from mintime_curriculum, S4b–R3 from mintime_atl3_curriculum; the
S4b–R3 stages ran on the pre-September snapshot field) and the ten v32 direct Range-independent policies. The script
re-runs unchanged on the campaign ladder (paperc_ladder, RUN_V32 below) once its stage histories exist.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from style import AXIS_COLORS, DIRECT_COLOR, INK, MUTED, STAGE_AXIS, TEXT_WIDTH_IN, apply_style, panel_label, save, PAPER_B

V31 = PAPER_B / "results" / "v31"
V32 = PAPER_B / "results" / "v32"
RUN_V32 = V32 / os.environ.get("PAPERC_RUN", "paperc_ladder/seed_42")  # experiment/seed_<s>
TARGET_STAGE = "R3"
LADDER_V31 = [
    ("S1", V31 / "mintime_curriculum/seed_42/stage_0_S1_fixed_fixed/eval_history.csv"),
    ("S2", V31 / "mintime_curriculum/seed_42/stage_1_S2_fixed_random/eval_history.csv"),
    ("S3", V31 / "mintime_curriculum/seed_42/stage_2_S3_random_random/eval_history.csv"),
    ("S4", V31 / "mintime_curriculum/seed_42/stage_3_S4_interp_pe/eval_history.csv"),
    ("S4b", V31 / "mintime_atl3_curriculum/seed_42/stage_4_S4b_atl3_bridge/eval_history.csv"),
    ("R1", V31 / "mintime_atl3_curriculum/seed_42/stage_5_S7atl3_r033_mismatch/eval_history.csv"),
    ("R2", V31 / "mintime_atl3_curriculum/seed_42/stage_6_S7atl3_r066_mismatch/eval_history.csv"),
    ("R3", V31 / "mintime_atl3_curriculum/seed_42/stage_7_S7atl3_r100_mismatch/eval_history.csv"),
]
DIRECT = [V32 / f"atl3_cached_direct/seed_{s}/stage_0_atl3_cached_direct/eval_history.csv" for s in range(42, 52)]


def load(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = {}
    for k in ("global_step", "stage_step", "success_rate", "wilson_lcb95", "target_success_rate", "promoted"):
        vals = []
        for r in rows:
            v = r.get(k, "")
            vals.append(np.nan if v in ("", None) else (float(v == "True") if k == "promoted" else float(v)))
        out[k] = np.asarray(vals)
    return out


def ladder_stages():
    if RUN_V32.exists() and any(RUN_V32.glob("stage_*/eval_history.csv")):
        stages = []
        for d in sorted(RUN_V32.glob("stage_*")):
            name = d.name.split("_", 2)[2].split("_")[0]
            if (d / "eval_history.csv").exists():
                stages.append((name, d / "eval_history.csv"))
        return stages, "v32"
    return LADDER_V31, "v31"


def iqm(x: np.ndarray) -> float:
    x = np.sort(x)
    k = int(np.floor(0.25 * x.size))
    return float(np.mean(x[k:x.size - k])) if x.size - 2 * k > 0 else float(np.mean(x))


def direct_curve():
    runs = [load(p) for p in DIRECT if p.exists()]
    grid = np.arange(1e6, 200e6 + 1, 1e6)
    mat = np.full((len(runs), grid.size), np.nan)
    for i, r in enumerate(runs):
        mat[i] = np.interp(grid, r["global_step"], r["success_rate"], left=np.nan, right=np.nan)
    rng = np.random.default_rng(0)
    centre = np.array([iqm(col[np.isfinite(col)]) for col in mat.T])
    boots = np.array([[iqm(rng.choice(col[np.isfinite(col)], col[np.isfinite(col)].size)) for col in mat.T] for _ in range(300)])
    return grid, centre, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0), len(runs)


def main() -> None:
    apply_style()
    stages, provenance = ladder_stages()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(TEXT_WIDTH_IN, 3.7), sharex=True, gridspec_kw={"height_ratios": [1.0, 0.75], "hspace": 0.12})
    offset = 0.0
    bounds = []
    for name, path in stages:
        d = load(path)
        x = d["global_step"] / 1e6
        col = AXIS_COLORS[STAGE_AXIS.get(name, "realism")]
        ax1.plot(x, d["success_rate"], color=col, lw=1.2, zorder=3)
        ax1.fill_between(x, d["wilson_lcb95"], d["success_rate"], color=col, alpha=0.15, lw=0, zorder=2)
        gate = np.flatnonzero(d["promoted"] > 0)
        if gate.size:
            ax1.plot(x[gate[0]], d["success_rate"][gate[0]], marker="o", ms=4, color=col, mec="white", mew=0.6, zorder=5)
        t = d["target_success_rate"]
        if provenance == "v31" and str(path).find("mintime_curriculum/") >= 0:
            t = np.full_like(t, np.nan)  # that archive's target was the North Atlantic task, not R3
        if name == TARGET_STAGE:
            t = d["success_rate"]  # the stage task is the final task
        if np.isfinite(t).any():
            ax2.plot(x[np.isfinite(t)], t[np.isfinite(t)], color=col, lw=1.2, zorder=3, marker="o", ms=2.5, mec="white", mew=0.4)
        bounds.append((name, x[0], x[-1], col))
    xmax = max(b[2] for b in bounds)
    for ax in (ax1, ax2):
        for name, x0, x1, col in bounds:
            ax.axvspan(x0, x1, color=col, alpha=0.06, lw=0, zorder=0)
            ax.axvline(x1, color="0.8", lw=0.5, zorder=1)
    prev_end, level = -1e9, 0
    for name, x0, x1, col in bounds:
        level = (level + 1) % 2 if (x1 - x0) < 12.0 and (x0 - prev_end) < 12.0 else 0
        ax1.text(0.5 * (x0 + x1), 1.03 + 0.09 * level, name, ha="center", va="bottom", fontsize=7, color=col, fontweight="bold", clip_on=False)
        prev_end = x1
    grid, centre, lo, hi, n = direct_curve()
    ax1.plot(grid / 1e6, centre, color=DIRECT_COLOR, lw=1.2, ls="--", zorder=4, label=f"Direct Range-independent, IQM of {n} seeds")
    ax1.fill_between(grid / 1e6, lo, hi, color=DIRECT_COLOR, alpha=0.12, lw=0, zorder=2)
    ax1.axhline(0.7, color=MUTED, lw=0.6, ls=":", zorder=1)
    ax1.text(xmax * 0.995, 0.71, "70 % gate", ha="right", va="bottom", fontsize=6, color=MUTED)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Stage success rate")
    ax1.legend(loc="lower right", fontsize=6.5, frameon=False)
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Success on the\nfinal task (R3)")
    ax2.set_xlabel("Cumulative environment steps ($10^{6}$)")
    ax2.set_xlim(0, max(xmax, 200.0))
    panel_label(ax1, "(a)", x=-0.075, y=1.0)
    panel_label(ax2, "(b)", x=-0.075, y=1.0)
    note = ("ladder: seed 42 (v31 archive); final-task curve from S4b, where the archive tracked it" if provenance == "v31"
            else f"ladder: campaign run {RUN_V32.parent.name}/{RUN_V32.name}; final task scored at the stage evaluations")
    ax2.text(0.995, 0.03, note, transform=ax2.transAxes, ha="right", va="bottom", fontsize=5.5, color=MUTED)
    save(fig, "ladder_curves")
    plt.close(fig)


if __name__ == "__main__":
    main()
