"""The curriculum against training alone: for the R3, M1 and M2 tasks, success at the stage's evaluations against
steps spent on that task, for the policy trained from scratch on the task (paperc_direct_*) and for the ladder's stage,
which enters warm-started. Gates are marked; the ladder's cumulative cost before the stage is in the title.
PAPERC_RUN selects the ladder run (experiment/seed_<s>); direct runs are seed 44 unless PAPERC_DIRECT_SEED is set."""

from __future__ import annotations

import csv
import os

import matplotlib.pyplot as plt
import numpy as np

from style import AXIS_COLORS, COLORS, DIRECT_COLOR, MUTED, TEXT_WIDTH_IN, apply_style, panel_label, save, PAPER_B

V32 = PAPER_B / "results" / "v32"
RUN = V32 / os.environ.get("PAPERC_RUN", "paperc_ladder_plainent/seed_44")
DSEED = os.environ.get("PAPERC_DIRECT_SEED", "44")
TASKS = [("R3", "R3_atl3_lag90", "paperc_direct_r3", "direct_R3_atl3_lag90", "ATL3, estimates up to 90 d (Range-independent)", "realism"),
         ("M1", "M1_multisite_lag90", "paperc_direct_m1", "direct_M1_multisite_lag90", "four sites, estimates up to 90 d (Range-independent)", "site"),
         ("M2", "M2_shelf_rd_lag90", "paperc_direct_m2", "direct_M2_shelf_rd_lag90", "two shelf sites (Range-dependent)", "site")]


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    x = np.array([float(r["stage_step"]) for r in rows]) / 1e6
    y = np.array([float(r["success_rate"]) for r in rows]); lcb = np.array([float(r["wilson_lcb95"]) for r in rows])
    gate = next((i for i, r in enumerate(rows) if r.get("promoted") == "True"), None)
    return x, y, lcb, gate


def main() -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.5), sharey=True, gridspec_kw={"wspace": 0.12})
    for k, (short, stage, dexp, dstage, title, axis) in enumerate(TASKS):
        ax = axes[k]
        d = next(iter(RUN.glob(f"stage_*_{stage}")), None)
        before = None
        if d is not None and (d / "eval_history.csv").exists():
            x, y, lcb, gate = load(d / "eval_history.csv")
            ax.plot(x, y, color=AXIS_COLORS[axis], lw=1.2, label=f"ladder stage {short} (warm start)", zorder=3)
            ax.fill_between(x, lcb, y, color=AXIS_COLORS[axis], alpha=0.15, lw=0)
            if gate is not None:
                ax.plot(x[gate], y[gate], marker="o", ms=4.5, color=AXIS_COLORS[axis], mec="white", mew=0.6, zorder=5)
            rows = list(csv.DictReader(open(d / "eval_history.csv")))
            before = (float(rows[0]["global_step"]) - float(rows[0]["stage_step"])) / 1e6
        dd = next(iter((V32 / dexp / f"seed_{DSEED}").glob(f"stage_*_{dstage}")), None)
        if dd is not None and (dd / "eval_history.csv").exists():
            x, y, lcb, gate = load(dd / "eval_history.csv")
            ax.plot(x, y, color=DIRECT_COLOR, lw=1.2, ls="--", label="from scratch on the task", zorder=3)
            ax.fill_between(x, lcb, y, color=DIRECT_COLOR, alpha=0.12, lw=0)
            if gate is not None:
                ax.plot(x[gate], y[gate], marker="o", ms=4.5, color=DIRECT_COLOR, mec="white", mew=0.6, zorder=5)
        ax.axhline(0.6, color=MUTED, lw=0.6, ls=":")
        ax.set_title(f"{short}: {title}" + (f"\nladder arrives after {before:.0f}M earlier steps" if before else ""), fontsize=7)
        ax.set_xlabel("Steps on the task ($10^{6}$)")
        ax.set_ylim(0, 1.0)
        if k == 0:
            ax.set_ylabel("Stage success rate")
            ax.legend(loc="lower right", fontsize=6, frameon=False)
        panel_label(ax, f"({chr(97 + k)})", x=-0.08 if k else -0.2, y=1.0)
    save(fig, "direct_vs_curriculum")
    plt.close(fig)


if __name__ == "__main__":
    main()
