"""Region transfer and the bridge: archived single-seed evidence (v31) on staging the world change.

Three curves from the archived seed-42 runs: the idealised-PE stage S4 (the acoustic change alone), the bridge
S4b (the world change at the median profile, matched geometry), the ATL3 combined change (world + lambda = 0.33
in one stage, matched geometry), and the North Atlantic combined change (world + variability + 6.2x domain, which
never recovered). Re-runs unchanged; the v32 ladder's S4 (real environment) is added when it exists.
"""

from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np

from style import AXIS_COLORS, COLORS, INK, MUTED, TEXT_WIDTH_IN, apply_style, panel_label, save, PAPER_B

V31 = PAPER_B / "results" / "v31"
V32 = PAPER_B / "results" / "v32"
SERIES = [
    ("Acoustic change alone: idealised PE (S4, earlier protocol)", V31 / "mintime_curriculum/seed_42/stage_3_S4_interp_pe/eval_history.csv", AXIS_COLORS["acoustic"], "-"),
    ("Bridge: real ATL3, median profile (matched geometry)", V31 / "mintime_atl3_curriculum/seed_42/stage_4_S4b_atl3_bridge/eval_history.csv", AXIS_COLORS["realism"], "-"),
    ("Combined: real ATL3 and $\\lambda$ = 0.33 in one stage", V31 / "mintime_atl3_combined/seed_42/stage_4_S5atl3_combined/eval_history.csv", COLORS["danger"], "--"),
    ("Combined, unmatched: North Atlantic, 6.2$\\times$ the area, $\\lambda$ = 0.33", V31 / "mintime_curriculum/seed_42/stage_4_S7a_r033_mismatch/eval_history.csv", COLORS["secondary"], ":"),
]
V32_S4 = V32 / "paperc_ladder/seed_42/stage_3_S4_atl3_real/eval_history.csv"


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    x = np.array([float(r["stage_step"]) for r in rows]) / 1e6
    y = np.array([float(r["success_rate"]) for r in rows])
    lcb = np.array([float(r["wilson_lcb95"]) for r in rows])
    gate = [i for i, r in enumerate(rows) if r.get("promoted") == "True"]
    return x, y, lcb, (gate[0] if gate else None)


def main() -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.6))
    series = list(SERIES)
    if V32_S4.exists():
        series.insert(0, ("Real environment at once: ATL3 seabed and PE (S4, this ladder)", V32_S4, INK, "-"))
    for label, path, col, ls in series:
        if not path.exists():
            continue
        x, y, lcb, g = load(path)
        ax.plot(x, y, color=col, ls=ls, lw=1.2, label=label, zorder=3, marker="o" if x.size < 6 else None, ms=3)
        ax.fill_between(x, lcb, y, color=col, alpha=0.12, lw=0, zorder=2)
        if g is not None:
            ax.plot(x[g], y[g], marker="o", ms=5, color=col, mec="white", mew=0.7, zorder=5)
            ax.annotate(f"gate {x[g]:.0f}M", (x[g], y[g]), xytext=(4, -10), textcoords="offset points", fontsize=6, color=col)
    ax.axhline(0.6, color=MUTED, lw=0.6, ls=":"); ax.text(44.5, 0.61, "60 % gate", ha="right", va="bottom", fontsize=6, color=MUTED)
    ax.set_xlim(0, 45); ax.set_ylim(0, 1.0)
    ax.set_xlabel("Steps in the stage ($10^{6}$)"); ax.set_ylabel("Stage success rate")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.05), fontsize=6.2, frameon=True, framealpha=0.9, edgecolor="none")
    panel_label(ax, "Entering the real ocean: what transfers and what does not (archived seed 42)", x=0.0, y=1.02)
    save(fig, "bridge")
    plt.close(fig)


if __name__ == "__main__":
    main()
