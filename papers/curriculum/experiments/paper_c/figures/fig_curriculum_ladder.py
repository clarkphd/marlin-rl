"""The curriculum ladder: ten stages on four axes, with settings, oceans, severities and ceilings."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import AXIS_COLORS, COLORS, INK, MUTED, TEXT_WIDTH_IN, apply_style, save
AXIS_COLORS = {**AXIS_COLORS, "mismatch": COLORS["danger"]}

STAGES = [
    ("S1", "spatial", "Fixed source,\nfixed start", "Spherical, 100 Hz\nidealised Munk", "70 %", "10M"),
    ("S2", "spatial", "Random start", "Spherical, 100 Hz\nidealised Munk", "70 %", "20M"),
    ("S3", "spatial", "Random source\nand start", "Spherical, 100 Hz\nidealised Munk", "70 %", "200M"),
    ("S4", "realism", "Real seabed,\nmedian profile", "Range-indep., 15 Hz\nATL3 + GEBCO", "70 %", "100M"),
    ("S5", "realism", "Random day,\nprofile observed", "Range-indep., 15 Hz\nATL3, $c_{\\mathrm{obs}} = c_{\\mathrm{true}}$", "60 %", "40M"),
    ("R1", "mismatch", "Estimate up to\n7 days old", "Range-indep., 15 Hz\nATL3 record", "60 %", "40M"),
    ("R2", "mismatch", "Estimate up to\n30 days old", "Range-indep., 15 Hz\nATL3 record", "60 %", "40M"),
    ("R3", "mismatch", "Estimate up to\n90 days old", "Range-indep., 15 Hz\nATL3 record", "60 %", "40M"),
    ("M1", "site", "Site drawn\nper episode", "Range-indep., 15 Hz\nfour sites, $\\leq$ 90 d", "60 %", "40M"),
    ("M2", "site", "Real seabed\nalong the bearing", "Range-dep., 15 Hz\nshelf sites, $\\leq$ 90 d", "60 %", "10M"),
]
AXES = [
    ("spatial", "Spatial complexity", "Spherical, about $8.7\\times10^{3}$ steps/s", 0, 3),
    ("realism", "Real environment", "PE acoustics, real seabed,\nthen real profiles observed", 3, 5),
    ("mismatch", "Realistic mismatch", "a dated estimate observed, the truth in the water", 5, 8),
    ("site", "Environmental diversity", "four real sites, then the real seabed", 8, 10),
]


def main() -> None:
    apply_style()
    plt.rcParams["axes.grid"] = False
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1)
    ax.axis("off")
    bw, gap = 0.9, 0.1
    y0, bh = 0.15, 0.52
    # axis bands
    for key, title, note, i0, i1 in AXES:
        x0 = i0 * (bw + gap)
        x1 = i1 * (bw + gap) - gap
        ax.add_patch(FancyBboxPatch((x0, y0 - 0.05), x1 - x0, bh + 0.30, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc=AXIS_COLORS[key], ec="none", alpha=0.12, zorder=0))
        ax.text(x0 + 0.02, y0 + bh + 0.19, title, fontsize=7.5, fontweight="bold", color=AXIS_COLORS[key], ha="left", va="top", linespacing=1.05)
        ax.text(x0 + 0.02, y0 + bh + 0.065, note, fontsize=6.0, color=MUTED, ha="left", va="bottom", linespacing=1.05)
    # stage boxes
    for i, (name, axis, task, setting, thr, ceiling) in enumerate(STAGES):
        x = i * (bw + gap)
        ax.add_patch(FancyBboxPatch((x, y0), bw, bh, boxstyle="round,pad=0.005,rounding_size=0.02",
                                    fc="white", ec=AXIS_COLORS[axis], lw=1.0, zorder=2))
        ax.add_patch(FancyBboxPatch((x, y0 + bh - 0.11), bw, 0.11, boxstyle="round,pad=0.005,rounding_size=0.02",
                                    fc=AXIS_COLORS[axis], ec="none", zorder=3))
        ax.text(x + bw / 2, y0 + bh - 0.055, name, fontsize=8, fontweight="bold", color="white", ha="center", va="center", zorder=4)
        ax.text(x + bw / 2, y0 + bh - 0.17, task, fontsize=6.5, color=INK, ha="center", va="top", zorder=4, linespacing=1.15)
        ax.text(x + bw / 2, y0 + 0.19, setting, fontsize=5.6, color=MUTED, ha="center", va="top", zorder=4, linespacing=1.15)
        ax.text(x + bw / 2, y0 + 0.02, f"gate {thr}\nceiling {ceiling}", fontsize=5.8, color=INK, ha="center", va="bottom", zorder=4, linespacing=1.1)
        if i < len(STAGES) - 1:
            ax.add_patch(FancyArrowPatch((x + bw, y0 + bh / 2), (x + bw + gap, y0 + bh / 2), arrowstyle="-|>",
                                         mutation_scale=7, lw=0.8, color=INK, zorder=5))
    ax.text(0.0, 0.085, "Warm start: the policy and value networks pass unchanged from each stage to the next, and only the environment changes.\n"
            "Gates are Wilson lower bounds at 100 paired episodes. R3, M1 and M2 continue to their ceilings after their gates pass.",
            fontsize=6.3, color=MUTED, ha="left", va="top", linespacing=1.25)
    save(fig, "curriculum_ladder")
    plt.close(fig)


if __name__ == "__main__":
    main()
