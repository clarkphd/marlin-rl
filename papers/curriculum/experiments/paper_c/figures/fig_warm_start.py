"""Figure: Warm-start mechanism between curriculum stages (supplementary figure S3).

Paper C's copy of Paper B's ``experiments/paper_b/figures/fig_warm_start.py`` (5 Oct 2026), with the same content:
three stage boxes (Stage k, k+1, k+2 with environment configurations A, B (harder), C (hardest)), the policy weights
theta passed on unchanged (solid green arrows, "theta preserved") while only the environment changes (dashed red
arrows, "new environment"). Paper B's stage colours are kept.

Abbreviations spelled out: the box text "Env config A" is now "Environment A" (the full "Environment configuration
A", 1.47 in at 9 pt, does not fit a 1.33 in box) and the arrow label "new env" is "new environment"; the gap between
the boxes widens from 0.72 to 0.82 in to hold that label.

Layout: drawn with Paper C's ``style`` at its printed width, 0.8 of the text width (5.71 in), and included at
natural size, so a font size here is the printed size. The boxes are 40 % shorter than the printed Paper B boxes,
the text inside them is 9 pt (it printed at about 5 to 7 pt) and the arrow labels are at the 8 pt floor. The drawing
is in inches: the axes fill the figure and one data unit is one inch.

Writes figures/schematics/warm_start_mechanism.pdf in the Paper C folder. Run from the repository root.
"""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

import style
from style import COLORS, TEXT_WIDTH_IN, apply_style, save

NAME = "warm_start_mechanism"
SCHEMATICS = style.OUT.parent / "schematics"
#: Paper B's COLORS["stage_list"][1:4], the stage colours of the original figure.
STAGE_COLORS = ("#2ECC71", "#F39C12", "#E74C3C")
STAGES = [
    ("Stage $k$", STAGE_COLORS[0], "Environment A"),
    ("Stage $k{+}1$", STAGE_COLORS[1], "Environment B (harder)"),
    ("Stage $k{+}2$", STAGE_COLORS[2], "Environment C (hardest)"),
]

FIG_W = 0.8 * TEXT_WIDTH_IN   # in, the printed width
MARGIN_X, MARGIN_Y = 0.04, 0.03  # in, outside the drawn box edges
GAP = 0.82                    # in, between the drawn edges of neighbouring boxes (holds the arrow labels)
BOX_H = 0.46                  # in, drawn box height (Paper B's printed boxes were about 0.75 in)
PAD = 0.05                    # in, the rounded corner pad, part of the drawn box
BOX_FONT, ARROW_FONT = 9.0, 8.0  # pt
FIG_H = BOX_H + 2 * MARGIN_Y


def plot_warm_start() -> plt.Figure:
    """Generate the warm-start mechanism diagram."""
    apply_style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    n = len(STAGES)
    box_w = (FIG_W - 2 * MARGIN_X - (n - 1) * GAP) / n  # drawn width, pad included
    y0 = MARGIN_Y
    y_name, y_desc = y0 + 0.66 * BOX_H, y0 + 0.30 * BOX_H  # the two text lines; the arrows run level with them

    for i, (name, color, desc) in enumerate(STAGES):
        x0 = MARGIN_X + i * (box_w + GAP)
        # Stage box: the patch is drawn PAD outside its rectangle, so the rectangle is inset by PAD
        rect = mpatches.FancyBboxPatch(
            (x0 + PAD, y0 + PAD), box_w - 2 * PAD, BOX_H - 2 * PAD,
            boxstyle=f"round,pad={PAD}",
            facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(x0 + box_w / 2, y_name, name, ha="center", va="center", fontsize=BOX_FONT, fontweight="bold")
        ax.text(x0 + box_w / 2, y_desc, desc, ha="center", va="center", fontsize=BOX_FONT, color="#555")

        # Transition arrows between stages
        if i < n - 1:
            arr_x0 = x0 + box_w + 0.05
            arr_x1 = x0 + box_w + GAP - 0.05
            xm = 0.5 * (arr_x0 + arr_x1)

            # Top arrow: weights preserved (solid, green)
            ax.annotate("", xy=(arr_x1, y_name), xytext=(arr_x0, y_name),
                        arrowprops=dict(arrowstyle="-|>", color=COLORS["success"], lw=1.5))
            ax.text(xm, y_name + 0.035, r"$\theta$ preserved", ha="center", va="bottom", fontsize=ARROW_FONT,
                    color=COLORS["success"], fontweight="bold")

            # Bottom arrow: new environment (dashed, red)
            ax.annotate("", xy=(arr_x1, y_desc), xytext=(arr_x0, y_desc),
                        arrowprops=dict(arrowstyle="-|>", color=COLORS["danger"], lw=1.2, linestyle="--"))
            ax.text(xm, y_desc - 0.035, "new environment", ha="center", va="top", fontsize=ARROW_FONT,
                    color=COLORS["danger"], style="italic")

    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.set_xticks([]); ax.set_yticks([])  # no tick labels for the style checker to find
    ax.axis("off")
    return fig


if __name__ == "__main__":
    fig = plot_warm_start()
    style.OUT = SCHEMATICS  # style.save writes to style.OUT; this schematic lives in figures/schematics
    save(fig, NAME)
    plt.close(fig)
