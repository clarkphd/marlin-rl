"""Time scales: throughput of the three settings and the wall-clock of one ladder seed against direct training.

Abbreviations spelled out: the cost-locus notes of (a) read "one parabolic-equation solution per episode" and
"parabolic equation solved every step" (were "one PE solve...", "PE solved..."). The longer notes no longer fit to
the right of the bars, so each note now sits under its bar, starting at the axis. The figure is 0.65 in taller to
hold them and the key of (b), which moves above the panel in two columns (inside the panel it covered the ladder's
"25 h" label), and the margins are set so the axis labels stay on the page at the designed size (the default margins
put the x labels below the page). Subfigures: the (a) and (b) panel letters are no longer drawn; each panel is also
saved on its own by style.save_panels (timescales_a, timescales_b), for a LaTeX subfigure whose sub-caption carries
the letter. The x label of (a), longer than its axes, is right-aligned with the axes instead of centred (0.09 in to
the left), so that panel (a) ends where its axes do and the two panels fit the text width side by side; the layout
is otherwise unchanged. Both panel files are as tall as the row (the x label of (a) hangs 0.03 in lower, under its
powers of ten), so they stand level in LaTeX. Run from the repository root: python
experiments/paper_c/figures/fig_timescales.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from style import AXIS_COLORS, COLORS, DIRECT_COLOR, INK, MUTED, TEXT_WIDTH_IN, apply_style, save, save_panels

SETTINGS = [  # (label, rate steps/s, low, high, note)
    ("Spherical", 8.7e3, 8.7e3, 8.7e3, "analytic spreading loss"),
    ("Range-independent", 4.1e3, 3.7e3, 4.6e3, "one parabolic-equation solution\nper episode, 0.04–0.06 s"),
    ("Range-dependent", 222.0, 222.0, 222.0, "parabolic equation solved every step"),
]
#: the ladder's S1-S5 are shown as L1-L5 (4 Nov 2026), clear of the main paper's curriculum Stages S0-S4b
LADDER = [("Spatial L1–L3", 2.0, "spatial"), ("Range-independent L4–M1", 10.0, "acoustic"), ("Range-dependent M2", 13.0, "site")]
DIRECT_RI = (12.0, 15.0)
DIRECT_RD = 250.0
FIG_H = 2.75           # in (2.1 before the notes moved under the bars)
Y_LIM = (-0.62, 2.40)  # both panels: room under the lowest bar for its note


def _labelled(*axes) -> list:
    """Axes with their visible axis labels, for save_panels: matplotlib's Axes.get_tightbbox counts an axis label only at
    its centre (a layout-only box), so a label longer than its axes would be cropped from the panel file."""
    out = []
    for a in axes:
        out.append(a)
        out += [lab for lab in (a.xaxis.label, a.yaxis.label) if lab.get_visible() and lab.get_text().strip()]
    return out


def _row_height(fig, panels) -> list:
    """For panels side by side in one row: per panel, a zero-width rectangle at its centre spanning the height of the whole
    row. It is never drawn (not added to the figure); given to save_panels with its panel, it makes every panel file of the
    row as tall as the row, so that in LaTeX, where a [t] subfigure aligns the bottom edge of its image, the panels stand
    exactly as they do in the figure (otherwise a panel whose x label hangs lower would be raised by the difference)."""
    from matplotlib.axes._base import _AxesBase
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [Bbox.union([a.get_tightbbox(r) if isinstance(a, _AxesBase) else a.get_window_extent(r) for a in arts]) for arts in panels]
    to_fig = fig.transFigure.inverted()
    (_, y0), (_, y1) = to_fig.transform([(0.0, min(b.y0 for b in boxes)), (0.0, max(b.y1 for b in boxes))])
    xs = [to_fig.transform([(0.5 * (b.x0 + b.x1), 0.0)])[0][0] for b in boxes]
    return [Rectangle((x, y0), 0.0, y1 - y0, transform=fig.transFigure, fill=False, lw=0) for x in xs]


def main() -> None:
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, FIG_H), gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.45})
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.46 / FIG_H, top=1.0 - 0.40 / FIG_H)
    # (a) throughput
    y = np.arange(len(SETTINGS))[::-1]
    for yi, (label, rate, lo, hi, note) in zip(y, SETTINGS):
        ax1.barh(yi, rate, height=0.55, color=COLORS["primary"], alpha=0.9, zorder=3)
        if hi > lo:
            ax1.plot([lo, hi], [yi, yi], color=INK, lw=1.0, zorder=4)
            ax1.plot([lo, hi], [yi, yi], "|", color=INK, ms=6, zorder=4)
        ax1.text(rate * 1.25, yi, f"{rate:,.0f}".replace(",", " ") + " steps/s", va="center", ha="left", fontsize=7, color=INK)
        ax1.text(64, yi - 0.31, note, va="top", ha="left", fontsize=8, color=MUTED, linespacing=1.1)  # under the bar
    ax1.set_xscale("log")
    ax1.set_xlim(60, 3e5)
    ax1.set_ylim(*Y_LIM)
    ax1.set_yticks(y)
    ax1.set_yticklabels([s[0] for s in SETTINGS])
    # right-aligned with the axes (was centred): the label is longer than the axes, and centred it reached 0.09 in into
    # the gap before (b), so the two subfigure panels together were wider than the text width
    ax1.set_xlabel("Environment steps per second (eight environments)", loc="right")
    ax1.grid(True, axis="x", alpha=0.3)
    ax1.grid(False, axis="y")
    # (b) wall-clock per policy
    rows = ["Curriculum ladder\n(one seed, L1–M2)", "Direct Range-independent\n(MARLIN, ten seeds)", "Direct Range-dependent\n(projected)"]
    yb = np.array([2, 1, 0])
    left = 0.0
    for label, hours, axis in LADDER:
        ax2.barh(yb[0], hours, left=left, height=0.55, color=AXIS_COLORS[axis], zorder=3, edgecolor="white", linewidth=1.0)
        ax2.text(left + hours / 2, yb[0], f"{hours:g} h", ha="center", va="center", fontsize=6.5, color="white")
        left += hours
    ax2.text(left + 0.8, yb[0], f"{left:g} h", ha="left", va="center", fontsize=7, color=INK)
    ax2.barh(yb[1], np.mean(DIRECT_RI), height=0.55, color=DIRECT_COLOR, zorder=3)
    ax2.plot(list(DIRECT_RI), [yb[1], yb[1]], color=INK, lw=1.0, zorder=4)
    ax2.plot(list(DIRECT_RI), [yb[1], yb[1]], "|", color=INK, ms=6, zorder=4)
    ax2.text(DIRECT_RI[1] + 0.8, yb[1], "12–15 h per policy", ha="left", va="center", fontsize=7, color=INK)
    ax2.barh(yb[2], 40.0, height=0.55, color=DIRECT_COLOR, alpha=0.45, zorder=3, hatch="///", edgecolor="white")
    ax2.annotate("", xy=(44.5, yb[2]), xytext=(40.0, yb[2]), arrowprops=dict(arrowstyle="-|>", color=DIRECT_COLOR, lw=1.0))
    ax2.text(20.0, yb[2], f"{DIRECT_RD:.0f} h (10.4 days), off scale", ha="center", va="center", fontsize=6.5, color=INK)
    ax2.set_xlim(0, 48)
    ax2.set_ylim(*Y_LIM)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(rows)
    ax2.set_xlabel("Wall-clock time (hours)")
    ax2.grid(True, axis="x", alpha=0.3)
    ax2.grid(False, axis="y")
    handles = [plt.Rectangle((0, 0), 1, 1, color=AXIS_COLORS[a]) for _, _, a in LADDER] + [plt.Rectangle((0, 0), 1, 1, color=DIRECT_COLOR)]
    ax2.legend(handles, [l for l, _, _ in LADDER] + ["Direct training"], loc="lower right", fontsize=6, frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.3,
               columnspacing=1.2, handlelength=1.2)
    save(fig, "timescales")
    # one file per subfigure, (b) with its key; both as tall as the row, so they stand level as in the figure
    pa, pb = _labelled(ax1), _labelled(ax2)
    sa, sb = _row_height(fig, [pa, pb])
    save_panels(fig, [("a", pa + [sa]), ("b", pb + [sb])], "timescales")
    plt.close(fig)


if __name__ == "__main__":
    main()
