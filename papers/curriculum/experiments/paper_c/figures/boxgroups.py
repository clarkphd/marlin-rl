"""Grouped box plots by site group, one style for every figure of Paper C that compares policies by site group.

26 Nov 2026. Used by fig_paper_sitespec_groups.py (panel b) and fig_paper_pmm_inputs.py (panels a and b).

One box per kind of policy or observation in each site group; the values of a box are one per trained policy (seed).
Box: interquartile range; bar: median; whiskers: lowest to highest value (with three to five values per box, the
percentiles of a whisker would lie between the values, so the whiskers end at the values themselves). Fill: the
colour of the series mixed with white; edge and whiskers in the series colour; the median bar in ink.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from style import INK

GROUPS = ["deep", "grand_banks", "gravel", "shallow", "all"]
# the site groups as the text names them, on two lines beneath the categorical axis
GROUP_LABEL = {"deep": "Deep\nwater", "grand_banks": "Grand\nBanks", "gravel": "Gravel\nshelves", "shallow": "Shallow\nseas",
               "all": "All nine\nsites"}
WHIS = (0, 100)                 # whiskers: lowest to highest value
FILL_KEEP = 0.30                # share of the series colour in the box fill


def tint(color: str, keep: float = FILL_KEEP) -> tuple:
    """The colour mixed with white."""
    r, g, b = to_rgb(color)
    return (keep * r + 1 - keep, keep * g + 1 - keep, keep * b + 1 - keep)


def lanes(n: int, span: float = 0.80) -> tuple[list[float], float]:
    """Offsets of n boxes in one group, and the box width (group units)."""
    step = span / n
    return [(i - (n - 1) / 2) * step for i in range(n)], 0.78 * step


def draw_box(ax, values, x: float, width: float, color: str) -> dict:
    """One box at ``x``; returns the drawn statistics."""
    v = np.asarray(values, dtype=float)
    bp = ax.boxplot([v], positions=[x], widths=width, whis=WHIS, patch_artist=True, showfliers=False, manage_ticks=False,
                    boxprops=dict(facecolor=tint(color), edgecolor=color, lw=1.0),
                    medianprops=dict(color=INK, lw=1.4, solid_capstyle="butt"), whiskerprops=dict(color=color, lw=1.0),
                    capprops=dict(color=color, lw=1.0))
    for art in [*bp["boxes"], *bp["whiskers"], *bp["caps"], *bp["medians"]]:
        art.set_zorder(4)
        art.set_clip_on(False)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"values": [float(a) for a in v], "n": int(v.size), "mean": float(v.mean()), "min": float(v.min()), "q1": float(q1),
            "median": float(med), "q3": float(q3), "max": float(v.max())}


def handle(color: str, label: str) -> Patch:
    """A legend entry drawn like a box."""
    return Patch(fc=tint(color), ec=color, lw=1.0, label=label)


def group_axis(ax, groups: list[str] = GROUPS) -> None:
    """Site groups along x, "All nine sites" set apart by a vertical line; horizontal grid lines only."""
    n = len(groups)
    if groups[-1] == "all":
        ax.axvline(n - 1.5, color="#8A8A8A", lw=0.6, zorder=0)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks(range(n), [GROUP_LABEL[g] for g in groups], linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.grid(False)
    ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
