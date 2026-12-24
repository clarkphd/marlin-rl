"""The AUV's two degrees of freedom and their discrete steps.

``dof_heading`` shows the AUV from above facing psi = 0 (east) with the 16 headings;
``dof_vertical`` shows it from the side with the dive and climb angles, drawn 3.2 times
steeper than they are so that they can be told apart.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Polygon

from ..style import COLORS, apply_style, save_panel

GROUP = "action_space"

DIVE_ANGLES = [-9, -6, -3, 0, 3, 6, 9]
PITCH_GAIN = 3.2   # drawn angle / true angle, for legibility
N_HEADINGS = 16


def _hull(length: float, fineness: float = 0.105):
    """Half-outline of a torpedo hull, nose at +1 and tail at 0 in x/L.

    Myring-style: an elliptical nose over the first 18 %, a parallel
    mid-body, then a tail tapering to a quarter of the maximum radius at
    the propeller. Returned as (x, half-width) arrays in figure units.
    """
    r_max = fineness * length
    xs = np.linspace(0.0, 1.0, 240)
    half = np.empty_like(xs)
    nose, tail = 0.82, 0.28          # fractions of length, from the tail
    for i, u in enumerate(xs):
        if u >= nose:                # nose cone, elliptical
            t = (1.0 - u) / (1.0 - nose)
            half[i] = r_max * np.sqrt(max(t * (2.0 - t), 0.0))
        elif u >= tail:              # parallel mid-body
            half[i] = r_max
        else:                        # tapered tail
            t = u / tail
            half[i] = r_max * (0.25 + 0.75 * t ** 0.7)
    return xs * length, half


def _hull_patch(ax, cx, cy, length, angle_deg=0.0, flatten=1.0, **kw):
    """Draw the hull outline centred on (cx, cy), nose along +x."""
    x, half = _hull(length)
    xs = np.concatenate([x, x[::-1]]) - length / 2.0
    ys = np.concatenate([half, -half[::-1]]) * flatten
    a = np.deg2rad(angle_deg)
    xr = xs * np.cos(a) - ys * np.sin(a) + cx
    yr = xs * np.sin(a) + ys * np.cos(a) + cy
    ax.add_patch(Polygon(np.column_stack([xr, yr]), closed=True, **kw))


def _auv_plan(ax, cx: float, cy: float, length: float = 1.0, heading_deg: float = 90.0) -> None:
    """Top-down AUV silhouette, nose along ``heading_deg`` (anticlockwise from +x)."""
    hull = dict(fc="0.80", ec="0.20", lw=0.9, zorder=3, joinstyle="round")
    fin = dict(fc="0.55", ec="0.20", lw=0.6, zorder=2)
    _hull_patch(ax, cx, cy, length, angle_deg=heading_deg, **hull)
    turn = np.deg2rad(heading_deg - 90.0)   # the parts below are laid out nose up

    def rot(pts):
        p = np.asarray(pts, dtype=float) - (cx, cy)
        c, s_ = np.cos(turn), np.sin(turn)
        return np.column_stack([c * p[:, 0] - s_ * p[:, 1], s_ * p[:, 0] + c * p[:, 1]]) + (cx, cy)

    r = 0.105 * length
    y0 = cy - 0.47 * length          # fin root, just forward of the tail
    for side in (-1, 1):             # port and starboard tail planes
        ax.add_patch(Polygon(rot([
            (cx + side * r * 0.55, y0 + 0.13 * length),
            (cx + side * 2.6 * r,  y0 - 0.01 * length),
            (cx + side * 2.6 * r,  y0 - 0.05 * length),
            (cx + side * r * 0.55, y0 - 0.03 * length)]), closed=True, **fin))
    prop = rot([(cx, cy - 0.50 * length)])[0]
    ax.add_patch(Ellipse(tuple(prop), 1.5 * r, 0.045 * length, angle=heading_deg - 90.0,
                         fc="0.35", ec="0.20", lw=0.5, zorder=4))


def _auv_side(ax, cx: float, cy: float, length: float = 1.0) -> None:
    """Side-profile AUV silhouette pointing right (+x)."""
    hull = dict(fc="0.80", ec="0.20", lw=0.9, zorder=3, joinstyle="round")
    fin = dict(fc="0.55", ec="0.20", lw=0.6, zorder=2)
    _hull_patch(ax, cx, cy, length, flatten=1.0, **hull)
    r = 0.105 * length
    # dorsal and ventral tail planes
    for up in (1.0, -1.0):
        ax.add_patch(Polygon([
            (cx - 0.47 * length, cy + up * r * 0.55),
            (cx - 0.47 * length, cy + up * 2.4 * r),
            (cx - 0.38 * length, cy + up * 2.4 * r),
            (cx - 0.30 * length, cy + up * r * 0.75)], closed=True, **fin))
    # a low sensor mast forward of midships, so the two views differ
    ax.add_patch(Polygon([
        (cx - 0.04 * length, cy + r * 0.85),
        (cx + 0.08 * length, cy + r * 0.85),
        (cx + 0.05 * length, cy + 1.9 * r),
        (cx - 0.01 * length, cy + 1.9 * r)], closed=True, **fin))
    # propeller disc at the tail
    ax.add_patch(Ellipse((cx - 0.50 * length, cy), 0.045 * length, 1.5 * r,
                         fc="0.35", ec="0.20", lw=0.5, zorder=4))


DIVE_POSITIVE_DOWN = True   # phi > 0 is a dive (z positive down), as in the dynamics equation


def plot_heading_panel() -> plt.Figure:
    """Panel (a): plan view, N_psi headings from psi = 0 (east, +x) anticlockwise,
    with the sense of psi and the step between two headings marked."""
    apply_style()
    fig, ax_plan = plt.subplots(figsize=(1.67, 1.45))
    _auv_plan(ax_plan, 0, 0, length=0.9, heading_deg=0.0)   # facing psi = 0, as at reset
    r0, r1 = 0.62, 1.45
    step = 2 * np.pi / N_HEADINGS
    for i in range(N_HEADINGS):
        a = i * step                 # index 0 = psi = 0 = east, anticlockwise
        ax_plan.annotate("", xy=(r1 * np.cos(a), r1 * np.sin(a)),
                         xytext=(r0 * np.cos(a), r0 * np.sin(a)),
                         arrowprops=dict(arrowstyle="->", color="black" if i == 0 else "0.45",
                                         lw=1.3 if i == 0 else 1.0), zorder=4)
    ax_plan.text(1.52, 0.0, "$\\psi = 0$\n(east)", fontsize=6.5, ha="left", va="center",
                 linespacing=1.0)
    # the sense of psi: anticlockwise from east
    sense = np.linspace(np.deg2rad(12), np.deg2rad(78), 40)
    ax_plan.plot(0.50 * np.cos(sense[:-1]), 0.50 * np.sin(sense[:-1]), color="black", lw=0.7,
                 zorder=5)
    ax_plan.annotate("", xy=(0.50 * np.cos(sense[-1]), 0.50 * np.sin(sense[-1])),
                     xytext=(0.50 * np.cos(sense[-3]), 0.50 * np.sin(sense[-3])),
                     arrowprops=dict(arrowstyle="-|>", color="black", lw=0.7,
                                     mutation_scale=5), zorder=5)
    ax_plan.text(0.27, 0.27, "$\\psi$", fontsize=6.5, ha="center", va="center", zorder=5)
    # the step between two headings
    arc = np.linspace(step, 2 * step, 30)
    ax_plan.plot(1.12 * np.cos(arc), 1.12 * np.sin(arc), color="black", lw=0.8, zorder=5)
    ax_plan.text(1.62 * np.cos(1.5 * step), 1.62 * np.sin(1.5 * step), "$\\Delta\\psi$",
                 fontsize=6.5, ha="left", va="center")
    ax_plan.set_xlim(-1.6, 2.44)
    ax_plan.set_ylim(-1.6, 1.6)
    ax_plan.set_aspect("equal")
    ax_plan.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig


def plot_vertical_panel() -> plt.Figure:
    """Panel (b): side view, level travel and N_phi dive and climb angles."""
    apply_style()
    fig, ax_side = plt.subplots(figsize=(1.75, 1.45))
    _auv_side(ax_side, -0.85, 0, length=0.9)
    nose = (-0.38, 0.0)
    arrow_len = 2.05
    sign = -1.0 if DIVE_POSITIVE_DOWN else 1.0   # drawn up = toward the surface
    for phi in DIVE_ANGLES:
        a = np.deg2rad(sign * phi * PITCH_GAIN)
        bold = phi == 0
        tip = (nose[0] + arrow_len * np.cos(a), nose[1] + arrow_len * np.sin(a))
        ax_side.annotate("", xy=tip, xytext=nose,
                         arrowprops=dict(arrowstyle="->",
                                         color=COLORS["primary"] if bold else "0.62",
                                         lw=1.8 if bold else 0.9), zorder=4)
    # the step between level travel and the first dive angle (phi = +Delta phi)
    step = np.deg2rad(sign * DIVE_ANGLES[4] * PITCH_GAIN)
    arc = np.linspace(0.0, step, 30)
    ax_side.plot(nose[0] + 1.25 * np.cos(arc), nose[1] + 1.25 * np.sin(arc),
                 color="black", lw=0.8, zorder=5)
    ax_side.text(nose[0] + 2.15 * np.cos(step / 2), nose[1] + 2.15 * np.sin(step / 2),
                 "$\\Delta\\phi = 3^\\circ$", fontsize=6.5, ha="left", va="center")
    # which way is a dive: below the lowest arrow and above the highest
    ax_side.text(0.40, -0.86, "$+\\phi$, dive", fontsize=6.5, ha="center", va="center")
    ax_side.text(0.40, 0.86, "$-\\phi$, climb", fontsize=6.5, ha="center", va="center")
    ax_side.set_xlim(-1.45, 3.05)
    ax_side.set_ylim(-1.25, 1.25)
    ax_side.set_aspect("equal")
    ax_side.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-action-space",
        description=__doc__.split("\n\n")[0],
    ).parse_args(argv)
    for name, draw in (("dof_heading", plot_heading_panel), ("dof_vertical", plot_vertical_panel)):
        fig = draw()
        save_panel(fig, GROUP, name)
        plt.close(fig)


if __name__ == "__main__":
    main()
