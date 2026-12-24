"""Figure 1.10 – Value function, policy, and Q-table visualization."""

from __future__ import annotations

# pyright: reportMissingImports=false

import argparse
from pathlib import Path

import common  # noqa: F401
from common import ts, save

import matplotlib.pyplot as plt
import numpy as np

GRID_SIZE = 6
GOAL = (5, 5)
ACTIONS = ["N", "E", "S", "W"]


np.random.seed(7)
VALUE_GRID = np.zeros((GRID_SIZE, GRID_SIZE))
for i in range(GRID_SIZE):
    for j in range(GRID_SIZE):
        distance = abs(GOAL[0] - i) + abs(GOAL[1] - j)
        VALUE_GRID[i, j] = np.exp(-0.3 * distance)
VALUE_GRID += 0.05 * np.random.rand(GRID_SIZE, GRID_SIZE)
VALUE_GRID[GOAL] = 1.2

POLICY = np.full((GRID_SIZE, GRID_SIZE), "E", dtype=object)
POLICY[:, -1] = "N"
POLICY[-1, :] = "E"
POLICY[GOAL] = "\u2022"

Q_VALUES = np.array([0.3, 0.8, 0.1, 0.6])


ARROWS = {
    "N": (0, 0.4),
    "E": (0.4, 0),
    "S": (0, -0.4),
    "W": (-0.4, 0),
}


def generate_figure():
    ts.apply()
    fig = plt.figure(figsize=(ts.TEXT_WIDTH_IN, 2.5))
    side = 1.55                       # square panels, inches
    W, H = fig.get_size_inches()
    y0 = 0.40 / H
    h = side / H
    w = side / W
    ax_value = fig.add_axes([0.065, y0, w, h])
    cax = fig.add_axes([0.065, y0 + h + 0.06 / H, w, 0.07 / H])
    ax_policy = fig.add_axes([0.385, y0, w, h])
    ax_q = fig.add_axes([0.735, y0, 0.255, h])

    im = ax_value.imshow(VALUE_GRID, origin="lower", cmap="viridis", rasterized=True)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    cb.set_label("State value", labelpad=3)
    for ax in (ax_value, ax_policy):
        ax.set_xticks(range(GRID_SIZE))
        ax.set_yticks(range(GRID_SIZE))
        ax.set_xlim(-0.5, GRID_SIZE - 0.5)
        ax.set_ylim(-0.5, GRID_SIZE - 0.5)
        ax.set_aspect("equal")
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        ax.tick_params(length=2)
    ax_value.scatter(GOAL[1], GOAL[0], **ts.MARKER_SOURCE)

    # cell borders
    for k in range(GRID_SIZE + 1):
        ax_policy.axhline(k - 0.5, color="#D0D0D0", linewidth=0.4, zorder=0)
        ax_policy.axvline(k - 0.5, color="#D0D0D0", linewidth=0.4, zorder=0)
    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            action = POLICY[i, j]
            if action == "\u2022":
                ax_policy.scatter(j, i, **ts.MARKER_SOURCE)
                continue
            dx, dy = ARROWS[action]
            ax_policy.arrow(
                j - dx * 0.35,
                i - dy * 0.35,
                dx * 0.7,
                dy * 0.7,
                head_width=0.18,
                head_length=0.2,
                linewidth=0.7,
                fc=ts.INK,
                ec=ts.INK,
                length_includes_head=True,
            )

    greedy = int(np.argmax(Q_VALUES))
    colours = [ts.INK if k == greedy else ts.REFERENCE_COLOR for k in range(len(ACTIONS))]
    ax_q.bar(ACTIONS, Q_VALUES, color=colours, width=0.7)
    ax_q.set_ylabel("Action value $Q(s, a)$")
    ax_q.set_xlabel("Action")
    ax_q.set_ylim(0, 0.85)
    ax_q.grid(axis="y", alpha=0.3, linewidth=0.4)
    ax_q.set_axisbelow(True)
    return save(fig, "figure_1_10_test.pdf")


if __name__ == "__main__":
    generate_figure()
