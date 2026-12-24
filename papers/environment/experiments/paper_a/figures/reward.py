"""Undiscounted episode return against arrival time.

Every value follows from the reward definition and the task table: -1 a step, +1 a step
with a detection, +1000 on arrival, 500 s steps and a 120 h limit. No run data is used.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from ..style import save_panel

W_STEP, W_DETECTION, W_SUCCESS = 1.0, 1.0, 1000.0
STEP_S, LIMIT_H = 500.0, 120.0
N_STEPS = int(LIMIT_H * 3600 / STEP_S)  # 864


def plot_return() -> plt.Figure:
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "mathtext.fontset": "stix"})
    k = np.arange(1, N_STEPS + 1)
    hours = k * STEP_S / 3600.0
    never = -W_STEP * k + W_SUCCESS  # no detecting step before arrival
    always = (-W_STEP + W_DETECTION) * k + W_SUCCESS  # every step detecting
    lost_never, lost_always = -W_STEP * N_STEPS, (-W_STEP + W_DETECTION) * N_STEPS

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.fill_between(hours, never, always, color="0.85", lw=0, label="Arrival, any detection history")
    ax.plot(hours, always, color="k", lw=1.0, label="Arrival, every step detecting")
    ax.plot(hours, never, color="k", lw=1.0, ls="--", label="Arrival, no detecting step")
    ax.axhspan(
        lost_never,
        lost_always,
        facecolor="none",
        edgecolor="0.45",
        hatch="////",
        lw=0,
        label="No arrival in 120 h",
    )
    ax.axhline(0.0, color="0.3", lw=0.5)
    ax.set_xlim(0, LIMIT_H)
    ax.set_ylim(lost_never - 60, W_SUCCESS + 120)
    ax.set_xlabel("Arrival time (h)")
    ax.set_ylabel("Undiscounted episode return")
    ax.set_xticks(np.arange(0, 121, 24))
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-reward", description=__doc__.split("\n\n")[0]
    ).parse_args(argv)
    fig = plot_return()
    save_panel(fig, "reward", "return_vs_arrival")
    plt.close(fig)


if __name__ == "__main__":
    main()
