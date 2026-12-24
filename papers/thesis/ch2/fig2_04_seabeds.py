"""Figure 1.4 – Bottom type impacts on acoustic propagation."""

from __future__ import annotations

# pyright: reportMissingImports=false

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import common  # noqa: F401
from common import ts, cached_tl, pl_extend, save

import matplotlib.pyplot as plt
import numpy as np

from acoustics_profiles import profile_isothermal


@dataclass
class BottomScenario:
    name: str
    description: str
    seabed_density: float
    seabed_attenuation: float
    seabed_sound_speed: float
    color: str


SCENARIOS: Sequence[BottomScenario] = (
    BottomScenario("Hard seabed", "Half-space, 1800 m/s", 2.1, 0.4, 1800.0, "#5d4037"),
    BottomScenario("Soft seabed", "Half-space, 1500 m/s", 1.2, 1.8, 1500.0, "#a1887f"),
    # a single half-space, not a layered seabed (the cache key keeps its old name)
    BottomScenario("Intermediate sediment", "Half-space, 1650 m/s", 1.6, 1.0, 1650.0, "#795548"),
)


KEYS = ("fig1_4_hard", "fig1_4_soft", "fig1_4_layered")


def _simulate(scenario: BottomScenario):
    from acoustics import solve

    return solve(
        profile_isothermal,
        seabed_level=500.0,
        z_size=700.0,
        seabed_density=scenario.seabed_density,
        seabed_attenuation=scenario.seabed_attenuation,
        seabed_sound_speed=scenario.seabed_sound_speed,
        source_depth=80.0,
        receiver_depth=120.0,
        frequency=600.0,
        range_km=80.0,
    )


def generate_figure():
    sims = [cached_tl(k, lambda sc=sc: _simulate(sc)) for k, sc in zip(KEYS, SCENARIOS)]
    for k, (r, z, g) in zip(KEYS, sims):
        print(k, "range km", r.min() / 1e3, r.max() / 1e3, "depth", z.min(), z.max(),
              "PL min/max", np.nanmin(g), np.nanmax(g))

    ts.apply()
    fig = plt.figure(figsize=(ts.TEXT_WIDTH_IN, 2.55))
    gs = fig.add_gridspec(1, 3, left=0.085, right=0.885, bottom=0.165, top=0.965, wspace=0.07)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    mesh = None
    for i, (ax, scenario, (ranges_m, depths_m, tl_grid)) in enumerate(zip(axes, SCENARIOS, sims)):
        mesh = ax.pcolormesh(
            ranges_m / 1000.0,
            depths_m,
            tl_grid,
            cmap=ts.PL_CMAP,
            shading="auto",
            vmin=ts.PL_VMIN,
            vmax=ts.PL_VMAX,
            rasterized=True,
        )
        ax.set_ylim(depths_m.max(), depths_m.min())
        ax.set_xlim(0, 80)
        ax.set_xticks([0, 20, 40, 60, 80] if i == 2 else [0, 20, 40, 60])
        ax.set_xlabel("Range (km)")
        # seabed interface at 500 m and the seabed description, in the seabed
        ax.axhline(500, color="white", linewidth=0.7)
        ax.text(0.5, 0.135, f"{scenario.name}:\n{scenario.description[0].lower() + scenario.description[1:]}",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=ts.TICK_PT, color="white", linespacing=1.05)
        if i:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Depth (m)")
    pos = axes[-1].get_position()
    cax = fig.add_axes([pos.x1 + 0.018, pos.y0, 0.018, pos.height])
    cbar = fig.colorbar(mesh, cax=cax, extend=pl_extend([g for _, _, g in sims]))
    cbar.set_label(ts.PL_LABEL)
    return save(fig, "figure_1_4_test.pdf")


if __name__ == "__main__":
    generate_figure()
