"""Figure 1.1 – canonical SSPs paired with PyRAM TL fields."""

from __future__ import annotations

import argparse

# pyright: reportMissingImports=false

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import common  # noqa: F401  (sets paths; nothing is written outside this folder)
from common import ts, cached_tl, pl_extend, save

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from acoustics_profiles import (
    profile_isothermal,
    profile_munk,
    profile_surface_duct,
)


@dataclass
class SSPScenario:
    title: str
    subtitle: str
    profile: Callable[[float], float]
    depth_max: float
    source_depth: float
    receiver_depth: float
    frequency: float
    seabed_level: float


TL_NORM = Normalize(vmin=ts.PL_VMIN, vmax=ts.PL_VMAX)
KEYS = ("fig1_1_surface_duct", "fig1_1_isothermal", "fig1_1_munk")


SCENARIOS: Sequence[SSPScenario] = (
    SSPScenario(
        title="Surface duct",
        subtitle="Mixed-layer guide",
        profile=profile_surface_duct,
        depth_max=400.0,
        source_depth=40.0,
        receiver_depth=70.0,
        frequency=600.0,
        seabed_level=600.0,
    ),
    SSPScenario(
        title="Downward refracting",
        subtitle="Winter isothermal",
        profile=profile_isothermal,
        depth_max=800.0,
        source_depth=50.0,
        receiver_depth=120.0,
        frequency=500.0,
        seabed_level=900.0,
    ),
    SSPScenario(
        title="Deep sound channel",
        subtitle="Munk profile",
        profile=profile_munk,
        depth_max=3000.0,
        source_depth=1000.0,
        receiver_depth=1000.0,
        frequency=350.0,
        seabed_level=3200.0,
    ),
)


def _sample_profile(
    profile: Callable[[float], float], depth_max: float, step: float = 2.0
):
    depths = np.arange(0.0, depth_max, step)
    speeds = np.vectorize(profile)(depths)
    return speeds, depths


def _render_panel(ax_profile, ax_tl, scenario: SSPScenario, tl, first: bool):
    ranges_m, depths_m, tl_grid = tl
    speeds, depths = _sample_profile(scenario.profile, scenario.depth_max)
    ax_profile.plot(speeds, depths, color=ts.INK, linewidth=1.2)
    ax_profile.set_xlim(min(speeds) - 5, max(speeds) + 5)
    ax_profile.set_ylim(scenario.depth_max, 0)
    ax_profile.set_xlabel("Sound speed (m/s)")
    ax_profile.grid(alpha=0.3, linewidth=0.4)

    ranges_km = ranges_m / 1000.0
    mesh = ax_tl.pcolormesh(
        ranges_km,
        depths_m,
        tl_grid,
        cmap=ts.PL_CMAP,
        shading="auto",
        norm=TL_NORM,
        rasterized=True,
    )
    ax_tl.set_xlabel("Range (km)")
    ax_tl.set_ylim(min(scenario.depth_max, depths_m.max()), 0)
    ax_tl.set_xticks([0, 25, 50, 75, 100])
    if first:
        ax_profile.set_ylabel("Depth (m)")
        ax_tl.set_ylabel("Depth (m)")

    title_lower = scenario.title.lower()
    note = dict(fontsize=ts.TICK_PT, color="white", ha="right", va="top")
    if "duct" in title_lower:
        ax_tl.axhspan(0, 60, color="white", alpha=0.18, linewidth=0)
        ax_tl.text(0.97, 0.80, "Surface duct\n(0 to 60 m)", transform=ax_tl.transAxes, **note)
    if "channel" in title_lower:
        axis_depth = 1300
        if axis_depth < depths_m.max():
            ax_tl.axhline(axis_depth, color="white", linestyle="-", linewidth=0.8)
            ax_tl.text(0.97, 0.985, "SOFAR axis (solid line)", transform=ax_tl.transAxes, **note)

    ax_tl.axhline(scenario.source_depth, color="white", linestyle="--", linewidth=0.8, alpha=0.9)
    ax_tl.axhline(scenario.receiver_depth, color="white", linestyle=":", linewidth=0.9, alpha=0.9)
    return mesh


def _simulate(scenario: SSPScenario):
    from acoustics import solve

    return solve(
        scenario.profile,
        z_size=scenario.seabed_level + 50.0,
        seabed_level=scenario.seabed_level,
        source_depth=scenario.source_depth,
        receiver_depth=scenario.receiver_depth,
        frequency=scenario.frequency,
        range_km=120.0,
    )


def generate_figure():
    sims = [cached_tl(k, lambda sc=sc: _simulate(sc)) for k, sc in zip(KEYS, SCENARIOS)]
    for k, (r, z, g) in zip(KEYS, sims):
        print(k, "range km", r.min() / 1e3, r.max() / 1e3, "PL min/max", np.nanmin(g), np.nanmax(g))

    ts.apply()
    fig = plt.figure(figsize=(ts.TEXT_WIDTH_IN, 3.9))
    gs = fig.add_gridspec(
        2, len(SCENARIOS), height_ratios=[1, 1.35],
        left=0.085, right=0.885, bottom=0.105, top=0.975, hspace=0.42, wspace=0.40,
    )
    meshes = []
    for idx, (scenario, tl) in enumerate(zip(SCENARIOS, sims)):
        ax_profile = fig.add_subplot(gs[0, idx])
        ax_tl = fig.add_subplot(gs[1, idx])
        meshes.append(_render_panel(ax_profile, ax_tl, scenario, tl, idx == 0))
    # only the visible part of each field decides the bar ends
    vis = [g[z <= sc.depth_max] for (r, z, g), sc in zip(sims, SCENARIOS)]
    pos = fig.axes[-1].get_position()
    cax = fig.add_axes([pos.x1 + 0.018, pos.y0, 0.018, pos.height])
    cbar = fig.colorbar(meshes[-1], cax=cax, extend=pl_extend(vis))
    cbar.set_label(ts.PL_LABEL)
    return save(fig, "figure_1_1_test.pdf")


if __name__ == "__main__":
    generate_figure()
