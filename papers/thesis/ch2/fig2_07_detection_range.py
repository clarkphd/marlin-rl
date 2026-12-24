"""Figure 1.8 – Detection range variability across environments."""

from __future__ import annotations

# pyright: reportMissingImports=false

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import common  # noqa: F401
from common import ts, cached_tl, pl_extend, save

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from acoustics_profiles import profile_isothermal, profile_munk, profile_thermocline

COLOR_SCHEME = {"signal": "#1F77B4", "highlight": "#FF7F0E", "environment": "#2CA02C"}  # unused in the plot


@dataclass
class EnvScenario:
    name: str
    profile: Callable[[float], float]
    seabed_level: float
    noise_level: float
    array_gain: float
    color: str


SCENARIOS: Sequence[EnvScenario] = (
    EnvScenario(
        "Shallow shelf", profile_thermocline, 150.0, 60.0, 3.0, COLOR_SCHEME["signal"]
    ),
    EnvScenario(
        "Surface duct", profile_isothermal, 700.0, 55.0, 6.0, COLOR_SCHEME["highlight"]
    ),
    EnvScenario(
        "SOFAR channel", profile_munk, 3000.0, 90.0, 8.0, COLOR_SCHEME["environment"]
    ),
)

SOURCE_LEVEL = 180.0
DETECTION_THRESHOLD = 10.0  # dB SNR
SIGMA = 3.0


def _simulate_env(scenario: EnvScenario):
    from acoustics import solve

    return solve(
        scenario.profile,
        seabed_level=scenario.seabed_level,
        z_size=scenario.seabed_level + 400,
        source_depth=800.0,
        receiver_depth=80.0 if scenario.seabed_level < 500 else 400.0,
        frequency=600.0,
        range_km=120.0,
    )


def _snr_from_tl(tl_line: np.ndarray, scenario: EnvScenario) -> np.ndarray:
    return SOURCE_LEVEL - tl_line - (scenario.noise_level - scenario.array_gain)


def _pd_from_snr(snr: np.ndarray) -> np.ndarray:
    return norm.sf((DETECTION_THRESHOLD - snr) / SIGMA)


def generate_figure(pl_limits=(ts.PL_VMIN, ts.PL_VMAX), name="figure_1_8_test.pdf"):
    # Use the SOFAR channel scenario for rich 2D structure
    scenario = SCENARIOS[2]
    ranges_m, depths_m, tl_grid = cached_tl("fig1_8_sofar", lambda: _simulate_env(scenario))
    snr_grid = _snr_from_tl(tl_grid, scenario)
    pd_grid = _pd_from_snr(snr_grid)
    print("range km", ranges_m.min() / 1e3, ranges_m.max() / 1e3, "depth", depths_m.min(),
          depths_m.max(), "PL min/max", np.nanmin(tl_grid), np.nanmax(tl_grid))
    print("PL percentiles 1,5,25,50,75 in water:",
          np.percentile(tl_grid[depths_m < 3000], [1, 5, 25, 50, 75]))

    ranges_km = ranges_m / 1000.0

    ts.apply()
    fig = plt.figure(figsize=(ts.TEXT_WIDTH_IN, 2.95))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.045, 1], left=0.095, right=0.985,
                          bottom=0.14, top=0.86, wspace=0.09, hspace=0.05)
    axes = [fig.add_subplot(gs[1, i]) for i in range(3)]
    caxes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax_tl, ax_snr, ax_pd = axes

    def bar(mesh, cax, label, **kw):
        cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", **kw)
        cax.xaxis.set_ticks_position("top")
        cax.xaxis.set_label_position("top")
        cb.set_label(label, labelpad=3)
        return cb

    # Left: propagation loss
    mesh_tl = ax_tl.pcolormesh(ranges_km, depths_m, tl_grid, cmap=ts.PL_CMAP, shading="auto",
                               vmin=pl_limits[0], vmax=pl_limits[1], rasterized=True)
    bar(mesh_tl, caxes[0], ts.PL_LABEL, extend=pl_extend([tl_grid], *pl_limits))

    # Centre: signal excess = SNR minus the detection threshold. The colour limits are
    # the former SNR limits (-10 to 20 dB) shifted by the threshold, so the colours of
    # the field are unchanged; the dashed contour is zero signal excess (SNR = 10 dB).
    se_grid = snr_grid - DETECTION_THRESHOLD
    mesh_snr = ax_snr.pcolormesh(ranges_km, depths_m, se_grid, cmap=ts.SNR_CMAP, shading="auto",
                                 vmin=-20, vmax=10, rasterized=True)
    bar(mesh_snr, caxes[1], "Signal excess (dB)", extend="both", ticks=[-20, -10, 0, 10])
    cs = ax_snr.contour(ranges_km, depths_m, se_grid, levels=[0.0],
                        colors="black", linestyles="--", linewidths=0.4)
    cs.set_rasterized(True)

    # Right: probability of detection
    mesh_pd = ax_pd.pcolormesh(ranges_km, depths_m, pd_grid, cmap=ts.PD_CMAP, shading="auto",
                               vmin=0, vmax=1, rasterized=True)
    bar(mesh_pd, caxes[2], "Probability of detection", ticks=[0, 0.25, 0.5, 0.75, 1],
        format="%g")

    for i, ax in enumerate(axes):
        ax.set_xlim(-4, ranges_km.max())
        ax.set_ylim(depths_m.max(), depths_m.min())
        ax.set_xlabel("Range (km)")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.scatter(0, 800.0, **ts.MARKER_SOURCE)
        if i:
            ax.tick_params(labelleft=False)
    ax_tl.set_ylabel("Depth (m)")
    return save(fig, name)


if __name__ == "__main__":
    generate_figure()
