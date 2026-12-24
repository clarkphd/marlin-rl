"""Deterministic rollouts and the range-depth sections drawn along them.

Shared by the figures that show a policy's track next to the propagation
loss the environment solved along the source-platform bearing.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .runs import MAX_STEPS
from .style import COLORS, PL_CMAP, PL_VMAX, PL_VMIN

SECTION_R_MAX_KM = 45.0  # common range axis of every range-depth section
SECTION_Z_MAX_KM = 5.5  # common depth axis at ATL3: the deepest seabed of the box is 5.26 km

_TOP = 0.95  # inches of axes, top-down panel (square domain)
_SEC_W, _SEC_H = (
    1.15,
    0.95,
)  # inches of axes per range-depth panel (a row of five fits the text width)


def section(env, src: np.ndarray) -> dict:
    """The propagation loss the environment solved at the current step."""
    res = env._last_pl_result
    return {
        "pl": np.asarray(res.pl_grid, dtype=np.float32),
        "r_km": np.asarray(res.ranges) / 1000.0,
        "z_km": np.asarray(res.depths) / 1000.0,
        "seabed_km": np.asarray(res.bathymetry_section) / 1000.0,
        "platform_r_km": float(np.linalg.norm(env.platform.position[:2] - src[:2]) / 1000.0),
        "platform_z_km": float(env.platform.position[2]) / 1000.0,
        "source_z_km": float(src[2]) / 1000.0,
    }


def rollout(
    policy, env, episode_seed: int, keep_steps: set[int] | None = None
) -> tuple[dict, dict]:
    """One deterministic rollout; range-depth sections kept at ``keep_steps``.

    Returns the episode (track in km, depth in m, source position, whether
    the source was reached, the step count and the reason the episode ended,
    ``"cap"`` when it ran to :data:`~experiments.paper_a.runs.MAX_STEPS`) and
    the sections by step.
    """
    obs, _ = env.reset(seed=episode_seed)
    src = env.source.position.copy()
    xy = [env.platform.position[:2].copy()]
    dep = [float(env.platform.position[2])]
    sections, reason, captured = {}, "cap", False
    if keep_steps and 0 in keep_steps:
        sections[0] = section(env, src)
    for k in range(1, MAX_STEPS + 1):
        action, _ = policy.predict(obs, deterministic=True)
        obs, _r, term, trunc, info = env.step(action)
        xy.append(env.platform.position[:2].copy())
        dep.append(float(env.platform.position[2]))
        if keep_steps and k in keep_steps:
            sections[k] = section(env, src)
        if term or trunc:
            reason = str(info.get("reason", "truncated"))
            captured = reason == "reached_source"
            break
    xy = np.asarray(xy) / 1000.0
    ep = {
        "xy_km": xy,
        "depth_m": np.asarray(dep),
        "source_km": src[:2] / 1000.0,
        "captured": captured,
        "steps": len(xy) - 1,
        "reason": reason,
    }
    return ep, sections


def draw_section(ax, sec: dict, step: int, r_max_km: float, z_max_km: float, show_ylabel: bool):
    """Draw one section (loss, seabed, source star, platform triangle); returns the mesh."""
    # Shallow sites (axis under 1 km) are drawn in metres.
    metres = z_max_km < 1.0
    f = 1000.0 if metres else 1.0
    im = ax.pcolormesh(
        sec["r_km"],
        sec["z_km"] * f,
        sec["pl"].T,
        cmap=PL_CMAP,
        vmin=PL_VMIN,
        vmax=PL_VMAX,
        shading="auto",
        rasterized=True,
        zorder=1,
    )
    r_sb = np.linspace(0.0, float(sec["r_km"][-1]), len(sec["seabed_km"]))
    ax.fill_between(r_sb, sec["seabed_km"] * f, (z_max_km + 1.0) * f, color="0.45", zorder=2)
    ax.scatter(
        0.0,
        sec["source_z_km"] * f,
        s=70,
        marker="*",
        color=COLORS["source"],
        edgecolors="white",
        linewidths=0.5,
        zorder=6,
        clip_on=False,
    )
    ax.scatter(
        sec["platform_r_km"],
        sec["platform_z_km"] * f,
        s=40,
        marker="^",
        color=COLORS["platform"],
        edgecolors="white",
        linewidths=0.5,
        zorder=6,
        clip_on=False,
    )
    ax.set_title(f"step {step}, t = {step * 500.0 / 3600.0:.1f} h", fontsize=7, pad=2)
    ax.set_xlim(0, r_max_km)
    ax.set_ylim(z_max_km * f, 0)
    ax.set_xlabel("Range from source (km)", fontsize=8, labelpad=1)
    if show_ylabel:
        ax.set_ylabel("Depth (m)" if metres else "Depth (km)", fontsize=8, labelpad=1)
    else:
        ax.tick_params(labelleft=False)
    ax.tick_params(labelsize=7)
    return im


def top_panel():
    """Figure and axes of one top-down panel."""
    left = 0.42
    fw, fh = left + _TOP + 0.05, 0.34 + _TOP + 0.16
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([left / fw, 0.34 / fh, _TOP / fw, _TOP / fh])
    return fig, ax


def section_panel(col: int):
    """Figure and axes of one range-depth panel; column 0 leaves room for the depth label."""
    left = 0.42 if col == 0 else 0.10
    fw, fh = left + _SEC_W + 0.05, 0.34 + _SEC_H + 0.16
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([left / fw, 0.34 / fh, _SEC_W / fw, _SEC_H / fh])
    return fig, ax
