"""The learning figure of the Range-independent example: evaluation success
over the ten training seeds, and what the ten policies do at three checkpoints.

The curve is the interquartile mean over seeds of the evaluation success rate
(100 deterministic episodes every 1e6 steps, smoothed over five evaluations)
with its 95 % bootstrap band over seeds. Below it, at 5e6 steps, 5e7 steps and
the end of training, the policy of every seed is rolled out deterministically
on one evaluation episode (:data:`~experiments.paper_a.runs.FIGURE_EPISODE_SEED`:
start and source identical, only the policies differ) and drawn in three rows:
the top-down tracks, depth against range over the propagation loss of the
episode, and range to the source against elapsed time. In every panel the ten
rollouts are thin black lines and their per-step median is red.

Reads the training run ``atl3_cached_direct``: ``eval_history.csv``, the
checkpoints and the final ``model.zip`` of every seed. Every seed with an
evaluation history enters the curve for as far as it has trained. The
environment of the rollouts is rebuilt from the stored configuration of the
first seed, at the converged depth step of the evaluations.

Writes every panel as its own file in ``atl3_cached/`` (``.pdf`` and ``.png``):
``curve``, ``topdown_b..d``, ``depth_e..g``, ``range_h..j``, ``topdown_legend``
and ``pl_colorbar``; LaTeX subfigures do the layout.

Light (well under a minute): thirty rollouts in the Range-independent
setting, where the propagation loss of an episode is solved once and every
step is a table lookup.

    python -m experiments.paper_a run fig-atl3-learning
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle

from ..runs import (
    FIGURE_EPISODE_SEED,
    RESULTS,
    STAGE,
    checkpoint_steps,
    evaluation_cfg,
    load_curve,
    seed_dirs,
    snapshot_path,
)
from ..sections import rollout
from ..stats import nan_bootstrap_ci, nan_iqm, smooth
from ..style import (
    COLORS,
    EASTING_LABEL,
    MARKER_SOURCE,
    MARKER_START,
    NORTHING_LABEL,
    PATH_RED,
    PL_CMAP,
    PL_LABEL,
    PL_VMAX,
    PL_VMIN,
    TEXT_WIDTH_IN,
    apply_style,
    depth_axis_km,
    save_panel,
)

GROUP = "atl3_cached"

_SNAPSHOT_STEPS = [
    5_000_000,
    50_000_000,
    None,
]  # None: the furthest checkpoint any seed has reached
_MAX_STEPS_BATTERY = 864  # the step on which the battery ends an episode
_SMOOTH_WINDOW = 5  # evaluations (each 100 episodes, every 1e6 steps)

_STAT_COLOUR = PATH_RED  # the median over the ten rollouts, identical in every panel
# The ten individual rollouts, identical in the top-down, depth and range
# panels: thin mid-grey lines, so that the heavier red median path stands out.
_ROLLOUT_COLOUR = "0.45"
_ROLLOUT_LW = 0.5
_ROLLOUT_ALPHA = 0.85
_MEDIAN_LW = 2.0
# Tick positions (km) of the map axes of (b)-(d) and the range axis of (e)-(g):
# every 10 km across the 44 km domain.
_MAP_TICKS_KM = [0, 10, 20, 30, 40]

_ROW_PLOT_W = 2.05  # plot width (in) of every panel: three across fill the 7.14 in text width
_ROW_LEFT_PAD = 0.52  # room for the y label and tick labels on the first column
_ROW_INNER_PAD = 0.10  # first column only carries them: the others start here
_ROW_RIGHT_PAD = 0.06
_ROW_BOTTOM_PAD = 0.36  # x label and tick labels
_ROW_TOP_PAD = 0.06
_SECTION_PLOT_H = 0.85  # plot height (in) of the depth-against-range panels
_RANGE_PLOT_H = 0.80  # plot height (in) of the range-against-time panels
# The legend strip and the propagation-loss colour bar share one row of the
# figure: the same height, the legend entries centred on the colour bar.
_COLORBAR_W = 0.45 * TEXT_WIDTH_IN
_COLORBAR_H = 0.55
_COLORBAR_AXES = [0.05, 0.72, 0.9, 0.22]  # the bar within pl_colorbar.pdf
_COLORBAR_BAR_Y = _COLORBAR_AXES[1] + 0.5 * _COLORBAR_AXES[3]
_LEGEND_W = TEXT_WIDTH_IN - _COLORBAR_W - 0.08


def _episode_field(env) -> dict:
    """The propagation loss of the episode the environment is in (the
    Range-independent setting solves it once per episode) and the task
    geometry the panels need."""
    res = env._cached_prop._active.result
    return {
        "pl": np.asarray(res.pl_grid),
        "r_km": np.asarray(res.ranges) / 1000.0,
        "z_m": np.asarray(res.depths),
        "seabed_m": np.asarray(res.bathymetry_section),
        "seabed_r_km": np.linspace(
            0.0, float(res.ranges[-1]) / 1000.0, len(res.bathymetry_section)
        ),
        "source_depth_m": float(env.source.position[2]),
        "capture_km": float(env.cfg.termination.min_range_m) / 1000.0,
        "domain_km": (env.ocean.x_size / 1000.0, env.ocean.y_size / 1000.0),
    }


def _row_panel(col: int, plot_w: float, plot_h: float, bottom: float, top: float):
    """One panel of a three-across row whose y axis is shared: a figure of
    ``plot_w`` x ``plot_h`` inches of axes plus the margins the column needs."""
    left = _ROW_LEFT_PAD if col == 0 else _ROW_INNER_PAD
    fw = left + plot_w + _ROW_RIGHT_PAD
    fh = bottom + plot_h + top
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([left / fw, bottom / fh, plot_w / fw, plot_h / fh])
    return fig, ax


def _median_path(eps: list) -> tuple[np.ndarray, np.ndarray]:
    """Per-step median position (x, y) and depth over the rollouts;
    terminated episodes hold their final state."""
    n_max = max(len(e["xy_km"]) for e in eps)
    xy = np.full((len(eps), n_max, 2), np.nan)
    z = np.full((len(eps), n_max), np.nan)
    for i, e in enumerate(eps):
        a = e["xy_km"]
        xy[i, : len(a)] = a
        xy[i, len(a) :] = a[-1]
        z[i, : len(a)] = e["depth_m"]
        z[i, len(a) :] = e["depth_m"][-1]
    return np.nanmedian(xy, axis=0), np.nanmedian(z, axis=0)


def _median_episode(eps: list) -> dict:
    """The rollout of the policy with the median time to arrival on the episode
    (failures count as the longest), so the highlighted path is one a policy flew."""
    order = sorted(range(len(eps)), key=lambda i: (len(eps[i]["range_km"]) if eps[i]["captured"] else 10**9, i))
    return eps[order[(len(order) - 1) // 2]]


def _draw_topdown(ax, eps: list, field: dict, show_ylabel: bool, legend: bool = False) -> None:
    """All rollouts of the shared episode in true coordinates, with the
    per-step median path (terminated episodes hold their final position)."""
    for i, e in enumerate(eps):
        a = e["xy_km"]
        ax.plot(
            a[:, 0],
            a[:, 1],
            color=_ROLLOUT_COLOUR,
            lw=_ROLLOUT_LW,
            alpha=_ROLLOUT_ALPHA,
            zorder=2,
            label="policy paths" if i == 0 else None,
        )
    med = _median_episode(eps)["xy_km"]
    ax.plot(med[:, 0], med[:, 1], color=_STAT_COLOUR, lw=_MEDIAN_LW, zorder=4, label="median-time policy")
    ax.scatter(*eps[0]["xy_km"][0], **MARKER_START, label="start")
    ax.scatter(*eps[0]["source_km"], **MARKER_SOURCE, label="source")
    ax.add_patch(
        Circle(
            tuple(eps[0]["source_km"]),
            field["capture_km"],
            fill=False,
            edgecolor=COLORS["source"],
            linestyle="--",
            linewidth=0.8,
            zorder=5,
            label="success radius",
        )
    )
    if legend:
        # A legend strip of its own (topdown_legend.pdf), for every row of the
        # figure: the panels are too small to hold five entries at the caption
        # size.  It sits beside the propagation-loss colour bar in one row.
        handles, labels = ax.get_legend_handles_labels()
        lfig = plt.figure(figsize=(_LEGEND_W, _COLORBAR_H))
        lfig.legend(
            handles,
            labels,
            loc="center",
            bbox_to_anchor=(0.5, _COLORBAR_BAR_Y),
            ncol=len(handles),
            frameon=False,
            fontsize=6.5,
            handlelength=1.4,
            columnspacing=0.9,
            markerscale=0.9,
        )
        save_panel(lfig, GROUP, "topdown_legend")
        plt.close(lfig)
    dom = field["domain_km"]
    ax.set_xlim(0, dom[0])
    ax.set_ylim(0, dom[1])
    ax.set_aspect("equal")
    ax.set_xticks(_MAP_TICKS_KM)
    ax.set_yticks(_MAP_TICKS_KM)
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel(EASTING_LABEL, fontsize=7, labelpad=1)
    if show_ylabel:
        ax.set_ylabel(NORTHING_LABEL, fontsize=7, labelpad=1)


def _draw_range_vs_time(ax, eps: list, field: dict, show_ylabel: bool) -> None:
    """Range to source against elapsed time: every rollout (black) and their
    per-step median (red); terminated episodes hold their final range (a platform
    that has arrived stays at the source)."""
    n_max = max(len(e["range_km"]) for e in eps)
    arr = np.full((len(eps), n_max), np.nan)
    for i, e in enumerate(eps):
        r = e["range_km"]
        arr[i, : len(r)] = r
        arr[i, len(r) :] = r[-1]
    t_h = np.arange(n_max) * 500.0 / 3600.0
    for row in arr:
        ax.plot(t_h, row, color=_ROLLOUT_COLOUR, lw=_ROLLOUT_LW, alpha=_ROLLOUT_ALPHA, zorder=2)
    med = _median_episode(eps)["range_km"]
    ax.plot(t_h[: len(med)], med, color=_STAT_COLOUR, lw=_MEDIAN_LW, zorder=4)
    # The arrival radius, dashed in the source colour as in the top-down panels.
    ax.axhline(field["capture_km"], color=COLORS["source"], ls="--", lw=0.8, zorder=3)
    n_cap = sum(e["captured"] for e in eps)
    ax.text(
        0.97,
        0.97,
        f"{n_cap}/{len(eps)} reached",
        transform=ax.transAxes,
        fontsize=6.5,
        ha="right",
        va="top",
        color="0.25",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.0),
        zorder=7,
    )
    ax.set_xlim(0, _MAX_STEPS_BATTERY * 500.0 / 3600.0)  # same axis in every panel
    ax.set_xticks([0, 50, 100])  # the 120 h end tick would touch the next panel
    ax.set_ylim(0, 45)
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel("Elapsed time (h)", fontsize=7, labelpad=1)
    if show_ylabel:
        ax.set_ylabel("Range from\nthe source (km)", fontsize=7, labelpad=1)


def _draw_depth_vs_range(ax, eps: list, field: dict, show_ylabel: bool):
    """Every rollout in range and depth (black) over the propagation loss of the
    episode, with the median path of the top-down panel (red)."""
    im = ax.pcolormesh(
        field["r_km"],
        field["z_m"],
        field["pl"].T,
        cmap=PL_CMAP,
        vmin=PL_VMIN,
        vmax=PL_VMAX,
        shading="auto",
        rasterized=True,
        zorder=1,
    )
    ax.fill_between(
        field["seabed_r_km"], field["seabed_m"], field["z_m"][-1] + 1000.0, color="0.45", zorder=2
    )
    for e in eps:
        ax.plot(
            e["range_km"],
            e["depth_m"],
            color="0.92",
            lw=0.65,
            alpha=0.85,
            zorder=3,
        )
    # The red line is the median path of the top-down panel (its range to the
    # source and its depth per step), so the two views show the same track.
    med = _median_episode(eps)
    ax.plot(med["range_km"], med["depth_m"], color=_STAT_COLOUR, lw=_MEDIAN_LW, zorder=4)
    # Every rollout starts at the same point: one start triangle.
    ax.scatter(eps[0]["range_km"][0], eps[0]["depth_m"][0], **MARKER_START, clip_on=False)
    ax.scatter(0.0, field["source_depth_m"], **MARKER_SOURCE, clip_on=False)
    cap = field["capture_km"]
    ax.add_patch(
        Arc(
            (0.0, field["source_depth_m"]),
            2 * cap,
            2 * cap * 1000.0,
            theta1=-90,
            theta2=90,
            edgecolor=COLORS["source"],
            ls="--",
            lw=1.0,
            zorder=6,
        )
    )
    # The range axis spans the domain width (the x extent of the top-down
    # panels) at the same plot width, so a kilometre prints at the same
    # length in both rows; the field beyond the domain width is clipped.
    ax.set_xlim(0.0, float(field["domain_km"][0]))
    z_bottom = float(np.nanmax(field["seabed_m"])) + 150.0
    ax.set_ylim(z_bottom, 0.0)
    depth_axis_km(ax, None)
    ax.set_yticks(np.arange(0.0, z_bottom, 1000.0))  # every 1 km
    ax.set_xticks(_MAP_TICKS_KM)
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel("Range from the source (km)", fontsize=7, labelpad=1)
    if show_ylabel:
        ax.set_ylabel("Depth (km)", fontsize=7, labelpad=1)
    return im


_NUMBER_WORDS = {10: "ten"}  # counts written as words in the legend


def _success_curve(
    dirs: list,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Training step, seeds with data at each step, and the median success
    across seeds with its interquartile range (25th--75th percentile)."""
    curves = [load_curve(d) for d in dirs]
    x_end = max(float(c[0][-1]) for c in curves)
    x = np.arange(1_000_000, x_end + 1, 1_000_000, dtype=float)
    succ = np.full((len(curves), len(x)), np.nan)
    for i, (cx, cy) in enumerate(curves):
        m = x <= cx[-1] + 0.5e6
        succ[i, m] = np.interp(x[m], cx, cy)
    succ_smooth = np.full_like(succ, np.nan)
    for i in range(len(curves)):
        m = ~np.isnan(succ[i])
        succ_smooth[i, m] = smooth(succ[i, m], window=_SMOOTH_WINDOW)
    n_at = (~np.isnan(succ)).sum(axis=0)
    med_curve = np.nanmedian(succ_smooth, axis=0)
    q25_curve = np.nanpercentile(succ_smooth, 25, axis=0)
    q75_curve = np.nanpercentile(succ_smooth, 75, axis=0)
    return x, n_at, med_curve, q25_curve, q75_curve


def _curve_panel(x, n_at, med_curve, q25_curve, q75_curve, steps: list[int]) -> None:
    """The success curve with the three checkpoints marked on it."""
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 1.25))
    ax = fig.add_axes([0.075, 0.3, 0.9, 0.66])
    xm = x / 1e6
    med_curve = 100.0 * np.asarray(med_curve)
    q25_curve = 100.0 * np.asarray(q25_curve)
    q75_curve = 100.0 * np.asarray(q75_curve)
    ax.fill_between(
        xm,
        q25_curve,
        q75_curve,
        alpha=0.30,
        color=COLORS["primary"],
        label="Interquartile range (25th\N{EN DASH}75th pct.)",
    )
    n_full = int(n_at.max())
    x_full = x[n_at == n_full][-1] / 1e6
    n_word = _NUMBER_WORDS.get(n_full, str(n_full))
    label = (
        f"Median ({n_full} policies)"
        if n_at.min() == n_full
        else f"Median ({n_word} policies to {x_full:.0f}M, {int(n_at[-1])} beyond)"
    )
    ax.plot(xm, med_curve, color=COLORS["primary"], lw=2.0, label=label)
    if n_at.min() != n_full:
        ax.axvline(x_full, color="0.5", lw=0.7, ls=":")
    ax.set_xlim(0, max(xm[-1], steps[-1] / 1e6))
    ax.set_ylim(-2, 106)
    ax.set_ylabel("Success (%)", fontsize=8)
    ax.set_xlabel("Training steps ($10^6$)", fontsize=8, labelpad=1)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="lower right", frameon=True, framealpha=0.9)
    # Checkpoints marked and lettered on the curve: (b), (c), (d) are the panels below.
    for st, letter in zip(steps, ("b, e, h", "c, f, i", "d, g, j"), strict=True):
        yi = float(np.interp(st / 1e6, xm, med_curve))
        ax.plot(
            st / 1e6,
            yi,
            marker="o",
            ms=6,
            mfc="white",
            mec=COLORS["primary"],
            mew=1.4,
            zorder=6,
            clip_on=False,
        )
        # End markers sit on the axis edges: keep their labels inside the axes,
        # the first to the right of its marker (below it is the x axis), the
        # last ending left of the right spine.
        first, last = letter.startswith("b"), letter.startswith("d")
        ax.annotate(
            f"({letter})",
            (st / 1e6, yi),
            textcoords="offset points",
            xytext=(6, -2) if first else ((-4, -14) if last else (0, -14)),
            ha="left" if first else ("right" if last else "center"),
            va="top" if first else "baseline",
            fontsize=7,
        )
    save_panel(fig, GROUP, "curve")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-atl3-learning",
        description=__doc__.split("\n\n")[0],
    ).parse_args(argv)
    print("Generating ATL3 learning panels (curve, topdown_*, range_*, depth_*, pl_colorbar) ...")
    apply_style()
    # Every seed with an evaluation history contributes to the curve for as
    # far as it has trained; seeds mid-extension therefore end early and the
    # seed count is stated where it drops.
    dirs = [d for d in seed_dirs(RESULTS) if (d / STAGE / "eval_history.csv").exists()]
    if not dirs:
        raise SystemExit(f"no seeds under {RESULTS}")
    x, n_at, med_curve, q25_curve, q75_curve = _success_curve(dirs)
    print(
        f"  {len(dirs)} seeds; seeds per step: {n_at.min()}..{n_at.max()} "
        f"(full set to {x[n_at == n_at.max()][-1] / 1e6:.0f}M); "
        f"final median {100.0 * med_curve[-1]:.1f}% (IQR {100.0 * q25_curve[-1]:.1f}..{100.0 * q75_curve[-1]:.1f}%)"
    )

    # Final snapshot: the furthest checkpoint any seed has reached; the
    # rollout rows use the seeds that have each snapshot checkpoint.
    all_ckpts = {d: set(checkpoint_steps(d)) for d in dirs}
    furthest = max(max(c) for c in all_ckpts.values())
    steps = [s_ if s_ is not None else furthest for s_ in _SNAPSHOT_STEPS]
    from stable_baselines3 import PPO

    from marlin.env.marlin_env import MarlinEnv

    # One environment for every policy; the episode seed fixes the start and
    # the source, so the rollouts differ only in the trained policy.
    env = MarlinEnv(evaluation_cfg(dirs[0]))
    ensembles, field = [], None
    for st in steps:
        eps = []
        have = [d for d in dirs if st in all_ckpts[d]]
        for d in have:
            policy = PPO.load(str(snapshot_path(d, st)), device="cpu")
            ep, _ = rollout(policy, env, FIGURE_EPISODE_SEED)
            ep["range_km"] = np.linalg.norm(ep["xy_km"] - ep["source_km"][None, :], axis=1)
            eps.append(ep)
            field = _episode_field(env)
        n_cap = sum(e["captured"] for e in eps)
        print(
            f"  checkpoint {st / 1e6:.0f}M: {len(eps)} rollouts over {len(have)} seeds, "
            f"{n_cap} captured ({100 * n_cap / len(eps):.0f}%)"
        )
        ensembles.append(eps)
    env.close()

    _curve_panel(x, n_at, med_curve, q25_curve, q75_curve, steps)

    # Rows (b)-(d) top-down, (e)-(g) depth against range, (h)-(j) range against
    # time.  The three panels of a row share the y axis: only the first carries
    # the y label and tick labels.  Every panel has the same plot width, so the
    # three rows fill the text width and their columns align; the depth panels
    # span the domain width in range, so a kilometre prints at the same length
    # as in the top-down panels.
    letters = iter("bcdefghij")
    im = None
    dom = field["domain_km"]
    top_h = _ROW_PLOT_W * dom[1] / dom[0]  # equal aspect: the domain is square
    for col, eps in enumerate(ensembles):
        fig, axt = _row_panel(col, _ROW_PLOT_W, top_h, _ROW_BOTTOM_PAD, _ROW_TOP_PAD)
        _draw_topdown(axt, eps, field, show_ylabel=(col == 0), legend=(col == len(ensembles) - 1))
        if col:
            axt.tick_params(labelleft=False)
        save_panel(fig, GROUP, f"topdown_{next(letters)}")
        plt.close(fig)
    for col, eps in enumerate(ensembles):
        fig, axr = _row_panel(col, _ROW_PLOT_W, _SECTION_PLOT_H, _ROW_BOTTOM_PAD, _ROW_TOP_PAD)
        im = _draw_depth_vs_range(axr, eps, field, show_ylabel=(col == 0))
        if col:
            axr.tick_params(labelleft=False)
        save_panel(fig, GROUP, f"depth_{next(letters)}")
        plt.close(fig)
    for col, eps in enumerate(ensembles):
        fig, axs = _row_panel(col, _ROW_PLOT_W, _RANGE_PLOT_H, _ROW_BOTTOM_PAD, _ROW_TOP_PAD)
        _draw_range_vs_time(axs, eps, field, show_ylabel=(col == 0))
        if col:
            axs.tick_params(labelleft=False)
        save_panel(fig, GROUP, f"range_{next(letters)}")
        plt.close(fig)
    fig = plt.figure(figsize=(_COLORBAR_W, _COLORBAR_H))
    cax = fig.add_axes(_COLORBAR_AXES)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(PL_LABEL, fontsize=8, labelpad=2)
    cb.ax.tick_params(labelsize=7)
    save_panel(fig, GROUP, "pl_colorbar")
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
