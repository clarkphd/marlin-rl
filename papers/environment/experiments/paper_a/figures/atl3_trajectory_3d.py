"""One final Range-independent policy on the evaluation episode of the learning
figure, in three dimensions.

The figure sits between the top-down view of that episode (``atl3_learning``)
and the nine-site figure in three dimensions (``transfer_sites_3d``). It draws
the episode of the learning figure (``runs.FIGURE_EPISODE_SEED``) rolled out
with the final policy of the seed whose arrival time on that episode is the
median of the ten, chosen as ``atl3_strategies`` chooses it, so the path is the
rollout of the trained-policy panel of the strategy paths figure. The path is
red from the start to the source, over the Range-independent propagation loss
of the task on the vertical sections through the source to its north, south,
east and west (the field is a function of range only, so the four sections are
the episode's own cached solution), cut at the flat seabed of the task, which
is a grey surface.

Reads the final models of the training run ``atl3_cached_direct`` and, if it
exists, ``atl3_strategies/strategies.json`` for the step cap of the strategy
comparison. Writes ``atl3_trajectory_3d.pdf`` and ``.png``, the rollout and the
field behind them (``atl3_trajectory_3d.npz``) and the numbers quoted in the
text (``atl3_trajectory_3d.json``) in ``atl3_trajectory_3d/``.

The default run steps the ten final policies once each in the
Range-independent setting (seconds); ``--draw`` redraws the figure from the
saved rollout without an environment.

    python -m experiments.paper_a run fig-atl3-trajectory-3d [--episode-seed N] [--seed seed_45]
    python -m experiments.paper_a run fig-atl3-trajectory-3d --draw
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .. import paths
from ..runs import FIGURE_EPISODE_SEED, MAX_STEPS, RESULTS, STAGE, evaluation_cfg, seed_dirs
from ..style import (
    COLORS,
    COLUMN_WIDTH_IN,
    EASTING_LABEL,
    MARKER_SOURCE_PLOT,
    MARKER_START_PLOT,
    NORTHING_LABEL,
    PATH_RED,
    PL_CMAP,
    PL_LABEL,
    PL_TICKS,
    PL_VMAX,
    PL_VMIN,
    apply_style,
    save_panel,
)

GROUP = "atl3_trajectory_3d"
STRAT_JSON = (
    paths.OUTPUT / "atl3_strategies" / "strategies.json"
)  # optional: the step cap of the strategy comparison
ELEV, AZIM = 30.0, -62.0  # the camera of transfer_sites_3d: above the surface, from the south-west
PLANE_ALPHA = 0.62  # the sections; the path is drawn over them
R_GAP_KM = 1.0  # the sections start this far from the source: the parabolic-equation near field is not drawn
XY_STEP_KM = 0.5  # resolution of the drawn sections along the domain
Z_ROWS = 90  # rows drawn per section
SEABED_ALPHA = 0.5  # the flat seabed of the task, shaded as in transfer_sites_3d
FIG_H = 2.95  # in; the width is one column
AX_BOX = [
    -0.16,
    0.115,
    1.19,
    0.997,
]  # the 3D axes draws well inside its box, so the box overhangs the figure
CBAR_BOX = [0.24, 0.137, 0.52, 0.0203]
XY_LABELPAD, Z_LABELPAD, TICK_PAD = -5, -3, -3
OUT = paths.OUTPUT / GROUP
ROLLOUT_NPZ = OUT / "atl3_trajectory_3d.npz"


def _rollout(env, policy, episode_seed: int) -> dict:
    """One deterministic rollout of ``policy`` on the episode, in the shared environment."""
    obs, _ = env.reset(seed=episode_seed)
    src = env.source.position.copy()
    xy = [env.platform.position[:2].copy()]
    dep = [float(env.platform.position[2])]
    det, reached = [], False
    for _ in range(MAX_STEPS):
        action, _ = policy.predict(obs, deterministic=True)
        obs, _r, term, trunc, info = env.step(action)
        xy.append(env.platform.position[:2].copy())
        dep.append(float(env.platform.position[2]))
        det.append(bool(info.get("detected", False)))
        if term or trunc:
            reached = info.get("reason") == "reached_source"
            break
    return {
        "xy_km": np.asarray(xy) / 1e3,
        "depth_m": np.asarray(dep),
        "detected": np.asarray(det, bool),
        "source_km": src[:2] / 1e3,
        "source_depth_m": float(src[2]),
        "reached": reached,
        "steps": len(xy) - 1,
    }


def _episode_field(env, episode_seed: int) -> dict:
    """The episode's cached Range-independent solution (loss against range and depth)."""
    env.reset(seed=episode_seed)
    res = env._cached_prop._active.result
    return {
        "pl": np.asarray(res.pl_grid),
        "r_km": np.asarray(res.ranges) / 1e3,
        "z_m": np.asarray(res.depths),
        "seabed_m": float(np.max(res.bathymetry_section)),
    }


def _median_arrival_seed(env, episode_seed: int, dirs: list[Path], cap: int) -> tuple[str, dict]:
    """Roll out every final policy on the episode; the seed at the median arrival time
    (failures count as the cap, ties by name), as ``atl3_strategies`` chooses it."""
    from stable_baselines3 import PPO

    eps = {}
    for d in dirs:
        policy = PPO.load(str(d / STAGE / "model.zip"), device="cpu")
        eps[d.name] = _rollout(env, policy, episode_seed)
        print(
            f"  {d.name}: {eps[d.name]['steps']} steps, reached={eps[d.name]['reached']}",
            flush=True,
        )
    order = sorted(eps, key=lambda k: (eps[k]["steps"] if eps[k]["reached"] else cap + 1, k))
    return order[(len(order) - 1) // 2], eps


def _section_faces(along_km, centre_km, zz_m, r_km, z_m, pl, seabed_m, norm, cmap):
    """Face colours of one half-plane through the source; transparent below the seabed."""
    A, Z = np.meshgrid(along_km, zz_m, indexing="ij")
    rr = np.abs(A - centre_km)
    jz = np.clip(np.searchsorted(z_m, zz_m), 0, len(z_m) - 1)
    field = pl[:, jz]
    val = np.empty_like(rr)
    for k in range(len(zz_m)):
        val[:, k] = np.interp(rr[:, k], r_km, field[:, k])
    C = cmap(norm(val))
    C[..., 3] = np.where(seabed_m < Z, 0.0, PLANE_ALPHA)
    return A, Z, C


def _draw(ep: dict, field: dict, dom_km: tuple, capture_km: float) -> None:
    """The figure from one rollout and the episode's field."""
    apply_style()
    norm = colors.Normalize(PL_VMIN, PL_VMAX)
    cmap = plt.get_cmap(PL_CMAP)
    xy, dep = ep["xy_km"], ep["depth_m"]
    sx, sy = (float(v) for v in ep["source_km"])
    zs = ep["source_depth_m"]
    Lx, Ly = dom_km
    seabed_m = field["seabed_m"]
    zf = 1e3  # depth axis in km
    zz = np.linspace(0.0, seabed_m, Z_ROWS)

    fig = plt.figure(figsize=(COLUMN_WIDTH_IN, FIG_H))
    ax = fig.add_axes(AX_BOX, projection="3d", computed_zorder=False)
    # the flat seabed of the task: the shade transfer_sites_3d gives its shallowest seabed
    X, Y = np.meshgrid([0.0, Lx], [0.0, Ly])
    shade = np.broadcast_to(plt.get_cmap("Greys")(0.25), X.shape + (4,)).copy()
    shade[..., 3] = SEABED_ALPHA
    ax.plot_surface(
        X,
        Y,
        np.full_like(X, seabed_m / zf),
        facecolors=shade,
        shade=False,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        zorder=0.5,
    )
    # the four sections through the source, the parabolic-equation near field left out
    for fixed_axis, lo, hi, centre in (
        (0, 0.0, sy - R_GAP_KM, sy),
        (0, sy + R_GAP_KM, Ly, sy),
        (1, 0.0, sx - R_GAP_KM, sx),
        (1, sx + R_GAP_KM, Lx, sx),
    ):
        if hi - lo < XY_STEP_KM:
            continue
        along = np.arange(lo, hi + 1e-9, XY_STEP_KM)
        A, Z, C = _section_faces(
            along, centre, zz, field["r_km"], field["z_m"], field["pl"], seabed_m, norm, cmap
        )
        Xs, Ys = (np.full_like(A, sx), A) if fixed_axis == 0 else (A, np.full_like(A, sy))
        s = ax.plot_surface(
            Xs,
            Ys,
            Z / zf,
            facecolors=C,
            shade=False,
            rstride=1,
            cstride=1,
            linewidth=0,
            antialiased=False,
            zorder=1,
        )
        s.set_rasterized(True)
        ax.plot(
            Xs[:, 0], Ys[:, 0], np.full(len(along), seabed_m / zf), color="k", lw=0.5, zorder=1.5
        )  # the seabed along the section
    # the path in red over a white halo
    pts = np.column_stack([xy[:, 0], xy[:, 1], dep / zf])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    ax.add_collection3d(Line3DCollection(segs, colors="white", linewidths=2.4, zorder=5))
    ax.add_collection3d(Line3DCollection(segs, colors=PATH_RED, linewidths=1.3, zorder=6))
    ax.plot([xy[0, 0]], [xy[0, 1]], [dep[0] / zf], zorder=7, **MARKER_START_PLOT)
    ax.plot([sx], [sy], [zs / zf], zorder=7, **MARKER_SOURCE_PLOT)
    th = np.linspace(0, 2 * np.pi, 90)
    ax.plot(
        sx + capture_km * np.cos(th),
        sy + capture_km * np.sin(th),
        np.full_like(th, zs / zf),
        color=COLORS["source"],
        lw=0.6,
        ls="--",
        zorder=6.5,
    )

    ax.set_xlim(0, Lx)
    ax.set_ylim(0, Ly)
    ax.set_zlim(seabed_m / zf, 0)
    ax.set_box_aspect((1.0, 1.0, 0.42))
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_xticks([0, 20, 40])
    ax.set_yticks([0, 20, 40])
    ax.set_zticks([0, 1, 2, 3, 4])
    ax.set_xlabel(EASTING_LABEL, labelpad=XY_LABELPAD)
    ax.set_ylabel(NORTHING_LABEL, labelpad=XY_LABELPAD)
    ax.set_zlabel("Depth (km)", labelpad=Z_LABELPAD)
    ax.tick_params(pad=TICK_PAD)
    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
    ax.patch.set_alpha(0.0)
    ax.grid(False)
    cax = fig.add_axes(CBAR_BOX)
    cb = fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="max", orientation="horizontal"
    )
    cb.set_ticks(PL_TICKS)
    cb.set_label(PL_LABEL, labelpad=2)
    save_panel(fig, GROUP, "atl3_trajectory_3d")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-atl3-trajectory-3d",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--episode-seed",
        type=int,
        default=FIGURE_EPISODE_SEED,
        help="evaluation episode; default the episode of the learning figure (%(default)s)",
    )
    parser.add_argument(
        "--seed",
        default=None,
        help="policy seed directory; default the seed at the median arrival time on the episode",
    )
    parser.add_argument(
        "--draw",
        action="store_true",
        help="redraw from the saved rollout and field (no environment, no policy)",
    )
    args = parser.parse_args(argv)
    if args.draw:
        paths.require(
            ROLLOUT_NPZ,
            "Run this step once without --draw: "
            "python -m experiments.paper_a run fig-atl3-trajectory-3d",
        )
        d = np.load(ROLLOUT_NPZ, allow_pickle=True)
        ep = {k: d[k] for k in ("xy_km", "depth_m", "detected", "source_km")}
        ep.update(
            source_depth_m=float(d["source_depth_m"]),
            reached=bool(d["reached"]),
            steps=int(d["steps"]),
        )
        field = {
            "pl": d["pl"],
            "r_km": d["r_km"],
            "z_m": d["z_m"],
            "seabed_m": float(d["seabed_m"]),
        }
        _draw(ep, field, tuple(float(v) for v in d["domain_km"]), float(d["capture_km"]))
        print(
            f"  redrawn: {d['policy']} on episode {int(d['episode_seed'])}, {int(d['steps'])} steps"
        )
        return
    import logging

    logging.disable(logging.WARNING)
    from stable_baselines3 import PPO

    from marlin.env.marlin_env import MarlinEnv

    dirs = [d for d in seed_dirs(RESULTS) if (d / STAGE / "model.zip").exists()]
    env = MarlinEnv(evaluation_cfg(dirs[0]))
    ep_seed = args.episode_seed
    cap = (
        int(json.loads(STRAT_JSON.read_text()).get("cap_steps", 865))
        if STRAT_JSON.exists()
        else 865
    )
    if args.seed:
        seed_name = args.seed
        eps = {
            seed_name: _rollout(
                env,
                PPO.load(str(RESULTS / seed_name / STAGE / "model.zip"), device="cpu"),
                ep_seed,
            )
        }
    else:
        seed_name, eps = _median_arrival_seed(env, ep_seed, dirs, cap)
        print(
            f"  shown: {seed_name} (median arrival time over the {len(eps)} seeds on episode {ep_seed})",
            flush=True,
        )
    ep = eps[seed_name]
    field = _episode_field(env, ep_seed)
    dom = (env.ocean.x_size / 1e3, env.ocean.y_size / 1e3)
    capture_km = float(env.cfg.termination.min_range_m) / 1e3
    env.close()
    paths.output_dir(GROUP)
    np.savez(
        ROLLOUT_NPZ,
        policy=seed_name,
        episode_seed=ep_seed,
        domain_km=np.asarray(dom),
        capture_km=capture_km,
        **ep,
        **field,
    )
    _draw(ep, field, dom, capture_km)

    # numbers for the caption and the text
    xy, dep, det = ep["xy_km"], ep["depth_m"], ep["detected"]
    rng = np.hypot(xy[:, 0] - ep["source_km"][0], xy[:, 1] - ep["source_km"][1])
    jz = [int(np.argmin(np.abs(field["z_m"] - z))) for z in dep]
    pl_on_path = [
        float(np.interp(rng[k], field["r_km"], field["pl"][:, jz[k]])) for k in range(len(rng))
    ]
    for k in range(0, len(rng), 5):
        print(
            f"    step {k:3d}: range {rng[k]:5.1f} km, depth {dep[k]:5.0f} m, loss {pl_on_path[k]:5.1f} dB, "
            f"detected {bool(det[k - 1]) if k > 0 else None}"
        )
    first = int(np.argmax(det)) + 1 if det.any() else None
    summary = {
        "policy": seed_name,
        "episode_seed": int(ep_seed),
        "steps": int(ep["steps"]),
        "reached": bool(ep["reached"]),
        "steps_per_seed": {k: int(v["steps"]) for k, v in eps.items()},
        "reached_per_seed": {k: bool(v["reached"]) for k, v in eps.items()},
        "start_range_km": float(rng[0]),
        "closest_km": float(rng.min()),
        "start_depth_m": float(dep[0]),
        "depth_after_step1_m": float(dep[1]),
        "max_depth_m": float(dep.max()),
        "step_of_max_depth": int(np.argmax(dep)),
        "source_depth_m": ep["source_depth_m"],
        "first_detection_step": first,
        "first_detection_range_km": float(rng[first]) if first else None,
        "first_detection_depth_m": float(dep[first]) if first else None,
        "fraction_of_steps_in_contact": float(det.mean()),
        "steps_in_contact": int(det.sum()),
        "seabed_m": field["seabed_m"],
        "domain_km": [float(dom[0]), float(dom[1])],
        "capture_km": capture_km,
    }
    (OUT / "atl3_trajectory_3d.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
