"""Supplement: the ten final Range-independent policies on a few test episodes,
stepped in the Range-dependent setting over the GEBCO seabed of the ATL3 box.

One row per episode (seeds 7000-7005, the first six test episodes of the
strategy comparison): a top-down panel with the seabed depth shaded, the ten
tracks in grey and the track of the seed whose arrival time is the median of
the ten in red, start (triangle), source (star, dashed arrival radius) and
the number of policies that reach the source; then four range-depth sections
along that seed's rollout, the propagation loss the Range-dependent setting
solved at that step along the source-platform bearing over the real seabed.

Panels are written as separate files (``atl3_ri_in_rd/topdown_<seed>.pdf``,
``section_<seed>_a..d.pdf``, ``depth_colorbar.pdf``, ``pl_colorbar.pdf``), with
the per-episode outcomes in ``episodes.json``; two figures of three episodes
in the supplement.

Heavy: every step of every rollout is one parabolic-equation solution.

    python -m experiments.paper_a run fig-atl3-ri-in-rd
"""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from .. import paths
from ..runs import RESULTS, STAGE, evaluation_cfg, seed_dirs
from ..sections import (
    SECTION_R_MAX_KM,
    SECTION_Z_MAX_KM,
    draw_section,
    rollout,
    section_panel,
    top_panel,
)
from ..style import (
    COLORS,
    EASTING_LABEL,
    NORTHING_LABEL,
    PL_LABEL,
    TEXT_WIDTH_IN,
    apply_style,
    save_panel,
)

GROUP = "atl3_ri_in_rd"
EPISODE_SEEDS = [7000 + i for i in range(6)]
_DEPTH_LIM_KM = (4.1, 5.3)


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-atl3-ri-in-rd",
        description=__doc__.split("\n\n")[0],
    ).parse_args(argv)
    apply_style()
    from stable_baselines3 import PPO

    from marlin.env.marlin_env import MarlinEnv

    dirs = [d for d in seed_dirs(RESULTS) if (d / STAGE / "model.zip").exists()]
    # GEBCO seabed, one parabolic-equation solution per step, converged depth step.
    env = MarlinEnv(evaluation_cfg(dirs[0], range_dependent=True))
    policies = {d.name: PPO.load(str(d / STAGE / "model.zip"), device="cpu") for d in dirs}
    dom = (env.ocean.x_size / 1000.0, env.ocean.y_size / 1000.0)
    capture_km = float(env.cfg.termination.min_range_m) / 1000.0
    x_km, y_km = env.ocean.x_vals / 1000.0, env.ocean.y_vals / 1000.0
    bathy_km = np.asarray(env.ocean._bathy_2d) / 1000.0
    print(f"  {len(policies)} policies; seabed {bathy_km.min():.2f}-{bathy_km.max():.2f} km")

    summary = {}
    im_depth = im_pl = None
    for seed in EPISODE_SEEDS:
        eps = {name: rollout(pol, env, seed)[0] for name, pol in policies.items()}
        n_reached = sum(e["captured"] for e in eps.values())
        cap = max(e["steps"] for e in eps.values()) + 1
        order = sorted(eps, key=lambda k: (eps[k]["steps"] if eps[k]["captured"] else cap, k))
        shown = order[(len(order) - 1) // 2]  # median arrival time over the ten seeds
        n = eps[shown]["steps"]
        keep = sorted({1, max(1, n // 3), max(1, (2 * n) // 3), n})
        _, sections = rollout(policies[shown], env, seed, keep_steps=set(keep))
        summary[seed] = {
            "reached": n_reached,
            "steps": {k: e["steps"] for k, e in eps.items()},
            "shown": shown,
            "section_steps": keep,
        }
        print(
            f"  episode {seed}: {n_reached}/{len(eps)} reached; shown {shown} ({n} steps, "
            f"reached={eps[shown]['captured']}); sections at {keep}"
        )

        fig, ax = top_panel()
        im_depth = ax.pcolormesh(
            x_km,
            y_km,
            bathy_km.T,
            cmap="Blues",
            vmin=_DEPTH_LIM_KM[0],
            vmax=_DEPTH_LIM_KM[1],
            shading="auto",
            rasterized=True,
            zorder=0,
        )
        for name, e in eps.items():
            if name != shown:
                a = e["xy_km"]
                ax.plot(a[:, 0], a[:, 1], color="0.3", lw=0.5, alpha=0.7, zorder=2)
        a = eps[shown]["xy_km"]
        ax.plot(a[:, 0], a[:, 1], color="#d62728", lw=1.2, zorder=4)
        ax.scatter(
            *a[0],
            s=40,
            marker="^",
            color=COLORS["platform"],
            edgecolors="white",
            linewidths=0.5,
            zorder=5,
        )
        ax.scatter(
            *eps[shown]["source_km"],
            s=80,
            marker="*",
            color=COLORS["source"],
            edgecolors="white",
            linewidths=0.5,
            zorder=6,
        )
        ax.add_patch(
            Circle(
                tuple(eps[shown]["source_km"]),
                capture_km,
                fill=False,
                edgecolor=COLORS["source"],
                linestyle="--",
                linewidth=0.8,
                zorder=5,
            )
        )
        ax.set_title(f"{n_reached} of {len(eps)} reach", fontsize=7, pad=2)
        ax.set_xlim(0, dom[0])
        ax.set_ylim(0, dom[1])
        ax.set_aspect("equal")
        ax.set_xticks([0, 20, 40])
        ax.set_yticks([0, 20, 40])
        ax.set_xlabel(EASTING_LABEL, fontsize=8, labelpad=1)
        ax.set_ylabel(NORTHING_LABEL, fontsize=8, labelpad=1)
        ax.tick_params(labelsize=7)
        save_panel(fig, GROUP, f"topdown_{seed}")
        plt.close(fig)

        for col, k in enumerate(keep):
            fig, axs = section_panel(col)
            im_pl = draw_section(
                axs, sections[k], k, SECTION_R_MAX_KM, SECTION_Z_MAX_KM, show_ylabel=(col == 0)
            )
            save_panel(fig, GROUP, f"section_{seed}_{'abcd'[col]}")
            plt.close(fig)
    env.close()
    for im, name, label in (
        (im_depth, "depth_colorbar", "Seabed depth (km)"),
        (im_pl, "pl_colorbar", PL_LABEL),
    ):
        fig = plt.figure(figsize=(0.45 * TEXT_WIDTH_IN, 0.55))
        cax = fig.add_axes([0.05, 0.72, 0.9, 0.22])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(label, fontsize=8, labelpad=2)
        cb.ax.tick_params(labelsize=7)
        save_panel(fig, GROUP, name)
        plt.close(fig)
    (paths.output_dir(GROUP) / "episodes.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
