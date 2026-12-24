"""Behaviour at the sites where the MARLIN policies fail: one episode at a shelf and a shallow site, direct policy
against the M2 policy, Range-dependent over the real seabed. The M2 column is hatched until the model exists."""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

from style import (COLORS, INK, MUTED, PL_CMAP, PL_LABEL, PL_TICKS, PL_VMAX, PL_VMIN, TEXT_WIDTH_IN, MARKER_SOURCE, MARKER_START,
                   apply_style, panel_label, save, PAPER_B, PAPER_C)
import sites
from build_v32_configs import cached_pe

RUN = PAPER_B / "results" / "v32" / os.environ.get("PAPERC_RUN", "paperc_ladder/seed_42")  # experiment/seed_<s>
DIRECT = PAPER_B / "results" / "v32" / "atl3_cached_direct" / "seed_42" / "stage_0_atl3_cached_direct" / "model.zip"
M2 = next(iter(RUN.glob("stage_*_M2_shelf_rd_lag90/model.zip")), None)
SITES_SHOWN = [("celtic_sea", "Celtic Sea (shelf)"), ("north_sea", "Southern North Sea (shallow)")]
EPISODE_SEED = 100_011


def rollout(model_path, site, env_config):
    import gymnasium as gym
    from stable_baselines3 import PPO
    from marlin.config.loader import load_config

    ocean = sites.ocean_block(site, 1.0, pool="pool_eval", range_dependent=True, observed="lagged", lag_days_max=90.0, real_seabed=True)
    cfg = load_config(str(PAPER_B / env_config), overrides=cached_pe(ocean, mode="full"))
    env = gym.make("Marlin-v3", config=cfg)
    model = PPO.load(model_path, device="cpu")
    obs, _ = env.reset(seed=EPISODE_SEED)
    u = env.unwrapped
    src = u.source.position.copy()
    xs, ys, zs, det = [u.platform.position[0]], [u.platform.position[1]], [u.platform.position[2]], [False]
    done, info = False, {}
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(a)
        xs.append(u.platform.position[0]); ys.append(u.platform.position[1]); zs.append(u.platform.position[2]); det.append(bool(info.get("detected", False)))
        done = term or trunc
    xg, yg = u.ocean.x_vals, u.ocean.y_vals
    bathy = np.asarray(u.ocean._bathy_2d)
    env.close()
    return {"x": np.array(xs) / 1e3, "y": np.array(ys) / 1e3, "z": np.array(zs), "det": np.array(det), "src": src / 1e3,
            "ok": info.get("reason") == "reached_source", "steps": len(xs) - 1, "xg": xg / 1e3, "yg": yg / 1e3, "bathy": bathy,
            "domain": (u.ocean.x_size / 1e3, u.ocean.y_size / 1e3), "capture_km": u.cfg.termination.min_range_m / 1e3}


def main() -> None:
    apply_style()
    plt.rcParams["axes.grid"] = False
    cols = [("MARLIN direct policy", DIRECT, "env_config_atl3.json"), ("M2 policy (this ladder)", M2, "env_config_atl3_envobs.json")]
    fig, axes = plt.subplots(len(SITES_SHOWN), len(cols), figsize=(0.7 * TEXT_WIDTH_IN, 0.70 * TEXT_WIDTH_IN), gridspec_kw={"hspace": 0.45, "wspace": 0.25})
    im = None
    norm = LogNorm(vmin=10.0, vmax=6000.0)
    for i, (slug, site_label) in enumerate(SITES_SHOWN):
        for j, (pol_label, model, env_config) in enumerate(cols):
            ax = axes[i, j]
            if model is None or not model.exists():
                ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="white", ec="0.8", hatch="///"))
                ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", va="center", fontsize=7, color=MUTED)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{site_label}\n{pol_label}", fontsize=6.5, pad=2); continue
            e = rollout(model, slug, env_config)
            im = ax.pcolormesh(e["xg"], e["yg"], np.clip(e["bathy"].T, 10.0, 6000.0), cmap="Blues", norm=norm, shading="auto", rasterized=True, alpha=0.9)
            col = COLORS["danger"] if j == 0 else COLORS["success"]
            ax.plot(e["x"], e["y"], color=col, lw=1.0, zorder=3)
            ax.scatter(e["x"][e["det"]], e["y"][e["det"]], s=3, color=COLORS["detection"], zorder=4, lw=0)
            ax.scatter(e["x"][0], e["y"][0], **MARKER_START); ax.scatter(e["src"][0], e["src"][1], **MARKER_SOURCE)
            ax.add_patch(Circle((e["src"][0], e["src"][1]), e["capture_km"], fill=False, ls="--", lw=0.6, color=COLORS["source"], zorder=4))
            xk, yk = e["domain"]; ax.set_xlim(0, xk); ax.set_ylim(0, yk); ax.set_aspect("equal")
            ax.set_xticks([0, 20, 40]); ax.set_yticks([0, 20, 40]); ax.tick_params(labelsize=6)
            ax.set_title(f"{site_label}\n{pol_label}: {'arrived' if e['ok'] else 'failed'}, {e['steps']} steps", fontsize=6.5, pad=2)
            if j == 0: ax.set_ylabel("Northing (km)", fontsize=7)
            if i == len(SITES_SHOWN) - 1: ax.set_xlabel("Easting (km)", fontsize=7)
    if im is not None:
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), pad=0.02, fraction=0.03); cb.set_label("Seabed depth (m)", fontsize=7)
        cb.set_ticks([10, 100, 1000, 5000]); cb.set_ticklabels(["10", "100", "1000", "5000"]); cb.ax.tick_params(labelsize=6)
    save(fig, "site_rollouts")
    plt.close(fig)


if __name__ == "__main__":
    main()
