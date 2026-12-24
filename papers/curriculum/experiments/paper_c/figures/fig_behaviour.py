"""Behaviour acquisition along the ladder: one evaluation episode of the ATL3 task rolled out by each stage's policy.

Top row: platform path over the domain. Bottom row: platform depth against horizontal range from the source over the
Range-independent propagation loss field of the episode. Policies: the archived v31 seed-42 stage checkpoints (S1, S3,
S4, S4b, R3) and the v32 direct Range-independent policy (seed 42). On the campaign ladder (paperc_ladder) the columns
are S1, S3, S4, R3, M1 and M2, rolled out on the ATL3 held-out block over the real seabed with an estimate up to 90 days
old observed, and the direct policy on the same episode.
"""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from style import (COLORS, INK, MUTED, PL_CMAP, PL_LABEL, PL_TICKS, PL_VMAX, PL_VMIN, STAGE_AXIS, AXIS_COLORS, TEXT_WIDTH_IN,
                   MARKER_SOURCE, MARKER_START, apply_style, depth_axis_km, save, PAPER_B)
from build_v32_configs import atl3_ocean, cached_pe  # noqa: E402
import sites  # noqa: E402

V31 = PAPER_B / "results" / "v31"
V32 = PAPER_B / "results" / "v32"
POLICIES = [
    ("S1", V31 / "mintime_curriculum/seed_42/stage_0_S1_fixed_fixed/model.zip", "spatial"),
    ("S3", V31 / "mintime_curriculum/seed_42/stage_2_S3_random_random/model.zip", "spatial"),
    ("S4", V31 / "mintime_curriculum/seed_42/stage_3_S4_interp_pe/model.zip", "acoustic"),
    ("S4b", V31 / "mintime_atl3_curriculum/seed_42/stage_4_S4b_atl3_bridge/model.zip", "realism"),
    ("R3", V31 / "mintime_atl3_curriculum/seed_42/stage_7_S7atl3_r100_mismatch/best_model.zip", "realism"),
    ("Direct", V32 / "atl3_cached_direct/seed_42/stage_0_atl3_cached_direct/model.zip", "direct"),
]
RUN_V32 = V32 / os.environ.get("PAPERC_RUN", "paperc_ladder/seed_42")  # experiment/seed_<s>
KEEP = ["S1", "S3", "S4", "R3", "M1", "M2"]  # the campaign columns shown
EPISODE_SEED = 100_007


def rollout(model_path, seed, env_config="env_config_atl3.json", ocean=None):
    import gymnasium as gym
    from stable_baselines3 import PPO
    from marlin.config.loader import load_config

    cfg = load_config(str(PAPER_B / env_config), overrides=cached_pe(ocean if ocean is not None else atl3_ocean(1.0)))
    env = gym.make("Marlin-v3", config=cfg)
    model = PPO.load(model_path, device="cpu")
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    src = u.source.position.copy()
    field = u._cached_prop._active.result
    xs, ys, zs, det = [u.platform.position[0]], [u.platform.position[1]], [u.platform.position[2]], [False]
    done, info = False, {}
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(a)
        xs.append(u.platform.position[0]); ys.append(u.platform.position[1]); zs.append(u.platform.position[2]); det.append(bool(info.get("detected", False)))
        done = term or trunc
    env.close()
    xs, ys, zs = np.array(xs), np.array(ys), np.array(zs)
    return {"x": xs / 1e3, "y": ys / 1e3, "z": zs, "r": np.hypot(xs - src[0], ys - src[1]) / 1e3, "det": np.array(det),
            "src": src / 1e3, "ok": info.get("reason") == "reached_source", "steps": len(xs) - 1,
            "pl": np.asarray(field.pl_grid), "ranges": np.asarray(field.ranges) / 1e3, "depths": np.asarray(field.depths),
            "domain": (u.ocean.x_size / 1e3, u.ocean.y_size / 1e3), "capture_km": u.cfg.termination.min_range_m / 1e3}


def main() -> None:
    apply_style()
    plt.rcParams["axes.grid"] = False
    policies = [(n, p, a, "env_config_atl3.json", None) for n, p, a in POLICIES]
    if RUN_V32.exists() and any(RUN_V32.glob("stage_*/model.zip")):
        ocean = sites.ocean_block("atl3", 1.0, pool="pool_eval", range_dependent=False, observed="lagged", lag_days_max=90.0, real_seabed=True)
        policies = []
        for d in sorted(RUN_V32.glob("stage_*")):
            name = d.name.split("_", 2)[2].split("_")[0]
            if name in KEEP and (d / "model.zip").exists():
                policies.append((name, d / "model.zip", STAGE_AXIS.get(name, "site"), "env_config_atl3_envobs.json", ocean))
        policies.append(POLICIES[-1] + ("env_config_atl3.json", ocean))
    n = len(policies)
    fig, axes = plt.subplots(2, n, figsize=(TEXT_WIDTH_IN, 0.40 * TEXT_WIDTH_IN), gridspec_kw={"height_ratios": [1.0, 0.85], "wspace": 0.12, "hspace": 0.55})
    im = None
    for k, (name, path, axis, env_config, ocean) in enumerate(policies):
        e = rollout(path, EPISODE_SEED, env_config, ocean)
        col = AXIS_COLORS[axis] if axis in AXIS_COLORS else COLORS["danger"]
        ax = axes[0, k]
        xk, yk = e["domain"]
        ax.plot(e["x"], e["y"], color=col, lw=1.0, zorder=3)
        ax.scatter(e["x"][e["det"]], e["y"][e["det"]], s=3, color=COLORS["detection"], zorder=4, lw=0)
        ax.scatter(e["x"][0], e["y"][0], **MARKER_START)
        ax.scatter(e["src"][0], e["src"][1], **MARKER_SOURCE)
        ax.add_patch(Circle((e["src"][0], e["src"][1]), e["capture_km"], fill=False, ls="--", lw=0.6, color=COLORS["source"], zorder=4))
        ax.set_xlim(0, xk); ax.set_ylim(0, yk); ax.set_aspect("equal")
        ax.set_xticks([0, 20, 40]); ax.set_yticks([0, 20, 40]); ax.tick_params(labelsize=6)
        if k: ax.set_yticklabels([])
        else: ax.set_ylabel("Northing (km)", fontsize=7)
        ax.set_xlabel("Easting (km)", fontsize=7, labelpad=1)
        outcome = f"arrived, {e['steps']} steps" if e["ok"] else f"failed, {e['steps']} steps"
        ax.set_title(f"{name}\n{outcome}", fontsize=7, color=col if axis != "direct" else COLORS["danger"], pad=2)
        ax = axes[1, k]
        im = ax.pcolormesh(e["ranges"], e["depths"], e["pl"].T, cmap=PL_CMAP, vmin=PL_VMIN, vmax=PL_VMAX, shading="auto", rasterized=True)
        ax.plot(e["r"], e["z"], color=col, lw=1.0, zorder=3)
        ax.scatter(e["r"][0], e["z"][0], **MARKER_START)
        ax.scatter(0.0, e["src"][2] * 1e3, **MARKER_SOURCE)
        ax.set_xlim(0, 44); ax.set_ylim(e["depths"][-1], 0)
        depth_axis_km(ax, "Depth (km)" if k == 0 else None); ax.tick_params(labelsize=6)
        if k: ax.set_yticklabels([])
        ax.set_xlabel("Range from the source (km)" if k == n // 2 else "", fontsize=7, labelpad=1)
    cb = fig.colorbar(im, ax=axes[1, :].tolist(), pad=0.01, fraction=0.025, ticks=PL_TICKS)
    cb.set_label(PL_LABEL, fontsize=7); cb.ax.tick_params(labelsize=6)
    save(fig, "behaviour_acquisition")
    plt.close(fig)


if __name__ == "__main__":
    main()
