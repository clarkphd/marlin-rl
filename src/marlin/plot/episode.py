"""Animations and figures of localisation episodes and training runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from marlin.baselines.batched import Policy
from marlin.batched import make_batched

COLOURS = ("#1f77b4", "#d95f02", "#2ca02c", "#9467bd", "#8c564b", "#e377c2")


def propagation_section(env: Any, ranges: int = 320, depths: int = 100) -> dict[str, Any]:
    """The sound field of the first tone, as the vehicles' sonars meet it.

    Returns the signal-to-noise ratio above the detection threshold on a grid
    of horizontal range from the source and receiver depth, the same against
    range at the first agent's starting depth, and the sound speed profile
    at the centre of the domain.
    """
    j, frequency, level, noise, _ = env._tones[0]
    sonar = env._platforms[env.agents[0]].sensors[env._task.sonar]
    centre = env.size[:2] / 2.0
    floor = float(env.ocean.water_depth(centre[:1], centre[1:2])[0])
    source_depth = float(env.position[0, j, 2])
    r = np.linspace(50.0, float(np.hypot(env.size[0], env.size[1])), ranges)
    z = np.linspace(min(5.0, floor / 2), floor - min(5.0, floor / 4), depths)
    rr, zz = np.meshgrid(r, z)
    loss = np.asarray(env._service.loss_many(rr.ravel(), source_depth, zz.ravel(), frequency))
    excess = (
        level
        - loss.reshape(rr.shape)
        - (noise + sonar.bandwidth_db)
        + sonar.array_gain_db
        - sonar.detector.threshold_db
    )
    speed = [env.ocean.sound_speed_at([centre[0], centre[1], depth]) for depth in z]
    return {
        "range_m": r,
        "depth_m": z,
        "excess_db": excess,
        "frequency_hz": float(frequency),
        "source_depth_m": source_depth,
        "water_depth_m": floor,
        "sound_speed_m_s": np.array(speed),
        "source": int(np.flatnonzero(np.array(env.targets) == j)[0]) if j in env.targets else 0,
    }


def record_episode(
    scenario: str | Path | dict[str, Any], policy: Policy, seed: int = 0, particles: int = 600
) -> dict[str, Any]:
    """Play one episode and keep what an animation needs at every step."""
    env = make_batched(scenario, 1, seed)
    stride = max(env.N // particles, 1)
    section = propagation_section(env)
    frames: list[dict[str, Any]] = []
    done = False
    sent = np.zeros((env.A, env.A), dtype=bool)  # [receiver, sender], broadcast one step ago
    while not done:
        mean, _ = env._belief()
        frames.append(
            {
                "time_h": float(env.time_s[0]) / 3600.0,
                "agents": env.position[0, env.agents, :2].copy(),
                "depths": env.position[0, env.agents, 2].copy(),
                "targets": env.position[0, env.targets, :2].copy(),
                "particles": (
                    mean[0, :, None, :2].copy()
                    if env.learned
                    else env.particles[0, :, ::stride, :2].copy()
                ),
                "weights": env.weights[0, :, ::stride].copy(),
                "mean": mean[0, :, :2].copy(),
                "error_m": env._error(mean)[0].copy(),
                "detected": env.detected[0].copy(),
                # Messages that arrived in the step before this frame, [receiver, sender],
                # and those sent in it that did not arrive.
                "delivered": env.inbox[0].copy(),
                "lost": sent & ~env.inbox[0],
            }
        )
        sent = np.repeat(env.sent[:1], env.A, axis=0) & ~np.eye(env.A, dtype=bool)
        _, _, ended, _, _, summaries = env.step(policy(env))
        done = bool(ended[0])
    size = env.size[:2].copy()
    env.close()
    return {"frames": frames, "size_m": size, "summary": summaries[0], "section": section}


def animate_episode(
    episode: dict[str, Any], out: str | Path, title: str = "", fps: int = 12, every: int = 1
) -> Path:
    """Write a video of one episode with the sound field it took place in.

    The suffix of ``out`` gives the format: ``.gif``, or ``.mp4`` where ffmpeg is installed.

    Left: the map, shaded where a sonar at the first vehicle's depth would
    hold a detection of the source, with tracks and tracker particles. A
    line joins two vehicles in a frame where a message passed between them:
    solid when it arrived, dotted when it was sent and lost.
    Right, top: signal-to-noise ratio above the detection threshold against
    range from the source and depth, with each vehicle at its range and
    depth and the sound speed profile beside it. Right, bottom: each
    vehicle's localisation error against time.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection

    frames = episode["frames"][::every]
    if frames[-1] is not episode["frames"][-1]:
        frames.append(episode["frames"][-1])
    size = episode["size_m"] / 1000.0
    section = episode["section"]
    n_agents = frames[0]["agents"].shape[0]
    n_rows = frames[0]["particles"].shape[0]  # one cloud per tracker
    fig = plt.figure(figsize=(13.0, 6.2))
    grid = fig.add_gridspec(
        2,
        3,
        width_ratios=[1.35, 0.16, 1.0],
        height_ratios=[1, 1],
        wspace=0.28,
        hspace=0.5,
        bottom=0.17,
    )
    ax = fig.add_subplot(grid[:, 0])
    ax_c = fig.add_subplot(grid[0, 1])
    ax_s = fig.add_subplot(grid[0, 2], sharey=ax_c)
    ax_e = fig.add_subplot(grid[1, 1:])

    # The map, shaded where the source can be detected at the vehicles' depth.
    ax.set_xlim(0, size[0])
    ax.set_ylim(0, size[1])
    ax.set_aspect("equal")
    ax.set_xlabel("East (km)")
    ax.set_ylabel("North (km)")
    depth_row = int(np.argmin(np.abs(section["depth_m"] - frames[0]["depths"][0])))
    at_depth = section["excess_db"][depth_row]
    gx, gy = np.meshgrid(np.linspace(0, size[0], 220), np.linspace(0, size[1], 220))

    def detectable(source_km: Any) -> Any:
        distance = np.hypot(gx - source_km[0], gy - source_km[1]) * 1000.0
        return np.interp(distance, section["range_m"], at_depth)

    k_source = section["source"]
    limit = 20.0
    shade = ax.imshow(
        detectable(frames[0]["targets"][k_source] / 1000.0),
        extent=(0, size[0], 0, size[1]),
        origin="lower",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        alpha=0.55,
        zorder=0,
    )
    moving = not np.allclose(frames[0]["targets"], frames[-1]["targets"])
    clouds = [
        ax.scatter([], [], s=5, color=COLOURS[a % len(COLOURS)], alpha=0.25, linewidths=0)
        for a in range(n_rows)
    ]
    tracks = [ax.plot([], [], color=COLOURS[a % len(COLOURS)], lw=1.6)[0] for a in range(n_agents)]
    heads = [
        ax.plot(
            [], [], "o", color=COLOURS[a % len(COLOURS)], ms=7, mec="k", label=f"Vehicle {a + 1}"
        )[0]
        for a in range(n_agents)
    ]
    target = ax.plot([], [], "*", color="k", ms=15, mfc="gold", label="Source", zorder=5)[0]
    ax.plot([], [], "o", color="grey", ms=3, alpha=0.5, label="Tracker particles")
    links = LineCollection([], colors="k", linewidths=1.6, zorder=4)
    faded = LineCollection([], colors="k", linewidths=1.2, alpha=0.35, zorder=4)
    dropped = LineCollection([], colors="k", linewidths=1.0, linestyles=":", alpha=0.6, zorder=4)
    for collection in (links, faded, dropped):
        ax.add_collection(collection)
    if n_agents > 1:
        ax.plot([], [], "-", color="k", lw=1.6, label="Message received")
        ax.plot([], [], ":", color="k", lw=1.0, label="Message lost")
    # Below the map, where it hides no vehicle.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=4, fontsize=8, frameon=False)
    ax.set_title(
        f"Map, shaded by the section at {section['depth_m'][depth_row]:.0f} m depth", fontsize=9
    )

    # Sound speed profile and the section through the sound field.
    depth = section["depth_m"]
    ax_c.plot(section["sound_speed_m_s"], depth, color="k", lw=1.4)
    ax_c.set_ylim(section["water_depth_m"], 0.0)
    ax_c.set_xlabel("Sound speed\n(m/s)", fontsize=8)
    ax_c.set_ylabel("Depth (m)")
    ax_c.tick_params(axis="x", labelsize=7, rotation=90)
    ax_c.grid(alpha=0.3)
    mesh = ax_s.pcolormesh(
        section["range_m"] / 1000.0,
        depth,
        section["excess_db"],
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        shading="auto",
    )
    ax_s.plot(0.0, section["source_depth_m"], "*", color="k", ms=13, mfc="gold", clip_on=False)
    ax_s.set_xlabel("Range from the source (km)")
    ax_s.tick_params(labelleft=False)
    ax_s.set_title(
        f"{section['frequency_hz']:g} Hz: signal-to-noise ratio above the threshold (dB)",
        fontsize=9,
    )
    fig.colorbar(mesh, ax=ax_s, pad=0.02, extend="both")
    in_section = [
        ax_s.plot([], [], "o", color=COLOURS[a % len(COLOURS)], ms=7, mec="k")[0]
        for a in range(n_agents)
    ]

    times = np.array([f["time_h"] for f in frames])
    errors = np.array([f["error_m"] for f in frames]) / 1000.0
    ax_e.set_xlim(0, max(times[-1], 1e-3))
    ax_e.set_ylim(0.01, max(float(np.max(errors)) * 1.3, 1.0))
    ax_e.set_yscale("log")
    ax_e.set_xlabel("Time (h)")
    ax_e.set_ylabel("Localisation error (km)")
    ax_e.grid(alpha=0.3, which="both")
    error_lines = [
        ax_e.plot([], [], color=COLOURS[a % len(COLOURS)], lw=1.6)[0] for a in range(n_agents)
    ]
    heading = fig.suptitle(title)

    def draw(k: int) -> list[Any]:
        frame = frames[k]
        source = frame["targets"][k_source]
        for row in range(n_rows):
            clouds[row].set_offsets(frame["particles"][row] / 1000.0)
        for a in range(n_agents):
            path = np.array([f["agents"][a] for f in frames[: k + 1]]) / 1000.0
            tracks[a].set_data(path[:, 0], path[:, 1])
            heads[a].set_data([path[-1, 0]], [path[-1, 1]])
            heads[a].set_markersize(11 if frame["detected"][a] else 7)
            error_lines[a].set_data(times[: k + 1], errors[: k + 1, a])
            distance = float(np.hypot(*(frame["agents"][a] - source))) / 1000.0
            in_section[a].set_data([distance], [frame["depths"][a]])
            in_section[a].set_markersize(11 if frame["detected"][a] else 7)
        where = frame["agents"] / 1000.0

        def segments(pairs: Any) -> list[Any]:
            return [np.array([where[s], where[r]]) for r, s in np.argwhere(pairs)]

        links.set_segments(segments(frame["delivered"]))
        dropped.set_segments(segments(frame["lost"]))
        faded.set_segments(segments(frames[k - 1]["delivered"]) if k > 0 else [])
        if moving:
            shade.set_data(detectable(source / 1000.0))
        target.set_data(frame["targets"][:, 0] / 1000.0, frame["targets"][:, 1] / 1000.0)
        heading.set_text(f"{title}   {frame['time_h']:.1f} h   (large marker: detection)")
        return [*clouds, *tracks, *heads, target, *error_lines, *in_section, links, faded, dropped]

    animation = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    out = Path(out)
    if out.suffix == ".mp4":
        # Even sides and this pixel format are what phones and browsers play.
        writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
        animation.save(out, writer=writer, dpi=120)
    else:
        animation.save(out, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return out


def plot_training(runs: dict[str, str | Path], out: str | Path, title: str = "") -> Path:
    """Success rate, episode length and error against environment steps for each run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (
        ("episode_success", "Success rate", 1.0),
        ("episode_length", "Episode length (steps)", 1.0),
        ("episode_localisation_error_m", "Final localisation error (km)", 1e-3),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for label, path in runs.items():
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        # The first updates only hold episodes short enough to have ended.
        rows = [r for r in rows if r["episodes"] >= 1000] or rows
        steps = np.array([r["steps"] for r in rows]) / 1e6
        for axis, (key, name, scale) in zip(axes, panels, strict=True):
            axis.plot(steps, [r[key] * scale for r in rows], label=label, lw=1.6)
            axis.set_xlabel("Environment steps (millions)")
            axis.set_ylabel(name)
            axis.grid(alpha=0.3)
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return Path(out)
