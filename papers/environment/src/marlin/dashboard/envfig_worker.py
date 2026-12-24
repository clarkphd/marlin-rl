"""Subprocess worker: render a run's environment figure.

    python -m marlin.dashboard.envfig_worker <run_dir>

Builds the run's ocean and propagation objects from its archived
effective config — the same public factory path as ``marlin propagate``
— and renders a three-panel PNG into ``dashboard_cache/environment_v2.png``:

(a) plan view — domain, seabed depth shading, source/platform placement;
(b) the sound-speed profile c(z) the run actually uses;
(c) a transmission-loss slice computed with the run's own propagation
    setting, so the panel shows the acoustics the policy trains against.
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path


def main() -> int:
    # Never compete with a live training run for cores.
    import os

    with contextlib.suppress(OSError):
        os.nice(19)

    run_dir = Path(sys.argv[1])
    with open(run_dir / "env_config.effective.json", encoding="utf-8") as fh:
        payload = json.load(fh)
    cfg_dict = payload.get("env_config", payload)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from marlin.acoustics.factory import create_propagation
    from marlin.config.schema import MarlinConfig
    from marlin.ocean.factory import create_ocean

    cfg = MarlinConfig(**cfg_dict)
    ocean = create_ocean(cfg.ocean)

    def _depth_of(position_m: object, fallback: float) -> float:
        if isinstance(position_m, (list, tuple)) and len(position_m) >= 3:
            return float(position_m[2])
        return fallback

    freq = float(cfg.source.frequency_hz)
    s_depth = _depth_of(cfg_dict.get("source", {}).get("position_m"), 500.0)
    r_depth = _depth_of(cfg_dict.get("platform", {}).get("position_m"), 100.0)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    ax_plan, ax_ssp, ax_pl = axes

    # (a) plan view -----------------------------------------------------
    xk = ocean.x_size / 1000.0
    yk = ocean.y_size / 1000.0
    try:
        xs = np.linspace(0, ocean.x_size, 80)
        ys = np.linspace(0, ocean.y_size, 80)
        depth = np.array([[float(ocean.get_bathymetry_at(x, y)) for x in xs] for y in ys])
        if np.ptp(depth) > 1.0:
            pm = ax_plan.pcolormesh(xs / 1000, ys / 1000, depth, cmap="Blues", shading="auto")
            fig.colorbar(pm, ax=ax_plan, label="Seabed (m)", shrink=0.85)
        else:
            ax_plan.set_facecolor("#eaf2f8")
            ax_plan.text(
                0.02,
                0.02,
                f"flat seabed {depth.flat[0]:.0f} m",
                transform=ax_plan.transAxes,
                fontsize=7,
                alpha=0.7,
            )
    except Exception:  # noqa: BLE001
        ax_plan.set_facecolor("#eaf2f8")
    src = cfg_dict.get("source", {}).get("position_m")
    plat = cfg_dict.get("platform", {}).get("position_m")
    for v, marker, ms, color, label in (
        (src, "*", 13, "#D81B60", "source"),
        (plat, "s", 7, "black", "platform start"),
    ):
        if isinstance(v, (list, tuple)):
            ax_plan.plot(
                v[0] / 1000,
                v[1] / 1000,
                marker,
                ms=ms,
                color=color,
                ls="",
                label=f"{label} (fixed)",
            )
        else:
            ax_plan.plot([], [], marker, ms=ms, color=color, ls="", label=f"{label}: randomised")
    ax_plan.set_xlim(0, xk)
    ax_plan.set_ylim(0, yk)
    ax_plan.set_aspect("equal")
    ax_plan.set_xlabel("x (km)")
    ax_plan.set_ylabel("y (km)")
    ax_plan.set_title("Domain", fontsize=10)
    ax_plan.legend(fontsize=7, loc="upper right", framealpha=0.9)

    # (b) sound-speed profile ------------------------------------------
    channel_axis_m = None
    ssp_depth_max = None
    try:
        depths, speeds = ocean.get_ssp_at(ocean.x_size / 2, ocean.y_size / 2)
        depths = np.asarray(depths, dtype=float)
        speeds = np.asarray(speeds, dtype=float)
        ax_ssp.plot(speeds, depths, lw=1.6, color="#2E86AB")
        ssp_depth_max = float(np.max(depths))
        i_min = int(np.argmin(speeds))
        # Mark the channel axis only when the minimum is interior — a
        # surface or seabed minimum is not a sound channel.
        if 0 < i_min < len(depths) - 1:
            channel_axis_m = float(depths[i_min])
        ax_ssp.set_xlabel("c (m/s)")
        ax_ssp.set_ylabel("Depth (m)")
        ax_ssp.set_title("Sound-speed profile", fontsize=10)
        ax_ssp.grid(alpha=0.25)
    except Exception as exc:  # noqa: BLE001
        ax_ssp.text(
            0.5,
            0.5,
            f"SSP unavailable:\n{exc}",
            ha="center",
            va="center",
            transform=ax_ssp.transAxes,
            fontsize=8,
        )
        ax_ssp.set_axis_off()

    # (c) transmission-loss slice --------------------------------------
    pl_depth_max = None
    model = str(cfg_dict.get("propagation", {}).get("model", "?"))
    mode = str(cfg_dict.get("propagation", {}).get("mode", "") or "-")
    try:
        ocean_slice = ocean.get_slice(
            start_xy=(0.0, ocean.y_size / 2),
            end_xy=(ocean.x_size, ocean.y_size / 2),
            resolution=cfg.propagation.slice_resolution_m,
            source_depth=s_depth,
            receiver_depth=r_depth,
        )
        prop = create_propagation(cfg.propagation)
        result = prop.run(ocean_slice, freq, s_depth, r_depth)
        r_km = np.asarray(result.ranges) / 1000
        z_pl = np.asarray(result.depths)
        pl = np.asarray(result.pl_grid).T  # (Nz, Nr)

        # The PE returns a field over its whole computational grid, which
        # runs past the seabed into the sediment and PyRAM's absorbing
        # layer. Plotting that raw makes the bathymetry invisible: the
        # seabed is where the water column actually ends. Mask the
        # sub-bottom cells, then draw the seabed over them.
        bathy = result.bathymetry_section
        if bathy is not None and len(bathy) > 1:
            b = np.asarray(bathy, dtype=float)
            # The seabed is sampled on the slice's own range axis, which
            # spans 0 → total_range; the PE's output ranges are decimated
            # and start at dr, so map through the slice axis, not r_km[0].
            b_km = np.asarray(ocean_slice.ranges) / 1000
            bed_on_pl = np.interp(r_km, b_km, b)
            pl = np.ma.masked_where(z_pl[:, None] > bed_on_pl[None, :], pl)

        pm = ax_pl.pcolormesh(
            r_km,
            z_pl,
            pl,
            cmap="viridis_r",
            shading="auto",
        )
        pl_depth_max = float(np.max(z_pl))
        fig.colorbar(pm, ax=ax_pl, label="PL (dB)", shrink=0.85)

        if bathy is not None and len(bathy) > 1:
            # Fill past every candidate axis limit; set_ylim clips it, so
            # the sediment never leaves a white gap under the shared axis.
            floor = max(pl_depth_max, float(b.max()), ssp_depth_max or 0.0) * 1.05
            ax_pl.fill_between(b_km, b, floor, color="#8C6239", alpha=0.85, lw=0, zorder=3)
            ax_pl.plot(b_km, b, lw=1.0, color="#4A3421", zorder=4)
            ax_pl.annotate(
                f"seabed {b.min():.0f}–{b.max():.0f} m",
                xy=(0.5, 0.03),
                xycoords="axes fraction",
                ha="center",
                fontsize=7,
                color="white",
                zorder=5,
            )

        ax_pl.plot(
            0,
            s_depth,
            marker="*",
            ms=11,
            color="#D81B60",
            markeredgecolor="white",
            ls="",
            zorder=6,
        )
        ax_pl.set_xlabel("Range (km)")
        ax_pl.set_ylabel("Depth (m)")
        ax_pl.set_title(f"PL slice — {result.model_name} at {freq:g} Hz", fontsize=10)
    except Exception as exc:  # noqa: BLE001
        ax_pl.text(
            0.5,
            0.5,
            f"PL slice unavailable:\n{exc}",
            ha="center",
            va="center",
            transform=ax_pl.transAxes,
            fontsize=8,
        )
        ax_pl.set_axis_off()
        ax_pl.set_title(f"{model}/{mode}", fontsize=10)

    # Shared, inverted depth axis so the sound channel lines up across
    # the profile and PL panels, with the channel axis ruled on both.
    try:
        depth_lims = [v for v in (ssp_depth_max, pl_depth_max) if v]
        if depth_lims:
            zshared = max(depth_lims)
            ax_ssp.set_ylim(zshared, 0)
            if pl_depth_max is not None:
                ax_pl.set_ylim(zshared, 0)
        elif ssp_depth_max is not None:
            ax_ssp.set_ylim(ssp_depth_max, 0)
        if channel_axis_m is not None:
            marked = [ax_ssp] + ([ax_pl] if pl_depth_max is not None else [])
            for ax in marked:
                ax.axhline(channel_axis_m, ls=":", lw=1.1, color="#D81B60", alpha=0.85)
            ax_ssp.annotate(
                f"sound-channel axis ~{channel_axis_m:.0f} m",
                xy=(0.03, channel_axis_m),
                xycoords=("axes fraction", "data"),
                xytext=(0, -4),
                textcoords="offset points",
                fontsize=7,
                color="#D81B60",
                va="top",
            )
    except Exception:  # noqa: BLE001 — cosmetic only, never fail the figure
        pass

    fig.suptitle(
        f"{run_dir.parent.parent.name} / {run_dir.parent.name} / {run_dir.name}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_dir = run_dir / "dashboard_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "environment_v2.png", dpi=110)
    print(f"wrote {out_dir / 'environment_v2.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
