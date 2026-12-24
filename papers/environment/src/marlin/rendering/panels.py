"""Individual rendering panels.

Each function draws one panel of the visualisation onto a Matplotlib axes.
"""

from __future__ import annotations

from numpy.typing import NDArray


def render_top_down(
    ax,
    trajectory: NDArray,
    source_xy: tuple[float, float],
    detections: list[tuple[float, float]],
    x_size: float,
    y_size: float,
    bathymetry_grid: NDArray | None = None,
    x_vals: NDArray | None = None,
    y_vals: NDArray | None = None,
) -> None:
    """Top-down (bird's eye) view with trajectory, source, and detections.

    Parameters
    ----------
    ax
        Matplotlib axes to draw on.
    trajectory
        Platform trajectory as (N, ≥2) array.
    source_xy
        Source (x, y) position.
    detections
        List of (x, y) positions where detections occurred.
    x_size, y_size
        Domain extents (m).
    bathymetry_grid
        Optional (Nx, Ny) depth array for background shading.
    x_vals, y_vals
        Grid axes for bathymetry.
    """
    # Bathymetry background
    if bathymetry_grid is not None and x_vals is not None and y_vals is not None:
        ax.pcolormesh(
            x_vals / 1000,
            y_vals / 1000,
            bathymetry_grid.T,
            cmap="Blues",
            alpha=0.2,
            shading="auto",
        )

    # Trajectory with alpha gradient
    n = len(trajectory)
    if n > 1:
        for i in range(1, n):
            alpha = 0.3 + 0.7 * (i / n)
            ax.plot(
                trajectory[i - 1 : i + 1, 0] / 1000,
                trajectory[i - 1 : i + 1, 1] / 1000,
                "k-",
                alpha=alpha,
                linewidth=1.5,
            )

    # Platform current position
    if n > 0:
        ax.plot(
            trajectory[-1, 0] / 1000,
            trajectory[-1, 1] / 1000,
            "o",
            color="royalblue",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.5,
            zorder=10,
        )

    # Source
    ax.plot(
        source_xy[0] / 1000,
        source_xy[1] / 1000,
        "*",
        color="orange",
        markersize=15,
        markeredgecolor="black",
        markeredgewidth=0.5,
        zorder=10,
    )

    # Detections
    for dx, dy in detections:
        ax.plot(
            dx / 1000,
            dy / 1000,
            "o",
            markersize=10,
            markerfacecolor="none",
            markeredgecolor="red",
            markeredgewidth=2,
            zorder=9,
        )

    # Source–platform line
    if n > 0:
        ax.plot(
            [trajectory[-1, 0] / 1000, source_xy[0] / 1000],
            [trajectory[-1, 1] / 1000, source_xy[1] / 1000],
            "--",
            color="gray",
            alpha=0.5,
            linewidth=0.8,
        )

    ax.set_xlim(0, x_size / 1000)
    ax.set_ylim(0, y_size / 1000)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title("Top-Down View")
    ax.set_aspect("equal")


def render_section(
    ax,
    pl_grid: NDArray | None,
    ranges: NDArray | None,
    depths: NDArray | None,
    bathymetry: NDArray | None = None,
    source_depth: float = 500.0,
    receiver_depth: float = 100.0,
) -> None:
    """Range–depth section view with PL overlay and bathymetry.

    Parameters
    ----------
    ax
        Matplotlib axes.
    pl_grid
        PL field (Nr, Nz).
    ranges
        Range axis (m).
    depths
        Depth axis (m).
    bathymetry
        Seafloor depth at each range point (m).
    source_depth, receiver_depth
        Depths of source and receiver (m).
    """
    # Models without a range-depth field (spherical spreading) return an empty grid.
    if pl_grid is not None and ranges is not None and depths is not None and pl_grid.size:
        r_km = ranges / 1000

        # PL overlay
        vmin, vmax = 20, 120
        ax.pcolormesh(
            r_km,
            depths,
            pl_grid.T,
            cmap="viridis_r",
            vmin=vmin,
            vmax=vmax,
            shading="auto",
        )

        # Bathymetry fill
        if bathymetry is not None:
            ax.fill_between(
                r_km,
                bathymetry,
                depths[-1] * 1.05,
                color="saddlebrown",
                alpha=0.8,
            )

        # Source and receiver markers
        ax.plot(0, source_depth, "v", color="orange", markersize=10, zorder=10)
        ax.plot(r_km[-1], receiver_depth, "^", color="royalblue", markersize=10, zorder=10)

        ax.set_xlabel("Range (km)")
        ax.set_ylabel("Depth (m)")
        ax.set_ylim(depths[-1] * 1.05, 0)
        ax.set_title("Range–Depth Section (PL)")
    else:
        ax.set_title("Section View (no data)")


def render_ssp(
    ax,
    depths: NDArray,
    sound_speeds: NDArray,
) -> None:
    """Sound-speed profile panel.

    Parameters
    ----------
    ax
        Matplotlib axes.
    depths
        Depth values (m).
    sound_speeds
        Sound speed values (m/s).
    """
    ax.plot(sound_speeds, depths, "b-", linewidth=2)
    ax.invert_yaxis()
    ax.set_xlabel("Sound Speed (m/s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Sound Speed Profile")
    ax.grid(True, alpha=0.3)
