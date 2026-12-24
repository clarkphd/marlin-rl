#!/usr/bin/env python
"""Example: run a single propagation and plot the TL field.

This is the standalone-propagation path (no RL): load a config, build
the ocean, cut a vertical slice between two surface points, run the
configured propagation model, and plot transmission loss + the
sound-speed profile.

Usage
-----
    python examples/propagation_demo.py                          # minimal (spherical)
    python examples/propagation_demo.py examples/configs/munk_pyram.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from marlin.acoustics.factory import create_propagation
from marlin.config.loader import load_config
from marlin.ocean.factory import create_ocean


def main() -> None:
    config_path = (
        sys.argv[1] if len(sys.argv) > 1 else (Path(__file__).parent / "configs" / "minimal.json")
    )
    cfg = load_config(config_path)

    # Build ocean
    ocean = create_ocean(cfg.ocean)
    print(f"Ocean domain: {ocean.x_size / 1000:.0f} × {ocean.y_size / 1000:.0f} km")

    # Slice from the western edge to the eastern edge through the middle
    source_depth = float(cfg.source.position_m[2])
    receiver_depth = float(cfg.platform.position_m[2])
    mid_y = ocean.y_size / 2.0
    ocean_slice = ocean.get_slice(
        start_xy=(0.0, mid_y),
        end_xy=(ocean.x_size, mid_y),
        resolution=cfg.propagation.slice_resolution_m,
        source_depth=source_depth,
        receiver_depth=receiver_depth,
    )

    # Run the propagation model named in the config
    prop = create_propagation(cfg.propagation)
    result = prop.run(
        ocean_slice,
        frequency=cfg.source.frequency_hz,
        source_depth=source_depth,
        receiver_depth=receiver_depth,
    )

    print(f"Model: {result.model_name}")
    print(f"Frequency: {result.frequency} Hz")
    print(f"PL grid: {result.pl_grid.shape}  (ranges × depths)")
    print(f"PL at receiver: {result.pl_at_receiver:.1f} dB")
    print(f"Runtime: {result.runtime_s:.3f} s")

    # Plot TL field + SSP
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    im = ax.pcolormesh(
        result.ranges / 1000,
        result.depths,
        result.pl_grid.T,
        cmap="viridis_r",
        vmin=20,
        vmax=120,
        shading="auto",
    )
    ax.set_xlabel("Range (km)")
    ax.set_ylabel("Depth (m)")
    ax.set_ylim(result.depths[-1], 0)
    ax.set_title(f"Transmission Loss @ {cfg.source.frequency_hz} Hz")
    fig.colorbar(im, ax=ax, label="TL (dB)")

    ax = axes[1]
    ax.plot(ocean_slice.sound_speeds[0, :], ocean_slice.depths, "b-", linewidth=2)
    ax.invert_yaxis()
    ax.set_xlabel("Sound Speed (m/s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Sound Speed Profile (source end)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = Path("tl_demo.png")
    fig.savefig(out, dpi=150)
    print(f"Saved → {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
