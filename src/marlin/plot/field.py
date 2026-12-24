"""A propagation loss field over range and depth."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from marlin.ocean.base import Section
from marlin.propagation.base import Field


def plot_field(field: Field, section: Section, out: str | Path) -> Path:
    """Draw the loss, the seabed and the sound speed profile at the source."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.layout_engine import ConstrainedLayoutEngine

    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(8.0, 3.4),
        sharey=True,
        width_ratios=(1, 4),
        layout=ConstrainedLayoutEngine(wspace=0.06),
    )
    floor = float(np.max(section.water_depth))
    wet = section.depths <= section.water_depth[0]
    left.plot(section.sound_speed[0, wet], section.depths[wet], color="black", lw=1.2)
    left.set(xlabel="Sound speed (m/s)", ylabel="Depth (m)")

    in_water = field.depths <= floor
    loss = np.ma.masked_invalid(field.loss_db[:, in_water].T)
    # The scale covers the loss beyond 1 km, where most of the section lies.
    far = loss[:, field.ranges >= min(1000.0, field.ranges[-1] / 2)]
    low, high = np.percentile(far.compressed(), [1, 95])
    mesh = right.pcolormesh(
        field.ranges / 1e3, field.depths[in_water], loss,
        cmap="viridis_r", vmin=low, vmax=high, shading="nearest", rasterized=True,
    )  # fmt: skip
    seabed = section.water_depth
    right.fill_between(section.ranges / 1e3, seabed, floor * 1.05, color="#8c7a6b", lw=0)
    right.plot(0.0, field.source_depth_m, "*", color="#d1005d", ms=12, clip_on=False, zorder=5)
    right.set(
        xlabel="Range (km)",
        title=f"{field.model}, {field.frequency_hz:g} Hz, source at {field.source_depth_m:g} m",
        xlim=(0.0, float(field.ranges[-1]) / 1e3),
        ylim=(floor * 1.05, 0.0),
    )
    left.margins(x=0.12)
    figure.colorbar(mesh, ax=right, label="Propagation loss (dB re 1 m)", extend="both")
    figure.savefig(out, dpi=200)
    plt.close(figure)
    return Path(out)
