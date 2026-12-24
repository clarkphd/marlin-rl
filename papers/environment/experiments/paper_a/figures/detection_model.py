"""The detection model, from propagation loss to detection probability.

Four panels follow the sonar equation on one range-depth section:

  pl_field       propagation loss (dB)
  snr_field      signal-to-noise ratio (dB) = source level - noise level - loss
  pd_sigmoid     detection probability, sigmoid model
  pd_threshold   detection probability, threshold model

The section is the ATL3 case of ``figures/case_propagation.py``: the
equatorial-Atlantic site (0 N, 10 W) the policies are trained at, at the
training runs' 15 Hz, so the pipeline is shown on an environment the paper
uses. The panels run to 70 km, so the convergence and shadow structure of
the deep sound channel is visible.

It feeds the detection-model figure of the paper. Each panel is saved as its
own file under ``detection_model/`` for LaTeX subfigures, and the fields are
written to ``detection_model/data.npz`` (``--cache-only`` writes this without
drawing).

Reads the CMEMS window about ATL3 (the 70 km section needs the wide window;
``fetch-cmems``) and the ATL3 GEBCO subset (``fetch-gebco-atl3``). Light: one
parabolic-equation solution, under a minute.

    python -m experiments.paper_a run fig-detection-model
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from ..style import (
    MARKER_SOURCE,
    PD_CMAP,
    PD_VMAX,
    PD_VMIN,
    PL_CMAP,
    PL_LABEL,
    PL_TICKS,
    PL_VMAX,
    PL_VMIN,
    SNR_CMAP,
    SNR_VMAX,
    SNR_VMIN,
    apply_style,
    depth_axis_km,
    save_panel,
    sensible_colorbar_ticks,
)
from .case_propagation import ATL3, atl3_slice, run_pl

GROUP = "detection_model"

# -- Sonar equation parameters -----------------------------------------
# The ATL3 case of figures/case_propagation.py: CMEMS sound speed, GEBCO
# bathymetry and database sediment at 0 N, 10 W, at the training runs'
# 15 Hz.  Source level and noise level are the values used throughout the
# paper.  Ocean parameters are not repeated here — they come from the
# shared builder, so this figure cannot drift from the propagation-cases
# figure.
SOURCE_LEVEL = 190.0
NOISE_LEVEL = 90.0
SOURCE_DEPTH = 500.0  # the source depth of the search task
RECEIVER_DEPTH = 500.0  # near the 770 m sound-channel axis
# 70 km, the extent of the propagation-case figure, so the two are read
# together.  Needs the wide CMEMS window.
MAX_RANGE = 70_000.0
NR = 401

THRESHOLD_DB = 10.0  # the operating point of the search experiment
# The sigmoid panel uses the same operating point, so (c) and (d) differ only
# in the detection model.
SIGMOID_THRESHOLD = THRESHOLD_DB
SIGMOID_SLOPE = 1.0


def _compute_fields():
    """Compute the loss, signal-to-noise and detection-probability fields on
    the ATL3 ocean. Returns dict of arrays."""
    sl, _depths, _ss, bathy, bathy_ranges, _band, meta = atl3_slice(
        max_range=MAX_RANGE,
        n_range=NR,
        source_depth=SOURCE_DEPTH,
        receiver_depth=RECEIVER_DEPTH,
    )
    # The water column the policies were trained on: the median of the 179
    # training profiles (paths.PROFILE_POOL) at every range, over the real
    # GEBCO seabed of the section.
    pool = np.load(paths.require(paths.PROFILE_POOL, "It ships with the repository under experiments/paper_a/inputs/."))
    sl.sound_speeds = np.broadcast_to(
        np.interp(sl.depths, pool["depths"], pool["median"]), sl.sound_speeds.shape
    ).copy()
    result = run_pl(sl, ATL3["freq"], SOURCE_DEPTH, RECEIVER_DEPTH, MAX_RANGE, meta["max_depth"])

    pl_grid = result.pl_grid
    snr_grid = SOURCE_LEVEL - NOISE_LEVEL - pl_grid
    pd_sigmoid = 1.0 / (1.0 + np.exp(-SIGMOID_SLOPE * (snr_grid - SIGMOID_THRESHOLD)))
    pd_threshold = (snr_grid > THRESHOLD_DB).astype(float)

    rr_km, zz_d = np.meshgrid(result.ranges / 1000, result.depths, indexing="ij")

    if not np.isfinite(pl_grid).any():
        raise RuntimeError("pyRAM returned an all-NaN field for the ATL3 case")

    print(
        f"    {result.runtime_s:.1f} s, seabed "
        f"{bathy.min():.0f}-{bathy.max():.0f} m, "
        f"sediment {meta['sediment']}"
    )
    print(
        f"    PL {np.nanmin(pl_grid):.0f}-{np.nanmax(pl_grid):.0f} dB, "
        f"SNR {np.nanmin(snr_grid):.0f}-{np.nanmax(snr_grid):.0f} dB"
    )
    detect_frac = float(np.nanmean(pd_threshold))
    print(f"    threshold detector marks {100 * detect_frac:.1f}% of the field detectable")

    return dict(
        pl=pl_grid,
        snr=snr_grid,
        pd_sig=pd_sigmoid,
        pd_thr=pd_threshold,
        rr=rr_km,
        zz=zz_d,
        ranges_km=result.ranges / 1000,
        depths=result.depths,
        bathy=bathy,
        bathy_ranges_km=bathy_ranges / 1000,
        max_depth=meta["max_depth"],
        frequency=ATL3["freq"],
        sediment=meta["sediment"],
    )


def _seabed_fill(ax, f):
    """Fill below the GEBCO seabed, opaque and hatched as elsewhere."""
    ax.fill_between(
        f["bathy_ranges_km"],
        f["bathy"],
        f["max_depth"] * 1.06,
        facecolor="#8D6E63",
        edgecolor="black",
        hatch="////",
        linewidth=0.4,
        zorder=3,
    )


# Identical map extent in every panel (inches); the margins hold only the
# labels a panel carries, so the 2x2 has no empty gutters.  The two columns
# (3.63 in and 3.23 in) sum to 6.86 in, the text width less the \hfil gap.
_MAP_W_IN, _MAP_H_IN = 2.45, 1.95
_LEFT_IN = {True: 0.50, False: 0.10}  # room for "Depth (km)" + ticks, or none
_BOTTOM_IN = {True: 0.40, False: 0.06}  # room for "Range (km)" + ticks, or none
_TOP_IN, _CBAR_GAP_IN, _CBAR_W_IN, _RIGHT_IN = 0.08, 0.08, 0.12, 0.48


def _field_panel(
    f: dict, field, cmap, vmin, vmax, cbar_label, *, xlabel: bool = True, ylabel: bool = True
):
    apply_style()
    left, bottom = _LEFT_IN[ylabel], _BOTTOM_IN[xlabel]
    fw = left + _MAP_W_IN + _CBAR_GAP_IN + _CBAR_W_IN + _RIGHT_IN
    fh = bottom + _MAP_H_IN + _TOP_IN
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([left / fw, bottom / fh, _MAP_W_IN / fw, _MAP_H_IN / fh])
    cax = fig.add_axes(
        [(left + _MAP_W_IN + _CBAR_GAP_IN) / fw, bottom / fh, _CBAR_W_IN / fw, _MAP_H_IN / fh]
    )
    im = ax.pcolormesh(
        f["rr"],
        f["zz"],
        field,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="auto",
        rasterized=True,
    )
    _seabed_fill(ax, f)
    ax.set_ylim(f["max_depth"] * 1.06, 0)
    ax.set_xlim(0.0, float(np.max(f["rr"])))  # the section starts at the source
    # Labels shared across the 2x2: left column carries depth, bottom row range.
    depth_axis_km(ax, "Depth (km)" if ylabel else None)
    if not ylabel:
        ax.tick_params(labelleft=False)
    if xlabel:
        ax.set_xlabel("Range (km)")
    else:
        ax.tick_params(labelbottom=False)
    ax.scatter(0, SOURCE_DEPTH, **MARKER_SOURCE, clip_on=False)  # sits on the range axis
    cbar = fig.colorbar(im, cax=cax, label=cbar_label)
    return fig, cbar


def plot_pl_field(f: dict) -> plt.Figure:
    """Propagation loss field."""
    fig, cbar = _field_panel(f, f["pl"], PL_CMAP, PL_VMIN, PL_VMAX, PL_LABEL, xlabel=False)
    sensible_colorbar_ticks(cbar, ticks=PL_TICKS, decimals=0)
    return fig


def plot_snr_field(f: dict) -> plt.Figure:
    """Signal-to-noise ratio (source level - noise level - propagation loss)."""
    snr_clip = np.clip(f["snr"], -20, 40)
    fig, cbar = _field_panel(
        f, snr_clip, SNR_CMAP, SNR_VMIN, SNR_VMAX, "SNR (dB)", xlabel=False, ylabel=False
    )
    sensible_colorbar_ticks(cbar)
    return fig


def plot_pd_sigmoid(f: dict) -> plt.Figure:
    """Detection probability P_d (sigmoid model)."""
    fig, cbar = _field_panel(f, f["pd_sig"], PD_CMAP, PD_VMIN, PD_VMAX, r"$P_{\mathrm{d}}$")
    sensible_colorbar_ticks(cbar, ticks=[0.0, 0.5, 1.0], labels=["0", "0.5", "1"])
    return fig


def plot_pd_threshold(f: dict) -> plt.Figure:
    """Detection probability P_d (threshold model)."""
    from matplotlib.colors import ListedColormap

    apply_style()
    # Use start/end colours from PD_CMAP for visual consistency
    _pd_ref = plt.get_cmap(PD_CMAP)
    binary_cmap = ListedColormap([_pd_ref(0.0), _pd_ref(1.0)])
    fig, cbar = _field_panel(f, f["pd_thr"], binary_cmap, PD_VMIN, PD_VMAX, r"$P_{\mathrm{d}}$", ylabel=False)
    sensible_colorbar_ticks(cbar, ticks=[0.25, 0.75], labels=["0", "1"])
    return fig


def cache_data_to_npz(npz_path):
    """Compute the fields, write them to ``npz_path`` and return them."""
    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    print("  Computing PL field via PyRAM on the ATL3 ocean ...")
    f = _compute_fields()
    np.savez(
        npz_path,
        pl=f["pl"],
        snr=f["snr"],
        pd_sig=f["pd_sig"],
        pd_thr=f["pd_thr"],
        ranges_km=f["ranges_km"],
        depths=f["depths"],
        source_depth=SOURCE_DEPTH,
        source_level=SOURCE_LEVEL,
        noise_level=NOISE_LEVEL,
        frequency=f["frequency"],
        sigmoid_slope=SIGMOID_SLOPE,
        sigmoid_threshold=SIGMOID_THRESHOLD,
        threshold_db=THRESHOLD_DB,
        bathymetry=f["bathy"],
        bathy_ranges_km=f["bathy_ranges_km"],
    )
    print(f"  Cached -> {npz_path}")
    return f


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-detection-model",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="compute the fields and write the NPZ file without drawing the panels",
    )
    args = parser.parse_args(argv)

    f = cache_data_to_npz(paths.output_dir(GROUP) / "data.npz")

    if args.cache_only:
        return

    panels = [
        ("pl_field", plot_pl_field),
        ("snr_field", plot_snr_field),
        ("pd_sigmoid", plot_pd_sigmoid),
        ("pd_threshold", plot_pd_threshold),
    ]
    for name, fn in panels:
        print(f"  Generating {name} ...")
        fig = fn(f)
        save_panel(fig, GROUP, name)
        plt.close(fig)
    print("Done - 4 panels + NPZ cache.")


if __name__ == "__main__":
    main()
