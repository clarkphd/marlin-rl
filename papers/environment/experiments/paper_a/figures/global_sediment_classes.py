"""Global map of the sediment groups behind the library's geoacoustic lookup.

Draws the full five-arc-minute grid of the Bottom Sediment Type database
v2.0 (``src/marlin/data/assets/bst2_5min.npz``, the 23 sediment categories of
the High-Frequency Environmental Acoustics model, 180W-180E with classes from
50S to 75N, New Zealand waters included) as a world map coloured by six broad
groups, from rock and gravel to clay. The map is NOT drawn from
``stitched_data.npy``, which stops at 170W and 170E and so leaves the strip
around New Zealand without data. Each category is
mapped to its group colour, so the map and the single legend match exactly.
Ocean cells with no sediment class are mid-grey and land is light grey; the
legend names both. A filled star, the source marker of every figure, marks
the ATL3 site (0 N, 10 W) used by the later figures.

It feeds the sediment-map figure of the paper and writes
``global_sediment_classes.pdf/.png`` at the top of the output directory,
with the grid, the group table and the site coordinates in
``sediment_classes_data.npz`` beside it (``--cache-only`` writes only that
file). The coastlines come from cartopy's Natural Earth data, which cartopy
downloads on first use.

Reads no file outside the library. Light: seconds.

    python -m experiments.paper_a run fig-global-sediment-classes
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from marlin.ocean.sediment import _SEDIMENT_TABLE

from .. import paths
from ..style import MARKER_SOURCE, MARKER_SOURCE_PLOT, TEXT_WIDTH_IN, apply_style, save_fig

# ── Sediment groups ──────────────────────────────────────────────────────────
# Each of the 23 sediment categories is mapped to one of six broad groups.
# Group colours are chosen so (a) no two groups share a hue, (b) no group
# overlaps the source-marker magenta, and (c) the order is perceptually
# continuous from rock (warm/dark) to clay (cool/light).
_GROUPS = [
    # (label, HFEVA categories lo-hi, colour) — categories 1-23 of the handbook table
    ("Rock / gravel", (1, 3), "#8C6D4F"),
    ("Sandy gravel / coarse sand", (4, 7), "#E8B15A"),
    ("Sand", (8, 13), "#F2E7A3"),
    ("Silty sand / silt", (14, 17), "#A7C9A4"),
    ("Silt / clayey silt", (18, 21), "#6EA0BE"),
    ("Clay", (22, 23), "#2F4E7A"),
]

_NO_DATA_COLOUR = (0.65, 0.65, 0.68, 1.0)  # mid-grey, one step darker than land
_LAND_COLOUR = "#E6E6E6"  # light grey — clearly lighter than no-data

# Layout (inches).  The map fills the text width less the room for the
# latitude labels; its height follows from the projection's aspect ratio, and
# the legend sits in two rows below the longitude labels.
_LEFT_IN, _RIGHT_IN, _TOP_IN = 0.30, 0.08, 0.04
_LON_LABELS_IN = 0.20  # longitude labels below the map
_LEGEND_IN = 0.42  # two legend rows at 8 pt


# The full BST v2.0 five-arc-minute grid: row 0 at 90S, column 0 at 180W,
# 12 cells per degree. 888 = no tile (south of 50S, north of 75N), 999 = land,
# 0 = no class inside a tile.
_FULL_GRID = paths.SEDIMENT / "bst2_5min.npz"


def load_full_grid():
    """Return (grid, lats, lons) of the full BST v2.0 five-arc-minute grid."""
    if not _FULL_GRID.exists():
        raise RuntimeError(
            f"{_FULL_GRID} not found. The sediment map is drawn from the full BST v2.0 "
            "grid, which covers 180W-180E; it must not fall back to stitched_data.npy."
        )
    grid = np.load(_FULL_GRID)["grid"].astype(np.int32)
    nlat, nlon = grid.shape
    assert (nlat, nlon) == (2161, 4321), grid.shape
    return grid, np.linspace(-90, 90, nlat), np.linspace(-180, 180, nlon)


# ── Build figure ─────────────────────────────────────────────────────────────


def plot_global_sediment(
    study_lat: float = 0.0,
    study_lon: float = -10.0,
) -> plt.Figure:
    """Render the global sediment-group map with study-site marker."""
    grid, lats, lons = load_full_grid()  # (nlat, nlon) int32

    # Build an RGBA image by group, so the map colours match the legend 1:1.
    nlat, nlon = grid.shape
    rgba = np.zeros((nlat, nlon, 4), dtype=np.float32)
    rgba[...] = _NO_DATA_COLOUR  # default: no-data grey

    for _label, (lo, hi), colour in _GROUPS:
        rgb = np.array(plt.matplotlib.colors.to_rgba(colour))
        mask = (grid >= lo) & (grid <= hi)
        rgba[mask] = rgb

    # Cells of the database that carry no sediment class.
    n_types = len(_SEDIMENT_TABLE)
    no_data_mask = (grid < 1) | (grid > n_types)  # 0 (seams), 888 and 999 carry no class

    apply_style()

    # Use Cartopy for the land overlay so "no sediment data on land" is
    # rendered as proper land rather than as a spurious sediment group.
    # Fall back to a plain axes if Cartopy isn't available.
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter

        # EqualEarth is an equal-area projection (Šavrič et al. 2018) —
        # correct choice for a global sediment map that is compared
        # visually (Crameri et al. 2020).
        proj = ccrs.EqualEarth(central_longitude=0.0)
        aspect = (proj.x_limits[1] - proj.x_limits[0]) / (
            proj.y_limits[1] - proj.y_limits[0]
        )  # 2.05 for Equal Earth
        map_w = TEXT_WIDTH_IN - _LEFT_IN - _RIGHT_IN
        map_h = map_w / aspect
        fig_h = _TOP_IN + map_h + _LON_LABELS_IN + _LEGEND_IN
        fig = plt.figure(figsize=(TEXT_WIDTH_IN, fig_h))
        ax = fig.add_axes(
            [
                _LEFT_IN / TEXT_WIDTH_IN,
                (_LEGEND_IN + _LON_LABELS_IN) / fig_h,
                map_w / TEXT_WIDTH_IN,
                map_h / fig_h,
            ],
            projection=proj,
        )

        # Render strategy, pixel-accurate (no contourf interpolation
        # artefacts — those previously bled hatching onto valid cells):
        #
        # Step 1: OCEAN baseline fill in mid-grey covers every ocean
        # region, including the latitudes for which the database holds
        # no class (south of 50S and north of 75N).
        # Step 2: imshow overlays the sediment-group colours on every
        # database cell that has a valid sediment index, leaving the
        # 999 sentinel (no data) RGBA as the mid-grey baseline.
        # Step 3: LAND overlay covers continents in lighter grey so the
        # "ocean with no data" vs "land" distinction is a single-colour
        # comparison, not a hatched overlay.
        ax.add_feature(
            cfeature.OCEAN,
            facecolor=_NO_DATA_COLOUR,
            edgecolor="none",
            zorder=1,
        )

        # Rebuild the imshow RGBA so no-data cells are fully transparent
        # — the OCEAN baseline shows through. This avoids ever drawing
        # anything over a valid-data cell.
        rgba_overlay = rgba.copy()
        rgba_overlay[no_data_mask, 3] = 0.0
        ax.imshow(
            rgba_overlay,
            origin="lower",
            extent=[lons[0], lons[-1], lats[0], lats[-1]],
            transform=ccrs.PlateCarree(),
            interpolation="nearest",
            zorder=2,
        )

        # Step 3: land overlay on top of everything.
        ax.add_feature(
            cfeature.LAND,
            facecolor=_LAND_COLOUR,
            edgecolor="none",
            zorder=3,
        )
        ax.add_feature(
            cfeature.COASTLINE,
            linewidth=0.3,
            edgecolor="black",
            zorder=4,
        )
        ax.set_global()
        # Longitude labels along the bottom from the gridliner; the latitude
        # labels are placed by hand at the lon = -180 boundary crossings,
        # because the gridliner assigns the 60 deg crossings of this curved
        # boundary to the top and bottom sides and drops or duplicates them.
        gl = ax.gridlines(
            draw_labels={"bottom": "x"},
            linewidth=0.3,
            alpha=0.45,
            color="0.4",
            zorder=5,
            xlocs=np.arange(-180, 181, 60),
            ylocs=np.arange(-60, 61, 30),
        )
        gl.xlabel_style = {"size": 8}
        for lat in range(-60, 61, 30):
            x, y = proj.transform_point(-180.0, float(lat), ccrs.PlateCarree())
            lab = "0°" if lat == 0 else f"{abs(lat)}°{'N' if lat > 0 else 'S'}"
            ax.annotate(
                lab,
                (x, y),
                xytext=(-4, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=8,
                annotation_clip=False,
            )
        gl.xformatter = LongitudeFormatter(direction_label=True)
        gl.yformatter = LatitudeFormatter(direction_label=True)
        used_cartopy = True
    except Exception as exc:  # pragma: no cover — dev fallback only
        print(f"  (cartopy unavailable: {exc}); falling back to plain axes.")
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN * 0.52))
        ax.imshow(
            rgba,
            origin="lower",
            extent=[lons[0], lons[-1], lats[0], lats[-1]],
            aspect="auto",
            interpolation="nearest",
        )
        if no_data_mask.any():
            hatch_overlay = np.zeros((nlat, nlon, 4), dtype=np.float32)
            hatch_overlay[no_data_mask] = (0.25, 0.25, 0.25, 0.25)
            ax.imshow(
                hatch_overlay,
                origin="lower",
                extent=[lons[0], lons[-1], lats[0], lats[-1]],
                aspect="auto",
                interpolation="nearest",
            )
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.tick_params(labelsize=8)
        ax.grid(True, linewidth=0.3, alpha=0.35, color="white")
        ax.set_xlim(lons[0], lons[-1])
        ax.set_ylim(lats[0], lats[-1])
        used_cartopy = False

    # Study-site marker: the source star of every figure (style.MARKER_SOURCE).
    try:
        import cartopy.crs as ccrs

        marker_transform = {"transform": ccrs.PlateCarree()} if used_cartopy else {}
    except Exception:
        marker_transform = {}
    # All nine test sites of the paper, named and marked by water-depth class,
    # so the reader sees which seabed each test meets (ATL3 keeps the star).
    from ..sites import SITES

    class_style = {
        "shallow": dict(color="#e69f00", marker="o"),
        "shelf": dict(color="#56b4e9", marker="s"),
        "deep": dict(color="white", marker="^"),
    }
    label_offset = {  # points from the marker: dx, dy, horizontal alignment
        "north_sea": (5, 5, "left"), "celtic_sea": (-3, -8, "center"), "grand_banks": (-6, 0, "right"),
        "yellow_sea": (6, 2, "left"), "persian_gulf": (6, -3, "left"), "nw_australia": (6, -3, "left"),
        "atl3": (7, -3, "left"), "ne_pacific": (6, 0, "left"), "indian_ocean": (6, -2, "left"),
    }
    short = {"north_sea": "S. North Sea", "nw_australia": "NW Australia",
             "indian_ocean": "C. Indian Ocean", "ne_pacific": "NE Pacific"}
    for name, slug, lat, lon, cls in SITES:
        if slug != "atl3":
            st = class_style[cls]
            ax.scatter(lon, lat, marker=st["marker"], s=30, facecolor=st["color"], edgecolor="black",
                       linewidths=0.6, zorder=6, **marker_transform)
        dx, dy, ha = label_offset[slug]
        ax.annotate(short.get(slug, name), xy=(lon, lat), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=7, zorder=7,
                    xycoords=(marker_transform["transform"]._as_mpl_transform(ax) if marker_transform else "data"),
                    bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.6))
    ax.scatter(study_lon, study_lat, **MARKER_SOURCE, **marker_transform)

    # Single consolidated legend: six groups + no-data + land + study site.
    handles = [
        mpatches.Patch(facecolor=col, edgecolor="black", linewidth=0.3, label=lab)
        for lab, _, col in _GROUPS
    ]
    handles.append(
        mpatches.Patch(
            facecolor=_NO_DATA_COLOUR, edgecolor="black", linewidth=0.3, label="No sediment data"
        )
    )
    handles.append(
        mpatches.Patch(facecolor=_LAND_COLOUR, edgecolor="black", linewidth=0.3, label="Land")
    )
    handles.append(plt.Line2D([0], [0], **MARKER_SOURCE_PLOT, label="ATL3, training site"))
    for lbl, col, mk in (("Shallow-water site", "#e69f00", "o"), ("Shelf site", "#56b4e9", "s"),
                         ("Deep-water site", "white", "^")):
        handles.append(plt.Line2D([0], [0], marker=mk, ms=5, mfc=col, mec="black", ls="none", label=lbl))
    # Two legend rows under the longitude labels, across the map's width; the
    # caption names the sediment groups, so the legend carries no title.
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=5,
        fontsize=8,
        frameon=False,
        columnspacing=1.4,
        handlelength=1.4,
        handletextpad=0.6,
        borderpad=0.2,
        borderaxespad=0.1,
    )
    return fig


def cache_data_to_npz(npz_path, study_lat=0.0, study_lon=-10.0):
    """Write the sediment grid, the group table and the site coordinates to ``npz_path``."""
    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    grid, lats, lons = load_full_grid()
    np.savez(
        npz_path,
        grid=grid,
        lats=lats,
        lons=lons,
        study_lat=study_lat,
        study_lon=study_lon,
        groups=np.array([(lab, lo, hi, col) for lab, (lo, hi), col in _GROUPS], dtype=object),
    )
    print(f"  Cached -> {npz_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-global-sediment-classes",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="write sediment_classes_data.npz without drawing the map",
    )
    args = parser.parse_args(argv)

    cache_data_to_npz(paths.OUTPUT / "sediment_classes_data.npz")
    if args.cache_only:
        return
    apply_style()
    print("Generating global sediment-group figure...")
    fig = plot_global_sediment()
    save_fig(fig, "global_sediment_classes")
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
