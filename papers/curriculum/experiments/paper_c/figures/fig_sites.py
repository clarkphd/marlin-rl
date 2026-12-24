"""The site set: world map with the nine sites by class and role, bathymetry insets, and per-site profile ensembles."""

from __future__ import annotations

import json
import math

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib import patheffects
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
import sites
from style import CLASS_COLORS, CLASS_LABEL, INK, MUTED, TEXT_WIDTH_IN, apply_style, save, save_panels

ORDER = ["north_sea", "yellow_sea", "persian_gulf", "celtic_sea", "grand_banks", "nw_australia", "atl3", "ne_pacific", "indian_ocean"]
# the site names of the manuscript (20 Nov 2026: NE Pacific, Indian Ocean and North Sea, as in the text and every other figure)
NAMES = {"north_sea": "North Sea", "yellow_sea": "Yellow Sea", "persian_gulf": "Persian Gulf", "celtic_sea": "Celtic Sea",
         "grand_banks": "Grand Banks", "nw_australia": "North-west Australia", "atl3": "ATL3", "ne_pacific": "NE Pacific",
         "indian_ocean": "Indian Ocean"}
TRAIN = {"atl3", "ne_pacific", "celtic_sea", "nw_australia"}
LAND = "#d9d9d9"


def centre(slug):
    r = sites.SITES[slug]["region"]
    return 0.5 * (r["lat_min"] + r["lat_max"]), 0.5 * (r["lon_min"] + r["lon_max"])


def _ink_on(rgba) -> str:
    """Black or white, whichever reads better on the colour (relative luminance)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    return "black" if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] > 0.25 else "white"


def site_map() -> None:
    """Designed at the printed width (figure*, natural size): 8 pt text, 7 pt colour-bar ticks.

    The class and role legend sits beside the map, outside it; the depth colour bar sits beside the insets it describes;
    the scale bar and its label are drawn in black or white, whichever contrasts with the inset's median depth colour.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    apply_style()
    plt.rcParams["axes.grid"] = False
    W, H = TEXT_WIDTH_IN, 6.0
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):  # inches -> figure fraction
        return [x / W, y / H, w / W, h / H]

    map_w = 5.55
    map_h = map_w / 1.97  # Robinson, global
    map_top = H - 0.10
    ax = fig.add_axes(rect(0.04, map_top - map_h, map_w, map_h), projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eef3f6", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=1)
    ax.coastlines(lw=0.4, color="0.45", zorder=2)
    letters = "abcdefghi"
    offsets = {"north_sea": (8, -1), "celtic_sea": (-9, 1), "yellow_sea": (0, -8), "persian_gulf": (8, -6), "grand_banks": (8, 1),
               "nw_australia": (8, -2), "atl3": (8, -2), "ne_pacific": (8, -2), "indian_ocean": (8, -2)}
    ha = {"celtic_sea": "right", "yellow_sea": "center"}
    va = {"yellow_sea": "top"}
    halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    for k, slug in enumerate(ORDER):
        lat, lon = centre(slug)
        cls = sites.SITES[slug]["site_class"]
        filled = slug in TRAIN
        ax.plot(lon, lat, marker="o", ms=7, mfc=CLASS_COLORS[cls] if filled else "white", mec=CLASS_COLORS[cls], mew=1.6,
                transform=ccrs.PlateCarree(), zorder=4, ls="none")
        dx, dy = offsets[slug]
        ax.annotate(f"({letters[k]})", xy=(lon, lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax), xytext=(dx, dy),
                    textcoords="offset points", ha=ha.get(slug, "left"), va=va.get(slug, "center"), fontsize=8, zorder=5, color=INK,
                    path_effects=halo)
    handles = [Line2D([], [], marker="o", ls="none", mfc=CLASS_COLORS[c], mec=CLASS_COLORS[c], ms=7, label=CLASS_LABEL[c]) for c in ("deep", "shelf", "shallow")]
    handles += [Line2D([], [], marker="o", ls="none", mfc=INK, mec=INK, ms=7, label="Training site"),
                Line2D([], [], marker="o", ls="none", mfc="white", mec=INK, mew=1.6, ms=7, label="Held-out site")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=((0.04 + map_w + 0.12) / W, (map_top - map_h / 2) / H),
               fontsize=8, frameon=False, handletextpad=0.4, labelspacing=0.7)
    # bathymetry insets, 5 + 4, one log depth scale
    norm = LogNorm(vmin=10.0, vmax=6000.0)
    cmap = plt.get_cmap("Blues")
    side, gap, title_h = 1.07, 0.20, 0.36
    x_first = 0.10
    row_y = [0.08 + side + title_h + 0.06, 0.08]
    positions = [(x_first + i * (side + gap), row_y[0]) for i in range(5)] + [(x_first + (side + gap) * 0.5 + i * (side + gap), row_y[1]) for i in range(4)]
    im = None
    for k, slug in enumerate(ORDER):
        s = sites.SITES[slug]
        r = s["region"]
        ds = xr.open_dataset(s["gebco_subset"])
        lat_var = "lat" if "lat" in ds else "latitude"
        lon_var = "lon" if "lon" in ds else "longitude"
        depth = np.maximum(-np.asarray(ds["elevation"].values, dtype=float), 0.0)
        depth = np.ma.masked_less_equal(depth, 0.0)
        x0, y0 = positions[k]
        axi = fig.add_axes(rect(x0, y0, side, side))
        im = axi.pcolormesh(ds[lon_var].values, ds[lat_var].values, np.clip(depth, 10.0, 6000.0), cmap="Blues", norm=norm, shading="auto", rasterized=True)
        axi.set_facecolor(LAND)
        lat, lon = centre(slug)
        cls = s["site_class"]
        axi.plot([r["lon_min"], r["lon_max"], r["lon_max"], r["lon_min"], r["lon_min"]],
                 [r["lat_min"], r["lat_min"], r["lat_max"], r["lat_max"], r["lat_min"]], color=CLASS_COLORS[cls], lw=1.4)
        ink = _ink_on(cmap(norm(float(np.ma.median(np.clip(depth, 10.0, 6000.0))))))
        deg = 20_000.0 / (111_320.0 * math.cos(math.radians(lat)))
        xb, yb = r["lon_min"] + 0.02 * (r["lon_max"] - r["lon_min"]) + 0.01, r["lat_min"] + 0.03
        axi.plot([xb, xb + deg], [yb, yb], color=ink, lw=1.6)
        axi.text(xb + deg / 2, yb + 0.02, "20 km", ha="center", va="bottom", fontsize=8, color=ink)
        m = 0.05
        axi.set_xlim(r["lon_min"] - m, r["lon_max"] + m)
        axi.set_ylim(r["lat_min"] - m, r["lat_max"] + m)
        axi.set_aspect(1.0 / math.cos(math.radians(lat)))
        axi.set_xticks([]); axi.set_yticks([])
        rep = json.loads((sites.CACHE / f"{slug}_site_report.json").read_text())
        sb = rep["seabed"]
        role = "T" if slug in TRAIN else "H"
        axi.set_title(f"({letters[k]}) {NAMES[slug]}\n{sb['min_depth_m']:.0f}–{sb['max_depth_m']:.0f} m, {role}", fontsize=8, pad=3, color=INK)
    cb_x = x_first + 5 * side + 4 * gap + 0.16
    cax = fig.add_axes(rect(cb_x, row_y[1] + 0.1, 0.12, row_y[0] + side - row_y[1] - 0.2))
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Seabed depth (m)", fontsize=8)
    cb.set_ticks([10, 100, 1000, 5000]); cb.set_ticklabels(["10", "100", "1000", "5000"]); cb.ax.tick_params(labelsize=7)
    cb.ax.minorticks_off()
    save(fig, "site_map")
    plt.close(fig)


def _labelled(*axes) -> list:
    """Axes with their visible axis labels, for save_panels: matplotlib's Axes.get_tightbbox counts an axis label only at
    its centre (a layout-only box), so a label longer than its axes would be cropped from the panel file."""
    out = []
    for a in axes:
        out.append(a)
        out += [lab for lab in (a.xaxis.label, a.yaxis.label) if lab.get_visible() and lab.get_text().strip()]
    return out


def _grid_spans(fig, grid) -> list:
    """For a grid of panels (rows of artist lists): per panel, a rectangle spanning its column's width over all the rows and
    its row's height over all the columns. It is never drawn (not added to the figure); given to save_panels with its panel,
    it makes every panel file of a column equally wide and every panel file of a row equally tall, so that in LaTeX, where
    the subfigures of a row are spread by \\hfill and a [t] subfigure aligns the bottom edge of its image, the columns line
    up from row to row and the panels of a row stand level, exactly as in the figure (the first column's depth labels
    differ in width between the rows, and the bottom row's one x label hangs under its middle panel alone)."""
    from matplotlib.axes._base import _AxesBase
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    boxes = [[Bbox.union([a.get_tightbbox(r) if isinstance(a, _AxesBase) else a.get_window_extent(r) for a in arts])
              .transformed(to_fig) for arts in row] for row in grid]
    cols = [(min(row[c].x0 for row in boxes), max(row[c].x1 for row in boxes)) for c in range(len(boxes[0]))]
    rows = [(min(b.y0 for b in row), max(b.y1 for b in row)) for row in boxes]
    return [[Rectangle((cols[c][0], rows[i][0]), cols[c][1] - cols[c][0], rows[i][1] - rows[i][0], transform=fig.transFigure,
                       fill=False, lw=0) for c in range(len(row))] for i, row in enumerate(boxes)]


def site_ensembles() -> None:
    """Designed at the printed width (figure*, natural size): 8 pt text, 7 pt ticks.

    Layout (5 Nov 2026 audit): one row per regime (shallow, shelf, deep). The three sites of a row share one depth axis
    whose range is the largest of their own ranges, so nothing is cut: each site's profiles are still drawn to its own
    depth (10 m below its deepest seabed for a shallow site, 20 m for a shelf site, 1500 m for a deep site), and in the
    shelf row the Grand Banks profiles end at 90 m on the row's 161 m axis. Depth numbers and label on the first column
    only; the sound-speed axes stay per panel (the sites' ranges differ), with one axis label. The pooled spread is the
    second title line and the median seabed is named in the legend, so no text sits in the data area.

    Subfigures: the titles no longer start with the panel letter; each panel is also saved on its own by
    style.save_panels (site_ensembles_a to _i, in the order of the sites, and the key as site_ensembles_legend), for
    LaTeX subfigures whose sub-captions carry the letters. The panels are saved with a 1 pt margin (with 2 pt the
    bottom row was 7.15 in wide), each as wide as its column and as tall as its row, so that the columns line up
    from row to row and (h), which alone carries the bottom row's x label, stands level with (g) and (i). The layout
    is unchanged.
    """
    apply_style()
    fig, axes = plt.subplots(3, 3, figsize=(TEXT_WIDTH_IN, 6.3), sharey="row", layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, hspace=0.03, wspace=0.025)
    row_zmax: dict[int, float] = {}
    for k, slug in enumerate(ORDER):
        ax = axes.flat[k]
        s = sites.SITES[slug]; cls = s["site_class"]; col = CLASS_COLORS[cls]
        tr = np.load(s["pool_train"]); ev = np.load(s["pool_eval"])
        z = tr["depths"]
        rep = json.loads((sites.CACHE / f"{slug}_site_report.json").read_text())
        zmax = {"deep": 1500.0, "shelf": float(rep["seabed"]["max_depth_m"]) + 20.0, "shallow": float(rep["seabed"]["max_depth_m"]) + 10.0}[cls]
        row_zmax[k // 3] = max(row_zmax.get(k // 3, 0.0), zmax)
        m = z <= zmax
        for prof in tr["profiles"]:
            ax.plot(prof[m], z[m], color="0.75", lw=0.35, alpha=0.6, zorder=1)
        for prof in ev["profiles"]:
            ax.plot(prof[m], z[m], color=col, lw=0.4, alpha=0.55, zorder=2)
        ax.plot(tr["median"][m], z[m], color=INK, lw=1.2, zorder=3)
        seabed = float(rep["seabed"]["median_depth_m"])
        if seabed < zmax:
            ax.axhline(seabed, color="0.35", lw=0.8, ls="--", zorder=0)
        sp = rep["spread_train_about_train_median"]
        role = "training" if slug in TRAIN else "held out"
        ax.set_title(f"{NAMES[slug]}: {CLASS_LABEL[cls].lower()}, {role}\n"
                     f"$\\sigma_{{\\mathrm{{ens}}}}$ = {sp['full_column_m_s']:.2f} m s$^{{-1}}$", fontsize=8, color=INK, pad=3, linespacing=1.3)
        ax.tick_params(labelsize=7)
        if k % 3 == 0:
            ax.set_ylabel("Depth (m)")
    for r, zr in row_zmax.items():
        axes[r, 0].set_ylim(zr, 0)  # shared by the row
    axes[2, 1].set_xlabel("Sound speed (m s$^{-1}$)")  # one label for the bottom row: the same quantity in every panel
    handles = [Line2D([], [], color="0.6", lw=0.8, label="training block (179 profiles)"),
               Line2D([], [], color=MUTED, lw=0.8, label="held-out block (45), coloured by class"),
               Line2D([], [], color=INK, lw=1.2, label="training median (the conditioning profile)"),
               Line2D([], [], color="0.35", lw=0.8, ls="--", label="median seabed")]
    leg = fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=8, frameon=False, columnspacing=2.0)
    save(fig, "site_ensembles", exts=("pdf", "png"))
    # one file per site panel, (a) to (i) in the order of the sites, each as wide as its column and as tall as its row (so
    # the columns line up and the panels of a row stand level in LaTeX), with a 1 pt margin so that three panels fit the
    # text width; the key is a strip of its own
    grid = [[_labelled(ax) for ax in row] for row in axes]
    spans = _grid_spans(fig, grid)
    panels = [arts + [span] for row, srow in zip(grid, spans) for arts, span in zip(row, srow)]
    save_panels(fig, list(zip("abcdefghi", panels)) + [("legend", [leg])], "site_ensembles", pad_pt=1.0)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    # default: both figures; pass "site_map" or "site_ensembles" to build one
    for name in sys.argv[1:] or ["site_map", "site_ensembles"]:
        {"site_map": site_map, "site_ensembles": site_ensembles}[name]()
