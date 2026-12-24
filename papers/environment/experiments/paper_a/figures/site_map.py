"""Supplement: the nine comparison sites on a world map and the GEBCO seabed
of each sampling domain.

The domain of a site is the 2 deg x 2 deg window centred on it, clipped to
200 x 200 km in the site's UTM frame, as the fidelity-sites step samples it.

Reads the global GEBCO grid and the Natural Earth coastlines of cartopy
(downloaded by cartopy on first use). Writes ``app_site_map`` (.pdf and .png)
to the output directory.

Light: no ocean model and no propagation solves.

    python -m experiments.paper_a run fig-site-map
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from ..fidelity import site_statistics as fs
from ..sites import SITES, gebco_global
from ..style import TEXT_WIDTH_IN, apply_style, save_fig

_FONT = 8
_LAND = "#d9d9d9"
_DEPTH_MIN, _DEPTH_MAX = 5.0, 6000.0


def _domain_polygon(lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Lat/lon outline of the sampled domain: the UTM box from the SW corner, clipped to 200 km."""
    from marlin.ocean.real import signed_from_latlon, signed_to_latlon

    r = fs.region(lat, lon)
    e0, n0, zone, _ = signed_from_latlon(r["lat_min"], r["lon_min"])
    e1, n1, _, _ = signed_from_latlon(r["lat_max"], r["lon_max"], force_zone_number=zone)
    lx, ly = min(e1 - e0, fs.BOX_MAX_M), min(n1 - n0, fs.BOX_MAX_M)
    xs = np.concatenate(
        [np.linspace(0, lx, 20), np.full(20, lx), np.linspace(lx, 0, 20), np.zeros(20)]
    )
    ys = np.concatenate(
        [np.zeros(20), np.linspace(0, ly, 20), np.full(20, ly), np.linspace(ly, 0, 20)]
    )
    pts = np.array([signed_to_latlon(x + e0, y + n0, zone) for x, y in zip(xs, ys, strict=True)])
    return pts[:, 0], pts[:, 1]


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-site-map", description=__doc__.split("\n\n")[0]
    ).parse_args(argv)
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    from marlin.data.gebco import gebco_to_depth, load_gebco_bathymetry

    gebco = gebco_global()

    apply_style()
    plt.rcParams.update(
        {
            "font.size": _FONT,
            "axes.titlesize": _FONT,
            "axes.labelsize": _FONT,
            "xtick.labelsize": _FONT,
            "ytick.labelsize": _FONT,
        }
    )
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 0.93 * TEXT_WIDTH_IN))
    # World map (top 44 %)
    ax = fig.add_axes([0.03, 0.56, 0.86, 0.42], projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eef3f6", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor=_LAND, edgecolor="none", zorder=1)
    ax.coastlines(lw=0.3, color="0.45", zorder=2)
    letters = "abcdefghi"
    for k, (_name, slug, lat, lon, _cls) in enumerate(SITES):
        ax.plot(
            lon,
            lat,
            marker="o",
            ms=4,
            color="#b8741b",
            mec="k",
            mew=0.4,
            transform=ccrs.PlateCarree(),
            zorder=4,
        )
        dx, dy = (
            (6, 4)
            if slug not in ("north_sea", "celtic_sea")
            else ((6, -9) if slug == "north_sea" else (-14, 5))
        )
        ax.annotate(
            f"({letters[k]})",
            xy=(lon, lat),
            xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=_FONT,
            zorder=5,
        )
    # Insets: two rows (5 + 4), sharing one logarithmic depth scale
    norm = LogNorm(vmin=_DEPTH_MIN, vmax=_DEPTH_MAX)
    w, h, gap = 0.168, 0.2, 0.024
    positions = [(0.03 + i * (w + gap), 0.30) for i in range(5)] + [
        (0.03 + (w + gap) * 0.5 + i * (w + gap), 0.04) for i in range(4)
    ]
    im = None
    for k, (name, _slug, lat, lon, _cls) in enumerate(SITES):
        r = fs.region(lat, lon)
        lats, lons, elev = load_gebco_bathymetry(
            gebco,
            r["lat_min"] - 0.05,
            r["lat_max"] + 0.05,
            r["lon_min"] - 0.05,
            r["lon_max"] + 0.05,
        )
        depth = gebco_to_depth(np.asarray(elev, dtype=float))
        depth = np.ma.masked_less_equal(depth, 0.0)
        x0, y0 = positions[k]
        axi = fig.add_axes([x0, y0, w, h])
        im = axi.pcolormesh(
            lons,
            lats,
            np.clip(depth, _DEPTH_MIN, _DEPTH_MAX),
            cmap="Blues",
            norm=norm,
            shading="auto",
            rasterized=True,
        )
        axi.set_facecolor(_LAND)
        plat, plon = _domain_polygon(lat, lon)
        axi.plot(plon, plat, color="#b8741b", lw=1.0)
        # 50 km scale bar along the bottom-left, in degrees of longitude at this latitude
        deg = 50_000.0 / (111_320.0 * np.cos(np.radians(lat)))
        xb, yb = r["lon_min"] + 0.12, r["lat_min"] + 0.12
        axi.plot([xb, xb + deg], [yb, yb], color="k", lw=1.5)
        axi.text(xb + deg / 2, yb + 0.06, "50 km", ha="center", va="bottom", fontsize=_FONT - 1)
        axi.set_xlim(r["lon_min"], r["lon_max"])
        axi.set_ylim(r["lat_min"], r["lat_max"])
        axi.set_aspect(1.0 / np.cos(np.radians(lat)))
        axi.set_xticks([])
        axi.set_yticks([])
        axi.set_title(f"({letters[k]}) {name}", fontsize=_FONT, pad=2)
    cax = fig.add_axes([0.905, 0.60, 0.014, 0.34])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Depth (m)", fontsize=_FONT)
    cb.set_ticks([10, 100, 1000, 5000])
    cb.set_ticklabels(["10", "100", "1000", "5000"])
    cb.ax.tick_params(labelsize=_FONT)
    save_fig(fig, "app_site_map")
    plt.close(fig)


if __name__ == "__main__":
    main()
