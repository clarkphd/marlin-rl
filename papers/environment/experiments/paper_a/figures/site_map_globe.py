"""Main text: the nine test sites on a world map, labelled by name and coloured
by water-depth class (shallow, shelf, deep).

Writes ``site_map_globe`` (.pdf and .png) to the output directory, one column wide.
Light: coastlines only (cartopy Natural Earth), no ocean data.

    python -m experiments.paper_a.figures.site_map_globe
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from .. import paths
from ..sites import SITES
from ..style import apply_style

_COLUMN_IN = 3.5
_FONT = 6.5
_CLASS_STYLE = {
    "shallow": dict(color="#e69f00", marker="o", label="Shallow water"),
    "shelf": dict(color="#56b4e9", marker="s", label="Continental shelf"),
    "deep": dict(color="#0b3d91", marker="^", label="Deep water"),
}
# Label placement in points from the marker: (dx, dy, horizontal alignment).
_LABEL = {
    "north_sea": (5, 4, "left"),
    "celtic_sea": (-2, -8, "center"),
    "grand_banks": (-5, 0, "right"),
    "yellow_sea": (5, 2, "left"),
    "persian_gulf": (5, -3, "left"),
    "nw_australia": (5, -3, "left"),
    "atl3": (5, -2, "left"),
    "ne_pacific": (5, 0, "left"),
    "indian_ocean": (5, -2, "left"),
}
_SHORT = {"north_sea": "S. North Sea", "nw_australia": "NW Australia", "indian_ocean": "C. Indian Ocean",
          "ne_pacific": "NE Pacific"}


def main() -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    apply_style()
    fig = plt.figure(figsize=(_COLUMN_IN, 2.15))
    ax = fig.add_axes([0.0, 0.12, 1.0, 0.88], projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eef3f6", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#d9d9d9", edgecolor="none", zorder=1)
    ax.coastlines(lw=0.3, color="0.45", zorder=2)
    pc = ccrs.PlateCarree()
    for name, slug, lat, lon, cls in SITES:
        st = _CLASS_STYLE[cls]
        ax.plot(lon, lat, marker=st["marker"], ms=4.5, color=st["color"], mec="k", mew=0.4,
                transform=pc, zorder=4, ls="none")
        dx, dy, ha = _LABEL[slug]
        ax.annotate(_SHORT.get(slug, name), xy=(lon, lat), xycoords=pc._as_mpl_transform(ax),
                    xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=_FONT, zorder=5)
    handles = [plt.Line2D([0], [0], marker=st["marker"], color=st["color"], mec="k", mew=0.4,
                          ls="none", ms=4.5, label=st["label"]) for st in _CLASS_STYLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=_FONT, frameon=False,
               handletextpad=0.3, columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
    for ext in ("pdf", "png"):
        fig.savefig(paths.OUTPUT / f"site_map_globe.{ext}", dpi=300)
    print(f"  Saved → {paths.OUTPUT / 'site_map_globe'}.pdf/.png")


if __name__ == "__main__":
    main()
