"""fig_locations.py – Study-area maps for the SSP investigation.

Generates two figures referenced in the thesis:
  1. ssp_locations.png  – Globe view with SSP profile insets
  2. ssp_locations_zoom.png – Zoom on ATL3 region with 1° grid overlay

Requires: pygmt, xarray (zarr), numpy
Data:     combined_sound_speed_1994_2021.zarr (CMEMS reanalysis)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# GMT_DATA_UPDATE_INTERVAL=0 disables remote downloads — remove it
os.environ.pop("GMT_DATA_UPDATE_INTERVAL", None)

import subprocess

try:
    import pygmt
except ImportError:
    print("pygmt is required for map figures.  pip install pygmt")
    sys.exit(1)

try:
    import xarray as xr
except ImportError:
    print("xarray is required.  pip install xarray zarr")
    sys.exit(1)

from fig_style import COLORS, apply_style, save_fig, FIGURE_DIR, fs

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# CORRECTED-STORE OVERRIDE (2026-06-25, T/S-swap correction): ATL3_ZARR_PATH
# repoints the reference store at the corrected sound-speed zarr (Mackenzie on
# in-situ T). The plotted SSP profiles then carry corrected values (surface
# ~1543 m/s, sound-channel axis ~763 m), not the swapped-store climatology.
ZARR_PATH = Path(os.environ.get(
    "ATL3_ZARR_PATH",
    "sound_speed_1994_2021.zarr",
))
_CORRECTED = "CORRECTED" in str(ZARR_PATH)

# Two representative locations for SSP insets (match the Figure 1 caption:
# A = 15W 2N, B = 5W 3S).
PROFILE_LOCATIONS = [
    {"lon": -15, "lat": 2, "color": "red", "label": "A"},
    {"lon": -5, "lat": -3, "color": "orange", "label": "B"},
]
PROFILE_TIME = "2010-03-01T00:00:00.000000000"
DEPTH_LIMIT = 5000  # m – max depth for profile plots

# ATL3 region bounding box
ATL3_LON = (-20, 0)
ATL3_LAT = (-3, 3)

# ---------------------------------------------------------------------------
# Earth-relief grid helper – fall back to local tile merge when server is down
# ---------------------------------------------------------------------------
_GMT_TILE_DIR = Path.home() / ".gmt/server/earth/earth_relief/earth_relief_05m_p"
_MERGED_GRID = Path("/tmp/earth_relief_05m_merged.nc")


def _get_relief_grid() -> str:
    """Return path to a usable (global) relief grid.

    First tries the @-syntax (auto-download).  If tiles are already cached
    locally (two hemispheres) and the server is unreachable, fall back to
    merging them with gmt grdblend.
    """
    tile_w = _GMT_TILE_DIR / "S90W180.earth_relief_05m_p.nc"
    tile_e = _GMT_TILE_DIR / "S90E000.earth_relief_05m_p.nc"
    if tile_w.exists() and tile_e.exists():
        if not _MERGED_GRID.exists():
            subprocess.run(
                ["/opt/homebrew/opt/gmt/bin/gmt", "grdblend",
                 str(tile_w), str(tile_e),
                 "-R-180/180/-90/90", "-I5m", "-r",
                 f"-G{_MERGED_GRID}"],
                check=True, capture_output=True,
            )
        return str(_MERGED_GRID)
    # No local tiles — hope the server works
    return "@earth_relief_05m"


# ---------------------------------------------------------------------------
# Figure 1: Globe + SSP insets
# ---------------------------------------------------------------------------
def fig_globe_with_insets() -> None:
    """Atlantic-centred map with SSP profile insets."""
    apply_style()

    # Load SSP profiles from zarr
    if not ZARR_PATH.exists():
        print(f"⚠  Zarr file not found: {ZARR_PATH}")
        print("   Generating placeholder figure without SSP insets.")
        ds = None
    else:
        ds = xr.open_zarr(str(ZARR_PATH), consolidated=False)
        for loc in PROFILE_LOCATIONS:
            profile = ds.sel(
                time=PROFILE_TIME,
                latitude=loc["lat"],
                longitude=loc["lon"],
            )
            loc["data"] = profile["sound_speed"].values
            loc["depths"] = profile["depth"].values

    fig = pygmt.Figure()
    # Mercator centred on equatorial Atlantic – shows only relevant area
    region = [-80, 20, -40, 40]
    projection = "M15c"

    pygmt.config(
        FONT_ANNOT_PRIMARY=f"{fs(8)}p",
        FONT_LABEL=f"{fs(9)}p",
        MAP_FRAME_TYPE="plain",
    )

    # Base map: Earth relief + coastlines
    relief = _get_relief_grid()
    fig.grdimage(
        grid=relief,
        projection=projection,
        region=region,
        frame=["WSen", "xa20f10", "ya20f10"],
        cmap="geo",
    )
    fig.coast(shorelines="0.3p,#444444", resolution="l")

    # ATL3-box 1-degree differencing grid (E. Clark, 16-17 Jul 2026): the
    # 120 one-degree boxes of Section 2.3 (3S-3N, 20W-0) whose box-mean
    # profiles are pairwise differenced to form the sigma_dc statistic.
    # 17 Jul revision: the differencing is restricted to the ATL3 box
    # itself (was the 5-degree extraction domain), so the mesh now fills
    # the heavier black ATL3 rectangle exactly.
    EXTR_LON, EXTR_LAT = (-20, 0), (-3, 3)
    for lon in np.arange(EXTR_LON[0], EXTR_LON[1] + 1):
        fig.plot(x=[lon, lon], y=[EXTR_LAT[0], EXTR_LAT[1]],
                 pen="0.2p,gray45", projection=projection)
    for lat in np.arange(EXTR_LAT[0], EXTR_LAT[1] + 1):
        fig.plot(x=[EXTR_LON[0], EXTR_LON[1]], y=[lat, lat],
                 pen="0.2p,gray45", projection=projection)

    # ATL3 bounding box
    lons = [ATL3_LON[1], ATL3_LON[1], ATL3_LON[0], ATL3_LON[0], ATL3_LON[1]]
    lats = [ATL3_LAT[0], ATL3_LAT[1], ATL3_LAT[1], ATL3_LAT[0], ATL3_LAT[0]]
    fig.plot(x=lons, y=lats, projection=projection, pen="1.5p,black")

    # Profile location markers with labels offset in cm (scale-independent)
    label_cfg = {
        "A": {"offset": "-0.25c/0.15c", "justify": "BR"},  # left-above
        "B": {"offset": "0.25c/-0.2c", "justify": "TL"},   # right-below
    }
    for loc in PROFILE_LOCATIONS:
        fig.plot(
            x=loc["lon"],
            y=loc["lat"],
            style="c0.15c",
            fill=loc["color"],
            pen="0.5p,black",
            projection=projection,
        )
        cfg = label_cfg.get(loc["label"], {"offset": "0.2c/0.2c", "justify": "BL"})
        fig.text(
            x=loc["lon"],
            y=loc["lat"],
            text=loc["label"],
            font=f"{fs(9)}p,Helvetica-Bold,{loc['color']}",
            offset=cfg["offset"],
            justify=cfg["justify"],
            projection=projection,
        )

    # --- SSP inset (top-right) ---
    if ds is not None:
        # Work out x-range from both profiles so nothing gets clipped
        all_c = np.concatenate([loc["data"] for loc in PROFILE_LOCATIONS])
        c_lo = np.floor(np.nanmin(all_c) / 10) * 10  # round down to 10
        c_hi = np.ceil(np.nanmax(all_c) / 10) * 10    # round up to 10

        with fig.inset(position="jTR+w6.2c/5.4c+o0.3c/0.3c", box="+gwhite+p0.5p"):   # 5c/5.5c -> 6.2c/5.4c for 13 pt type; stops above marker A (5 Sep 2026)
            pygmt.config(
                MAP_FRAME_TYPE="inside",
                FONT_ANNOT_PRIMARY=f"{fs(6)}p",
                FONT_LABEL=f"{fs(6.5)}p",
                MAP_LABEL_OFFSET="4p",
            )
            # Inverted y-axis: depth increases downward, positive labels
            _R1, _J1 = [c_lo, c_hi, 0, 5], "X6.2c/-5.4c"
            fig.basemap(
                region=_R1,
                projection=_J1,
                frame=["WNes", f"xa20f10+lc (m s@+-1@+)", "ya1f0.5+lDepth (km)"],
            )
            for loc in PROFILE_LOCATIONS:
                fig.plot(
                    x=loc["data"],
                    y=loc["depths"] / 1000,
                    pen=f"1.2p,{loc['color']}", region=_R1, projection=_J1,
                )
            # Place labels at different depths so they never overlap
            label_depths_km = [1.5, 3.0]
            for loc, ld in zip(PROFILE_LOCATIONS, label_depths_km):
                idx = np.argmin(np.abs(loc["depths"] / 1000 - ld))
                fig.text(
                    x=loc["data"][idx],
                    y=loc["depths"][idx] / 1000,
                    text=loc["label"],
                    font=f"{fs(8)}p,Helvetica-Bold,{loc['color']}",
                    offset="0.15c/0c",
                    justify="ML", region=_R1, projection=_J1,
                )

        # --- ΔC inset (bottom-right) ---
        # 13 pt type (5 Sep 2026): the annotations now sit OUTSIDE the plot
        # (plain frame) inside a larger white box, the plot origin shifted to
        # leave room for them; the 3.5 x 4.5 cm inside-frame version had the
        # depth labels on top of the curve.
        # Bottom-LEFT (over the Pacific corner) so the ATL3 box and marker B
        # at the equator stay visible; the bottom-right box overlapped them.
        with fig.inset(position="jBL+w6.5c/5.5c+o0.3c/0.3c", box="+gwhite+p0.5p"):
            pygmt.config(
                MAP_FRAME_TYPE="plain",
                FONT_ANNOT_PRIMARY=f"{fs(6)}p",
                FONT_LABEL=f"{fs(6)}p",
                MAP_LABEL_OFFSET="4p",
                MAP_ANNOT_OFFSET_PRIMARY="3p",
            )
            fig.shift_origin(xshift="1.85c", yshift="1.05c")
            d0, d1 = PROFILE_LOCATIONS[0], PROFILE_LOCATIONS[1]
            mask = (d0["depths"] < 1000) & np.isfinite(d0["data"]) & np.isfinite(d1["data"])
            dc = d0["data"][mask] - d1["data"][mask]
            dc_bulk = float(np.mean(dc))
            dc_sig = float(np.std(dc))
            dc_lo = float(np.floor(np.nanmin(dc))) - 1
            dc_hi = float(np.ceil(np.nanmax(dc))) + 1
            # Inverted y-axis: depth increases downward, positive labels
            # Every plot call carries the region/projection explicitly: inside
            # an inset, GMT otherwise falls back to the inset BOX's own frame,
            # which only coincided with the plot while box and plot had the
            # same size (5 Sep 2026 -- the curve ran out of the frame).
            _R, _J = [dc_lo, dc_hi, 0, 1000], "X4.4c/-4.2c"
            fig.basemap(
                region=_R,
                projection=_J,
                frame=["WSne", "xa4f2+l@~D@~c (m s@+-1@+)", "ya250f50+lDepth (m)"],
            )
            # Zero reference + depthwise mean (bulk shift; Eq. 1 of the paper uses the mean)
            fig.plot(x=[0, 0], y=[0, 1000], pen="0.5p,gray,--", region=_R, projection=_J)
            fig.plot(x=[dc_bulk, dc_bulk], y=[0, 1000], pen="0.8p,red", region=_R, projection=_J)
            fig.plot(
                x=dc,
                y=d0["depths"][mask],
                pen="1p,black", region=_R, projection=_J,
            )
            # IQR annotation
            # (the in-plot sigma annotation is gone: the caption states
            # sigma = 4.34 m/s; at 13 pt it no longer fitted beside the curve)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    # Paper copy goes to ATL3_PAPER_FIG_DIR (fig_style.THESIS_FIGURE_DIR);
    # the old AGU-era test_latex/figures target is gone (5 Sep 2026).
    from fig_style import THESIS_FIGURE_DIR
    out_dirs = [
        FIGURE_DIR,
        THESIS_FIGURE_DIR,
        Path.home() / "Documents/university/writing/thesis-revised/figures/atlantic",
    ]
    for d in out_dirs:
        if not d.exists():
            continue
        for ext in ("pdf", "png"):
            fig.savefig(str(d / f"ssp_locations.{ext}"), dpi=300)
        print(f"  Saved → {d / 'ssp_locations'}.pdf/.png")
    print(f"  corrected={_CORRECTED}; "
          f"A surface {PROFILE_LOCATIONS[0]['data'][0]:.1f}, "
          f"B surface {PROFILE_LOCATIONS[1]['data'][0]:.1f} m/s; "
          f"dc mean {dc_bulk:+.2f}, sigma {dc_sig:.2f} m/s (upper 1000 m)")


# ---------------------------------------------------------------------------
# Figure 2: ATL3 region zoom with 1° grid
# ---------------------------------------------------------------------------
def fig_atl3_zoom() -> None:
    apply_style()
    region = [-22, 2, -5, 5]
    fig = pygmt.Figure()
    projection = "M0/0/14c"

    pygmt.config(
        FONT_ANNOT_PRIMARY=f"{fs(9)}p",
        FONT_LABEL=f"{fs(10)}p",
        MAP_FRAME_TYPE="plain",
        MAP_TICK_LENGTH_PRIMARY="4p",
    )

    relief = _get_relief_grid()
    fig.grdimage(
        grid=relief,
        projection=projection,
        region=region,
        frame=["WSen", "xa5f1", "ya2f1"],
        cmap="geo",
    )
    fig.coast(shorelines="0.3p,#444444", resolution="h")

    # ATL3 bounding box
    lons = [ATL3_LON[1], ATL3_LON[1], ATL3_LON[0], ATL3_LON[0], ATL3_LON[1]]
    lats = [ATL3_LAT[0], ATL3_LAT[1], ATL3_LAT[1], ATL3_LAT[0], ATL3_LAT[0]]
    fig.plot(x=lons, y=lats, projection=projection, pen="1p,black")

    # 1° grid lines inside the box
    for lon in np.arange(ATL3_LON[0], ATL3_LON[1] + 1, 1):
        fig.plot(x=[lon, lon], y=[ATL3_LAT[0], ATL3_LAT[1]], pen="0.25p,white,--")
    for lat in np.arange(ATL3_LAT[0], ATL3_LAT[1] + 1, 1):
        fig.plot(x=[ATL3_LON[0], ATL3_LON[1]], y=[lat, lat], pen="0.25p,white,--")

    # Example grid-cell centre
    fig.plot(
        x=-10.5, y=0.5, projection=projection, style="c0.12c", fill="red", pen="0.5p,black"
    )

    out = str(FIGURE_DIR / "ssp_locations_zoom.png")
    fig.savefig(out, dpi=300)
    print(f"  Saved → {out}")
    # Copy to thesis directory
    thesis_dir = Path.home() / "Documents/university/writing/test_latex/figures"
    if thesis_dir.exists():
        import shutil
        shutil.copy2(out, thesis_dir / "ssp_locations_zoom.png")
        print(f"  Copied → {thesis_dir / 'ssp_locations_zoom.png'}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    fig_globe_with_insets()
    fig_atl3_zoom()
    print("Done – location figures generated.")
