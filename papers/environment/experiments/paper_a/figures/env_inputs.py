"""Environmental inputs of the ATL3 training site: the ocean reanalysis and the seabed.

The panels show the data layers the environment ingests at the ATL3 site
(0 N, 10 W): the Copernicus Marine (CMEMS) temperature and salinity window,
the sound speed derived from them, and the GEBCO bathymetry of the tile.

Written to ``env_inputs/``, one file per panel:

  site_bathymetry  GEBCO bathymetry of the tile with the site, the CMEMS
                   window and a basin-scale inset
  voxel_volume     sound speed on two vertical sections through the site
                   centre, over the GEBCO seabed, daily mean for 15 June
                   2025 (voxel_T, voxel_S: the same view of temperature
                   and salinity)
  T_profile, S_profile, SSP_profile
                   median profile over the window and all dates, with the
                   5th-95th percentile envelope
  temperature, salinity, sound_speed
                   time-median fields at 10 m depth
  bathymetry, site_map
                   plain bathymetry map and North Atlantic location map
  env_inputs_composite, env_profiles_composite
                   the fields and the profiles laid out on one canvas each

``site_bathymetry`` and ``voxel_volume`` form the environmental-inputs
figure of the paper; the three profiles and ``voxel_T``/``voxel_S`` are in
the supplement. The loaded arrays are cached in ``env_inputs/data.npz`` and
reused on later runs unless ``--no-cache`` is given.

Reads the CMEMS window (``paths.CMEMS_WINDOW``, step ``fetch-cmems``) and the
ATL3 GEBCO subset (``paths.GEBCO_ATL3``, step ``fetch-gebco-atl3``). Light: no
acoustic computation.

    python -m experiments.paper_a run fig-env-inputs
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .. import paths
from ..style import (
    COLORS,
    COLUMN_WIDTH_IN,
    EASTING_LABEL,
    MARKER_SOURCE,
    MARKER_SOURCE_PLOT,
    NORTHING_LABEL,
    TEXT_WIDTH_IN,
    apply_style,
    depth_axis_km,
    save_panel,
    sensible_colorbar_ticks,
)

MAP_FIGSIZE = (2.35, 2.35)  # sized for 2-3 across at ~0.31-0.36 textwidth
FIELD_FIGSIZE = (3.4, 3.75)  # half of the 7.14 in text width, colorbar below
PROFILE_FIGSIZE = (1.96, 2.20)  # 0.30\textwidth profile slot

GROUP = "env_inputs"

#: Day of the daily means that the volume panels show.
VOLUME_DATE = "2025-06-15"

# The site map (site_bathymetry) and the sound-speed volume (voxel_volume)
# stack in one column of the paper, each PANEL_W wide, with a horizontal colour bar
# below on the same geometry (inches from the figure's bottom-left corner)
# so the two bars have the same length, thickness and tick style.
PANEL_W = COLUMN_WIDTH_IN
_CB_X0_IN = 0.50  # bar's left edge; room for the map's latitude labels
_CB_LEN_IN = PANEL_W - _CB_X0_IN - 0.10  # bar length (2.89 in), also the map's width
_CB_THICK_IN = 0.10  # bar thickness
_CB_Y0_IN = 0.42  # bar's bottom edge; tick labels and label sit below


def _shared_colorbar(fig: plt.Figure, mappable, label: str):
    """Horizontal colour bar on the geometry shared by the two paper panels (see PANEL_W)."""
    w_in, h_in = fig.get_size_inches()
    cax = fig.add_axes(
        [_CB_X0_IN / w_in, _CB_Y0_IN / h_in, _CB_LEN_IN / w_in, _CB_THICK_IN / h_in]
    )
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cbar.set_label(label)
    cbar.locator = mticker.MaxNLocator(nbins=7, steps=[1, 2, 5, 10])
    cbar.formatter = mticker.FormatStrFormatter("%g")
    cbar.update_ticks()
    cbar.ax.tick_params(direction="out", length=3, width=0.7, pad=2)
    cbar.outline.set_linewidth(0.7)
    return cbar


def _source_plot_style(ms: float | None = None) -> dict:
    """The shared source star (style.MARKER_SOURCE_PLOT) for ax.plot,
    with ``ms`` scaled where a small inset needs it."""
    style = dict(MARKER_SOURCE_PLOT)
    if ms is not None:
        style["ms"] = ms
    return style


def _lon_fmt(v, _pos=None) -> str:
    v = round(float(v), 6)
    return "0°" if v == 0 else f"{abs(v):g}°{'W' if v < 0 else 'E'}"


def _lat_fmt(v, _pos=None) -> str:
    v = round(float(v), 6)
    return "0°" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


# -- Data --------------------------------------------------------------
# The ATL3 training window is a 1.6-degree CMEMS cut centred on the
# training site at 0 N, 10 W; the bathymetry is the ATL3 GEBCO subset.
_CMEMS_HINT = "Run: python -m experiments.paper_a run fetch-cmems"
_GEBCO_HINT = "Run: python -m experiments.paper_a run fetch-gebco-atl3"


def _load_data():
    """Load CMEMS + GEBCO data for the figure."""
    import xarray as xr

    from marlin.ocean.sound_speed import mackenzie_ssp

    ds_t = xr.open_dataset(paths.require(paths.CMEMS_WINDOW / "temp.nc", _CMEMS_HINT))
    ds_s = xr.open_dataset(paths.require(paths.CMEMS_WINDOW / "sal.nc", _CMEMS_HINT))

    lats = ds_t["latitude"].values
    lons = ds_t["longitude"].values
    depths = ds_t["depth"].values
    times = ds_t["time"].values

    T = ds_t["thetao"].values
    S = ds_s["so"].values
    valid = np.isfinite(T) & np.isfinite(S)
    T = np.where(np.isfinite(T), T, np.nanmean(T))
    S = np.where(np.isfinite(S), S, np.nanmean(S))

    D_bc = depths[np.newaxis, :, np.newaxis, np.newaxis] * np.ones_like(T)
    ssp = mackenzie_ssp(T, S, D_bc)

    lat_c, lon_c = float(np.mean(lats)), float(np.mean(lons))
    pad = 5.0

    ds_g = xr.open_dataset(paths.require(paths.GEBCO_ATL3, _GEBCO_HINT))
    g_lat = ds_g["lat"].values
    g_lon = ds_g["lon"].values
    lat_mask = (g_lat >= lat_c - pad) & (g_lat <= lat_c + pad)
    lon_mask = (g_lon >= lon_c - pad) & (g_lon <= lon_c + pad)
    bathy_lat = g_lat[lat_mask]
    bathy_lon = g_lon[lon_mask]
    bathy_elev = ds_g["elevation"].values[np.ix_(lat_mask, lon_mask)]

    return dict(
        temp=T,
        sal=S,
        ssp=ssp,
        valid=valid,
        times=times,
        depths=depths,
        lats=lats,
        lons=lons,
        bathy_lat=bathy_lat,
        bathy_lon=bathy_lon,
        bathy_elev=bathy_elev,
        lat_c=lat_c,
        lon_c=lon_c,
    )


# -- Individual panel functions ----------------------------------------


def _round_clim_ticks(data2d):
    """Colour limits rounded outward to 0.1 with three 1-dp ticks.

    The CMEMS patch spans tiny physical ranges (0.1 degC, 0.06 PSU),
    so raw min/max ticks need two decimals; widening the limits to the
    nearest 0.1 (and keeping the span an even number of tenths so the
    midpoint is also one-decimal) buys round ticks for a slight loss of
    colour dynamic range.
    """
    dmin, dmax = float(np.nanmin(data2d)), float(np.nanmax(data2d))
    vmin = math.floor(dmin * 10) / 10
    vmax = math.ceil(dmax * 10) / 10
    if round((vmax - vmin) * 10) % 2:  # odd tenths: extend the tighter side
        if (dmin - vmin) <= (vmax - dmax):
            vmin = round(vmin - 0.1, 1)
        else:
            vmax = round(vmax + 0.1, 1)
    mid = round((vmin + vmax) / 2, 1)
    return vmin, vmax, [vmin, mid, vmax]


def plot_temperature(d: dict) -> plt.Figure:
    """CMEMS temperature field at 10 m depth."""
    apply_style()
    T_med = np.nanmedian(d["temp"], axis=0)
    iz = np.argmin(np.abs(d["depths"] - 10.0))
    fig, ax = plt.subplots(figsize=FIELD_FIGSIZE)
    vmin, vmax, cticks = _round_clim_ticks(T_med[iz])
    im = ax.pcolormesh(
        d["lons"], d["lats"], T_med[iz], vmin=vmin, vmax=vmax, cmap="RdYlBu_r", shading="auto"
    )
    cbar = plt.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        pad=0.24,
        fraction=0.055,
        label="Temperature (\u00b0C)",
    )
    cbar.set_ticks(cticks)
    cbar.ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    cbar.ax.tick_params(labelsize=7)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xticks([math.ceil(d["lons"].min() * 10) / 10, math.floor(d["lons"].max() * 10) / 10])
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


def plot_salinity(d: dict) -> plt.Figure:
    """CMEMS salinity field at 10 m depth."""
    apply_style()
    S_med = np.nanmedian(d["sal"], axis=0)
    iz = np.argmin(np.abs(d["depths"] - 10.0))
    fig, ax = plt.subplots(figsize=FIELD_FIGSIZE)
    vmin, vmax, cticks = _round_clim_ticks(S_med[iz])
    im = ax.pcolormesh(
        d["lons"], d["lats"], S_med[iz], vmin=vmin, vmax=vmax, cmap="YlGnBu", shading="auto"
    )
    cbar = plt.colorbar(
        im, ax=ax, orientation="horizontal", pad=0.24, fraction=0.055, label="Salinity (PSU)"
    )
    cbar.set_ticks(cticks)
    cbar.ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    cbar.ax.tick_params(labelsize=7)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xticks([math.ceil(d["lons"].min() * 10) / 10, math.floor(d["lons"].max() * 10) / 10])
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


def plot_sound_speed(d: dict) -> plt.Figure:
    """Derived sound-speed field at 10 m depth."""
    apply_style()
    C_med = np.nanmedian(d["ssp"], axis=0)
    iz = np.argmin(np.abs(d["depths"] - 10.0))
    fig, ax = plt.subplots(figsize=FIELD_FIGSIZE)
    vmin, vmax, cticks = _round_clim_ticks(C_med[iz])
    im = ax.pcolormesh(
        d["lons"], d["lats"], C_med[iz], vmin=vmin, vmax=vmax, cmap="viridis", shading="auto"
    )
    cbar = plt.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        pad=0.24,
        fraction=0.055,
        label="Sound speed (m s$^{-1}$)",
    )
    cbar.set_ticks(cticks)
    cbar.ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    cbar.ax.tick_params(labelsize=7)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xticks([math.ceil(d["lons"].min() * 10) / 10, math.floor(d["lons"].max() * 10) / 10])
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


def plot_bathymetry(d: dict) -> plt.Figure:
    """GEBCO bathymetry with site marker."""
    apply_style()
    fig, ax = plt.subplots(figsize=MAP_FIGSIZE)
    if d["bathy_elev"] is not None:
        depth_data = -d["bathy_elev"]
        depth_ocean = np.where(depth_data > 0, depth_data, np.nan)
        im = ax.pcolormesh(
            d["bathy_lon"],
            d["bathy_lat"],
            depth_ocean,
            cmap="Blues",
            shading="auto",
            rasterized=True,
        )
        cbar = plt.colorbar(im, ax=ax, shrink=0.85, label="Depth (m)")
        cbar.set_ticks([1000, 2000, 3000, 4000, 5000, 6000])
        # The CMEMS patch of the field panels replaces the site star
        # here: at this zoom the 0.4-degree patch is smaller than the
        # marker, so drawing both would hide the box under the star.
        from matplotlib.patches import Rectangle

        ax.add_patch(
            Rectangle(
                (d["lons"].min(), d["lats"].min()),
                d["lons"].max() - d["lons"].min(),
                d["lats"].max() - d["lats"].min(),
                fill=False,
                edgecolor=COLORS["source"],
                lw=1.2,
                zorder=10,
            )
        )
    else:
        ax.text(0.5, 0.5, "GEBCO not available", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


def plot_site_bathymetry(d: dict) -> plt.Figure:
    """GEBCO bathymetry of the ATL3 tile, one column wide (upper paper panel).

    The map carries the box of the CMEMS window drawn in the volume panel,
    centred on the site, and a basin-scale inset locating
    the tile off West Africa. The map is the colour bar's length wide with
    equal degrees per inch on both axes, so its height follows from the
    tile's extent; the colour bar below sits on the geometry shared with
    the volume panel (``_shared_colorbar``).
    """
    apply_style()
    if d["bathy_elev"] is None:
        fig = plt.figure(figsize=(PANEL_W, PANEL_W))
        fig.text(0.5, 0.5, "GEBCO not available", ha="center", va="center")
        return fig

    b_lon, b_lat = d["bathy_lon"], d["bathy_lat"]
    depth_km = np.where(-d["bathy_elev"] > 0, -d["bathy_elev"], np.nan) / 1000.0

    lon_span = float(b_lon.max() - b_lon.min())
    lat_span = float(b_lat.max() - b_lat.min())
    map_w = _CB_LEN_IN
    map_h = map_w * lat_span / lon_span
    map_y0 = _CB_Y0_IN + _CB_THICK_IN + 0.40  # longitude tick labels and label between map and bar
    fig_h = map_y0 + map_h + 0.05
    fig = plt.figure(figsize=(PANEL_W, fig_h))
    ax = fig.add_axes([_CB_X0_IN / PANEL_W, map_y0 / fig_h, map_w / PANEL_W, map_h / fig_h])
    im = ax.pcolormesh(b_lon, b_lat, depth_km, cmap="Blues", shading="auto", rasterized=True)
    ax.set_xlim(float(b_lon.min()), float(b_lon.max()))
    ax.set_ylim(float(b_lat.min()), float(b_lat.max()))
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_lon_fmt))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_lat_fmt))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    from matplotlib.patches import Rectangle

    # The CMEMS window of the volume panel, with the site at its centre.
    ax.add_patch(
        Rectangle(
            (d["lons"].min(), d["lats"].min()),
            d["lons"].max() - d["lons"].min(),
            d["lats"].max() - d["lats"].min(),
            fill=False,
            edgecolor=COLORS["source"],
            lw=1.2,
            zorder=4,
        )
    )
    _shared_colorbar(fig, im, "Depth (km)")

    # Basin inset flush in the top-left corner of the map. Cartopy when
    # available; a plain frame with the star as the fallback keeps the
    # panel usable without it.
    pos = ax.get_position()
    # The inset's box must have the aspect of its geographic extent
    # (60 deg x 50 deg); otherwise the equal-aspect inset shrinks inside
    # the box and is centred, leaving map visible between it and the
    # corner. Anchoring at NW keeps any residual shrink in the corner.
    fig_w = PANEL_W
    iw = pos.width * 0.34  # right edge stays west of the CMEMS window box
    ih = (iw * fig_w) * (50.0 / 60.0) / fig_h
    rect = (pos.x0, pos.y1 - ih, iw, ih)
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        ax_in = fig.add_axes(rect, projection=ccrs.PlateCarree())
        ax_in.set_extent([-45, 15, -25, 25], crs=ccrs.PlateCarree())
        ax_in.add_feature(cfeature.LAND, facecolor="0.85")
        ax_in.add_feature(cfeature.OCEAN, facecolor="white")
        ax_in.add_feature(cfeature.COASTLINE, linewidth=0.3)
    except Exception:
        ax_in = fig.add_axes(rect)
        ax_in.set_xlim(-45, 15)
        ax_in.set_ylim(-25, 25)
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        ax_in.patch.set_facecolor("white")
    ax_in.set_anchor("NW")
    ax_in.plot(d["lon_c"], d["lat_c"], zorder=10, **_source_plot_style(6.5))
    bl, bt = d["bathy_lon"], d["bathy_lat"]
    from matplotlib.patches import Rectangle as _R

    ax_in.add_patch(
        _R(
            (bl.min(), bt.min()),
            bl.max() - bl.min(),
            bt.max() - bt.min(),
            fill=False,
            edgecolor="black",
            lw=1.0,
            zorder=9,
        )
    )
    for spine in ax_in.spines.values():
        spine.set_linewidth(0.8)
    return fig


def plot_site_map(d: dict) -> plt.Figure:
    """North Atlantic site location map."""
    apply_style()
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        fig = plt.figure(figsize=MAP_FIGSIZE)
        ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
        ax.set_extent([-80, -10, 10, 60], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="lightgray")
        ax.add_feature(cfeature.OCEAN, facecolor="lightblue", alpha=0.3)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False
        ax.plot(
            d["lon_c"],
            d["lat_c"],
            zorder=10,
            transform=ccrs.PlateCarree(),
            **_source_plot_style(11),
        )
        if d["bathy_lon"] is not None and len(d["bathy_lon"]):
            from matplotlib.patches import Rectangle

            bl, bt = d["bathy_lon"], d["bathy_lat"]
            ax.add_patch(
                Rectangle(
                    (bl.min(), bt.min()),
                    bl.max() - bl.min(),
                    bt.max() - bt.min(),
                    fill=False,
                    edgecolor="0.25",
                    lw=0.9,
                    ls="--",
                    zorder=9,
                    transform=ccrs.PlateCarree(),
                )
            )
    except Exception:
        fig, ax = plt.subplots(figsize=MAP_FIGSIZE)
        ax.set_xlim(-80, -10)
        ax.set_ylim(10, 60)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect("equal", adjustable="box")
        ax.plot(d["lon_c"], d["lat_c"], zorder=10, **_source_plot_style(11))
    fig.tight_layout()
    return fig


def _profile_data(d: dict):
    """Extract profile data at domain centre, limited to 2000 m."""
    ilat = len(d["lats"]) // 2
    ilon = len(d["lons"]) // 2
    max_z = 2000.0
    zmask = d["depths"] <= max_z
    zp = d["depths"][zmask]
    T_prof = d["temp"][:, :, ilat, ilon]
    S_prof = d["sal"][:, :, ilat, ilon]
    C_prof = d["ssp"][:, :, ilat, ilon]
    return zp, zmask, T_prof, S_prof, C_prof


def plot_T_profile(d: dict) -> plt.Figure:
    """Temperature profile with temporal variability envelope."""
    apply_style()
    zp, zmask, T_prof, _, _ = _profile_data(d)
    fig, ax = plt.subplots(figsize=PROFILE_FIGSIZE)
    tm = np.nanmedian(T_prof, 0)[zmask]
    ax.fill_betweenx(
        zp,
        np.nanpercentile(T_prof, 5, 0)[zmask],
        np.nanpercentile(T_prof, 95, 0)[zmask],
        alpha=0.15,
        color=COLORS["danger"],
    )
    ax.plot(tm, zp, color=COLORS["danger"], lw=1.2)
    ax.set_xlabel("Temperature (\u00b0C)")
    depth_axis_km(ax)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def plot_S_profile(d: dict) -> plt.Figure:
    """Salinity profile with temporal variability envelope."""
    apply_style()
    zp, zmask, _, S_prof, _ = _profile_data(d)
    fig, ax = plt.subplots(figsize=PROFILE_FIGSIZE)
    sm = np.nanmedian(S_prof, 0)[zmask]
    ax.fill_betweenx(
        zp,
        np.nanpercentile(S_prof, 5, 0)[zmask],
        np.nanpercentile(S_prof, 95, 0)[zmask],
        alpha=0.15,
        color=COLORS["primary"],
    )
    ax.plot(sm, zp, color=COLORS["primary"], lw=1.2)
    ax.set_xlabel("Salinity (PSU)")
    depth_axis_km(ax)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def plot_SSP_profile(d: dict) -> plt.Figure:
    """Sound-speed profile with temporal variability envelope."""
    apply_style()
    zp, zmask, _, _, C_prof = _profile_data(d)
    fig, ax = plt.subplots(figsize=PROFILE_FIGSIZE)
    cm = np.nanmedian(C_prof, 0)[zmask]
    ax.fill_betweenx(
        zp,
        np.nanpercentile(C_prof, 5, 0)[zmask],
        np.nanpercentile(C_prof, 95, 0)[zmask],
        alpha=0.15,
        color=COLORS["success"],
    )
    ax.plot(cm, zp, color=COLORS["success"], lw=1.2)
    ax.set_xlabel("Sound speed (m s$^{-1}$)")
    depth_axis_km(ax)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


# -- Composite figures -------------------------------------------------
# A single combined matplotlib figure is the only reliable way to get
# panel alignment identical to the paper's figure width.  Separate-panel
# subfloats had per-panel colour-bar widths that varied with the
# colour-bar label, so subfloats drifted sideways after tight_layout.


def plot_env_inputs_composite(d: dict) -> plt.Figure:
    """Site, bathymetry and the T, S, sound-speed fields in one aligned canvas.

    All panels share the same square axes box built with GridSpec so the
    labels line up at export time. Each panel carries its own colour bar
    (different physical quantities) but the bars are pinned to the same
    horizontal footprint via ``fraction``/``pad``.
    """
    from matplotlib.gridspec import GridSpec

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        has_cartopy = True
    except Exception:
        has_cartopy = False

    apply_style()

    iz = np.argmin(np.abs(d["depths"] - 10.0))
    T_med = np.nanmedian(d["temp"], axis=0)[iz]
    S_med = np.nanmedian(d["sal"], axis=0)[iz]
    C_med = np.nanmedian(d["ssp"], axis=0)[iz]

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN * 0.72))
    # Generous wspace so each panel's y-axis label sits clear of the
    # previous panel's colourbar (at wspace=0.55 the bathymetry colourbar
    # label crowds the latitude label of the temperature panel).
    gs = GridSpec(
        nrows=2,
        ncols=3,
        hspace=0.70,
        wspace=0.70,
        left=0.07,
        right=0.985,
        top=0.93,
        bottom=0.11,
    )

    # (a) Site map — Cartopy PlateCarree inset of the N. Atlantic.
    if has_cartopy:
        ax_site = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
        ax_site.set_extent([-80, -10, 10, 60], crs=ccrs.PlateCarree())
        ax_site.add_feature(cfeature.LAND, facecolor="lightgray")
        ax_site.add_feature(cfeature.OCEAN, facecolor="lightblue", alpha=0.3)
        ax_site.add_feature(cfeature.COASTLINE, linewidth=0.5)
        gl = ax_site.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False
        ax_site.plot(
            d["lon_c"],
            d["lat_c"],
            zorder=10,
            transform=ccrs.PlateCarree(),
            **_source_plot_style(14),
        )
    else:
        ax_site = fig.add_subplot(gs[0, 0])
        ax_site.set_aspect("equal", adjustable="box")
        ax_site.plot(d["lon_c"], d["lat_c"], **_source_plot_style(14))
    ax_site.set_title("(a) Site location", fontsize=8)

    # Helper: pcolormesh panel with square-aspect + colourbar below.
    # `rasterized=True` keeps the embedded PDF small — the GEBCO tile
    # has ~150k grid cells which would otherwise render as individual
    # vector paths.
    #
    # `vmin`/`vmax` are mandatory for the T/S/c panels: the study site
    # spans only 0.4° × 0.4° so the actual variation is < 0.1 °C / 0.01
    # PSU / 0.5 m s⁻¹. Without an absolute scale the panels look like
    # they show large gradients when in fact the area is uniform.
    def _field_panel(
        slot,
        data2d,
        xs,
        ys,
        cmap,
        vmin=None,
        vmax=None,
        cbar_format=None,
        show_ylabel: bool = True,
        cbar_ticks=None,
        cbar_decimals: int | None = None,
    ):
        ax = fig.add_subplot(gs[slot])
        im = ax.pcolormesh(
            xs, ys, data2d, cmap=cmap, shading="auto", vmin=vmin, vmax=vmax, rasterized=True
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Longitude (°)")
        if show_ylabel:
            ax.set_ylabel("Latitude (°)")
        else:
            ax.set_ylabel("")
        cbar = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.04, fraction=0.05)
        if cbar_format is not None:
            cbar.ax.yaxis.set_major_formatter(cbar_format)
        if cbar_ticks is not None:
            sensible_colorbar_ticks(
                cbar,
                ticks=cbar_ticks,
                decimals=cbar_decimals,
            )
        else:
            sensible_colorbar_ticks(cbar, n_ticks=4)
        return ax

    # (b) Bathymetry
    if d["bathy_elev"] is not None:
        depth_ocean = np.where(-d["bathy_elev"] > 0, -d["bathy_elev"], np.nan)
        ax_bathy = _field_panel(
            (0, 1),
            depth_ocean,
            d["bathy_lon"],
            d["bathy_lat"],
            "Blues",
            vmin=0.0,
            vmax=6000.0,
            cbar_ticks=[0, 2000, 4000, 6000],
            cbar_decimals=0,
        )
        ax_bathy.plot(d["lon_c"], d["lat_c"], zorder=10, **_source_plot_style(14))
    else:
        ax_bathy = fig.add_subplot(gs[0, 1])
        ax_bathy.text(
            0.5, 0.5, "GEBCO not available", ha="center", va="center", transform=ax_bathy.transAxes
        )
    ax_bathy.set_title("(b) Bathymetry (m)")

    # (c) Temperature — data-tight scale so the local horizontal
    # gradient (≲0.1 °C across this 0.4° box) is actually visible.
    # Climatological scales (0–30 °C) made the panel uniform and
    # mis-conveyed "constant"; data-percentile scaling exposes the
    # CMEMS structure that the model actually consumes.
    ax_t = _field_panel(
        (0, 2),
        T_med,
        d["lons"],
        d["lats"],
        "RdYlBu_r",
        vmin=24.1,
        vmax=24.3,
        cbar_ticks=[24.1, 24.2, 24.3],
        cbar_decimals=1,
        show_ylabel=False,
    )
    ax_t.set_title("(c) Temperature (°C)")

    # (d) Salinity — data-tight (range typically ~0.05 PSU here).
    ax_s = _field_panel(
        (1, 0),
        S_med,
        d["lons"],
        d["lats"],
        "YlGnBu",
        vmin=36.85,
        vmax=36.95,
        cbar_ticks=[36.85, 36.90, 36.95],
        cbar_decimals=2,
    )
    ax_s.set_title("(d) Salinity (PSU)")

    # (e) Sound-speed — data-tight (range typically ~0.3 m s⁻¹ here).
    ax_c = _field_panel(
        (1, 1),
        C_med,
        d["lons"],
        d["lats"],
        "viridis",
        vmin=1534.5,
        vmax=1534.8,
        cbar_ticks=[1534.5, 1534.6, 1534.7, 1534.8],
        cbar_decimals=1,
        show_ylabel=False,
    )
    ax_c.set_title("(e) Sound speed (m s$^{-1}$)")

    # Bottom-right slot is intentionally blank so the figure stays 2x3
    # with five panels + one empty slot for whitespace, avoiding the
    # 4-column cramped look.
    ax_blank = fig.add_subplot(gs[1, 2])
    ax_blank.axis("off")

    return fig


def plot_env_profiles_composite(d: dict) -> plt.Figure:
    """T, S, and sound-speed vertical profiles side-by-side.

    Single aligned figure; every panel has the same depth axis, line
    weight, and envelope style so visual alignment is exact.
    """
    from matplotlib.gridspec import GridSpec

    apply_style()
    zp, zmask, T_prof, S_prof, C_prof = _profile_data(d)

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN * 0.5))
    gs = GridSpec(1, 3, hspace=0.2, wspace=0.35, left=0.07, right=0.97, top=0.90, bottom=0.14)

    def _profile(slot, profile_data, label, colour):
        ax = fig.add_subplot(gs[slot])
        lo = np.nanpercentile(profile_data, 5, 0)[zmask]
        hi = np.nanpercentile(profile_data, 95, 0)[zmask]
        med = np.nanmedian(profile_data, 0)[zmask]
        ax.fill_betweenx(zp, lo, hi, alpha=0.18, color=colour)
        ax.plot(med, zp, color=colour, linewidth=1.3)
        ax.invert_yaxis()
        ax.set_xlabel(label, fontsize=8)
        depth_axis_km(ax, None)
        ax.set_ylabel("Depth (km)", fontsize=8)
        ax.tick_params(labelsize=7)
        return ax

    ax_t = _profile(0, T_prof, "Temperature (°C)", COLORS["danger"])
    ax_t.set_title("(a) Temperature profile", fontsize=8)
    ax_s = _profile(1, S_prof, "Salinity (PSU)", COLORS["primary"])
    ax_s.set_title("(b) Salinity profile", fontsize=8)
    ax_c = _profile(2, C_prof, "Sound speed (m s$^{-1}$)", COLORS["success"])
    ax_c.set_title("(c) Sound-speed profile", fontsize=8)

    return fig


# -- Sound-speed volume --------------------------------------------------
# Geometry of the volume panel: figure height, the 3-D axes' rectangle (figure
# fractions; wider than the figure so the projected box fills the column)
# and the zoom of the box inside it, tuned by eye on the saved PNG.
VOXEL_H_IN = 3.10
VOXEL_AXES_RECT = (-0.02, 0.168, 1.12, 0.98)
VOXEL_ZOOM = 1.0
VOXEL_LABELPAD = -3
VOXEL_TICKPAD = -2


def _day_index(times, date: str) -> int:
    """Index of ``date`` on the time axis; an error if the window lacks that day."""
    found = np.flatnonzero(np.asarray(times).astype("datetime64[D]") == np.datetime64(date))
    if not len(found):
        raise ValueError(f"the CMEMS window has no field for {date}. {_CMEMS_HINT}")
    return int(found[0])


def plot_voxel_volume(d: dict, var: str = "ssp") -> plt.Figure:
    """3-D view of one field (T, S, or c): two orthogonal vertical sections
    through the site centre, drawn over the GEBCO seabed surface.

    No voxels and no point cloud: just the two sections and the
    bathymetry they stand on. The field is the daily mean of
    ``VOLUME_DATE``. Axes in kilometres from the south-west
    corner of the CMEMS window; depth in kilometres, downward.
    """
    apply_style()
    spec = {
        "ssp": (
            "ssp",
            "Sound speed (m s$^{-1}$)",
            "RdYlBu_r",
        ),  # distinct from the viridis_r loss scale
        "temp": ("temp", "Temperature ($^\\circ$C)", "inferno"),
        "sal": ("sal", "Salinity (PSU)", "cividis"),
    }[var]
    depths, lats, lons = d["depths"], d["lats"], d["lons"]
    day = _day_index(d["times"], VOLUME_DATE)
    valid = d.get("valid")
    if valid is not None:
        valid = valid[day] if valid.ndim == 4 else valid

    def _masked(key):
        f = d[key]
        f = f[day] if f.ndim == 4 else f  # (depth, lat, lon)
        return np.where(valid > 0.5, f, np.nan) if valid is not None else f

    temp, sal = _masked("temp"), _masked("sal")

    # Kilometre axes from the window's south-west corner.
    lat0, lon0 = float(lats.min()), float(lons.min())
    ky = 111.32
    kx = 111.32 * np.cos(np.deg2rad(float(np.mean(lats))))
    x_km = (lons - lon0) * kx
    y_km = (lats - lat0) * ky

    # Seabed on a readable lattice (positive depth, km).
    if d.get("bathy_elev") is not None:
        b_lat, b_lon = d["bathy_lat"], d["bathy_lon"]
        # Clip the GEBCO tile to the CMEMS window before decimating.
        la_in = np.flatnonzero((b_lat >= lats.min()) & (b_lat <= lats.max()))
        lo_in = np.flatnonzero((b_lon >= lons.min()) & (b_lon <= lons.max()))
        sb = np.maximum(0.0, -d["bathy_elev"][np.ix_(la_in, lo_in)]) / 1000.0
        ii = np.linspace(0, len(la_in) - 1, 60).astype(int)
        jj = np.linspace(0, len(lo_in) - 1, 60).astype(int)
        sb = sb[np.ix_(ii, jj)]
        bx = (b_lon[lo_in][jj] - lon0) * kx
        by = (b_lat[la_in][ii] - lat0) * ky
    else:
        sb = np.full((2, 2), float(depths[-1]) / 1000.0)
        bx, by = np.array([x_km[0], x_km[-1]]), np.array([y_km[0], y_km[-1]])
    z_max_km = float(np.nanmax(sb))

    # Uniform depth grid for the sections (reanalysis levels are uneven).
    z_km = np.linspace(0.0, z_max_km, 80)
    j0, i0 = len(lats) // 2, len(lons) // 2

    from marlin.ocean.sound_speed import mackenzie_ssp_from_potential

    def section(t_2d, s_2d, lat_of_col):
        """A (depth, n) section on the uniform depth grid, continued as the
        environment does it: below the deepest valid CMEMS level temperature
        and salinity are held constant and the sound speed is recomputed
        with the pressure (depth) term, so it keeps rising to the seabed.
        """
        z_m = z_km * 1000.0
        T = np.empty((len(z_m), t_2d.shape[1]))
        S_ = np.empty_like(T)
        for k in range(t_2d.shape[1]):
            good = ~np.isnan(t_2d[:, k]) & ~np.isnan(s_2d[:, k])
            if good.sum() < 2:
                T[:, k] = np.nan
                S_[:, k] = np.nan
                continue
            T[:, k] = np.interp(z_m, depths[good], t_2d[good, k])  # held beyond the last level
            S_[:, k] = np.interp(z_m, depths[good], s_2d[good, k])
        D = np.broadcast_to(z_m[:, None], T.shape)
        L = np.broadcast_to(np.asarray(lat_of_col)[None, :], T.shape)
        if var == "temp":
            return T
        if var == "sal":
            return S_
        return mackenzie_ssp_from_potential(T, S_, D, L)

    # The two far half-sections, meeting at the site centre: their common
    # edge is the corner nearest the viewer (camera at the south-west).
    sec_lon = section(
        temp[:, j0, i0:], sal[:, j0, i0:], np.full(len(lons) - i0, lats[j0])
    )  # along +x
    sec_lat = section(temp[:, j0:, i0], sal[:, j0:, i0], lats[j0:])  # along +y
    x_half, y_half = x_km[i0:], y_km[j0:]
    # Cut each section at the local GEBCO seabed.
    sb_x = np.interp(x_half, bx, sb[np.argmin(np.abs(by - y_km[j0])), :])
    sb_y = np.interp(y_half, by, sb[:, np.argmin(np.abs(bx - x_km[i0]))])
    sec_lon[z_km[:, None] > sb_x[None, :]] = np.nan
    sec_lat[z_km[:, None] > sb_y[None, :]] = np.nan

    vmin = float(np.nanmin([np.nanmin(sec_lon), np.nanmin(sec_lat)]))
    vmax = float(np.nanmax([np.nanmax(sec_lon), np.nanmax(sec_lat)]))
    norm = plt.Normalize(vmin, vmax)
    cmap = plt.get_cmap(spec[2])

    # One column wide; the 3-D axes are oversized and zoomed so
    # the projected box fills the width above the shared colour bar.
    fig = plt.figure(figsize=(PANEL_W, VOXEL_H_IN))
    ax = fig.add_axes(VOXEL_AXES_RECT, projection="3d", computed_zorder=False)

    # Seabed surface, grey, lit from above; drawn first so the sections
    # (added later) are painted over it.
    BX, BY = np.meshgrid(bx, by)
    ax.plot_surface(
        BX,
        BY,
        sb,
        color="0.62",
        shade=True,
        alpha=1.0,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
    )

    def draw_section(Xs, Ys, values):
        Zs = np.broadcast_to(z_km[:, None], values.shape)
        rgba = cmap(norm(values))
        rgba[..., 3] = np.where(np.isnan(values), 0.0, 1.0)
        ax.plot_surface(
            Xs,
            Ys,
            Zs,
            facecolors=rgba,
            shade=False,
            rstride=1,
            cstride=1,
            linewidth=0,
            antialiased=False,
        )

    X1, _ = np.meshgrid(x_half, z_km)
    draw_section(X1, np.full_like(X1, y_km[j0]), sec_lon)  # x–depth half-plane
    Y2, _ = np.meshgrid(y_half, z_km)
    draw_section(np.full_like(Y2, x_km[i0]), Y2, sec_lat)  # y–depth half-plane

    # Iso-speed lines on both sections, so the horizontal variation of the
    # field reads as tilted contours rather than as a vertical gradient only.
    import contourpy

    levels = np.arange(np.ceil(vmin / 5.0) * 5.0, vmax, 5.0)
    for values, along, fixed, axis in (
        (sec_lon, x_half, y_km[j0], "x"),
        (sec_lat, y_half, x_km[i0], "y"),
    ):
        gen = contourpy.contour_generator(along, z_km, np.ma.masked_invalid(values))
        for lev in levels:
            for line in gen.lines(lev):
                if axis == "x":
                    ax.plot(
                        line[:, 0],
                        np.full(len(line), fixed),
                        line[:, 1],
                        color="0.1",
                        lw=0.6,
                        zorder=10,
                    )
                else:
                    ax.plot(
                        np.full(len(line), fixed),
                        line[:, 0],
                        line[:, 1],
                        color="0.1",
                        lw=0.6,
                        zorder=10,
                    )

    ax.set_xlim(x_km[0], x_km[-1])
    ax.set_ylim(y_km[0], y_km[-1])
    ax.set_zlim(z_max_km, 0.0)  # depth downward
    ax.set_xlabel(EASTING_LABEL, labelpad=VOXEL_LABELPAD)
    ax.set_ylabel(NORTHING_LABEL, labelpad=VOXEL_LABELPAD)
    ax.set_zlabel("Depth (km)", labelpad=VOXEL_LABELPAD)
    ax.tick_params(pad=VOXEL_TICKPAD)
    ax.view_init(elev=24, azim=-135)  # from the south-west
    ax.set_box_aspect((1, 1, 0.7), zoom=VOXEL_ZOOM)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    _shared_colorbar(fig, sm, spec[1])
    return fig


def cache_data_to_npz(npz_path):
    """Dump CMEMS T/S/c and GEBCO bathymetry slices to NPZ."""
    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    print("Loading CMEMS + GEBCO data ...")
    d = _load_data()
    np.savez(
        npz_path,
        temp=d["temp"],
        sal=d["sal"],
        ssp=d["ssp"],
        valid=d["valid"],
        times=d["times"],
        depths=d["depths"],
        lats=d["lats"],
        lons=d["lons"],
        bathy_lat=d["bathy_lat"] if d["bathy_lat"] is not None else np.array([]),
        bathy_lon=d["bathy_lon"] if d["bathy_lon"] is not None else np.array([]),
        bathy_elev=d["bathy_elev"] if d["bathy_elev"] is not None else np.array([]),
        lat_c=d["lat_c"],
        lon_c=d["lon_c"],
    )
    print(f"  Cached -> {npz_path}")
    return d


def _load_cached(npz_path) -> dict | None:
    """The cached arrays, or ``None`` for a cache written without its dates."""
    z = np.load(npz_path, allow_pickle=True)
    if "times" not in z.files:
        return None

    def opt(k):
        a = z[k]
        return None if a.size == 0 else a

    return {
        "temp": z["temp"],
        "sal": z["sal"],
        "ssp": z["ssp"],
        "valid": z["valid"] if "valid" in z.files else None,
        "times": z["times"],
        "depths": z["depths"],
        "lats": z["lats"],
        "lons": z["lons"],
        "bathy_lat": opt("bathy_lat"),
        "bathy_lon": opt("bathy_lon"),
        "bathy_elev": opt("bathy_elev"),
        "lat_c": float(z["lat_c"]),
        "lon_c": float(z["lon_c"]),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-env-inputs",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="reload the CMEMS and GEBCO files even if env_inputs/data.npz exists",
    )
    parser.add_argument("--cache-only", action="store_true", help="write data.npz and stop")
    parser.add_argument(
        "--only",
        default=None,
        metavar="NAME[,NAME...]",
        help="regenerate only these panels (e.g. site_bathymetry,voxel_volume)",
    )
    args = parser.parse_args(argv)

    cache_path = paths.output_dir(GROUP) / "data.npz"
    if cache_path.exists() and not args.no_cache:
        print(f"  Loading cached data ({cache_path.name}) ...")
        d = _load_cached(cache_path)
    else:
        d = None
    if d is None:
        d = cache_data_to_npz(cache_path)
    if args.cache_only:
        return
    only = set(args.only.split(",")) if args.only is not None else None

    standalone = [
        ("site_bathymetry", plot_site_bathymetry),
        ("site_map", plot_site_map),
        ("bathymetry", plot_bathymetry),
        ("temperature", plot_temperature),
        ("salinity", plot_salinity),
        ("sound_speed", plot_sound_speed),
        ("voxel_volume", plot_voxel_volume),
        ("voxel_T", lambda d: plot_voxel_volume(d, "temp")),
        ("voxel_S", lambda d: plot_voxel_volume(d, "sal")),
        ("T_profile", plot_T_profile),
        ("S_profile", plot_S_profile),
        ("SSP_profile", plot_SSP_profile),
    ]
    for name, fn in standalone:
        if only is not None and name not in only:
            continue
        print(f"  Generating {name} ...")
        fig = fn(d)
        save_panel(fig, GROUP, name)
        plt.close(fig)

    # Single-canvas layouts for standalone use; the paper lays the separate
    # panels out with LaTeX subcaption instead.
    for name, fn in [
        ("env_inputs_composite", plot_env_inputs_composite),
        ("env_profiles_composite", plot_env_profiles_composite),
    ]:
        if only is not None and name not in only:
            continue
        print(f"  Generating {name} ...")
        fig = fn(d)
        save_panel(fig, GROUP, name)
        plt.close(fig)

    print("Done.")


if __name__ == "__main__":
    main()
