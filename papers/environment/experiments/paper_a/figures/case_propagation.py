"""The two propagation cases of the paper: Reference and ATL3.

  reference   the standard range-dependent test case distributed with the RAM
              reference solver, and the case the solver verification is run
              against: 50 Hz, a seabed sloping from 200 m to 400 m over 40 km,
              and a sound-speed profile that changes with range between two
              profiles. The inputs are the same as those of the
              acoustic-validation figure, so the propagation shown here is
              the propagation that was verified.

  atl3        the equatorial-Atlantic site the policies are trained at
              (0 N, 10 W): 15 Hz as in the training runs, sound speed from
              CMEMS temperature and salinity, GEBCO seabed, sediment from the
              library's global sediment database. Nothing is idealised.

It feeds the propagation-cases figure of the paper. Each panel is saved as
its own file under ``case_propagation/`` for LaTeX subfigures:

  ssp_reference / ssp_atl3   sound-speed structure
  pl_reference  / pl_atl3    the parabolic-equation propagation-loss field
  coupled_two_case           the same four panels as one 2x2 composite

and the arrays behind them are written to ``reference.npz`` and ``atl3.npz``
in the same directory (``--cache-only`` writes these without drawing).

Reads the CMEMS window about ATL3 (the wide window when it has been fetched,
otherwise the narrow one; ``fetch-cmems``) and the ATL3 GEBCO subset
(``fetch-gebco-atl3``). :data:`ATL3`, :func:`atl3_slice` and :func:`run_pl`
are used by the detection-model and time-sequenced figures, which draw the
same ocean. Light: two parabolic-equation solutions, well under a minute.

    python -m experiments.paper_a run fig-case-propagation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from ..numerics import DZ_COEFF
from ..style import (
    COLUMN_WIDTH_IN,
    PL_CMAP,
    PL_LABEL,
    PL_TICKS,
    PL_VMAX,
    PL_VMIN,
    TEXT_WIDTH_IN,
    apply_style,
    depth_axis_km,
    save_panel,
    sensible_colorbar_ticks,
)

GROUP = "case_propagation"

# Canonical markers, shared with every other figure in the paper.
_SOURCE_MARKER_COLOUR = "#D81B60"
_SEABED_HATCH = "////"
_SEABED_COLOUR = "#8D6E63"

# ── Case 1: the RAM canonical range-dependent case ────────────────────
# Identical inputs to figures/acoustic_validation.py (tests/data/tl_ref_correct.line
# is the RAM solution these reproduce).
REFERENCE = dict(
    freq=50.0,
    source_depth=50.0,
    receiver_depth=50.0,
    max_range=50_000.0,
    max_depth=500.0,
    # Range-dependent sound-speed profile: two profiles, at r = 0 and r = 25 km.
    z_ss=np.array([0.0, 100.0, 400.0]),
    rp_ss=np.array([0.0, 25_000.0]),
    cw=np.array([[1480.0, 1530.0], [1520.0, 1530.0], [1530.0, 1530.0]]),
    # Seabed sloping 200 -> 400 m over the first 40 km.
    bathy_ranges=np.array([0.0, 40_000.0]),
    bathy_depths=np.array([200.0, 400.0]),
    cb=1368.0,
    rhob=1.5,
    attn=0.5,
)

# ── Case 2: the ATL3 training site ────────────────────────────────────
ATL3 = dict(
    freq=15.0,  # the training runs' source frequency
    source_depth=50.0,
    # 500 m: deep enough to couple into the sound channel whose axis sits
    # near 770 m, which is where the interesting propagation is.  A
    # receiver in the top 100 m sits above the channel and sees little
    # but the near field and one convergence zone.
    receiver_depth=500.0,
    # 70 km, matching the detection-model figure so both ATL3 figures
    # are read on one extent.  The training domain is the
    # first 40 km of it.
    max_range=70_000.0,
    lat=0.0,
    lon=-10.0,
    n_range=201,
)

_CMEMS_HINT = "Run: python -m experiments.paper_a run fetch-cmems"
_GEBCO_HINT = "Run: python -m experiments.paper_a run fetch-gebco-atl3"

# pyRAM marching grid: MARLIN's wavelength-scaled range step and Pade order,
# with the converged depth step of the evaluations (see ``numerics``).
_DR_COEFF, _DZ_COEFF, _NP = 2.0, DZ_COEFF, 8


def _cmems_dir() -> Path:
    """The CMEMS window to read.

    Prefers the wide (2.6 deg) window, which reaches far enough east for the
    ~99 km radial solution a 70 km square domain needs; falls back to the
    narrow 1.6 deg window when only that has been fetched.
    """
    if (paths.CMEMS_WIDE_WINDOW / "temp.nc").exists():
        return paths.CMEMS_WIDE_WINDOW
    paths.require(paths.CMEMS_WINDOW / "temp.nc", _CMEMS_HINT)
    paths.require(paths.CMEMS_WINDOW / "sal.nc", _CMEMS_HINT)
    return paths.CMEMS_WINDOW


# ── Reference case ────────────────────────────────────────────────────


def reference_slice():
    """OceanSlice for the RAM canonical case, on its own range-dependent sound-speed profile."""
    from marlin.ocean.base import OceanSlice

    sc = REFERENCE
    nr = 400
    ranges = np.linspace(0.0, sc["max_range"], nr)
    depths = np.linspace(0.0, sc["max_depth"], 250)

    # Interpolate the two RAM profiles onto the modelling grid: in depth
    # within each profile, then linearly in range between them (RAM holds
    # the last profile beyond its range, which np.interp reproduces).
    prof = np.stack(
        [np.interp(depths, sc["z_ss"], sc["cw"][:, k]) for k in range(sc["cw"].shape[1])]
    )  # (n_profiles, nz)
    w = np.clip((ranges - sc["rp_ss"][0]) / (sc["rp_ss"][1] - sc["rp_ss"][0]), 0.0, 1.0)[:, None]
    ss_2d = (1.0 - w) * prof[0][None, :] + w * prof[1][None, :]

    bathy = np.interp(ranges, sc["bathy_ranges"], sc["bathy_depths"])
    rr, zz = np.meshgrid(ranges, depths, indexing="ij")

    return (
        OceanSlice(
            sound_speeds=ss_2d,
            ranges=ranges,
            depths=depths,
            bathymetry=bathy,
            density=np.full(nr, sc["rhob"]),
            ssr=np.full(nr, sc["cb"] / 1500.0),
            attenuation=np.full(nr, sc["attn"]),
            source_depth=sc["source_depth"],
            receiver_depth=sc["receiver_depth"],
            total_range=sc["max_range"],
            rr_mesh=rr,
            zz_mesh=zz,
        ),
        depths,
        prof,
        bathy,
        ranges,
    )


# ── ATL3 case ─────────────────────────────────────────────────────────


def atl3_slice(
    max_range: float | None = None,
    n_range: int | None = None,
    source_depth: float | None = None,
    receiver_depth: float | None = None,
):
    """OceanSlice for the ATL3 site, from the CMEMS window, the GEBCO subset
    and the library's sediment database.

    Mirrors marlin.ocean.real.RealOcean: Mackenzie sound speed from CMEMS
    potential temperature via the TEOS-10 in-situ conversion, and the
    profile held at its deepest valid CMEMS value below that level (the
    same forward-fill RealOcean._load_hydrography applies).

    Public because the detection-model and time-sequenced figures build the
    same environment at their own ranges; keeping one builder keeps the
    three figures on one ocean. Arguments left at ``None`` take the value in
    :data:`ATL3`.

    Returns ``(slice, depths, sound_speed[range, depth], bathymetry, ranges,
    band, meta)``: ``band`` is the 5th and 95th percentile of the sound speed
    at the site over the record, ``meta`` the sediment properties and the
    depths at which the CMEMS columns run out of data.
    """
    import xarray as xr

    from marlin.ocean.base import OceanSlice
    from marlin.ocean.sediment import SedimentDB
    from marlin.ocean.sound_speed import mackenzie_ssp_from_potential

    sc = dict(ATL3)
    if max_range is not None:
        sc["max_range"] = float(max_range)
    if n_range is not None:
        sc["n_range"] = int(n_range)
    if source_depth is not None:
        sc["source_depth"] = float(source_depth)
    if receiver_depth is not None:
        sc["receiver_depth"] = float(receiver_depth)
    cmems_dir = _cmems_dir()
    gebco_path = paths.require(paths.GEBCO_ATL3, _GEBCO_HINT)
    ds_t = xr.open_dataset(cmems_dir / "temp.nc")
    ds_s = xr.open_dataset(cmems_dir / "sal.nc")
    z_cmems = ds_t["depth"].values

    # Transect running east from the site.
    deg_per_m = 1.0 / (111_320.0 * np.cos(np.deg2rad(sc["lat"])))
    lons = (
        sc["lon"] + np.arange(sc["n_range"]) * (sc["max_range"] / (sc["n_range"] - 1)) * deg_per_m
    )
    ranges = np.linspace(0.0, sc["max_range"], sc["n_range"])

    # Fail loudly if the transect leaves the cached window: xarray would
    # otherwise return NaN off the edge, the depth-wise fill below cannot
    # repair an all-NaN column, and pyRAM would return a silently NaN field.
    lon_lo, lon_hi = float(ds_t["longitude"].min()), float(ds_t["longitude"].max())
    if lons.min() < lon_lo or lons.max() > lon_hi:
        raise ValueError(
            f"ATL3 transect spans {lons.min():.3f}..{lons.max():.3f} degE but the "
            f"cached CMEMS window covers {lon_lo:.3f}..{lon_hi:.3f}. "
            f"Reduce max_range (currently {sc['max_range'] / 1000:.0f} km) or "
            f"fetch the wide window (python -m experiments.paper_a run fetch-cmems)."
        )

    T_site = ds_t["thetao"].sel(latitude=sc["lat"], longitude=sc["lon"], method="nearest")
    S_site = ds_s["so"].sel(latitude=sc["lat"], longitude=sc["lon"], method="nearest")

    # Median over the four-year record: the climatological profile, about
    # which the training run's per-episode draws scatter.
    T = ds_t["thetao"].sel(latitude=sc["lat"], method="nearest").median(dim="time")
    S = ds_s["so"].sel(latitude=sc["lat"], method="nearest").median(dim="time")
    T_line = T.interp(longitude=("r", lons)).values  # (nz, nr)
    S_line = S.interp(longitude=("r", lons)).values

    # CMEMS masks each column below its own model bathymetry, so the depth
    # at which data runs out varies along the transect.  Fill each column
    # from its own last valid level, exactly as RealOcean does, and hold
    # temperature and salinity rather than sound speed: the Mackenzie depth
    # term then supplies the pressure gradient at the true depth.
    #
    # Holding T and S is what makes per-column filling safe.  Holding sound
    # speed instead leaves neighbouring columns pinned to values from levels
    # hundreds of metres apart and manufactures a 10-15 m/s lateral gradient;
    # holding T and S costs 0.36 m/s, comparable to the 0.5 m/s the field
    # varies by above the floor, so no common floor is needed and no column
    # has to give up data it actually has.
    ok = np.isfinite(T_line) & np.isfinite(S_line)
    k_last = ok.sum(axis=0) - 1  # per-column deepest valid level
    for j in range(T_line.shape[1]):
        k = int(k_last[j])
        T_line[k + 1 :, j] = T_line[k, j]
        S_line[k + 1 :, j] = S_line[k, j]

    # Depths between which columns run out of data: the shallowest column
    # stops at z_valid_min, the deepest at z_valid_max.  Both are returned
    # because there is no single depth at which the profile stops being an
    # observation.
    z_valid_min = float(z_cmems[k_last.min()])
    z_valid_max = float(z_cmems[k_last.max()])
    z_valid = z_valid_min

    D = np.broadcast_to(z_cmems[:, None], T_line.shape)
    c_line = mackenzie_ssp_from_potential(T_line, S_line, D, sc["lat"])  # (nz, nr)
    k_floor = int(k_last[0])  # the site's own column

    # Envelope of the per-episode draws: sound speed over the whole record,
    # subsampled weekly, at the site.  This is the variability the training
    # runs sample at reset, and it is what the shaded band reports.
    step = 7
    T_rec = T_site.values[::step].copy()  # (nt, nz)
    S_rec = S_site.values[::step].copy()
    T_rec[:, k_floor + 1 :] = T_rec[:, k_floor][:, None]
    S_rec[:, k_floor + 1 :] = S_rec[:, k_floor][:, None]
    D_rec = np.broadcast_to(z_cmems[None, :], T_rec.shape)
    c_rec = mackenzie_ssp_from_potential(T_rec, S_rec, D_rec, sc["lat"])
    with np.errstate(invalid="ignore"):
        c_lo, c_hi = np.nanpercentile(c_rec, [5, 95], axis=0)
    ds_t.close()
    ds_s.close()

    # GEBCO seabed along the same transect.
    ds_g = xr.open_dataset(gebco_path)
    elev = ds_g["elevation"].interp(lat=sc["lat"], lon=("r", lons), method="linear").values
    ds_g.close()
    bathy = -np.asarray(elev, dtype=float)

    # Model to just below the deepest seabed point.
    max_depth = float(np.ceil(bathy.max() / 100.0) * 100.0)
    depths = np.linspace(0.0, max_depth, 400)
    ss_2d = np.empty((sc["n_range"], depths.size))
    for j in range(sc["n_range"]):
        ss_2d[j] = np.interp(depths, z_cmems, c_line[:, j])

    sed = SedimentDB().get_properties(sc["lat"], sc["lon"])
    rr, zz = np.meshgrid(ranges, depths, indexing="ij")

    slice_ = OceanSlice(
        sound_speeds=ss_2d,
        ranges=ranges,
        depths=depths,
        bathymetry=bathy,
        density=np.full(sc["n_range"], sed.density),
        ssr=np.full(sc["n_range"], sed.ssr),
        attenuation=np.full(sc["n_range"], sed.attenuation),
        source_depth=sc["source_depth"],
        receiver_depth=sc["receiver_depth"],
        total_range=sc["max_range"],
        rr_mesh=rr,
        zz_mesh=zz,
    )
    band = np.stack([np.interp(depths, z_cmems, c_lo), np.interp(depths, z_cmems, c_hi)])
    meta = dict(
        sediment=sed.name,
        max_depth=max_depth,
        z_valid=z_valid,
        z_valid_min=z_valid_min,
        z_valid_max=z_valid_max,
        density=sed.density,
        ssr=sed.ssr,
        attenuation=sed.attenuation,
    )
    return slice_, depths, ss_2d, bathy, ranges, band, meta


# ── Propagation ───────────────────────────────────────────────────────


def run_pl(ocean_slice, freq, source_depth, receiver_depth, max_range, max_depth):
    """One parabolic-equation solution over ``ocean_slice`` on the marching
    grid of this module; returns the model's result (``pl_grid``, ``ranges``,
    ``depths``, ``pl_at_receiver``, ``runtime_s``)."""
    from marlin.acoustics.pyram import PyRAMModel

    model = PyRAMModel(
        dr_coeff=_DR_COEFF,
        dz_coeff=_DZ_COEFF,
        ndr=1,
        ndz=1,
        np_=_NP,
        max_range_m=max_range,
        max_depth_m=max_depth,
    )
    return model.run(ocean_slice, freq, source_depth, receiver_depth)


def compute_cases() -> dict:
    """Solve both cases and return everything the panels need."""
    print("  Reference case (RAM canonical, 50 Hz) ...")
    ref_slice, ref_z, ref_prof, ref_bathy, ref_r = reference_slice()
    ref = run_pl(
        ref_slice,
        REFERENCE["freq"],
        REFERENCE["source_depth"],
        REFERENCE["receiver_depth"],
        REFERENCE["max_range"],
        REFERENCE["max_depth"],
    )
    print(f"    {ref.runtime_s:.2f} s, PL at receiver = {ref.pl_at_receiver:.1f} dB")

    print("  ATL3 case (real ocean, 15 Hz) ...")
    a_slice, a_z, a_ss, a_bathy, a_r, a_band, a_meta = atl3_slice()
    atl3 = run_pl(
        a_slice,
        ATL3["freq"],
        ATL3["source_depth"],
        ATL3["receiver_depth"],
        ATL3["max_range"],
        a_meta["max_depth"],
    )
    print(f"    {atl3.runtime_s:.2f} s, PL at receiver = {atl3.pl_at_receiver:.1f} dB")
    print(
        f"    seabed {a_bathy.min():.0f}-{a_bathy.max():.0f} m, "
        f"sediment {a_meta['sediment']} "
        f"(rho={a_meta['density']}, ssr={a_meta['ssr']}, "
        f"attn={a_meta['attenuation']}), "
        f"CMEMS valid to {a_meta['z_valid_min']:.0f}-{a_meta['z_valid_max']:.0f} m "
        f"(varies with the CMEMS model seabed)"
    )
    a_mid = np.median(a_ss, axis=0)
    print(
        f"    channel axis {a_z[int(np.argmin(a_mid))]:.0f} m, "
        f"c_min {a_mid.min():.1f}, c_surface {a_mid[0]:.1f} m/s"
    )

    return dict(
        reference=dict(
            depths=ref_z,
            profiles=ref_prof,
            prof_ranges=REFERENCE["rp_ss"],
            bathy=ref_bathy,
            bathy_ranges=ref_r,
            pl=ref.pl_grid,
            pl_ranges=ref.ranges,
            pl_depths=ref.depths,
            source_depth=REFERENCE["source_depth"],
            max_depth=REFERENCE["max_depth"],
            freq=REFERENCE["freq"],
        ),
        atl3=dict(
            depths=a_z,
            ss_2d=a_ss,
            band=a_band,
            bathy=a_bathy,
            bathy_ranges=a_r,
            pl=atl3.pl_grid,
            pl_ranges=atl3.ranges,
            pl_depths=atl3.depths,
            source_depth=ATL3["source_depth"],
            max_depth=a_meta["max_depth"],
            z_valid=a_meta["z_valid"],
            z_valid_min=a_meta["z_valid_min"],
            z_valid_max=a_meta["z_valid_max"],
            freq=ATL3["freq"],
            meta=a_meta,
        ),
    )


# ── Panels ────────────────────────────────────────────────────────────


def _draw_seabed(ax, ranges_km, bathy, y_bottom):
    """Fill below the (possibly range-dependent) seabed."""
    ax.fill_between(
        ranges_km,
        bathy,
        y_bottom,
        facecolor=_SEABED_COLOUR,
        edgecolor="black",
        hatch=_SEABED_HATCH,
        linewidth=0.4,
        zorder=3,
    )


def _pl_panel(ax, d, *, ylabel=True, cut_depth=None, cut_label=None):
    """Propagation loss field.

    ``cut_depth`` draws a horizontal rule at that depth, marking where a
    line plot elsewhere in the paper takes its cut through this field.
    """
    im = ax.pcolormesh(
        d["pl_ranges"] / 1000.0,
        d["pl_depths"],
        d["pl"].T,
        cmap=PL_CMAP,
        vmin=PL_VMIN,
        vmax=PL_VMAX,
        shading="auto",
        rasterized=True,
    )
    y_bottom = d["max_depth"] * 1.06
    _draw_seabed(ax, d["bathy_ranges"] / 1000.0, d["bathy"], y_bottom)

    if cut_depth is not None:
        ax.axhline(cut_depth, color="white", lw=1.0, ls=(0, (4, 2)), zorder=5)
        if cut_label:
            ax.annotate(
                cut_label,
                xy=(0.985, cut_depth),
                xycoords=("axes fraction", "data"),
                xytext=(0, 3),
                textcoords="offset points",
                fontsize=6,
                color="white",
                ha="right",
                va="bottom",
                zorder=6,
            )

    ax.plot(
        0.0,
        d["source_depth"],
        marker="*",
        color=_SOURCE_MARKER_COLOUR,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linestyle="",
        ms=11,
        zorder=7,
    )
    ax.set_xlim(0.0, d["pl_ranges"][-1] / 1000.0)
    ax.set_ylim(y_bottom, 0)
    ax.set_xlabel("Range (km)")
    depth_axis_km(ax, "Depth (km)" if ylabel else "")
    return im


def _ssp_panel_reference(ax, d, *, ylabel=True):
    """Both RAM profiles, so the range dependence is explicit."""
    styles = [
        ("black", "-", f"$r = {d['prof_ranges'][0] / 1000:.0f}$ km"),
        ("#4C72B0", "--", f"$r \\geq {d['prof_ranges'][1] / 1000:.0f}$ km"),
    ]
    for prof, (colour, ls, label) in zip(d["profiles"], styles, strict=True):
        ax.plot(prof, d["depths"], color=colour, linestyle=ls, linewidth=1.4, label=label)
    ax.plot(
        d["profiles"][0][np.argmin(np.abs(d["depths"] - d["source_depth"]))],
        d["source_depth"],
        marker="*",
        color=_SOURCE_MARKER_COLOUR,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linestyle="",
        ms=11,
        zorder=5,
    )
    ax.legend(fontsize=6, loc="lower left", frameon=False)
    ax.set_ylim(d["max_depth"] * 1.06, 0)
    ax.set_xlabel("Sound speed (m s$^{-1}$)")
    depth_axis_km(ax, "Depth (km)" if ylabel else "")


def _ssp_panel_atl3(ax, d, *, ylabel=True):
    """Median site profile, with the record envelope the run draws from."""
    mid = np.median(d["ss_2d"], axis=0)
    lo, hi = d["band"]
    z = d["depths"]
    z_first = d["z_valid_min"]
    bed_min, bed_max = float(d["bathy"].min()), float(d["bathy"].max())
    y_bottom = bed_max * 1.02

    # The record envelope only means something where every column still has
    # data; below z_first the draws start collapsing onto held values.
    obs = z <= z_first
    ax.fill_betweenx(
        z[obs],
        lo[obs],
        hi[obs],
        color="#4C72B0",
        alpha=0.35,
        lw=0,
        label="5\u201395th pct, CMEMS record",
    )

    # The seabed varies along the transect, so it is a band rather than a
    # line: hatched between the shallowest and deepest GEBCO soundings,
    # solid below the deepest, matching the section panels.
    # Between the two soundings the column is water at some ranges and rock
    # at others, so that band is translucent and the profile stays visible
    # through it; below the deepest sounding it is rock everywhere.
    ax.axhspan(
        bed_min,
        bed_max,
        facecolor=_SEABED_COLOUR,
        alpha=0.30,
        edgecolor="black",
        hatch=_SEABED_HATCH,
        linewidth=0.4,
        zorder=1,
    )
    ax.axhspan(
        bed_max,
        y_bottom,
        facecolor=_SEABED_COLOUR,
        edgecolor="black",
        hatch=_SEABED_HATCH,
        linewidth=0.4,
        zorder=3,
    )
    ax.annotate(
        f"GEBCO seabed, {bed_min:.0f}\u2013{bed_max:.0f} m",
        xy=(0.03, bed_min),
        xycoords=("axes fraction", "data"),
        xytext=(0, -3),
        textcoords="offset points",
        fontsize=6,
        color="#4A3728",
        va="bottom",
        ha="left",
        zorder=6,
    )

    # Solid where the profile is an observation, dashed where it is the
    # held-T,S continuation, so the line itself says where CMEMS ran out
    # without needing its own rules on the axis.
    ax.plot(
        mid[obs], z[obs], color="black", linewidth=1.4, zorder=4, label="Median profile, observed"
    )
    tail = z >= z_first
    ax.plot(
        mid[tail],
        z[tail],
        color="black",
        linewidth=1.2,
        zorder=4,
        ls=(0, (3, 2)),
        label="Median profile, modelled",
    )

    axis_idx = int(np.argmin(mid))
    z_axis = z[axis_idx]
    ax.axhline(z_axis, color="#31527A", lw=0.7, ls=":", zorder=2)
    ax.annotate(
        f"channel axis, {z_axis:.0f} m",
        xy=(0.97, z_axis),
        xycoords=("axes fraction", "data"),
        xytext=(0, 4),
        textcoords="offset points",
        fontsize=6,
        color="#31527A",
        va="bottom",
        ha="right",
    )

    ax.plot(
        mid[np.argmin(np.abs(z - d["source_depth"]))],
        d["source_depth"],
        marker="*",
        color=_SOURCE_MARKER_COLOUR,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linestyle="",
        ms=11,
        zorder=5,
    )
    # Framed: the upper left is the clearest corner but the profile still
    # passes through it, so the entries need something to read against.
    ax.legend(
        fontsize=5.5,
        loc="upper left",
        frameon=True,
        framealpha=0.85,
        edgecolor="none",
        borderpad=0.3,
        labelspacing=0.35,
    )
    ax.set_ylim(y_bottom, 0)
    ax.set_xlabel("Sound speed (m s$^{-1}$)")
    depth_axis_km(ax, "Depth (km)" if ylabel else "")


def plot_coupled_two_case(data: dict) -> plt.Figure:
    """The 2x2 composite: sound speed over propagation loss, Reference left, ATL3 right."""
    from matplotlib.gridspec import GridSpec

    apply_style()
    fig = plt.figure(figsize=(TEXT_WIDTH_IN * 0.88, TEXT_WIDTH_IN * 0.68))
    gs = GridSpec(
        nrows=2,
        ncols=5,
        width_ratios=[1.0, 0.04, 0.22, 1.0, 0.04],
        height_ratios=[1.0, 1.0],
        hspace=0.55,
        wspace=0.26,
        left=0.085,
        right=0.925,
        top=0.92,
        bottom=0.11,
    )

    ref, atl3 = data["reference"], data["atl3"]

    ax = fig.add_subplot(gs[0, 0])
    _ssp_panel_reference(ax, ref)
    ax.set_title(f"Reference case ({ref['freq']:.0f} Hz)")

    ax = fig.add_subplot(gs[0, 3])
    _ssp_panel_atl3(ax, atl3)
    ax.set_title(f"ATL3 case ({atl3['freq']:.0f} Hz)")

    for d, col, cbar_col, ylab in ((ref, 0, 1, True), (atl3, 3, 4, False)):
        ax = fig.add_subplot(gs[1, col])
        im = _pl_panel(ax, d, ylabel=ylab)
        cbar = fig.colorbar(im, cax=fig.add_subplot(gs[1, cbar_col]))
        cbar.ax.set_title("PL\n(dB)", pad=6)
        sensible_colorbar_ticks(cbar, ticks=PL_TICKS, decimals=0)

    return fig


# The four standalone panels are laid out by LaTeX subcaptions, so they
# share one inner geometry: the axes and the colour-bar strip sit at fixed
# rectangles and the panels align as a grid on the page regardless of how
# wide each one's tick labels are.  Same approach as figures/detection_model.py.
# Height is deliberately under the panel width: two rows of these plus
# their subcaptions and the caption below must fit one page, or LaTeX
# defers the float to the end of the document.
_PANEL_SIZE = (COLUMN_WIDTH_IN, COLUMN_WIDTH_IN * 0.72)
_SSP_RECT = (0.20, 0.215, 0.74, 0.74)
_MAP_RECT = (0.20, 0.215, 0.60, 0.74)
_CBAR_RECT = (0.825, 0.215, 0.032, 0.74)


def _ssp_standalone(panel_fn, d):
    apply_style()
    fig = plt.figure(figsize=_PANEL_SIZE)
    ax = fig.add_axes(_SSP_RECT)
    panel_fn(ax, d)
    return fig


def plot_ssp_reference(data):
    """Standalone panel: the two sound-speed profiles of the Reference case."""
    return _ssp_standalone(_ssp_panel_reference, data["reference"])


def plot_ssp_atl3(data):
    """Standalone panel: the ATL3 median profile and the envelope of the record."""
    return _ssp_standalone(_ssp_panel_atl3, data["atl3"])


def _standalone_pl(d, *, cut_depth=None, cut_label=None):
    apply_style()
    fig = plt.figure(figsize=_PANEL_SIZE)
    ax = fig.add_axes(_MAP_RECT)
    cax = fig.add_axes(_CBAR_RECT)
    im = _pl_panel(ax, d, cut_depth=cut_depth, cut_label=cut_label)
    cbar = fig.colorbar(im, cax=cax, label=PL_LABEL)
    sensible_colorbar_ticks(cbar, ticks=PL_TICKS, decimals=0)
    return fig


def cache_data_to_npz(npz_dir, data: dict) -> Path:
    """Write each case's arrays to ``<npz_dir>/<case>.npz``."""
    npz_dir = Path(npz_dir)
    npz_dir.mkdir(parents=True, exist_ok=True)
    for key, d in data.items():
        out = npz_dir / f"{key}.npz"
        np.savez(out, **{k: v for k, v in d.items() if k != "meta"})
        print(f"    -> {out}")
    return npz_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-case-propagation",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="solve both cases and write the NPZ files without drawing the panels",
    )
    args = parser.parse_args(argv)

    apply_style()
    data = compute_cases()
    cache_data_to_npz(paths.output_dir(GROUP), data)

    if args.cache_only:
        return

    save_panel(plot_coupled_two_case(data), GROUP, "coupled_two_case")
    save_panel(plot_ssp_reference(data), GROUP, "ssp_reference")
    save_panel(plot_ssp_atl3(data), GROUP, "ssp_atl3")
    # The reference panel carries a rule at the receiver depth, which is
    # where the curves of the solver-verification figure cut this field.
    save_panel(
        _standalone_pl(
            data["reference"],
            cut_depth=REFERENCE["receiver_depth"],
            cut_label=f"receiver, {REFERENCE['receiver_depth']:.0f} m",
        ),
        GROUP,
        "pl_reference",
    )
    save_panel(_standalone_pl(data["atl3"]), GROUP, "pl_atl3")
    print("  done")


if __name__ == "__main__":
    main()
