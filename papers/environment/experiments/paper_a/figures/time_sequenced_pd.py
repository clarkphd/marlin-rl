"""Detection region of an AUV that approaches a stationary source at ATL3.

The settings are those of the search task: a 44 x 44 km area with a flat
seabed at 4924 m, clay, and the median of the 179 sound-speed profiles of the
training pool (the Range-independent setting); a stationary 15 Hz source at
500 m with a source level of 190 dB in 90 dB of noise; the threshold detection
model at an SNR of 10 dB; an AUV at 1 m/s with 500 s steps, and an arrival
radius of 3 km. The solver steps are those of the task: two wavelengths in
range and an eighth of a wavelength in depth, with eight Pade terms.

One choice is made for the figure: the AUV holds 500 m, the source depth, on a
straight approach from 28 km. At the starting depth of 100 m the source is
detectable only within 5.6 km and beyond 47 km, so the approach would show no
return of detection inside the area. At 500 m it shows detection, the shadow
zone, and detection again.

In the Range-independent setting the loss between two depths at a given
horizontal range is the same whichever end is the source (reciprocity). One
parabolic-equation solution from the AUV's depth therefore gives the region
around the AUV in which a source would be detected. That region moves with the
AUV while the source stays fixed. The SNR timeline is sampled at every 500 s
step, as the agent's sensor history is.

It feeds the time-sequenced detection figure of the paper. Each panel is its
own file under ``time_sequenced_pd/``: ``birdseye_t1..4``,
``rangedepth_t1..4`` and ``timeline``.

Reads the wide CMEMS window about ATL3 (``fetch-cmems``), the ATL3 GEBCO
subset (``fetch-gebco-atl3``) and the profile pool shipped under
``inputs/``. Light: one parabolic-equation solution to 64 km, under a minute.

    python -m experiments.paper_a run fig-time-sequenced-pd
"""

from __future__ import annotations

import argparse
import time

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from ..style import (
    EASTING_LABEL,
    MARKER_SOURCE,
    MARKER_START,
    NORTHING_LABEL,
    PD_CMAP,
    PD_LABEL,
    TEXT_WIDTH_IN,
    apply_style,
    depth_axis_km,
    save_panel,
    sensible_colorbar_ticks,
)
from .case_propagation import atl3_slice

GROUP = "time_sequenced_pd"

# Task values ---------------------------------------------------------------
_SL = 190.0  # source level, dB re 1 uPa m
_NL = 90.0  # noise spectral density level, dB re 1 uPa/Hz^1/2
_FREQ_HZ = 15.0
_SNR0_DB = 10.0  # threshold detection model operating point
_SOURCE_Z = 500.0
_FLAT_SEABED_M = 4924.0
_SPEED_MS = 1.0
_STEP_S = 500.0
_ARRIVAL_M = 3000.0
_DOMAIN_KM = 44.0
_PE = dict(dr_coeff=2.0, dz_coeff=0.125, np_=8)

# Figure choices ------------------------------------------------------------
_AUV_Z = 500.0  # held at the source depth (see docstring)
_SOURCE_XY = np.array([30.0, 30.0]) * 1000.0
_START_RANGE_M = 28_000.0
_DIR = np.array([1.0, 1.0]) / np.sqrt(2.0)  # approach along the diagonal
_START_XY = _SOURCE_XY - _START_RANGE_M * _DIR
_DURATION_S = (_START_RANGE_M - _ARRIVAL_M) / _SPEED_MS  # arrival after 6.94 h
_SNAP_H = np.array([0.0, 2.0, 4.0, 6.0])
_NGRID = 221  # 200 m map spacing
_MAX_SOLVE_RANGE_M = 64_000.0  # beyond the farthest corner from any track point
_N_RANGE = 1280  # 50 m output spacing
_SECTION_RANGE_KM = 32.0

_CACHE: dict[str, np.ndarray] = {}


def _solve() -> None:
    """One solution from the depth of the AUV; reciprocity gives its detection region."""
    if _CACHE:
        return
    from marlin.acoustics.pyram import PyRAMModel

    sl, _z, _ss, _b, _r, _band, meta = atl3_slice(
        max_range=_MAX_SOLVE_RANGE_M,
        n_range=_N_RANGE,
        source_depth=_AUV_Z,
        receiver_depth=_SOURCE_Z,
    )
    pool = np.load(
        paths.require(
            paths.PROFILE_POOL, "It ships with the repository under experiments/paper_a/inputs/."
        )
    )
    profile = np.interp(sl.depths, pool["depths"], pool["median"])
    sl.sound_speeds = np.broadcast_to(profile, sl.sound_speeds.shape).copy()
    sl.bathymetry = np.full_like(sl.bathymetry, _FLAT_SEABED_M)
    model = PyRAMModel(**_PE, max_range_m=_MAX_SOLVE_RANGE_M, max_depth_m=meta["max_depth"])
    t0 = time.perf_counter()
    res = model.run(sl, _FREQ_HZ, _AUV_Z, _SOURCE_Z)
    _CACHE["dt"] = np.array(time.perf_counter() - t0)
    r = np.asarray(res.ranges, dtype=float)
    z = np.asarray(res.depths, dtype=float)
    grid = np.asarray(res.pl_grid, dtype=float)  # (Nr, Nz)
    good = r > 0
    r, grid = r[good], grid[good]
    grid = np.where(np.isfinite(grid), grid, 300.0)  # below the seabed or masked: no detection
    zi = int(np.argmin(np.abs(z - _SOURCE_Z)))
    _CACHE.update(r=r, z=z, grid=grid, pl=grid[:, zi])


def _snr_at(dist_m: np.ndarray) -> np.ndarray:
    _solve()
    pl = np.interp(np.maximum(dist_m, _CACHE["r"][0]), _CACHE["r"], _CACHE["pl"])
    return _SL - _NL - pl


def _detect(snr: np.ndarray) -> np.ndarray:
    return (snr >= _SNR0_DB).astype(float)


def _auv_xy(t_s: np.ndarray) -> np.ndarray:
    return _START_XY[None, :] + (_SPEED_MS * np.asarray(t_s))[:, None] * _DIR[None, :]


def _map(auv_xy: np.ndarray):
    xs = np.linspace(0.0, _DOMAIN_KM * 1000.0, _NGRID)
    xx, yy = np.meshgrid(xs, xs, indexing="xy")
    dist = np.hypot(xx - auv_xy[0], yy - auv_xy[1])
    return _detect(_snr_at(dist)), xs


def _track():
    t = np.linspace(0.0, _DURATION_S, 400)
    return _auv_xy(t)


def _steps():
    """SNR at the AUV at the end of every 500 s step, until arrival."""
    t = np.arange(0.0, _DURATION_S + 1e-6, _STEP_S)
    xy = _auv_xy(t)
    dist = np.hypot(*(xy - _SOURCE_XY).T)
    return t / 3600.0, _snr_at(dist), dist


# ── Panels ────────────────────────────────────────────────────────────────

_MAP_ROW_IN = TEXT_WIDTH_IN - 0.04
_MAP_LEFT_IN = 0.40
_MAP_GAP_L_IN, _MAP_GAP_R_IN = 0.06, 0.09
_MAP_CBAR_PAD_IN, _MAP_CBAR_W_IN = 0.08, 0.10
_MAP_CBAR_IN = 0.60
_MAP_BOTTOM_IN, _MAP_TOP_IN = 0.38, 0.07
_N = len(_SNAP_H)
_MAP_IN = (
    _MAP_ROW_IN - _MAP_LEFT_IN - _MAP_CBAR_IN - (_N - 1) * (_MAP_GAP_L_IN + _MAP_GAP_R_IN)
) / _N
_SECTION_PLOT_IN = (TEXT_WIDTH_IN - 0.62, 0.6)
_SECTION_LEFT_IN, _SECTION_TOP_IN = 0.55, 0.05
_TRACK_FX = [pe.Stroke(linewidth=2.2, foreground="0.15"), pe.Normal()]


def _panel_map(k: int, t_h: float) -> None:
    pxy = _auv_xy(np.array([t_h * 3600.0]))[0]
    det, xs = _map(pxy)
    first, last = k == 1, k == _N
    left = _MAP_LEFT_IN if first else _MAP_GAP_L_IN
    right = _MAP_CBAR_IN if last else _MAP_GAP_R_IN
    fw, fh = left + _MAP_IN + right, _MAP_BOTTOM_IN + _MAP_IN + _MAP_TOP_IN
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([left / fw, _MAP_BOTTOM_IN / fh, _MAP_IN / fw, _MAP_IN / fh])
    im = ax.pcolormesh(
        xs / 1000.0,
        xs / 1000.0,
        det,
        cmap=PD_CMAP,
        vmin=0.0,
        vmax=1.0,
        shading="auto",
        rasterized=True,
    )
    tr = _track()
    ax.plot(
        tr[:, 0] / 1000.0,
        tr[:, 1] / 1000.0,
        color="white",
        linewidth=1.0,
        linestyle="--",
        zorder=5,
        path_effects=_TRACK_FX,
    )
    circ = plt.Circle(
        _SOURCE_XY / 1000.0,
        _ARRIVAL_M / 1000.0,
        fill=False,
        color="white",
        linewidth=0.8,
        linestyle=":",
        zorder=5,
    )
    ax.add_patch(circ)
    ax.scatter(*(_SOURCE_XY / 1000.0), **MARKER_SOURCE)
    ax.scatter(*(pxy / 1000.0), **MARKER_START)
    ticks = [0.0, 22.0, 44.0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlim(0.0, _DOMAIN_KM)
    ax.set_ylim(0.0, _DOMAIN_KM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(EASTING_LABEL, labelpad=1)
    if first:
        ax.set_ylabel(NORTHING_LABEL, labelpad=1)
    else:
        ax.set_yticklabels([])
    if last:
        cax = fig.add_axes(
            [
                (left + _MAP_IN + _MAP_CBAR_PAD_IN) / fw,
                _MAP_BOTTOM_IN / fh,
                _MAP_CBAR_W_IN / fw,
                _MAP_IN / fh,
            ]
        )
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(PD_LABEL, labelpad=2)
        sensible_colorbar_ticks(cb, ticks=[0.0, 1.0], labels=["0", "1"])
    save_panel(fig, GROUP, f"birdseye_t{k}")
    plt.close(fig)


def _panel_section(k: int, t_h: float) -> None:
    _solve()
    r, z, grid = _CACHE["r"], _CACHE["z"], _CACHE["grid"]
    det = _detect(_SL - _NL - grid)
    pxy = _auv_xy(np.array([t_h * 3600.0]))[0]
    dist_km = float(np.hypot(*(pxy - _SOURCE_XY))) / 1000.0
    last_row = k == _N
    bottom = 0.36 if last_row else 0.06
    pw, ph = _SECTION_PLOT_IN
    fw, fh = TEXT_WIDTH_IN, bottom + ph + _SECTION_TOP_IN
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes([_SECTION_LEFT_IN / fw, bottom / fh, pw / fw, ph / fh])
    ax.pcolormesh(
        r / 1000.0, z, det.T, cmap=PD_CMAP, vmin=0.0, vmax=1.0, shading="auto", rasterized=True
    )
    ax.fill_between(
        [0.0, _SECTION_RANGE_KM], _FLAT_SEABED_M, _FLAT_SEABED_M + 500.0, color="0.45", zorder=4
    )
    # No range track here: at 500 m it would hide the shadow band it is meant to show.
    ax.scatter(0.0, _AUV_Z, clip_on=False, **MARKER_START)
    ax.scatter(dist_km, _SOURCE_Z, **MARKER_SOURCE)
    ax.set_xlim(0.0, _SECTION_RANGE_KM)
    ax.set_ylim(_FLAT_SEABED_M + 200.0, 0.0)
    ax.set_yticks([0, 2000, 4000])
    ax.set_xticks(np.arange(0.0, _SECTION_RANGE_KM + 1.0, 4.0))
    ax.tick_params(labelsize=7)
    depth_axis_km(ax, None)
    ax.set_ylabel("Depth (km)", fontsize=8, labelpad=1)
    if last_row:
        ax.set_xlabel("Range from AUV (km)", fontsize=8, labelpad=1)
    else:
        ax.set_xticklabels([])
    print(f"    section t = {t_h:.0f} h: range {dist_km:.1f} km")
    save_panel(fig, GROUP, f"rangedepth_t{k}")
    plt.close(fig)


def _panel_timeline() -> None:
    t_h, snr, _ = _steps()
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 0.8))
    det = snr >= _SNR0_DB
    ax.plot(t_h, snr, color="#1F77B4", linewidth=0.8, zorder=3)
    ax.scatter(t_h[det], snr[det], s=6, color="#1F77B4", zorder=4, linewidths=0)
    ax.scatter(
        t_h[~det],
        snr[~det],
        s=6,
        facecolors="white",
        edgecolors="#1F77B4",
        linewidths=0.6,
        zorder=4,
    )
    ax.axhline(_SNR0_DB, color="grey", linestyle=":", linewidth=0.8)
    for tau in _SNAP_H:
        ax.axvline(tau, color="black", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_xlim(0.0, _DURATION_S / 3600.0)
    ax.set_ylim(-40.0, 40.0)
    ax.set_yticks([-40, 0, 40])
    ax.set_xlabel("Elapsed time (h)", fontsize=8, labelpad=1)
    ax.set_ylabel("SNR (dB)", fontsize=8, labelpad=1)
    ax.tick_params(labelsize=7)
    ax.grid(True, linewidth=0.3, alpha=0.3)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.42)
    save_panel(fig, GROUP, "timeline")
    plt.close(fig)


def _report() -> None:
    t_h, snr, dist = _steps()
    det = snr >= _SNR0_DB
    flips = np.flatnonzero(np.diff(det.astype(int)))
    print(
        f"  PE solve: {float(_CACHE['dt']):.2f} s; {len(t_h)} steps to arrival "
        f"({_DURATION_S / 3600.0:.2f} h); detected on {det.sum()} of them"
    )
    for f in flips:
        print(
            f"    detection {'lost' if det[f] else 'regained'} between "
            f"{dist[f] / 1000:.1f} and {dist[f + 1] / 1000:.1f} km "
            f"({t_h[f]:.2f}-{t_h[f + 1]:.2f} h)"
        )
    r, pl = _CACHE["r"], _CACHE["pl"]
    on = (_SL - _NL - pl) >= _SNR0_DB
    edges = r[1:][np.diff(on.astype(int)) != 0] / 1000.0
    print(
        f"  detection-limit crossings at the source depth below 32 km (km): "
        f"{np.round(edges[edges < 32.0], 2)}"
    )


def plot_panels() -> None:
    apply_style()
    _solve()
    for k, t_h in enumerate(_SNAP_H, start=1):
        _panel_map(k, float(t_h))
        _panel_section(k, float(t_h))
    _panel_timeline()
    _report()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-time-sequenced-pd",
        description=__doc__.split("\n\n")[0],
    )
    parser.parse_args(argv)
    print("Generating time-sequenced detection panels (4 maps, 4 sections, and the timeline)...")
    plot_panels()
    print("Done.")


if __name__ == "__main__":
    main()
