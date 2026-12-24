"""Shared physics helpers for the ATL3 propagation-loss methodology.

Implements:
  - Wenz (1962) noise spectrum (matches MARLIN3 marlin.noise.models.WenzNoise)
  - SL = 200 dB, 10 dB SNR threshold detection-range calculator
  - Logarithmic frequency stepping (10 Hz to 2 kHz)
  - TRUE climatological mean SSP (mean over all months × space in the ATL3
    box) used as the percentage-difference reference profile.
  - A SINGLE unified PE runner (`run_pyram_pe`) via MARLIN3's PyRAMModel, used
    for BOTH the per-sample sweep and the reference, so the % difference is a
    genuine like-for-like comparison. Depth step = lambda/8 (PE-accurate).

Methodology:
  * Express PL as percentage change vs the reference (mean-SSP) PL.
  * Calibrate R_max(f) on the mean SSP using the SNR budget.
  * Use the same depth bands as the ATL3 SSP-variability analysis.
"""
from __future__ import annotations

import json as _json
import os as _os
from pathlib import Path
import numpy as np

# ----- Calibration constants -----
SOURCE_LEVEL_DB = 190.0           # loud surface vessel; modern commercial ships
                                  # radiate 177-188 dB re 1 uPa @ 1 m broadband
                                  # (McKenna et al. 2012, JASA 131:92), 190 dB taken
                                  # as a conservative loud-target upper bound.
SNR_DETECTION_THRESHOLD_DB = 10.0
WENZ_SHIPPING_LEVEL = 4           # moderate shipping (default in MARLIN3)
WENZ_SEA_STATE = 3                # Beaufort 3 — calm-moderate

# Eight log-spaced frequencies (red to blue colour scale). The CORRECTED
# rerun drops 1 and 2 kHz, leaving the six
# frequencies 10/20/50/100/200/500 Hz; when the ATL3_FREQ_GRID_JSON override is
# set (below) FREQUENCIES_HZ is reset to exactly that file's frequency keys.
FREQUENCIES_HZ = np.array([10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0])

# ATL3 region average bathymetry (deep equatorial Atlantic / Gulf of Guinea).
ATL3_TYPICAL_DEPTH_M = 4000.0

# Operational source/receiver depth (see §source-depth justification).
SOURCE_DEPTH_M = 100.0
RECEIVER_DEPTH_M = 100.0

# Depth bands (the same as in the ATL3 sigma_dc analysis) + full column.
DEPTH_BANDS = [
    ("0to25m",     0,    25),
    ("25to50m",    25,   50),
    ("50to100m",   50,   100),
    ("100to200m",  100,  200),
    ("200to400m",  200,  400),
    ("400to1000m", 400,  1000),
    ("1000to4000m", 1000, 4000),
    ("0to1000m",   0,    1000),
    ("0to4000m",   0,    4000),
]

# Per-frequency PE grid: (rmax_m, dr_abs_m). dz is set to lambda/8 inside
# run_pyram_pe. rmax follows the SNR-budget calibration; dr is an absolute
# range step (PE is stable for dr >> lambda), kept constant so runtime stays
# tractable while depth sampling is refined to PE accuracy.
# Basin-scale per-frequency transect lengths, justified by the FOM/SNR-budget
# Transect/reference length per frequency = the DETECTION RANGE R_max(f) — a single
# consistent physical criterion (SL=190 dB, Wenz NL, Thorp abs, 10 dB threshold),
# bounded by the ATL3-box E-W extent (~2200 km). R_max(f) ≈
# {10:527, 20:2139, 50:3564, 100:4442, 200:3084, 500:1241, 1000:632, 2000:379} km.
# 2 kHz is capped at 120 km for memory: its full 379 km field at λ/8 peaks ~7.5 GB
# (does not fit 8 GB). Per-cell differences are taken on a common ~1 km × 25 m grid
# (bin_to_common) so cross-frequency comparison is at the same cell size. dz = λ/8.
FREQ_GRID = {
    10:   (527_000.0,   1000.0),
    20:   (2_139_000.0, 1000.0),
    50:   (2_200_000.0,  600.0),
    100:  (2_200_000.0,  300.0),
    200:  (2_200_000.0,  150.0),
    500:  (1_241_000.0,   80.0),
    1000: (632_000.0,     40.0),
    2000: (120_000.0,     25.0),
}
# CORRECTED-RERUN OVERRIDE: ATL3_FREQ_GRID_JSON points at a JSON file of
# {freq_hz: [rmax_m, dr_m]} produced by the S2 recalibration on the corrected
# climatology. Unset, the published table above is used unchanged.
if "ATL3_FREQ_GRID_JSON" in _os.environ:
    _fg_path = Path(_os.environ["ATL3_FREQ_GRID_JSON"])
    _fg = _json.loads(_fg_path.read_text())
    FREQ_GRID = {int(k): (float(v[0]), float(v[1])) for k, v in _fg.items()}
    # The corrected sweep is exactly the override file's frequency set (six
    # frequencies, 1 & 2 kHz dropped); keep FREQUENCIES_HZ in lock-step so any
    # consumer that iterates it does not reach for non-existent 1/2 kHz grids.
    FREQUENCIES_HZ = np.array(sorted(float(k) for k in FREQ_GRID))
    print(f"[_atl3_physics] FREQ_GRID override from {_fg_path}: "
          f"{{f: rmax_km}} = { {k: round(v[0]/1000) for k, v in sorted(FREQ_GRID.items())} }",
          flush=True)
    print(f"[_atl3_physics] FREQUENCIES_HZ override -> {FREQUENCIES_HZ.tolist()}",
          flush=True)

# Climatological-mean-SSP cache + source zarr.
# CORRECTED-RERUN OVERRIDES (2026-06-12, T/S-swap correction pipeline): the
# environment variables below redirect the zarr store, the mean-SSP cache and
# the per-frequency PE grid WITHOUT changing any default behaviour. Unset, the
# module is byte-for-byte the published configuration. Set by
# pipeline/corrected_env.sh only (see figure_scripts/pipeline/).
ZARR_PATH = Path(
    _os.environ.get(
        "ATL3_ZARR_PATH",
        "sound_speed_1994_2021.zarr",
    )
)
_MEAN_SSP_CACHE = Path(
    _os.environ.get(
        "ATL3_MEAN_SSP_CACHE",
        str(Path(__file__).resolve().parent / "output" / "atlantic" / "atl3_mean_ssp.npz"),
    )
)
if "ATL3_ZARR_PATH" in _os.environ:
    print(f"[_atl3_physics] ZARR_PATH override: {ZARR_PATH}", flush=True)
if "ATL3_MEAN_SSP_CACHE" in _os.environ:
    print(f"[_atl3_physics] MEAN_SSP_CACHE override: {_MEAN_SSP_CACHE}", flush=True)
# ATL3 box (3°S–3°N, 20°W–0°)
LAT_MIN, LAT_MAX = -3.0, 3.0
LON_MIN, LON_MAX = -20.0, 0.0
DZ_LAMBDA_FRAC = 0.125            # PE depth step = lambda/8

# PyRAM artificial absorbing-layer width (wavelengths) below the seabed
# parameter profile. None -> PyRAM's stock default (20), the published
# configuration. CORRECTED-RERUN OVERRIDE (2026-06-12): ATL3_PYRAM_LYRW=400 — at 10 Hz the stock 20-lambda termination
# leaves a deep-field reflection signature (~0.7 dB RMS over 1000-4000 m on
# the 1 km x 25 m analysis grid); 400 lambda reduces it to the model's
# ~0.03-0.05 dB phase-dither floor (pipeline/validate_absorbing_layer.py).
PYRAM_LYRW: int | None = (int(_os.environ["ATL3_PYRAM_LYRW"])
                          if "ATL3_PYRAM_LYRW" in _os.environ else None)
if PYRAM_LYRW is not None:
    print(f"[_atl3_physics] PYRAM_LYRW override: absorbing layer {PYRAM_LYRW} "
          f"wavelengths (published default 20)", flush=True)

# Common cell for cross-frequency PL differencing: every native (lambda/8) field is
# block-averaged onto this ~1 km x 25 m grid before differencing, so the comparison
# is at the same cell size at every frequency (not the frequency-scaling native grid).
# CORRECTED-RERUN OVERRIDE (12 Jun 2026): with
# dr = 10*lambda and the 10-500 Hz frequency set, ATL3_COMMON_DR_M=1500 and
# ATL3_COMMON_DZ_M=18.75 make every native step an exact divisor of the common
# cell, so block averaging lands ALL frequencies on identical cells with no
# interpolation. Unset, the
# published ~1 km x 25 m cells are used unchanged.
COMMON_DR_M = float(_os.environ.get("ATL3_COMMON_DR_M", 1000.0))
COMMON_DZ_M = float(_os.environ.get("ATL3_COMMON_DZ_M", 25.0))
if "ATL3_COMMON_DR_M" in _os.environ or "ATL3_COMMON_DZ_M" in _os.environ:
    print(f"[_atl3_physics] COMMON grid override: {COMMON_DR_M:g} m x "
          f"{COMMON_DZ_M:g} m cells (published 1000 x 25)", flush=True)


def bin_to_common(tl, ranges_m, depths_m, dr_common=COMMON_DR_M, dz_common=COMMON_DZ_M):
    """Block-average a native (range, depth) PL field onto the common cell grid.

    Returns (tl_binned, ranges_binned, depths_binned). The block factors are chosen
    per field from its native spacing, so a 2 kHz (dz~0.09 m) and a 10 Hz (dz~19 m)
    field both end up at ~dr_common x dz_common cells. Sample and reference share the
    same native grid per frequency, so they bin to identical axes and stay aligned.
    """
    import numpy as _np
    tl = _np.asarray(tl, float)
    ranges_m = _np.asarray(ranges_m, float)
    depths_m = _np.asarray(depths_m, float)
    dr_n = float(ranges_m[1] - ranges_m[0])
    dz_n = float(depths_m[1] - depths_m[0])
    fr = max(1, int(round(dr_common / dr_n)))
    fz = max(1, int(round(dz_common / dz_n)))
    nr = (tl.shape[0] // fr) * fr
    nz = (tl.shape[1] // fz) * fz
    tlb = tl[:nr, :nz].reshape(nr // fr, fr, nz // fz, fz).mean(axis=(1, 3))
    rb = ranges_m[:nr].reshape(nr // fr, fr).mean(axis=1)
    zb = depths_m[:nz].reshape(nz // fz, fz).mean(axis=1)
    return tlb, rb, zb


# CORRECTED-RERUN OVERRIDE (12 Jun 2026): adjust the ndr/ndz decimation so that
# everything is on the same grid. When ATL3_DIRECT_NDR_NDZ is set, the sweep stops
# block-averaging the native field onto the common grid (bin_to_common) and
# instead asks PyRAM to OUTPUT directly on the common grid by point decimation:
# every native step (dr = 10λ, dz = λ/8) is an EXACT divisor of the common cell
# (1500 m × 18.75 m) at all six frequencies, so NDR = COMMON_DR_M / dr_native and
# NDZ = COMMON_DZ_M / dz_native are exact integers. The PE INTERNAL grid is
# unchanged (λ/8 + 10λ, same accuracy/cost); only the OUTPUT sampling changes
# from block-average to point-decimation, giving an identical 1500 m × 18.75 m
# point field at every frequency. Unset, the published bin_to_common path is used.
DIRECT_NDR_NDZ = _os.environ.get("ATL3_DIRECT_NDR_NDZ", "") not in ("", "0", "false", "False")
if DIRECT_NDR_NDZ:
    print(f"[_atl3_physics] DIRECT_NDR_NDZ: PE output decimated onto the common "
          f"{COMMON_DR_M:g} m x {COMMON_DZ_M:g} m grid (no bin_to_common block "
          f"averaging in the sweep)", flush=True)


def common_grid_ndr(dr_native_m, dr_common=COMMON_DR_M):
    """Exact PyRAM range output-decimation factor NDR = dr_common / dr_native.
    Raises if the common range cell is not an exact integer multiple of the
    native range step (a misconfigured grid must fail loudly).
    """
    ndr_f = float(dr_common) / float(dr_native_m)
    ndr = int(round(ndr_f))
    if abs(ndr_f - ndr) > 1e-6 or ndr < 1:
        raise ValueError(f"common dr {dr_common} is not an integer multiple of "
                         f"native dr {dr_native_m} (ratio {ndr_f})")
    return ndr


def common_grid_ndr_ndz(dr_native_m, dz_native_m,
                        dr_common=COMMON_DR_M, dz_common=COMMON_DZ_M):
    """Exact PyRAM output-decimation factors landing the native (dr, dz) grid on
    the common (dr_common, dz_common) cell. Raises if either common step is not
    an exact integer multiple of the native step (a misconfigured grid must fail
    loudly rather than silently emit a wrong-spacing field).

    NOTE: this validates BOTH axes against the native step and is correct only
    when the native dz (= lambda/8) is COARSER than or equal to the common cell
    (the published 18.75/25 m grids). For the Run 10 finer 3.75 m grid, where
    lambda/8 is finer than the common cell at the high frequencies, use
    common_grid_ndr (range) + common_grid_internal_dz (depth) instead.
    """
    ndr = common_grid_ndr(dr_native_m, dr_common)
    ndz_f = float(dz_common) / float(dz_native_m)
    ndz = int(round(ndz_f))
    if abs(ndz_f - ndz) > 1e-6 or ndz < 1:
        raise ValueError(f"common dz {dz_common} is not an integer multiple of "
                         f"native dz {dz_native_m} (ratio {ndz_f})")
    return ndr, ndz


def common_grid_internal_dz(freq_hz, dz_common=COMMON_DZ_M,
                            dz_lambda_frac=DZ_LAMBDA_FRAC,
                            ref_speed_ms=1500.0):
    """Per-frequency PE INTERNAL depth step + lambda-fraction + output NDZ for the
    direct common-grid (Run 10) scheme.

    The common output cell can be FINER than lambda/8 at the low frequencies
    (Run 10: 3.75 m = lambda/8 at 50 Hz). For exact INTEGER NDZ point-decimation
    with no interpolation, each frequency's internal dz must (a) divide the common
    cell and (b) stay PE-accurate (<= lambda/8). Both hold for

        dz_internal = min(lambda/8, dz_common),  NDZ = dz_common / dz_internal

    because dz_common is itself an integer multiple of every lambda/8 step that is
    finer than it (the 100/200/500 Hz cells), and where lambda/8 >= dz_common the
    internal step is dz_common exactly (NDZ = 1). Returns
    (dz_internal_m, dz_lambda_frac_internal, ndz); raises if NDZ is not an exact
    integer >= 1 (a misconfigured grid must fail loudly).

    Worked values (dz_common = 3.75 m): internal dz [10:3.75 20:3.75 50:3.75
    100:1.875 200:0.9375 500:0.375] m, NDZ [1, 1, 1, 2, 4, 10].
    """
    lam = float(ref_speed_ms) / float(freq_hz)
    dz_eighth = float(dz_lambda_frac) * lam            # PE-accurate lambda/8
    dz_internal = min(dz_eighth, float(dz_common))     # finer of lambda/8, common
    ndz_f = float(dz_common) / dz_internal
    ndz = int(round(ndz_f))
    if abs(ndz_f - ndz) > 1e-6 or ndz < 1:
        raise ValueError(
            f"common dz {dz_common} is not an integer multiple of the internal dz "
            f"{dz_internal} at {freq_hz} Hz (ratio {ndz_f}); the common cell must "
            f"be a whole multiple of min(lambda/8, common_dz)")
    frac_internal = dz_internal / lam                  # lambda-fraction for PyRAM
    return dz_internal, frac_internal, ndz


def _pl_field(res):
    """The propagation-loss grid from a MARLIN3 result object.

    MARLIN3 renamed TLResult.tl_grid -> PLResult.pl_grid (27 Jul 2026). It is a
    pure rename — pyram.py still returns the same PyRAM "TL Grid", transposed the
    same way — so accept either name and keep this module working against both
    the old and the new package.
    """
    g = getattr(res, "pl_grid", None)
    if g is None:
        g = getattr(res, "tl_grid", None)
    if g is None:
        raise AttributeError("result object exposes neither pl_grid nor tl_grid")
    return g


def wenz_nl(frequency_hz: float | np.ndarray,
            shipping: int = WENZ_SHIPPING_LEVEL,
            sea_state: int = WENZ_SEA_STATE) -> np.ndarray:
    """Wenz noise level (dB re 1 µPa²/Hz) via MARLIN3's ``marlin.noise.WenzNoise``.

    Delegates to the package model (not a local copy) so the thesis analysis
    and the MARLIN3 environment share one noise definition.
    """
    from marlin.noise.models import WenzNoise
    f = np.atleast_1d(np.asarray(frequency_hz, dtype=float))
    nl = np.array([
        WenzNoise(shipping=shipping, sea_state=sea_state, frequency_hz=float(ff)).level
        for ff in f
    ])
    return nl if np.ndim(frequency_hz) else float(nl[0])


def snr_db(pl_db: float | np.ndarray,
           frequency_hz: float | np.ndarray,
           sl_db: float = SOURCE_LEVEL_DB,
           **wenz_kw) -> np.ndarray:
    """SNR = SL − PL − NL (passive sonar equation)."""
    return np.asarray(sl_db) - np.asarray(pl_db) - wenz_nl(frequency_hz, **wenz_kw)


def load_average_ssp(force: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """TRUE climatological mean SSP over the ATL3 box (all time × lat × lon).

    Returns (depths_m, c_ms) — the single profile used as the percentage-
    difference reference.  Cached to disk after first computation.
    """
    if _MEAN_SSP_CACHE.exists() and not force:
        d = np.load(_MEAN_SSP_CACHE)
        return d["z"], d["c"]

    import xarray as xr
    ds = xr.open_zarr(ZARR_PATH, consolidated=False)
    lat = ds.latitude.values
    lon = ds.longitude.values
    li = np.where((lat >= LAT_MIN) & (lat <= LAT_MAX))[0]
    oi = np.where((lon >= LON_MIN) & (lon <= LON_MAX))[0]
    box = ds["sound_speed"].isel(latitude=li, longitude=oi)
    # Mean over all time and the spatial box → c(z) climatology.
    cbar = box.mean(dim=("time", "latitude", "longitude"), skipna=True).values
    z = ds.depth.values.astype(float)
    c = np.asarray(cbar, dtype=float)
    m = np.isfinite(c)
    z, c = z[m], c[m]
    _MEAN_SSP_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(_MEAN_SSP_CACHE, z=z, c=c)
    return z, c


def freq_to_color(frequency_hz: float | np.ndarray, log_min: float = 10.0,
                  log_max: float = 2000.0):
    """Map frequency → colour: red (low) → blue (high), log-scaled."""
    import matplotlib as mpl
    f = np.asarray(frequency_hz, dtype=float)
    t = np.clip((np.log10(f) - np.log10(log_min)) / (np.log10(log_max) - np.log10(log_min)), 0, 1)
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "redblue_freq",
        [(0.0, "#C8362A"), (0.5, "#A06A50"), (1.0, "#1F4E8C")],
    )
    return cmap(t)


def run_pyram_pe(ssp_z: np.ndarray, ssp_c: np.ndarray, freq_hz: float,
                 rmax_m: float, dr_abs_m: float,
                 bathy_m: float = ATL3_TYPICAL_DEPTH_M,
                 source_depth_m: float = SOURCE_DEPTH_M,
                 receiver_depth_m: float = RECEIVER_DEPTH_M,
                 dz_lambda_frac: float = DZ_LAMBDA_FRAC,
                 apply_absorption: bool = False,
                 lyrw: int | None = None) -> dict:
    """Unified range-independent PE run via MARLIN3 PyRAMModel.

    Depth step = dz_lambda_frac · λ (default λ/8 — PE-accurate). Range step is
    the absolute ``dr_abs_m`` (PE is stable for dr ≫ λ). Raises if PyRAM falls
    back to spherical spreading, so no fallback is ever silently recorded.
    ``lyrw``: absorbing-layer width in wavelengths; None honours the
    ATL3_PYRAM_LYRW env override (module PYRAM_LYRW), itself None by default
    (PyRAM stock 20-lambda layer, the published configuration). Pass an
    explicit value to pin a regression run to the published treatment.

    Returns dict(ranges, depths, tl_grid[(Nr,Nz)], tl_line[(Nr,)], zs, zr,
    model_name).
    """
    from marlin.acoustics.pyram import PyRAMModel
    from marlin.ocean.base import OceanSlice

    wavelength = 1500.0 / float(freq_hz)
    dr_coeff = float(dr_abs_m) / wavelength       # absolute dr via coeff
    dz_coeff = float(dz_lambda_frac)              # λ/8

    # Range axis only defines the (range-independent) slice — 2 identical
    # profiles suffice (PyRAMModel sets its own internal dr from dr_coeff·λ);
    # feeding the full tiled grid is ~100× slower for an identical result.
    nr = 2
    ranges_m = np.linspace(0.0, float(rmax_m), nr)
    # Depth axis defines the SSP sampling (extended to the seabed). PyRAM
    # resamples to its λ/8 grid internally.
    n_ssp = max(80, int(bathy_m / 10.0) + 1)
    depths_m = np.linspace(0.0, float(bathy_m), n_ssp)
    c_full = np.interp(depths_m, ssp_z, ssp_c, left=ssp_c[0], right=ssp_c[-1])
    deep = depths_m > ssp_z.max()
    if deep.any():                                # mild adiabatic deep gradient
        c_full[deep] = ssp_c[-1] + 0.017 * (depths_m[deep] - ssp_z.max())

    c_2d = np.tile(c_full[np.newaxis, :], (nr, 1))
    rr, zz = np.meshgrid(ranges_m, depths_m, indexing="ij")
    slc = OceanSlice(
        sound_speeds=c_2d, ranges=ranges_m, depths=depths_m,
        bathymetry=np.full(nr, bathy_m),
        density=np.full(nr, 1.5), ssr=np.full(nr, 0.98),
        attenuation=np.full(nr, 0.5),
        source_depth=source_depth_m, receiver_depth=receiver_depth_m,
        total_range=float(rmax_m), rr_mesh=rr, zz_mesh=zz,
    )
    model = PyRAMModel(
        dr_coeff=dr_coeff, dz_coeff=dz_coeff, ndr=1, ndz=1, np_=8,
        max_range_m=float(rmax_m), max_depth_m=float(bathy_m),
        lyrw=(lyrw if lyrw is not None else PYRAM_LYRW),
    )
    res = model.run(slc, float(freq_hz), source_depth_m, receiver_depth_m)
    if res.model_name != "pyram":
        raise RuntimeError(
            f"PyRAM fell back to '{res.model_name}' at {freq_hz} Hz — "
            "refusing to record non-PE result."
        )
    tl_grid = np.asarray(_pl_field(res), dtype=np.float32)        # (Nr, Nz)
    depths = np.asarray(res.depths, dtype=float)
    ranges = np.asarray(res.ranges, dtype=float)
    if apply_absorption:
        from marlin.acoustics.absorption import thorp_absorption, apply_volume_absorption
        alpha = float(thorp_absorption(freq_hz))               # dB/km (Thorp)
        tl_grid = apply_volume_absorption(tl_grid, ranges, alpha).astype(np.float32)
    else:
        alpha = 0.0
    zr_idx = int(np.argmin(np.abs(depths - receiver_depth_m)))
    tl_line = tl_grid[:, zr_idx].astype(np.float32)            # TL(range) at zr
    return dict(ranges=ranges, depths=depths, tl_grid=tl_grid, tl_line=tl_line,
                zs=source_depth_m, zr=receiver_depth_m, model_name=res.model_name,
                runtime_s=float(getattr(res, "runtime_s", float("nan"))),
                alpha_db_per_km=alpha)


def sample_transect_profiles(ds, depths_data, time_idx, lat0, lon0, az_deg,
                             rmax_m, bathy_m=ATL3_TYPICAL_DEPTH_M, step_km=5.0):
    """Sample SSP along a transect (flat-earth geometry; equatorial box).

    Returns (rp_ss [m], c_profiles [(Nprof, Nz)], z_grid [m]) — the real SSP at
    points spaced ~step_km along the bearing ``az_deg`` from (lat0, lon0) at one
    time, on a common depth grid (0..bathy, mild adiabatic deep extension).
    Captures the actual along-range spatial variability.
    """
    lat = ds.latitude.values
    lon = ds.longitude.values
    az = np.radians(az_deg)
    nprof = max(4, int(rmax_m / (step_km * 1000.0)) + 1)
    rp = np.linspace(0.0, float(rmax_m), nprof)
    cos_lat = max(0.2, float(np.cos(np.radians(lat0))))
    z_grid = np.linspace(0.0, float(bathy_m), max(80, int(bathy_m / 10.0) + 1))

    rp_keep, cols = [], []
    for r in rp:
        la = float(np.clip(lat0 + (r * np.cos(az)) / 111000.0, lat.min(), lat.max()))
        lo = float(np.clip(lon0 + (r * np.sin(az)) / (111000.0 * cos_lat), lon.min(), lon.max()))
        li = int(np.argmin(np.abs(lat - la)))
        oi = int(np.argmin(np.abs(lon - lo)))
        ssp = ds["sound_speed"].isel(time=time_idx, latitude=li, longitude=oi).values
        fin = np.isfinite(ssp)
        if fin.sum() < 5:
            continue
        zc = depths_data[fin].astype(float)
        cc = ssp[fin].astype(float)
        cg = np.interp(z_grid, zc, cc, left=cc[0], right=cc[-1])
        deep = z_grid > zc.max()
        if deep.any():
            cg[deep] = cc[-1] + 0.017 * (z_grid[deep] - zc.max())
        rp_keep.append(r)
        cols.append(cg)

    if len(cols) < 3 or rp_keep[0] > 1.0:        # need a valid start (r≈0)
        raise RuntimeError("transect has too few valid profiles / invalid start")
    return np.asarray(rp_keep), np.asarray(cols), z_grid


def run_pyram_transect(rp_ss, c_profiles, z_grid, freq_hz, rmax_m, dr_abs_m,
                       bathy_m=ATL3_TYPICAL_DEPTH_M,
                       source_depth_m=SOURCE_DEPTH_M, receiver_depth_m=RECEIVER_DEPTH_M,
                       dz_lambda_frac=DZ_LAMBDA_FRAC, apply_absorption=False,
                       lyrw: int | None = None, ndr: int = 1, ndz: int = 1) -> dict:
    """Range-DEPENDENT PE run: SSP varies along the transect (profiles at rp_ss).

    Same MARLIN3 PyRAMModel, same λ/8 grid and cost as the range-independent
    runner — the environment is simply non-uniform in range. ``lyrw`` as in
    run_pyram_pe (None -> ATL3_PYRAM_LYRW env override -> PyRAM default 20).

    ``ndr``/``ndz`` are PyRAM's output decimation factors: the field is COMPUTED
    at the internal λ/8 + dr_abs_m grid (accuracy unchanged) but only every
    ndr-th range and ndz-th depth point is RETURNED, so the output spacing is
    (dr_abs_m·ndr) × (λ/8·ndz). Default 1/1 returns the native grid (published
    behaviour). The corrected rerun sets ndr/ndz so the output lands directly on
    the common 1500 m × 18.75 m grid (point values, no block averaging).
    """
    from marlin.acoustics.pyram import PyRAMModel
    from marlin.ocean.base import OceanSlice

    nprof = len(rp_ss)
    rr, zz = np.meshgrid(np.asarray(rp_ss, float), np.asarray(z_grid, float), indexing="ij")
    slc = OceanSlice(
        sound_speeds=np.asarray(c_profiles, float), ranges=np.asarray(rp_ss, float),
        depths=np.asarray(z_grid, float), bathymetry=np.full(nprof, bathy_m),
        density=np.full(nprof, 1.5), ssr=np.full(nprof, 0.98),
        attenuation=np.full(nprof, 0.5),
        source_depth=source_depth_m, receiver_depth=receiver_depth_m,
        total_range=float(rmax_m), rr_mesh=rr, zz_mesh=zz,
    )
    model = PyRAMModel(
        dr_coeff=float(dr_abs_m) / (1500.0 / float(freq_hz)), dz_coeff=float(dz_lambda_frac),
        ndr=int(ndr), ndz=int(ndz), np_=8,
        max_range_m=float(rmax_m), max_depth_m=float(bathy_m),
        lyrw=(lyrw if lyrw is not None else PYRAM_LYRW),
    )
    res = model.run(slc, float(freq_hz), source_depth_m, receiver_depth_m)
    if res.model_name != "pyram":
        raise RuntimeError(f"PyRAM fell back to '{res.model_name}' at {freq_hz} Hz")
    tl_grid = np.asarray(_pl_field(res), dtype=np.float32)
    depths = np.asarray(res.depths, float)
    ranges = np.asarray(res.ranges, float)
    if apply_absorption:
        from marlin.acoustics.absorption import thorp_absorption, apply_volume_absorption
        alpha = float(thorp_absorption(freq_hz))
        tl_grid = apply_volume_absorption(tl_grid, ranges, alpha).astype(np.float32)
    else:
        alpha = 0.0
    zr_idx = int(np.argmin(np.abs(depths - receiver_depth_m)))
    return dict(ranges=ranges, depths=depths, tl_grid=tl_grid,
                tl_line=tl_grid[:, zr_idx].astype(np.float32),
                zs=source_depth_m, zr=receiver_depth_m, model_name=res.model_name,
                runtime_s=float(getattr(res, "runtime_s", float("nan"))), alpha_db_per_km=alpha)


def run_pyram_on_average(ranges_m: np.ndarray, depths_m: np.ndarray,
                          c_z: np.ndarray, frequency_hz: float,
                          bathymetry_m: float = ATL3_TYPICAL_DEPTH_M,
                          source_depth_m: float = SOURCE_DEPTH_M,
                          receiver_depth_m: float = RECEIVER_DEPTH_M,
                          dr_m: float = 100.0, dz_m: float = 5.0) -> dict:
    """Backward-compatible wrapper → unified `run_pyram_pe`.

    (``depths_m``/``dz_m`` are accepted for signature compatibility; the PE
    depth step is set to λ/8 inside run_pyram_pe.)
    """
    return run_pyram_pe(
        ssp_z=np.asarray(depths_m, dtype=float),
        ssp_c=np.asarray(c_z, dtype=float),
        freq_hz=float(frequency_hz),
        rmax_m=float(np.asarray(ranges_m).max()),
        dr_abs_m=float(dr_m),
        bathy_m=float(bathymetry_m),
        source_depth_m=source_depth_m, receiver_depth_m=receiver_depth_m,
    )


if __name__ == "__main__":
    z, c = load_average_ssp()
    print(f"Mean ATL3 SSP: {len(z)} depth bins, surface c = {c[0]:.2f} m/s, "
          f"channel min c = {c.min():.2f} m/s at {z[np.argmin(c)]:.0f} m")
    for f in FREQUENCIES_HZ:
        nl = wenz_nl(f)
        print(f"  f = {f:6.0f} Hz: NL = {nl:5.1f} dB, "
              f"max-detectable PL = {SOURCE_LEVEL_DB - nl - SNR_DETECTION_THRESHOLD_DB:5.1f} dB")
