#!/usr/bin/env python3
"""Do the estimate errors of Paper C resemble real 3-day forecast errors? (forecast check, 21 Nov 2026)

The paper builds "forecast-sized" sound speed estimates as differences between ocean model fields of different days,
selected so that the error, standardised by a published standard deviation sigma_c(z), is distributed as N(0, 1).
sigma_c(z) comes from the "Forecast day 3" columns of Tables 1 and 2 of the quality document of the global CMEMS
analysis and forecast (CMEMS-GLO-QUID-001-024, issue 1.3, May 2025), which that document says were "computed using
background model first trajectories of the hindcast simulation" for 2019 and "should not be confused with an
operational forecast". This script puts four independent sources beside the paper's construction:

  D  documents   Tables of the Copernicus Marine quality documents (hand-entered below, each with document, table and
                 page) and the Class 4 accuracy numbers of the Copernicus Marine product quality dashboard
                 (https://pqd.marine.copernicus.eu, daily mean-square differences against profilers at the analysis
                 and at 1, 3 and 5 days of forecast, by region and depth layer, 1 Jan 2023 to 31 Aug 2026).
                 Each temperature and salinity pair is turned into a sound speed error with equation (4) of the paper.
  A  Class 4     Forecast verification files of the GODAE OceanView / OceanPredict intercomparison for the Mercator
                 1/12 degree global system (PSY4V3R1 2019 to 2023, GLO12V4 2024), from the Australian NCI THREDDS
                 server (https://thredds.nci.org.au/thredds/catalog/rr6/intercomparison_files/catalog.html): for each
                 in situ profile the observation, the best estimate, ten forecasts, ten persistence forecasts and the
                 climatology. Profiles near the nine sites were downloaded by OPeNDAP hyperslab.
  B  collector   hex/forecast_collect.py stores the operational CMEMS forecast every day; this script pairs each
                 stored forecast with the latest stored value of the same validity day. No pairs exist until the
                 second daily run; the pairing runs unchanged as they arrive.
  C  RTOFS       NOAA global RTOFS (HYCOM) regional z-level files on the AWS open data registry (bucket
                 noaa-nws-rtofs-pds): 72-hour forecast minus the nowcast of the same validity time, at the two sites
                 inside the regional files (Grand Banks in US_east, North-east Pacific in US_west).

Paper side: the 200 selected estimate fields of every held-out reference date of every site (the sets installed for
the runs, cache/<site>_ch6_volume_eval_my.{npz,npy} of the prog-v2 worktree), against the water of the reference date
built exactly as build_ch6_selected_volume.py builds it.

Common definitions (identical for every source):
  sound speed   marlin.ocean.sound_speed.mackenzie_ssp (Mackenzie 1981), the project formula. Potential temperature
                is converted to in situ temperature with TEOS-10 (insitu_temperature) where the source holds potential
                temperature and the conversion matters (routes A and D); the installed sets fed potential temperature
                direct and are compared as installed (differences only).
  error         estimate or forecast minus the verifying value (forecast minus observation; forecast minus best
                estimate; forecast minus nowcast; selected field minus the water of the reference date).
  by depth      every error profile is put on the 50 model levels by linear interpolation in depth, never
                extrapolated; a level counts for an observed profile only if the two observations that bracket it are
                at most max(25 m, 0.25 z) apart.
  gradient      the error profile is put on a 10 m grid (the vertical step of the simulator, 10, 20, ... m) by the
                same linear interpolation; the gradient error is the first difference over 10 m, in s^-1; its
                root-mean-square is taken in two bands, grid intervals above 200 m and from 200 m to 2000 m.
  u             error divided by sigma_c(z_j) of the site, the standardised error of equation (5) of the paper.

No arguments. Writes output/paper_forecastcheck.json and <paper>/numbers_paper_forecastcheck.tex (macros, prefix pfk,
with one flag per route). Large inputs live on the external disk (paths.FORECAST, by default data/forecast_check); a route whose inputs
are not mounted is carried over from the previous output/paper_forecastcheck.json and flagged.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import datetime as dt
import glob
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = paths.PAPER
CACHE = paths.CACHE          # the sets as installed for the runs
BUILD_CACHE = paths.CH6_BUILD / "experiments" / "paper_c" / "cache"     # record of the analysis (external disk)
T7 = paths.FORECAST
OUT_JSON = HERE / "output" / "paper_forecastcheck.json"
MACROS = PAPER / "numbers_paper_forecastcheck.tex"
sys.path.insert(0, str(paths.SIM / "src"))
from marlin.ocean.sound_speed import insitu_temperature, mackenzie_ssp  # noqa: E402

SITES = ["atl3", "ne_pacific", "indian_ocean", "grand_banks", "celtic_sea", "nw_australia", "north_sea", "yellow_sea", "persian_gulf"]
SITE_NAMES = {"atl3": "ATL3", "ne_pacific": "North-east Pacific", "indian_ocean": "Indian Ocean", "grand_banks": "Grand Banks",
              "celtic_sea": "Celtic Sea", "nw_australia": "North-west Australia", "north_sea": "North Sea",
              "yellow_sea": "Yellow Sea", "persian_gulf": "Persian Gulf"}
#: Site centres (latitude, longitude), experiments/paper_c/sites.py.
CENTRES = {"atl3": (0.0, -10.0), "ne_pacific": (30.0, -140.0), "indian_ocean": (-10.0, 80.0), "grand_banks": (45.0, -51.0),
           "celtic_sea": (49.5, -7.5), "nw_australia": (-19.5, 117.0), "north_sea": (54.0, 3.0), "yellow_sea": (35.0, 123.0),
           "persian_gulf": (26.5, 52.0)}
DEEP = ["atl3", "ne_pacific", "indian_ocean"]
SHELF = ["grand_banks", "celtic_sea", "nw_australia"]
SHALLOW = ["north_sea", "yellow_sea", "persian_gulf"]
#: The six layers of the quality document and of sigma_c (ch6_selection.GLO12_RMSD_LAYERS).
LAYERS = ((0, 5), (5, 100), (100, 300), (300, 800), (800, 2000), (2000, 5000))
LAYER_KEYS = ["0000-0005m", "0005-0100m", "0100-0300m", "0300-0800m", "0800-2000m", "2000-5000m"]
GRID_STEP = 10.0          # m, the vertical step of the simulator grid
BAND_SPLIT, BAND_DEEP = 200.0, 2000.0
COARSE = 5               # second gradient scale: 5 grid steps = 50 m
GRAD_NAMES = ("upper", "lower", "upper_50m", "lower_50m")
CORRUPT_DT = 3.0          # deg C: screen for corrupt forecast slots in the Class 4 files (see class4)
LEAD = 3                  # forecast slot of the headline (validity day minus base day)
RADIUS_KM = {s: 300.0 for s in SITES}      # one radius for every site; casts by radius are in the output (casts_by_radius_km)
RADIUS_INNER_KM = 200.0                    # sensitivity
N_BOOT = 1000

# ---------------------------------------------------------------------------------------------------------------------
# Route D, documented values. Every number below is typed from the document named beside it (opened 21 Nov 2026).
# RMSD = root-mean-square difference; all against in situ profiles; sign in the documents: observation minus model.
# ---------------------------------------------------------------------------------------------------------------------
DOCS = {
    # CMEMS-GLO-QUID-001-024, issue 1.3 (May 2025, approved 25/06/2025), section I.3, page 8, Table 1 (temperature, deg C)
    # and page 9, Table 2 (salinity), "Globally averaged RMSD and mean ... bias ... (observation-model) with respect to in
    # situ observations (INS TAC), in contiguous layers from 0 to 5000 m and computed in 2019". Columns "Hindcast" and
    # "Forecast day 3". Remark, page 10: the day-3 numbers "have been computed using background model first trajectories
    # of the hindcast simulation. This should not be confused with an operational forecast".
    # https://documentation.marine.copernicus.eu/QUID/CMEMS-GLO-QUID-001-024.pdf
    "quid024_hindcast_2019": {
        "label": "global analysis and forecast, hindcast, 2019 (quality document Tables 1 and 2)", "kind": "hindcast",
        "layers": LAYERS, "rmsd_T": (0.51, 0.79, 0.72, 0.39, 0.18, 0.28), "rmsd_S": (0.36, 0.21, 0.12, 0.064, 0.033, 0.009),
        "bias_T": (0.009, -0.018, -0.007, 0.024, 0.035, 0.045), "bias_S": (0.004, 0.009, 0.002, 0.001, -0.0009, -0.001)},
    "quid024_day3_2019": {
        "label": "global analysis and forecast, 'Forecast day 3' from the hindcast, 2019 (Tables 1 and 2; the paper's source)",
        "kind": "day 3 of the hindcast trajectory", "layers": LAYERS,
        "rmsd_T": (0.59, 0.94, 0.86, 0.48, 0.20, 0.28), "rmsd_S": (0.39, 0.24, 0.15, 0.077, 0.037, 0.009),
        "bias_T": (0.01, -0.019, -0.009, 0.025, 0.035, 0.04), "bias_S": (0.007, 0.01, 0.002, 0.001, -0.001, -0.001)},
    # Same document, section VI.2.2, page 86, Table 12 (temperature) and page 87, Table 13 (salinity): "Global RMSD and
    # mean bias ... for the one-year period (from February 2024 to February 2025)", best analyses, against the
    # near-real-time in situ dataset INSITU_GLO_PHY_TSASSIM_DISCRETE_NRT_013_047. Column "GLO12v4corrected".
    "quid024_analysis_2024": {
        "label": "global analysis and forecast, best analysis, Feb 2024 to Feb 2025 (Tables 12 and 13, corrected system)",
        "kind": "analysis", "layers": LAYERS,
        "rmsd_T": (0.894, 0.705, 0.631, 0.379, 0.153, 0.134), "rmsd_S": (0.2925, 0.2752, 0.1711, 0.0541, 0.0218, 0.0201),
        "bias_T": (-0.051, 0.004, 0.018, -0.006, -0.011, -0.008), "bias_S": (0.0003, -0.0386, -0.0172, 0.0, -0.0005, 0.0033)},
    # CMEMS-GLO-QUID-001-030, issue 1.6 (November 2023, approved 23/11/2023), "Estimated Accuracy Numbers", page 9, table
    # "GLORYS12V1 1993-2016": "calculated using RMSD based on model/observation comparisons made by the data assimilation
    # system". Columns 1993-2016 and 2005-2016 (salinity: 2005-2015). No layer below 2000 m and none for 0 to 5 m.
    # https://documentation.marine.copernicus.eu/QUID/CMEMS-GLO-QUID-001-030.pdf
    "quid030_glorys_1993_2016": {
        "label": "GLORYS12 reanalysis, 1993 to 2016 (quality document, accuracy table)", "kind": "reanalysis",
        "layers": ((0, 100), (100, 300), (300, 800), (800, 2000)),
        "rmsd_T": (0.97, 0.85, 0.48, 0.20), "rmsd_S": (0.293, 0.165, 0.082, 0.054),
        "bias_T": (-0.05, -0.02, -0.005, 0.006), "bias_S": (-0.003, -0.007, -0.001, 0.000)},
    "quid030_glorys_2005_2016": {
        "label": "GLORYS12 reanalysis, 2005 to 2016 (quality document, accuracy table)", "kind": "reanalysis",
        "layers": ((0, 100), (100, 300), (300, 800), (800, 2000)),
        "rmsd_T": (0.91, 0.80, 0.43, 0.18), "rmsd_S": (0.26, 0.13, 0.07, 0.04),
        "bias_T": (-0.07, -0.04, -0.01, 0.008), "bias_S": (-0.002, -0.004, -0.001, -0.001)},
    # CMEMS-IBI-QUID-005-001, issue 6.2 (30 June 2024, approved 30/10/2024), page 10, Table 3 (temperature, K) and page
    # 11, Table 4 (salinity): "for the period 2013-2020. Daily IBI best estimates (hindcast)", column "IBI Service Domain".
    # https://documentation.marine.copernicus.eu/QUID/CMEMS-IBI-QUID-005-001.pdf
    "quid_ibi_hindcast_2013_2020": {
        "label": "Iberia-Biscay-Ireland regional system, best estimate, 2013 to 2020 (quality document Tables 3 and 4)",
        "kind": "analysis", "sites": ("celtic_sea",), "layers": ((0, 5), (5, 200), (200, 600), (600, 1500), (1500, 2000)),
        "rmsd_T": (0.56, 0.54, 0.21, 0.38, 0.30), "rmsd_S": (0.54, 0.27, 0.05, 0.09, 0.06),
        "bias_T": (-0.10, 0.03, 0.01, 0.02, 0.06), "bias_S": (-0.05, -0.01, 0.01, 0.0, 0.01)},
    # CMEMS-NWS-QUID-004-013, issue 3.0 (28 May 2025, approved 04/11/2025), page 12, Table 2 and section IV.4.1, page 41:
    # profiles "prior to assimilation" over 2022 to 2023, full domain, one value for the whole column ("AMM15 has a mean
    # warm bias of 0.06 C, with an RMSD of 0.63 C when averaged over the profile"; salinity "bias of 0.08 psu, with an
    # RMSD of 0.17psu"); "less than 10% of the profiles are from the on-shelf region". No depth layers, no lead times.
    # https://documentation.marine.copernicus.eu/QUID/CMEMS-NWS-QUID-004-013.pdf
    "quid_nws_2022_2023": {
        "label": "North-West European Shelf regional system, profiles before assimilation, 2022 to 2023 (Table 2)",
        "kind": "one-day background", "sites": ("celtic_sea", "north_sea"), "layers": ((0, 5000),), "rmsd_T": (0.63,), "rmsd_S": (0.17,),
        "bias_T": (0.06,), "bias_S": (0.08,)},
}
#: Region of the dashboard (bounding boxes as served) that holds each site. The North Sea region has two layers only.
PQD_AREA = {"atl3": "tropical-atlantic-ocean", "ne_pacific": "north-pacific-ocean", "indian_ocean": "indian-ocean",
            "grand_banks": "north-atlantic-ocean", "celtic_sea": "iberian-biscay-irish", "nw_australia": "indian-ocean",
            "north_sea": "north-sea", "yellow_sea": "north-pacific-ocean", "persian_gulf": "indian-ocean"}
PQD_AREA_NAMES = {"tropical-atlantic-ocean": "Tropical Atlantic", "north-pacific-ocean": "North Pacific", "indian-ocean": "Indian Ocean",
                  "north-atlantic-ocean": "North Atlantic", "iberian-biscay-irish": "Iberia-Biscay-Ireland", "north-sea": "North Sea",
                  "global-full-domain": "global"}
PQD_HORIZONS = ["ana", "fc01", "fc03", "fc05"]


# ---------------------------------------------------------------------------------------------------------------------
# shared numerics
# ---------------------------------------------------------------------------------------------------------------------
def steps(z: np.ndarray, layers, values) -> np.ndarray:
    """Layer table as a step function on the levels (ch6_selection.rmsd_steps); NaN outside the table, the deepest
    value below a table that reaches 5000 m (the rule of the paper)."""
    z = np.asarray(z, float)
    out = np.full(z.shape, np.nan)
    for (a, b), v in zip(layers, values):
        out[(z >= a) & (z < b)] = v
    if layers[-1][1] >= 5000:
        out[z >= layers[-1][1]] = values[-1]
    return out


def sigma_c_eq4(T_insitu, S, z, sT, sS) -> np.ndarray:
    """Equation (4) of the paper (ch6_selection.sigma_c_profile, two-sided)."""
    return 0.5 * np.abs(mackenzie_ssp(T_insitu + sT, S + sS, z) - mackenzie_ssp(T_insitu - sT, S - sS, z))


def sound_speed(T, S, z, lat, potential: bool) -> np.ndarray:
    T, S, z = (np.asarray(a, float) for a in (T, S, z))
    return mackenzie_ssp(insitu_temperature(T, S, z, lat) if potential else T, S, z)


def interp_valid(zv: np.ndarray, ev: np.ndarray, zt: np.ndarray, gap_rule: bool = True) -> np.ndarray:
    """Linear interpolation of an error profile to the depths zt, NaN outside the profile and (gap_rule) where the two
    bracketing source depths are more than max(25 m, 0.25 z) apart."""
    out = np.full(zt.shape, np.nan)
    if zv.size < 2:
        return out
    val = np.interp(zt, zv, ev)
    idx = np.clip(np.searchsorted(zv, zt, side="left"), 1, zv.size - 1)
    gap = zv[idx] - zv[idx - 1]
    ok = (zt >= zv[0]) & (zt <= zv[-1])
    if gap_rule:
        ok &= gap <= np.maximum(25.0, 0.25 * zt)
    out[ok] = val[ok]
    return out


def grid_10m(zmax: float) -> np.ndarray:
    return np.arange(GRID_STEP, min(zmax, BAND_DEEP) + 1e-6, GRID_STEP)


GRID10 = np.arange(GRID_STEP, BAND_DEEP + 1e-6, GRID_STEP)      # 10, 20, ..., 2000 m
STRIDE = {"upper": 1, "lower": 1, "upper_50m": COARSE, "lower_50m": COARSE}


def grad_mid(stride: int) -> np.ndarray:
    g = GRID10[stride - 1::stride]
    return 0.5 * (g[1:] + g[:-1])


BAND_SEL = {nm: (grad_mid(STRIDE[nm]) < BAND_SPLIT if nm.startswith("upper") else grad_mid(STRIDE[nm]) > BAND_SPLIT) for nm in GRAD_NAMES}


def grad_sq(e_grid: np.ndarray, stride: int) -> np.ndarray:
    """Squared first difference (s^-2) over `stride` grid steps of an error on the first points of GRID10, padded
    with NaN to the full number of intervals (199 at 10 m, 39 at 50 m); e_grid (..., n)."""
    sub = e_grid[..., stride - 1::stride]
    g = (np.diff(sub, axis=-1) / (GRID_STEP * stride)) ** 2
    full = np.full(e_grid.shape[:-1] + (grad_mid(stride).size,), np.nan)
    full[..., : g.shape[-1]] = g
    return full


def band_rms(ms: np.ndarray, nm: str):
    """Root-mean-square over the intervals of a band from a per-interval mean square (NaN = no value)."""
    v = np.asarray(ms, float)[BAND_SEL[nm]]
    return float(np.sqrt(np.nanmean(v))) if np.isfinite(v).any() else None


def nan_list(a) -> list:
    return [None if not np.isfinite(x) else float(x) for x in np.asarray(a, float)]


def from_list(a) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in a], float)


def layer_of(z: np.ndarray) -> np.ndarray:
    lay = np.full(np.shape(z), -1)
    for i, (a, b) in enumerate(LAYERS):
        lay[(z >= a) & (z < b)] = i
    lay[np.asarray(z) >= LAYERS[-1][1]] = len(LAYERS) - 1
    return lay


def l1_normal(u: np.ndarray) -> float:
    """Histogram distance of equation (7) of the paper: 40 bins of width 0.2 on [-4, 4] and two open bins."""
    from math import erf, sqrt

    edges = np.concatenate([[-np.inf], np.linspace(-4, 4, 41), [np.inf]])
    cdf = np.array([0.5 * (1 + erf(e / sqrt(2))) if np.isfinite(e) else (0.0 if e < 0 else 1.0) for e in edges])
    q = np.diff(cdf)
    p = np.histogram(u, bins=edges)[0] / max(u.size, 1)
    return float(np.abs(p - q).sum())


def rms(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def dist_km(lat, lon, lat0, lon0):
    la, lo, la0, lo0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((la - la0) / 2) ** 2 + np.cos(la) * np.cos(la0) * np.sin((lo - lo0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------------------------------------------------------------
# paper side: sigma_c, site means, selected fields of the held-out sets
# ---------------------------------------------------------------------------------------------------------------------
def site_tables(previous: dict) -> dict:
    """Per site: model levels, levels with water, sigma_c as installed, and the mean temperature and salinity of
    equation (4) (training period, 1 degree square; <site>_ch6_spacetime.npz of the builder, external disk)."""
    out = {}
    for s in SITES:
        v = np.load(CACHE / f"{s}_ch6_volume_eval_my.npz", allow_pickle=False)
        z = v["depth_native"].astype(float)
        wet = v["water_mask"].any(axis=(0, 1))
        r = {"depth_m": z.tolist(), "wet": wet.tolist(), "sigma_c": v["sigma_c_native"].astype(float).tolist(), "lat": CENTRES[s][0]}
        p = BUILD_CACHE / f"{s}_ch6_spacetime.npz"
        if p.exists():
            d = np.load(p, allow_pickle=False)
            T, S = d["thetao_mean_train"].astype(float), d["so_mean_train"].astype(float)
            assert np.allclose(d["depth"].astype(float), z[: d["depth"].size])
            r["thetao_mean"], r["so_mean"], r["means_source"] = T.tolist(), S.tolist(), str(p)
        else:
            r["thetao_mean"], r["so_mean"] = previous["sites"][s]["thetao_mean"], previous["sites"][s]["so_mean"]
            r["means_source"] = "carried over from the previous output (external disk not mounted)"
        # the installed sigma_c is equation (4) with the day-3 table: checked here, to 1e-9 m/s
        T, S = np.array(r["thetao_mean"], float), np.array(r["so_mean"], float)
        ok = np.isfinite(T) & np.isfinite(S)
        zz = z[: T.size][ok]
        Ti = insitu_temperature(T[ok], S[ok], zz, r["lat"])
        d3 = DOCS["quid024_day3_2019"]
        sc = sigma_c_eq4(Ti, S[ok], zz, steps(zz, LAYERS, d3["rmsd_T"]), steps(zz, LAYERS, d3["rmsd_S"]))
        assert np.allclose(sc, np.array(r["sigma_c"])[: T.size][ok], atol=1e-9), f"{s}: sigma_c is not equation (4) with the day-3 table"
        out[s] = r
    return out


def implied_sigma(site: dict, layers, sT_vals, sS_vals) -> np.ndarray:
    """Equation (4) at the levels of the site with a documented temperature and salinity table; NaN without a value."""
    z = np.array(site["depth_m"], float)
    T, S = np.array(site["thetao_mean"], float), np.array(site["so_mean"], float)
    out = np.full(z.shape, np.nan)
    n = T.size
    ok = np.isfinite(T) & np.isfinite(S)
    zz = z[:n][ok]
    sT, sS = steps(zz, layers, sT_vals), steps(zz, layers, sS_vals)
    Ti = insitu_temperature(T[ok], S[ok], zz, site["lat"])
    out[np.flatnonzero(ok)] = sigma_c_eq4(Ti, S[ok], zz, sT, sS)
    return out


def by_layer(site: dict, values: np.ndarray, weights: np.ndarray | None = None) -> list:
    """Root-mean-square of a level profile in each of the six layers, over the levels with water of the site."""
    z, wet = np.array(site["depth_m"], float), np.array(site["wet"], bool)
    lay = layer_of(z)
    out = []
    for i in range(len(LAYERS)):
        m = wet & (lay == i) & np.isfinite(values)
        out.append(float(np.sqrt(np.mean(values[m] ** 2))) if m.any() else None)
    return out


def paper_fields(sites: dict) -> dict:
    """The 200 selected estimate fields of every held-out reference date: error against the water of that date."""
    out = {}
    for s in SITES:
        v = np.load(CACHE / f"{s}_ch6_volume_eval_my.npz", allow_pickle=False)
        rec = np.load(CACHE / f"{s}_ch6_volume_eval_my.npy", mmap_mode="r")
        f3 = np.load(CACHE / f"{s}_field3d.npz", allow_pickle=False)
        zs, dn, mask = f3["depths"].astype(float), v["depth_native"].astype(float), v["water_mask"]
        sc = v["sigma_c_native"].astype(float)
        d3 = [str(x)[:10] for x in f3["dates"]]
        ny, nx, nz = mask.shape
        nwet = mask.sum(axis=2)
        assert all(mask[a, b, : nwet[a, b]].all() for a in range(ny) for b in range(nx)), "levels with water are not contiguous"
        W = {}
        for n in np.unique(nwet[nwet >= 2]):
            g = grid_10m(dn[n - 1])
            W[int(n)] = (g, np.stack([np.interp(g, dn[:n], row) for row in np.eye(n)], axis=1)) if g.size >= 2 else (g, None)
        sum2, sum1, cnt = np.zeros(nz), np.zeros(nz), np.zeros(nz)
        gi = {1: np.zeros((grad_mid(1).size, 2)), COARSE: np.zeros((grad_mid(COARSE).size, 2))}   # per interval: sum of squares, count
        gs_all = np.zeros(2)          # 10 m gradient from 200 m to the seabed (no 2000 m limit)
        u2 = np.zeros(2)
        u2_2000 = np.zeros(2)
        L = []
        for i, date in enumerate([str(x)[:10] for x in v["truth_dates"]]):
            water = f3["c"][d3.index(date)].astype(float)
            tr = np.empty(mask.shape)
            for a in range(ny):
                for b in range(nx):
                    tr[a, b] = np.interp(dn, zs, water[a, b])            # as build_ch6_selected_volume.py
            D = np.asarray(rec[np.sort(v["sel"][i])], dtype=float) - tr[None]
            Dm = np.where(mask[None], D, np.nan)
            sum2 += np.nansum(Dm ** 2, axis=(0, 1, 2)); sum1 += np.nansum(Dm, axis=(0, 1, 2)); cnt += np.isfinite(Dm).sum(axis=(0, 1, 2))
            U = Dm / sc
            u2 += [np.nansum(U ** 2), np.isfinite(U).sum()]
            U2 = U[..., dn <= BAND_DEEP]
            u2_2000 += [np.nansum(U2 ** 2), np.isfinite(U2).sum()]
            L.append(np.sqrt(np.nanmean(U.reshape(U.shape[0], -1) ** 2, axis=1)))
            for a in range(ny):
                for b in range(nx):
                    n = int(nwet[a, b])
                    if n < 2 or W[n][1] is None:
                        continue
                    g, w = W[n]
                    eg = D[:, a, b, :n] @ w.T
                    for st in gi:
                        sq = grad_sq(eg, st)
                        gi[st][:, 0] += np.nansum(sq, axis=0); gi[st][:, 1] += np.isfinite(sq).sum(axis=0)
                    if dn[n - 1] > BAND_DEEP:                              # the part below 2000 m, on the model levels
                        gfull = np.arange(GRID_STEP, dn[n - 1] + 1e-6, GRID_STEP)
                        ef = np.stack([np.interp(gfull, dn[:n], row) for row in D[:, a, b, :n]])
                        gg = np.diff(ef, axis=1) / GRID_STEP
                        mid = 0.5 * (gfull[1:] + gfull[:-1])
                        gs_all += [np.sum(gg[:, mid > BAND_SPLIT] ** 2), gg[:, mid > BAND_SPLIT].size]
                    else:
                        sq = grad_sq(eg, 1)[:, BAND_SEL["lower"]]
                        gs_all += [np.nansum(sq), np.isfinite(sq).sum()]
        L = np.concatenate(L)
        wet = cnt > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            gms = {st: np.where(gi[st][:, 1] > 0, gi[st][:, 0] / gi[st][:, 1], np.nan) for st in gi}
        r = {"dates": int(v["truth_dates"].size), "fields_per_date": int(v["sel"].shape[1]), "columns_with_water": int((nwet > 0).sum()),
             "values": int(cnt.sum()), "block": [str(v["truth_dates"][0])[:10], str(v["truth_dates"][-1])[:10]],
             "rms_by_level": [float(np.sqrt(sum2[j] / cnt[j])) if wet[j] else None for j in range(nz)],
             "mean_by_level": [float(sum1[j] / cnt[j]) if wet[j] else None for j in range(nz)],
             "rms_u": float(np.sqrt(u2[0] / u2[1])), "rms_u_to_2000m": float(np.sqrt(u2_2000[0] / u2_2000[1])),
             "level_L_median": float(np.median(L)), "level_L_p05": float(np.percentile(L, 5)), "level_L_p95": float(np.percentile(L, 95)),
             **{f"grad_rms_{nm}": band_rms(gms[STRIDE[nm]], nm) for nm in GRAD_NAMES},
             "grad_ms_10m": nan_list(gms[1]), "grad_ms_50m": nan_list(gms[COARSE]),
             "grad_rms_lower_to_seabed": float(np.sqrt(gs_all[0] / gs_all[1])) if gs_all[1] else None,
             "reanalysis_share": float(np.mean(v["used_source"][np.unique(v["sel"])] == 0))}
        rl = np.array([x if x is not None else np.nan for x in r["rms_by_level"]])
        r["rms_by_layer"] = by_layer(sites[s], rl)
        r["sigma_c_by_layer"] = by_layer(sites[s], np.array(sites[s]["sigma_c"]))
        out[s] = r
        print(f"paper fields {s}: rms u {r['rms_u']:.3f}, gradient {r['grad_rms_upper']} / {r['grad_rms_lower']} s^-1", flush=True)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Route D: dashboard series
# ---------------------------------------------------------------------------------------------------------------------
def dashboard() -> dict | None:
    """Class 4 mean-square differences of the product quality dashboard, GLOBAL_ANALYSISFORECAST_PHY_001_024 against
    profilers (dataset keys temperature_ins-pf and salinity_ins-pf), stored as served on 21 Nov 2026 in T7/pqd.
    The dashboard displays sqrt(value) as "RMSD" (its page code: Math.sqrt of the layer value) and its accuracy number
    is the unweighted mean of the daily values of the whole series, which this function reproduces as a check."""
    P = T7 / "pqd"
    if not P.is_dir():
        return None
    eans = {v: json.loads((P / f"class4_eans_{v}_global.json").read_text()) for v in ("temperature", "salinity")}
    out = {"source": "https://pqd.marine.copernicus.eu/srv/class4/{msd,bias,number_observations}?area=..&product=global-analysisforecast-phy-001-024&dataset={temperature,salinity}_ins-pf&layer=..&Group=horizon",
           "areas": {}}
    days_all = set()
    for area in sorted(set(PQD_AREA.values()) | {"global-full-domain"}):
        A = {"box": [eans["temperature"][area][k] for k in ("min_lat", "max_lat", "min_lon", "max_lon")], "layers": {}}
        for lk in LAYER_KEYS:
            e = {}
            for var in ("temperature", "salinity"):
                f = P / f"msd__{area}__{var}__{lk}.json"
                if not f.exists():
                    continue
                m = json.loads(f.read_text())
                if not isinstance(m, dict) or not m.get("fc03"):
                    continue
                n = {int(x["time"]): x["value"] for x in json.loads((P / f"nobs__{area}__{var}__{lk}.json").read_text())}
                b = json.loads((P / f"bias__{area}__{var}__{lk}.json").read_text())
                for h in PQD_HORIZONS:
                    ser = {int(x["time"]): x["value"] for x in m.get(h, []) if x["value"] is not None}
                    bs = {int(x["time"]): x["value"] for x in b.get(h, []) if x["value"] is not None}
                    t = np.array(sorted(set(ser) & set(n)))
                    if t.size == 0:
                        continue
                    days_all |= set(t.tolist())
                    w = np.array([n[x] for x in t], float)
                    val = np.array([ser[x] for x in t], float)
                    y = np.array([dt.datetime.fromtimestamp(x, dt.timezone.utc).year for x in t])
                    rec = {"rmsd": float(np.sqrt(np.sum(w * val) / np.sum(w))), "days": int(t.size), "values": int(w.sum()),
                           "first_day": f"{dt.datetime.fromtimestamp(int(t[0]), dt.timezone.utc):%Y-%m-%d}",
                           "last_day": f"{dt.datetime.fromtimestamp(int(t[-1]), dt.timezone.utc):%Y-%m-%d}",
                           "rmsd_unweighted_mean_of_days": float(np.sqrt(np.mean(val))),
                           "rmsd_2025": float(np.sqrt(np.sum(w[y == 2025] * val[y == 2025]) / np.sum(w[y == 2025]))) if (y == 2025).any() else None,
                           "days_2025": int((y == 2025).sum())}
                    tb = np.array(sorted(set(bs) & set(n)))
                    if tb.size:
                        wb = np.array([n[x] for x in tb], float)
                        rec["mean_difference_as_served"] = float(np.sum(wb * np.array([bs[x] for x in tb])) / np.sum(wb))
                    served = eans[var][area]["layers"].get(lk, {}).get(h)
                    if served is not None:
                        rec["accuracy_number_served_msd"] = served
                        # check: the served number is the plain mean of the daily series
                        full = np.array([v2 for v2 in ser.values()], float)
                        rec["served_equals_mean_of_days"] = bool(abs(np.mean(full) - served) < 2e-3 * max(served, 1e-6) + 2e-5)
                    e.setdefault(h, {})[var] = rec
            if e:
                A["layers"][lk] = e
        out["areas"][area] = A
    # Regional products of the dashboard with profile metrics that hold a site: the North-west Atlantic product
    # (nwatl-analysisforecast-phy-ice-017-001, box 34.88 to 54.46 N, 77 to 37.04 W, analysis only) holds the Grand Banks
    # site; the Iberia-Biscay-Ireland product (full domain 26 to 56 N, 19 W to 5 E, analysis and 1, 3, 5 days) holds
    # the Celtic Sea site. The served value is the mean square (as for the global product); period not served here.
    out["regional_products"] = {}
    for prod, area, site in (("nwatl-analysisforecast-phy-ice-017-001", "nwatl-full-domain", "grand_banks"),
                             ("ibi-analysisforecast-phy-005-001", "ibi-full-domain", "celtic_sea")):
        ft, fs = P / f"class4_eans_temperature_{prod}.json", P / f"class4_eans_salinity_{prod}.json"
        if not (ft.exists() and fs.exists()):
            continue
        tt, ss = json.loads(ft.read_text()).get(area), json.loads(fs.read_text()).get(area)
        if not tt or not ss:
            continue
        lays = sorted(tt["layers"])
        out["regional_products"][prod] = {
            "site": site, "area": area, "box": [tt[k] for k in ("min_lat", "max_lat", "min_lon", "max_lon")],
            "layers_m": [[int(k[:4]), int(k[5:9])] for k in lays],
            "horizons": {h: {"rmsd_T": [float(np.sqrt(tt["layers"][k][h])) for k in lays], "rmsd_S": [float(np.sqrt(ss["layers"][k][h])) for k in lays]}
                         for h in PQD_HORIZONS if all(h in tt["layers"][k] and h in ss["layers"].get(k, {}) for k in lays)}}
    d = sorted(days_all)
    out["first_day"] = f"{dt.datetime.fromtimestamp(d[0], dt.timezone.utc):%Y-%m-%d}"
    out["last_day"] = f"{dt.datetime.fromtimestamp(d[-1], dt.timezone.utc):%Y-%m-%d}"
    return out


def documents(sites: dict, dash: dict | None) -> dict:
    """Equation (4) with every documented temperature and salinity pair, by site and layer, against sigma_c as used."""
    out = {"tables": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in d.items()} for k, d in DOCS.items()}, "sites": {}}
    for s in SITES:
        site = sites[s]
        base = np.array(by_layer(site, np.array(site["sigma_c"])), dtype=float)
        r = {"sigma_c_by_layer": [None if not np.isfinite(x) else float(x) for x in base], "sources": {}}

        def add(key, layers, sT, sS, extra=None):
            imp = implied_sigma(site, layers, sT, sS)
            bl = np.array([np.nan if x is None else x for x in by_layer(site, imp)], float)
            # a layer counts only if every level with water of the layer has a documented value
            z, wet = np.array(site["depth_m"]), np.array(site["wet"], bool)
            lay = layer_of(z)
            for i in range(len(LAYERS)):
                m = wet & (lay == i)
                if m.any() and not np.isfinite(imp[m]).all():
                    bl[i] = np.nan
            r["sources"][key] = {"sigma_by_layer": [None if not np.isfinite(x) else float(x) for x in bl],
                                 "ratio_to_sigma_c": [None if not np.isfinite(x) else float(x) for x in bl / base], **(extra or {})}

        for key, d in DOCS.items():
            if s in d.get("sites", SITES):                      # a regional table only at the sites inside its domain
                add(key, d["layers"], d["rmsd_T"], d["rmsd_S"])
        if dash is not None:
            for area in (PQD_AREA[s], "global-full-domain"):
                A = dash["areas"][area]["layers"]
                for h in PQD_HORIZONS:
                    for which in ("rmsd", "rmsd_2025"):
                        sT = [A[lk][h]["temperature"][which] if lk in A and h in A[lk] and "temperature" in A[lk][h] else np.nan for lk in LAYER_KEYS]
                        sS = [A[lk][h]["salinity"][which] if lk in A and h in A[lk] and "salinity" in A[lk][h] else np.nan for lk in LAYER_KEYS]
                        sT = [np.nan if x is None else x for x in sT]; sS = [np.nan if x is None else x for x in sS]
                        tag = ("dash_region_" if area != "global-full-domain" else "dash_global_") + h + ("" if which == "rmsd" else "_2025")
                        add(tag, LAYERS, sT, sS, {"area": area})
        if dash is not None:
            for prod, rp in dash.get("regional_products", {}).items():
                if rp["site"] == s:
                    for h, v in rp["horizons"].items():
                        add(f"dash_{prod.split('-')[0]}_{h}", [tuple(x) for x in rp["layers_m"]], v["rmsd_T"], v["rmsd_S"], {"product": prod, "area": rp["area"]})
        out["sites"][s] = r
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Route A: Class 4 profile files
# ---------------------------------------------------------------------------------------------------------------------
def parse_dods(path: str) -> dict | None:
    """One DAP2 binary response (text header, 'Data:', then each array as two counts and big-endian values; Int16 is
    sent as 4 bytes)."""
    b = open(path, "rb").read()
    k = b.find(b"\nData:\n")
    if k < 0:
        return None
    p, out = k + 7, {}
    for line in b[:k].decode(errors="replace").splitlines():
        m = re.match(r"\s*(Float32|Float64|Int16)\s+(\w+)((?:\[\w+ = \d+\])+);", line)
        if not m:
            continue
        shape = [int(x) for x in re.findall(r"= (\d+)\]", m.group(3))]
        n = struct.unpack(">I", b[p:p + 4])[0]
        p += 8
        if n != int(np.prod(shape)):
            return None
        dtp = {"Float32": ">f4", "Float64": ">f8", "Int16": ">i4"}[m.group(1)]
        w = np.dtype(dtp).itemsize
        if p + n * w > len(b):
            return None
        out[m.group(2)] = np.frombuffer(b[p:p + n * w], dtype=dtp).reshape(shape).astype(float)
        p += n * w
    return out if {"depth", "observation", "best_estimate", "forecast", "persistence", "qc", "climatology"} <= set(out) else None


C4_Q = ["fc_obs", "best_obs", "fc_best", "pers_obs", "clim_obs"]     # per-profile level arrays (lead LEAD)


def class4(sites: dict, paper: dict) -> dict | None:
    root = T7 / "class4"
    if not (root / "profiles").is_dir() or not (root / "near_sites_500km.json").exists():
        return None
    near = json.loads((root / "near_sites_500km.json").read_text())      # day, system, site, index, km, lat, lon, juld
    z_lev = np.array(sites["atl3"]["depth_m"], float)
    nz = z_lev.size
    ids = {}
    for f in glob.glob(str(root / "ids" / "*.txt")):
        txt = open(f, errors="replace").read()
        m = re.search(r"id\[\d+\]\n(.*)", txt, flags=re.S)
        if m:
            ids[os.path.basename(f)[:-4]] = [x.strip().strip('"').strip() for x in m.group(1).replace("\n", " ").split(",")]
    # One float cycle can appear as two entries (the main profile and a short near-surface one) with the same day,
    # position and time: the entry with the most levels with good temperature and salinity is kept.
    chosen = {}
    entries = 0
    for day, sysname, site, idx, km, lat, lon, juld in near:
        if km > RADIUS_KM[site]:
            continue
        f = root / "profiles" / f"{day}_{sysname}_{idx:05d}.dods"
        d = parse_dods(str(f)) if f.exists() and f.stat().st_size > 2000 else None
        if d is None or d["forecast"].shape[2] != 10:
            continue
        entries += 1
        z, qc, ob = d["depth"][0], d["qc"][0], d["observation"][0]
        good = (qc[0] == 0) & (qc[1] == 0) & (z >= 0) & (z < 9000) & (np.abs(ob[0]) < 100) & (np.abs(ob[1]) < 100)
        gkey = (site, day, sysname, round(lat, 3), round(lon, 3), round(juld, 3))
        if gkey not in chosen or good.sum() > chosen[gkey][0]:
            chosen[gkey] = (int(good.sum()), idx, km, lat, lon)
    rows = []
    theta_test = []       # (model - obs) temperature against (theta - T) below 1000 m: what the observation holds
    for (site, day, sysname, _, _, _), (ngood, idx, km, lat, lon) in chosen.items():
        d = parse_dods(str(root / "profiles" / f"{day}_{sysname}_{idx:05d}.dods"))       # second read: memory stays small
        z, qc = d["depth"][0], d["qc"][0]
        ob, be, fc, pe, cl = d["observation"][0], d["best_estimate"][0], d["forecast"][0], d["persistence"][0], d["climatology"][0]
        good = (qc[0] == 0) & (qc[1] == 0) & (z >= 0) & (z < 9000) & (np.abs(ob[0]) < 100) & (np.abs(ob[1]) < 100)
        o = np.argsort(z[good], kind="stable")
        zz = z[good][o]
        keep = np.concatenate([[True], np.diff(zz) > 1e-3]) if zz.size else np.zeros(0, bool)
        if keep.sum() < 5:
            continue
        sel = np.flatnonzero(good)[o][keep]
        zz = z[sel]
        fkey = f"{day}_{sysname}"
        row = {"site": site, "day": day, "system": sysname, "km": km, "lat": lat, "lon": lon, "zmax": float(zz[-1]), "n_obs": int(zz.size),
               "id": ids[fkey][idx] if fkey in ids and idx < len(ids[fkey]) else None}

        def cmod(a):   # model counterpart (potential temperature) -> sound speed, NaN where missing
            okm = (np.abs(a[0][sel]) < 100) & (np.abs(a[1][sel]) < 100)
            c = np.full(zz.size, np.nan)
            if okm.any():
                c[okm] = sound_speed(a[0][sel][okm], a[1][sel][okm], zz[okm], lat, potential=True)
            return c

        def d_rms(a):  # root-mean-square temperature difference from the best estimate (screen for corrupt slots)
            okm = (np.abs(a[0][sel]) < 100) & (np.abs(be[0][sel]) < 100)
            return float(np.sqrt(np.mean((a[0][sel][okm] - be[0][sel][okm]) ** 2))) if okm.sum() >= 3 else np.nan

        row["dT_fc"] = [d_rms(fc[:, k]) for k in range(10)]
        row["dT_pe"] = [d_rms(pe[:, k]) for k in range(10)]
        c_obs_pot = sound_speed(ob[0][sel], ob[1][sel], zz, lat, potential=True)
        c_obs_ins = sound_speed(ob[0][sel], ob[1][sel], zz, lat, potential=False)
        c_be, c_cl = cmod(be), cmod(cl)
        c_fc = [cmod(fc[:, k]) for k in range(10)]
        c_pe = [cmod(pe[:, k]) for k in range(10)]
        okd = (zz > 1000) & (np.abs(be[0][sel]) < 100)
        if okd.sum() >= 3:
            t_if_pot = insitu_temperature(ob[0][sel][okd], ob[1][sel][okd], zz[okd], lat)   # in situ T if the value is potential
            theta_test.append((float(np.mean(be[0][sel][okd] - ob[0][sel][okd])), float(np.mean(ob[0][sel][okd] - t_if_pot)),
                               float(np.mean(cl[0][sel][okd] - ob[0][sel][okd])) if (np.abs(cl[0][sel][okd]) < 100).all() else np.nan))
        row["_c"] = {"zz": zz, "obs_pot": c_obs_pot, "obs_ins": c_obs_ins, "be": c_be, "cl": c_cl, "fc": c_fc, "pe": c_pe}
        rows.append(row)
    if not rows:
        return None
    # What does the observation hold? If the observation were in situ temperature and the model potential temperature,
    # model minus observation below 1000 m would equal theta - T (about -0.1 to -0.2 deg C). Slope of the regression
    # of (best estimate - observation) on (theta(obs) - obs): 1 = observation in situ, 0 = both potential.
    tt = np.array(theta_test)
    x, y = tt[:, 1], tt[:, 0]           # x = theta - T at the observed levels (negative below 1000 m)
    slope = float(np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2))
    mean_be_obs_deep, mean_theta_shift = float(y.mean()), float(x.mean())
    obs_insitu = abs(mean_be_obs_deep - mean_theta_shift) < abs(mean_be_obs_deep)
    conv = {"profiles_below_1000m": int(tt.shape[0]), "mean_best_minus_obs_T_below_1000m": mean_be_obs_deep,
            "mean_theta_minus_T_of_obs_below_1000m": mean_theta_shift, "regression_slope": slope,
            "mean_clim_minus_obs_T_below_1000m": float(np.nanmean(tt[:, 2])),
            "observation_taken_as": "in situ temperature" if obs_insitu else "potential temperature",
            "rule": "in situ if the mean of best estimate minus observation below 1000 m is nearer to theta - T than to zero"}
    # Corrupt forecast slots. In the files of some days one forecast slot holds a field of another place or season
    # (temperature 6 to 15 deg C from the best estimate over a whole profile, in one slot only; six such files of
    # September 2020 share one base day, validity day minus slot). Screen: a (validity day, slot) is dropped if the
    # median over the profiles of that day outside the Grand Banks radius of the root-mean-square temperature
    # difference between that slot and the best estimate exceeds CORRUPT_DT; a base day with three or more dropped
    # slots is dropped whole. The same screen is applied to the persistence slots.
    flagged = {}
    for kind in ("dT_fc", "dT_pe"):
        per = {}
        for r in rows:
            if r["site"] == "grand_banks":
                continue
            for k in range(10):
                if np.isfinite(r[kind][k]):
                    per.setdefault((r["day"], k), []).append(r[kind][k])
        bad = {key for key, v in per.items() if np.median(v) > CORRUPT_DT}
        base = {}
        for day, k in bad:
            b0 = f"{dt.datetime.strptime(day, '%Y%m%d').date() - dt.timedelta(days=k):%Y%m%d}"
            base.setdefault(b0, []).append((day, k))
        bad_base = {b0 for b0, v in base.items() if len(v) >= 3}
        flagged[kind] = {"day_slot": sorted(bad), "base_days": sorted(bad_base)}
        tag = "fc" if kind == "dT_fc" else "pe"
        for r in rows:
            for k in range(10):
                b0 = f"{dt.datetime.strptime(r['day'], '%Y%m%d').date() - dt.timedelta(days=k):%Y%m%d}"
                if (r["day"], k) in bad or b0 in bad_base:
                    r["_c"][tag][k] = np.full(r["_c"]["zz"].size, np.nan)
                    r.setdefault("dropped_" + tag, []).append(k)
    n = len(rows)
    E = {q: np.full((n, nz), np.nan, np.float32) for q in C4_Q}
    Ek = {q: np.full((n, 10, len(LAYERS), 2), 0.0) for q in ("fc_obs", "pers_obs", "fc_best")}    # per lead and layer: sum of squares, count
    # Sums for the comparison with the selected fields of the paper at the same depths with the same weights. For
    # every profile: A = sum of squares of the real error, B = sum of the mean square of the selected fields at the
    # same levels (or gradient intervals), N = count. Real over selected = sqrt(sum A / sum B) over profiles.
    G = {q: np.zeros((n, 4, 3)) for q in C4_Q}                      # gradient bands
    UM = {q: np.zeros((n, 3)) for q in C4_Q}                        # standardised error u, levels with water of the site
    LM = {q: np.zeros((n, len(LAYERS), 3)) for q in C4_Q}           # error by layer, m/s
    lay = layer_of(z_lev)
    pre = {s: {"wet": np.array(sites[s]["wet"], bool), "sc": np.array(sites[s]["sigma_c"], float), "pr": from_list(paper[s]["rms_by_level"]),
               "pm": {1: from_list(paper[s]["grad_ms_10m"]), COARSE: from_list(paper[s]["grad_ms_50m"])}} for s in SITES}
    for i, row in enumerate(rows):
        c = row.pop("_c")
        ps = pre[row["site"]]
        zz = c["zz"]
        cobs = c["obs_ins"] if obs_insitu else c["obs_pot"]
        prof = {"fc_obs": c["fc"][LEAD] - cobs, "best_obs": c["be"] - cobs, "fc_best": c["fc"][LEAD] - c["be"],
                "pers_obs": c["pe"][LEAD] - cobs, "clim_obs": c["cl"] - cobs}
        for q, e in prof.items():
            ok = np.isfinite(e)
            if ok.sum() < 5:
                continue
            el = interp_valid(zz[ok], e[ok], z_lev)
            E[q][i] = el
            v = np.isfinite(el) & ps["wet"] & np.isfinite(ps["pr"])
            UM[q][i] = [np.sum((el[v] / ps["sc"][v]) ** 2), np.sum((ps["pr"][v] / ps["sc"][v]) ** 2), v.sum()]
            for li in range(len(LAYERS)):
                vv = v & (lay == li)
                LM[q][i, li] = [np.sum(el[vv] ** 2), np.sum(ps["pr"][vv] ** 2), vv.sum()]
            eg = interp_valid(zz[ok], e[ok], GRID10)
            for b, nm in enumerate(GRAD_NAMES):
                sq, pm = grad_sq(eg, STRIDE[nm]), ps["pm"][STRIDE[nm]]
                vg = BAND_SEL[nm] & np.isfinite(sq) & np.isfinite(pm)
                G[q][i, b] = [sq[vg].sum(), pm[vg].sum(), vg.sum()]
        for k in range(10):
            for q, e in (("fc_obs", c["fc"][k] - cobs), ("pers_obs", c["pe"][k] - cobs), ("fc_best", c["fc"][k] - c["be"])):
                ok = np.isfinite(e)
                if ok.sum() < 5:
                    continue
                el = interp_valid(zz[ok], e[ok], z_lev)
                for li in range(len(LAYERS)):
                    v = el[(lay == li) & np.isfinite(el)]
                    Ek[q][i, k, li] = [float(np.sum(v ** 2)), v.size]
    site_of = np.array([r["site"] for r in rows])
    year = np.array([int(r["day"][:4]) for r in rows])
    rng = np.random.default_rng(20261121)
    out = {"source": "https://thredds.nci.org.au/thredds/catalog/rr6/intercomparison_files/catalog.html",
           "files": "class4_<day>_PSY4V3R1_orca12_profile.nc (2019-01-01 to 2023) and class4_<day>_GLO12V4_orca12_profile.nc (2024)",
           "temperature_convention": conv, "lead_slot": LEAD, "radius_km": RADIUS_KM, "profiles_used": n, "entries_read": entries,
           "corrupt_slots": {"threshold_degC": CORRUPT_DT, "forecast": flagged["dT_fc"], "persistence": flagged["dT_pe"],
                             "profiles_with_dropped_forecast_slot_%d" % LEAD: int(sum(1 for r in rows if LEAD in r.get("dropped_fc", [])))},
           "sites": {}}
    np.savez_compressed(T7 / "class4" / "class4_profiles_on_levels.npz", site=site_of, day=np.array([r["day"] for r in rows]),
                        km=np.array([r["km"] for r in rows]), **{f"E_{q}": E[q] for q in C4_Q})
    for s in SITES:
        m = site_of == s
        site = sites[s]
        wet = np.array(site["wet"], bool)
        sc = np.array(site["sigma_c"], float)
        r = {"profiles": int(m.sum()), "radius_km": RADIUS_KM[s]}
        if m.sum() == 0:
            out["sites"][s] = r
            continue
        rs = [rows[i] for i in np.flatnonzero(m)]
        r.update({"days": len({x["day"] for x in rs}), "first_day": min(x["day"] for x in rs), "last_day": max(x["day"] for x in rs),
                  "by_year": {str(y): int((year[m] == y).sum()) for y in sorted(set(year[m]))},
                  "by_system": {k: sum(1 for x in rs if x["system"] == k) for k in sorted({x["system"] for x in rs})},
                  "platforms": len({x["id"] for x in rs if x["id"]}) if any(x["id"] for x in rs) else None,
                  "median_km": float(np.median([x["km"] for x in rs])), "median_deepest_obs_m": float(np.median([x["zmax"] for x in rs])),
                  "profiles_from_2022_06": int(sum(1 for x in rs if x["day"] >= "20220601")),
                  "casts_by_radius_km": {str(int(rad)): int(sum(1 for x in rs if x["km"] <= rad)) for rad in (100, 150, 200, 250, 300)},
                  "site_deepest_level_with_water_m": float(z_lev[wet][-1]),
                  "share_observed_below_site_seabed_level": float(np.mean([x["zmax"] > z_lev[wet][-1] for x in rs]))})
        for q in C4_Q:
            e = E[q][m].astype(float)
            cnt = np.isfinite(e).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                rq = {"n_by_level": cnt.tolist(),
                      "rms_by_level": [float(np.sqrt(np.nanmean(e[:, j] ** 2))) if cnt[j] >= 20 else None for j in range(nz)],
                      "mean_by_level": [float(np.nanmean(e[:, j])) if cnt[j] >= 20 else None for j in range(nz)]}
            lay = layer_of(z_lev)
            rq["rms_by_layer"], rq["n_by_layer"], rq["ratio_to_sigma_c_by_layer"], rq["mean_by_layer"] = [], [], [], []
            for li in range(len(LAYERS)):
                cols = np.flatnonzero((lay == li) & wet)
                v = e[:, cols]
                okv = np.isfinite(v)
                nprof = int(okv.any(axis=1).sum())
                rq["n_by_layer"].append(nprof)
                if nprof < 20:
                    rq["rms_by_layer"].append(None); rq["ratio_to_sigma_c_by_layer"].append(None); rq["mean_by_layer"].append(None)
                    continue
                rq["rms_by_layer"].append(float(np.sqrt(np.mean(v[okv] ** 2))))
                rq["mean_by_layer"].append(float(np.mean(v[okv])))
                rq["ratio_to_sigma_c_by_layer"].append(float(np.sqrt(np.sum(v[okv] ** 2) / np.sum(np.broadcast_to(sc[cols], v.shape)[okv] ** 2))))
            u = e[:, wet] / sc[wet]
            oku = np.isfinite(u)
            per = np.array([[np.nansum(x ** 2), np.isfinite(x).sum()] for x in u])
            use = per[:, 1] > 0
            if use.sum() >= 20:
                boot = [np.sqrt(per[use][j, 0].sum() / per[use][j, 1].sum()) for j in rng.integers(0, use.sum(), (N_BOOT, use.sum()))]
                rq.update({"rms_u": float(np.sqrt(per[use, 0].sum() / per[use, 1].sum())), "rms_u_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                           "mean_u": float(np.mean(u[oku])), "l1_to_normal": l1_normal(u[oku]), "values_u": int(oku.sum()), "profiles_u": int(use.sum()),
                           "deepest_level_m": float(z_lev[wet][np.flatnonzero(oku.any(axis=0)).max()])})
            def matched(abn, prefix, real_key):
                """Real, selected (same depths, same weights) and their ratio with a bootstrap over profiles."""
                usem = abn[:, 2] > 0
                if usem.sum() < 20:
                    return
                a = abn[usem]
                tot = a.sum(axis=0)
                bs = a[rng.integers(0, a.shape[0], (N_BOOT, a.shape[0]))].sum(axis=1)       # (N_BOOT, 3)
                ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
                if real_key:
                    rq[real_key] = float(np.sqrt(tot[0] / tot[2]))
                    rq[real_key + "_ci95"] = ci(np.sqrt(bs[:, 0] / bs[:, 2]))
                rq[prefix + "selected_same_depths"] = float(np.sqrt(tot[1] / tot[2]))
                rq[prefix + "over_selected"] = float(np.sqrt(tot[0] / tot[1]))
                rq[prefix + "over_selected_ci95"] = ci(np.sqrt(bs[:, 0] / bs[:, 1]))
                rq[prefix + "n"], rq[prefix + "profiles"] = int(tot[2]), int(usem.sum())

            matched(UM[q][m], "rms_u_", None)
            for b, name in enumerate(GRAD_NAMES):
                matched(G[q][m][:, b], f"grad_{name}_", f"grad_rms_{name}")
            lm = LM[q][m].sum(axis=0)
            nl = (LM[q][m][:, :, 2] > 0).sum(axis=0)
            rq["over_selected_by_layer"] = [float(np.sqrt(lm[li, 0] / lm[li, 1])) if nl[li] >= 20 and lm[li, 1] > 0 else None for li in range(len(LAYERS))]
            r[q] = rq
        km_s = np.array([x["km"] for x in rs])
        ui = E["fc_obs"][m].astype(float)[km_s <= RADIUS_INNER_KM][:, wet] / sc[wet]
        r["within_inner_radius"] = {"radius_km": RADIUS_INNER_KM, "profiles": int(np.isfinite(ui).any(axis=1).sum()),
                                    "rms_u": rms(ui) if np.isfinite(ui).any(axis=1).sum() >= 20 else None}
        # sensitivity of the headline to the period and to the system: rms u of forecast minus observation
        uall = E["fc_obs"][m].astype(float)[:, wet] / sc[wet]
        day_s, sys_s = np.array([x["day"] for x in rs]), np.array([x["system"] for x in rs])
        r["subsets_rms_u"] = {}
        for name, selm in (("from_2022_06", day_s >= "20220601"), ("before_2022_06", day_s < "20220601"),
                           ("PSY4V3R1", sys_s == "PSY4V3R1"), ("GLO12V4", sys_s == "GLO12V4")):
            npf = int(np.isfinite(uall[selm]).any(axis=1).sum()) if selm.any() else 0
            r["subsets_rms_u"][name] = {"profiles": npf, "rms_u": rms(uall[selm]) if npf >= 20 else None}
        # growth with the forecast slot: root-mean-square by layer over the levels with water of the site
        r["by_slot"] = {}
        lay = layer_of(z_lev)
        for q in ("fc_obs", "pers_obs", "fc_best"):
            a = Ek[q][m]                                     # (profiles, slot, layer, 2)
            tot = a.sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                r["by_slot"][q] = {"rms_by_slot_and_layer": [[float(np.sqrt(tot[k, li, 0] / tot[k, li, 1])) if tot[k, li, 1] >= 100 else None
                                                              for li in range(len(LAYERS))] for k in range(10)],
                                   "rms_5_to_300m_by_slot": [float(np.sqrt(tot[k, 1:3, 0].sum() / tot[k, 1:3, 1].sum())) if tot[k, 1:3, 1].sum() >= 100 else None
                                                             for k in range(10)]}
        out["sites"][s] = r
        fo = r.get("fc_obs", {})
        print(f"class 4 {s}: {r['profiles']} profiles, rms u {fo.get('rms_u')}, gradient {fo.get('grad_rms_upper')} / {fo.get('grad_rms_lower')}", flush=True)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Routes B and C: gridded forecast minus verifying field
# ---------------------------------------------------------------------------------------------------------------------
def field_pair_sums(z_src, c_fc, c_ver, z_lev, acc):
    """Accumulate one forecast and its verifying field, both (n_columns, n_src_levels) with NaN below the seabed."""
    d = c_fc - c_ver
    for col in d:
        ok = np.isfinite(col)
        if ok.sum() < 2:
            continue
        el = interp_valid(z_src[ok], col[ok], z_lev, gap_rule=False)
        okl = np.isfinite(el)
        acc["sum2"][okl] += el[okl] ** 2; acc["sum1"][okl] += el[okl]; acc["cnt"][okl] += 1
        eg = interp_valid(z_src[ok], col[ok], GRID10, gap_rule=False)
        for st in (1, COARSE):
            sq = grad_sq(eg, st)
            okg = np.isfinite(sq)
            acc["g"][st][okg, 0] += sq[okg]; acc["g"][st][okg, 1] += 1
    acc["fields"] += 1
    acc["columns"] = d.shape[0]


def new_acc(nz):
    return {"sum2": np.zeros(nz), "sum1": np.zeros(nz), "cnt": np.zeros(nz), "fields": 0, "columns": 0,
            "g": {1: np.zeros((grad_mid(1).size, 2)), COARSE: np.zeros((grad_mid(COARSE).size, 2))}}


def finish_acc(acc, site, paper) -> dict:
    """Statistics of gridded pairs, and the same against the selected fields of the paper at the same levels and
    gradient intervals with the same weights (`over_selected`)."""
    wet = np.array(site["wet"], bool)
    sc = np.array(site["sigma_c"], float)
    pr = from_list(paper["rms_by_level"])
    ok = acc["cnt"] > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        rl = np.where(ok, np.sqrt(acc["sum2"] / acc["cnt"]), np.nan)
        ml = np.where(ok, acc["sum1"] / acc["cnt"], np.nan)
    m = ok & wet & np.isfinite(pr)
    r = {"pairs": int(acc["fields"]), "columns": int(acc["columns"]), "rms_by_level": nan_list(rl), "mean_by_level": nan_list(ml),
         "rms_by_layer": by_layer(site, rl),
         "rms_u": float(np.sqrt(np.sum(acc["sum2"][m] / sc[m] ** 2) / np.sum(acc["cnt"][m]))) if m.any() else None,
         "rms_u_over_selected": float(np.sqrt(np.sum(acc["sum2"][m] / sc[m] ** 2) / np.sum(acc["cnt"][m] * (pr[m] / sc[m]) ** 2))) if m.any() else None,
         "values_u": int(acc["cnt"][m].sum())}
    sl = by_layer(site, sc)
    r["ratio_to_sigma_c_by_layer"] = [None if (a is None or b is None) else a / b for a, b in zip(r["rms_by_layer"], sl)]
    for nm in GRAD_NAMES:
        st = STRIDE[nm]
        pm = from_list(paper["grad_ms_10m" if st == 1 else "grad_ms_50m"])
        g = acc["g"][st]
        v = BAND_SEL[nm] & (g[:, 1] > 0) & np.isfinite(pm)
        r[f"grad_rms_{nm}"] = float(np.sqrt(g[v, 0].sum() / g[v, 1].sum())) if v.any() else None
        r[f"grad_{nm}_over_selected"] = float(np.sqrt(g[v, 0].sum() / np.sum(g[v, 1] * pm[v]))) if v.any() else None
        r[f"grad_n_{nm}"] = int(g[v, 1].sum())
    return r


def rtofs(sites: dict, paper: dict) -> dict | None:
    """NOAA global RTOFS, regional z-level files: 72-hour forecast of the 00 UTC run of day D minus the nowcast (n024)
    of the run of day D + 3, both valid at 00 UTC of day D + 3, in a 1 degree square about the site centre."""
    import netCDF4

    root = T7 / "rtofs"
    if not root.is_dir():
        return None
    reg = {"grand_banks": "US_east", "ne_pacific": "US_west"}
    z_lev = np.array(sites["atl3"]["depth_m"], float)
    out = {"source": "https://noaa-nws-rtofs-pds.s3.amazonaws.com/rtofs.<YYYYMMDD>/rtofs_glo_3dz_{f072,n024}_6hrly_hvr_{US_east,US_west}.nc",
           "lead_hours": 72, "sites": {}}
    for s, region in reg.items():
        acc = new_acc(z_lev.size)
        dates = []
        lat0, lon0 = CENTRES[s]
        box = None
        for ff in sorted(glob.glob(str(root / f"f072_*_valid_*_{region}.nc"))):
            if os.path.basename(ff).startswith("._"):
                continue
            valid = re.search(r"valid_(\d{8})", ff).group(1)
            fn = root / f"n024_{valid}_valid_{valid}_{region}.nc"
            if not fn.exists():
                continue
            try:
                with netCDF4.Dataset(ff) as a, netCDF4.Dataset(str(fn)) as b:
                    if float(a["MT"][0]) != float(b["MT"][0]):
                        continue
                    if box is None:
                        la, lo = np.asarray(a["Latitude"][:]), np.asarray(a["Longitude"][:])
                        lo = np.where(lo > 180, lo - 360, lo)
                        jj, ii = np.nonzero((np.abs(la - lat0) <= 0.5) & (np.abs(lo - lon0) <= 0.5))
                        box = (jj.min(), jj.max() + 1, ii.min(), ii.max() + 1)
                        latm = la[box[0]:box[1], box[2]:box[3]]
                    zr = np.asarray(a["Depth"][:], float)
                    c = []
                    for d in (a, b):
                        T = np.ma.filled(d["temperature"][0, :, box[0]:box[1], box[2]:box[3]].astype(float), np.nan)
                        S = np.ma.filled(d["salinity"][0, :, box[0]:box[1], box[2]:box[3]].astype(float), np.nan)
                        T[np.abs(T) > 100] = np.nan; S[np.abs(S) > 100] = np.nan
                        cc = sound_speed(T, S, zr[:, None, None], latm[None], potential=True)
                        c.append(cc.reshape(zr.size, -1).T)
            except OSError:
                continue
            field_pair_sums(zr, c[0], c[1], z_lev, acc)
            dates.append(valid)
        if acc["fields"]:
            r = finish_acc(acc, sites[s], paper[s])
            r.update({"region_file": region, "validity_days": dates, "first": dates[0], "last": dates[-1]})
            out["sites"][s] = r
            print(f"RTOFS {s}: {r['pairs']} pairs, rms u {r['rms_u']}, gradient {r['grad_rms_upper']} / {r['grad_rms_lower']}", flush=True)
    return out if out["sites"] else None


def collector_pairs(sites: dict, paper: dict) -> dict:
    """Operational CMEMS forecasts stored by hex/forecast_collect.py against the latest stored value of the same
    validity day (best analysis once the download is 15 days or more after the validity day, manual issue 2.4)."""
    import netCDF4

    root = T7 / "cmems_anfc"
    runs = sorted(p.name for p in root.glob("20??-??-??") if (p / "run.json").exists()) if root.is_dir() else []
    out = {"folder": str(root), "download_dates": runs, "pairs": 0, "by_lead": {}, "sites": {}}
    if len(runs) < 2:
        out["note"] = "no pairs yet: a forecast needs a later download that holds the same validity day as an analysis"
        return out
    z_lev = np.array(sites["atl3"]["depth_m"], float)

    def load(run, site):
        with netCDF4.Dataset(str(root / run / f"{site}_thetao.nc")) as a, netCDF4.Dataset(str(root / run / f"{site}_so.nc")) as b:
            t = [str(x)[:10] for x in netCDF4.num2date(a["time"][:], a["time"].units)]
            T = np.ma.filled(a["thetao"][:].astype(float), np.nan); S = np.ma.filled(b["so"][:].astype(float), np.nan)
            z = np.asarray(a["depth"][:], float); la = np.asarray(a["latitude"][:], float)
        c = sound_speed(T, S, z[None, :, None, None], la[None, None, :, None], potential=True)
        return t, z, c                      # c (time, depth, lat, lon)

    for s in SITES:
        acc = {k: new_acc(z_lev.size) for k in range(10)}
        best = {k: 0 for k in range(10)}
        data = {run: load(run, s) for run in runs}
        for i, run in enumerate(runs):
            # base day of the forecast: ten forecast days are served, so the last validity day is base day + 9
            last = json.loads((root / run / "run.json").read_text()).get("last_validity_day")
            base = dt.date.fromisoformat(last) - dt.timedelta(days=9) if last else dt.date.fromisoformat(run)
            t, z, c = data[run]
            for k in range(10):
                vday = f"{base + dt.timedelta(days=k):%Y-%m-%d}"
                if vday not in t:
                    continue
                later = [r2 for r2 in runs[i + 1:] if dt.date.fromisoformat(r2) > dt.date.fromisoformat(vday) and vday in data[r2][0]]
                if not later:
                    continue
                ver = later[-1]
                tv, zv, cv = data[ver]
                best[k] += int((dt.date.fromisoformat(ver) - dt.date.fromisoformat(vday)).days >= 15)
                a, b = c[t.index(vday)], cv[tv.index(vday)]
                field_pair_sums(z, a.reshape(z.size, -1).T, b.reshape(z.size, -1).T, z_lev, acc[k])
        r = {}
        for k in range(10):
            if acc[k]["fields"]:
                r[str(k)] = finish_acc(acc[k], sites[s], paper[s])
                r[str(k)]["verified_by_best_analysis"] = best[k]
                out["pairs"] += acc[k]["fields"]
        out["sites"][s] = r
    if out["pairs"] == 0:
        out["note"] = "no pairs yet"
    return out


# ---------------------------------------------------------------------------------------------------------------------
# comparison, macros, printed report
# ---------------------------------------------------------------------------------------------------------------------
SIMILAR = 1.25            # "similar" = within a factor 1.25 either way (rule of the verdict words, stated in the output)
CODE = {"atl3": "Atl", "ne_pacific": "Nep", "indian_ocean": "Ind", "grand_banks": "Gbk", "celtic_sea": "Cel", "nw_australia": "Nwa",
        "north_sea": "Nse", "yellow_sea": "Yel", "persian_gulf": "Per"}
MONTHS = "January February March April May June July August September October November December".split()


def verdict(ratio_lo: float, ratio_hi: float) -> str:
    """Words for 'the paper's estimates are ... real 3-day forecast errors' from the interval of real / paper."""
    if ratio_hi < 1 / SIMILAR:
        return "larger than"
    if ratio_lo > SIMILAR:
        return "smaller than"
    if ratio_lo >= 1 / SIMILAR and ratio_hi <= SIMILAR:
        return "similar to"
    return "between similar to and " + ("larger than" if ratio_lo < 1 / SIMILAR else "smaller than")


def div(a, b):
    return None if (a is None or b is None or not b) else float(a) / float(b)


def comparison(R: dict) -> dict:
    """Per site: the real 3-day forecast error over the selected fields of the paper, at the same depths with the same
    weights (levels and gradient intervals observed by the profiles), and the documented values over sigma_c."""
    out = {"rule": f"real over selected below 1/{SIMILAR} (whole 95 % interval): the paper's estimates are larger; above {SIMILAR}: smaller; "
                   f"inside: similar; an interval across a limit is reported as between the two",
           "sites": {}}
    c4, rt, docs, pf = R.get("class4") or {"sites": {}}, R.get("rtofs") or {"sites": {}}, R["documents"]["sites"], R["paper_fields"]
    for s in SITES:
        p = pf[s]
        r = {"paper": {"rms_u": p["rms_u"], "rms_by_layer": p["rms_by_layer"], "sigma_c_by_layer": p["sigma_c_by_layer"],
                       "selected_over_sigma_c_by_layer": [div(x, y) for x, y in zip(p["rms_by_layer"], p["sigma_c_by_layer"])],
                       **{k: p[k] for k in p if k.startswith("grad_rms_")}}}
        d = docs[s]["sources"]
        for key in ("dash_region_fc03", "dash_global_fc03", "dash_region_ana", "dash_region_fc01", "dash_region_fc05", "quid030_glorys_2005_2016",
                    "quid024_hindcast_2019", "quid024_analysis_2024"):
            if key in d:
                r[key + "_over_sigma_c"] = d[key]["ratio_to_sigma_c"]
        a = c4["sites"].get(s, {})
        if a.get("fc_obs", {}).get("rms_u_over_selected") is not None:
            fo, fb, bo, po = a["fc_obs"], a["fc_best"], a["best_obs"], a["pers_obs"]
            r["class4"] = {"profiles": a["profiles"], "rms_u": fo["rms_u"], "rms_u_ci95": fo["rms_u_ci95"], "mean_u": fo["mean_u"],
                           "selected_rms_u_same_depths": fo["rms_u_selected_same_depths"],
                           "real_over_selected": fo["rms_u_over_selected"], "real_over_selected_ci95": fo["rms_u_over_selected_ci95"],
                           "real_over_sigma_c_by_layer": fo["ratio_to_sigma_c_by_layer"], "real_over_selected_by_layer": fo["over_selected_by_layer"],
                           "analysis_over_selected": bo.get("rms_u_over_selected"), "forecast_minus_best_over_selected": fb.get("rms_u_over_selected"),
                           "persistence_over_selected": po.get("rms_u_over_selected"),
                           "verdict_size": verdict(*fo["rms_u_over_selected_ci95"])}
            for nm in GRAD_NAMES:
                r["class4"][f"grad_{nm}_real_over_selected"] = fo.get(f"grad_{nm}_over_selected")
                r["class4"][f"grad_{nm}_real_over_selected_ci95"] = fo.get(f"grad_{nm}_over_selected_ci95")
                r["class4"][f"grad_{nm}_forecast_minus_best_over_selected"] = fb.get(f"grad_{nm}_over_selected")
                r["class4"][f"grad_{nm}_real"], r["class4"][f"grad_{nm}_selected_same_depths"] = fo.get(f"grad_rms_{nm}"), fo.get(f"grad_{nm}_selected_same_depths")
                if fo.get(f"grad_{nm}_over_selected_ci95"):
                    r["class4"][f"grad_{nm}_verdict"] = verdict(*fo[f"grad_{nm}_over_selected_ci95"])
        b = rt["sites"].get(s)
        if b:
            r["rtofs"] = {"pairs": b["pairs"], "rms_u": b["rms_u"], "over_selected": b["rms_u_over_selected"], "over_sigma_c_by_layer": b["ratio_to_sigma_c_by_layer"],
                          **{f"grad_{nm}_over_selected": b.get(f"grad_{nm}_over_selected") for nm in GRAD_NAMES}}
        out["sites"][s] = r
    return out


def long_date(iso: str) -> str:
    iso = iso.replace("-", "")
    return f"{int(iso[6:8])}~{MONTHS[int(iso[4:6]) - 1]} {iso[:4]}"


def make_macros(R: dict) -> dict:
    M: dict = {}
    f2 = lambda x: "n/a" if x is None else f"{x:.2f}"            # noqa: E731
    f1 = lambda x: "n/a" if x is None else f"{x:.1f}"            # noqa: E731
    f3 = lambda x: "n/a" if x is None else f"{x:.3f}"            # noqa: E731
    fi = lambda n: f"{int(n):,}".replace(",", "" if abs(int(n)) < 10000 else "\\,")   # 22 Nov 2026: one convention             # noqa: E731
    C, D, c4, rt, col = R["comparison"]["sites"], R.get("dashboard"), R.get("class4"), R.get("rtofs"), R["collector"]
    M["pfkFlagDocuments"] = 1 if D else 0
    M["pfkFlagClassFour"] = 1 if c4 else 0
    M["pfkFlagCollector"] = 1 if col["pairs"] else 0
    M["pfkFlagRtofs"] = 1 if rt else 0
    M["pfkCollectorPairs"] = fi(col["pairs"])
    M["pfkCollectorRuns"] = len(col["download_dates"])
    M["pfkRadiusKm"] = f"{RADIUS_KM['atl3']:.0f}"
    M["pfkGridStepM"] = f"{GRID_STEP:.0f}"
    M["pfkCoarseStepM"] = f"{GRID_STEP * COARSE:.0f}"
    M["pfkBandSplitM"] = f"{BAND_SPLIT:.0f}"
    M["pfkBandDeepM"] = f"{BAND_DEEP:.0f}"
    # documents
    d3, hc = DOCS["quid024_day3_2019"], DOCS["quid024_hindcast_2019"]
    M["pfkQuidDayThreeOverHindcastTMin"] = f2(min(a / b for a, b in zip(d3["rmsd_T"], hc["rmsd_T"])))
    M["pfkQuidDayThreeOverHindcastTMax"] = f2(max(a / b for a, b in zip(d3["rmsd_T"], hc["rmsd_T"])))
    if D:
        G = D["areas"]["global-full-domain"]["layers"]
        M["pfkDashFirst"], M["pfkDashLast"] = long_date(D["first_day"]), long_date(D["last_day"])
        M["pfkDashDays"] = fi(G["0005-0100m"]["fc03"]["temperature"]["days"])
        M["pfkDashValuesMillions"] = f"{sum(G[lk]['fc03']['temperature']['values'] for lk in G) / 1e6:.0f}"
        for i, lk in enumerate(LAYER_KEYS):
            tag = ["A", "B", "C", "D", "E", "F"][i]
            M[f"pfkDashT{tag}"] = f2(G[lk]["fc03"]["temperature"]["rmsd"])
            M[f"pfkDashS{tag}"] = f3(G[lk]["fc03"]["salinity"]["rmsd"])
        glob_r = [x for x in C["atl3"]["dash_global_fc03_over_sigma_c"] if x is not None]
        allg = [x for s in SITES for x in C[s]["dash_global_fc03_over_sigma_c"] if x is not None]
        M["pfkDashGlobalRatioMin"], M["pfkDashGlobalRatioMax"] = f2(min(allg)), f2(max(allg))
        # by region, the layers above 2000 m (the deepest layer holds under one per cent of the values)
        reg = {s: [x for x in C[s]["dash_region_fc03_over_sigma_c"][:5] if x is not None] for s in SITES}
        for s in SITES:
            if reg[s]:
                M[f"pfkDash{CODE[s]}RatioMin"], M[f"pfkDash{CODE[s]}RatioMax"] = f2(min(reg[s])), f2(max(reg[s]))
        deep = [x for s in DEEP for x in reg[s]]
        M["pfkDashDeepRatioMin"], M["pfkDashDeepRatioMax"] = f2(min(deep)), f2(max(deep))
        t = {h: G["0005-0100m"][h]["temperature"]["rmsd"] for h in PQD_HORIZONS}
        M["pfkDashGrowAnalysisToOnePct"] = f"{100 * (t['fc01'] / t['ana'] - 1):.0f}"
        M["pfkDashGrowOneToThreePct"] = f"{100 * (t['fc03'] / t['fc01'] - 1):.0f}"
        M["pfkDashGrowThreeToFivePct"] = f"{100 * (t['fc05'] / t['fc03'] - 1):.0f}"
        ns = D["areas"]["north-sea"]["layers"].get("0000-0005m", {}).get("fc03", {}).get("temperature", {})
        M["pfkDashNseValues"], M["pfkDashNseDays"] = fi(ns.get("values", 0)), fi(ns.get("days", 0))
    gl = [x for s in DEEP for x in (C[s].get("quid030_glorys_2005_2016_over_sigma_c") or [])[1:5] if x is not None]
    M["pfkGlorysRatioMin"], M["pfkGlorysRatioMax"] = f2(min(gl)), f2(max(gl))
    an = [x for s in DEEP for x in (C[s].get("quid024_analysis_2024_over_sigma_c") or [])[1:5] if x is not None]
    M["pfkAnalysisRatioMin"], M["pfkAnalysisRatioMax"] = f2(min(an)), f2(max(an))
    # Class 4
    if c4:
        M["pfkClassProfiles"] = fi(c4["profiles_used"])
        days = [c4["sites"][s][k] for s in SITES if c4["sites"][s].get("profiles") for k in ("first_day", "last_day")]
        M["pfkClassFirstYear"], M["pfkClassLastYear"] = min(days)[:4], max(days)[:4]
        M["pfkClassLeadDays"] = c4["lead_slot"]
        M["pfkClassDroppedSlots"] = len(c4["corrupt_slots"]["forecast"]["day_slot"])
        for s in SITES:
            a, k = c4["sites"][s], CODE[s]
            M[f"pfk{k}Profiles"] = fi(a.get("profiles", 0))
            cc = C[s].get("class4")
            if not cc:
                continue
            M[f"pfk{k}RmsU"], M[f"pfk{k}MeanU"] = f2(cc["rms_u"]), f2(cc["mean_u"])
            M[f"pfk{k}RmsULo"], M[f"pfk{k}RmsUHi"] = f2(cc["rms_u_ci95"][0]), f2(cc["rms_u_ci95"][1])
            M[f"pfk{k}Ratio"] = f2(cc["real_over_selected"])
            M[f"pfk{k}RatioLo"], M[f"pfk{k}RatioHi"] = f2(cc["real_over_selected_ci95"][0]), f2(cc["real_over_selected_ci95"][1])
            M[f"pfk{k}AnalysisRatio"], M[f"pfk{k}ModelRatio"] = f2(cc["analysis_over_selected"]), f2(cc["forecast_minus_best_over_selected"])
            M[f"pfk{k}PersistenceRatio"] = f2(cc["persistence_over_selected"])
            M[f"pfk{k}Platforms"] = fi(a["platforms"]) if a.get("platforms") else "n/a"
            M[f"pfk{k}MedianKm"] = f"{a['median_km']:.0f}"
            for nm, tag in zip(GRAD_NAMES, ("GradUpper", "GradLower", "GradUpperCoarse", "GradLowerCoarse")):
                M[f"pfk{k}{tag}Ratio"] = f2(cc[f"grad_{nm}_real_over_selected"])
                M[f"pfk{k}{tag}ModelRatio"] = f2(cc[f"grad_{nm}_forecast_minus_best_over_selected"])
            M[f"pfk{k}GradUpper"] = f3(a["fc_obs"].get("grad_rms_upper"))
            M[f"pfk{k}GradLower"] = f3(a["fc_obs"].get("grad_rms_lower"))
            M[f"pfk{k}PaperGradUpper"] = f3(cc["grad_upper_selected_same_depths"])
            M[f"pfk{k}PaperGradLower"] = f3(cc["grad_lower_selected_same_depths"])
        dc = [C[s]["class4"] for s in DEEP if C[s].get("class4")]
        if len(dc) == len(DEEP):
            M["pfkDeepProfiles"] = fi(sum(c4["sites"][s]["profiles"] for s in DEEP))
            M["pfkDeepRmsUMin"], M["pfkDeepRmsUMax"] = f2(min(x["rms_u"] for x in dc)), f2(max(x["rms_u"] for x in dc))
            for key, tag in (("real_over_selected", "Ratio"), ("analysis_over_selected", "AnalysisRatio"), ("forecast_minus_best_over_selected", "ModelRatio"),
                             ("persistence_over_selected", "PersistenceRatio")):
                M[f"pfkDeep{tag}Min"], M[f"pfkDeep{tag}Max"] = f2(min(x[key] for x in dc)), f2(max(x[key] for x in dc))
            for nm, tag in zip(GRAD_NAMES, ("GradUpper", "GradLower", "GradUpperCoarse", "GradLowerCoarse")):
                v = [x[f"grad_{nm}_real_over_selected"] for x in dc]
                w = [x[f"grad_{nm}_forecast_minus_best_over_selected"] for x in dc]
                M[f"pfkDeep{tag}RatioMin"], M[f"pfkDeep{tag}RatioMax"] = f2(min(v)), f2(max(v))
                M[f"pfkDeep{tag}ModelRatioMin"], M[f"pfkDeep{tag}ModelRatioMax"] = f2(min(w)), f2(max(w))
            lay = np.array([[np.nan if x is None else x for x in c["real_over_sigma_c_by_layer"][:5]] for c in dc])
            M["pfkDeepLayerRatioMin"], M["pfkDeepLayerRatioMax"] = f2(np.nanmin(lay)), f2(np.nanmax(lay))
            M["pfkDeepMeanUMin"], M["pfkDeepMeanUMax"] = f2(min(x["mean_u"] for x in dc)), f2(max(x["mean_u"] for x in dc))
        M["pfkSitesWithoutProfiles"] = len([s for s in SITES if not c4["sites"][s].get("profiles")])
        M["pfkShelfDeeperPctMin"] = f"{100 * min(c4['sites'][s]['share_observed_below_site_seabed_level'] for s in SHELF):.0f}"
        for s in SITES:
            if c4["sites"][s].get("profiles"):
                M[f"pfk{CODE[s]}DeeperPct"] = f"{100 * c4['sites'][s]['share_observed_below_site_seabed_level']:.0f}"
        # statements of sections_new/forecastcheck.tex that must hold as written
        assert all(C[s]["class4"]["real_over_selected_ci95"][1] < 1.0 for s in DEEP), "deep sites: selected fields larger than the measured error"
        assert C["yellow_sea"]["class4"]["real_over_selected_ci95"][0] > 1.0, "Yellow Sea: selected fields smaller than the measured error"
        assert [s for s in SITES if not c4["sites"][s].get("profiles")] == ["north_sea", "persian_gulf"]
        assert max(days) < min(R["paper_fields"][s]["block"][0] for s in SITES).replace("-", ""), "measured before the held-out period"
        assert max(C[s]["class4"]["grad_upper_real_over_selected"] for s in DEEP) <= max(C[s]["class4"]["grad_lower_real_over_selected"] for s in DEEP)
        assert min(C[s]["class4"]["grad_upper_real_over_selected_ci95"][0] for s in DEEP) > max(C[s]["class4"]["grad_upper_forecast_minus_best_over_selected"] for s in DEEP)
    for s in SITES:
        c3 = (col.get("sites", {}).get(s) or {}).get(str(LEAD))
        if c3:
            M[f"pfkCollector{CODE[s]}Pairs"], M[f"pfkCollector{CODE[s]}Ratio"] = c3["pairs"], f2(c3["rms_u_over_selected"])
            M[f"pfkCollector{CODE[s]}GradUpperRatio"] = f2(c3.get("grad_upper_over_selected"))
    if rt:
        for s, b in rt["sites"].items():
            k = CODE[s]
            M[f"pfkRtofs{k}Pairs"], M[f"pfkRtofs{k}RmsU"], M[f"pfkRtofs{k}Ratio"] = b["pairs"], f2(b["rms_u"]), f2(b["rms_u_over_selected"])
            M[f"pfkRtofs{k}GradUpperRatio"] = f2(C[s]["rtofs"]["grad_upper_over_selected"])
    return {k: v for k, v in M.items()}


def print_report(R: dict) -> None:
    f = lambda x: "   - " if x is None else f"{x:5.2f}"          # noqa: E731
    C = R["comparison"]["sites"]
    print("\nReal 3-day forecast error over the selected fields of the paper, same depths and weights (Class 4, forecast minus observation)")
    print(f"{'site':21s} {'casts':>5s} {'rms u':>6s} {'size: real/selected (95 %)':>28s} {'analysis':>8s} {'fc-best':>7s} {'persist':>7s} | "
          f"gradient real/selected 10 m: upper, lower; 50 m: upper, lower | fc-best 10 m: upper, lower")
    for s in SITES:
        c = C[s].get("class4")
        if not c:
            print(f"{SITE_NAMES[s]:21s} {0:5d}   no in situ profile within {RADIUS_KM[s]:.0f} km")
            continue
        print(f"{SITE_NAMES[s]:21s} {c['profiles']:5d} {c['rms_u']:6.2f} {c['real_over_selected']:10.2f} ({c['real_over_selected_ci95'][0]:.2f} to {c['real_over_selected_ci95'][1]:.2f}) "
              f"{f(c['analysis_over_selected']):>8s} {f(c['forecast_minus_best_over_selected']):>7s} {f(c['persistence_over_selected']):>7s} | "
              + " ".join(f(c[f'grad_{nm}_real_over_selected']) for nm in GRAD_NAMES) + " | "
              + " ".join(f(c[f'grad_{nm}_forecast_minus_best_over_selected']) for nm in GRAD_NAMES[:2]) + f"   estimates {c['verdict_size']} the forecast error")
    print("\nBy layer (0-5, 5-100, 100-300, 300-800, 800-2000, 2000-5000 m)")
    for s in SITES:
        c = C[s].get("class4") or {}
        row = [("class 4 3-day / sigma_c", c.get("real_over_sigma_c_by_layer")), ("class 4 3-day / selected", c.get("real_over_selected_by_layer")),
               ("dashboard region 3-day / sigma_c", C[s].get("dash_region_fc03_over_sigma_c")), ("dashboard global 3-day / sigma_c", C[s].get("dash_global_fc03_over_sigma_c")),
               ("selected fields / sigma_c", C[s]["paper"]["selected_over_sigma_c_by_layer"]), ("RTOFS 72 h - nowcast / sigma_c", (C[s].get("rtofs") or {}).get("over_sigma_c_by_layer"))]
        for name, v in row:
            if v:
                print(f"  {SITE_NAMES[s]:21s} {name:33s} " + " ".join(f(x) for x in v))
    for s, b in ((R.get("rtofs") or {}).get("sites") or {}).items():
        c = C[s]["rtofs"]
        print(f"RTOFS {SITE_NAMES[s]}: {b['pairs']} pairs, size over selected {f(c['over_selected'])}, gradient over selected " + " ".join(f(c[f'grad_{nm}_over_selected']) for nm in GRAD_NAMES))
    col = R["collector"]
    print(f"\ncollector: {len(col['download_dates'])} download date(s), {col['pairs']} forecast and analysis pairs. {col.get('note', '')}")


# ---------------------------------------------------------------------------------------------------------------------
def main() -> int:
    previous = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    R: dict = {"definitions": {"lead_slot": LEAD, "grid_step_m": GRID_STEP, "bands_m": [[GRID_STEP, BAND_SPLIT], [BAND_SPLIT, BAND_DEEP]],
                               "layers_m": LAYERS, "radius_km": RADIUS_KM}}
    R["sites"] = site_tables(previous)
    R["paper_fields"] = paper_fields(R["sites"])
    carried = []
    for key, fn in (("dashboard", dashboard), ("class4", lambda: class4(R["sites"], R["paper_fields"])), ("rtofs", lambda: rtofs(R["sites"], R["paper_fields"]))):
        val = fn()
        if val is None and previous.get(key):
            val = previous[key]
            carried.append(key)
        R[key] = val
    R["documents"] = documents(R["sites"], R["dashboard"])
    R["collector"] = collector_pairs(R["sites"], R["paper_fields"])
    R["carried_over"] = carried
    R["comparison"] = comparison(R)
    macros = make_macros(R)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    os.replace(tmp, OUT_JSON)
    lines = ["% Generated by experiments/paper_c/paper_forecastcheck.py; do not edit by hand.",
             "% Estimate errors of the paper against documented and measured 3-day forecast errors (routes D, A, B, C).",
             "% Flags: 1 = the route has data in this file, 0 = it has none."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(macros.items())]
    tmpm = MACROS.with_suffix(".tex.tmp")
    tmpm.write_text("\n".join(lines) + "\n")
    os.replace(tmpm, MACROS)
    print_report(R)
    print(f"wrote {OUT_JSON}\nwrote {MACROS} ({len(macros)} macros)")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    raise SystemExit(main())
