"""Propagation loss of the Spherical and Range-independent settings against
the Range-dependent setting at the nine comparison sites.

Feeds the fidelity comparison of the paper and of its supplement: the tables
of the difference medians and of the parts of the Range-independent
difference, the per-site figures and the numbers quoted in the text.

At each site 600 source-platform geometries are drawn once from a fixed seed
over the 2 deg x 2 deg CMEMS window centred on the site, clipped to
200 x 200 km, and each is evaluated at 10, 15 and 20 Hz:

  rd        Range-dependent: the slice between the two points with the GEBCO
            seabed and the sediment class along it and the CMEMS profile at
            each range step, solved from the geometry's source depth;
  rd_flat   the same slice with the seabed replaced by the flat seabed the
            Range-independent setting uses (profile and sediment class still
            vary along the slice);
  rd_flat_sed  the flat seabed and the box's most common sediment class, with
            only the profile varying along the slice (the companion solve that
            isolates the water column: ri - rd_flat_sed is the effect of
            averaging the profile over range, rd_flat_sed - rd_flat that of the
            sediment variation, rd_flat - rd that of the bathymetry);
  ri        Range-independent: marlin's own reduction of the slice (box-median
            profile over water columns, flat seabed at the median water depth,
            the most common sediment class of the box), solved from the
            geometry's source depth to its range;
  ri_fixed  the same medium solved once per site and frequency from
            min(150 m, half the flat seabed depth) out to 200 km and read at
            the geometry's range and receiver depth by bilinear interpolation
            (the fixed-grid protocol);
  sph       Spherical: 20 log10 of the slant range.

Every setting is read at the last range step of the Range-dependent solution
and at the receiver depth, as the environment reads it. The flat-seabed
settings (ri, ri_fixed, rd_flat, rd_flat_sed) can only hold a source or
receiver inside the flat water column: an endpoint below the flat seabed is
moved up to the flat depth minus 10 m (sz_flat, pz_flat in the outputs), as
the environment's field lookup reads its seabed row for a platform below the
flat seabed; the site statistics count these geometries (n_endpoints_moved).
Differences are the setting's loss minus the Range-dependent loss at the same
geometry and frequency.

Geometry sampling: positions uniform over the box, depths uniform between
10 m and the lesser of 500 m and the local water depth minus 10 m, horizontal
range 2-200 km; a geometry is redrawn if an endpoint is on land or in less
than 25 m of water, or if the slice crosses water shallower than 15 m.

Reads the global GEBCO grid and the CMEMS temperature and salinity of each
site (downloaded on first use). Writes, in the output group
``fidelity_sites``:

  <slug>.npz          per-geometry positions, depths, ranges and the loss of
                      every setting at every frequency
  <slug>_slices.npz   the four longest slices and the Range-independent field
                      at 10 and 20 Hz from one shared source depth (figures)
  <slug>.json         per-site statistics
  fidelity_sites.json all sites; fidelity_numbers.txt the numbers quoted in
                      the text
  fidelity_parts_rows.tex, fidelity_median_rows.tex
                      the rows of the two supplement tables

Heavy: about nine parabolic-equation solutions per geometry and frequency,
600 geometries at each of nine sites, on a pool of worker processes; run it
with no other heavy job on the machine. ``--collect`` and ``--restat`` only
read the stored results and take seconds.

    python -m experiments.paper_a run fidelity-sites [--sites slug ...] [--workers 8]
                                                     [--n-geometries 600] [--collect]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import multiprocessing as mp
import time

import numpy as np

from .. import paths
from ..sites import DATE, SITES, gebco_global

GROUP = "fidelity_sites"
#: Directory of the stored results of this step and of the other fidelity steps.
OUT = paths.OUTPUT / GROUP
FREQS = [10.0, 15.0, 20.0]
SETTINGS = ["sph", "ri_fixed", "ri", "rd_flat_sed", "rd_flat", "rd"]
N_GEOM = 600
GEOM_SEED = 2026
HALF_BOX_DEG = 1.0  # 2 deg x 2 deg window centred on the site
BOX_MAX_M = 200_000.0  # sampling domain clipped to 200 x 200 km
R_MIN_M, R_MAX_M = 2_000.0, 200_000.0
Z_MIN_M, Z_MAX_M, Z_MARGIN_M = 10.0, 500.0, 10.0
MIN_ENDPOINT_DEPTH_M = 25.0
MIN_PATH_DEPTH_M = 15.0
OCEAN_RES_M = 1_000.0  # horizontal grid of the ocean model (as in training)
SLICE_RES_M = 100.0  # sampling of the slice handed to the parabolic-equation solver
Z_FIXED_MAX_M = 150.0  # fixed-grid source depth: min(150 m, d_max / 2)
DEEP_SITE_M = 3_000.0  # shallower boxes cut the vertical grid 500 m below the seabed
GRID_LENGTH_M = 200_000.0
N_SLICES_FIG = 4
FIG_FREQS = [10.0, 20.0]
#: Depth step, in wavelengths, of the solves drawn in the section figures of
#: boxes shallower than DEEP_SITE_M: lambda/32 puts 8-50 rows across a
#: 30-120 m water column and lambda/64 twice that, so the drawn field is
#: smooth. The deep boxes draw at DZ_STAT, already thousands of rows.
FIG_DZ_SHALLOW = 1.0 / 64.0
#: Depth step, in wavelengths, of the 600-geometry solves at every box.
#: The convergence step (fidelity.convergence): the environment's lambda/8 is not converged in
#: shallow water (up to 12 dB from lambda/128 below 145 dB, and the contact
#: range over the Yellow Sea gravel moves from 69 to 98 km), and in deep water
#: its contact range is within 0.6 km of lambda/128 but the loss on the
#: interference fringes is up to 4 dB off; lambda/32 is within 1.7 dB of
#: lambda/128 with the same contact range at every geometry tested. It is
#: also within shallow-water practice: Collins' RAM reference case runs 50 Hz
#: at 2 m (lambda/15) and Oliveira, Lin and Porter (2021) use lambda/10 to
#: lambda/15 under a guideline of at most lambda/4.
DZ_STAT = 1.0 / 32.0
# Source level minus noise level minus detection threshold of the search task:
# contact when the propagation loss is at most 90 dB.
DETECT_PL_DB = 190.0 - 90.0 - 10.0
#: Width of PyRAM's artificial absorbing layer, in wavelengths below the
#: parameter profile. PyRAM ramps the layer's attenuation up from the
#: sediment's own value, so a low-loss bottom (the clay of most of these
#: sites is 0.081 dB per wavelength) barely absorbs and the default 20
#: wavelengths lets energy return from the bottom of the grid. A convergence
#: test over 20 to 320 wavelengths (the fidelity.convergence step)
#: leaves the contact range unchanged to the metre and the loss within 1 dB
#: wherever it is below about 145 dB; beyond that the field depends on the
#: termination and is 50 dB past anything detectable. 80 is the smallest
#: value that is converged over the detectable range at every site.
LYRW = 80
#: Losses above this are far beyond any detection in this study; the solver's
#: value there is reported but not relied upon (see the convergence test).
UNRELIABLE_PL_DB = 145.0
B_BOOT = 2_000

# The current site. Set in the parent process (set_site, setup_site) before the
# worker pool is forked, so that every worker inherits it; the other fidelity
# and verification steps that solve at one site use the same state.
#: Ocean model of the current site.
OCEAN = None
#: Parabolic-equation solver of the current site.
PYRAM = None
#: The library's reduction of a slice to the Range-independent medium.
REDUCER = None
#: Fixed-grid Range-independent field of the current site at each frequency.
RI_FIELDS: dict[float, object] = {}
#: Flat seabed depth of the Range-independent medium (median water depth), m.
D_FLAT = None


# ── site set-up ───────────────────────────────────────────────────────────


def region(lat: float, lon: float) -> dict:
    """The 2 deg x 2 deg window centred on (``lat``, ``lon``) as a ``region`` block."""
    return {
        "lat_min": lat - HALF_BOX_DEG,
        "lat_max": lat + HALF_BOX_DEG,
        "lon_min": lon - HALF_BOX_DEG,
        "lon_max": lon + HALF_BOX_DEG,
    }


def box_depths(lat: float, lon: float) -> tuple[float, float]:
    """Deepest and median water depth of the GEBCO box (water cells only)."""
    from marlin.data.gebco import gebco_to_depth, load_gebco_bathymetry

    r = region(lat, lon)
    _, _, elev = load_gebco_bathymetry(
        gebco_global(), r["lat_min"], r["lat_max"], r["lon_min"], r["lon_max"]
    )
    d = gebco_to_depth(np.asarray(elev, dtype=float))
    water = d[d > 0]
    return float(water.max()), float(np.median(water))


def build_ocean(lat: float, lon: float, d_max: float):
    """The ocean model of a site's window: GEBCO seabed, CMEMS profiles on
    :data:`~experiments.paper_a.sites.DATE` and the sediment database.
    ``d_max`` is the deepest water of the window (:func:`box_depths`)."""
    from marlin.config.schema import OceanConfig
    from marlin.ocean.real import RealOcean

    cfg = {
        "type": "real",
        "region": region(lat, lon),
        "time": dict(DATE),
        "gebco_path": gebco_global(),
        "bathymetry": {"type": "gebco"},
        "sediment": {"type": "database"},
        "resolution": {"horizontal_m": OCEAN_RES_M, "vertical_m": 10.0},
        "max_depth_m": float(d_max + 500.0) if d_max < DEEP_SITE_M else None,
        "ssp_mismatch": {"enabled": False},
    }
    return RealOcean(OceanConfig.model_validate(cfg))


def set_site(ocean, solver) -> None:
    """Make ``ocean`` the current site, solved with ``solver`` (parent only):
    sets :data:`OCEAN`, :data:`PYRAM`, :data:`REDUCER` and :data:`D_FLAT`."""
    global OCEAN, PYRAM, REDUCER, D_FLAT
    from marlin.acoustics.cached import CachedPropagation

    OCEAN = ocean
    PYRAM = solver
    REDUCER = CachedPropagation(PYRAM, OCEAN, slice_resolution_m=SLICE_RES_M)
    b = np.asarray(OCEAN._bathy_2d, dtype=float)
    D_FLAT = float(np.median(b[b > 0]))


def setup_site(lat: float, lon: float, d_max: float) -> None:
    """Build the ocean, the solver, the reducer and the fixed grids (parent only)."""
    global RI_FIELDS
    from marlin.acoustics.cached import _Field
    from marlin.acoustics.pyram import PyRAMModel

    set_site(build_ocean(lat, lon, d_max), PyRAMModel(lyrw=LYRW, dz_coeff=DZ_STAT))
    z_fixed = fixed_source_depth()
    RI_FIELDS = {}
    for f in FREQS:
        sl = ri_slice(GRID_LENGTH_M, z_fixed, z_fixed)
        res = PYRAM.run(sl, f, z_fixed, z_fixed)
        assert res.model_name == "pyram", res.model_name
        RI_FIELDS[f] = _Field(res)


def fixed_source_depth() -> float:
    """Source depth of the fixed-grid Range-independent field: min(Z_FIXED_MAX_M, half the flat seabed depth)."""
    return min(Z_FIXED_MAX_M, 0.5 * D_FLAT)


def flat_endpoint_cap() -> float:
    """Deepest source or receiver the flat-seabed settings can hold."""
    return min(D_FLAT, float(OCEAN.z_vals[-1])) - Z_MARGIN_M


def ri_slice(length_m: float, source_depth: float, receiver_depth: float):
    """A slice of the Range-independent medium of the current ocean."""
    from marlin.ocean.base import OceanSlice

    n = int(length_m / SLICE_RES_M) + 1
    ranges = np.linspace(0.0, length_m, n)
    z = OCEAN.z_vals
    rr, zz = np.meshgrid(ranges, z, indexing="ij")
    sl = OceanSlice(
        sound_speeds=np.zeros((n, z.size)),
        ranges=ranges,
        depths=z,
        bathymetry=np.zeros(n),
        density=np.zeros(n),
        ssr=np.zeros(n),
        attenuation=np.zeros(n),
        source_depth=source_depth,
        receiver_depth=receiver_depth,
        total_range=length_m,
        rr_mesh=rr,
        zz_mesh=zz,
        sediment_gradient_s=OCEAN._sediment_gradient_s,
        sediment_gradient_layer_m=OCEAN._sediment_gradient_layer_m,
    )
    return REDUCER._range_independent_slice(sl)


# ── geometries ────────────────────────────────────────────────────────────


def draw_geometries(ocean, n: int, seed: int = GEOM_SEED) -> dict:
    """``n`` source-platform geometries over ``ocean`` from a fixed seed
    (positions, depths and horizontal range, with the number of draws made)."""
    rng = np.random.default_rng(seed)
    lx, ly = min(ocean.x_size, BOX_MAX_M), min(ocean.y_size, BOX_MAX_M)
    cols = {k: [] for k in ("sx", "sy", "px", "py", "sz", "pz", "r")}
    n_drawn = 0
    while len(cols["r"]) < n:
        sx, sy, px, py = rng.uniform((0.0, 0.0, 0.0, 0.0), (lx, ly, lx, ly))
        n_drawn += 1
        r = float(math.hypot(px - sx, py - sy))
        if not (R_MIN_M <= r <= R_MAX_M):
            continue
        ds, dp = ocean.get_bathymetry_at(sx, sy), ocean.get_bathymetry_at(px, py)
        if ds < MIN_ENDPOINT_DEPTH_M or dp < MIN_ENDPOINT_DEPTH_M:
            continue
        m = max(int(r / SLICE_RES_M), 2)
        path = ocean._bathy_interp(
            np.column_stack([np.linspace(sx, px, m), np.linspace(sy, py, m)])
        )
        if float(np.min(path)) < MIN_PATH_DEPTH_M:
            continue
        sz = rng.uniform(Z_MIN_M, min(Z_MAX_M, ds - Z_MARGIN_M))
        pz = rng.uniform(Z_MIN_M, min(Z_MAX_M, dp - Z_MARGIN_M))
        for k, v in zip(cols, (sx, sy, px, py, sz, pz, r), strict=True):
            cols[k].append(float(v))
    out = {k: np.asarray(v) for k, v in cols.items()}
    out["n_drawn"] = n_drawn
    return out


# ── one geometry, all settings and frequencies (worker) ──────────────────


def _solve_geometry(g: tuple, flat_only: bool = False) -> dict:
    """One geometry in every setting. The flat-seabed settings (ri, ri_fixed,
    rd_flat, rd_flat_sed) can only hold a source or receiver inside the flat
    water column, so an endpoint below the flat seabed is moved up to the
    cap (flat depth minus Z_MARGIN_M), as the environment's field lookup
    reads its seabed row for a platform below the flat seabed; the depths
    used are returned as sz_flat and pz_flat. flat_only skips the
    Range-dependent solve (used to repair stored runs)."""
    sx, sy, px, py, sz, pz = g
    sl = OCEAN.get_slice(
        (sx, sy), (px, py), resolution=SLICE_RES_M, source_depth=sz, receiver_depth=pz
    )
    n = len(sl.ranges)
    cap = flat_endpoint_cap()
    szf, pzf = min(sz, cap), min(pz, cap)
    sl_flat = dataclasses.replace(
        sl,
        bathymetry=np.full(n, min(D_FLAT, float(sl.depths[-1]))),
        source_depth=szf,
        receiver_depth=pzf,
    )
    sl_ri = REDUCER._range_independent_slice(
        dataclasses.replace(sl, source_depth=szf, receiver_depth=pzf)
    )
    sl_flat_sed = dataclasses.replace(
        sl_flat,
        density=np.full(n, float(sl_ri.density[0])),
        ssr=np.full(n, float(sl_ri.ssr[0])),
        attenuation=np.full(n, float(sl_ri.attenuation[0])),
    )
    out = {s: np.full(len(FREQS), np.nan) for s in SETTINGS}
    out["r_last"] = np.full(len(FREQS), np.nan)
    out["t_solve"] = np.zeros((4, len(FREQS)))
    out["sz_flat"], out["pz_flat"] = szf, pzf
    ok = True
    for i, f in enumerate(FREQS):
        res = None if flat_only else PYRAM.run(sl, f, sz, pz)
        res_flat = PYRAM.run(sl_flat, f, szf, pzf)
        res_flat_sed = PYRAM.run(sl_flat_sed, f, szf, pzf)
        res_ri = PYRAM.run(sl_ri, f, szf, pzf)
        solved = [r for r in (res, res_flat, res_flat_sed, res_ri) if r is not None]
        if any(r.model_name != "pyram" for r in solved):
            ok = False
            continue
        r_last = float(solved[0].ranges[-1])
        out["r_last"][i] = r_last
        if res is not None:
            out["rd"][i] = res.pl_at_receiver
        out["rd_flat"][i] = res_flat.pl_at_receiver
        out["rd_flat_sed"][i] = res_flat_sed.pl_at_receiver
        out["ri"][i] = res_ri.pl_at_receiver
        out["ri_fixed"][i] = RI_FIELDS[f].lookup(r_last, pzf)
        out["sph"][i] = 20.0 * math.log10(max(math.hypot(r_last, pz - sz), 1.0))
        out["t_solve"][:, i] = (
            0.0 if res is None else res.runtime_s,
            res_flat.runtime_s,
            res_flat_sed.runtime_s,
            res_ri.runtime_s,
        )
    out["ok"] = ok
    return out


def run_site(slug: str, geoms: dict, workers: int, log) -> dict:
    """Every geometry of the current site in every setting, on ``workers``
    forked processes; the loss arrays are (geometry, frequency)."""
    tasks = list(
        zip(
            geoms["sx"],
            geoms["sy"],
            geoms["px"],
            geoms["py"],
            geoms["sz"],
            geoms["pz"],
            strict=True,
        )
    )
    n = len(tasks)
    results = [None] * n
    t0 = time.time()
    if workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as pool:
            for k, (i, r) in enumerate(
                pool.imap_unordered(_indexed, enumerate(tasks), chunksize=2)
            ):
                results[i] = r
                if (k + 1) % 50 == 0 or k + 1 == n:
                    log(f"    {slug}: {k + 1}/{n} geometries, {time.time() - t0:.0f} s")
    else:
        for i, t in enumerate(tasks):
            results[i] = _solve_geometry(t)
            if (i + 1) % 10 == 0:
                log(f"    {slug}: {i + 1}/{n} geometries, {time.time() - t0:.0f} s")
    pl = {s: np.stack([r[s] for r in results]) for s in SETTINGS}  # (n, n_freq)
    return {
        **pl,
        "r_last": np.stack([r["r_last"] for r in results]),
        "ok": np.asarray([r["ok"] for r in results]),
        "sz_flat": np.asarray([r["sz_flat"] for r in results]),
        "pz_flat": np.asarray([r["pz_flat"] for r in results]),
        "t_solve": np.stack([r["t_solve"] for r in results]),
        "wall_s": time.time() - t0,
    }


def _indexed_flat(it):
    i, t = it
    return i, _solve_geometry(t, flat_only=True)


def _repair_flat(slug: str, name: str, workers: int, log) -> dict:
    """Bring a stored run onto the current flat-seabed protocol: the fixed
    source inside the flat column (ri_fixed recomputed for every geometry from
    the new field, no solves) and endpoints moved into the flat column (the
    three flat settings re-solved for the geometries that had one below it)."""
    d = np.load(OUT / f"{slug}.npz")
    geoms = {k: d[k] for k in ("sx", "sy", "px", "py", "sz", "pz", "r")}
    pl = {k: d[k].copy() for k in (*SETTINGS, "r_last", "ok", "t_solve")}
    cap = flat_endpoint_cap()
    pl["sz_flat"], pl["pz_flat"] = np.minimum(geoms["sz"], cap), np.minimum(geoms["pz"], cap)
    for i, f in enumerate(FREQS):
        pl["ri_fixed"][:, i] = [
            RI_FIELDS[f].lookup(float(r), float(z))
            for r, z in zip(pl["r_last"][:, i], pl["pz_flat"], strict=True)
        ]
    moved = np.where((geoms["sz"] > cap) | (geoms["pz"] > cap))[0]
    log(
        f"    {name}: cap {cap:.1f} m, {len(moved)} of {len(geoms['r'])} geometries had an endpoint below it; fixed source {fixed_source_depth():.1f} m"
    )
    t0 = time.time()
    if len(moved):
        tasks = [
            (
                geoms["sx"][i],
                geoms["sy"][i],
                geoms["px"][i],
                geoms["py"][i],
                geoms["sz"][i],
                geoms["pz"][i],
            )
            for i in moved
        ]
        ctx = mp.get_context("fork")
        with ctx.Pool(min(workers, len(tasks))) as pool:
            for k, (j, r) in enumerate(
                pool.imap_unordered(_indexed_flat, enumerate(tasks), chunksize=2)
            ):
                i = moved[j]
                for s in ("ri", "ri_fixed", "rd_flat", "rd_flat_sed"):
                    pl[s][i] = r[s]
                pl["t_solve"][i, 1:] = r["t_solve"][1:]
                pl["ok"][i] = bool(pl["ok"][i] and r["ok"])
                if (k + 1) % 50 == 0 or k + 1 == len(tasks):
                    log(f"    {slug}: {k + 1}/{len(tasks)} re-solved, {time.time() - t0:.0f} s")
    pl["wall_s"] = (
        float(json.loads((OUT / f"{slug}.json").read_text())["wall_s"]) + time.time() - t0
    )
    np.savez_compressed(
        OUT / f"{slug}.npz",
        **geoms,
        **{k: v for k, v in pl.items() if k != "wall_s"},
        freqs=np.asarray(FREQS),
    )
    return {**geoms, "n_drawn": json.loads((OUT / f"{slug}.json").read_text())["n_drawn"]}, pl


def _indexed(it):
    i, t = it
    return i, _solve_geometry(t)


# ── figure data: the longest slices from one shared source depth ─────────


def _figure_slices(geoms: dict, z_share: float, dec_r: int = 4, dec_z: int = 2) -> dict:
    from marlin.acoustics.pyram import PyRAMModel

    shallow = float(np.max(OCEAN._bathy_2d)) < DEEP_SITE_M
    solver = PyRAMModel(dz_coeff=FIG_DZ_SHALLOW, lyrw=LYRW) if shallow else PYRAM
    dec_z = 1 if shallow else dec_z
    order = np.argsort(-geoms["r"])[:N_SLICES_FIG]
    out = {
        "z_share": z_share,
        "d_flat": D_FLAT,
        "order": order,
        "r_km": geoms["r"][order] / 1000.0,
        "z_vals": OCEAN.z_vals,
        "profile": None,
    }
    for j, i in enumerate(order):
        sx, sy, px, py = geoms["sx"][i], geoms["sy"][i], geoms["px"][i], geoms["py"][i]
        sl = OCEAN.get_slice(
            (sx, sy),
            (px, py),
            resolution=SLICE_RES_M,
            source_depth=z_share,
            receiver_depth=z_share,
        )
        out[f"s{j}_ranges_m"] = sl.ranges[::10]
        out[f"s{j}_ss"] = sl.sound_speeds[::10]
        out[f"s{j}_bathy_m"] = sl.bathymetry[::10]
        for f in FIG_FREQS:
            res = solver.run(sl, f, z_share, z_share)
            out[f"s{j}_f{int(f)}_r_m"] = res.ranges[::dec_r]
            out[f"s{j}_f{int(f)}_z_m"] = res.depths[::dec_z]
            out[f"s{j}_f{int(f)}_pl"] = res.pl_grid[::dec_r, ::dec_z]
        if j == 0:
            out["profile"] = REDUCER._range_independent_slice(
                dataclasses.replace(sl)
            ).sound_speeds[0]
    for f in FIG_FREQS:
        sl = ri_slice(float(geoms["r"][order[0]]), z_share, z_share)
        res = solver.run(sl, f, z_share, z_share)
        out[f"ri_f{int(f)}_r_m"] = res.ranges[::dec_r]
        out[f"ri_f{int(f)}_z_m"] = res.depths[::dec_z]
        out[f"ri_f{int(f)}_pl"] = res.pl_grid[::dec_r, ::dec_z]
    return out


# ── statistics ────────────────────────────────────────────────────────────


def _boot_median_abs(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, x.size, size=(B_BOOT, x.size))
    med = np.median(np.abs(x[idx]), axis=1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def site_statistics(
    name: str,
    cls: str,
    lat: float,
    lon: float,
    d_max: float,
    d_med: float,
    d_flat: float,
    z_fixed: float,
    geoms: dict,
    pl: dict,
) -> dict:
    """The statistics of one site from its per-geometry losses ``pl``."""
    rng = np.random.default_rng(7)
    ok = pl["ok"]
    stats = {
        "name": name,
        "class": cls,
        "lat": lat,
        "lon": lon,
        "box_max_depth_m": d_max,
        "box_median_depth_m": d_med,
        "flat_seabed_m": d_flat,
        "fixed_source_depth_m": z_fixed,
        "n_geometries": int(ok.size),
        "n_valid": int(ok.sum()),
        "n_drawn": int(geoms["n_drawn"]),
        "n_endpoints_moved": int(
            np.sum((geoms["sz"] > pl["sz_flat"]) | (geoms["pz"] > pl["pz_flat"]))
        )
        if "sz_flat" in pl
        else None,
        "numerics": {
            "dz_wavelengths": DZ_STAT,
            "dr_wavelengths": 2.0,
            "pade_terms": 8,
            "absorbing_layer_wavelengths": LYRW,
        },
        "range_km": {
            "min": float(geoms["r"].min() / 1e3),
            "median": float(np.median(geoms["r"]) / 1e3),
            "max": float(geoms["r"].max() / 1e3),
        },
        "wall_s": float(pl["wall_s"]),
        "solve_s_mean": [float(v) for v in pl["t_solve"][ok].mean(axis=(0, 2))],
        "by_frequency": {},
        "pooled": {},
    }
    for i, f in enumerate(FREQS):
        d = {}
        rd = pl["rd"][ok, i]
        d["median_rd_loss_db"] = float(np.median(rd))
        d["rd_loss_quartiles_db"] = [float(np.percentile(rd, 25)), float(np.percentile(rd, 75))]
        d["fraction_rd_loss_below_contact"] = float(np.mean(rd <= DETECT_PL_DB))
        d["fraction_rd_loss_reliable"] = float(np.mean(rd <= UNRELIABLE_PL_DB))
        prop = rd <= UNRELIABLE_PL_DB
        for s in ("sph", "ri_fixed", "ri", "rd_flat_sed", "rd_flat"):
            x = pl[s][ok, i] - rd
            lo, hi = _boot_median_abs(x, rng)
            d[s] = {
                "median_signed": float(np.median(x)),
                "median_abs": float(np.median(np.abs(x))),
                "median_abs_ci95": [lo, hi],
                "iqr": [float(np.percentile(x, 25)), float(np.percentile(x, 75))],
                "frac_abs_gt_10": float(np.mean(np.abs(x) > 10.0)),
            }
            if prop.sum() >= 20:
                xp = x[prop]
                plo, phi = _boot_median_abs(xp, rng)
                d[s]["reliable"] = {
                    "median_signed": float(np.median(xp)),
                    "median_abs": float(np.median(np.abs(xp))),
                    "median_abs_ci95": [plo, phi],
                    "frac_abs_gt_10": float(np.mean(np.abs(xp) > 10.0)),
                    "n": int(prop.sum()),
                }
            else:
                d[s]["reliable"] = None
        # decomposition: profile averaging, sediment variation, bathymetry, source-depth mismatch
        for key, a, b in (
            ("ri_minus_rd_flat_sed", "ri", "rd_flat_sed"),
            ("rd_flat_sed_minus_rd_flat", "rd_flat_sed", "rd_flat"),
            ("rd_flat_minus_rd", "rd_flat", "rd"),
            ("ri_minus_rd_flat", "ri", "rd_flat"),
            ("ri_fixed_minus_ri", "ri_fixed", "ri"),
        ):
            x = pl[a][ok, i] - pl[b][ok, i]
            d[key] = {
                "median_signed": float(np.median(x)),
                "median_abs": float(np.median(np.abs(x))),
            }
        # detection at the task's operating point
        d["detect"] = {}
        for s in SETTINGS:
            hit = pl[s][ok, i] <= DETECT_PL_DB
            d["detect"][s] = {
                "fraction": float(hit.mean()),
                "max_range_km": float(pl["r_last"][ok, i][hit].max() / 1e3) if hit.any() else 0.0,
            }
        d["pl_median"] = {s: float(np.median(pl[s][ok, i])) for s in SETTINGS}
        stats["by_frequency"][f"{f:g}"] = d
    # The three frequencies together (stored under the key the result files have always used).
    for s in ("sph", "ri_fixed", "ri", "rd_flat_sed", "rd_flat"):
        x = (pl[s][ok] - pl["rd"][ok]).ravel()
        stats["pooled"][s] = {
            "median_signed": float(np.median(x)),
            "median_abs": float(np.median(np.abs(x))),
            "p5": float(np.percentile(x, 5)),
            "p95": float(np.percentile(x, 95)),
        }
    return stats


# ── driver ────────────────────────────────────────────────────────────────


def _restat(sites: list[str] | None = None) -> None:
    """Recompute every site's statistics from its stored per-geometry arrays."""
    for name, slug, lat, lon, cls in SITES:
        if sites and slug not in sites:
            continue
        npz, js = OUT / f"{slug}.npz", OUT / f"{slug}.json"
        if not (npz.exists() and js.exists()):
            continue
        d = np.load(npz)
        old = json.loads(js.read_text())
        geoms = {k: d[k] for k in ("sx", "sy", "px", "py", "sz", "pz", "r")}
        geoms["n_drawn"] = old["n_drawn"]
        pl = {
            k: d[k]
            for k in (
                *SETTINGS,
                "r_last",
                "ok",
                "t_solve",
                *(k for k in ("sz_flat", "pz_flat") if k in d),
            )
        }
        pl["wall_s"] = old["wall_s"]
        stats = site_statistics(
            name,
            cls,
            lat,
            lon,
            old["box_max_depth_m"],
            old["box_median_depth_m"],
            old["flat_seabed_m"],
            old["fixed_source_depth_m"],
            geoms,
            pl,
        )
        js.write_text(json.dumps(stats, indent=1))
        print(f"  {name}: restated ({stats['n_valid']} geometries)", flush=True)
    _collect()


def _collect() -> None:
    summary = {}
    for _name, slug, *_ in SITES:
        f = OUT / f"{slug}.json"
        if f.exists():
            summary[slug] = json.loads(f.read_text())
    (OUT / "fidelity_sites.json").write_text(json.dumps(summary, indent=1))
    lines = []
    widths = []
    for s in summary.values():
        for f, d in s["by_frequency"].items():
            for k in ("sph", "ri"):
                lo, hi = d[k]["median_abs_ci95"]
                widths.append((hi - lo, s["name"], f, k))
        lines.append(
            f"{s['name']}: valid {s['n_valid']}/{s['n_geometries']} (drawn {s['n_drawn']}), "
            f"flat seabed {s['flat_seabed_m']:.0f} m, fixed source {s['fixed_source_depth_m']:.0f} m, "
            f"ranges {s['range_km']['min']:.1f}-{s['range_km']['max']:.1f} km, wall {s['wall_s'] / 60:.1f} min"
        )
        for f, d in s["by_frequency"].items():
            lines.append(
                f"  {f} Hz  median Range-dependent loss {d['median_rd_loss_db']:.0f} dB "
                f"(quartiles {d['rd_loss_quartiles_db'][0]:.0f}-{d['rd_loss_quartiles_db'][1]:.0f}), "
                f"contact on {d['fraction_rd_loss_below_contact']:.0%} of geometries, "
                f"loss below {UNRELIABLE_PL_DB:.0f} dB on {d['fraction_rd_loss_reliable']:.0%}"
            )
            rr, rs = d["ri"].get("reliable"), d["sph"].get("reliable")
            if rr and rs:
                lines.append(
                    f"         over those: median|dPL| sph {rs['median_abs']:.1f}, ri {rr['median_abs']:.1f} dB"
                )
            lines.append(
                f"  {f} Hz  median|dPL| sph {d['sph']['median_abs']:.1f}  ri {d['ri']['median_abs']:.1f}  "
                f"ri_fixed {d['ri_fixed']['median_abs']:.1f} | median dPL sph {d['sph']['median_signed']:+.1f}  "
                f"ri {d['ri']['median_signed']:+.1f}  ri_fixed {d['ri_fixed']['median_signed']:+.1f} | "
                f"profile {d['ri_minus_rd_flat_sed']['median_signed']:+.1f} sediment {d['rd_flat_sed_minus_rd_flat']['median_signed']:+.1f} "
                f"bathymetry {d['rd_flat_minus_rd']['median_signed']:+.1f} (medians of the signed parts) | "
                f"depth mismatch median|ri_fixed-ri| {d['ri_fixed_minus_ri']['median_abs']:.1f} | "
                f"detect frac rd {d['detect']['rd']['fraction']:.2f} ri {d['detect']['ri']['fraction']:.2f} "
                f"(max {d['detect']['rd']['max_range_km']:.0f} km)"
            )
    if widths:
        w = np.asarray([x[0] for x in widths])
        widest = max(widths, key=lambda x: x[0])
        lines.append(
            f"CI widths over {len(widths)} site-frequency-setting combinations: median {np.median(w):.1f} dB, "
            f"below 2 dB for {np.mean(w < 2):.0%}; widest {widest[0]:.1f} dB ({widest[1]}, {widest[2]} Hz, {widest[3]})"
        )
    (OUT / "fidelity_numbers.txt").write_text("\n".join(lines) + "\n")
    _write_table_rows(summary)
    print("\n".join(lines))


def _write_table_rows(summary: dict) -> None:
    """Rows of the two supplement tables: the parts of the Range-independent difference, and the medians."""
    parts, meds = [], []
    for s in summary.values():
        cells, mcells = [], []
        for f in ("10", "15", "20"):
            d = s["by_frequency"][f]
            cells += [
                f"{d['ri_minus_rd_flat_sed']['median_signed']:+.1f}",
                f"{d['rd_flat_sed_minus_rd_flat']['median_signed']:+.1f}",
                f"{d['rd_flat_minus_rd']['median_signed']:+.1f}",
            ]
            mcells += [
                f"{d['sph']['median_signed']:+.1f}",
                f"{d['ri']['median_signed']:+.1f}",
                f"{d['ri']['median_abs']:.1f}",
                f"{d['ri_fixed_minus_ri']['median_abs']:.1f}",
            ]
        parts.append(f"    {s['name']} & " + " & ".join(cells) + " \\\\")
        meds.append(f"    {s['name']} & " + " & ".join(mcells) + " \\\\")
    paths.write_table_rows(OUT, "fidelity_parts_rows.tex", "\n".join(parts) + "\n    \\hline\n")
    paths.write_table_rows(OUT, "fidelity_median_rows.tex", "\n".join(meds) + "\n    \\hline\n")


def _log(message: str) -> None:
    print(message, flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fidelity-sites",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument("--sites", nargs="*", default=None, help="site slugs (default: all nine)")
    ap.add_argument("--workers", type=int, default=8, help="worker processes")
    ap.add_argument("--n-geometries", type=int, default=N_GEOM, help="geometries per site")
    ap.add_argument(
        "--collect",
        action="store_true",
        help="only gather the stored per-site statistics into the summary, the numbers and the table rows",
    )
    ap.add_argument(
        "--restat",
        action="store_true",
        help="recompute the statistics of every site from its stored .npz (no propagation solves)",
    )
    ap.add_argument("--no-figure-data", action="store_true", help="skip the section-figure slices")
    ap.add_argument(
        "--figures-only",
        action="store_true",
        help="only re-solve the section-figure slices from the stored geometries (no 600-geometry run)",
    )
    ap.add_argument(
        "--repair-flat",
        action="store_true",
        help="bring stored runs onto the current flat-seabed protocol (fixed source and endpoints inside the flat column)",
    )
    args = ap.parse_args(argv)
    if args.collect:
        _collect()
        return
    if args.restat:
        _restat(args.sites)
        return
    paths.output_dir(GROUP)
    for name, slug, lat, lon, cls in SITES:
        if args.sites and slug not in args.sites:
            continue
        t0 = time.time()
        d_max, d_med = box_depths(lat, lon)
        setup_site(lat, lon, d_max)
        b = np.asarray(OCEAN._bathy_2d)
        z_fixed = fixed_source_depth()
        _log(
            f"  {name}: box {OCEAN.x_size / 1e3:.0f} x {OCEAN.y_size / 1e3:.0f} km, water {float(b[b > 0].min()):.0f}-{b.max():.0f} m "
            f"(median {D_FLAT:.0f} m, GEBCO median {d_med:.0f} m), land cells {np.mean(b <= 0):.1%}, "
            f"grid to {OCEAN.z_vals[-1]:.0f} m; fixed source {z_fixed:.0f} m; set-up {time.time() - t0:.0f} s"
        )
        if args.repair_flat:
            geoms, pl = _repair_flat(slug, name, args.workers, _log)
            stats = site_statistics(name, cls, lat, lon, d_max, d_med, D_FLAT, z_fixed, geoms, pl)
            (OUT / f"{slug}.json").write_text(json.dumps(stats, indent=1))
            _log(
                f"  {name}: repaired in {(time.time() - t0) / 60:.1f} min ({stats['n_endpoints_moved']} endpoints moved)"
            )
            continue
        if args.figures_only:
            d = np.load(OUT / f"{slug}.npz")
            geoms = {k: d[k] for k in ("sx", "sy", "px", "py", "sz", "pz", "r")}
            fig = _figure_slices(geoms, z_fixed)
            np.savez_compressed(OUT / f"{slug}_slices.npz", **fig)
            _log(f"  {name}: section-figure slices re-solved in {(time.time() - t0) / 60:.1f} min")
            continue
        geoms = draw_geometries(OCEAN, args.n_geometries)
        _log(
            f"    {len(geoms['r'])} geometries from {geoms['n_drawn']} draws; ranges {geoms['r'].min() / 1e3:.1f}-{geoms['r'].max() / 1e3:.1f} km"
        )
        pl = run_site(slug, geoms, args.workers, _log)
        np.savez_compressed(
            OUT / f"{slug}.npz",
            **{k: v for k, v in geoms.items() if k != "n_drawn"},
            **{k: v for k, v in pl.items() if k != "wall_s"},
            freqs=np.asarray(FREQS),
        )
        stats = site_statistics(name, cls, lat, lon, d_max, d_med, D_FLAT, z_fixed, geoms, pl)
        (OUT / f"{slug}.json").write_text(json.dumps(stats, indent=1))
        for f, d in stats["by_frequency"].items():
            _log(
                f"    {f} Hz: median|dPL| sph {d['sph']['median_abs']:.1f} ri {d['ri']['median_abs']:.1f} "
                f"ri_fixed {d['ri_fixed']['median_abs']:.1f} dB; parts profile {d['ri_minus_rd_flat_sed']['median_signed']:+.1f} "
                f"sediment {d['rd_flat_sed_minus_rd_flat']['median_signed']:+.1f} bathymetry {d['rd_flat_minus_rd']['median_signed']:+.1f} dB; "
                f"detect rd {d['detect']['rd']['fraction']:.2f}"
            )
        if not args.no_figure_data:
            fig = _figure_slices(geoms, z_fixed)
            np.savez_compressed(OUT / f"{slug}_slices.npz", **fig)
        _log(
            f"  {name} done in {(time.time() - t0) / 60:.1f} min (valid {stats['n_valid']}/{stats['n_geometries']})"
        )
    _collect()


if __name__ == "__main__":
    main()
