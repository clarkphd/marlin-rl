#!/usr/bin/env python
"""Review 8 (22 Nov 2026): parabolic-equation grid and Pade-term convergence on representative transects.

Extends grid_convergence.py (single-site Stage 1 field of five shallow and shelf sites, range-independent, source to the
farthest corner) to ATL3, the North-east Pacific (deep water), the Grand Banks, the Celtic Sea and the North Sea, with
range-dependent transects over the charted seabed in the three-dimensional analysis field (the water of the
range-dependent stages) and the range-independent transect of grid_convergence.py.

Per site: the environment of pl_calibration_field.py (prog-v2 worktree, range-dependent, c_true = the analysis field of
the episode's reference date, GEBCO seabed, sediment database). Two episodes (reset seeds 1 and 2) give the source
position and depth and the reference date. Transects per episode: source to the farthest domain corner and source at
that bearing plus 90 degrees to the box edge (200 m margin), both range-dependent; plus, for the first episode, the
range-independent transect of the training code (CachedPropagation._range_independent_slice: domain-median profile,
flat seabed at the median depth, modal sediment) to the farthest corner.

Grids. Level k has depth step dz0 / 2^k and range step dr0 / 2^k, where (dz0, dr0) is the training grid that the
simulator's own rule picks for the slice (PyRAMModel with shallow_water_depth_m 600, build_cur5_configs.py): 12.5 m by
200 m, or 6.25 m by 100 m when the slice is nowhere deeper than 600 m. The output is decimated by ndz = ndr = 2^k, so
every level reports the training-grid nodes exactly. Refinement continues until the root-mean-square change between
successive levels over the evaluation cells is below 0.5 dB, then one level further as a check, or until the next level would exceed the budget of
depth-by-range grid points (MAX_POINTS); the finest level computed is the reference. Pade terms: 4, 6 and 10 against the
training value 8 on the training grid, and 10 against 8 on the reference grid.

Evaluation cells: training-grid nodes in the water (depth <= seabed at that range), range >= 1 km, where the reference
propagation loss is below the detection limit plus 20 dB. The detection limit is SL - NL - DT = 190 - 90 - 10 = 90 dB
(source level, noise level and threshold read from the environment config). Detection differs where one field is below
90 dB and the other is not.

Output: output/review8_grid.json (per transect, per comparison: rms, median |d|, p95 |d|, share of cells where
detection differs, cell count, computation time).
Usage: nice -n 10 <marlin3_env python> review8_grid.py [--site atl3 ...] [--probe]
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROGV2 = paths.SIM
for p in (PROGV2 / "experiments" / "paper_b" / "configs", PROGV2 / "experiments" / "paper_c", PROGV2 / "src"):
    sys.path.insert(0, str(p))
import os  # noqa: E402

os.chdir(PROGV2)
import pl_calibration_rd as R  # noqa: E402
import sites  # noqa: E402

OUT = HERE / "output" / "review8_grid.json"
SITES = ["atl3", "ne_pacific", "grand_banks", "celtic_sea", "north_sea"]
TOL_DB = 0.5
MARGIN_DB = 20.0
R_MIN = 1000.0
MAX_POINTS = 2.5e8  # computational depth points x range steps of the finest level allowed
MAX_LEVEL = 6
EXTRA_LEVELS = 1  # levels computed after the first change below TOL_DB, as a check; the finest is the reference
SHALLOW_M, SHALLOW_DZ, SHALLOW_DR = 600.0, 0.0625, 1.0  # build_cur5_configs.py SHALLOW_WATER_M, SHALLOW_DZ_COEFF, SHALLOW_DR_COEFF
DZ0, DR0 = 0.125, 2.0  # PyRAMParams defaults (schema.py), the deep-water training grid in wavelengths


def setup(site: str):
    import gymnasium as gym
    import marlin
    from build_v32_configs import cached_pe
    from marlin.config.loader import load_config

    assert str(Path(marlin.__file__).resolve()).startswith(str(PROGV2)), marlin.__file__
    ocean_cfg = sites.ocean_block(site, 1.0, pool="pool_train", range_dependent=True, observed="true", real_seabed=True)
    ocean_cfg["ssp_mismatch"]["field_3d_cache"] = f"experiments/paper_c/cache/{site}_field3d.npz"
    cfg = load_config(str(PROGV2 / "experiments" / "paper_b" / "env_config_prog_v2.json"),
                      overrides=cached_pe(ocean_cfg, mode="full", freq_hz=15.0))
    env = gym.make("Marlin-v3", config=cfg, render_mode=None)
    return env, cfg


def solve(sl, f, zs, dzc, drc, np_, k):
    from marlin.acoustics.pyram import PyRAMModel

    m = PyRAMModel(dr_coeff=drc, dz_coeff=dzc, np_=np_, ndr=2 ** k, ndz=2 ** k)
    t = time.perf_counter()
    r = m.run(sl, f, zs, 10.0)
    dt = time.perf_counter() - t
    if r.model_name != "pyram":
        raise RuntimeError(f"solver returned {r.model_name}")
    return np.asarray(r.pl_grid, float), np.asarray(r.ranges, float), np.asarray(r.depths, float), dt


def training_grid(sl):
    """The simulator rule (pyram.py lines 113-118 with the cur5 config values)."""
    if float(np.max(sl.bathymetry)) <= SHALLOW_M:
        return SHALLOW_DZ, SHALLOW_DR, True
    return DZ0, DR0, False


def stats(A, B, mask, limit):
    d = (A - B)[mask]
    det_a, det_b = A[mask] < limit, B[mask] < limit
    return {"rms_db": float(np.sqrt(np.mean(d ** 2))), "median_abs_db": float(np.median(np.abs(d))),
            "p95_abs_db": float(np.percentile(np.abs(d), 95)), "mean_db": float(np.mean(d)),
            "detect_differs_pct": float(100.0 * np.mean(det_a != det_b)), "n_cells": int(mask.sum()),
            "detect_ref_pct": float(100.0 * np.mean(det_b))}


def run_transect(sl, f, zs, limit, depth_pts_m, probe=False):
    dzc, drc, shallow = training_grid(sl)
    lam = 1500.0 / f
    fields, times, steps = {}, {}, {}
    G0, rr, zz, t0 = solve(sl, f, zs, dzc, drc, 8, 0)
    fields[0], times[0] = G0, t0
    seabed = np.interp(rr, np.asarray(sl.ranges, float), np.asarray(sl.bathymetry, float))
    water = (zz[None, :] <= seabed[:, None]) & (rr >= R_MIN)[:, None]
    rmax = float(sl.total_range)
    chain = []
    k = 0
    n_below = 0
    while k < MAX_LEVEL:
        nk = k + 1
        pts = (depth_pts_m / (dzc * lam / 2 ** nk)) * (rmax / (drc * lam / 2 ** nk))
        if pts > MAX_POINTS:
            break
        G, r2, z2, t = solve(sl, f, zs, dzc / 2 ** nk, drc / 2 ** nk, 8, nk)
        n = min(len(r2), len(rr))
        assert np.allclose(r2[:n], rr[:n], atol=1e-6) and np.allclose(z2[: len(zz)], zz, atol=1e-6), "nodes differ"
        fields[nk], times[nk] = G[:len(rr), :len(zz)], t
        k = nk
        m = water & np.isfinite(fields[k]) & (fields[k] < limit + MARGIN_DB)
        dd = (fields[k] - fields[k - 1])[m]
        rmsc = float(np.sqrt(np.mean(dd ** 2)))
        chain.append({"level": k, "dz_m": dzc * lam / 2 ** k, "dr_m": drc * lam / 2 ** k, "rms_change_db": rmsc, "solve_s": t})
        print(f"    level {k}: {dzc*lam/2**k:.3f} m x {drc*lam/2**k:.2f} m, rms change {rmsc:.2f} dB, {t:.1f} s", flush=True)
        if probe:
            break
        if rmsc < TOL_DB:
            n_below += 1
            if n_below > EXTRA_LEVELS:
                break
    kref = k
    ref = fields[kref]
    mask = water & np.isfinite(ref) & (ref < limit + MARGIN_DB)
    comp = {f"level{j}_vs_ref": stats(fields[j], ref, mask, limit) for j in range(kref)}
    # Pade terms on the training grid and on the reference grid
    pade = {}
    for npp in (4, 6, 10):
        G, _, _, t = solve(sl, f, zs, dzc, drc, npp, 0)
        pade[f"np{npp}_vs_np8_training"] = dict(stats(G[:len(rr), :len(zz)], fields[0], mask, limit), solve_s=t)
        pade[f"np{npp}_training_vs_ref"] = stats(G[:len(rr), :len(zz)], ref, mask, limit)
    if kref > 0:
        G, _, _, t = solve(sl, f, zs, dzc / 2 ** kref, drc / 2 ** kref, 10, kref)
        pade["np10_vs_np8_ref"] = dict(stats(G[:len(rr), :len(zz)], ref, mask, limit), solve_s=t)
    return {"shallow_rule": shallow, "training_dz_m": dzc * lam, "training_dr_m": drc * lam, "ref_level": kref,
            "ref_dz_m": dzc * lam / 2 ** kref, "ref_dr_m": drc * lam / 2 ** kref, "converged": bool(chain and chain[-1]["rms_change_db"] < TOL_DB),
            "first_below_tol_level": next((c["level"] for c in chain if c["rms_change_db"] < TOL_DB), None),
            "chain": chain, "comparisons": comp, "pade": pade, "solve_s": {str(j): v for j, v in times.items()},
            "length_m": rmax, "seabed_min_m": float(np.min(sl.bathymetry)), "seabed_max_m": float(np.max(sl.bathymetry))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", nargs="+", default=SITES)
    ap.add_argument("--probe", action="store_true", help="one transect, one refinement level, nothing written")
    args = ap.parse_args()
    from marlin.acoustics.cached import CachedPropagation

    out = json.loads(OUT.read_text()) if OUT.exists() and not args.probe else {}
    for site in args.site:
        env, cfg = setup(site)
        inner = env.unwrapped
        f = float(inner.source.frequency)
        sl_db = float(inner.source.source_level)
        nl = float(cfg.noise.level_db)
        dt_db = float(cfg.platform.sensor.threshold_db)
        limit = sl_db - nl - dt_db
        assert (f, sl_db, nl, dt_db, limit) == (15.0, 190.0, 90.0, 10.0, 90.0), (f, sl_db, nl, dt_db)
        res_m = float(cfg.propagation.slice_resolution_m)
        rec = {"frequency_hz": f, "source_level_db": sl_db, "noise_db": nl, "threshold_db": dt_db, "limit_db": limit,
               "margin_db": MARGIN_DB, "transects": []}
        for ep, seed in enumerate((1, 2)):
            env.reset(seed=seed)
            oc = inner.ocean
            sx, sy = inner.source.xy
            zs = float(inner.source.depth)
            date = (getattr(oc, "last_draw", None) or {}).get("field_3d_date")
            corner = max([(0, 0), (oc.x_size, 0), (0, oc.y_size), (oc.x_size, oc.y_size)],
                         key=lambda c: (c[0] - sx) ** 2 + (c[1] - sy) ** 2)
            th = float(np.arctan2(corner[1] - sy, corner[0] - sx))
            ex, ey, L = R.edge_point(sx, sy, th + np.pi / 2, oc.x_size, oc.y_size, 200.0)
            if L < 10000.0:
                ex, ey, L = R.edge_point(sx, sy, th - np.pi / 2, oc.x_size, oc.y_size, 200.0)
            plan = [("rd_corner", corner, False), ("rd_perp", (ex, ey), False)]
            if ep == 0:
                plan.append(("ri_corner", corner, True))
            depth_pts_m = None
            for name, end, ri in plan:
                sl = oc.get_slice((sx, sy), end, resolution=res_m, source_depth=zs, receiver_depth=10.0)
                if ri:
                    sl = CachedPropagation(None, oc, res_m)._range_independent_slice(sl)
                depth_pts_m = 2.0 * float(sl.depths[-1]) + 20.0 * 100.0  # PE depth: seabed profiles to 2 z_ss[-1], plus 20 wavelengths
                print(f"{site} ep{ep} {name}: {float(sl.total_range)/1e3:.1f} km, seabed {np.min(sl.bathymetry):.0f}-{np.max(sl.bathymetry):.0f} m, "
                      f"source {zs:.0f} m, slice bottom {sl.depths[-1]:.0f} m", flush=True)
                t = run_transect(sl, f, zs, limit, depth_pts_m, probe=args.probe)
                t.update({"episode_seed": seed, "name": name, "source_xy_m": [float(sx), float(sy)], "source_depth_m": zs,
                          "end_xy_m": [float(end[0]), float(end[1])], "slice_bottom_m": float(sl.depths[-1]), "date": date})
                rec["transects"].append(t)
                c = t["comparisons"].get("level0_vs_ref", {})
                print(f"  -> ref level {t['ref_level']} ({t['ref_dz_m']:.3f} x {t['ref_dr_m']:.2f} m), training vs ref rms "
                      f"{c.get('rms_db', float('nan')):.2f} dB, detect differs {c.get('detect_differs_pct', float('nan')):.2f} %", flush=True)
                if args.probe:
                    env.close()
                    return 0
        env.close()
        out[site] = rec
        OUT.write_text(json.dumps(out, indent=1))
        print(f"wrote {OUT} ({site})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
