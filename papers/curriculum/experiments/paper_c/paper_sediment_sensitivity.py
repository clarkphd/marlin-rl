#!/usr/bin/env python
"""Paper C revision (20 Nov 2026), topic "sediment": propagation-only sensitivity of the shelf transects to the
half-space sediment values.

The closed forms of paper_sediment.py leave the sign of the net change at the Grand Banks open (a lower sand ratio
raises the cut-off depth, a lower attenuation lowers the loss of a trapped mode). This script measures it: it repeats
the computation of figures/fig_cur5_site_acoustics.py --compute (the transects of the manuscript figure "regimes":
15 Hz, source at 5 % of the domain from the south-west corner at the source depth rule, transect to the opposite
corner, the domain-mean profile of 24 August 2025 at every range, charted seabed and sediment classes, the
environment's own parabolic-equation call on the 1.5625 m by 25 m grid) with the class values replaced.

The values are replaced in memory, for this process only: the rows of marlin.ocean.sediment._SEDIMENT_TABLE of the
four classes (categories 3, 9, 18, 23) are swapped before the environment is built. No simulator file is changed.
The seabed stays a homogeneous fluid half-space per 10 km block: shear and layering cannot be run in this model.

Parameter sets (ratio, density g/cm3, attenuation dB per wavelength):
  handbook             as run (APL-UW TR 9407); must reproduce output/cur5_site_acoustics_fields.npz (asserted)
  shelf_table          Kuperman (1996), Table 1: sand 1.1, 1.9, 0.8; gravel 1.2, 2.0, 0.6; silt 1.05, 1.7, 1.0;
                       clay 1.00, 1.5, 0.2
  sand_field_ratio     sand ratio 1.061 (Zhou et al. 2009), density and attenuation of the handbook
  sand_field_both      sand ratio 1.061 and the field attenuation at 50 Hz, the lowest frequency of its fitted band
                       (0.054 dB per wavelength; 15 Hz is outside the band of the fit, 50 to 1000 Hz)
  sand_field_atten     sand ratio of the handbook with that field attenuation (the other half of the two-by-two)
  gravel_table_ratio   gravel ratio 1.2, density and attenuation of the handbook
  silt_mixture         silt as the sand-silt-clay of Fulford (1993): 1.040, 1.596, 0.156 (the low-frequency silt set
                       with the least reflection loss)
  clay_table           clay 1.00, 1.5, 0.2 (shelf table), the other classes of the handbook
  sand_field_atten_clay_table   the strongest field at a sand-to-clay boundary (handbook sand ratio, field attenuation)
                       over the shelf-table clay: does detection continue over clay?

Per transect and set, at the vehicle start depth (100 m, or a quarter of the water depth where that is shallower: the
depth of the figure) and for the best depth in the water column at each range: the range at which the
signal-to-noise ratio (190 dB source, 90 dB noise, in a 1 Hz band) first falls to the 10 dB threshold, and the shares
of the transect at or above 10 dB, between 10 and 30 dB, and at or above 30 dB (definitions of fig_paper_regimes.py).
Also per set: the share of the transect deeper than the 15 Hz cut-off depth of the class under it (formula and water
values of paper_sites.py, with the ratio of the set).

Reads: output/cur5_site_acoustics_fields.npz, output/paper_sediment.json (the field attenuation and Fulford's values),
output/paper_sites.json (water sound speeds of the cut-off formula), the simulator of the prog-v2 worktree. Writes: output/paper_sediment_sensitivity.json, then calls paper_sediment.main(), which appends the
macros of this file to numbers_paper_sediment.tex.
Run (one process, low priority, a few minutes):
  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MallocLargeCache=0 nice -n 10 \
      python paper_sediment_sensitivity.py
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SIM = paths.SIM
FIELDS = HERE / "output" / "cur5_site_acoustics_fields.npz"
CLOSED = HERE / "output" / "paper_sediment.json"
SITES_JSON = HERE / "output" / "paper_sites.json"
OUT_JSON = HERE / "output" / "paper_sediment_sensitivity.json"

SITES = ["grand_banks", "yellow_sea", "north_sea", "celtic_sea", "nw_australia", "persian_gulf"]
CODE = {"gravel": 3, "sand": 9, "silt": 18, "clay": 23}                 # categories of the sediment database
START_DEPTH_M, START_FRACTION = 100.0, 0.25                             # fig_paper_regimes.py
DETECT_DB, LIMIT_DB = 10.0, 30.0
FIELD_RATIO = 1.061
SHELF_TABLE = {"sand": (1.1, 1.9, 0.8), "gravel": (1.2, 2.0, 0.6), "silt": (1.05, 1.7, 1.0), "clay": (1.00, 1.5, 0.2)}


def first_run_end(x: np.ndarray, mask: np.ndarray) -> float | None:
    """The x at which the mask first turns false after holding from the start; None if it never does (figure)."""
    off = np.flatnonzero(~mask)
    return None if not len(off) else float(x[off[0]])


def measures(rg_km: np.ndarray, snr: np.ndarray) -> dict:
    det, lim = snr > DETECT_DB, snr >= LIMIT_DB
    end = first_run_end(rg_km, det)
    return {"detection_ends_km": end, "detected_to_the_end": end is None,
            "farthest_detection_km": float(rg_km[np.flatnonzero(det)[-1]]) if det.any() else None,
            "at_or_above_10db_pct": 100.0 * float(det.mean()), "between_10_and_30db_pct": 100.0 * float((det & ~lim).mean()),
            "at_or_above_30db_pct": 100.0 * float(lim.mean()), "median_snr_db": float(np.median(snr)),
            "snr_at_10km_db": float(np.interp(10.0, rg_km, snr)), "snr_at_20km_db": float(np.interp(20.0, rg_km, snr)),
            "snr_at_40km_db": float(np.interp(40.0, rg_km, snr))}


def main() -> int:
    os.chdir(REPO)                         # the site configurations name the seabed files relative to the repository
    sys.path.insert(0, str(SIM / "src"))
    sys.path.insert(0, str(HERE / "figures"))
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(REPO / "experiments" / "paper_b" / "configs"))
    import gymnasium as gym

    import fig_pcv4_sites_pl as base
    import marlin
    import marlin.ocean.real as real_mod
    import marlin.ocean.sediment as sed
    import sites
    from build_v32_configs import cached_pe
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import PLATFORM_SHALLOW_FRACTION, SOURCE_SHALLOW_FRACTION
    from pl_calibration_rd import edge_point

    assert Path(marlin.__file__).resolve().is_relative_to(SIM), marlin.__file__
    assert PLATFORM_SHALLOW_FRACTION == START_FRACTION
    original = list(sed._SEDIMENT_TABLE)
    default = sed.DEFAULT_SEDIMENT
    hb = {k: (original[c - 1].ssr, original[c - 1].density, original[c - 1].attenuation) for k, c in CODE.items()}
    closed = json.loads(CLOSED.read_text())
    field_att = closed["attenuation_sand"]["zhou_db_per_wavelength_at_50hz"]
    mix = next(p_ for p_ in closed["parameter_sets"]["silt"] if p_["id"] == "fulford_sand_silt_clay")
    for k, v in closed["as_run_against_handbook"].items():           # the table in memory is the one of the closed forms
        assert (v["ratio_as_run"], v["density_as_run"], v["atten_as_run_db_per_wavelength"]) == hb[k], k
    cases = {
        "handbook": {},
        "shelf_table": dict(SHELF_TABLE),
        "sand_field_ratio": {"sand": (FIELD_RATIO, hb["sand"][1], hb["sand"][2])},
        "sand_field_both": {"sand": (FIELD_RATIO, hb["sand"][1], field_att)},
        "sand_field_atten": {"sand": (hb["sand"][0], hb["sand"][1], field_att)},
        "gravel_table_ratio": {"gravel": (SHELF_TABLE["gravel"][0], hb["gravel"][1], hb["gravel"][2])},
        "silt_mixture": {"silt": (mix["ratio"], mix["density"], mix["atten"])},
        "clay_table": {"clay": SHELF_TABLE["clay"]},
        "sand_field_atten_clay_table": {"sand": (hb["sand"][0], hb["sand"][1], field_att), "clay": SHELF_TABLE["clay"]},
    }
    water_c = {k: (v["c_w"], v["c_at_seabed"]) for k, v in json.loads(SITES_JSON.read_text())["sites"].items()}

    def cutoff_depth(site: str, ratio: float) -> float:
        """15 Hz cut-off depth of the first Pekeris mode (paper_sites.pekeris); infinite where no mode is trapped."""
        c_w, c_seabed = water_c[site]
        c_b = ratio * c_seabed
        if ratio <= 1.0 or c_b <= c_w:
            return math.inf
        return c_w / (4.0 * base.FREQ_HZ * math.sqrt(1.0 - (c_w / c_b) ** 2))

    def set_table(over: dict) -> dict:
        """Swap the class rows in memory; return the values in force per class."""
        sed._SEDIMENT_TABLE[:] = original
        now = dict(hb)
        for k, (ratio, density, att) in over.items():
            i = CODE[k] - 1
            sed._SEDIMENT_TABLE[i] = dataclasses.replace(original[i], ssr=ratio, density=density, attenuation=att)
            now[k] = (ratio, density, att)
        d = dataclasses.replace(default, ssr=now["clay"][0], density=now["clay"][1], attenuation=now["clay"][2])
        sed.DEFAULT_SEDIMENT = d                                     # cells without data take the clay row
        if hasattr(real_mod, "DEFAULT_SEDIMENT"):
            real_mod.DEFAULT_SEDIMENT = d
        return now

    stored = np.load(FIELDS)
    meta = json.loads(str(stored["meta"]))
    assert meta["env_config"] == base.ENV_CONFIG and meta["freq_hz"] == base.FREQ_HZ and meta["profile_index"] == base.PROFILE_INDEX
    assert meta["field_dz_coeff"] == base.FIELD_DZ_COEFF and meta["field_dr_coeff"] == base.FIELD_DR_COEFF
    res: dict = {"generated_by": "experiments/paper_c/paper_sediment_sensitivity.py", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "simulator": str(SIM), "frequency_hz": base.FREQ_HZ, "profile_index": base.PROFILE_INDEX,
                 "grid_m": [base.FIELD_DZ_COEFF * 100.0, base.FIELD_DR_COEFF * 100.0],
                 "threshold_db": DETECT_DB, "limit_db": LIMIT_DB, "start_depth_rule": [START_DEPTH_M, START_FRACTION],
                 "field_attenuation_db_per_wavelength": field_att,
                 "field_attenuation_note": "Zhou et al. (2009) at 50 Hz, the lowest frequency of the fitted band; 15 Hz is outside that band",
                 "not_run": "shear and layering: the seabed of the simulator is a fluid half-space per 10 km block",
                 "handbook": {k: list(v) for k, v in hb.items()},
                 "cases": {k: {c: list(v) for c, v in over.items()} for k, over in cases.items()}, "sites": {}}
    t_all = time.time()
    try:
        for site in SITES:
            ssr_run = np.asarray(stored[f"{site}__section_ssr"], float)
            present = {k for k in CODE if np.any(np.abs(ssr_run - hb[k][0]) < 1e-9)}
            assert all(np.any(np.abs(v - np.array([hb[k][0] for k in CODE])) < 1e-9) for v in np.unique(ssr_run)), site
            share = {k: 100.0 * float(np.mean(np.abs(ssr_run - hb[k][0]) < 1e-9)) for k in sorted(present)}
            cls_run = np.array([min(CODE, key=lambda k: abs(hb[k][0] - v)) for v in ssr_run])
            r_run, h_run = np.asarray(stored[f"{site}__section_r_m"], float) / 1000.0, np.asarray(stored[f"{site}__section_h_m"], float)
            cuts = np.flatnonzero(cls_run[1:] != cls_run[:-1]) + 1
            segments = [{"class": str(cls_run[i0]), "from_km": float(r_run[i0]), "to_km": float(r_run[i1 - 1]),
                         "depth_m": [float(h_run[i0:i1].min()), float(h_run[i0:i1].max())]}
                        for i0, i1 in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(cls_run)]]))]
            out_site: dict = {"name": meta["sites"][site]["name"], "transect_km": float(r_run[-1]), "sediment_share_of_transect_pct": share,
                              "segments": segments, "cases": {}}
            for case, over in cases.items():
                if case != "handbook" and not (set(over) & present):
                    continue                                         # no class of this set on the transect
                if len(over) == 2 and not set(over) <= present:
                    continue                                         # a two-class test needs both classes
                t0 = time.time()
                now = set_table(over)
                # ── from here to the propagation call: fig_cur5_site_acoustics.compute, unchanged ──
                ocean_cfg = sites.ocean_block(site, 1.0, pool="pool_eval", range_dependent=True, observed="true", real_seabed=True)
                cfg = load_config(str(REPO / "experiments" / "paper_b" / base.ENV_CONFIG), overrides=cached_pe(ocean_cfg, mode="full", freq_hz=base.FREQ_HZ))
                env = gym.make("Marlin-v3", config=cfg, render_mode=None)
                inner = env.unwrapped
                prop, ocean = inner.propagation, inner.ocean
                if cfg.propagation.mode != "full" or inner._cached_prop is not None or type(prop).__name__ != "PyRAMModel":
                    raise RuntimeError(f"{site}: not the full PyRAM setting")
                if not hasattr(prop, "shallow_water_depth_m"):
                    raise RuntimeError("PyRAMModel has no shallow grid")
                blk = np.load(sites.SITES[site]["pool_eval"])
                pool = np.asarray(ocean._sampler.profiles, dtype=np.float64)
                if pool.shape != blk["profiles"].shape or not np.allclose(pool, blk["profiles"], rtol=0.0, atol=1e-9):
                    raise RuntimeError(f"{site}: the environment's pool is not the held-out block")
                profile = pool[base.PROFILE_INDEX].copy()
                ocean._set_range_independent_field(profile)
                ocean._build_interpolators()
                ocean.bump_field_version()
                X, Y = float(ocean.x_size), float(ocean.y_size)
                sx, sy = 0.05 * X, 0.05 * Y
                sz = float(inner._random_start_depth(sx, sy, cfg.source.random_depth_m, SOURCE_SHALLOW_FRACTION))
                theta = math.atan2((Y - base.EDGE_MARGIN_M) - sy, (X - base.EDGE_MARGIN_M) - sx)
                _, _, length = edge_point(sx, sy, theta, X, Y, base.EDGE_MARGIN_M)
                inner.source.reset(np.array([sx, sy, sz]))
                px, py = sx + length * math.cos(theta), sy + length * math.sin(theta)
                pz = float(inner._random_start_depth(px, py, cfg.platform.random_depth_m, PLATFORM_SHALLOW_FRACTION))
                inner.platform.reset(np.array([px, py, pz]))
                prop.shallow_water_depth_m = base.SHALLOW_WATER_M
                prop.dz_coeff = prop.shallow_dz_coeff = base.FIELD_DZ_COEFF
                prop.dr_coeff = prop.shallow_dr_coeff = base.FIELD_DR_COEFF
                r = inner._run_propagation()
                if r.model_name != "pyram":
                    raise RuntimeError(f"{site}: field solve returned model {r.model_name!r}")
                g = np.asarray(r.pl_grid, dtype=np.float64)
                ranges, depths = np.asarray(r.ranges, float), np.asarray(r.depths, float)
                section = np.asarray(r.bathymetry_section, float)
                sl = ocean.get_slice(inner.source.xy, inner.platform.xy, resolution=cfg.propagation.slice_resolution_m,
                                     source_depth=inner.source.depth, receiver_depth=inner.platform.depth)
                level = float(inner.source.source_level) - float(cfg.noise.level_db)
                assert level - float(cfg.platform.sensor.threshold_db) == meta["sites"][site]["pl_star_db"]
                env.close()
                # ── checks: geometry as stored, seabed values as set ──
                assert np.allclose([sx, sy, sz], meta["sites"][site]["source_m"], atol=1e-9), site
                assert np.array_equal(ranges, stored[f"{site}__ranges_m"]) and np.array_equal(depths, stored[f"{site}__depths_m"]), site
                assert np.allclose(section, stored[f"{site}__section_h_m"], atol=1e-9), site
                tri = set(zip(np.round(np.asarray(sl.ssr, float), 9), np.round(np.asarray(sl.density, float), 9),
                              np.round(np.asarray(sl.attenuation, float), 9)))
                want = {tuple(np.round(now[k], 9)) for k in present}
                assert tri == want, (site, case, tri, want)
                diff = float(np.max(np.abs(g.astype(np.float32) - stored[f"{site}__pl_grid"])))
                if case == "handbook":                               # the stored section of the manuscript figure
                    assert diff == 0.0, (site, diff)
                # ── measures (fig_paper_regimes.py) ──
                rg, zg = ranges / 1000.0, depths
                h_r = np.interp(rg, np.asarray(sl.ranges, float) / 1000.0, section)
                z_v = np.minimum(START_DEPTH_M, START_FRACTION * h_r)
                j = np.clip(np.searchsorted(zg, z_v) - 1, 0, len(zg) - 2)
                a = (z_v - zg[j]) / (zg[j + 1] - zg[j])
                idx = np.arange(len(rg))
                snr_start = level - ((1 - a) * g[idx, j] + a * g[idx, j + 1])
                water = zg[None, :] < h_r[:, None]
                snr_best = level - np.where(water, g, np.inf).min(axis=1)
                out_site["cases"][case] = {
                    "values": {k: list(now[k]) for k in sorted(present)},
                    "max_difference_from_stored_section_db": diff,
                    "cutoff_depth_m": {k: (None if math.isinf(cutoff_depth(site, now[k][0])) else cutoff_depth(site, now[k][0])) for k in sorted(present)},
                    "transect_deeper_than_cutoff_pct": 100.0 * float(np.mean(h_run > np.array([cutoff_depth(site, now[k][0]) for k in cls_run]))),
                    "source_over": str(cls_run[0]), "source_water_depth_m": float(h_run[0]),
                    "source_deeper_than_cutoff": bool(h_run[0] > cutoff_depth(site, now[str(cls_run[0])][0])),
                    "source_depth_m": sz, "seabed_m": [float(section.min()), float(section.max())],
                    "start_depth": measures(rg, snr_start), "best_depth": measures(rg, snr_best),
                    "water_section_detectable_pct": 100.0 * float((g[water] < level - DETECT_DB).mean()),
                    "seconds": time.time() - t0}
                m = out_site["cases"][case]["start_depth"]
                print(f"{site:13s} {case:19s} ends {str(None if m['detection_ends_km'] is None else round(m['detection_ends_km'], 1)):>5s} km  "
                      f">=10 dB {m['at_or_above_10db_pct']:5.1f} %  10-30 {m['between_10_and_30db_pct']:5.1f} %  >=30 {m['at_or_above_30db_pct']:5.1f} %  "
                      f"best depth: ends {str(None if out_site['cases'][case]['best_depth']['detection_ends_km'] is None else round(out_site['cases'][case]['best_depth']['detection_ends_km'], 1)):>5s} km, "
                      f">=10 dB {out_site['cases'][case]['best_depth']['at_or_above_10db_pct']:5.1f} %   deeper than cut-off {out_site['cases'][case]['transect_deeper_than_cutoff_pct']:5.1f} %"
                      f"   ({time.time() - t0:.1f} s)", flush=True)
                del env, inner, ocean, prop
            res["sites"][site] = out_site
    finally:
        set_table({})                                                # the table as loaded
    res["seconds"] = time.time() - t_all
    OUT_JSON.write_text(json.dumps(res, indent=1))
    print("wrote", OUT_JSON, f"({res['seconds']:.0f} s)")
    import paper_sediment                                            # closed forms and all macros of the prefix \psd
    return paper_sediment.main(quiet=True)


if __name__ == "__main__":
    raise SystemExit(main())
