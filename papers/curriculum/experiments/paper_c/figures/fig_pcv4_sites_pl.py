#!/usr/bin/env python
"""The three regimes' environments and their 15 Hz propagation: world map, plan views and PL(r, z) sections.

(a)   The nine sites on a world map, with the site positions and classes of the existing site map (fig_sites.py:
      sites.SITES region centres, fig_sites.ORDER): filled markers in the class colours style.CLASS_COLORS.
(b-d) Plan view of the 44 km box at ATL3 (deep), the Celtic Sea (shelf) and the southern North Sea (shallow): the water
      depth the environment uses in full mode over the real seabed (the ocean's own bathymetry interpolator, clipped at
      its z_size, on the 250 m grid evaluate_tracks.py records for track_metrics.py), with the radial of (e-g).
(e-g) Left: the sound speed profile c(z) of the solve (the held-out block's median-date state, from
      output/site_acoustics.json, written by site_acoustics.py from the same pool), on the section's depth axis. Right:
      propagation loss PL(r, z) at 15 Hz along that radial, solved exactly as the environment solves a step in the
      Range-dependent setting (propagation.mode 'full', PyRAM, real GEBCO seabed), with the detection boundary PL = PL*.

Environment: built as pl_calibration_rd.py and evaluate_heldout.py build a Range-dependent cell, i.e.
sites.ocean_block(site, 1.0, pool='pool_eval', range_dependent=True, real_seabed=True) +
build_v32_configs.cached_pe(mode='full', freq_hz=15) on experiments/paper_b/env_config_atl3_envobs_v5.json (the env
config of the current scoring queue; v2-v5 differ only in the observation block), gym.make('Marlin-v3'). The true
profile is set with the three calls MismatchOcean.resample_ssp makes (_set_range_independent_field,
_build_interpolators, bump_field_version), as pl_calibration_rd.py does, and every solve is the environment's own
MarlinEnv._run_propagation: ocean.get_slice from the source to the platform at the slice resolution of the config
(10 m), then PyRAMModel.run with the source depth and the platform depth (src/marlin/env/marlin_env.py, the
"Full propagation (PyRAM / CuPyRAM)" branch). No propagation code is written here.

Profile: the state on the median date of the site's held-out block (pool_eval: 45 dated states from 2025-04-17 to
2025-12-31; index 22, dated 2025-08-24 in the pool files of all three sites).

Geometry: the source at the south-west corner of the environment's source-draw region (MarlinEnv._maybe_randomise_
positions draws x and y uniformly over [0.05, 0.95] of the box), at the environment's source depth rule
MarlinEnv._random_start_depth(x, y, source.random_depth_m = 500, SOURCE_SHALLOW_FRACTION = 0.5), i.e. min(500 m, half
the local water depth). The radial runs towards the opposite corner and ends 200 m inside the box
(pl_calibration_rd.edge_point and its --edge-margin default), about 58.8 km: the box diagonal from the draw region.

Field (e-g): one environment solve with the platform at the end of the radial, on a finer solver grid than training
uses (dz = lambda / 64 = 1.5625 m, dr = lambda / 4 = 25 m at c0 = 1500 m/s and 15 Hz; FIELD_DZ_COEFF,
FIELD_DR_COEFF), so that the image resolves the interference pattern. Shown down to the deepest seabed on the radial
with the seabed shaded. The image is the only thing solved on this grid.

Training grid (the line and every number): dr = 2 lambda = 200 m, dz = lambda / 8 = 12.5 m, and on a slice whose
deepest water is at most 600 m dr = lambda = 100 m, dz = lambda / 16 = 6.25 m (build_cur5_configs.py, the corrected
environment of 10 Nov 2026). Needs the prog-v2 worktree's src on PYTHONPATH (PyRAMModel's shallow grid).

Line (numbers): environment solves with the platform at r_k = k x 200 m (+0.5 m, so that PyRAM's last output range is
exactly k x 200 m) along the radial, at the platform's start-depth rule MarlinEnv._random_start_depth(x, y,
platform.random_depth_m = 100, PLATFORM_SHALLOW_FRACTION = 0.25) = min(100 m, a quarter of the local water depth); the
value is PLResult.pl_at_receiver, the PL the environment turns into the step's SNR.

Detection: SNR = SL - NL - PL (marlin.noise.detection.compute_snr), detected iff SNR > DT (ThresholdSensor, not
stochastic), SL = source.source_level_db, NL = the constant noise level, DT = platform.sensor.threshold_db, all read
from the config: detectable iff PL < PL* = SL - NL - DT.

Steps (split so the plot never recomputes a field):
  compute  one process, under the shared evaluation lock (see the Paper C run rules), writes
           experiments/paper_c/output/pcv4_sites_pl_fields.npz:
             MallocLargeCache=0 python experiments/paper_c/figures/fig_pcv4_sites_pl.py --compute
  plot     reads the npz, writes figures/generated/pcv4_sites_pl.{pdf,png} and pcv4_sites_pl_numbers.json, and each
           panel as its own file for a LaTeX subfigure, pcv4_sites_pl_<a-g>.{pdf,png}, plus the strips without a letter,
           pcv4_sites_pl_legend (the figure's one legend, beside the map) and pcv4_sites_pl_cbar (the propagation-loss
           colour bar of (e-g)):
             python experiments/paper_c/figures/fig_pcv4_sites_pl.py
Run from the repository root with the venv python, without -I.

Subfigures: no panel letter is drawn in the image; LaTeX's subcaption letters the panels (a)-(g) in their own
sub-captions, so the panel titles carry no letter. Tidy-up: no sound-channel-axis or thermocline-gradient marker and
no Delta-c note on c(z), no vehicle start-depth line on the sections, every site marker filled (the preliminary
study's training / held-out roles are gone with that study), and one legend of what is not self-evident (regime
colours, source, transect, detection boundary) beside the map, in the space the old site legend took; the strip row
of the old (b-g) legend is gone, so the figure is 0.10 in shorter (5.70 in).
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER_C = HERE.parent
REPO = HERE.parents[2]
NAME = "pcv4_sites_pl"
FIELDS = PAPER_C / "output" / "pcv4_sites_pl_fields.npz"
ENV_CONFIG = "env_config_atl3_envobs_v5.json"
#: (slug, name, class); the three regimes of the paper's examples (fig_pcv4_paths.py uses the same three).
SITES3 = [("atl3", "ATL3", "deep"), ("celtic_sea", "Celtic Sea", "shelf"), ("north_sea", "Southern North Sea", "shallow")]
FREQ_HZ = 15.0
#: The held-out block's state on its median date (the 23rd of 45 states).
PROFILE_INDEX = 22
#: The radial stops this far inside the box (pl_calibration_rd.py --edge-margin default).
EDGE_MARGIN_M = 200.0
#: Platform positions of the line: every PyRAM output range (dr = 2 lambda = 200 m at 15 Hz).
LINE_STEP_M = 200.0
LINE_OFFSET_M = 0.5
#: evaluate_tracks.py's water-depth grid (track_metrics.Prior), cell centres (i + 0.5) x 250 m.
GRID_CELL_M = 250.0
#: Abort the compute step above this peak RSS.
MAX_RSS_GB = 4.0
#: Solver grid of the field image only, in wavelengths (1.5625 m and 25 m at 15 Hz): finer than training, for the picture.
FIELD_DZ_COEFF, FIELD_DR_COEFF = 1.0 / 64.0, 0.25
#: The training grid of a slice no deeper than SHALLOW_WATER_M (build_cur5_configs.py): 6.25 m and 100 m at 15 Hz.
SHALLOW_WATER_M, SHALLOW_DZ_COEFF, SHALLOW_DR_COEFF = 600.0, 0.0625, 1.0
#: The facts are quoted over the 0-44 km part of the radial (the box side) and over the whole radial.
REPORT_KM = 44.0


def peak_rss_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


# ── compute (PE, under the evaluation lock) ──────────────────────────────────────────────────────────────


def _dry_run_pe(ocean_slice, frequency, source_depth, receiver_depth):
    """A stand-in for PyRAMModel.run with PyRAM's output grid and a synthetic field, for --dry-run only (layout and
    code-path tests without any PE solve). Never written to the real cache."""
    from marlin.acoustics.result import PLResult

    lam = 1500.0 / frequency
    dr, dz = 2.0 * lam, lam / 8.0
    L = float(ocean_slice.total_range)
    r = np.arange(1, max(int(L // dr), 1) + 1) * dr
    z = np.arange(1, max(int(float(np.max(ocean_slice.bathymetry)) // dz), 1) + 1) * dz
    R, Z = np.meshgrid(r, z, indexing="ij")
    pl = 20.0 * np.log10(np.hypot(R, Z - source_depth)) + 4.0 * np.sin(R / 2500.0) * np.cos(Z / 300.0) + 0.3 * R / 1e3
    j = int(np.argmin(np.abs(z - receiver_depth)))
    return PLResult(pl_grid=pl, pl_at_receiver=float(pl[-1, j]), ranges=r, depths=z, frequency=frequency,
                    source_depth=source_depth, receiver_depth=receiver_depth, model_name="dry_run_synthetic",
                    bathymetry_section=np.asarray(ocean_slice.bathymetry, float).copy())


def compute(out: Path, dry_run: bool = False) -> int:
    import logging

    sys.path.insert(0, str(PAPER_C))
    sys.path.insert(0, str(REPO / "experiments" / "paper_b" / "configs"))
    import gymnasium as gym

    import sites
    from build_v32_configs import cached_pe
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import PLATFORM_SHALLOW_FRACTION, SOURCE_SHALLOW_FRACTION
    from pl_calibration_rd import edge_point

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("paper_c.sites_pl")
    t_all = time.time()
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {"env_config": ENV_CONFIG, "freq_hz": FREQ_HZ, "profile_index": PROFILE_INDEX, "edge_margin_m": EDGE_MARGIN_M,
                  "line_step_m": LINE_STEP_M, "line_offset_m": LINE_OFFSET_M, "grid_cell_m": GRID_CELL_M, "dry_run": bool(dry_run),
                  "created": time.strftime("%Y-%m-%d %H:%M:%S"), "sites": {}}
    for site, sname, cls in SITES3:
        t_site = time.time()
        ocean_cfg = sites.ocean_block(site, 1.0, pool="pool_eval", range_dependent=True, observed="true", real_seabed=True)
        cfg = load_config(str(REPO / "experiments" / "paper_b" / ENV_CONFIG), overrides=cached_pe(ocean_cfg, mode="full", freq_hz=FREQ_HZ))
        env = gym.make("Marlin-v3", config=cfg, render_mode=None)
        inner = env.unwrapped
        if cfg.propagation.mode != "full" or inner._cached_prop is not None:
            raise RuntimeError(f"{site}: propagation mode {cfg.propagation.mode!r}, cached propagation {inner._cached_prop!r}: not the full setting")
        prop = inner.propagation
        if type(prop).__name__ != "PyRAMModel":
            raise RuntimeError(f"{site}: propagation backend {type(prop).__name__}, not PyRAMModel")
        if not hasattr(prop, "shallow_water_depth_m"):
            raise RuntimeError("PyRAMModel has no shallow grid: put the prog-v2 worktree's src on PYTHONPATH")
        # the training grid of the corrected environment (the line and the numbers are solved on it)
        prop.shallow_water_depth_m, prop.shallow_dz_coeff, prop.shallow_dr_coeff = SHALLOW_WATER_M, SHALLOW_DZ_COEFF, SHALLOW_DR_COEFF
        train_grid = (prop.dz_coeff, prop.dr_coeff, prop.shallow_dz_coeff, prop.shallow_dr_coeff)
        if dry_run:
            prop.run = _dry_run_pe  # instance attribute shadows the method; --dry-run only
        ocean = inner.ocean
        blk = np.load(sites.SITES[site]["pool_eval"])
        pool = np.asarray(ocean._sampler.profiles, dtype=np.float64)
        if pool.shape != blk["profiles"].shape or not np.allclose(pool, blk["profiles"], rtol=0.0, atol=1e-9):
            raise RuntimeError(f"{site}: the environment's pool is not the held-out block {sites.SITES[site]['pool_eval']}")
        if not np.allclose(np.asarray(ocean.z_vals, float), blk["depths"]):
            raise RuntimeError(f"{site}: the ocean's depth grid is not the pool's")
        profile = pool[PROFILE_INDEX].copy()
        # the three calls MismatchOcean.resample_ssp makes after drawing a state (mismatch_scale 1: the state itself)
        ocean._set_range_independent_field(profile)
        ocean._build_interpolators()
        ocean.bump_field_version()

        X, Y, Z = float(ocean.x_size), float(ocean.y_size), float(ocean.z_size)
        sx, sy = 0.05 * X, 0.05 * Y
        sz = float(inner._random_start_depth(sx, sy, cfg.source.random_depth_m, SOURCE_SHALLOW_FRACTION))
        theta = math.atan2((Y - EDGE_MARGIN_M) - sy, (X - EDGE_MARGIN_M) - sx)
        ex, ey, length = edge_point(sx, sy, theta, X, Y, EDGE_MARGIN_M)
        c, s = math.cos(theta), math.sin(theta)
        inner.source.reset(np.array([sx, sy, sz]))

        def platform_at(r: float) -> tuple[float, float, float]:
            px, py = sx + r * c, sy + r * s
            pz = float(inner._random_start_depth(px, py, cfg.platform.random_depth_m, PLATFORM_SHALLOW_FRACTION))
            inner.platform.reset(np.array([px, py, pz]))
            return px, py, pz

        # the field: one environment solve with the platform at the end of the radial
        t0 = time.time()
        _, _, pz_end = platform_at(length)
        prop.dz_coeff = prop.shallow_dz_coeff = FIELD_DZ_COEFF  # the image's grid, for this one solve
        prop.dr_coeff = prop.shallow_dr_coeff = FIELD_DR_COEFF
        res = inner._run_propagation()
        prop.dz_coeff, prop.dr_coeff, prop.shallow_dz_coeff, prop.shallow_dr_coeff = train_grid
        field_s = time.time() - t0
        if res.model_name != ("dry_run_synthetic" if dry_run else "pyram"):
            raise RuntimeError(f"{site}: field solve returned model {res.model_name!r} (a fallback?)")
        g = np.asarray(res.pl_grid, dtype=np.float64)
        ranges, depths = np.asarray(res.ranges, float), np.asarray(res.depths, float)
        if g.shape != (ranges.size, depths.size):
            raise RuntimeError(f"{site}: PL grid {g.shape} against ranges {ranges.size} x depths {depths.size}")
        section = np.asarray(res.bathymetry_section, float)
        # the slice that solve used (no propagation), for the sediment along the radial
        sl = ocean.get_slice(inner.source.xy, inner.platform.xy, resolution=cfg.propagation.slice_resolution_m,
                             source_depth=inner.source.depth, receiver_depth=inner.platform.depth)
        if not np.allclose(np.asarray(sl.bathymetry, float), section):
            raise RuntimeError(f"{site}: the slice is not the one the field solve used")
        nl_sample = float(inner.noise_model.sample())
        if str(cfg.noise.model) != "constant" or abs(nl_sample - float(cfg.noise.level_db)) > 1e-9:
            raise RuntimeError(f"{site}: noise model {cfg.noise.model!r} samples {nl_sample}, not the constant {cfg.noise.level_db}")
        log.info("%s: box %.1f x %.1f km, z_size %.0f m, source (%.0f, %.0f, %.1f m), radial %.0f m at %.1f deg; field %s in %.1f s, model %s",
                 site, X / 1e3, Y / 1e3, Z, sx, sy, sz, length, math.degrees(theta), g.shape, field_s, res.model_name)

        # the line: one environment solve per platform position along the radial
        t0 = time.time()
        rk = np.arange(1, int(length // LINE_STEP_M) + 1) * LINE_STEP_M
        rk = rk[rk + LINE_OFFSET_M <= length]
        line_pl = np.empty(rk.size); line_rv = np.empty(rk.size); line_zp = np.empty(rk.size); line_h = np.empty(rk.size)
        models = set()
        for k, r in enumerate(rk):
            px, py, pz = platform_at(float(r) + LINE_OFFSET_M)
            rr = inner._run_propagation()
            models.add(rr.model_name)
            line_pl[k] = float(rr.pl_at_receiver)
            line_rv[k] = float(np.asarray(rr.ranges)[-1])
            line_zp[k] = pz
            line_h[k] = min(Z, float(ocean.get_bathymetry_at(px, py)))
            if (k + 1) % 50 == 0:
                log.info("%s: line %d/%d, %.1f s, peak RSS %.2f GB", site, k + 1, rk.size, time.time() - t0, peak_rss_gb())
        line_s = time.time() - t0
        if models != {"dry_run_synthetic" if dry_run else "pyram"}:
            raise RuntimeError(f"{site}: line solves returned models {models}")
        if not np.allclose(line_rv, rk):
            log.warning("%s: PyRAM's last output range differs from k x %.0f m at %d positions", site, LINE_STEP_M, int((~np.isclose(line_rv, rk)).sum()))

        # the site's water depth on evaluate_tracks.py's 250 m grid (evaluate_tracks.py:541-545)
        nx, ny = int(round(X / GRID_CELL_M)), int(round(Y / GRID_CELL_M))
        gx, gy = (np.arange(nx) + 0.5) * GRID_CELL_M, (np.arange(ny) + 0.5) * GRID_CELL_M
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        water = np.minimum(Z, np.asarray(ocean._bathy_interp(np.column_stack([GX.ravel(), GY.ravel()])), float)).reshape(nx, ny)

        p = f"{site}__"
        arrays.update({
            p + "pl_grid": g.astype(np.float32), p + "ranges_m": ranges, p + "depths_m": depths,
            p + "section_r_m": np.asarray(sl.ranges, float), p + "section_h_m": section,
            p + "sed_ssr": np.asarray(sl.ssr, float), p + "sed_density": np.asarray(sl.density, float), p + "sed_attn": np.asarray(sl.attenuation, float),
            p + "line_r_m": rk, p + "line_r_value_m": line_rv, p + "line_pl_db": line_pl, p + "line_zp_m": line_zp, p + "line_h_m": line_h,
            p + "water_m": water.astype(np.float32),
            p + "profile_z_m": np.asarray(ocean.z_vals, float), p + "profile_c_m_s": profile,
            p + "block_profiles": pool.astype(np.float32), p + "block_dates": np.asarray(blk["dates"]).astype(str),
            p + "block_median": np.asarray(blk["median"], float),
        })
        lam = prop.grid_reference_speed_ms / FREQ_HZ
        shallow_slice = float(np.max(section)) <= SHALLOW_WATER_M
        meta["sites"][site] = {
            "name": sname, "class": cls, "region": dict(sites.SITES[site]["region"]), "box_m": [X, Y], "z_size_m": Z,
            "pool": str(Path(sites.SITES[site]["pool_eval"]).resolve().relative_to(REPO)), "n_block": int(pool.shape[0]),
            "profile_index": PROFILE_INDEX, "profile_date": str(blk["dates"][PROFILE_INDEX]),
            "gebco_path": ocean_cfg["gebco_path"],
            "source_m": [sx, sy, sz], "source_depth_rule": f"min(source.random_depth_m = {cfg.source.random_depth_m:g} m, "
                                                         f"{SOURCE_SHALLOW_FRACTION:g} x local water depth)",
            "platform_depth_rule": f"min(platform.random_depth_m = {cfg.platform.random_depth_m:g} m, {PLATFORM_SHALLOW_FRACTION:g} x local water depth)",
            "radial_end_m": [ex, ey], "radial_length_m": length, "radial_bearing_deg_from_x": math.degrees(theta),
            "platform_depth_at_end_m": pz_end,
            "source_level_db": float(inner.source.source_level), "noise_model": str(cfg.noise.model), "noise_level_db": float(cfg.noise.level_db),
            "noise_sample_db": nl_sample,
            "sensor": str(cfg.platform.sensor.type), "detection_threshold_db": float(cfg.platform.sensor.threshold_db),
            "sensor_stochastic": bool(cfg.platform.sensor.stochastic),
            "propagation": {"model": str(cfg.propagation.model), "mode": str(cfg.propagation.mode), "backend": type(prop).__name__,
                            "slice_resolution_m": float(cfg.propagation.slice_resolution_m), "dr_m": (prop.shallow_dr_coeff if shallow_slice else prop.dr_coeff) * lam,
                            "dz_m": (prop.shallow_dz_coeff if shallow_slice else prop.dz_coeff) * lam,
                            "field_dr_m": FIELD_DR_COEFF * lam, "field_dz_m": FIELD_DZ_COEFF * lam, "np": prop.np_, "lyrw": prop.lyrw, "c0_m_s": prop.grid_reference_speed_ms,
                            "frequency_hz": float(inner.source.frequency)},
            "field_solve_s": field_s, "line_solves": int(rk.size), "line_solve_s": line_s, "site_elapsed_s": time.time() - t_site,
            "peak_rss_gb_after_site": peak_rss_gb(),
        }
        log.info("%s: %d line solves in %.1f s; site %.1f s; peak RSS %.2f GB", site, rk.size, line_s, time.time() - t_site, peak_rss_gb())
        env.close()
        del env, inner, ocean, prop
        if peak_rss_gb() > MAX_RSS_GB:
            log.error("peak RSS %.2f GB above %.1f GB: stopping", peak_rss_gb(), MAX_RSS_GB)
            return 3
    meta["elapsed_s"] = time.time() - t_all
    meta["peak_rss_gb"] = peak_rss_gb()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, meta=np.array(json.dumps(meta)), **arrays)
    log.info("wrote %s (%.1f s, peak RSS %.2f GB)", out, meta["elapsed_s"], meta["peak_rss_gb"])
    return 0


# ── facts (from the cached fields; no PE) ────────────────────────────────────────────────────────────────


def load_fields(path: Path) -> tuple[dict, dict]:
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    data = {site: {k.split("__", 1)[1]: d[k] for k in d.files if k.startswith(site + "__")} for site in meta["sites"]}
    return meta, data


def segments(r_km: np.ndarray, mask: np.ndarray) -> list[list[float]]:
    """Contiguous runs of True as [first, last] ranges (km)."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == mask.size - 1) and start is not None:
            end = i if m else i - 1
            out.append([round(float(r_km[start]), 2), round(float(r_km[end]), 2)])
            start = None
    return out


def line_facts(r_km: np.ndarray, pl: np.ndarray, pl_star: float, r_max_km: float) -> dict:
    """Detection facts along the line within (0, r_max_km]: detectable iff PL < PL* (SNR > DT)."""
    m = r_km <= r_max_km + 1e-9
    r, v = r_km[m], pl[m]
    det = v < pl_star
    above = ~det
    return {
        "range_extent_km": [round(float(r[0]), 2), round(float(r[-1]), 2)], "n_positions": int(r.size),
        "first_range_pl_at_or_above_pl_star_km": round(float(r[above][0]), 2) if above.any() else None,
        "last_detectable_range_km": round(float(r[det][-1]), 2) if det.any() else None,
        "pl_stays_at_or_above_pl_star_beyond_km": (round(float(r[det][-1]), 2) if det.any() else 0.0) if above[-1] else None,
        "detectable_fraction": float(det.mean()),
        "detectable_segments_km": segments(r, det),
    }


def smoothed_db(pl: np.ndarray, n: int) -> np.ndarray:
    """Running mean of intensity 10^(-PL/10) over n points (edges reflected), back in dB."""
    I = 10.0 ** (-pl / 10.0)
    k = n // 2
    Ip = np.concatenate([I[k:0:-1], I, I[-2:-k - 2:-1]]) if k else I
    Is = np.convolve(Ip, np.ones(n) / n, mode="valid")
    return -10.0 * np.log10(Is)


def reduced_loss_zones(r_km: np.ndarray, pl: np.ndarray, window_km: float = 2.0, min_range_km: float = 5.0, prominence_db: float = 3.0) -> list[dict]:
    """Local minima of the range-smoothed loss beyond min_range_km with at least prominence_db of rise on both sides."""
    from scipy.signal import find_peaks

    step = float(np.median(np.diff(r_km)))
    n = max(int(round(window_km / step)) | 1, 1)
    s = smoothed_db(pl, n)
    idx, props = find_peaks(-s, prominence=prominence_db)
    return [{"range_km": round(float(r_km[i]), 2), "smoothed_pl_db": round(float(s[i]), 2), "prominence_db": round(float(p), 2)}
            for i, p in zip(idx, props["prominences"]) if r_km[i] >= min_range_km]


def site_facts(site: str, m: dict, d: dict) -> dict:
    sl, nl, dt = m["source_level_db"], m["noise_level_db"], m["detection_threshold_db"]
    pl_star = sl - nl - dt
    r_km = d["line_r_value_m"] / 1e3
    pl = d["line_pl_db"]
    zp = d["line_zp_m"]
    g = d["pl_grid"].astype(float)
    rg, zg = d["ranges_m"], d["depths_m"]
    h_sec = np.interp(rg, d["section_r_m"], d["section_h_m"])
    water = zg[None, :] <= h_sec[:, None]
    # field-vs-line consistency: the field interpolated (dB, linear in depth) at the platform depth, at the line's ranges
    ir = np.clip(np.searchsorted(rg, d["line_r_value_m"] - 1e-6), 0, rg.size - 1)
    f_at = np.array([np.interp(z, zg, g[i]) for i, z in zip(ir, zp)])
    diff = np.abs(f_at - pl)
    # water-column statistics per range of the field
    det_cells = (g < pl_star) & water
    frac_col = det_cells.sum(axis=1) / np.maximum(water.sum(axis=1), 1)
    I = np.where(water, 10.0 ** (-g / 10.0), 0.0)
    pl_colmean = -10.0 * np.log10(I.sum(axis=1) / np.maximum(water.sum(axis=1), 1))
    up = water & (zg[None, :] <= 500.0)
    pl_upmean = -10.0 * np.log10(np.where(up, I, 0.0).sum(axis=1) / np.maximum(up.sum(axis=1), 1))
    rgk = rg / 1e3
    in44 = rgk <= REPORT_KM + 1e-9
    gone = np.flatnonzero(frac_col == 0.0)
    first_gone = float(rgk[gone[0]]) if gone.size else None
    reappear = segments(rgk, frac_col > 0.0)
    z_c, c = d["profile_z_m"], d["profile_c_m_s"]
    hmax = float(np.max(d["section_h_m"]))
    jmin = int(np.argmin(np.where(z_c <= hmax, c, np.inf)))
    blk = d["block_profiles"].astype(float)
    cmin_depths = np.array([z_c[int(np.argmin(np.where(z_c <= hmax, p, np.inf)))] for p in blk])
    at = {f"{x:g}": round(float(pl[int(np.argmin(np.abs(r_km - x)))]), 1) for x in (1, 2, 3, 5, 10, 20, 30, 35, 40, 44, 50, 55, float(r_km[-1]))}
    # extremes of the line beyond the first range where PL reaches PL*: the largest loss, then the smallest loss after it
    k0 = int(np.argmax(pl >= pl_star)) if (pl >= pl_star).any() else None
    extremes = None
    if k0 is not None:
        kmax = k0 + int(np.argmax(pl[k0:]))
        kmin = kmax + int(np.argmin(pl[kmax:]))
        extremes = {"max_pl_beyond_first_exceed": {"range_km": round(float(r_km[kmax]), 2), "pl_db": round(float(pl[kmax]), 1)},
                    "min_pl_after_that_max": {"range_km": round(float(r_km[kmin]), 2), "pl_db": round(float(pl[kmin]), 1),
                                              "at_end_of_radial": bool(kmin == pl.size - 1)}}
    near = {}
    for zlim in (200.0, 500.0, 1000.0):
        sel = water & (zg[None, :] <= zlim)
        near[f"{zlim:g}"] = segments(rg / 1e3, ((g < pl_star) & sel).any(axis=1))
    c_bottom = float(np.interp(d["section_h_m"], z_c, c).mean())
    below = np.flatnonzero((z_c > z_c[jmin]) & (z_c <= hmax) & (c >= c[0]))
    crit = None
    if below.size:  # linear interpolation between the last level below c(0) and the first at or above it
        k = int(below[0])
        crit = round(float(np.interp(c[0], [c[k - 1], c[k]], [z_c[k - 1], z_c[k]])), 1)
    cb = np.interp(d["section_h_m"], z_c, c) * d["sed_ssr"]
    return {
        "site": site, "name": m["name"], "class": m["class"],
        "profile": {"block": m["pool"], "n_states": m["n_block"], "index": m["profile_index"], "date": m["profile_date"],
                    "rule": "the held-out block's state on its median date (the 23rd of its 45 dated states, 2025-04-17 to 2025-12-31)"},
        "source": {"x_m": round(m["source_m"][0], 1), "y_m": round(m["source_m"][1], 1), "depth_m": round(m["source_m"][2], 2), "rule": m["source_depth_rule"],
                   "position_rule": "south-west corner of the env's source-draw region (0.05 X, 0.05 Y)"},
        "radial": {"length_km": round(m["radial_length_m"] / 1e3, 3), "bearing_deg_from_east": round(m["radial_bearing_deg_from_x"], 2),
                   "end_m": [round(v, 1) for v in m["radial_end_m"]], "box_km": [round(v / 1e3, 3) for v in m["box_m"]],
                   "water_depth_along_radial_m": {"min": round(float(np.min(d["section_h_m"])), 1), "median": round(float(np.median(d["section_h_m"])), 1),
                                                  "max": round(hmax, 1)},
                   "water_depth_box_m": {"min": round(float(d["water_m"].min()), 1), "median": round(float(np.median(d["water_m"])), 1),
                                         "max": round(float(d["water_m"].max()), 1)}},
        "detection": {"source_level_db": sl, "noise_level_db": nl, "detection_threshold_db": dt, "pl_star_db": pl_star,
                      "rule": "detected iff SNR = SL - NL - PL > DT, i.e. PL < PL*", "frequency_hz": m["propagation"]["frequency_hz"]},
        "propagation": m["propagation"],
        "platform_line": {
            "depth_rule": m["platform_depth_rule"], "depth_m": {"min": round(float(zp.min()), 2), "median": round(float(np.median(zp)), 2), "max": round(float(zp.max()), 2)},
            "how": "one env solve (MarlinEnv._run_propagation) per platform position, every 200 m along the radial; value = pl_at_receiver",
            "within_0_44km": line_facts(r_km, pl, pl_star, REPORT_KM),
            "whole_radial": line_facts(r_km, pl, pl_star, float(r_km[-1])),
            "pl_db_at_range_km": at,
            "line_extremes": extremes,
            "reduced_loss_zones_beyond_5km": reduced_loss_zones(r_km, pl),
            "reduced_loss_zone_test": ("local minima of the 2 km running intensity mean of the line PL beyond 5 km with >= 3 dB prominence on "
                                       "both sides; a loss that keeps falling to the end of the radial is not a bracketed minimum and is not "
                                       "listed here (see line_extremes and detectable_segments_km)"),
        },
        "field": {
            "grid": {"dr_m": float(np.median(np.diff(rg))), "dz_m": float(np.median(np.diff(zg))), "n_ranges": int(rg.size), "n_depths": int(zg.size),
                     "depth_extent_m": [float(zg[0]), float(zg[-1])]},
            "detectable_fraction_of_water_cells_0_44km": float(det_cells[in44].sum() / water[in44].sum()),
            "detectable_fraction_of_water_cells_whole_radial": float(det_cells.sum() / water.sum()),
            "first_range_no_detectable_cell_in_column_km": first_gone,
            "ranges_with_any_detectable_cell_km": reappear,
            "ranges_with_a_detectable_cell_above_depth_m_km": near,
            "column_mean_pl_db_at_range_km": {f"{x:g}": round(float(pl_colmean[int(np.argmin(np.abs(rgk - x)))]), 1) for x in (1, 2, 5, 10, 20, 30, 40, 50)},
            "reduced_loss_zones_column_mean_beyond_5km": reduced_loss_zones(rgk, pl_colmean),
            "upper_500m_mean_pl_db_at_range_km": {f"{x:g}": round(float(pl_upmean[int(np.argmin(np.abs(rgk - x)))]), 1) for x in (1, 2, 5, 10, 20, 30, 40, 50, 55)},
            "reduced_loss_zones_upper_500m_mean_beyond_5km": reduced_loss_zones(rgk, pl_upmean),
            "means_note": "intensity means over the water cells of the column (or of its upper 500 m) per range; zones as for the line",
            "line_vs_field_abs_diff_db": {"median": round(float(np.median(diff)), 3), "p95": round(float(np.percentile(diff, 95)), 3),
                                          "max": round(float(diff.max()), 3),
                                          "note": "per-step env value against the radial field interpolated in depth at the platform depth"},
        },
        "sound_speed": {
            "c_min_m_s": round(float(c[jmin]), 2), "c_min_depth_m": float(z_c[jmin]),
            "c_surface_m_s": round(float(c[0]), 2), "c_at_deepest_seabed_on_radial_m_s": round(float(np.interp(hmax, z_c, c)), 2),
            "depth_excess_sign": "c(deepest seabed) - c(surface) = %+.2f m/s" % (float(np.interp(hmax, z_c, c)) - float(c[0])),
            "c_min_depth_over_block_m": {"min": float(cmin_depths.min()), "median": float(np.median(cmin_depths)), "max": float(cmin_depths.max())},
            "c_water_at_seabed_mean_m_s": round(c_bottom, 2),
            "c_at_shallowest_seabed_on_radial_m_s": round(float(np.interp(float(np.min(d["section_h_m"])), z_c, c)), 2),
            "depth_below_c_min_where_c_regains_c_surface_m": crit,
            "note": "minimum over the water column down to the deepest seabed on the radial; pool depth grid 10 m",
        },
        "seabed": {"ssr": [round(float(d["sed_ssr"].min()), 4), round(float(d["sed_ssr"].max()), 4)],
                   "density_g_cm3": [round(float(d["sed_density"].min()), 3), round(float(d["sed_density"].max()), 3)],
                   "attenuation_db_per_wavelength": [round(float(d["sed_attn"].min()), 3), round(float(d["sed_attn"].max()), 3)],
                   "c_sediment_top_m_s": [round(float(cb.min()), 1), round(float(cb.max()), 1)],
                   "note": "along the radial slice; sediment speed at the seabed = ssr x water speed at the local seabed (OceanSlice._seabed_profiles)"},
    }


# ── plot (reads the cache) ───────────────────────────────────────────────────────────────────────────────


def plot(path: Path, name: str = NAME, out_dir: Path | None = None) -> int:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D

    import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
    import fig_sites
    import sites
    from fig_style import depth_axis_km
    from style import (CLASS_COLORS, CLASS_LABEL, INK, MARKER_SOURCE, MARKER_SOURCE_PLOT, PL_CMAP, PL_VMAX, PL_VMIN,
                       TEXT_WIDTH_IN, apply_style, save, save_panels)

    if out_dir is not None:  # test renders go elsewhere (style.save writes to style.OUT)
        style.OUT = Path(out_dir)
    meta, data = load_fields(path)
    if meta.get("dry_run"):
        print("NOTE: plotting a --dry-run cache (synthetic PL, no PE)")
    facts = {s: site_facts(s, meta["sites"][s], data[s]) for s, _, _ in SITES3}
    pl_star = {facts[s]["detection"]["pl_star_db"] for s in facts}
    if len(pl_star) != 1:
        raise RuntimeError(f"PL* differs between sites: {pl_star}")
    pl_star = pl_star.pop()
    det0 = facts["atl3"]["detection"]
    acoustics = json.loads((PAPER_C / "output" / "site_acoustics.json").read_text())

    apply_style()
    plt.rcParams["axes.grid"] = False
    W = TEXT_WIDTH_IN

    halo_w = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    contour_fx = [patheffects.withStroke(linewidth=1.4, foreground="black")]
    SEABED = "#C9B99B"
    RADIAL = "black"

    # Layout (in). Columns shared by (b-d) and (e-g): a left margin, three columns, two gaps that hold the next
    # column's depth axis, and the PL colour bar at the right. Rows from the bottom: (e-g), (b-d), then (a) with the
    # figure's one legend beside it (the map keeps its height of before the tidy-up, 1.63 in; the strip row of the old
    # (b-g) legend between (a) and (b-d) is gone, so the figure is that much shorter).
    x_left, gap, pl_cbar_w = 0.42, 0.44, 0.58
    col_w = (W - x_left - 2 * gap - pl_cbar_w) / 3
    xs = [x_left + i * (col_w + gap) for i in range(3)]
    sec_y, sec_h = 0.37, 1.43
    plan_y, side = sec_y + sec_h + 0.51, 1.32
    map_y, map_h = plan_y + side + 0.27, 1.63   # the map's lower edge clears the plan views' titles
    H = map_y + map_h + 0.17
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    # (a) world map, as wide as its height allows (the projection fixes the aspect)
    axm = fig.add_axes(rect(x_left, map_y, W - x_left, map_h), projection=ccrs.Robinson())
    axm.set_extent([-180, 180, -38, 66], crs=ccrs.PlateCarree())
    (mx0, mx1), (my0, my1) = axm.get_xlim(), axm.get_ylim()
    map_w = map_h * (mx1 - mx0) / (my1 - my0)
    axm.set_position(rect(x_left, map_y, map_w, map_h))
    axm.add_feature(cfeature.OCEAN, facecolor="#eef3f6", zorder=0)
    axm.add_feature(cfeature.LAND, facecolor=fig_sites.LAND, edgecolor="none", zorder=1)
    axm.coastlines(lw=0.35, color="0.45", zorder=2)
    for slug in fig_sites.ORDER:   # every site filled: the training / held-out roles were the preliminary study's
        lat, lon = fig_sites.centre(slug)
        col = CLASS_COLORS[sites.SITES[slug]["site_class"]]
        axm.plot(lon, lat, marker="o", ms=5.5, mfc=col, mec=col, mew=1.4, ls="none", transform=ccrs.PlateCarree(), zorder=4)
    lab = {"atl3": ("ATL3", (6, -3), "left", "center"), "celtic_sea": ("Celtic Sea", (-2, -6), "center", "top"),
           "north_sea": ("North Sea", (7, 1), "left", "center")}
    for slug, (txt, off, ha, va) in lab.items():
        lat, lon = fig_sites.centre(slug)
        axm.annotate(txt, xy=(lon, lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(axm), xytext=off, textcoords="offset points",
                     ha=ha, va=va, fontsize=8, color=INK, path_effects=halo_w, zorder=5)
    axm.set_title("The nine sites", loc="left", fontsize=8, color=INK, pad=3)

    # the figure's one legend, beside the map: only what is not self-evident (the regime colours, which the map uses for
    # six unlabelled sites, the source star, the transect line and the detection boundary); the seabed shading and the
    # rest need no key
    handles = [Line2D([], [], marker="o", ls="none", mfc=CLASS_COLORS[c], mec=CLASS_COLORS[c], mew=1.4, ms=5.5, label=CLASS_LABEL[c])
               for c in ("deep", "shelf", "shallow")]
    handles += [Line2D([], [], **MARKER_SOURCE_PLOT, label="Source"),
                Line2D([], [], color=RADIAL, lw=1.0, path_effects=halo_w, label="Transect"),
                Line2D([], [], color="white", lw=0.8, path_effects=contour_fx, label="Detection boundary")]
    leg = fig.legend(handles=handles, loc="center left", bbox_to_anchor=((x_left + map_w + 0.22) / W, (map_y + 0.5 * map_h) / H),
                     frameon=False, fontsize=8, handletextpad=0.4, labelspacing=0.45, borderaxespad=0.0, borderpad=0.0, handlelength=1.6)

    # the subfigures: (a) the map, (b-d) a plan view with its colour bar, (e-g) a profile with its section; the legend
    # (it serves every panel) and the colour bar of (e-g) are strips without a letter
    panels = [("a", [axm]), ("legend", [leg])]
    plan_panels, sec_panels = [], []
    pcm = None
    for i, (site, sname, cls) in enumerate(SITES3):
        m, d, f = meta["sites"][site], data[site], facts[site]
        X, Y = m["box_m"]
        sx, sy, sz = m["source_m"]
        ex, ey = m["radial_end_m"]
        # (b-d) plan view
        ax = fig.add_axes(rect(xs[i], plan_y, side, side))
        w = d["water_m"].astype(float)
        nx, ny = w.shape
        xe = np.arange(nx + 1) * meta["grid_cell_m"] / 1e3
        ye = np.arange(ny + 1) * meta["grid_cell_m"] / 1e3
        im = ax.pcolormesh(xe, ye, w.T, cmap="Blues", vmin=float(w.min()), vmax=float(w.max()), shading="flat", rasterized=True)
        ax.plot([sx / 1e3, ex / 1e3], [sy / 1e3, ey / 1e3], color=RADIAL, lw=1.0, path_effects=halo_w, zorder=3)
        ax.scatter([sx / 1e3], [sy / 1e3], **MARKER_SOURCE)
        ax.set_xlim(0, X / 1e3); ax.set_ylim(0, Y / 1e3)
        ax.set_aspect("equal")
        ax.set_xticks([0, 20, 40]); ax.set_yticks([0, 20, 40])
        for sp in ax.spines.values():
            sp.set_edgecolor(CLASS_COLORS[cls]); sp.set_linewidth(1.4)
        ax.set_xlabel("Easting (km)")
        if i == 0:
            ax.set_ylabel("Northing (km)")
        ax.set_title(f"{sname} ({CLASS_LABEL[cls].lower()})", loc="left", fontsize=8, color=INK, pad=3)
        cax = fig.add_axes(rect(xs[i] + side + 0.06, plan_y, 0.07, side))
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Water depth (m)", fontsize=8, labelpad=2)
        cb.ax.tick_params(labelsize=7)
        cb.ax.locator_params(nbins=4)
        plan_panels.append(("bcd"[i], [ax, cax]))

        # (e-g) c(z) beside PL(r, z) along the radial, on one shared depth axis (ticks and labels on c(z) only)
        prof_w, prof_gap = 0.52, 0.08
        axp = fig.add_axes(rect(xs[i], sec_y, prof_w, sec_h))
        axs = fig.add_axes(rect(xs[i] + prof_w + prof_gap, sec_y, col_w - prof_w - prof_gap, sec_h), sharey=axp)
        g = d["pl_grid"].astype(float)
        rg, zg = d["ranges_m"] / 1e3, d["depths_m"]
        re = np.concatenate([[rg[0] - 0.5 * (rg[1] - rg[0])], 0.5 * (rg[1:] + rg[:-1]), [rg[-1] + 0.5 * (rg[-1] - rg[-2])]])
        dz = zg[1] - zg[0] if zg.size > 1 else zg[0]
        ze = np.concatenate([[0.0], 0.5 * (zg[1:] + zg[:-1]), [zg[-1] + 0.5 * dz]])
        pcm = axs.pcolormesh(re, ze, g.T, cmap=PL_CMAP, vmin=PL_VMIN, vmax=PL_VMAX, shading="flat", rasterized=True)
        if zg.size > 1:
            cs = axs.contour(rg, zg, g.T, levels=[pl_star], colors="white", linewidths=0.6, zorder=3)
            cs.set(path_effects=contour_fx)
        rs, hs = d["section_r_m"] / 1e3, d["section_h_m"]
        hmax = float(hs.max())
        zbot = hmax * (1.04 if cls == "deep" else 1.15)
        axs.fill_between(rs, hs, zbot, color=SEABED, lw=0, zorder=4)
        axs.plot(rs, hs, color="0.35", lw=0.5, zorder=4)
        # no vehicle start-depth line; the numbers keep its facts
        axs.plot([0.0], [sz], **MARKER_SOURCE_PLOT, zorder=6, clip_on=False)
        axs.set_xlim(0, float(rs[-1]))
        axs.set_ylim(zbot, 0)
        axs.set_xticks([0, 20, 40])
        axs.set_xlabel("Range (km)")
        axs.tick_params(axis="y", left=False, labelleft=False)
        # the profile of the solve, on the same depth axis
        a = acoustics[site]["profile"]
        zp, cp = np.asarray(a["z_m"]), np.asarray(a["c_m_s"])
        axp.plot(cp, zp, color=INK, lw=1.1)
        axp.set_ylim(zbot, 0)
        lo, hi = math.floor(cp.min() / 10) * 10, math.ceil(cp.max() / 10) * 10
        if hi - lo < 20:
            lo, hi = lo - 5, hi + 5
        axp.set_xlim(lo, hi)
        axp.set_xticks([lo, hi])
        axp.tick_params(axis="x", labelsize=7)
        # the two end values, set inward so they stay within the profile's width and clear of the PL panel's "0"
        for lab, ha in zip(axp.get_xticklabels(), ("left", "right")):
            lab.set_horizontalalignment(ha)
        axp.set_xlabel("c ($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
        # the profile alone: no sound-channel-axis or thermocline-gradient marker and no Delta-c note
        if cls == "deep":
            depth_axis_km(axp, "Depth (km)")
        else:
            axp.set_ylabel("Depth (m)")
        axp.set_title(f"{sname}: source at {sz:.0f} m", loc="left", fontsize=8, color=INK, pad=3)
        sec_panels.append(("efg"[i], [axp, axs]))
    cax = fig.add_axes(rect(xs[2] + col_w + 0.10, sec_y, 0.08, sec_h))
    cb = fig.colorbar(pcm, cax=cax, extend="both")
    cb.set_ticks([40, 60, 80, pl_star, 100, 120] if pl_star not in (40, 60, 80, 100, 120) else [40, 60, 80, 100, 120])
    cb.ax.tick_params(labelsize=7)
    cb.ax.axhline(pl_star, color="white", lw=1.0)
    cb.set_label("Propagation loss (dB re 1 m)", fontsize=8, labelpad=2)
    panels += plan_panels + sec_panels + [("cbar", [cax])]

    save(fig, name, exts=("pdf", "png"))
    save_panels(fig, panels, name)
    plt.close(fig)
    nums = {
        "_note": ("Facts behind pcv4_sites_pl (experiments/paper_c/figures/fig_pcv4_sites_pl.py), from the cached env solves "
                  f"{path.relative_to(REPO) if path.is_relative_to(REPO) else path}. PL is the environment's own full-mode solve "
                  "(MarlinEnv._run_propagation: ocean.get_slice + PyRAMModel.run) over the real GEBCO seabed at 15 Hz. "
                  "'platform_line' values are per-step env solves with the platform on the radial at its start-depth rule; "
                  "'field' values come from the radial's PE grid (the panels). Detectable iff PL < PL*."),
        "dry_run": bool(meta.get("dry_run")),
        "env_config": meta["env_config"], "frequency_hz": meta["freq_hz"], "pl_star_db": pl_star,
        "compute": {"elapsed_s": round(meta["elapsed_s"], 1), "peak_rss_gb": round(meta["peak_rss_gb"], 3), "created": meta["created"],
                    "per_site": {s: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in meta["sites"][s].items()
                                     if k in ("field_solve_s", "line_solves", "line_solve_s", "site_elapsed_s", "peak_rss_gb_after_site")} for s in meta["sites"]}},
        "sites": facts,
    }
    (style.OUT / f"{name}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print("wrote", style.OUT / f"{name}_numbers.json")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compute", action="store_true", help="solve the fields (PE; run under the evaluation lock) and write the cache")
    ap.add_argument("--dry-run", action="store_true", help="with --compute: the full code path with a synthetic stand-in for the PE")
    ap.add_argument("--fields", type=Path, default=None, help="cache path (default experiments/paper_c/output/pcv4_sites_pl_fields.npz)")
    ap.add_argument("--name", default=NAME, help="output name for the plot step")
    ap.add_argument("--out-dir", type=Path, default=None, help="plot step: write here instead of the manuscript's figures/generated (tests)")
    args = ap.parse_args()
    if args.compute:
        if args.dry_run and args.fields is None:
            ap.error("--dry-run needs --fields outside the real cache")
        path = args.fields or FIELDS
        if args.dry_run and path.resolve() == FIELDS.resolve():
            ap.error("--dry-run must not write the real cache")
        return compute(path, dry_run=args.dry_run)
    return plot(args.fields or FIELDS, args.name, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
