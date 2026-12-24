"""15 Hz loss-field calibration with field estimates (Paper C, Section V; 13 Nov 2026).

The range-dependent estimate of an episode is a whole reanalysis field (observed_profile = 'volume'): the water is the
three-dimensional CMEMS analysis field of a reference date and the estimate is one of the 200 selected GLORYS12
reanalysis fields of that date, unmodified. This script repeats pl_calibration_rd.py for that construction, in the
prog-v2 environment the range-dependent stages train in:

  * field pairs   each reference date's analysis field against one member of its selected set (drawn uniformly), over
                  the charted seabed. Written to output/pl_calibration_rd_<site>_15hz_rd_ch6pairs.json (the name the
                  figure and macro scripts read), forecast.construction = "field estimate ...".
  * random pairs  the analysis fields of two reference dates. Written to output/pl_calibration_rd_<site>_15hz_rd.json.

The reference dates are evenly spaced among the usable dates of the training block (|rms u - 1| <= 0.03, the rule of
the environment). The statistics, the accumulators and the layout of the result files are those of
pl_calibration_rd.py; the files of the former construction (one profile at every range) are moved to
output/_archive_prevolume_2026-11-13/ before the first write.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROGV2 = paths.SIM
for p in (PROGV2 / "experiments" / "paper_b" / "configs", PROGV2 / "experiments" / "paper_c", PROGV2 / "src"):
    sys.path.insert(0, str(p))
import pl_calibration_rd as R  # noqa: E402  (prog-v2 copy: the accumulators, identical to the main copy)
import sites  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("paper_c.pl_field")
ARCHIVE = HERE / "output" / "_archive_prevolume_2026-11-13"
ENV_CONFIG = "env_config_prog_v2.json"
TOLERANCE = 0.03


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=sorted(sites.SITES))
    ap.add_argument("--freq", type=float, default=15.0)
    ap.add_argument("--n-profiles", type=int, default=48)
    ap.add_argument("--n-sources", type=int, default=6)
    ap.add_argument("--n-bearings", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--line-depths", type=float, nargs="+", default=[25.0, 100.0])
    ap.add_argument("--upper-depth", type=float, default=200.0)
    ap.add_argument("--pl-limits", type=float, nargs=3, default=[50.0, 110.0, 2.0])
    ap.add_argument("--radii-km", type=float, nargs="+", default=[10.0, 20.0, 30.0, 45.0, 70.0])
    ap.add_argument("--r-min", type=float, default=1000.0)
    ap.add_argument("--edge-margin", type=float, default=200.0)
    ap.add_argument("--n-pair-sample", type=int, default=60)
    ap.add_argument("--max-radials", type=int, default=0, help="stop after this many radials and write nothing (timing test)")
    ap.add_argument("--out-dir", default=str(HERE / "output"))
    args = ap.parse_args()

    import gymnasium as gym

    import marlin
    from build_v32_configs import cached_pe
    from marlin.config.loader import load_config
    from marlin.ocean.mismatch import VolumeEstimateSet

    if not str(Path(marlin.__file__).resolve()).startswith(str(PROGV2)):
        raise RuntimeError(f"marlin imported from {marlin.__file__}, not the prog-v2 worktree")
    site = args.site
    ocean_cfg = sites.ocean_block(site, 1.0, pool="pool_train", range_dependent=True, observed="true", real_seabed=True)
    ocean_cfg["ssp_mismatch"]["field_3d_cache"] = f"experiments/paper_c/cache/{site}_field3d.npz"
    cfg = load_config(str(PROGV2 / "experiments" / "paper_b" / ENV_CONFIG), overrides=cached_pe(ocean_cfg, mode="full", freq_hz=args.freq))
    env = gym.make("Marlin-v3", config=cfg, render_mode=None)
    inner = env.unwrapped
    env.reset(seed=args.seed)
    ocean, prop = inner.ocean, inner.propagation
    if cfg.propagation.mode != "full" or type(prop).__name__ != "PyRAMModel" or getattr(ocean, "_field3d", None) is None:
        raise RuntimeError("not the range-dependent setting with a three-dimensional field")
    res_m = float(cfg.propagation.slice_resolution_m)
    sl_db = float(inner.source.source_level)

    stem = PROGV2 / "experiments" / "paper_c" / "cache" / f"{site}_ch6_volume_train_my"
    v = VolumeEstimateSet(stem.with_suffix(".npz"), stem.with_suffix(".npy"), ocean._field3d, ocean)
    v.restrict(TOLERANCE)
    d = np.load(stem.with_suffix(".npz"), allow_pickle=False)
    z = np.asarray(ocean.z_vals, dtype=np.float64)
    dn, sc_n = np.asarray(d["depth_native"], float), np.asarray(d["sigma_c_native"], float)
    deepest = dn[np.flatnonzero(np.asarray(d["water_mask"]).any(axis=(0, 1))).max()]
    zs = z <= deepest  # levels of the selection statistic (to the deepest native level with water)
    sigma_c = np.interp(z, dn, sc_n)
    use = v.usable[np.unique(np.linspace(0, v.usable.size - 1, args.n_profiles).round().astype(int))]
    n = int(use.size)
    rng = np.random.default_rng(args.seed)
    truths, ests, members, rms_u, rms_c = [], [], [], [], []
    for i in use:
        k = int(rng.integers(0, v.K))
        row = int(v.sel[i, k])
        t = np.asarray(ocean._field3d.field(v.truth_dates[i]), dtype=np.float64)
        e = np.asarray(v.field(row), dtype=np.float64)
        truths.append(t)
        ests.append(e)
        members.append(row)
        err = (e - t)[..., zs]
        rms_u.append(float(np.sqrt(np.mean((err / sigma_c[zs]) ** 2))))
        rms_c.append(float(np.sqrt(np.mean(err**2))))
    all_err = np.stack([(e - t)[..., zs] for t, e in zip(truths, ests)])
    fc = {"construction": "field estimate: the analysis field of a reference date against one selected GLORYS12 reanalysis field of "
                          "that date, unmodified (observed_profile 'volume'), over the charted seabed",
          "volume_selection_file": str(stem.with_suffix(".npz")), "volume_rms_tolerance": TOLERANCE,
          "usable_reference_dates": int(v.usable.size), "reference_dates_in_file": int(v.n_truth),
          "reference_dates": [v.truth_dates[i] for i in use], "estimate_dates": [v.used_dates[j] for j in members],
          "members": members, "rms_u_per_truth": rms_u, "set_rms_u_per_truth": [float(v.rms_u[i]) for i in use],
          "realised_std_m_s": float(np.sqrt(np.mean(all_err**2))), "realised_std_per_truth_m_s": rms_c,
          "realised_rms_u": float(np.sqrt(np.mean((all_err / sigma_c[zs]) ** 2))), "realised_mean_m_s": float(all_err.mean()),
          "n_varying_levels": int(zs.sum()), "sigma_target_m_s": float(v.sigma_target),
          "note": "realised_std_m_s = root mean square of c_obs - c_true over every node of the ocean grid down to the deepest "
                  "native level with water and over the reference dates; rms_u the same of (c_obs - c_true) / sigma_c(z), "
                  "sigma_c linear in depth from the native levels"}
    log.info("site %s: %d of %d usable reference dates, realised rms %.3f m/s, rms u %.3f, mean %.3f m/s; grid %s",
             site, n, v.usable.size, fc["realised_std_m_s"], fc["realised_rms_u"], fc["realised_mean_m_s"], truths[0].shape)

    sources = []
    for k in range(args.n_sources):
        env.reset(seed=args.seed + 1 + k)
        p = inner.source.position
        sources.append((float(p[0]), float(p[1]), float(inner.source.depth)))
    bearings = np.arange(args.n_bearings) * 2.0 * np.pi / args.n_bearings + np.pi / args.n_bearings
    limits = np.arange(args.pl_limits[0], args.pl_limits[1] + 1e-9, args.pl_limits[2])
    radii = np.asarray(args.radii_km) * 1e3
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    prng = np.random.default_rng(args.seed)
    pair_sample = [pairs[t] for t in prng.choice(len(pairs), size=min(args.n_pair_sample, len(pairs)), replace=False)]
    same = [(k, k) for k in range(n)]

    acc = {m: {"field": {}, "lines": {}} for m in ("fc", "rnd")}
    dist, pl_acc = {"fc": {}, "rnd": {}}, {"fc": {}, "rnd": {}}
    radial_meta = []
    t0, n_solves, n_radials = time.time(), 0, 0
    for si, (sx, sy, sz) in enumerate(sources):
        for theta in bearings:
            ex, ey, length = R.edge_point(sx, sy, float(theta), ocean.x_size, ocean.y_size, args.edge_margin)
            if length < 2.0 * args.r_min:
                continue
            seabed, ranges, depths = None, None, None

            def solve(field: np.ndarray) -> np.ndarray:
                nonlocal n_solves, ranges, depths, seabed
                ocean.sound_speeds = field
                ocean._range_independent_profile = None
                ocean._build_interpolators()
                ocean.bump_field_version()
                sl = ocean.get_slice((sx, sy), (ex, ey), resolution=res_m, source_depth=sz, receiver_depth=args.line_depths[0])
                r = prop.run(sl, args.freq, sz, args.line_depths[0])
                if r.model_name != "pyram":
                    raise RuntimeError(f"the computation returned {r.model_name!r}")
                n_solves += 1
                g = np.asarray(r.pl_grid, dtype=np.float32)
                if ranges is None:
                    ranges, depths = np.asarray(r.ranges, dtype=float), np.asarray(r.depths, dtype=float)
                    if r.bathymetry_section is not None:
                        b = np.asarray(r.bathymetry_section, dtype=float)
                        seabed = np.interp(ranges, np.linspace(0.0, length, b.size), b) if b.size != ranges.size else b
                if g.shape != (ranges.size, depths.size):
                    g = g.T if g.T.shape == (ranges.size, depths.size) else g
                return g

            G = np.stack([solve(t) for t in truths])
            E = np.stack([solve(e) for e in ests])
            G = np.where(np.isfinite(G), G, np.float32(np.inf))
            E = np.where(np.isfinite(E), E, np.float32(np.inf))
            water = np.ones(G.shape[1:], dtype=bool)
            if seabed is not None:
                water = depths[None, :] <= seabed[:, None]
            water &= (ranges >= args.r_min)[:, None]
            radial_meta.append({"source": si, "bearing_deg": float(np.degrees(theta)), "length_m": float(length),
                                "seabed_min_m": None if seabed is None else float(np.min(seabed)),
                                "seabed_max_m": None if seabed is None else float(np.max(seabed))})
            line_ix = {dd: int(np.argmin(np.abs(depths - dd))) for dd in args.line_depths}
            masks = {float(Rr): water & (ranges <= Rr)[:, None] for Rr in radii}
            masks = {Rr: m for Rr, m in masks.items() if m.any()}
            up = depths <= args.upper_depth
            R.accumulate_radial(acc["fc"], G, E, limits, masks, line_ix, None)
            R.accumulate_distribution(dist["fc"], pl_acc["fc"], G, E, same, limits, masks, line_ix, up)
            R.accumulate_radial(acc["rnd"], G, None, limits, masks, line_ix, pair_sample)
            R.accumulate_distribution(dist["rnd"], pl_acc["rnd"], G, G, pair_sample, limits, masks, line_ix, up)
            n_radials += 1
            log.info("source %d bearing %.0f deg: %.1f km, seabed %s m; %d solves, %.0f s", si, np.degrees(theta), length / 1e3,
                     "flat" if seabed is None else f"{np.min(seabed):.0f}-{np.max(seabed):.0f}", n_solves, time.time() - t0)
            if args.max_radials and n_radials >= args.max_radials:
                log.info("timing test: %.2f s per computation; nothing written", (time.time() - t0) / n_solves)
                env.close()
                return 0
    env.close()

    def table(dd: dict, keys: tuple) -> list[dict]:
        out = []
        for k, val in sorted(dd.items()):
            row = dict(zip(keys, k))
            row.update({"cells": val["cells"], "detectable_fraction": val["det"] / val["cells"], "flip_fraction": val["flip"] / val["cells"]})
            if "dpl" in val and val.get("dpl_n"):
                row["mean_abs_dpl_db"] = val["dpl"] / val["dpl_n"]
            out.append(row)
        return out

    out_dir = Path(args.out_dir)
    for mode, suffix in (("fc", "_ch6pairs"), ("rnd", "")):
        forecast = mode == "fc"
        field = table(acc[mode]["field"], ("radius_m", "pl_limit_db"))
        lines = table(acc[mode]["lines"], ("line_depth_m", "radius_m", "pl_limit_db"))
        best = {}
        for Rr in sorted({r["radius_m"] for r in field}):
            rows = [r for r in field if r["radius_m"] == Rr]
            top = max(rows, key=lambda r: r["flip_fraction"])
            best[str(int(Rr))] = {"pl_limit_db": top["pl_limit_db"], "flip_fraction": top["flip_fraction"],
                                  "detectable_fraction": top["detectable_fraction"],
                                  "source_level_db_at_env_noise": top["pl_limit_db"] + 90.0 + 10.0}
        out = {
            "site": site, "setting": "rd", "freq_hz": args.freq, "env_config": ENV_CONFIG, "water": "three-dimensional analysis field",
            "env_source_level_db": sl_db, "env_pl_limit_db": sl_db - 90.0 - 10.0,
            "note": "pl_limit = SL - NL - DT; the env's NL is 90 dB and DT 10 dB, so SL = pl_limit + 100 dB",
            "domain_km": [ocean.x_size / 1e3, ocean.y_size / 1e3], "slice_resolution_m": res_m,
            "profiles": [int(i) for i in use], "n_profiles": n, "sources_m": sources, "bearings_deg": [float(np.degrees(b)) for b in bearings],
            "radials": radial_meta, "n_solves": n_solves, "elapsed_s": time.time() - t0,
            "field": field, "lines": lines, "max_flip_by_radius": best,
        }
        if forecast:
            out["pairs"] = "field"
            out["forecast"] = fc
        else:
            out["reference_dates"] = fc["reference_dates"]
        out["dpl_distribution"], out["pl_cdf"] = R.distribution_tables(dist[mode], pl_acc[mode], limits, args.line_depths, args.upper_depth, forecast)
        path = out_dir / f"pl_calibration_rd_{site}_{int(args.freq)}hz_rd{suffix}.json"
        if path.exists() and out_dir == HERE / "output":
            old = json.loads(path.read_text())
            if old.get("water") != "three-dimensional analysis field":  # the former construction: keep it
                ARCHIVE.mkdir(exist_ok=True)
                if not (ARCHIVE / path.name).exists():
                    shutil.copy2(path, ARCHIVE / path.name)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=1))
        tmp.replace(path)
        row = next(r for r in out["dpl_distribution"]["by_radius"] if r["radius_m"] == max(x["radius_m"] for x in out["dpl_distribution"]["by_radius"]))
        log.info("wrote %s: %s pairs, largest radius median |dPL| %.2f dB", path, mode, row["field"]["quantiles_db"]["50"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
