#!/usr/bin/env python
"""Propagation loss over the whole water column at the vehicle, step by step, for the four policy episodes of Fig.
"regimetracks".

What is computed
  The benchmark episode itself is run again, exactly as benchmark_cur5.run_chunk runs it (same configuration
  benchmark_cur5.site_config(site, "ch6"), same seed, the same policy file, model.predict(deterministic=True), torch on
  one thread). Nothing is set up twice: at every call of the environment's propagation (MarlinEnv._run_propagation ->
  ocean.get_slice from the source to the vehicle -> PyRAMModel.run -> pyram.PyRAM.run), the result of that very call is
  kept. PyRAMModel.run returns the whole field of the transect (PLResult.pl_grid, ranges by depths, PyRAM's "TL Grid");
  its last range row is the loss over depth at the last range of the computation, the range at which the environment
  reads the loss at the vehicle (PyRAMModel.run: pl_at_receiver = TL Line[-1]). The TL Grid ends at the deepest seabed
  of the transect (PyRAM's zmplt), so a vehicle 5 m above the seabed can lie below its last depth. The column kept is
  therefore the solver's own field at that last range over its whole depth grid (u f3 of the pyram.PyRAM object after
  run(), the quantity pyram.outpt writes into the CP Grid and the TL Line), asserted equal to the last range of the TL
  Grid over the TL Grid depths. Its complex pressure is kept beside the loss, because PyRAM takes the loss at the
  receiver depth linearly in the complex pressure between two grid depths, not linearly in decibels.

Checks (assertions; the script stops on the first failure)
  * the re-run track equals the stored track at every position (the record rounds positions to 0.1 m: within 0.051 m),
    with the same number of steps and the same outcome;
  * the complex pressure of the kept column, interpolated at the vehicle depth as pyram.outpt does, gives the loss the
    environment used at that step (PLResult.pl_at_receiver) within 1e-6 dB;
  * the signal-to-noise ratio from that loss through the environment's sonar equation (marlin.noise.detection.
    compute_snr: source level - noise level - loss, both levels read from the configuration and the environment) equals
    the ratio stored in the benchmark record at every step; the record rounds the ratio to 0.01 dB, so the tolerance is
    0.005 dB plus 1e-6 dB.
  The difference made by interpolating the column in decibels instead (as a drawn column reads) is reported, not asserted.

Output
  cache/regimetracks_sections.npz: per site (prefix "<site>__") the columns on PyRAM's depth grid of each step, the
  complex pressure column, the last range, the depth step, the seabed of the computation at the last range, the
  sediment-to-water sound speed ratio there, the charted seabed under the vehicle, the vehicle positions, the loss and
  ratio of every step, the stored ratio, and in "meta" (JSON) the episode identity and every input (record files,
  policy file and its SHA-256, seed, date of the water, source, levels, frequency, solver settings, simulator commit).

Run (one process, the simulator's Python):
  MallocLargeCache=0 nice -n 10 <marlin3_env>/bin/python regimetracks_sections.py --probe 20     timing of 20 steps
  MallocLargeCache=0 nice -n 10 <marlin3_env>/bin/python regimetracks_sections.py              the full run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchmark_cur5 as B  # noqa: E402

CACHE = HERE / "cache" / "regimetracks_sections.npz"
MODEL = HERE / "output" / "benchmark_cur5_mismatch" / "models" / "cur5_s3_seed45_final.zip"
TRACKS_OLD = HERE / "output" / "benchmark_cur5_sideview" / "tracks_cur5_s3_seed45_final.json"
TRACKS_NEW = HERE / "output" / "paper_regimetracks_tracks.json"
FIELDS = HERE / "output" / "paper_regimetracks_fields.npz"      # the episodes of the figure (fig_paper_regimetracks.py)
SITES = ["atl3", "grand_banks", "celtic_sea", "north_sea"]
POS_TOL_M = 0.051              # the record rounds positions to 0.1 m
SNR_TOL_DB = 0.005 + 1e-6      # the record rounds the ratio to 0.01 dB
PL_TOL_DB = 1e-6


def load(path: Path) -> dict:
    return {(r["site"], r["episode"]): r for r in json.loads(Path(path).read_text())["episodes"]}


def loss_at(cp: np.ndarray, dz: float, r_m: float, z: float) -> float:
    """Loss (dB re 1 m) at depth z from one column of PyRAM's complex pressure (row i at depth (i + 1) dz, zero pressure
    at the surface), linear in the complex pressure between the two grid depths, as pyram.outpt takes the TL Line."""
    ri = max(float(z), 0.0) / dz
    ir = min(int(math.floor(ri)), cp.shape[0] - 1)
    d = ri - ir
    lo = 0.0 if ir == 0 else cp[ir - 1]
    hi = cp[ir]
    return float(-20.0 * math.log10(abs((1.0 - d) * lo + d * hi) + 1e-20) + 10.0 * math.log10(r_m + 1e-20))


def loss_db_linear(col: np.ndarray, dz: float, z: float) -> float:
    """The same depth read linearly in decibels on the loss column (what a drawn column shows)."""
    zg = dz * np.arange(1, len(col) + 1)
    return float(np.interp(z, zg, col))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=int, default=0, help="run only this many steps of each episode and print the time")
    ap.add_argument("--sites", default=",".join(SITES))
    a = ap.parse_args()
    sites = a.sites.split(",")

    figmeta = json.loads(str(np.load(FIELDS)["meta"]))["sites"]       # the episodes the figure shows
    old, new = load(TRACKS_OLD), load(TRACKS_NEW)
    os.chdir(B.REPO)
    sys.path.insert(0, str(B.REPO / "src"))
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    import marlin  # noqa: F401
    from marlin.noise.detection import compute_snr
    from pyram import PyRAM as PM

    torch.set_num_threads(1)
    raw = {}
    run0 = PM.PyRAM.run

    def run1(self, *args, **kw):          # keep PyRAM's own output of the call and the solver itself (its last field)
        raw["r"] = run0(self, *args, **kw)
        raw["self"] = self
        return raw["r"]

    PM.PyRAM.run = run1
    commit = subprocess.run(["git", "-C", str(B.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["git", "-C", str(B.REPO), "diff", "HEAD", "--", "src"], capture_output=True, text=True).stdout
    meta = {"model": str(MODEL), "model_sha256": sha256(MODEL), "observed": "ch6", "max_steps": B.MAX_STEPS,
            "simulator": str(B.REPO), "simulator_commit": commit, "simulator_src_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
            "call_path": "MarlinEnv._run_propagation -> ocean.get_slice(source.xy, platform.xy, slice_resolution_m) -> "
                         "PyRAMModel.run -> pyram.PyRAM.run; column = the solver's field u*f3 at its last range over its whole depth grid "
                         "(rows at depth (i + 1) dz), equal to PLResult.pl_grid[-1, :] (TL Grid, last range) over the TL Grid depths",
            "pos_tol_m": POS_TOL_M, "snr_tol_db": SNR_TOL_DB, "pl_tol_db": PL_TOL_DB, "sites": {}}
    arrays = {}
    model = PPO.load(str(MODEL), device="cpu")
    for site in sites:
        ep = int(figmeta[site]["episode"])
        rec_file = TRACKS_OLD if (site, ep) in old else TRACKS_NEW
        e = (old if (site, ep) in old else new)[(site, ep)]
        cfg = B.site_config(site, "ch6")
        env = gym.make("Marlin-v3", config=cfg, render_mode=None)
        inner = env.unwrapped
        assert tuple(model.observation_space.shape) == tuple(env.observation_space.shape)
        seed = B.SEED_BASE + 1000 * B.SITES.index(site) + ep
        assert seed == e["seed"] == figmeta[site]["seed"], (site, seed, e["seed"])

        calls = []
        prun = inner.propagation.run

        def keep(sl, f, zs, zr, _prun=prun, _calls=calls):
            raw.clear()
            out = _prun(sl, f, zs, zr)
            c = {"model": out.model_name, "pl_rx": float(out.pl_at_receiver), "zr": float(zr), "zs": float(zs)}
            if out.model_name == "pyram":
                r = raw["r"]
                rr, zz = np.asarray(out.ranges, float), np.asarray(out.depths, float)
                assert np.allclose(out.pl_grid, np.asarray(r["TL Grid"]).T) and np.allclose(rr, r["Ranges"])
                # the solver's field at the last range over its whole depth grid (u f3 at depth j dz, j = 1 .. nz + 1:
                # water, sediment and absorbing layer), the quantity pyram.outpt writes into the CP Grid and the TL Line.
                # The TL Grid ends at the deepest seabed of the transect, which can leave a vehicle 5 m above the seabed
                # without the grid depth beneath it; the solver's column has it.
                sv = raw["self"]
                assert abs(float(sv.r) - float(rr[-1])) < 1e-6, (sv.r, rr[-1])
                cpf = (np.asarray(sv.u) * np.asarray(sv.f3))[1:].copy()
                colf = -20.0 * np.log10(np.abs(cpf) + 1e-20) + 10.0 * np.log10(float(rr[-1]) + 1e-20)
                ng = len(zz)
                assert np.allclose(cpf[:ng], np.asarray(r["CP Grid"])[:, -1], rtol=0, atol=1e-12)
                assert np.allclose(colf[:ng], out.pl_grid[-1, :], rtol=0, atol=1e-9)
                c.update(col=colf, cp=cpf, n_grid=ng, r_last=float(rr[-1]), dz=float(zz[0]), n_r=int(len(rr)), total_range=float(sl.total_range),
                         h_last=float(np.interp(rr[-1], sl.ranges, sl.bathymetry)), h_end=float(sl.bathymetry[-1]),
                         ssr_last=float(np.asarray(sl.ssr)[np.argmin(np.abs(np.asarray(sl.ranges) - rr[-1]))]),
                         tl_line_last=float(np.asarray(r["TL Line"])[-1]), z_max_solver=float(sv._zmax))
                assert np.allclose(zz, c["dz"] * np.arange(1, len(zz) + 1))
            _calls.append(c)
            return out

        inner.propagation.run = keep
        t0 = time.time()
        obs, info0 = env.reset(seed=seed)
        src = [float(v) for v in inner.source.position[:3]]
        start = [float(v) for v in inner.platform.position[:3]]
        draw = dict(inner.ocean.last_draw)
        assert np.allclose(src, e["source_m"], atol=0.2) and np.allclose(start, e["start_m"], atol=0.2), (site, "source or start")
        assert draw["truth_date"] == e["profile_draw"]["truth_date"] and draw["true_index"] == e["profile_draw"]["true_index"], (site, "water")
        sl_db, nl_db = float(inner.source.source_level), float(inner.noise_model.sample())
        assert sl_db == float(cfg.source.source_level_db) and nl_db == float(cfg.noise.level_db), (sl_db, nl_db)
        pos, snr = [start], [float(info0["snr"])]
        ok, steps, reason = False, 0, ""
        limit = a.probe or B.MAX_STEPS
        t_steps = time.time()
        while steps < limit:
            action, _ = model.predict(obs, deterministic=True)
            action = int(np.asarray(action).reshape(-1)[0])
            obs, _, term, trunc, info = env.step(action)
            steps += 1
            pos.append([float(v) for v in inner.platform.position[:3]])
            snr.append(float(info.get("snr", float("nan"))))
            if term or trunc:
                reason = info.get("reason", "")
                ok = reason == "reached_source"
                break
        dt = time.time() - t_steps
        env.close()
        if a.probe:
            n_full = int(e["steps"])
            print(f"{site} ep {ep}: {steps} steps in {dt:.1f} s ({dt / steps:.3f} s per step); full episode {n_full} steps: "
                  f"estimate {dt / steps * n_full / 60:.1f} min", flush=True)
            continue
        pos, snr = np.asarray(pos), np.asarray(snr)
        # 1. the track of the record
        P = np.asarray(e["pos"], float)
        assert steps == e["steps"] and ok == bool(e["success"]), (site, steps, e["steps"], ok, e["success"])
        dpos = float(np.abs(pos - P).max())
        assert dpos <= POS_TOL_M, (site, "track differs from the record", dpos)
        # 2. the kept column at the vehicle depth against the loss the environment used
        assert len(calls) == steps + 1, (len(calls), steps)
        good = np.array([c["model"] == "pyram" for c in calls])
        pl_rx = np.array([c["pl_rx"] for c in calls])
        zr = np.array([c["zr"] for c in calls])
        assert np.allclose(zr, pos[:, 2], atol=1e-9), (site, "receiver depth of the call is not the vehicle depth")
        pl_cp = np.array([loss_at(c["cp"], c["dz"], c["r_last"], c["zr"]) if c["model"] == "pyram" else np.nan for c in calls])
        pl_db = np.array([loss_db_linear(c["col"], c["dz"], c["zr"]) if c["model"] == "pyram" else np.nan for c in calls])
        d_pl = np.abs(pl_cp - pl_rx)[good]
        assert d_pl.max() <= PL_TOL_DB, (site, "column at the vehicle depth differs from the loss used", float(d_pl.max()))
        # 3. through the sonar equation against the stored ratio (steps 1 .. n; the record holds no ratio at the start)
        snr_col = np.array([compute_snr(sl_db, nl_db, v) for v in pl_cp])
        rec_snr = np.asarray(e["snr"], float)
        assert len(rec_snr) == steps
        d_snr = np.abs(snr_col[1:] - rec_snr)
        g1 = good[1:]
        assert np.all(g1 | ~np.isfinite(snr_col[1:])), site
        assert d_snr[g1].max() <= SNR_TOL_DB, (site, "column ratio differs from the record", float(d_snr[g1].max()))
        assert np.abs(snr[1:] - rec_snr).max() <= SNR_TOL_DB, (site, "re-run ratio differs from the record")
        assert abs(snr_col[0] - snr[0]) <= 1e-6, (site, "start")
        # columns on PyRAM's depth grid (padded with NaN to the longest)
        nz = max(len(c["col"]) for c in calls if c["model"] == "pyram")
        cols = np.full((steps + 1, nz), np.nan, np.float32)
        cps = np.full((steps + 1, nz), np.nan + 0j, np.complex128)
        for k, c in enumerate(calls):
            if c["model"] == "pyram":
                cols[k, : len(c["col"])] = c["col"]
                cps[k, : len(c["cp"])] = c["cp"]
        f = lambda key: np.array([c.get(key, np.nan) for c in calls], float)  # noqa: E731
        arrays[f"{site}__n_tl_grid"] = f("n_grid")
        arrays[f"{site}__z_max_solver_m"] = f("z_max_solver")
        hb = np.asarray(inner.ocean._bathy_interp(pos[:, :2]), float)      # the charted seabed under every position
        p = f"{site}__"
        arrays.update({p + "pl_col": cols, p + "cp_col": cps, p + "dz_m": f("dz"), p + "r_last_m": f("r_last"),
                       p + "total_range_m": f("total_range"), p + "seabed_at_r_last_m": f("h_last"), p + "seabed_at_vehicle_slice_m": f("h_end"),
                       p + "ssr_at_r_last": f("ssr_last"), p + "charted_seabed_m": hb, p + "pos_m": pos, p + "pl_at_receiver_db": pl_rx,
                       p + "pl_column_cp_db": pl_cp, p + "pl_column_db_linear_db": pl_db, p + "snr_rerun_db": snr,
                       p + "snr_record_db": rec_snr, p + "pyram_ok": good, p + "src_m": np.asarray(src)})
        meta["sites"][site] = {
            "episode": ep, "seed": seed, "record": str(rec_file), "steps": steps, "captured": ok, "reason": reason,
            "truth_date": draw["truth_date"], "profile_draw": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in draw.items()},
            "source_m": src, "start_m": start, "frequency_hz": float(inner.source.frequency), "source_level_db": sl_db, "noise_level_db": nl_db,
            "detection_threshold_db": float(cfg.platform.sensor.threshold_db), "slice_resolution_m": float(cfg.propagation.slice_resolution_m),
            "pyram": cfg.propagation.pyram.model_dump(), "x_size": float(inner.ocean.x_size), "y_size": float(inner.ocean.y_size),
            "compute_s": time.time() - t0, "steps_without_pyram": int((~good).sum()),
            "dz_values_m": sorted({round(float(v), 6) for v in f("dz")[good]}),
            "check": {"track_max_abs_m": dpos, "pl_column_vs_used_max_abs_db": float(d_pl.max()),
                      "snr_column_vs_record_max_abs_db": float(d_snr[g1].max()), "snr_rerun_vs_record_max_abs_db": float(np.abs(snr[1:] - rec_snr).max()),
                      "db_linear_read_vs_used_max_abs_db": float(np.nanmax(np.abs(pl_db - pl_rx))),
                      "db_linear_read_vs_used_median_abs_db": float(np.nanmedian(np.abs(pl_db - pl_rx))),
                      "slice_end_seabed_vs_charted_max_abs_m": float(np.nanmax(np.abs(f("h_end") - hb))),
                      "seabed_at_r_last_vs_charted_max_abs_m": float(np.nanmax(np.abs(f("h_last") - hb)))}}
        c = meta["sites"][site]["check"]
        print(f"{site} ep {ep}: {steps} steps ({'capture' if ok else reason or 'limit'}), {time.time() - t0:.1f} s; track {c['track_max_abs_m']:.3f} m, "
              f"column vs loss used {c['pl_column_vs_used_max_abs_db']:.2e} dB, ratio vs record {c['snr_column_vs_record_max_abs_db']:.4f} dB "
              f"(tolerance {SNR_TOL_DB:.4f}); dB-linear read: max {c['db_linear_read_vs_used_max_abs_db']:.3f}, median "
              f"{c['db_linear_read_vs_used_median_abs_db']:.4f} dB; depth steps {meta['sites'][site]['dz_values_m']} m; "
              f"steps without PyRAM {meta['sites'][site]['steps_without_pyram']}", flush=True)
    if a.probe:
        return 0
    CACHE.parent.mkdir(exist_ok=True)
    tmp = CACHE.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, CACHE)
    print("wrote", CACHE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
