#!/usr/bin/env python3
"""Propagation-loss fields for the side views of held-out benchmark episodes.

The benchmark records (output/benchmark_cur5/<label>__ch6.json) already hold the track of every episode. This script
rebuilds the environment of an episode from its seed (same water, source and start as in the record, asserted) and saves

  r, z, pl     the range-depth propagation-loss field from the source along the bearing through the start position,
               to the edge of the domain, computed as in the environment (parabolic equation on the slice of c_true)
  bathy        the seabed depth along that bearing
  <label>_pl   for each listed policy, the propagation loss at every position of its track, computed on the slice from
               the source to that position (the value the environment used at that step)
  <label>_col  the propagation loss over depth at every position of the track, from the same computation, on the depth
               grid col_z (NaN below the seabed <label>_seabed): the field along the track itself, exact on every bearing

The environment is range dependent, so the field differs by bearing: the drawn field is exact on the start bearing only,
and <label>_pl against the field value at the same range and depth measures the difference along the track.

One process, no policy is run. Usage: python sideview_benchmark_fields.py [--out DIR] [--labels a,b] [--episodes site:ep,...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchmark_cur5 as B  # noqa: E402

DATA = HERE / "output" / "benchmark_cur5"
OUT = HERE / "output" / "benchmark_cur5_sideview"
SITES = ["atl3", "ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia", "north_sea", "yellow_sea", "persian_gulf"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--labels", default="cur5_s3_seed45,cur5_s4a_seed45")
    ap.add_argument("--episodes", default="atl3:57,celtic_sea:84,north_sea:82")   # the episodes of cur5_behaviour
    a = ap.parse_args()
    labels = a.labels.split(",")
    recs = {k: {(e["site"], e["episode"]): e for e in json.loads((DATA / f"{k}__ch6.json").read_text())["episodes"]} for k in labels}
    os.chdir(B.REPO)
    sys.path.insert(0, str(B.REPO / "src"))
    import gymnasium as gym
    import marlin  # noqa: F401

    a.out.mkdir(parents=True, exist_ok=True)
    for item in a.episodes.split(","):
        site, ep = item.split(":")
        ep = int(ep)
        dest = a.out / f"{site}_{ep}.npz"
        if dest.exists():
            print("have", dest.name)
            continue
        cfg = B.site_config(site, "ch6")
        env = gym.make("Marlin-v3", config=cfg, render_mode=None)
        inner = env.unwrapped
        ref = recs[labels[0]][(site, ep)]
        env.reset(seed=ref["seed"])
        src = np.array(inner.source.position[:3], dtype=float)
        start = np.array(inner.platform.position[:3], dtype=float)
        assert np.allclose(src, ref["source_m"], atol=0.2) and np.allclose(start, ref["start_m"], atol=0.2), (src, ref["source_m"])
        assert inner.ocean._sites[0].last_draw["true_index"] == ref["profile_draw"]["true_index"]
        ocean, prop, f = inner.ocean, inner.propagation, inner.source.frequency
        res = cfg.propagation.slice_resolution_m
        u = (start[:2] - src[:2]) / np.hypot(*(start[:2] - src[:2]))
        lim = [((ocean.x_size if u[i] > 0 else 0.0) - src[i]) / u[i] for i in (0, 1) if abs(u[i]) > 1e-9]
        end = src[:2] + (min(lim) - 1.0) * u
        sl = ocean.get_slice((src[0], src[1]), (end[0], end[1]), resolution=res, source_depth=src[2], receiver_depth=start[2])
        bathy = np.asarray(sl.bathymetry, dtype=float).copy()
        slr = np.asarray(sl.ranges, dtype=float).copy()
        r0 = prop.run(sl, f, src[2], start[2])
        out = {"r": np.asarray(r0.ranges, dtype=np.float32), "z": np.asarray(r0.depths, dtype=np.float32),
               "pl": np.asarray(r0.pl_grid, dtype=np.float32), "bathy_r": slr.astype(np.float32), "bathy": bathy.astype(np.float32),
               "src": src, "start": start, "seed": ref["seed"], "x_size": ocean.x_size, "y_size": ocean.y_size}
        for k in labels:
            e = recs[k][(site, ep)]
            assert e["seed"] == ref["seed"] and np.allclose(e["source_m"], ref["source_m"], atol=0.2)
            pos = np.asarray(e["pos"], dtype=float)
            pl = np.full(len(pos), np.nan)
            seabed = np.full(len(pos), np.nan)
            col_z = np.linspace(0.0, float(getattr(ocean, "_bathy_2d", bathy).max()), 240)
            col = np.full((len(pos), col_z.size), np.nan)
            for i, p in enumerate(pos):
                s = ocean.get_slice((src[0], src[1]), (p[0], p[1]), resolution=res, source_depth=src[2], receiver_depth=p[2])
                seabed[i] = float(s.bathymetry[-1])
                res_i = prop.run(s, f, src[2], p[2])
                pl[i] = res_i.pl_at_receiver
                zc = np.asarray(res_i.depths, dtype=float)
                col[i] = np.interp(col_z, zc, np.asarray(res_i.pl_grid, dtype=float)[-1], left=np.nan, right=np.nan)
                col[i, col_z < zc[0]] = np.interp(zc[0], zc, np.asarray(res_i.pl_grid, dtype=float)[-1])
                col[i, col_z > seabed[i]] = np.nan
            out[f"{k}_pl"], out[f"{k}_seabed"] = pl, seabed
            out[f"{k}_col"], out["col_z"] = col.astype(np.float32), col_z.astype(np.float32)
            out[f"{k}_pos"], out[f"{k}_snr"], out[f"{k}_ok"] = pos, np.asarray(e["snr"], dtype=float), bool(e["success"])
            print(f"{site} ep {ep} {k}: {len(pos)} positions, {'captured' if e['success'] else 'no capture'}", flush=True)
        env.close()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **out)
        os.replace(tmp, dest)
        print("wrote", dest, out["pl"].shape, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
