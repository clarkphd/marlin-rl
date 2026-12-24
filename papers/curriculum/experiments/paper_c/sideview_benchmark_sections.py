#!/usr/bin/env python3
"""Propagation-loss sections for the three-dimensional views of held-out benchmark episodes.

For each episode the environment is rebuilt from the episode seed (water, source and start asserted against the benchmark
record) and the parabolic equation is computed, as in the environment, on the four vertical sections from the source to
the north, south, east and west edges of the domain. The benchmark environment is range dependent: each section is the
field on that bearing, with the seabed along it. Writes output/benchmark_cur5_sideview/<site>_<episode>_sections.npz
(per direction d in n, s, e, w: d_r, d_pl on the common depth grid z, d_bathy_r, d_bathy). One process, no policy is run.

Usage: python sideview_benchmark_sections.py [--episodes site:ep,...] [--label cur5_s3_seed45]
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="cur5_s3_seed45", help="a benchmark record that holds the episodes (seed, source, start)")
    ap.add_argument("--episodes", default="atl3:57,celtic_sea:84,north_sea:82")
    a = ap.parse_args()
    recs = {(e["site"], e["episode"]): e for e in json.loads((DATA / f"{a.label}__ch6.json").read_text())["episodes"]}
    os.chdir(B.REPO)
    sys.path.insert(0, str(B.REPO / "src"))
    import gymnasium as gym
    import marlin  # noqa: F401

    for item in a.episodes.split(","):
        site, ep = item.split(":")
        ep = int(ep)
        dest = OUT / f"{site}_{ep}_sections.npz"
        if dest.exists():
            print("have", dest.name)
            continue
        cfg = B.site_config(site, "ch6")
        env = gym.make("Marlin-v3", config=cfg, render_mode=None)
        inner = env.unwrapped
        ref = recs[(site, ep)]
        env.reset(seed=ref["seed"])
        src = np.array(inner.source.position[:3], dtype=float)
        assert np.allclose(src, ref["source_m"], atol=0.2), (src, ref["source_m"])
        assert inner.ocean._sites[0].last_draw["true_index"] == ref["profile_draw"]["true_index"]
        ocean, prop, f = inner.ocean, inner.propagation, inner.source.frequency
        res = cfg.propagation.slice_resolution_m
        ends = {"n": (src[0], ocean.y_size - 1.0), "s": (src[0], 1.0), "e": (ocean.x_size - 1.0, src[1]), "w": (1.0, src[1])}
        runs = {}
        for k, end in ends.items():
            sl = ocean.get_slice((src[0], src[1]), end, resolution=res, source_depth=src[2], receiver_depth=src[2])
            br, bz = np.asarray(sl.ranges, dtype=float).copy(), np.asarray(sl.bathymetry, dtype=float).copy()
            runs[k] = (prop.run(sl, f, src[2], src[2]), br, bz)
            print(f"{site} ep {ep} section {k}: {runs[k][0].pl_grid.shape}", flush=True)
        z = np.linspace(0.0, max(float(v[2].max()) for v in runs.values()), 300)
        out = {"z": z.astype(np.float32), "src": src, "seed": ref["seed"], "x_size": ocean.x_size, "y_size": ocean.y_size}
        for k, (r, br, bz) in runs.items():
            zc, g = np.asarray(r.depths, dtype=float), np.asarray(r.pl_grid, dtype=float)
            # the computational grid stops short of the surface and of the seabed: the nearest row is held to each
            pl = np.stack([np.interp(z, zc, row) for row in g])
            out[f"{k}_r"], out[f"{k}_pl"] = np.asarray(r.ranges, dtype=np.float32), pl.astype(np.float32)
            out[f"{k}_bathy_r"], out[f"{k}_bathy"] = br.astype(np.float32), bz.astype(np.float32)
        env.close()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **out)
        os.replace(tmp, dest)
        print("wrote", dest, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
