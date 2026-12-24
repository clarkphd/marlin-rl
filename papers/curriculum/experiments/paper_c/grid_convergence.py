"""Solver grid convergence at the shelf and shallow sites (10 Nov 2026): the single-site Stage 1 field, solved on
the training grid (dz 0.125, dr 2 wavelengths) and finer ones; differences against the finest, and solve times."""
import paths  # noqa: E402  (every location; see paths.py)
import json, sys, time
from copy import deepcopy
from pathlib import Path
REPO = paths.SIM
sys.path.insert(0, str(REPO / "src"))
import os; os.chdir(REPO)
import numpy as np, gymnasium as gym, marlin  # noqa
from marlin.config.loader import _deep_merge, load_config
from marlin.config.schema import MarlinConfig
from marlin.acoustics.pyram import PyRAMModel
from marlin.acoustics.cached import _Field

# decoupled: depth step, range step, absorbing-layer width (wavelengths); last = reference
GRIDS = [(0.125, 2.0, 20), (0.0625, 1.0, 20), (0.015625, 2.0, 20), (0.015625, 1.0, 20), (0.015625, 0.5, 20), (0.015625, 0.25, 20),
         (0.015625, 0.25, 10), (0.015625, 0.25, 5), (0.015625, 1.0, 10), (0.015625, 1.0, 5), (0.03125, 0.5, 20), (0.03125, 1.0, 10), (0.00390625, 0.0625, 20)]
base = load_config(REPO / "experiments/paper_b/env_config_prog_v2.json").model_dump()
out = {}
for site in sys.argv[1:]:
    stx = [q for q in json.loads((REPO / f"experiments/paper_b/configs/cur5_s1x_{site}.json").read_text())["curriculum"]["stages"] if q["name"].startswith("S1")][0]
    cfg = MarlinConfig(**_deep_merge(deepcopy(base), deepcopy(stx["env_overrides"])))
    env = gym.make("Marlin-v3", config=cfg, render_mode=None); raw = env.unwrapped
    env.reset(seed=7_000_000)
    cp = raw._cached_prop; oc = raw.ocean
    sx, sy = raw.source.xy; zs = raw.source.depth
    water = float(oc.get_bathymetry_at(sx, sy))
    corner = max([(0, 0), (oc.x_size, 0), (0, oc.y_size), (oc.x_size, oc.y_size)], key=lambda c: (c[0]-sx)**2 + (c[1]-sy)**2)
    fields = []
    for dzc, drc, ly in GRIDS:
        sl = oc.get_slice((sx, sy), corner, resolution=cp._resolution, source_depth=zs, receiver_depth=10.0)
        sl = cp._range_independent_slice(sl)
        t = time.perf_counter()
        res = PyRAMModel(dr_coeff=drc, dz_coeff=dzc, lyrw=ly).run(sl, raw.source.frequency, zs, 10.0)
        dt = time.perf_counter() - t
        fields.append((_Field(res), dt, res.model_name, len(res.depths), len(res.ranges)))
    ref = fields[-1][0]
    rr = np.arange(500.0, min(ref.ranges[-1], 60000.0), 250.0)
    zz = [water * f for f in (0.1, 0.25, 0.5, 0.75, 0.9)]
    sl_nl = raw.source.source_level - cfg.noise.level_db
    print(f"\n{site}: water {water:.0f} m, source depth {zs:.0f} m, frequency {raw.source.frequency} Hz, SL-NL {sl_nl:.0f} dB, range to {ref.ranges[-1]/1000:.0f} km")
    rows = []
    for (f, dt, name, nz, nr), (dzc, drc, ly) in zip(fields, GRIDS):
        A = np.array([[f.lookup(r, z) for r in rr] for z in zz]); B = np.array([[ref.lookup(r, z) for r in rr] for z in zz])
        d = A - B
        det_a = (sl_nl - A) >= 10.0; det_b = (sl_nl - B) >= 10.0
        near = rr <= 10000
        row = dict(dz_m=dzc*100, dr_m=drc*100, lyrw=ly, solve_s=round(dt, 2), model=name, nz=nz, nr=nr, rms_db=float(np.sqrt((d**2).mean())),
                   rms_db_10km=float(np.sqrt((d[:, near]**2).mean())), max_db=float(np.abs(d).max()),
                   detect_disagree=float((det_a != det_b).mean()))
        rows.append(row); print("  ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if k not in ("model", "nz")}, flush=True)
    out[site] = dict(water_m=water, source_depth_m=zs, rows=rows)
Path(__file__).resolve().parent.joinpath("output", "conv_decoupled2.json").write_text(json.dumps(out, indent=1))
