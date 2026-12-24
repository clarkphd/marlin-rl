#!/usr/bin/env python
"""Seabed and solver-grid checks of a trained policy on the held-out benchmark (21 Nov 2026).

Same environment, sites, episodes and seeds as benchmark_cur5.py and benchmark_cur5_mismatch.py (both unchanged), so
every episode meets the same water, estimate, start and source as the stored nominal record of the policy
(output/benchmark_cur5_mismatch/<label>__nominal.json), and the runs are compared episode by episode. The policy and
what it observes are unchanged; only the acoustics of the environment change:

  --sediment-set NAME   the half-space values of the four sediment classes on the shelf (HFEVA categories 3 gravel,
                        9 sand, 18 silt, 23 clay) replaced in memory, in every worker process before its environment is
                        built, by a parameter set of paper_sediment_sensitivity.py:
                          handbook         no replacement (must reproduce the nominal record: --check-equal)
                          shelf_table      Kuperman (1996), Table 1, all four classes; cells without data take the clay row
                          sand_field_both  sand ratio 1.061 (Zhou et al. 2009) and the field attenuation at 50 Hz
                        Each worker reads the table back after the replacement and reads the class values off the seabed
                        grids of the environment it built; both are asserted and stored in the record header.
  --dz-m DZ --dr-m DR   the depth and range steps of the parabolic-equation solver (m) for every slice, in place of the
                        configured ones (cur5_s4a.json: 12.5 m by 200 m, and 6.25 m by 100 m where the whole slice is
                        shallower than 600 m). Every solve is checked against the requested steps.
  (neither)             the environment as configured, through this code path (tag "standard")

No simulator file is changed; the replacement lives in the worker processes of this script only.

Usage
  python benchmark_cur5_physics.py --model M.zip --label cur5_s3_seed45_final --sediment-set shelf_table --workers 6
  python benchmark_cur5_physics.py --model M.zip --label cur5_s3_seed45_final --dz-m 1.5625 --dr-m 25 \
      --sites celtic_sea,nw_australia --episodes 50 --workers 6
  python benchmark_cur5_physics.py --model M.zip --label L --sediment-set handbook --episodes 4 --workers 1 --check-equal
  python benchmark_cur5_physics.py --model M.zip --label L --sediment-set shelf_table --build-only --workers 1 --out DIR
Other options: --sites, --episodes N (episodes 0..N-1 of each site), --episode-ids (tests), --chunk, --out, --reference
(the record to pair with), --check-equal (exit 2 unless every outcome equals the reference), --build-only (build the
environments, read back table and seabed, run no episode).
Output (resumable, written after every chunk)
  output/benchmark_cur5_seabed/<label>__<set>.json            (--sediment-set; default sites: the six shelf sites)
  output/benchmark_cur5_grid/<label>__dz<DZ>_dr<DR>.json      (--dz-m/--dr-m; default sites: Celtic Sea, North-west Australia)
  output/benchmark_cur5_grid/<label>__standard.json           (neither)
Per episode: site, episode, seed, success, reason, steps, start_m, source_m, start_range_m, profile_draw,
first_detection_step, n_detected (steps above 10 dB), elapsed_s, pos4 (every fourth position, m), snr (every step, dB),
n_solves, n_fallback (solves that fell back to spherical spreading), solve_s, grid_m (the [depth step, range step]
pairs of the solves of the episode).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import benchmark_cur5 as B

HERE = Path(__file__).resolve().parent
REPO, SITES, SEED_BASE, MAX_STEPS = B.REPO, B.SITES, B.SEED_BASE, B.MAX_STEPS
OUT_SEABED = HERE / "output" / "benchmark_cur5_seabed"
OUT_GRID = HERE / "output" / "benchmark_cur5_grid"
MM = HERE / "output" / "benchmark_cur5_mismatch"
SHELF_SITES = ["grand_banks", "celtic_sea", "nw_australia", "north_sea", "persian_gulf", "yellow_sea"]
GRID_SITES = ["celtic_sea", "nw_australia"]
CODE = {"gravel": 3, "sand": 9, "silt": 18, "clay": 23}        # HFEVA categories of the four classes
SETS = ("handbook", "shelf_table", "sand_field_both")
EQUAL_KEYS = ("steps", "success", "reason", "first_detection_step", "n_detected")
PAIR_KEYS = ("seed", "start_m", "source_m", "profile_draw")

_PATCHED: str | None = None                                     # the set in force in this process


def sediment_sets() -> dict:
    """The handbook values and the parameter sets, as defined by paper_sediment_sensitivity.py and stored by it."""
    env = dict(os.environ)
    import paper_sediment_sensitivity as PS                     # constants only; its main() is not run
    for k in set(os.environ) - set(env):                        # it sets thread limits at import: not for this benchmark
        del os.environ[k]
    assert PS.CODE == CODE
    stored = json.loads(PS.OUT_JSON.read_text())
    closed = json.loads(PS.CLOSED.read_text())
    hb = {k: [float(x) for x in v] for k, v in stored["handbook"].items()}
    field_att = float(closed["attenuation_sand"]["zhou_db_per_wavelength_at_50hz"])
    sets = {"handbook": {},
            "shelf_table": {k: [float(x) for x in v] for k, v in PS.SHELF_TABLE.items()},
            "sand_field_both": {"sand": [float(PS.FIELD_RATIO), hb["sand"][1], field_att]}}
    for name, over in sets.items():                             # the sets that script ran and stored
        assert over == stored["cases"][name], (name, over, stored["cases"][name])
    return {"handbook": hb, "sets": sets}


def apply_sediment(name: str, over: dict, hb: dict) -> dict:
    """Swap the class rows in memory in this process (once) and return the values read back."""
    global _PATCHED
    import dataclasses

    import marlin.ocean.base  # noqa: F401  (these modules hold DEFAULT_SEDIMENT by name)
    import marlin.ocean.idealised  # noqa: F401
    import marlin.ocean.real  # noqa: F401
    import marlin.ocean.sediment as sed

    def tri(p) -> list[float]:
        return [float(p.ssr), float(p.density), float(p.attenuation)]

    holders = [m for n, m in sorted(sys.modules.items()) if n.startswith("marlin.ocean") and hasattr(m, "DEFAULT_SEDIMENT")]
    if _PATCHED is None:
        for k, c in CODE.items():
            assert tri(sed._SEDIMENT_TABLE[c - 1]) == hb[k], ("the table as loaded is not the handbook", k)
        assert all(tri(m.DEFAULT_SEDIMENT) == hb["clay"] for m in holders)
        for k, (ratio, density, att) in over.items():
            i = CODE[k] - 1
            sed._SEDIMENT_TABLE[i] = dataclasses.replace(sed._SEDIMENT_TABLE[i], ssr=ratio, density=density, attenuation=att)
        if "clay" in over:                                      # cells without data take the clay row
            d = dataclasses.replace(sed.DEFAULT_SEDIMENT, ssr=over["clay"][0], density=over["clay"][1], attenuation=over["clay"][2])
            for m in holders:
                m.DEFAULT_SEDIMENT = d
        _PATCHED = name
    assert _PATCHED == name, (_PATCHED, name)
    now = {**hb, **over}
    back = {k: tri(sed._SEDIMENT_TABLE[c - 1]) for k, c in CODE.items()}
    defaults = {m.__name__: tri(m.DEFAULT_SEDIMENT) for m in holders}
    assert back == {k: now[k] for k in CODE}, (name, back, now)
    assert all(v == now["clay"] for v in defaults.values()) and "marlin.ocean.real" in defaults, (name, defaults)
    return {"classes": back, "no_data_default": defaults}


def seabed_of(site_ocean) -> list[dict]:
    """The distinct (ratio, density, attenuation) values on the seabed grids of a built site, each matched to the table."""
    import marlin.ocean.sediment as sed
    import numpy as np

    tri = np.stack([np.asarray(site_ocean._ssr, float).ravel(), np.asarray(site_ocean._density, float).ravel(),
                    np.asarray(site_ocean._attenuation, float).ravel()], axis=1)
    uniq, counts = np.unique(tri, axis=0, return_counts=True)
    d = sed.DEFAULT_SEDIMENT
    rows = []
    for u, n in zip(uniq, counts):
        v = tuple(float(x) for x in u)
        cats = [i + 1 for i, r in enumerate(sed._SEDIMENT_TABLE) if (float(r.ssr), float(r.density), float(r.attenuation)) == v]
        is_default = v == (float(d.ssr), float(d.density), float(d.attenuation))
        assert cats or is_default, ("a seabed value that is not in the table in force", v)
        rows.append({"ratio": v[0], "density": v[1], "attenuation": v[2], "share_pct": 100.0 * int(n) / len(tri),
                     "categories": cats, "names": [sed._SEDIMENT_TABLE[c - 1].name for c in cats],
                     "equals_no_data_default": is_default})
    return rows


def run_chunk(job: dict) -> dict:
    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "src"))
    import gymnasium as gym
    import numpy as np
    import torch
    import marlin  # noqa: F401
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    site = job["site"]
    readback = apply_sediment(job["sediment_set"], job["sediment_over"], job["handbook"])     # before the environment
    cfg = B.site_config(site, "ch6")
    grid = job["grid_m"]
    if grid:
        py = cfg.propagation.pyram
        lam = float(py.grid_reference_speed_ms) / float(cfg.source.frequency_hz)
        new = py.model_copy(update={"dz_coeff": grid[0] / lam, "dr_coeff": grid[1] / lam,
                                    "shallow_dz_coeff": grid[0] / lam, "shallow_dr_coeff": grid[1] / lam})
        cfg = cfg.model_copy(update={"propagation": cfg.propagation.model_copy(update={"pyram": new})})
    env = gym.make("Marlin-v3", config=cfg, render_mode=None)
    inner = env.unwrapped
    assert len(inner.ocean._sites) == 1 and inner._cached_prop is None and type(inner.propagation).__name__ == "PyRAMModel"
    seabed = seabed_of(inner.ocean._sites[0])
    prop = inner.propagation
    lam = float(prop.grid_reference_speed_ms) / float(inner.source.frequency)
    configured = {"default_m": [prop.dz_coeff * lam, prop.dr_coeff * lam], "shallow_water_depth_m": prop.shallow_water_depth_m,
                  "shallow_m": [(prop.shallow_dz_coeff or prop.dz_coeff) * lam, (prop.shallow_dr_coeff or prop.dr_coeff) * lam]}
    if grid:
        assert configured["default_m"] == grid and configured["shallow_m"] == grid, (configured, grid)
    stats = {"n": 0, "fallback": 0, "solve_s": 0.0, "grids": set()}
    solve = prop.run

    def counted(*args, **kw):                                   # the solver call, unchanged, with its grid noted
        r = solve(*args, **kw)
        stats["n"] += 1
        stats["solve_s"] += float(getattr(r, "runtime_s", 0.0) or 0.0)
        if r.model_name != "pyram":
            stats["fallback"] += 1
        elif len(r.depths) > 1 and len(r.ranges) > 1:
            stats["grids"].add((round(float(r.depths[1] - r.depths[0]), 6), round(float(r.ranges[1] - r.ranges[0]), 6)))
        return r

    prop.run = counted
    model = PPO.load(job["model"], device="cpu")
    assert tuple(model.observation_space.shape) == tuple(env.observation_space.shape)
    s_idx = SITES.index(site)
    out = []
    for ep in job["episodes"]:
        t0 = time.time()
        stats.update(n=0, fallback=0, solve_s=0.0, grids=set())
        seed = SEED_BASE + 1000 * s_idx + ep
        obs, _ = env.reset(seed=seed)
        start = [float(v) for v in inner.platform.position[:3]]
        src = [float(v) for v in inner.source.position[:3]]
        draw = dict(inner.ocean._sites[0].last_draw)
        pos, snr = [start], []
        ok, reason, steps = False, "", 0
        while steps < MAX_STEPS:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(int(np.asarray(action).reshape(-1)[0]))
            steps += 1
            pos.append([float(v) for v in inner.platform.position[:3]])
            snr.append(float(info.get("snr", float("nan"))))
            if term or trunc:
                reason = info.get("reason", "")
                ok = reason == "reached_source"
                break
        det = np.flatnonzero(np.asarray(snr) > 10.0)
        grids = sorted(list(g) for g in stats["grids"])
        if grid:
            assert grids == [grid], (site, ep, grids, grid)     # every solve on the requested steps
        out.append({"site": site, "episode": ep, "seed": seed, "success": bool(ok), "reason": reason, "steps": steps,
                    "start_m": start, "source_m": src, "start_range_m": float(np.hypot(start[0] - src[0], start[1] - src[1])),
                    "profile_draw": draw, "first_detection_step": int(det[0]) + 1 if len(det) else None, "n_detected": int(len(det)),
                    "elapsed_s": time.time() - t0,
                    "pos4": [[round(v) for v in q] for q in pos[::4]], "snr": [round(v, 2) for v in snr],
                    "n_solves": stats["n"], "n_fallback": stats["fallback"], "solve_s": round(stats["solve_s"], 3), "grid_m": grids})
        print(f"{job['label']} {job['tag']} {site} ep {ep}: {'captured' if ok else reason or 'timeout'} in {steps} steps, "
              f"grid {grids}, {stats['fallback']} fallback solves, {time.time() - t0:.1f}s", flush=True)
    env.close()
    return {"site": site, "episodes": out, "sediment_readback": readback, "seabed": seabed, "grid_configured": configured, "pid": os.getpid()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--sediment-set", choices=SETS, default=None)
    ap.add_argument("--dz-m", type=float, default=None, help="solver depth step (m); needs --dr-m")
    ap.add_argument("--dr-m", type=float, default=None, help="solver range step (m); needs --dz-m")
    ap.add_argument("--sites", default=None, help="comma list (default: six shelf sites with --sediment-set, else Celtic Sea and North-west Australia)")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--episode-ids", default=None, help="comma list of episode numbers in place of 0..episodes-1 (tests)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--reference", default=None, help="record of the same policy to pair with (default: its nominal record)")
    ap.add_argument("--build-only", action="store_true", help="build the environment of every site, read back table and seabed, run no episode")
    ap.add_argument("--check-equal", action="store_true", help="exit 2 unless steps, success, reason and detections equal the reference")
    a = ap.parse_args()
    assert (a.dz_m is None) == (a.dr_m is None), "--dz-m and --dr-m go together"
    grid = [float(a.dz_m), float(a.dr_m)] if a.dz_m is not None else None
    assert not (grid and a.sediment_set not in (None, "handbook")) or a.out, "seabed set and grid together need --out"
    sed = sediment_sets()
    set_name = a.sediment_set or "handbook"
    over = sed["sets"][set_name]
    if grid:
        tag = f"dz{a.dz_m:g}_dr{a.dr_m:g}".replace(".", "p") + ("" if set_name == "handbook" else f"_{set_name}")
    else:
        tag = a.sediment_set or "standard"
    sites = a.sites.split(",") if a.sites else (SHELF_SITES if a.sediment_set and not grid else GRID_SITES)
    assert all(s in SITES for s in sites), sites
    episodes = [int(x) for x in a.episode_ids.split(",")] if a.episode_ids else list(range(a.episodes))
    out = Path(a.out) if a.out else (OUT_SEABED if a.sediment_set and not grid else OUT_GRID)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.label}__{tag}.json"
    model = str(Path(a.model).resolve())
    ref_path = Path(a.reference) if a.reference else MM / f"{a.label}__nominal.json"
    assert ref_path.exists(), f"no reference record {ref_path}"
    ref_all = json.loads(ref_path.read_text())
    assert ref_all["model"] == model and ref_all.get("condition", "nominal") == "nominal", (ref_all["model"], model)
    ref = {(r["site"], r["episode"]): r for r in ref_all["episodes"]}

    head = {"label": a.label, "model": model, "tag": tag, "observed": "ch6",
            "environment": "cur5_s4a.json stage 4 with held-out pools (_eval_tb, _ch6_volume_eval_my), as benchmark_cur5_mismatch.py "
                           "condition nominal; seabed class values and solver grid as stated here",
            "seed_base": SEED_BASE, "max_steps": MAX_STEPS,
            "sediment_set": set_name, "sediment_replaced": over, "sediment_handbook": sed["handbook"],
            "sediment_values_in_force": {**sed["handbook"], **over},
            "pe_grid_requested_m": grid, "reference_record": str(ref_path)}
    done, seabed, readback, configured = {}, {}, None, None
    if path.exists():
        old = json.loads(path.read_text())
        for k in ("label", "model", "tag", "sediment_set", "sediment_replaced", "pe_grid_requested_m"):
            assert old[k] == head[k], (f"{path} was written with another setting", k, old[k], head[k])
        seabed, readback, configured = old["seabed_by_site"], old["sediment_readback"], old["pe_grid_configured"]
        for r in old["episodes"]:
            done[(r["site"], r["episode"])] = r
    base = {"model": model, "label": a.label, "tag": tag, "sediment_set": set_name, "sediment_over": over,
            "handbook": sed["handbook"], "grid_m": grid}
    jobs = []
    for site in sites:
        todo = [e for e in episodes if (site, e) not in done]
        jobs += [{**base, "site": site, "episodes": todo[i: i + a.chunk]} for i in range(0, len(todo), a.chunk)]
    if a.build_only:
        jobs = [{**base, "site": site, "episodes": []} for site in sites]
    t0 = time.time()

    def pairing() -> dict:
        differ = []
        for k, r in done.items():
            q = ref[k]
            for f in PAIR_KEYS:                                 # the same episode: seed, start, source, water and estimate
                assert r[f] == q[f], ("not the episode of the reference record", k, f, r[f], q[f])
            if any(r[f] != q[f] for f in EQUAL_KEYS):
                differ.append([k[0], k[1], {f: [q[f], r[f]] for f in EQUAL_KEYS if r[f] != q[f]}])
        return {"episodes_paired": len(done), "same_seed_start_source_and_profile_draw": True,
                "episodes_with_another_outcome": len(differ), "outcome_keys": list(EQUAL_KEYS),
                "first_differences_reference_then_here": differ[:20]}

    def save():
        recs = sorted(done.values(), key=lambda r: (SITES.index(r["site"]), r["episode"]))
        used = {s: sorted({tuple(g) for r in recs if r["site"] == s for g in r["grid_m"]}) for s in SITES if any(r["site"] == s for r in recs)}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({**head, "sediment_readback": readback, "seabed_by_site": seabed, "pe_grid_configured": configured,
                                   "pe_grid_used_m_by_site": used, "pairing": pairing(),
                                   "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "episodes": recs}))
        tmp.replace(path)

    if jobs:
        with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
            for res in pool.imap_unordered(run_chunk, jobs):
                # every worker read back the same table, and every build of a site the same seabed
                assert readback in (None, res["sediment_readback"]), (readback, res["sediment_readback"])
                readback = res["sediment_readback"]
                assert seabed.get(res["site"]) in (None, res["seabed"]), (res["site"], seabed.get(res["site"]), res["seabed"])
                seabed[res["site"]] = res["seabed"]
                assert configured in (None, res["grid_configured"]), (configured, res["grid_configured"])
                configured = res["grid_configured"]
                for r in res["episodes"]:
                    done[(r["site"], r["episode"])] = r
                save()
    save()
    pr = pairing()
    n, k = len(done), sum(r["success"] for r in done.values())
    print(f"{a.label} {tag}: {k}/{n} captured ({sum(ref[key]['success'] for key in done)} in the reference record), "
          f"{pr['episodes_with_another_outcome']} episodes with another outcome, {time.time() - t0:.0f}s, wrote {path}")
    if a.check_equal and pr["episodes_with_another_outcome"]:
        print("CHECK FAILED: not the reference record:", json.dumps(pr["first_differences_reference_then_here"]))
        return 2
    if a.check_equal:
        print(f"CHECK PASSED: {n} episodes reproduce the reference record ({', '.join(EQUAL_KEYS)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
