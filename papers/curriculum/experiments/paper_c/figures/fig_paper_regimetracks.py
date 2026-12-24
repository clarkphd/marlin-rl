#!/usr/bin/env python
"""Fig. "regimetracks" of Paper C (main_proposal.tex, Section VII-C): the final multi-site Stage 3 policy of seed 45 on
two matched episodes, ATL3 (deep water, top row) and the North Sea (shallow sea, bottom row).

* The spiral and correlated-random-walk maps are removed. The figure is 2 x 2: per row the plan view of the policy
track (left) and the propagation loss section along the track (right). Labels in reading order: fig:regimetracks_a
(ATL3 track), _b (ATL3 section), _c (North Sea track), _d (North Sea section). Earlier labels: _a -> _a, _e -> _b,
_d -> _c, _h -> _d; _i and _l are gone (as are the Grand Banks and Celtic Sea rows _b, _c, _f, _g, _j, _k, dropped
from the manuscript before this revision).
* Curated, matched episodes. Both rows start at the same position and have the source at the same position in plan
view. Both domains are 44 km by 44 km (asserted), so the positions are the same in kilometres, relative to the
domain and relative to its centre.

Episodes (rule and record)
  North Sea  benchmark episode 71 (seed 20 256 071), unchanged from the earlier figure: the median outcome of the site
             under this policy is no capture (record output/benchmark_cur5_mismatch/cur5_s3_seed45_final__nominal.json);
             of the episodes without capture, the one whose areas newly within 3 km of the track between 56 h and 96 h
             and after 96 h are nearest the medians of those episodes (choose_north_sea). Its start and source are kept.
  ATL3       the water of ATL3 episode 57 (seed 20 250 057: the date of the water and the generated profiles of the
             earlier track figures), with the start and the source moved to the horizontal positions of the North Sea
             episode. The policy file, the configuration (benchmark_cur5.site_config(site, "ch6")) and the deterministic
             policy (model.predict(deterministic=True)) are those of the benchmark.
  Depths follow the environment's own rule for these sites (MarlinEnv._random_start_depth with the configured fixed
  depths): the start at the configured depth or a quarter of the water depth where the water is shallower, the source at
  the configured depth or half the water depth. The two starts therefore differ in depth only (see the macros).
  Why the North Sea positions (6 Dec 2026, both tried): with the positions of ATL3 episode 57, the North Sea run detected
  the source from step 53 and ended in capture after 43 h. The site record has 49 captures in 100 and detections in 25
  episodes of 100, so that run is not the typical North Sea outcome. With the North Sea positions, ATL3 still ends in
  capture (ATL3: 100 captures in 100), and both rows show the typical outcome of the site.

How the positions are imposed (compute)
  MarlinEnv._maybe_randomise_positions of the environment instance is wrapped: the original runs first, so the random
  draws of the episode seed are consumed exactly as in the benchmark, then the source and the platform are reset to the
  matched positions. The source is static and both depths are fixed in the configuration (asserted), so no other random
  draw changes. Check (asserted): the same wrapper with the stored positions of an episode repeats its stored track at
  every position (ATL3 57 against output/benchmark_cur5_sideview/tracks_cur5_s3_seed45_final.json; the North Sea run is
  itself episode 71 and is checked against output/paper_regimetracks_tracks.json).

Sections (compute, as ../regimetracks_sections.py does for the stored episodes)
  At every call of the environment's propagation (MarlinEnv._run_propagation -> ocean.get_slice from the source to the
  vehicle -> PyRAMModel.run -> pyram.PyRAM.run) the solver's own field at the last range over its whole depth grid is
  kept (u f3 after run()). Column k of a section is the loss over the water column at the horizontal position of the
  vehicle at step k. Checks (asserted): the complex pressure of the column at the vehicle depth gives the loss the
  environment used (1e-6 dB), and the sonar equation on it gives the signal-to-noise ratio the environment returned on
  that step (1e-6 dB).

Plot
  Map: the domain seen from above, the policy track, start, source and the 3 km success radius. Section: the colour scale
  of Fig. 1 (style.PL_CMAP, PL_VMIN, PL_VMAX), one plain seabed fill at the last range of each computation, the depth of
  the policy track edged in white, a white dot at the end of every step with a detection (ratio above 10 dB). Each
  computed depth fills its cell; the cell that straddles the seabed takes the value of the depth above it. The key holds
  the track symbols and the colour bar with the 90 dB loss of the detection threshold marked.

Run
  compute  MallocLargeCache=0 nice -n 10 <marlin3_env>/bin/python fig_paper_regimetracks.py --compute
           writes output/paper_regimetracks_fields.npz and output/paper_regimetracks_tracks.json
  plot     python fig_paper_regimetracks.py
           writes figures/generated/paper_regimetracks.{pdf,png}, the maps paper_regimetracks_{a,b,c,d}, the sections
           paper_regimetracks_{e,f,g,h}, the key paper_regimetracks_legend, paper_regimetracks_panels.tex,
           paper_regimetracks_numbers.json, paper_regimetracks_sections.json and numbers_paper_figregimetracks.tex
           (prefix \\prt) in the manuscript folder.
  sections MallocLargeCache=0 nice -n 10 <marlin3_env>/bin/python ../regimetracks_sections.py   (before plot; under 1 min)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (every location; see paths.py)
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER_C = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PAPER_C))

NAME = "paper_regimetracks"
TRACKS_OLD = PAPER_C / "output" / "benchmark_cur5_sideview" / "tracks_cur5_s3_seed45_final.json"   # ATL3 57, full track
TRACKS_NEW = PAPER_C / "output" / f"{NAME}_tracks.json"                                          # North Sea 71, full track
RECORD = PAPER_C / "output" / "benchmark_cur5_mismatch" / "cur5_s3_seed45_final__nominal.json"    # 100 episodes per site
MODEL = PAPER_C / "output" / "benchmark_cur5_mismatch" / "models" / "cur5_s3_seed45_final.zip"
SPIRAL = PAPER_C / "output" / "benchmark_cur5" / "spiral__ch6.json"
WALK = PAPER_C / "output" / "benchmark_cur5" / "crw__ch6.json"      # correlated random walk, every position
MATCHED = PAPER_C / "output" / f"{NAME}_matched.json"         # the two matched tracks, in the benchmark record format
SECTIONS = PAPER_C / "cache" / "regimetracks_matched.npz"     # the two matched episodes with the loss column of every step
MANUSCRIPT = paths.PAPER
MACROS = MANUSCRIPT / "numbers_paper_figregimetracks.tex"
LABEL = "cur5_s3_seed45_final"
POLICY_SEED = 45                                              # the seed in LABEL (asserted)

SITES = [("atl3", "ATL3"), ("north_sea", "North Sea")]
EPISODE = {"atl3": 57, "north_sea": 71}     # the water of each row: the episode seed of the benchmark
POSITIONS_FROM = "north_sea"                # the start and source of this site's episode are used in both rows
LIMIT = 865                                 # steps of the 120 h episode (benchmark_cur5.MAX_STEPS)
STEP_S = 500.0                              # seconds per step (env_config_prog_v2.json time_step_s)
STEP_H = STEP_S / 3600.0
BAT_STEP = 692                              # the battery input first changes at this step (benchmark_cur5_mismatch.py, HOLD)
K96 = BAT_STEP - 1                          # the last position before 96 h (step 691 ends at 95.97 h)
K56 = 400                                   # 55.6 h, the "56 h" of the coverage numbers of the manuscript (paper_sites.py)
RADIUS_M = 3000.0                           # capture radius (termination.min_range_m)
GRID_M = 500.0                              # cell of the coverage grid (paper_sites.GRID_M)
RETRACE_M = 1000.0                          # a position "repeats the earlier track" within this distance of it
DETECT_DB = 10.0                            # detection threshold of the signal-to-noise ratio
NEAR_BED_M = 10.0                           # a step is "near the seabed" within this distance of the minimum altitude
DOMAIN_M = 44000.0                          # both domains: 44 km by 44 km (asserted against the environment)
SNR_TOL_DB = 1e-6                           # ratio from the kept column against the ratio the environment returned
# 1 Dec 2026: the figure is designed at the printed size, every text 8 pt
TICK_PT = 8.0


# ── records ───────────────────────────────────────────────────────────────────────────────────────────────────────

def load(path: Path) -> dict:
    return {(r["site"], r["episode"]): r for r in json.loads(Path(path).read_text())["episodes"]}


def track4(r: dict) -> np.ndarray:
    """Positions at every step from a record that stores every fourth one (linear between; paper_sites.track)."""
    p4 = np.asarray(r["pos4"], float)
    n = 4 * (len(p4) - 1)
    t = np.arange(n + 1) / 4.0
    return np.column_stack([np.interp(t, np.arange(len(p4)), p4[:, k]) for k in range(3)])


def cover_curve(tr: np.ndarray, xs: float, ys: float, every: int = 1) -> np.ndarray:
    """Share of the domain (%) within the capture radius of the track up to each step (paper_sites.first_seen)."""
    gx = (np.arange(int(round(xs / GRID_M))) + 0.5) * GRID_M
    gy = (np.arange(int(round(ys / GRID_M))) + 0.5) * GRID_M
    X, Y = (a.ravel().astype(np.float32) for a in np.meshgrid(gx, gy, indexing="ij"))
    idx = np.arange(0, len(tr), every)
    hit = (X[:, None] - tr[idx, 0][None, :].astype(np.float32)) ** 2 + (Y[:, None] - tr[idx, 1][None, :].astype(np.float32)) ** 2 <= RADIUS_M ** 2
    first = np.where(hit.any(axis=1), idx[hit.argmax(axis=1)], 10 ** 6)
    n = len(tr) - 1
    return np.cumsum(np.bincount(first[first <= n], minlength=n + 1)) / len(X) * 100.0


def site_record(rec: dict, site: str) -> dict:
    """The 100 benchmark episodes of a site under this policy: captures, median time, episodes with a detection."""
    rs = [rec[(site, i)] for i in range(100)]
    steps = np.array([r["steps"] if r["success"] else LIMIT for r in rs])
    ok = np.array([bool(r["success"]) for r in rs])
    return {"captured_of_100": int(ok.sum()), "median_steps": float(np.median(steps)), "median_hours": float(np.median(steps)) * STEP_H,
            "episodes_with_detection_of_100": int(sum(int(r["n_detected"]) > 0 for r in rs)),
            "captured_after_96h": int((ok & (steps >= BAT_STEP)).sum())}


def choose_north_sea(rec: dict) -> dict:
    """The North Sea episode by the rule of the module text (unchanged since 20 Nov 2026), with the numbers behind it."""
    site = "north_sea"
    rs = [rec[(site, i)] for i in range(100)]
    ok = np.array([bool(r["success"]) for r in rs])
    info = site_record(rec, site)
    assert info["median_steps"] >= LIMIT, "the median North Sea episode ends in capture: the rule no longer applies"
    rows = []
    for i in np.flatnonzero(~ok):
        c = cover_curve(track4(rs[i]), DOMAIN_M, DOMAIN_M, every=2)
        rows.append((int(i), c[K96] - c[K56], c[-1] - c[K96]))
    a = np.array(rows, float)
    med, sd = np.median(a[:, 1:], axis=0), a[:, 1:].std(axis=0)
    dist = np.sqrt((((a[:, 1:] - med) / sd) ** 2).sum(axis=1))
    ep = int(a[np.lexsort((a[:, 0], dist))[0], 0])
    info.update({"episode": ep, "episodes_without_capture": int(len(a)), "median_new_area_56_96h_pct": float(med[0]),
                 "median_new_area_after_96h_pct": float(med[1]),
                 "rule": "no capture (the median outcome); new area in the two windows nearest the medians of the episodes without capture"})
    return info


# ── compute (the simulator) ───────────────────────────────────────────────────────────────────────────────────────

def compute() -> int:
    import hashlib
    import subprocess
    import time

    import benchmark_cur5 as B
    import regimetracks_sections as RS       # loss_at, loss_db_linear and the tolerances of the stored-episode sections

    assert f"seed{POLICY_SEED}" in LABEL and MODEL.name == f"{LABEL}.zip"
    rec = load(RECORD)
    ns = choose_north_sea(rec)
    assert ns["episode"] == EPISODE["north_sea"], ("the North Sea rule now picks another episode", ns["episode"])
    old, new = load(TRACKS_OLD), load(TRACKS_NEW)
    stored = {s: old.get((s, EPISODE[s])) or new[(s, EPISODE[s])] for s, _ in SITES}
    for s, _ in SITES:      # the stored full track repeats the 100-episode record (every fourth position)
        r4, f = rec[(s, EPISODE[s])], stored[s]
        assert f["seed"] == r4["seed"] and f["steps"] == r4["steps"] and f["success"] == r4["success"], s
        assert np.abs(np.asarray(f["pos"], float)[::4][: len(r4["pos4"])] - np.asarray(r4["pos4"], float)).max() <= 0.51, s
    ref = stored[POSITIONS_FROM]
    start_xy = [float(v) for v in ref["start_m"][:2]]
    src_xy = [float(v) for v in ref["source_m"][:2]]

    os.chdir(B.REPO)
    sys.path.insert(0, str(B.REPO / "src"))
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    import marlin  # noqa: F401
    from marlin.env import marlin_env as ME
    from marlin.noise.detection import compute_snr
    from pyram import PyRAM as PM

    torch.set_num_threads(1)
    raw = {}
    run0 = PM.PyRAM.run

    def run1(self, *a, **k):          # keep PyRAM's own output of the call and the solver itself (its last field)
        raw["r"] = run0(self, *a, **k)
        raw["self"] = self
        return raw["r"]

    PM.PyRAM.run = run1
    model = PPO.load(str(MODEL), device="cpu")

    def episode(site: str, start: list, src: list, keep: bool) -> dict:
        """One benchmark episode of the site (the seed of EPISODE[site]) with the start and source moved to (x, y)."""
        cfg = B.site_config(site, "ch6")
        assert cfg.platform.random_depth_m is not None and cfg.source.random_depth_m is not None, "a depth would be drawn"
        env = gym.make("Marlin-v3", config=cfg, render_mode=None)
        inner = env.unwrapped
        assert tuple(model.observation_space.shape) == tuple(env.observation_space.shape)
        assert float(inner.ocean.x_size) == float(inner.ocean.y_size) == DOMAIN_M, (site, inner.ocean.x_size, inner.ocean.y_size)
        orig = inner._maybe_randomise_positions

        def place():
            orig()                                    # the benchmark's own draws first: the random state stays the same
            assert float(inner.source.velocity) == 0.0, "a moving source draws a direction on reset"
            x, y = src
            inner.source.reset(np.array([x, y, inner._random_start_depth(x, y, cfg.source.random_depth_m, ME.SOURCE_SHALLOW_FRACTION)]))
            x, y = start
            inner.platform.reset(np.array([x, y, inner._random_start_depth(x, y, cfg.platform.random_depth_m, ME.PLATFORM_SHALLOW_FRACTION)]))

        inner._maybe_randomise_positions = place
        calls = []
        if keep:
            prun = inner.propagation.run

            def kept(sl, f, zs, zr):
                raw.clear()
                out = prun(sl, f, zs, zr)
                c = {"model": out.model_name, "pl_rx": float(out.pl_at_receiver), "zr": float(zr)}
                if out.model_name == "pyram":
                    r = raw["r"]
                    rr, zz = np.asarray(out.ranges, float), np.asarray(out.depths, float)
                    assert np.allclose(out.pl_grid, np.asarray(r["TL Grid"]).T) and np.allclose(rr, r["Ranges"])
                    sv = raw["self"]
                    assert abs(float(sv.r) - float(rr[-1])) < 1e-6, (sv.r, rr[-1])
                    cpf = (np.asarray(sv.u) * np.asarray(sv.f3))[1:].copy()     # the solver's column at the last range
                    colf = -20.0 * np.log10(np.abs(cpf) + 1e-20) + 10.0 * np.log10(float(rr[-1]) + 1e-20)
                    ng = len(zz)
                    assert np.allclose(cpf[:ng], np.asarray(r["CP Grid"])[:, -1], rtol=0, atol=1e-12)
                    assert np.allclose(colf[:ng], out.pl_grid[-1, :], rtol=0, atol=1e-9)
                    assert np.allclose(zz, float(zz[0]) * np.arange(1, len(zz) + 1))
                    c.update(col=colf, cp=cpf, r_last=float(rr[-1]), dz=float(zz[0]), total_range=float(sl.total_range),
                             h_last=float(np.interp(rr[-1], sl.ranges, sl.bathymetry)), h_end=float(sl.bathymetry[-1]),
                             ssr_last=float(np.asarray(sl.ssr)[np.argmin(np.abs(np.asarray(sl.ranges) - rr[-1]))]))
                calls.append(c)
                return out

            inner.propagation.run = kept
        t0 = time.time()
        seed = B.SEED_BASE + 1000 * B.SITES.index(site) + EPISODE[site]
        obs, info0 = env.reset(seed=seed)
        pos = [[float(v) for v in inner.platform.position[:3]]]
        src3 = [float(v) for v in inner.source.position[:3]]
        snr = [float(info0["snr"])]
        draw = dict(inner.ocean.last_draw)
        out = {"site": site, "episode": EPISODE[site], "seed": seed, "start_m": list(pos[0]), "source_m": src3, "profile_draw": draw,
               "source_level_db": float(inner.source.source_level), "noise_level_db": float(cfg.noise.level_db),
               "frequency_hz": float(inner.source.frequency), "detection_threshold_db": float(cfg.platform.sensor.threshold_db),
               "min_altitude_m": float(cfg.platform.min_altitude_m), "x_size": float(inner.ocean.x_size), "y_size": float(inner.ocean.y_size)}
        assert out["source_level_db"] == float(cfg.source.source_level_db)    # the noise level: checked through the ratio below
        steps, ok, reason = 0, False, ""
        while steps < B.MAX_STEPS:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(int(np.asarray(action).reshape(-1)[0]))
            steps += 1
            pos.append([float(v) for v in inner.platform.position[:3]])
            snr.append(float(info.get("snr", float("nan"))))
            if term or trunc:
                reason = info.get("reason", "")
                ok = reason == "reached_source"
                break
        out.update(steps=steps, success=bool(ok), reason=reason, pos=np.asarray(pos), snr=np.asarray(snr), calls=calls,
                   charted_seabed_m=np.asarray(inner.ocean._bathy_interp(np.asarray(pos)[:, :2]), float), compute_s=time.time() - t0)
        env.close()
        print(f"{site} (water of episode {EPISODE[site]}), start {np.round(pos[0], 1)}, source {np.round(src3, 1)}: {steps} steps, "
              f"{'capture' if ok else reason or 'limit'}, {out['compute_s']:.1f} s", flush=True)
        return out

    def same_as_stored(run: dict, e: dict) -> float:
        P = np.asarray(e["pos"], float)
        assert run["steps"] == e["steps"] and run["success"] == bool(e["success"]), (run["site"], run["steps"], e["steps"])
        assert run["profile_draw"]["truth_date"] == e["profile_draw"]["truth_date"]
        assert run["profile_draw"]["true_index"] == e["profile_draw"]["true_index"]
        dpos = float(np.abs(run["pos"] - P).max())
        assert dpos <= RS.POS_TOL_M, (run["site"], "the run does not repeat the stored track", dpos)
        rec_snr = np.asarray(e["snr"], float)
        assert np.abs(run["snr"][1:] - rec_snr).max() <= RS.SNR_TOL_DB, (run["site"], "ratio")
        return dpos

    commit = subprocess.run(["git", "-C", str(B.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["git", "-C", str(B.REPO), "diff", "HEAD", "--", "src"], capture_output=True, text=True).stdout
    meta = {"model": str(MODEL), "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(), "label": LABEL, "observed": "ch6",
            "max_steps": B.MAX_STEPS, "simulator": str(B.REPO), "simulator_commit": commit,
            "simulator_src_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(), "positions_from": POSITIONS_FROM,
            "positions_from_episode": EPISODE[POSITIONS_FROM], "start_xy_m": start_xy, "source_xy_m": src_xy,
            "north_sea_rule": ns, "atl3_record": site_record(rec, "atl3"), "sites": {}}
    arrays, records = {}, []
    for site, _ in SITES:
        e = stored[site]
        run = episode(site, start_xy, src_xy, keep=True)
        own = np.allclose(e["start_m"][:2], start_xy, atol=1e-9) and np.allclose(e["source_m"][:2], src_xy, atol=1e-9)
        if own:      # the matched positions are this episode's own: the run must be the stored episode
            ident = {"episode": EPISODE[site], "run": "the matched run itself", "track_max_abs_m": same_as_stored(run, e)}
        else:        # the wrapper with the episode's own positions must repeat its stored track
            chk = episode(site, e["start_m"][:2], e["source_m"][:2], keep=False)
            assert np.allclose(chk["start_m"], e["start_m"], atol=0.2) and np.allclose(chk["source_m"], e["source_m"], atol=0.2)
            ident = {"episode": EPISODE[site], "run": "a separate run with the stored positions", "track_max_abs_m": same_as_stored(chk, e)}
        assert np.allclose(run["start_m"][:2], start_xy, atol=1e-9) and np.allclose(run["source_m"][:2], src_xy, atol=1e-9)
        calls, pos, snr = run["calls"], run["pos"], run["snr"]
        steps = run["steps"]
        assert len(calls) == steps + 1, (len(calls), steps)
        good = np.array([c["model"] == "pyram" for c in calls])
        pl_rx = np.array([c["pl_rx"] for c in calls])
        assert np.allclose([c["zr"] for c in calls], pos[:, 2], atol=1e-9), (site, "receiver depth of the call is not the vehicle depth")
        pl_cp = np.array([RS.loss_at(c["cp"], c["dz"], c["r_last"], c["zr"]) if c["model"] == "pyram" else np.nan for c in calls])
        pl_db = np.array([RS.loss_db_linear(c["col"], c["dz"], c["zr"]) if c["model"] == "pyram" else np.nan for c in calls])
        d_pl = np.abs(pl_cp - pl_rx)[good]
        assert d_pl.max() <= RS.PL_TOL_DB, (site, "column at the vehicle depth differs from the loss used", float(d_pl.max()))
        snr_col = np.array([compute_snr(run["source_level_db"], run["noise_level_db"], v) for v in pl_cp])
        d_snr = np.abs(snr_col - snr)[good]
        assert d_snr.max() <= SNR_TOL_DB, (site, "column ratio differs from the ratio of the environment", float(d_snr.max()))
        nz = max(len(c["col"]) for c in calls if c["model"] == "pyram")
        cols = np.full((steps + 1, nz), np.nan, np.float32)
        for k, c in enumerate(calls):
            if c["model"] == "pyram":
                cols[k, : len(c["col"])] = c["col"]
        f = lambda key: np.array([c.get(key, np.nan) for c in calls], float)  # noqa: E731
        p = f"{site}__"
        arrays.update({p + "pl_col": cols, p + "dz_m": f("dz"), p + "r_last_m": f("r_last"), p + "total_range_m": f("total_range"),
                       p + "seabed_at_r_last_m": f("h_last"), p + "seabed_at_vehicle_slice_m": f("h_end"), p + "ssr_at_r_last": f("ssr_last"),
                       p + "charted_seabed_m": run["charted_seabed_m"], p + "pos_m": pos, p + "pl_at_receiver_db": pl_rx,
                       p + "pl_column_cp_db": pl_cp, p + "pl_column_db_linear_db": pl_db, p + "snr_db": snr, p + "pyram_ok": good,
                       p + "src_m": np.asarray(run["source_m"])})
        meta["sites"][site] = {
            "episode": EPISODE[site], "seed": run["seed"], "steps": steps, "captured": run["success"], "reason": run["reason"],
            "truth_date": run["profile_draw"]["truth_date"], "source_m": run["source_m"], "start_m": run["start_m"],
            "frequency_hz": run["frequency_hz"], "source_level_db": run["source_level_db"], "noise_level_db": run["noise_level_db"],
            "detection_threshold_db": run["detection_threshold_db"], "min_altitude_m": run["min_altitude_m"],
            "x_size": run["x_size"], "y_size": run["y_size"], "compute_s": run["compute_s"], "steps_without_pyram": int((~good).sum()),
            "dz_values_m": sorted({round(float(v), 6) for v in f("dz")[good]}),
            "check": {"identity": ident, "pl_column_vs_used_max_abs_db": float(d_pl.max()), "snr_column_vs_env_max_abs_db": float(d_snr.max()),
                      "db_linear_read_vs_used_max_abs_db": float(np.nanmax(np.abs(pl_db - pl_rx)))}}
        draw = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in run["profile_draw"].items()}
        det = np.flatnonzero(snr[1:] > DETECT_DB)
        records.append({"site": site, "episode": EPISODE[site], "seed": run["seed"], "success": run["success"], "reason": run["reason"],
                        "steps": steps, "start_m": run["start_m"], "source_m": run["source_m"],
                        "start_range_m": float(math.dist(run["start_m"][:2], run["source_m"][:2])), "profile_draw": draw,
                        "first_detection_step": int(det[0]) + 1 if len(det) else None, "n_detected": int(len(det)),
                        "x_size": run["x_size"], "y_size": run["y_size"],
                        "pos": [[round(v, 1) for v in q] for q in pos.tolist()], "snr": [round(v, 2) for v in snr[1:].tolist()]})
        c = meta["sites"][site]["check"]
        print(f"  {site}: identity check ({ident['run']}) {ident['track_max_abs_m']:.3f} m; column vs loss used {c['pl_column_vs_used_max_abs_db']:.1e} dB; "
              f"ratio vs environment {c['snr_column_vs_env_max_abs_db']:.1e} dB; depth steps {meta['sites'][site]['dz_values_m']} m", flush=True)
    SECTIONS.parent.mkdir(exist_ok=True)
    tmp = SECTIONS.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, SECTIONS)
    tmp = MATCHED.with_suffix(".tmp")
    tmp.write_text(json.dumps({"label": LABEL, "model": str(MODEL), "observed": "ch6",
                               "note": "matched episodes of Fig. regimetracks: the start and source of North Sea episode 71 in both rows; "
                                       "written by figures/fig_paper_regimetracks.py --compute", "episodes": records}))
    tmp.replace(MATCHED)
    print("wrote", SECTIONS, "and", MATCHED)
    return 0


# ── plot ──────────────────────────────────────────────────────────────────────────────────────────────────────────

C_MISSING = "#BDBDBD"                                           # a step or depth without a computed loss (neutral grey)
C_SEABED_PLAIN = "#3A322B"                                      # 26 Nov 2026: the seabed of the sections, one plain fill
SEC_BED_FRACTION = 0.08                                         # seabed band beneath the deepest seabed: share of the depth axis


def plot() -> int:
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch, Rectangle

    import style
    from style import INK, MARKER_SOURCE_PLOT, MARKER_START_PLOT, PATH_RED, PL_CMAP, PL_TICKS, PL_VMAX, PL_VMIN, TEXT_WIDTH_IN, apply_style, save, save_panels

    d = np.load(SECTIONS)
    meta = json.loads(str(d["meta"]))
    rec = load(RECORD)
    ns_rule = choose_north_sea(rec)
    assert ns_rule["episode"] == EPISODE["north_sea"] == meta["sites"]["north_sea"]["episode"]
    assert meta["positions_from"] == POSITIONS_FROM and meta["label"] == LABEL
    apply_style()
    plt.rcParams["xtick.labelsize"] = plt.rcParams["ytick.labelsize"] = TICK_PT
    plt.rcParams["axes.grid"] = False
    W = TEXT_WIDTH_IN
    # 6 Dec 2026: two rows (ATL3, North Sea) of two panels, the map (left) and the section (right); the key beneath in the
    # composite, above the rows in the manuscript. `cap` leaves the room of a row of sub-captions in the composite.
    ml, mt, mb = 0.405, 0.05, 0.34                               # left of the map; above a row; below a row (tick and axis labels)
    side = 1.30                                                  # map side (in)
    gap, mr_s = 0.22, 0.50                                       # map to section; right of the section (depth labels)
    split = ml + side + gap / 2                                  # boundary of the two subfigures
    sec_x = ml + side + gap
    sec_w = W - sec_x - mr_s
    cap, key_h = 0.24, 0.62
    row_h = mt + side + mb
    H = len(SITES) * (row_h + cap) + key_h
    fig = plt.figure(figsize=(W, H))
    cmap = mcolors.ListedColormap(plt.get_cmap(PL_CMAP)(np.linspace(0.0, 1.0, 256)))
    cmap.set_bad(C_MISSING)
    halo = [patheffects.withStroke(linewidth=2.4, foreground="white")]
    thin_halo = [patheffects.withStroke(linewidth=1.8, foreground="white")]
    sec_halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    DET_MARK = dict(marker="o", ms=2.2, mfc="white", mec=INK, mew=0.4)
    LIM = 45.0                                                    # axes limit (km): the side of the domain, 44 km
    panels, caps, nums, sec_nums, levels, pcm = [], {}, {}, {}, set(), None
    start_xy, src_xy = np.asarray(meta["start_xy_m"], float), np.asarray(meta["source_xy_m"], float)
    for n, (site, title) in enumerate(SITES):
        m, p_ = meta["sites"][site], f"{site}__"
        pos, snr = d[p_ + "pos_m"].astype(float), d[p_ + "snr_db"].astype(float)          # snr[k]: at position k (k = 0: the start)
        src = d[p_ + "src_m"].astype(float)
        assert len(pos) == len(snr) == m["steps"] + 1
        assert np.allclose(pos[0, :2], start_xy, atol=1e-6) and np.allclose(src[:2], src_xy, atol=1e-6), (site, "matched positions")
        xs, ys = m["x_size"], m["y_size"]
        assert xs == ys == DOMAIN_M, (site, xs, ys)
        level = m["source_level_db"] - m["noise_level_db"]
        levels.add(level)
        hb = d[p_ + "charted_seabed_m"].astype(float)
        alt = hb - pos[:, 2]
        y_ax = key_h + cap + (len(SITES) - 1 - n) * (row_h + cap) + mb       # the foot of the map and of the section
        ax = fig.add_axes([ml / W, y_ax / H, side / W, side / H])
        fy, fh = y_ax - mb, mb + side + mt
        frame = fig.add_artist(Rectangle((0.0, fy / H), split / W, fh / H, transform=fig.transFigure, fill=False, ec="none", lw=0))
        frame_s = fig.add_artist(Rectangle((split / W, fy / H), (W - split) / W, fh / H, transform=fig.transFigure, fill=False, ec="none", lw=0))
        # the map: the plain domain, the policy track, the start, the source and the success radius
        ax.add_patch(Rectangle((0, 0), xs / 1e3, ys / 1e3, fc="white", ec=INK, lw=0.7, zorder=0.5))
        ax.plot(pos[:, 0] / 1e3, pos[:, 1] / 1e3, color=PATH_RED, lw=1.25, zorder=5, path_effects=halo, solid_joinstyle="round")
        ax.add_patch(Circle((src[0] / 1e3, src[1] / 1e3), RADIUS_M / 1e3, fc="none", ec=INK, lw=0.9, ls=(0, (3, 1.6)), zorder=7,
                            path_effects=thin_halo))
        ax.plot([pos[0, 0] / 1e3], [pos[0, 1] / 1e3], zorder=9, **MARKER_START_PLOT)
        ax.plot([src[0] / 1e3], [src[1] / 1e3], zorder=9, **MARKER_SOURCE_PLOT)
        ax.set_xlim(0, LIM)
        ax.set_ylim(0, LIM)
        ax.set_aspect("equal")
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_yticks([0, 10, 20, 30, 40])
        ax.set_xlabel("Easting (km)", labelpad=2)
        ax.set_ylabel("Northing (km)", labelpad=2)
        ax.tick_params(length=2.5, pad=2)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        # the section: propagation loss over the water column at the vehicle, one column per step, with the depth of the
        # policy track drawn over it
        col = d[p_ + "pl_col"].astype(float)                      # [step, depth]: row i at depth (i + 1) dz
        dzs = d[p_ + "dz_m"]
        assert np.all(dzs == dzs[0]), (site, "one depth step per panel")
        dz = float(dzs[0])
        zg = dz * np.arange(1, col.shape[1] + 1)
        h_sec = d[p_ + "seabed_at_r_last_m"].astype(float)        # seabed of each computation at its last range
        th = np.arange(len(pos)) * STEP_H
        t_end = float(th[-1])
        z_lim = max(float(h_sec.max()), float(hb.max())) / (1.0 - SEC_BED_FRACTION)
        keep = zg <= z_lim + dz
        zg, col = zg[keep], col[:, keep]
        below = zg[None, :] > h_sec[:, None]
        val = np.ma.masked_where(below | ~np.isfinite(col), col)  # below the seabed or not computed: no colour
        ze = np.concatenate([[0.0], zg[:-1] + 0.5 * dz, [zg[-1] + 0.5 * dz]])        # the first cell reaches the surface (Fig. 1)
        te = np.clip((np.arange(len(th) + 1) - 0.5) * STEP_H, 0.0, t_end)
        # the cell that straddles the seabed takes the value of the grid depth above it; the seabed drawn over it hides the
        # part below the seabed
        shown = val.copy()
        n_water = (~below).sum(axis=1)
        straddle = np.flatnonzero((n_water >= 1) & (n_water < len(zg)) & (ze[np.minimum(n_water, len(zg) - 1)] < h_sec))
        shown[straddle, n_water[straddle]] = val[straddle, n_water[straddle] - 1]
        in_water = ze[None, :-1] < h_sec[:, None]
        n_missing = int((np.ma.getmaskarray(shown) & in_water).sum())
        axs = fig.add_axes([sec_x / W, y_ax / H, sec_w / W, side / H])
        axs.set_facecolor(C_MISSING)
        pcm = axs.pcolormesh(te, ze, shown.T, cmap=cmap, vmin=PL_VMIN, vmax=PL_VMAX, shading="flat", rasterized=True, zorder=1)
        axs.fill_between(th, h_sec, z_lim, step="mid", facecolor=C_SEABED_PLAIN, lw=0, zorder=4)
        axs.plot(th, h_sec, color="0.3", lw=0.5, zorder=4, drawstyle="steps-mid")
        axs.plot(th, pos[:, 2], color=PATH_RED, lw=1.0, zorder=5, solid_joinstyle="round", path_effects=sec_halo)
        # a white dot edged in ink at every position whose step ended with a ratio above the detection threshold
        k_det = np.flatnonzero(snr[1:] > DETECT_DB) + 1
        axs.plot(th[k_det], pos[k_det, 2], ls="none", **DET_MARK, zorder=6)
        axs.set_xlim(0.0, t_end)
        axs.set_ylim(z_lim, 0.0)                                  # depth increases downward
        t_step = next(s_ for s_ in (1, 2, 4, 5, 6, 12, 24, 48) if t_end / s_ <= 8.2)
        axs.set_xticks(np.arange(0.0, t_end + 1e-6, t_step))
        axs.yaxis.set_major_locator(plt.MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        axs.set_ylabel("Depth (m)", labelpad=3)
        axs.yaxis.tick_right()                                    # the outer edge of the figure
        axs.yaxis.set_label_position("right")
        axs.set_xlabel("Elapsed time (h)", labelpad=2)
        axs.tick_params(length=2.5, pad=2)
        axs.tick_params(axis="y", pad=3.0)
        for s_ in axs.spines.values():
            s_.set_visible(True)
            s_.set_linewidth(0.6)
            s_.set_color(INK)
        key_m, key_s = "abcd"[2 * n], "abcd"[2 * n + 1]          # reading order: map, section; ATL3, then the North Sea
        panels += [(key_m, [ax, frame]), (key_s, [axs, frame_s])]
        caps[key_m] = f"{title}: policy track"
        caps[key_s] = f"{title}: propagation loss at the platform"
        # numbers of the section
        pl_star = level - DETECT_DB                               # 90 dB: the loss of the detection threshold
        w_ = ~below & np.isfinite(col)
        pl_v = d[p_ + "pl_column_cp_db"].astype(float)            # the loss the environment used at the vehicle depth
        col_det = (np.where(w_, col, np.inf) <= pl_star).any(axis=1)
        veh_det = pl_v <= pl_star
        best = np.where(w_, col, np.inf).min(axis=1)
        det0 = np.flatnonzero(w_[0] & (col[0] <= pl_star))            # the column at the start: depths with a detection
        chk = m["check"]
        sec_nums[site] = {"columns": int(len(col)), "water_cells_without_loss": n_missing, "straddling_cells_filled": int(len(straddle)),
                          "depth_step_m": dz, "depth_axis_m": z_lim, "steps_without_pyram": int(m["steps_without_pyram"]),
                          "check_snr_max_abs_db": chk["snr_column_vs_env_max_abs_db"], "check_identity": chk["identity"],
                          "columns_with_detection_at_some_depth_pct": 100.0 * float(col_det.mean()),
                          "columns_with_detection_at_vehicle_depth_pct": 100.0 * float(veh_det.mean()),
                          "columns_detection_elsewhere_only_pct": 100.0 * float((col_det & ~veh_det).mean()),
                          "loss_at_vehicle_minus_column_minimum_db_median": float(np.median(pl_v - best)),
                          "column_minimum_loss_db_min_max": [float(best.min()), float(best.max())], "compute_s": m["compute_s"],
                          "start_column_shallowest_detection_depth_m": float(zg[det0[0]]) if len(det0) else None,
                          "start_column_loss_at_start_depth_db": float(pl_v[0])}
        # numbers of the track (the ratio of a step is the ratio at its end: snr[1:])
        s_steps, ok = snr[1:], bool(m["captured"])
        cov = cover_curve(pos, xs, ys)
        last = len(pos) - 1
        zt, alt_s = pos[:, 2], alt[1:]
        k_deep = int(zt.argmax())
        near_bed = alt_s <= m["min_altitude_m"] + NEAR_BED_M
        det = s_steps > DETECT_DB
        at_min = alt <= m["min_altitude_m"] + 1.0
        k_bed = int(np.argmax(at_min)) if at_min.any() else None
        retrace = None
        if last > K56:   # positions between 56 h and 96 h within 1 km of a position before 56 h
            mid, early = pos[K56 + 1: min(K96, last) + 1, :2], pos[: K56 + 1, :2]
            dmin = np.sqrt(((mid[:, None, :] - early[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
            retrace = 100.0 * float((dmin <= RETRACE_M).mean())
        nums[site] = {
            "panels": [key_m, key_s], "episode": m["episode"], "seed": m["seed"], "water_date": m["truth_date"],
            "start_m": m["start_m"], "source_m": m["source_m"],
            "policy": {"captured": ok, "steps": int(m["steps"]), "hours": m["steps"] * STEP_H if ok else None,
                       "steps_with_detection_pct": 100.0 * float(det.mean()), "steps_without_detection_pct": 100.0 * float((~det).mean()),
                       "depth_m_min_median_max": [float(zt.min()), float(np.median(zt)), float(zt.max())],
                       "area_within_3km_pct": {"at_56h": float(cov[min(K56, last)]), "at_96h": float(cov[min(K96, last)]), "at_end": float(cov[last])},
                       "new_area_56_to_96h_pct": float(cov[min(K96, last)] - cov[K56]) if last > K56 else None,
                       "new_area_after_96h_pct": float(cov[last] - cov[K96]) if last > K96 else None,
                       "positions_56_to_96h_within_1km_of_earlier_track_pct": retrace,
                       "track_km": float(np.hypot(*np.diff(pos[:, :2], axis=0).T).sum() / 1e3),
                       "track_km_56_to_96h": float(np.hypot(*np.diff(pos[K56: min(K96, last) + 1, :2], axis=0).T).sum() / 1e3) if last > K56 else None},
            "vertical": {"start_depth_m": float(zt[0]), "source_depth_m": float(src[2]), "max_depth_m": float(zt.max()), "min_depth_m": float(zt.min()),
                         "hours_at_max_depth": k_deep * STEP_H, "end_depth_m": float(zt[-1]),
                         "seabed_under_track_m_min_max": [float(hb.min()), float(hb.max())], "seabed_at_start_m": float(hb[0]),
                         "altitude_m_min": float(alt.min()), "altitude_m_median_steps": float(np.median(alt_s)),
                         "min_altitude_of_vehicle_m": m["min_altitude_m"], "steps_near_seabed_pct": 100.0 * float(near_bed.mean()),
                         "hours_at_first_position_within_1m_of_min_altitude": None if k_bed is None else k_bed * STEP_H,
                         "depth_at_first_detection_m": float(zt[int(np.argmax(det)) + 1]) if det.any() else None,
                         "hours_at_first_detection": (int(np.argmax(det)) + 1) * STEP_H if det.any() else None}}
    # the one key of the figure: the track symbols, and the colour bar of the sections with the detection threshold marked
    assert len(levels) == 1, levels
    meta_level = levels.pop()
    kw = dict(frameon=False, fontsize=8, handletextpad=0.5, labelspacing=0.42, borderaxespad=0.0, borderpad=0.0, alignment="left")
    y_key = (key_h - 0.04) / H
    h2 = [Line2D([], [], color=PATH_RED, lw=1.25, label="Policy track"),
          Line2D([], [], color=PATH_RED, lw=1.0, path_effects=sec_halo, **DET_MARK, label="Policy depth, step with a detection"),
          Line2D([], [], **MARKER_START_PLOT, label="Start"),
          Line2D([], [], **MARKER_SOURCE_PLOT, label="Source"),
          Line2D([], [], color=INK, lw=0.9, ls=(0, (3, 1.6)), label="Capture radius")]
    if any(q["water_cells_without_loss"] for q in sec_nums.values()):
        h2.append(Patch(fc=C_MISSING, ec="0.3", lw=0.4, label="No computed loss"))
    leg2 = fig.legend(handles=h2, loc="upper left", ncol=3, columnspacing=1.4, bbox_to_anchor=(0.22 / W, y_key), handlelength=2.1, **kw)
    bar_w, bar_x = 1.70, W - 0.14 - 1.70
    cax = fig.add_axes([bar_x / W, (key_h - 0.04 - 0.30) / H, bar_w / W, 0.08 / H])
    cb = fig.colorbar(pcm, cax=cax, extend="both", orientation="horizontal")
    pl_thr = meta_level - DETECT_DB                              # 1 Dec 2026: the 90 dB loss of the detection threshold on the bar
    cb.set_ticks(sorted(set(PL_TICKS) | {pl_thr}))
    cb.ax.axvline(pl_thr, color="white", lw=0.9, path_effects=[patheffects.withStroke(linewidth=2.0, foreground="black")])
    cb.ax.tick_params(labelsize=TICK_PT, length=2.5, pad=1.5)
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("Propagation loss (dB re 1 m)", fontsize=8, labelpad=3)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    b2, bc, bcl = leg2.get_window_extent(rend), cax.get_window_extent(rend), cb.ax.xaxis.label.get_window_extent(rend)
    assert b2.x1 + 0.06 * fig.dpi <= min(bc.x0, bcl.x0), "the key runs into the colour bar"
    assert max(bc.x1, bcl.x1) <= fig.bbox.width and b2.y0 >= 0, "the key leaves the page"
    save(fig, NAME, exts=("pdf", "png"))
    sizes = save_panels(fig, panels + [("legend", [leg2, cax])], NAME, pad_pt=0.0)
    plt.close(fig)
    assert all(sizes[a_][0] + sizes[b_][0] <= W + 1e-6 for a_, b_ in ("ab", "cd")), sizes
    (style.OUT / f"{NAME}_sections.json").write_text(json.dumps({"source": str(SECTIONS), "sites": sec_nums}, indent=1) + "\n")
    geo = {"start_xy_m": meta["start_xy_m"], "source_xy_m": meta["source_xy_m"], "positions_from": POSITIONS_FROM,
           "positions_from_episode": EPISODE[POSITIONS_FROM], "domain_m": DOMAIN_M,
           "start_range_km": float(np.hypot(*(np.asarray(meta["start_xy_m"]) - np.asarray(meta["source_xy_m"])))) / 1e3,
           "north_sea_rule": ns_rule, "atl3_record": site_record(rec, "atl3")}
    (style.OUT / f"{NAME}_numbers.json").write_text(json.dumps({"policy": LABEL, "step_s": STEP_S, "step_of_96h": BAT_STEP, "matched": geo,
                                                                "sites": nums}, indent=1) + "\n")
    tex = ["% generated by experiments/paper_c/figures/fig_paper_regimetracks.py; do not edit",
           "% one row per site (ATL3, North Sea), matched start and source: the policy track seen from above (labels _a, _c) and",
           "% the propagation loss section along the track (labels _b, _d); the key above the rows (6 Dec 2026)",
           f"\\includegraphics{{figures/generated/{NAME}_legend.pdf}}", "", "\\smallskip"]
    for row in ("ab", "cd"):
        for k in row:
            tex.append(f"\\begin{{subfigure}}[t]{{{sizes[k][0]:.3f}in}}\\centering\n"
                       f"  \\includegraphics{{figures/generated/{NAME}_{k}.pdf}}\n"
                       f"  \\caption{{{caps[k]}.}}\\label{{fig:regimetracks_{k}}}\n"
                       f"\\end{{subfigure}}{'%' if k != row[-1] else ''}")
        tex += ["", "\\smallskip"]
    (style.OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    write_macros(nums, sec_nums, geo)
    for site, v in nums.items():
        p, q = v["policy"], v["vertical"]
        print(f"  {site}: {p['steps']} steps ({'capture' if p['captured'] else 'no capture'}), steps with a detection {p['steps_with_detection_pct']:.1f} %, "
              f"depth {q['start_depth_m']:.1f} to {q['max_depth_m']:.1f} m (largest at {q['hours_at_max_depth']:.1f} h), first detection "
              f"{q['hours_at_first_detection']} h at {q['depth_at_first_detection_m']} m; retrace {p['positions_56_to_96h_within_1km_of_earlier_track_pct']}")
    print("wrote", style.OUT / f"{NAME}_panels.tex", "and the macros")
    # the statements of the proposed caption and walk-through, tested on the numbers drawn
    a, n_ = nums["atl3"], nums["north_sea"]
    va, vn = a["vertical"], n_["vertical"]
    sa, sn = sec_nums["atl3"], sec_nums["north_sea"]
    checks = [("both rows: the same start and source in plan view", np.allclose(a["start_m"][:2], n_["start_m"][:2]) and np.allclose(a["source_m"][:2], n_["source_m"][:2])),
              ("ATL3: capture under the policy", a["policy"]["captured"]),
              ("ATL3: the vehicle dived from the start depth before the first detection and kept diving after it",
               va["hours_at_first_detection"] is not None and va["depth_at_first_detection_m"] > va["start_depth_m"]
               and va["hours_at_first_detection"] < va["hours_at_max_depth"]),
              ("ATL3: the largest depth is more than ten times the start depth", va["max_depth_m"] > 10.0 * va["start_depth_m"]),
              ("ATL3: the vehicle rose from the largest depth before capture", va["end_depth_m"] < va["max_depth_m"]),
              ("ATL3: no step within 10 m of the minimum altitude", va["steps_near_seabed_pct"] == 0.0),
              ("North Sea: no capture in 120 h", (not n_["policy"]["captured"]) and n_["policy"]["steps"] == LIMIT),
              ("North Sea: no step with a detection", n_["policy"]["steps_without_detection_pct"] == 100.0),
              ("North Sea: the loss exceeds the detection limit at every depth of every column", sn["columns_with_detection_at_some_depth_pct"] == 0.0
               and sn["column_minimum_loss_db_min_max"][0] > meta_level - DETECT_DB),
              ("North Sea: more than half of the steps within 10 m of the minimum altitude", vn["steps_near_seabed_pct"] > 50.0),
              ("North Sea: between 56 h and 96 h at least 99 % of positions within 1 km of an earlier one",
               n_["policy"]["positions_56_to_96h_within_1km_of_earlier_track_pct"] >= 99.0),
              ("ATL3: a detection is possible somewhere in the water column on every step", sa["columns_with_detection_at_some_depth_pct"] == 100.0),
              ("ATL3: at the start, the loss at the start depth exceeds the detection limit; it falls below it only deeper",
               sa["start_column_loss_at_start_depth_db"] > meta_level - DETECT_DB
               and sa["start_column_shallowest_detection_depth_m"] is not None and sa["start_column_shallowest_detection_depth_m"] > va["start_depth_m"])]
    print("Statements made in words by the caption and the walk-through of Section VII-C:")
    for name, ok_ in checks:
        print(f"  [{'ok' if ok_ else 'FAILS'}] {name}")
    return 0


def write_macros(nums: dict, sec_nums: dict, geo: dict) -> None:
    """numbers_paper_figregimetracks.tex: the numbers of the caption and the walk-through (prefix \\prt)."""
    tag = {"atl3": "Atl", "north_sea": "Nse"}

    from decimal import ROUND_HALF_UP, Decimal

    def fmt(v: float, nd: int) -> str:     # half up on the decimal value (1.25 h prints 1.3, not the binary 1.2)
        return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))

    def num(v: float, nd: int = 0) -> str:
        s = fmt(v, nd)
        return fmt(v, 1) if nd == 0 and ((s == "0" and v > 0) or (s == "100" and v < 100)) else s

    M = [("PolicySeed", str(POLICY_SEED), "the policy of the figure: final multi-site Stage 3 policy of this seed"),
         ("DomainKm", num(geo["domain_m"] / 1e3), "side of both square domains (km)"),
         ("StartEastKm", num(geo["start_xy_m"][0] / 1e3), "start of both episodes: easting (km)"),
         ("StartNorthKm", num(geo["start_xy_m"][1] / 1e3), "start of both episodes: northing (km)"),
         ("SourceEastKm", num(geo["source_xy_m"][0] / 1e3), "source of both episodes: easting (km)"),
         ("SourceNorthKm", num(geo["source_xy_m"][1] / 1e3), "source of both episodes: northing (km)"),
         ("StartRangeKm", num(geo["start_range_km"]), "horizontal range from the start to the source (km)")]
    for site, v in nums.items():
        t, p, q = tag[site], v["policy"], v["vertical"]
        M.append((f"{t}Episode", str(v["episode"]), f"{site}: benchmark episode whose seed gives the water of the row"))
        M.append((f"{t}Date", v["water_date"], "date of the water of the episode"))
        if p["captured"]:
            M.append((f"{t}Hours", num(p["hours"]), "elapsed time at capture (h)"))
        M.append((f"{t}DetStepsPct", num(p["steps_with_detection_pct"]), "steps with a detection, ratio above 10 dB (%)"))
        M.append((f"{t}NoDetStepsPct", num(p["steps_without_detection_pct"]), "steps without a detection (%)"))
        M.append((f"{t}TrackKm", num(p["track_km"]), "length of the policy track in plan view (km)"))
        M.append((f"{t}StartDepth", num(q["start_depth_m"]), "depth at the start (m)"))
        M.append((f"{t}SourceDepth", num(q["source_depth_m"]), "depth of the source (m)"))
        M.append((f"{t}MaxDepth", num(q["max_depth_m"]), "largest depth of the policy track (m)"))
        M.append((f"{t}MinDepth", num(q["min_depth_m"]), "smallest depth of the policy track (m)"))
        M.append((f"{t}MaxDepthHours", num(q["hours_at_max_depth"], 1), "elapsed time at the first position of largest depth (h)"))
        M.append((f"{t}CaptureDepth" if p["captured"] else f"{t}EndDepth", num(q["end_depth_m"]),
                  "depth at capture (m)" if p["captured"] else "depth at the last step, 120 h, no capture (m)"))
        M.append((f"{t}BedStart", num(q["seabed_at_start_m"]), "charted water depth at the start (m)"))
        M.append((f"{t}BedMin", num(q["seabed_under_track_m_min_max"][0]), "charted seabed beneath the track: smallest water depth (m)"))
        M.append((f"{t}BedMax", num(q["seabed_under_track_m_min_max"][1]), "charted seabed beneath the track: largest water depth (m)"))
        M.append((f"{t}MinAlt", num(q["altitude_m_min"]), "smallest height of the track above the seabed (m)"))
        M.append((f"{t}MedianAlt", num(q["altitude_m_median_steps"]), "median height above the seabed over the steps (m)"))
        M.append((f"{t}NearBedPct", num(q["steps_near_seabed_pct"]),
                  f"steps ending within {NEAR_BED_M:.0f} m of the minimum altitude of the vehicle, {q['min_altitude_of_vehicle_m']:.0f} m above the seabed (%)"))
        if q["hours_at_first_position_within_1m_of_min_altitude"] is not None:
            M.append((f"{t}BedHours", num(q["hours_at_first_position_within_1m_of_min_altitude"], 1),
                      "elapsed time at the first position within 1 m of the minimum altitude (h)"))
        if q["depth_at_first_detection_m"] is not None:
            M.append((f"{t}FirstDetDepth", num(q["depth_at_first_detection_m"]), "depth at the first step with a detection (m)"))
            M.append((f"{t}FirstDetHours", num(q["hours_at_first_detection"], 1), "elapsed time at the first step with a detection (h)"))
        if p["new_area_56_to_96h_pct"] is not None:
            M.append((f"{t}NewAreaMid", num(p["new_area_56_to_96h_pct"], 1), "domain newly within 3 km of the track between 56 h and 96 h (% of the domain)"))
            M.append((f"{t}TrackKmMid", num(p["track_km_56_to_96h"]), "track length between 56 h and 96 h (km)"))
            M.append((f"{t}RetracePct", num(p["positions_56_to_96h_within_1km_of_earlier_track_pct"]),
                      "positions between 56 h and 96 h within 1 km of a position before 56 h (%)"))
        if p["new_area_after_96h_pct"] is not None:
            M.append((f"{t}NewAreaLate", num(p["new_area_after_96h_pct"], 1), "domain newly within 3 km of the track after 96 h (% of the domain)"))
            M.append((f"{t}AreaAtBat", num(p["area_within_3km_pct"]["at_96h"]), "domain within 3 km of the track at 96 h (%)"))
        M.append((f"{t}AreaEnd", num(p["area_within_3km_pct"]["at_end"]), "domain within 3 km of the track at the last step (%)"))
    ar, nr = geo["atl3_record"], geo["north_sea_rule"]
    M.append(("AtlSiteCaptured", str(ar["captured_of_100"]), "ATL3, this policy, benchmark record: episodes with capture of 100"))
    M.append(("AtlSiteMedianHours", num(ar["median_hours"]), "ATL3, benchmark record: median elapsed time at capture (h)"))
    M.append(("NseSiteCaptured", str(nr["captured_of_100"]), "North Sea, benchmark record: episodes with capture of 100"))
    M.append(("NseSiteDetEpisodes", str(nr["episodes_with_detection_of_100"]), "North Sea, benchmark record: episodes with any detection of 100"))
    M.append(("NseNoCapture", str(nr["episodes_without_capture"]), "North Sea, benchmark record: episodes without capture of 100"))
    M.append(("NseMedianNewAreaMid", num(nr["median_new_area_56_96h_pct"], 1), "North Sea, episodes without capture: median new area between 56 h and 96 h (% of the domain)"))
    M.append(("NseMedianNewAreaLate", num(nr["median_new_area_after_96h_pct"], 1), "the same after 96 h"))
    M.append(("NearBedM", num(NEAR_BED_M), "a step is near the seabed within this distance of the minimum altitude (m)"))
    M.append(("RetraceKm", num(RETRACE_M / 1e3), "a position repeats the earlier track within this distance of it (km)"))
    n_track = len(M)
    for site, q in sec_nums.items():
        t = tag[site]
        M.append((f"{t}SecDepthStep", f"{q['depth_step_m']:g}", f"{site}: depth step of the parabolic-equation grid of every step of the episode (m)"))
        M.append((f"{t}SecColumns", str(q["columns"]), "columns of the section: the start and every step of the episode"))
        M.append((f"{t}SecDetAnyPct", num(q["columns_with_detection_at_some_depth_pct"]),
                  "columns in which the loss at some depth of the water column is below the 90 dB detection limit (%)"))
        M.append((f"{t}SecDetVehPct", num(q["columns_with_detection_at_vehicle_depth_pct"]), "columns with a detection at the vehicle depth (%)"))
        M.append((f"{t}SecDetElsewherePct", num(q["columns_detection_elsewhere_only_pct"]),
                  "columns with a detection at another depth of the water column but not at the vehicle depth (%)"))
        M.append((f"{t}SecMinLoss", str(math.floor(q["column_minimum_loss_db_min_max"][0])),
                  "smallest loss anywhere in the section, water column only, rounded down (dB): the text says the loss exceeds it"))
        M.append((f"{t}SecStartLoss", num(q["start_column_loss_at_start_depth_db"]), "loss at the start position and depth (dB)"))
        if q["start_column_shallowest_detection_depth_m"] is not None:
            M.append((f"{t}SecStartDetDepth", num(q["start_column_shallowest_detection_depth_m"]),
                      "column at the start: shallowest grid depth with a loss at or below the 90 dB detection limit (m)"))
    assert max(q["check_snr_max_abs_db"] for q in sec_nums.values()) <= SNR_TOL_DB    # the check itself: paper_regimetracks_sections.json
    names = [n for n, _, _ in M]
    assert len(names) == len(set(names))
    lines = ["% Generated by experiments/paper_c/figures/fig_paper_regimetracks.py; do not edit by hand.",
             f"% Fig. regimetracks (6 Dec 2026): the final multi-site Stage 3 policy of seed {POLICY_SEED} at ATL3 and in the North Sea, both",
             f"% episodes with the start and source of North Sea episode {EPISODE['north_sea']}. Names: \\prt<Site><Measure>; Site: Atl, Nse."]
    lines += [f"\\newcommand{{\\prt{n}}}{{{v}\\xspace}}  % {c}" for n, v, c in M[:n_track]]
    lines += ["% Propagation loss over the water column at the vehicle at every step (the section beside each map)."]
    lines += [f"\\newcommand{{\\prt{n}}}{{{v}\\xspace}}  % {c}" for n, v, c in M[n_track:]]
    import style
    target = style.OUT / MACROS.name if os.environ.get("PAPERC_FIG_OUT") else MACROS   # a scratch run leaves the manuscript alone
    tmp = target.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(target)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compute", action="store_true")
    a = ap.parse_args()
    if a.compute:
        return compute()
    if not (MATCHED.exists() and SECTIONS.exists()):
        print("the two matched episodes are run once more first; this takes a while", flush=True)
        compute()
    return plot()


if __name__ == "__main__":
    raise SystemExit(main())
