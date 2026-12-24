#!/usr/bin/env python3
"""Paper C revision (20 Nov 2026), topic "sites": why the benchmark result depends on the site.

What is computed, per site of the nine:

* the model as run: water depth at the 1 km nodes of the simulator grid (GEBCO sampled as marlin.ocean.real does),
  the sediment class of every 10 km block (marlin.ocean.real._load_sediment: the class at every tenth node, held over
  ten nodes, read along a path by nearest node) with the fluid half-space parameters of marlin.ocean.sediment, and
  the first-mode cut-off frequency of a Pekeris waveguide of that depth and sediment speed,
      f_1 = c_w / (4 H sqrt(1 - (c_w / c_b)^2)),   c_b = ratio * c(H),
  with c_w the depth-mean and c(H) the seabed value of the median training profile (no cut-off where c_b <= c_w);
* from the benchmark records (paper_records.py): the share of steps with a detection, the range at the first
  detection, the share of steps at which the signal-to-noise ratio input is at its 30 dB limit, the share of the
  domain within the 3 km capture radius of the track after 200, 400 and 865 steps, and the capture rate, for the
  nine-site policies (arms S2, S3, S4a, S4b; the final record where it is complete, else the interim one) and for
  the reference methods without sonar (correlated random walk, spiral, lawnmower);
* inside one site: the share of steps with a detection by the sediment class along the path from source to vehicle
  at matched range (Yellow Sea, North-west Australia, Celtic Sea), and by water depth against the cut-off depth
  (North Sea);
* the two input limits: captures and newly covered area in the 24 h before and after the battery input leaves its
  limit (step 692), and the share of steps and of ten-step histories at the 30 dB limit.

The per-step quantities (30 dB limit, sediment and depth contrasts) use the policy records in the list above that
store the signal-to-noise ratio at every step, and the three scripted sonar methods. The count of such records is
written to the macros (pstSignalN) and, while it is below the number of policy records, to the caption sentence
pstSignalNote, which is empty once every policy record stores the ratio.
A record of a final policy stores every fourth position; the track is interpolated between them, which lowers the
covered share by 0.3 to 0.4 points (measured by thinning an interim record) and moves a first-detection range by
under 1 km. The up to three steps after the last stored position take that position (range and path of those steps).
The last lines printed are the qualitative statements of the text as tests on the numbers.

Reads: output/benchmark_cur5*/ (through paper_records.py), the configuration cur5_s4a.json and the simulator source
of the prog-v2 worktree (data loaders only: no environment is built and no field is computed), GEBCO subsets and
profile pools of the site cache, output/cur5_audible_area.json.
Writes: output/paper_sites.json and numbers_paper_sites.tex in the manuscript folder.
Run: python paper_sites.py
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = paths.SIM
PAPER = paths.PAPER
OUT_JSON = HERE / "output" / "paper_sites.json"
MACROS = PAPER / "numbers_paper_sites.tex"

sys.path.insert(0, str(HERE))
import paper_records as pr  # noqa: E402

F_HZ = 15.0
SOURCE_LEVEL_DB, NOISE_DB, THRESHOLD_DB = 190.0, 90.0, 10.0
CLIP_DB = 30.0                   # marlin.constants.NORM_BOUNDS["snr"]: the input is clipped to 0..30 dB
BATTERY_H, ENVELOPE_H, STEP_S = 120.0, 24.0, 500.0   # NORM_BOUNDS["battery"]: scaled over the last 24 h
RADIUS_M = 3000.0
NEAR_M = 10_000.0                # "within 10 km of the source" in the sediment and depth contrasts
COVER_STEPS = (200, 400, 865)
GRID_M = 500.0                   # cell of the coverage grid
ARMS = ("s2", "s3", "s4a", "s4b")     # nine-site policies of the curriculum
SONAR_METHODS = ("gradient", "lawnmower_gradient", "contact_investigation")
BLIND = ("crw", "spiral", "lawnmower")
SED_NAME = {3: "gravel", 9: "sand", 18: "silt", 23: "clay"}
KEY = {"atl3": "Atl", "ne_pacific": "Nep", "indian_ocean": "Ind", "grand_banks": "Grb", "celtic_sea": "Cel",
       "nw_australia": "Nwa", "north_sea": "Nse", "yellow_sea": "Yse", "persian_gulf": "Pgu"}
GROUP_KEY = {"deep": "Deep", "gravel": "Two", "shallow": "Three"}     # the Grand Banks is a group of one site: its site macros
RANGE_BINS_KM = [float(v) for v in range(3, 20)] + [20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 45.0]   # bins of the range profiles


# where each model fact of the text stands in the simulator source and the configurations as run (prog-v2 worktree)
MODEL_SOURCES = {
    "sediment classes and half-space values": "src/marlin/ocean/sediment.py lines 75-99 (gravel 78, sand 84, silt 93, clay 98); fluid half-space: lines 8-10",
    "one class per 10 km block": "src/marlin/ocean/real.py lines 336-356 (class at every tenth node, held over ten nodes); 1 km nodes: "
                                 "experiments/paper_b/configs/cur5_*.json, ocean.sites[].resolution.horizontal_m = 1000",
    "class along a path": "src/marlin/ocean/base.py lines 279-299 (nearest node) and 352-355; a new seabed profile at each change: lines 189-197",
    "seabed speed = ratio x water speed at the seabed, no gradient, constant below": "src/marlin/ocean/base.py lines 172-210 (c_b0 line 184, gradient line 186)",
    "sediment gradient off, database lookup": "src/marlin/config/schema.py lines 131-180 (preset none line 142, type database line 178); "
                                              "experiments/paper_b/env_config_prog_v2.json lines 17-19; no sediment key in any cur5 configuration",
    "fluid seabed, no shear": "src/marlin/acoustics/pyram.py lines 131-151 (sound speed, density and attenuation only)",
    "absorbing layer of 20 wavelengths": "src/marlin/acoustics/pyram.py lines 46-53 and 130; src/marlin/config/schema.py line 689; pyram.PyRAM._lyrw_default = 20",
    "range-independent setting: median depth, most common class": "src/marlin/acoustics/cached.py lines 255-313 (depth 296-298, class 301-313)",
    "battery input scaled over 24 h": "src/marlin/constants.py lines 573-583; clip to [0, 1]: src/marlin/observation/components.py lines 47-50 and 89-96; "
                                      "input: src/marlin/observation/vector_obs.py line 248; battery count: src/marlin/entities/platform.py line 146",
    "signal-to-noise ratio input clipped to 0-30 dB": "src/marlin/constants.py lines 584-593; src/marlin/observation/components.py lines 47-50 and 114-141 "
                                                      "(history, line 139); no observation.norm_ranges in env_config_prog_v2.json or the cur5 configurations",
    "source and vehicle depth": "src/marlin/env/marlin_env.py lines 50-51 and 698-717 (500 m or half the water depth; 100 m or a quarter); "
                                "env_config_prog_v2.json lines 34 and 63; depth band: src/marlin/entities/platform.py lines 169-178 with min_depth_m 5, min_altitude_m 5",
    "noise 90 dB, threshold 10 dB, source 190 dB, 15 Hz, capture 3 km": "env_config_prog_v2.json lines 61, 70-73, 137; cur5_s4a.json stage env_overrides.source",
    "deterministic threshold detection": "src/marlin/entities/sensor.py lines 44-83 (stochastic False); src/marlin/config/schema.py lines 569-570",
    "exact vehicle position in the observation, one vehicle": "src/marlin/observation/vector_obs.py lines 220-226; src/marlin/env/marlin_env.py line 553",
    "scripted gradient climb reads the ratio without the limit": "src/marlin/baselines/policies.py lines 444-453",
}


# ── the model as run ──────────────────────────────────────────────────────────────────────────────────────────────

def site_models() -> dict:
    """Node depths, sediment blocks and Pekeris cut-off of each site, built as the simulator builds them."""
    sys.path.insert(0, str(SIM / "src"))
    from marlin.data.gebco import gebco_to_depth, load_gebco_bathymetry, sample_on_utm_grid
    from marlin.ocean.real import signed_from_latlon, signed_to_latlon
    from marlin.ocean.sediment import SedimentDB

    base = json.loads((SIM / "experiments/paper_b/env_config_prog_v2.json").read_text())
    assert base["ocean"]["sediment"] == {"type": "database"}, base["ocean"]["sediment"]
    stage = json.loads((SIM / "experiments/paper_b/configs/cur5_s4a.json").read_text())["curriculum"]["stages"][4]
    assert stage["name"].startswith("S4a") and "sediment" not in json.dumps(stage), "a sediment override is configured"
    db = SedimentDB()
    out = {}
    for blk in stage["env_overrides"]["ocean"]["sites"]:
        site = blk["ssp_mismatch"]["profile_cache"].split("/")[-1].replace("_train_tb.npz", "")
        reg, res = blk["region"], float(blk["resolution"]["horizontal_m"])
        e0, n0, zone, _ = signed_from_latlon(reg["lat_min"], reg["lon_min"])
        e1, n1, _, _ = signed_from_latlon(reg["lat_max"], reg["lon_max"], force_zone_number=zone)
        x = np.arange(0, e1 - e0 + 1, res)
        y = np.arange(0, n1 - n0 + 1, res)
        lats, lons, elev = load_gebco_bathymetry(SIM / blk["gebco_path"], reg["lat_min"] - 0.05, reg["lat_max"] + 0.05,
                                                 reg["lon_min"] - 0.05, reg["lon_max"] + 0.05)
        depth = sample_on_utm_grid(lats, lons, gebco_to_depth(np.asarray(elev, float)), x, y, e0, n0, zone)
        code = np.zeros((len(x), len(y)), int)
        props = {}
        for i, xx in enumerate(x[::10]):                 # marlin.ocean.real._load_sediment, lines 336-356
            for j, yy in enumerate(y[::10]):
                lat, lon = signed_to_latlon(xx + e0, yy + n0, zone)
                p = db.get_properties(lat, lon)
                c = db.code_at(lat, lon)
                code[i * 10:(i + 1) * 10, j * 10:(j + 1) * 10] = c
                props[int(c)] = {"hfeva_name": p.name, "ratio": p.ssr, "density_g_cm3": p.density,
                                 "attenuation_db_per_wavelength": p.attenuation}
        pool = np.load(SIM / blk["ssp_mismatch"]["profile_cache"], allow_pickle=True)
        out[site] = {"x": x, "y": y, "depth": depth, "code": code, "props": props, "block_m": 10 * res,
                     "z": np.asarray(pool["depths"], float), "c_med": np.asarray(pool["median"], float)}
    return out


def area_share(m: dict) -> dict:
    """Share of the domain area per sediment class, with the class read at the nearest node as along a path."""
    x, y = m["x"], m["y"]
    gx = (np.arange(int(x[-1] / 50)) + 0.5) * 50.0
    gy = (np.arange(int(y[-1] / 50)) + 0.5) * 50.0
    ix = np.clip(np.rint(gx / (x[1] - x[0])).astype(int), 0, len(x) - 1)
    iy = np.clip(np.rint(gy / (y[1] - y[0])).astype(int), 0, len(y) - 1)
    c = m["code"][np.ix_(ix, iy)]
    return {int(k): 100.0 * float((c == k).mean()) for k in np.unique(c)}


def code_at(m: dict, px, py) -> np.ndarray:
    dx, dy = m["x"][1] - m["x"][0], m["y"][1] - m["y"][0]
    ix = np.clip(np.rint(np.asarray(px) / dx).astype(int), 0, len(m["x"]) - 1)
    iy = np.clip(np.rint(np.asarray(py) / dy).astype(int), 0, len(m["y"]) - 1)
    return m["code"][ix, iy]


def depth_at(m: dict, px, py) -> np.ndarray:
    """Water depth by bilinear interpolation of the node depths (BaseOcean._bathy_interp)."""
    x, y, d = m["x"], m["y"], m["depth"]
    fx = np.clip(np.asarray(px, float) / (x[1] - x[0]), 0, len(x) - 1 - 1e-9)
    fy = np.clip(np.asarray(py, float) / (y[1] - y[0]), 0, len(y) - 1 - 1e-9)
    i, j = fx.astype(int), fy.astype(int)
    a, b = fx - i, fy - j
    return d[i, j] * (1 - a) * (1 - b) + d[i + 1, j] * a * (1 - b) + d[i, j + 1] * (1 - a) * b + d[i + 1, j + 1] * a * b


def pekeris(m: dict) -> dict:
    """Pekeris first-mode cut-off per sediment class at the shallowest, median and deepest node of the site."""
    d = m["depth"]
    h = {"min": float(d.min()), "median": float(np.median(d)), "max": float(d.max())}
    z, c = m["z"], m["c_med"]
    zz = np.linspace(0.0, min(h["median"], z[-1]), 400)
    c_w = float(np.interp(zz, z, c).mean())
    c_seabed = float(np.interp(min(h["median"], z[-1]), z, c))
    out = {"c_w": c_w, "c_at_seabed": c_seabed, "wavelength_m": c_w / F_HZ, "classes": {}}
    for k, p in m["props"].items():
        c_b = p["ratio"] * c_seabed                      # OceanSlice._seabed_profiles: ratio times the water speed at the seabed
        e = {"c_b": c_b, "trapped": bool(p["ratio"] > 1.0 and c_b > c_w)}
        if e["trapped"]:
            root = math.sqrt(1.0 - (c_w / c_b) ** 2)
            f1 = {q: c_w / (4.0 * v * root) for q, v in h.items()}
            h15 = c_w / (4.0 * F_HZ * root)
            e.update({"f1_hz_at_median_depth": f1["median"], "f1_hz_at_shallowest": f1["min"], "f1_hz_at_deepest": f1["max"],
                      "cutoff_depth_m_at_15hz": h15,
                      "modes_at_15hz_median_depth": int(math.floor(F_HZ / (2.0 * f1["median"]) + 0.5)),
                      "modes_at_15hz_deepest": int(math.floor(F_HZ / (2.0 * f1["max"]) + 0.5)),
                      "critical_angle_deg": math.degrees(math.acos(c_w / c_b)),
                      "ratio_for_cutoff_at_15hz_median_depth": ratio_for_cutoff(c_w, c_seabed, h["median"])})
        out["classes"][int(k)] = e
    return out


def ratio_for_cutoff(c_w: float, c_seabed: float, h: float) -> float | None:
    """Seabed-to-water sound speed ratio at which f_1 = 15 Hz at depth h (None where no ratio gives it)."""
    s = c_w / (4.0 * h * F_HZ)               # sqrt(1 - (c_w/c_b)^2) needed
    if s >= 1.0:
        return None
    return (c_w / math.sqrt(1.0 - s * s)) / c_seabed


# ── records ───────────────────────────────────────────────────────────────────────────────────────────────────────

def track(r: dict) -> np.ndarray:
    """Positions at steps 0..n as an array (n + 1, 3); a record with every fourth position is interpolated linearly
    (the up to three steps after the last stored position are not recovered)."""
    if "pos" in r and r["pos"] is not None:
        return np.asarray(r["pos"], float)
    p4 = np.asarray(r["pos4"], float)
    n = 4 * (len(p4) - 1)
    t = np.arange(n + 1) / 4.0
    return np.column_stack([np.interp(t, np.arange(len(p4)), p4[:, k]) for k in range(3)])


def first_seen(tr: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """For every cell of the coverage grid, the first step at which the track is within the capture radius
    (horizontal distance), or a large number. Every second position is used (1 km apart at most)."""
    idx = np.arange(0, len(tr), 2)
    px, py = tr[idx, 0].astype(np.float32), tr[idx, 1].astype(np.float32)
    hit = (gx[:, None] - px[None, :]) ** 2 + (gy[:, None] - py[None, :]) ** 2 <= RADIUS_M ** 2
    first = np.where(hit.any(axis=1), idx[hit.argmax(axis=1)], 10 ** 6)
    return first


def cover_grid(xs: float, ys: float):
    gx = (np.arange(int(round(xs / GRID_M))) + 0.5) * GRID_M
    gy = (np.arange(int(round(ys / GRID_M))) + 0.5) * GRID_M
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    return X.ravel().astype(np.float32), Y.ravel().astype(np.float32)


def coverage(run: dict, site: str, M: dict) -> dict:
    """Coverage of the episodes of one record at one site: the mean over the episodes without capture before step n
    of the share of the domain within the capture radius of the track up to step n, for n in COVER_STEPS and as a
    curve; and the share newly covered in the 24 h before and after step 692."""
    m = M[site]
    gx, gy = cover_grid(float(m["x"][-1]), float(m["y"][-1]))
    ncell = len(gx)
    steps = np.arange(0, pr.LIMIT + 1)
    tot = np.zeros(len(steps))
    cnt = np.zeros(len(steps))
    new_before, new_after = [], []
    for i in range(100):
        r = run[(site, i)]
        tr = track(r)
        first = first_seen(tr, gx, gy)
        n = len(tr) - 1                                   # steps stored (a final record may lack up to three)
        cum = np.cumsum(np.bincount(first[first <= n], minlength=n + 1)) / ncell * 100.0
        upto = r["steps"] if "pos" in r and r["pos"] is not None else n
        tot[:upto + 1] += cum[:upto + 1]
        cnt[:upto + 1] += 1
        if r["steps"] >= pr.LIMIT - 1 and n >= 864:
            new_before.append(cum[BAT_STEP - 1] - cum[BAT_STEP - 1 - BAT_WINDOW])
            new_after.append(cum[min(n, BAT_STEP - 1 + BAT_WINDOW)] - cum[BAT_STEP - 1])
    out = {"curve": [float(tot[k] / cnt[k]) if cnt[k] else None for k in range(len(steps))], "running": cnt.astype(int).tolist()}
    for n in COVER_STEPS:
        k = min(n, 864)                                   # the last stored position of a final record is step 864
        out[str(n)] = {"mean_pct": float(tot[k] / cnt[k]) if cnt[k] else None, "episodes": int(cnt[k])}
    out["new_before_pct"], out["new_after_pct"], out["n_full"] = (float(np.mean(new_before)) if new_before else None,
                                                                 float(np.mean(new_after)) if new_after else None, len(new_before))
    return out


BAT_STEP = int(math.floor((BATTERY_H - ENVELOPE_H) * 3600.0 / STEP_S)) + 1   # first step with the input below 1: 692
BAT_WINDOW = int(round(ENVELOPE_H * 3600.0 / STEP_S))                        # 24 h = 173 steps (172.8)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z, p = 1.959964, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * p)


def holm(ps: list) -> list:
    """Holm-adjusted p-values, in the order given."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def stat(v: list) -> dict:
    v = [float(a) for a in v]
    return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "each": v} if v else {}


def horiz(a, b) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.hypot(a[..., 0] - b[..., 0], a[..., 1] - b[..., 1])


def main() -> int:
    M = site_models()
    sites = pr.SITES
    group_of = {s: g for g, ss in pr.GROUPS.items() for s in ss}
    res: dict = {"generated_by": "experiments/paper_c/paper_sites.py",
                 "design": {"frequency_hz": F_HZ, "source_level_db": SOURCE_LEVEL_DB, "noise_db": NOISE_DB, "threshold_db": THRESHOLD_DB,
                            "loss_limit_db": SOURCE_LEVEL_DB - NOISE_DB - THRESHOLD_DB, "input_clip_db": CLIP_DB,
                            "battery_h": BATTERY_H, "battery_input_envelope_h": ENVELOPE_H, "step_s": STEP_S,
                            "battery_input_constant_h": BATTERY_H - ENVELOPE_H, "battery_input_first_step_below_one": BAT_STEP,
                            "capture_radius_m": RADIUS_M, "episode_limit_steps": pr.LIMIT}}

    res["model_sources"] = MODEL_SOURCES

    # records
    pols = [p for p in pr.policies() if p["arm"] in ARMS]
    runs = {p["label"]: pr.load(p["path"]) for p in pols}
    # the signal-to-noise ratio at every step: the policy records in use that store it for every episode
    snr_runs = {lab: run for lab, run in runs.items() if all(run[(s, i)].get("snr") is not None for s in sites for i in range(100))}
    sonar = {k: pr.method(k) for k in SONAR_METHODS}
    blind = {k: pr.method(k) for k in BLIND}
    direct = pr.method("oracle")
    res["records"] = {"nine_site_policies": [{k: p[k] for k in ("stage", "seed", "label", "final", "n")} for p in pols],
                      "per_step_signal_records": sorted(snr_runs) + list(SONAR_METHODS),
                      "policy_records_without_per_step_signal": sorted(set(runs) - set(snr_runs)),
                      "note": "final = policy at the step budget (benchmark_cur5_mismatch nominal); interim = earlier checkpoint"}
    print(f"nine-site policy records: {len(pols)} ({sum(p['final'] for p in pols)} final); with per-step signal: {len(snr_runs)}")

    S: dict = {}
    for site in sites:
        m = M[site]
        pk = pekeris(m)
        share = area_share(m)
        blocks = {int(k): int(v) for k, v in zip(*np.unique(m["code"][::10, ::10], return_counts=True))}
        order = sorted(share, key=lambda k: -share[k])
        sed = [{"class": SED_NAME.get(k, m["props"][k]["hfeva_name"].lower()), "hfeva_code": k, "blocks": blocks[k], "area_pct": share[k],
                **m["props"][k], **pk["classes"][k]} for k in order]
        e: dict = {"name": pr.SITE_NAMES[site], "group": group_of[site],
                   "depth_m": {"min": float(m["depth"].min()), "median": float(np.median(m["depth"])), "max": float(m["depth"].max())},
                   "grid": {"nodes": [len(m["x"]), len(m["y"])], "node_spacing_m": float(m["x"][1] - m["x"][0]), "sediment_block_m": m["block_m"],
                            "blocks": int(sum(blocks.values()))},
                   "sediment": sed, "c_w": pk["c_w"], "c_at_seabed": pk["c_at_seabed"], "wavelength_m": pk["wavelength_m"]}
        # share of the domain deeper than the 15 Hz cut-off depth of the most common trapping class
        trap = [s_ for s_ in sed if s_["trapped"]]
        if trap:
            gx, gy = cover_grid(float(m["x"][-1]), float(m["y"][-1]))
            dd = depth_at(m, gx, gy)
            cc = code_at(m, gx, gy)
            above = np.zeros(len(gx), bool)
            for s_ in trap:
                above |= (cc == s_["hfeva_code"]) & (dd > s_["cutoff_depth_m_at_15hz"])
            e["area_above_cutoff_pct"] = 100.0 * float(above.mean())
        else:
            e["area_above_cutoff_pct"] = 0.0
        # geometry of the 100 episodes (identical in every record)
        ep = [direct[(site, i)] for i in range(100)]
        e["source_depth_m"] = {"min": min(r["source_m"][2] for r in ep), "max": max(r["source_m"][2] for r in ep)}
        e["start_depth_m"] = {"min": min(r["start_m"][2] for r in ep), "max": max(r["start_m"][2] for r in ep)}
        e["start_range_km"] = {"min": min(r["start_range_m"] for r in ep) / 1e3, "median": float(np.median([r["start_range_m"] for r in ep])) / 1e3}
        e["source_sediment"] = {SED_NAME.get(int(k), str(k)): int(v) for k, v in
                                zip(*np.unique(code_at(m, [r["source_m"][0] for r in ep], [r["source_m"][1] for r in ep]), return_counts=True))}

        # nine-site policies
        cap, det, epdet, capnodet, failnodet, firstkm, cap692 = [], [], [], [], [], [], []
        cov = {str(n): [] for n in COVER_STEPS}
        curves, newb, newa = [], [], []
        late = {"before": 0, "after": 0, "captures": 0, "episodes": 0}
        for p in pols:
            run = runs[p["label"]]
            rs = [run[(site, i)] for i in range(100)]
            ok = [r for r in rs if r["success"]]
            cap.append(100.0 * len(ok) / 100)
            det.append(100.0 * sum(r["n_detected"] for r in rs) / sum(r["steps"] for r in rs))
            epdet.append(100.0 * sum(r["n_detected"] > 0 for r in rs) / 100)
            capnodet.append(100.0 * sum(r["n_detected"] == 0 for r in ok) / len(ok) if ok else float("nan"))
            fail = [r for r in rs if not r["success"]]
            failnodet.append(100.0 * sum(r["n_detected"] == 0 for r in fail) / len(fail) if fail else float("nan"))
            cap692.append(100.0 * sum(r["steps"] < BAT_STEP for r in ok) / 100)
            late["before"] += sum(BAT_STEP - BAT_WINDOW <= r["steps"] < BAT_STEP for r in ok)
            late["after"] += sum(r["steps"] >= BAT_STEP for r in ok)
            late["captures"] += len(ok)
            late["episodes"] += 100
            for r in rs:
                k = r["first_detection_step"]
                if k is not None:
                    tr = track(r)
                    firstkm.append(float(horiz(tr[min(k, len(tr) - 1)], r["source_m"])) / 1e3)
            c = coverage(run, site, M)
            for n in COVER_STEPS:
                if c[str(n)]["mean_pct"] is not None and c[str(n)]["episodes"] >= 5:
                    cov[str(n)].append(c[str(n)]["mean_pct"])
            curves.append(c["curve"])
            if c["new_before_pct"] is not None:
                newb.append(c["new_before_pct"])
                newa.append(c["new_after_pct"])
        cur = np.array([[np.nan if v is None else v for v in c] for c in curves], float)
        with warnings.catch_warnings():                    # a step that no episode reaches has no mean
            warnings.simplefilter("ignore")
            mean_curve = np.nanmean(cur, axis=0)
        e["policies"] = {"capture_pct": stat(cap), "steps_with_detection_pct": stat(det), "episodes_with_detection_pct": stat(epdet),
                         "captures_without_detection_pct": stat([v for v in capnodet if v == v]),
                         "failures_without_detection_pct": stat([v for v in failnodet if v == v]),
                         "capture_before_step_692_pct": stat(cap692),
                         "first_detection_range_km": ({"median": float(np.median(firstkm)), "p10": float(np.percentile(firstkm, 10)),
                                                       "p90": float(np.percentile(firstkm, 90)), "n": len(firstkm)} if firstkm else {"n": 0}),
                         "coverage_pct": {n: stat(v) for n, v in cov.items()},
                         "coverage_curve_pct": [None if v != v else float(v) for v in mean_curve],
                         "_curves": cur,
                         "new_area_24h_before_step_692_pct": stat(newb), "new_area_24h_after_step_692_pct": stat(newa),
                         "captures_24h_before_step_692": late["before"], "captures_from_step_692": late["after"],
                         "captures": late["captures"], "episodes": late["episodes"]}

        # reference methods without sonar
        e["methods"] = {}
        for k, run in blind.items():
            rs = [run[(site, i)] for i in range(100)]
            ok = [r for r in rs if r["success"]]
            c = coverage(run, site, M)
            lo, hi = wilson(len(ok), 100)
            e["methods"][k] = {"capture_pct": 100.0 * len(ok) / 100, "wilson95": [lo, hi],
                               "capture_before_step_692_pct": 100.0 * sum(r["steps"] < BAT_STEP for r in ok) / 100,
                               "captures_24h_before_step_692": sum(BAT_STEP - BAT_WINDOW <= r["steps"] < BAT_STEP for r in ok),
                               "captures_from_step_692": sum(r["steps"] >= BAT_STEP for r in ok),
                               "coverage_pct": {str(n): c[str(n)] for n in COVER_STEPS}, "coverage_curve_pct": c["curve"],
                               "running": c["running"],
                               "new_area_24h_before_step_692_pct": c["new_before_pct"], "new_area_24h_after_step_692_pct": c["new_after_pct"],
                               "episodes_at_limit": c["n_full"]}
        for k, run in sonar.items():
            rs = [run[(site, i)] for i in range(100)]
            e["methods"][k] = {"capture_pct": 100.0 * sum(r["success"] for r in rs) / 100,
                               "steps_with_detection_pct": 100.0 * sum(r["n_detected"] for r in rs) / sum(r["steps"] for r in rs),
                               "episodes_with_detection_pct": 100.0 * sum(r["n_detected"] > 0 for r in rs) / 100}

        # per-step signal: the 30 dB limit of the input, and the contrasts inside the site
        clip = {"steps": 0, "below": 0, "between": 0, "at_clip": 0, "hist_steps": 0, "hist_at_clip": 0, "near_steps": 0, "near_at_clip": 0,
                "zero": 0}
        per_pol_clip, per_pol_det = [], []
        rows = []                                           # (range, snr, code set id, vehicle water depth, source id, min path depth)
        for lab, run in list(snr_runs.items()) + list(sonar.items()):
            a = b = 0
            for i in range(100):
                r = run[(site, i)]
                s = np.asarray(r["snr"], float)
                if len(s) == 0:
                    continue
                tr = track(r)[1:len(s) + 1]                 # the position after each step
                if len(tr) < len(s):                        # every fourth position stored: the last one is held (up to three steps)
                    tr = np.vstack([tr, np.repeat(tr[-1:], len(s) - len(tr), axis=0)])
                rng = horiz(tr, r["source_m"])
                if lab in snr_runs:
                    hot = s >= CLIP_DB
                    clip["steps"] += len(s)
                    clip["below"] += int((s <= THRESHOLD_DB).sum())
                    clip["zero"] += int((s <= 0.0).sum())
                    clip["between"] += int(((s > THRESHOLD_DB) & ~hot).sum())
                    clip["at_clip"] += int(hot.sum())
                    a += int(hot.sum())
                    b += len(s)
                    if len(s) >= 10:
                        w = np.convolve(hot.astype(int), np.ones(10, int), "valid") == 10
                        clip["hist_steps"] += len(w)
                        clip["hist_at_clip"] += int(w.sum())
                    near = (rng >= RADIUS_M) & (rng < NEAR_M)
                    clip["near_steps"] += int(near.sum())
                    clip["near_at_clip"] += int((hot & near).sum())
                # sediment class and water depth along the path from the source to the vehicle (21 points)
                f = np.linspace(0.0, 1.0, 21)[None, :]
                px = r["source_m"][0] + f * (tr[:, 0:1] - r["source_m"][0])
                py = r["source_m"][1] + f * (tr[:, 1:2] - r["source_m"][1])
                cc = code_at(m, px, py)
                same = (cc == cc[:, :1]).all(axis=1)
                path_code = np.where(same, cc[:, 0], -1)
                dd = depth_at(m, px, py)
                rows.append(np.column_stack([rng, s, path_code, dd[:, -1], np.full(len(s), i), dd.min(axis=1), dd.max(axis=1)]))
            if lab in snr_runs and b:
                per_pol_clip.append(100.0 * a / b)
        R = np.vstack(rows) if rows else np.zeros((0, 7))
        e["signal_input"] = {"records": len(snr_runs), "labels": sorted(snr_runs), "steps": clip["steps"],
                             "below_threshold_pct": 100.0 * clip["below"] / max(clip["steps"], 1),
                             "input_zero_pct": 100.0 * clip["zero"] / max(clip["steps"], 1),
                             "detection_below_clip_pct": 100.0 * clip["between"] / max(clip["steps"], 1),
                             "at_clip_pct": 100.0 * clip["at_clip"] / max(clip["steps"], 1),
                             "at_clip_pct_by_policy": stat(per_pol_clip),
                             "ten_step_history_at_clip_pct": 100.0 * clip["hist_at_clip"] / max(clip["hist_steps"], 1),
                             "at_clip_within_10km_pct": 100.0 * clip["near_at_clip"] / max(clip["near_steps"], 1),
                             "steps_within_10km": clip["near_steps"]}
        e["_rows"] = R
        S[site] = e
        pol = e["policies"]
        print(f"{site:13s} depth {e['depth_m']['min']:.0f}-{e['depth_m']['max']:.0f} (median {e['depth_m']['median']:.0f}) m; "
              + ", ".join(f"{s_['class']} {s_['area_pct']:.0f}%" + (f" f1 {s_['f1_hz_at_median_depth']:.1f} Hz" if s_["trapped"] else " no trapped mode") for s_ in sed)
              + f"; detection {pol['steps_with_detection_pct']['mean']:.1f}% of steps ({pol['steps_with_detection_pct']['min']:.1f}-{pol['steps_with_detection_pct']['max']:.1f});"
              f" at 30 dB {e['signal_input']['at_clip_pct']:.0f}%; capture {pol['capture_pct']['mean']:.1f} ({pol['capture_pct']['min']:.0f}-{pol['capture_pct']['max']:.0f}),"
              f" random walk {e['methods']['crw']['capture_pct']:.0f}, spiral {e['methods']['spiral']['capture_pct']:.0f}, lawnmower {e['methods']['lawnmower']['capture_pct']:.0f}")

    # ── contrasts inside one site, at matched range ────────────────────────────────────────────────────────────────
    def contrast(R: np.ndarray, mask_a, mask_b, name_a: str, name_b: str) -> dict:
        out = {}
        for nm, mk in ((name_a, mask_a), (name_b, mask_b)):
            near = mk & (R[:, 0] < NEAR_M)
            d = {"steps_within_10km": int(near.sum()),
                 "detected_within_10km_pct": 100.0 * float((R[near, 1] > THRESHOLD_DB).mean()) if near.any() else None,
                 "median_snr_within_10km_db": float(np.median(R[near, 1])) if near.any() else None,
                 "source_positions_within_10km": int(len(np.unique(R[near, 4]))),
                 "water_depth_m": [float(R[near, 5].min()), float(R[near, 6].max())] if near.any() else None,
                 "farthest_detection_km": float(R[mk & (R[:, 1] > THRESHOLD_DB), 0].max()) / 1e3 if (mk & (R[:, 1] > THRESHOLD_DB)).any() else None,
                 "by_range": []}
            for lo, hi in zip(RANGE_BINS_KM[:-1], RANGE_BINS_KM[1:]):
                b = mk & (R[:, 0] >= lo * 1e3) & (R[:, 0] < hi * 1e3)
                d["by_range"].append({"km": [lo, hi], "steps": int(b.sum()),
                                      "detected_pct": 100.0 * float((R[b, 1] > THRESHOLD_DB).mean()) if b.any() else None,
                                      "snr_q25_q50_q75_db": [float(v) for v in np.percentile(R[b, 1], [25, 50, 75])] if b.any() else None,
                                      "at_clip_pct": 100.0 * float((R[b, 1] >= CLIP_DB).mean()) if b.any() else None})
            out[nm] = d
        return out

    C: dict = {}
    for site, a, b in (("yellow_sea", 9, 23), ("nw_australia", 3, 23), ("celtic_sea", 3, 9)):
        R = S[site]["_rows"]
        C[site] = contrast(R, R[:, 2] == a, R[:, 2] == b, SED_NAME[a], SED_NAME[b])
        C[site]["mixed_path_steps_within_10km"] = int(((R[:, 2] == -1) & (R[:, 0] < NEAR_M)).sum())
        # capture by the sediment class at the source, nine-site policies
        m = M[site]
        ep = [direct[(site, i)] for i in range(100)]
        src_code = code_at(m, [r["source_m"][0] for r in ep], [r["source_m"][1] for r in ep])
        for k in (a, b):
            ids = [i for i in range(100) if src_code[i] == k]
            n = len(ids) * len(pols)
            c = sum(runs[p["label"]][(site, i)]["success"] for p in pols for i in ids)
            C[site][SED_NAME[k]]["source_positions"] = len(ids)
            C[site][SED_NAME[k]]["capture_pct_source_over_class"] = 100.0 * c / n if n else None
            C[site][SED_NAME[k]]["capture_pct_by_policy"] = stat([100.0 * sum(runs[p["label"]][(site, i)]["success"] for i in ids) / len(ids)
                                                                  for p in pols]) if ids else {}
            for meth in BLIND:
                C[site][SED_NAME[k]][f"capture_pct_{meth}"] = (100.0 * sum(blind[meth][(site, i)]["success"] for i in ids) / len(ids)) if ids else None
    # North Sea: one sediment class; water depth along the path against the 15 Hz cut-off depth
    R = S["north_sea"]["_rows"]
    hcut = S["north_sea"]["sediment"][0]["cutoff_depth_m_at_15hz"]
    C["north_sea"] = contrast(R, R[:, 5] > hcut, R[:, 6] < hcut, "deeper_than_cutoff", "shallower_than_cutoff")
    C["north_sea"]["cutoff_depth_m"] = hcut
    ep = [direct[("north_sea", i)] for i in range(100)]
    sd = depth_at(M["north_sea"], [r["source_m"][0] for r in ep], [r["source_m"][1] for r in ep])
    for nm, ids in (("deeper_than_cutoff", [i for i in range(100) if sd[i] > hcut]), ("shallower_than_cutoff", [i for i in range(100) if sd[i] <= hcut])):
        C["north_sea"][nm]["source_positions"] = len(ids)
        C["north_sea"][nm]["capture_pct_source_in_depth_class"] = 100.0 * sum(runs[p["label"]][("north_sea", i)]["success"] for p in pols for i in ids) / max(len(ids) * len(pols), 1)
        C["north_sea"][nm]["episodes_with_detection_pct_sonar_methods"] = 100.0 * sum(sonar[k][("north_sea", i)]["n_detected"] > 0 for k in ("lawnmower_gradient", "contact_investigation") for i in ids) / max(2 * len(ids), 1)
    # Persian Gulf: signal-to-noise ratio at 1.5 to 3 km and nearest approach to the threshold
    R = S["persian_gulf"]["_rows"]
    near = R[:, 0] < 3000.0
    C["persian_gulf"] = {"steps": int(len(R)), "steps_with_detection": int((R[:, 1] > THRESHOLD_DB).sum()),
                         "highest_snr_db": float(R[:, 1].max()),
                         "steps_within_3km": int(near.sum()),
                         "snr_within_3km_q10_q50_q90_db": [float(v) for v in np.percentile(R[near, 1], [10, 50, 90])] if near.any() else None}
    res["contrasts"] = C
    for site in ("yellow_sea", "nw_australia", "celtic_sea", "north_sea"):
        ks = [k for k in C[site] if isinstance(C[site][k], dict)]
        print(site, "; ".join(f"{k}: {C[site][k]['detected_within_10km_pct']:.1f}% of {C[site][k]['steps_within_10km']} steps, "
                              f"{C[site][k]['source_positions_within_10km']} source positions, farthest {C[site][k]['farthest_detection_km']}" for k in ks))
    print("persian_gulf", C["persian_gulf"])

    # ── groups ────────────────────────────────────────────────────────────────────────────────────────────────────
    G: dict = {}
    five = pr.GROUPS["gravel"] + pr.GROUPS["shallow"]
    for g, ss in list(pr.GROUPS.items()) + [("five", five), ("all", sites)]:
        d: dict = {"sites": ss}
        per_pol_cap = [100.0 * sum(runs[p["label"]][(s, i)]["success"] for s in ss for i in range(100)) / (100 * len(ss)) for p in pols]
        per_pol_det = [100.0 * sum(runs[p["label"]][(s, i)]["n_detected"] for s in ss for i in range(100))
                       / sum(runs[p["label"]][(s, i)]["steps"] for s in ss for i in range(100)) for p in pols]
        per_pol_692 = [100.0 * sum(runs[p["label"]][(s, i)]["success"] and runs[p["label"]][(s, i)]["steps"] < BAT_STEP for s in ss for i in range(100)) / (100 * len(ss)) for p in pols]
        d["policies"] = {"capture_pct": stat(per_pol_cap), "steps_with_detection_pct": stat(per_pol_det), "capture_before_step_692_pct": stat(per_pol_692),
                         "site_capture_pct_range": [min(S[s]["policies"]["capture_pct"]["min"] for s in ss), max(S[s]["policies"]["capture_pct"]["max"] for s in ss)],
                         "site_detection_pct_range": [min(S[s]["policies"]["steps_with_detection_pct"]["min"] for s in ss),
                                                      max(S[s]["policies"]["steps_with_detection_pct"]["max"] for s in ss)],
                         "captures_24h_before_step_692": sum(S[s]["policies"]["captures_24h_before_step_692"] for s in ss),
                         "captures_from_step_692": sum(S[s]["policies"]["captures_from_step_692"] for s in ss),
                         "captures": sum(S[s]["policies"]["captures"] for s in ss), "episodes": sum(S[s]["policies"]["episodes"] for s in ss)}
        ok = [r for p in pols for s in ss for i in range(100) if (r := runs[p["label"]][(s, i)])["success"]]
        fail = [r for p in pols for s in ss for i in range(100) if not (r := runs[p["label"]][(s, i)])["success"]]
        d["policies"]["captures_without_detection_pct"] = 100.0 * sum(r["n_detected"] == 0 for r in ok) / len(ok) if ok else None
        d["policies"]["failures_without_detection_pct"] = 100.0 * sum(r["n_detected"] == 0 for r in fail) / len(fail) if fail else None
        d["policies"]["failures"] = len(fail)
        for n in COVER_STEPS:
            v = [x for s in ss for x in S[s]["policies"]["coverage_pct"][str(n)].get("each", [])]
            d["policies"][f"coverage_{n}_pct"] = float(np.mean(v)) if v else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gc = np.nanmean(np.stack([S[s]["policies"]["_curves"] for s in ss]), axis=0)      # policies x steps, mean over sites
            d["policies"]["coverage_curve_pct"] = {"mean": [None if v != v else float(v) for v in np.nanmean(gc, axis=0)],
                                                   "min": [None if v != v else float(v) for v in np.nanmin(gc, axis=0)],
                                                   "max": [None if v != v else float(v) for v in np.nanmax(gc, axis=0)]}
        nb = [x for s in ss for x in S[s]["policies"]["new_area_24h_before_step_692_pct"].get("each", [])]
        na = [x for s in ss for x in S[s]["policies"]["new_area_24h_after_step_692_pct"].get("each", [])]
        d["policies"]["new_area_24h_before_step_692_pct"] = float(np.mean(nb)) if nb else None
        d["policies"]["new_area_24h_after_step_692_pct"] = float(np.mean(na)) if na else None
        d["methods"] = {}
        for k in BLIND:
            n_ok = sum(blind[k][(s, i)]["success"] for s in ss for i in range(100))
            d["methods"][k] = {"capture_pct": 100.0 * n_ok / (100 * len(ss)), "wilson95": list(wilson(n_ok, 100 * len(ss))),
                               "captures_24h_before_step_692": sum(S[s]["methods"][k]["captures_24h_before_step_692"] for s in ss),
                               "captures_from_step_692": sum(S[s]["methods"][k]["captures_from_step_692"] for s in ss)}
            for n in COVER_STEPS:
                v = [(S[s]["methods"][k]["coverage_pct"][str(n)]["mean_pct"], S[s]["methods"][k]["coverage_pct"][str(n)]["episodes"]) for s in ss]
                v = [a for a, b in v if a is not None and b >= 5]
                d["methods"][k][f"coverage_{n}_pct"] = float(np.mean(v)) if len(v) == len(ss) else None
            run_min = np.min([S[s]["methods"][k]["running"] for s in ss], axis=0)
            cv = np.mean([[np.nan if v is None else v for v in S[s]["methods"][k]["coverage_curve_pct"]] for s in ss], axis=0)
            d["methods"][k]["coverage_curve_pct"] = [float(v) if (m_ >= 5 and v == v) else None for v, m_ in zip(cv, run_min)]
        for k in SONAR_METHODS:
            d["methods"][k] = {"capture_pct": float(np.mean([S[s]["methods"][k]["capture_pct"] for s in ss]))}
        # each policy against the correlated random walk on the same episodes: exact McNemar test, with the Holm
        # correction over the policies of the group (the family of sections_new/meth_measures.tex)
        each = []
        for p in pols:
            b = sum(blind["crw"][(s, i)]["success"] and not runs[p["label"]][(s, i)]["success"] for s in ss for i in range(100))
            c = sum(runs[p["label"]][(s, i)]["success"] and not blind["crw"][(s, i)]["success"] for s in ss for i in range(100))
            each.append({"label": p["label"], "walk_only": b, "policy_only": c, "p": mcnemar_p(b, c)})
        for q, adj in zip(each, holm([q["p"] for q in each])):
            q["p_holm"] = adj
        below = sum(q["p_holm"] < 0.05 and q["walk_only"] > q["policy_only"] for q in each)
        above = sum(q["p_holm"] < 0.05 and q["policy_only"] > q["walk_only"] for q in each)
        d["policies_against_random_walk"] = {"significantly_below": below, "significantly_above": above,
                                             "not_distinguished": len(each) - below - above, "each": each}
        d["signal_input"] = {"at_clip_pct_range": [min(S[s]["signal_input"]["at_clip_pct"] for s in ss), max(S[s]["signal_input"]["at_clip_pct"] for s in ss)]}
        G[g] = d
    res["groups"] = G
    for g in G:
        pg = G[g]["policies"]
        print(f"group {g:11s} capture {pg['capture_pct']['mean']:.1f} ({pg['capture_pct']['min']:.1f}-{pg['capture_pct']['max']:.1f}), walk {G[g]['methods']['crw']['capture_pct']:.1f},"
              f" spiral {G[g]['methods']['spiral']['capture_pct']:.1f}, lawnmower {G[g]['methods']['lawnmower']['capture_pct']:.1f}; against walk: {G[g]['policies_against_random_walk']['significantly_below']} below,"
              f" {G[g]['policies_against_random_walk']['significantly_above']} above, {G[g]['policies_against_random_walk']['not_distinguished']} level;"
              f" coverage 200/400/865: {pg['coverage_200_pct']}, {pg['coverage_400_pct']}, {pg['coverage_865_pct']}; lawnmower {G[g]['methods']['lawnmower']['coverage_200_pct']}, {G[g]['methods']['lawnmower']['coverage_400_pct']};"
              f" captures 24 h before/after step {BAT_STEP}: {pg['captures_24h_before_step_692']}/{pg['captures_from_step_692']} (walk {G[g]['methods']['crw']['captures_24h_before_step_692']}/{G[g]['methods']['crw']['captures_from_step_692']});"
              f" new area {pg['new_area_24h_before_step_692_pct']}, {pg['new_area_24h_after_step_692_pct']}")

    # detectable areas of an earlier calculation (not the benchmark setting)
    aud = json.loads((HERE / "output" / "cur5_audible_area.json").read_text())
    res["detectable_area_stage2_fields"] = {"source": "output/cur5_audible_area.json",
                                            "grid": "range-independent Stage 2 fields (flat seabed at the median depth, most common sediment class), "
                                                    "20 episodes per site. The file and its logs record no solver grid; they are dated 9 Nov 2026, the day before the "
                                                    "6.25 m by 100 m shelf grid entered the configurations, so the grid is 12.5 m by 200 m by inference. "
                                                    "Not the benchmark setting; not used in the text",
                                            "best_depth_pct": {s: aud["sites"][s]["best_depth_pct"] for s in sites},
                                            "start_depth_pct": {s: aud["sites"][s]["start_depth_pct"] for s in sites}}

    for s in sites:
        del S[s]["_rows"], S[s]["policies"]["_curves"]
    res["sites"] = S
    res["claims"] = claims(res)
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", OUT_JSON)
    write_macros(res)
    print("\nstatements of the text against the records (all must be true):")
    for k, v in res["claims"].items():
        print(f"  {'ok  ' if v else 'FAIL'} {k}")
    return 0


def claims(res: dict) -> dict:
    """Every qualitative statement of sections_new/res_sites_dependence.tex, meth_seabed.tex and limitations.tex as a
    test on the numbers. A False after a re-run on new records means the sentence must be rewritten."""
    S, G, C = res["sites"], res["groups"], res["contrasts"]
    rare, two, deep = pr.GROUPS["shallow"], pr.GROUPS["gravel"], pr.GROUPS["deep"]
    others = [s for s in S if s not in two]
    c = {}
    c["North Sea, Yellow Sea, Persian Gulf: a detection on under 10 % of steps under every nine-site policy"] = \
        all(S[s]["policies"]["steps_with_detection_pct"]["max"] < 10 for s in rare)
    c["Persian Gulf: no step with a detection in any per-step record"] = C["persian_gulf"]["steps_with_detection"] == 0
    c["Persian Gulf: no detection in any nine-site policy record"] = S["persian_gulf"]["policies"]["steps_with_detection_pct"]["max"] == 0
    c["Celtic Sea, North-west Australia: a detection on more steps than at the Grand Banks under every policy"] = \
        min(S[s]["policies"]["steps_with_detection_pct"]["min"] for s in two) > S["grand_banks"]["policies"]["steps_with_detection_pct"]["max"]
    c["Celtic Sea, North-west Australia: ratio at the 30 dB limit on more steps than at each of the other seven sites"] = \
        min(S[s]["signal_input"]["at_clip_pct"] for s in two) > max(S[s]["signal_input"]["at_clip_pct"] for s in others)
    c["deep sites: every nine-site policy above 95 % capture at every site"] = all(S[s]["policies"]["capture_pct"]["min"] > 95 for s in deep)
    c["spiral and lawnmower: at least 98 % capture at every site"] = all(S[s]["methods"][k]["capture_pct"] >= 98 for s in S for k in ("spiral", "lawnmower"))
    c["three deep sites and Grand Banks: every nine-site policy above the correlated random walk at every site"] = \
        all(S[s]["policies"]["capture_pct"]["min"] > S[s]["methods"]["crw"]["capture_pct"] for s in deep + ["grand_banks"])
    c["each of the other five sites: at least one nine-site policy at or below the correlated random walk"] = \
        all(S[s]["policies"]["capture_pct"]["min"] <= S[s]["methods"]["crw"]["capture_pct"] for s in two + rare)
    c["five sites: no nine-site policy significantly above the correlated random walk"] = G["five"]["policies_against_random_walk"]["significantly_above"] == 0
    c["five sites: mean capture of the nine-site policies below the correlated random walk"] = \
        G["five"]["policies"]["capture_pct"]["mean"] < G["five"]["methods"]["crw"]["capture_pct"]
    c["three sites: more than half of captures without a detection, and more than 90 % of failures"] = \
        G["shallow"]["policies"]["captures_without_detection_pct"] > 50 and G["shallow"]["policies"]["failures_without_detection_pct"] > 90
    c["three sites: coverage of the policies within 5 points of the lawnmower after 200 steps"] = \
        abs(G["shallow"]["policies"]["coverage_200_pct"] - G["shallow"]["methods"]["lawnmower"]["coverage_200_pct"]) < 5
    c["three sites: coverage of the policies below the lawnmower and the random walk after 400 steps"] = \
        G["shallow"]["policies"]["coverage_400_pct"] < min(G["shallow"]["methods"]["lawnmower"]["coverage_400_pct"], G["shallow"]["methods"]["crw"]["coverage_400_pct"])
    c["three sites: coverage of the policies below the random walk at the episode limit"] = \
        G["shallow"]["policies"]["coverage_865_pct"] < G["shallow"]["methods"]["crw"]["coverage_865_pct"]
    c["Celtic Sea, North-west Australia: coverage of the policies below the random walk at the episode limit"] = \
        G["gravel"]["policies"]["coverage_865_pct"] < G["gravel"]["methods"]["crw"]["coverage_865_pct"]
    c["Yellow Sea: detection over sand above 90 % and over clay below 5 % within 10 km"] = \
        C["yellow_sea"]["sand"]["detected_within_10km_pct"] > 90 and C["yellow_sea"]["clay"]["detected_within_10km_pct"] < 5
    c["Yellow Sea: water depth of the sand and clay paths overlaps (within 5 m at both ends)"] = \
        abs(C["yellow_sea"]["sand"]["water_depth_m"][0] - C["yellow_sea"]["clay"]["water_depth_m"][0]) < 5 and \
        abs(C["yellow_sea"]["sand"]["water_depth_m"][1] - C["yellow_sea"]["clay"]["water_depth_m"][1]) < 5
    c["North-west Australia: detection over gravel above 90 % and over clay below 5 % within 10 km"] = \
        C["nw_australia"]["gravel"]["detected_within_10km_pct"] > 90 and (C["nw_australia"]["clay"]["detected_within_10km_pct"] or 0) < 5
    c["Celtic Sea: detection above 95 % within 10 km over both gravel and sand"] = \
        min(C["celtic_sea"]["gravel"]["detected_within_10km_pct"], C["celtic_sea"]["sand"]["detected_within_10km_pct"]) > 95
    c["North Sea: detection above 50 % deeper than the cut-off depth and below 5 % in shallower water, within 10 km"] = \
        (C["north_sea"]["deeper_than_cutoff"]["detected_within_10km_pct"] or 0) > 50 and (C["north_sea"]["shallower_than_cutoff"]["detected_within_10km_pct"] or 0) < 5
    c["five sites: over twice as many captures from step 692 as in the 24 h before it (nine-site policies)"] = \
        G["five"]["policies"]["captures_from_step_692"] > 2 * G["five"]["policies"]["captures_24h_before_step_692"]
    c["five sites: fewer captures from step 692 than in the 24 h before it for the correlated random walk"] = \
        G["five"]["methods"]["crw"]["captures_from_step_692"] < G["five"]["methods"]["crw"]["captures_24h_before_step_692"]
    c["five sites: more new area in the 24 h from step 692 than in the 24 h before (episodes without capture)"] = \
        (G["five"]["policies"]["new_area_24h_after_step_692_pct"] or 0) > 2 * (G["five"]["policies"]["new_area_24h_before_step_692_pct"] or 1e9)
    c["scripted gradient climb above the mean of the nine-site policies at the Celtic Sea and North-west Australia"] = \
        all(S[s]["methods"]["gradient"]["capture_pct"] > S[s]["policies"]["capture_pct"]["mean"] for s in two)
    c["Grand Banks and Yellow Sea sand: one trapped mode at 15 Hz; North Sea median depth: none"] = \
        S["grand_banks"]["sediment"][0]["modes_at_15hz_median_depth"] == 1 and S["north_sea"]["sediment"][0]["modes_at_15hz_median_depth"] == 0 \
        and [x for x in S["yellow_sea"]["sediment"] if x["class"] == "sand"][0]["modes_at_15hz_median_depth"] == 1
    c["30 Hz above the cut-off over the whole North Sea domain (cut-off depth below the shallowest node)"] = \
        S["north_sea"]["sediment"][0]["cutoff_depth_m_at_15hz"] / 2.0 < S["north_sea"]["depth_m"]["min"]
    return c


# ── macros ────────────────────────────────────────────────────────────────────────────────────────────────────────

def num(v: float, d: int = 0) -> str:
    """A number for the text: d decimals, a true minus sign, no negative zero."""
    s = f"{v:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def rng(lo: float, hi: float, d: int = 0) -> str:
    a, b = num(lo, d), num(hi, d)
    return a if a == b else f"{a} to {b}"


def count(n: int) -> str:
    # 22 Nov 2026 (seventh review): one convention for the paper: no separator below 10000, a thin space from 10000
    return f"{n:,}".replace(",", "" if abs(n) < 10000 else "\\,")


WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "13", "14", "15", "16", "17", "18", "19", "20"]


def write_macros(res: dict) -> None:
    S, G, C = res["sites"], res["groups"], res["contrasts"]
    L = ["% generated by experiments/paper_c/paper_sites.py; do not edit",
         "% site dependence of the benchmark: seabed as run, Pekeris cut-off, detection, coverage and capture per site"]

    names: set = set()

    def add(name: str, value: str, comment: str = "") -> None:
        assert name.isalpha() and name not in names, name
        names.add(name)
        L.append(f"\\newcommand{{\\pst{name}}}{{{value}\\xspace}}" + (f"  % {comment}" if comment else ""))

    pols = res["records"]["nine_site_policies"]
    n_int = sum(not p["final"] for p in pols)
    add("PolN", str(len(pols)), "generalised policy records used (Stage 2, 3, 4a, 4b)")
    add("PolNWord", WORDS[len(pols)] if len(pols) < len(WORDS) else str(len(pols)), "the same as a word")
    add("PolFinalN", str(len(pols) - n_int), "of which records of the policy at the step budget")
    add("PolInterimN", str(n_int), "of which records of an earlier checkpoint")
    n_sig = S["atl3"]["signal_input"]["records"]
    L.append("\\newcommand{\\pstInterimNote}{" + (f"Of the {len(pols)} policy records, {n_int} {'is' if n_int == 1 else 'are'} of a checkpoint taken "
                                                 "before the end of training." if n_int else "") + "}"
             "  % a sentence for a caption; empty once every record is of a final policy")
    # the stages of the records without the series, named in the caption ("one Stage 3 record")
    no_sig = [p for p in pols if p["label"] not in S["atl3"]["signal_input"]["labels"]]
    assert len(no_sig) == len(pols) - n_sig, (len(no_sig), len(pols), n_sig)
    stage_name = {"S2": "Stage~2", "S3": "Stage~3", "S4a": "Stage~4A", "S4b": "Stage~4B"}
    # 22 Nov 2026: the sentence names the policies, not the records that hold them (one sentence, under 25 words)
    which = (f"; the SNR was not recorded for one {stage_name[no_sig[0]['stage']]} policy" if len(no_sig) == 1 else
             "; the SNR was not recorded for policies of " + ", ".join(sorted({stage_name[p["stage"]] for p in no_sig})) if no_sig else "")
    L.append("\\newcommand{\\pstSignalNote}{" + (f"Panels using the SNR at each step cover {n_sig} of the {len(pols)} multi-site policies{which}."
                                                if n_sig < len(pols) else "") + "}"
             "  % a sentence for a caption; empty once every policy record stores the ratio at every step")
    add("SignalN", str(n_sig), "generalised policy records with the signal-to-noise ratio at every step")
    add("BatStep", str(res["design"]["battery_input_first_step_below_one"]), "first step at which the battery input is below its limit")
    add("BatConstH", num(res["design"]["battery_input_constant_h"]), "hours for which the battery input is constant")
    add("BatWindowSteps", str(BAT_WINDOW), "steps in 24 h")
    add("LossLimit", num(res["design"]["loss_limit_db"]), "propagation loss at the detection threshold (dB)")
    for n, w in zip(COVER_STEPS, ("Two", "Four", "End")):
        add(f"CovHours{w}", num(min(n, 864) * STEP_S / 3600.0), f"elapsed time at {n} steps (h)")
    L.append("% sediment classes as run (marlin/ocean/sediment.py): sound speed ratio, density (g/cm3), attenuation (dB per wavelength)")
    seen = {}
    for e in S.values():
        for x in e["sediment"]:
            seen[x["class"]] = x
    for nm, x in seen.items():
        K = nm.capitalize()
        add(f"{K}Ratio", f"{x['ratio']:.3f}", f"{nm}: seabed-to-water sound speed ratio")
        add(f"{K}Density", f"{1000.0 * x['density_g_cm3']:.0f}", "density (kg/m3)")
        add(f"{K}Atten", f"{x['attenuation_db_per_wavelength']:.3f}", "attenuation (dB per wavelength)")
    for s, k in KEY.items():
        e = S[s]
        pol = e["policies"]
        L.append(f"% {e['name']}")
        add(f"{k}DepthMin", num(e["depth_m"]["min"]), "water depth at the grid nodes (m)")
        add(f"{k}DepthMed", num(e["depth_m"]["median"]))
        add(f"{k}DepthMax", num(e["depth_m"]["max"]))
        sed = e["sediment"]
        # every class with its share, "clay 100" where one class covers the domain
        add(f"{k}Sed", ", ".join(f"{x['class']} {num(x['area_pct'])}" for x in sed), "sediment classes (share of the domain, %)")
        trap = [x for x in sed if x["trapped"]]
        add(f"{k}Cut", ", ".join(num(x["f1_hz_at_median_depth"], 1) if x["trapped"] else "--" for x in sed),
            "first-mode cut-off at the median depth (Hz) per class in the order of the sediment column; -- where the seabed is slower than water")
        if trap:
            add(f"{k}CutLo", num(min(x["f1_hz_at_deepest"] for x in trap), 1), "lowest cut-off in the domain (deepest node)")
            add(f"{k}CutHi", num(max(x["f1_hz_at_shallowest"] for x in trap), 1), "highest cut-off in the domain (shallowest node)")
            add(f"{k}Modes", WORDS[trap[0]["modes_at_15hz_median_depth"]], "trapped modes at 15 Hz at the median depth, most common trapping class")
            add(f"{k}AboveCut", num(e["area_above_cutoff_pct"]), "share of the domain where 15 Hz is above the cut-off (%)")
            if trap[0]["ratio_for_cutoff_at_15hz_median_depth"]:
                add(f"{k}RatioCut", num(trap[0]["ratio_for_cutoff_at_15hz_median_depth"], 2), "sound speed ratio at which the cut-off is 15 Hz at the median depth")
        add(f"{k}SrcDepth", rng(e["source_depth_m"]["min"], e["source_depth_m"]["max"]), "source depth over the 100 benchmark episodes (m)")
        add(f"{k}StartDepth", rng(e["start_depth_m"]["min"], e["start_depth_m"]["max"]), "vehicle start depth (m)")
        add(f"{k}Det", num(pol["steps_with_detection_pct"]["mean"], 1), "steps with a detection, mean over generalised policies (%)")
        add(f"{k}DetRange", rng(pol["steps_with_detection_pct"]["min"], pol["steps_with_detection_pct"]["max"], 1), "range over the policies")
        add(f"{k}EpDet", num(pol["episodes_with_detection_pct"]["mean"]), "episodes with at least one detection (%)")
        fd = pol["first_detection_range_km"]
        if fd.get("n", 0) >= 20:
            add(f"{k}FirstKm", num(fd["median"], 1), "median range at the first detection (km)")
        add(f"{k}Clip", num(e["signal_input"]["at_clip_pct"]), "steps with the signal-to-noise ratio at or above 30 dB (%)")
        add(f"{k}ClipNear", num(e["signal_input"]["at_clip_within_10km_pct"]), "the same within 10 km of the source")
        add(f"{k}ClipHist", num(e["signal_input"]["ten_step_history_at_clip_pct"]), "steps with all ten history values at the limit (%)")
        add(f"{k}Cap", num(pol["capture_pct"]["mean"]), "benchmark capture rate, mean over generalised policies (%)")
        add(f"{k}CapRange", rng(pol["capture_pct"]["min"], pol["capture_pct"]["max"]), "range over the policies")
        add(f"{k}Crw", num(e["methods"]["crw"]["capture_pct"]), "correlated random walk without sonar (%)")
        add(f"{k}Spiral", num(e["methods"]["spiral"]["capture_pct"]), "spiral (%)")
        add(f"{k}Lawn", num(e["methods"]["lawnmower"]["capture_pct"]), "lawnmower (%)")
        add(f"{k}Gradient", num(e["methods"]["gradient"]["capture_pct"]), "scripted gradient climb (%)")
        if s in pr.GROUPS["gravel"] + pr.GROUPS["shallow"]:
            for n, w in zip(COVER_STEPS, ("Two", "Four", "End")):
                v = pol["coverage_pct"][str(n)]
                if v:
                    add(f"{k}Cov{w}", num(v["mean"]), f"domain within 3 km of the track after {n} steps, generalised policies (%)")

    L.append("% groups of sites: Deep = ATL3, NE Pacific, Indian Ocean; Grb = Grand Banks; Two = Celtic Sea, North-west Australia;")
    L.append("% Three = North Sea, Yellow Sea, Persian Gulf; Five = Two and Three")
    for g, k in GROUP_KEY.items():
        d = G[g]
        lo, hi = d["policies"]["site_detection_pct_range"]
        add(f"{k}DetRange", rng(lo, hi, 1 if lo < 10 else 0), "steps with a detection, range over sites and policies (%)")
        lo, hi = d["policies"]["site_capture_pct_range"]
        add(f"{k}CapRange", rng(lo, hi), "capture rate, range over sites and policies (%)")
        add(f"{k}Cap", num(d["policies"]["capture_pct"]["mean"]), "capture rate, mean over policies (%)")
        add(f"{k}CapPolRange", rng(d["policies"]["capture_pct"]["min"], d["policies"]["capture_pct"]["max"], 1),
            "capture rate over the sites of the group, range over the policies (%)")
        bt = [S[s]["signal_input"]["detection_below_clip_pct"] for s in d["sites"]]
        add(f"{k}BetweenRange", rng(min(bt), max(bt)), "steps with the ratio between the 10 dB threshold and the 30 dB limit, range over the sites (%)")
        add(f"{k}Crw", num(d["methods"]["crw"]["capture_pct"]), "correlated random walk (%)")
        add(f"{k}Spiral", num(d["methods"]["spiral"]["capture_pct"]), "spiral (%)")
        add(f"{k}Lawn", num(d["methods"]["lawnmower"]["capture_pct"]), "lawnmower (%)")
        cr = [S[s]["methods"]["crw"]["capture_pct"] for s in d["sites"]]
        add(f"{k}CrwRange", rng(min(cr), max(cr)), "correlated random walk, range over the sites (%)")
        sp = [S[s]["methods"][m_]["capture_pct"] for s in d["sites"] for m_ in ("spiral", "lawnmower")]
        add(f"{k}PatternRange", rng(min(sp), max(sp)), "spiral and lawnmower, range over the sites (%)")
    t, f5, tw = G["shallow"], G["five"], G["gravel"]
    add("SpiralMin", num(min(S[s]["methods"]["spiral"]["capture_pct"] for s in S)), "lowest capture rate of the spiral at any site (%)")
    add("LawnMin", num(min(S[s]["methods"]["lawnmower"]["capture_pct"] for s in S)), "lowest capture rate of the lawnmower at any site (%)")
    add("ThreeCapNoDet", num(t["policies"]["captures_without_detection_pct"]), "North Sea, Yellow Sea, Persian Gulf: captures without any detection (%)")
    k691 = BAT_STEP - 1
    add("ThreeStallGain", num(t["policies"]["coverage_curve_pct"]["mean"][k691] - t["policies"]["coverage_curve_pct"]["mean"][400], 1),
        "three sites: rise of the covered share between step 400 and step 691 (points)")
    add("ThreeCovBat", num(t["policies"]["coverage_curve_pct"]["mean"][k691]), "three sites: covered share at step 691, generalised policies (%)")
    add("ThreeFailNoDet", num(t["policies"]["failures_without_detection_pct"]), "failed episodes without any detection (%)")
    for n, w in zip(COVER_STEPS, ("Two", "Four", "End")):
        if t["policies"][f"coverage_{n}_pct"] is not None:
            add(f"ThreeCov{w}", num(t["policies"][f"coverage_{n}_pct"]), f"three sites: domain within 3 km after {n} steps, generalised policies (%)")
        for meth, mk in (("lawnmower", "Lawn"), ("crw", "Crw"), ("spiral", "Spiral")):
            if t["methods"][meth][f"coverage_{n}_pct"] is not None:
                add(f"Three{mk}Cov{w}", num(t["methods"][meth][f"coverage_{n}_pct"]), f"the same, {meth}")
        if tw["policies"][f"coverage_{n}_pct"] is not None:
            add(f"TwoCov{w}", num(tw["policies"][f"coverage_{n}_pct"]), f"Celtic Sea, North-west Australia: the same after {n} steps, generalised policies")
        for meth, mk in (("lawnmower", "Lawn"), ("crw", "Crw")):
            if tw["methods"][meth][f"coverage_{n}_pct"] is not None:
                add(f"Two{mk}Cov{w}", num(tw["methods"][meth][f"coverage_{n}_pct"]), f"the same, {meth}")
    add("FiveCap", num(f5["policies"]["capture_pct"]["mean"]), "five sites: capture rate, mean over generalised policies (%)")
    add("FiveCapRange", rng(f5["policies"]["capture_pct"]["min"], f5["policies"]["capture_pct"]["max"]), "range over the policies")
    add("FiveCrw", num(f5["methods"]["crw"]["capture_pct"]), "five sites: correlated random walk (%)")
    add("FiveSpiral", num(f5["methods"]["spiral"]["capture_pct"]), "five sites: spiral (%)")
    w = f5["policies_against_random_walk"]
    add("FiveBelowN", WORDS[w["significantly_below"]], "policies below the random walk on the same episodes (exact McNemar test, Holm correction over the policies, 5 %)")
    add("FiveLevelN", WORDS[w["not_distinguished"]], "policies not distinguished from it")
    add("FiveAboveN", WORDS[w["significantly_above"]], "policies above it")
    for g, k in (("shallow", "Three"), ("gravel", "Two")):
        w = G[g]["policies_against_random_walk"]
        add(f"{k}BelowN", WORDS[w["significantly_below"]], "policies below the random walk over the sites of the group (exact McNemar test, Holm correction over the policies, 5 %)")
        add(f"{k}LevelN", WORDS[w["not_distinguished"]], "policies not distinguished from it")
        add(f"{k}AboveN", WORDS[w["significantly_above"]], "policies above it")
    add("TwoClipRange", rng(*tw["signal_input"]["at_clip_pct_range"]), "Celtic Sea, North-west Australia: steps at the 30 dB limit (%)")
    oth = [S[s]["signal_input"]["at_clip_pct"] for s in S if s not in pr.GROUPS["gravel"]]
    add("OtherClipRange", rng(min(oth), max(oth)), "the other seven sites: steps at the 30 dB limit (%)")
    add("TwoGradient", rng(min(S[s]["methods"]["gradient"]["capture_pct"] for s in pr.GROUPS["gravel"]),
                           max(S[s]["methods"]["gradient"]["capture_pct"] for s in pr.GROUPS["gravel"])), "scripted gradient climb at the two sites (%)")
    L.append("% the battery input limit: captures and new area in the 24 h before and from step 692 (96 h)")
    for g, k in (("five", "Five"), ("shallow", "Three"), ("gravel", "Two"), ("all", "All")):
        d = G[g]
        add(f"{k}LateBefore", str(d["policies"]["captures_24h_before_step_692"]), "captures in the 24 h before step 692, all generalised policy records")
        add(f"{k}LateAfter", str(d["policies"]["captures_from_step_692"]), "captures from step 692")
        add(f"{k}LatePoints", num(d["policies"]["capture_pct"]["mean"] - d["policies"]["capture_before_step_692_pct"]["mean"], 1), "capture rate added from step 692 (points)")
        if d["policies"]["captures_24h_before_step_692"] and d["methods"]["crw"]["captures_24h_before_step_692"]:
            add(f"{k}LateRatio", num(d["policies"]["captures_from_step_692"] / d["policies"]["captures_24h_before_step_692"], 1),
                "captures from step 692 over captures in the 24 h before, generalised policies")
            add(f"{k}CrwLateRatio", num(d["methods"]["crw"]["captures_from_step_692"] / d["methods"]["crw"]["captures_24h_before_step_692"], 1),
                "the same ratio for the correlated random walk")
        add(f"{k}CrwLateBefore", str(d["methods"]["crw"]["captures_24h_before_step_692"]), "the same for the correlated random walk")
        add(f"{k}CrwLateAfter", str(d["methods"]["crw"]["captures_from_step_692"]))
    if f5["policies"]["new_area_24h_before_step_692_pct"] is not None:
        add("FiveNewBefore", num(f5["policies"]["new_area_24h_before_step_692_pct"], 1), "five sites, episodes without capture: domain newly within 3 km in the 24 h before step 692 (%)")
        add("FiveNewAfter", num(f5["policies"]["new_area_24h_after_step_692_pct"], 1), "the same in the 24 h from step 692")
    L.append("% contrasts inside one site: steps within 10 km of the source, whole path over one sediment class")
    for site, k, a, b in (("yellow_sea", "Yellow", "sand", "clay"), ("nw_australia", "Nwa", "gravel", "clay"), ("celtic_sea", "Celtic", "gravel", "sand")):
        for nm in (a, b):
            d = C[site][nm]
            K = f"{k}{nm.capitalize()}"
            if d["detected_within_10km_pct"] is not None:
                add(f"{K}Detect", num(d["detected_within_10km_pct"], 1), f"{site}: steps with a detection, path over {nm} (%)")
                add(f"{K}Steps", count(d["steps_within_10km"]), "number of such steps")
                add(f"{K}Sources", str(d["source_positions_within_10km"]), "source positions behind them")
                add(f"{K}Snr", num(d["median_snr_within_10km_db"]), "median signal-to-noise ratio (dB)")
                add(f"{K}DepthRange", rng(*d["water_depth_m"]), "water depth along those paths (m)")
            if d["farthest_detection_km"] is not None:
                add(f"{K}Far", num(d["farthest_detection_km"]), "farthest detection (km)")
            if d.get("capture_pct_source_over_class") is not None:
                add(f"{K}Cap", num(d["capture_pct_source_over_class"]), f"capture rate of the generalised policies, source over {nm} (%)")
                add(f"{K}SrcN", str(d["source_positions"]), f"source positions over {nm}")
    y = C["yellow_sea"]
    add("YellowSandCut", num([x for x in S["yellow_sea"]["sediment"] if x["class"] == "sand"][0]["f1_hz_at_median_depth"], 1),
        "Yellow Sea: first-mode cut-off over sand at the median depth (Hz)")
    add("YellowSandShare", num([x for x in S["yellow_sea"]["sediment"] if x["class"] == "sand"][0]["area_pct"]), "Yellow Sea: share of the domain over sand (%)")
    add("YellowDepthLo", num(min(y["sand"]["water_depth_m"][0], y["clay"]["water_depth_m"][0])), "water depth along the sand and clay paths (m)")
    add("YellowDepthHi", num(max(y["sand"]["water_depth_m"][1], y["clay"]["water_depth_m"][1])))
    n = C["north_sea"]
    add("NseCutDepth", num(n["cutoff_depth_m"]), "North Sea: depth below which 15 Hz is above the cut-off (m)")
    add("NseCutDepthThirty", num(n["cutoff_depth_m"] / 2.0), "the same depth for a 30 Hz signal (m), from the cut-off formula")
    for nm, K in (("deeper_than_cutoff", "NseDeep"), ("shallower_than_cutoff", "NseShoal")):
        d = n[nm]
        if d["detected_within_10km_pct"] is not None:
            add(f"{K}Detect", num(d["detected_within_10km_pct"], 1), f"North Sea: steps with a detection within 10 km, whole path {nm.replace('_', ' ')} (%)")
            add(f"{K}Steps", count(d["steps_within_10km"]))
        add(f"{K}SrcN", str(d["source_positions"]), "source positions in that water depth")
        add(f"{K}Cap", num(d["capture_pct_source_in_depth_class"]), "capture rate of the generalised policies (%)")
    p = C["persian_gulf"]
    add("PguSteps", count(int(round(p["steps"], -3))), "Persian Gulf: steps with a recorded signal-to-noise ratio, to the nearest thousand")
    add("PguMaxSnr", num(p["highest_snr_db"]), "highest signal-to-noise ratio on any of them (dB)")
    if p["snr_within_3km_q10_q50_q90_db"]:
        add("PguSnrNear", num(p["snr_within_3km_q10_q50_q90_db"][1]), "median within 3 km horizontal range (dB)")
    MACROS.write_text("\n".join(L) + "\n")
    print("wrote", MACROS, f"({sum(1 for a in L if a.startswith(chr(92)))} macros)")


if __name__ == "__main__":
    if "--from-json" in sys.argv[1:]:  # macros only, from the stored output/paper_sites.json (no records are read)
        write_macros(json.loads(OUT_JSON.read_text()))
        sys.exit(0)
    sys.exit(main())
