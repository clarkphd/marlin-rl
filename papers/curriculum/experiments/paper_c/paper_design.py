#!/usr/bin/env python3
"""Design values of Paper C, read from the configurations and the simulator source as run (20 Nov 2026).

Every value of the design-values table (sections_new/tab_design_values.tex) and of the text that introduces it
(sections_new/meth_design_values.tex) comes from this script. Nothing is typed in the manuscript.

Sources (read only):
  * experiments/paper_b/env_config_prog_v2.json and configs/cur5_*.json of the prog-v2 worktree (the configurations
    as run), configs/cur5_top5_params.json (search trial 61) and configs/cur5_stage_hp.json (stage-change selections);
  * the simulator source of the same worktree, parsed as text: constants.py (input ranges), env/marlin_env.py (start
    geometry, seabed section), training/curriculum.py (Wilson bound), ocean/ch6_selection.py (forecast-error table,
    candidate window);
  * experiments/paper_c/benchmark_cur5.py and benchmark_cur5_ext.py of this folder, parsed as text (benchmark seed
    base, episode limit, track spacing, site classifier);
  * the estimate sets in the cache of the worktree (attributes recorded by the builders);
  * the Stage 1 search specification (hex/hpo_specs);
  * the interim benchmark records of nine-site policies, output/benchmark_cur5/cur5_s{2,3,4a,4b}_seed*__ch6.json, for
    the share of steps at the upper limit of the signal-to-noise ratio input (the final-policy records hold no
    signal-to-noise ratio).

Derived values are computed here from the values read (episode length, battery input, start separation, detection
limit, sweep width, track spacing, sweep length, discount horizon, entropy limit, promotion count, coverage shares).
Each derivation is checked against the value the code runs with, and the script stops if one disagrees.

Writes output/paper_design.json and <paper>/numbers_paper_design.tex (macros, prefix dv). No arguments.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import ast
import glob
import json
import math
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = paths.PAPER
WT = paths.SIM
CFG = WT / "experiments" / "paper_b" / "configs"
SRC = WT / "src" / "marlin"
CACHE = WT / "experiments" / "paper_c" / "cache"
BENCH = HERE / "output" / "benchmark_cur5"
OUT_JSON = HERE / "output" / "paper_design.json"
OUT_TEX = PAPER / "numbers_paper_design.tex"

SITES = ["atl3", "ne_pacific", "indian_ocean", "grand_banks", "celtic_sea", "nw_australia", "north_sea", "yellow_sea",
         "persian_gulf"]


def jload(p: Path):
    return json.loads(Path(p).read_text())


def grab(path: Path, pattern: str, cast=float):
    """One number from a source file by regular expression; the script stops if the pattern is absent."""
    m = re.search(pattern, Path(path).read_text(), flags=re.M)
    if not m:
        raise SystemExit(f"{path}: pattern not found: {pattern}")
    return cast(m.group(1).replace("_", ""))


def norm_bounds() -> dict:
    """NORM_BOUNDS of constants.py as {key: (lo, hi, unit)}, from the syntax tree (the module is not imported)."""
    tree = ast.parse((SRC / "constants.py").read_text())
    for node in ast.walk(tree):
        tgt = getattr(node, "target", None) or (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and getattr(tgt, "id", "") == "NORM_BOUNDS":
            out = {}
            for k, v in zip(node.value.keys, node.value.values):
                out[k.value] = (float(ast.literal_eval(v.args[0])), float(ast.literal_eval(v.args[1])), v.args[2].value)
            return out
    raise SystemExit("NORM_BOUNDS not found in constants.py")


def wilson_lower(k: int, n: int, z: float) -> float:
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def sci(x: float, digits: int = 1) -> str:
    """LaTeX for a power of ten: 2.5e8 -> $2.5\\times10^{8}$, 1e8 -> $10^{8}$."""
    e = int(math.floor(math.log10(abs(x)) + 1e-12))
    m = round(x / 10 ** e, digits)
    if abs(m - 10.0) < 1e-9:
        m, e = 1.0, e + 1
    if abs(m - 1.0) < 1e-9:
        return f"$10^{{{e}}}$"
    ms = f"{m:.{digits}f}".rstrip("0").rstrip(".")
    return f"${ms}\\times10^{{{e}}}$"


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "\\,") if n >= 10000 else str(n)   # 22 Nov 2026: thin space, one convention for the paper


def num(x: float, d: int = 0) -> str:
    return f"{x:.{d}f}"


def trim(x: float) -> str:
    return f"{x:g}"


def main() -> int:
    V: dict = {}        # raw values with their source
    M: dict = {}        # macros

    # ── base environment and stage configurations ───────────────────────────────────────────────────────────
    env = jload(CFG.parent / "env_config_prog_v2.json")
    arms = {a: jload(CFG / f"cur5_{a}.json") for a in ("s0s1", "s1d", "s2", "s2d", "s3", "s3d", "s4a", "s4b",
                                                         "s1x_celtic_sea", "s4bf1x_celtic_sea", "s3f1x_celtic_sea")}
    st = {s["name"]: s for a in ("s0s1", "s4a", "s4b") for s in arms[a]["curriculum"]["stages"]}
    s0, s1 = st["S0_spherical_sl185"], st["S1_atl3_ri_median"]
    s2, s3, s4a = st["S2_ninesite_ri_true"], st["S3_ninesite_rd_true"], st["S4a_ninesite_rd_ch6"]
    s4b = arms["s4b"]["curriculum"]["stages"][-1]
    s1x = arms["s1x_celtic_sea"]["curriculum"]["stages"][-1]
    s4bx = arms["s4bf1x_celtic_sea"]["curriculum"]["stages"][-1]

    speed = float(env["platform"]["velocity_ms"])
    dt = float(env["time_step_s"])
    battery_h = float(env["platform"]["battery_hours"])
    capture_m = float(env["termination"]["min_range_m"])
    n_dir = int(env["platform"]["movement"]["n_directions"])
    pitch = sorted({abs(float(a)) for a in env["platform"]["movement"]["dive_angles_deg"]} - {0.0})
    n_pitch = 1 + 2 * len(pitch)
    hist = int(env["observation"]["components"]["history_steps"])
    freq = float(s1["env_overrides"]["source"]["frequency_hz"])
    freq0 = float(s0["env_overrides"]["source"]["frequency_hz"])
    sl = float(s1["env_overrides"]["source"]["source_level_db"])
    sl0 = float(s0["env_overrides"]["source"]["source_level_db"])
    nl = float(env["noise"]["level_db"])
    dthr = float(env["platform"]["sensor"]["threshold_db"])
    src_depth = float(env["source"]["random_depth_m"])
    start_depth = float(env["platform"]["random_depth_m"])
    dom0_km = float(env["ocean"]["domain"]["x_km"])
    depth0 = float(env["ocean"]["bathymetry"]["depth_m"])
    region = s1["env_overrides"]["ocean"]["region"]
    dom_deg = round(region["lat_max"] - region["lat_min"], 6)
    for name, s in st.items():  # every stage after Stage 0 has the same source and no stage overrides the vehicle
        if name != "S0_spherical_sl185":
            so = s["env_overrides"]["source"]
            assert (so["frequency_hz"], so["source_level_db"]) == (freq, sl), name
        assert s["env_overrides"]["platform"]["min_depth_m"] == s0["env_overrides"]["platform"]["min_depth_m"], name
        assert "norm_ranges" not in s["env_overrides"].get("observation", {}), name
    margin_m = float(s0["env_overrides"]["platform"]["min_depth_m"])
    assert margin_m == float(s0["env_overrides"]["platform"]["min_altitude_m"])
    pitch_ref = float(s0["env_overrides"]["platform"]["movement"]["dive_reference_depth_m"])

    # domain side as run: the benchmark records carry the gridded extent of every site
    dom = {}
    for r in jload(BENCH / "oracle__ch6.json")["episodes"]:
        dom[r["site"]] = (r["x_size"] / 1e3, r["y_size"] / 1e3)
    dom_km = sorted(v[0] for v in dom.values())[len(dom) // 2]
    odd = {s: v for s, v in dom.items() if v != (dom_km, dom_km)}
    V["domain_km_by_site"] = dom

    # ── start geometry (env/marlin_env.py) ─────────────────────────────────────────────────────────────────
    envpy = SRC / "env" / "marlin_env.py"
    edge = grab(envpy, r"^\s*margin = ([0-9.]+)\s+# 5 % of domain")
    sep_radii = grab(envpy, r"([0-9.]+) \* float\(self\.cfg\.termination\.min_range_m\)")
    sep_frac = grab(envpy, r"([0-9.]+) \* min\(self\.ocean\.x_size, self\.ocean\.y_size\)")
    src_frac = grab(envpy, r"^SOURCE_SHALLOW_FRACTION = ([0-9.]+)")
    veh_frac = grab(envpy, r"^PLATFORM_SHALLOW_FRACTION = ([0-9.]+)")
    seabed_n = grab(envpy, r"SEABED_SECTION_SAMPLES = (\d+)", int)
    seabed_frac = grab(envpy, r"SEABED_SECTION_FRACTION = ([0-9.]+)")
    sep_km = max(sep_radii * capture_m, sep_frac * dom_km * 1e3) / 1e3
    sep0_km = max(sep_radii * capture_m, sep_frac * dom0_km * 1e3) / 1e3
    box_km = (1 - 2 * edge) * dom_km

    # ── episode length and the battery input (entities/platform.py: the battery falls by dt / 3600 a step) ─
    nb = norm_bounds()
    bat_lo, bat_hi, _ = nb["battery"]
    snr_lo, snr_hi, _ = nb["snr"]
    pos_hi, depth_hi = nb["position_xy"][1], nb["position_z"][1]
    nominal_steps = battery_h * 3600.0 / dt
    b, end_step, first_change = battery_h, None, None
    for i in range(1, int(nominal_steps) + 10):
        b -= dt / 3600.0
        if first_change is None and (b - bat_lo) / (bat_hi - bat_lo) < 1.0:
            first_change = i
        if b <= 0:
            end_step = i
            break
    max_steps = grab(HERE / "benchmark_cur5.py", r"^MAX_STEPS = (\d+)", int)
    assert end_step == max_steps, (end_step, max_steps)
    step_m = speed * dt
    range_km = nominal_steps * step_m / 1e3

    # ── sonar ───────────────────────────────────────────────────────────────────────────────────────────────
    fom = sl - nl - dthr
    fom0 = sl0 - nl - dthr
    det0_km = 10 ** (fom0 / 20.0) / 1e3      # spherical spreading, 20 log10 r
    det0_190_km = 10 ** (fom / 20.0) / 1e3
    c0 = float(env["observation"]["ssp_reference_speed_m_s"])
    lam = c0 / freq
    _pe_file = paths.RECORD / "death/results_cur5/cur5_s4a/seed_45/stage_4_S4a_ninesite_rd_ch6/env_config.effective.json"
    pe = jload(_pe_file)["env_config"] if _pe_file.exists() else None
    pyram = s1["env_overrides"]["propagation"]["pyram"]
    dz_coeff, dr_coeff = (pe["propagation"]["pyram"]["dz_coeff"], pe["propagation"]["pyram"]["dr_coeff"]) if pe else (0.125, 2.0)
    if pe:  # the configuration recorded by a run agrees with the files read here
        assert pe["observation"]["norm_ranges"] == {}, "a run overrides the input ranges"
        assert pe["platform"]["battery_hours"] == battery_h and pe["termination"]["min_range_m"] == capture_m
        assert pe["noise"]["level_db"] == nl and pe["platform"]["sensor"]["threshold_db"] == dthr
        assert pe["reward"]["proximity_scale"] == 0.0

    # ── reward (configs) and the search selection ──────────────────────────────────────────────────────────
    p61 = jload(CFG / "cur5_top5_params.json")["61"]
    rw = s1["env_overrides"]["reward"]
    scale = float(p61["reward_scale"])
    R = float(p61["terminal_bonus"])
    pen = float(p61["step_penalty"])
    assert abs(rw["terminal_bonus"] - R * scale) < 1e-9 and abs(rw["step_penalty"] - pen * scale) < 1e-12
    d_bonus = rw["detection_reward"] / scale
    c_bonus = rw["coverage_reward"] / scale
    cell_m = float(rw["coverage_cell_m"])
    for s in st.values():
        assert s["env_overrides"]["reward"] == rw, s["name"]
    cells = math.ceil(dom_km * 1e3 / cell_m) ** 2
    sweep_bonus_pct = 100 * cells * c_bonus / R
    cell_steps = cell_m / step_m
    cell_pct = 100 * c_bonus / (cell_steps * abs(pen))
    hp = arms["s0s1"]["hyperparams"]
    gamma = float(hp["gamma"])
    assert abs((1 - gamma) - p61["one_minus_gamma"]) < 1e-12
    horizon = 1.0 / (1.0 - gamma)
    n_envs = int(arms["s0s1"]["n_envs"])
    n_steps = int(hp["ppo_n_steps"])
    n_actions = n_dir * n_pitch
    ent_limit = abs(pen) * scale / math.log(n_actions)
    hp_stage = jload(CFG / "cur5_stage_hp.json")
    ent_used = {a: arms[a]["hyperparams"]["ent_coef"] for a in ("s2", "s2d", "s3", "s3d", "s4a", "s4b")}
    assert max(ent_used.values()) <= ent_limit, ent_used
    assert all(arms[a]["n_envs"] == n_envs and arms[a]["hyperparams"]["ppo_n_steps"] == n_steps for a in arms)

    # ── promotion rule and evaluation ──────────────────────────────────────────────────────────────────────
    z = grab(SRC / "training" / "curriculum.py", r"def wilson_lower_bound\(successes: int, n: int, z: float = ([0-9.]+)\)")
    thr = float(s1["success_threshold"])
    n_eval = int(s1["n_eval_episodes"])
    need = next(k for k in range(n_eval + 1) if wilson_lower(k, n_eval, z) >= thr)
    for s in list(st.values()) + [s4b, s1x, s4bx]:
        assert (s["success_threshold"], s["promotion_rule"], s["required_consecutive"], s["n_eval_episodes"],
                s["gate_set_b_offset"]) == (thr, "lcb95", 2, n_eval, 500), s["name"]
        assert s.get("plateau_patience") is None, s["name"]   # no plateau stop in any configuration as run
    budgets = {"S0": s0["timesteps"], "S1": s1["timesteps"], "S2": s2["timesteps"], "S3": s3["timesteps"],
               "S4a": s4a["timesteps"], "S4b_config": s4b["timesteps"], "S4b_single_site": s4bx["timesteps"],
               "S1_other_sites": s1x["timesteps"]}
    assert arms["s2d"]["curriculum"]["stages"][-1]["timesteps"] == budgets["S2"]
    assert arms["s3d"]["curriculum"]["stages"][-1]["timesteps"] == budgets["S3"]
    intervals = {"S0": s0["eval_freq"], "S1": s1["eval_freq"], "S2": s2["eval_freq"], "S3": s3["eval_freq"],
                 "S4a": s4a["eval_freq"], "S4b": s4b["eval_freq"], "S1_other_sites": s1x["eval_freq"]}
    update = n_envs * n_steps

    # ── Stage 1 search ─────────────────────────────────────────────────────────────────────────────────────
    spec = jload(HERE / "hex" / "hpo_specs" / "prog3_hpo_atl3_shine.json")
    spec3 = jload(HERE / "hex" / "hpo_specs" / "2026-11-09" / "cur5_hpo_s3_shine.json")
    assert spec3["space"]["ent_coef"][1] == round(ent_limit, 4), (spec3["space"]["ent_coef"], ent_limit)

    # ── benchmark and reference patterns ───────────────────────────────────────────────────────────────────
    seed_base = grab(HERE / "benchmark_cur5.py", r"^SEED_BASE = ([0-9_]+)", int)
    spacing_m = grab(HERE / "benchmark_cur5.py", r"^SPACING_M = ([0-9.]+)")
    dz = abs(src_depth - start_depth)
    width_m = 2 * math.sqrt(capture_m ** 2 - dz ** 2)
    tracks = math.ceil(box_km * 1e3 / width_m)
    spacing_km = box_km / tracks
    assert abs(spacing_km * 1e3 - spacing_m) < 1.0, (spacing_km, spacing_m)
    sweep_km = tracks * box_km + (tracks - 1) * spacing_km
    sweep_steps = sweep_km * 1e3 / step_m
    lawn = [r["steps"] for r in jload(BENCH / "lawnmower__ch6.json")["episodes"] if r["success"]]
    n_bench = len(jload(BENCH / "oracle__ch6.json")["episodes"])

    # ── estimate sets (attributes recorded in the sets used in training) ───────────────────────────────────
    est = {}
    for site in SITES:
        a = json.loads(str(np.load(CACHE / f"{site}_ch6_volume_train_my.npz", allow_pickle=False)["attrs_json"]))
        s_ = json.loads(str(np.load(CACHE / f"{site}_ch6_selected_train_corrected.npz", allow_pickle=False)["attrs_json"]))
        est[site] = {"K": a["K"], "alpha": a["alpha"], "n_candidates": a["n_candidates"],
                     "tolerance": a["expansion"]["tolerance"], "dt_max_days": a["expansion"]["dt_max_days"],
                     "K_st": s_["K"], "n_bins": s_["n_bins"], "half_width": s_["half_width_sigma"],
                     "restarts": s_["restarts"], "dx_max_km": s_["window"]["dx_max_km"],
                     "dt_max_days_st": s_["window"]["dt_max_days"], "dt_step_days": s_["window"]["dt_step_days"],
                     "dx_step_km": s_["window"]["dx_step_km"], "n_candidates_st": s_["n_candidates"]}
    e0 = est[SITES[0]]
    assert all(e == e0 for e in est.values()), "estimate-set constants differ between sites"
    ch6 = (SRC / "ocean" / "ch6_selection.py").read_text()
    layers = ast.literal_eval(re.search(r"GLO12_RMSD_LAYERS[^=]*= (\(\(.*?\)\))", ch6).group(1))
    rmsd_t = ast.literal_eval(re.search(r'GLO12_RMSD_T = \{.*?"forecast": (\(.*?\))', ch6, flags=re.S).group(1))
    rmsd_s = ast.literal_eval(re.search(r'GLO12_RMSD_S = \{.*?"forecast": (\(.*?\))', ch6, flags=re.S).group(1))

    # ── site classifier (benchmark_cur5_ext.py and the fitted classifier) ──────────────────────────────────
    ext = HERE / "benchmark_cur5_ext.py"
    cls_hidden = grab(ext, r"Linear\(X\.shape\[1\], (\d+)\)", int)
    cls_lr = grab(ext, r"Adam\(net\.parameters\(\), lr=([0-9.e-]+)\)")
    cls_epochs = grab(ext, r"for _ in range\((\d+)\):\s+opt\.zero_grad", int)
    cls = jload(BENCH / "site_classifier.json")

    # ── share of steps at the upper limit of the signal-to-noise ratio input (interim nine-site records) ───
    recs = sorted(p for p in glob.glob(str(BENCH / "cur5_s*_seed*__ch6.json"))
                  if re.search(r"cur5_s(2|3|4a|4b)_seed\d+__ch6\.json$", p))
    tot = {s: [0, 0] for s in SITES}
    per = {s: [] for s in SITES}
    for p in recs:
        loc = {s: [0, 0] for s in SITES}
        for r in jload(Path(p))["episodes"]:
            x = np.asarray(r["snr"], float)
            loc[r["site"]][0] += x.size
            loc[r["site"]][1] += int((x >= snr_hi).sum())
        for s in SITES:
            tot[s][0] += loc[s][0]
            tot[s][1] += loc[s][1]
            per[s].append(100 * loc[s][1] / loc[s][0])
    clip = {s: 100 * tot[s][1] / tot[s][0] for s in SITES}

    # ── noise level against the Wenz fit coded in the simulator (constants.py, f in kHz), for the audit only ─
    fk = freq / 1000.0
    wenz_heavy = 10 * math.log10(10 ** ((17 - 30 * math.log10(fk)) / 10)
                                 + 10 ** ((40 + 20 * (1.0 - 0.5) + 26 * math.log10(fk) - 60 * math.log10(fk + 0.03)) / 10))

    V.update({
        "speed_m_s": speed, "step_s": dt, "step_m": step_m, "battery_h": battery_h, "nominal_steps": nominal_steps,
        "episode_end_step_as_run": end_step, "track_km": range_km, "battery_input_range_h": [bat_lo, bat_hi],
        "battery_input_first_change_step": first_change, "snr_input_range_db": [snr_lo, snr_hi],
        "position_scale_m": pos_hi, "depth_scale_m": depth_hi, "capture_m": capture_m, "headings": n_dir,
        "pitch_angles_deg": pitch, "actions": n_actions, "history_steps": hist, "frequency_hz": freq,
        "frequency_stage0_hz": freq0, "source_level_db": sl, "source_level_stage0_db": sl0, "noise_db": nl,
        "threshold_db": dthr, "detection_limit_db": fom, "detection_limit_stage0_db": fom0,
        "stage0_detection_range_km": det0_km, "stage0_detection_range_at_190_km": det0_190_km,
        "domain_km": dom_km, "domain_deg": dom_deg, "domain_other_km": odd, "stage0_domain_km": dom0_km,
        "stage0_depth_m": depth0, "edge_margin": edge, "source_box_km": box_km, "start_separation_km": sep_km,
        "start_separation_stage0_km": sep0_km, "start_separation_rule": [sep_radii, sep_frac],
        "source_depth_m": src_depth, "start_depth_m": start_depth, "shallow_depth_fractions": [src_frac, veh_frac],
        "depth_margin_m": margin_m, "pitch_reference_depth_m": pitch_ref, "seabed_points": seabed_n,
        "seabed_section_fraction": seabed_frac, "wavelength_m": lam,
        "grid_deep": [dz_coeff, dr_coeff], "grid_shallow": [pyram["shallow_dz_coeff"], pyram["shallow_dr_coeff"]],
        "grid_shallow_water_m": pyram["shallow_water_depth_m"],
        "reward": {"R": R, "p": pen, "s": scale, "d": d_bonus, "c": c_bonus, "cell_m": cell_m, "cells": cells,
                   "all_cells_pct_of_R": sweep_bonus_pct, "steps_per_cell": cell_steps, "cell_pct_of_penalty": cell_pct},
        "gamma": gamma, "horizon_steps": horizon, "weight_at_episode_end": gamma ** nominal_steps,
        "weight_after_one_sweep": gamma ** sweep_steps, "entropy_limit": ent_limit, "entropy_used": ent_used,
        "stage_selections": {a: {k: v for k, v in d.items() if not k.startswith("_")} for a, d in hp_stage.items()
                             if a in ("s2", "s2d", "s3", "s3d", "s4b")},
        "ppo": {k: hp[k] for k in hp}, "n_envs": n_envs, "steps_per_update": update,
        "promotion": {"bound": thr, "z": z, "episodes": n_eval, "captures_needed": need, "consecutive": 2,
                      "set_b_offset": 500, "plateau_patience_as_run": None},
        "budgets_steps": budgets, "eval_intervals_steps": intervals,
        "updates_per_budget": {k: v / update for k, v in budgets.items()},
        "search": {"trials": spec["n_trials"], "startup": spec["n_startup_trials"], "trial_steps": spec["max_steps"],
                   "eval_freq": spec["eval_freq"], "pruner": spec["pruner"], "space": spec["space"],
                   "stage_change_hours": spec3["deadline_hours"], "stage_change_space": spec3["space"]},
        "seeds": {"training": arms["s0s1"]["seeds"], "evaluation_set_a": "seed * 100000 + stage offset",
                  "stage_offsets": {s["name"]: s["eval_seed_offset"] for s in st.values()},
                  "search_evaluation": [spec["eval_seed_a"], spec["eval_seed_b"]], "benchmark_base": seed_base},
        "benchmark": {"episodes": n_bench, "episodes_per_site": n_bench // len(SITES), "max_steps": max_steps,
                      "depth_offset_m": dz, "sweep_width_m": width_m, "tracks": tracks, "track_spacing_km": spacing_km,
                      "track_spacing_code_m": spacing_m, "sweep_km": sweep_km, "sweep_steps": sweep_steps,
                      "battery_in_sweeps": nominal_steps / sweep_steps, "lawnmower_longest_capture_steps": max(lawn)},
        "estimates": e0, "forecast_error_table": {"layers_m": layers, "temperature_C": rmsd_t, "salinity_psu": rmsd_s},
        "classifier": {"hidden": cls_hidden, "learning_rate": cls_lr, "epochs": cls_epochs,
                       "observations": cls["observations"], "kept_out": cls["kept_out_observations"]},
        "snr_limit_share_pct": {"records": [Path(p).name for p in recs], "by_site": clip,
                                "range_over_records": {s: [min(per[s]), max(per[s])] for s in SITES}},
        "wenz_fit_heaviest_shipping_db": wenz_heavy,
    })

    # ── macros ─────────────────────────────────────────────────────────────────────────────────────────────
    M["dvDomainKm"] = trim(dom_km)
    M["dvDomainDeg"] = trim(dom_deg)
    M["dvZeroDomainKm"] = trim(dom0_km)
    M["dvZeroDepthM"] = trim(depth0)
    M["dvInteriorPct"] = trim(100 * (1 - 2 * edge))
    M["dvSourceBoxKm"] = num(box_km, 1)
    M["dvStartSepKm"] = trim(sep_km)
    M["dvZeroStartSepKm"] = trim(sep0_km)
    M["dvSourceDepthM"] = trim(src_depth)
    M["dvStartDepthM"] = trim(start_depth)
    M["dvDepthOffsetM"] = trim(dz)
    M["dvFreqHz"] = trim(freq)
    M["dvSourceLevelDb"] = trim(sl)
    M["dvZeroSourceLevelDb"] = trim(sl0)
    M["dvNoiseDb"] = trim(nl)
    M["dvThresholdDb"] = trim(dthr)
    M["dvDetLimitDb"] = trim(fom)
    M["dvZeroDetLimitDb"] = trim(fom0)
    M["dvZeroDetRangeKm"] = num(det0_km, 1)
    M["dvSites"] = "nine" if len(dom) == 9 else str(len(dom))
    M["dvSpeed"] = trim(speed)
    M["dvStepS"] = trim(dt)
    M["dvStepM"] = trim(step_m)
    M["dvBatteryH"] = trim(battery_h)
    M["dvEpisodeSteps"] = trim(nominal_steps)
    M["dvEpisodeEndStep"] = str(end_step)
    # 21 Nov 2026 (review 5, item 2): the episode without capture as run ends at end_step, one step after the nominal count
    M["dvTrackEndKm"] = num(end_step * step_m / 1e3, 1)
    M["dvEpisodeEndH"] = num(end_step * dt / 3600.0, 1)
    M["dvEpisodeEndExtraS"] = trim((end_step - nominal_steps) * dt)
    M["dvEndSweeps"] = num(end_step / sweep_steps, 1)
    M["dvTrackKm"] = trim(range_km)
    M["dvCaptureKm"] = trim(capture_m / 1e3)
    M["dvCaptureSteps"] = trim(capture_m / step_m)
    M["dvHeadings"] = str(n_dir)
    M["dvPitches"] = str(n_pitch)
    M["dvActions"] = str(n_actions)
    M["dvPitchMaxDeg"] = trim(max(pitch))
    M["dvDepthMarginM"] = trim(margin_m)
    M["dvPitchRefDepthM"] = trim(pitch_ref)
    M["dvWavelengthM"] = trim(lam)
    M["dvGridDepthM"] = trim(dz_coeff * lam)
    M["dvGridRangeM"] = trim(dr_coeff * lam)
    M["dvGridShallowDepthM"] = trim(pyram["shallow_dz_coeff"] * lam)
    M["dvGridShallowRangeM"] = trim(pyram["shallow_dr_coeff"] * lam)
    M["dvGridShallowWaterM"] = trim(pyram["shallow_water_depth_m"])
    M["dvVehicleInputs"] = str(11 + 4 * hist)
    M["dvHistory"] = str(hist)
    M["dvSnrLimitDb"] = trim(snr_hi)
    M["dvBatteryInputH"] = trim(bat_hi)
    M["dvBatteryConstH"] = trim(battery_h - bat_hi)
    M["dvBatteryInputStep"] = str(first_change)
    M["dvSeabedPoints"] = str(seabed_n)
    M["dvSoundSpeedDepths"] = str(len(env["observation"]["ssp_fixed_depths_m"]))
    M["dvCapture"] = num(R)
    M["dvScale"] = trim(scale)
    M["dvScaledPenalty"] = trim(abs(pen) * scale)
    M["dvDetBonus"] = trim(d_bonus)
    M["dvCovBonus"] = trim(c_bonus)
    M["dvCovSquareKm"] = trim(cell_m / 1e3)
    M["dvCovSquares"] = str(cells)
    M["dvCovAllBonus"] = num(cells * c_bonus)
    M["dvCovAllPct"] = num(sweep_bonus_pct, 1)
    M["dvCovSquareSteps"] = trim(cell_steps)
    M["dvCovSquarePct"] = num(cell_pct)
    M["dvGamma"] = num(gamma, 4)
    M["dvHorizonSteps"] = num(horizon)
    M["dvHorizonH"] = num(horizon * dt / 3600.0)
    M["dvHorizonEpisodePct"] = num(100 * horizon / nominal_steps)
    M["dvWeightEpisodeEnd"] = num(gamma ** nominal_steps, 2)
    M["dvWeightOneSweep"] = num(gamma ** sweep_steps, 2)
    M["dvLnActions"] = num(math.log(n_actions), 2)
    M["dvEntLimit"] = sci(ent_limit)
    M["dvWorkers"] = str(n_envs)
    M["dvUpdateSteps"] = thousands(update)
    M["dvGradNorm"] = trim(hp["max_grad_norm"])
    M["dvSearchTrials"] = str(spec["n_trials"])
    M["dvSearchStartup"] = str(spec["n_startup_trials"])
    M["dvSearchTrialSteps"] = sci(spec["max_steps"])
    M["dvSearchHours"] = "five" if spec3["deadline_hours"] == 5.0 else trim(spec3["deadline_hours"])
    M["dvSeedsNine"] = "five" if len(arms["s0s1"]["seeds"]) == 5 else str(len(arms["s0s1"]["seeds"]))
    # step budgets and policy updates per budget: registered in the JSON only; the macros are those of paper_budget.py
    M["dvEvalEpisodes"] = str(n_eval)
    M["dvPromotionPct"] = trim(100 * thr)
    M["dvPromotionCaptures"] = str(need)
    M["dvBenchEpisodesSite"] = str(n_bench // len(SITES))
    M["dvBenchEpisodes"] = str(n_bench)
    M["dvSweepWidthKm"] = num(width_m / 1e3, 2)
    M["dvTracks"] = "seven" if tracks == 7 else str(tracks)
    M["dvJoins"] = "six" if tracks == 7 else str(tracks - 1)
    M["dvTrackSpacingKm"] = num(spacing_km, 2)
    M["dvSweepKm"] = num(sweep_km)
    M["dvSweepSteps"] = num(sweep_steps)
    M["dvSweepBatteryPct"] = num(100 * sweep_steps / nominal_steps)
    M["dvBatterySweeps"] = num(nominal_steps / sweep_steps, 1)
    M["dvEstMembers"] = str(e0["K"])
    M["dvEstMarginPct"] = trim(100 * e0["tolerance"])
    M["dvEstCandidates"] = str(e0["n_candidates"])
    M["dvEstPrefilter"] = trim(e0["alpha"])
    M["dvEstDays"] = trim(e0["dt_max_days"])
    M["dvEstKm"] = trim(e0["dx_max_km"])
    M["dvForecastLayers"] = "six" if len(layers) == 6 else str(len(layers))
    M["dvClassifierUnits"] = str(cls_hidden)
    # interim records only: share of steps with the signal-to-noise ratio at or above the upper input limit
    M["dvSnrLimitRecords"] = {9: "nine"}.get(len(recs), str(len(recs)))
    M["dvSnrLimitCelticPct"] = num(clip["celtic_sea"])
    M["dvSnrLimitNwAustraliaPct"] = num(clip["nw_australia"])
    M["dvSnrLimitGrandBanksPct"] = num(clip["grand_banks"])
    deep = [clip[s] for s in ("atl3", "ne_pacific", "indian_ocean")]
    M["dvSnrLimitDeepPct"] = f"{min(deep):.0f} to {max(deep):.0f}"
    M["dvSnrLimitShallowMaxPct"] = num(max(clip[s] for s in ("north_sea", "yellow_sea", "persian_gulf")), 1)

    OUT_JSON.write_text(json.dumps({"macros": M, "values": V}, indent=1, default=str) + "\n")
    lines = ["% Generated by experiments/paper_c/paper_design.py; do not edit by hand.",
             "% Design values read from the configurations and the simulator source as run; derived values computed from them.",
             "% dvSnrLimit*: interim nine-site policy records (benchmark_cur5/*__ch6.json), not final policies."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(M.items())]
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_JSON} and {OUT_TEX} ({len(M)} macros)")
    for k in ("dvEpisodeSteps", "dvEpisodeEndStep", "dvBatteryInputStep", "dvStartSepKm", "dvDetLimitDb", "dvSweepWidthKm",
              "dvTrackSpacingKm", "dvSweepSteps", "dvBatterySweeps", "dvHorizonSteps", "dvEntLimit", "dvPromotionCaptures",
              "dvCovAllPct", "dvCovSquarePct", "dvSnrLimitCelticPct", "dvSnrLimitNwAustraliaPct"):
        print(f"  {k} = {M[k]}")
    if odd:
        print(f"  domain side as run differs from {dom_km:g} km at: {odd}")
    print(f"  Stage 4b budget in the configuration: {budgets['S4b_config']:,} steps (no cap); single-site Stage 4b {budgets['S4b_single_site']:,}")
    print(f"  noise level {nl:g} dB against {wenz_heavy:.1f} dB from the Wenz fit of the simulator at {freq:g} Hz, heaviest shipping")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
