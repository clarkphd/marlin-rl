"""Performance benchmarks of the three propagation settings: step time, build time and memory.

Times the environment on this machine and draws the panels of the paper's
performance figure. The measurements are cached in ``benchmark_cache.json``
(top level of the output directory); a measurement already in the cache is
not repeated, so a second run only redraws. ``--skip-new`` redraws from the
cache without running anything, ``--no-cache`` measures everything again.

Panels, written to ``performance_benchmarks/``:

  mode_throughput   step time and step rate by setting (median, with
                    min-max whiskers over fresh-environment trials), and
                    the Range-dependent setting again at higher frequencies
  reset_cost        build time (construction plus first reset, which holds
                    the field solve of the Range-independent setting)
                    against frequency
  geometry_scaling  time of one PE solution against frequency for three
                    domain sizes, with power-law fits; drawn from
                    ``performance_benchmarks/geometry_scaling.npz``, which
                    the ``bench-geometry-scaling`` step writes
  process_rss       peak resident memory per setting after the build and
                    after 1000 steps, each in a fresh interpreter
  freq_scaling, cost_collapse
                    parabolic-equation solve rate against frequency and
                    against solver grid size over random scenarios (not in
                    the paper)

The first four are the paper's performance figure. The cache also holds the
depth and extent step-time sweeps quoted in the text, the cached-field memory
by frequency, and the hardware record of the machine (``hardware`` key,
rewritten on every run).

Method:
- Every timing statistic is computed over ``N_REPEATS`` independent
  trials, each on a freshly constructed environment, warm-up excluded.
- CPU utilisation is process CPU time (user+system, via os.times())
  divided by wall-clock over the same stepping loop.
- Memory is measured in a fresh interpreter per setting (subprocess),
  after environment construction and again after 1000 steps, so numbers
  are not contaminated by previously imported modules or allocator
  retention from other settings.
- Field memory compares the resident-memory growth across the reset-time
  solve against the exact stored-array size read from the field object.

Heavy when it measures (tens of minutes, and it needs an otherwise idle
machine); light with ``--skip-new``.

    python -m experiments.paper_a run fig-performance-benchmarks
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .. import paths
from ..benchmarks.hardware import collect_hardware_info
from ..style import (
    COLORS,
    COLUMN_WIDTH_IN,
    SLOT_THIRD,
    apply_style,
    enforce_publication_fonts,
    save_panel,
)

GROUP = "performance_benchmarks"

_ENV_CONFIG = paths.PACKAGE / "benchmarks" / "env_config.json"
_CACHE_FILE = paths.OUTPUT / "benchmark_cache.json"
_CHILD_CONFIG = paths.OUTPUT / "_bench_cfg_tmp.json"  # configuration handed to a child interpreter
_CHILD_CWD = paths.PACKAGE.parent

N_REPEATS = 7  # fresh-environment trials per throughput statistic
N_REPEATS_SOLVE = 5  # repeats for solve-time statistics
MC_POINT_CAP = 4_000_000  # Monte-Carlo sample budget bound (grid points)

# Setting names as the paper uses them: the propagation
# field is either analytic (Spherical), solved once per episode and reused
# at every bearing (Range-independent), or solved along the true bearing
# at every step (Range-dependent). Config modes stay spherical/median/full.
MODES = {
    "spherical": {"label": "Spherical spreading model", "steps": 3000, "warmup": 100},
    "pyram_cached": {"label": "Range-independent model", "steps": 3000, "warmup": 100},
    "pyram_full": {"label": "Range-dependent model", "steps": 25, "warmup": 2},
}


def _load_base_config():
    from marlin.config.loader import load_config

    cfg = load_config(str(_ENV_CONFIG))
    return cfg.model_dump()


def mode_config(mode: str) -> dict:
    """Environment configuration of the benchmark for one setting.

    ``mode`` is ``spherical``, ``pyram_cached`` (Range-independent) or
    ``pyram_full`` (Range-dependent): the base environment of
    ``benchmarks/env_config.json`` on a 500 m water column with a uniform
    seabed, the source at 100 Hz for the spherical setting and 15 Hz for the
    two parabolic-equation settings.
    """
    cfg = _load_base_config()
    cfg["ocean"]["sediment"] = {
        "type": "uniform",
        "uniform": {"density": 1.5, "ssr": 0.98, "attenuation": 0.5},
    }
    cfg["ocean"]["domain"]["z_m"] = 550.0
    cfg["ocean"]["bathymetry"]["depth_m"] = 500.0
    cfg["platform"]["battery_hours"] = 100.0  # no termination mid-benchmark
    cfg["source"]["position_m"] = [30000.0, 30000.0, 250.0]
    cfg["platform"]["position_m"] = [5000.0, 5000.0, 100.0]
    if mode == "spherical":
        cfg["propagation"]["model"] = "spherical"
        cfg["source"]["frequency_hz"] = 100.0
    elif mode == "pyram_cached":
        cfg["propagation"]["model"] = "pyram"
        cfg["propagation"]["mode"] = "median"
        cfg["source"]["frequency_hz"] = 15.0
    elif mode == "pyram_full":
        cfg["propagation"]["model"] = "pyram"
        cfg["propagation"]["mode"] = "full"
        cfg["source"]["frequency_hz"] = 15.0
    return cfg


def _make_env(cfg_dict):
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    return MarlinEnv(load_config(cfg_dict))


def _one_trial(cfg_dict, n_warmup: int, n_steps: int, seed: int) -> dict:
    """One fresh-environment trial: creation, stepping wall time, CPU."""
    gc.collect()
    t_create = time.perf_counter()
    env = _make_env(cfg_dict)
    env.reset(seed=seed)
    t_create = time.perf_counter() - t_create
    for _ in range(n_warmup):
        env.step(env.action_space.sample())
    cpu0 = os.times()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        env.step(env.action_space.sample())
    wall = time.perf_counter() - t0
    cpu1 = os.times()
    env.close()
    cpu_s = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
    return {
        "creation_time_s": t_create,
        "step_time_s": wall / n_steps,
        "fps": n_steps / wall,
        "cpu_cores": cpu_s / wall if wall > 0 else float("nan"),
    }


_RD_EXTRA_HZ = [
    15.0,
    20.0,
    200.0,
]  # Range-dependent step rate by frequency (mode_throughput panel); 15 Hz repeats the base run as a consistency check


def _run_rd_freq_throughput() -> dict:
    """Range-dependent steps/s on the benchmark column at the extra frequencies."""
    out = {}
    spec = MODES["pyram_full"]
    for f_hz in _RD_EXTRA_HZ:
        print(f"    pyram_full at {f_hz:.0f} Hz: {N_REPEATS} trials x {spec['steps']} steps ...")
        cfg = mode_config("pyram_full")
        cfg["source"]["frequency_hz"] = f_hz
        trials = [
            _one_trial(cfg, spec["warmup"], spec["steps"], seed=100 + r) for r in range(N_REPEATS)
        ]
        out[f"{f_hz:g}"] = {
            "frequency_hz": f_hz,
            "steps_per_trial": spec["steps"],
            "fps": _summ([t["fps"] for t in trials]),
        }
    return out


def _summ(vals) -> dict:
    a = np.asarray(vals, dtype=float)
    return {
        "median": float(np.median(a)),
        "q25": float(np.percentile(a, 25)),
        "q75": float(np.percentile(a, 75)),
        "min": float(a.min()),
        "max": float(a.max()),
        "n": int(a.size),
    }


# -- benchmark runners --------------------------------------------------


def _run_mode_throughput() -> dict:
    """Steps/s and CPU cores per mode, N_REPEATS fresh envs each."""
    out = {}
    for mode, spec in MODES.items():
        print(f"    {mode}: {N_REPEATS} trials x {spec['steps']} steps ...")
        cfg = mode_config(mode)
        trials = [
            _one_trial(cfg, spec["warmup"], spec["steps"], seed=100 + r) for r in range(N_REPEATS)
        ]
        out[mode] = {
            "label": spec["label"],
            "steps_per_trial": spec["steps"],
            "fps": _summ([t["fps"] for t in trials]),
            "cpu_cores": _summ([t["cpu_cores"] for t in trials]),
        }
    return out


def _run_freq_scaling() -> dict:
    """Full-PE per-solve time vs frequency, median ± IQR."""
    from marlin.acoustics.pyram import PyRAMModel
    from marlin.ocean.base import OceanSlice
    from marlin.ocean.sound_speed import munk_ssp

    frequencies = [10, 15, 25, 50, 100]
    max_range, max_depth, nr, nz = 50_000.0, 500.0, 200, 250
    ranges = np.linspace(0, max_range, nr)
    depths = np.linspace(0, max_depth, nz)
    ss_2d = np.tile(munk_ssp(depths)[np.newaxis, :], (nr, 1))
    rr, zz = np.meshgrid(ranges, depths, indexing="ij")
    ocean_slice = OceanSlice(
        sound_speeds=ss_2d,
        ranges=ranges,
        depths=depths,
        bathymetry=np.full(nr, max_depth),
        density=np.full(nr, 1.5),
        ssr=np.full(nr, 0.912),
        attenuation=np.full(nr, 0.5),
        source_depth=50.0,
        receiver_depth=50.0,
        total_range=max_range,
        rr_mesh=rr,
        zz_mesh=zz,
    )
    out = {"frequency_hz": [], "solve_time_s": []}
    model = PyRAMModel(
        dr_coeff=2.0,
        dz_coeff=0.125,
        ndr=1,
        ndz=1,
        np_=8,
        max_range_m=max_range,
        max_depth_m=max_depth,
    )
    for freq in frequencies:
        print(f"    {freq} Hz x {N_REPEATS_SOLVE} solves ...")
        model.run(ocean_slice, freq, 50.0, 50.0)  # warm the JIT path
        times = [
            model.run(ocean_slice, freq, 50.0, 50.0).runtime_s for _ in range(N_REPEATS_SOLVE)
        ]
        out["frequency_hz"].append(freq)
        out["solve_time_s"].append(_summ(times))
    return out


def _run_spherical_build() -> dict:
    """Spherical setting: construction plus first reset by frequency (no field solve)."""
    out = {"frequency_hz": [], "build_time_s": []}
    for freq in [15, 25, 50, 100, 200]:
        print(f"    spherical build at {freq} Hz x {N_REPEATS_SOLVE} ...")
        cfg = mode_config("spherical")
        cfg["source"]["frequency_hz"] = float(freq)
        builds = []
        for r in range(N_REPEATS_SOLVE):
            gc.collect()
            t0 = time.perf_counter()
            env = _make_env(cfg)
            env.reset(seed=200 + r)
            builds.append(time.perf_counter() - t0)
            env.close()
        out["frequency_hz"].append(freq)
        out["build_time_s"].append(_summ(builds))
    return out


def _run_reset_cost() -> dict:
    """Range-independent setting: the field solve at the first reset, by frequency.

    Construction (ocean grids, interpolators) is timed separately from the
    first ``reset()``, which is where the PE field is solved; the figure
    reports the reset alone so the curve is the cost of the solve.
    """
    out = {"frequency_hz": [], "reset_time_s": [], "build_time_s": []}
    for freq in [15, 25, 50, 100, 200]:
        print(f"    reset at {freq} Hz x {N_REPEATS_SOLVE} ...")
        cfg = mode_config("pyram_cached")
        cfg["source"]["frequency_hz"] = float(freq)
        builds, resets = [], []
        for r in range(N_REPEATS_SOLVE):
            gc.collect()
            t0 = time.perf_counter()
            env = _make_env(cfg)
            t1 = time.perf_counter()
            env.reset(seed=200 + r)
            t2 = time.perf_counter()
            builds.append(t1 - t0)
            resets.append(t2 - t1)
            env.close()
        out["frequency_hz"].append(freq)
        out["build_time_s"].append(_summ(builds))
        out["reset_time_s"].append(_summ(resets))
    return out


_CHILD_SNIPPET = r"""
import json, os, resource, subprocess, sys
def rss_mb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                         capture_output=True, text=True, check=True)
    return int(out.stdout.strip()) / 1024.0
def peak_rss_mb():
    # ru_maxrss is in bytes on macOS and in kB on Linux.
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1024.0 / 1024.0 if sys.platform == "darwin" else v / 1024.0
cfg = json.loads(open(sys.argv[1]).read())
from marlin.config.loader import load_config
from marlin.env.marlin_env import MarlinEnv
env = MarlinEnv(load_config(cfg))
env.reset(seed=0)
after_create = rss_mb()
peak_after_create = peak_rss_mb()
for _ in range(1000):
    env.step(env.action_space.sample())
# The instantaneous RSS is kept for the record but the figure reports the peak:
# macOS compresses pages a process has not touched for some seconds, so the RSS
# of a child that steps for 20 s (Range-dependent) falls below the RSS of one
# that finishes 1000 steps in 0.1 s, which is an artefact of the operating
# system and not of the setting.
print(json.dumps({"rss_after_create_mb": after_create,
                  "rss_after_1000_steps_mb": rss_mb(),
                  "peak_rss_after_create_mb": peak_after_create,
                  "peak_rss_after_1000_steps_mb": peak_rss_mb()}))
"""


def _run_process_rss() -> dict:
    """Absolute process RSS per mode, one fresh interpreter each."""
    out = {}
    tmp = _CHILD_CONFIG
    for mode in MODES:
        print(f"    fresh-interpreter RSS: {mode} ...")
        cfg = mode_config(mode)
        if mode == "pyram_full":  # keep the 1000-step child affordable
            cfg["source"]["frequency_hz"] = 15.0
        tmp.write_text(json.dumps(cfg))
        proc = subprocess.run(
            [sys.executable, "-c", _CHILD_SNIPPET, str(tmp)],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=str(_CHILD_CWD),
        )
        if proc.returncode != 0:
            print(f"      failed: {proc.stderr[-200:]}")
            continue
        out[mode] = {
            "label": MODES[mode]["label"],
            **json.loads(proc.stdout.strip().splitlines()[-1]),
        }
    tmp.unlink(missing_ok=True)
    return out


def _run_field_memory() -> dict:
    """Resident cached-field memory vs frequency: RSS delta vs exact size.

    One fresh interpreter per frequency; each child warms the numba JIT
    with a throwaway 15 Hz environment first, so the reported RSS delta
    across the measured environment's construction+reset isolates the
    resident field (plus solver scratch) rather than one-time compiler
    allocations.
    """
    out = {"frequency_hz": [], "rss_delta_mb": [], "field_array_mb": []}
    tmp = _CHILD_CONFIG
    for freq in [50, 100, 200, 400]:
        print(f"    field memory at {freq} Hz (fresh interpreter) ...")
        cfg = mode_config("pyram_cached")
        cfg["source"]["frequency_hz"] = float(freq)
        tmp.write_text(json.dumps(cfg))
        proc = subprocess.run(
            [sys.executable, "-c", _FIELD_CHILD, str(tmp)],
            capture_output=True,
            text=True,
            timeout=900,
            cwd=str(_CHILD_CWD),
        )
        if proc.returncode != 0:
            print(f"      failed: {proc.stderr[-300:]}")
            continue
        r = json.loads(proc.stdout.strip().splitlines()[-1])
        out["frequency_hz"].append(freq)
        out["rss_delta_mb"].append(r["rss_delta_mb"])
        out["field_array_mb"].append(r["field_array_mb"])
    tmp.unlink(missing_ok=True)
    return out


_FIELD_CHILD = r"""
import gc, json, os, subprocess, sys
def rss_mb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                         capture_output=True, text=True, check=True)
    return int(out.stdout.strip()) / 1024.0
cfg = json.loads(open(sys.argv[1]).read())
from marlin.config.loader import load_config
from marlin.env.marlin_env import MarlinEnv
# Warm the numba JIT + allocator with a throwaway low-frequency env.
warm_cfg = dict(cfg); warm_cfg = json.loads(json.dumps(cfg))
warm_cfg["source"]["frequency_hz"] = 15.0
w = MarlinEnv(load_config(warm_cfg)); w.reset(seed=0); w.close(); del w
gc.collect()
rss0 = rss_mb()
env = MarlinEnv(load_config(cfg))
env.reset(seed=0)
gc.collect()
rss1 = rss_mb()
field = getattr(env._cached_prop, "_active", None)
arr = ((field.grid.nbytes + field.ranges.nbytes + field.depths.nbytes) / 1e6
       if field is not None else float("nan"))
print(json.dumps({"rss_delta_mb": max(rss1 - rss0, 0.0),
                  "field_array_mb": arr}))
"""


def _run_mc_solve() -> dict:
    """Monte-Carlo cost sweep: full-PE solve time over random scenarios.

    Samples (frequency, extent, water depth) and records the measured
    solve time together with the exact output-grid size, so the cost
    model (time vs grid points) is characterised across the scenario
    space rather than at hand-picked configurations. Samples whose
    predicted grid exceeds ``MC_POINT_CAP`` are resampled (the cap is
    recorded in the output), bounding the sweep's wall time.
    """
    from marlin.acoustics.pyram import PyRAMModel
    from marlin.ocean.base import OceanSlice
    from marlin.ocean.sound_speed import munk_ssp

    rng = np.random.default_rng(7)
    n_samples, cap = 48, MC_POINT_CAP
    out = {
        "frequency_hz": [],
        "range_km": [],
        "depth_m": [],
        "solve_s": [],
        "grid_points": [],
        "field_mb": [],
        "point_cap": cap,
        "n_requested": n_samples,
    }

    def make_slice(range_m, depth_m):
        nr, nz = 200, 200
        ranges = np.linspace(0, range_m, nr)
        depths = np.linspace(0, depth_m, nz)
        ss = np.tile(munk_ssp(depths)[np.newaxis, :], (nr, 1))
        rr, zz = np.meshgrid(ranges, depths, indexing="ij")
        return OceanSlice(
            sound_speeds=ss,
            ranges=ranges,
            depths=depths,
            bathymetry=np.full(nr, depth_m),
            density=np.full(nr, 1.5),
            ssr=np.full(nr, 0.912),
            attenuation=np.full(nr, 0.5),
            source_depth=min(50.0, depth_m / 2),
            receiver_depth=min(50.0, depth_m / 2),
            total_range=range_m,
            rr_mesh=rr,
            zz_mesh=zz,
        )

    # Warm the JIT once so the first sample is not compiler-dominated.
    warm_model = PyRAMModel(max_range_m=10_000.0, max_depth_m=200.0)
    warm_model.run(make_slice(10_000.0, 200.0), 25.0, 50.0, 50.0)

    drawn = 0
    while len(out["solve_s"]) < n_samples and drawn < n_samples * 4:
        drawn += 1
        f = 10.0 * 10 ** rng.uniform(0.0, 1.0)  # 10-100 Hz, log-uniform
        r_km = rng.uniform(10.0, 60.0)
        d_m = rng.uniform(100.0, 2000.0)
        lam = 1500.0 / f
        predicted = (r_km * 1000 / (2 * lam)) * (d_m / (lam / 8))
        if predicted > cap:
            continue  # resampled; cap recorded above
        model = PyRAMModel(max_range_m=r_km * 1000, max_depth_m=d_m)
        res = model.run(make_slice(r_km * 1000, d_m), f, min(50.0, d_m / 2), min(50.0, d_m / 2))
        if res.model_name != "pyram":
            continue
        pts = int(len(res.ranges) * len(res.depths))
        out["frequency_hz"].append(round(f, 2))
        out["range_km"].append(round(r_km, 2))
        out["depth_m"].append(round(d_m, 1))
        out["solve_s"].append(float(res.runtime_s))
        out["grid_points"].append(pts)
        out["field_mb"].append(pts * 8 / 1e6)
        print(
            f"    {len(out['solve_s']):2d}/{n_samples}: "
            f"{f:5.1f} Hz {r_km:4.1f} km {d_m:6.1f} m -> {res.runtime_s:.2f} s"
        )
    us_per_pt = 1e6 * np.median(np.asarray(out["solve_s"]) / np.asarray(out["grid_points"]))
    out["us_per_point_median"] = float(us_per_pt)
    return out


def _run_invariance_sweeps() -> dict:
    """Depth/extent step-time flatness (text-cited, not panelled)."""
    res = {
        "depth": {"depth_m": [], "step_time_s": []},
        "extent": {"extent_km": [], "step_time_s": []},
    }
    for depth in [100, 250, 500, 1000, 2000]:
        cfg = mode_config("spherical")
        cfg["ocean"]["domain"]["z_m"] = float(depth + 50)
        cfg["ocean"]["bathymetry"]["depth_m"] = float(depth)
        cfg["source"]["position_m"] = [30000.0, 30000.0, min(250.0, depth * 0.5)]
        cfg["platform"]["position_m"] = [5000.0, 5000.0, min(100.0, depth * 0.2)]
        t = _one_trial(cfg, 100, 2000, seed=1)
        res["depth"]["depth_m"].append(depth)
        res["depth"]["step_time_s"].append(t["step_time_s"])
    for ext in [5, 10, 20, 40, 80]:
        cfg = mode_config("spherical")
        cfg["ocean"]["domain"]["x_km"] = float(ext)
        cfg["ocean"]["domain"]["y_km"] = float(ext)
        cfg["source"]["position_m"] = [ext * 750.0, ext * 750.0, 250.0]
        cfg["platform"]["position_m"] = [ext * 125.0, ext * 125.0, 100.0]
        t = _one_trial(cfg, 100, 2000, seed=1)
        res["extent"]["extent_km"].append(ext)
        res["extent"]["step_time_s"].append(t["step_time_s"])
    return res


# -- panels -------------------------------------------------------------


# Panel size for the paper's 2x2 layout: every panel is one column wide and
# 2.60 in tall, so the four sit two across a figure* with equal outer sizes;
# the axes rectangle inside each panel is fitted by _fit_axes.
_PANEL_HEIGHT = COLUMN_WIDTH_IN * 0.745  # 2.60 in
_PANEL_PAD_PT = 2.0  # white space beyond the outermost label on each side


def _fig():
    apply_style()
    return plt.subplots(figsize=(COLUMN_WIDTH_IN, _PANEL_HEIGHT))


def _fit_axes(fig: plt.Figure, ax: plt.Axes, pad_pt: float = _PANEL_PAD_PT) -> dict:
    """Move the axes out until its labels sit ``pad_pt`` inside the panel edges.

    The four panels of the paper's figure share one outer size but need
    different margins: the rotated setting names of mode_throughput and
    process_rss take a wide left band, the secondary rate axes of
    mode_throughput and geometry_scaling a top band, and the legends of
    reset_cost and process_rss a shallower one.  The tick labels, axis labels,
    secondary axis and legend are measured at the saved font size (the shared
    style forces 8 pt at save time) and the axes rectangle is set so those
    decorations fill the panel.  Three passes, because the rotated setting
    names hang below the axes by an amount that depends on the axes height.
    Prints and returns the rectangle used.
    """
    enforce_publication_fonts(fig)  # draws the figure at the saved font size
    w_in, h_in = fig.get_size_inches()
    pad = pad_pt / 72.0
    margins = rect = {}
    for _ in range(3):
        bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
            fig.dpi_scale_trans.inverted()
        )
        pos = ax.get_position()
        margins = dict(
            left=pos.x0 * w_in - bb.x0 + pad,
            right=bb.x1 - pos.x1 * w_in + pad,
            bottom=pos.y0 * h_in - bb.y0 + pad,
            top=bb.y1 - pos.y1 * h_in + pad,
        )
        rect = dict(
            left=margins["left"] / w_in,
            right=1.0 - margins["right"] / w_in,
            bottom=margins["bottom"] / h_in,
            top=1.0 - margins["top"] / h_in,
        )
        fig.subplots_adjust(**rect)
        fig.canvas.draw()
    print(
        "    margins (in): "
        + ", ".join(f"{k} {v:.2f}" for k, v in margins.items())
        + " | rect: "
        + ", ".join(f"{k}={v:.3f}" for k, v in rect.items())
    )
    return rect


def _log_minor_ticks(axis) -> None:
    """Unlabelled minor ticks at 2-9 x 10^k, so a log axis reads as one."""
    axis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10), numticks=40))
    axis.set_minor_formatter(mticker.NullFormatter())


def _fig_wide():
    apply_style()
    return plt.subplots(figsize=(COLUMN_WIDTH_IN, SLOT_THIRD * 0.85))


def plot_mode_throughput(cache: dict) -> plt.Figure:
    """Step time of each model relative to the Range-independent model.

    Absolute rates depend on the machine, so the panel shows ratios. The
    Range-dependent model at the further frequencies is placed by its ratio to
    the base-frequency rate measured in the same session."""
    fig, ax = _fig()
    mt = cache["mode_throughput"]
    f_hz = mode_config("pyram_full")["source"]["frequency_hz"]
    ref = mt["pyram_cached"]["fps"]["median"]
    labels, rel, lo, hi = [], [], [], []

    def add(label: str, s: dict, factor: float = 1.0) -> None:
        labels.append(label)
        rel.append(ref / (s["median"] * factor))
        lo.append(ref / (s["max"] * factor))
        hi.append(ref / (s["min"] * factor))

    for mode in MODES:
        if mode not in mt:
            continue
        lb = MODES[mode]["label"]
        add(f"{lb}, {f_hz:.0f} Hz" if mode == "pyram_full" else lb, mt[mode]["fps"])
    extra = sorted(cache.get("rd_freq_throughput", {}).values(), key=lambda r: r["frequency_hz"])
    base = [r for r in extra if abs(r["frequency_hz"] - f_hz) < 1e-6]
    factor = mt["pyram_full"]["fps"]["median"] / base[0]["fps"]["median"] if base else 1.0
    for rec in extra:
        if abs(rec["frequency_hz"] - f_hz) < 1e-6:
            continue  # the base frequency is already the mode_throughput bar
        add(f"Range-dependent model, {rec['frequency_hz']:.0f} Hz", rec["fps"], factor)
    y = np.arange(len(labels))[::-1]
    r = np.asarray(rel)
    x_min, x_max = 0.3, 3e4
    ax.barh(
        y,
        r - x_min,
        left=x_min,
        height=0.6,
        color=COLORS["primary"],
        xerr=[r - np.asarray(lo), np.asarray(hi) - r],
        error_kw=dict(ecolor="0.2", elinewidth=1.0, capsize=2.5),
    )
    for yi, ri in zip(y, r, strict=True):
        txt = f"{ri:,.0f}" if ri >= 10 else f"{ri:.2f}"
        long_bar = np.log10(ri / x_min) > 0.5 * np.log10(x_max / x_min)
        ax.annotate(
            txt,
            (ri, yi),
            textcoords="offset points",
            xytext=(-3 if long_bar else 3, 0),
            ha="right" if long_bar else "left",
            va="center",
            fontsize=7,
            color="white" if long_bar else "0.15",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, rotation=50, ha="right", va="center", rotation_mode="anchor")
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xscale("log")
    ax.set_xlabel("Step time relative to the range-independent model")
    ax.set_xlim(x_min, x_max)
    _fit_axes(fig, ax)
    return fig


def plot_freq_scaling(cache: dict) -> plt.Figure:
    """Per-step PE rate versus frequency (Monte-Carlo scenario samples)."""
    fig, ax = _fig_wide()
    mc = cache.get("mc_solve", {})
    if mc.get("solve_s"):
        rate = 1.0 / np.asarray(mc["solve_s"], dtype=float)
        sc = ax.scatter(
            mc["frequency_hz"],
            rate,
            s=14,
            c=np.asarray(mc["grid_points"]) / 1e6,
            cmap="viridis",
            alpha=0.85,
            lw=0,
            zorder=3,
        )
        cb = fig.colorbar(sc, ax=ax, pad=0.02)
        cb.set_label("Grid points ($10^6$)", fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
    f = cache["freq"]
    freqs = np.asarray(f["frequency_hz"], dtype=float)
    med_rate = np.array([1.0 / s["median"] for s in f["solve_time_s"]])
    ax.plot(
        freqs,
        med_rate,
        "o-",
        ms=3.5,
        lw=1.2,
        color="0.25",
        zorder=4,
        label="500 m $\\times$ 50 km column",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Range-dependent PE rate (steps/s)")
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.legend(fontsize=6, loc="lower right", framealpha=0.9)
    fig.tight_layout()
    return fig


def plot_reset_cost(cache: dict) -> plt.Figure:
    """Build time against frequency for the Range-independent and Spherical settings."""
    fig, ax = _fig()
    rc = cache["reset_cost"]
    freqs = np.asarray(rc["frequency_hz"], dtype=float)
    # Build time = environment construction + first reset (the field solve).
    b = rc.get("build_time_s") or [{"median": 0.0, "q25": 0.0, "q75": 0.0}] * len(freqs)
    med = np.array(
        [s["median"] + bb["median"] for s, bb in zip(rc["reset_time_s"], b, strict=True)]
    )
    q25 = np.array([s["q25"] + bb["q25"] for s, bb in zip(rc["reset_time_s"], b, strict=True)])
    q75 = np.array([s["q75"] + bb["q75"] for s, bb in zip(rc["reset_time_s"], b, strict=True)])
    # Frequency, the independent variable, on the horizontal axis.
    ax.errorbar(
        freqs,
        med,
        yerr=[med - q25, q75 - med],
        fmt="s-",
        ms=4,
        lw=1.3,
        color=COLORS["warning"],
        capsize=2.5,
        label=MODES["pyram_cached"]["label"],
    )
    sb = cache.get("spherical_build")
    if sb:
        sf = np.asarray(sb["frequency_hz"], dtype=float)
        sm = np.array([b["median"] for b in sb["build_time_s"]])
        s25 = np.array([b["q25"] for b in sb["build_time_s"]])
        s75 = np.array([b["q75"] for b in sb["build_time_s"]])
        ax.errorbar(
            sf,
            sm,
            yerr=[sm - s25, s75 - sm],
            fmt="o-",
            ms=3.5,
            lw=1.1,
            color="0.35",
            capsize=2.5,
            label=MODES["spherical"]["label"],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Build time (s)")
    ax.set_xticks(freqs)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    lo_t = min(med.min(), sm.min() if sb else med.min())
    yt = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
    ax.set_yticks([t for t in yt if lo_t / 2 <= t <= med.max() * 2])
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.set_ylim(lo_t * 0.6, med.max() * 1.8)
    # Minor ticks between the labelled majors, so both axes read as logarithmic.
    _log_minor_ticks(ax.xaxis)
    _log_minor_ticks(ax.yaxis)
    ax.grid(True, which="major", lw=0.3, alpha=0.4)
    ax.legend(
        fontsize=6.5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.0,
    )
    _fit_axes(fig, ax)
    return fig


def plot_process_rss(cache: dict) -> plt.Figure:
    """Peak resident memory by setting, after the build and after 1000 steps."""
    fig, ax = _fig()
    pr = cache["process_rss"]
    labels = [MODES[m]["label"] for m in MODES if m in pr]  # names as in the paper
    # Peak resident memory (ru_maxrss), which the memory compressor of macOS
    # cannot lower; see the note in _CHILD_SNIPPET.
    create = [pr[m]["peak_rss_after_create_mb"] for m in MODES if m in pr]
    stepped = [pr[m]["peak_rss_after_1000_steps_mb"] for m in MODES if m in pr]
    # Horizontal bars: the setting names sit on the y axis as in the mode_throughput panel.
    y = np.arange(len(labels))[::-1]
    w = 0.38
    ax.barh(y + w / 2, create, w, label="Build", color=COLORS["primary"], alpha=0.55)
    ax.barh(y - w / 2, stepped, w, label="Step", color=COLORS["primary"])
    for yi, v in zip(y - w / 2, stepped, strict=True):
        ax.annotate(
            f"{v:.0f}",
            (v, yi),
            textcoords="offset points",
            xytext=(4, 0),
            ha="left",
            va="center",
            fontsize=7,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, rotation=50, ha="right", va="center", rotation_mode="anchor")
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel("Peak memory use (MB)")
    ax.set_xlim(0, max(max(create), max(stepped)) * 1.25)  # room for the value labels
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)
    _fit_axes(fig, ax)
    return fig


def plot_geometry_scaling(cache: dict) -> plt.Figure:
    """Time of one parabolic-equation solution vs frequency for three named geometries.

    One curve per geometry with a power-law fit, so a reader can look
    up the geometry nearest their own problem. Greyscale except the
    training-domain geometry, which carries the emphasis colour.
    Data: ``performance_benchmarks/geometry_scaling.npz``, written by the
    ``bench-geometry-scaling`` step.
    """
    npz = np.load(
        paths.require(
            paths.OUTPUT / GROUP / "geometry_scaling.npz",
            "Run: python -m experiments.paper_a run bench-geometry-scaling",
        ),
        allow_pickle=True,
    )
    rows = json.loads(str(npz["results"]))
    from matplotlib.lines import Line2D

    fig, ax = _fig()
    mark_h, mark_l, line_h, line_l = [], [], [], []
    styles = {
        "40 km x 200 m": ("0.55", "o", "40$\\times$0.2 km"),
        "40 km x 3 km": (COLORS["primary"], "s", "40$\\times$3 km"),
        "100 km x 3 km": ("0.15", "^", "100$\\times$3 km"),
    }
    for label, (col, mark, nice) in styles.items():
        sel = [r for r in rows if r["label"] == label]
        f = np.array([r["frequency_hz"] for r in sel], dtype=float)
        s = np.array([r["solve_time_s_median"] for r in sel])
        # Frequency, the independent variable, on the horizontal axis.
        ax.plot(f, s, mark, color=col, ms=4.5, ls="", zorder=3)
        # Power-law fit t = a f^b in log space
        b, a = np.polyfit(np.log(f), np.log(s), 1)
        ff = np.geomspace(f.min(), f.max(), 100)
        ax.plot(ff, np.exp(a) * ff**b, "-", color=col, lw=1.1, zorder=2)
        mark_h.append(Line2D([], [], marker=mark, color=col, ms=4.5, ls=""))
        mark_l.append(nice)
        line_h.append(Line2D([], [], color=col, lw=1.1))
        line_l.append(f"$f^{{{b:.1f}}}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([10, 15, 25, 50, 100, 200])
    ax.set_xticklabels(["10", "15", "25", "50", "100", "200"])
    _log_minor_ticks(ax.xaxis)  # as in the reset_cost panel
    ax.set_xlabel("Frequency (Hz)")
    # The quantity is named on the axis, so the subcaption carries no text. Each
    # point is one standalone pyRAM solution, not a step of the environment.
    ax.set_ylabel("PE solution time (s)")
    # Legend inside the axes (the top edge holds the rate scale).  One legend in
    # two columns, filled column first, so each row reads: marker, domain
    # (length x water depth), fitted line, exponent.
    ax.legend(
        mark_h + line_h,
        mark_l + line_l,
        ncol=2,
        fontsize=6.5,
        loc="lower right",
        frameon=True,
        framealpha=0.9,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.4,
        labelspacing=0.2,
    )
    _fit_axes(fig, ax)
    return fig


def plot_cost_collapse(cache: dict) -> plt.Figure:
    """Per-step PE rate versus exact grid size: the sampled cost model.

    Two regimes: small grids plateau near the inverse per-solve
    overhead; large grids follow the marching cost, shown as the
    1.15 us-per-point guide.
    """
    fig, ax = _fig_wide()
    mc = cache["mc_solve"]
    pts = np.asarray(mc["grid_points"], dtype=float)
    rate = 1.0 / np.asarray(mc["solve_s"], dtype=float)
    sc = ax.scatter(
        pts / 1e6, rate, s=14, c=mc["frequency_hz"], cmap="plasma", alpha=0.85, lw=0, zorder=3
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Frequency (Hz)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ts = np.asarray(mc["solve_s"], dtype=float)
    big = pts > 2e5
    us_big = 1e6 * float(np.median(ts[big] / pts[big])) if big.any() else float("nan")
    guide_x = np.array([3e4, pts.max() * 1.6])
    ax.plot(guide_x / 1e6, 1e6 / (us_big * guide_x), "--", color="0.4", lw=1.0, zorder=2)
    ax.text(
        0.05,
        0.10,
        f"{us_big:.2f} $\\mu$s/point\nmarching cost",
        transform=ax.transAxes,
        fontsize=6.5,
        color="0.25",
        ha="left",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Solver grid points ($10^6$)")
    ax.set_ylabel("Range-dependent PE rate (steps/s)")
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-performance-benchmarks",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("--no-cache", action="store_true", help="Force re-run benchmarks")
    parser.add_argument(
        "--skip-new",
        action="store_true",
        help="Plot from the cache only; do not run benchmarks that are not cached",
    )
    args = parser.parse_args(argv)

    cache = {}
    if not args.no_cache and _CACHE_FILE.exists():
        print("  Loading cached benchmark data ...")
        cache = json.loads(_CACHE_FILE.read_text())

    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    runners = [
        ("mode_throughput", _run_mode_throughput),
        ("rd_freq_throughput", _run_rd_freq_throughput),
        ("freq", _run_freq_scaling),
        ("reset_cost", _run_reset_cost),
        ("spherical_build", _run_spherical_build),
        ("process_rss", _run_process_rss),
        ("field_memory", _run_field_memory),
        ("mc_solve", _run_mc_solve),
        ("invariance", _run_invariance_sweeps),
    ]
    for key, fn in runners:
        if key not in cache and args.skip_new:
            print(f"  (skipping uncached {key} benchmark)")
        elif key not in cache:
            print(f"  Running {key} benchmark ...")
            cache[key] = fn()

    # Stamp the machine that produced these numbers (the paper quotes it).
    try:
        cache["hardware"] = collect_hardware_info()
        print(
            f"  Benchmarked on: {cache['hardware'].get('cpu')}, "
            f"{cache['hardware'].get('memory_gb')} GB, "
            f"{cache['hardware'].get('os')}"
        )
    except Exception as exc:  # never block figure generation on this
        print(f"  (hardware stamp skipped: {exc})")

    _CACHE_FILE.write_text(json.dumps(cache, indent=2))

    panels = [
        ("mode_throughput", plot_mode_throughput),
        ("freq_scaling", plot_freq_scaling),
        ("reset_cost", plot_reset_cost),
        ("process_rss", plot_process_rss),
        ("cost_collapse", plot_cost_collapse),
        ("geometry_scaling", plot_geometry_scaling),
    ]
    for name, fn in panels:
        print(f"  Generating {name} ...")
        fig = fn(cache)
        save_panel(fig, GROUP, name)
        plt.close(fig)

    inv = cache.get("invariance", {})
    if inv:
        d = inv["depth"]["step_time_s"]
        e = inv["extent"]["step_time_s"]
        print(
            f"  depth-invariance spread: {(max(d) - min(d)) / np.median(d):.1%}"
            f" | extent: {(max(e) - min(e)) / np.median(e):.1%}"
        )
    print("Done - 6 panels.")


if __name__ == "__main__":
    main()
