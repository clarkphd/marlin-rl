"""Environment summary and visualiser for the dashboard.

From a run's archived effective config this module produces

* a structured summary (domain, ocean, propagation setting, source,
  sensor, reward, episode bounds) with the propagation simulation stated
  in words, and
* a rendered figure of the environment — bathymetry/domain plan, the
  sound-speed profile, and a transmission-loss slice computed with the
  run's own propagation setting — generated lazily in a subprocess and
  cached as PNG in ``dashboard_cache/``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

from marlin.dashboard.core import read_effective_config, summarise_propagation

_FIG_LOCK = threading.Lock()
FIG_TIMEOUT_S = 300


def env_summary(run_dir: Path) -> dict:
    cfg = read_effective_config(run_dir)
    if cfg is None:
        return {
            "error": "Environment config not archived for this run "
            "(pre-dashboard launch). Backfill with "
            "experiments/paper_b/backfill_effective_configs.py."
        }
    ocean = cfg.get("ocean", {}) or {}
    dom = ocean.get("domain", {}) or {}
    src = cfg.get("source", {}) or {}
    plat = cfg.get("platform", {}) or {}
    sensor = plat.get("sensor", {}) or {}
    move = plat.get("movement", {}) or {}
    rew = cfg.get("reward", {}) or {}
    noise = cfg.get("noise", {}) or {}
    bathy = ocean.get("bathymetry", {}) or {}
    ssp = ocean.get("sound_speed", {}) or {}
    term = cfg.get("termination", {}) or {}
    sim = cfg.get("simulation", {}) or {}

    n_dirs = move.get("n_directions")
    dives = move.get("dive_angles_deg") or []
    n_actions = (
        n_dirs * max(1, len(dives))
        if isinstance(n_dirs, int)
        else None
    )
    dt = sim.get("time_step_s") or cfg.get("time_step_s")

    def pos(v):
        if isinstance(v, (list, tuple)):
            return "(" + ", ".join(f"{x / 1000:g}" for x in v[:2]) + ") km"
        return str(v)

    return {
        "propagation": summarise_propagation(cfg),
        "ocean": {
            "type": ocean.get("type"),
            "domain_km": [dom.get("x_km"), dom.get("y_km")],
            "depth_m": dom.get("z_m"),
            "bathymetry": bathy.get("type"),
            "seabed_m": bathy.get("depth_m"),
            "sound_speed": ssp.get("type"),
            "region": ocean.get("region"),
            "mismatch_scale": ocean.get("mismatch_scale"),
        },
        "source": {
            "frequency_hz": src.get("frequency_hz"),
            "level_db": src.get("source_level_db"),
            "position": pos(src.get("position_m")),
        },
        "platform": {
            "position": pos(plat.get("position_m")),
            "speed_ms": plat.get("velocity_ms"),
            "battery_h": plat.get("battery_hours"),
            "n_actions": n_actions,
            "sensor_threshold_db": sensor.get("threshold_db"),
        },
        "noise_db": noise.get("level_db"),
        "reward": rew,
        "capture_radius_km": (term.get("min_range_m") or 0) / 1000 or None,
        "time_step_s": dt,
    }


def env_figure_png(run_dir: Path) -> tuple[bytes | None, str]:
    """The cached environment figure, rendering it on first request.

    Returns ``(png_bytes, error)`` with exactly one of the two set.
    """
    if read_effective_config(run_dir) is None:
        return None, "Environment config not archived for this run."
    cache = run_dir / "dashboard_cache" / "environment_v2.png"
    if cache.exists():
        try:
            return cache.read_bytes(), ""
        except OSError:
            pass
    with _FIG_LOCK:
        if cache.exists():
            try:
                return cache.read_bytes(), ""
            except OSError:
                pass
        cmd = [
            sys.executable,
            "-m",
            "marlin.dashboard.envfig_worker",
            str(run_dir),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=FIG_TIMEOUT_S
            )
        except subprocess.TimeoutExpired:
            return None, f"Environment render timed out after {FIG_TIMEOUT_S}s."
    if proc.returncode != 0 or not cache.exists():
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        return None, "Environment render failed: " + (
            " | ".join(tail) or "unknown"
        )
    try:
        return cache.read_bytes(), ""
    except OSError as exc:
        return None, f"Unreadable figure cache: {exc}"


def summary_json(run_dir: Path) -> str:
    return json.dumps(env_summary(run_dir))
