"""Episode trajectories for the dashboard: recorded, or rolled on demand.

Two sources, in order of preference:

1. **Recorded** — ``eval_episodes/step_*.json`` written by the promotion
   callback during training.  Free to read, and available for every
   evaluation point of runs trained with recording enabled.
2. **Rollout** — for runs without recordings (or points between them), a
   subprocess loads the checkpoint nearest the requested step and rolls
   the seeded evaluation episodes through the run's archived effective
   config.  Results are cached in ``dashboard_cache/`` inside the run
   directory, so each point is computed once.

Rollouts are read-only with respect to training: they open completed
checkpoint files only, run in a separate process, and are serialised by a
lock so at most one is in flight.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

from marlin.dashboard.core import read_effective_config

_ROLLOUT_LOCK = threading.Lock()
ROLLOUT_TIMEOUT_S = 600
N_ROLLOUT_EPISODES = 6
EVAL_SEED_BASE = 30_000


def recorded_steps(run_dir: Path) -> list[int]:
    d = run_dir / "eval_episodes"
    if not d.is_dir():
        return []
    out = []
    for p in d.glob("step_*.json"):
        try:
            out.append(int(p.stem.split("_", 1)[1]))
        except (ValueError, IndexError):
            continue
    return sorted(out)


def nearest(values: list[int], target: int) -> int | None:
    if not values:
        return None
    return min(values, key=lambda v: abs(v - target))


def load_recorded(run_dir: Path, step: int) -> dict | None:
    """The recorded episode file nearest *step*, or ``None``."""
    steps = recorded_steps(run_dir)
    hit = nearest(steps, step)
    if hit is None:
        return None
    p = run_dir / "eval_episodes" / f"step_{hit:012d}.json"
    if not p.exists():  # tolerate un-padded legacy names
        matches = list((run_dir / "eval_episodes").glob(f"step_*{hit}.json"))
        if not matches:
            return None
        p = matches[0]
    try:
        with open(p, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    payload["step"] = hit
    payload["source"] = "recorded"
    return payload


def checkpoint_steps(run_dir: Path) -> list[int]:
    out = []
    for p in (run_dir / "checkpoints").glob("ckpt_*_steps.zip"):
        try:
            out.append(int(p.name.split("_")[1]))
        except (ValueError, IndexError):
            continue
    return sorted(out)


def _cache_path(run_dir: Path, ckpt_step: int) -> Path:
    return run_dir / "dashboard_cache" / f"rollout_{ckpt_step:012d}.json"


def load_or_rollout(run_dir: Path, step: int) -> dict:
    """Episodes for *step*: recorded if available, else a cached rollout.

    Returns a payload dict with ``episodes`` (see the recorder format in
    :func:`marlin.training.curriculum.evaluate_success_rate`), ``step``
    (the step actually served), and ``source`` in
    ``{"recorded", "rollout", "rollout-cache"}`` — or an ``error``.
    """
    rec = load_recorded(run_dir, step)
    if rec is not None:
        return rec

    if read_effective_config(run_dir) is None:
        return {
            "error": "No recorded episodes and no archived environment "
            "config for this run (env_config.effective.json). Backfill "
            "configs with experiments/paper_b/backfill_effective_configs.py "
            "to enable on-demand rollouts."
        }

    ckpts = checkpoint_steps(run_dir)
    final_model = run_dir / "model.zip"
    target: int | None = None
    model_path: Path | None = None
    if ckpts:
        candidates = [c for c in ckpts if c <= step] or ckpts[:1]
        target = candidates[-1]
        model_path = run_dir / "checkpoints" / f"ckpt_{target}_steps.zip"
    elif final_model.exists():
        target = step
        model_path = final_model
    if model_path is None or not model_path.exists():
        return {"error": "No checkpoint available for this run yet."}

    cache = _cache_path(run_dir, target)
    if cache.exists():
        try:
            with open(cache, encoding="utf-8") as fh:
                payload = json.load(fh)
            payload["source"] = "rollout-cache"
            return payload
        except (OSError, json.JSONDecodeError):
            pass  # recompute

    with _ROLLOUT_LOCK:
        if cache.exists():  # raced another request
            try:
                with open(cache, encoding="utf-8") as fh:
                    payload = json.load(fh)
                payload["source"] = "rollout-cache"
                return payload
            except (OSError, json.JSONDecodeError):
                pass
        cmd = [
            sys.executable,
            "-m",
            "marlin.dashboard.rollout_worker",
            str(run_dir),
            str(model_path),
            str(target),
            str(N_ROLLOUT_EPISODES),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=ROLLOUT_TIMEOUT_S
            )
        except subprocess.TimeoutExpired:
            return {"error": f"Rollout timed out after {ROLLOUT_TIMEOUT_S}s."}
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        return {"error": "Rollout failed: " + (" | ".join(tail) or "unknown")}
    try:
        with open(cache, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        return {"error": f"Rollout wrote no readable cache: {exc}"}
    payload["source"] = "rollout"
    return payload
