"""Run discovery and parsing for the MARLIN training dashboard.

Reads only artefacts the training harness already writes, so it is safe
to point at directories a live training job is writing to:

``eval_history.csv``
    One row per evaluation: ``wall_time_s, global_step, stage_step,
    success_rate, wilson_lcb95, mean_reward, target_success_rate,
    target_mean_reward, consecutive_passes, promoted``.
``stage_state.json``
    Stage bookkeeping: budget, steps used, completion, best success.
``env_config.effective.json``
    The stage's merged environment configuration, archived at stage
    start (runs launched before this existed can be backfilled with
    ``experiments/paper_b/backfill_effective_configs.py``).
``eval_episodes/step_*.json``
    Recorded evaluation-episode trajectories (same seeded episodes at
    every evaluation), written by the promotion callback.

A *run* is one stage directory; a *training run* groups the stage chain of one
``<experiment>/<seed>`` — the unit curriculum training is reported in.
"""

from __future__ import annotations

import csv
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

# An evaluation cycle at per-step-PE fidelity can take over an hour.
DEFAULT_STALE_AFTER_S = 90 * 60

_STAGE_RE = re.compile(r"^stage_(\d+)_(.+)$")


def _to_float(row: dict, key: str) -> float:
    raw = (row.get(key) or "").strip()
    if not raw:
        return float("nan")
    try:
        return float(raw)
    except ValueError:
        return float("nan")


def stitch_wall_time(values: list[float]) -> list[float]:
    """Cumulative active seconds across checkpoint resumes.

    A resumed run restarts its wall clock, so the raw series decreases at
    each resume boundary; summing the segments recovers true elapsed
    training time.
    """
    out: list[float] = []
    offset = prev = 0.0
    for t in values:
        if t != t:  # NaN
            out.append(float("nan"))
            continue
        if t < prev:
            offset += prev
        out.append(t + offset)
        prev = t
    return out


@dataclass
class Run:
    """One training stage, as summarised for display."""

    path: Path
    experiment: str
    seed: str
    stage: str
    stage_index: int = 0
    stage_name: str = ""
    steps: float = 0.0
    budget: float = 0.0
    elapsed_s: float = 0.0
    success: float = float("nan")
    lcb: float = float("nan")
    best: float = float("nan")
    reward: float = float("nan")
    promoted: bool = False
    promoted_step: float = float("nan")
    completed: bool = False
    age_s: float = float("inf")
    history: list[float] = field(default_factory=list)
    n_evals: int = 0
    resumes: int = 0
    error: str = ""
    stale_after_s: float = DEFAULT_STALE_AFTER_S
    has_config: bool = False
    has_checkpoints: bool = False
    episode_steps: list[int] = field(default_factory=list)
    propagation: str = ""
    live_steps: float = float("nan")
    live_rate: float = float("nan")
    live_age_s: float = float("inf")
    live_source: str = ""

    @property
    def frac(self) -> float:
        return self.steps / self.budget if self.budget > 0 else 0.0

    @property
    def steps_per_s(self) -> float:
        return self.steps / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def eta_s(self) -> float:
        rate = self.steps_per_s
        if rate <= 0 or self.budget <= 0 or self.steps >= self.budget:
            return 0.0
        return (self.budget - self.steps) / rate

    @property
    def status(self) -> str:
        """One of: start, running, done, stale, error."""
        if self.error:
            return "error"
        if self.completed:
            return "done"
        if self.n_evals == 0:
            # Pre-evaluation: a fresh heartbeat upgrades the launch state
            # to running — steps are provably advancing.
            if self.live_source and self.live_age_s <= self.stale_after_s:
                return "running"
            return "start" if self.age_s <= self.stale_after_s else "stale"
        if self.age_s > self.stale_after_s:
            return "stale"
        return "running"

    @property
    def label(self) -> str:
        return f"{self.experiment}/{self.seed}"

    @property
    def run_id(self) -> str:
        return f"{self.experiment}/{self.seed}/{self.stage}"


@dataclass
class TrainingRun:
    """The ordered stage chain of one ``<experiment>/<seed>``."""

    experiment: str
    seed: str
    stages: list[Run] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.experiment}/{self.seed}"

    @property
    def status(self) -> str:
        for r in self.stages:
            if r.status in ("running", "start"):
                return r.status
        if any(r.status == "error" for r in self.stages):
            return "error"
        if any(r.status == "stale" for r in self.stages):
            return "stale"
        return "done"

    @property
    def current(self) -> Run | None:
        for r in self.stages:
            if r.status in ("running", "start", "stale", "error"):
                return r
        return self.stages[-1] if self.stages else None

    @property
    def total_steps(self) -> float:
        return sum(r.steps for r in self.stages)

    @property
    def total_elapsed_s(self) -> float:
        return sum(r.elapsed_s for r in self.stages)


def summarise_propagation(env_config: dict) -> str:
    """Human description of the acoustic propagation setting of a config."""
    prop = env_config.get("propagation", {}) or {}
    model = str(prop.get("model", "?")).lower()
    mode = str(prop.get("mode", "")).lower()
    freq = (env_config.get("source", {}) or {}).get("frequency_hz")
    f = f" at {freq:g} Hz" if isinstance(freq, (int, float)) else ""
    ocean = str((env_config.get("ocean", {}) or {}).get("type", "")).lower()
    if model == "spherical":
        return f"Spherical spreading (20 log10 r) — analytic, frequency-independent{f}"
    if model == "pyram" and mode == "full":
        return f"Per-step parabolic equation (PyRAM) — field re-solved every step{f}"
    if model == "pyram":
        per_ep = (
            "per-episode profile draw"
            if ocean == "mismatch"
            else "one solve per episode"
        )
        return f"Cached parabolic equation (PyRAM) — {per_ep}{f}"
    return f"{model} / {mode or 'default'}{f}"


def read_effective_config(run_dir: Path) -> dict | None:
    p = run_dir / "env_config.effective.json"
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            payload = json.load(fh)
        return payload.get("env_config", payload)
    except (OSError, json.JSONDecodeError):
        return None


# Parsed-CSV cache keyed by (mtime_ns, size): a dashboard poll re-parses
# only files that actually changed since the previous poll, so steady-state
# monitoring cost is a stat() per run rather than a full re-parse.
_PARSE_CACHE: dict[Path, tuple[tuple[int, int], list[dict]]] = {}


def _read_eval_history(csv_path: Path) -> tuple[list[dict], str]:
    try:
        st = csv_path.stat()
        key = (st.st_mtime_ns, st.st_size)
    except OSError as exc:
        return [], f"unreadable: {exc.__class__.__name__}"
    hit = _PARSE_CACHE.get(csv_path)
    if hit is not None and hit[0] == key:
        return hit[1], ""
    rows: list[dict] = []
    try:
        with open(csv_path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("global_step"):
                    rows.append(row)
    except OSError as exc:
        return [], f"unreadable: {exc.__class__.__name__}"
    _PARSE_CACHE[csv_path] = (key, rows)
    return rows, ""


def read_heartbeat(run_dir: Path) -> dict | None:
    """The harness's throttled ``progress.json``, or ``None``."""
    p = run_dir / "progress.json"
    try:
        with open(p, encoding="utf-8") as fh:
            hb = json.load(fh)
        hb["age_s"] = max(0.0, time.time() - p.stat().st_mtime)
        return hb
    except (OSError, json.JSONDecodeError, ValueError):
        return None


_TQDM_RE = re.compile(
    r"([\d,]+)/([\d,]+)\s*\[[^\]]*?([\d.,]+)\s*it/s"
)


def parse_log_progress(log_path: Path, tail_bytes: int = 65536) -> dict | None:
    """Steps/rate from the newest tqdm line in a training log, or ``None``.

    Fallback for runs launched before the harness wrote heartbeats.
    Console output is block-buffered when redirected to a file, so this
    can lag by minutes; the heartbeat is the reliable source.
    """
    try:
        size = log_path.stat().st_size
        with open(log_path, "rb") as fh:
            fh.seek(max(0, size - tail_bytes))
            chunk = fh.read().decode("utf-8", errors="replace")
        age = max(0.0, time.time() - log_path.stat().st_mtime)
    except OSError:
        return None
    last = None
    for m in _TQDM_RE.finditer(chunk.replace("\r", "\n")):
        last = m
    if last is None:
        return None
    try:
        return {
            "stage_step": float(last.group(1).replace(",", "")),
            "total": float(last.group(2).replace(",", "")),
            "rate": float(last.group(3).replace(",", "")),
            "age_s": age,
        }
    except ValueError:
        return None


def _episode_record_steps(run_dir: Path) -> list[int]:
    d = run_dir / "eval_episodes"
    if not d.is_dir():
        return []
    steps = []
    for p in d.glob("step_*.json"):
        try:
            steps.append(int(p.stem.split("_", 1)[1]))
        except (ValueError, IndexError):
            continue
    return sorted(steps)


def load_run(
    run_dir: Path, stale_after_s: float = DEFAULT_STALE_AFTER_S
) -> Run | None:
    """Build a :class:`Run` from a stage directory, or ``None``."""
    csv_path = run_dir / "eval_history.csv"
    state_path = run_dir / "stage_state.json"
    state: dict = {}
    if state_path.exists():
        try:
            with open(state_path, encoding="utf-8") as fh:
                state = json.load(fh)
        except (OSError, json.JSONDecodeError):
            state = {}  # mid-write; treat as absent
    if not csv_path.exists() and not state:
        return None

    stage = run_dir.name
    m = _STAGE_RE.match(stage)
    run = Run(
        path=run_dir,
        experiment=run_dir.parent.parent.name,
        seed=run_dir.parent.name,
        stage=stage,
        stage_index=int(m.group(1)) if m else 0,
        stage_name=m.group(2) if m else stage,
        stale_after_s=stale_after_s,
    )
    run.budget = float(state.get("max_timesteps") or 0.0)
    run.completed = bool(state.get("completed", False))
    try:
        run.best = float(state.get("best_success_rate"))
    except (TypeError, ValueError):
        run.best = float("nan")
    if state.get("timesteps_used"):
        run.steps = float(state["timesteps_used"])

    cfg = read_effective_config(run_dir)
    if cfg is not None:
        run.has_config = True
        run.propagation = summarise_propagation(cfg)
    run.has_checkpoints = any((run_dir / "checkpoints").glob("ckpt_*.zip")) or (
        run_dir / "model.zip"
    ).exists()
    run.episode_steps = _episode_record_steps(run_dir)

    hb = read_heartbeat(run_dir)
    if hb is not None:
        run.live_steps = float(hb.get("stage_step") or hb.get("global_step") or 0)
        wall = float(hb.get("wall_time_s") or 0)
        if wall > 0:
            run.live_rate = run.live_steps / wall
        run.live_age_s = float(hb.get("age_s", float("inf")))
        run.live_source = "heartbeat"
        run.steps = max(run.steps, run.live_steps)
        # A fresh heartbeat is proof of life even before any evaluation
        # or since a long-overdue one.
        run.age_s = min(
            run.age_s if run.age_s == run.age_s else float("inf"),
            run.live_age_s,
        )

    if not csv_path.exists():
        try:
            run.age_s = time.time() - run_dir.stat().st_mtime
        except OSError:
            run.age_s = float("inf")
        return run

    rows, err = _read_eval_history(csv_path)
    if err:
        run.error = err
        return run
    try:
        run.age_s = time.time() - csv_path.stat().st_mtime
    except OSError:
        run.age_s = float("inf")

    run.n_evals = len(rows)
    if rows:
        wall_raw = [_to_float(r, "wall_time_s") for r in rows]
        stitched = stitch_wall_time(wall_raw)
        run.resumes = sum(
            1
            for a, b in zip(wall_raw, wall_raw[1:])
            if a == a and b == b and b < a
        )
        run.elapsed_s = next(
            (v for v in reversed(stitched) if v == v), 0.0
        )
        last = rows[-1]
        run.steps = max(run.steps, _to_float(last, "global_step"))
        run.success = _to_float(last, "success_rate")
        run.lcb = _to_float(last, "wilson_lcb95")
        run.reward = _to_float(last, "mean_reward")
        run.promoted = str(last.get("promoted", "")).strip().lower() == "true"
        for r in rows:
            if str(r.get("promoted", "")).strip().lower() == "true":
                run.promoted_step = _to_float(r, "stage_step")
                break
        run.history = [_to_float(r, "success_rate") for r in rows]
        hist_best = max((v for v in run.history if v == v), default=float("nan"))
        if run.best != run.best:
            run.best = hist_best
    return run


def run_series(run_dir: Path) -> dict:
    """Full curve data for one run, for the detail view."""
    rows, err = _read_eval_history(run_dir / "eval_history.csv")
    if err:
        # No evaluations yet (or unreadable) — rollout statistics can
        # still carry the curve, which is the whole point of them.
        return {"error": err, "rollout": read_rollout_history(run_dir)}
    cols = {
        "stage_step": [],
        "global_step": [],
        "wall_h": [],
        "success": [],
        "lcb": [],
        "reward": [],
        "target_success": [],
        "promoted": [],
    }
    wall = stitch_wall_time([_to_float(r, "wall_time_s") for r in rows])
    for r, w in zip(rows, wall):
        cols["stage_step"].append(_to_float(r, "stage_step"))
        cols["global_step"].append(_to_float(r, "global_step"))
        cols["wall_h"].append(w / 3600.0 if w == w else None)
        cols["success"].append(_to_float(r, "success_rate"))
        cols["lcb"].append(_to_float(r, "wilson_lcb95"))
        cols["reward"].append(_to_float(r, "mean_reward"))
        t = _to_float(r, "target_success_rate")
        cols["target_success"].append(None if t != t else t)
        cols["promoted"].append(
            str(r.get("promoted", "")).strip().lower() == "true"
        )
    # NaN -> None for JSON
    for k in ("stage_step", "global_step", "success", "lcb", "reward"):
        cols[k] = [None if v != v else v for v in cols[k]]
    cols["rollout"] = read_rollout_history(run_dir)
    return cols


def read_rollout_history(run_dir: Path) -> dict:
    """Training-rollout statistics appended at heartbeat cadence.

    Stochastic-policy episodes from SB3's rolling buffer — available long
    before the first evaluation, and plotted distinctly from evals.
    """
    rows, err = _read_eval_history(run_dir / "rollout_history.csv")
    out: dict[str, list] = {
        "stage_step": [],
        "wall_h": [],
        "rew": [],
        "frac_positive": [],
        "len": [],
    }
    if err:
        return out
    wall = stitch_wall_time([_to_float(r, "wall_time_s") for r in rows])
    for r, w in zip(rows, wall):
        s = _to_float(r, "stage_step")
        rew = _to_float(r, "ep_rew_mean")
        fp = _to_float(r, "frac_positive")
        ln = _to_float(r, "ep_len_mean")
        out["stage_step"].append(None if s != s else s)
        out["wall_h"].append(None if w != w else w / 3600.0)
        out["rew"].append(None if rew != rew else rew)
        out["frac_positive"].append(None if fp != fp else fp)
        out["len"].append(None if ln != ln else ln)
    return out


def discover(
    root: Path, stale_after_s: float = DEFAULT_STALE_AFTER_S
) -> list[Run]:
    """Every stage directory at or below *root*."""
    runs: list[Run] = []
    if not root.exists():
        return runs
    direct = load_run(root, stale_after_s)
    if direct is not None:
        return [direct]
    seen: set[Path] = set()
    for pattern in ("**/eval_history.csv", "**/stage_state.json"):
        for hit in root.glob(pattern):
            d = hit.parent
            if d in seen or d.name.startswith("._"):
                continue
            seen.add(d)
            run = load_run(d, stale_after_s)
            if run is not None:
                runs.append(run)
    return runs


def collect_training_runs(
    roots: list[Path],
    pattern: str = "",
    stale_after_s: float = DEFAULT_STALE_AFTER_S,
) -> list[TrainingRun]:
    """Discover stages under *roots* and group them into training runs."""
    runs: list[Run] = []
    seen: set[Path] = set()
    for root in roots:
        for run in discover(root, stale_after_s):
            if run.path in seen:
                continue
            seen.add(run.path)
            runs.append(run)
    if pattern:
        runs = [r for r in runs if pattern.lower() in str(r.path).lower()]

    grouped: dict[tuple[str, str], TrainingRun] = {}
    for r in runs:
        tr = grouped.setdefault(
            (r.experiment, r.seed),
            TrainingRun(experiment=r.experiment, seed=r.seed),
        )
        tr.stages.append(r)
    out = list(grouped.values())
    for tr in out:
        tr.stages.sort(key=lambda r: r.stage_index)
    order = {"running": 0, "start": 1, "stale": 2, "error": 3, "done": 4}
    out.sort(key=lambda a: (order.get(a.status, 5), a.label))
    return out


def restart_command(
    run: Run,
    root_resolved: Path | None = None,
    root_display: Path | None = None,
) -> str:
    """The relaunch line for this stage's training run.

    Training resumes from completed stages and in-stage checkpoints, so
    re-running the same launch line continues the same model.

    When the results tree is a symlink onto external storage, the run
    paths resolve away from the repository; passing the served root in
    both its resolved and display forms keeps the printed harness path
    inside the repository, where ``run_experiments.py`` actually lives.
    """
    exp_root = run.path.parent.parent.parent  # .../results/<root>
    results_root = exp_root.name
    harness = exp_root.parent.parent / "run_experiments.py"
    if root_resolved is not None and root_display is not None:
        try:
            rel = run.path.relative_to(root_resolved)
            results_root = rel.parts[0]
            harness = root_display.parent / "run_experiments.py"
        except (ValueError, IndexError):
            pass
    seed = run.seed.removeprefix("seed_")
    return (
        f"caffeinate -ims python {harness} -e {run.experiment} "
        f"--seed {seed} --results-root {results_root}"
    )
