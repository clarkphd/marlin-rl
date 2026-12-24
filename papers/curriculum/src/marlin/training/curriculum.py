"""Curriculum learning — staged training with automatic promotion.

A *curriculum* is a linear sequence of stages (S1→S6), each progressively
harder.  The runner trains the current stage until the success metric is met,
then warm-starts the next stage with the same policy weights.

Stage progression
-----------------
**Spatial complexity** (spherical propagation, idealised ocean)

- **S1  Fixed–Fixed**    — both source and platform at fixed positions.
  Fast credit assignment: learn what observations mean.
- **S2  Fixed–Random**   — source fixed, platform randomised.
  Generalise across starting positions.
- **S3  Random–Random**  — both positions randomised (target spatial task).
  Full spatial generalisation.

**Acoustic fidelity** (real ocean, PyRAM)

- **S4  Interpolated PE** — cached median-SSP PyRAM (~4 600 FPS).
  Transfer spatial policy to realistic propagation cheaply.
- **S5  Full PE**         — per-step dynamic-SSP PyRAM (~110 FPS @ 15 Hz, 8 envs).
  Fine-tune under full acoustic variability.

**Environmental realism** (real bathymetry + CMEMS)

- **S6  Real ocean**      — GEBCO bathymetry + CMEMS sound-speed fields.
  Domain transfer from idealised to real environment.

**Experimental: SSP mismatch** (branching from S5 or S6)

After completing S5 or S6, an SSP-mismatch stage can be appended to study
whether training with calibrated observation–reality mismatch produces a
more robust deployed model.  Two variants:

- **S7a** — mismatch on top of interpolated PE (branch from S5)
- **S7b** — mismatch on top of full PE (branch from S6)

Comparing S7a vs S7b answers: does the agent need full PE *and* mismatch,
or is interpolated PE + mismatch sufficient for robust deployment?

No-curriculum baseline
---------------------
``create_no_curriculum_baseline()`` returns a single stage equivalent to S3
(random–random, spherical) to compare whether the curriculum helps.

Use :func:`create_curriculum` for the main S1→S6 pipeline,
:func:`create_curriculum_with_mismatch` to append mismatch branches.

Success rate is measured as the fraction of evaluation episodes where the
agent terminates with ``reason == "reached_source"`` (min-range detection).
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError:  # SB3 optional; fail late in CurriculumRunner
    BaseCallback = object  # type: ignore[assignment,misc]

import numpy as np

from marlin.config.loader import _deep_merge

logger = logging.getLogger(__name__)


# ── Data classes ──────────────────────────────────────────────────────


@dataclass
class CurriculumStage:
    """One stage of a curriculum."""

    name: str
    config_overrides: dict[str, Any] = field(default_factory=dict)
    success_threshold: float = 0.7
    min_timesteps: int = 100_000      # as CurriculumStageConfig in config/schema.py
    max_timesteps: int = 5_000_000
    eval_episodes: int = 50
    eval_freq: int = 50_000           # as CurriculumStageConfig in config/schema.py

    # Promotion statistics
    min_reward: float = 0.0  # mean eval reward must also reach this
    promotion_rule: str = "mean"  # "mean" | "lcb95" (Wilson lower bound)
    required_consecutive: int = 1  # consecutive passing evals to promote
    early_stop: bool = True  # stop training as soon as promotion fires

    # Per-stage training overrides (optional)
    n_envs: int | None = None
    ppo_n_steps: int | None = None
    learning_rate: float | None = None
    ent_coef: float | None = None

    # Per-stage Optuna re-optimisation (optional)
    optuna_trials: int = 0  # 0 = disabled, >0 = run this many trials
    optuna_budget: int = 500_000  # timesteps per trial
    optuna_eval_episodes: int = 30

    # Periodic checkpointing during the stage (for resume after crash)
    checkpoint_freq: int = 5_000_000  # 0 = disabled; saves every N env steps

    # Hand-over of the environmental inputs: zero the first-layer columns of the bathymetry and sound-speed
    # slots when the model is carried over from the previous stage (see zero_untrained_env_inputs()).
    zero_untrained_env_inputs: bool = False

    # ── prog-v2 (3 Nov 2026): alternating gate sets, plateau stop, gate checkpoint ─────────────────
    # As CurriculumStageConfig in config/schema.py; the defaults are the legacy behaviour.
    gate_alternate_sets: bool = False  # alternate evaluations between gate sets A and B
    gate_set_b_offset: int = 500  # seed offset of set B from set A
    eval_seed_offset: int | None = None  # set A base = seed * 100000 + offset (None: (index + 1) * 1000)
    plateau_patience: int | None = None  # K evaluations without a new best LCB end the stage (None: off)
    plateau_min_evals: int = 20  # ... once at least this many evaluations have run
    plateau_window: int = 1  # plateau metric: 1 = evaluation LCB (legacy); w > 1 = mean success of the last w evaluations
    plateau_after_gate: bool = False  # count the plateau only after the gate has passed (4 Nov 2026)
    save_gate_model: bool = False  # save gate_model.zip when the gate first passes

    @property
    def uses_gate_protocol(self) -> bool:
        """True when any prog-v2 gate or plateau setting departs from the legacy defaults."""
        return bool(self.gate_alternate_sets or self.plateau_patience is not None or self.save_gate_model)


@dataclass
class CurriculumResult:
    """Result from running one curriculum stage."""

    stage_name: str
    mean_reward: float
    success_rate: float
    timesteps_used: int
    promoted: bool
    best_success_rate: float = 0.0
    #: prog-v2: why the stage ended ("gate", "plateau", "cap"; "skipped" for a completed stage on disk).
    stop_reason: str = ""
    #: prog-v2: stage step at which the promotion gate first passed (None if it never did).
    gate_stage_step: int | None = None


# ── Evaluation ────────────────────────────────────────────────────────


def wilson_lower_bound(successes: int, n: int, z: float = 1.96) -> float:
    """Wilson score lower confidence bound on a binomial proportion.

    Wilson (1927); z = 1.96 gives the lower edge of the 95 % interval.
    Used as a promotion metric robust to small-sample evaluation noise:
    a stage promotes only when we are confident the true success rate
    meets the threshold, not merely when one evaluation got lucky.
    """
    if n <= 0:
        return 0.0
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, (centre - margin) / denom)


def _vec_inner_env(env):
    """The unwrapped Marlin env behind a (Dummy)VecEnv, or ``None``."""
    try:
        return env.envs[0].unwrapped
    except (AttributeError, IndexError):
        return None


def _probe_positions(env) -> tuple[list[float] | None, list[float] | None]:
    """(platform_xyz, source_xyz) in metres, or (None, None)."""
    inner = _vec_inner_env(env)
    if inner is None:
        return None, None
    try:
        p = [float(v) for v in inner.platform.position[:3]]
        s = [float(v) for v in inner.source.position[:3]]
        return p, s
    except (AttributeError, TypeError, IndexError):
        return None, None


def evaluate_success_rate(
    model,
    env,
    n_episodes: int,
    deterministic: bool = True,
    seed: int | None = None,
    record_episodes: int = 0,
    record_path: "Path | None" = None,
) -> tuple[float, float]:
    """Evaluate success rate by checking termination reason.

    An episode counts as a *success* if the ``info`` dict from the terminal
    step contains ``info["reason"] == "reached_source"``.  Falls back to
    positive-total-reward if ``reason`` is absent (older envs).

    Works with SB3 VecEnv auto-reset: terminal-step info is stored in
    ``infos[i]["terminal_info"]`` after the env auto-resets.

    Parameters
    ----------
    seed
        When given, episode ``i`` resets the env with ``seed + i`` (via the
        VecEnv ``seed()`` API), so the same evaluation episode set is reused
        every call — paired comparisons across training time and exact
        reproducibility across reruns.
    record_episodes, record_path
        When ``record_episodes > 0`` and a path is given, the trajectories
        of the first ``record_episodes`` episodes (platform track, source
        position, per-step SNR and reward, outcome) are written to
        ``record_path`` as JSON.  Because the episode set is seeded, these
        are the *same* episodes at every evaluation, so successive records
        show one policy evolving on fixed tasks.  Recording adds no extra
        rollouts — it only annotates episodes that run anyway.

    Returns
    -------
    success_rate, mean_reward
    """
    successes = 0
    total_reward_sum = 0.0
    recorded: list[dict] = []
    for ep in range(n_episodes):
        if seed is not None and hasattr(env, "seed"):
            env.seed(seed + ep)
        obs = env.reset()
        rec: dict | None = None
        if ep < record_episodes and record_path is not None:
            p0, s0 = _probe_positions(env)
            if p0 is not None:
                rec = {
                    "episode": ep,
                    "seed": None if seed is None else seed + ep,
                    "source_m": s0,
                    "track_m": [p0],
                    "snr_db": [],
                    "reward": [],
                }
        done = False
        ep_reward = 0.0
        info: dict = {}
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, dones, infos = env.step(action)
            # VecEnv wraps in arrays/lists
            info = infos[0] if isinstance(infos, (list, tuple)) else infos
            r = float(reward[0]) if hasattr(reward, "__len__") else float(reward)
            ep_reward += r
            done = bool(dones[0]) if hasattr(dones, "__len__") else bool(dones)
            if rec is not None:
                p, _s = _probe_positions(env)
                if p is not None and not done:
                    # After a terminal step the VecEnv has auto-reset, so
                    # the probed position belongs to the next episode.
                    rec["track_m"].append(p)
                snr = info.get("snr")
                rec["snr_db"].append(None if snr is None else float(snr))
                rec["reward"].append(r)

        total_reward_sum += ep_reward

        # SB3 VecEnv auto-resets on done and moves the terminal info to
        # info["terminal_info"].  Check there first, then fall back.
        terminal_info = info.get("terminal_info", info)
        reason = terminal_info.get("reason", "")
        if reason == "reached_source":
            successes += 1
        elif not reason and ep_reward > 0:
            # Fallback for envs that don't set "reason"
            successes += 1
        if rec is not None:
            rec["outcome"] = reason or ("success" if ep_reward > 0 else "unknown")
            rec["success"] = reason == "reached_source" or (
                not reason and ep_reward > 0
            )
            rec["total_reward"] = ep_reward
            rec["steps"] = len(rec["reward"])
            recorded.append(rec)

    if record_path is not None and recorded:
        try:
            record_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = record_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"episodes": recorded}, f)
            tmp.replace(record_path)
        except OSError:
            logger.warning("Could not write episode record at %s", record_path)

    n = max(n_episodes, 1)
    return successes / n, total_reward_sum / n


# ── Promotion callback ───────────────────────────────────────────────


class _PromotionEvalCallback(BaseCallback):
    """Eval callback used inside curriculum stages.

    Evaluates at the first opportunity at/after each ``eval_freq`` boundary
    past the stage burn-in (robust to vectorised step increments), with a
    fixed seed-derived episode set so successive evaluations are paired.
    Promotion fires when the promotion metric (raw proportion or Wilson
    lower 95 % bound) meets the threshold AND the mean reward meets
    ``min_reward``, for ``required_consecutive`` evaluations in a row.
    Optionally also evaluates the current policy on the curriculum's
    target task each round, and appends every round to ``eval_history.csv``.
    """

    _HISTORY_FIELDS = [
        "wall_time_s",
        "global_step",
        "stage_step",
        "success_rate",
        "wilson_lcb95",
        "mean_reward",
        "target_success_rate",
        "target_mean_reward",
        "consecutive_passes",
        "promoted",
    ]
    #: prog-v2: columns appended to eval_history.csv only when the stage uses the gate protocol.
    _GATE_FIELDS = [
        "gate_set",
        "eval_seed",
        "n_evals",
        "best_lcb95",
        "evals_since_best",
        "plateau_reached",
    ]

    def __init__(
        self,
        eval_env,
        stage: CurriculumStage,
        start_timesteps: int = 0,
        verbose: int = 0,
        eval_seed: int | None = None,
        target_eval_env=None,
        target_eval_seed: int | None = None,
        target_eval_episodes: int | None = None,
        target_eval_every: int = 1,
        history_path: str | Path | None = None,
        best_model_path: str | Path | None = None,
        record_episodes: int | None = None,
        gate_model_path: str | Path | None = None,
        gate_state_path: str | Path | None = None,
    ) -> None:
        super().__init__(verbose=verbose)
        # Episode recording annotates the first K seeded evaluation
        # episodes (which run regardless) for dashboard playback.  Set
        # the environment variable MARLIN_EVAL_RECORD=0 for a fully
        # headless run: evaluation then behaves byte-identically to the
        # pre-recording harness, with only eval_history.csv and SB3's own
        # console output.
        if record_episodes is None:
            try:
                record_episodes = int(
                    os.environ.get("MARLIN_EVAL_RECORD", "3")
                )
            except ValueError:
                record_episodes = 3
        self.record_episodes = max(0, record_episodes)
        # Progress heartbeat: a tiny JSON written at most every 30 s so
        # long pre-evaluation stretches (hours at per-step-PE fidelity)
        # are observable without parsing buffered console output.
        # Disable with MARLIN_PROGRESS_HEARTBEAT=0.
        self._hb_enabled = (
            os.environ.get("MARLIN_PROGRESS_HEARTBEAT", "1") != "0"
            and history_path is not None
        )
        self._hb_last = 0.0
        self._hb_counter = 0
        self.eval_env = eval_env
        self.stage = stage
        self.start_timesteps = start_timesteps
        self.eval_seed = eval_seed
        self.target_eval_env = target_eval_env
        self.target_eval_seed = target_eval_seed
        self.target_eval_episodes = target_eval_episodes or stage.eval_episodes
        self.target_eval_every = max(1, target_eval_every)
        self._eval_round = 0
        self.history_path = Path(history_path) if history_path else None
        self.best_model_path = Path(best_model_path) if best_model_path else None
        self.best_success = 0.0
        self.last_success = 0.0
        self.consecutive_passes = 0
        self.promoted = False
        self._start_wall = time.time()
        # ── prog-v2 gate protocol state (inert unless stage.uses_gate_protocol) ──
        self.gate_model_path = Path(gate_model_path) if gate_model_path else None
        self.gate_state_path = Path(gate_state_path) if gate_state_path else None
        self.n_evals = 0  # evaluations run in this stage (training and final)
        self.best_lcb: float | None = None  # best Wilson lower bound so far
        self.evals_since_best = 0  # consecutive evaluations without a new best lower bound
        self.plateau_reached = False
        self._succ_hist: list[float] = []  # success rate of every evaluation (plateau window)
        self.stop_reason: str | None = None  # "gate" or "plateau" when this callback ended training
        self.gate_stage_step: int | None = None
        self.gate_global_step: int | None = None
        self._gate_log: list[dict[str, Any]] = []  # one snapshot per evaluation (gate_state.json)
        # First eval boundary: the first eval_freq multiple at/after burn-in
        if stage.eval_freq > 0:
            self._next_eval = max(
                stage.eval_freq,
                math.ceil(max(stage.min_timesteps, 1) / stage.eval_freq)
                * stage.eval_freq,
            )
        else:
            self._next_eval = None

    def _append_history(self, row: dict[str, Any]) -> None:
        if self.history_path is None:
            return
        fields = self._HISTORY_FIELDS + (self._GATE_FIELDS if self.stage.uses_gate_protocol else [])
        try:
            new_file = not self.history_path.exists()
            with open(self.history_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
        except OSError:
            logger.warning("Could not append eval history at %s", self.history_path)

    def run_evaluation(self, stage_step: int) -> tuple[float, float]:
        """Run one promotion evaluation round (also used for the final eval).

        Returns the stage (success_rate, mean_reward) for this round.
        """
        rec_path = None
        if self.history_path is not None and self.record_episodes > 0:
            rec_path = (
                self.history_path.parent
                / "eval_episodes"
                / f"step_{int(stage_step):012d}.json"
            )
        gate_set, eval_seed = self.gate_set_for(self.n_evals)
        success, mean_r = evaluate_success_rate(
            self.model,
            self.eval_env,
            self.stage.eval_episodes,
            seed=eval_seed,
            record_episodes=self.record_episodes,
            record_path=rec_path,
        )
        n = self.stage.eval_episodes
        lcb = wilson_lower_bound(round(success * n), n)
        metric = lcb if self.stage.promotion_rule == "lcb95" else success
        passing = (
            metric >= self.stage.success_threshold
            and mean_r >= self.stage.min_reward
        )
        self.consecutive_passes = self.consecutive_passes + 1 if passing else 0
        newly_promoted = (
            not self.promoted
            and self.consecutive_passes >= self.stage.required_consecutive
        )
        if newly_promoted:
            self.promoted = True
        # prog-v2: plateau bookkeeping (see _plateau_update).
        self._plateau_update(success, lcb, self.promoted)
        if newly_promoted and self.stage.save_gate_model:
            self.gate_stage_step = int(stage_step)
            self.gate_global_step = int(self.num_timesteps)
            if self.gate_model_path is not None:
                try:
                    self.model.save(str(self.gate_model_path))
                    logger.info(
                        "[%s] gate checkpoint saved at stage step %d -> %s",
                        self.stage.name, stage_step, self.gate_model_path,
                    )
                except OSError:
                    logger.warning("Could not save gate model at %s", self.gate_model_path)

        target_success: float | None = None
        target_reward: float | None = None
        if (
            self.target_eval_env is not None
            and self._eval_round % self.target_eval_every == 0
        ):
            target_success, target_reward = evaluate_success_rate(
                self.model,
                self.target_eval_env,
                self.target_eval_episodes,
                seed=self.target_eval_seed,
            )
        self._eval_round += 1

        self.last_success = success
        if success > self.best_success and self.best_model_path is not None:
            try:
                self.model.save(str(self.best_model_path))
            except OSError:
                logger.warning("Could not save best model at %s", self.best_model_path)
        self.best_success = max(self.best_success, success)

        if self.verbose:
            target_note = (
                f", target={target_success * 100:.1f}%"
                if target_success is not None
                else ""
            )
            if self.stage.uses_gate_protocol:
                # best_lcb is None until the plateau starts counting (after the gate under plateau_after_gate)
                best = "n/a" if self.best_lcb is None else f"{self.best_lcb * 100:.1f}%"
                target_note += (
                    f", set {gate_set} (seed {eval_seed}), eval {self.n_evals}, plateau best {best}, "
                    f"{self.evals_since_best} since best"
                    + (", PLATEAU" if self.plateau_reached else "")
                )
            logger.info(
                "[%s] eval @ stage step %d: success=%.1f%% (lcb95=%.1f%%, "
                "best=%.1f%%), reward=%.2f, streak=%d%s",
                self.stage.name,
                stage_step,
                success * 100,
                lcb * 100,
                self.best_success * 100,
                mean_r,
                self.consecutive_passes,
                target_note,
            )
        if newly_promoted:
            logger.info(
                "[%s] promotion gate passed at stage step %d "
                "(%s=%.1f%% >= %.1f%%, reward %.1f >= %.1f, streak %d/%d).",
                self.stage.name,
                stage_step,
                self.stage.promotion_rule,
                metric * 100,
                self.stage.success_threshold * 100,
                mean_r,
                self.stage.min_reward,
                self.consecutive_passes,
                self.stage.required_consecutive,
            )

        row = {
            "wall_time_s": round(time.time() - self._start_wall, 1),
            "global_step": int(self.num_timesteps),
            "stage_step": int(stage_step),
            "success_rate": success,
            "wilson_lcb95": lcb,
            "mean_reward": mean_r,
            "target_success_rate": (
                "" if target_success is None else target_success
            ),
            "target_mean_reward": (
                "" if target_reward is None else target_reward
            ),
            "consecutive_passes": self.consecutive_passes,
            "promoted": self.promoted,
        }
        if self.stage.uses_gate_protocol:
            row.update({
                "gate_set": gate_set,
                "eval_seed": eval_seed,
                "n_evals": self.n_evals,
                "best_lcb95": self.best_lcb,
                "evals_since_best": self.evals_since_best,
                "plateau_reached": self.plateau_reached,
            })
            self._gate_log.append({
                "stage_step": int(stage_step),
                "global_step": int(self.num_timesteps),
                "gate_set": gate_set,
                "eval_seed": eval_seed,
                "success_rate": success,
                "wilson_lcb95": lcb,
                "mean_reward": mean_r,
                "passing": bool(passing),
                "snapshot": self._gate_snapshot(),
            })
            self._persist_gate_state()
        self._append_history(row)
        return success, mean_r

    # ── prog-v2: gate sets and the persisted gate state ──────────────────────────────────────────────

    def _plateau_update(self, success: float, lcb: float, promoted: bool) -> None:
        """Advance the plateau bookkeeping by one evaluation.

        The metric is the evaluation's Wilson lower bound (``plateau_window`` 1, legacy) or the mean success rate
        of the last ``plateau_window`` evaluations; a new best is strictly greater than every earlier value. With
        ``plateau_after_gate`` the metric is tracked only from the evaluation at which the gate passes, so a stage
        that has not yet learned runs to its cap. The plateau is reached after ``plateau_patience`` consecutive
        evaluations without a new best, once ``plateau_min_evals`` evaluations have run.
        """
        self.n_evals += 1
        self._succ_hist.append(float(success))
        w = max(1, int(getattr(self.stage, "plateau_window", 1) or 1))
        metric = lcb if w == 1 else (sum(self._succ_hist[-w:]) / w if len(self._succ_hist) >= w else None)
        active = (not getattr(self.stage, "plateau_after_gate", False)) or promoted
        if metric is not None and active:
            if self.best_lcb is None or metric > self.best_lcb:
                self.best_lcb = metric
                self.evals_since_best = 0
            else:
                self.evals_since_best += 1
        patience = self.stage.plateau_patience
        if (
            patience is not None
            and active
            and self.best_lcb is not None
            and self.n_evals >= self.stage.plateau_min_evals
            and self.evals_since_best >= patience
        ):
            self.plateau_reached = True

    def gate_set_for(self, eval_index: int) -> tuple[str, int | None]:
        """The gate set and seed base of the ``eval_index``-th evaluation (0-based) of the stage.

        Legacy (``gate_alternate_sets`` false): set A, ``eval_seed``, every time. Alternating: set A at
        even indices and set B, ``eval_seed + gate_set_b_offset``, at odd ones; episode ``i`` of a set
        resets with ``base + i``, so the two sets are disjoint when the offset is at least the set size.
        """
        if not self.stage.gate_alternate_sets or self.eval_seed is None:
            return "A", self.eval_seed
        if eval_index % 2 == 0:
            return "A", self.eval_seed
        return "B", self.eval_seed + int(self.stage.gate_set_b_offset)

    def _gate_snapshot(self) -> dict[str, Any]:
        return {
            "n_evals": self.n_evals,
            "best_lcb": self.best_lcb,
            "evals_since_best": self.evals_since_best,
            "plateau_reached": self.plateau_reached,
            "consecutive_passes": self.consecutive_passes,
            "promoted": self.promoted,
            "gate_stage_step": self.gate_stage_step,
            "gate_global_step": self.gate_global_step,
        }

    def _persist_gate_state(self) -> None:
        if self.gate_state_path is None:
            return
        try:
            tmp = self.gate_state_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"stage": self.stage.name, "evaluations": self._gate_log}, f, indent=1)
            tmp.replace(self.gate_state_path)
        except OSError:
            logger.warning("Could not write gate state at %s", self.gate_state_path)

    def restore_gate_state(self, resume_stage_step: int) -> int:
        """Replay the persisted evaluations made at or before ``resume_stage_step`` (prog-v2 stages only).

        A stage resumed from an in-stage checkpoint continues the gate protocol where the checkpoint
        left it: the evaluation count (and so the A/B alternation), the best lower bound, the
        evaluations since the best, the pass streak and the gate step. Evaluations recorded after the
        checkpoint belong to training that is repeated and are dropped; a gate checkpoint saved by
        them is moved aside to ``gate_model.superseded.zip``. Returns the number of evaluations kept.
        """
        if not self.stage.uses_gate_protocol or self.gate_state_path is None or not self.gate_state_path.exists():
            return 0
        try:
            with open(self.gate_state_path, encoding="utf-8") as f:
                log = list(json.load(f).get("evaluations", []))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            logger.warning("Could not read gate state at %s; the gate protocol restarts", self.gate_state_path)
            return 0
        kept = [e for e in log if int(e.get("stage_step", 0)) <= int(resume_stage_step)]
        self._gate_log = kept
        if kept:
            snap = kept[-1]["snapshot"]
            # Replay the plateau bookkeeping under the stage's current settings (so a change of plateau rule
            # applies to the evaluations already made), then take the gate state from the last snapshot.
            self.n_evals, self.best_lcb, self.evals_since_best, self.plateau_reached = 0, None, 0, False
            self._succ_hist = []
            for e in kept:
                self._plateau_update(float(e["success_rate"]), float(e["wilson_lcb95"]),
                                     bool(e.get("snapshot", {}).get("promoted", False)))
            self.consecutive_passes = int(snap["consecutive_passes"])
            self.promoted = bool(snap["promoted"])
            self.gate_stage_step = snap.get("gate_stage_step")
            self.gate_global_step = snap.get("gate_global_step")
        if not self.promoted and self.gate_model_path is not None and self.gate_model_path.exists():
            aside = self.gate_model_path.with_name("gate_model.superseded.zip")
            self.gate_model_path.replace(aside)
            logger.warning("Gate checkpoint %s came after the resume point; moved to %s", self.gate_model_path, aside)
        self._persist_gate_state()
        logger.info(
            "[%s] gate state restored at stage step %d: %d of %d evaluations kept (best lcb95 %s, %d since best, "
            "streak %d, promoted %s)", self.stage.name, resume_stage_step, len(kept), len(log),
            "-" if self.best_lcb is None else f"{self.best_lcb * 100:.1f}%", self.evals_since_best,
            self.consecutive_passes, self.promoted,
        )
        return len(kept)

    _ROLLOUT_FIELDS = [
        "wall_time_s",
        "global_step",
        "stage_step",
        "n_episodes",
        "ep_rew_mean",
        "ep_len_mean",
        "frac_positive",
    ]

    def _rollout_stats(self) -> dict | None:
        """Summary of SB3's rolling episode-info buffer (training rollouts).

        These are *stochastic-policy* training episodes, not evaluations:
        noisier and biased by exploration, but available from the first
        rollout — hours before the first evaluation at slow fidelities.
        ``frac_positive`` (share of episodes ending with positive return)
        is a success proxy under the minimum-time reward, where captures
        end near +1000 and failures near -864.
        """
        buf = getattr(self.model, "ep_info_buffer", None)
        if not buf:
            return None
        rewards = [e["r"] for e in buf if "r" in e]
        lengths = [e["l"] for e in buf if "l" in e]
        if not rewards:
            return None
        return {
            "n_episodes": len(rewards),
            "ep_rew_mean": sum(rewards) / len(rewards),
            "ep_len_mean": (
                sum(lengths) / len(lengths) if lengths else float("nan")
            ),
            "frac_positive": sum(1 for r in rewards if r > 0) / len(rewards),
        }

    def _heartbeat(self, stage_step: int) -> None:
        """Write progress.json (+ rollout history row), throttled."""
        now = time.time()
        if now - self._hb_last < 30.0:
            return
        self._hb_last = now
        path = self.history_path.parent / "progress.json"
        try:
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "global_step": int(self.num_timesteps),
                        "stage_step": int(stage_step),
                        "wall_time_s": round(now - self._start_wall, 1),
                        "written_at": now,
                    },
                    f,
                )
            tmp.replace(path)
        except OSError:
            self._hb_enabled = False  # never retry a failing disk each 30 s
            return
        stats = self._rollout_stats()
        if stats is None:
            return
        row = {
            "wall_time_s": round(now - self._start_wall, 1),
            "global_step": int(self.num_timesteps),
            "stage_step": int(stage_step),
            "n_episodes": stats["n_episodes"],
            "ep_rew_mean": round(stats["ep_rew_mean"], 2),
            "ep_len_mean": round(stats["ep_len_mean"], 1),
            "frac_positive": round(stats["frac_positive"], 4),
        }
        rp = self.history_path.parent / "rollout_history.csv"
        try:
            new_file = not rp.exists()
            with open(rp, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self._ROLLOUT_FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
        except OSError:
            pass  # rollout history is best-effort

    def _on_step(self) -> bool:
        local_timesteps = max(0, self.num_timesteps - self.start_timesteps)
        if self._hb_enabled:
            # Counter gate keeps the hot path at one increment + compare
            # per callback step; the time check runs every 512 steps.
            self._hb_counter += 1
            if self._hb_counter >= 512:
                self._hb_counter = 0
                self._heartbeat(local_timesteps)
        if self._next_eval is None:
            return True
        if local_timesteps < self._next_eval:
            return True
        while self._next_eval <= local_timesteps:
            self._next_eval += self.stage.eval_freq
        self.run_evaluation(local_timesteps)
        if self.promoted and self.stage.early_stop:
            self.stop_reason = "gate"
            return False
        if self.plateau_reached:  # prog-v2; never set unless stage.plateau_patience is given
            self.stop_reason = "plateau"
            return False
        return True


# ── Main runner ───────────────────────────────────────────────────────


def _stage_learning_rate(stage, hp):
    """A stage's learning rate: its own constant, or the training schedule.

    ``hyperparams.lr_schedule = "linear"`` decays from ``learning_rate`` to
    zero over the stage (Stable-Baselines3 passes the remaining progress,
    1 to 0). Until 2026-09-16 the curriculum runner passed the constant
    regardless of the schedule setting.
    """
    if stage.learning_rate is not None:
        return stage.learning_rate
    if getattr(hp, "lr_schedule", "constant") == "linear":
        lr0 = float(hp.learning_rate)
        return lambda progress_remaining: lr0 * progress_remaining
    return hp.learning_rate


def zero_untrained_env_inputs(model, env_config, reference_obs=None) -> dict[str, Any]:
    """Zero the first-layer weights of the environmental input slots (the bathymetry and sound-speed samples).

    With ``reference_obs`` (6 Nov 2026), the observation the previous stage gave, the hand-over is exact even when
    those slots were constant but NOT zero there: in Stage 1 (one site, the median profile, a flat seabed) the 72
    sound-speed inputs are a fixed non-zero vector, so their columns are trained freely but act only as a bias; in
    Stage 2 the inputs change every episode and those columns perturb every hidden unit (the Stage 1 policy of seed 42
    fell from 96 % to 50 % at ATL3 in the Stage 2 environment, and to 96 % again with the slots held at their Stage 1
    values). Folding each column's constant contribution into the bias, ``b += W[:, cols] @ reference_obs[cols]``,
    and then zeroing the columns leaves the policy and value exactly as they were for the old slot values, whatever
    the new slots hold. With ``reference_obs`` None, or zero in those slots (an idealised stage), this is the plain
    zeroing below.

    The idealised stages observe zeros in those slots (``ssp_zero_when_idealised``; no seabed), so the gradient
    through their first-layer columns is identically zero and the columns stay at their random initialisation
    (pcv5 S3, seed 44: every one of the 88 columns at norm sqrt(2), the orthogonal-init value, while the trained
    columns of the value net had grown to 7-25). When the first real-ocean stage fills the slots, every hidden
    unit receives a random perturbation and the carried-over policy degrades (pcv5 C1, seed 44, 1 Nov 2026: 81 %
    spherical to 28-51 % for 35M steps). Zeroing the columns makes the hand-over exact: the policy and value
    estimates are at first those of the previous stage whatever the slots carry, and training grows the columns
    from zero as the inputs prove useful.

    Every ``torch.nn.Linear`` that is the first module of a ``Sequential`` and whose input width is the
    observation width is treated as a first layer (the policy and value MLPs, or a shared one). Biases, the
    other columns and the optimiser state are untouched. Returns the slots and the column norms before and
    after, for the log.
    """
    import torch

    from marlin.observation.vector_obs import FlatObservation

    obs = FlatObservation(env_config.observation)
    width = int(obs.build_space().shape[0])
    model_width = int(model.observation_space.shape[0])
    if model_width != width:
        raise ValueError(f"observation width mismatch: model {model_width}, stage config {width}")
    # prog-v2: the date-time slots are zeros in an idealised ocean too, so they are zeroed with the others.
    # 10 Nov 2026: the action_sizes slots are constant in a flat-seabed stage too, so they are folded with the others.
    slices = obs._env_slices() + obs._date_time_slices() + obs._action_slices()
    cols = [j for a, b in slices for j in range(a, b)]
    other = [j for j in range(width) if j not in set(cols)]
    ref = None
    if reference_obs is not None:
        ref = torch.as_tensor(np.asarray(reference_obs, dtype=np.float32)[cols])
        if ref.numel() != len(cols):
            raise ValueError(f"reference observation has {np.asarray(reference_obs).size} values, the stage {width}")
    report: dict[str, Any] = {"obs_width": width, "slices": slices, "n_columns": len(cols), "layers": {},
                              "folded": bool(ref is not None and float(ref.abs().max()) > 0)}
    with torch.no_grad():
        for name, module in model.policy.named_modules():
            if not (isinstance(module, torch.nn.Linear) and name.endswith(".0") and module.in_features == width):
                continue
            w = module.weight
            before = w[:, cols].norm(dim=0)
            others = w[:, other].norm(dim=0) if other else before
            fold = 0.0
            if ref is not None and module.bias is not None:
                shift = w[:, cols] @ ref.to(w.dtype)
                module.bias += shift
                fold = float(shift.abs().max())
            w[:, cols] = 0.0
            report["layers"][name] = {
                "before_min": float(before.min()), "before_max": float(before.max()),
                "others_min": float(others.min()), "others_max": float(others.max()),
                "after_max": float(w[:, cols].norm(dim=0).max()), "bias_shift_max": fold,
            }
    if not report["layers"]:
        raise ValueError(f"no first layer of width {width} found in {type(model.policy).__name__}")
    return report


def _stage_ent_coef(stage, hp) -> float:
    """The entropy coefficient for a stage: its own ``ent_coef`` if set, else the training-level value.

    Applied whenever a stage starts, whether the model is new, carried over from the previous stage or
    resumed from an in-stage checkpoint, so a stage's override never leaks into the next stage.
    """
    own = getattr(stage, "ent_coef", None)
    return float(own) if own is not None else float(hp.ent_coef)


class CurriculumRunner:
    """Run a multi-stage curriculum sequentially.

    Parameters
    ----------
    base_config : MarlinConfig
        The base environment configuration.
    stages
        Ordered list of curriculum stages.
    training_config : TrainingConfig | None
        Training hyperparameter configuration.  Stage-level overrides
        (``n_envs``, ``ppo_n_steps``, etc.) take precedence.
    seed
        Random seed.
    device
        Torch device.
    save_dir
        Directory for per-stage checkpoints and logs.
    stop_on_failure
        If *True*, stop the whole curriculum when a stage fails.
    target_overrides
        Env-config overrides defining the curriculum's *target task*.
        When given, every promotion evaluation also evaluates the policy
        on this task (paired seed), producing the target-task learning
        curve across the whole curriculum (time-to-threshold / transfer
        metrics per Narvekar et al. 2020).  Stages whose merged config
        equals the target skip the duplicate evaluation.
    target_eval_episodes
        Episodes per target-task evaluation (default 50).
    target_eval_every
        Evaluate the target task only on every k-th promotion evaluation
        (default 1 = every evaluation). Use > 1 when the target env has
        expensive resets (e.g. per-episode PE re-solves) so target
        tracking does not dominate early-stage wall-clock.
    consolidate_to_total
        Cumulative timestep budget: after the final stage promotes,
        continue training on the final stage config — promotion
        evaluations still recorded but never stopping early — until the
        model's total step counter reaches this value.  Enables
        equal-compute comparisons with single-stage baselines.
    retention
        If *True*, at the end of each stage after the first, evaluate the
        policy on every previously completed stage config (seeded) and
        write ``retention.json`` — a catastrophic-forgetting audit.
    """

    def __init__(
        self,
        base_config,
        stages: list[CurriculumStage],
        training_config=None,
        seed: int = 42,
        device: str = "auto",
        save_dir: str | Path = "curriculum_runs",
        stop_on_failure: bool = True,
        target_overrides: dict[str, Any] | None = None,
        target_eval_episodes: int = 50,
        target_eval_every: int = 1,
        consolidate_to_total: int | None = None,
        retention: bool = False,
    ) -> None:
        self.base_config = base_config
        self.stages = stages
        self.training_config = training_config
        self.seed = seed
        self.device = device
        self.save_dir = Path(save_dir)
        self.stop_on_failure = stop_on_failure
        self.target_overrides = target_overrides
        self.target_eval_episodes = target_eval_episodes
        self.target_eval_every = target_eval_every
        self.consolidate_to_total = consolidate_to_total
        self.retention = retention
        self.results: list[CurriculumResult] = []
        self._model = None

    # Eval-seed scheme: deterministic, disjoint per stage; the target-task
    # seed is stage-independent so target evaluations are paired across
    # stages as well as across rounds within a stage.
    def _stage_eval_seed(self, idx: int) -> int:
        return self.seed * 100_000 + (idx + 1) * 1_000

    def _target_eval_seed(self) -> int:
        return self.seed * 100_000

    def _gate_seed(self, idx: int, stage: CurriculumStage) -> int:
        """Seed base of a stage's gate set A: the legacy per-index base unless the stage fixes
        ``eval_seed_offset`` (prog-v2), so a stage type keeps its gate sets wherever it sits."""
        offset = getattr(stage, "eval_seed_offset", None)
        if offset is None:
            return self._stage_eval_seed(idx)
        return self.seed * 100_000 + int(offset)

    # ── public ────────────────────────────────────────────────────────

    def run(self) -> list[CurriculumResult]:
        """Execute all curriculum stages sequentially."""
        for i, stage in enumerate(self.stages):
            logger.info(
                "━━━ Stage %d/%d: %s ━━━",
                i + 1,
                len(self.stages),
                stage.name,
            )

            # Resume: skip stages whose final model.zip already exists on disk
            stage_dir = self.save_dir / f"stage_{i}_{stage.name}"
            final_model = stage_dir / "model.zip"
            if final_model.exists():
                logger.info(
                    "Stage %d (%s) already completed — loading final model and skipping.",
                    i,
                    stage.name,
                )
                self._load_completed_stage(final_model)
                # Record a minimal completed result so downstream reporting works
                self.results.append(
                    CurriculumResult(
                        stage_name=stage.name,
                        mean_reward=float("nan"),
                        success_rate=float("nan"),
                        timesteps_used=stage.max_timesteps,
                        promoted=True,
                        best_success_rate=float("nan"),
                        stop_reason="skipped",
                    )
                )
                continue

            result = self._run_stage(i, stage)
            self.results.append(result)

            if not result.promoted:
                logger.warning(
                    "Stage '%s' did not reach threshold (%.2f < %.2f)",
                    stage.name,
                    result.success_rate,
                    stage.success_threshold,
                )
                if self.stop_on_failure:
                    logger.warning("Stopping curriculum (stop_on_failure=True)")
                    break
        else:
            self._maybe_consolidate()

        return self.results

    def _maybe_consolidate(self) -> None:
        """Equal-compute consolidation on the final stage config.

        Runs only when ``consolidate_to_total`` is set, all stages
        promoted, and the cumulative step counter is below the budget.
        Promotion evaluations keep being recorded, but training never
        stops early (``early_stop=False``).
        """
        if (
            self.consolidate_to_total is None
            or self._model is None
            or not self.stages
            or not all(r.promoted for r in self.results)
        ):
            return
        done = int(self._model.num_timesteps)
        remaining = self.consolidate_to_total - done
        idx = len(self.stages)
        last = self.stages[-1]
        cons = CurriculumStage(
            name="consolidation",
            config_overrides=deepcopy(last.config_overrides),
            success_threshold=last.success_threshold,
            min_timesteps=0,
            max_timesteps=max(remaining, 0),
            eval_episodes=last.eval_episodes,
            eval_freq=last.eval_freq,
            min_reward=last.min_reward,
            promotion_rule=last.promotion_rule,
            required_consecutive=1,
            early_stop=False,
            n_envs=last.n_envs,
            ppo_n_steps=last.ppo_n_steps,
            checkpoint_freq=last.checkpoint_freq,
        )
        final_model = self.save_dir / f"stage_{idx}_{cons.name}" / "model.zip"
        if final_model.exists():
            logger.info("Consolidation already completed — loading and skipping.")
            self._load_completed_stage(final_model)
            return
        if remaining <= 0:
            logger.info(
                "Cumulative steps %d already meet the consolidation budget %d.",
                done,
                self.consolidate_to_total,
            )
            return
        logger.info(
            "━━━ Consolidation: %d → %d cumulative steps on '%s' ━━━",
            done,
            self.consolidate_to_total,
            last.name,
        )
        self.results.append(self._run_stage(idx, cons))

    def _load_completed_stage(self, model_path: Path) -> None:
        """Load the final model from a previously-completed stage (for resume)."""
        try:
            from stable_baselines3 import PPO
        except ImportError as e:
            raise ImportError("SB3 required: pip install 'marlin[rl]'") from e
        # We don't need a live env here — the next stage will call set_env().
        self._model = PPO.load(str(model_path), device=self.device)
        logger.info("Loaded completed-stage model from %s", model_path)

    def _set_n_steps(self, n_steps: int, n_envs: int) -> None:
        """Update PPO's rollout length on a warm-started model.

        SB3 sizes the rollout buffer once at model construction; changing
        ``model.n_steps`` alone overflows the buffer whenever a later stage
        raises the rollout length (IndexError in ``RolloutBuffer.add``).
        Resize and reset the buffer to match.
        """
        self._model.n_steps = n_steps
        buf = getattr(self._model, "rollout_buffer", None)
        if buf is not None and (
            buf.buffer_size != n_steps or buf.n_envs != n_envs
        ):
            buf.buffer_size = n_steps
            buf.n_envs = n_envs
            buf.reset()

    @staticmethod
    def _find_latest_checkpoint(ckpt_dir: Path) -> tuple[Path, int] | None:
        """Return (path, timesteps) for the highest-numbered checkpoint, or None."""
        if not ckpt_dir.exists():
            return None
        candidates: list[tuple[Path, int]] = []
        # SB3 CheckpointCallback filenames look like: "{name_prefix}_{steps}_steps.zip"
        for p in ckpt_dir.glob("*_steps.zip"):
            # Skip macOS AppleDouble sidecars (e.g. ``._ckpt_10000_steps.zip``)
            # that get co-deposited next to real archives when files are
            # copied via Finder/SMB. SB3's loader treats them as zip files
            # and fails the resume.
            if p.name.startswith("._"):
                continue
            try:
                # filename: <prefix>_<steps>_steps.zip
                parts = p.stem.split("_")
                # find the integer just before "steps"
                # e.g. ["ckpt", "10000000", "steps"] -> 10_000_000
                steps = int(parts[-2])
                candidates.append((p, steps))
            except (ValueError, IndexError):
                continue
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[1])
        return candidates[-1]

    # ── private ───────────────────────────────────────────────────────

    def _run_optuna_search(
        self,
        idx: int,
        stage: CurriculumStage,
        stage_cfg,
        n_envs: int,
    ) -> None:
        """Run Optuna HPO for the current stage, then apply best params."""
        import gymnasium as gym
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

        from marlin.training.hyperopt import (
            OptunaConfig,
            apply_optuna_params,
            run_optuna_search,
        )

        # Save current model as the base checkpoint for Optuna trials
        optuna_base = self.save_dir / f"_optuna_base_stage{idx}"
        optuna_base.mkdir(parents=True, exist_ok=True)
        base_path = optuna_base / "model"
        self._model.save(str(base_path))

        def _make_env(_rank: int):
            def _init():
                env = gym.make("Marlin-v3", config=stage_cfg, render_mode=None)
                return Monitor(env)
            return _init

        def _train_env_factory():
            if n_envs == 1:
                return DummyVecEnv([_make_env(0)])
            return SubprocVecEnv([_make_env(i) for i in range(n_envs)])

        def _eval_env_factory():
            return DummyVecEnv([_make_env(0)])

        config = OptunaConfig(
            n_trials=stage.optuna_trials,
            budget_timesteps=stage.optuna_budget,
            eval_episodes=stage.optuna_eval_episodes,
            study_name=f"stage_{idx}_{stage.name}",
        )

        logger.info(
            "Running Optuna search for stage '%s': %d trials × %d steps",
            stage.name,
            config.n_trials,
            config.budget_timesteps,
        )

        best_params = run_optuna_search(
            base_model_path=base_path,
            train_env_factory=_train_env_factory,
            eval_env_factory=_eval_env_factory,
            config=config,
            seed=self.seed,
            device=self.device,
            save_dir=self.save_dir,
        )

        # Apply best params to the warm-started model
        apply_optuna_params(self._model, best_params)
        logger.info("Applied Optuna best params to model for stage '%s'", stage.name)

    def _reference_env_obs(self, idx: int, base_dict: dict):
        """The previous stage's observation, for the fold of zero_untrained_env_inputs (6 Nov 2026).

        One environment of stage ``idx - 1`` is built from its config, reset three times with a few random steps each,
        and the observations averaged. The environmental slots (seabed, sound speed, date) are constant in a stage with
        one site and one profile, which is what the fold assumes; a non-constant previous stage is logged as a warning
        and its mean is used. None for the first stage.
        """
        if idx <= 0:
            return None
        import gymnasium as gym

        from marlin.config.schema import MarlinConfig
        from marlin.observation.vector_obs import FlatObservation

        prev = self.stages[idx - 1]
        cfg = MarlinConfig(**_deep_merge(deepcopy(base_dict), prev.config_overrides))
        env = gym.make("Marlin-v3", config=cfg, render_mode=None)
        rows = []
        for k in range(3):
            o, _ = env.reset(seed=10_000 + k)
            rows.append(np.asarray(o, dtype=np.float64))
            for _ in range(10):
                o, *_ = env.step(env.action_space.sample())
                rows.append(np.asarray(o, dtype=np.float64))
        env.close()
        O = np.array(rows)
        obs = FlatObservation(cfg.observation)
        slices = obs._env_slices() + obs._date_time_slices() + obs._action_slices()
        spread = max((float(np.ptp(O[:, a:b], axis=0).max()) for a, b in slices), default=0.0)
        if spread > 1e-6:
            logger.warning("Hand-over into stage %d: the environmental slots of stage '%s' are not constant "
                           "(max spread %.3g); folding their mean.", idx, prev.name, spread)
        return O.mean(axis=0)

    def _run_stage(self, idx: int, stage: CurriculumStage) -> CurriculumResult:
        """Run a single curriculum stage."""
        try:
            from stable_baselines3 import PPO
            from stable_baselines3.common.callbacks import CheckpointCallback
            from stable_baselines3.common.monitor import Monitor
            from stable_baselines3.common.utils import set_random_seed
            from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
        except ImportError as e:
            raise ImportError(
                "SB3 required for curriculum: pip install 'marlin[rl]'"
            ) from e

        import gymnasium as gym

        from marlin.config.defaults import DEFAULT_TRAINING_CONFIG
        from marlin.config.schema import MarlinConfig, TrainingConfig

        # --- Apply stage overrides to env config ---
        base_dict = self.base_config.model_dump()
        stage_cfg = MarlinConfig(
            **_deep_merge(deepcopy(base_dict), stage.config_overrides)
        )

        # --- Resolve n_envs ---
        t_cfg = self.training_config
        if t_cfg is None:
            t_cfg = TrainingConfig(**DEFAULT_TRAINING_CONFIG)
        n_envs = stage.n_envs or t_cfg.n_envs or 1

        # --- Build env factory ---
        def _make_env(_rank: int):
            def _init():
                env = gym.make("Marlin-v3", config=stage_cfg, render_mode=None)
                return Monitor(env)

            return _init

        set_random_seed(self.seed)

        if n_envs == 1:
            train_env = DummyVecEnv([_make_env(0)])
        else:
            train_env = SubprocVecEnv([_make_env(i) for i in range(n_envs)])

        eval_env = DummyVecEnv([_make_env(0)])

        # --- Target-task eval env (skipped when identical to this stage) ---
        target_eval_env = None
        if self.target_overrides is not None:
            target_cfg = MarlinConfig(
                **_deep_merge(deepcopy(base_dict), deepcopy(self.target_overrides))
            )
            if target_cfg.model_dump() != stage_cfg.model_dump():

                def _make_target_env():
                    env = gym.make("Marlin-v3", config=target_cfg, render_mode=None)
                    return Monitor(env)

                target_eval_env = DummyVecEnv([_make_target_env])

        # --- Resume: look for a periodic in-stage checkpoint ---
        stage_dir = self.save_dir / f"stage_{idx}_{stage.name}"
        stage_state_path = stage_dir / "stage_state.json"
        ckpt_dir = stage_dir / "checkpoints"
        resumed_global_steps = 0
        resumed_from: Path | None = None
        saved_stage_start: int | None = None
        if stage_state_path.exists():
            try:
                with open(stage_state_path, encoding="utf-8") as f:
                    saved_state = json.load(f)
                saved_stage_start = int(saved_state.get("stage_start_timesteps", 0))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                logger.warning(
                    "Could not read stage metadata at %s — falling back to fresh metadata.",
                    stage_state_path,
                )
        if stage.checkpoint_freq > 0:
            found = self._find_latest_checkpoint(ckpt_dir)
            if found is not None:
                resumed_from, resumed_global_steps = found

        # --- Build / update PPO model ---
        hp = t_cfg.hyperparams
        requested_n_steps = stage.ppo_n_steps or hp.ppo_n_steps
        effective_n_steps = min(
            requested_n_steps,
            max(1, stage.max_timesteps // max(n_envs, 1)),
        )
        if effective_n_steps < requested_n_steps:
            logger.info(
                "Reducing PPO n_steps for stage '%s' from %d to %d "
                "to respect the %d-step stage budget.",
                stage.name,
                requested_n_steps,
                effective_n_steps,
                stage.max_timesteps,
            )
        if resumed_from is not None:
            # Resume from in-stage periodic checkpoint
            logger.info(
                "Resuming stage '%s' from %s (%d steps already done)",
                stage.name,
                resumed_from,
                resumed_global_steps,
            )
            self._model = PPO.load(
                str(resumed_from),
                env=train_env,
                device=self.device,
            )
            self._model.ent_coef = _stage_ent_coef(stage, hp)
            self._set_n_steps(effective_n_steps, train_env.num_envs)
        elif self._model is None:
            model_kwargs: dict[str, Any] = {
                "policy": t_cfg.policy,
                "env": train_env,
                "seed": self.seed,
                "device": self.device,
                "verbose": 1,
                "learning_rate": _stage_learning_rate(stage, hp),
                "n_steps": effective_n_steps,
                "batch_size": hp.batch_size,
                "n_epochs": hp.ppo_n_epochs,
                "gamma": hp.gamma,
                "gae_lambda": hp.gae_lambda,
                "clip_range": hp.clip_range,
                "ent_coef": _stage_ent_coef(stage, hp),
                "vf_coef": hp.vf_coef,
                "max_grad_norm": hp.max_grad_norm,
            }
            if getattr(hp, "target_kl", None) is not None:
                model_kwargs["target_kl"] = float(hp.target_kl)
            if hp.net_arch:
                model_kwargs["policy_kwargs"] = {"net_arch": hp.net_arch}
            self._model = PPO(**model_kwargs)
        else:
            # Transfer model to new environment (keep weights)
            self._model.set_env(train_env)
            if getattr(stage, "zero_untrained_env_inputs", False):
                ref_obs = self._reference_env_obs(idx, base_dict)
                rep = zero_untrained_env_inputs(self._model, stage_cfg, ref_obs)
                logger.info(
                    "Stage '%s': zeroed the first-layer columns of %d environmental input slots %s in %s%s "
                    "(column norms before: %s; the other columns: %s).",
                    stage.name, rep["n_columns"], rep["slices"], sorted(rep["layers"]),
                    (", folding the previous stage's constant values into the biases (max shift %s)" %
                     {k: round(v["bias_shift_max"], 3) for k, v in rep["layers"].items()}) if rep["folded"] else "",
                    {k: (round(v["before_min"], 3), round(v["before_max"], 3)) for k, v in rep["layers"].items()},
                    {k: (round(v["others_min"], 3), round(v["others_max"], 3)) for k, v in rep["layers"].items()},
                )
            # Per-stage hyperparameters. The carried-over model keeps the learning rate it was built with, so the
            # configured one (the stage's own, else hyperparams.learning_rate with its schedule) is applied here and
            # the schedule rebuilt: the optimiser reads lr_schedule, built from learning_rate at construction (until
            # 6 Nov 2026 a learning rate set for a later stage changed nothing on a hand-over).
            self._model.learning_rate = _stage_learning_rate(stage, hp)
            self._model._setup_lr_schedule()
            if getattr(hp, "target_kl", None) is not None:
                self._model.target_kl = float(hp.target_kl)  # only applied at construction before 6 Nov 2026
            self._model.ent_coef = _stage_ent_coef(stage, hp)
            self._set_n_steps(effective_n_steps, train_env.num_envs)

        logger.info("Stage '%s' trains with ent_coef=%.5f", stage.name, float(self._model.ent_coef))
        stage_start_timesteps = (
            saved_stage_start
            if saved_stage_start is not None
            else max(0, int(self._model.num_timesteps) - resumed_global_steps)
            if resumed_from is not None
            else int(self._model.num_timesteps)
        )
        stage_dir.mkdir(parents=True, exist_ok=True)
        stage_state = {
            "stage_index": idx,
            "stage_name": stage.name,
            "stage_start_timesteps": stage_start_timesteps,
            "max_timesteps": stage.max_timesteps,
            "completed": False,
        }
        with open(stage_state_path, "w", encoding="utf-8") as f:
            json.dump(stage_state, f, indent=2)

        # Archive the stage's effective environment configuration so
        # downstream tools (dashboard, episode replay) can rebuild this
        # exact environment without the experiment-launcher mapping.
        try:
            with open(
                stage_dir / "env_config.effective.json", "w", encoding="utf-8"
            ) as f:
                json.dump(
                    {
                        "seed": self.seed,
                        "n_envs": n_envs,
                        "env_config": stage_cfg.model_dump(mode="json"),
                    },
                    f,
                    indent=2,
                    default=str,
                )
        except (OSError, TypeError, ValueError):
            logger.warning(
                "Could not archive effective env config for %s", stage.name
            )

        # --- Per-stage Optuna re-optimisation (optional) ---
        if stage.optuna_trials > 0 and idx > 0:
            self._run_optuna_search(idx, stage, stage_cfg, n_envs)

        # --- W&B stage logging ---
        wandb_cb = None
        if t_cfg.wandb and t_cfg.wandb.enabled:
            try:
                from wandb.integration.sb3 import WandbCallback

                import wandb

                if wandb.run is None:
                    wandb.init(
                        project=t_cfg.wandb.project,
                        entity=t_cfg.wandb.entity,
                        name=t_cfg.wandb.run_name or f"curriculum_seed{self.seed}",
                        tags=t_cfg.wandb.tags or [],
                        config={"seed": self.seed, "stage": stage.name},
                        sync_tensorboard=True,
                    )
                else:
                    wandb.log(
                        {"curriculum/stage": idx, "curriculum/stage_name": stage.name}
                    )
                wandb_cb = WandbCallback(verbose=0)
            except ImportError:
                logger.warning("wandb not installed — skipping")
            except Exception:  # unattended runs must survive wandb outages
                logger.exception("wandb init failed — continuing without it")
                wandb_cb = None

        # --- Promotion eval callback ---
        uses_gate = bool(getattr(stage, "uses_gate_protocol", False))
        promo_cb = _PromotionEvalCallback(
            eval_env,
            stage,
            start_timesteps=stage_start_timesteps,
            verbose=1,
            eval_seed=self._gate_seed(idx, stage),
            target_eval_env=target_eval_env,
            target_eval_seed=self._target_eval_seed(),
            target_eval_episodes=self.target_eval_episodes,
            target_eval_every=self.target_eval_every,
            history_path=stage_dir / "eval_history.csv",
            best_model_path=stage_dir / "best_model",
            gate_model_path=(stage_dir / "gate_model.zip") if getattr(stage, "save_gate_model", False) else None,
            gate_state_path=(stage_dir / "gate_state.json") if uses_gate else None,
        )
        restored_stop = None
        if uses_gate:
            # prog-v2: continue the gate protocol from the checkpoint's point (a fresh stage keeps nothing).
            resume_stage_step = (
                max(0, int(self._model.num_timesteps) - stage_start_timesteps) if resumed_from is not None else 0
            )
            promo_cb.restore_gate_state(resume_stage_step)
            if promo_cb.promoted and stage.early_stop:
                restored_stop = "gate"
            elif promo_cb.plateau_reached:
                restored_stop = "plateau"
            if restored_stop is not None:
                promo_cb.stop_reason = restored_stop
                logger.info("Stage '%s' had already stopped (%s) at its checkpoint; no further training.",
                            stage.name, restored_stop)

        callbacks = [promo_cb]
        if wandb_cb is not None:
            callbacks.append(wandb_cb)

        # --- Periodic checkpoint callback (enables resume after crash) ---
        if stage.checkpoint_freq > 0:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            # SB3 save_freq is per-env; divide by n_envs so wall-clock freq matches
            save_freq_per_env = max(1, stage.checkpoint_freq // max(n_envs, 1))
            ckpt_cb = CheckpointCallback(
                save_freq=save_freq_per_env,
                save_path=str(ckpt_dir),
                name_prefix="ckpt",
                verbose=1,
            )
            callbacks.append(ckpt_cb)

        # --- Train ---
        # If we resumed partway, only train the remainder
        stage_timesteps_done = max(0, int(self._model.num_timesteps) - stage_start_timesteps)
        remaining = max(stage.max_timesteps - stage_timesteps_done, 0)
        if restored_stop is not None:
            remaining = 0
        if remaining > 0:
            self._model.learn(
                total_timesteps=remaining,
                callback=callbacks,
                progress_bar=True,
                reset_num_timesteps=False,  # cumulative step counter
            )
        else:
            logger.info(
                "Stage '%s' already has %d >= %d steps of checkpoints — skipping training.",
                stage.name,
                stage_timesteps_done,
                stage.max_timesteps,
            )

        stage_timesteps_used = max(0, int(self._model.num_timesteps) - stage_start_timesteps)

        # --- Final evaluation (same paired episode set as in-stage evals) ---
        if getattr(promo_cb, "model", None) is None:
            # training was skipped entirely (resume edge case) — the SB3
            # callback never got init_callback()'d, so bind the model here
            promo_cb.model = self._model
        promo_cb.num_timesteps = int(self._model.num_timesteps)
        success_rate, mean_reward = promo_cb.run_evaluation(stage_timesteps_used)
        best_success = promo_cb.best_success

        # --- Save stage checkpoint ---
        ckpt = self.save_dir / f"stage_{idx}_{stage.name}"
        ckpt.mkdir(parents=True, exist_ok=True)
        self._model.save(str(ckpt / "model"))
        logger.info("Saved stage checkpoint → %s", ckpt / "model")

        promoted = promo_cb.promoted
        # Why the stage ended: the gate (early_stop), the plateau rule (prog-v2) or the step cap.
        stop_reason = promo_cb.stop_reason or "cap"
        logger.info(
            "Stage '%s': reward=%.2f, success=%.1f%% (best=%.1f%%) → %s",
            stage.name,
            mean_reward,
            success_rate * 100,
            best_success * 100,
            "PROMOTED" if promoted else "FAILED",
        )
        logger.info(
            "Stage '%s' ended: %s after %d stage steps%s.",
            stage.name,
            {"gate": "promotion gate passed (early stop)", "plateau": "plateau rule", "cap": "step cap"}.get(
                stop_reason, stop_reason),
            stage_timesteps_used,
            (f" ({promo_cb.n_evals} evaluations, best lcb95 {promo_cb.best_lcb * 100:.1f}%, "
             f"{promo_cb.evals_since_best} since best; gate passed at stage step {promo_cb.gate_stage_step})")
            if uses_gate and promo_cb.best_lcb is not None else "",
        )

        # --- Retention audit on previously completed stages ---
        retention: dict[str, dict[str, float]] = {}
        if self.retention and idx > 0:
            for j, prior in enumerate(self.stages[: min(idx, len(self.stages))]):
                prior_cfg = MarlinConfig(
                    **_deep_merge(deepcopy(base_dict), deepcopy(prior.config_overrides))
                )

                def _make_prior_env(cfg=prior_cfg):
                    return Monitor(gym.make("Marlin-v3", config=cfg, render_mode=None))

                prior_env = DummyVecEnv([_make_prior_env])
                r_success, r_reward = evaluate_success_rate(
                    self._model,
                    prior_env,
                    prior.eval_episodes,
                    seed=self._gate_seed(j, prior),
                )
                prior_env.close()
                retention[prior.name] = {
                    "success_rate": r_success,
                    "mean_reward": r_reward,
                }
                logger.info(
                    "[retention] %s on %s: success=%.1f%%",
                    stage.name,
                    prior.name,
                    r_success * 100,
                )
            with open(stage_dir / "retention.json", "w", encoding="utf-8") as f:
                json.dump(retention, f, indent=2)

        stage_state.update(
            {
                "completed": True,
                "timesteps_used": stage_timesteps_used,
                "final_global_timesteps": int(self._model.num_timesteps),
                "success_rate": success_rate,
                "best_success_rate": best_success,
                "promoted": promoted,
                "stop_reason": stop_reason,
            }
        )
        if uses_gate:  # prog-v2: the gate protocol's record
            stage_state.update({
                "n_evals": promo_cb.n_evals,
                "best_lcb95": promo_cb.best_lcb,
                "evals_since_best": promo_cb.evals_since_best,
                "plateau_patience": stage.plateau_patience,
                "plateau_min_evals": stage.plateau_min_evals if stage.plateau_patience is not None else None,
                "plateau_window": getattr(stage, "plateau_window", 1) if stage.plateau_patience is not None else None,
                "plateau_after_gate": getattr(stage, "plateau_after_gate", False) if stage.plateau_patience is not None else None,
                "gate_alternate_sets": stage.gate_alternate_sets,
                "gate_seed_a": promo_cb.gate_set_for(0)[1],
                "gate_seed_b": promo_cb.gate_set_for(1)[1],
                "gate_stage_step": promo_cb.gate_stage_step,
                "gate_global_step": promo_cb.gate_global_step,
                "gate_model": ("gate_model.zip" if promo_cb.gate_model_path is not None
                               and promo_cb.gate_model_path.exists() else None),
            })
        with open(stage_state_path, "w", encoding="utf-8") as f:
            json.dump(stage_state, f, indent=2)

        train_env.close()
        eval_env.close()
        if target_eval_env is not None:
            target_eval_env.close()

        return CurriculumResult(
            stage_name=stage.name,
            mean_reward=mean_reward,
            success_rate=success_rate,
            timesteps_used=stage_timesteps_used,
            promoted=promoted,
            best_success_rate=best_success,
            stop_reason=stop_reason,
            gate_stage_step=promo_cb.gate_stage_step,
        )


# ── Curriculum factory ────────────────────────────────────────────────


def create_curriculum() -> list[CurriculumStage]:
    """Return the main 6-stage curriculum (S1→S6).

    S1–S3: Spatial complexity (spherical propagation, idealised ocean)
    S4–S5: Acoustic fidelity (PyRAM, real ocean)
    S6:    Environmental realism (GEBCO + CMEMS)
    """
    return [
        # ── Spatial complexity (spherical, idealised) ──────────────
        CurriculumStage(
            name="S1_fixed_fixed",
            config_overrides={},
            success_threshold=0.70,
            min_timesteps=200_000,
            max_timesteps=5_000_000,
        ),
        CurriculumStage(
            name="S2_fixed_random",
            config_overrides={
                "platform": {"position_m": "random"},
            },
            success_threshold=0.70,
            min_timesteps=200_000,
            max_timesteps=10_000_000,
        ),
        CurriculumStage(
            name="S3_random_random",
            config_overrides={
                "platform": {"position_m": "random"},
                "source": {"position_m": "random"},
            },
            success_threshold=0.70,
            min_timesteps=200_000,
            max_timesteps=500_000_000,
        ),
        # ── Acoustic fidelity (PyRAM, real ocean) ─────────────────
        CurriculumStage(
            name="S4_interp_pe",
            config_overrides={
                "platform": {"position_m": "random"},
                "source": {"position_m": "random"},
                "propagation": {"model": "pyram", "mode": "median"},
                "ocean": {"type": "real"},
            },
            success_threshold=0.70,
            min_timesteps=5_000_000,
            max_timesteps=50_000_000,
        ),
        CurriculumStage(
            name="S5_full_pe",
            config_overrides={
                "platform": {"position_m": "random"},
                "source": {"position_m": "random"},
                "propagation": {"model": "pyram", "mode": "per_step"},
                "ocean": {"type": "real"},
            },
            success_threshold=0.70,
            min_timesteps=5_000_000,
            max_timesteps=100_000_000,
        ),
        # ── Environmental realism (GEBCO + CMEMS) ─────────────────
        CurriculumStage(
            name="S6_real_ocean",
            config_overrides={
                "platform": {"position_m": "random"},
                "source": {"position_m": "random"},
                "propagation": {"model": "pyram", "mode": "per_step"},
                "ocean": {"type": "real"},
            },
            success_threshold=0.60,
            min_timesteps=5_000_000,
            max_timesteps=100_000_000,
        ),
    ]


def create_no_curriculum_baseline() -> list[CurriculumStage]:
    """Return a single-stage no-curriculum baseline equivalent to S3 (random–random).

    Trains from scratch on the full spatial task with spherical
    propagation.  Comparing against :func:`create_curriculum` S1→S3
    answers whether spatial curriculum helps.
    """
    return [
        CurriculumStage(
            name="no_curriculum_random_random",
            config_overrides={
                "platform": {"position_m": "random"},
                "source": {"position_m": "random"},
            },
            success_threshold=0.70,
            min_timesteps=200_000,
            max_timesteps=500_000_000,
        ),
    ]


def create_ssp_mismatch_stage(
    propagation_mode: str = "median",
    profile_cache: str | None = None,
    sigma_target: float | None = None,
    n_profiles: int = 200,
) -> CurriculumStage:
    r"""Return an SSP-mismatch stage for experimental branching.

    The agent observes :math:`c_{\text{obs}}` drawn from a histogram-matched
    CMEMS pool while acoustic propagation uses :math:`c_{\text{true}}`.
    The pool approximates :math:`\mathcal{N}(0, \sigma_{\text{target}}^2)`.

    Parameters
    ----------
    propagation_mode
        ``"median"`` for interpolated PE (S7a branch from S5) or
        ``"per_step"`` for full PE (S7b branch from S6).
    profile_cache
        Path to a pre-built ``.npz`` profile cache (recommended).
    sigma_target
        Override the scalar target mismatch (m/s).  If *None*, the
        environment derives it from CMEMS RMSD tables at startup.
    n_profiles
        Number of profiles in the histogram-matched pool.
    """
    label = "interp" if propagation_mode == "median" else "full"
    return CurriculumStage(
        name=f"S7_{label}_pe_mismatch",
        config_overrides={
            "platform": {"position_m": "random"},
            "source": {"position_m": "random"},
            "propagation": {"model": "pyram", "mode": propagation_mode},
            "ocean": {
                "type": "mismatch",
                "ssp_mismatch": {
                    "enabled": True,
                    "n_profiles": n_profiles,
                    "profile_cache": profile_cache,
                    "sigma_target": sigma_target,
                },
            },
        },
        success_threshold=0.60,
        min_timesteps=5_000_000,
        max_timesteps=100_000_000,
    )


def create_mismatch_ramp_stages(
    propagation_mode: str = "median",
    profile_cache: str | None = None,
    sigma_target: float | None = None,
    n_profiles: int = 200,
    scales: tuple[float, ...] = (0.33, 0.66, 1.0),
) -> list[CurriculumStage]:
    r"""Return σ-ramped SSP-mismatch sub-stages (mismatch sub-curriculum).

    Instead of exposing the agent to the full calibrated mismatch at once,
    severity ramps through ``scales`` (fractions λ of the pool deviation,
    applied via :func:`marlin.ocean.mismatch.blend_profile`), each gated by
    the usual promotion criteria — progressive widening of environmental
    randomisation in the spirit of domain-randomisation curricula
    (Tobin et al. 2017; OpenAI ADR, Akkaya et al. 2019).  The pool itself
    is calibrated once at ``sigma_target``; λ scales the effective spread
    linearly (σ_eff = λ·σ_target).

    The final sub-stage sets ``early_stop=False`` so the deployed policy
    trains to its full budget at full severity.
    """
    label = "interp" if propagation_mode == "median" else "full"
    stages = []
    for i, scale in enumerate(scales):
        last = i == len(scales) - 1
        stages.append(
            CurriculumStage(
                name=f"S7_{label}_mismatch_r{int(round(scale * 100)):03d}",
                config_overrides={
                    "platform": {"position_m": "random"},
                    "source": {"position_m": "random"},
                    "propagation": {"model": "pyram", "mode": propagation_mode},
                    "ocean": {
                        "type": "mismatch",
                        "ssp_mismatch": {
                            "enabled": True,
                            "n_profiles": n_profiles,
                            "profile_cache": profile_cache,
                            "sigma_target": sigma_target,
                            "mismatch_scale": scale,
                        },
                    },
                },
                success_threshold=0.60,
                min_timesteps=5_000_000,
                max_timesteps=120_000_000 if last else 40_000_000,
                early_stop=not last,
            )
        )
    return stages


def create_curriculum_with_mismatch(
    propagation_mode: str = "median",
    profile_cache: str | None = None,
    sigma_target: float | None = None,
    n_profiles: int = 200,
) -> list[CurriculumStage]:
    """Return S1→S6 + an SSP-mismatch stage (S7).

    Parameters
    ----------
    propagation_mode
        ``"median"`` (S7a, branch from S5) or ``"per_step"`` (S7b, from S6).
    profile_cache
        Path to pre-built histogram-matched SSP cache.
    sigma_target
        Override for :math:`\\sigma_{\\text{target}}`.
    n_profiles
        Pool size for histogram-matched selection.
    """
    return create_curriculum() + [
        create_ssp_mismatch_stage(propagation_mode, profile_cache, sigma_target, n_profiles)
    ]
