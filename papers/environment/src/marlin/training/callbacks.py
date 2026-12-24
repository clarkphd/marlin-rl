"""Custom SB3 callbacks for MARLIN training."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from marlin.config.schema import TrainingConfig

try:
    from stable_baselines3.common.callbacks import BaseCallback as _SB3Base
except ImportError:
    # Fallback so the module can be imported without SB3 installed.
    class _SB3Base:  # type: ignore[no-redef]
        """Minimal stand-in when SB3 is not available."""

        def __init__(self, verbose: int = 0) -> None:
            self.verbose = verbose
            self.n_calls = 0
            self.model = None
            self.logger = None
            self.num_timesteps = 0
            self.locals: dict = {}
            self.globals: dict = {}

        def init_callback(self, model) -> None: ...
        def _on_training_start(self) -> None: ...
        def _on_step(self) -> bool:
            return True

        def _on_training_end(self) -> None: ...
        def _on_rollout_start(self) -> None: ...
        def _on_rollout_end(self) -> None: ...


class MarlinCallback(_SB3Base):
    """Stable-Baselines3 callback for MARLIN training.

    Saves the model every ``checkpoint.save_freq`` environment steps (summed
    over the parallel environments) as ``checkpoint_<steps>`` in
    ``checkpoint.save_dir``, and logs the start and end of training.
    """

    def __init__(self, config: TrainingConfig, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.config = config

        self._ckpt_freq = config.checkpoint.save_freq if config.checkpoint else 0
        self._save_dir = (
            Path(config.checkpoint.save_dir) if config.checkpoint else Path("checkpoints")
        )
        self._last_ckpt = 0

    def _on_training_start(self) -> None:
        logger.info("Training started")

    def _on_step(self) -> bool:
        # One call advances every parallel environment, so the count that
        # matters is num_timesteps, not the number of calls.
        if self._ckpt_freq > 0 and self.num_timesteps - self._last_ckpt >= self._ckpt_freq:
            self._last_ckpt = self.num_timesteps
            self._save_checkpoint()

        return True

    def _on_training_end(self) -> None:
        logger.info("Training complete after %d steps", self.num_timesteps)

    def _on_rollout_start(self) -> None:
        pass

    def _on_rollout_end(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _save_checkpoint(self) -> None:
        self._save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = self._save_dir / f"checkpoint_{self.num_timesteps}"
        if self.model is not None:
            self.model.save(str(ckpt_path))
            logger.info("Saved checkpoint → %s", ckpt_path)


class OracleEfficiencyCallback(_SB3Base):
    """Log oracle-relative efficiency alongside mean reward.

    Runs ``n_episodes`` deterministic rollouts on a separate MarlinEnv
    every ``eval_freq`` training steps and records:

    - ``oracle/mean_efficiency``: mean of ``oracle_steps / agent_steps``
      over successful episodes (0 for failures), where oracle_steps is
      the straight-line-from-start baseline.  1.0 = as fast as oracle,
      lower = slower, 0 = never reached source.
    - ``oracle/success_rate``: fraction of episodes that reached the
      terminal range.
    - ``oracle/mean_start_distance``: sanity-check the random-start
      distribution.

    This runs independently of the main ``EvalCallback`` (which drives
    best-model selection on mean reward) so eval pipelines aren't
    coupled.  Cost scales with ``n_episodes × episode_length`` — use a
    lower frequency than the main eval (~10× higher eval_freq).
    """

    def __init__(
        self,
        eval_env_factory: Callable[[], object],
        n_episodes: int = 10,
        eval_freq: int = 100_000,
        verbose: int = 0,
        log_path: str | None = None,
    ) -> None:
        super().__init__(verbose=verbose)
        self._eval_env_factory = eval_env_factory
        self._n_episodes = n_episodes
        self._eval_freq = eval_freq
        self._last_eval = 0
        self._log_path = Path(log_path) if log_path else None
        self._records: list[dict] = []

    def _on_step(self) -> bool:
        # Run on a step-count modulo, mirroring SB3's EvalCallback.
        if self.num_timesteps - self._last_eval < self._eval_freq:
            return True
        self._last_eval = self.num_timesteps

        # Build a fresh env each evaluation so there's no state leakage
        # from training envs.
        eval_env = self._eval_env_factory()
        efficiencies: list[float] = []
        rewards: list[float] = []
        start_dists: list[float] = []
        agent_steps_list: list[int] = []
        n_success = 0
        try:
            for _ in range(self._n_episodes):
                obs, info = eval_env.reset()
                total_r = 0.0
                last_info: dict = {}
                done = False
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, r, term, trunc, info = eval_env.step(action)
                    total_r += float(r)
                    last_info = info
                    done = bool(term) or bool(trunc)
                efficiencies.append(float(last_info.get("oracle_efficiency", 0.0)))
                rewards.append(total_r)
                start_dists.append(float(last_info.get("start_distance_m", 0.0)))
                agent_steps_list.append(int(last_info.get("agent_steps", 0)))
                if last_info.get("oracle_efficiency", 0.0) > 0:
                    n_success += 1
        finally:
            with contextlib.suppress(Exception):  # pragma: no cover
                eval_env.close()

        mean_eff = float(np.mean(efficiencies)) if efficiencies else 0.0
        succ_rate = n_success / max(self._n_episodes, 1)
        mean_start_dist = float(np.mean(start_dists)) if start_dists else 0.0
        mean_agent_steps = float(np.mean(agent_steps_list)) if agent_steps_list else 0.0

        if self.logger is not None:
            self.logger.record("oracle/mean_efficiency", mean_eff)
            self.logger.record("oracle/success_rate", succ_rate)
            self.logger.record("oracle/mean_start_distance_m", mean_start_dist)
            self.logger.record("oracle/mean_agent_steps", mean_agent_steps)

        if self.verbose > 0:
            logger.info(
                "Oracle eval @ %d steps: efficiency=%.3f, success=%.2f, "
                "mean_start=%.0fm, mean_agent_steps=%.0f",
                self.num_timesteps,
                mean_eff,
                succ_rate,
                mean_start_dist,
                mean_agent_steps,
            )

        # Persist to disk if configured — handy for post-hoc plots.
        self._records.append(
            {
                "timesteps": int(self.num_timesteps),
                "mean_efficiency": mean_eff,
                "success_rate": succ_rate,
                "mean_start_distance_m": mean_start_dist,
                "mean_agent_steps": mean_agent_steps,
            }
        )
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                self._log_path,
                timesteps=np.array([r["timesteps"] for r in self._records]),
                mean_efficiency=np.array([r["mean_efficiency"] for r in self._records]),
                success_rate=np.array([r["success_rate"] for r in self._records]),
                mean_start_distance_m=np.array(
                    [r["mean_start_distance_m"] for r in self._records]
                ),
                mean_agent_steps=np.array([r["mean_agent_steps"] for r in self._records]),
            )

        return True
