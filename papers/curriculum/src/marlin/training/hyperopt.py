"""Per-stage Optuna hyperparameter re-optimisation.

When ``optuna_trials > 0`` on a :class:`CurriculumStage`, the runner
performs a short Optuna search *before* the main training run for that
stage.  Each trial trains a fresh PPO model (warm-started from the
previous stage checkpoint) for ``optuna_budget`` timesteps and reports
the success rate from ``eval_episodes`` evaluation episodes.

Rationale
---------
Hyperparameters tuned on spherical propagation (S1--S3) may be
sub-optimal for parabolic-equation stages (S4+) where the reward
landscape, gradient structure, and episode length differ substantially.
A short per-stage search can recover 5--15 % success-rate improvements
at low cost (10--20 trials × 500 k steps each).

Usage
-----
Set ``optuna_trials > 0`` on the CurriculumStage, or pass
``--optuna-trials 20`` to the CLI.  Results are logged to W&B
(if enabled) and to ``{save_dir}/optuna_{stage_name}.db``.

Design decisions
~~~~~~~~~~~~~~~~
* **Warm-start every trial** from the *same* checkpoint saved at the
  end of the previous stage, so all trials share the same initial
  policy.  This means we are tuning *how to continue*, not how to
  learn from scratch.
* **Freeze network architecture** (``net_arch``).  Changing layer
  sizes would invalidate the warm-start.
* **TPE sampler** with multi-variate mode for correlated hyper-
  parameters.
* **Pruning**: MedianPruner checks at eval_freq intervals — trials
  performing below the median of completed trials are killed early.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class OptunaConfig:
    """Configuration for per-stage hyperparameter search."""

    n_trials: int = 20
    budget_timesteps: int = 500_000
    eval_episodes: int = 30
    n_startup_trials: int = 5
    storage: str | None = None  # sqlite path; None = in-memory
    study_name: str | None = None
    prune: bool = True


# ── Search space ─────────────────────────────────────────────────────


def _suggest_hyperparams(trial) -> dict[str, Any]:
    """Suggest PPO hyperparameters for one Optuna trial.

    Ranges are deliberately narrow: we're fine-tuning around a known
    good region, not searching from scratch.  Network architecture
    is frozen to preserve warm-start compatibility.
    """
    return {
        "learning_rate": trial.suggest_float(
            "learning_rate", 1e-5, 1e-3, log=True
        ),
        "n_steps": trial.suggest_categorical(
            "n_steps", [1024, 2048, 4096, 8192]
        ),
        "batch_size": trial.suggest_categorical(
            "batch_size", [64, 128, 256, 512]
        ),
        "n_epochs": trial.suggest_int("n_epochs", 3, 15),
        "gamma": trial.suggest_float("gamma", 0.9, 0.999, log=True),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.8, 0.99),
        "clip_range": trial.suggest_float("clip_range", 0.1, 0.4),
        "ent_coef": trial.suggest_float("ent_coef", 1e-5, 0.05, log=True),
    }


# ── Pruning callback ────────────────────────────────────────────────


class _OptunaPruneCallback:
    """Report intermediate success rate to Optuna for pruning."""

    def __init__(self, trial, eval_env, eval_episodes: int, eval_freq: int):
        self.trial = trial
        self.eval_env = eval_env
        self.eval_episodes = eval_episodes
        self.eval_freq = eval_freq
        self._step = 0

    def __call__(self, locals_dict: dict, globals_dict: dict) -> bool:
        """Called by SB3 model.learn() at each step."""
        self._step += 1
        if self._step % self.eval_freq == 0:
            from marlin.training.curriculum import evaluate_success_rate

            success, _ = evaluate_success_rate(
                locals_dict["self"],  # the model
                self.eval_env,
                self.eval_episodes,
            )
            step_num = self._step // self.eval_freq
            self.trial.report(success, step_num)
            if self.trial.should_prune():
                logger.info(
                    "Trial %d pruned at step %d (success=%.1f%%)",
                    self.trial.number,
                    self._step,
                    success * 100,
                )
                return False  # stop training
        return True  # continue


# ── Main search function ────────────────────────────────────────────


def run_optuna_search(
    *,
    base_model_path: str | Path,
    train_env_factory,
    eval_env_factory,
    config: OptunaConfig,
    seed: int = 42,
    device: str = "auto",
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run an Optuna hyperparameter search for a curriculum stage.

    Parameters
    ----------
    base_model_path
        Path to the SB3 model checkpoint from the previous stage.
        Each trial loads this checkpoint, applies suggested hyper-
        parameters, and trains for ``config.budget_timesteps``.
    train_env_factory
        Callable returning a VecEnv for training.
    eval_env_factory
        Callable returning a VecEnv for evaluation.
    config
        Optuna search configuration.
    seed
        Random seed.
    device
        Torch device.
    save_dir
        Directory for the Optuna DB file (if not in-memory).

    Returns
    -------
    dict
        Best hyperparameters found.
    """
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
    from stable_baselines3 import PPO

    from marlin.training.curriculum import evaluate_success_rate

    base_model_path = str(base_model_path)

    # Storage
    if config.storage:
        storage = config.storage
    elif save_dir:
        db_path = Path(save_dir) / f"optuna_{config.study_name or 'search'}.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        storage = f"sqlite:///{db_path}"
    else:
        storage = None  # in-memory

    study_name = config.study_name or "curriculum_hpo"

    sampler = TPESampler(
        n_startup_trials=config.n_startup_trials,
        multivariate=True,
        seed=seed,
    )
    pruner = MedianPruner(
        n_startup_trials=config.n_startup_trials,
        n_warmup_steps=2,
    ) if config.prune else optuna.pruners.NopPruner()

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        pruner=pruner,
        direction="maximize",
        load_if_exists=True,
    )

    eval_freq = max(config.budget_timesteps // 5, 50_000)

    def objective(trial):
        hp = _suggest_hyperparams(trial)

        # Load base model, apply new hyperparameters
        train_env = train_env_factory()
        eval_env = eval_env_factory()

        try:
            model = PPO.load(
                base_model_path,
                env=train_env,
                device=device,
                seed=seed + trial.number,
                learning_rate=hp["learning_rate"],
                n_steps=hp["n_steps"],
                batch_size=hp["batch_size"],
                n_epochs=hp["n_epochs"],
                gamma=hp["gamma"],
                gae_lambda=hp["gae_lambda"],
                clip_range=hp["clip_range"],
                ent_coef=hp["ent_coef"],
            )

            # Pruning callback
            prune_cb = _OptunaPruneCallback(
                trial, eval_env, config.eval_episodes, eval_freq
            )

            model.learn(
                total_timesteps=config.budget_timesteps,
                callback=prune_cb,
                progress_bar=False,
            )

            # Final evaluation
            success, mean_reward = evaluate_success_rate(
                model, eval_env, config.eval_episodes
            )

            trial.set_user_attr("mean_reward", mean_reward)
            return success

        except optuna.exceptions.TrialPruned:
            raise
        except Exception as e:
            logger.warning("Trial %d failed: %s", trial.number, e)
            return 0.0
        finally:
            train_env.close()
            eval_env.close()

    logger.info(
        "Starting Optuna search: %d trials × %d steps",
        config.n_trials,
        config.budget_timesteps,
    )
    study.optimize(
        objective,
        n_trials=config.n_trials,
        show_progress_bar=True,
    )

    best = study.best_params
    logger.info(
        "Optuna complete: best success=%.1f%%, params=%s",
        study.best_value * 100,
        best,
    )

    # Log W&B summary if available
    try:
        import wandb

        if wandb.run is not None:
            wandb.log({
                "optuna/best_success": study.best_value,
                "optuna/n_trials": len(study.trials),
                "optuna/best_lr": best.get("learning_rate"),
                "optuna/best_ent_coef": best.get("ent_coef"),
                "optuna/best_gamma": best.get("gamma"),
            })
    except ImportError:
        pass

    return best


def apply_optuna_params(model, params: dict[str, Any]) -> None:
    """Apply Optuna-found parameters to an existing SB3 model.

    Only updates parameters that don't require rebuilding the network
    (i.e., everything except net_arch / policy structure).
    """
    param_map = {
        "learning_rate": "learning_rate",
        "n_steps": "n_steps",
        "batch_size": "batch_size",
        "n_epochs": "n_epochs",
        "gamma": "gamma",
        "gae_lambda": "gae_lambda",
        "clip_range": "clip_range",
        "ent_coef": "ent_coef",
    }
    for optuna_key, model_attr in param_map.items():
        if optuna_key in params:
            setattr(model, model_attr, params[optuna_key])
            logger.debug("Set %s = %s", model_attr, params[optuna_key])

    logger.info("Applied %d Optuna hyperparameters to model", len(params))
