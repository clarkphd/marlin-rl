"""SB3-based training runner.

Provides a single ``train()`` entry-point that builds a ``MarlinEnv``,
wraps it with ``DummyVecEnv`` / ``SubprocVecEnv``, selects an SB3
algorithm, and runs training with optional W&B logging.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def train(
    env_config,
    training_config=None,
    seed: int = 42,
    device: str = "auto",
    **overrides: Any,
) -> Any:
    """Train an RL agent on a MARLIN environment.

    Parameters
    ----------
    env_config : MarlinConfig
        Environment configuration.
    training_config : TrainingConfig | None
        Training hyper-parameter configuration.
    seed
        Random seed.
    device
        Torch device (``"cpu"`` / ``"cuda"`` / ``"auto"``).
    **overrides
        Extra keyword arguments override training-config fields
        (e.g. ``total_timesteps=500_000``).

    Returns
    -------
    model
        The trained SB3 model.
    """
    try:
        from stable_baselines3 import A2C, PPO, SAC, TD3
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.utils import set_random_seed
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    except ImportError as e:
        raise ImportError(
            "Install stable-baselines3 for training:\n  pip install stable-baselines3"
        ) from e

    from marlin.config.defaults import DEFAULT_TRAINING_CONFIG
    from marlin.config.schema import TrainingConfig
    from marlin.training.callbacks import MarlinCallback, OracleEfficiencyCallback

    # ── Merge configs ──
    if training_config is None:
        training_config = TrainingConfig(**DEFAULT_TRAINING_CONFIG)

    hp = training_config.hyperparams
    ev = training_config.eval

    total_timesteps = overrides.pop("total_timesteps", training_config.total_timesteps)
    n_envs = overrides.pop("n_envs", training_config.n_envs)

    # ── Build vectorised env ──
    def _make_env(rank: int):
        def _init():
            import gymnasium as gym

            env = gym.make(
                "Marlin-v3",
                config=env_config,
                render_mode=None,
            )
            env = Monitor(env)
            return env

        return _init

    set_random_seed(seed)

    if n_envs == 1:
        vec_env = DummyVecEnv([_make_env(0)])
    else:
        vec_env = SubprocVecEnv([_make_env(i) for i in range(n_envs)])

    # ── Algorithm selection ──
    algo_map = {"PPO": PPO, "SAC": SAC, "A2C": A2C, "TD3": TD3}
    if training_config.algorithm not in algo_map:
        raise ValueError(
            f"unknown algorithm {training_config.algorithm!r}; choose from {sorted(algo_map)}"
        )
    algo_cls = algo_map[training_config.algorithm]

    model_kwargs: dict[str, Any] = {
        "policy": training_config.policy,
        "env": vec_env,
        "seed": seed,
        "device": device,
        "verbose": 1,
    }

    # Learning-rate schedule. SB3 accepts either a float or a callable
    # `progress_remaining -> lr` where progress_remaining decreases from
    # 1.0 to 0.0 across training. Linear decay is the standard fix for
    # late-training plasticity loss in PPO on sparse-reward tasks.
    def _lr_for_training() -> float | Callable[[float], float]:
        if getattr(hp, "lr_schedule", "constant") == "linear":
            lr0 = hp.learning_rate
            return lambda progress_remaining: lr0 * progress_remaining
        return hp.learning_rate

    # PPO-specific
    if training_config.algorithm == "PPO":
        model_kwargs.update(
            learning_rate=_lr_for_training(),
            n_steps=hp.ppo_n_steps,
            batch_size=hp.batch_size,
            n_epochs=hp.ppo_n_epochs,
            gamma=hp.gamma,
            gae_lambda=hp.gae_lambda,
            clip_range=hp.clip_range,
            ent_coef=hp.ent_coef,
            vf_coef=hp.vf_coef,
            max_grad_norm=hp.max_grad_norm,
        )
    elif training_config.algorithm == "A2C":
        # On-policy without minibatches; its rollout length is left at SB3's default.
        model_kwargs.update(
            learning_rate=_lr_for_training(),
            gamma=hp.gamma,
            gae_lambda=hp.gae_lambda,
            ent_coef=hp.ent_coef,
            vf_coef=hp.vf_coef,
            max_grad_norm=hp.max_grad_norm,
        )
    else:
        # SAC and TD3 act on a Box and so need the continuous movement model.
        if not hasattr(vec_env.action_space, "high"):
            vec_env.close()
            raise ValueError(
                f"{training_config.algorithm} needs a continuous action space: set "
                'platform.movement.type to "continuous" (PPO and A2C take either)'
            )
        model_kwargs.update(
            learning_rate=_lr_for_training(),
            batch_size=hp.batch_size,
            gamma=hp.gamma,
        )

    # Policy kwargs (network architecture)
    if hp.net_arch:
        model_kwargs["policy_kwargs"] = {"net_arch": hp.net_arch}

    logger.info(
        "Training %s for %d steps on %d envs (seed=%d, device=%s)",
        training_config.algorithm,
        total_timesteps,
        n_envs,
        seed,
        device,
    )

    model = algo_cls(**model_kwargs)

    # ── W&B ──
    wandb_cb = None
    if training_config.wandb and training_config.wandb.enabled:
        try:
            import wandb
            from wandb.integration.sb3 import WandbCallback

            wandb.init(
                project=training_config.wandb.project,
                entity=training_config.wandb.entity,
                name=training_config.wandb.run_name,
                tags=training_config.wandb.tags or [],
                config={
                    "env": (env_config.model_dump() if hasattr(env_config, "model_dump") else {}),
                    "training": training_config.model_dump(),
                    "seed": seed,
                },
                sync_tensorboard=True,
            )
            wandb_cb = WandbCallback(
                verbose=2,
                model_save_path=str(Path(training_config.checkpoint.save_dir) / "wandb"),
            )
        except ImportError:
            logger.warning("wandb not installed — skipping W&B logging")

    # ── Callbacks ──
    callbacks = [MarlinCallback(training_config)]
    if wandb_cb is not None:
        callbacks.append(wandb_cb)

    # ── Eval callback ──
    if ev.eval_freq > 0:
        from stable_baselines3.common.callbacks import EvalCallback

        eval_env = DummyVecEnv([_make_env(0)])
        best_dir = str(Path(training_config.checkpoint.save_dir) / "best")
        callbacks.append(
            EvalCallback(
                eval_env,
                n_eval_episodes=ev.n_eval_episodes,
                eval_freq=max(ev.eval_freq // n_envs, 1),
                best_model_save_path=best_dir,
                log_path=best_dir,
                deterministic=bool(getattr(ev, "deterministic", True)),
                verbose=1,
            )
        )

        # Oracle-efficiency evaluation — runs a fresh (non-vec) env so
        # we can pull info["oracle_efficiency"] from the terminal step.
        # Runs 10x less often than the main eval to keep cost bounded.
        import gymnasium as gym

        def _oracle_eval_env():
            return gym.make("Marlin-v3", config=env_config, render_mode=None)

        oracle_log_path = str(Path(training_config.checkpoint.save_dir) / "oracle_eval.npz")
        callbacks.append(
            OracleEfficiencyCallback(
                eval_env_factory=_oracle_eval_env,
                n_episodes=ev.n_eval_episodes,
                eval_freq=max(ev.eval_freq * 10, 50_000),
                log_path=oracle_log_path,
                verbose=1,
            )
        )

    # ── Train ──
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    # ── Save final model ──
    save_dir = Path(training_config.checkpoint.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(save_dir / "final_model"))
    logger.info("Saved final model to %s", save_dir / "final_model")

    vec_env.close()
    return model
