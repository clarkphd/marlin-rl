"""Train the policies of the paper.

Three runs are defined, each by one file in ``configs/`` on top of the
shared environment ``configs/env_atl3.json``:

``atl3_cached_direct``
    The Range-independent example: PPO for 2e8 steps, seeds 42-51.
``atl3_perstep_gebco``
    The Range-dependent run over the GEBCO seabed: 1e8 steps, seed 42.
``atl3_spherical_rate``
    The same task in the Spherical setting for 3e6 steps; only its
    training rate is reported.

A run writes ``<results>/<name>/seed_<n>/<stage>/`` (final policy, checkpoints,
evaluation history, the environment it trained in), which is what every
evaluation and figure reads. Training into a directory that already holds
checkpoints resumes from the last one; a completed seed is left untouched.

    python -m experiments.paper_a train atl3_cached_direct --seed 42
    python -m experiments.paper_a train atl3_cached_direct            # all ten seeds, in turn
    python -m experiments.paper_a train atl3_cached_direct --dry-run  # show what would run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .. import paths
from ..runs import relocate_inputs

CONFIGS = Path(__file__).resolve().parent / "configs"
ENV_CONFIG = CONFIGS / "env_atl3.json"
EXPERIMENTS = ("atl3_cached_direct", "atl3_perstep_gebco", "atl3_spherical_rate")


def load(name: str):
    """The validated environment and training configurations of a run."""
    from marlin.config.loader import load_config, load_training_config

    if name not in EXPERIMENTS:
        raise SystemExit(f"unknown training run {name!r}; choose from {', '.join(EXPERIMENTS)}")
    return load_config(ENV_CONFIG), load_training_config(CONFIGS / f"{name}.json")


def stages(t_cfg) -> list:
    """The curriculum stages of a training configuration (one stage per run here)."""
    from marlin.training.curriculum import CurriculumStage

    save_freq = t_cfg.checkpoint.save_freq if t_cfg.checkpoint else 5_000_000
    return [
        CurriculumStage(
            name=s.name,
            # The configurations name their input files relative to the
            # repository; resolve them so a run starts from any directory.
            config_overrides=relocate_inputs(s.env_overrides),
            success_threshold=s.success_threshold,
            min_timesteps=s.min_timesteps,
            max_timesteps=s.timesteps,
            eval_episodes=s.n_eval_episodes,
            eval_freq=s.eval_freq,
            min_reward=s.min_reward,
            promotion_rule=s.promotion_rule,
            required_consecutive=s.required_consecutive,
            early_stop=s.early_stop,
            ent_coef=s.ent_coef,
            checkpoint_freq=save_freq,
        )
        for s in t_cfg.curriculum.stages
    ]


def effective_env_config(name: str) -> dict:
    """The environment the run trains in, as the runner archives it in ``env_config.effective.json``."""
    from marlin.config.loader import _deep_merge
    from marlin.config.schema import MarlinConfig

    cfg, t_cfg = load(name)
    stage = stages(t_cfg)[0]
    return MarlinConfig(**_deep_merge(cfg.model_dump(), stage.config_overrides)).model_dump(
        mode="json"
    )


def differences(a, b, at: str = "") -> list[str]:
    """Paths at which two nested configurations differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(
                    f"{at}{k}: only in the {'stored record' if k in b else 'configuration'}"
                )
            else:
                out += differences(a[k], b[k], f"{at}{k}.")
        return out
    return [] if a == b else [f"{at.rstrip('.')}: {a!r} (configuration) != {b!r} (stored record)"]


def _require_inputs(name: str) -> None:
    paths.require(
        paths.PROFILE_POOL, "It ships with the repository under experiments/paper_a/inputs/."
    )
    if name == "atl3_perstep_gebco":
        paths.require(paths.GEBCO_ATL3, "Run: python -m experiments.paper_a run fetch-gebco-atl3")


def describe(name: str, seeds: list[int]) -> None:
    """Print what ``train`` would do and check it against any stored record.

    A stored record is read through the current schema, as the evaluations
    read it, so fields added since it was written take their defaults on
    both sides and any difference reported is a difference in the environment.
    """
    from marlin.config.loader import load_config

    _, t_cfg = load(name)
    stage = stages(t_cfg)[0]
    effective = effective_env_config(name)
    print(
        f"{name}: {t_cfg.algorithm}, {t_cfg.total_timesteps:,} steps, {t_cfg.n_envs} environments, "
        f"evaluation every {stage.eval_freq:,} steps over {stage.eval_episodes} episodes, "
        f"checkpoint every {stage.checkpoint_freq:,} steps"
    )
    for seed in seeds:
        stage_dir = paths.RESULTS_ROOT / name / f"seed_{seed}" / f"stage_0_{stage.name}"
        record = stage_dir / "env_config.effective.json"
        state = stage_dir / "stage_state.json"
        done = state.exists() and json.loads(state.read_text()).get("completed")
        status = (
            "completed"
            if done
            else ("partial, would resume" if stage_dir.exists() else "not started")
        )
        line = f"  seed {seed}: {stage_dir}  [{status}]"
        if record.exists():
            stored = relocate_inputs(json.loads(record.read_text())["env_config"])
            diff = differences(effective, load_config(stored).model_dump(mode="json"))
            line += (
                "  environment matches the stored record"
                if not diff
                else "  ENVIRONMENT DIFFERS from the stored record:"
            )
            print(line)
            for d in diff:
                print(f"      {d}")
        else:
            print(line)


def train(name: str, seed: int, wandb: bool = False) -> Path:
    """Train one seed of a run; returns its directory."""
    from marlin.training.curriculum import CurriculumRunner

    cfg, t_cfg = load(name)
    _require_inputs(name)
    stage_list = stages(t_cfg)
    save_dir = paths.RESULTS_ROOT / name / f"seed_{seed}"
    state = save_dir / f"stage_0_{stage_list[0].name}" / "stage_state.json"
    if state.exists() and json.loads(state.read_text()).get("completed"):
        print(f"{name} seed {seed}: already completed at {save_dir}; nothing to train")
        return save_dir

    if t_cfg.wandb is not None:
        t_cfg.wandb.enabled = wandb
        t_cfg.wandb.run_name = f"{name}_seed{seed}"
    print(f"{name} seed {seed}: training {t_cfg.total_timesteps:,} steps into {save_dir}")
    t0 = time.time()
    runner = CurriculumRunner(
        base_config=cfg,
        stages=stage_list,
        training_config=t_cfg,
        seed=seed,
        save_dir=str(save_dir),
        stop_on_failure=t_cfg.curriculum.stop_on_failure,
        consolidate_to_total=t_cfg.curriculum.consolidate_to_total,
    )
    results = runner.run()
    elapsed = time.time() - t0

    summary = {
        "experiment": name,
        "seed": seed,
        "elapsed_seconds": elapsed,
        "elapsed_hours": elapsed / 3600.0,
        "stages": [
            {
                "name": r.stage_name,
                "success_rate": r.success_rate,
                "best_success_rate": r.best_success_rate,
                "mean_reward": r.mean_reward,
                "timesteps_used": r.timesteps_used,
                "promoted": r.promoted,
            }
            for r in results
        ],
    }
    (save_dir / "results_summary.json").write_text(json.dumps(summary, indent=2))
    for r in results:
        print(
            f"  {r.stage_name}: success {r.success_rate:.1%} after {r.timesteps_used:,} steps "
            f"({elapsed / 3600.0:.2f} h)"
        )
    return save_dir


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a train",
        description="Train the policies of the paper.",
    )
    ap.add_argument("name", choices=EXPERIMENTS, help="the training run")
    ap.add_argument(
        "--seed",
        type=int,
        action="append",
        dest="seeds",
        metavar="N",
        help="seed to train (repeatable); default: every seed the run's configuration lists",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would run, and compare the environment with any stored record",
    )
    ap.add_argument(
        "--wandb", action="store_true", help="log to Weights & Biases (off by default)"
    )
    args = ap.parse_args(argv)

    _, t_cfg = load(args.name)
    seeds = args.seeds or t_cfg.seeds or [t_cfg.seed]
    if args.dry_run:
        describe(args.name, seeds)
        return
    for seed in seeds:  # one at a time: a run already uses every core through its environments
        train(args.name, seed, wandb=args.wandb)


if __name__ == "__main__":
    main()
