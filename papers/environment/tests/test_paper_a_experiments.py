"""The experiments of the system paper (``experiments/paper_a``).

The quick tests check that the package hangs together: every step of the
registry names a module with a ``main``, the training configuration is the one
the paper's task table states, and the shipped profile pool is the file the
stored runs were trained on. The tests marked ``slow`` need the stored training
runs (``MARLIN_PAPER_A_RESULTS``) and are skipped without them: the stored
policies must fit the observation_space and action space of the environment the
package builds, and the runs must match the manifest.
"""

from __future__ import annotations

import hashlib
import importlib

import numpy as np
import pytest

from experiments.paper_a import cli, manifest, paths, runs
from experiments.paper_a.registry import INPUTS, KINDS, STEPS
from experiments.paper_a.training import run as training

POOL_SHA256 = "c904e4e275d968449f4ba8b02ac43002df706446eab0b14a765a2fe1996a6605"


# --------------------------------------------------------------------------- registry


def test_step_names_are_unique_and_kinds_known():
    names = [s.name for s in STEPS]
    assert len(names) == len(set(names))
    assert {s.kind for s in STEPS} <= set(KINDS)
    assert {s.cost for s in STEPS} <= {"light", "heavy"}


@pytest.mark.parametrize("step", STEPS, ids=lambda s: s.name)
def test_step_module_has_main(step):
    module = importlib.import_module(f"experiments.paper_a.{step.module}")
    assert callable(module.main)
    assert module.__doc__, "each step says what it reads, writes and feeds"


def test_needs_are_inputs_or_earlier_steps_with_stored_results():
    earlier = {}
    for s in STEPS:
        for need in s.needs:
            assert need in INPUTS or need in earlier, f"{s.name} needs unknown or later '{need}'"
            if need in earlier:
                assert earlier[need].stored, f"{need} must name the file that shows it has run"
        earlier[s.name] = s


def test_redraw_steps_name_their_stored_results():
    for s in STEPS:
        if s.redraw:
            assert s.stored, f"{s.name} redraws from stored results but names none"


def test_command_line_lists_and_reports(capsys):
    assert cli.main(["list"]) == 0
    assert cli.main(["status"]) == 0
    printed = capsys.readouterr().out
    for s in STEPS:
        assert s.name in printed


# --------------------------------------------------------------------------- training


def test_training_configuration_is_the_papers():
    """Table 'Training task and algorithm settings' of the paper."""
    _, t_cfg = training.load("atl3_cached_direct")
    hp = t_cfg.hyperparams
    assert t_cfg.algorithm == "PPO"
    assert t_cfg.total_timesteps == 200_000_000
    assert t_cfg.n_envs == 8
    assert list(hp.net_arch) == [256, 256]
    assert hp.gamma == 0.95
    assert hp.learning_rate == pytest.approx(3.29e-4)
    assert (hp.ppo_n_steps, hp.batch_size, hp.ppo_n_epochs) == (4096, 256, 5)
    assert (hp.gae_lambda, hp.clip_range) == (0.95, 0.2)
    assert hp.ent_coef == pytest.approx(0.00184)
    assert t_cfg.eval.eval_freq == 1_000_000 and t_cfg.eval.n_eval_episodes == 100
    assert list(t_cfg.seeds) == list(range(42, 52))


def test_training_environment_is_the_papers():
    """112 actions, a 51-component observation and the stated reward terms."""
    from marlin.config import MarlinConfig
    from marlin.env.marlin_env import MarlinEnv

    cfg = training.effective_env_config("atl3_cached_direct")
    assert cfg["source"]["frequency_hz"] == 15.0
    seabed, reward = cfg["ocean"]["bathymetry"], cfg["reward"]
    assert (seabed["type"], seabed["depth_m"]) == ("flat", 4924.0)
    assert reward["step_penalty"] == -1.0
    assert reward["detection_reward"] == 1.0
    assert reward["terminal_bonus"] == 1000.0
    env = MarlinEnv(MarlinConfig.model_validate(cfg))
    try:
        assert env.action_space.n == 112
        assert env.observation_space.shape == (51,)
    finally:
        env.close()


def test_shipped_profile_pool():
    assert hashlib.sha256(paths.PROFILE_POOL.read_bytes()).hexdigest() == POOL_SHA256
    with np.load(paths.PROFILE_POOL, allow_pickle=False) as pool:
        assert pool["depths"].shape == (573,)
        assert pool["profiles"].shape == (179, 573)
        assert pool["median"].shape == (573,)
        assert pool["dates"].shape == (179,)
        np.testing.assert_allclose(pool["median"], np.median(pool["profiles"], axis=0))


# --------------------------------------------------------------------------- manifest


def test_manifest_covers_both_stored_runs():
    entries = manifest.read()
    for seed in range(42, 52):
        assert f"{runs.EXPERIMENT}/seed_{seed}/{runs.STAGE}/model.zip" in entries
    assert f"{runs.EXPERIMENT_RD}/seed_42/{runs.STAGE_RD}/model.zip" in entries


# --------------------------------------------------------------------------- stored runs (slow)


def _stored_seed_dirs() -> list:
    try:
        return runs.completed_seed_dirs()
    except FileNotFoundError:
        return []


needs_runs = pytest.mark.skipif(
    not _stored_seed_dirs(),
    reason="stored training runs absent (set MARLIN_PAPER_A_RESULTS)",
)


@pytest.mark.slow
@needs_runs
def test_stored_runs_match_the_manifest():
    absent, changed = manifest.check(paths.RESULTS_ROOT)
    assert not absent and not changed


@pytest.mark.slow
@needs_runs
def test_stored_policies_fit_the_environment():
    from stable_baselines3 import PPO

    from marlin.config import MarlinConfig
    from marlin.env.marlin_env import MarlinEnv

    env = MarlinEnv(MarlinConfig.model_validate(training.effective_env_config(runs.EXPERIMENT)))
    try:
        for seed_dir in runs.completed_seed_dirs():
            policy = PPO.load(seed_dir / runs.STAGE / "model.zip", device="cpu")
            assert policy.observation_space == env.observation_space
            assert policy.action_space == env.action_space
    finally:
        env.close()


@pytest.mark.slow
@needs_runs
def test_stored_environment_is_the_one_the_package_builds():
    from marlin.config.loader import load_config

    built = training.effective_env_config(runs.EXPERIMENT)
    for seed_dir in runs.completed_seed_dirs():
        # Read through the current schema, as the evaluations read it.
        stored = load_config(runs.stored_env_config(seed_dir)).model_dump(mode="json")
        assert training.differences(built, stored) == []
