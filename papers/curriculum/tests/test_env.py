"""Integration test: full Gymnasium env step loop + curriculum smoke tests."""

from __future__ import annotations

from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest

# Importing marlin registers the environment
import marlin  # noqa: F401
from marlin.config.defaults import DEFAULT_ENV_CONFIG
from marlin.config.loader import _deep_merge, load_config
from marlin.config.schema import MarlinConfig


class TestMarlinEnv:
    """End-to-end tests for the Marlin-v3 environment."""

    @pytest.fixture
    def env(self):
        cfg = MarlinConfig(**DEFAULT_ENV_CONFIG)
        e = gym.make("Marlin-v3", config=cfg)
        yield e
        e.close()

    def test_reset(self, env):
        obs, info = env.reset(seed=42)
        assert obs is not None
        assert isinstance(info, dict)

    def test_step(self, env):
        env.reset(seed=42)
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs is not None
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_multiple_steps(self, env):
        env.reset(seed=42)
        for _ in range(50):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                obs, info = env.reset()

    def test_observation_in_space(self, env):
        obs, _ = env.reset(seed=42)
        assert env.observation_space.contains(
            obs
        ), f"obs shape {obs.shape} not in space {env.observation_space}"

    def test_render_rgb(self):
        cfg = MarlinConfig(**DEFAULT_ENV_CONFIG)
        e = gym.make("Marlin-v3", config=cfg, render_mode="rgb_array")
        e.reset(seed=42)
        e.step(e.action_space.sample())
        frame = e.render()
        assert frame is not None
        assert frame.ndim == 3  # H, W, C
        assert frame.shape[2] == 3  # RGB
        e.close()

    def test_deterministic_with_seed(self):
        cfg = MarlinConfig(**DEFAULT_ENV_CONFIG)
        e1 = gym.make("Marlin-v3", config=cfg)
        e2 = gym.make("Marlin-v3", config=cfg)

        obs1, _ = e1.reset(seed=123)
        obs2, _ = e2.reset(seed=123)
        np.testing.assert_array_equal(obs1, obs2)

        a = e1.action_space.sample()
        o1, r1, *_ = e1.step(a)
        o2, r2, *_ = e2.step(a)
        np.testing.assert_array_equal(o1, o2)
        assert r1 == r2

        e1.close()
        e2.close()

    def test_info_keys(self, env):
        env.reset(seed=42)
        _, _, _, _, info = env.step(env.action_space.sample())
        expected_keys = {"range_to_source", "detected", "snr"}
        assert expected_keys.issubset(
            set(info.keys())
        ), f"Missing keys: {expected_keys - set(info.keys())}"


# ── Smoke base config for curriculum tests ───────────────────────────
# Uses spherical propagation (fast, no external data dependencies)

SMOKE_BASE = {
    **DEFAULT_ENV_CONFIG,
    "ocean": {
        "type": "idealised",
        "domain": {"x_km": 10.0, "y_km": 10.0, "z_m": 4000.0},
        "sound_speed": {"type": "constant", "value": 1500.0},
        "bathymetry": {"type": "flat", "depth_m": 3900.0},
        "sediment": {"type": "uniform"},
        "resolution": {"horizontal_m": 200.0, "vertical_m": 50.0},
    },
    "propagation": {"model": "spherical", "mode": "full"},
}


def _build_stage_config(overrides: dict):
    """Apply curriculum stage overrides to SMOKE_BASE."""
    merged = _deep_merge(deepcopy(SMOKE_BASE), overrides)
    return load_config(merged)


def _run_env_steps(config, n_steps: int = 20):
    """Create env, reset, step n_steps times."""
    env = gym.make("Marlin-v3", config=config, render_mode=None)
    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs)

    steps_taken = 0
    for _ in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        steps_taken += 1
        if terminated or truncated:
            obs, info = env.reset()
            break

    env.close()
    return steps_taken


# ── Spatial stages (S1-S3) ──────────────────────────────────────────


class TestSpatialStages:
    """S1-S3: fixed-fixed -> fixed-random -> random-random."""

    @pytest.fixture(scope="class")
    def stages(self):
        from marlin.training.curriculum import create_curriculum
        return create_curriculum()[:3]

    def test_s1_fixed_fixed(self, stages):
        stage = stages[0]
        assert stage.name == "S1_fixed_fixed"
        config = _build_stage_config(stage.config_overrides)
        assert config.source.position_m == [8000.0, 8000.0, 500.0]
        assert config.platform.position_m == [1000.0, 1000.0, 100.0]
        steps = _run_env_steps(config)
        assert steps > 0

    def test_s2_fixed_random(self, stages):
        stage = stages[1]
        assert stage.name == "S2_fixed_random"
        config = _build_stage_config(stage.config_overrides)
        assert config.platform.position_m == "random"
        assert config.source.position_m == [8000.0, 8000.0, 500.0]
        steps = _run_env_steps(config)
        assert steps > 0

    def test_s3_random_random(self, stages):
        stage = stages[2]
        assert stage.name == "S3_random_random"
        config = _build_stage_config(stage.config_overrides)
        assert config.platform.position_m == "random"
        assert config.source.position_m == "random"
        steps = _run_env_steps(config)
        assert steps > 0

    def test_s3_positions_actually_change(self, stages):
        """reset() must produce different positions across seeds."""
        stage = stages[2]
        config = _build_stage_config(stage.config_overrides)
        env = gym.make("Marlin-v3", config=config, render_mode=None)

        positions = []
        for seed in range(5):
            env.reset(seed=seed + 100)
            pos = env.unwrapped.platform.position.copy()
            positions.append(tuple(pos))

        env.close()
        unique = set(positions)
        assert len(unique) >= 2, f"Positions not randomised: {positions}"


# ── Acoustic fidelity stages (S4-S5) ───────────────────────────────


class TestAcousticStages:
    """S4-S5: config plumbing only (no PyRAM dependency in CI)."""

    @pytest.fixture(scope="class")
    def stages(self):
        from marlin.training.curriculum import create_curriculum
        return create_curriculum()[3:5]

    def test_s4_interp_pe_config(self, stages):
        stage = stages[0]
        assert stage.name == "S4_interp_pe"
        assert stage.config_overrides["propagation"]["model"] == "pyram"
        assert stage.config_overrides["propagation"]["mode"] == "median"
        assert stage.config_overrides["source"]["position_m"] == "random"

    def test_s4_env_spherical_fallback(self, stages):
        stage = stages[0]
        overrides = deepcopy(stage.config_overrides)
        overrides["propagation"] = {"model": "spherical", "mode": "full"}
        overrides.pop("ocean", None)
        steps = _run_env_steps(_build_stage_config(overrides))
        assert steps > 0

    def test_s5_full_pe_config(self, stages):
        stage = stages[1]
        assert stage.name == "S5_full_pe"
        assert stage.config_overrides["propagation"]["mode"] == "per_step"
        assert stage.config_overrides["source"]["position_m"] == "random"

    def test_s5_env_spherical_fallback(self, stages):
        stage = stages[1]
        overrides = deepcopy(stage.config_overrides)
        overrides["propagation"] = {"model": "spherical", "mode": "full"}
        overrides.pop("ocean", None)
        steps = _run_env_steps(_build_stage_config(overrides))
        assert steps > 0


# ── Environmental realism stage (S6) ───────────────────────────────


class TestRealOceanStage:
    """S6: config plumbing only (no GEBCO/CMEMS dependency in CI)."""

    @pytest.fixture(scope="class")
    def stage(self):
        from marlin.training.curriculum import create_curriculum
        return create_curriculum()[5]

    def test_s6_config(self, stage):
        assert stage.name == "S6_real_ocean"
        assert stage.config_overrides["ocean"]["type"] == "real"
        assert stage.config_overrides["propagation"]["mode"] == "per_step"

    def test_s6_env_idealised_fallback(self, stage):
        overrides = deepcopy(stage.config_overrides)
        overrides["propagation"] = {"model": "spherical", "mode": "full"}
        overrides["ocean"] = {"type": "idealised"}
        steps = _run_env_steps(_build_stage_config(overrides))
        assert steps > 0


# ── SSP mismatch experimental branches (S7) ────────────────────────


class TestSSPMismatchBranches:
    """S7a (interp PE + mismatch) and S7b (full PE + mismatch)."""

    def test_s7a_interp_mismatch_config(self):
        from marlin.training.curriculum import create_ssp_mismatch_stage
        stage = create_ssp_mismatch_stage(
            propagation_mode="median", sigma_target=1.34
        )
        assert stage.name == "S7_interp_pe_mismatch"
        assert stage.config_overrides["propagation"]["mode"] == "median"
        oc = stage.config_overrides["ocean"]
        assert oc["type"] == "mismatch"
        assert oc["ssp_mismatch"]["enabled"] is True
        assert oc["ssp_mismatch"]["sigma_target"] == 1.34

    def test_s7b_full_mismatch_config(self):
        from marlin.training.curriculum import create_ssp_mismatch_stage
        stage = create_ssp_mismatch_stage(
            propagation_mode="per_step", sigma_target=1.34
        )
        assert stage.name == "S7_full_pe_mismatch"
        assert stage.config_overrides["propagation"]["mode"] == "per_step"
        oc = stage.config_overrides["ocean"]
        assert oc["type"] == "mismatch"

    def test_mismatch_env_idealised_fallback(self):
        from marlin.training.curriculum import create_ssp_mismatch_stage
        stage = create_ssp_mismatch_stage(sigma_target=1.34)
        overrides = deepcopy(stage.config_overrides)
        overrides["propagation"] = {"model": "spherical", "mode": "full"}
        overrides["ocean"] = {"type": "idealised"}
        steps = _run_env_steps(_build_stage_config(overrides))
        assert steps > 0


# ── Full curriculum factory ─────────────────────────────────────────


class TestCurriculumFactory:
    def test_create_curriculum_6_stages(self):
        from marlin.training.curriculum import create_curriculum
        stages = create_curriculum()
        assert len(stages) == 6
        assert [s.name for s in stages] == [
            "S1_fixed_fixed",
            "S2_fixed_random",
            "S3_random_random",
            "S4_interp_pe",
            "S5_full_pe",
            "S6_real_ocean",
        ]

    def test_create_curriculum_with_mismatch_7_stages(self):
        from marlin.training.curriculum import create_curriculum_with_mismatch
        stages = create_curriculum_with_mismatch(
            propagation_mode="median", sigma_target=1.34
        )
        assert len(stages) == 7
        assert stages[6].name == "S7_interp_pe_mismatch"

    def test_no_curriculum_baseline(self):
        from marlin.training.curriculum import create_no_curriculum_baseline
        stages = create_no_curriculum_baseline()
        assert len(stages) == 1
        assert stages[0].name == "no_curriculum_random_random"
        config = _build_stage_config(stages[0].config_overrides)
        assert config.platform.position_m == "random"
        assert config.source.position_m == "random"

    def test_curriculum_runner_instantiation(self, tmp_path):
        from marlin.training.curriculum import CurriculumRunner, create_curriculum
        base = load_config(SMOKE_BASE)
        runner = CurriculumRunner(
            base_config=base,
            stages=create_curriculum(),
            seed=42,
            save_dir=str(tmp_path / "smoke_curriculum"),
        )
        assert len(runner.stages) == 6


# ── PPO training smoke test ─────────────────────────────────────────


@pytest.mark.slow
class TestTrainingSmoke:
    def test_ppo_trains(self):
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv

        config = load_config(SMOKE_BASE)

        def _make():
            return Monitor(gym.make("Marlin-v3", config=config, render_mode=None))

        vec_env = DummyVecEnv([_make])
        model = PPO("MlpPolicy", vec_env, n_steps=256, batch_size=64, n_epochs=2, verbose=0)
        model.learn(total_timesteps=512)
        vec_env.close()


# ── Stage transition integration tests ──────────────────────────────


def _extract_policy_weights(model):
    """Return a flat numpy vector of all policy parameters."""
    params = []
    for p in model.policy.parameters():
        params.append(p.detach().cpu().numpy().ravel())
    return np.concatenate(params)


def _make_smoke_env(config):
    """Build a single DummyVecEnv for the given config."""
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    def _init():
        return Monitor(gym.make("Marlin-v3", config=config, render_mode=None))

    return DummyVecEnv([_init])


@pytest.mark.slow
class TestStageTransitions:
    """Test that the PPO model transfers correctly between every
    consecutive pair of curriculum stages, verifying:
    - env config changes are applied
    - model weights are preserved on warm-start (not reinitialised)
    - the model can predict actions in the new environment
    - training continues without error
    """

    @pytest.fixture(scope="class")
    def all_stages(self):
        """Build all 6 curriculum stages with tiny budgets.

        All stages forced to spherical/idealised so tests run fast
        without PyRAM/GEBCO/CMEMS dependencies.
        """
        from marlin.training.curriculum import create_curriculum

        stages = create_curriculum()
        for s in stages:
            s.config_overrides["propagation"] = {"model": "spherical", "mode": "full"}
            if "ocean" in s.config_overrides:
                s.config_overrides["ocean"] = {"type": "idealised"}
            s.max_timesteps = 512
            s.min_timesteps = 0
            s.eval_freq = 0
        return stages

    def test_each_stage_independently(self, all_stages):
        """Each stage's env config produces a valid environment."""
        for stage in all_stages:
            config = _build_stage_config(stage.config_overrides)
            env = gym.make("Marlin-v3", config=config, render_mode=None)
            obs, info = env.reset(seed=42)
            assert env.observation_space.contains(obs), (
                f"Stage {stage.name}: obs not in space"
            )
            obs2, r, term, trunc, info = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs2), (
                f"Stage {stage.name}: obs after step not in space"
            )
            env.close()

    def test_sequential_warm_start(self, all_stages):
        """Train through all 6 stages sequentially, verifying warm start.

        For each transition S_i -> S_{i+1}:
        1. Record weights after S_i
        2. Transfer model to S_{i+1} env via set_env()
        3. Verify weights are IDENTICAL before any training
        4. Train briefly on S_{i+1}
        5. Verify weights have CHANGED (training happened)
        """
        from stable_baselines3 import PPO

        model = None
        prev_weights = None
        results = []

        for i, stage in enumerate(all_stages):
            stage_config = _build_stage_config(stage.config_overrides)
            train_env = _make_smoke_env(stage_config)

            if model is None:
                model = PPO(
                    "MlpPolicy",
                    train_env,
                    n_steps=256,
                    batch_size=64,
                    n_epochs=2,
                    seed=42,
                    verbose=0,
                )
            else:
                model.set_env(train_env)

                weights_before = _extract_policy_weights(model)
                np.testing.assert_array_equal(
                    weights_before,
                    prev_weights,
                    err_msg=(
                        f"Weights changed during transfer "
                        f"{all_stages[i-1].name} -> {stage.name}"
                    ),
                )

            # Verify model can predict in this env
            obs = train_env.reset()
            action, _ = model.predict(obs, deterministic=True)
            assert train_env.action_space.contains(action[0]), (
                f"Stage {stage.name}: predicted action not in action space"
            )

            # Train briefly
            weights_before_train = _extract_policy_weights(model)
            model.learn(total_timesteps=512, reset_num_timesteps=False)

            weights_after_train = _extract_policy_weights(model)
            weight_diff = np.abs(weights_after_train - weights_before_train).sum()
            assert weight_diff > 0, (
                f"Stage {stage.name}: weights unchanged after training"
            )

            prev_weights = weights_after_train.copy()
            results.append({"stage": stage.name, "weight_diff": float(weight_diff)})
            train_env.close()

        assert len(results) == 6, f"Only {len(results)}/6 stages ran"
        for r in results:
            print(f"  {r['stage']:30s}  weight_delta={r['weight_diff']:.4f}")

    def test_curriculum_runner_full_pipeline(self, all_stages, tmp_path):
        """Run the actual CurriculumRunner through all 6 stages.

        Uses pytest's tmp_path: with a fixed /tmp directory the runner
        picked up stale state from earlier runs and reported NaN rewards
        (non-hermetic test, found 2026-06-09).
        """
        from marlin.training.curriculum import CurriculumRunner

        base_config = load_config(SMOKE_BASE)
        runner = CurriculumRunner(
            base_config=base_config,
            stages=all_stages,
            seed=42,
            save_dir=str(tmp_path / "curriculum_transitions"),
            stop_on_failure=False,
        )
        results = runner.run()

        assert len(results) == 6
        for r in results:
            assert r.stage_name is not None
            assert r.timesteps_used == 512
            assert np.isfinite(r.mean_reward), (
                f"Stage {r.stage_name}: NaN reward"
            )
            print(
                f"  {r.stage_name:30s}  reward={r.mean_reward:8.2f}  "
                f"success={r.success_rate:.1%}  promoted={r.promoted}"
            )

    def test_mismatch_branch_from_s5(self, all_stages):
        """After S5 (full PE), branch to S7a (interp PE + mismatch).

        Verifies that an SSP mismatch stage can be appended and the
        model warm-starts correctly from the S5 checkpoint.
        """
        from stable_baselines3 import PPO

        from marlin.training.curriculum import create_ssp_mismatch_stage

        # Train through S1-S5 (first 5 stages)
        model = None
        for stage in all_stages[:5]:
            stage_config = _build_stage_config(stage.config_overrides)
            train_env = _make_smoke_env(stage_config)
            if model is None:
                model = PPO(
                    "MlpPolicy", train_env, n_steps=256, batch_size=64,
                    n_epochs=2, seed=42, verbose=0,
                )
            else:
                model.set_env(train_env)
            model.learn(total_timesteps=512, reset_num_timesteps=False)
            train_env.close()

        weights_after_s5 = _extract_policy_weights(model)

        # Branch to S7a (interp PE + mismatch), forced to spherical for CI
        s7a = create_ssp_mismatch_stage(propagation_mode="median", sigma_target=1.34)
        s7a.config_overrides["propagation"] = {"model": "spherical", "mode": "full"}
        s7a.config_overrides["ocean"] = {"type": "idealised"}

        s7a_config = _build_stage_config(s7a.config_overrides)
        s7a_env = _make_smoke_env(s7a_config)
        model.set_env(s7a_env)

        # Weights preserved
        weights_at_s7a = _extract_policy_weights(model)
        np.testing.assert_array_equal(weights_after_s5, weights_at_s7a)

        # Train on mismatch stage
        model.learn(total_timesteps=512, reset_num_timesteps=False)
        weights_after_s7a = _extract_policy_weights(model)
        assert np.abs(weights_after_s7a - weights_at_s7a).sum() > 0
        s7a_env.close()
