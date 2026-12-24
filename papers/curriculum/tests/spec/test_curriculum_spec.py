"""Conformance tests for openspec/specs/curriculum-training/spec.md."""

from __future__ import annotations

import csv
import json
import math
from copy import deepcopy

import numpy as np
import pytest

import marlin  # noqa: F401 — registers Marlin-v3
from marlin.config.loader import _deep_merge, load_config
from marlin.ocean.mismatch import MismatchOcean, blend_profile
from marlin.ocean.ssp_sampler import SSPMismatchSampler
from marlin.training import curriculum as curriculum_mod
from marlin.training.curriculum import (
    CurriculumRunner,
    CurriculumStage,
    _PromotionEvalCallback,
    evaluate_success_rate,
    wilson_lower_bound,
)

# Small, fast base config: 2-DOF, tiny domain, short battery.
CURR_BASE = {
    "ocean": {
        "type": "idealised",
        "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 500.0},
    },
    "source": {
        "position_m": [15000.0, 15000.0, 250.0],
        "frequency_hz": 100.0,
        "source_level_db": 190.0,
    },
    "platform": {
        "position_m": [2000.0, 2000.0, 100.0],
        "velocity_ms": 1.0,
        "battery_hours": 12.0,
        "movement": {"type": "discrete", "degrees_of_freedom": 2, "n_directions": 8},
        "sensor": {"type": "threshold", "threshold_db": 10.0},
    },
    "propagation": {"model": "spherical", "mode": "full"},
    "noise": {"model": "constant", "level_db": 90.0},
    "observation": {"type": "flat", "components": {"snr": True, "history_steps": 2}},
    "reward": {
        "type": "detect_with_terminal_bonus",
        "detection_reward": 1.0,
        "terminal_bonus": 100.0,
    },
    "termination": {"battery": True, "out_of_bounds": False, "min_range_m": 1500.0},
    "time_step_s": 500.0,
}


def _tiny_stage(name: str, overrides: dict, **kwargs) -> CurriculumStage:
    defaults = dict(
        config_overrides=overrides,
        success_threshold=0.0,
        min_timesteps=0,
        max_timesteps=512,
        eval_episodes=2,
        eval_freq=256,
        n_envs=1,
        checkpoint_freq=0,
    )
    defaults.update(kwargs)
    return CurriculumStage(name=name, **defaults)


def _make_callback(stage: CurriculumStage, **kwargs) -> _PromotionEvalCallback:
    cb = _PromotionEvalCallback(eval_env=None, stage=stage, **kwargs)
    cb.model = object()  # evaluate_success_rate is monkeypatched in unit tests
    cb.num_timesteps = 0
    return cb


class TestStageOverridesMerge:
    """Requirement: Stage overrides merge into the base configuration"""

    def test_nested_override_preserves_siblings(self):
        merged = _deep_merge(
            deepcopy(CURR_BASE), {"platform": {"position_m": "random"}}
        )
        cfg = load_config(merged)
        assert cfg.platform.position_m == "random"
        assert cfg.platform.velocity_ms == CURR_BASE["platform"]["velocity_ms"]
        assert cfg.platform.battery_hours == CURR_BASE["platform"]["battery_hours"]

    def test_unknown_keys_rejected(self):
        import pydantic

        merged = _deep_merge(deepcopy(CURR_BASE), {"platform": {"warp_drive": 1}})
        with pytest.raises(pydantic.ValidationError):
            load_config(merged)


@pytest.mark.slow
class TestWarmStart:
    """Requirement: Warm-start preserves policy weights across stage promotions

    (Canonical integration test: tests/test_env.py::TestStageTransitions.)
    """

    def test_weights_identical_across_boundary(self, tmp_path, monkeypatch):
        from stable_baselines3 import PPO

        # Disable learning so saved stage models expose the transition only.
        monkeypatch.setattr(
            PPO, "learn", lambda self, *a, **k: self, raising=True
        )
        base = load_config(deepcopy(CURR_BASE))
        stages = [
            _tiny_stage("T1", {}, eval_freq=0),
            _tiny_stage("T2", {"platform": {"position_m": "random"}}, eval_freq=0),
        ]
        runner = CurriculumRunner(
            base_config=base,
            stages=stages,
            seed=7,
            save_dir=str(tmp_path),
            stop_on_failure=False,
        )
        runner.run()

        m1 = PPO.load(str(tmp_path / "stage_0_T1" / "model.zip"), device="cpu")
        m2 = PPO.load(str(tmp_path / "stage_1_T2" / "model.zip"), device="cpu")
        w1 = np.concatenate(
            [p.detach().cpu().numpy().ravel() for p in m1.policy.parameters()]
        )
        w2 = np.concatenate(
            [p.detach().cpu().numpy().ravel() for p in m2.policy.parameters()]
        )
        np.testing.assert_array_equal(w1, w2)


class TestPromotionGate:
    """Requirement: Promotion requires both success rate and minimum mean reward"""

    def test_high_success_low_reward_does_not_promote(self, monkeypatch):
        stage = CurriculumStage(
            name="g", success_threshold=0.5, min_reward=200.0, eval_episodes=50
        )
        cb = _make_callback(stage)
        monkeypatch.setattr(
            curriculum_mod, "evaluate_success_rate", lambda *a, **k: (1.0, 50.0)
        )
        cb.run_evaluation(0)
        assert not cb.promoted

    def test_both_criteria_met_promotes(self, monkeypatch):
        stage = CurriculumStage(
            name="g", success_threshold=0.5, min_reward=200.0, eval_episodes=50
        )
        cb = _make_callback(stage)
        monkeypatch.setattr(
            curriculum_mod, "evaluate_success_rate", lambda *a, **k: (0.6, 250.0)
        )
        cb.run_evaluation(0)
        assert cb.promoted


class TestWilsonPromotionRule:
    """Requirement: Optional Wilson lower-bound promotion rule"""

    def test_wilson_values(self):
        assert wilson_lower_bound(36, 50) == pytest.approx(0.583, abs=0.005)
        assert wilson_lower_bound(45, 50) == pytest.approx(0.786, abs=0.005)

    def test_lucky_sample_does_not_promote_under_lcb95(self, monkeypatch):
        stage = CurriculumStage(
            name="w",
            success_threshold=0.7,
            promotion_rule="lcb95",
            eval_episodes=50,
        )
        cb = _make_callback(stage)
        monkeypatch.setattr(
            curriculum_mod, "evaluate_success_rate", lambda *a, **k: (36 / 50, 500.0)
        )
        cb.run_evaluation(0)
        assert not cb.promoted

    def test_confident_pass_promotes_under_lcb95(self, monkeypatch):
        stage = CurriculumStage(
            name="w",
            success_threshold=0.7,
            promotion_rule="lcb95",
            eval_episodes=50,
        )
        cb = _make_callback(stage)
        monkeypatch.setattr(
            curriculum_mod, "evaluate_success_rate", lambda *a, **k: (45 / 50, 500.0)
        )
        cb.run_evaluation(0)
        assert cb.promoted

    def test_mean_rule_remains_default(self):
        assert CurriculumStage(name="d").promotion_rule == "mean"


class TestConsecutiveEvaluations:
    """Requirement: Promotion may require consecutive passing evaluations"""

    def test_pass_fail_pass_does_not_promote(self, monkeypatch):
        stage = CurriculumStage(
            name="c", success_threshold=0.7, required_consecutive=2, eval_episodes=10
        )
        cb = _make_callback(stage)
        outcomes = iter([(0.8, 0.0), (0.2, 0.0), (0.8, 0.0)])
        monkeypatch.setattr(
            curriculum_mod,
            "evaluate_success_rate",
            lambda *a, **k: next(outcomes),
        )
        for _ in range(3):
            cb.run_evaluation(0)
        assert not cb.promoted
        assert cb.consecutive_passes == 1

    def test_two_consecutive_passes_promote(self, monkeypatch):
        stage = CurriculumStage(
            name="c", success_threshold=0.7, required_consecutive=2, eval_episodes=10
        )
        cb = _make_callback(stage)
        monkeypatch.setattr(
            curriculum_mod, "evaluate_success_rate", lambda *a, **k: (0.8, 0.0)
        )
        cb.run_evaluation(0)
        assert not cb.promoted
        cb.run_evaluation(0)
        assert cb.promoted


class TestEvaluationCadence:
    """Requirement: Evaluation cadence is robust to vectorised stepping"""

    def test_counter_never_lands_on_boundary(self, monkeypatch):
        stage = CurriculumStage(
            name="cad",
            success_threshold=1.1,  # never promote
            min_timesteps=0,
            eval_freq=1000,
            eval_episodes=1,
        )
        cb = _make_callback(stage)
        calls = []
        monkeypatch.setattr(
            curriculum_mod,
            "evaluate_success_rate",
            lambda *a, **k: (calls.append(1) or 0.0, 0.0),
        )
        # advance in increments of 7: 7, 14, ..., never exactly 1000
        while cb.num_timesteps < 1005:
            cb.num_timesteps += 7
            cb._on_step()
        assert len(calls) == 1
        assert cb._next_eval == 2000
        while cb.num_timesteps < 2003:
            cb.num_timesteps += 7
            cb._on_step()
        assert len(calls) == 2


@pytest.mark.slow
class TestSeededEvaluation:
    """Requirement: Evaluation episodes are reproducible from the experiment seed"""

    def test_same_seed_same_episodes(self):
        import gymnasium as gym
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv

        cfg = load_config(
            _deep_merge(deepcopy(CURR_BASE), {"platform": {"position_m": "random"}})
        )

        def _make():
            return Monitor(gym.make("Marlin-v3", config=cfg, render_mode=None))

        env = DummyVecEnv([_make])
        model = PPO("MlpPolicy", env, n_steps=32, batch_size=32, seed=0, device="cpu")
        r1 = evaluate_success_rate(model, env, n_episodes=3, seed=123)
        r2 = evaluate_success_rate(model, env, n_episodes=3, seed=123)
        assert r1 == r2
        env.close()


@pytest.mark.slow
class TestRunnerArtifacts:
    """Covers the runner-level requirements with one tiny two-stage run."""

    @pytest.fixture(scope="class")
    def tiny_run(self, tmp_path_factory):
        save_dir = tmp_path_factory.mktemp("tiny_curriculum")
        base = load_config(deepcopy(CURR_BASE))
        t2_overrides = {"platform": {"position_m": "random"}}
        stages = [
            _tiny_stage("T1", {}),
            _tiny_stage("T2", t2_overrides),
        ]
        runner = CurriculumRunner(
            base_config=base,
            stages=stages,
            seed=11,
            save_dir=str(save_dir),
            stop_on_failure=False,
            target_overrides=deepcopy(t2_overrides),
            target_eval_episodes=2,
            consolidate_to_total=1536,
            retention=True,
        )
        results = runner.run()
        return save_dir, runner, results

    def test_target_task_tracked(self, tiny_run):
        """Requirement: Target-task performance is tracked at every evaluation"""
        save_dir, _, _ = tiny_run
        history = save_dir / "stage_0_T1" / "eval_history.csv"
        assert history.exists()
        with open(history, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert rows, "no evaluation rows recorded"
        # Stage T1 differs from the target task: target columns populated.
        assert all(r["target_success_rate"] != "" for r in rows)

    def test_eval_history_artifacts(self, tiny_run):
        """Requirement: Stage evaluation history is persisted as structured artifacts"""
        save_dir, _, _ = tiny_run
        history = save_dir / "stage_0_T1" / "eval_history.csv"
        with open(history, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for col in (
            "global_step",
            "stage_step",
            "success_rate",
            "wilson_lcb95",
            "mean_reward",
            "consecutive_passes",
            "promoted",
        ):
            assert col in rows[0]
        state = json.loads(
            (save_dir / "stage_0_T1" / "stage_state.json").read_text()
        )
        assert state["completed"] is True
        assert "promoted" in state and "timesteps_used" in state

    def test_retention_recorded(self, tiny_run):
        """Requirement: Retention on earlier stages is recorded at stage completion"""
        save_dir, _, _ = tiny_run
        retention = json.loads(
            (save_dir / "stage_1_T2" / "retention.json").read_text()
        )
        assert "T1" in retention
        assert "success_rate" in retention["T1"]

    def test_consolidation_reaches_budget(self, tiny_run):
        """Requirement: Consolidation trains to the cumulative budget without early stopping"""
        save_dir, runner, _ = tiny_run
        assert int(runner._model.num_timesteps) >= 1536
        assert (save_dir / "stage_2_consolidation" / "model.zip").exists()

    def test_completed_stages_skipped_on_resume(self, tiny_run, monkeypatch):
        """Requirement: Completed stages are skipped on resume"""
        from stable_baselines3 import PPO

        save_dir, _, _ = tiny_run

        def _poisoned_learn(self, *a, **k):  # pragma: no cover - must not run
            raise AssertionError("learn() called on a completed stage")

        monkeypatch.setattr(PPO, "learn", _poisoned_learn, raising=True)
        base = load_config(deepcopy(CURR_BASE))
        stages = [
            _tiny_stage("T1", {}),
            _tiny_stage("T2", {"platform": {"position_m": "random"}}),
        ]
        runner = CurriculumRunner(
            base_config=base,
            stages=stages,
            seed=11,
            save_dir=str(save_dir),
            stop_on_failure=False,
            consolidate_to_total=1536,
        )
        results = runner.run()  # must not raise: every stage skipped
        assert all(r.promoted for r in results[:2])
        assert all(math.isnan(r.success_rate) for r in results[:2])


class TestMismatchSeverityScaling:
    """Requirement: Mismatch severity scales sound-speed deviations linearly"""

    def test_endpoints(self):
        rng = np.random.default_rng(0)
        median = 1500.0 + rng.normal(0, 5, size=32)
        sample = median + rng.normal(0, 2, size=32)
        np.testing.assert_allclose(blend_profile(median, sample, 0.0), median)
        np.testing.assert_allclose(blend_profile(median, sample, 1.0), sample)

    def test_pool_spread_scales_linearly(self):
        rng = np.random.default_rng(1)
        median = 1500.0 + rng.normal(0, 5, size=32)
        pool = median[np.newaxis, :] + rng.normal(0, 1.34, size=(200, 32))
        sigma = float(np.std(pool - median[np.newaxis, :]))
        blended = np.stack([blend_profile(median, p, 0.5) for p in pool])
        sigma_half = float(np.std(blended - median[np.newaxis, :]))
        assert sigma_half == pytest.approx(sigma / 2.0, rel=1e-12)


class TestMismatchFieldUniform:
    """Requirement: Mismatch field is the blended profile everywhere"""

    @staticmethod
    def _build(tmp_path, monkeypatch, scale: float) -> tuple[MismatchOcean, SSPMismatchSampler]:
        from marlin.config.schema import OceanConfig
        from marlin.ocean import real as real_mod

        rng = np.random.default_rng(3)
        depths = np.linspace(0.0, 500.0, 26)
        profiles = 1500.0 + rng.normal(0.0, 1.5, size=(40, depths.size))
        sampler = SSPMismatchSampler()
        sampler._cache.build_from_array(depths=depths, profiles=profiles)
        cache = sampler.save(tmp_path / "pool.npz")

        def fake_real_init(self, config):  # a 4x4 real ocean with a VARYING snapshot field
            self._field_version = 0
            self.x_vals = np.linspace(0.0, 3000.0, 4)
            self.y_vals = np.linspace(0.0, 3000.0, 4)
            self.z_vals = depths.copy()
            snapshot = 1500.0 + rng.normal(0.0, 5.0, size=(4, 4, depths.size))
            self.sound_speeds = snapshot
            self._bathy_2d = np.full((4, 4), 480.0)
            self._density = np.full((4, 4), 1.5)
            self._ssr = np.full((4, 4), 0.98)
            self._attenuation = np.full((4, 4), 0.5)
            self._build_interpolators()

        monkeypatch.setattr(real_mod.RealOcean, "__init__", fake_real_init)
        cfg = OceanConfig(
            type="mismatch",
            ssp_mismatch={"enabled": True, "profile_cache": str(cache), "mismatch_scale": scale},
        )
        return MismatchOcean(cfg), sampler

    def test_construction_and_lambda_zero_give_median_everywhere(self, tmp_path, monkeypatch):
        ocean, sampler = self._build(tmp_path, monkeypatch, 0.0)
        median = sampler.median_profile
        expected = np.broadcast_to(median, ocean.sound_speeds.shape)
        np.testing.assert_array_equal(ocean.sound_speeds, expected)
        ocean.resample_ssp(seed=5)
        np.testing.assert_array_equal(ocean.sound_speeds, expected)
        # The slice fast path serves the same profile at every range point.
        sl = ocean.get_slice((100.0, 100.0), (2900.0, 2900.0), resolution=100.0)
        np.testing.assert_array_equal(
            sl.sound_speeds, np.broadcast_to(median, sl.sound_speeds.shape)
        )

    def test_construction_needs_no_hydrography_service_when_a_pool_is_cached(
        self, tmp_path, monkeypatch
    ):
        import sys

        from marlin.config.schema import OceanConfig

        rng = np.random.default_rng(4)
        depths = np.linspace(0.0, 500.0, 26)
        profiles = 1500.0 + rng.normal(0.0, 1.5, size=(30, depths.size))
        sampler = SSPMismatchSampler()
        sampler._cache.build_from_array(depths=depths, profiles=profiles)
        cache = sampler.save(tmp_path / "pool.npz")
        # No Copernicus: importing the client must fail, and no cache dir exists.
        monkeypatch.setitem(sys.modules, "copernicusmarine", None)
        monkeypatch.setenv("MARLIN_CACHE_DIR", str(tmp_path / "empty_cache"))
        cfg = OceanConfig(
            type="mismatch",
            region={"lat_min": 0.0, "lat_max": 0.05, "lon_min": -10.0, "lon_max": -9.95},
            domain={"x_km": 5.0, "y_km": 5.0, "z_m": 500.0},
            resolution={"horizontal_m": 1000.0, "vertical_m": 20.0},
            bathymetry={"type": "flat", "depth_m": 480.0},
            sediment={"type": "uniform"},
            ssp_mismatch={"enabled": True, "profile_cache": str(cache), "mismatch_scale": 0.0},
        )
        ocean = MismatchOcean(cfg)
        np.testing.assert_array_equal(ocean.z_vals, depths)
        np.testing.assert_array_equal(
            ocean.sound_speeds, np.broadcast_to(sampler.median_profile, ocean.sound_speeds.shape)
        )

    def test_lambda_one_gives_the_drawn_sample_everywhere(self, tmp_path, monkeypatch):
        ocean, sampler = self._build(tmp_path, monkeypatch, 1.0)
        ocean.resample_ssp(seed=9)
        drawn = sampler.sample(np.random.default_rng(9))
        np.testing.assert_array_equal(
            ocean.sound_speeds, np.broadcast_to(drawn, ocean.sound_speeds.shape)
        )


class TestMismatchResampleDeterminism:
    """Requirement: Mismatch profile draws are reproducible from the reset seed"""

    @staticmethod
    def _bare_mismatch_ocean() -> MismatchOcean:
        rng = np.random.default_rng(2)
        depths = np.linspace(0.0, 500.0, 26)
        profiles = 1500.0 + rng.normal(0.0, 1.5, size=(50, depths.size))
        sampler = SSPMismatchSampler()
        sampler._cache.build_from_array(depths=depths, profiles=profiles)

        ocean = MismatchOcean.__new__(MismatchOcean)
        ocean._sampler = sampler
        ocean._median_profile = sampler.median_profile
        ocean._baseline_ss = np.tile(
            sampler.median_profile, (4, 4, 1)
        )  # (Nx, Ny, Nz)
        ocean._mismatch_scale = 1.0
        ocean._rng = np.random.default_rng()
        ocean.sound_speeds = ocean._baseline_ss.copy()
        # Neutralise the field-rebuild hooks (no interpolators in this
        # bare object); resample_ssp's sampling/scaling path is the SUT.
        ocean._build_interpolators = lambda: None
        ocean.bump_field_version = lambda: None
        return ocean

    def test_same_reset_seed_same_profile(self):
        ocean = self._bare_mismatch_ocean()
        ocean.resample_ssp(seed=123)
        f1 = ocean.sound_speeds.copy()
        ocean.resample_ssp(seed=123)
        np.testing.assert_array_equal(f1, ocean.sound_speeds)

    def test_unseeded_resets_continue_generator(self):
        ocean = self._bare_mismatch_ocean()
        ocean.resample_ssp(seed=123)
        state_a = json.dumps(ocean._rng.bit_generator.state)
        ocean.resample_ssp()  # unseeded: must advance, not re-randomise
        state_b = json.dumps(ocean._rng.bit_generator.state)
        assert state_a != state_b
        # Determinism of the continued stream: seed, draw unseeded, repeat.
        ocean.resample_ssp(seed=7)
        ocean.resample_ssp()
        f1 = ocean.sound_speeds.copy()
        ocean.resample_ssp(seed=7)
        ocean.resample_ssp()
        np.testing.assert_array_equal(f1, ocean.sound_speeds)
