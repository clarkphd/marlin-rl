"""Statements the system paper makes about the released interface.

Each test pins one sentence of the paper to the code: what the policy can
observe, when an episode ends, what the Fisher information term measures,
and that the environment passes the Gymnasium checker in full.
"""

from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
import pytest

import marlin  # noqa: F401 — registers Marlin-v3
from marlin.config.loader import load_config
from marlin.config.schema import TerminationConfig
from marlin.env.state import EnvState
from marlin.env.termination import TerminationChecker

BASE = {
    "ocean": {
        "type": "idealised",
        "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 1000.0},
        "bathymetry": {"type": "flat", "depth_m": 800.0},
    },
    "source": {"position_m": [15000.0, 15000.0, 200.0], "frequency_hz": 100.0},
    "platform": {
        "position_m": [5000.0, 5000.0, 100.0],
        "movement": {
            "type": "discrete",
            "degrees_of_freedom": 3,
            "n_directions": 8,
            "dive_angles_deg": [-9.0, 0.0, 9.0],
        },
        "sensor": {"type": "threshold", "threshold_db": 10.0},
    },
    "propagation": {"model": "spherical", "mode": "full"},
    "noise": {"model": "constant", "level_db": 90.0},
    "observation": {"type": "flat", "components": {"history_steps": 2}},
    "reward": {"components": [{"type": "step_penalty", "params": {"value": -1.0}}]},
    "termination": {"battery": True, "out_of_bounds": False, "min_range_m": 500.0},
}


def _config(**overrides):
    cfg = copy.deepcopy(BASE)
    for key, value in overrides.items():
        cfg[key] = {**cfg[key], **value}
    return cfg


class TestSourceIsNeverObserved:
    """'The true source position is never observed.'"""

    @pytest.mark.parametrize("obs_type", ["flat", "dict", "image"])
    def test_observation_does_not_depend_on_source_position(self, obs_type):
        """With no signal received, moving the source cannot change the observation."""
        quiet = {"level_db": 400.0}  # SNR far below the 0 dB lower bound everywhere
        observations = []
        for source_xy in ([15000.0, 15000.0], [2000.0, 17000.0]):
            cfg = _config(noise=quiet, observation={"type": obs_type})
            cfg["source"]["position_m"] = [*source_xy, 200.0]
            env = gym.make("Marlin-v3", config=cfg)
            env.reset(seed=0)
            obs, *_ = env.step(0)
            observations.append(obs)
            env.close()
        a, b = observations
        if isinstance(a, dict):
            assert all(np.array_equal(a[k], b[k]) for k in a)
        else:
            assert np.array_equal(a, b)

    def test_image_third_channel_is_the_received_snr_history(self):
        env = gym.make("Marlin-v3", config=_config(observation={"type": "image"}))
        env.reset(seed=0)
        obs, _, _, _, info = env.step(0)
        assert info["snr"] > 0
        visited = np.argwhere(obs[2] > 0)
        assert len(visited) == 1
        assert tuple(visited[0]) == tuple(np.argwhere(obs[1] == 1.0)[0])
        assert obs[2].max() == pytest.approx(np.clip(info["snr"] / 30.0, 0, 1), abs=1e-6)
        env.close()

    def test_source_bearing_component_is_refused(self):
        with pytest.raises(ValueError, match="never observed"):
            load_config(_config(observation={"components": {"source_bearing": True}}))

    def test_stored_configs_with_source_bearing_false_still_load(self):
        cfg = load_config(_config(observation={"components": {"source_bearing": False}}))
        assert not hasattr(cfg.observation.components, "source_bearing")

    def test_sine_cosine_heading_encoding_is_available(self):
        angle = gym.make("Marlin-v3", config=_config())
        pair = gym.make("Marlin-v3", config=_config(observation={"heading_encoding": "sincos"}))
        assert pair.observation_space.shape[0] == angle.observation_space.shape[0] + 1
        obs, _ = pair.reset(seed=0)
        sin, cos = 2.0 * obs[3:5] - 1.0
        assert sin**2 + cos**2 == pytest.approx(1.0, abs=1e-5)
        angle.close()
        pair.close()


def _state(z: float, seabed_depth: float | None) -> EnvState:
    return EnvState(
        platform_position=np.array([5000.0, 5000.0, z]),
        platform_orientation=np.array([1.0, 0.0, 0.0]),
        platform_velocity=1.0,
        battery_hours=10.0,
        info_history=[],
        source_position=np.array([15000.0, 15000.0, 200.0]),
        x_size=20000.0,
        y_size=20000.0,
        z_size=1000.0,
        seabed_depth=seabed_depth,
        range_to_source=14000.0,
    )


class TestTerminationTable:
    """Table 'Termination conditions': surface and seabed endings."""

    limits = TerminationConfig(out_of_bounds=True, min_range_m=500.0)

    def test_seabed_collision_uses_the_local_water_depth(self):
        checker = TerminationChecker(self.limits, depth_limits=True)
        # 800 m of water in a 1000 m domain: contact is at 800 m, not 1000 m.
        assert checker.check(_state(799.0, 800.0))["reason"] == ""
        assert checker.check(_state(800.0, 800.0))["reason"] == "hit_seafloor"

    def test_surface_breach(self):
        checker = TerminationChecker(self.limits, depth_limits=True)
        assert checker.check(_state(0.0, 800.0))["reason"] == "hit_surface"

    def test_surface_and_seabed_apply_only_with_three_degrees_of_freedom(self):
        checker = TerminationChecker(self.limits, depth_limits=False)
        assert not checker.check(_state(0.0, 800.0))["terminated"]
        assert not checker.check(_state(800.0, 800.0))["terminated"]

    def test_limits_off_holds_the_platform_instead(self):
        checker = TerminationChecker(TerminationConfig(out_of_bounds=False), depth_limits=True)
        assert not checker.check(_state(800.0, 800.0))["terminated"]

    def test_env_ends_the_episode_on_the_seabed(self):
        """Diving from 780 m in 800 m of water reaches the seabed, well above z_size."""
        cfg = _config(termination={"out_of_bounds": True})
        cfg["platform"]["position_m"] = [5000.0, 5000.0, 780.0]
        cfg["time_step_s"] = 500.0
        env = gym.make("Marlin-v3", config=cfg)
        env.reset(seed=0)
        dive = max(
            range(env.action_space.n),
            key=lambda a: env.unwrapped.platform.movement.action_to_motion(a)[2],
        )
        _, _, terminated, _, info = env.step(dive)
        assert terminated and info["reason"] == "hit_seafloor"
        assert env.unwrapped.platform.position[2] == pytest.approx(800.0)
        env.close()

    def test_planar_platform_at_the_surface_keeps_going(self):
        cfg = _config(termination={"out_of_bounds": True})
        cfg["platform"]["position_m"] = [5000.0, 5000.0, 0.0]
        cfg["platform"]["movement"] = {
            "type": "discrete",
            "degrees_of_freedom": 2,
            "n_directions": 8,
        }
        env = gym.make("Marlin-v3", config=cfg)
        env.reset(seed=0)
        _, _, terminated, _, _ = env.step(0)
        assert not terminated
        env.close()


class TestFisherInformationTerm:
    """Supplement: 'a Fisher information term' is a built-in reward component."""

    reward = {"components": [{"type": "fisher_information", "params": {"scale": 1.0}}]}

    def test_matches_the_analytic_gradient_of_spherical_spreading(self):
        env = gym.make("Marlin-v3", config=_config(reward=self.reward))
        env.reset(seed=0)
        _, reward, _, _, info = env.step(0)
        assert info["snr"] >= 10.0
        r = info["range_to_source"]
        # PL = 20 log10(r): |grad PL| = 20 / (ln 10 · r) dB/m; sigma = 5 dB.
        expected = (20.0 / (np.log(10.0) * r)) ** 2 / 25.0
        assert info["fisher_information"] == pytest.approx(expected, rel=1e-3)
        assert reward == pytest.approx(np.log10(expected + 1e-8), rel=1e-3)
        assert reward != 0.0
        env.close()

    def test_zero_below_the_detector_threshold(self):
        env = gym.make("Marlin-v3", config=_config(reward=self.reward, noise={"level_db": 150.0}))
        env.reset(seed=0)
        _, reward, _, _, info = env.step(0)
        assert info["snr"] < 10.0
        assert info["fisher_information"] == 0.0 and reward == 0.0
        env.close()

    def test_not_computed_unless_the_reward_uses_it(self):
        env = gym.make("Marlin-v3", config=_config())
        env.reset(seed=0)
        _, _, _, _, info = env.step(0)
        assert "fisher_information" not in info
        env.close()

    def test_legacy_fisher_reward_receives_it(self):
        env = gym.make("Marlin-v3", config=_config(reward={"type": "fisher", "components": []}))
        env.reset(seed=0)
        _, _, _, _, info = env.step(0)
        assert info["fisher_information"] > 0
        assert info["reward_components"]["fisher_information"] != 0.0
        env.close()


class TestGymnasiumChecker:
    """'The released package passes the Gymnasium API compliance checker.'"""

    @pytest.mark.parametrize("obs_type", ["flat", "dict", "image"])
    def test_full_checker_including_render(self, obs_type):
        from gymnasium.utils.env_checker import check_env

        env = gym.make(
            "Marlin-v3", config=_config(observation={"type": obs_type}), render_mode="rgb_array"
        ).unwrapped
        try:
            check_env(env)
        finally:
            env.close()

    def test_render_returns_a_frame_only_in_rgb_array_mode(self):
        rgb = gym.make("Marlin-v3", config=_config(), render_mode="rgb_array")
        rgb.reset(seed=0)
        assert rgb.render().ndim == 3
        rgb.close()
        none = gym.make("Marlin-v3", config=_config()).unwrapped
        none.reset(seed=0)
        assert none.render() is None
        none.close()
