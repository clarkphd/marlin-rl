"""Every configuration option builds a working environment and does what it says.

The cases are the entries of ``examples/options_tour.py``, so the tour a user
runs is the matrix tested here: each option is built, checked against the
Gymnasium interface and stepped. ``test_tour_covers_every_option_value`` fails
when an option value is added to the library without a case in the tour. The
remaining tests state what the options that change the interface must do, and
that contradictory combinations are refused rather than silently replaced.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pydantic import ValidationError

from marlin import registry
from marlin.config import MarlinConfig
from marlin.config.enums import (
    BathymetryType,
    MovementType,
    ObsType,
    PropagationMode,
    SourceType,
    SSPType,
)
from marlin.config.schema import MovementConfig
from marlin.entities.movement import create_movement
from marlin.env.marlin_env import MarlinEnv

ROOT = Path(__file__).resolve().parents[1]


def _load_tour():
    path = ROOT / "examples" / "options_tour.py"
    spec = importlib.util.spec_from_file_location("options_tour", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOUR = _load_tour()
CASES = [(group, label) for group, options in TOUR.OPTIONS.items() for label in options]


def _env(group: str, label: str) -> MarlinEnv:
    return MarlinEnv(TOUR.configuration(group, label))


def _config(**override) -> MarlinConfig:
    base = TOUR.load_config(TOUR.BASE_CONFIG).model_dump(mode="json")
    return MarlinConfig.model_validate(TOUR.merged(base, override))


# --------------------------------------------------------------------------- the matrix


@pytest.mark.filterwarnings("ignore")  # check_env advises on space bounds; it is not a failure
@pytest.mark.parametrize(("group", "label"), CASES, ids=[f"{g}: {lab}" for g, lab in CASES])
def test_option_builds_a_valid_environment(group, label):
    env = _env(group, label)
    try:
        check_env(env, skip_render_check=True)
        observation, _ = env.reset(seed=0)
        assert env.observation_space.contains(observation)
        for _ in range(3):
            observation, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            assert env.observation_space.contains(observation)
            assert np.isfinite(reward)
            if terminated or truncated:
                break
    finally:
        env.close()


# Values the tour leaves out because they read data or need hardware, and where
# each is exercised instead.
NOT_IN_TOUR = {
    # A GEBCO seabed belongs to a real-data ocean: tests/test_real_ocean_geometry.py.
    "ocean.bathymetry.type": {"gebco"},
    # GPU solver: tests marked ``gpu``. Reference-code adapter: tests/test_uacpy_adapter.py.
    "propagation.model": {"cupyram", "uacpy"},
}


def _values_in_tour() -> dict[str, set[str]]:
    seen: dict[str, set[str]] = {
        name: set()
        for name in (
            "platform.movement.type",
            "observation.type",
            "source.type",
            "ocean.sound_speed.type",
            "ocean.bathymetry.type",
            "propagation.model",
            "propagation.mode",
            "platform.sensor.type",
            "noise.model",
            "reward.type",
            "reward.components",
        )
    }
    for group, label in CASES:
        cfg = TOUR.configuration(group, label)
        seen["platform.movement.type"].add(str(cfg.platform.movement.type))
        seen["observation.type"].add(str(cfg.observation.type))
        seen["source.type"].add(str(cfg.source.type))
        seen["ocean.sound_speed.type"].add(str(cfg.ocean.sound_speed.type))
        seen["ocean.bathymetry.type"].add(str(cfg.ocean.bathymetry.type))
        seen["propagation.model"].add(str(cfg.propagation.model))
        seen["propagation.mode"].add(str(cfg.propagation.mode))
        seen["platform.sensor.type"].add(str(cfg.platform.sensor.type))
        seen["noise.model"].add(str(cfg.noise.model))
        if cfg.reward.components:
            seen["reward.components"].update(spec.type for spec in cfg.reward.components)
        else:
            seen["reward.type"].add(str(cfg.reward.type))
    return seen


def test_tour_covers_every_option_value():
    available = {
        "platform.movement.type": {str(v) for v in MovementType},
        "observation.type": {str(v) for v in ObsType},
        "source.type": {str(v) for v in SourceType},
        "ocean.sound_speed.type": {str(v) for v in SSPType},
        "ocean.bathymetry.type": {str(v) for v in BathymetryType},
        "propagation.model": set(registry.PROPAGATION_MODELS.names()),
        "propagation.mode": {str(v) for v in PropagationMode},
        "platform.sensor.type": set(registry.DETECTION_MODELS.names()),
        "noise.model": set(registry.NOISE_MODELS.names()),
        "reward.type": set(registry.REWARD_FUNCTIONS.names()),
        "reward.components": set(registry.REWARD_COMPONENTS.names()),
    }
    seen = _values_in_tour()
    for option, values in available.items():
        missing = values - seen[option] - NOT_IN_TOUR.get(option, set())
        assert not missing, f"{option}: no case in examples/options_tour.py for {sorted(missing)}"


def test_tour_prints_a_row_per_option(capsys):
    TOUR.main(["movement"])
    printed = capsys.readouterr().out
    for label in TOUR.OPTIONS["movement"]:
        assert label in printed


# --------------------------------------------------------------------------- action spaces


@pytest.mark.parametrize(
    ("label", "n_actions"),
    [
        ("discrete, 8 turns", 8),
        ("discrete, 16 turns", 16),
        ("discrete, turn and pitch (3 degrees of freedom)", 112),
    ],
)
def test_discrete_action_spaces(label, n_actions):
    env = _env("movement", label)
    try:
        assert isinstance(env.action_space, gym.spaces.Discrete)
        assert env.action_space.n == n_actions
    finally:
        env.close()


def test_continuous_action_is_one_turn_angle():
    env = _env("movement", "continuous turn")
    try:
        space = env.action_space
        assert isinstance(space, gym.spaces.Box) and space.shape == (1,)
        assert space.low[0] == 0.0 and space.high[0] == pytest.approx(2 * np.pi)

        env.reset(seed=0)
        start = np.array(env.platform.position, dtype=float)
        env.step(np.array([np.pi / 2], dtype=np.float32))
        moved = np.array(env.platform.position, dtype=float) - start
        assert np.linalg.norm(moved[:2]) == pytest.approx(
            env.cfg.platform.velocity_ms * env.cfg.time_step_s
        )
        assert moved[2] == 0.0  # the turn is in the horizontal plane
    finally:
        env.close()


def test_pitch_changes_depth_only_with_three_degrees_of_freedom():
    planar = _env("movement", "discrete, 16 turns")
    volumetric = _env("movement", "discrete, turn and pitch (3 degrees of freedom)")
    try:
        for env, expect_depth_change in ((planar, False), (volumetric, True)):
            env.reset(seed=0)
            depth = env.platform.position[2]
            changed = False
            for action in range(env.action_space.n):
                env.reset(seed=0)
                env.step(action)
                changed = changed or bool(env.platform.position[2] != depth)
            assert changed is expect_depth_change
    finally:
        planar.close()
        volumetric.close()


# --------------------------------------------------------------------------- observations


def test_observation_types():
    labels = ("flat vector", "dictionary", "image")
    flat, as_dict, image = (_env("observation", label) for label in labels)
    try:
        assert isinstance(flat.observation_space, gym.spaces.Box)
        assert len(flat.observation_space.shape) == 1
        assert isinstance(as_dict.observation_space, gym.spaces.Dict)
        assert isinstance(image.observation_space, gym.spaces.Box)
        assert len(image.observation_space.shape) == 3
    finally:
        for env in (flat, as_dict, image):
            env.close()


def test_sine_cosine_heading_adds_one_component():
    angle = _env("observation", "flat vector")
    sincos = _env("observation", "heading as sine and cosine")
    try:
        assert sincos.observation_space.shape[0] == angle.observation_space.shape[0] + 1
    finally:
        angle.close()
        sincos.close()


def test_optional_components_lengthen_the_observation():
    base = _env("observation", "flat vector")
    more = _env("observation", "with seabed, sound-speed profile and signal-to-noise ratio")
    history = _env("observation", "four-step history")
    try:
        assert more.observation_space.shape[0] > base.observation_space.shape[0]
        assert history.observation_space.shape[0] > base.observation_space.shape[0]
    finally:
        for env in (base, more, history):
            env.close()


# --------------------------------------------------------------------------- source


def _source_track(label: str, steps: int = 4) -> np.ndarray:
    env = _env("source", label)
    try:
        env.reset(seed=0)
        track = [np.array(env.source.position, dtype=float)]
        for _ in range(steps):
            env.step(0)
            track.append(np.array(env.source.position, dtype=float))
        return np.array(track)
    finally:
        env.close()


def test_stationary_source_stays_put():
    track = _source_track("fixed position")
    np.testing.assert_array_equal(track, np.tile(track[0], (len(track), 1)))


def test_moving_source_travels_at_its_speed_in_the_horizontal():
    track = _source_track("moving at 2 m/s")
    cfg = TOUR.configuration("source", "moving at 2 m/s")
    per_step = np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1)
    np.testing.assert_allclose(per_step, cfg.source.velocity_ms * cfg.time_step_s)
    np.testing.assert_array_equal(track[:, 2], track[0, 2])


def test_random_source_position_follows_the_seed():
    env = _env("source", "new position each episode")
    try:
        positions = []
        for seed in (0, 0, 1):
            env.reset(seed=seed)
            positions.append(np.array(env.source.position, dtype=float))
        np.testing.assert_array_equal(positions[0], positions[1])
        assert not np.array_equal(positions[0], positions[2])
    finally:
        env.close()


# --------------------------------------------------------------------------- refused combinations


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"source": {"type": "stationary", "velocity_ms": 2.0}}, "stationary"),
        ({"source": {"type": "random_walk"}}, "needs a positive source.velocity_ms"),
        ({"source": {"type": "random_walk", "velocity_ms": -1.0}}, "velocity_ms"),
        ({"source": {"type": "waypoint"}}, "source.type"),
        (
            {"platform": {"movement": {"type": "continuous", "degrees_of_freedom": 3}}},
            "2 degrees of freedom",
        ),
        ({"ocean": {"bathymetry": {"type": "gebco"}}}, "needs ocean.type"),
        ({"ocean": {"sound_speed": {"type": "custom"}}}, "sound_speed.type"),
        ({"observation": {"type": "pixels"}}, "observation.type"),
        ({"propagation": {"mode": "sometimes"}}, "propagation.mode"),
    ],
    ids=lambda value: None if isinstance(value, dict) else value,
)
def test_contradictory_or_unknown_options_are_refused(override, message):
    with pytest.raises(ValidationError, match=message):
        _config(**override)


@pytest.mark.parametrize(
    ("override", "name"),
    [
        ({"platform": {"sensor": {"type": "telepathy"}}}, "telepathy"),
        ({"noise": {"model": "silence"}}, "silence"),
        ({"reward": {"type": "kindness", "components": []}}, "kindness"),
        ({"reward": {"components": [{"type": "kindness"}]}}, "kindness"),
        ({"propagation": {"model": "guesswork"}}, "guesswork"),
    ],
    ids=["sensor", "noise", "reward function", "reward component", "propagation model"],
)
def test_unregistered_names_are_refused_with_the_choices(override, name):
    """Names resolved through a registry fail when the environment is built."""
    with pytest.raises(ValueError, match=f"Unknown .* '{name}'. Registered: "):
        MarlinEnv(_config(**override))


def test_wrong_reward_component_parameter_names_the_component():
    cfg = _config(reward={"components": [{"type": "terminal_bonus", "params": {"bonus": 5.0}}]})
    with pytest.raises(ValueError, match="reward component 'terminal_bonus'"):
        MarlinEnv(cfg)


def test_movement_factory_has_no_silent_default():
    unchecked = MovementConfig.model_construct(
        type=MovementType.CONTINUOUS, degrees_of_freedom=3, n_directions=16
    )
    with pytest.raises(ValueError, match="no movement model"):
        create_movement(unchecked)
