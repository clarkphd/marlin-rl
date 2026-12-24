"""Tests for observation builders."""

from __future__ import annotations

import numpy as np

from marlin.env.state import EnvState
from marlin.observation import create_observation
from marlin.observation.vector_obs import FlatObservation


class TestFlatObservation:
    """Flat (1-D vector) observation builder."""

    def test_build_space(self, default_config):
        obs_builder = FlatObservation(default_config.observation)
        space = obs_builder.build_space()
        assert space.shape[0] > 0

    def test_observe_returns_correct_shape(self, default_config):
        obs_builder = FlatObservation(default_config.observation)
        space = obs_builder.build_space()

        state = EnvState(
            platform_position=np.array([1000.0, 1000.0, 100.0]),
            platform_orientation=np.array([1.0, 0.0]),
            platform_velocity=2.0,
            battery_hours=24.0,
            info_history=[],
            source_position=np.array([5000.0, 5000.0, 500.0]),
            source_level=180.0,
            frequency=15.0,
            x_size=default_config.ocean.domain.x_km * 1000,
            y_size=default_config.ocean.domain.y_km * 1000,
            z_size=default_config.ocean.domain.z_m,
            step_count=0,
        )

        obs = obs_builder.observe(state)
        assert obs.shape == space.shape
        assert space.contains(obs)


class TestObservationFactory:
    """Factory dispatch."""

    def test_create_flat(self, default_config):
        builder = create_observation(default_config.observation)
        assert isinstance(builder, FlatObservation)
