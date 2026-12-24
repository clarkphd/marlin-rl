"""Observation construction for the RL environment.

Public API::

    from marlin.observation import create_observation, ObservationBuilder
    obs_builder = create_observation(cfg.observation)
"""

from marlin.config.enums import ObsType
from marlin.config.schema import ObservationConfig
from marlin.observation.vector_obs import (
    DictObservation,
    FlatObservation,
    ObservationBuilder,
)


def create_observation(config: ObservationConfig) -> ObservationBuilder:
    """Instantiate an observation builder from config."""
    if config.type == ObsType.DICT:
        return DictObservation(config)
    if config.type == ObsType.IMAGE:
        from marlin.observation.image import ImageObservation

        return ImageObservation(config)
    return FlatObservation(config)


__all__ = ["ObservationBuilder", "create_observation"]
