"""Entity factories — create source and platform from config.

Detection (sensor) models are resolved by name through
:data:`marlin.registry.DETECTION_MODELS`; built-ins are ``"threshold"``,
``"sigmoid"``, and ``"roc"``. Plugins register more and select them via
``platform.sensor.type`` with extra arguments in ``platform.sensor.params``.
"""

from __future__ import annotations

import numpy as np

from marlin.config.schema import PlatformConfig, SensorConfig, SourceConfig
from marlin.entities.movement import (
    create_movement,
)
from marlin.entities.platform import Platform
from marlin.entities.sensor import ROCSensor, Sensor, SigmoidSensor, ThresholdSensor
from marlin.entities.source import Source
from marlin.registry import DETECTION_MODELS


def create_source(
    config: SourceConfig,
    rng: np.random.Generator | None = None,
) -> Source:
    """Create a :class:`Source` from config.

    If ``config.position_m`` is ``"random"``, a dummy origin position
    is used; the env's ``reset()`` is responsible for placing the source
    randomly within the ocean domain each episode.
    """
    if isinstance(config.position_m, str) and config.position_m == "random":
        pos = [0.0, 0.0, 100.0]  # placeholder — overwritten by env.reset()
    else:
        pos = list(config.position_m)
    return Source(
        position=pos,
        frequency_hz=config.frequency_hz,
        source_level_db=config.source_level_db,
        velocity_ms=config.velocity_ms,
        rng=rng,
    )


@DETECTION_MODELS.register("sigmoid")
def _build_sigmoid_sensor(
    sc: SensorConfig, rng: np.random.Generator | None = None
) -> Sensor:
    return SigmoidSensor(
        threshold_db=sc.threshold_db,
        slope=sc.slope if sc.slope is not None else 1.0,
        stochastic=sc.stochastic,
        rng=rng,
    )


@DETECTION_MODELS.register("roc")
def _build_roc_sensor(
    sc: SensorConfig, rng: np.random.Generator | None = None
) -> Sensor:
    return ROCSensor(
        p_fa=sc.p_fa,
        bandwidth_time_product=sc.bandwidth_time_product,
        stochastic=sc.stochastic,
        rng=rng,
    )


@DETECTION_MODELS.register("threshold")
def _build_threshold_sensor(
    sc: SensorConfig, rng: np.random.Generator | None = None
) -> Sensor:
    return ThresholdSensor(
        threshold_db=sc.threshold_db,
        stochastic=sc.stochastic,
        noise_std=sc.snr_noise_std_db,
        rng=rng,
    )


def _create_sensor(
    config: PlatformConfig,
    rng: np.random.Generator | None = None,
) -> Sensor:
    builder = DETECTION_MODELS.get(str(config.sensor.type))
    return builder(config.sensor, rng)


def create_platform(
    config: PlatformConfig,
    rng: np.random.Generator | None = None,
) -> Platform:
    """Create a :class:`Platform` from config.

    If ``config.position_m`` is ``"random"``, a dummy origin position
    is used; the env's ``reset()`` is responsible for randomising it.
    """
    mc = config.movement
    movement = create_movement(
        movement_type=mc.type,
        n_directions=mc.n_directions,
        angle_range_deg=mc.angle_range_deg,
        dive_angles_deg=mc.dive_angles_deg,
        dof=mc.degrees_of_freedom,
    )
    sensor = _create_sensor(config, rng=rng)

    if isinstance(config.position_m, str) and config.position_m == "random":
        pos = [0.0, 0.0, 100.0]  # placeholder — overwritten by env.reset()
    else:
        pos = list(config.position_m)

    return Platform(
        position=pos,
        velocity_ms=config.velocity_ms,
        battery_hours=config.battery_hours,
        movement=movement,
        sensor=sensor,
        # getattr: a config object built by the schema of before 10 Nov 2026 carries none of the three
        min_depth_m=getattr(config, "min_depth_m", None),
        min_altitude_m=getattr(config, "min_altitude_m", None),
        dive_reference_depth_m=getattr(mc, "dive_reference_depth_m", None),
    )
