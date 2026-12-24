"""Ambient noise at a receiver."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from marlin.core.registry import Registry

if TYPE_CHECKING:
    from marlin.world import World


class NoiseModel(ABC):
    @abstractmethod
    def level_db(
        self,
        frequency_hz: float,
        position: ArrayLike,
        world: World,
        rng: np.random.Generator,
    ) -> float:
        """Noise spectrum level (dB re 1 uPa2/Hz) at a point and the world's time.

        A receiver of bandwidth B hertz sees ``level + 10 log10(B)``.
        """


NOISE: Registry[NoiseModel] = Registry("noise model")


@NOISE.register("constant")
class ConstantNoise(NoiseModel):
    """The same level everywhere, with optional Gaussian fluctuation."""

    def __init__(self, level_db: float = 90.0, std_db: float = 0.0) -> None:
        self._level = float(level_db)
        self._std = float(std_db)

    def level_db(
        self,
        frequency_hz: float,
        position: ArrayLike,
        world: World,
        rng: np.random.Generator,
    ) -> float:
        if self._std > 0.0:
            return self._level + float(rng.normal(0.0, self._std))
        return self._level


@NOISE.register("wenz")
class WenzNoise(NoiseModel):
    """Ambient noise from turbulence, shipping, wind and thermal agitation.

    The four-term fit to the Wenz curves (G. M. Wenz, J. Acoust. Soc. Am.
    34, 1962) in the form given by R. Coates, Underwater Acoustic Systems
    (1989), with f in kHz, shipping activity s from 0 to 1 and wind speed w
    in m/s at 10 m. The wind speed is read from the world's wind field at
    the receiver, so noise follows the weather.
    """

    def __init__(self, shipping: float = 0.5, std_db: float = 0.0) -> None:
        if not 0.0 <= shipping <= 1.0:
            raise ValueError("shipping activity is between 0 and 1")
        self._shipping = float(shipping)
        self._std = float(std_db)

    def components_db(self, frequency_hz: float, wind_m_s: float) -> dict[str, float]:
        f = frequency_hz / 1000.0
        log_f = np.log10(f)
        return {
            "turbulence": float(17.0 - 30.0 * log_f),
            "shipping": float(
                40.0 + 20.0 * (self._shipping - 0.5) + 26.0 * log_f - 60.0 * np.log10(f + 0.03)
            ),
            "wind": float(50.0 + 7.5 * np.sqrt(wind_m_s) + 20.0 * log_f - 40.0 * np.log10(f + 0.4)),
            "thermal": float(-15.0 + 20.0 * log_f),
        }

    def level_db(
        self,
        frequency_hz: float,
        position: ArrayLike,
        world: World,
        rng: np.random.Generator,
    ) -> float:
        wind = world.wind.speed_10m(position, world.time_s)
        parts = self.components_db(frequency_hz, wind)
        level = 10.0 * float(np.log10(sum(10.0 ** (v / 10.0) for v in parts.values())))
        if self._std > 0.0:
            level += float(rng.normal(0.0, self._std))
        return level


@NOISE.register("layers")
class LayerNoise(NoiseModel):
    """Noise read from predicted noise maps held as data layers.

    ``bands`` maps a frequency in hertz to the name of a layer of noise
    spectrum level (dB re 1 uPa2/Hz) at that frequency, for example the
    output of a shipping or wind noise model, or a measured soundscape.
    Between the listed frequencies the level is interpolated linearly in
    log frequency; outside them the nearest band is used. A band may also
    hold band levels: give ``bandwidth_hz`` for the maps and the model
    converts to spectrum level.
    """

    def __init__(
        self, bands: dict[str, str], bandwidth_hz: float = 1.0, std_db: float = 0.0
    ) -> None:
        if not bands:
            raise ValueError("layers noise needs at least one band")
        pairs = sorted((float(f), name) for f, name in bands.items())
        self._log_f = np.log10([f for f, _ in pairs])
        self._names = [name for _, name in pairs]
        self._correction = 10.0 * float(np.log10(bandwidth_hz))
        self._std = float(std_db)

    def level_db(
        self,
        frequency_hz: float,
        position: ArrayLike,
        world: World,
        rng: np.random.Generator,
    ) -> float:
        levels = [world.layers[name].sample(position, world.time_s) for name in self._names]
        level = float(np.interp(np.log10(frequency_hz), self._log_f, levels)) - self._correction
        if self._std > 0.0:
            level += float(rng.normal(0.0, self._std))
        return level


@NOISE.register("sum")
class SumNoise(NoiseModel):
    """The power sum of several noise models.

    Use it to build a soundscape from parts: wind and shipping from
    ``wenz``, a predicted shipping map from ``layers``, a biological
    chorus, rain. Each entry of ``parts`` is a noise model specification.
    """

    def __init__(self, parts: list[dict[str, object]]) -> None:
        if not parts:
            raise ValueError("sum noise needs at least one part")
        self._parts = [NOISE.create(spec) for spec in parts]

    def level_db(
        self,
        frequency_hz: float,
        position: ArrayLike,
        world: World,
        rng: np.random.Generator,
    ) -> float:
        power = sum(
            10.0 ** (part.level_db(frequency_hz, position, world, rng) / 10.0)
            for part in self._parts
        )
        return 10.0 * float(np.log10(power))
