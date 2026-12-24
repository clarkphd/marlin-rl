"""Geometric spreading with a transition from spherical to cylindrical."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from marlin.ocean.base import Section
from marlin.propagation.base import MODELS, Field, PropagationModel

Array = NDArray[np.float64]


@MODELS.register("geometric")
class GeometricSpreading(PropagationModel):
    """Spherical spreading out to ``transition_m``, then ``beyond_db_per_decade``.

        PL = 20 log10(r)                                  r <= r_t
        PL = 20 log10(r_t) + k log10(r / r_t) + a (r - r_t)   r > r_t

    with ``k = 10`` for cylindrical spreading in a duct or over a shelf
    (Urick, Principles of Underwater Sound, 1983, ch. 6) and ``a`` an
    attenuation in dB/km for boundary losses. It is a cheap stand-in for a
    full model, for example inside a tracker.
    """

    name = "geometric"

    def __init__(
        self,
        transition_m: float = 1000.0,
        beyond_db_per_decade: float = 10.0,
        attenuation_db_per_km: float = 0.0,
    ) -> None:
        self.transition_m = float(transition_m)
        self.k = float(beyond_db_per_decade)
        self.attenuation = float(attenuation_db_per_km)

    def _loss(self, slant: Array) -> Array:
        r = np.maximum(slant, 1.0)
        near = 20.0 * np.log10(np.minimum(r, self.transition_m))
        far = np.maximum(r, self.transition_m)
        return np.asarray(
            near
            + self.k * np.log10(far / self.transition_m)
            + self.attenuation * (far - self.transition_m) / 1000.0
        )

    def point_loss(
        self,
        horizontal_range_m: float,
        source_depth_m: float,
        receiver_depth_m: float,
        frequency_hz: float,
    ) -> float | None:
        slant = np.hypot(horizontal_range_m, source_depth_m - receiver_depth_m)
        return float(self._loss(np.array([slant]))[0])

    def point_loss_many(
        self,
        horizontal_range_m: Array,
        source_depth_m: Array,
        receiver_depth_m: float | Array,
        frequency_hz: float,
    ) -> Array:
        return self._loss(
            np.hypot(horizontal_range_m, np.asarray(source_depth_m) - receiver_depth_m)
        )

    def solve(
        self,
        section: Section,
        frequency_hz: float,
        source_depth_m: float,
        receiver_depth_m: float | None = None,
    ) -> Field:
        rr, zz = np.meshgrid(section.ranges, section.depths, indexing="ij")
        return Field(
            ranges=section.ranges,
            depths=section.depths,
            loss_db=self._loss(np.hypot(rr, zz - source_depth_m)),
            frequency_hz=frequency_hz,
            source_depth_m=source_depth_m,
            model=self.name,
        )
