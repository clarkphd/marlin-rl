"""Spherical spreading: ``PL = 20 log10(R / 1 m)`` with R the slant range."""

from __future__ import annotations

import time

import numpy as np
from numpy.typing import NDArray

from marlin.ocean.base import Section
from marlin.propagation.base import MODELS, Field, PropagationModel

Array = NDArray[np.float64]

#: Source level is referred to 1 m, so the loss is zero inside that distance.
REFERENCE_DISTANCE_M = 1.0


@MODELS.register("spherical")
class SphericalSpreading(PropagationModel):
    """Spherical spreading, 20 log10 of the slant range; the ocean has no effect on it."""

    name = "spherical"

    def point_loss(
        self,
        horizontal_range_m: float,
        source_depth_m: float,
        receiver_depth_m: float,
        frequency_hz: float,
    ) -> float:
        slant = np.hypot(horizontal_range_m, receiver_depth_m - source_depth_m)
        return float(20.0 * np.log10(max(slant, REFERENCE_DISTANCE_M) / REFERENCE_DISTANCE_M))

    def point_loss_many(
        self,
        horizontal_range_m: Array,
        source_depth_m: Array,
        receiver_depth_m: float | Array,
        frequency_hz: float,
    ) -> Array:
        slant = np.hypot(horizontal_range_m, np.asarray(source_depth_m) - receiver_depth_m)
        return np.asarray(20.0 * np.log10(np.maximum(slant, REFERENCE_DISTANCE_M)))

    def solve(
        self,
        section: Section,
        frequency_hz: float,
        source_depth_m: float,
        receiver_depth_m: float | None = None,
    ) -> Field:
        start = time.perf_counter()
        rr, zz = np.meshgrid(section.ranges, section.depths, indexing="ij")
        slant = np.maximum(np.hypot(rr, zz - source_depth_m), REFERENCE_DISTANCE_M)
        return Field(
            ranges=section.ranges,
            depths=section.depths,
            loss_db=20.0 * np.log10(slant / REFERENCE_DISTANCE_M),
            frequency_hz=frequency_hz,
            source_depth_m=source_depth_m,
            model=self.name,
            runtime_s=time.perf_counter() - start,
        )
