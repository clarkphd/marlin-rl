"""An example plugin: one propagation model and one reward term.

Copy this folder, rename it, and replace the two classes with your own.
``docs/extending.md`` goes through it step by step.
"""

from __future__ import annotations

import numpy as np

from marlin.propagation.base import MODELS, Field, PropagationModel
from marlin.tasks.base import AgentView
from marlin.tasks.rewards import REWARDS, RewardTerm


@MODELS.register("surface_image")
class SurfaceImage(PropagationModel):
    """A point source below a flat, perfectly reflecting sea surface.

    The field is the direct path minus its mirror image in the surface, in
    water of one sound speed with no seabed (the Lloyd mirror; F. B. Jensen
    et al., Computational Ocean Acoustics, 2nd ed., 2011, Section 1.4.2).
    """

    name = "surface_image"

    def __init__(self, speed_m_s: float = 1500.0) -> None:
        self.speed_m_s = float(speed_m_s)

    def _loss(self, r, source_depth_m, receiver_depth_m, frequency_hz):
        k = 2.0 * np.pi * frequency_hz / self.speed_m_s
        direct = np.maximum(np.hypot(r, receiver_depth_m - source_depth_m), 1.0)
        image = np.maximum(np.hypot(r, receiver_depth_m + source_depth_m), 1.0)
        pressure = np.exp(1j * k * direct) / direct - np.exp(1j * k * image) / image
        return -20.0 * np.log10(np.maximum(np.abs(pressure), 1e-15))

    # A model needs only `solve`. The two methods below it are for models with a
    # closed form: MARLIN then reads single paths without solving a whole field.

    def solve(self, section, frequency_hz, source_depth_m, receiver_depth_m=None):
        r, z = np.meshgrid(section.ranges, section.depths, indexing="ij")
        loss = self._loss(r, source_depth_m, z, frequency_hz)
        return Field(section.ranges, section.depths, loss, frequency_hz, source_depth_m, self.name)

    def point_loss(self, horizontal_range_m, source_depth_m, receiver_depth_m, frequency_hz):
        return float(self._loss(horizontal_range_m, source_depth_m, receiver_depth_m, frequency_hz))

    def point_loss_many(self, horizontal_range_m, source_depth_m, receiver_depth_m, frequency_hz):
        return self._loss(horizontal_range_m, source_depth_m, receiver_depth_m, frequency_hz)


@REWARDS.register("stay_deep")
class StayDeep(RewardTerm):
    """Pays ``value`` on every step the vehicle believes it is below ``depth_m``."""

    def __init__(self, depth_m: float = 200.0, value: float = 0.1) -> None:
        self.depth_m, self.value = float(depth_m), float(value)

    def __call__(self, view: AgentView) -> float:
        believed = view.platform.navigator.position
        return self.value if believed[2] > self.depth_m else 0.0
