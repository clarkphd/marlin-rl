"""Ocean interface and the vertical section handed to propagation models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from marlin.core.registry import Registry
from marlin.ocean.currents import CurrentField, NoCurrent

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Seabed:
    """Acoustic properties of the seabed, treated as a fluid half-space.

    ``speed_ratio`` is the sediment sound speed at the interface divided by
    the water sound speed just above it. ``gradient_per_s`` raises the
    sediment sound speed with burial depth over ``gradient_layer_m``.
    Defaults: deep-ocean clay (APL-UW High-Frequency Ocean Environmental
    Acoustic Models Handbook, TR 9407, 1994, Table 2).
    """

    density_g_cm3: float = 1.145
    speed_ratio: float = 0.98
    attenuation_db_per_wavelength: float = 0.081
    gradient_per_s: float = 0.0
    gradient_layer_m: float = 1000.0


@dataclass
class Section:
    """Vertical slice of the ocean along a straight line from a transmitter.

    Arrays over range have length ``Nr``; ``sound_speed`` has shape
    ``(Nr, Nz)``. Seabed properties vary with range; the sediment gradient
    is one value for the section.
    """

    ranges: Array
    depths: Array
    sound_speed: Array
    water_depth: Array
    density: Array
    speed_ratio: Array
    attenuation: Array
    gradient_per_s: float = 0.0
    gradient_layer_m: float = 1000.0

    @property
    def length(self) -> float:
        return float(self.ranges[-1])

    def range_independent(self) -> bool:
        return bool(
            np.ptp(self.water_depth) == 0.0
            and np.all(self.sound_speed == self.sound_speed[0])
            and np.ptp(self.density) == 0.0
            and np.ptp(self.speed_ratio) == 0.0
            and np.ptp(self.attenuation) == 0.0
        )


class Ocean(ABC):
    """A body of water in the local frame, ``0..x_size`` by ``0..y_size``.

    Subclasses supply the three sampling methods; sections, profiles at a
    point and the range-independent reduction are built from them here.
    ``version`` changes whenever the sound speed field changes, so cached
    propagation results know when to recompute.
    """

    x_size: float
    y_size: float
    depths: Array
    current: CurrentField
    version: int = 0

    def __init__(
        self, x_size: float, y_size: float, depths: ArrayLike, current: CurrentField | None = None
    ) -> None:
        self.x_size = float(x_size)
        self.y_size = float(y_size)
        self.depths = np.asarray(depths, dtype=np.float64)
        if self.depths.ndim != 1 or self.depths.size < 2 or np.any(np.diff(self.depths) <= 0):
            raise ValueError("depths must be a rising 1-D grid with at least two levels")
        self.current = current or NoCurrent()

    def reset(self, rng: np.random.Generator) -> None:
        """Start an episode; oceans that vary between episodes draw their state here."""

    # -- sampling: implemented by each ocean ---------------------------------

    @abstractmethod
    def sound_speed(self, x: Array, y: Array, time_s: float = 0.0) -> Array:
        """Sound speed profiles at N points on ``self.depths``; shape ``(N, Nz)``."""

    @abstractmethod
    def water_depth(self, x: Array, y: Array) -> Array:
        """Seabed depth at N points (m); 0 on land."""

    @abstractmethod
    def seabed(self, x: Array, y: Array) -> tuple[Array, Array, Array]:
        """Density (g/cm3), speed ratio and attenuation (dB/wavelength) at N points."""

    #: Sediment sound speed gradient shared by the whole ocean.
    seabed_gradient_per_s: float = 0.0
    seabed_gradient_layer_m: float = 1000.0

    # -- derived ---------------------------------------------------------------

    @property
    def z_size(self) -> float:
        return float(self.depths[-1])

    def water_depth_at(self, x: float, y: float) -> float:
        return float(self.water_depth(np.array([x]), np.array([y]))[0])

    def profile_at(self, x: float, y: float, time_s: float = 0.0) -> Array:
        return self.sound_speed(np.array([x]), np.array([y]), time_s)[0]

    def sound_speed_at(self, position: ArrayLike, time_s: float = 0.0) -> float:
        p = np.asarray(position, dtype=float)
        return float(np.interp(p[2], self.depths, self.profile_at(p[0], p[1], time_s)))

    def contains(self, position: ArrayLike) -> bool:
        p = np.asarray(position, dtype=float)
        return bool(0.0 <= p[0] <= self.x_size and 0.0 <= p[1] <= self.y_size)

    def section(
        self,
        start_xy: ArrayLike,
        end_xy: ArrayLike,
        spacing_m: float = 10.0,
        time_s: float = 0.0,
    ) -> Section:
        """Slice from ``start_xy`` (range 0) to ``end_xy``."""
        start = np.asarray(start_xy, dtype=float)[:2]
        end = np.asarray(end_xy, dtype=float)[:2]
        distance = max(float(np.hypot(*(end - start))), 1.0)
        n = max(int(distance / spacing_m), 2)
        x = np.linspace(start[0], end[0], n)
        y = np.linspace(start[1], end[1], n)
        density, ratio, attenuation = self.seabed(x, y)
        return Section(
            ranges=np.linspace(0.0, distance, n),
            depths=self.depths,
            sound_speed=self.sound_speed(x, y, time_s),
            water_depth=self.water_depth(x, y),
            density=density,
            speed_ratio=ratio,
            attenuation=attenuation,
            gradient_per_s=self.seabed_gradient_per_s,
            gradient_layer_m=self.seabed_gradient_layer_m,
        )

    def _survey(self, n: int = 41) -> tuple[Array, Array]:
        """A regular grid of points used for domain statistics."""
        gx, gy = np.meshgrid(np.linspace(0, self.x_size, n), np.linspace(0, self.y_size, n))
        return gx.ravel(), gy.ravel()

    def range_independent_section(
        self, length_m: float, spacing_m: float = 10.0, time_s: float = 0.0
    ) -> Section:
        """The ocean reduced to one profile, one depth and one seabed.

        Sound speed is the point-wise median profile, the seabed is flat at
        the median water depth and the sediment is the most common class.
        All three are taken over the water points of the domain only.
        """
        x, y = self._survey()
        depth = self.water_depth(x, y)
        wet = depth > 0.0
        if not wet.any():
            raise ValueError("the ocean has no water")
        profile = np.median(self.sound_speed(x[wet], y[wet], time_s), axis=0)
        flat = min(float(np.median(depth[wet])), self.z_size)
        triples = np.column_stack(self.seabed(x[wet], y[wet]))
        classes, counts = np.unique(triples, axis=0, return_counts=True)
        density, ratio, attenuation = classes[int(np.argmax(counts))]
        n = max(int(length_m / spacing_m), 2)
        return Section(
            ranges=np.linspace(0.0, float(length_m), n),
            depths=self.depths,
            sound_speed=np.broadcast_to(profile, (n, profile.size)).copy(),
            water_depth=np.full(n, flat),
            density=np.full(n, density),
            speed_ratio=np.full(n, ratio),
            attenuation=np.full(n, attenuation),
            gradient_per_s=self.seabed_gradient_per_s,
            gradient_layer_m=self.seabed_gradient_layer_m,
        )


def with_sound_speed(section: Section, sound_speed: Array) -> Section:
    """A copy of ``section`` with another sound speed field."""
    return replace(section, sound_speed=np.asarray(sound_speed, dtype=np.float64))


OCEANS: Registry[Ocean] = Registry("ocean")
