"""Placements: where a platform starts each episode."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from marlin.core.registry import Registry

if TYPE_CHECKING:
    from marlin.world import World

Vector = NDArray[np.float64]


class Placement(ABC):
    @abstractmethod
    def place(self, world: World, placed: Mapping[str, Vector], rng: np.random.Generator) -> Vector:
        """Start position. ``placed`` holds the platforms placed before this one."""

    def heading(self, rng: np.random.Generator) -> float:
        return 0.0


PLACEMENTS: Registry[Placement] = Registry("placement")


@PLACEMENTS.register("fixed")
class FixedPlacement(Placement):
    """Every episode starts at `position_m`, `[x, y, depth]`, facing `heading_deg`."""

    def __init__(self, position_m: Sequence[float], heading_deg: float = 0.0) -> None:
        self._position = np.asarray(position_m, dtype=np.float64)
        if self._position.shape != (3,):
            raise ValueError("position_m is [x, y, z]")
        self._heading = float(np.deg2rad(heading_deg))

    def place(self, world: World, placed: Mapping[str, Vector], rng: np.random.Generator) -> Vector:
        return self._position.copy()

    def heading(self, rng: np.random.Generator) -> float:
        return self._heading


@PLACEMENTS.register("random")
class RandomPlacement(Placement):
    """Uniform in the horizontal, inside a margin from the domain edge.

    ``depth_m`` is the start depth, or a ``[shallowest, deepest]`` pair from
    which each episode's depth is drawn; where the water is too shallow for it
    the platform starts at ``shallow_fraction`` of the local water depth.
    ``min_separation_m`` maps the ids of earlier platforms to the smallest
    allowed horizontal distance from each; ``min_separation_fraction`` adds
    a floor of that fraction of the shorter domain side;
    ``max_separation_m`` maps ids to the largest allowed distance, for
    training that starts close and moves out. Positions are
    redrawn (up to ``attempts`` times) until they satisfy both and lie in
    water.
    """

    def __init__(
        self,
        depth_m: float | Sequence[float] = 100.0,
        shallow_fraction: float = 0.5,
        margin_fraction: float = 0.05,
        min_separation_m: Mapping[str, float] | None = None,
        min_separation_fraction: float = 0.0,
        max_separation_m: Mapping[str, float] | None = None,
        random_heading: bool = False,
        attempts: int = 100,
    ) -> None:
        low, high = (depth_m, depth_m) if isinstance(depth_m, int | float) else depth_m
        self.depth_range_m = (float(low), float(high))
        if not 0.0 <= self.depth_range_m[0] <= self.depth_range_m[1]:
            raise ValueError("depth_m is a depth or a [shallowest, deepest] pair")
        self.shallow_fraction = float(shallow_fraction)
        self.margin_fraction = float(margin_fraction)
        self.min_separation_m = dict(min_separation_m or {})
        self.min_separation_fraction = float(min_separation_fraction)
        self.max_separation_m = dict(max_separation_m or {})
        self.random_heading = random_heading
        self.attempts = int(attempts)

    def place(self, world: World, placed: Mapping[str, Vector], rng: np.random.Generator) -> Vector:
        ocean = world.ocean
        m = self.margin_fraction
        floor = self.min_separation_fraction * min(ocean.x_size, ocean.y_size)
        unknown = (set(self.min_separation_m) | set(self.max_separation_m)) - set(placed)
        if unknown:
            raise ValueError(
                f"a separation rule refers to {sorted(unknown)}, which must be listed earlier "
                "in the scenario"
            )
        x = y = water = 0.0
        for _ in range(self.attempts):
            x = float(rng.uniform(ocean.x_size * m, ocean.x_size * (1 - m)))
            y = float(rng.uniform(ocean.y_size * m, ocean.y_size * (1 - m)))
            water = ocean.water_depth_at(x, y)
            clear = all(
                np.hypot(x - placed[other][0], y - placed[other][1]) >= max(distance, floor)
                for other, distance in self.min_separation_m.items()
            ) and all(
                np.hypot(x - placed[other][0], y - placed[other][1]) <= distance
                for other, distance in self.max_separation_m.items()
            )
            if water > 0.0 and clear:
                break
        else:
            raise RuntimeError(
                f"no start position found in {self.attempts} draws; relax the separation rules"
            )
        water = min(water, ocean.z_size)
        depth = float(rng.uniform(*self.depth_range_m))
        return np.array([x, y, min(depth, water * self.shallow_fraction)])

    def heading(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(-np.pi, np.pi)) if self.random_heading else 0.0
