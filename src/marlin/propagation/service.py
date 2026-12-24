"""Propagation services: how the world asks for the loss between two points.

Sensors, modems and active sonars never call a propagation model directly.
They ask the world's service for the loss from a transmitter to a receiver,
and the service decides how much solving that takes:

* :class:`PerPathPropagation` solves the section between the two points
  every time (range-dependent, exact, slow), or uses the model's closed
  form when it has one.
* :class:`RangeIndependentPropagation` reduces the ocean to one profile
  over a flat seabed, solves once per source depth and frequency, and
  reads every later request from that field (fast).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from marlin.acoustics.absorption import ABSORPTION, absorption_db
from marlin.core.geometry import horizontal_range, slant_range
from marlin.ocean.base import Ocean
from marlin.propagation.base import MODELS, Field, PropagationModel

Array = NDArray[np.float64]


class PropagationService(ABC):
    def __init__(self, model: PropagationModel, ocean: Ocean, absorption: str = "none") -> None:
        if absorption not in ABSORPTION:
            raise ValueError(f"unknown absorption '{absorption}'; use one of {sorted(ABSORPTION)}")
        self.model = model
        self.ocean = ocean
        #: Volume absorption added to the model's loss along the slant path.
        #: Leave it "none" for models that already include absorption.
        self.absorption = absorption
        #: Number of model solves so far; useful for profiling and tests.
        self.solves = 0

    def loss_db(
        self, transmitter: ArrayLike, receiver: ArrayLike, frequency_hz: float, time_s: float = 0.0
    ) -> float:
        """One-way propagation loss (dB re 1 m) between two positions."""
        loss = self._model_loss_db(transmitter, receiver, frequency_hz, time_s)
        if self.absorption != "none":
            path = slant_range(transmitter, receiver)
            loss += float(absorption_db(self.absorption, frequency_hz, path))
        return loss

    def loss_many(
        self,
        horizontal_range_m: Any,
        transmitter_depth_m: Any,
        receiver_depth_m: Any,
        frequency_hz: float,
        time_s: float = 0.0,
    ) -> Any:
        """One-way loss for arrays of paths described by range and the two depths.

        Available when the loss does not depend on where in the domain the
        path lies: closed-form models and range-independent oceans. The
        three geometry arguments broadcast; single-precision ranges give a
        single-precision result.
        """
        r = np.asarray(horizontal_range_m)
        if r.dtype != np.float32:
            r = r.astype(float)
        zt = np.asarray(transmitter_depth_m, dtype=r.dtype)
        zr = np.asarray(receiver_depth_m, dtype=r.dtype)
        loss = self._model_loss_many(r, zt, zr, frequency_hz, time_s)
        if self.absorption != "none":
            per_m = r.dtype.type(ABSORPTION[self.absorption](frequency_hz) / 1e3)
            loss = loss + per_m * np.hypot(r, zt - zr)
        return loss

    def _model_loss_many(self, r: Any, zt: Any, zr: Any, frequency_hz: float, time_s: float) -> Any:
        if self.model.point_loss(1.0, 0.0, 0.0, frequency_hz) is None:
            raise NotImplementedError(
                f"{type(self).__name__} with '{self.model.name}' has no loss by range and depth"
            )
        return self.model.point_loss_many(r, zt, zr, frequency_hz)

    @property
    def by_range_and_depth(self) -> bool:
        """Whether :meth:`loss_many` is available."""
        return self.model.point_loss(1.0, 0.0, 0.0, 100.0) is not None

    @abstractmethod
    def _model_loss_db(
        self, transmitter: ArrayLike, receiver: ArrayLike, frequency_hz: float, time_s: float
    ) -> float:
        """Loss from the propagation model alone."""

    def travel_time_s(
        self, transmitter: ArrayLike, receiver: ArrayLike, time_s: float = 0.0
    ) -> float:
        """Straight-path travel time at the mean of the two end sound speeds."""
        speed = 0.5 * (
            self.ocean.sound_speed_at(transmitter, time_s)
            + self.ocean.sound_speed_at(receiver, time_s)
        )
        return slant_range(transmitter, receiver) / speed

    def field(
        self, transmitter: ArrayLike, receiver: ArrayLike, frequency_hz: float, time_s: float = 0.0
    ) -> Field:
        """The loss field on the section from transmitter towards receiver."""
        tx = np.asarray(transmitter, dtype=float)
        section = self.ocean.section(tx[:2], np.asarray(receiver, dtype=float)[:2], time_s=time_s)
        self.solves += 1
        return self.model.solve(section, frequency_hz, float(tx[2]))

    def reset(self) -> None:
        """Called at the start of every episode."""


class PerPathPropagation(PropagationService):
    """Solve the section between transmitter and receiver on every request."""

    def __init__(
        self,
        model: PropagationModel,
        ocean: Ocean,
        spacing_m: float = 10.0,
        absorption: str = "none",
    ) -> None:
        super().__init__(model, ocean, absorption)
        self.spacing_m = float(spacing_m)

    def _model_loss_db(
        self, transmitter: ArrayLike, receiver: ArrayLike, frequency_hz: float, time_s: float
    ) -> float:
        tx = np.asarray(transmitter, dtype=float)
        rx = np.asarray(receiver, dtype=float)
        distance = horizontal_range(tx, rx)
        closed_form = self.model.point_loss(distance, float(tx[2]), float(rx[2]), frequency_hz)
        if closed_form is not None:
            return closed_form
        section = self.ocean.section(tx[:2], rx[:2], self.spacing_m, time_s)
        self.solves += 1
        field = self.model.solve(section, frequency_hz, float(tx[2]), float(rx[2]))
        if field.line_loss_db is not None and field.line_loss_db.size:
            return float(field.line_loss_db[-1])
        return field.loss_at(section.length, float(rx[2]))


class RangeIndependentPropagation(PropagationService):
    """One solve per source depth and frequency over a range-independent ocean.

    The field depends only on range and depth, so it serves every bearing
    and every transmitter at that depth: with several platforms and sources
    the number of solves does not grow with the number of pairs. Fields are
    kept until the ocean's ``version`` changes.
    """

    def __init__(
        self,
        model: PropagationModel,
        ocean: Ocean,
        spacing_m: float = 10.0,
        depth_tolerance_m: float = 1.0,
        max_fields: int = 16,
        absorption: str = "none",
    ) -> None:
        super().__init__(model, ocean, absorption)
        self.spacing_m = float(spacing_m)
        self.depth_tolerance_m = float(depth_tolerance_m)
        self._max_fields = int(max_fields)
        self._fields: OrderedDict[tuple[float, float, int], Field] = OrderedDict()

    def _field_for(self, source_depth_m: float, frequency_hz: float, time_s: float) -> Field:
        depth = round(source_depth_m / self.depth_tolerance_m) * self.depth_tolerance_m
        key = (round(frequency_hz, 9), depth, self.ocean.version)
        field = self._fields.get(key)
        if field is None:
            diagonal = float(np.hypot(self.ocean.x_size, self.ocean.y_size))
            section = self.ocean.range_independent_section(diagonal, self.spacing_m, time_s)
            self.solves += 1
            field = self.model.solve(section, frequency_hz, depth)
            self._fields[key] = field
            while len(self._fields) > self._max_fields:
                self._fields.popitem(last=False)
        else:
            self._fields.move_to_end(key)
        return field

    def _model_loss_db(
        self, transmitter: ArrayLike, receiver: ArrayLike, frequency_hz: float, time_s: float
    ) -> float:
        tx = np.asarray(transmitter, dtype=float)
        rx = np.asarray(receiver, dtype=float)
        distance = horizontal_range(tx, rx)
        closed_form = self.model.point_loss(distance, float(tx[2]), float(rx[2]), frequency_hz)
        if closed_form is not None:
            return closed_form
        return self._field_for(float(tx[2]), frequency_hz, time_s).loss_at(distance, float(rx[2]))

    def field(
        self, transmitter: ArrayLike, receiver: ArrayLike, frequency_hz: float, time_s: float = 0.0
    ) -> Field:
        return self._field_for(float(np.asarray(transmitter)[2]), frequency_hz, time_s)

    by_range_and_depth = True

    def _model_loss_many(self, r: Any, zt: Any, zr: Any, frequency_hz: float, time_s: float) -> Any:
        if self.model.point_loss(1.0, 0.0, 0.0, frequency_hz) is not None:
            return self.model.point_loss_many(r, zt, zr, frequency_hz)
        # One field per transmitter depth; most batches hold one or a few depths.
        rounded = np.round(zt / self.depth_tolerance_m) * self.depth_tolerance_m
        depths = np.unique(rounded)
        if depths.size == 1:
            return self._field_for(float(depths[0]), frequency_hz, time_s).loss_many(r, zr)
        shape = np.broadcast_shapes(r.shape, zt.shape, zr.shape)
        r, rounded, zr = (np.broadcast_to(x, shape) for x in (r, rounded, zr))
        loss = np.empty(shape, dtype=r.dtype)
        for depth in depths:
            at = rounded == depth
            field = self._field_for(float(depth), frequency_hz, time_s)
            loss[at] = field.loss_many(r[at], zr[at])
        return loss


_MODES = {"per_path": PerPathPropagation, "range_independent": RangeIndependentPropagation}


def make_propagation(spec: Mapping[str, Any], ocean: Ocean) -> PropagationService:
    """Build a service from ``{"model": {...}, "mode": "per_path", ...}``."""
    params = dict(spec)
    model = MODELS.create(params.pop("model", "spherical"))
    mode = params.pop("mode", "per_path")
    if mode not in _MODES:
        raise ValueError(f"unknown propagation mode '{mode}'; use one of {sorted(_MODES)}")
    return _MODES[mode](model, ocean, **params)
