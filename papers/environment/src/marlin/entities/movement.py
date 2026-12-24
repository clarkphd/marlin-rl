"""Movement models — discrete and continuous action-to-motion mappings.

Each movement model translates an integer or continuous action into a heading
update, which is then applied to the platform's kinematic state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class MovementModel(ABC):
    """Base class for movement models."""

    @abstractmethod
    def action_to_motion(self, action: int | NDArray) -> NDArray[np.float64]:
        """Convert an action to a direction vector or rotation.

        Parameters
        ----------
        action
            Integer index (discrete) or continuous array.

        Returns
        -------
        NDArray
            For discrete 2D: scalar rotation angle (radians).
            For continuous 2D: heading angle.
            For 3D: unit direction vector [dx, dy, dz].
        """

    @property
    @abstractmethod
    def n_actions(self) -> int:
        """Number of discrete actions, or -1 for continuous."""

    @property
    @abstractmethod
    def dof(self) -> int:
        """Degrees of freedom (2 or 3)."""


class Discrete2D(MovementModel):
    """Discrete 2-D movement: N equally-spaced headings.

    Parameters
    ----------
    n_directions : int
        Number of heading directions.
    angle_range_deg : float
        Total angular range in degrees (default 360°).
    """

    def __init__(self, n_directions: int = 16, angle_range_deg: float = 360.0) -> None:
        self._n_dirs = n_directions
        range_rad = np.deg2rad(angle_range_deg)
        self._headings = np.linspace(0, range_rad, n_directions, endpoint=False)

    def action_to_motion(self, action: int | NDArray) -> NDArray[np.float64]:
        idx = int(action)
        angle = self._headings[idx]
        return np.array([angle], dtype=np.float64)

    @property
    def n_actions(self) -> int:
        return self._n_dirs

    @property
    def dof(self) -> int:
        return 2


class Continuous2D(MovementModel):
    """Continuous 2-D movement: the action is a turn increment (rad) applied
    to the current heading each step (see ``Platform.step``)."""

    def action_to_motion(self, action: int | NDArray) -> NDArray[np.float64]:
        a = np.asarray(action, dtype=np.float64).flatten()
        # Normalise to [0, 2π)
        angle = a[0] % (2 * np.pi)
        return np.array([angle], dtype=np.float64)

    @property
    def n_actions(self) -> int:
        return -1  # continuous

    @property
    def dof(self) -> int:
        return 2


class Discrete3D(MovementModel):
    """Discrete 3-D movement: horizontal headings × dive angles.

    For each of *n_directions* horizontal headings, there is one level
    option plus a symmetric dive and climb option at each distinct
    dive-angle *magnitude* — paper §IV-E:

    Total actions = ``n_directions × (1 + 2 × n_φ)``,

    where ``n_φ`` is the number of distinct non-zero magnitudes in
    *dive_angles_deg* (default {3°, 6°, 9°} → 16 × 7 = 112 actions).

    The input list is canonicalised by magnitude: signed entries and
    zeros are accepted (``[-9, -6, -3, 0, 3, 6, 9]`` is equivalent to
    ``[3, 6, 9]``) but never create duplicate actions. Before 2026-06
    a signed list was mirrored again, so ``[-9 … 9]`` silently produced
    240 actions of which over half were aliases of one another.

    Parameters
    ----------
    n_directions : int
        Number of horizontal heading directions.
    dive_angles_deg : list[float]
        Dive-angle magnitudes in degrees; each generates one dive
        (downward) and one climb (upward) action per heading.
    """

    def __init__(
        self,
        n_directions: int = 16,
        dive_angles_deg: list[float] | None = None,
    ) -> None:
        if dive_angles_deg is None:
            dive_angles_deg = [3.0, 6.0, 9.0]

        # Canonicalise: distinct non-zero magnitudes, ascending.
        magnitudes = sorted({abs(float(a)) for a in dive_angles_deg} - {0.0})

        self._n_dirs = n_directions
        self._dive_angles = [np.deg2rad(a) for a in magnitudes]
        headings = np.linspace(0, 2 * np.pi, n_directions, endpoint=False)

        # Build action table: list of (dx, dy, dz) unit vectors
        actions: list[NDArray] = []
        for h in headings:
            cos_h, sin_h = np.cos(h), np.sin(h)
            # Level
            actions.append(np.array([cos_h, sin_h, 0.0]))
            # Dive (positive dz = deeper)
            for da in self._dive_angles:
                scale = np.cos(da)
                actions.append(np.array([cos_h * scale, sin_h * scale, np.sin(da)]))
            # Climb (negative dz = shallower)
            for da in self._dive_angles:
                scale = np.cos(da)
                actions.append(np.array([cos_h * scale, sin_h * scale, -np.sin(da)]))

        self._actions = np.array(actions)
        # Normalise
        norms = np.linalg.norm(self._actions, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        self._actions /= norms

    def action_to_motion(self, action: int | NDArray) -> NDArray[np.float64]:
        return self._actions[int(action)].copy()

    @property
    def n_actions(self) -> int:
        return len(self._actions)

    @property
    def dof(self) -> int:
        return 3


def create_movement(
    movement_type: str,
    n_directions: int = 16,
    angle_range_deg: float = 360.0,
    dive_angles_deg: list[float] | None = None,
    dof: int = 2,
) -> MovementModel:
    """Factory for movement models.

    Parameters
    ----------
    movement_type
        ``"discrete"`` or ``"continuous"``.
    dof
        2 or 3 degrees of freedom.
    """
    if movement_type == "continuous" and dof == 2:
        return Continuous2D()
    if movement_type == "discrete" and dof == 3:
        return Discrete3D(n_directions, dive_angles_deg)
    if movement_type == "discrete" and dof == 2:
        return Discrete2D(n_directions, angle_range_deg)
    raise ValueError(
        f"no movement model for type {str(movement_type)!r} with {dof} degrees of "
        "freedom; the models are discrete (2 or 3) and continuous (2)"
    )
