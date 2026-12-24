"""Non-RL baseline policies for MARLIN environments.

All policies implement :class:`BasePolicy` and are designed to work with
any :class:`~marlin.env.marlin_env.MarlinEnv` instance regardless of
propagation model or observation type.

Usage
-----
::

    from marlin.baselines import OraclePolicy, LawnmowerPolicy
    import gymnasium as gym
    import marlin

    env = gym.make("Marlin-v3", config="examples/configs/minimal.json")
    policy = OraclePolicy(env)

    obs, info = env.reset(seed=42)
    while True:
        action = policy.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    env.close()
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from marlin.env.marlin_env import MarlinEnv


def _unwrap(env) -> MarlinEnv:
    """Unwrap gymnasium wrappers to reach the underlying
    :class:`~marlin.env.marlin_env.MarlinEnv`."""
    while hasattr(env, "env"):
        env = env.env
    return env  # type: ignore[return-value]


class BasePolicy(ABC):
    """Abstract base for all MARLIN baseline policies.

    Parameters
    ----------
    env
        A :class:`~marlin.env.marlin_env.MarlinEnv` instance, or any
        gymnasium wrapper around one (e.g. from ``gym.make()``).
        The underlying environment is accessed via :meth:`unwrapped_env`.
    """

    def __init__(self, env) -> None:
        self.env = env

    @property
    def unwrapped_env(self) -> MarlinEnv:
        """The underlying :class:`~marlin.env.marlin_env.MarlinEnv`."""
        return _unwrap(self.env)

    def reset(self) -> None:  # noqa: B027 — optional hook, not abstract
        """Reset any internal episode state.  Called before each episode."""

    @abstractmethod
    def act(self, obs: np.ndarray) -> int | np.ndarray:
        """Select an action given the current observation.

        Parameters
        ----------
        obs
            Observation from ``env.step()`` or ``env.reset()``.

        Returns
        -------
        int | np.ndarray
            Action compatible with ``env.action_space``.
        """


# ── Helpers ────────────────────────────────────────────────────────────────


def _closest_heading_action(
    env, bearing_rad: float, target_depth_m: float | None = None, depth_tol_m: float = 25.0
) -> int:
    """Return the discrete action index that steers closest to *bearing_rad*.

    With *target_depth_m* set and a volumetric action model, the steepest
    dive (or climb) action nearest the bearing is returned until the platform
    is within *depth_tol_m* of that depth; then the level action. Planar
    models ignore the depth.

    Handles both movement model types:

    * **Discrete2D** – each action is a *relative rotation* applied to the
      current orientation.  The optimal action minimises the residual angle
      after applying the rotation.
    * **Discrete3D** – each action is an *absolute direction vector*
      [dx, dy, dz].  The optimal action minimises the bearing error directly.

    Parameters
    ----------
    env
        Live environment instance (unwrapping handled internally).
    bearing_rad
        Desired absolute heading in radians (standard math convention: 0 = east).
    """
    raw = _unwrap(env)
    movement = raw.platform.movement
    n = movement.n_actions

    if movement.dof == 2:
        # Relative-rotation model: action i rotates orientation by
        # action_to_motion(i)[0] radians.  We want the action whose
        # resulting absolute heading is closest to bearing_rad.
        ox, oy = raw.platform.orientation[0], raw.platform.orientation[1]
        current_heading = np.arctan2(oy, ox)
        # Desired rotation needed (in (-π, π])
        needed_rotation = np.angle(np.exp(1j * (bearing_rad - current_heading)))
        rotations = np.array([float(movement.action_to_motion(i)[0]) for i in range(n)])
        diffs = np.abs(np.angle(np.exp(1j * (rotations - needed_rotation))))
    else:
        # Absolute-direction model: the LEVEL action with the nearest bearing.
        # Before 2026-09 every action was a candidate and ties between the
        # level, dive and climb variants of one heading went to the first in
        # the table, so planar doctrines drifted in depth (a spiral that
        # passed 2.4 km from the source horizontally missed the 3 km capture
        # sphere from 3.4 km below it).
        motions = np.array([movement.action_to_motion(i) for i in range(n)])
        level = np.abs(motions[:, 2]) < 1e-9
        headings = np.arctan2(motions[:, 1], motions[:, 0])
        diffs = np.abs(np.angle(np.exp(1j * (headings - bearing_rad))))
        z = float(raw.platform.position[2])
        if target_depth_m is not None and abs(z - target_depth_m) > depth_tol_m:
            want = np.sign(target_depth_m - z)  # +1 dive (z down is positive), -1 climb
            steep = np.isclose(motions[:, 2] * want, np.max(motions[:, 2] * want))
            diffs = np.where(steep, diffs, np.inf)
        else:
            diffs = np.where(level, diffs, np.inf)

    return int(np.argmin(diffs))


def _closest_direction_action(env, direction: np.ndarray) -> int:
    """Return the discrete action whose motion vector is closest to *direction*.

    For the volumetric (3-DoF) model this compares full unit vectors, so a
    policy that knows where to go in depth can dive or climb towards it.
    For planar models it falls back to the nearest heading.
    """
    raw = _unwrap(env)
    movement = raw.platform.movement
    d = np.asarray(direction, dtype=float)
    if movement.dof != 3 or np.linalg.norm(d) < 1e-12:
        return _closest_heading_action(env, math.atan2(float(d[1]), float(d[0])))
    d = d / np.linalg.norm(d)
    motions = np.array([movement.action_to_motion(i) for i in range(movement.n_actions)])
    return int(np.argmax(motions @ d))


# ── Oracle ─────────────────────────────────────────────────────────────────


class OraclePolicy(BasePolicy):
    """Greedy oracle: always steer directly toward the source.

    This policy uses privileged ground-truth source position (not available
    to RL agents) and represents an upper bound on performance for a
    deterministic straight-line heuristic in open water.

    For a fixed stationary source with no obstacles this policy will always
    succeed in the minimum number of steps.  For a moving source it
    continuously re-plans toward the current position.

    Parameters
    ----------
    env
        Live environment instance.
    """

    def act(self, obs: np.ndarray) -> int:
        raw = self.unwrapped_env
        direction = np.asarray(raw.source.position, dtype=float) - np.asarray(
            raw.platform.position, dtype=float
        )
        return _closest_direction_action(self.env, direction)


# ── Random ─────────────────────────────────────────────────────────────────


class RandomPolicy(BasePolicy):
    """Uniformly random discrete action at each step.

    Parameters
    ----------
    env
        Live environment instance.
    seed
        Optional RNG seed for reproducibility.
    """

    def __init__(self, env: MarlinEnv, seed: int | None = None) -> None:
        super().__init__(env)
        self._rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        return int(self._rng.integers(self.env.action_space.n))


# ── Straight-line transit ──────────────────────────────────────────────────


class TransitPolicy(BasePolicy):
    """Hold the heading the platform has at reset for the whole episode.

    The trivial straight-line strategy: it uses neither the sensor nor a
    coverage plan.  Once the platform reaches the edge of the domain it is
    held there by the environment until the battery is exhausted.
    """

    def __init__(self, env) -> None:
        super().__init__(env)
        self._heading = 0.0

    def reset(self) -> None:
        o = self.unwrapped_env.platform.orientation
        self._heading = float(np.arctan2(o[1], o[0]))

    def act(self, obs: np.ndarray) -> int:
        return _closest_heading_action(self.env, self._heading)


# ── Lawnmower ──────────────────────────────────────────────────────────────


class LawnmowerPolicy(BasePolicy):
    """Boustrophedon (back-and-forth) lawnmower search pattern.

    The platform follows a domain-aware waypoint grid: long sweep legs are
    separated by a fixed cross-track spacing and clipped to the configured
    ocean bounds.  This is a stronger passive-search baseline than a fixed
    open-loop turn counter because it starts from the reset position, heads
    to the nearest sweep lane, and continues the boustrophedon pattern until
    the episode terminates.

    The pattern is purely geometric — it ignores detections and does not
    adapt to environmental structure.

    Parameters
    ----------
    env
        Live environment instance.
    leg_steps
        Number of steps per east/west leg before turning north.
    turn_steps
        Number of northward steps between legs.
    start_bearing_deg
        Initial sweep direction in degrees (0 = east).  The return leg
        uses the antipodal direction.
    track_spacing_m
        Cross-track spacing between sweep lanes.  If omitted, the policy
        derives a spacing from the capture radius and platform step length.
    margin_m
        Distance kept from the domain boundary when constructing sweep lanes.
    sweep_axis
        Axis of the long sweep legs: ``"x"`` for east/west or ``"y"`` for
        north/south.
    row_order
        Order in which lanes are visited: ``"positive"``, ``"negative"``, or
        ``"nearest"`` relative to the reset position.
    corner_start
        If True the pattern is the area-search form: the platform first
        transits to the nearest domain corner, and the lanes are laid out
        from half a spacing inside the boundary so that every point of the
        domain lies within half a spacing of a lane (Koopman 1980). Lanes
        are then swept in order from that corner. If False (default) the
        sweep starts from the reset position on the nearest lane.
    """

    def __init__(
        self,
        env: MarlinEnv,
        leg_steps: int = 20,
        turn_steps: int = 2,
        start_bearing_deg: float = 0.0,
        track_spacing_m: float | None = None,
        margin_m: float = 1500.0,
        sweep_axis: str = "x",
        row_order: str = "positive",
        corner_start: bool = False,
        target_depth_m: float | None = None,
    ) -> None:
        super().__init__(env)
        self.corner_start = corner_start
        self.target_depth_m = target_depth_m
        self.leg_steps = leg_steps
        self.turn_steps = turn_steps
        self._sweep_rad = math.radians(start_bearing_deg)
        self._perp_rad = math.radians(start_bearing_deg + 90.0)
        self._step_in_phase = 0
        self._leg_idx = 0  # which leg we're on (even = forward, odd = back)
        self.track_spacing_m = track_spacing_m
        self.margin_m = margin_m
        self.sweep_axis = sweep_axis
        self.row_order = row_order
        self._waypoints: list[tuple[float, float]] | None = None
        self._waypoint_idx = 0

    def reset(self) -> None:
        self._step_in_phase = 0
        self._leg_idx = 0
        self._waypoints = None
        self._waypoint_idx = 0

    def _domain_bounds(self) -> tuple[float, float, float, float]:
        """Return safe 2-D sweep bounds in metres as ``xmin, xmax, ymin, ymax``.

        The extent is the ocean's own, as for the other patterns. The
        configured ``ocean.domain`` sizes only describe an idealised ocean; an
        ocean built from data takes its extent from the region instead.
        """
        raw = self.unwrapped_env
        xmax = float(raw.ocean.x_size)
        ymax = float(raw.ocean.y_size)
        margin = max(0.0, min(self.margin_m, 0.45 * min(xmax, ymax)))
        return margin, xmax - margin, margin, ymax - margin

    def _ordered_tracks(self, tracks: np.ndarray, current: float) -> list[float]:
        """Order sweep lanes relative to the current reset position."""
        if self.row_order == "nearest":
            return [float(v) for v in sorted(tracks, key=lambda value: abs(value - current))]
        if self.row_order == "negative":
            lower = [float(v) for v in tracks if v <= current]
            upper = [float(v) for v in tracks if v > current]
            return lower[::-1] + upper

        # Default: continue toward increasing coordinates first, then cover
        # the remaining lanes.  This matches the Paper A benchmark where the
        # source is fixed in the north-east quadrant and random platform
        # starts are evaluated against a repeatable non-learning search prior.
        upper = [float(v) for v in tracks if v >= current]
        lower = [float(v) for v in tracks if v < current]
        return upper + lower[::-1]

    def _build_waypoints(self) -> None:
        """Build a clipped boustrophedon waypoint plan for the live episode."""
        raw = self.unwrapped_env
        px, py = env_platform_xy(raw)
        xmin, xmax, ymin, ymax = self._domain_bounds()

        step_distance = float(raw.cfg.platform.velocity_ms) * float(raw.cfg.time_step_s)
        spacing = self.track_spacing_m
        if spacing is None:
            # A practical default for sparse-reward search: broad enough to
            # make progress within the battery budget, but still tied to the
            # capture radius rather than an arbitrary turn counter.
            capture_radius = getattr(raw.cfg.termination, "min_range_m", None)
            if capture_radius is None:
                capture_radius = getattr(raw.cfg.termination, "reached_source_distance", 3000.0)
            spacing = max(
                3.0 * float(capture_radius),
                max(1.0, self.turn_steps) * step_distance,
            )

        waypoints: list[tuple[float, float]] = []
        if self.corner_start:
            # Area search: lanes half a spacing inside the boundary, swept in
            # order from the nearest corner after a straight transit to it.
            cx = xmin if abs(px - xmin) <= abs(px - xmax) else xmax
            cy = ymin if abs(py - ymin) <= abs(py - ymax) else ymax
            waypoints.append((cx, cy))
            if self.sweep_axis == "y":
                tracks = np.arange(xmin + 0.5 * spacing, xmax, spacing)
                ordered = [float(v) for v in (tracks if cx == xmin else tracks[::-1])]
                endpoints = (ymin, ymax)
                current_cross = cy
            else:
                tracks = np.arange(ymin + 0.5 * spacing, ymax, spacing)
                ordered = [float(v) for v in (tracks if cy == ymin else tracks[::-1])]
                endpoints = (xmin, xmax)
                current_cross = cx
        elif self.sweep_axis == "y":
            tracks = np.arange(xmin, xmax + 1e-6, spacing)
            ordered = self._ordered_tracks(tracks, px)
            endpoints = (ymin, ymax)
            current_cross = py
        else:
            tracks = np.arange(ymin, ymax + 1e-6, spacing)
            ordered = self._ordered_tracks(tracks, py)
            endpoints = (xmin, xmax)
            current_cross = px

        forward = abs(current_cross - endpoints[0]) <= abs(current_cross - endpoints[1])
        for track in ordered:
            start, stop = endpoints if forward else endpoints[::-1]
            if self.sweep_axis == "y":
                waypoints.extend([(track, start), (track, stop)])
            else:
                waypoints.extend([(start, track), (stop, track)])
            forward = not forward

        self._waypoints = waypoints
        self._waypoint_idx = 0

    def act(self, obs: np.ndarray) -> int:
        if self._waypoints is None:
            self._build_waypoints()

        assert self._waypoints is not None
        px, py = env_platform_xy(self.unwrapped_env)
        step_distance = float(self.unwrapped_env.cfg.platform.velocity_ms) * float(
            self.unwrapped_env.cfg.time_step_s
        )

        while self._waypoint_idx < len(self._waypoints) - 1:
            wx, wy = self._waypoints[self._waypoint_idx]
            if math.hypot(wx - px, wy - py) > 1.5 * step_distance:
                break
            self._waypoint_idx += 1

        wx, wy = self._waypoints[self._waypoint_idx]
        bearing = math.atan2(wy - py, wx - px)
        return _closest_heading_action(self.env, bearing, self.target_depth_m)


# ── Spiral ─────────────────────────────────────────────────────────────────
#
# SpiralPolicy now lives in marlin.baselines.patterns, rewritten as a true
# Archimedean spiral with uniform track spacing. The previous
# implementation here turned by a constant angle every step, which traces
# a fixed circle of radius ≈ step/Δθ (≈1.3 km at default settings) and
# never expands — it scored 0 % on the Paper-A benchmark for that reason.


# ── Gradient (SNR-following) ──────────────────────────────────────────────


class GradientPolicy(BasePolicy):
    """SNR-gradient ascent: fit a plane to recent (position, snr) samples and
    step in the direction of the estimated gradient.

    With ``three_d=False`` (the default) the plane is fitted to the horizontal
    position and the platform steers the level action nearest the gradient's
    bearing, at its current depth.  With ``three_d=True`` the plane is fitted to
    the full (x, y, z) position and the platform takes the action whose 3-D
    direction is nearest the gradient, so it can dive or climb toward a higher
    SNR (volumetric action sets only; planar sets fall back to the bearing).

    Fall-back behaviours:
      * No detection in recent history          -> random search action
      * Too few history points                  -> random
      * Exactly two points                      -> sign(Δsnr) × Δposition
      * Three or more points                    -> least-squares plane fit

    It reads the rolling ``info_history`` that the environment keeps on the
    platform.
    """

    def __init__(
        self,
        env,
        history_steps: int | None = None,
        seed: int | None = None,
        threshold_db: float | None = None,
        three_d: bool = False,
    ) -> None:
        super().__init__(env)
        self.history_steps = history_steps
        self.three_d = bool(three_d)
        self._rng = np.random.default_rng(seed)
        # SNR below the detector operating point is masked to zero. The agent's
        # observation is not masked (it passes SNR down to 0 dB), so the
        # heuristic sees less than the policy.
        if threshold_db is None:
            sensor = getattr(
                getattr(getattr(self.unwrapped_env, "cfg", None), "platform", None),
                "sensor",
                None,
            )
            threshold_db = float(getattr(sensor, "threshold_db", 0.0) or 0.0)
        self.threshold_db = threshold_db

    def _random_action(self) -> int:
        return int(self._rng.integers(self.env.action_space.n))

    def act(self, obs) -> int:  # type: ignore[override]
        raw = self.unwrapped_env
        history = list(raw.platform.info_history)
        if not history:
            return self._random_action()
        max_history = (
            len(history) if self.history_steps is None else min(len(history), self.history_steps)
        )
        window = history[-max_history:]
        snrs = np.array([h.get("snr", 0.0) for h in window], dtype=float)
        snrs = np.where(snrs >= self.threshold_db, snrs, 0.0)
        if float(snrs.max()) <= 0:
            return self._random_action()
        if len(window) < 2:
            return self._random_action()
        ndim = 3 if self.three_d else 2
        positions = np.array([h["position"][:ndim] for h in window], dtype=float)
        if len(window) < 3:
            diff_pos = positions[-1] - positions[-2]
            diff_snr = float(snrs[-1] - snrs[-2])
            if np.linalg.norm(diff_pos) < 1e-6:
                return self._random_action()
            grad = (np.sign(diff_snr) if diff_snr != 0 else 1.0) * diff_pos
        else:
            centered = positions - positions.mean(axis=0)
            A = np.hstack([centered, np.ones((len(positions), 1))])
            try:
                w, *_ = np.linalg.lstsq(A, snrs, rcond=None)
            except Exception:
                return self._random_action()
            grad = w[:ndim]
        if np.linalg.norm(grad) < 1e-9:
            return self._random_action()
        if self.three_d:
            return _closest_direction_action(self.env, grad)
        bearing = math.atan2(float(grad[1]), float(grad[0]))
        return _closest_heading_action(self.env, bearing)


# ── Lawnmower-Gradient hybrid ─────────────────────────────────────────────


class LawnmowerGradientPolicy(BasePolicy):
    """Hybrid policy: run :class:`LawnmowerPolicy` until enough detections
    accumulate, then switch to :class:`GradientPolicy` for the remainder of
    the episode.

    Parameters
    ----------
    env
        Live environment instance.
    snr_threshold
        Per-step SNR threshold above which a 'detection' is counted.
    detections_to_switch
        Number of detections in the recent history that triggers the switch.
    """

    def __init__(
        self,
        env,
        snr_threshold: float = 0.0,
        detections_to_switch: int = 3,
    ) -> None:
        super().__init__(env)
        self._lawnmower = LawnmowerPolicy(env)
        self._gradient = GradientPolicy(env)
        self._snr_threshold = snr_threshold
        self._detections_to_switch = detections_to_switch
        self._mode = "lawnmower"

    def reset(self) -> None:
        self._lawnmower.reset()
        self._gradient.reset() if hasattr(self._gradient, "reset") else None
        self._mode = "lawnmower"

    def act(self, obs) -> int:  # type: ignore[override]
        if self._mode == "gradient":
            return self._gradient.act(obs)
        raw = self.unwrapped_env
        history = list(raw.platform.info_history)
        snrs = [h.get("snr", 0.0) for h in history]
        detections = sum(1 for s in snrs if s > self._snr_threshold)
        if detections >= self._detections_to_switch and len(history) >= 3:
            self._mode = "gradient"
            return self._gradient.act(obs)
        return self._lawnmower.act(obs)


# ── Helpers (module-level for testability) ─────────────────────────────────


def env_platform_xy(env: MarlinEnv) -> tuple[float, float]:
    """Return platform (x, y) in metres."""
    pos = env.platform.position
    return float(pos[0]), float(pos[1])


def env_source_xy(env: MarlinEnv) -> tuple[float, float]:
    """Return source (x, y) in metres."""
    pos = env.source.position
    return float(pos[0]), float(pos[1])


def evaluate_policy(
    policy: BasePolicy,
    n_episodes: int = 50,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """Evaluate a policy over *n_episodes* and return summary statistics.

    Parameters
    ----------
    policy
        Any :class:`BasePolicy` instance.
    n_episodes
        Number of evaluation episodes.
    seed
        Base seed; episode i uses seed ``seed * 1000 + i``.
    verbose
        Print per-episode progress if True.

    Returns
    -------
    dict
        Keys: ``success_rate``, ``mean_reward``, ``std_reward``,
        ``mean_length``, ``std_length``, ``reasons``.
    """
    env = policy.env
    rewards, lengths, reasons = [], [], []

    for ep in range(n_episodes):
        policy.reset()
        obs, _ = env.reset(seed=seed * 1000 + ep)
        total_reward = 0.0
        steps = 0
        done = False

        while not done:
            action = policy.act(obs)
            obs, r, terminated, truncated, info = env.step(action)
            total_reward += r
            steps += 1
            done = terminated or truncated

        reason = info.get("reason", "unknown")
        rewards.append(total_reward)
        lengths.append(steps)
        reasons.append(reason)
        if verbose and (ep + 1) % 10 == 0:
            sr = reasons.count("reached_source") / len(reasons)
            print(f"  ep {ep + 1}/{n_episodes}  success={sr:.0%}  reward={np.mean(rewards):.1f}")

    successes = reasons.count("reached_source")
    return {
        "success_rate": successes / n_episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_length": float(np.mean(lengths)),
        "std_length": float(np.std(lengths)),
        "reasons": reasons,
    }
