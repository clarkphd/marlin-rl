"""Literature search patterns for ASW / passive-acoustic search baselines.

These policies implement the classical, citable search patterns used in
anti-submarine warfare and maritime search planning, so learned policies
can be benchmarked against the doctrine a sonar operator would actually
fly:

* :class:`ExpandingSquarePolicy` — the IAMSAR *expanding square* (SS)
  pattern: outward square spiral from a datum with leg lengths
  S, S, 2S, 2S, 3S, 3S, … (IMO/ICAO, IAMSAR Manual, Vol. II: Mission
  Co-ordination, 2022 ed., Section 5; square/datum search analysis in
  Koopman 1980).
* :class:`SectorSearchPolicy` — the IAMSAR *sector search* (VS)
  pattern: equilateral-triangle petals through the datum with 120°
  turns, re-oriented between passes, concentrating effort near the
  datum (IAMSAR Vol. II, Section 5).
* :class:`BarrierPatrolPolicy` — back-and-forth patrol of a fixed
  barrier line, the canonical ASW tactic for detecting *transiting*
  targets (Washburn, Search and Detection, 4th ed., INFORMS, 2002,
  barrier-patrol chapters; Koopman 1980). Included as an honest
  doctrine reference — against the stationary-source localisation task
  it is expected to underperform area-coverage patterns.
* :class:`GreedyPdPolicy` — privileged myopic search: each step moves
  to the candidate position with the highest one-step detection
  probability computed from ground truth through MARLIN's own rapid
  evaluator. Myopic maximisation of detection probability is the
  classical greedy heuristic of optimal search theory (Stone, Theory of
  Optimal Search, 2nd ed., 1989; 1st ed. Academic Press, 1975;
  Koopman 1980). Under pure spherical spreading it reduces to the
  straight-line :class:`~marlin.baselines.policies.OraclePolicy`; the
  two diverge exactly when the acoustic field is non-monotone in range
  (convergence zones, shadow zones).

References
----------
- IMO/ICAO, *IAMSAR Manual, Vol. II: Mission Co-ordination*, London /
  Montreal, 2022 edition, Section 5 (search patterns).
- B. O. Koopman, *Search and Screening: General Principles with
  Historical Applications*, Pergamon, 1980 (orig. OEG Report 56, 1946).
- A. R. Washburn, *Search and Detection*, 4th ed., INFORMS, 2002.
- L. D. Stone, *Theory of Optimal Search*, 2nd ed., 1989 (1st ed.
  Academic Press, 1975).
"""

from __future__ import annotations

import math
from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from marlin.baselines.policies import (
    BasePolicy,
    GradientPolicy,
    LawnmowerGradientPolicy,
    LawnmowerPolicy,
    OraclePolicy,
    RandomPolicy,
    TransitPolicy,
    _closest_heading_action,
    _unwrap,
    env_platform_xy,
    env_source_xy,
)
from marlin.registry import BASELINE_POLICIES

if TYPE_CHECKING:
    from marlin.env.marlin_env import MarlinEnv


# ── shared waypoint-following machinery ────────────────────────────────────


class WaypointPatternPolicy(BasePolicy):
    """Base for open-loop geometric patterns expressed as waypoint lists.

    Subclasses implement :meth:`_build_waypoints`, called lazily on the
    first :meth:`act` after each reset so the plan anchors on the
    episode's actual start position (the *datum*). The follower steers
    toward the current waypoint and advances when within 1.5 step
    lengths (same advance rule as
    :class:`~marlin.baselines.policies.LawnmowerPolicy`); the final
    waypoint is held if the plan is exhausted.

    Parameters
    ----------
    env
        Live environment instance.
    margin_m
        Clearance kept from the domain boundary when clipping waypoints.
    """

    def __init__(self, env, margin_m: float = 1500.0, target_depth_m: float | None = None) -> None:
        super().__init__(env)
        self.margin_m = margin_m
        self.target_depth_m = target_depth_m
        self._waypoints: list[tuple[float, float]] | None = None
        self._waypoint_idx = 0

    def reset(self) -> None:
        self._waypoints = None
        self._waypoint_idx = 0

    # — geometry helpers —

    def _domain_bounds(self) -> tuple[float, float, float, float]:
        """Safe sweep bounds (m): ``xmin, xmax, ymin, ymax``."""
        raw = self.unwrapped_env
        xmax = float(raw.ocean.x_size)
        ymax = float(raw.ocean.y_size)
        margin = max(0.0, min(self.margin_m, 0.45 * min(xmax, ymax)))
        return margin, xmax - margin, margin, ymax - margin

    def _clip(self, x: float, y: float) -> tuple[float, float]:
        xmin, xmax, ymin, ymax = self._domain_bounds()
        return min(max(x, xmin), xmax), min(max(y, ymin), ymax)

    def _step_distance(self) -> float:
        raw = self.unwrapped_env
        return float(raw.cfg.platform.velocity_ms) * float(raw.cfg.time_step_s)

    def _path_budget(self) -> float:
        """Generous upper bound on total path length this episode (m)."""
        raw = self.unwrapped_env
        battery_steps = float(raw.cfg.platform.battery_hours) * 3600.0 / float(raw.cfg.time_step_s)
        return 1.5 * battery_steps * self._step_distance()

    def _capture_radius(self) -> float:
        term = self.unwrapped_env.cfg.termination
        return float(getattr(term, "min_range_m", 3000.0) or 3000.0)

    @abstractmethod
    def _build_waypoints(self) -> list[tuple[float, float]]:
        """Return the waypoint plan for the current episode."""

    def act(self, obs: np.ndarray) -> int:
        if self._waypoints is None:
            self._waypoints = self._build_waypoints()
            self._waypoint_idx = 0

        px, py = env_platform_xy(self.unwrapped_env)
        step = self._step_distance()
        while self._waypoint_idx < len(self._waypoints) - 1:
            wx, wy = self._waypoints[self._waypoint_idx]
            if math.hypot(wx - px, wy - py) > 1.5 * step:
                break
            self._waypoint_idx += 1

        wx, wy = self._waypoints[self._waypoint_idx]
        bearing = math.atan2(wy - py, wx - px)
        return _closest_heading_action(self.env, bearing, self.target_depth_m)


# ── IAMSAR expanding square (SS) ───────────────────────────────────────────


class ExpandingSquarePolicy(WaypointPatternPolicy):
    """IAMSAR expanding-square (SS) datum search.

    Starting at the datum (the platform's reset position), the craft
    flies legs of length S, S, 2S, 2S, 3S, 3S, … with a 90° turn after
    each leg, producing an outward square spiral whose track spacing is
    S (IMO/ICAO, IAMSAR Manual, Vol. II, 2022 ed., Section 5 — used
    when the target is believed close to the datum; square/datum search
    coverage analysis in Koopman 1980).

    Waypoints are clipped to the domain (minus ``margin_m``), which
    flattens the pattern against the boundary rather than leaving it.

    Parameters
    ----------
    env
        Live environment instance.
    track_spacing_m
        Leg increment S. In SAR practice S is the sweep width; here the
        default couples it to the task's capture radius
        (2 × ``termination.min_range_m``) so successive legs cannot
        straddle the capture disc without intersecting it.
    first_leg_bearing_deg
        Bearing of the first leg (0 = east, math convention).
    clockwise
        Turn direction after each leg (IAMSAR draws the pattern with
        successive right turns; either chirality is valid).
    """

    def __init__(
        self,
        env,
        track_spacing_m: float | None = None,
        first_leg_bearing_deg: float = 0.0,
        clockwise: bool = True,
        margin_m: float = 1500.0,
        target_depth_m: float | None = None,
    ) -> None:
        super().__init__(env, margin_m=margin_m, target_depth_m=target_depth_m)
        self.track_spacing_m = track_spacing_m
        self.first_leg_bearing_deg = first_leg_bearing_deg
        self.clockwise = clockwise

    def _build_waypoints(self) -> list[tuple[float, float]]:
        px, py = env_platform_xy(self.unwrapped_env)
        spacing = self.track_spacing_m
        if spacing is None:
            spacing = 2.0 * self._capture_radius()
        spacing = max(spacing, self._step_distance())

        turn = -90.0 if self.clockwise else 90.0
        bearing = self.first_leg_bearing_deg
        budget = self._path_budget()

        waypoints: list[tuple[float, float]] = []
        x, y = px, py
        travelled = 0.0
        leg = 0
        while travelled < budget:
            # leg lengths: S, S, 2S, 2S, 3S, 3S, ...
            length = (leg // 2 + 1) * spacing
            rad = math.radians(bearing)
            x += length * math.cos(rad)
            y += length * math.sin(rad)
            waypoints.append(self._clip(x, y))
            travelled += length
            bearing += turn
            leg += 1
        return waypoints


# ── IAMSAR sector search (VS) ──────────────────────────────────────────────


class SectorSearchPolicy(WaypointPatternPolicy):
    """IAMSAR sector (VS) datum search.

    All legs have length R (the search radius) and all turns are 120°,
    tracing equilateral-triangle petals through the datum; three petals
    cover the full circle, after which the pattern is re-oriented by
    ``reorient_deg`` and repeated (IMO/ICAO, IAMSAR Manual, Vol. II,
    2022 ed., Section 5 — used when the target's position is known
    within close limits, because track density is highest at the
    datum).

    Geometry per petal (outbound bearing b): datum → rim(b) →
    rim(b + 60°) → datum; successive petals depart at b + 240° and
    b + 120°, covering the six 60° sectors.

    Parameters
    ----------
    env
        Live environment instance.
    radius_m
        Petal leg length R. Default: a quarter of the smaller domain
        extent, so the full pattern fits inside the domain from a
        central datum.
    initial_bearing_deg
        Outbound bearing of the first petal.
    reorient_deg
        Rotation applied between successive full patterns (IAMSAR
        re-orients the repeat pattern, conventionally by 30°, to
        interleave the new petals with the old).
    """

    def __init__(
        self,
        env,
        radius_m: float | None = None,
        initial_bearing_deg: float = 0.0,
        reorient_deg: float = 30.0,
        margin_m: float = 1500.0,
    ) -> None:
        super().__init__(env, margin_m=margin_m)
        self.radius_m = radius_m
        self.initial_bearing_deg = initial_bearing_deg
        self.reorient_deg = reorient_deg

    def _rim(self, datum: tuple[float, float], bearing_deg: float, radius: float):
        rad = math.radians(bearing_deg)
        return self._clip(
            datum[0] + radius * math.cos(rad),
            datum[1] + radius * math.sin(rad),
        )

    def _build_waypoints(self) -> list[tuple[float, float]]:
        datum = env_platform_xy(self.unwrapped_env)
        raw = self.unwrapped_env
        radius = self.radius_m
        if radius is None:
            radius = 0.25 * min(float(raw.ocean.x_size), float(raw.ocean.y_size))
        radius = max(radius, 2.0 * self._step_distance())

        budget = self._path_budget()
        waypoints: list[tuple[float, float]] = []
        travelled = 0.0
        base = self.initial_bearing_deg
        while travelled < budget:
            # Three petals cover 360°; petal k departs at base + k·240°
            # (mod 360) and its legs are R, R, R through the datum.
            for k in range(3):
                b = base + 240.0 * k
                waypoints.append(self._rim(datum, b, radius))
                waypoints.append(self._rim(datum, b + 60.0, radius))
                waypoints.append(datum)
                travelled += 3.0 * radius
            base += self.reorient_deg
        return waypoints


# ── Archimedean spiral ─────────────────────────────────────────────────────


class SpiralPolicy(WaypointPatternPolicy):
    """Archimedean spiral datum search with uniform track spacing.

    The platform follows the spiral r(θ) = (S / 2π) · θ outward from the
    datum (its reset position), so successive coils are a constant
    cross-track distance S apart — the continuous analogue of the
    expanding-square datum search (square/spiral datum-search coverage:
    Koopman 1980; IAMSAR Vol. II treats the expanding square as the
    operational approximation of this pattern).

    Waypoints sample the spiral at one platform-step of arc length and
    are clipped to the domain bounds.

    .. note::
        Rewritten 2026-06: the previous implementation turned by a
        constant angle each step, tracing a fixed circle (radius
        ≈ step/Δθ ≈ 1.3 km at defaults) that never expanded.

    Parameters
    ----------
    env
        Live environment instance.
    track_spacing_m
        Cross-track distance S between successive coils. Default:
        2 × ``termination.min_range_m``, so adjacent coils cannot
        straddle the capture disc without intersecting it.
    initial_bearing_deg
        Bearing from the datum to the first sample point.
    centre_on_domain
        If True the spiral is the area-search form: it is centred on the
        domain centre, reached first by a straight transit from the reset
        position, and expands until the domain is covered (Koopman 1980,
        search of a region with a uniform prior). If False (default) it is
        the datum form centred on the reset position.
    turns_per_revolution, expansion_rate
        Deprecated and ignored — retained so pre-3.1 call sites still
        construct; the spiral pitch is set by ``track_spacing_m``.
    """

    def __init__(
        self,
        env,
        track_spacing_m: float | None = None,
        initial_bearing_deg: float = 0.0,
        margin_m: float = 1500.0,
        centre_on_domain: bool = False,
        target_depth_m: float | None = None,
        turns_per_revolution: float | None = None,  # deprecated, ignored
        expansion_rate: float | None = None,  # deprecated, ignored
    ) -> None:
        super().__init__(env, margin_m=margin_m, target_depth_m=target_depth_m)
        self.track_spacing_m = track_spacing_m
        self.initial_bearing_deg = initial_bearing_deg
        self.centre_on_domain = centre_on_domain

    def _build_waypoints(self) -> list[tuple[float, float]]:
        cx, cy = env_platform_xy(self.unwrapped_env)
        spacing = self.track_spacing_m
        if spacing is None:
            spacing = 2.0 * self._capture_radius()
        spacing = max(spacing, self._step_distance())

        a = spacing / (2.0 * math.pi)  # r = a·θ
        ds = self._step_distance()
        budget = self._path_budget()

        waypoints: list[tuple[float, float]] = []
        if self.centre_on_domain:
            # Area search: transit to the centre of the region, then spiral out.
            raw = self.unwrapped_env
            cx, cy = 0.5 * float(raw.ocean.x_size), 0.5 * float(raw.ocean.y_size)
            waypoints.append((cx, cy))
        theta = 2.0 * math.pi * (ds / spacing)  # start one step out
        theta0 = math.radians(self.initial_bearing_deg)
        travelled = 0.0
        while travelled < budget:
            r = a * theta
            waypoints.append(
                self._clip(
                    cx + r * math.cos(theta + theta0),
                    cy + r * math.sin(theta + theta0),
                )
            )
            # Advance θ by one arc-length step: ds = sqrt(a² + r²)·dθ
            theta += ds / math.sqrt(a * a + r * r)
            travelled += ds
        return waypoints


# ── contact investigation: coverage pattern until first contact, then a datum search ──


class ContactInvestigationPolicy(BasePolicy):
    """Coverage pattern until the first detection, then an IAMSAR expanding
    square centred on the contact point; the pattern resumes if the square
    is exhausted without arrival.

    This is the operational use of a coverage pattern: the sweep is left on
    gaining contact and a datum procedure is run around the contact
    position (IAMSAR Vol. II, contact investigation; Koopman 1980 for the
    square datum search). The coverage pattern is the area lawnmower of
    :class:`~marlin.baselines.policies.LawnmowerPolicy` with
    ``corner_start=True``; the datum search is
    :class:`ExpandingSquarePolicy`.

    Parameters
    ----------
    env
        Live environment instance.
    track_spacing_m
        Track spacing of both the sweep and the square.
    square_legs
        Number of legs of the expanding square before the sweep resumes.
    """

    def __init__(
        self,
        env,
        track_spacing_m: float,
        square_legs: int = 12,
        margin_m: float = 0.0,
        target_depth_m: float | None = None,
    ) -> None:
        from marlin.baselines.policies import LawnmowerPolicy

        super().__init__(env)
        self.track_spacing_m = track_spacing_m
        self.square_legs = square_legs
        self.target_depth_m = target_depth_m
        self._sweep = LawnmowerPolicy(
            env,
            track_spacing_m=track_spacing_m,
            margin_m=margin_m,
            sweep_axis="y",
            corner_start=True,
            target_depth_m=target_depth_m,
        )
        self._square: ExpandingSquarePolicy | None = None
        self._square_steps = 0
        self._investigated = 0

    def reset(self) -> None:
        self._sweep.reset()
        self._square = None
        self._square_steps = 0
        self._investigated = 0

    def _in_contact(self) -> bool:
        hist = self.unwrapped_env.platform.info_history
        return bool(hist and hist[-1].get("detected", False))

    def act(self, obs: np.ndarray) -> int:
        if self._square is None and self._in_contact():
            # Leave the sweep: datum search about the contact position.
            self._square = ExpandingSquarePolicy(
                self.env,
                track_spacing_m=self.track_spacing_m,
                margin_m=0.0,
                target_depth_m=self.target_depth_m,
            )
            self._square.reset()
            self._square_steps = 0
            self._investigated += 1
        if self._square is not None:
            self._square_steps += 1
            # Legs S, S, 2S, 2S, ...: total length of n legs = S * sum_k ceil(k/2)
            n = self.square_legs
            length = self.track_spacing_m * sum((k + 2) // 2 for k in range(n))
            if self._square_steps * self._sweep_step() > length:
                # Square exhausted without arrival: resume the coverage sweep
                # from the current position (a new corner transit).
                self._square = None
                self._sweep.reset()
                return self._sweep.act(obs)
            return self._square.act(obs)
        return self._sweep.act(obs)

    def _sweep_step(self) -> float:
        raw = self.unwrapped_env
        return float(raw.cfg.platform.velocity_ms) * float(raw.cfg.time_step_s)


# ── Koopman random search: straight legs on random headings ──────────────


class RandomSearchPolicy(BasePolicy):
    """Random search in Koopman's sense: straight legs of length ``leg_m`` on
    independent uniformly random headings, at constant depth.

    Koopman's random-search law, P = 1 - exp(-W L / A) for track length L,
    sweep width W and area A, applies to a searcher whose legs are long
    compared with the sweep width; a per-step random walk is not that
    searcher (Koopman 1980, Ch. 3).

    Parameters
    ----------
    env
        Live environment instance.
    leg_m
        Leg length; the default is ten times the step length.
    seed
        RNG seed for the headings.
    """

    def __init__(
        self,
        env,
        leg_m: float | None = None,
        seed: int | None = None,
        target_depth_m: float | None = None,
    ) -> None:
        super().__init__(env)
        self.leg_m = leg_m
        self.target_depth_m = target_depth_m
        self._rng = np.random.default_rng(seed)
        self._bearing = 0.0
        self._steps_left = 0

    def reset(self) -> None:
        self._steps_left = 0

    def act(self, obs: np.ndarray) -> int:
        raw = self.unwrapped_env
        step = float(raw.cfg.platform.velocity_ms) * float(raw.cfg.time_step_s)
        if self._steps_left <= 0:
            leg = self.leg_m if self.leg_m is not None else 10.0 * step
            self._bearing = float(self._rng.uniform(0.0, 2.0 * math.pi))
            self._steps_left = max(1, int(round(leg / step)))
        self._steps_left -= 1
        return _closest_heading_action(self.env, self._bearing, self.target_depth_m)


# ── Bayesian myopic searcher: set elimination on a candidate grid ────────


class BayesMyopicPolicy(BasePolicy):
    """Myopic Bayesian searcher with a deterministic detector and a known
    range-independent field.

    The belief is a uniform prior over source positions on a horizontal
    grid at the source depth. With a threshold detector the likelihood of
    each observation is 0 or 1, so the update is set elimination: after
    each step every candidate whose predicted detection at the platform's
    position disagrees with the observed indicator is removed. The move is
    the myopic rule of Stone (2004): the action whose next position has the
    largest number of surviving candidates within detection range, that
    is, the largest expected detection probability under the belief; when
    no action can detect any survivor, the platform heads for the belief
    centroid. Predicted detection uses the environment's own cached field,
    so the searcher knows the physics exactly and the source position only
    through its belief.

    Parameters
    ----------
    env
        Live environment instance (Range-independent setting).
    grid_m
        Candidate spacing on the belief grid.
    source_depth_m
        Depth of the candidate grid; the task's fixed source depth.
    """

    def __init__(
        self,
        env,
        grid_m: float = 1000.0,
        source_depth_m: float = 500.0,
        target_depth_m: float | None = None,
        field_env=None,
    ) -> None:
        super().__init__(env)
        self.grid_m = grid_m
        self.source_depth_m = source_depth_m
        self.target_depth_m = target_depth_m
        # The searcher's field model: the cached range-independent field of
        # *field_env* (a Range-independent environment of the same scenario)
        # when the stepping environment is Range-dependent and holds none.
        self.field_env = field_env
        self._alive: np.ndarray | None = None
        self._cand: np.ndarray | None = None
        self._field = None

    def reset(self) -> None:
        self._alive = None
        self._cand = None
        self._field = None

    # -- field model ---------------------------------------------------------
    def _load_field(self) -> None:
        raw = self.unwrapped_env
        fenv = _unwrap(self.field_env) if self.field_env is not None else raw
        if fenv._cached_prop is None:
            raise ValueError("BayesMyopicPolicy needs a Range-independent field: pass field_env")
        if fenv is not raw:
            fenv.reset(seed=int(getattr(raw, "_last_reset_seed", 0) or 0))
        res = fenv._cached_prop._active.result
        self._pl = np.asarray(res.pl_grid, dtype=float)  # (n_r, n_z)
        self._r = np.asarray(res.ranges, dtype=float)
        self._z = np.asarray(res.depths, dtype=float)
        src = raw.cfg.source
        self._sl = float(src.source_level_db)
        self._nl = float(raw.cfg.noise.level_db)
        self._thr = float(raw.cfg.platform.sensor.threshold_db)
        xs = np.arange(0.5 * self.grid_m, float(raw.ocean.x_size), self.grid_m)
        ys = np.arange(0.5 * self.grid_m, float(raw.ocean.y_size), self.grid_m)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        self._cand = np.column_stack([gx.ravel(), gy.ravel()])
        self._alive = np.ones(len(self._cand), dtype=bool)
        self._field = True

    def _detects(self, platform_xyz: np.ndarray, cand_xy: np.ndarray) -> np.ndarray:
        """Predicted detection indicator at *platform_xyz* for each candidate source."""
        rr = np.hypot(cand_xy[:, 0] - platform_xyz[0], cand_xy[:, 1] - platform_xyz[1])
        z = float(np.clip(platform_xyz[2], self._z[0], self._z[-1]))
        rr = np.clip(rr, self._r[0], self._r[-1])
        iz = int(np.searchsorted(self._z, z)) if self._z[0] < z else 0
        iz = min(max(iz, 1), len(self._z) - 1)
        wz = (z - self._z[iz - 1]) / (self._z[iz] - self._z[iz - 1])
        ir = np.clip(np.searchsorted(self._r, rr), 1, len(self._r) - 1)
        wr = (rr - self._r[ir - 1]) / (self._r[ir] - self._r[ir - 1])
        pl = (
            (1 - wr) * (1 - wz) * self._pl[ir - 1, iz - 1]
            + wr * (1 - wz) * self._pl[ir, iz - 1]
            + (1 - wr) * wz * self._pl[ir - 1, iz]
            + wr * wz * self._pl[ir, iz]
        )
        return (self._sl - pl - self._nl) >= self._thr

    # -- policy --------------------------------------------------------------
    def act(self, obs: np.ndarray) -> int:
        raw = self.unwrapped_env
        if self._field is None:
            self._load_field()
        pos = np.asarray(raw.platform.position, dtype=float)
        hist = raw.platform.info_history
        if hist:
            observed = bool(hist[-1].get("detected", False))
            pred = self._detects(pos, self._cand[self._alive])
            keep = pred == observed
            idx = np.flatnonzero(self._alive)
            self._alive[idx[~keep]] = False
            if not self._alive.any():  # inconsistent belief: restart the prior
                self._alive[:] = True
        survivors = self._cand[self._alive]
        movement = raw.platform.movement
        n = movement.n_actions
        step = float(raw.cfg.platform.velocity_ms) * float(raw.cfg.time_step_s)
        if self.target_depth_m is not None and abs(pos[2] - self.target_depth_m) > 25.0:
            # Transit to the operating depth first, towards the belief centroid.
            c = survivors.mean(axis=0)
            return _closest_heading_action(
                self.env, math.atan2(c[1] - pos[1], c[0] - pos[0]), self.target_depth_m
            )
        # Myopic rule: most surviving candidates detected at the next position.
        # Ties (the usual case while nothing is in range) are broken towards the
        # belief centroid, the unsearched mass, so the platform does not dither.
        centroid = survivors.mean(axis=0)
        best, best_score = None, -np.inf
        for a in range(n):
            m = movement.action_to_motion(a)
            if abs(m[2]) > 1e-9:
                continue  # hold depth, as the other strategies do
            nxt = pos + step * np.asarray(m, dtype=float)
            gain = int(self._detects(nxt, survivors).sum())
            closing = -np.hypot(nxt[0] - centroid[0], nxt[1] - centroid[1]) / step
            score = gain + 1e-3 * closing
            if score > best_score:
                best, best_score = a, score
        return int(best)


# ── barrier patrol ─────────────────────────────────────────────────────────


class BarrierPatrolPolicy(WaypointPatternPolicy):
    """Back-and-forth patrol of a fixed barrier line.

    The canonical ASW employment of a single searcher against
    *transiting* targets: hold a line across the expected transit lane
    and sweep it repeatedly (Washburn, Search and Detection, 4th ed.,
    INFORMS, 2002, barrier-patrol chapters; Koopman 1980). The platform
    first closes the nearest end of the barrier, then shuttles between
    its endpoints for the rest of the episode.

    Against MARLIN's *stationary*-source localisation task this is a
    doctrine reference, not a contender: a static barrier accumulates
    no new coverage, so its success rate measures how often the capture
    disc happens to intersect the barrier line. Expect it between
    Random and the area-coverage patterns.

    Parameters
    ----------
    env
        Live environment instance.
    axis
        ``"x"``: the barrier spans east–west at a fixed y.
        ``"y"``: the barrier spans north–south at a fixed x.
    offset_frac
        Where the barrier sits across the other axis, as a fraction of
        the domain extent (0.5 = mid-domain).
    """

    def __init__(
        self,
        env,
        axis: str = "x",
        offset_frac: float = 0.5,
        margin_m: float = 1500.0,
    ) -> None:
        super().__init__(env, margin_m=margin_m)
        if axis not in ("x", "y"):
            raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
        if not 0.0 < offset_frac < 1.0:
            raise ValueError(f"offset_frac must be in (0, 1), got {offset_frac}")
        self.axis = axis
        self.offset_frac = offset_frac

    def _build_waypoints(self) -> list[tuple[float, float]]:
        raw = self.unwrapped_env
        xmin, xmax, ymin, ymax = self._domain_bounds()
        px, py = env_platform_xy(raw)

        if self.axis == "x":
            line = ymin + self.offset_frac * (ymax - ymin)
            end_a, end_b = (xmin, line), (xmax, line)
        else:
            line = xmin + self.offset_frac * (xmax - xmin)
            end_a, end_b = (line, ymin), (line, ymax)

        # Enter at the nearest end, then shuttle.
        if math.hypot(end_b[0] - px, end_b[1] - py) < math.hypot(end_a[0] - px, end_a[1] - py):
            end_a, end_b = end_b, end_a

        leg = math.hypot(end_b[0] - end_a[0], end_b[1] - end_a[1])
        n_legs = max(2, int(self._path_budget() / max(leg, 1.0)) + 1)
        waypoints = [end_a]
        for i in range(n_legs):
            waypoints.append(end_b if i % 2 == 0 else end_a)
        return waypoints


# ── privileged myopic detection-probability search ─────────────────────────


class GreedyPdPolicy(BasePolicy):
    """Privileged myopic search: maximise one-step detection probability.

    At each step, every discrete heading's candidate next position is
    scored by the detection probability the simulator itself would
    assign there — ground-truth source position, the environment's
    propagation model (closed-form spherical, or the cached PE field
    when available), the deterministic ambient-noise level, and the
    platform's own sensor curve. The action with the highest P_d wins;
    ties break toward the source.

    Myopic (one-step-lookahead) maximisation of detection probability is
    the classical greedy heuristic of search theory (Stone, Theory of
    Optimal Search, 2nd ed., 1989, Ch. 1–2; Koopman 1980). Like
    :class:`~marlin.baselines.policies.OraclePolicy` it is privileged —
    it knows the true source position — but it is *acoustics-aware*:
    under pure spherical spreading P_d is monotone in slant range and
    the policy reduces to the straight-line oracle, while under PE
    fields with convergence and shadow zones the two diverge.

    Falls back to the straight-line oracle bearing when the propagation
    mode exposes neither a closed form nor a cached field.
    """

    def __init__(self, env) -> None:
        super().__init__(env)

    # — privileged P_d evaluation at a hypothetical receiver position —

    def _transmission_loss(self, raw: MarlinEnv, x: float, y: float) -> float | None:
        from marlin.acoustics.spherical import SphericalSpreading

        sx, sy = env_source_xy(raw)
        source_depth = float(raw.source.position[2])
        receiver_depth = float(raw.platform.position[2])

        if isinstance(raw.propagation, SphericalSpreading):
            horiz = math.hypot(x - sx, y - sy)
            return SphericalSpreading.pl_at_range(horiz, source_depth, receiver_depth)

        cached = getattr(raw, "_cached_prop", None)
        if cached is not None and getattr(cached, "is_ready", False):
            horiz = math.hypot(x - sx, y - sy)
            result = cached.run_at(horiz, receiver_depth, raw.source.frequency, source_depth)
            return float(result.pl_at_receiver)

        return None  # no cheap field available

    def _detection_probability(self, raw: MarlinEnv, pl: float) -> float:
        from marlin.entities.sensor import ROCSensor, SigmoidSensor
        from marlin.noise.detection import (
            compute_snr,
            detection_probability_roc,
            detection_probability_sigmoid,
        )

        snr = compute_snr(raw.source.source_level, raw.noise_model.level, pl)
        sensor = raw.platform.sensor
        if isinstance(sensor, SigmoidSensor):
            return detection_probability_sigmoid(snr, sensor.threshold_db, sensor.slope)
        if isinstance(sensor, ROCSensor):
            return detection_probability_roc(snr, sensor.p_fa, sensor.bandwidth_time_product)
        # ThresholdSensor / unknown: hard threshold (ties broken by range)
        return 1.0 if snr > getattr(sensor, "threshold_db", 12.0) else 0.0

    def act(self, obs: np.ndarray) -> int:
        raw = self.unwrapped_env
        movement = raw.platform.movement
        px, py = env_platform_xy(raw)
        sx, sy = env_source_xy(raw)
        step = float(raw.cfg.platform.velocity_ms) * float(raw.cfg.time_step_s)

        # Candidate absolute headings per action (mirrors
        # _closest_heading_action's two movement conventions).
        n = movement.n_actions
        if movement.dof == 2:
            ox, oy = raw.platform.orientation[0], raw.platform.orientation[1]
            current = math.atan2(oy, ox)
            headings = [current + float(movement.action_to_motion(i)[0]) for i in range(n)]
        else:
            headings = [
                math.atan2(movement.action_to_motion(i)[1], movement.action_to_motion(i)[0])
                for i in range(n)
            ]

        best_action, best_key = 0, None
        for i, h in enumerate(headings):
            cx, cy = px + step * math.cos(h), py + step * math.sin(h)
            pl = self._transmission_loss(raw, cx, cy)
            if pl is None:
                # No cheap acoustic field — straight-line oracle fallback.
                bearing = math.atan2(sy - py, sx - px)
                return _closest_heading_action(self.env, bearing)
            pd = self._detection_probability(raw, pl)
            # Maximise P_d; tie-break on decreasing range to source.
            key = (pd, -math.hypot(cx - sx, cy - sy))
            if best_key is None or key > best_key:
                best_key, best_action = key, i
        return int(best_action)


# ── registry ───────────────────────────────────────────────────────────────


BASELINE_POLICIES.register("oracle", lambda env, **kw: OraclePolicy(env, **kw))
BASELINE_POLICIES.register("random", lambda env, **kw: RandomPolicy(env, **kw))
BASELINE_POLICIES.register("transit", lambda env, **kw: TransitPolicy(env, **kw))
BASELINE_POLICIES.register("lawnmower", lambda env, **kw: LawnmowerPolicy(env, **kw))
BASELINE_POLICIES.register("spiral", lambda env, **kw: SpiralPolicy(env, **kw))
BASELINE_POLICIES.register("gradient", lambda env, **kw: GradientPolicy(env, **kw))
BASELINE_POLICIES.register(
    "contact_investigation", lambda env, **kw: ContactInvestigationPolicy(env, **kw)
)
BASELINE_POLICIES.register("random_search", lambda env, **kw: RandomSearchPolicy(env, **kw))
BASELINE_POLICIES.register("bayes_myopic", lambda env, **kw: BayesMyopicPolicy(env, **kw))
BASELINE_POLICIES.register(
    "lawnmower_gradient", lambda env, **kw: LawnmowerGradientPolicy(env, **kw)
)
BASELINE_POLICIES.register("expanding_square", lambda env, **kw: ExpandingSquarePolicy(env, **kw))
BASELINE_POLICIES.register("sector_search", lambda env, **kw: SectorSearchPolicy(env, **kw))
BASELINE_POLICIES.register("barrier_patrol", lambda env, **kw: BarrierPatrolPolicy(env, **kw))
BASELINE_POLICIES.register("greedy_pd", lambda env, **kw: GreedyPdPolicy(env, **kw))


def create_baseline(name: str, env, **params) -> BasePolicy:
    """Instantiate a baseline policy by registry name.

    Built-ins: oracle | random | lawnmower | spiral | gradient |
    lawnmower_gradient | expanding_square | sector_search |
    barrier_patrol | greedy_pd. Plugins register more via
    :data:`marlin.registry.BASELINE_POLICIES`.
    """
    return BASELINE_POLICIES.get(name)(env, **params)
