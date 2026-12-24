"""The localisation task for many environments at once.

:class:`BatchedLocalisation` holds ``n`` independent copies of a scenario
in arrays and advances them together, so one process steps thousands of
environments a second. It applies the same equations as
:class:`~marlin.world.World` and :class:`~marlin.tasks.localise.LocaliseTask`
(``tests/test_batched.py`` checks the two against each other) and reads its
parameters from the parts those build, so a scenario file means the same
thing in both.

It covers the scenarios whose cost is not in a propagation solver, and
refuses the rest with a reason:

* propagation by a closed-form model (spherical or geometric spreading);
* current and wind that are the same across the domain;
* targets that hold position; agents with kinematic dynamics and heading
  or turn actions, no battery limit;
* perfect or dead-reckoning navigation;
* one passive sonar with a threshold detector per agent;
* particle trackers; a perfect or acoustic network, or none.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import log_ndtr

from marlin.acoustics.absorption import ABSORPTION
from marlin.acoustics.detection import ThresholdDetector
from marlin.acoustics.noise import ConstantNoise, WenzNoise
from marlin.atmosphere.wind import Calm, LogLawWind, PowerLawWind
from marlin.comms.network import AcousticNetwork, PerfectNetwork
from marlin.config.scenario import build_world, load_scenario
from marlin.localisation.base import ESTIMATE_BITS, REPORT_BITS
from marlin.localisation.particle import PRIOR_DRAWS, ParticleTracker, reflect
from marlin.localisation.policy import PolicyEstimate
from marlin.ocean.base import Ocean
from marlin.ocean.currents import NoCurrent, TidalCurrent, UniformCurrent
from marlin.platforms.actions import HeadingActions, HeadingDiveActions, TurnActions
from marlin.platforms.behaviour import Hold, Transit
from marlin.platforms.dynamics import Fixed, IdealStep, Kinematic
from marlin.platforms.navigation import DeadReckoning, PerfectNavigation
from marlin.platforms.placement import FixedPlacement, RandomPlacement
from marlin.propagation.band import BandField
from marlin.propagation.base import PropagationModel
from marlin.propagation.service import PerPathPropagation, RangeIndependentPropagation
from marlin.realism import audit
from marlin.sensors.passive import PassiveSonar
from marlin.tasks import observations as terms
from marlin.tasks import rewards
from marlin.tasks.base import TASKS
from marlin.tasks.localise import (
    BeliefMap,
    Estimate,
    LocalisationError,
    LocalisationGain,
    LocaliseTask,
    OwnEstimate,
    OwnPositionGain,
    Reports,
    Standoff,
)

Array = NDArray[np.float64]
Bool = NDArray[np.bool_]


#: log of the normal distribution function on a fine grid. A tracker needs it
#: for every particle at every step without a detection, and a table lookup is
#: several times faster than evaluating it. Nearest-entry error is below 0.005
#: wherever the likelihood exceeds exp(-12), and below 0.04 everywhere.
_CDF_LOW, _CDF_STEP = -40.0, 0.002
_LOG_CDF = log_ndtr(np.arange(_CDF_LOW, 10.0 + _CDF_STEP, _CDF_STEP)).astype(np.float32)


def _log_cdf(x: NDArray[np.float32]) -> NDArray[np.float32]:
    index = ((x - _CDF_LOW) * (1.0 / _CDF_STEP) + 0.5).astype(np.int32)
    np.clip(index, 0, _LOG_CDF.size - 1, out=index)
    return _LOG_CDF[index]


class Unsupported(ValueError):
    """The scenario uses a part the batched environment does not cover."""


def _need(condition: bool, reason: str) -> None:
    if not condition:
        raise Unsupported(f"the batched environment cannot run this scenario: {reason}")


def _wrap(angle: Array) -> Array:
    wrapped = (angle + np.pi) % (2.0 * np.pi) - np.pi
    return np.where(wrapped == -np.pi, np.pi, wrapped)


def _scale(value: Array, low: float, high: float) -> Array:
    return np.clip((value - low) / (high - low), 0.0, 1.0)


class _ProfileSet:
    """Several range-independent sound fields, one per sound speed profile.

    Each environment copy uses the field of the profile drawn for its
    episode. ``rows`` names the copies that the leading axis of the next
    call's arrays runs over.
    """

    by_range_and_depth = True

    def __init__(self, services: list[Any], n: int) -> None:
        self.services = services
        self.index = np.zeros(n, dtype=np.int64)
        self.rows = np.arange(n)

    def loss_many(self, horizontal: Any, transmitter: Any, receiver: Any, frequency: float) -> Any:
        which = self.index[self.rows]
        if np.all(which == which[0]):
            return self.services[int(which[0])].loss_many(
                horizontal, transmitter, receiver, frequency
            )
        horizontal = np.asarray(horizontal)
        out = np.empty(horizontal.shape, dtype=np.float32)

        def part(value: Any, at: Bool) -> Any:
            value = np.asarray(value)
            return value[at] if value.ndim and value.shape[0] == len(at) else value

        for k in np.unique(which):
            at = which == k
            out[at] = self.services[int(k)].loss_many(
                horizontal[at], part(transmitter, at), part(receiver, at), frequency
            )
        return out


class BatchedLocalisation:
    """``n`` copies of a localisation scenario, stepped together.

    The interface is that of :class:`~marlin.train.vector.VectorEnv`:
    ``observe()`` and ``step(actions)`` work on arrays with one row per
    environment, and an environment whose episode ends is reset at once.
    """

    def __init__(self, scenario: str | Path | dict[str, Any], n: int, seed: int = 0) -> None:
        spec = load_scenario(scenario)
        world = build_world(spec)
        task = TASKS.create(spec.task)
        _need(isinstance(task, LocaliseTask), "the task is not 'localise'")
        assert isinstance(task, LocaliseTask)
        self.n = int(n)
        self.rng = np.random.default_rng(seed)
        self._world, self._task = world, task
        self._clutter = 0.0
        self._evidence = np.zeros(0)
        audit(world, task).warn()
        self.dt = world.time_step_s
        self.confine = world.confine
        ocean = world.ocean
        self.ocean = ocean
        self.size = np.array([ocean.x_size, ocean.y_size, ocean.z_size])

        _need(
            isinstance(ocean.current, NoCurrent | UniformCurrent | TidalCurrent),
            "the current varies across the domain",
        )
        _need(
            isinstance(world.wind, Calm | PowerLawWind | LogLawWind),
            "the wind varies across the domain",
        )
        _need(
            isinstance(world.noise, ConstantNoise | WenzNoise) and world.noise._std == 0.0,
            "the noise model is not 'constant' or 'wenz' without scatter",
        )
        _need(
            type(ocean).reset is Ocean.reset,
            "the ocean changes between episodes",
        )
        service = world.propagation
        _need(
            isinstance(service, PerPathPropagation | RangeIndependentPropagation)
            and service.by_range_and_depth,
            "propagation is neither closed-form nor range-independent",
        )
        self._service: Any = service
        self._profiles = [ocean.profile_at(0.0, 0.0)]
        self._profile_set: _ProfileSet | None = None
        if spec.sound_speed_profiles:
            _need(isinstance(service, RangeIndependentPropagation), "profiles without fields")
            services, self._profiles = [], []
            for profile in spec.sound_speed_profiles:
                variant = spec.model_copy(deep=True)
                variant.ocean = {**variant.ocean, "sound_speed": profile}
                other = build_world(variant)
                services.append(other.propagation)
                self._profiles.append(other.ocean.profile_at(0.0, 0.0))
            self._profile_set = _ProfileSet(services, self.n)
            self._service = self._profile_set
        self._model = service.model
        self._absorption = ABSORPTION[service.absorption]

        platforms = list(world.platforms.values())
        self.ids = [p.id for p in platforms]
        self.P = len(platforms)
        self.agent_ids = task.agents(world)
        self.agents = [self.ids.index(a) for a in self.agent_ids]
        self.A = len(self.agents)
        controlled = sorted(p.id for p in platforms if p.controlled)
        _need(sorted(self.agent_ids) == controlled, "some controlled platforms are not agents")
        self.targets = [i for i, p in enumerate(platforms) if task.target_role in p.roles]
        _need(bool(self.targets), f"no platform has the role '{task.target_role}'")

        self._platforms = platforms
        for p in platforms:
            _need(
                isinstance(p.placement, FixedPlacement | RandomPlacement),
                f"{p.id}: placement is not 'fixed' or 'random'",
            )
            _need(
                isinstance(p.navigator, PerfectNavigation | DeadReckoning),
                f"{p.id}: navigator is not 'perfect' or 'dead_reckoning'",
            )
            if not p.controlled:
                _need(
                    isinstance(p.behaviour, Hold | Transit),
                    f"{p.id}: behaviour is not 'hold' or 'transit'",
                )
            if p.controlled:
                _need(
                    isinstance(p.dynamics, Kinematic | IdealStep),
                    f"{p.id}: dynamics are not 'kinematic' or 'ideal'",
                )
                _need(p.dynamics.medium == "water", f"{p.id}: not an underwater vehicle")
                _need(
                    isinstance(p.actions, HeadingActions | TurnActions | HeadingDiveActions),
                    f"{p.id}: actions are not 'heading', 'turn' or 'heading_dive'",
                )
                _need(p.endurance_h is None, f"{p.id}: has a battery limit")
                _need(list(p.sensors) == [task.sonar], f"{p.id}: needs one sensor, '{task.sonar}'")
                sonar = p.sensors[task.sonar]
                _need(isinstance(sonar, PassiveSonar), f"{p.id}: the sensor is not a passive sonar")
                assert isinstance(sonar, PassiveSonar)
                _need(
                    isinstance(sonar.detector, ThresholdDetector),
                    f"{p.id}: the detector is not 'threshold'",
                )
                _need(p.report_sensor == task.sonar, f"{p.id}: report_sensor is not '{task.sonar}'")
                _need(
                    list(p.estimators) == [task.estimator]
                    and isinstance(p.estimators[task.estimator], ParticleTracker | PolicyEstimate),
                    f"{p.id}: needs one particle tracker or policy estimate, '{task.estimator}'",
                )
            else:
                _need(
                    isinstance(p.dynamics, Fixed) or isinstance(p.behaviour, Transit),
                    f"{p.id}: a platform that is not an agent moves other than on a steady course",
                )
                _need(
                    not p.sensors and not p.estimators and p.modem is None,
                    f"{p.id}: a platform that is not an agent carries equipment",
                )
        n_actions = {int(platforms[i].actions.space.n) for i in self.agents}  # type: ignore[union-attr]
        _need(len(n_actions) == 1, "agents have different action sets")
        self.n_actions = n_actions.pop()

        # Tones every sonar can hear: (platform index, frequency, level, noise, absorption).
        origin = np.zeros(3)
        self._tones = []
        self._level_spread = [tone.level_spread_db for p in platforms for tone in p.tones]
        self.level_offset = np.zeros((n, len(self._level_spread)))
        for i, p in enumerate(platforms):
            for tone in p.tones:
                noise = world.noise.level_db(tone.frequency_hz, origin, world, self.rng)
                self._tones.append(
                    (
                        i,
                        tone.frequency_hz,
                        tone.level_db,
                        noise,
                        self._absorption(tone.frequency_hz),
                    )
                )

        self.network = world.network
        self._range_sigma: tuple[float, float] | None = None
        if isinstance(self.network, AcousticNetwork) and self.network.range_sigma_m is not None:
            self._range_sigma = (self.network.range_sigma_m, self.network.range_sigma_fraction)
        # The charts agree at launch (to 1 m) and slip apart by about 3 % of the
        # distance each vehicle covers, a generous figure for dead reckoning.
        self._frame_start = 1.0
        speeds = [
            getattr(p.dynamics, "cruise_speed_m_s", getattr(p.dynamics, "speed_m_s", 0.0))
            for p in world.platforms.values()
            if p.controlled
        ]
        self._frame_walk = (0.03 * max(speeds, default=0.0) * world.time_step_s) ** 2
        _need(
            self.network is None or isinstance(self.network, PerfectNetwork | AcousticNetwork),
            "the network is not 'perfect' or 'acoustic'",
        )
        trackers = [platforms[i].estimators[task.estimator] for i in self.agents]
        kinds = {isinstance(t, PolicyEstimate) for t in trackers}
        _need(len(kinds) == 1, "some agents have trackers and some give their own estimate")
        #: The policy gives the estimate (and chooses when to transmit) itself.
        self.learned = kinds.pop()
        self._profile = ocean.profile_at(0.0, 0.0)
        self._relays = [platforms[i].relays for i in self.agents]
        if any(self._relays):
            _need(self._range_sigma is None, "relaying with ranging between vehicles")
            _need(type(self) is BatchedLocalisation, "relaying with several sources")
            still = all(not isinstance(platforms[i].behaviour, Transit) for i in self.targets)
            _need(still, "relaying about a source that moves: a passed-on report is old")
        everyone = ~np.eye(self.A, dtype=bool)
        self._transmits = np.ones(self.A, dtype=bool)
        self._listens, self._readable = everyone, np.ones((self.A, self.A), dtype=bool)
        if isinstance(self.network, AcousticNetwork):
            self._setup_links(world)

        self._trackers: list[ParticleTracker] = [] if self.learned else trackers  # type: ignore[assignment]
        counts = {t.n for t in self._trackers} or {1}
        _need(len(counts) == 1, "trackers have different numbers of particles")
        self.N = counts.pop()
        moving = {t.max_speed_m_s > 0.0 for t in self._trackers} or {False}
        _need(len(moving) == 1, "some trackers estimate velocity and some do not")
        self.D = 6 if moving.pop() else 4
        for tracker in self._trackers:
            if tracker.model is not None:
                self._closed_form(tracker.model, "a tracker's model")

        self._setup_observation(task)
        self._setup_reward(task)
        self.state_size = 3 * self.P
        self.n_agents = self.A
        self._allocate()
        self._reset(np.ones(self.n, dtype=bool))

    # -- construction ------------------------------------------------------------

    @staticmethod
    def _closed_form(model: PropagationModel, what: str) -> PropagationModel:
        if isinstance(model, BandField):  # read from a table, which a trial call would build
            return model
        _need(model.point_loss(1.0, 0.0, 0.0, 100.0) is not None, f"{what} has no closed form")
        return model

    def _setup_links(self, world: Any) -> None:
        network = self.network
        assert isinstance(network, AcousticNetwork)
        modems = [self._platforms[i].modem for i in self.agents]
        _need(all(m is not None for m in modems), "an agent has no modem")
        self._modems = modems
        if isinstance(network.model, BandField):
            network.model.bind(world.ocean)
        self._link_model = self._closed_form(
            self._model if network.model is None else network.model, "the link"
        )
        absorption = self._absorption if network.model is None else ABSORPTION[network.absorption]
        origin = np.zeros(3)
        self._link_absorption = [absorption(m.frequency_hz) for m in modems]  # type: ignore[union-attr]
        self._link_noise = [
            world.noise.level_db(m.frequency_hz, origin, world, self.rng)  # type: ignore[union-attr]
            + 10.0 * float(np.log10(m.bandwidth_hz))  # type: ignore[union-attr]
            for m in modems
        ]
        # A policy that gives its own estimate sends it in every report: two more numbers.
        one = REPORT_BITS + (ESTIMATE_BITS if self.learned else 0)
        slots = world.relay_slots
        self._report_bits = [one * (slots if r else 1) for r in self._relays]
        try:
            self._duration = np.array(
                [m.duration_s(b) for m, b in zip(modems, self._report_bits, strict=True)]  # type: ignore[union-attr]
            )
        except ValueError as error:
            raise Unsupported(f"a report does not fit in one packet: {error}") from error
        self._transmits = np.array([m.transmits for m in modems])  # type: ignore[union-attr]
        #: [receiver, sender]: who listens, and who of them can read what is sent.
        listens = np.array([[m.receives] * self.A for m in modems])  # type: ignore[union-attr]
        self._listens = listens & self._transmits[None, :] & ~np.eye(self.A, dtype=bool)
        keys = [m.key for m in modems]  # type: ignore[union-attr]
        self._readable = np.array([[r == s for s in keys] for r in keys])
        slowest = float(np.min(self._profile))
        longest = float(np.linalg.norm(self.size)) / slowest + float(self._duration.max())
        _need(longest < self.dt, "a packet can take longer than one step to arrive")

    def _setup_observation(self, task: LocaliseTask) -> None:
        self._obs_terms = task._observation
        supported = (
            terms.Position,
            terms.Heading,
            terms.Snr,
            terms.History,
            terms.SoundSpeedProfile,
            terms.Coverage,
            OwnEstimate,
            Estimate,
            Reports,
            BeliefMap,
        )
        for term in self._obs_terms:
            _need(isinstance(term, supported), f"observation term {type(term).__name__}")
            _need(
                not (self.learned and isinstance(term, BeliefMap | Estimate)),
                f"observation term {type(term).__name__} needs a tracker",
            )
        self.obs_size = int(sum(t.size for t in self._obs_terms))
        self._history_steps = max(
            [t.steps for t in self._obs_terms if isinstance(t, terms.History)], default=0
        )

    def _setup_reward(self, task: LocaliseTask) -> None:
        self._reward_terms = task._reward
        supported = (
            rewards.Step,
            rewards.Event,
            rewards.Detection,
            rewards.NewGround,
            LocalisationGain,
            LocalisationError,
            OwnPositionGain,
            Standoff,
        )
        for _, _, term in self._reward_terms:
            _need(isinstance(term, supported), f"reward term {type(term).__name__}")
            if isinstance(term, LocalisationGain | LocalisationError | Standoff):
                _need(term.target_role == task.target_role, "a reward term has its own target role")
            if isinstance(term, LocalisationGain | LocalisationError):
                _need(term.estimator == task.estimator, "a reward term has its own estimator")

    def _allocate(self) -> None:
        n, P, A = self.n, self.P, self.A
        self.position = np.zeros((n, P, 3))
        self.heading = np.zeros((n, P))
        self.speed = np.zeros((n, P))
        self.nav_position = np.zeros((n, P, 3))
        self.nav_heading = np.zeros((n, P))
        self.heading_error = np.zeros((n, P))
        self.speed_scale = np.zeros((n, P))
        self.time_s = np.zeros(n)
        self.step_count = np.zeros(n, dtype=np.int64)
        self.snr = np.zeros((n, A))
        self.detected = np.zeros((n, A), dtype=bool)
        self.frequency = np.zeros((n, A))
        self.noise = np.zeros((n, A))
        # Tracker state is single precision: a few millimetres in 50 km.
        trackers = max(len(self._trackers), A)  # more than one tracker per agent in subclasses
        self.particles = np.zeros((n, trackers, self.N, self.D), dtype=np.float32)
        # Evidence (log odds) that a belief is worse than the prior, and restarts so far.
        self.against = np.zeros((n, trackers))
        self.restarts = np.zeros((n, trackers), dtype=np.int64)
        self.course = np.zeros((n, P))
        self.weights = np.full((n, trackers, self.N), 1.0 / self.N, dtype=np.float32)
        # Reports broadcast in the latest step, waiting for delivery.
        self.sent = np.zeros((n, A), dtype=bool)
        # x, y, z, snr, detected, time, noise, and the sender's estimate of the target (x, y)
        self.sent_report = np.zeros((n, A, 9))
        self.estimate = np.full((n, A, 2), 0.5)  # as fractions of the domain
        self.transmit = np.zeros((n, A), dtype=bool)
        self.sent_frequency = np.zeros((n, A))
        self.link_success = np.zeros((n, A, A))
        # Ranging between vehicles: the measured distance of each message
        # [receiver, sender], where each agent believed it was when it was sent, and
        # each receiver's estimate of how far the sender's chart has slipped against
        # its own (frame_offset, with its covariance).
        self.sent_range = np.zeros((n, A, A))
        self.sent_nav = np.zeros((n, A, 3))
        self.frame_offset = np.zeros((n, A, A, 2))
        self.frame_cov = np.zeros((n, A, A, 2, 2))
        self.link_arrival = np.zeros((n, A, A))
        self.link_snr = np.zeros((n, A, A))
        #: What became of each message of the previous step, [receiver, sender]: 0 for none
        #: sent or nobody listening, else one more than its place in ``comms.network.FATES``.
        self.fate = np.zeros((n, A, A), dtype=np.int8)
        #: Reports that told an agent something new in this step, [reader, origin].
        self.news = np.zeros((n, A, A), dtype=bool)
        #: Vehicles that passed on what an agent knows of each other one, [reader, origin].
        self.hops = np.zeros((n, A, A), dtype=np.int64)
        # What each sender's latest message passes on, [sender, origin].
        self._carried = np.zeros((n, A, A), dtype=bool)
        self._carried_report = np.zeros((n, A, A, 9))
        self._carried_hops = np.zeros((n, A, A), dtype=np.int64)
        self.read = np.zeros((n, 2), dtype=np.int64)  # new reports, and those passed on
        # What each agent last heard from each other agent.
        self.heard = np.zeros((n, A, A), dtype=bool)
        self.heard_report = np.zeros((n, A, A, 9))
        self.received_report = np.zeros((n, A, A, 9))
        self.inbox = np.zeros((n, A, A), dtype=bool)
        self.history = np.zeros((n, A, max(self._history_steps, 1), 5))
        self.held = np.zeros((n, A), dtype=np.int64)
        self.previous_error = np.zeros((n, A))
        self.previous_own_error = np.zeros((n, A))
        cells = {t.cells for t in self._obs_terms if isinstance(t, terms.Coverage)} | {
            t.cells for _, _, t in self._reward_terms if isinstance(t, rewards.NewGround)
        }
        _need(len(cells) <= 1, "coverage and new-ground terms use different cell counts")
        self._cover_cells = cells.pop() if cells else 1
        self.covered = np.zeros((n, A, self._cover_cells, self._cover_cells), dtype=bool)
        self.new_ground = np.zeros((n, A))
        self.episode_return = np.zeros(n)
        self.messages = np.zeros((n, 3), dtype=np.int64)  # sent, delivered, lost

    # -- physics -------------------------------------------------------------------

    def _drift(self, time_s: Array) -> Array:
        """Current at each environment's time, shape (rows, 3)."""
        current = self.ocean.current
        if isinstance(current, TidalCurrent):
            return np.array([current.velocity(np.zeros(3), float(t)) for t in time_s])
        return np.broadcast_to(current.velocity(np.zeros(3), 0.0), (time_s.size, 3))

    def _floor(self, x: Array, y: Array) -> Array:
        return np.minimum(self.ocean.water_depth(x, y), self.ocean.z_size)

    def _place(self, rows: Bool) -> None:
        count = int(rows.sum())
        ocean = self.ocean
        for i, platform in enumerate(self._platforms):
            placement = platform.placement
            if isinstance(placement, FixedPlacement):
                self.position[rows, i] = placement._position
                self.heading[rows, i] = placement._heading
                continue
            assert isinstance(placement, RandomPlacement)
            m = placement.margin_fraction
            floor = placement.min_separation_fraction * min(ocean.x_size, ocean.y_size)
            others = [
                (self.ids.index(o), max(d, floor)) for o, d in placement.min_separation_m.items()
            ]
            nearest = [(self.ids.index(o), d) for o, d in placement.max_separation_m.items()]
            _need(
                all(j < i for j, _ in others + nearest),
                f"{platform.id}: separation from a later platform",
            )
            x, y = np.zeros(count), np.zeros(count)
            todo = np.ones(count, dtype=bool)
            placed = self.position[rows]
            for _ in range(placement.attempts):
                k = int(todo.sum())
                if k == 0:
                    break
                x[todo] = self.rng.uniform(ocean.x_size * m, ocean.x_size * (1 - m), k)
                y[todo] = self.rng.uniform(ocean.y_size * m, ocean.y_size * (1 - m), k)
                good = ocean.water_depth(x, y) > 0.0
                for j, distance in others:
                    good &= np.hypot(x - placed[:, j, 0], y - placed[:, j, 1]) >= distance
                for j, distance in nearest:
                    good &= np.hypot(x - placed[:, j, 0], y - placed[:, j, 1]) <= distance
                todo &= ~good
            if todo.any():
                raise RuntimeError(f"{platform.id}: no start position found; relax the separation")
            water = self._floor(x, y)
            drawn = self.rng.uniform(*placement.depth_range_m, count)
            depth = np.minimum(drawn, water * placement.shallow_fraction)
            placed[:, i] = np.column_stack([x, y, depth])
            self.position[rows] = placed
            self.heading[rows, i] = (
                self.rng.uniform(-np.pi, np.pi, count) if placement.random_heading else 0.0
            )

    def _move(self, actions: NDArray[np.int64]) -> None:
        dt = self.dt
        drift = self._drift(self.time_s)
        before = self.position.copy()
        for a, i in enumerate(self.agents):
            platform = self._platforms[i]
            dynamics, action_map = platform.dynamics, platform.actions
            if isinstance(dynamics, IdealStep):
                # The commanded heading and pitch take effect at once: one straight leg.
                position = self.position[:, i]
                if isinstance(action_map, HeadingDiveActions):
                    table = np.asarray(action_map._table)
                    heading, pitch = table[actions[:, a], 0], table[actions[:, a], 1]
                elif isinstance(action_map, HeadingActions):
                    heading, pitch = action_map._headings[actions[:, a]], 0.0
                else:
                    assert isinstance(action_map, TurnActions)
                    heading, pitch = self.heading[:, i] + action_map._turns[actions[:, a]], 0.0
                heading = _wrap(heading)
                level = np.cos(pitch) * self.speed[:, i]
                position[:, 0] += (np.cos(heading) * level + drift[:, 0]) * dt
                position[:, 1] += (np.sin(heading) * level + drift[:, 1]) * dt
                position[:, 2] += (np.sin(pitch) * self.speed[:, i] + drift[:, 2]) * dt
                if self.confine:
                    position[:, 0] = np.clip(position[:, 0], 0.0, self.ocean.x_size)
                    position[:, 1] = np.clip(position[:, 1], 0.0, self.ocean.y_size)
                position[:, 2] = np.clip(
                    position[:, 2], 0.0, self._floor(position[:, 0], position[:, 1])
                )
                self.heading[:, i] = heading
                continue
            assert isinstance(dynamics, Kinematic)
            if isinstance(action_map, HeadingActions):
                command = action_map._headings[actions[:, a]]
            else:
                assert isinstance(action_map, TurnActions)
                command = self.heading[:, i] + action_map._turns[actions[:, a]]
            steps = max(int(np.ceil(dt / dynamics.substep_s)), 1)
            h = dt / steps
            limit = dynamics.max_turn_rate * h
            heading, position, speed = self.heading[:, i], self.position[:, i], self.speed[:, i]
            for _ in range(steps):
                heading = _wrap(heading + np.clip(_wrap(command - heading), -limit, limit))
                position[:, 0] += (np.cos(heading) * speed + drift[:, 0]) * h
                position[:, 1] += (np.sin(heading) * speed + drift[:, 1]) * h
                position[:, 2] += drift[:, 2] * h
                position[:, 2] = np.clip(
                    position[:, 2], 0.0, self._floor(position[:, 0], position[:, 1])
                )
            self.heading[:, i] = heading
            if self.confine:
                position[:, 0] = np.clip(position[:, 0], 0.0, self.ocean.x_size)
                position[:, 1] = np.clip(position[:, 1], 0.0, self.ocean.y_size)
        for i, platform in enumerate(self._platforms):
            if platform.controlled or not isinstance(platform.behaviour, Transit):
                continue
            # A straight course at steady speed, turned back at the edge of the domain.
            position, course, speed = self.position[:, i], self.course[:, i], self.speed[:, i]
            east, north = np.cos(course), np.sin(course)
            turn_x = ((position[:, 0] <= 0.0) & (east < 0)) | (
                (position[:, 0] >= self.ocean.x_size) & (east > 0)
            )
            turn_y = ((position[:, 1] <= 0.0) & (north < 0)) | (
                (position[:, 1] >= self.ocean.y_size) & (north > 0)
            )
            east, north = np.where(turn_x, -east, east), np.where(turn_y, -north, north)
            course[:] = np.arctan2(north, east)
            position[:, 0] = np.clip(
                position[:, 0] + (east * speed + drift[:, 0]) * dt, 0.0, self.ocean.x_size
            )
            position[:, 1] = np.clip(
                position[:, 1] + (north * speed + drift[:, 1]) * dt, 0.0, self.ocean.y_size
            )
            self.heading[:, i] = course
        self._navigate(before, drift * dt)

    def _navigate(self, before: Array, drift: Array) -> None:
        dt, rng, n = self.dt, self.rng, self.n
        for i, platform in enumerate(self._platforms):
            navigator = platform.navigator
            after = self.position[:, i]
            if isinstance(navigator, PerfectNavigation):
                self.nav_position[:, i] = after
                self.nav_heading[:, i] = self.heading[:, i]
                continue
            assert isinstance(navigator, DeadReckoning)
            self.heading_error[:, i] += rng.normal(0.0, navigator.heading_walk * np.sqrt(dt), n)
            moving = isinstance(platform.dynamics, Kinematic | IdealStep)
            carried = drift if moving else np.zeros_like(drift)
            altitude = self.ocean.water_depth(after[:, 0], after[:, 1]) - after[:, 2]
            lock = (altitude >= 0.0) & (altitude <= navigator.bottom_lock_range_m)
            through = (after - before[:, i] - carried)[:, :2]
            c, s = np.cos(self.heading_error[:, i]), np.sin(self.heading_error[:, i])
            measured = np.column_stack(
                [c * through[:, 0] - s * through[:, 1], s * through[:, 0] + c * through[:, 1]]
            ) * (1.0 + self.speed_scale[:, i, None])
            measured += np.where(lock[:, None], carried[:, :2], 0.0)
            measured += rng.normal(0.0, navigator.speed_noise_m_s * dt, (n, 2)) / np.sqrt(
                max(dt, 1.0)
            )
            self.nav_position[:, i, :2] += measured
            self.nav_position[:, i, 2] = after[:, 2] + rng.normal(0.0, navigator.depth_noise_m, n)
            self.nav_heading[:, i] = _wrap(self.heading[:, i] + self.heading_error[:, i])
            surfaced = after[:, 2] <= navigator.surface_fix_depth_m
            if surfaced.any():
                fix = after[:, :2] + rng.normal(0.0, navigator.gps_sigma_m, (n, 2))
                self.nav_position[:, i, :2] = np.where(
                    surfaced[:, None], fix, self.nav_position[:, i, :2]
                )

    def _sense(self, rows: Bool) -> None:
        count = int(rows.sum())
        for a, i in enumerate(self.agents):
            sonar = self._platforms[i].sensors[self._task.sonar]
            assert isinstance(sonar, PassiveSonar) and isinstance(sonar.detector, ThresholdDetector)
            receiver = self.position[rows, i]
            best = np.full(count, -np.inf)
            best_frequency = np.zeros(count)
            best_noise = np.zeros(count)
            any_detection = np.zeros(count, dtype=bool)
            for t, (j, frequency, level, noise, _) in enumerate(self._tones):
                if j == i or not sonar._in_band(frequency):
                    continue
                source = self.position[rows, j]
                horizontal = np.hypot(source[:, 0] - receiver[:, 0], source[:, 1] - receiver[:, 1])
                self._using(rows)
                loss = self._service.loss_many(horizontal, source[:, 2], receiver[:, 2], frequency)
                snr = level - loss - (noise + sonar.bandwidth_db) + sonar.array_gain_db
                snr = snr + self.level_offset[rows, t]
                if sonar.snr_noise_db > 0.0:
                    snr = snr + self.rng.normal(0.0, sonar.snr_noise_db, count)
                any_detection |= snr > sonar.detector.threshold_db
                better = snr > best
                best = np.where(better, snr, best)
                best_frequency = np.where(better, frequency, best_frequency)
                best_noise = np.where(better, noise + sonar.bandwidth_db, best_noise)
            heard = np.isfinite(best)
            self.snr[rows, a] = np.where(heard, best, 0.0)
            self.frequency[rows, a] = best_frequency
            self.noise[rows, a] = best_noise
            self.detected[rows, a] = any_detection

    # -- communications --------------------------------------------------------------

    def _deliver(self) -> None:
        """Hand over the reports broadcast in the previous step."""
        A = self.A
        self.inbox[:] = False
        if self.network is None:
            return
        sent = self.sent
        if isinstance(self.network, PerfectNetwork):
            arrives = np.repeat(sent[:, None, :], A, axis=1)
            self.fate = (arrives & ~np.eye(A, dtype=bool)[None]).astype(np.int8)
        else:
            end = self.link_arrival + self._duration[None, None, :]
            collided = np.zeros((self.n, A, A), dtype=bool)
            busy = np.zeros((self.n, A, A), dtype=bool)
            assert isinstance(self.network, AcousticNetwork)
            if self.network.collisions:
                # A platform cannot receive while it transmits ...
                busy = sent[:, :, None] & (self.link_arrival < self._duration[None, :, None])
                # ... and two packets that overlap at a receiver are both lost.
                for s in range(A):
                    for t in range(s + 1, A):
                        overlap = (
                            sent[:, None, s]
                            & sent[:, None, t]
                            & (self.link_arrival[:, :, s] < end[:, :, t])
                            & (self.link_arrival[:, :, t] < end[:, :, s])
                        )
                        collided[:, :, s] |= overlap
                        collided[:, :, t] |= overlap
            lucky = self.rng.random((self.n, A, A)) < self.link_success
            heard = sent[:, None, :] & self._listens[None]
            arrives = heard & ~busy & ~collided & lucky & self._readable[None]
            # In the order of FATES; the first cause that applies.
            self.fate = np.select(
                [~heard, busy, collided, ~lucky, ~self._readable[None]], [0, 4, 3, 2, 5], 1
            ).astype(np.int8)
        arrives = arrives & ~np.eye(A, dtype=bool)[None]
        attempts = sent[:, None, :] & self._listens[None]
        self.inbox = arrives
        self.messages[:, 1] += arrives.sum((1, 2))
        self.messages[:, 2] += (attempts & ~arrives).sum((1, 2))
        if any(self._relays):
            self._read_relayed(arrives)
            return
        self.heard |= arrives
        self.news = arrives
        self.read[:, 0] += arrives.sum((1, 2))
        told = np.repeat(self.sent_report[:, None, :, :], A, axis=1)
        if self._range_sigma is not None:
            self._range_update(arrives)
            # Each receiver moves what it was told onto its own chart.
            told[..., 0:2] -= self.frame_offset
            told[..., 7:9] -= self.frame_offset
        self.received_report = told
        self.heard_report = np.where(arrives[..., None], told, self.heard_report)

    def _read_relayed(self, arrives: Bool) -> None:
        """Each reader keeps the reports that are newer than what it knew of their origin."""
        A, TIME = self.A, 5
        self.news = np.zeros((self.n, A, A), dtype=bool)

        def take(reader: int, origin: int, there: Bool, report: Array, hops: Any) -> None:
            known = self.heard_report[:, reader, origin]
            new = there & (~self.heard[:, reader, origin] | (report[:, TIME] > known[:, TIME]))
            self.heard_report[new, reader, origin] = report[new]
            self.hops[:, reader, origin] = np.where(new, hops, self.hops[:, reader, origin])
            self.heard[:, reader, origin] |= new
            self.news[:, reader, origin] |= new

        for r in range(A):
            for s in range(A):
                if r != s:
                    take(r, s, arrives[:, r, s], self.sent_report[:, s], 0)
            for s in range(A):
                if r == s or not self._relays[s]:
                    continue
                for o in range(A):
                    if o not in (r, s):
                        there = arrives[:, r, s] & self._carried[:, s, o]
                        hops = self._carried_hops[:, s, o] + 1
                        take(r, o, there, self._carried_report[:, s, o], hops)
        self.received_report = self.heard_report
        self.read[:, 0] += self.news.sum((1, 2))
        self.read[:, 1] += (self.news & (self.hops > 0)).sum((1, 2))

    def _range_update(self, arrives: Bool) -> None:
        """Each receiver refines how far each sender's chart has slipped against its own.

        The state is the horizontal offset between the two dead-reckoned
        charts. It grows as a random walk between messages; a measured range
        is compared with the distance between the two reported positions (an
        extended Kalman filter update, one per receiver and sender).
        """
        assert self._range_sigma is not None
        self.frame_cov += self._frame_walk * np.eye(2)
        gap = self.sent_report[:, None, :, :3] - self.sent_nav[:, :, None, :]  # sender - receiver
        # Depths come from pressure, so the vertical part of the range is known.
        level = np.sqrt(np.maximum(self.sent_range**2 - gap[..., 2] ** 2, 1.0))
        between = gap[..., :2] - self.frame_offset
        predicted = np.maximum(np.linalg.norm(between, axis=-1), 1.0)
        H = -between / predicted[..., None]  # (n, A, A, 2)
        PH = np.einsum("nrsij,nrsj->nrsi", self.frame_cov, H)
        sigma = self._range_sigma[0] + self._range_sigma[1] * self.sent_range
        S = np.einsum("nrsi,nrsi->nrs", H, PH) + sigma**2
        K = PH / S[..., None]
        step = K * (level - predicted)[..., None]
        self.frame_offset += np.where(arrives[..., None], step, 0.0)
        shrink = np.einsum("nrsi,nrsj->nrsij", K, PH)
        self.frame_cov -= np.where(arrives[..., None, None], shrink, 0.0)

    def _send(self) -> None:
        """Broadcast this step's measurement from every platform whose turn it is."""
        self.sent[:] = False
        if self.network is None:
            return
        told = self._belief()[0] if self.learned else None
        for a, i in enumerate(self.agents):
            platform = self._platforms[i]
            if platform.report_interval > 0:
                self.sent[:, a] = (
                    self.step_count % platform.report_interval == platform.report_phase
                )
            else:  # the policy chooses
                self.sent[:, a] = self.transmit[:, a]
            self.sent[:, a] &= bool(self._transmits[a])
            if told is not None:
                self.sent_report[:, a, 7:9] = told[:, a, :2]
            self.sent_report[:, a, :3] = self.nav_position[:, i]
            self.sent_report[:, a, 3] = self.snr[:, a]
            self.sent_report[:, a, 4] = self.detected[:, a]
            self.sent_report[:, a, 5] = self.time_s
            self.sent_report[:, a, 6] = self.noise[:, a]
            self.sent_frequency[:, a] = self.frequency[:, a]
        if any(self._relays):
            self._carried = self.heard.copy()
            self._carried_report = self.heard_report.copy()
            self._carried_hops = self.hops.copy()
        self.messages[:, 0] += self.sent.sum(1)
        if not isinstance(self.network, AcousticNetwork):
            return
        for s, i in enumerate(self.agents):
            modem = self._modems[s]
            assert modem is not None
            tx = self.position[:, i]
            for r, j in enumerate(self.agents):
                if r == s:
                    continue
                rx = self.position[:, j]
                horizontal = np.hypot(tx[:, 0] - rx[:, 0], tx[:, 1] - rx[:, 1])
                slant = np.hypot(horizontal, tx[:, 2] - rx[:, 2])
                loss = self._link_model.point_loss_many(
                    horizontal, tx[:, 2], rx[:, 2], modem.frequency_hz
                )
                loss = loss + self._link_absorption[s] * slant / 1e3
                snr = modem.source_level_db - loss - self._link_noise[s]
                if self.network.fading == "rayleigh":
                    snr = snr + 10.0 * np.log10(self.rng.exponential(size=self.n))
                self.link_snr[:, r, s] = snr
                self.link_success[:, r, s] = modem.success(snr, self._report_bits[s])
                speed = 0.5 * (
                    np.interp(tx[:, 2], self.ocean.depths, self._profile)
                    + np.interp(rx[:, 2], self.ocean.depths, self._profile)
                )
                self.link_arrival[:, r, s] = slant / speed
                if self._range_sigma is not None:
                    sigma = self._range_sigma[0] + self._range_sigma[1] * slant
                    self.sent_range[:, r, s] = slant + self.rng.normal(0.0, 1.0, self.n) * sigma
        self.sent_nav = self.nav_position[:, self.agents].copy()

    # -- tracking ----------------------------------------------------------------------

    def _reset_trackers(self, rows: Bool) -> None:
        count = int(rows.sum())
        for a, tracker in enumerate(self._trackers):
            self.particles[rows, a] = self._prior(tracker, (count, self.N))
            self.weights[rows, a] = 1.0 / self.N
        self.against[rows] = 0.0
        self.restarts[rows] = 0

    def _prior(self, tracker: ParticleTracker, shape: tuple[int, int]) -> Array:
        """Particles drawn before any measurement, shape ``shape + (D,)``."""
        low, high = tracker.depth_prior_m
        columns = [
            self.rng.uniform(0.0, self.ocean.x_size, shape),
            self.rng.uniform(0.0, self.ocean.y_size, shape),
            self.rng.uniform(low, min(high, self.ocean.z_size), shape),
            self.rng.normal(tracker.source_level_db, tracker.source_level_sigma_db, shape),
        ]
        if self.D == 6:
            speed = self.rng.uniform(0.0, tracker.max_speed_m_s, shape)
            course = self.rng.uniform(-np.pi, np.pi, shape)
            columns += [speed * np.cos(course), speed * np.sin(course)]
        return np.stack(columns, axis=-1)

    def _log_likelihood(
        self,
        tracker: ParticleTracker,
        particles: NDArray[np.float32],
        report: Array,
        frequency: Array,
        valid: Bool,
    ) -> NDArray[np.float32]:
        """Log probability of each ``valid`` environment's reading under each of its particles."""
        f32 = np.float32
        rx = report[valid, :3].astype(f32)
        snr, detected = report[valid, 3].astype(f32), report[valid, 4] > 0.5
        horizontal = np.hypot(
            particles[:, :, 0] - rx[:, 0, None], particles[:, :, 1] - rx[:, 1, None]
        )
        used = frequency[valid]
        first = float(used[0])
        if np.all(used == first):
            self._using(valid)
            loss = self._tracker_loss(
                tracker, horizontal, particles[:, :, 2], rx[:, 2, None], first
            )
        else:
            loss = np.empty_like(horizontal)
            for f in np.unique(used):
                at = used == f
                self._using(np.flatnonzero(valid)[at])
                loss[at] = self._tracker_loss(
                    tracker, horizontal[at], particles[at, :, 2], rx[at, 2, None], float(f)
                )
        if tracker.noise_level_db is None:
            noise = report[valid, 6].astype(f32)[:, None]
        else:
            noise = f32(tracker.noise_level_db)
        predicted = particles[:, :, 3] - loss - noise
        scale = f32(1.0 / tracker.snr_sigma_db)
        out = np.empty_like(predicted)
        if detected.any():
            hit = (snr[detected, None] - predicted[detected]) * scale
            if self._clutter > 0.0:  # a detection may be a false alarm
                out[detected] = np.log(np.exp(f32(-0.5) * hit * hit) + f32(self._clutter))
            else:
                out[detected] = f32(-0.5) * hit * hit
        if not detected.all():
            quiet = ~detected
            x = (f32(tracker.detection_threshold_db) - predicted) * scale
            out[quiet] = _log_cdf(x if quiet.all() else x[quiet])
        return out

    def _update(self, a: int, valid: Bool, report: Array, frequency: Array) -> None:
        """Take one measurement into agent ``a``'s tracker in the ``valid`` environments."""
        if not valid.any():
            return
        tracker = self._trackers[a]
        everywhere = bool(valid.all())
        f32 = np.float32
        particles = self.particles[:, a] if everywhere else self.particles[valid, a]
        weights = self.weights[:, a] if everywhere else self.weights[valid, a]
        log_likelihood = self._log_likelihood(tracker, particles, report, frequency, valid)
        if tracker.restart_evidence:
            fresh = self._prior(tracker, (particles.shape[0], PRIOR_DRAWS)).astype(f32)
            prior = np.exp(self._log_likelihood(tracker, fresh, report, frequency, valid)).mean(1)
            belief = np.einsum("bn,bn->b", weights, np.exp(log_likelihood))
            ratio = np.log(np.maximum(prior, 1e-30) / np.maximum(belief, 1e-30))
            against = np.maximum(self.against[valid, a] + ratio, 0.0)
            lost = against > np.log(tracker.restart_evidence)
            if lost.any():
                # Worse than knowing nothing: start this belief again from the prior.
                rows = np.flatnonzero(valid)[lost]
                if not everywhere:
                    particles, weights = particles.copy(), weights.copy()
                particles[lost] = self._prior(tracker, (rows.size, self.N)).astype(f32)
                weights[lost] = f32(1.0 / self.N)
                against[lost] = 0.0
                self.restarts[rows, a] += 1
                at = np.zeros(self.n, dtype=bool)
                at[rows] = True
                log_likelihood[lost] = self._log_likelihood(
                    tracker, particles[lost], report, frequency, at
                )
            self.against[valid, a] = against
        log_weights = np.log(weights + f32(1e-30)) + log_likelihood
        peak = log_weights.max(axis=1, keepdims=True)
        log_weights -= peak
        updated = np.exp(log_weights)
        total = updated.sum(axis=1)
        # Probability of the measurement under the belief, for trackers that weigh
        # whether a source exists at all.
        self._evidence = total.astype(np.float64) * np.exp(peak[:, 0].astype(np.float64))
        sound = np.isfinite(total) & (total > 0.0)
        updated /= np.where(sound, total, f32(1.0))[:, None]
        if not sound.all():
            updated[~sound] = weights[~sound]
        effective = 1.0 / np.einsum("bn,bn->b", updated, updated)
        resample = sound & (effective < tracker.resample_fraction * self.N)
        chosen_particles = particles
        if resample.any():
            k = int(resample.sum())
            cumulative = np.cumsum(updated[resample], axis=1, dtype=np.float64)
            cumulative /= cumulative[:, -1:]
            points = (self.rng.random((k, 1)) + np.arange(self.N)[None]) / self.N
            offsets = np.arange(k)[:, None]
            index = np.searchsorted((cumulative + offsets).ravel(), (points + offsets).ravel())
            index = np.minimum(index.reshape(k, self.N) - offsets * self.N, self.N - 1)
            chosen = np.take_along_axis(particles[resample], index[:, :, None], axis=1)
            if tracker.roughening_m > 0.0:
                jitter = self.rng.normal(0.0, tracker.roughening_m, (k, self.N, 2))
                if tracker.roughening_fraction > 0.0:
                    spread = np.sqrt(chosen[:, :, :2].astype(np.float64).var(axis=1).sum(axis=1))
                    scale = np.minimum(
                        1.0, tracker.roughening_fraction * spread / tracker.roughening_m
                    )
                    jitter *= scale[:, None, None]
                chosen[:, :, :2] += jitter.astype(f32)
                np.clip(chosen[:, :, :2], 0.0, self.size[:2].astype(f32), out=chosen[:, :, :2])
            if self.D == 6 and tracker.velocity_roughening_m_s > 0.0:
                chosen[:, :, 4:6] += self.rng.normal(
                    0.0, tracker.velocity_roughening_m_s, (k, self.N, 2)
                ).astype(f32)
            chosen_particles = particles.copy() if not everywhere else particles
            chosen_particles[resample] = chosen
            updated[resample] = f32(1.0 / self.N)
        if everywhere:
            self.weights[:, a] = updated
        else:
            self.particles[valid, a] = chosen_particles
            self.weights[valid, a] = updated

    def _using(self, rows: Any) -> None:
        """Name the environment copies the next sound-field lookup runs over."""
        if self._profile_set is not None:
            rows = np.asarray(rows)
            self._profile_set.rows = np.flatnonzero(rows) if rows.dtype == bool else rows

    def _tracker_loss(
        self,
        tracker: ParticleTracker,
        horizontal: Any,
        depth: Any,
        receiver_depth: Any,
        frequency: float,
    ) -> NDArray[np.float32]:
        low, high = tracker.depth_prior_m
        if low == high:  # one depth for every particle: a scalar lets fields use one row
            depth = np.float32(low)
        if tracker.model is None and not tracker.reciprocal:
            loss = self._service.loss_many(horizontal, depth, receiver_depth, frequency)
            return np.asarray(loss, dtype=np.float32)
        if tracker.model is None:  # the world's propagation, by reciprocity
            loss = self._service.loss_many(horizontal, receiver_depth, depth, frequency)
            return np.asarray(loss, dtype=np.float32)
        loss = tracker.model.point_loss_many(horizontal, depth, receiver_depth, frequency)
        if tracker.absorption != "none":
            slant = np.hypot(horizontal, depth - receiver_depth)
            loss = loss + np.float32(ABSORPTION[tracker.absorption](frequency) / 1e3) * slant
        return np.asarray(loss, dtype=np.float32)

    def _track(self, rows: Bool, moved: bool) -> None:
        """Update every tracker with its own measurement, then the reports received."""
        if not self._trackers:
            return
        for a, i in enumerate(self.agents):
            tracker = self._trackers[a]
            if moved and self.D == 6:
                cloud = self.particles[:, a]
                cloud[..., :2] += cloud[..., 4:6] * np.float32(self.dt)
                reflect(cloud, self.size[:2].astype(np.float32))
            if moved and tracker.process_noise > 0.0:
                jitter = self.rng.normal(
                    0.0, tracker.process_noise * np.sqrt(self.dt), (self.n, self.N, 2)
                ).astype(np.float32)
                self.particles[:, a, :, :2] = np.clip(
                    self.particles[:, a, :, :2] + jitter, 0.0, self.size[:2].astype(np.float32)
                )
            own = np.column_stack(
                [
                    self.nav_position[:, i],
                    self.snr[:, a],
                    self.detected[:, a],
                    self.time_s,
                    self.noise[:, a],
                ]
            )
            self._update(a, rows, own, self.frequency[:, a])
            for s in range(self.A):
                self._update(
                    a,
                    rows & self.news[:, a, s],
                    self.received_report[:, a, s],
                    self.sent_frequency[:, s],
                )

    def _belief(self) -> tuple[Array, Array]:
        """Mean (n, A, 3) and horizontal spread (n, A) of every tracker."""
        if self.learned:
            mean = np.zeros((self.n, self.A, 3))
            mean[..., :2] = self.estimate * self.size[:2]
            return mean, np.zeros((self.n, self.A))
        return self._tracker_belief()

    def _tracker_belief(self) -> tuple[Array, Array]:
        """Mean and horizontal spread of the particle trackers."""
        w, p = self.weights, self.particles
        mean = np.stack([np.einsum("ban,ban->ba", w, p[..., k]) for k in range(3)], axis=-1)
        # Spread from second moments: E|x|^2 - |E x|^2, in double precision at the end.
        second = np.einsum("ban,ban->ba", w, p[..., 0] * p[..., 0] + p[..., 1] * p[..., 1])
        mean = mean.astype(np.float64)
        spread = np.sqrt(
            np.maximum(second.astype(np.float64) - np.sum(mean[..., :2] ** 2, -1), 0.0)
        )
        return mean, spread

    # -- the task ------------------------------------------------------------------------

    def _error(self, mean: Array) -> Array:
        """Horizontal distance from each agent's estimate to the nearest target.

        In the relative frame both are taken from the agent: the estimate from
        where the agent believes it is, the target from where it truly is.
        """
        target = self.position[:, self.targets, :2]
        if self._task.frame == "relative":
            believed = mean[:, :, None, :2] - self.nav_position[:, self.agents, None, :2]
            true = target[:, None, :, :] - self.position[:, self.agents, None, :2]
            return np.asarray(np.linalg.norm(believed - true, axis=-1).min(axis=2))
        return np.asarray(
            np.linalg.norm(mean[:, :, None, :2] - target[:, None, :, :], axis=-1).min(axis=2)
        )

    def _observation(self, mean: Array, spread: Array) -> NDArray[np.float32]:
        parts = []
        own = self.nav_position[:, self.agents]
        for term in self._obs_terms:
            if isinstance(term, terms.Position):
                parts.append(_scale(term.coarse(own[..., :2]), 0.0, term.horizontal_m))
                parts.append(_scale(own[..., 2:3], 0.0, term.depth_m))
            elif isinstance(term, terms.Heading):
                heading = self.nav_heading[:, self.agents]
                if term.encoding == "angle":
                    parts.append(_scale(heading[..., None], -np.pi, np.pi))
                else:
                    parts.append(
                        (np.stack([np.sin(heading), np.cos(heading)], axis=-1) + 1.0) / 2.0
                    )
            elif isinstance(term, terms.Snr):
                snr = (
                    self.snr
                    if not term.detections_only
                    else np.where(self.detected, self.snr, term.low_db)
                )
                parts.append(_scale(snr[..., None], term.low_db, term.high_db))
            elif isinstance(term, terms.SoundSpeedProfile):
                which = (
                    self._profile_set.index
                    if self._profile_set is not None
                    else np.zeros(self.n, dtype=np.int64)
                )
                table = np.stack([term.scaled(self.ocean.depths, p) for p in self._profiles])
                parts.append(np.repeat(table[which][:, None, :], self.A, axis=1))
            elif isinstance(term, terms.Coverage):
                self._mark_covered()
                parts.append(self.covered.reshape(self.n, self.A, -1).astype(np.float64))
            elif isinstance(term, OwnEstimate):
                parts.append(_scale(mean[..., :2] - own[..., :2], -term.range_m, term.range_m))
            elif isinstance(term, Estimate):
                offset = mean[..., :2] - own[..., :2]
                parts.append(_scale(offset, -term.range_m, term.range_m))
                parts.append(_scale(spread[..., None], 0.0, term.range_m))
            elif isinstance(term, Reports):
                parts.append(self._reports(term, own))
            elif isinstance(term, BeliefMap):
                dx = self.particles[..., 0] - own[..., None, 0].astype(np.float32)
                dy = self.particles[..., 1] - own[..., None, 1].astype(np.float32)
                cells = term.cells(dx, dy).reshape(self.n * self.A, self.N)
                cells += np.arange(self.n * self.A)[:, None] * term.size
                mass = np.bincount(
                    cells.ravel(),
                    weights=self.weights.ravel(),
                    minlength=cells.shape[0] * term.size,
                )
                parts.append(mass.reshape(self.n, self.A, term.size))
            elif isinstance(term, terms.History):
                recent = self.history[:, :, -term.steps :]
                level = recent[..., 3:4]
                if term.detections_only:
                    level = np.where(recent[..., 4:5] > 0.5, level, term.low_db)
                if term.relative:
                    moved = recent[..., :2] - own[:, :, None, :2]
                    where = _scale(moved, -term.horizontal_m, term.horizontal_m)
                else:
                    where = _scale(recent[..., :2], 0.0, term.horizontal_m)
                scaled = np.concatenate(
                    [
                        where,
                        _scale(recent[..., 2:3], 0.0, term.depth_m),
                        _scale(level, term.low_db, term.high_db),
                    ],
                    axis=-1,
                )
                # Steps before the start of the episode are zeros, not scaled zeros.
                filled = np.arange(term.steps)[None, :] >= term.steps - self.step_count[:, None]
                scaled = np.where(filled[:, None, :, None], scaled, 0.0)
                parts.append(scaled.reshape(self.n, self.A, -1))
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def _mark_covered(self) -> Array:
        """Add where each agent is, and where reports place its team-mates; count the new squares.

        A square counts for the agent that enters it; one learnt of from a
        report is marked without counting.
        """
        g = self._cover_cells
        rows = np.arange(self.n)

        def cell(xy: Array) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
            scaled = np.clip(xy / self.size[:2], 0.0, 1.0 - 1e-9) * g
            return scaled[:, 0].astype(np.int64), scaled[:, 1].astype(np.int64)

        gained = np.zeros((self.n, self.A))
        for a in range(self.A):
            i, j = cell(self.nav_position[:, self.agents[a], :2])
            gained[:, a] = ~self.covered[rows, a, i, j]
            self.covered[rows, a, i, j] = True
            for s in range(self.A):
                if s != a:
                    i, j = cell(self.heard_report[:, a, s, :2])
                    self.covered[rows, a, i, j] |= self.heard[:, a, s]
        return gained

    def _reports(self, term: Reports, own: Array) -> Array:
        order = sorted(range(self.A), key=lambda a: self.agent_ids[a])
        empty = [0.5, 0.5, 0.0, 1.0, 0.5, 0.5][: term.width]
        out = np.tile(empty, (self.n, self.A, term.count, 1))
        for a in range(self.A):
            mates = [s for s in order if s != a][: term.count]
            for slot, s in enumerate(mates):
                report = self.heard_report[:, a, s]
                row = np.column_stack(
                    [
                        _scale(report[:, :2] - own[:, a, :2], -term.range_m, term.range_m),
                        _scale(
                            np.where(report[:, 4] > 0.5, report[:, 3], term.low_db),
                            term.low_db,
                            term.high_db,
                        ),
                        _scale(self.time_s - report[:, 5], 0.0, term.max_age_s),
                    ]
                )
                if term.estimates:
                    told = _scale(report[:, 7:9] - own[:, a, :2], -term.range_m, term.range_m)
                    row = np.column_stack([row, told])
                out[:, a, slot] = np.where(self.heard[:, a, s, None], row, out[:, a, slot])
        return out.reshape(self.n, self.A, -1)

    def _rewards(self, error: Array, localised: Bool, success: Bool) -> Array:
        total = np.zeros((self.n, self.A))
        for _, weight, term in self._reward_terms:
            if isinstance(term, rewards.Step):
                value = np.full((self.n, self.A), term.value)
            elif isinstance(term, rewards.Event):
                if term.name == "localised":
                    happened = localised
                elif term.name == "success":
                    happened = np.broadcast_to(success[:, None], localised.shape)
                elif term.name == "transmitted":
                    happened = self.sent
                else:
                    happened = np.zeros_like(localised)
                value = np.where(happened, term.value, 0.0)
            elif isinstance(term, rewards.NewGround):
                value = term.value * self.new_ground
            elif isinstance(term, rewards.Detection):
                value = np.where(self.detected, term.value, 0.0)
            elif isinstance(term, LocalisationGain):
                if term.log:
                    value = np.log10(np.maximum(self.previous_error, 1.0) / np.maximum(error, 1.0))
                else:
                    value = (self.previous_error - error) / term.scale_m
            elif isinstance(term, LocalisationError):
                value = -error / term.scale_m
            elif isinstance(term, OwnPositionGain):
                own = self._own_error()
                if term.log:
                    value = np.log10(
                        np.maximum(self.previous_own_error, 1.0) / np.maximum(own, 1.0)
                    )
                else:
                    value = (self.previous_own_error - own) / term.scale_m
            else:
                assert isinstance(term, Standoff)
                target = self.position[:, self.targets, :2]
                agent = self.position[:, self.agents, :2]
                nearest = np.linalg.norm(agent[:, :, None] - target[:, None], axis=-1).min(axis=2)
                value = np.where(nearest < term.distance_m, term.value, 0.0)
            total += weight * value
        if self._task.shared_reward:
            total[:] = total.mean(axis=1, keepdims=True)
        return total

    def own_position(self) -> Array:
        """Each agent's best horizontal position: its dead reckoning moved to the
        average of the team's charts, using the chart offsets it has estimated
        from ranges to its teammates (zero for itself)."""
        return np.asarray(self.nav_position[:, self.agents, :2] + self.frame_offset.mean(axis=2))

    def _own_error(self) -> Array:
        return np.asarray(
            np.linalg.norm(self.own_position() - self.position[:, self.agents, :2], axis=-1)
        )

    # -- episodes ------------------------------------------------------------------------

    def _reset(self, rows: Bool) -> None:
        count = int(rows.sum())
        if count == 0:
            return
        self.time_s[rows] = 0.0
        self.step_count[rows] = 0
        self.estimate[rows] = 0.5
        self.transmit[rows] = False
        self.frame_offset[rows] = 0.0
        self.frame_cov[rows] = self._frame_start * np.eye(2)
        if self._profile_set is not None:
            self._profile_set.index[rows] = self.rng.integers(0, len(self._profiles), count)
        for t, spread in enumerate(self._level_spread):
            self.level_offset[rows, t] = self.rng.uniform(-spread, spread, count)
        self._place(rows)
        for i, platform in enumerate(self._platforms):
            dynamics, navigator = platform.dynamics, platform.navigator
            self.speed[rows, i] = (
                dynamics.cruise_speed_m_s if isinstance(dynamics, Kinematic) else 0.0
            )
            if isinstance(dynamics, IdealStep):
                self.speed[rows, i] = dynamics.speed_m_s
            behaviour = platform.behaviour
            if not platform.controlled and isinstance(behaviour, Transit):
                if behaviour._speed is not None:
                    self.speed[rows, i] = behaviour._speed
                self.course[rows, i] = (
                    behaviour._fixed
                    if behaviour._fixed is not None
                    else self.rng.uniform(-np.pi, np.pi, count)
                )
            self.nav_position[rows, i] = self.position[rows, i]
            self.heading_error[rows, i] = 0.0
            self.speed_scale[rows, i] = 0.0
            if isinstance(navigator, DeadReckoning):
                self.heading_error[rows, i] = self.rng.normal(
                    0.0, navigator.heading_bias_std, count
                )
                self.speed_scale[rows, i] = self.rng.normal(0.0, navigator.speed_scale_std, count)
                if navigator.initial_sigma_m > 0.0:
                    self.nav_position[rows, i, :2] += self.rng.normal(
                        0.0, navigator.initial_sigma_m, (count, 2)
                    )
            self.nav_heading[rows, i] = _wrap(self.heading[rows, i] + self.heading_error[rows, i])
        self._reset_trackers(rows)
        self.sent[rows] = False
        self.inbox[rows] = False
        self.heard[rows] = False
        self.news[rows] = False
        self.hops[rows] = 0
        self.fate[rows] = 0
        self.read[rows] = 0
        self.covered[rows] = False
        self.history[rows] = 0.0
        self.held[rows] = 0
        self.episode_return[rows] = 0.0
        self.messages[rows] = 0
        self._sense(rows)
        self._track(rows, moved=False)
        sent_before, report_before = self.sent.copy(), self.sent_report.copy()
        frequency_before = self.sent_frequency.copy()
        success_before, arrival_before = self.link_success.copy(), self.link_arrival.copy()
        snr_before = self.link_snr.copy()
        range_before, nav_before = self.sent_range.copy(), self.sent_nav.copy()
        counted = self.messages.copy()
        self._send()
        keep = ~rows
        self.sent_range[keep], self.sent_nav[keep] = range_before[keep], nav_before[keep]
        self.sent[keep], self.sent_report[keep] = sent_before[keep], report_before[keep]
        self.sent_frequency[keep] = frequency_before[keep]
        self.link_snr[keep] = snr_before[keep]
        self.link_success[keep], self.link_arrival[keep] = (
            success_before[keep],
            arrival_before[keep],
        )
        self.messages[keep] = counted[keep]
        mean, _ = self._belief()
        self.previous_error[rows] = self._error(mean)[rows]
        self.previous_own_error[rows] = self._own_error()[rows]

    def _pack(
        self, belief: tuple[Array, Array] | None = None
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        mean, spread = belief or self._belief()
        state = (self.position / self.size).reshape(self.n, -1).astype(np.float32)
        return self._observation(mean, spread), np.ones((self.n, self.A), dtype=np.float32), state

    def observe(self) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        return self._pack()

    def step(self, actions: Any) -> tuple[Any, ...]:
        """Advance every environment by one step.

        ``actions`` is ``(n, agents)`` action indices. Where the policy
        gives the estimate itself it is ``(n, agents, 4)``: the action
        index, whether to transmit (above 0.5), and the estimated target
        position as fractions of the domain's width and height.
        """
        everywhere = np.ones(self.n, dtype=bool)
        actions = np.asarray(actions)
        if actions.ndim == 3:
            self.transmit = actions[..., 1] > 0.5
            self.estimate = np.clip(actions[..., 2:4], 0.0, 1.0).astype(np.float64)
            actions = actions[..., 0].astype(np.int64)
        self._move(actions)
        self.time_s += self.dt
        self.step_count += 1
        self._sense(everywhere)
        self._deliver()
        self._track(everywhere, moved=True)
        self._send()

        task = self._task
        mean, spread = self._belief()
        error = self._error(mean)
        localised = (error < task.error_tolerance_m) & (spread < task.spread_tolerance_m)
        self.held = np.where(localised, self.held + 1, 0)
        if self._history_steps:
            self.history = np.roll(self.history, -1, axis=2)
            self.history[:, :, -1, :3] = self.nav_position[:, self.agents]
            self.history[:, :, -1, 3] = self.snr
            self.history[:, :, -1, 4] = self.detected
        success = (self.held >= task.hold_steps).all(axis=1)
        if task.arrival_radius_m is not None:
            # Success is reaching the target, as in a search: any agent within the radius.
            gap = self.position[:, self.agents, None, :] - self.position[:, None, self.targets, :]
            success = (np.linalg.norm(gap, axis=-1) < task.arrival_radius_m).any(axis=(1, 2))
        self.new_ground = self._mark_covered()
        reward = self._rewards(error, localised, success)
        self.previous_error = error
        self.previous_own_error = self._own_error()
        self.episode_return += reward.mean(axis=1)

        out_of_time = ~success & (
            self.step_count >= task.max_steps if task.max_steps is not None else False
        )
        done = success | out_of_time
        final = self._pack((mean, spread))
        summaries = []
        if done.any():
            navigation = np.linalg.norm(
                (self.nav_position - self.position)[:, self.agents, :2], axis=-1
            ).mean(axis=1)
            # How well each receiver knows the slip between its chart and each sender's.
            drift = (self.nav_position - self.position)[:, self.agents, :2]
            true_offset = drift[:, None, :, :] - drift[:, :, None, :]
            miss = np.linalg.norm(self.frame_offset - true_offset, axis=-1)
            slip = miss.sum(axis=(1, 2)) / max(self.A * (self.A - 1), 1)
            own_error = self._own_error().mean(axis=1)
            for b in np.flatnonzero(done):
                summaries.append(
                    {
                        "return": float(self.episode_return[b]),
                        "length": int(self.step_count[b]),
                        "success": float(success[b]),
                        "localisation_error_m": float(error[b].mean()),
                        "belief_spread_m": float(spread[b].mean()),
                        "navigation_error_m": float(navigation[b]),
                        "frame_offset_error_m": float(slip[b]),
                        "own_position_error_m": float(own_error[b]),
                        "transmissions_per_step": float(
                            self.messages[b, 0] / max(self.step_count[b] * self.A, 1)
                        ),
                        "messages_delivered": float(
                            self.messages[b, 1] / max(self.messages[b, 1] + self.messages[b, 2], 1)
                        ),
                        "reports_passed_on": float(self.read[b, 1] / max(self.read[b, 0], 1)),
                    }
                )
            self._reset(done)
            nxt = self._pack()
        else:
            nxt = final
        return (
            nxt,
            reward.astype(np.float32),
            done.astype(np.float32),
            out_of_time.astype(np.float32),
            final,
            summaries,
        )

    def close(self) -> None:
        """Nothing to release; present for the interface shared with ``VectorEnv``."""
