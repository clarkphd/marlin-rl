"""The world: the ocean, the air and every platform, advanced together."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from marlin.acoustics.noise import NoiseModel
from marlin.atmosphere.wind import Calm, WindField
from marlin.comms.network import Message, Network
from marlin.core.rng import RandomStreams
from marlin.data.layers import Layer
from marlin.localisation.base import REPORT_BITS, Measurement
from marlin.ocean.base import Ocean
from marlin.platforms.platform import Platform
from marlin.platforms.state import Command, VehicleState
from marlin.propagation.service import PropagationService
from marlin.sensors.base import Reading
from marlin.sensors.passive import PassiveReading


@dataclass(frozen=True)
class News:
    """A report that is newer than what a platform knew of its origin."""

    origin: str
    payload: dict[str, Any]
    #: Platforms that passed it on: 0 for a report heard from its origin.
    hops: int
    #: The platform it was heard from.
    via: str


Readings = dict[str, dict[str, Reading]]


class World:
    """Holds the physical state and advances it one decision step at a time.

    The world knows nothing about tasks, rewards or learning. It moves
    platforms, lets their navigators and sensors work, and returns what
    each sensor read.
    """

    def __init__(
        self,
        ocean: Ocean,
        propagation: PropagationService,
        noise: NoiseModel,
        platforms: list[Platform],
        wind: WindField | None = None,
        time_step_s: float = 60.0,
        confine: bool = True,
        layers: Mapping[str, Layer] | None = None,
        network: Network | None = None,
    ) -> None:
        ids = [p.id for p in platforms]
        if len(set(ids)) != len(ids):
            raise ValueError(f"platform ids must be unique; got {ids}")
        self.ocean = ocean
        self.propagation = propagation
        self.noise = noise
        self.wind = wind or Calm()
        #: Named data layers (currents, biology, ...) any part may sample.
        self.layers: dict[str, Layer] = dict(layers or {})
        self.platforms: dict[str, Platform] = {p.id: p for p in platforms}
        self.time_step_s = float(time_step_s)
        #: Keep platforms inside the horizontal domain by stopping them at its edge.
        self.confine = confine
        self.time_s = 0.0
        self.step_count = 0
        self.random = RandomStreams()
        self.readings: Readings = {}
        #: How platforms exchange messages; ``None`` means they cannot.
        self.network = network
        #: Messages each platform received in the latest step.
        self.inbox: dict[str, list[Message]] = {p.id: [] for p in platforms}
        #: What those messages told each platform that it did not know.
        self.news: dict[str, list[News]] = {p.id: [] for p in platforms}
        #: The newest report each platform holds of each other one.
        self.known: dict[str, dict[str, News]] = {p.id: {} for p in platforms}

    @property
    def agents(self) -> list[str]:
        """Ids of the platforms a policy can control."""
        return [p.id for p in self.platforms.values() if p.controlled]

    def reset(self, seed: int | None = None) -> Readings:
        self.random.reseed(seed)
        self.time_s = 0.0
        self.step_count = 0
        self.ocean.reset(self.random.get("ocean"))
        self.propagation.reset()
        placed: dict[str, Any] = {}
        for platform in self.platforms.values():
            rng = self.random.get(f"placement/{platform.id}")
            position = platform.placement.place(self, placed, rng)
            platform.state = VehicleState(position, heading_rad=platform.placement.heading(rng))
            platform.dynamics.reset(platform.state)
            platform.dynamics.constrain(platform.state, self)
            placed[platform.id] = platform.state.position
            platform.battery_h = platform.endurance_h
            levels = self.random.get(f"tones/{platform.id}")
            platform.tone_offsets_db = [
                float(levels.uniform(-t.level_spread_db, t.level_spread_db)) for t in platform.tones
            ]
            platform.navigator.reset(platform.state, self.random.get(f"navigation/{platform.id}"))
        for platform in self.platforms.values():
            platform.behaviour.reset(platform, self, self.random.get(f"behaviour/{platform.id}"))
            for name, sensor in platform.sensors.items():
                sensor.reset(platform, self, self.random.get(f"sensor/{platform.id}/{name}"))
            for name, estimator in platform.estimators.items():
                estimator.reset(platform, self, self.random.get(f"estimator/{platform.id}/{name}"))
        if self.network is not None:
            self.network.reset()
        self.inbox = {p: [] for p in self.platforms}
        self.news = {p: [] for p in self.platforms}
        self.known = {p: {} for p in self.platforms}
        self.readings = self._sense()
        self._estimate_and_report(0.0)
        return self.readings

    def step(self, actions: Mapping[str, Any] | None = None) -> Readings:
        """Advance by one time step. ``actions`` maps agent ids to actions."""
        actions = actions or {}
        dt = self.time_step_s
        for platform in self.platforms.values():
            if platform.battery_h is not None and platform.battery_h <= 0.0:
                command = Command(speed_m_s=0.0)
            elif platform.actions is not None and platform.id in actions:
                command = platform.actions.command(actions[platform.id], platform.state)
            else:
                rng = self.random.get(f"behaviour/{platform.id}")
                command = platform.behaviour.command(platform, self, rng)
            before = platform.state.copy()
            platform.dynamics.advance(platform.state, command, dt, self)
            if self.confine:
                p = platform.state.position
                p[0] = float(np.clip(p[0], 0.0, self.ocean.x_size))
                p[1] = float(np.clip(p[1], 0.0, self.ocean.y_size))
            if platform.battery_h is not None:
                platform.battery_h -= dt / 3600.0
            platform.navigator.update(
                before,
                platform.state,
                dt,
                platform.dynamics,
                self,
                self.random.get(f"navigation/{platform.id}"),
            )
        self.time_s += dt
        self.step_count += 1
        self.readings = self._sense()
        self._estimate_and_report(dt)
        return self.readings

    def _measurement(self, platform: Platform) -> Measurement | None:
        if platform.report_sensor is None:
            return None
        reading = self.readings[platform.id].get(platform.report_sensor)
        if not isinstance(reading, PassiveReading):
            raise ValueError(
                f"{platform.id}: report_sensor '{platform.report_sensor}' is not a passive sonar"
            )
        return Measurement(
            platform.navigator.position.copy(),
            reading.snr_db,
            reading.detected,
            self.time_s,
            reading.frequency_hz,
            reading.noise_level_db,
        )

    def _estimate_and_report(self, dt: float) -> None:
        """Deliver messages, update on-board estimators, then broadcast reports."""
        if self.network is not None:
            self.inbox = self.network.deliver(self)
            self.news = {p: self._read(p, messages) for p, messages in self.inbox.items()}
        for platform in self.platforms.values():
            own = self._measurement(platform)
            received = [
                Measurement.from_payload(n.payload)
                for n in self.news[platform.id]
                if n.payload.get("kind") == "measurement"
            ]
            for name, estimator in platform.estimators.items():
                rng = self.random.get(f"estimator/{platform.id}/{name}")
                if dt > 0.0:
                    estimator.predict(dt, rng)
                for measurement in ([own] if own is not None else []) + received:
                    estimator.update(measurement, rng)
            # An interval of zero leaves the choice to transmit to the policy.
            due = (
                platform.report_interval > 0
                and self.step_count % platform.report_interval == platform.report_phase
            )
            modem = platform.modem
            if (
                self.network is not None
                and modem is not None
                and modem.transmits
                and own is not None
                and due
            ):
                payload, bits = own.to_payload(), REPORT_BITS
                if platform.relays:
                    payload["passed_on"] = list(self.known[platform.id].values())
                    bits *= self.relay_slots
                self.network.send(self, Message(platform.id, payload, bits, self.time_s))

    @property
    def relay_slots(self) -> int:
        """Reports in a relayed message: one for every platform that sends, filled or not."""
        return sum(p.modem is not None and p.modem.transmits for p in self.platforms.values())

    def _read(self, reader: str, messages: list[Message]) -> list[News]:
        """The reports in these messages that are newer than what ``reader`` knows.

        A report reaches a tracker once, however many ways it arrives.
        """
        heard = [News(m.sender, m.payload, 0, m.sender) for m in messages]
        heard += [
            News(old.origin, old.payload, old.hops + 1, m.sender)
            for m in messages
            for old in m.payload.get("passed_on", ())
        ]
        known, news = self.known[reader], []
        for item in heard:
            last = known.get(item.origin)
            older = last is not None and item.payload["time_s"] <= last.payload["time_s"]
            if item.origin == reader or ("time_s" in item.payload and older):
                continue
            known[item.origin] = item
            news.append(item)
        return news

    def _sense(self) -> Readings:
        return {
            platform.id: {
                name: sensor.sense(platform, self, self.random.get(f"sensor/{platform.id}/{name}"))
                for name, sensor in platform.sensors.items()
            }
            for platform in self.platforms.values()
        }
