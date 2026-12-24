"""Networks: how a message gets from one platform to the others.

Platforms never read each other's state. What one platform knows of
another arrives as a :class:`Message` through the world's network, which
decides whether, when and to whom each message is delivered.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from marlin.acoustics.absorption import absorption_db
from marlin.core.geometry import horizontal_range, slant_range
from marlin.core.registry import Registry
from marlin.propagation.band import BandField
from marlin.propagation.base import MODELS

if TYPE_CHECKING:
    from marlin.world import World


@dataclass
class Message:
    sender: str
    payload: dict[str, Any]
    size_bits: int
    sent_s: float
    #: Filled in on delivery.
    received_s: float = 0.0
    snr_db: float = float("inf")


#: What can become of a message at one receiver.
ARRIVED, BIT_ERRORS, OVERLAPPED, RECEIVER_SENDING, WRONG_KEY = (
    "arrived",
    "too many bit errors",
    "overlapped another message",
    "receiver was sending",
    "receiver lacks the key",
)
FATES = (ARRIVED, BIT_ERRORS, OVERLAPPED, RECEIVER_SENDING, WRONG_KEY)


@dataclass(frozen=True)
class Record:
    """One message at one receiver, for the log."""

    sent_s: float
    ended_s: float
    sender: str
    receiver: str
    distance_m: float
    snr_db: float
    chance: float
    fate: str


class Network(ABC):
    """Queues messages on ``send`` and hands them out on ``deliver``."""

    def __init__(self) -> None:
        self.sent = 0
        self.delivered = 0
        self.lost = 0
        #: Every message of the episode at every receiver that listens, with what became of it.
        self.log: list[Record] = []

    def reset(self) -> None:
        self.sent = self.delivered = self.lost = 0
        self.log = []

    @abstractmethod
    def send(self, world: World, message: Message) -> None:
        """Broadcast a message from its sender at the world's present time."""

    @abstractmethod
    def deliver(self, world: World) -> dict[str, list[Message]]:
        """Messages that reach each platform by the world's present time."""


NETWORKS: Registry[Network] = Registry("network")


@NETWORKS.register("perfect")
class PerfectNetwork(Network):
    """Every message reaches every other platform at the next step."""

    def __init__(self) -> None:
        super().__init__()
        self._queue: list[Message] = []

    def reset(self) -> None:
        super().reset()
        self._queue = []

    def send(self, world: World, message: Message) -> None:
        self.sent += 1
        self._queue.append(message)

    def deliver(self, world: World) -> dict[str, list[Message]]:
        inbox: dict[str, list[Message]] = {p: [] for p in world.platforms}
        for message in self._queue:
            message.received_s = world.time_s
            for receiver in inbox:
                if receiver != message.sender:
                    inbox[receiver].append(message)
                    self.delivered += 1
                    self.log.append(
                        Record(
                            message.sent_s, world.time_s, message.sender, receiver,
                            0.0, float("inf"), 1.0, ARRIVED,
                        )
                    )  # fmt: skip
        self._queue = []
        return inbox


@dataclass
class _InFlight:
    message: Message
    receiver: str
    arrival_s: float
    end_s: float
    success_probability: float
    snr_db: float
    distance_m: float = 0.0
    readable: bool = True
    overlapped: bool = field(default=False)
    receiver_sending: bool = field(default=False)


@NETWORKS.register("acoustic")
class AcousticNetwork(Network):
    """Broadcast acoustic links between modems.

    For each receiver with a modem the link budget is

        SNR = SL - PL(f) - [NL(f) + 10 log10(B)]

    with PL from the world's propagation service at the modem frequency
    (include absorption there: it dominates at modem frequencies) and NL
    from the world's noise model. :meth:`Modem.success` turns that ratio into
    the chance that a packet is read: for the default modem the bit error
    rate of noncoherent binary FSK, ``0.5 exp(-Eb/N0 / 2)`` with
    ``Eb/N0 = SNR * B / R`` (Proakis and Salehi, Digital Communications,
    5th ed., 2008, sec. 4.5), and every bit has to arrive.

    A platform whose modem does not transmit stays silent; one whose modem
    does not receive hears nothing. A packet made with another key arrives
    and cannot be read, but still collides with others.

    A packet reaches its receiver after the acoustic travel time and
    occupies it for its duration. Modems are half-duplex and
    single-channel: two packets that overlap at a receiver are both lost,
    and a platform cannot receive while it transmits. Positions are taken
    at the time of sending.

    ``fading`` is ``"none"`` (the signal holds its mean level) or
    ``"rayleigh"``: the sum of many paths with independent random phases
    has an exponentially distributed intensity about its mean (I. Dyer, J.
    Acoust. Soc. Am. 48, 337-345, 1970). One draw is made for each packet
    and receiver, with no credit for diversity across the band or for
    error correction.
    """

    def __init__(
        self,
        collisions: bool = True,
        model: Mapping[str, Any] | str | None = None,
        absorption: str = "none",
        range_sigma_m: float | None = None,
        range_sigma_fraction: float = 0.001,
        fading: str = "none",
    ) -> None:
        super().__init__()
        self.collisions = collisions
        if fading not in ("none", "rayleigh"):
            raise ValueError("fading is 'none' or 'rayleigh'")
        self.fading = fading
        #: With a value, every message that arrives also gives the receiver the
        #: distance to the sender, from the travel time between synchronised
        #: clocks. Its error has standard deviation ``range_sigma_m`` plus
        #: ``range_sigma_fraction`` of the distance (the sound speed along the
        #: path is not known exactly). Used by the batched environment.
        self.range_sigma_m = None if range_sigma_m is None else float(range_sigma_m)
        self.range_sigma_fraction = float(range_sigma_fraction)
        #: A closed-form model for the modem band, used instead of the world's
        #: propagation service (a parabolic equation at 12 kHz is not practical).
        self.model = None if model is None else MODELS.create(model)
        self.absorption = absorption
        self._in_flight: list[_InFlight] = []
        self._transmitting: dict[str, tuple[float, float]] = {}

    def reset(self) -> None:
        super().reset()
        self._in_flight = []
        self._transmitting = {}

    def link_snr_db(self, world: World, sender: str, receiver: str) -> float:
        """Signal-to-noise ratio in the modem band from sender to receiver, now."""
        tx, rx = world.platforms[sender], world.platforms[receiver]
        modem = tx.modem
        assert modem is not None
        if self.model is None:
            loss = world.propagation.loss_db(
                tx.state.position, rx.state.position, modem.frequency_hz, world.time_s
            )
        else:
            if isinstance(self.model, BandField):
                self.model.bind(world.ocean)
            a, b = tx.state.position, rx.state.position
            closed = self.model.point_loss(
                horizontal_range(a, b), float(a[2]), float(b[2]), modem.frequency_hz
            )
            if closed is None:
                raise ValueError("the network's own model needs a closed-form loss")
            loss = closed + float(
                absorption_db(self.absorption, modem.frequency_hz, slant_range(a, b))
            )
        noise = world.noise.level_db(
            modem.frequency_hz, rx.state.position, world, world.random.get(f"comms/{receiver}")
        )
        return modem.source_level_db - loss - noise - 10.0 * float(np.log10(modem.bandwidth_hz))

    @staticmethod
    def packet_success(snr_db: float, bandwidth_hz: float, bit_rate_bps: float, bits: int) -> float:
        """The closed form of :meth:`Modem.success` for binary signals without a code."""
        ebn0 = 10.0 ** (snr_db / 10.0) * bandwidth_hz / bit_rate_bps
        bit_error = 0.5 * np.exp(-ebn0 / 2.0)
        return float((1.0 - bit_error) ** bits)

    def send(self, world: World, message: Message) -> None:
        sender = world.platforms[message.sender]
        modem = sender.modem
        if modem is None:
            raise ValueError(f"{message.sender} has no modem")
        if not modem.transmits:
            raise ValueError(f"the modem of {message.sender} only receives")
        duration = modem.duration_s(message.size_bits)
        self.sent += 1
        self._transmitting[message.sender] = (world.time_s, world.time_s + duration)
        for receiver in world.platforms.values():
            if receiver.id == message.sender or receiver.modem is None:
                continue
            if not receiver.modem.receives:
                continue
            snr = self.link_snr_db(world, message.sender, receiver.id)
            if self.fading == "rayleigh":
                gain = world.random.get(f"comms/{receiver.id}").exponential()
                snr += 10.0 * float(np.log10(max(gain, 1e-12)))
            arrival = world.time_s + world.propagation.travel_time_s(
                sender.state.position, receiver.state.position, world.time_s
            )
            self._in_flight.append(
                _InFlight(
                    message=message,
                    receiver=receiver.id,
                    arrival_s=arrival,
                    end_s=arrival + duration,
                    success_probability=float(modem.success(snr, message.size_bits)),
                    snr_db=snr,
                    distance_m=slant_range(sender.state.position, receiver.state.position),
                    readable=receiver.modem.key == modem.key,
                )
            )

    def deliver(self, world: World) -> dict[str, list[Message]]:
        inbox: dict[str, list[Message]] = {p: [] for p in world.platforms}
        if self.collisions:
            self._mark_collisions()
        still: list[_InFlight] = []
        for packet in self._in_flight:
            if packet.end_s > world.time_s:
                still.append(packet)
                continue
            rng = world.random.get(f"comms/{packet.receiver}")
            if packet.receiver_sending:
                fate = RECEIVER_SENDING
            elif packet.overlapped:
                fate = OVERLAPPED
            elif rng.random() >= packet.success_probability:
                fate = BIT_ERRORS
            else:
                fate = ARRIVED if packet.readable else WRONG_KEY
            self.log.append(
                Record(
                    packet.message.sent_s, packet.end_s, packet.message.sender, packet.receiver,
                    packet.distance_m, packet.snr_db, packet.success_probability, fate,
                )
            )  # fmt: skip
            if fate == ARRIVED:
                copy = Message(
                    packet.message.sender,
                    packet.message.payload,
                    packet.message.size_bits,
                    packet.message.sent_s,
                    received_s=packet.end_s,
                    snr_db=packet.snr_db,
                )
                inbox[packet.receiver].append(copy)
                self.delivered += 1
            else:
                self.lost += 1
        self._in_flight = still
        return inbox

    def _mark_collisions(self) -> None:
        for i, a in enumerate(self._in_flight):
            busy = self._transmitting.get(a.receiver)
            if busy is not None and a.arrival_s < busy[1] and busy[0] < a.end_s:
                a.receiver_sending = True
            for b in self._in_flight[i + 1 :]:
                if a.receiver == b.receiver and a.arrival_s < b.end_s and b.arrival_s < a.end_s:
                    a.overlapped = b.overlapped = True
