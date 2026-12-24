"""Passive sonar: listening for the tones other platforms radiate."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from marlin.acoustics.detection import DETECTORS, Detector
from marlin.acoustics.sonar import passive_snr_db
from marlin.sensors.base import SENSORS, Reading, Sensor

if TYPE_CHECKING:
    from marlin.platforms.platform import Platform
    from marlin.world import World


@dataclass(frozen=True)
class Contact:
    """One tone from one platform as received in this step."""

    source_id: str
    frequency_hz: float
    snr_db: float
    detected: bool
    noise_level_db: float = 0.0


@dataclass
class PassiveReading(Reading):
    """All tones in band this step. ``snr_db`` is the strongest of them."""

    snr_db: float = 0.0
    detected: bool = False
    noise_level_db: float = 0.0
    #: Frequency of the strongest tone (0 when nothing is in band).
    frequency_hz: float = 0.0
    contacts: list[Contact] = field(default_factory=list)


@SENSORS.register("passive_sonar")
class PassiveSonar(Sensor):
    """An omnidirectional narrowband receiver.

    For every tone in ``band_hz`` radiated by another platform the sonar
    equation gives ``SNR = SL - PL - NL + AG``, with NL the noise spectrum
    level plus ``10 log10(bandwidth_hz)``, and the detector decides.
    ``snr_noise_db`` adds Gaussian measurement error to each SNR.
    """

    def __init__(
        self,
        detector: Mapping[str, Any] | str = "threshold",
        band_hz: tuple[float, float] | None = None,
        array_gain_db: float = 0.0,
        snr_noise_db: float = 0.0,
        bandwidth_hz: float = 1.0,
    ) -> None:
        self.detector: Detector = DETECTORS.create(detector)
        self.band_hz = None if band_hz is None else (float(band_hz[0]), float(band_hz[1]))
        self.array_gain_db = float(array_gain_db)
        self.snr_noise_db = float(snr_noise_db)
        self.bandwidth_db = 10.0 * float(np.log10(bandwidth_hz))

    def _in_band(self, frequency_hz: float) -> bool:
        return self.band_hz is None or self.band_hz[0] <= frequency_hz <= self.band_hz[1]

    def sense(self, platform: Platform, world: World, rng: np.random.Generator) -> PassiveReading:
        reading = PassiveReading()
        receiver = platform.state.position
        for other in world.platforms.values():
            if other.id == platform.id:
                continue
            offsets = other.tone_offsets_db or [0.0] * len(other.tones)
            for tone, offset in zip(other.tones, offsets, strict=True):
                if not self._in_band(tone.frequency_hz):
                    continue
                loss = world.propagation.loss_db(
                    other.state.position, receiver, tone.frequency_hz, world.time_s
                )
                noise = world.noise.level_db(tone.frequency_hz, receiver, world, rng)
                noise += self.bandwidth_db
                snr = passive_snr_db(tone.level_db + offset, loss, noise, self.array_gain_db)
                if self.snr_noise_db > 0.0:
                    snr += float(rng.normal(0.0, self.snr_noise_db))
                reading.contacts.append(
                    Contact(other.id, tone.frequency_hz, snr, self.detector.decide(snr, rng), noise)
                )
        if reading.contacts:
            strongest = max(reading.contacts, key=lambda c: c.snr_db)
            reading.snr_db = strongest.snr_db
            reading.frequency_hz = strongest.frequency_hz
            reading.noise_level_db = strongest.noise_level_db
            reading.detected = any(c.detected for c in reading.contacts)
        return reading
