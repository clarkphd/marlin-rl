"""The acoustic modem a platform carries: its signal, its error correction and its key."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom

Array = NDArray[np.float64]


@lru_cache(maxsize=8)
def _symbol_error_table(alphabet: int) -> tuple[Array, Array]:
    """Energy per symbol to noise density (dB), and the logarithm of the chance of a wrong symbol.

    The detector compares the envelopes of ``alphabet`` orthogonal signals. The
    right one has the density ``exp(-(u + g)) I0(2 sqrt(u g))`` in its energy
    ``u`` at a ratio ``g``; each other one stays below ``u`` with probability
    ``1 - exp(-u)`` (Proakis and Salehi, Digital Communications, 5th ed.,
    2008, sec. 4.5).
    """
    from scipy.special import ive

    decibels = np.linspace(-40.0, 20.0, 1201)
    ratio = 10.0 ** (decibels / 10.0)
    # The amplitude sqrt(u) is close to normal, so an even grid about its centre is accurate.
    offset = np.linspace(-9.0, 9.0, 3601)
    amplitude = np.sqrt(ratio)[:, None] + offset[None, :]
    amplitude = np.where(amplitude > 0.0, amplitude, 0.0)
    root = np.sqrt(ratio)[:, None]
    density = 2.0 * amplitude * np.exp(-((amplitude - root) ** 2)) * ive(0, 2.0 * amplitude * root)
    beaten = -np.expm1((alphabet - 1) * np.log1p(-np.exp(-np.maximum(amplitude, 1e-6) ** 2)))
    wrong = np.sum(density * beaten, axis=1) * (offset[1] - offset[0])
    return decibels, np.log(np.clip(wrong, 1e-300, 1.0 - 1.0 / alphabet))


@dataclass(frozen=True)
class Modem:
    """Link parameters of an acoustic modem.

    Defaults are typical of a mid-frequency modem for ranges of a few
    kilometres (compare the WHOI Micro-Modem: Freitag et al., Proc.
    OCEANS 2005): binary frequency-shift keying without error correction.

    ``alphabet`` orthogonal signals carry ``log2(alphabet)`` bits each, and
    the receiver needs no phase reference. With ``codeword_symbols`` above
    zero, a block code corrects up to ``code_corrects`` wrong symbols of
    ``code_symbol_bits`` bits in each codeword, which carries
    ``code_data_bits`` of the message; the last codeword is shortened.
    """

    frequency_hz: float = 12_000.0
    source_level_db: float = 180.0
    bandwidth_hz: float = 4_000.0
    #: Bits sent per second, those of the error correction included.
    bit_rate_bps: float = 200.0
    #: Largest packet; longer payloads are refused.
    max_packet_bits: int = 2048
    #: A platform that never sends, or one that never hears.
    transmits: bool = True
    receives: bool = True
    #: Only a receiver with the same key can read a packet. It hears the others and cannot.
    key: str = ""
    #: Bits that the security adds to a packet: nonce, authentication tag, counter.
    security_bits: int = 0
    alphabet: int = 2
    code_symbol_bits: int = 1
    codeword_symbols: int = 0
    code_data_bits: int = 0
    code_corrects: int = 0
    #: Time before the first bit, for synchronisation and the header.
    preamble_s: float = 0.0
    #: Payload sizes the format has; a payload is padded to the next one. Empty: any size.
    frame_bits: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.alphabet < 2 or 2 ** round(np.log2(self.alphabet)) != self.alphabet:
            raise ValueError("a modem's alphabet is a power of two")
        if self.codeword_symbols:
            spare = self.codeword_symbols * self.code_symbol_bits - self.code_data_bits
            if self.code_data_bits < 1 or spare < 0:
                raise ValueError("a codeword must hold its data bits")
            # The Singleton bound: to correct t symbols takes 2 t symbols of parity.
            if 2 * self.code_corrects * self.code_symbol_bits > spare:
                raise ValueError("no code corrects that many symbols with so little parity")

    def frame(self, payload_bits: int) -> int:
        """Bits before error correction: the payload, padding and security."""
        if payload_bits > self.max_packet_bits:
            raise ValueError(
                f"a {payload_bits}-bit packet exceeds the modem's {self.max_packet_bits}"
            )
        size = payload_bits + self.security_bits
        if self.frame_bits:
            fits = [f for f in self.frame_bits if f >= size]
            if not fits:
                raise ValueError(f"no frame of this modem holds {size} bits")
            size = min(fits)
        return size

    def codewords(self, payload_bits: int) -> list[int]:
        """Symbols in each codeword of a packet; without a code, one block of bits."""
        size = self.frame(payload_bits)
        if not self.codeword_symbols:
            return [size]
        spare = self.codeword_symbols * self.code_symbol_bits - self.code_data_bits
        full, rest = divmod(size, self.code_data_bits)
        words = [self.codeword_symbols] * full
        if rest:
            words.append(int(np.ceil((rest + spare) / self.code_symbol_bits)))
        return words

    def duration_s(self, payload_bits: int) -> float:
        """How long a packet occupies the water."""
        bits = sum(self.codewords(payload_bits)) * (
            self.code_symbol_bits if self.codeword_symbols else 1
        )
        return self.preamble_s + bits / self.bit_rate_bps

    def success(self, snr_db: Any, payload_bits: int) -> Array:
        """Chance that a packet is read without error at a ratio in the modem's band."""
        with np.errstate(over="ignore"):
            per_bit = 10.0 ** (np.asarray(snr_db, dtype=float) / 10.0) * (
                self.bandwidth_hz / self.bit_rate_bps
            )
        if self.alphabet == 2:
            bit = 0.5 * np.exp(-per_bit / 2.0)
            carried, symbol = 1, bit
        else:
            carried = round(np.log2(self.alphabet))
            at, log_wrong = _symbol_error_table(self.alphabet)
            decibels = 10.0 * np.log10(np.maximum(per_bit * carried, 1e-30))
            symbol = np.where(decibels > at[-1], 0.0, np.exp(np.interp(decibels, at, log_wrong)))
            bit = symbol * (self.alphabet / 2) / (self.alphabet - 1)
        if not self.codeword_symbols:
            return np.asarray((1.0 - bit) ** self.frame(payload_bits))
        if self.code_symbol_bits == carried:
            wrong = symbol
        else:
            wrong = 1.0 - (1.0 - bit) ** self.code_symbol_bits
        chance = np.ones_like(wrong)
        for symbols in self.codewords(payload_bits):
            chance = chance * binom.cdf(self.code_corrects, symbols, wrong)
        return np.asarray(chance)


#: The bands of the Phorcys trials (Hz): J. Neasham, "Phorcys 1A", Breaking the Surface, 2022.
PHORCYS_BANDS = {
    "stheno": (20_000.0, 28_000.0),
    "euryale": (8_000.0, 12_000.0),
    "medusa": (800.0, 1_500.0),
}


def phorcys(
    band: str, chips: int = 128, source_level_db: float = 190.0, key: str = "", **changes: Any
) -> Modem:
    """A modem with the timing of the open Phorcys V0 long-payload format.

    Known from published sources: the bands; 6 bits on one of 64 orthogonal
    signals of 64 or 128 chips, at one chip per hertz of band; frames of 16,
    32, 64 and 128 bytes; and the duration of each, which this modem
    reproduces (waveform summary in the user manual of the Popoto PMM4511).
    Its security adds no bits, because the keys are placed before the
    mission (Hamilton et al., Procedia Computer Science, 2022).

    Worked out here, not published: the durations fit codewords of 63
    six-bit symbols for each 32 bytes, with two symbols of preamble.
    Assumed: that 32 of each codeword's spare bits are a check, which leaves
    a correction of 7 symbols. The detector is the noncoherent one; the real
    receiver is better than that.
    """
    low, high = PHORCYS_BANDS[band]
    if chips not in (64, 128):
        raise ValueError("the 64-signal modes have 64 or 128 chips")
    width = high - low
    values: dict[str, Any] = {
        "frequency_hz": (low + high) / 2.0,
        "source_level_db": source_level_db,
        "bandwidth_hz": width,
        "bit_rate_bps": 6.0 * width / chips,
        "key": key,
        "alphabet": 64,
        "code_symbol_bits": 6,
        "codeword_symbols": 63,
        "code_data_bits": 256,
        "code_corrects": 7,
        "preamble_s": 256.0 / width,
        "frame_bits": (128, 256, 512, 1024),
    }
    return Modem(**(values | changes))
