"""Random streams: one independent generator per named consumer.

Every stochastic part (start positions, sensor noise, navigation error,
message loss, ...) draws from its own stream, derived from the episode seed
and the stream's name. Adding a sensor to one platform therefore never
changes the random numbers any other part sees.
"""

from __future__ import annotations

import hashlib

import numpy as np


class RandomStreams:
    def __init__(self, seed: int | None = None) -> None:
        self._streams: dict[str, np.random.Generator] = {}
        self.reseed(seed)

    def reseed(self, seed: int | None) -> None:
        """Start a new episode. Existing generators are re-seeded in place."""
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1)[0])
        self.seed = int(seed)
        for name, generator in self._streams.items():
            generator.bit_generator.state = self._fresh(name).bit_generator.state

    def _fresh(self, name: str) -> np.random.Generator:
        digest = hashlib.sha256(name.encode()).digest()
        key = int.from_bytes(digest[:8], "little")
        return np.random.default_rng(np.random.SeedSequence([self.seed, key]))

    def get(self, name: str) -> np.random.Generator:
        if name not in self._streams:
            self._streams[name] = self._fresh(name)
        return self._streams[name]
