"""Solver numerics of the Paper A policy evaluations.

The convergence sweep (``fidelity/convergence.py``) showed that the environment's default
depth step of an eighth of a wavelength is not converged: in shallow water it
is up to 12 dB from a step of a 128th where the loss is below 145 dB and moves
the contact range over gravel by 30 km, and in deep water it is up to 4 dB off
on the interference fringes. A thirty-second is within 1.7 dB of a 128th with
the same contact range at every geometry tested, so every evaluation solves at
a thirty-second.

The absorbing layer below the seabed keeps the environment's default width of
20 wavelengths. The sweep shows the width only changes losses beyond about
145 dB (the 20-wavelength layer is within 0.2 dB of a 320-wavelength one
wherever the loss is below 100 dB), and the policies observe SNR clipped to
0-30 dB, i.e. only losses below SL - NL = 100 dB, so no observation depends
on it. The nine-site propagation comparison, which reports the loss itself,
uses 80 wavelengths (``fidelity.site_statistics.LYRW``).
"""

from __future__ import annotations

DZ_COEFF = 1.0 / 32.0


def converged(cfg: dict) -> dict:
    """The config with the converged depth step (in place; returned for chaining)."""
    cfg.setdefault("propagation", {}).setdefault("pyram", {})["dz_coeff"] = DZ_COEFF
    return cfg
