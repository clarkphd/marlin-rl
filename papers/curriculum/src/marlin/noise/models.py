"""Ambient noise models.

Built-ins (registered in :data:`marlin.registry.NOISE_MODELS` as
``constant``, ``gaussian``, ``wenz``):

* :class:`ConstantNoise` — fixed spectrum level.
* :class:`GaussianNoise` — white Gaussian perturbation about a mean level.
* :class:`WenzNoise` — the four-source parametric fit (turbulence, shipping,
  wind, thermal) to the Wenz (1962) deep-water ambient spectra of Stojanovic
  and Preisig (2009), with every contribution identified separately (see
  :meth:`WenzNoise.band_levels`).

Any model can additionally be wrapped in
:class:`TemporallyCorrelatedNoise`, a first-order autoregressive (AR(1))
process, by setting ``noise.temporal_correlation`` > 0. This makes the
ambient level evolve smoothly within an episode instead of being white in
time — simulated ambient noise that never changes over time is a known
sim-to-real tell.

All numeric coefficients are named and sourced in
:mod:`marlin.constants`; coefficients whose primary source is unverified
are flagged there and in ``PARAMETERS.md``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from marlin.config.schema import NoiseConfig
from marlin.constants import (
    BEAUFORT_WIND_SPEED_MS,
    WENZ_DEFAULT_JITTER_STD,
    WENZ_SHIPPING_ACTIVITY_SPAN,
    WENZ_SHIPPING_CORNER,
    WENZ_SHIPPING_LEVEL,
    WENZ_SHIPPING_RISE,
    WENZ_SHIPPING_ROLLOFF,
    WENZ_THERMAL_LEVEL,
    WENZ_THERMAL_SLOPE,
    WENZ_TURBULENCE_LEVEL,
    WENZ_TURBULENCE_SLOPE,
    WENZ_WIND_CORNER,
    WENZ_WIND_LEVEL,
    WENZ_WIND_RISE,
    WENZ_WIND_ROLLOFF,
    WENZ_WIND_SPEED_COEFF,
)
from marlin.registry import NOISE_MODELS


class NoiseModel(ABC):
    """Base class for ambient noise models."""

    @abstractmethod
    def sample(self) -> float:
        """Return a noise level sample (dB re 1 µPa²/Hz)."""

    def reset(self) -> None:  # noqa: B027 — optional hook, not abstract
        """Reset any per-episode state (called by ``MarlinEnv.reset``)."""

    def component_levels(self) -> dict[str, float]:
        """Deterministic per-source breakdown of the modelled level (dB).

        Models with a single undifferentiated source report ``{"total": L}``;
        :class:`WenzNoise` reports the shipping and wind contributions
        separately so noise sources are identifiable downstream.
        """
        return {"total": float(self.level)}

    @property
    def level(self) -> float:
        """Deterministic level (dB) with no stochastic perturbation."""
        raise NotImplementedError


class ConstantNoise(NoiseModel):
    """Fixed ambient noise level.

    Parameters
    ----------
    level_db : float
        Constant noise spectrum level (dB re 1 µPa²/Hz).
    """

    def __init__(self, level_db: float = 90.0) -> None:
        self._level = level_db

    @property
    def level(self) -> float:
        return self._level

    # Kept as a plain attribute alias for backward compatibility with
    # callers that set ``noise.level`` directly.
    @level.setter
    def level(self, value: float) -> None:
        self._level = value

    def sample(self) -> float:
        return self._level


class GaussianNoise(NoiseModel):
    """Gaussian-perturbed ambient noise (white in time).

    Parameters
    ----------
    mean_db : float
        Mean noise level (dB).
    std_db : float
        Standard deviation (dB).
    """

    def __init__(
        self,
        mean_db: float = 90.0,
        std_db: float = 3.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.mean = mean_db
        self.std = std_db
        self._rng = rng or np.random.default_rng()

    @property
    def level(self) -> float:
        return self.mean

    def sample(self) -> float:
        return float(self._rng.normal(self.mean, self.std))


def beaufort_wind_speed_ms(sea_state: int) -> float:
    """Mid-range wind speed (m/s) of a Beaufort sea state 0-9."""
    i = int(min(max(sea_state, 0), len(BEAUFORT_WIND_SPEED_MS) - 1))
    return float(BEAUFORT_WIND_SPEED_MS[i])


def wenz_band_levels(
    frequency_hz: float,
    shipping: int = 4,
    sea_state: int = 3,
) -> dict[str, float]:
    """Parametric Wenz (1962) spectrum levels with the four sources identified.

    The fit of Stojanovic and Preisig (2009, Eqs. 4-7) after Coates (1989),
    with ``f`` in kHz, shipping activity ``s`` in [0, 1] and wind speed
    ``w`` in m/s:

    .. math::

        N_t = 17 - 30 \\log_{10} f

        N_s = 40 + 20 (s - 0.5) + 26 \\log_{10} f - 60 \\log_{10} (f + 0.03)

        N_w = 50 + 7.5 \\sqrt{w} + 20 \\log_{10} f - 40 \\log_{10} (f + 0.4)

        N_{th} = -15 + 20 \\log_{10} f

        N = 10 \\log_{10} \\sum 10^{N_i / 10}

    The configuration's shipping index 1-7 maps to ``s = (index - 1) / 6``
    and the Beaufort sea state 0-9 to the mid-range wind speed of that
    Beaufort number (:data:`marlin.constants.BEAUFORT_WIND_SPEED_MS`).
    Shipping dominates below a few hundred hertz and wind above, as in the
    Wenz curves. Coefficients are named in :mod:`marlin.constants`
    (``WENZ_*``).

    Parameters
    ----------
    frequency_hz : float
        Centre frequency (Hz).
    shipping : int
        Shipping density index, 1 (remote) - 7 (heavy traffic).
    sea_state : int
        Beaufort sea state, 0-9.

    Returns
    -------
    dict
        ``{"turbulence", "shipping", "wind", "thermal", "total"}`` in
        dB re 1 µPa²/Hz.
    """
    f = max(float(frequency_hz), 1e-3) / 1000.0            # kHz
    s_act = (float(min(max(shipping, 1), 7)) - 1.0) / 6.0
    w = beaufort_wind_speed_ms(sea_state)
    lf = np.log10(f)
    turbulence = float(WENZ_TURBULENCE_LEVEL) + float(WENZ_TURBULENCE_SLOPE) * lf
    shipping_nl = (
        float(WENZ_SHIPPING_LEVEL)
        + float(WENZ_SHIPPING_ACTIVITY_SPAN) * (s_act - 0.5)
        + float(WENZ_SHIPPING_RISE) * lf
        - float(WENZ_SHIPPING_ROLLOFF) * np.log10(f + float(WENZ_SHIPPING_CORNER))
    )
    wind_nl = (
        float(WENZ_WIND_LEVEL)
        + float(WENZ_WIND_SPEED_COEFF) * np.sqrt(w)
        + float(WENZ_WIND_RISE) * lf
        - float(WENZ_WIND_ROLLOFF) * np.log10(f + float(WENZ_WIND_CORNER))
    )
    thermal = float(WENZ_THERMAL_LEVEL) + float(WENZ_THERMAL_SLOPE) * lf
    parts = np.array([turbulence, shipping_nl, wind_nl, thermal])
    total = 10.0 * np.log10(np.sum(10.0 ** (parts / 10.0)))
    return {
        "turbulence": float(turbulence),
        "shipping": float(shipping_nl),
        "wind": float(wind_nl),
        "thermal": float(thermal),
        "total": float(total),
    }


class WenzNoise(NoiseModel):
    """Wenz (1962) deep-water ambient noise spectrum model.

    Computes the noise level at a given frequency from shipping density and
    sea state with the parametric fit of Stojanovic and Preisig (2009),
    with the four sources identified separately (:meth:`band_levels` /
    :meth:`component_levels`).

    Parameters
    ----------
    shipping : int
        Shipping level 1–7 (low → heavy traffic).
    sea_state : int
        Beaufort sea state 0–9.
    frequency_hz : float
        Centre frequency for the noise estimate.
    jitter_std_db : float
        Standard deviation of the Gaussian perturbation added by
        :meth:`sample` (short-term band-level variability about the
        long-term Wenz mean; assumed value — see
        :data:`marlin.constants.WENZ_DEFAULT_JITTER_STD`).
    """

    def __init__(
        self,
        shipping: int = 4,
        sea_state: int = 3,
        frequency_hz: float = 100.0,
        rng: np.random.Generator | None = None,
        jitter_std_db: float = 1.5,
    ) -> None:
        self.shipping = shipping
        self.sea_state = sea_state
        self.frequency = frequency_hz
        self.jitter_std_db = jitter_std_db
        self._rng = rng or np.random.default_rng()
        self._levels = wenz_band_levels(frequency_hz, shipping, sea_state)
        self._level = self._levels["total"]

    def band_levels(self) -> dict[str, float]:
        """Deterministic ``{"turbulence", "shipping", "wind", "thermal", "total"}`` levels (dB)."""
        return dict(self._levels)

    def component_levels(self) -> dict[str, float]:
        return self.band_levels()

    @property
    def level(self) -> float:
        """Deterministic Wenz noise level (dB re 1 µPa²/Hz), no perturbation.

        Use this for analytic SNR-budget calculations; use ``sample()`` when a
        stochastic realisation of the ambient field is required.
        """
        return self._level

    def sample(self) -> float:
        return float(self._level + self._rng.normal(0, self.jitter_std_db))


class TemporallyCorrelatedNoise(NoiseModel):
    """AR(1) wrapper giving any noise model temporal correlation.

    Successive samples follow a first-order autoregressive process about
    the base model's deterministic level :math:`\\bar{NL}`:

    .. math::

        NL_t = \\bar{NL} + \\varphi\\,(NL_{t-1} - \\bar{NL})
               + \\sqrt{1 - \\varphi^2}\\;(NL^{base}_t - \\bar{NL})

    where :math:`NL^{base}_t` is a fresh draw from the wrapped model and
    :math:`\\varphi \\in [0, 1)` is the per-step correlation coefficient.
    The :math:`\\sqrt{1-\\varphi^2}` factor keeps the stationary variance
    equal to the wrapped model's variance, so enabling correlation does
    not change the long-run noise statistics — only their evolution in
    time. With :math:`\\varphi = 0` this reduces exactly to the wrapped
    model.

    Motivation: ambient noise in simulators is often constant or white in
    time, which practitioners can immediately tell apart from sea data;
    an AR(1) level is the minimal model of a slowly evolving noise field.

    Parameters
    ----------
    base : NoiseModel
        The wrapped model supplying mean level and innovations.
    phi : float
        AR(1) coefficient ``0 <= phi < 1``.
    """

    def __init__(self, base: NoiseModel, phi: float) -> None:
        if not 0.0 <= phi < 1.0:
            raise ValueError(f"temporal_correlation must be in [0, 1), got {phi}")
        self.base = base
        self.phi = phi
        self._previous: float | None = None

    @property
    def level(self) -> float:
        return self.base.level

    def component_levels(self) -> dict[str, float]:
        return self.base.component_levels()

    def reset(self) -> None:
        self.base.reset()
        self._previous = None

    def sample(self) -> float:
        mean = self.base.level
        innovation = self.base.sample() - mean
        if self._previous is None:
            value = mean + innovation
        else:
            value = (
                mean
                + self.phi * (self._previous - mean)
                + float(np.sqrt(1.0 - self.phi**2)) * innovation
            )
        self._previous = value
        return float(value)


# ── factory ───────────────────────────────────────────────────────────


@NOISE_MODELS.register("constant")
def _build_constant(
    config: NoiseConfig, rng: np.random.Generator | None = None
) -> NoiseModel:
    return ConstantNoise(config.level_db)


@NOISE_MODELS.register("gaussian")
def _build_gaussian(
    config: NoiseConfig, rng: np.random.Generator | None = None
) -> NoiseModel:
    return GaussianNoise(config.level_db, config.std_db, rng=rng)


@NOISE_MODELS.register("wenz")
def _build_wenz(
    config: NoiseConfig, rng: np.random.Generator | None = None
) -> NoiseModel:
    return WenzNoise(
        shipping=config.shipping,
        sea_state=config.sea_state,
        frequency_hz=config.frequency_hz,
        rng=rng,
        jitter_std_db=config.wenz_jitter_std_db,
    )


def create_noise(
    config: NoiseConfig,
    rng: np.random.Generator | None = None,
) -> NoiseModel:
    """Instantiate a noise model from config.

    Resolves ``config.model`` against
    :data:`marlin.registry.NOISE_MODELS` and, when
    ``config.temporal_correlation`` > 0, wraps the result in
    :class:`TemporallyCorrelatedNoise`.
    """
    builder = NOISE_MODELS.get(str(config.model))
    model = builder(config, rng)
    if config.temporal_correlation > 0.0:
        model = TemporallyCorrelatedNoise(model, config.temporal_correlation)
    return model
