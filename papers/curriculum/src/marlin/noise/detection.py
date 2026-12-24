"""Detection probability and SNR computations."""

from __future__ import annotations

import numpy as np
from scipy.special import erfc, erfcinv


def compute_snr(
    source_level: float,
    noise_level: float,
    transmission_loss: float,
) -> float:
    """Compute signal-to-noise ratio (dB).

    .. math::

        \\text{SNR} = \\text{SL} - \\text{NL} - \\text{PL}

    Parameters
    ----------
    source_level : float
        Source level (dB re 1 µPa @ 1 m).
    noise_level : float
        Ambient noise level (dB re 1 µPa).
    transmission_loss : float
        One-way transmission loss (dB).

    Returns
    -------
    float
        SNR in dB.
    """
    return source_level - noise_level - transmission_loss


def detection_probability_sigmoid(
    snr: float,
    threshold: float = 12.0,
    slope: float = 1.0,
) -> float:
    """Sigmoid detection probability (paper Eq. 1).

    .. math::

        P_d(\\text{SNR}) = \\frac{1}{1 + \\exp\\bigl(-\\kappa\\,
        (\\text{SNR} - \\text{SNR}_0)\\bigr)}

    where :math:`\\text{SNR}_0` (*threshold*) is the half-detection
    threshold — the SNR at which :math:`P_d = 0.5` — and :math:`\\kappa`
    (*slope*, 1/dB) controls the transition steepness:
    :math:`\\kappa \\to \\infty` recovers the hard threshold, while
    :math:`\\kappa = 1` spreads the 0.12→0.88 transition over ±2 dB.
    Both parameters are scenario configuration
    (``platform.sensor.threshold_db`` / ``platform.sensor.slope``) and are
    recorded in the experiment's config metadata; defaults are documented
    in :mod:`marlin.constants` (DEFAULT_DETECTION_THRESHOLD,
    DEFAULT_SIGMOID_SLOPE).

    Parameters
    ----------
    snr : float
        Signal-to-noise ratio (dB).
    threshold : float
        Half-detection threshold SNR₀ (dB): P_d(SNR₀) = 0.5.
    slope : float
        Sigmoid steepness κ (1/dB).

    Returns
    -------
    float
        Probability ∈ [0, 1].
    """
    return float(1.0 / (1.0 + np.exp(-slope * (snr - threshold))))


def detection_probability_roc(
    snr: float,
    p_fa: float = 1e-4,
    bandwidth_time_product: float = 1.0,
) -> float:
    """ROC-based probability of correct detection :math:`P_{cd}`.

    Gaussian approximation to the energy (square-law) detector that
    integrates ``BT`` independent samples, in the small-signal regime that
    Urick's ``DT = 5 log10(d W / t)`` rests on:

    .. math::

        P_{cd} = Q\\bigl(Q^{-1}(P_{fa}) - \\sqrt{BT}\\; 10^{\\,\\text{SNR}/10}\\bigr),
        \\qquad Q(x) = \\tfrac{1}{2}\\operatorname{erfc}(x/\\sqrt{2}),

    i.e. a detection index :math:`d = BT\\,(S/N)^2` with :math:`S/N` the
    in-band power ratio (*SNR* in dB) [1]_ [2]_. Until 2026-09-16 this
    function used the amplitude ratio :math:`10^{SNR/20}` and a
    :math:`\\sqrt{2}` factor, which is the coherent (matched-filter) ROC,
    not the energy detector the docstring described.

    Parameters
    ----------
    snr : float
        Signal-to-noise ratio (dB).
    p_fa : float
        Probability of false alarm, ∈ (0, 1).
    bandwidth_time_product : float
        Bandwidth × integration time product (≥ 1).

    Returns
    -------
    float
        Probability of correct detection ∈ [0, 1].

    References
    ----------
    .. [1] R.N. McDonough and A.D. Whalen, *Detection of Signals in
       Noise*, 2nd ed., Academic Press, 1995, Ch. 9.
    .. [2] R.J. Urick, *Principles of Underwater Sound*, 3rd ed.,
       McGraw-Hill, 1983, Ch. 12 (detection threshold of the energy
       detector, DT = 5 log10(d W / t)).
    """
    if p_fa <= 0.0 or p_fa >= 1.0:
        raise ValueError(f"p_fa must be in (0, 1), got {p_fa}")
    if bandwidth_time_product < 1.0:
        raise ValueError(
            f"bandwidth_time_product must be >= 1, got {bandwidth_time_product}"
        )

    # Q^-1(p_fa): the normalised threshold for the false-alarm rate
    q_inv_pfa = np.sqrt(2.0) * erfcinv(2.0 * p_fa)

    # In-band signal-to-noise power ratio
    snr_power = 10.0 ** (snr / 10.0)

    # Detection probability, Q(x) = erfc(x / sqrt 2) / 2
    arg = q_inv_pfa - np.sqrt(bandwidth_time_product) * snr_power
    p_cd = float(0.5 * erfc(arg / np.sqrt(2.0)))

    return np.clip(p_cd, 0.0, 1.0)
