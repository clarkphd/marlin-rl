"""Named, cited physical constants and modelling parameters.

Every numeric constant that influences MARLIN's physics or default
behaviour lives here as a :class:`Constant` carrying its value, unit,
symbol, plain-language description, and the literature source it comes
from.  Nothing in ``src/marlin`` should contain an unexplained numeric
literal with physical meaning — if you need one, add it here first.

Constants whose numeric provenance has **not** been verified against a
primary source are flagged ``needs_review=True`` and surface in
``PARAMETERS.md`` (generate with ``python -m marlin.constants``) so they
can be audited rather than silently trusted.

Citation policy: only real, checkable references are used. Where no
specific primary source exists for a value (e.g. a numerical guard or a
scenario default), the description says exactly that instead of
hand-waving at "standard values".
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Constant:
    """A named modelling constant with units and provenance."""

    value: float
    unit: str
    symbol: str
    description: str
    source: str
    needs_review: bool = False
    notes: str = ""

    def __float__(self) -> float:
        return float(self.value)


@dataclass(frozen=True)
class BoundedRange:
    """A named [lo, hi] interval with units and provenance."""

    lo: float
    hi: float
    unit: str
    description: str
    source: str
    needs_review: bool = False

    @property
    def bounds(self) -> tuple[float, float]:
        return (self.lo, self.hi)


# ── reference acoustics ───────────────────────────────────────────────

REFERENCE_SOUND_SPEED = Constant(
    value=1500.0,
    unit="m/s",
    symbol="c0",
    description=(
        "Nominal seawater sound speed used for wavelength-based grid sizing "
        "(PE range/depth steps dr = dr_coeff·c0/f) and as the isovelocity "
        "default. Configurable per run via propagation.pyram.grid_reference_speed_ms."
    ),
    source=(
        "Jensen, Kuperman, Porter & Schmidt (2011) Computational Ocean "
        "Acoustics, 2nd ed., Springer — canonical nominal value, §1.1."
    ),
)

SOURCE_LEVEL_REFERENCE_DISTANCE = Constant(
    value=1.0,
    unit="m",
    symbol="r_ref",
    description=(
        "Reference distance of the source-level definition (dB re 1 µPa at "
        "1 m). Also used as the minimum slant-range clamp in spherical "
        "spreading: inside r_ref the far-field PL expression is undefined, "
        "so PL is floored at 0 dB."
    ),
    source=(
        "Urick (1983) Principles of Underwater Sound, 3rd ed., McGraw-Hill, "
        "Ch. 4 — source level referenced to 1 yd/1 m."
    ),
)

SPHERICAL_SPREADING_COEFF = Constant(
    value=20.0,
    unit="dB/decade",
    symbol="k_sph",
    description=(
        "Geometric spreading coefficient: PL = 20·log10(r/r_ref) for "
        "spherical (free-field) spreading."
    ),
    source="Urick (1983) Principles of Underwater Sound, 3rd ed., Ch. 5.",
)

# ── parabolic-equation grid sizing ────────────────────────────────────
#
# PE marching grids are sized from the acoustic wavelength λ = c0/f
# (c0 = REFERENCE_SOUND_SPEED unless overridden). The split-step Padé
# method tolerates range steps of many wavelengths — that is its design
# advantage (Collins 1993), and the canonical RAM verification case
# itself marches at Δr = 500 m ≈ 16.7λ at 50 Hz — so MARLIN's 2λ
# default is conservative in range. Accuracy is governed mainly by the
# depth step: with the defaults below, the canonical-case mean absolute
# difference from the RAM reference solution is 0.13 dB (grid-
# convergence level; see tests/spec/test_propagation_spec.py), versus
# < 1e-3 dB when MARLIN runs on the reference case's own grid.

DEFAULT_PE_RANGE_STEP = Constant(
    value=2.0,
    unit="wavelengths",
    symbol="Δr/λ",
    description=(
        "Default PE range step in wavelengths (propagation.pyram."
        "dr_coeff): dr = 2·c0/f. Conservative relative to the split-step "
        "Padé method's multi-wavelength tolerance — the canonical RAM "
        "verification case marches at ≈16.7λ."
    ),
    source=(
        "Collins (1993) JASA 93(4):1736–1742 — split-step Padé permits "
        "range steps far larger than competing PE schemes; Jensen, "
        "Kuperman, Porter & Schmidt (2011) Computational Ocean "
        "Acoustics, 2nd ed., Ch. 6 (PE numerical implementation)."
    ),
)

DEFAULT_PE_DEPTH_STEP = Constant(
    value=0.125,
    unit="wavelengths",
    symbol="Δz/λ",
    description=(
        "Default PE depth step in wavelengths (propagation.pyram."
        "dz_coeff): dz = c0/(8f). The depth grid is the accuracy-"
        "sensitive dimension of the split-step Padé march; λ/8 gives "
        "0.13 dB mean agreement with the RAM reference on the canonical "
        "case (the reference grid itself uses λ/15)."
    ),
    source=(
        "Jensen, Kuperman, Porter & Schmidt (2011) Computational Ocean "
        "Acoustics, 2nd ed., Ch. 6; agreement measured against the RAM "
        "reference case of Collins (1993) — see "
        "tests/spec/test_propagation_spec.py."
    ),
)

DEFAULT_PE_PADE_TERMS = Constant(
    value=8.0,
    unit="–",
    symbol="n_p",
    description=(
        "Default number of Padé terms in the split-step PE propagator "
        "(propagation.pyram.np). More terms admit larger stable range "
        "steps; 8 is conservative for the 2λ default step (the original "
        "RAM test input uses 6–8 terms at ≈16.7λ)."
    ),
    source="Collins (1993) JASA 93(4):1736–1742, Eq. (4) (Padé expansion).",
)

# ── Munk (1974) canonical profile ─────────────────────────────────────

MUNK_CHANNEL_AXIS_DEPTH = Constant(
    value=1300.0,
    unit="m",
    symbol="z1",
    description="Sound-channel (SOFAR) axis depth of the canonical Munk profile.",
    source="Munk (1974) JASA 55(2):220–226, Eq. (9).",
)

MUNK_AXIS_SOUND_SPEED = Constant(
    value=1500.0,
    unit="m/s",
    symbol="c1",
    description="Sound speed at the channel axis of the canonical Munk profile.",
    source="Munk (1974) JASA 55(2):220–226.",
)

MUNK_PERTURBATION_EPSILON = Constant(
    value=7.37e-3,
    unit="–",
    symbol="ε",
    description="Dimensionless perturbation coefficient of the Munk profile.",
    source="Munk (1974) JASA 55(2):220–226, Eq. (10).",
)

# ── ambient noise (parametric Wenz curves) ────────────────────────────
#
# MARLIN's WenzNoise uses the four-source parametric fit to the Wenz (1962)
# deep-water ambient-noise spectra given by Stojanovic and Preisig (2009,
# IEEE Commun. Mag. 47(1):84-89, Eqs. 4-7) after Coates (1989, Underwater
# Acoustic Systems, Macmillan), with f in kHz, shipping activity s in
# [0, 1] and wind speed w in m/s:
#
#   turbulence:  N_t  = 17 - 30 log10 f
#   shipping:    N_s  = 40 + 20 (s - 0.5) + 26 log10 f - 60 log10 (f + 0.03)
#   wind/sea:    N_w  = 50 + 7.5 sqrt(w)   + 20 log10 f - 40 log10 (f + 0.4)
#   thermal:     N_th = -15 + 20 log10 f
#   total:       10 log10 (sum of 10^(N/10))
#
# The configuration's shipping index 1-7 maps to s = (index - 1) / 6 and the
# Beaufort sea state 0-9 to the mid-range wind speed of that Beaufort number.
# Until 2026-09-16 the model was a two-term fit (76 dB at 10 Hz for shipping
# with -20 dB/decade, 44 dB at 1 kHz for wind with sqrt(21 SS) and
# -17 dB/decade) whose coefficients had no located source; against the
# Knudsen/Wenz curves its wind term was 8-17 dB low at sea states 3-6 and
# its shipping term peaked at the wrong frequency.
WENZ_TURBULENCE_LEVEL = Constant(
    value=17.0,
    unit="dB re 1 µPa²/Hz",
    symbol="N_t(1 kHz)",
    description="Turbulence-noise spectrum level at 1 kHz; the term falls at 30 dB/decade.",
    source=(
        "Stojanovic and Preisig (2009) IEEE Commun. Mag. 47(1):84–89, Eq. (4), "
        "after Coates (1989)."
    ),
)
WENZ_TURBULENCE_SLOPE = Constant(
    value=-30.0,
    unit="dB/decade",
    symbol="m_t",
    description="Spectral slope of the turbulence term.",
    source="Stojanovic and Preisig (2009), Eq. (4).",
)
WENZ_SHIPPING_LEVEL = Constant(
    value=40.0,
    unit="dB re 1 µPa²/Hz",
    symbol="N_s,0",
    description=(
        "Shipping-noise level constant of the parametric fit "
        "(s = 0.5 at 1 kHz before the frequency terms)."
    ),
    source="Stojanovic and Preisig (2009), Eq. (5), after Coates (1989).",
)
WENZ_SHIPPING_ACTIVITY_SPAN = Constant(
    value=20.0,
    unit="dB",
    symbol="ΔN_s",
    description=(
        "Change in shipping level from light (s = 0) to heavy (s = 1) activity: "
        "N_s contains 20 (s - 0.5). The configuration's shipping index 1-7 maps to "
        "s = (index - 1) / 6."
    ),
    source="Stojanovic and Preisig (2009), Eq. (5).",
)
WENZ_SHIPPING_RISE = Constant(
    value=26.0,
    unit="dB/decade",
    symbol="m_s,1",
    description="Low-frequency rise of the shipping term (26 log10 f).",
    source="Stojanovic and Preisig (2009), Eq. (5).",
)
WENZ_SHIPPING_ROLLOFF = Constant(
    value=60.0,
    unit="dB/decade",
    symbol="m_s,2",
    description="Roll-off of the shipping term above its corner (-60 log10 (f + 0.03)).",
    source="Stojanovic and Preisig (2009), Eq. (5).",
)
WENZ_SHIPPING_CORNER = Constant(
    value=0.03,
    unit="kHz",
    symbol="f_s,c",
    description="Corner frequency of the shipping term; the term peaks near 23 Hz.",
    source="Stojanovic and Preisig (2009), Eq. (5).",
)
WENZ_WIND_LEVEL = Constant(
    value=50.0,
    unit="dB re 1 µPa²/Hz",
    symbol="N_w,0",
    description="Wind-noise level constant of the parametric fit.",
    source="Stojanovic and Preisig (2009), Eq. (6), after Coates (1989).",
)
WENZ_WIND_SPEED_COEFF = Constant(
    value=7.5,
    unit="dB per sqrt(m/s)",
    symbol="k_w",
    description="Wind-speed dependence of the wind term, 7.5 sqrt(w) with w in m/s.",
    source="Stojanovic and Preisig (2009), Eq. (6).",
)
WENZ_WIND_RISE = Constant(
    value=20.0,
    unit="dB/decade",
    symbol="m_w,1",
    description="Low-frequency rise of the wind term (20 log10 f).",
    source="Stojanovic and Preisig (2009), Eq. (6).",
)
WENZ_WIND_ROLLOFF = Constant(
    value=40.0,
    unit="dB/decade",
    symbol="m_w,2",
    description="Roll-off of the wind term above its corner (-40 log10 (f + 0.4)).",
    source="Stojanovic and Preisig (2009), Eq. (6).",
)
WENZ_WIND_CORNER = Constant(
    value=0.4,
    unit="kHz",
    symbol="f_w,c",
    description="Corner frequency of the wind term.",
    source="Stojanovic and Preisig (2009), Eq. (6).",
)
WENZ_THERMAL_LEVEL = Constant(
    value=-15.0,
    unit="dB re 1 µPa²/Hz",
    symbol="N_th(1 kHz)",
    description="Thermal-noise spectrum level at 1 kHz; the term rises at 20 dB/decade.",
    source="Stojanovic and Preisig (2009), Eq. (7).",
)
WENZ_THERMAL_SLOPE = Constant(
    value=20.0,
    unit="dB/decade",
    symbol="m_th",
    description="Spectral slope of the thermal term.",
    source="Stojanovic and Preisig (2009), Eq. (7).",
)
#: Mid-range wind speed (m/s) of each Beaufort number 0-9, used to map the
#: configuration's sea state to the wind speed of the parametric fit.
BEAUFORT_WIND_SPEED_MS: tuple[float, ...] = (
    0.1,
    0.9,
    2.45,
    4.45,
    6.7,
    9.35,
    12.3,
    15.5,
    18.95,
    22.6,
)
BEAUFORT_WIND_SPEED_SOURCE = (
    "World Meteorological Organization Beaufort scale (mid-points of the wind-speed "
    "ranges 0-0.2, 0.3-1.5, 1.6-3.3, 3.4-5.4, 5.5-7.9, 8.0-10.7, 10.8-13.8, 13.9-17.1, "
    "17.2-20.7, 20.8-24.4 m/s)."
)
WENZ_DEFAULT_JITTER_STD = Constant(
    value=1.5,
    unit="dB",
    symbol="σ_NL",
    description=(
        "Default standard deviation of the per-sample Gaussian perturbation "
        "added to the deterministic Wenz level by WenzNoise.sample(). "
        "Configurable via noise.wenz_jitter_std_db."
    ),
    source=(
        "Assumed value — represents short-term band-level variability about "
        "the long-term Wenz mean; no primary source."
    ),
    needs_review=True,
)

DEFAULT_AMBIENT_NOISE_LEVEL = Constant(
    value=90.0,
    unit="dB re 1 µPa²/Hz",
    symbol="NL",
    description=(
        "Default constant ambient-noise spectrum level (noise.level_db). "
        "A deliberately conservative (high) figure: the Wenz parametric "
        "model at 100 Hz, shipping 4, sea state 3 gives ≈ 68 dB, so the "
        "default suppresses detection range relative to a quiet site. "
        "Site-specific work should configure the Wenz model instead."
    ),
    source=(
        "Scenario default, bounded by the Wenz (1962) spectra envelope; not a measured value."
    ),
    needs_review=True,
)

# ── source defaults ───────────────────────────────────────────────────

DEFAULT_SOURCE_LEVEL = Constant(
    value=190.0,
    unit="dB re 1 µPa @ 1 m",
    symbol="SL",
    description=(
        "Default broadband source level: a loud surface vessel. Modern "
        "commercial ships radiate 177–188 dB broadband, so 190 dB is a "
        "conservative loud-target upper bound giving a maximum detection "
        "range."
    ),
    source=(
        "McKenna, Ross, Wiggins & Hildebrand (2012) JASA 131(1):92–103 — "
        "measured container-ship/tanker source levels."
    ),
)

# ── detection defaults ────────────────────────────────────────────────

DEFAULT_DETECTION_THRESHOLD = Constant(
    value=12.0,
    unit="dB",
    symbol="SNR0",
    description=(
        "Default 50 %-detection threshold (sigmoid centre / hard-threshold "
        "level). This is the scenario operating point, not a physical "
        "constant: the paper experiments use 10 dB. The detection-"
        "threshold concept (DT in the sonar equation) follows Urick."
    ),
    source=(
        "Urick (1983) Principles of Underwater Sound, 3rd ed., Ch. 12 "
        "(detection threshold); numeric default is a scenario choice "
        "recorded in configuration."
    ),
)

DEFAULT_SIGMOID_SLOPE = Constant(
    value=1.0,
    unit="1/dB",
    symbol="κ",
    description=(
        "Default steepness of the sigmoid detection model "
        "P_d(SNR) = 1/(1 + exp(−κ(SNR − SNR0))). κ→∞ recovers the hard "
        "threshold; κ ≈ 1 gives a ±2 dB soft transition band."
    ),
    source=(
        "Model parameter (paper Eq. 1); value is the scenario default recorded in configuration."
    ),
)

DEFAULT_ROC_PFA = Constant(
    value=1e-4,
    unit="–",
    symbol="P_fa",
    description=("Default false-alarm probability of the ROC (energy-detector) sensor model."),
    source=(
        "Scenario default; energy-detector ROC model after McDonough and Whalen (1995) "
        "Detection of Signals in Noise, 2nd ed., Ch. 9."
    ),
)

DEFAULT_SNR_MEASUREMENT_NOISE_STD = Constant(
    value=1.0,
    unit="dB",
    symbol="σ_SNR",
    description=(
        "Default standard deviation of Gaussian measurement noise added to "
        "the SNR by the stochastic threshold sensor. Configurable via "
        "platform.sensor.snr_noise_std_db."
    ),
    source="Assumed value — sensor measurement uncertainty; no primary source.",
    needs_review=True,
)

# ── Fisher information reward term ────────────────────────────────────

FISHER_FINITE_DIFFERENCE_STEP = Constant(
    value=200.0,
    unit="m",
    symbol="h",
    description=(
        "Half-step of the central finite differences that give the SNR "
        "gradient in the Fisher information reward term. Configurable via "
        "the fisher_information component's step_m parameter."
    ),
    source=(
        "Assumed value — carried over from MARLIN 2; of the order of one "
        "500 m platform step and above the PE range step. No primary source."
    ),
    needs_review=True,
)

FISHER_SNR_NOISE_STD = Constant(
    value=5.0,
    unit="dB",
    symbol="σ_FI",
    description=(
        "Standard deviation of the SNR measurement noise assumed by the "
        "Fisher information reward term (variance 25 dB²). Configurable via "
        "the fisher_information component's noise_std_db parameter."
    ),
    source=(
        "Assumed value — carried over from MARLIN 2; no primary source. "
        "Model: scalar Gaussian observation, Kay (1993) Estimation Theory §3.9."
    ),
    needs_review=True,
)

# ── bathymetry defaults ───────────────────────────────────────────────

MIN_WATER_DEPTH = Constant(
    value=10.0,
    unit="m",
    symbol="z_min",
    description=(
        "Numerical floor applied to generated bathymetry so the water "
        "column never degenerates to zero depth (keeps PE solvers stable)."
    ),
    source="Numerical guard; no physical source.",
)

DEFAULT_SEAMOUNT_HEIGHT = Constant(
    value=1500.0,
    unit="m",
    symbol="h_sm",
    description=(
        "Default peak height of the Gaussian seamount bathymetry scenario. "
        "Configurable via ocean.bathymetry.seamount.height_m."
    ),
    source="Scenario default; no physical source.",
    needs_review=True,
)

DEFAULT_SEAMOUNT_SIGMA = Constant(
    value=3000.0,
    unit="m",
    symbol="σ_sm",
    description=(
        "Default Gaussian width of the seamount scenario. Configurable via "
        "ocean.bathymetry.seamount.sigma_m."
    ),
    source="Scenario default; no physical source.",
    needs_review=True,
)

# ── seabed sediment ───────────────────────────────────────────────────

SEDIMENT_GRADIENT_TERRIGENOUS = Constant(
    value=1.3,
    unit="1/s",
    symbol="g_b",
    description=(
        "Sea-floor sound-speed gradient of terrigenous (turbidite) sediment, "
        "used by the 'terrigenous' preset of ocean.sediment.gradient: the "
        "sediment sound speed rises by this many m/s per metre of burial "
        "over the first SEDIMENT_GRADIENT_LAYER_M below the seabed."
    ),
    source=(
        "Hamilton (1979) J. Acoust. Soc. Am. 65(4):909-922, sea-floor "
        "gradient of turbidites (1.3 1/s; 0.8 1/s averaged over 0-1000 m)."
    ),
)

SEDIMENT_GRADIENT_SILICEOUS = Constant(
    value=0.9,
    unit="1/s",
    symbol="g_b",
    description=(
        "Sea-floor sound-speed gradient of siliceous (diatomaceous and "
        "radiolarian) sediment, used by the 'siliceous' preset of "
        "ocean.sediment.gradient."
    ),
    source=(
        "Hamilton (1979) J. Acoust. Soc. Am. 65(4):909-922, sea-floor "
        "gradient of siliceous sediment (0.9 1/s; 0.6 1/s over 0-1000 m)."
    ),
)

SEDIMENT_GRADIENT_CALCAREOUS = Constant(
    value=1.9,
    unit="1/s",
    symbol="g_b",
    description=(
        "Sea-floor sound-speed gradient of calcareous sediment, used by the "
        "'calcareous' preset of ocean.sediment.gradient."
    ),
    source=(
        "Hamilton (1979) J. Acoust. Soc. Am. 65(4):909-922, sea-floor "
        "gradient of calcareous sediment (1.9 1/s; 1.3 1/s over 0-1000 m)."
    ),
)

SEDIMENT_GRADIENT_PRESETS: dict[str, Constant] = {
    "terrigenous": SEDIMENT_GRADIENT_TERRIGENOUS,
    "siliceous": SEDIMENT_GRADIENT_SILICEOUS,
    "calcareous": SEDIMENT_GRADIENT_CALCAREOUS,
}

SEDIMENT_GRADIENT_LAYER_M = Constant(
    value=1000.0,
    unit="m",
    symbol="h_b",
    description=(
        "Default thickness below the seabed over which the sediment "
        "sound-speed gradient applies (ocean.sediment.gradient.layer_m); "
        "the sound speed is held constant beneath it. Hamilton's gradients "
        "are fitted over the first kilometre of sediment and decrease with "
        "depth, so a linear rise is not extended below it."
    ),
    source=(
        "Hamilton (1979) J. Acoust. Soc. Am. 65(4):909-922 (velocity-depth "
        "fits over 0-1000 m); the layer thickness itself is a modelling choice."
    ),
)

SEDIMENT_PROFILE_DEPTH_TOL_M = Constant(
    value=20.0,
    unit="m",
    symbol="Δz_b",
    description=(
        "Seabed-depth quantum at which a new seabed property profile is "
        "handed to the PE solver along a slice when a sediment sound-speed "
        "gradient is configured (a profile is always emitted where the "
        "sediment class changes). Each profile costs the solver one matrix "
        "setup, so the quantum bounds the setup count over rough bathymetry; "
        "20 m shifts the sediment profile by at most 20 x g_b m/s."
    ),
    source="Numerical guard; no physical source.",
)

# ── observation normalisation bounds ──────────────────────────────────
#
# Observations are min–max normalised to [0, 1] before being passed to the
# policy network. The bounds below are *fixed scenario envelopes*, chosen
# to cover every supported configuration so that normalisation is
# identical across curriculum stages (a moving normalisation would change
# the meaning of inputs mid-training). All are overridable per run via
# observation.norm_ranges.

NORM_BOUNDS: dict[str, BoundedRange] = {
    "position_xy": BoundedRange(
        0.0,
        50_000.0,
        "m",
        "Horizontal position envelope; covers the largest supported domain "
        "(50 km) so positions normalise identically across stages.",
        "Scenario envelope (max domain extent in MARLIN experiments).",
    ),
    "position_z": BoundedRange(
        0.0,
        11_000.0,
        "m",
        "Depth envelope; exceeds the deepest ocean (Challenger Deep, "
        "≈ 10.9 km) so any bathymetry normalises in-range.",
        "GEBCO Compilation Group (2024) GEBCO 2024 Grid — global depth extremes.",
    ),
    "orientation": BoundedRange(
        -3.141592653589793,
        3.141592653589793,
        "rad",
        "Heading angle wrapped to (−π, π].",
        "Definition of atan2.",
    ),
    "velocity": BoundedRange(
        -10.0,
        10.0,
        "m/s",
        "Platform speed envelope; survey AUVs cruise at 1–2.5 m/s, the "
        "±10 m/s bound leaves headroom for fast/towed platforms.",
        "Scenario envelope; typical AUV cruise speeds per Fossen (2011) "
        "Handbook of Marine Craft Hydrodynamics and Motion Control, Wiley.",
        needs_review=True,
    ),
    "battery": BoundedRange(
        0.0,
        24.0,
        "h",
        "Battery endurance envelope (86.4 km at 1 m/s). Set for the 24 h "
        "scenario of the first MARLIN3 tasks; the 120 h search task of "
        "Paper A saturates this input at 1.0 for its first 96 h, so the "
        "policy sees the battery only over the last 24 h. Changing the "
        "envelope changes the observation, so trained policies are tied to it.",
        "Scenario envelope of the released MARLIN3 tasks; no literature source.",
    ),
    "snr": BoundedRange(
        0.0,
        30.0,
        "dB",
        "SNR observation clip range. SNR below 0 dB is observed as 0; "
        "SNR between 0 dB and the detection threshold is passed through "
        "(it is not masked to the threshold); 30 dB covers the "
        "close-approach maximum seen in the Paper A rollouts.",
        "Scenario envelope of the released MARLIN3 tasks; no literature source.",
    ),
    "source_level": BoundedRange(
        100.0,
        220.0,
        "dB re 1 µPa @ 1 m",
        "Source-level envelope spanning quiet electric UUVs to the loudest "
        "surface vessels (commercial ships radiate 177–188 dB).",
        "Envelope informed by McKenna et al. (2012) JASA 131(1):92–103.",
        needs_review=True,
    ),
    "frequency": BoundedRange(
        10.0,
        10_000.0,
        "Hz",
        "Acoustic frequency envelope of supported scenarios; PE modelling "
        "is most accurate below ~1 kHz (paper §III-C).",
        "Scenario envelope.",
    ),
    "sound_speed": BoundedRange(
        1400.0,
        1600.0,
        "m/s",
        "Seawater sound-speed envelope; global ocean values span roughly "
        "1440–1570 m/s, the wider bound is a safe normalisation envelope.",
        "Envelope per Jensen et al. (2011) Computational Ocean Acoustics "
        "§1.2; empirical range per Mackenzie (1981) JASA 70(3):807–812.",
    ),
}


# ── documentation generator ───────────────────────────────────────────


def iter_constants() -> list[tuple[str, Constant]]:
    """All module-level :class:`Constant` instances as (NAME, constant)."""
    out = []
    for name, obj in sorted(globals().items()):
        if isinstance(obj, Constant):
            out.append((name, obj))
    return out


def as_markdown() -> str:
    """Render every constant and normalisation bound as a Markdown audit table."""
    lines = [
        "# MARLIN parameter audit",
        "",
        "Generated by `python -m marlin.constants`. Every physics/tuning",
        "constant in `src/marlin` is named here with units and provenance.",
        "Rows marked **review** have unverified numeric provenance and should",
        "be checked against a primary source before being cited in print.",
        "",
        "## Constants",
        "",
        "| Name | Symbol | Value | Unit | Description | Source | Review |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in iter_constants():
        flag = "**review**" if c.needs_review else ""
        desc = c.description.replace("\n", " ")
        lines.append(
            f"| `{name}` | {c.symbol} | {c.value:g} | {c.unit} | {desc} | {c.source} | {flag} |"
        )
    lines += [
        "",
        "## Observation normalisation bounds",
        "",
        "Fixed scenario envelopes (overridable via `observation.norm_ranges`).",
        "",
        "| Key | Range | Unit | Description | Source | Review |",
        "|---|---|---|---|---|---|",
    ]
    for key, b in NORM_BOUNDS.items():
        flag = "**review**" if b.needs_review else ""
        desc = b.description.replace("\n", " ")
        lines.append(
            f"| `{key}` | [{b.lo:g}, {b.hi:g}] | {b.unit} | {desc} | {b.source} | {flag} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(as_markdown())
