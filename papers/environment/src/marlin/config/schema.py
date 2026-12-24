"""Pydantic v2 configuration schema for MARLIN3.

Two top-level models:
  - ``MarlinConfig``   — environment physics (ocean, source, platform, propagation, …)
  - ``TrainingConfig`` — RL training settings (algorithm, hyperparams, curriculum, …)

Both accept JSON files via ``load_config()`` and produce fully-validated,
IDE-auto-completable objects.
"""

from __future__ import annotations

from typing import Any, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from marlin import constants as _c
from marlin.config.enums import (
    BathymetryType,
    MovementType,
    ObsType,
    OceanType,
    PropagationMode,
    SedimentGradientPreset,
    SedimentType,
    SourceType,
    SSPType,
)


class StrictModel(BaseModel):
    """Base for all config models — unknown keys are a hard error.

    JSON configs double as experiment metadata (paper §III-G), so a
    misspelled key must fail validation rather than silently fall back to
    defaults. Documentation keys starting with ``$`` or ``_`` (e.g.
    ``"$comment"``, ``"_description"``) are stripped by the loader before
    validation.
    """

    model_config = {"extra": "forbid"}


def _normalise_model_name(v: Any) -> Any:
    """Coerce enum members / mixed-case strings to canonical lowercase keys.

    Model-selection fields (``propagation.model``, ``sensor.type``,
    ``noise.model``, ``reward.type``) are plain strings resolved against
    :mod:`marlin.registry` at construction time, so plugin models can be
    selected from config without editing MARLIN. Unknown names fail in the
    factory with the list of registered models.
    """
    if isinstance(v, str):
        return v.strip().lower()
    return v


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class DomainConfig(StrictModel):
    """Spatial domain extents."""

    x_km: float = 10.0
    y_km: float = 10.0
    z_m: float = 4000.0


class SSPConfig(StrictModel):
    """Sound-speed profile specification."""

    type: SSPType = SSPType.MUNK
    value: float = 1500.0
    """Used when ``type = "constant"``."""


class BathyNoiseConfig(StrictModel):
    """Small-scale bathymetry perturbation."""

    amplitude_m: float = 0.0
    wavelength_m: float = 1000.0


class BathyGradientConfig(StrictModel):
    """Bathymetry linear gradient."""

    x: float = 0.0
    y: float = 0.0


class SeamountConfig(StrictModel):
    """Gaussian seamount scenario parameters (previously hardcoded)."""

    height_m: float = Field(
        default=1500.0,
        description="Peak height of the seamount above the base depth.",
    )
    sigma_m: float = Field(
        default=3000.0,
        description="Gaussian width parameter of the seamount.",
    )
    center_x_m: float | None = Field(
        default=None,
        description="Seamount centre x (m); None = domain midpoint.",
    )
    center_y_m: float | None = Field(
        default=None,
        description="Seamount centre y (m); None = domain midpoint.",
    )


class BathymetryConfig(StrictModel):
    """Bathymetry shape and parameters."""

    type: BathymetryType = BathymetryType.FLAT
    depth_m: float = 3900.0
    gradient: BathyGradientConfig = BathyGradientConfig()
    noise: BathyNoiseConfig = BathyNoiseConfig()
    seamount: SeamountConfig = SeamountConfig()


class SedimentUniformConfig(StrictModel):
    """Uniform sediment properties."""

    density: float = 1.5
    ssr: float = 0.98
    attenuation: float = 0.5


class SedimentGradientConfig(StrictModel):
    """Linear sound-speed gradient below the seabed.

    The half-space sound speed at the seabed is ``ssr`` times the water
    sound speed at the local seabed. With a gradient ``g`` (1/s) it rises
    by ``g`` m/s per metre of burial down to ``layer_m`` below the seabed
    and is held constant beneath. The named presets carry the sea-floor
    gradients of Hamilton (1979): terrigenous 1.3, siliceous 0.9 and
    calcareous 1.9 1/s (see ``marlin.constants``).
    """

    preset: SedimentGradientPreset = SedimentGradientPreset.NONE
    value_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Gradient in 1/s, used when preset is 'custom'.",
    )
    layer_m: float = Field(
        default=float(_c.SEDIMENT_GRADIENT_LAYER_M),
        gt=0.0,
        description="Thickness below the seabed over which the gradient applies (m).",
    )

    @model_validator(mode="after")
    def _custom_needs_value(self) -> SedimentGradientConfig:
        if self.preset == SedimentGradientPreset.CUSTOM and self.value_s is None:
            raise ValueError("ocean.sediment.gradient.value_s is required when preset is 'custom'")
        return self

    @property
    def gradient_s(self) -> float:
        """Gradient in 1/s implied by the preset (0 for 'none')."""
        if self.preset == SedimentGradientPreset.NONE:
            return 0.0
        if self.preset == SedimentGradientPreset.CUSTOM:
            return float(self.value_s)
        return float(_c.SEDIMENT_GRADIENT_PRESETS[self.preset.value])


class SedimentConfig(StrictModel):
    """Sediment model selection.

    ``"database"`` uses the global stitched‐grid lookup;
    ``"uniform"`` applies constant properties everywhere.
    ``gradient`` adds a sound-speed gradient below the seabed to either.
    """

    type: SedimentType = SedimentType.DATABASE
    uniform: SedimentUniformConfig = SedimentUniformConfig()
    gradient: SedimentGradientConfig = SedimentGradientConfig()


class ResolutionConfig(StrictModel):
    """Grid resolution."""

    horizontal_m: float = 100.0
    vertical_m: float = 10.0


class RegionConfig(StrictModel):
    """Geographic bounding box for real‐ocean data."""

    lat_min: float = 30.0
    lat_max: float = 31.0
    lon_min: float = -45.0
    lon_max: float = -44.0


class TimeConfig(StrictModel):
    """Observation time for CMEMS data."""

    year: int = 2023
    month: int = 6
    day: int = 15
    hour: int = 0


class SSPMismatchConfig(StrictModel):
    """SSP mismatch (sim-to-real gap) settings."""

    enabled: bool = False
    n_profiles: int = 200
    n_candidates: int | None = Field(
        default=None,
        description=(
            "Size of the CMEMS candidate pool downloaded before histogram matching when "
            "sigma_target is set. None means four times n_profiles (at most 1400, the four-year "
            "daily window). Selection needs a surplus: with fewer candidates than n_profiles it "
            "keeps every candidate and calibrates nothing."
        ),
    )
    profile_cache: str | None = None
    keep_raw_data: bool = Field(
        default=False,
        description="Not used. Kept so that stored configurations load.",
    )
    sigma_target: float | None = None
    mismatch_scale: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description=(
            "Severity scale λ applied to sampled-profile deviations: "
            "c_eff = c_med + λ·(c_sample − c_med), so the pooled mismatch "
            "std scales linearly (σ_eff = λ·σ_pool). Ramp axis for "
            "mismatch curricula (cf. domain-randomisation schedules)."
        ),
    )
    observed_profile: str = Field(
        default="median",
        description=(
            "Which profile the policy is conditioned on (the ocean's conditioning profile, "
            "observed through the sound_speed_profile component): 'median' = the pool median "
            "(a climatological estimate); 'true' = the profile drawn for the episode (no "
            "mismatch, the policy reads the real profile); 'lagged' = a dated estimate from "
            "the same pool, the profile lag_days_min to lag_days_max days before the drawn "
            "one (realistic mismatch: an estimate of known age from the site's own record)."
        ),
    )
    lag_days_min: float = Field(
        default=1.0,
        ge=0.0,
        description="Youngest estimate for observed_profile = 'lagged' (days).",
    )
    lag_days_max: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Oldest estimate for observed_profile = 'lagged' (days); the lag is drawn "
            "uniformly in [lag_days_min, lag_days_max]."
        ),
    )

    @field_validator("observed_profile")
    @classmethod
    def _check_observed(cls, v: str) -> str:
        if v not in ("median", "true", "lagged"):
            raise ValueError("ssp_mismatch.observed_profile must be 'median', 'true' or 'lagged'")
        return v

    @model_validator(mode="after")
    def _check_lag_window(self):
        if self.observed_profile == "lagged" and (
            self.lag_days_max is None or self.lag_days_max <= self.lag_days_min
        ):
            raise ValueError("observed_profile = 'lagged' needs lag_days_max > lag_days_min")
        return self


class OceanConfig(StrictModel):
    """Complete ocean environment specification."""

    type: OceanType = OceanType.IDEALISED

    # Idealised fields
    domain: DomainConfig = DomainConfig()
    sound_speed: SSPConfig = SSPConfig()
    bathymetry: BathymetryConfig = BathymetryConfig()
    sediment: SedimentConfig = SedimentConfig()
    resolution: ResolutionConfig = ResolutionConfig()

    # Real / mismatch fields
    region: RegionConfig = RegionConfig()
    time: TimeConfig = TimeConfig()
    gebco_path: str | None = None
    max_depth_m: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Deepest level of the vertical grid of a real-data ocean (m). None keeps every "
            "CMEMS level (to 5727 m). Set it a few hundred metres below the deepest seabed of "
            "a shallow site: the PE grid extends below the deepest sound-speed level, so an "
            "uncut column makes every solve as costly as in the deep ocean."
        ),
    )

    # SSP mismatch
    ssp_mismatch: SSPMismatchConfig = SSPMismatchConfig()

    # Multi-site (type = "multisite"): one complete mismatch-ocean block per
    # site. The site is drawn at every reset, then the profile from that
    # site's ensemble at that site's own severity.
    sites: list[OceanConfig] = Field(
        default_factory=list,
        description=(
            "Site set for ocean.type = 'multisite': each entry is a full ocean block "
            "(normally type 'mismatch' with its own region, flat seabed depth, pool and "
            "mismatch_scale). All sites must share the domain extent. Ignored otherwise."
        ),
    )

    @model_validator(mode="after")
    def _idealised_seabed_is_synthetic(self) -> OceanConfig:
        """An idealised ocean has no data to read a seabed from."""
        if self.type is OceanType.IDEALISED and self.bathymetry.type is BathymetryType.GEBCO:
            raise ValueError(
                "ocean.bathymetry.type 'gebco' is read from data and needs ocean.type "
                "'real' or 'mismatch' with ocean.gebco_path; an idealised ocean takes "
                "'flat', 'slope' or 'seamount'"
            )
        return self


OceanConfig.model_rebuild()


# ── Source ─────────────────────────────────────────────────────────────


# Type alias: position is either [x, y, z] or "random" (curriculum stages).
PositionSpec = Union[list[float], str]  # noqa: UP007 — Pydantic-evaluated alias


class SourceConfig(StrictModel):
    """Acoustic source specification."""

    type: SourceType = SourceType.STATIONARY
    position_m: PositionSpec = Field(default=[8000.0, 8000.0, 500.0])
    random_depth_m: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            'When position_m is "random", hold the source depth (m) at this '
            "value every episode and randomise only the horizontal position. "
            "None (default) samples depth as well."
        ),
    )
    frequency_hz: float = 15.0
    source_level_db: float = 190.0
    velocity_ms: float | None = Field(
        default=None,
        ge=0.0,
        description=('Speed (m/s) of a "random_walk" source. Leave unset for a "stationary" one.'),
    )

    @model_validator(mode="after")
    def _type_agrees_with_speed(self) -> SourceConfig:
        """A source moves when, and only when, its type says so."""
        moving = bool(self.velocity_ms)
        if self.type is SourceType.STATIONARY and moving:
            raise ValueError(
                f'source.type is "stationary" but source.velocity_ms is '
                f'{self.velocity_ms}; set source.type to "random_walk" for a '
                "moving source, or remove velocity_ms"
            )
        if self.type is SourceType.RANDOM_WALK and not moving:
            raise ValueError('source.type "random_walk" needs a positive source.velocity_ms')
        return self


# ── Platform ───────────────────────────────────────────────────────────


class MovementConfig(StrictModel):
    """Platform movement model."""

    type: MovementType = MovementType.DISCRETE
    degrees_of_freedom: int = Field(default=2, ge=2, le=3)
    n_directions: int = 16
    angle_range_deg: float = 360.0
    dive_angles_deg: list[float] = Field(
        default=[3.0, 6.0, 9.0],
        description=(
            "Dive-angle magnitudes (deg) for 3-DOF discrete movement; "
            "each generates a symmetric climb and dive action plus a "
            "shared level option, so the action count is "
            "n_directions × (1 + 2·n_φ) (paper §IV-E; default 16×7 = 112). "
            "Signed entries and zeros are canonicalised by magnitude."
        ),
    )

    @model_validator(mode="after")
    def _continuous_is_planar(self) -> MovementConfig:
        """The continuous model turns in the horizontal plane only."""
        if self.type is MovementType.CONTINUOUS and self.degrees_of_freedom != 2:
            raise ValueError(
                'platform.movement.type "continuous" has 2 degrees of freedom '
                '(a turn in the horizontal plane); use "discrete" with '
                "degrees_of_freedom 3 for depth control"
            )
        return self


class SensorConfig(StrictModel):
    """Detection sensor specification.

    The detection model is resolved by name against
    ``marlin.registry.DETECTION_MODELS`` — built-ins are ``"threshold"``,
    ``"sigmoid"``, and ``"roc"``; plugins may register more.
    """

    type: str = Field(
        default="threshold",
        description=("Detection model name (registry key). Built-ins: threshold | sigmoid | roc."),
    )
    threshold_db: float = Field(
        default=12.0,
        description=(
            "50 %-detection threshold SNR0 (dB): sigmoid centre or hard-"
            "threshold level. Detection-threshold concept per Urick (1983) "
            "Ch. 12; the numeric value is the scenario operating point "
            "(the paper experiments use 10 dB)."
        ),
    )
    slope: float | None = Field(
        default=None,
        description=(
            "Sigmoid steepness κ (1/dB) in P_d = 1/(1+exp(−κ(SNR−SNR0))) "
            "— paper Eq. (1). None selects the default κ = 1.0."
        ),
    )
    stochastic: bool = Field(
        default=False,
        description=(
            "If true, detections are Bernoulli samples of P_d (and the "
            "threshold sensor adds Gaussian SNR measurement noise)."
        ),
    )
    snr_noise_std_db: float = Field(
        default=1.0,
        ge=0.0,
        description=(
            "Std of Gaussian SNR measurement noise for the stochastic "
            "threshold sensor (dB). Assumed value — flagged in "
            "PARAMETERS.md."
        ),
    )

    # ROC sensor parameters
    p_fa: float = Field(
        default=1e-4,
        gt=0.0,
        lt=1.0,
        description=(
            "Probability of false alarm (ROC energy-detector sensor, "
            "after McDonough and Whalen 1995, Ch. 9)."
        ),
    )
    bandwidth_time_product: float = Field(
        default=1.0,
        ge=1.0,
        description="Bandwidth × integration time product (ROC sensor)",
    )

    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments passed to plugin sensor builders.",
    )

    _norm_type = field_validator("type", mode="before")(_normalise_model_name)


class PlatformConfig(StrictModel):
    """AUV / platform specification."""

    position_m: PositionSpec = Field(default=[1000.0, 1000.0, 100.0])
    random_depth_m: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            'When position_m is "random", hold the platform start depth (m) '
            "at this value every episode and randomise only the horizontal "
            "position. None (default) samples depth as well."
        ),
    )
    velocity_ms: float = 1.0
    battery_hours: float = 8.0
    movement: MovementConfig = MovementConfig()
    sensor: SensorConfig = SensorConfig()


# ── Propagation ────────────────────────────────────────────────────────


class PyRAMParams(StrictModel):
    """PyRAM-specific tuning parameters.

    Grid steps are wavelength-based: ``dr = dr_coeff · λ`` and
    ``dz = dz_coeff · λ`` with ``λ = grid_reference_speed_ms / f``.
    """

    dr_coeff: float = Field(
        default=2.0,
        description="Range step in wavelengths (PE marching step).",
    )
    dz_coeff: float = Field(
        default=0.125,
        description="Depth step in wavelengths.",
    )
    ndr: int = 1
    ndz: int = 1
    np_: int = Field(default=8, alias="np", description="Number of Padé terms.")
    grid_reference_speed_ms: float = Field(
        default=1500.0,
        gt=0.0,
        description=(
            "Nominal sound speed c0 (m/s) used to convert frequency to "
            "wavelength for grid sizing (Jensen et al. 2011, §1.1). "
            "Previously hardcoded; see marlin.constants.REFERENCE_SOUND_SPEED."
        ),
    )
    lyrw: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Width of the absorbing layer below the seabed, in wavelengths "
            "(pyram's lyrw; None = pyram's default of 20). The layer ramps the "
            "attenuation up from the sediment's own value, so over a low-loss "
            "sediment in shallow water 20 wavelengths is not converged: losses "
            "beyond about 145 dB depend on it. 80 wavelengths is converged "
            "(experiments/paper_a/fidelity/convergence.py, 18 Sep 2026)."
        ),
    )

    model_config = {"populate_by_name": True}


class PropagationConfig(StrictModel):
    """Acoustic propagation model configuration.

    The model is resolved by name against
    ``marlin.registry.PROPAGATION_MODELS`` — built-ins are ``"spherical"``,
    ``"pyram"``, ``"cupyram"``, and ``"uacpy"`` (optional external-solver
    adapter); plugins may register more.
    """

    model: str = Field(
        default="pyram",
        description=(
            "Propagation model name (registry key). Built-ins: spherical | "
            "pyram | cupyram | uacpy."
        ),
    )
    mode: PropagationMode = PropagationMode.MEDIAN
    slice_resolution_m: float = 10.0
    pyram: PyRAMParams = PyRAMParams()
    params: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Extra keyword arguments for plugin propagation builders "
            "(e.g. the uacpy adapter: {'backend': 'ram', 'np_pade': 6})."
        ),
    )

    _norm_model = field_validator("model", mode="before")(_normalise_model_name)


# ── Noise ──────────────────────────────────────────────────────────────


class NoiseConfig(StrictModel):
    """Ambient noise model.

    The model is resolved by name against
    ``marlin.registry.NOISE_MODELS`` — built-ins are ``"constant"``,
    ``"gaussian"``, and ``"wenz"``; plugins may register more. Setting
    ``temporal_correlation`` > 0 wraps the chosen model in a first-order
    autoregressive (AR(1)) process so the ambient level evolves smoothly
    over an episode instead of being white in time.
    """

    model: str = Field(
        default="constant",
        description=("Noise model name (registry key). Built-ins: constant | gaussian | wenz."),
    )
    level_db: float = Field(
        default=90.0,
        description=(
            "Noise spectrum level NL (dB re 1 µPa²/Hz) for the constant/"
            "gaussian models. Conservative default — the Wenz parametric "
            "model at 100 Hz, shipping 4, sea state 3 gives ≈ 68 dB; "
            "configure the wenz model for site-specific levels."
        ),
    )
    std_db: float = Field(
        default=0.0,
        ge=0.0,
        description="Per-sample std of the gaussian model (dB).",
    )
    # Wenz model parameters
    shipping: int = Field(default=4, ge=1, le=7, description="Wenz shipping level (1-7)")
    sea_state: int = Field(default=3, ge=0, le=9, description="Beaufort sea state (0-9)")
    frequency_hz: float = Field(default=100.0, description="Centre frequency for Wenz estimate")
    wenz_jitter_std_db: float = Field(
        default=1.5,
        ge=0.0,
        description=(
            "Std of the Gaussian perturbation WenzNoise.sample() adds to "
            "the deterministic Wenz level (dB). Assumed value — flagged "
            "in PARAMETERS.md."
        ),
    )
    temporal_correlation: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description=(
            "AR(1) coefficient φ for temporally correlated ambient noise: "
            "NL_t = NL̄ + φ(NL_{t-1} − NL̄) + σ√(1−φ²)·ε_t. 0 disables "
            "(white in time); values near 1 give slowly evolving noise."
        ),
    )
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments passed to plugin noise builders.",
    )

    _norm_model = field_validator("model", mode="before")(_normalise_model_name)


# ── Observation ────────────────────────────────────────────────────────


class ObsComponentsConfig(StrictModel):
    """Which observation components to include."""

    platform_location: bool = True
    platform_orientation: bool = True
    platform_velocity: bool = True
    history_steps: int = 2
    ocean_bounds: bool = True
    bathymetry: bool = False
    sound_speed_profile: bool = False
    snr: bool = False

    @model_validator(mode="before")
    @classmethod
    def _reject_source_bearing(cls, data: Any) -> Any:
        """The true source position is never observed.

        Releases before 3.1 had a ``source_bearing`` component that gave the
        policy the bearing to the true source. It is removed. Stored configs
        that carry ``"source_bearing": false`` still load.
        """
        if isinstance(data, dict) and "source_bearing" in data:
            if data["source_bearing"]:
                raise ValueError(
                    "observation.components.source_bearing was removed: the true "
                    "source position is never observed"
                )
            data = {k: v for k, v in data.items() if k != "source_bearing"}
        return data


class ObservationConfig(StrictModel):
    """Observation space specification.

    ``norm_ranges`` overrides the fixed normalisation envelopes documented
    in :data:`marlin.constants.NORM_BOUNDS` (keys: position_xy, position_z,
    orientation, velocity, battery, snr, source_level, frequency,
    sound_speed). Bounds are fixed scenario envelopes so observation
    semantics stay identical across curriculum stages.
    """

    type: ObsType = ObsType.FLAT
    components: ObsComponentsConfig = ObsComponentsConfig()
    normalize: bool = True
    norm_ranges: dict[str, tuple[float, float]] = Field(
        default_factory=dict,
        description=(
            "Partial overrides of the [lo, hi] normalisation envelopes; "
            "unspecified keys use marlin.constants.NORM_BOUNDS defaults."
        ),
    )
    heading_encoding: Literal["angle", "sincos"] = Field(
        "angle",
        description=(
            "How the platform heading enters vector observations. 'angle': one "
            "scaled angle, discontinuous where it wraps at ±π. 'sincos': the pair "
            "(sin, cos), continuous across the wrap, one extra component."
        ),
    )

    environment_encoding: Literal["absolute", "deviation", "deviation_log"] = Field(
        "absolute",
        description=(
            "How the bathymetry and sound_speed_profile components are encoded. "
            "'absolute': depths and sound speeds scaled to [0, 1] by their envelopes. "
            "'deviation': deviations from the idealised reference ocean of a curriculum's "
            "first stages, a flat seabed at reference_depth_m and a Munk profile with axis "
            "speed reference_axis_speed_m_s, scaled by the two deviation scales and clipped "
            "to [-1, 1], profile samples below the seabed zero, so both components are "
            "identically zero in the reference ocean and "
            "a warm-started network receives no gradient through them until the environment "
            "varies. "
            "'deviation_log': the same references, but the seabed samples are "
            "log(depth / reference_depth_m) "
            "scaled to +1 at depth_min_m, and the profile samples are "
            "asinh(deviation / sound_speed_knee_m_s) "
            "scaled to +-1 at +-sound_speed_deviation_scale_m_s, so shelf depths and cold "
            "shelf water stay "
            "resolved instead of saturating, while small deviations keep their resolution."
        ),
    )
    depth_min_m: float = Field(
        10.0,
        gt=0.0,
        description="Depth at which the log seabed encoding reaches +1 (deviation_log)",
    )
    sound_speed_knee_m_s: float = Field(
        5.0,
        gt=0.0,
        description="Deviation below which the asinh profile encoding is linear (deviation_log)",
    )
    reference_depth_m: float = Field(
        3900.0, gt=0.0, description="Flat seabed depth of the reference ocean (m)"
    )
    reference_axis_speed_m_s: float = Field(
        1500.0, gt=0.0, description="Munk axis sound speed of the reference ocean (m/s)"
    )
    depth_deviation_scale_m: float = Field(
        4000.0, gt=0.0, description="Shoaling that maps to a deviation of 1"
    )
    sound_speed_deviation_scale_m_s: float = Field(
        50.0, gt=0.0, description="Sound speed difference that maps to a deviation of 1"
    )

    @field_validator("norm_ranges")
    @classmethod
    def _check_ranges(cls, v: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        from marlin.constants import NORM_BOUNDS

        for key, (lo, hi) in v.items():
            if key not in NORM_BOUNDS:
                raise ValueError(
                    f"Unknown norm_ranges key {key!r}; valid keys: {sorted(NORM_BOUNDS)}"
                )
            if not hi > lo:
                raise ValueError(f"norm_ranges[{key!r}] must satisfy hi > lo, got [{lo}, {hi}]")
        return v


# ── Reward ─────────────────────────────────────────────────────────────


class RewardComponentSpec(StrictModel):
    """One term of a structured (composite) reward.

    ``type`` is resolved against ``marlin.registry.REWARD_COMPONENTS``.
    Built-ins: ``step_penalty``, ``detection_bonus``, ``proximity``,
    ``terminal_bonus``, ``out_of_bounds_penalty``, ``fisher_information``,
    ``exclusive_terminal``.
    """

    type: str = Field(description="Reward component name (registry key).")
    weight: float = Field(
        default=1.0,
        description="Multiplier applied to this component's contribution.",
    )
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Keyword arguments for the component constructor.",
    )

    _norm_type = field_validator("type", mode="before")(_normalise_model_name)


class RewardConfig(StrictModel):
    """Reward function specification.

    Two modes:

    * **Structured (recommended)** — populate ``components`` with weighted
      :class:`RewardComponentSpec` terms. The environment then logs every
      term's contribution per step under ``info["reward_components"]``, so
      reward magnitudes are explicit, auditable, and tunable in config
      rather than buried in code.
    * **Legacy** — leave ``components`` empty and select a monolithic
      function via ``type`` (resolved against
      ``marlin.registry.REWARD_FUNCTIONS``).
    """

    type: str = Field(
        default="detection",
        description=(
            "Legacy monolithic reward name (registry key). Ignored when "
            "components is non-empty. Built-ins: detection | "
            "detect_with_terminal_bonus | navigation | fisher | terminal | "
            "step_penalty | custom."
        ),
    )
    components: list[RewardComponentSpec] = Field(
        default_factory=list,
        description=(
            "Structured reward: weighted sum of named components with "
            "per-step breakdown logging. Takes precedence over type."
        ),
    )
    detection_reward: float = 1.0
    step_penalty: float = 0.0
    terminal_bonus: float = 0.0
    out_of_bounds_penalty: float = 0.0
    proximity_scale: float = 0.0
    """Proximity bonus scale (used by navigation reward)."""

    _norm_type = field_validator("type", mode="before")(_normalise_model_name)


# ── Termination ────────────────────────────────────────────────────────


class TerminationConfig(StrictModel):
    """Episode termination conditions."""

    max_steps: int | None = None
    battery: bool = True
    min_range_m: float = 100.0
    out_of_bounds: bool = True


# ── Rendering ──────────────────────────────────────────────────────────


class RenderConfig(StrictModel):
    """Rendering / visualisation options."""

    panels: list[str] = Field(default=["top_down", "section", "ssp"])
    show_pl: bool = True
    show_bathymetry: bool = True
    dpi: int = 120
    figsize: list[float] = Field(default=[32.0, 8.0])


# ── Top-level environment config ──────────────────────────────────────


class MarlinConfig(StrictModel):
    """Complete MARLIN3 environment configuration.

    Validated from JSON via ``load_config("path/to/config.json")``.
    """

    ocean: OceanConfig = OceanConfig()
    source: SourceConfig = SourceConfig()
    platform: PlatformConfig = PlatformConfig()
    propagation: PropagationConfig = PropagationConfig()
    noise: NoiseConfig = NoiseConfig()
    observation: ObservationConfig = ObservationConfig()
    reward: RewardConfig = RewardConfig()
    termination: TerminationConfig = TerminationConfig()
    rendering: RenderConfig = RenderConfig()
    time_step_s: float = 500.0

    @model_validator(mode="after")
    def _pe_needs_ssp_below_seabed(self) -> MarlinConfig:
        """PE solvers need sound-speed points strictly below the seabed.

        Otherwise PyRAM rejects the slice at runtime and the propagation
        silently falls back to spherical spreading — an experiment that
        *asked* for PE physics would run with the wrong model. Catch the
        common case (idealised ocean, flat-ish bathymetry filling the
        whole water column) at config time with an actionable message.
        """
        if (
            self.propagation.model in ("pyram", "cupyram")
            and self.ocean.type == OceanType.IDEALISED
            and self.ocean.bathymetry.depth_m >= self.ocean.domain.z_m
        ):
            raise ValueError(
                f"propagation.model = '{self.propagation.model}' requires "
                f"ocean.domain.z_m (= {self.ocean.domain.z_m:g} m) to be "
                f"strictly greater than ocean.bathymetry.depth_m "
                f"(= {self.ocean.bathymetry.depth_m:g} m): the PE solver "
                "needs sound-speed points below the deepest bathymetry. "
                "Extend the domain ~200 m below the seabed."
            )
        return self

    @model_validator(mode="after")
    def _range_dependent_needs_real_seabed(self) -> MarlinConfig:
        """With real data the Range-dependent setting must use the real seabed.

        ``propagation.mode = "full"`` re-solves the field at every step so
        that the seabed and water column can vary along the path; over a
        flat seabed configured on a real-data ocean that cost buys nothing
        (the field is the one the Range-independent setting holds). A flat
        or synthetic bathymetry override is therefore rejected for real and
        mismatch oceans in mode ``full``, and ``gebco_path`` must be set.
        The Range-independent setting (mode ``median``) is flat by
        definition and is not constrained.
        """
        if (
            self.propagation.model in ("pyram", "cupyram")
            and self.propagation.mode in (PropagationMode.FULL, PropagationMode.PER_STEP)
            and self.ocean.type == OceanType.MULTISITE
        ):
            for i, site in enumerate(self.ocean.sites):
                if site.bathymetry.type != BathymetryType.GEBCO or not site.gebco_path:
                    raise ValueError(
                        f"propagation.mode = 'full' (Range-dependent) on a multisite ocean "
                        f"requires ocean.sites[{i}].bathymetry.type = 'gebco' and "
                        f"ocean.sites[{i}].gebco_path: "
                        "the per-step solve exists to follow the real seabed."
                    )
        if (
            self.propagation.model in ("pyram", "cupyram")
            and self.propagation.mode in (PropagationMode.FULL, PropagationMode.PER_STEP)
            and self.ocean.type in (OceanType.REAL, OceanType.MISMATCH)
        ):
            if self.ocean.bathymetry.type != BathymetryType.GEBCO:
                raise ValueError(
                    f"propagation.mode = 'full' (Range-dependent) on a real-data ocean "
                    f"(ocean.type = '{self.ocean.type}') requires ocean.bathymetry.type = "
                    f"'gebco', not '{self.ocean.bathymetry.type}': the per-step solve exists "
                    "to follow the real seabed. Use mode 'median' for a flat, "
                    "range-independent field."
                )
            if not self.ocean.gebco_path:
                raise ValueError(
                    "propagation.mode = 'full' on a real-data ocean requires ocean.gebco_path "
                    "(the GEBCO grid or subset to read the seabed from)."
                )
        return self


# ── Training config ───────────────────────────────────────────────────


class HyperparamConfig(StrictModel):
    """RL algorithm hyperparameters."""

    learning_rate: float = 3e-4
    # "constant" = fixed learning rate (Stable-Baselines3 default).
    # "linear"   = linearly decays from ``learning_rate`` at step 0 to 0
    #              at step ``total_timesteps``. Recommended for sparse-
    #              reward PPO runs that otherwise over-train and suffer
    #              plasticity loss (Nikishin 2022, Lyle 2023).
    lr_schedule: str = "constant"
    ppo_n_steps: int = 2048
    batch_size: int = 64
    ppo_n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    target_kl: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Stable-Baselines3 PPO target_kl: stop the epoch loop of an update early once the "
            "approximate KL divergence from the rollout policy exceeds this value. None leaves "
            "PPO's clipping as the only safeguard. A fallback stabiliser for warm-started stage "
            "transitions "
            "(the 15 Oct 2026 entropy collapse followed updates with approx_kl of 0.07 and 0.15)."
        ),
    )
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: list[int] = Field(default=[256, 256])


class EvalConfig(StrictModel):
    """Evaluation during training."""

    eval_freq: int = 50_000
    n_eval_episodes: int = 20
    deterministic: bool = True
    gif_freq: int = Field(
        default=0,
        description="Not used. Kept so that stored training configurations load.",
    )


class CheckpointConfig(StrictModel):
    """Model checkpointing."""

    save_freq: int = 100_000
    save_dir: str = "checkpoints/"


class WandbConfig(StrictModel):
    """Weights & Biases logging."""

    enabled: bool = False
    project: str = "marlin3"
    entity: str | None = None
    run_name: str | None = None
    tags: list[str] = Field(default_factory=list)


class CurriculumStageConfig(StrictModel):
    """One stage of a curriculum."""

    name: str
    env_overrides: dict[str, Any] = Field(default_factory=dict)
    timesteps: int = 200_000
    success_threshold: float = 0.7
    min_timesteps: int = 100_000
    min_reward: float = 0.0
    eval_freq: int = 50_000
    n_eval_episodes: int = 50

    # Promotion statistics
    promotion_rule: Literal["mean", "lcb95"] = Field(
        default="mean",
        description=(
            "Promotion metric: 'mean' compares the raw success proportion "
            "against the threshold; 'lcb95' compares the Wilson lower 95% "
            "confidence bound (robust to small-sample evaluation noise)."
        ),
    )
    required_consecutive: int = Field(
        default=1,
        ge=1,
        description="Consecutive passing evaluations required to promote.",
    )
    early_stop: bool = Field(
        default=True,
        description=(
            "Stop stage training as soon as promotion fires. Set False to "
            "train to the full stage budget while still recording promotion."
        ),
    )

    # Per-stage Optuna HPO (0 = disabled)
    optuna_trials: int = 0
    optuna_budget: int = 500_000
    optuna_eval_episodes: int = 30

    # Per-stage hyperparameter override (optional); the training-level value applies otherwise
    ent_coef: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Entropy coefficient for this stage only; later stages without their own revert "
            "to hyperparams.ent_coef"
        ),
    )


class CurriculumConfig(StrictModel):
    """Curriculum learning settings."""

    enabled: bool = False
    stages: list[CurriculumStageConfig] = Field(default_factory=list)
    stop_on_failure: bool = True
    target_stage: str | None = Field(
        default=None,
        description=(
            "Name of the stage whose merged env config defines the target "
            "task tracked at every promotion evaluation (target-task "
            "learning curve). It is for the script that builds the stages to "
            "act on: CurriculumRunner takes the target as its "
            "target_overrides argument and does not read this field, and "
            "neither `marlin curriculum` nor the system paper's runner does."
        ),
    )
    consolidate_to_total: int | None = Field(
        default=None,
        description=(
            "Cumulative timestep budget: after the final stage promotes, "
            "keep training on the final stage config (no early stop) until "
            "the model's total step counter reaches this value. Enables "
            "equal-compute comparisons with single-stage baselines."
        ),
    )


class TrainingConfig(StrictModel):
    """Complete RL training configuration.

    Separate from ``MarlinConfig`` — training settings are ML concerns,
    not physics.
    """

    algorithm: str = "PPO"
    policy: str = "MlpPolicy"
    total_timesteps: int = 500_000
    n_envs: int = 8
    seed: int = 42
    seeds: list[int] | None = Field(
        default=None,
        description=(
            "Multi-seed protocol for the experiment: the seeds an experiment "
            "runner trains when none is named on its command line. The core "
            "trainer uses the single `seed`."
        ),
    )
    device: str = "auto"
    hyperparams: HyperparamConfig = HyperparamConfig()
    eval: EvalConfig = EvalConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()
    wandb: WandbConfig = WandbConfig()
    curriculum: CurriculumConfig = CurriculumConfig()
