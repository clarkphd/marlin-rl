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
    keep_raw_data: bool = False
    sigma_target: float | None = Field(
        default=None,
        description=(
            "Target pooled sound-speed mismatch (m/s). When a pool has to be built from CMEMS "
            "it calibrates the pool by histogram matching. Under observed_profile = 'forecast' "
            "it is instead the pooled standard deviation of the estimate's error c_est - c_true "
            "(the forecast-error uncertainty propagated through Mackenzie, "
            "experiments/paper_c/output/sigma_target_sites.json) and must be > 0."
        ),
    )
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
            "one (realistic mismatch: an estimate of known age from the site's own record); "
            "'forecast' = the true profile plus s times the difference between a second pool "
            "state and the drawn one, with s = sigma_target / sigma_rand so that the estimate's "
            "error has the published forecast-error spread sigma_target (which must be > 0); "
            "'selected' = an unmodified pool state drawn from the K states whose pooled deviation "
            "from the true profile is greedily histogram-matched to N(0, sigma_target^2) among the "
            "other states within selection_alpha * sigma_target (the thesis chapter 6 selection, "
            "per episode; sigma_target must be > 0); "
            "'ch6' = the thesis chapter 6 construction exactly, from a precomputed file "
            "(ch6_selection_file, experiments/paper_c/build_ch6_selected.py): at each reset a truth "
            "column i is drawn uniformly and a member k of its selected set uniformly, and the pair "
            "(truth i, candidate sel[i, k]) is assigned to the ocean in the water and the observed "
            "profile as ch6_role says; "
            "'volume' = a whole estimate volume of another day (volume_selection_file), read at the platform position."
        ),
    )
    ch6_selection_file: str | None = Field(
        default=None,
        description=(
            "observed_profile = 'ch6': the per-truth selected sets of one site and block "
            "(<site>_ch6_selected_<block>.npz, marlin.ocean.ch6_selection.Ch6SelectedSet), resolved "
            "like profile_cache. Its simulator depth grid must equal the pool's."
        ),
    )
    ch6_role: Literal["obs_varies", "truth_varies"] = Field(
        default="obs_varies",
        description=(
            "observed_profile = 'ch6': 'obs_varies' (the chapter's use) propagates through the truth "
            "column i and observes the selected candidate sel[i, k]; 'truth_varies' observes the truth "
            "column (the estimate the forecast gives) and propagates through the selected candidate, a "
            "plausible true ocean about that estimate."
        ),
    )
    ch6_truth: Literal["pool", "column"] = Field(
        default="pool",
        description=(
            "observed_profile = 'ch6': the profile of the truth. 'pool' (4 Nov 2026) propagates through the "
            "site pool's profile on the truth's date, the same water as every other stage, and builds the other "
            "profile of the pair as that profile plus the selected candidate's deviation from the truth column "
            "(c_j - c_i on the native levels, interpolated to the simulator grid and held constant below the "
            "column's deepest level). 'column' uses the centre-cell columns themselves; at the deep sites the "
            "native column ends near 4000 m and is held constant below it, which removes the convergence zone."
        ),
    )
    field_3d_cache: str | None = Field(
        default=None,
        description=(
            "Range-dependent setting: "
            "the site's daily 3-D sound speed fields (experiments/paper_c/build_site_field3d.py, "
            "<site>_field3d.npz: dates, lat, lon, depths, c[date, lat, lon, depth], each date anchored so its box-mean "
            "is the pool profile of that date), resolved like profile_cache. When set, the water of an episode is the "
            "3-D field of the truth's date instead of that date's pool profile copied into every column; what the "
            "policy observes is unchanged. Needs a pool with dates, and the water to be the pool's state of a date "
            "(mismatch_scale = 1, or observed_profile = 'ch6' with ch6_truth = 'pool' and ch6_role = 'obs_varies')."
        ),
    )
    field_3d_observed: Literal["domain_mean", "local"] = Field(
        default="domain_mean",
        description=(
            "With field_3d_cache and observed_profile = 'true' (13 Nov 2026): 'local' = the observed profile is the "
            "column of the water at the platform position, updated every step; 'domain_mean' (the default, unchanged "
            "behaviour) = the pool profile of the date, one profile an episode."
        ),
    )
    volume_rms_tolerance: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "observed_profile = 'volume': when set, a reference date is drawn only if the selected set of that date "
            "reaches the target distribution, |rms u - 1| <= this value (stat_rms_u of the selection file; 0.03 is "
            "the acceptance criterion of the builder). On the other dates every volume of the record differs from "
            "the water by more than the forecast-error scale. None = every reference date."
        ),
    )
    volume_selection_file: str | None = Field(
        default=None,
        description=(
            "observed_profile = 'volume': the selected estimate volumes of the "
            "site (experiments/paper_c/build_ch6_selected_volume.py, <site>_ch6_volume_<block>_my.npz with the .npy "
            "of the same stem beside it), resolved like profile_cache. Needs field_3d_cache. At each reset a reference "
            "date and a member of its selected set are drawn; the water is the 3-D field of the reference date and the "
            "observed profile is the column of the selected GLORYS12 volume at the platform position."
        ),
    )
    field_3d_range_step_m: float = Field(
        default=2000.0, gt=0.0,
        description=(
            "With field_3d_cache: the longest interval along a propagation slice over which the 3-D field is held "
            "constant (each interval takes the profile at its midpoint), so that PyRAM, which re-initialises its "
            "profile wherever the profile changes, does so about once per interval rather than at every slice point."
        ),
    )
    seed_mode: Literal["independent", "coupled"] = Field(
        default="coupled",
        description=(
            "Random stream of the profile draws on a seeded reset. 'coupled' (the default, unchanged behaviour) "
            "seeds the ocean with default_rng(seed), the same stream the environment draws the geometry from, "
            "under which a single-site ocean's estimate draw correlates with the source position (lag vs "
            "source y +0.85 at ATL3, 4 Nov 2026). 'independent' seeds it from SeedSequence([seed, OCEAN_STREAM]) "
            "so its draws (day, estimate, lag, ch6 member) are independent of the geometry; use it for any new "
            "single-site evaluation. A SeedSequence passed by a multisite ocean is used as given."
        ),
    )
    selection_alpha: float = Field(
        default=2.0, gt=0.0,
        description=(
            "observed_profile = 'selected': pre-filter, keep the other states whose deviation from the "
            "truth has a pooled RMS over the varying levels (depth-mean offset included, the paper's "
            "calibrated quantity) of at most selection_alpha * sigma_target. This departs from chapter 6's "
            "shape-only pre-filter (np.std over depth, offset removed): on offset-dominated shelf columns "
            "a shape-only filter passes large uniform offsets that the histogram match cannot absorb."
        ),
    )
    selection_k: int = Field(
        default=20, ge=1,
        description="observed_profile = 'selected': number of states selected by histogram matching per truth (capped at the candidates passing the pre-filter).",
    )
    lag_days_min: float = Field(default=1.0, ge=0.0, description="Youngest estimate for observed_profile = 'lagged' (days).")
    lag_days_max: float | None = Field(
        default=None, gt=0.0,
        description="Oldest estimate for observed_profile = 'lagged' (days); the lag is drawn uniformly in [lag_days_min, lag_days_max].",
    )

    @field_validator("observed_profile")
    @classmethod
    def _check_observed(cls, v: str) -> str:
        if v not in ("median", "true", "lagged", "forecast", "selected", "ch6", "volume"):
            raise ValueError(
                "ssp_mismatch.observed_profile must be 'median', 'true', 'lagged', 'forecast', 'selected', 'ch6' or 'volume'")
        return v

    @model_validator(mode="after")
    def _check_lag_window(self):
        if self.observed_profile == "lagged":
            if self.lag_days_max is None or self.lag_days_max <= self.lag_days_min:
                raise ValueError("observed_profile = 'lagged' needs lag_days_max > lag_days_min")
        if self.observed_profile in ("forecast", "selected"):
            if self.sigma_target is None or not self.sigma_target > 0.0:
                raise ValueError(
                    f"observed_profile = '{self.observed_profile}' needs sigma_target > 0 (the forecast-error "
                    "sound-speed uncertainty of the site, m/s)"
                )
        if self.observed_profile == "volume":
            if not self.volume_selection_file or not self.field_3d_cache:
                raise ValueError("observed_profile = 'volume' needs ssp_mismatch.volume_selection_file "
                                 "(build_ch6_selected_volume.py output) and field_3d_cache")
            if self.mismatch_scale != 1.0:
                raise ValueError("observed_profile = 'volume' draws unmodified volumes: mismatch_scale must be 1.0")
        if self.observed_profile == "ch6":
            if not self.ch6_selection_file:
                raise ValueError("observed_profile = 'ch6' needs ssp_mismatch.ch6_selection_file (build_ch6_selected.py output)")
            if self.mismatch_scale != 1.0:
                raise ValueError("observed_profile = 'ch6' draws unmodified columns: mismatch_scale must be 1.0")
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
    # site's ensemble at that site's own severity (Paper C, Section V.D).
    sites: list[OceanConfig] = Field(
        default_factory=list,
        description=(
            "Site set for ocean.type = 'multisite': each entry is a full ocean block "
            "(normally type 'mismatch' with its own region, flat seabed depth, pool and "
            "mismatch_scale). All sites must share the domain extent. Ignored otherwise."
        ),
    )
    site_seed_mode: Literal["coupled", "independent"] = Field(
        default="coupled",
        description=(
            "How a seeded reset of a multisite ocean seeds the site and the profile draws. "
            "'coupled' (legacy, the behaviour before 24 Oct 2026): the site and the site's "
            "profile are both drawn first from a generator seeded with the same reset seed, so "
            "on seeded episodes (every gate evaluation) each site sees only one slice of its "
            "record. 'independent': two independent streams are spawned from the seed "
            "(numpy SeedSequence(seed).spawn(2)), one for the site and one for the profile. "
            "Unseeded resets are unaffected. Ignored unless type = 'multisite'."
        ),
    )
    site_selection: Literal["random", "stratified"] = Field(
        default="random",
        description=(
            "How a multisite ocean picks the site. 'random' (legacy): uniform draw. "
            "'stratified': a seeded reset takes site = seed % n_sites, so the consecutive seeds "
            "of a gate evaluation (base + episode) cycle through the sites evenly; unseeded "
            "resets stay uniform random. Ignored unless type = 'multisite'."
        ),
    )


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
            "When position_m is \"random\", hold the source depth (m) at this "
            "value every episode and randomise only the horizontal position. "
            "None (default) samples depth as well."
        ),
    )
    frequency_hz: float = 15.0
    source_level_db: float = 190.0
    velocity_ms: float | None = None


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
    dive_reference_depth_m: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "When set, the vertical travel of a dive or climb action is "
            "scaled by min(1, local water depth / this depth), so a pitch "
            "action crosses the same fraction of the water column per step "
            "in shelf water as in water of this depth or deeper. None "
            "(default) applies the full pitch at every site: at 500 m per "
            "step a 3-9 degree pitch moves 26-78 m, more than half a 40 m "
            "water column (found 10 Nov 2026)."
        ),
    )


class SensorConfig(StrictModel):
    """Detection sensor specification.

    The detection model is resolved by name against
    ``marlin.registry.DETECTION_MODELS`` — built-ins are ``"threshold"``,
    ``"sigmoid"``, and ``"roc"``; plugins may register more.
    """

    type: str = Field(
        default="threshold",
        description=(
            "Detection model name (registry key). Built-ins: threshold | "
            "sigmoid | roc."
        ),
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
            "When position_m is \"random\", hold the platform start depth (m) "
            "at this value every episode and randomise only the horizontal "
            "position. None (default) samples depth as well."
        ),
    )
    min_depth_m: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Shallowest depth (m) the platform keeps: a climb stops here "
            "instead of at the surface. None (default) stops at 0 m, where "
            "the cached field lookup returns its fill value, not the "
            "pressure-release silence (found 10 Nov 2026)."
        ),
    )
    min_altitude_m: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Smallest height (m) above the local seabed the platform keeps. "
            "None (default) lets a dive stop on the seabed itself. Where the "
            "water is shallower than min_depth_m + min_altitude_m the "
            "platform is held at mid-water."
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
    shallow_water_depth_m: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "When set, a slice whose deepest water is shallower than this (m) is solved on the "
            "shallow_dr_coeff / shallow_dz_coeff grid instead. None (default) uses one grid everywhere."
        ),
    )
    shallow_dr_coeff: float | None = Field(default=None, gt=0.0, description="Range step in wavelengths for a shallow slice.")
    shallow_dz_coeff: float | None = Field(default=None, gt=0.0, description="Depth step in wavelengths for a shallow slice.")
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
            "(experiments/paper_a/fidelity_convergence.py, 18 Sep 2026)."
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
    reuse_range_independent_field: bool = Field(
        default=False,
        description=(
            "Median mode only: memoise the solved field by the reduced "
            "(range-independent) medium, not by source position, and solve "
            "it along the domain diagonal so it serves every source "
            "position. False (default) solves once per source position, "
            "which with random sources is once per episode."
        ),
    )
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
        description=(
            "Noise model name (registry key). Built-ins: constant | "
            "gaussian | wenz."
        ),
    )
    level_db: float = Field(
        default=90.0,
        description=(
            "Noise spectrum level NL (dB re 1 µPa²/Hz) for the constant/"
            "gaussian models. Conservative default — the Wenz parametric "
            "model at 100 Hz, shipping 4, sea state 3 gives ≈ 69 dB; "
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


# ── prog-v2 (3 Nov 2026): date-time observation component ─────────────────────────────────────────────
class DateTimeObsConfig(StrictModel):
    """The date-time observation component (Paper C revised programme, 3 Nov 2026).

    Sin and cos of the day of year and of the hour of day of the episode's ocean state: the date of
    the profile in the water (the drawn truth of a mismatch or multi-site ocean, the snapshot date of
    a real ocean). An ocean without a date (the idealised spherical stages) observes zeros in every
    slot, as ``ssp_zero_when_idealised`` does for the profile. Off by default, so a configuration
    without it observes exactly what it did before the component existed.
    """

    enabled: bool = Field(
        default=False,
        description="Add the date-time component (after sound_speed_profile, before source_bearing, snr and history).",
    )
    day_of_year: bool = Field(
        default=True,
        description=("sin and cos of 2 pi (day_of_year - 1 + hour / 24) / days_in_year (365 or 366): the season, "
                     "two slots."),
    )
    hour_of_day: bool = Field(
        default=True,
        description=("sin and cos of 2 pi hour / 24, UTC, from the state's time stamp: two slots. The daily pools carry "
                     "dates only (00:00), so this pair is constant on real oceans until a sub-daily source exists."),
    )

    @model_validator(mode="after")
    def _check_features(self) -> "DateTimeObsConfig":
        if self.enabled and not (self.day_of_year or self.hour_of_day):
            raise ValueError("observation.components.date_time enabled with neither day_of_year nor hour_of_day")
        return self
# ── end prog-v2 date-time block ───────────────────────────────────────────────────────────────────────


class ObsComponentsConfig(StrictModel):
    """Which observation components to include."""

    platform_location: bool = True
    platform_orientation: bool = True
    platform_velocity: bool = True
    history_steps: int = 2
    ocean_bounds: bool = True
    bathymetry: bool = False
    sound_speed_profile: bool = False
    source_bearing: bool = False
    snr: bool = False
    # 10 Nov 2026: the size of a pitch action where the platform is (three slots; see
    # observation.components.extract_action_sizes); disabled by default.
    action_sizes: bool = False
    # prog-v2 (3 Nov 2026): the date-time component; disabled by default.
    date_time: DateTimeObsConfig = DateTimeObsConfig()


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

    environment_encoding: Literal["absolute", "deviation", "deviation_log", "split", "fixed"] = Field(
        "absolute",
        description=(
            "How the bathymetry and sound_speed_profile components are encoded. "
            "'absolute': depths and sound speeds scaled to [0, 1] by their envelopes. "
            "'deviation': deviations from the idealised reference ocean of a curriculum's "
            "first stages, a flat seabed at reference_depth_m and a Munk profile with axis "
            "speed reference_axis_speed_m_s, scaled by the two deviation scales and clipped "
            "to [-1, 1], profile samples below the seabed zero, so both components are identically zero in the reference ocean and "
            "a warm-started network receives no gradient through them until the environment varies. "
            "'deviation_log': the same references, but the seabed samples are log(depth / reference_depth_m) "
            "scaled to +1 at depth_min_m, and the profile samples are asinh(deviation / sound_speed_knee_m_s) "
            "scaled to +-1 at +-sound_speed_deviation_scale_m_s, so shelf depths and cold shelf water stay "
            "resolved instead of saturating, while small deviations keep their resolution. "
            "'split' (24 Oct 2026): the seabed as in deviation_log; the profile's slots are split into a site "
            "label, the deviation_log value of the observed profile at the fixed depths ssp_label_depths_m, and "
            "a day state, asinh(anomaly / sound_speed_state_knee_m_s) scaled to +-1 at "
            "+-sound_speed_state_scale_m_s, where the anomaly is the observed profile minus the site's "
            "training-median profile at the fixed depths ssp_state_depths_m. Samples below the seabed, and "
            "every sample when there is no profile, are zero, so the idealised stages observe zeros as "
            "under the deviation encodings. "
            "'fixed' (31 Oct 2026): the seabed as in deviation_log; the profile is the observed sound speed itself "
            "at the fixed depths ssp_fixed_depths_m (24 by default, 0-4000 m), linearly interpolated from the "
            "profile's depth grid, against a fixed reference c0 = ssp_reference_speed_m_s with no reference profile "
            "and no site median. Each depth carries three channels (ssp_fine_channels true, the default): the coarse "
            "channel (c(z) - c0) / ssp_half_range_m_s clipped to [-1, 1], a fixed envelope c0 +- half_range "
            "(1440-1560 m/s by default, which the nine sites' pools, 1448-1557 m/s, never leave), and a fine pair "
            "sin(2 pi (c(z) - c0) / ssp_fine_period_m_s), cos(2 pi (c(z) - c0) / ssp_fine_period_m_s), a phase that "
            "turns once every ssp_fine_period_m_s (12 m/s by default) so a 0.1 m/s change moves the fine pair by "
            "about 0.05 where the coarse channel moves by 0.002; the coarse channel resolves the fine pair's "
            "every-period ambiguity. Layout of the component: all coarse values by depth, then all fine_sin by depth, then all "
            "fine_cos by depth, n_depths * 3 slots (72 by default); with ssp_fine_channels false the component is the "
            "coarse channel alone, n_depths slots, the original single-channel encoding. Samples below the seabed under "
            "the platform, or below the profile's deepest level, are -1 in every channel (the lower clip, 'no water': "
            "0 would read as c = c0 exactly, and the seabed component carries the depth). With no profile every slot "
            "is 0, the encoding of a constant c0 column. The idealised Munk stages therefore observe the non-zero "
            "constants of (c_Munk(z) - c0), so S1-S3 trained under another encoding cannot be reused."
        ),
    )
    ssp_fixed_depths_m: list[float] = Field(
        default_factory=lambda: [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0, 125.0, 150.0,
                                 200.0, 250.0, 300.0, 400.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 4000.0],
        description=("The fixed sample depths (m) of the profile observation (fixed encoding): at least 2, non-negative, "
                     "strictly increasing; 24 by default. The flat observation's profile component has "
                     "len(ssp_fixed_depths_m) * (3 if ssp_fine_channels else 1) slots"),
    )
    ssp_reference_speed_m_s: float = Field(1500.0, gt=0.0, description="Reference sound speed c0 (m/s) that maps to 0 (fixed encoding)")
    ssp_half_range_m_s: float = Field(60.0, gt=0.0, description="Sound speed offset from c0 (m/s) that maps to +-1 in the coarse channel (fixed encoding)")
    ssp_fine_channels: bool = Field(
        True,
        description=("Fixed encoding: add the fine sin/cos pair per depth after the coarse channel (layout: all coarse, "
                     "all fine_sin, all fine_cos). False gives the single coarse channel, the original encoding"),
    )
    ssp_zero_when_idealised: bool = Field(
        False,
        description=(
            "When true, the sound_speed_profile component observes zeros in an idealised ocean (one "
            "without a mismatch or multi-site ensemble), whatever the encoding, because that ocean "
            "carries no environmental information: the spherical stages of a curriculum then "
            "warm-start the real-environment stages with the profile slots at zero, as the deviation "
            "encodings did by construction. Legacy default false (the idealised column is observed)."
        ),
    )
    ssp_fine_period_m_s: float = Field(
        12.0, gt=0.0,
        description="Fixed encoding: sound speed change (m/s) over which the fine sin/cos pair turns through one period",
    )
    ssp_label_depths_m: list[float] = Field(
        default_factory=lambda: [0.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0],
        description="Fixed depths (m) of the site-label profile samples (split encoding)",
    )
    ssp_state_depths_m: list[float] = Field(
        default_factory=lambda: [0.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0],
        description="Fixed depths (m) of the day-state profile samples (split encoding)",
    )
    sound_speed_state_knee_m_s: float = Field(2.0, gt=0.0, description="Anomaly below which the day-state encoding is linear (split)")
    sound_speed_state_scale_m_s: float = Field(40.0, gt=0.0, description="Anomaly that maps to +-1 in the day-state encoding (split)")
    depth_min_m: float = Field(10.0, gt=0.0, description="Depth at which the log seabed encoding reaches +1 (deviation_log)")
    sound_speed_knee_m_s: float = Field(5.0, gt=0.0, description="Deviation below which the asinh profile encoding is linear (deviation_log)")
    reference_depth_m: float = Field(3900.0, gt=0.0, description="Flat seabed depth of the reference ocean (m)")
    reference_axis_speed_m_s: float = Field(1500.0, gt=0.0, description="Munk axis sound speed of the reference ocean (m/s)")
    depth_deviation_scale_m: float = Field(4000.0, gt=0.0, description="Shoaling that maps to a deviation of 1")
    sound_speed_deviation_scale_m_s: float = Field(50.0, gt=0.0, description="Sound speed difference that maps to a deviation of 1")

    @model_validator(mode="after")
    def _check_split_depths(self) -> "ObservationConfig":
        # The flat observation carries 16 profile slots (vector_obs._SSP_SAMPLES) under every encoding but
        # 'fixed'; the split encoding fills them with the label samples followed by the state samples.
        if self.environment_encoding == "split":
            n = len(self.ssp_label_depths_m) + len(self.ssp_state_depths_m)
            if n != 16:
                raise ValueError(
                    f"environment_encoding='split' needs len(ssp_label_depths_m) + len(ssp_state_depths_m) == 16, got {n}"
                )
            if min(self.ssp_label_depths_m + self.ssp_state_depths_m) < 0.0:
                raise ValueError("split encoding depths must be non-negative")
        # The fixed encoding sizes the component from its depth list: len(ssp_fixed_depths_m) slots per channel.
        if self.environment_encoding == "fixed":
            z = self.ssp_fixed_depths_m
            if len(z) < 2:
                raise ValueError(f"environment_encoding='fixed' needs at least 2 ssp_fixed_depths_m, got {len(z)}")
            if min(z) < 0.0:
                raise ValueError("ssp_fixed_depths_m must be non-negative")
            if any(b <= a for a, b in zip(z[:-1], z[1:])):
                raise ValueError("ssp_fixed_depths_m must be strictly increasing")
        return self

    @field_validator("norm_ranges")
    @classmethod
    def _check_ranges(
        cls, v: dict[str, tuple[float, float]]
    ) -> dict[str, tuple[float, float]]:
        from marlin.constants import NORM_BOUNDS

        for key, (lo, hi) in v.items():
            if key not in NORM_BOUNDS:
                raise ValueError(
                    f"Unknown norm_ranges key {key!r}; valid keys: "
                    f"{sorted(NORM_BOUNDS)}"
                )
            if not hi > lo:
                raise ValueError(
                    f"norm_ranges[{key!r}] must satisfy hi > lo, got [{lo}, {hi}]"
                )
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
    coverage_reward: float = Field(
        default=0.0,
        description=(
            "Search reward where the source cannot be heard, small beside the reward for reaching it: paid once per episode the "
            "first time the platform enters each coverage_cell_m square of the box, and only on a step without a "
            "detection, so that in contact the only way to earn is to close in. Held fixed across the curriculum "
            "(not searched). 0 disables the term."
        ),
    )
    coverage_cell_m: float = Field(default=3000.0, gt=0.0, description="Side of the coverage cells (m); the capture radius by default.")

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
                        f"propagation.mode = 'full' (Range-dependent) on a multisite ocean requires "
                        f"ocean.sites[{i}].bathymetry.type = 'gebco' and ocean.sites[{i}].gebco_path: "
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
        default=None, gt=0.0,
        description=(
            "Stable-Baselines3 PPO target_kl: stop the epoch loop of an update early once the "
            "approximate KL divergence from the rollout policy exceeds this value. None leaves PPO's "
            "clipping as the only safeguard. A fallback stabiliser for warm-started stage transitions "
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
    gif_freq: int = 0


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
        default=None, ge=0.0,
        description="Entropy coefficient for this stage only; later stages without their own revert to hyperparams.ent_coef",
    )

    # Hand-over of the environmental inputs (optional)
    zero_untrained_env_inputs: bool = Field(
        default=False,
        description=(
            "When the model is carried over from the previous stage (not resumed from an in-stage checkpoint), zero the "
            "first-layer weights of the bathymetry and sound-speed slots, which the idealised stages observed as zeros and "
            "therefore never trained; the carried-over policy is then at first unchanged by those inputs."
        ),
    )

    # ── prog-v2 (3 Nov 2026): alternating gate sets, plateau stop, gate checkpoint ─────────────────────
    # Every field defaults to the legacy behaviour: one fixed gate set, no plateau stop, no gate checkpoint.
    gate_alternate_sets: bool = Field(
        default=False,
        description=(
            "Alternate the promotion evaluations between two disjoint fixed episode sets: set A (seeds base + i) at "
            "the 1st, 3rd, ... evaluation and set B (seeds base + gate_set_b_offset + i) at the 2nd, 4th, ..., so two "
            "consecutive passes (required_consecutive = 2) span one A and one B evaluation. False: every evaluation "
            "uses set A (legacy)."
        ),
    )
    gate_set_b_offset: int = Field(
        default=500, ge=1,
        description="Seed offset of gate set B from set A; must be at least n_eval_episodes so the sets are disjoint.",
    )
    eval_seed_offset: int | None = Field(
        default=None, ge=0, lt=100_000,
        description=(
            "Gate set A's seed base is seed * 100000 + eval_seed_offset. None: the legacy per-index base "
            "seed * 100000 + (stage_index + 1) * 1000. A fixed offset gives the same gate sets to the same stage "
            "type whatever its position in a curriculum (e.g. a nine-site stage after Stage 1 and from scratch)."
        ),
    )
    plateau_patience: int | None = Field(
        default=None, ge=1,
        description=(
            "Plateau stop: end the stage after this many consecutive evaluations with no new best Wilson lower bound "
            "(strictly greater than every earlier evaluation's), once at least plateau_min_evals evaluations have run; "
            "the step cap still applies. None: no plateau stop (legacy)."
        ),
    )
    plateau_min_evals: int = Field(
        default=20, ge=1,
        description="Evaluations a stage must run before the plateau stop may end it.",
    )
    plateau_window: int = Field(
        default=1, ge=1,
        description=(
            "Plateau metric: 1 = the evaluation's Wilson lower bound (legacy); w > 1 = the mean success rate of the "
            "last w evaluations, so a single noisy evaluation cannot set the best (4 Nov 2026)."
        ),
    )
    plateau_after_gate: bool = Field(
        default=False,
        description=(
            "Count the plateau only once the promotion gate has passed: a stage still learning towards its gate runs "
            "to its step cap instead of stopping on early noise (4 Nov 2026)."
        ),
    )
    save_gate_model: bool = Field(
        default=False,
        description=(
            "Save the model as gate_model.zip in the stage directory when the promotion gate first passes, and record "
            "the gate step in stage_state.json; a stage that trains past its gate (early_stop false) keeps that "
            "checkpoint for the next stage."
        ),
    )

    @model_validator(mode="after")
    def _check_gate_sets(self) -> "CurriculumStageConfig":
        if self.gate_alternate_sets and self.gate_set_b_offset < self.n_eval_episodes:
            raise ValueError(
                f"gate_set_b_offset ({self.gate_set_b_offset}) must be at least n_eval_episodes ({self.n_eval_episodes}) "
                "so gate sets A and B are disjoint"
            )
        return self
    # ── end prog-v2 trainer block ─────────────────────────────────────────────────────────────────────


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
            "learning curve). None disables tracking unless a runner "
            "supplies overrides explicitly."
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
            "Multi-seed protocol for the experiment, used by "
            "experiments/paper_b/run_experiments.py when neither --seed nor "
            "--seeds is given. The core trainer uses the single `seed`."
        ),
    )
    device: str = "auto"
    hyperparams: HyperparamConfig = HyperparamConfig()
    eval: EvalConfig = EvalConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()
    wandb: WandbConfig = WandbConfig()
    curriculum: CurriculumConfig = CurriculumConfig()

