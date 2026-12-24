"""String enumerations for all MARLIN3 configuration options."""

from __future__ import annotations

from enum import Enum


class _StrEnum(str, Enum):
    """Base for string enums that serialise to their value."""

    def __str__(self) -> str:
        return self.value


# ── Ocean ──────────────────────────────────────────────────────────────


class OceanType(_StrEnum):
    """Type of ocean environment."""

    IDEALISED = "idealised"
    REAL = "real"
    MISMATCH = "mismatch"
    MULTISITE = "multisite"


class SSPType(_StrEnum):
    """Sound-speed profile type."""

    CONSTANT = "constant"
    MUNK = "munk"


class BathymetryType(_StrEnum):
    """Bathymetry shape.

    ``FLAT``, ``SLOPE`` and ``SEAMOUNT`` are synthetic. ``GEBCO`` is read from
    the grid named by ``ocean.gebco_path`` and belongs to a real-data ocean.
    """

    FLAT = "flat"
    SLOPE = "slope"
    SEAMOUNT = "seamount"
    GEBCO = "gebco"


class SeabedShape(_StrEnum):
    """Legacy alias for BathymetryType."""

    FLAT = "flat"
    SLOPE = "slope"
    SEAMOUNT = "seamount"


class SedimentType(_StrEnum):
    """Sediment model selection.

    ``DATABASE`` uses the APL-UW stitched-grid lookup by lat/lon.
    ``UNIFORM`` applies constant properties everywhere.
    """

    DATABASE = "database"
    UNIFORM = "uniform"


class SedimentGradientPreset(_StrEnum):
    """Sound-speed gradient below the seabed (``ocean.sediment.gradient.preset``).

    ``NONE`` keeps the fluid half-space at one sound speed. The named
    presets apply the sea-floor gradients of Hamilton (1979) for the three
    principal deep-sea sediment types (``marlin.constants``). ``CUSTOM``
    uses ``ocean.sediment.gradient.value_s``.
    """

    NONE = "none"
    TERRIGENOUS = "terrigenous"
    SILICEOUS = "siliceous"
    CALCAREOUS = "calcareous"
    CUSTOM = "custom"


# ── Propagation ────────────────────────────────────────────────────────


class PropagationModel(_StrEnum):
    """Acoustic propagation model selection."""

    SPHERICAL = "spherical"
    PYRAM = "pyram"
    CUPYRAM = "cupyram"


class PropagationMode(_StrEnum):
    """Propagation execution mode.

    Only :attr:`MEDIAN` is special-cased by
    :class:`~marlin.env.marlin_env.MarlinEnv`, which wraps the propagation
    backend in a :class:`~marlin.acoustics.cached.CachedPropagation`: the
    field is solved once per episode reset and every subsequent step is a
    bilinear lookup.

    Every other value means "no cache": the backend is called directly, so
    the field is re-solved on every environment step.  :attr:`FULL` and
    :attr:`PER_STEP` are therefore **synonyms**; ``per_step`` is retained
    only because older stage definitions use that spelling.  Prefer
    ``full``, which is the name used in the papers and in the shipped
    configs.

    The papers call ``median`` the Range-independent setting and ``full`` the
    Range-dependent setting.  Cost, measured 10 Sep 2026 at 15 Hz (Apple M4,
    single environment): ``median`` steps at ~1.43e4 steps/s after a 0.024 s
    solve at reset on a 500 m column; ``full``/``per_step`` step at ~50
    steps/s on that column and ~39 steps/s on the 4.9 km ATL3 column, about
    300 times slower.
    """

    FULL = "full"
    MEDIAN = "median"
    #: Deprecated spelling of :attr:`FULL` — identical behaviour.
    PER_STEP = "per_step"


# ── Entities ───────────────────────────────────────────────────────────


class SourceType(_StrEnum):
    """Source motion type.

    ``stationary`` holds the source where the episode places it.
    ``random_walk`` moves it at ``source.velocity_ms`` along a horizontal
    heading drawn from the seeded generator at each reset, reflected at the
    domain boundary; the heading is not redrawn within an episode.
    """

    STATIONARY = "stationary"
    RANDOM_WALK = "random_walk"


class MovementType(_StrEnum):
    """Platform movement type."""

    DISCRETE = "discrete"
    CONTINUOUS = "continuous"


class SensorType(_StrEnum):
    """Sensor detection model."""

    THRESHOLD = "threshold"
    SIGMOID = "sigmoid"
    ROC = "roc"


# ── Observation ────────────────────────────────────────────────────────


class ObsType(_StrEnum):
    """Observation space format."""

    FLAT = "flat"
    DICT = "dict"
    IMAGE = "image"


# ── Noise ──────────────────────────────────────────────────────────────


class NoiseModelType(_StrEnum):
    """Ambient noise model."""

    CONSTANT = "constant"
    GAUSSIAN = "gaussian"
    WENZ = "wenz"


# ── Reward ─────────────────────────────────────────────────────────────


class RewardID(_StrEnum):
    """Built-in reward function identifiers."""

    DETECTION = "detection"
    DETECT_WITH_TERMINAL_BONUS = "detect_with_terminal_bonus"
    NAVIGATION = "navigation"
    FISHER = "fisher"
    TERMINAL = "terminal"
    STEP_PENALTY = "step_penalty"
    CUSTOM = "custom"
