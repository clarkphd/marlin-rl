"""Plugin registries for swappable MARLIN components.

MARLIN resolves its propagation-loss models, detection (sensor) models,
ambient-noise models, reward functions, and reward components **by name**
through the registries in this module.  Built-in implementations register
themselves when their factory module is imported; external packages can add
their own models without touching MARLIN's source via either route:

1. **Direct registration** (script / notebook)::

       from marlin.registry import PROPAGATION_MODELS

       @PROPAGATION_MODELS.register("my_pe")
       def _build_my_pe(config):
           return MyPEModel(dr=config.slice_resolution_m)

   then select it from config exactly like a built-in::

       {"propagation": {"model": "my_pe"}}

2. **Entry points** (installable plugin package) — expose a no-argument
   callable in the ``marlin3.plugins`` group in ``pyproject.toml``::

       [project.entry-points."marlin3.plugins"]
       my_models = "my_package.marlin_plugin:register"

   The callable is invoked lazily the first time a registry lookup misses,
   so plugins are discovered automatically once installed.

Each registry stores *builder callables*, not instances.  Builder signatures
are fixed per registry and documented on the registry instances below.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

_ENTRY_POINT_GROUP = "marlin3.plugins"
_entry_points_loaded = False

F = TypeVar("F", bound=Callable[..., Any])


def _load_entry_point_plugins() -> None:
    """Import and run all ``marlin3.plugins`` entry points (once)."""
    global _entry_points_loaded
    if _entry_points_loaded:
        return
    _entry_points_loaded = True

    from importlib.metadata import entry_points

    for ep in entry_points(group=_ENTRY_POINT_GROUP):
        try:
            register = ep.load()
            register()
            logger.info("Loaded MARLIN plugin entry point %r", ep.name)
        except Exception as exc:  # noqa: BLE001 — a broken plugin must not kill MARLIN
            logger.warning("Failed to load MARLIN plugin %r: %s", ep.name, exc)


class Registry:
    """A named mapping from string keys to builder callables.

    Parameters
    ----------
    kind
        Human-readable component family (used in error messages).
    builder_signature
        Documentation string describing the expected builder call signature.
    """

    def __init__(self, kind: str, builder_signature: str) -> None:
        self.kind = kind
        self.builder_signature = builder_signature
        self._builders: dict[str, Callable[..., Any]] = {}

    @staticmethod
    def _normalise(name: str) -> str:
        return str(name).strip().lower()

    def register(
        self, name: str, builder: Callable[..., Any] | None = None
    ) -> Callable[[F], F] | Callable[..., Any]:
        """Register *builder* under *name*.

        Usable directly (``registry.register("x", build_x)``) or as a
        decorator (``@registry.register("x")``).  Re-registering an existing
        name replaces it with a warning, so plugins can deliberately override
        built-ins.
        """
        key = self._normalise(name)

        def _store(fn: F) -> F:
            if key in self._builders and self._builders[key] is not fn:
                logger.warning(
                    "Overriding %s model %r in registry.", self.kind, key
                )
            self._builders[key] = fn
            return fn

        if builder is not None:
            return _store(builder)
        return _store

    def get(self, name: str) -> Callable[..., Any]:
        """Return the builder for *name*, loading plugins on first miss.

        Raises
        ------
        ValueError
            If *name* is not registered, listing the available names.
        """
        key = self._normalise(name)
        if key not in self._builders:
            _load_entry_point_plugins()
        if key not in self._builders:
            raise ValueError(
                f"Unknown {self.kind} model {name!r}. "
                f"Registered: {sorted(self._builders)}. "
                f"Register your own with marlin.registry — builder signature: "
                f"{self.builder_signature}"
            )
        return self._builders[key]

    def names(self) -> list[str]:
        """Sorted list of registered names (built-ins + loaded plugins)."""
        return sorted(self._builders)

    def __contains__(self, name: str) -> bool:
        return self._normalise(name) in self._builders

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._builders))

    def __repr__(self) -> str:
        return f"Registry({self.kind!r}, names={self.names()})"


# ── the registries ────────────────────────────────────────────────────
#
# Builders are registered by the factory module of each subsystem (imported
# with the subsystem package), so `import marlin` wires up all built-ins.

PROPAGATION_MODELS = Registry(
    "propagation",
    "builder(config: PropagationConfig) -> PropagationBase",
)

DETECTION_MODELS = Registry(
    "detection/sensor",
    "builder(config: SensorConfig, rng: numpy.random.Generator | None) -> Sensor",
)

NOISE_MODELS = Registry(
    "ambient noise",
    "builder(config: NoiseConfig, rng: numpy.random.Generator | None) -> NoiseModel",
)

REWARD_FUNCTIONS = Registry(
    "reward function",
    "builder(config: RewardConfig) -> RewardFunction",
)

REWARD_COMPONENTS = Registry(
    "reward component",
    "builder(**params) -> RewardComponent",
)

BASELINE_POLICIES = Registry(
    "baseline policy",
    "builder(env, **params) -> BasePolicy",
)
