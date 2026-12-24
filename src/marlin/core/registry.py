"""Named registries: every swappable part of MARLIN is created by name.

A scenario file names its parts (``{"type": "munk", ...}``); the registry
turns the name and the remaining keys into an object. Third-party packages
add parts through the ``marlin.plugins`` entry-point group: each entry point
is a module that registers its classes when imported.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from typing import Any, Generic, TypeVar

T = TypeVar("T")

_PLUGIN_GROUP = "marlin.plugins"
_plugins_loaded = False


def load_plugins() -> None:
    """Import every installed ``marlin.plugins`` entry point once."""
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True
    for entry in entry_points(group=_PLUGIN_GROUP):
        entry.load()


class Registry(Generic[T]):
    """Maps a name to a factory for one kind of part."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Class or function decorator that registers a factory under ``name``."""

        def decorator(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._factories:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            self._factories[name] = factory
            return factory

        return decorator

    def names(self) -> list[str]:
        load_plugins()
        return sorted(self._factories)

    def create(self, spec: Mapping[str, Any] | str, **extra: Any) -> T:
        """Build a part from ``{"type": name, **params}`` (or a bare name).

        ``extra`` holds objects the caller supplies (for example the ocean),
        passed only to factories that accept them by keyword.
        """
        if isinstance(spec, str):
            spec = {"type": spec}
        params = dict(spec)
        try:
            name = params.pop("type")
        except KeyError:
            raise ValueError(f"a {self.kind} needs a 'type'; got {dict(spec)}") from None
        if name not in self._factories:
            load_plugins()
        if name not in self._factories:
            raise ValueError(
                f"unknown {self.kind} '{name}'; available: {', '.join(sorted(self._factories))}"
            )
        factory = self._factories[name]
        accepted = _keyword_names(factory)
        for key, value in extra.items():
            if accepted is None or key in accepted:
                params.setdefault(key, value)
        try:
            return factory(**params)
        except TypeError as exc:
            raise ValueError(f"{self.kind} '{name}': {exc}") from exc


def _keyword_names(factory: Callable[..., Any]) -> set[str] | None:
    """Keyword names a factory accepts, or ``None`` when it takes ``**kwargs``."""
    import inspect

    try:
        parameters = inspect.signature(factory).parameters.values()
    except (TypeError, ValueError):
        return set()
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return None
    return {p.name for p in parameters}
