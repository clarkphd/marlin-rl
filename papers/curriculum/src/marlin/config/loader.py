"""Configuration I/O: load, merge, and validate JSON configs.

Usage::

    from marlin.config import load_config
    cfg = load_config("my_env.json")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from marlin.config.schema import MarlinConfig, TrainingConfig


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *overrides* into *base* (in-place)."""
    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _strip_comment_keys(data: Any) -> Any:
    """Recursively drop documentation keys (starting with ``$`` or ``_``).

    JSON has no comment syntax, so MARLIN configs conventionally carry
    ``"$comment"`` / ``"_description"`` keys. These are stripped before
    validation; every *other* unknown key is a hard error (the schema is
    ``extra="forbid"``) so a typo like ``"detection_bonus"`` for
    ``"detection_reward"`` fails loudly instead of silently running the
    experiment with defaults.
    """
    if isinstance(data, dict):
        return {
            k: _strip_comment_keys(v)
            for k, v in data.items()
            if not (isinstance(k, str) and k.startswith(("$", "_")))
        }
    if isinstance(data, list):
        return [_strip_comment_keys(v) for v in data]
    return data


def load_config(
    source: str | Path | dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> MarlinConfig:
    """Load and validate a :class:`MarlinConfig` from JSON or dict.

    Parameters
    ----------
    source
        Path to a JSON file **or** a raw dictionary.
    overrides
        Optional dictionary merged on top before validation
        (useful for CLI / curriculum stage overrides).

    Returns
    -------
    MarlinConfig
        Fully-validated configuration object.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        with path.open() as f:
            data: dict[str, Any] = json.load(f)
    else:
        data = dict(source)

    if overrides:
        data = _deep_merge(data, overrides)

    return MarlinConfig.model_validate(_strip_comment_keys(data))


def load_training_config(
    source: str | Path | dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> TrainingConfig:
    """Load and validate a :class:`TrainingConfig`."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        with path.open() as f:
            data: dict[str, Any] = json.load(f)
    else:
        data = dict(source)

    if overrides:
        data = _deep_merge(data, overrides)

    return TrainingConfig.model_validate(_strip_comment_keys(data))


def save_config(config: MarlinConfig | TrainingConfig, path: str | Path) -> Path:
    """Serialise a config to JSON.

    Parameters
    ----------
    config
        A validated config object.
    path
        Destination file path.

    Returns
    -------
    Path
        The written file path.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(config.model_dump_json(indent=2, by_alias=True))
    return p
