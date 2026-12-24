"""Many copies of one scenario stepped together as arrays."""

from pathlib import Path
from typing import Any

from marlin.batched.localisation import BatchedLocalisation


def make_batched(
    scenario: str | Path | dict[str, Any], n: int, seed: int = 0
) -> BatchedLocalisation:
    """The batched environment for a scenario, chosen by its task."""
    from marlin.batched.multisource import BatchedMultiSource
    from marlin.config.scenario import load_scenario

    kind = load_scenario(scenario).task.get("type")
    if kind == "localise_many":
        return BatchedMultiSource(scenario, n, seed)
    return BatchedLocalisation(scenario, n, seed)


__all__ = ["BatchedLocalisation", "make_batched"]
