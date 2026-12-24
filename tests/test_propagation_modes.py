"""The two propagation modes solve as often as the documentation says."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from marlin.config import make_single

SCENARIO = Path(__file__).parents[1] / "examples" / "scenarios" / "search_deep_water.json"


@pytest.mark.parametrize("mode, solves_per_step", [("per_path", 1), ("range_independent", 0)])
def test_range_dependent_ram_solves_at_every_step(mode: str, solves_per_step: int) -> None:
    pytest.importorskip("pyram")
    spec = json.loads(SCENARIO.read_text())
    spec["ocean"]["bathymetry"] = {"type": "slope", "depth_m": 3500.0, "slope_deg": 0.8}
    spec["platforms"][0]["tones"][0]["frequency_hz"] = 15.0
    spec["propagation"] = {"model": {"type": "ram"}, "mode": mode, "spacing_m": 50.0}
    env = make_single(spec)
    env.reset(seed=0)
    env.action_space.seed(0)
    service = env.unwrapped.world.propagation  # type: ignore[attr-defined]
    for _ in range(4):
        before = service.solves
        env.step(env.action_space.sample())
        assert service.solves - before == solves_per_step
