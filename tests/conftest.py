from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

DATA = Path(__file__).parent / "data"
SCENARIOS = Path(__file__).parents[1] / "examples" / "scenarios"


@pytest.fixture
def data_dir() -> Path:
    return DATA


def search_scenario(**overrides: Any) -> dict[str, Any]:
    """The deep-water search task with fixed start positions."""
    scenario: dict[str, Any] = {
        "time_step_s": 500.0,
        "ocean": {
            "type": "idealised",
            "x_km": 40.0,
            "y_km": 40.0,
            "z_m": 4000.0,
            "sound_speed": "munk",
            "bathymetry": {"type": "flat", "depth_m": 3900.0},
        },
        "propagation": {"model": {"type": "spherical"}, "mode": "per_path"},
        "noise": {"type": "constant", "level_db": 90.0},
        "platforms": [
            {
                "id": "source",
                "roles": ["target"],
                "placement": {"type": "fixed", "position_m": [30000.0, 30000.0, 500.0]},
                "tones": [{"frequency_hz": 100.0, "level_db": 190.0}],
            },
            {
                "id": "vehicle",
                "roles": ["searcher"],
                "placement": {"type": "fixed", "position_m": [5000.0, 5000.0, 100.0]},
                "dynamics": {"type": "ideal", "speed_m_s": 1.0},
                "actions": {"type": "heading_dive"},
                "sensors": {
                    "sonar": {
                        "type": "passive_sonar",
                        "detector": {"type": "threshold", "threshold_db": 10.0},
                    }
                },
                "endurance_h": 120.0,
            },
        ],
        "task": {"type": "search", "arrival_radius_m": 3000.0},
    }
    scenario.update(overrides)
    return scenario
