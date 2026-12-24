#!/usr/bin/env python
"""Tour of the configuration options: one environment per option value.

Each row changes one thing in ``examples/configs/minimal.json``, builds the
environment, steps it with random actions and prints the action and
observation spaces it ends up with. ``OPTIONS`` doubles as a reference for
what to write in a configuration file to get a given behaviour: every entry
is the fragment to merge into your own configuration.

The options that read data (a real ocean from CMEMS and GEBCO, a profile
ensemble) are shown in ``docs/tutorials/real-ocean-setup.md``; the GPU solver
(``propagation.model = "cupyram"``) takes the same settings as ``"pyram"``.

Usage
-----
    python examples/options_tour.py            # every option
    python examples/options_tour.py movement   # one group
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from marlin.config import MarlinConfig
from marlin.config.loader import load_config
from marlin.env.marlin_env import MarlinEnv

BASE_CONFIG = Path(__file__).parent / "configs" / "minimal.json"

# The parabolic-equation solver needs water-column points below the seabed, and
# a shallow constant-speed ocean keeps its fields quick to compute here.
_SHALLOW = {
    "domain": {"z_m": 700.0},
    "sound_speed": {"type": "constant", "value": 1500.0},
    "bathymetry": {"type": "flat", "depth_m": 500.0},
}

# A reward made of one legacy function instead of the named components.
_NO_COMPONENTS: list[dict[str, Any]] = []

OPTIONS: dict[str, dict[str, dict[str, Any]]] = {
    "movement": {
        "discrete, 8 turns": {
            "platform": {
                "movement": {"type": "discrete", "degrees_of_freedom": 2, "n_directions": 8}
            }
        },
        "discrete, 16 turns": {
            "platform": {
                "movement": {"type": "discrete", "degrees_of_freedom": 2, "n_directions": 16}
            }
        },
        "discrete, turn and pitch (3 degrees of freedom)": {
            "platform": {
                "movement": {"type": "discrete", "degrees_of_freedom": 3, "n_directions": 16}
            }
        },
        "continuous turn": {
            "platform": {"movement": {"type": "continuous", "degrees_of_freedom": 2}}
        },
    },
    "observation": {
        "flat vector": {"observation": {"type": "flat"}},
        "dictionary": {"observation": {"type": "dict"}},
        "image": {"observation": {"type": "image"}},
        "heading as sine and cosine": {"observation": {"heading_encoding": "sincos"}},
        "four-step history": {"observation": {"components": {"history_steps": 4}}},
        "with seabed, sound-speed profile and signal-to-noise ratio": {
            "observation": {
                "components": {"bathymetry": True, "sound_speed_profile": True, "snr": True}
            }
        },
        "not normalised": {"observation": {"normalize": False}},
    },
    "source": {
        "fixed position": {
            "source": {"type": "stationary", "position_m": [15000.0, 15000.0, 200.0]}
        },
        "new position each episode": {"source": {"position_m": "random"}},
        "moving at 2 m/s": {"source": {"type": "random_walk", "velocity_ms": 2.0}},
    },
    "sensor": {
        "hard threshold": {"platform": {"sensor": {"type": "threshold", "threshold_db": 10.0}}},
        "sigmoid detection probability": {
            "platform": {"sensor": {"type": "sigmoid", "threshold_db": 10.0, "slope": 1.0}}
        },
        "receiver operating characteristic": {"platform": {"sensor": {"type": "roc"}}},
    },
    "noise": {
        "constant level": {"noise": {"model": "constant", "level_db": 60.0}},
        "Gaussian about a level": {"noise": {"model": "gaussian", "level_db": 60.0}},
        "Wenz curves": {"noise": {"model": "wenz", "shipping": 4, "sea_state": 3}},
        "Wenz curves, correlated in time": {
            "noise": {"model": "wenz", "temporal_correlation": 0.9}
        },
    },
    "ocean": {
        "Munk profile": {"ocean": {"sound_speed": {"type": "munk"}}},
        "constant sound speed": {"ocean": {"sound_speed": {"type": "constant", "value": 1500.0}}},
        "flat seabed": {"ocean": {"bathymetry": {"type": "flat", "depth_m": 5000.0}}},
        "sloping seabed": {
            "ocean": {"bathymetry": {"type": "slope", "depth_m": 4000.0, "gradient": {"x": 0.02}}}
        },
        "seamount": {
            "ocean": {"bathymetry": {"type": "seamount", "seamount": {"height_m": 1500.0}}}
        },
        "rough seabed": {
            "ocean": {"bathymetry": {"noise": {"amplitude_m": 50.0, "wavelength_m": 2000.0}}}
        },
        "sediment sound-speed gradient": {
            "ocean": {"sediment": {"gradient": {"preset": "terrigenous"}}}
        },
    },
    "propagation": {
        "spherical spreading": {"propagation": {"model": "spherical"}},
        "parabolic equation, one field held for the episode": {
            "ocean": _SHALLOW,
            "propagation": {"model": "pyram", "mode": "median"},
        },
        "parabolic equation, solved along the path at each step": {
            "ocean": _SHALLOW,
            "propagation": {"model": "pyram", "mode": "per_step"},
        },
        "parabolic equation, full field at each step": {
            "ocean": _SHALLOW,
            "propagation": {"model": "pyram", "mode": "full"},
        },
    },
    "reward": {
        "named components (the base configuration)": {},
        "components: proximity shaping": {
            "reward": {
                "components": [
                    {"type": "proximity", "weight": 0.1},
                    {"type": "exclusive_terminal", "params": {"success_value": 10.0}},
                ]
            }
        },
        "components: Fisher information": {
            "reward": {"components": [{"type": "fisher_information"}, {"type": "step_penalty"}]}
        },
        "function: detection": {"reward": {"type": "detection", "components": _NO_COMPONENTS}},
        "function: detection with terminal bonus": {
            "reward": {"type": "detect_with_terminal_bonus", "components": _NO_COMPONENTS}
        },
        "function: navigation": {"reward": {"type": "navigation", "components": _NO_COMPONENTS}},
        "function: Fisher information": {
            "reward": {"type": "fisher", "components": _NO_COMPONENTS}
        },
        "function: terminal only": {"reward": {"type": "terminal", "components": _NO_COMPONENTS}},
        "function: step penalty": {
            "reward": {"type": "step_penalty", "components": _NO_COMPONENTS}
        },
    },
}


def merged(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """``base`` with ``override`` laid over it; nested sections merge, lists replace."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merged(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def configuration(group: str, label: str) -> MarlinConfig:
    """The base configuration with one option of the tour applied."""
    base = load_config(BASE_CONFIG).model_dump(mode="json")
    return MarlinConfig.model_validate(merged(base, OPTIONS[group][label]))


def describe(space: Any) -> str:
    """A space in a few words."""
    if hasattr(space, "n"):
        return f"{space.n} discrete"
    if hasattr(space, "spaces"):
        return "dict of " + ", ".join(space.spaces)
    return f"box {space.shape}"


def tour(
    groups: list[str] | None = None, steps: int = 5
) -> Iterator[tuple[str, str, str, str, float]]:
    """Build and step one environment per option; yield what each looks like."""
    for group in groups or list(OPTIONS):
        for label in OPTIONS[group]:
            env = MarlinEnv(configuration(group, label))
            env.reset(seed=0)
            total = 0.0
            for _ in range(steps):
                _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                total += float(reward)
                if terminated or truncated:
                    break
            yield group, label, describe(env.action_space), describe(env.observation_space), total
            env.close()


def main(argv: list[str] | None = None) -> None:
    groups = (sys.argv[1:] if argv is None else argv) or None
    unknown = set(groups or ()) - set(OPTIONS)
    if unknown:
        raise SystemExit(f"unknown group {sorted(unknown)}; choose from {list(OPTIONS)}")
    width = max(len(label) for options in OPTIONS.values() for label in options)
    print(f"{'option':<{width + 13}}  {'actions':<13}  {'observation':<34}  reward, 5 steps")
    for group, label, actions, observation, total in tour(groups):
        print(f"{group:<11}  {label:<{width}}  {actions:<13}  {observation:<34}  {total:+.2f}")


if __name__ == "__main__":
    main()
