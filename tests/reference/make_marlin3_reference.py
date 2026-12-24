"""Write reference values from MARLIN3 3.1 for the parity tests.

Run once, with an environment in which MARLIN3 is installed:

    python tests/reference/make_marlin3_reference.py path/to/env_atl3.json

The outputs in ``tests/data`` are committed; the tests do not need MARLIN3.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
from marlin.config.loader import load_config
from marlin.env.marlin_env import MarlinEnv

from marlin.ocean.base import OceanSlice

OUT = Path(__file__).resolve().parents[1] / "data"


def rollout(config: dict, name: str, steps: int) -> None:
    env = MarlinEnv(load_config(config))
    obs, info = env.reset(seed=0)
    actions = np.random.default_rng(0).integers(0, env.action_space.n, steps)
    record = {"obs": [obs], "snr": [info["snr"]], "reward": [], "position": [], "done": []}
    for action in actions:
        obs, reward, terminated, _, info = env.step(int(action))
        record["obs"].append(obs)
        record["snr"].append(info["snr"])
        record["reward"].append(reward)
        record["position"].append(env.platform.position.copy())
        record["done"].append(terminated)
        if terminated:
            break
    extra = {}
    cached = getattr(env, "_cached_prop", None)
    if cached is not None:
        result = cached._active.result
        # Every 25th range and depth keeps the file small.
        extra = {
            "field_ranges": result.ranges[::25],
            "field_depths": result.depths[::25],
            "field_loss": result.pl_grid[::25, ::25].astype(np.float32),
        }
    np.savez_compressed(
        OUT / f"marlin3_{name}.npz",
        actions=actions[: len(record["reward"])],
        **{k: np.asarray(v) for k, v in record.items()},
        **extra,
    )
    print(name, len(record["reward"]), "steps, last snr", record["snr"][-1])


def packing() -> None:
    """PyRAM inputs for a range-dependent slice with a sediment gradient."""
    rng = np.random.default_rng(1)
    n, depths = 60, np.arange(0.0, 1001.0, 10.0)
    ranges = np.linspace(0.0, 20_000.0, n)
    speeds = 1500.0 + 0.017 * depths[None, :] + np.repeat(rng.normal(0, 1, (6, 1)), 10, axis=0)
    water = np.linspace(300.0, 900.0, n)
    sediment = np.repeat(np.array([[1.8, 1.1, 0.5], [1.2, 0.99, 0.1], [2.0, 1.2, 0.9]]), 20, axis=0)
    rr, zz = np.meshgrid(ranges, depths, indexing="ij")
    sl = OceanSlice(
        sound_speeds=speeds,
        ranges=ranges,
        depths=depths,
        bathymetry=water,
        density=sediment[:, 0],
        ssr=sediment[:, 1],
        attenuation=sediment[:, 2],
        source_depth=50.0,
        receiver_depth=50.0,
        total_range=20_000.0,
        rr_mesh=rr,
        zz_mesh=zz,
        sediment_gradient_s=1.0,
        sediment_gradient_layer_m=100.0,
    )
    np.savez_compressed(
        OUT / "marlin3_ram_packing.npz",
        ranges=ranges,
        depths=depths,
        sound_speed=speeds,
        water_depth=water,
        density=sediment[:, 0],
        speed_ratio=sediment[:, 1],
        attenuation=sediment[:, 2],
        **{f"out_{k}": v for k, v in sl.prepare_for_pyram().items()},
    )
    print("packing written")


def main() -> None:
    base = {k: v for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
    base["ocean"]["sediment"] = {
        "type": "uniform",
        "uniform": {"density": 1.145, "ssr": 0.98, "attenuation": 0.081},
    }
    OUT.mkdir(exist_ok=True)
    rollout(copy.deepcopy(base), "search_spherical", 80)
    pe = copy.deepcopy(base)
    pe["propagation"] = {"model": "pyram", "mode": "median", "slice_resolution_m": 10.0}
    rollout(pe, "search_range_independent", 80)
    packing()


if __name__ == "__main__":
    main()
