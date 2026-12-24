"""The new code reproduces MARLIN3 3.1, the version behind the thesis.

Reference values were written by ``tests/reference/make_marlin3_reference.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import search_scenario
from marlin.config import make_single
from marlin.ocean.base import Section
from marlin.propagation.ram import ram_inputs


def _replay(scenario: dict, reference: Path) -> dict[str, np.ndarray]:
    ref = np.load(reference)
    env = make_single(scenario)
    obs, info = env.reset(seed=0)
    out = {"obs": [obs], "snr": [info["snr_db"]], "reward": [], "position": [], "done": []}
    for action in ref["actions"]:
        obs, reward, terminated, _, info = env.step(int(action))
        out["obs"].append(obs)
        out["snr"].append(info["snr_db"])
        out["reward"].append(reward)
        out["position"].append(env.world.platforms["vehicle"].state.position.copy())
        out["done"].append(terminated)
    return {k: np.asarray(v) for k, v in out.items()} | {"ref": ref}  # type: ignore[dict-item]


def test_search_with_spherical_spreading_matches_marlin3(data_dir: Path) -> None:
    out = _replay(search_scenario(), data_dir / "marlin3_search_spherical.npz")
    ref = out["ref"]
    np.testing.assert_allclose(out["position"], ref["position"], atol=1e-6)
    np.testing.assert_allclose(out["snr"], ref["snr"], atol=1e-9)
    np.testing.assert_allclose(out["reward"], ref["reward"], atol=1e-12)
    np.testing.assert_allclose(out["obs"], ref["obs"], atol=1e-6)
    np.testing.assert_array_equal(out["done"], ref["done"])


@pytest.mark.pe
def test_search_with_one_parabolic_equation_field_matches_marlin3(data_dir: Path) -> None:
    pytest.importorskip("pyram")
    scenario = search_scenario(
        propagation={"model": {"type": "ram"}, "mode": "range_independent", "spacing_m": 10.0}
    )
    out = _replay(scenario, data_dir / "marlin3_search_range_independent.npz")
    ref = out["ref"]
    np.testing.assert_allclose(out["position"], ref["position"], atol=1e-6)
    # MARLIN3 overwrote the water sound speed on grid levels below the seabed with a
    # sediment value; the new ocean keeps the water profile. The fields differ by a
    # median of 0.006 dB, and by up to 0.03 dB along this track.
    np.testing.assert_allclose(out["snr"], ref["snr"], atol=0.05)
    np.testing.assert_allclose(out["reward"], ref["reward"], atol=1e-12)
    np.testing.assert_allclose(out["obs"], ref["obs"], atol=2e-3)


def test_ram_inputs_match_marlin3_packing(data_dir: Path) -> None:
    ref = np.load(data_dir / "marlin3_ram_packing.npz")
    section = Section(
        ranges=ref["ranges"],
        depths=ref["depths"],
        sound_speed=ref["sound_speed"],
        water_depth=ref["water_depth"],
        density=ref["density"],
        speed_ratio=ref["speed_ratio"],
        attenuation=ref["attenuation"],
        gradient_per_s=1.0,
        gradient_layer_m=100.0,
    )
    packed = ram_inputs(section)
    for key, value in packed.items():
        np.testing.assert_allclose(value, ref[f"out_{key}"], rtol=0, atol=1e-9, err_msg=key)
