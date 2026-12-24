"""Training options."""

from __future__ import annotations

from pathlib import Path

from conftest import SCENARIOS


def test_training_can_start_from_a_saved_policy(tmp_path: Path) -> None:
    import torch

    from marlin.train.mappo import MappoConfig, train

    scenario = SCENARIOS / "two_auv_localisation.json"
    cfg = MappoConfig(total_steps=256, n_envs=4, rollout_steps=32)
    first = train(scenario, tmp_path / "a", cfg, backend="batched")
    saved = torch.load(first, weights_only=False)["model"]
    slow = MappoConfig(total_steps=128, n_envs=4, rollout_steps=32, learning_rate=0.0)
    second = train(scenario, tmp_path / "b", slow, backend="batched", start=first)
    again = torch.load(second, weights_only=False)["model"]
    weights = [k for k in saved if k.endswith(("weight", "bias"))]
    assert weights and all(torch.equal(saved[k], again[k]) for k in weights)


def test_learning_rate_falls_to_zero_over_the_settling_steps() -> None:
    import torch

    from marlin.train.mappo import MappoConfig, settle

    optimiser = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    cfg = MappoConfig(total_steps=100, learning_rate=0.2, settle_steps=40)
    rates = []
    for steps in (0, 60, 80, 100):
        settle(optimiser, cfg, steps)
        rates.append(optimiser.param_groups[0]["lr"])
    assert rates == [0.2, 0.2, 0.1, 0.0]
    settle(optimiser, MappoConfig(total_steps=100, learning_rate=0.2), 100)
    assert optimiser.param_groups[0]["lr"] == 0.2
