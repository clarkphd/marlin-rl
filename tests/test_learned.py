"""Localisation with no tracker: the policy gives the estimate and chooses when to transmit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import SCENARIOS
from marlin.batched import BatchedLocalisation

SCENARIO = SCENARIOS / "four_auv_learned_localisation.json"


def test_the_estimate_and_the_transmit_choice_come_from_the_action() -> None:
    env = BatchedLocalisation(SCENARIO, n=6, seed=0)
    assert env.learned and env.particles.shape[2] == 1
    target = env.position[:, env.targets[0], :2] / env.size[:2]
    actions = np.zeros((6, 4, 4))
    actions[..., 2:4] = target[:, None, :]  # every agent names the true position
    actions[:3, :, 1] = 1.0  # and the first three environments transmit
    env.step(actions)
    np.testing.assert_allclose(env._error(env._belief()[0]), 0.0, atol=1e-6)
    assert env.sent[:3].all() and not env.sent[3:].any()
    # Naming the true position for the hold time ends every episode in success.
    finished = []
    for _ in range(12):
        finished += env.step(actions)[5]
        actions[..., 2:4] = (env.position[:, env.targets[0], :2] / env.size[:2])[:, None, :]
    assert len(finished) == 6 and all(s["success"] == 1.0 for s in finished)
    assert finished[0]["transmissions_per_step"] == 1.0
    assert finished[-1]["transmissions_per_step"] == 0.0


def test_a_silent_team_hears_nothing() -> None:
    env = BatchedLocalisation(SCENARIO, n=4, seed=0)
    actions = np.zeros((4, 4, 4))
    for _ in range(5):
        env.step(actions)
    assert not env.heard.any() and int(env.messages[:, 0].sum()) == 0


@pytest.mark.rl
def test_recurrent_trainer_runs_and_its_policy_can_be_evaluated(tmp_path: Path) -> None:
    from marlin.baselines import evaluate, trained_policy
    from marlin.train.mappo import MappoConfig
    from marlin.train.recurrent import train_recurrent

    config = MappoConfig(total_steps=512, n_envs=8, rollout_steps=32, epochs=1, hidden=32)
    policy = train_recurrent(SCENARIO, tmp_path, config)
    result = evaluate(SCENARIO, trained_policy(policy), episodes=2)
    assert result["episodes_run"] == 2 and "transmissions_per_step" in result


def test_the_estimate_is_fitted_only_on_episodes_that_have_ended(tmp_path: Path) -> None:
    """Experience is held back until its episodes are over, so no running episode's target leaks."""
    import json

    from marlin.train.mappo import MappoConfig
    from marlin.train.recurrent import train_recurrent

    spec = json.loads(SCENARIO.read_text())
    spec["task"]["max_steps"] = 16
    path = tmp_path / "short.json"
    path.write_text(json.dumps(spec))
    # Held for ceil(16 / 8) + 2 = 4 updates: the first three fit no estimate.
    config = MappoConfig(total_steps=6 * 8 * 4, n_envs=4, rollout_steps=8, hidden=16)
    train_recurrent(path, tmp_path / "run", config)
    rows = [
        json.loads(line) for line in (tmp_path / "run" / "progress.jsonl").read_text().splitlines()
    ]
    losses = [row["estimate_loss"] for row in rows]
    assert losses[:3] == [0.0, 0.0, 0.0]
    assert all(loss != 0.0 for loss in losses[3:])


def test_the_network_sees_its_own_last_estimate_as_an_offset() -> None:
    """The estimate a policy gave at one step comes back in its next observation."""
    import json

    import numpy as np

    from conftest import SCENARIOS
    from marlin.batched import make_batched

    spec = json.loads((SCENARIOS / "four_auv_learned_localisation.json").read_text())
    spec["task"]["observation"] = [{"type": "own_estimate", "range_m": 30000.0}]
    env = make_batched(spec, 4, seed=0)
    actions = np.zeros((4, env.A, 4))
    actions[..., 2], actions[..., 3] = 0.9, 0.1
    env.step(actions)
    own = env.nav_position[:, env.agents, :2]
    expected = ((np.array([0.9, 0.1]) * env.size[:2] - own) / 30000.0 + 1.0) / 2.0
    assert np.allclose(env.observe()[0], expected, atol=1e-5)


@pytest.mark.rl
def test_a_network_is_taught_by_a_policy_that_carries_trackers(tmp_path: Path) -> None:
    """The lesson is the teacher's action and its tracker's estimate; the result flies alone."""
    import json

    from marlin.baselines import evaluate, trained_policy
    from marlin.batched.taught import TaughtLocalisation
    from marlin.train.mappo import MappoConfig, train
    from marlin.train.taught import train_taught

    teacher_scenario = SCENARIOS / "four_auv_localisation.json"
    small = MappoConfig(total_steps=640, n_envs=8, rollout_steps=40, epochs=1, torch_threads=1)
    teacher = train(teacher_scenario, tmp_path / "teacher", small, backend="batched")

    scenario = SCENARIOS / "four_auv_learned_localisation_feedback.json"
    env = TaughtLocalisation(
        scenario, 5, seed=0, teacher_scenario=teacher_scenario, teacher_policy=teacher
    )
    assert env.learned and env.particles.shape[2] > 1  # trackers run beside the network
    action, where = env.lesson()
    assert action.shape == (5, 4) and where.shape == (5, 4, 2)
    assert np.all((where >= 0.0) & (where <= 1.0))

    config = MappoConfig(total_steps=512, n_envs=8, rollout_steps=32, epochs=1, hidden=32)
    policy = train_taught(
        scenario, teacher_scenario, teacher, tmp_path / "run", config, teacher_flies_steps=256
    )
    rows = [
        json.loads(line) for line in (tmp_path / "run" / "progress.jsonl").read_text().splitlines()
    ]
    assert rows[0]["teacher_share"] > rows[-1]["teacher_share"] == 0.0
    assert all(0.0 <= row["agreement"] <= 1.0 for row in rows)
    result = evaluate(scenario, trained_policy(policy), episodes=2)
    assert result["episodes_run"] == 2
