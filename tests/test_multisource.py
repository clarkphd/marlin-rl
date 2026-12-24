"""Several sources: one tracker per line, existence, false alarms and the OSPA distance."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from conftest import SCENARIOS
from marlin.batched import make_batched
from marlin.batched.multisource import BatchedMultiSource

PATH = SCENARIOS / "batched_only" / "two_source_localisation.json"


def build(n: int = 8, **task: Any) -> BatchedMultiSource:
    spec = json.loads(PATH.read_text())
    spec["task"].update(task)
    env = make_batched(spec, n, seed=0)
    assert isinstance(env, BatchedMultiSource)
    return env


def test_one_tracker_for_each_agent_and_line() -> None:
    env = build()
    assert env.particles.shape[:2] == (8, 4 * 3)
    assert env.exist.shape == (8, 4, 3)
    assert not env.present[:, 2].any()  # nothing ever sounds on the third line
    assert env.observe()[0].shape == (8, 4, env.obs_size)


def test_distance_counts_missing_surplus_and_misplaced_tracks() -> None:
    env = build(n=1, cutoff_m=5000.0)
    env.present[0] = [True, True, False]
    truth = env.position[0, env.line_source[:2], :2]

    def place(points: list[Any], declared: list[bool]) -> float:
        env.exist[0] = np.where(declared, 0.9, 0.1)
        for k, point in enumerate(points):
            cloud = env.particles[0, k :: env.K][..., :2]  # line k of every agent
            cloud[:] = np.asarray(point, dtype=np.float32)
        return float(env._error(env._belief()[0])[0, 0])

    assert place([truth[0], truth[1], truth[0]], [True, True, False]) < 1.0
    # One source missed: (0 + cutoff) / 2.
    assert abs(place([truth[0], truth[1], truth[0]], [True, False, False]) - 2500.0) < 1.0
    # A surplus track: (0 + 0 + cutoff) / 3.
    assert abs(place([truth[0], truth[1], truth[0]], [True, True, True]) - 5000.0 / 3) < 1.0
    # Tracks 300 m off: mean distance.
    off = [truth[0] + [300.0, 0.0], truth[1] + [0.0, 300.0], truth[0]]
    assert abs(place(off, [True, True, False]) - 300.0) < 1.0
    # Nothing declared, two present: the cutoff.
    assert abs(place(off, [False, False, False]) - 5000.0) < 1.0
    assert env.count_error[0] == 2.0


def test_existence_rises_on_a_real_source_and_falls_on_an_empty_line() -> None:
    env = build(n=32, false_alarm_probability=0.03)
    actions = np.zeros((32, 4), dtype=np.int64)
    for _ in range(60):
        env.step(actions)
    empty = env.exist[:, :, 2]
    assert float(np.median(empty)) < 0.3
    heard = env.line_detected[:, :, :2] & env.present[:, None, :2]
    if heard.any():
        assert float(np.median(env.exist[:, :, :2][heard])) > 0.7


def test_summaries_report_the_track_count_error() -> None:
    env = build(n=16, max_steps=6)
    summaries: list[dict[str, float]] = []
    actions = np.zeros((16, 4), dtype=np.int64)
    for _ in range(7):
        summaries += env.step(actions)[5]
    assert summaries and all("track_count_error" in s for s in summaries)
