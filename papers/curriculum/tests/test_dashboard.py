"""Tests for the marlin.dashboard package (core parsing + curriculum grouping)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from marlin.dashboard.core import (
    Run,
    collect_training_runs,
    load_run,
    restart_command,
    run_series,
    stitch_wall_time,
    summarise_propagation,
)

HEADER = (
    "wall_time_s,global_step,stage_step,success_rate,wilson_lcb95,"
    "mean_reward,target_success_rate,target_mean_reward,"
    "consecutive_passes,promoted\n"
)


def _write_stage(
    root: Path,
    experiment: str,
    seed: str,
    stage: str,
    rows: list[str],
    state: dict | None = None,
    env_config: dict | None = None,
) -> Path:
    d = root / experiment / seed / stage
    d.mkdir(parents=True)
    (d / "eval_history.csv").write_text(HEADER + "".join(rows))
    if state is not None:
        (d / "stage_state.json").write_text(json.dumps(state))
    if env_config is not None:
        (d / "env_config.effective.json").write_text(
            json.dumps({"seed": 42, "n_envs": 8, "env_config": env_config})
        )
    return d


def test_load_run_parses_history_and_promotion(tmp_path: Path) -> None:
    d = _write_stage(
        tmp_path,
        "expA",
        "seed_42",
        "stage_0_S1_fixed",
        [
            "100.0,1000000,1000000,0.5,0.40,100,,,0,False\n",
            "200.0,2000000,2000000,0.8,0.71,300,,,1,True\n",
            "300.0,3000000,3000000,0.9,0.82,400,0.5,200,2,True\n",
        ],
        state={"max_timesteps": 10_000_000, "completed": False},
    )
    run = load_run(d, stale_after_s=10**9)
    assert run is not None
    assert run.n_evals == 3
    assert run.steps == 3_000_000
    assert run.budget == 10_000_000
    assert run.promoted
    assert run.promoted_step == 2_000_000
    assert run.success == pytest.approx(0.9)
    assert run.best == pytest.approx(0.9)
    assert run.status == "running"
    assert run.stage_index == 0
    assert run.stage_name == "S1_fixed"


def test_wall_time_stitching_across_resume(tmp_path: Path) -> None:
    assert stitch_wall_time([100.0, 200.0, 50.0, 150.0]) == [
        100.0,
        200.0,
        250.0,
        350.0,
    ]
    d = _write_stage(
        tmp_path,
        "expA",
        "seed_42",
        "stage_0_S1",
        [
            "100.0,1000000,1000000,0.5,0.4,100,,,0,False\n",
            "200.0,2000000,2000000,0.6,0.5,200,,,0,False\n",
            "50.0,3000000,3000000,0.7,0.6,300,,,0,False\n",
        ],
    )
    run = load_run(d, stale_after_s=10**9)
    assert run is not None
    assert run.resumes == 1
    assert run.elapsed_s == pytest.approx(250.0)


def test_collect_training_runs_groups_and_orders_stages(tmp_path: Path) -> None:
    _write_stage(
        tmp_path,
        "curric",
        "seed_42",
        "stage_1_S2",
        ["100.0,2e6,2000000,0.9,0.8,300,,,2,True\n"],
        state={"max_timesteps": 5_000_000, "completed": True},
    )
    _write_stage(
        tmp_path,
        "curric",
        "seed_42",
        "stage_0_S1",
        ["100.0,1e6,1000000,0.9,0.8,300,,,2,True\n"],
        state={"max_timesteps": 5_000_000, "completed": True},
    )
    runs = collect_training_runs([tmp_path], stale_after_s=10**9)
    assert len(runs) == 1
    tr = runs[0]
    assert tr.label == "curric/seed_42"
    assert [r.stage_index for r in tr.stages] == [0, 1]
    assert tr.status == "done"
    assert tr.total_steps == 3_000_000


def test_run_series_shapes(tmp_path: Path) -> None:
    d = _write_stage(
        tmp_path,
        "expA",
        "seed_42",
        "stage_0_S1",
        [
            "100.0,1000000,1000000,0.5,0.4,100,,,0,False\n",
            "200.0,2000000,2000000,0.8,0.7,300,0.4,150,1,True\n",
        ],
    )
    s = run_series(d)
    assert s["success"] == [0.5, 0.8]
    assert s["target_success"] == [None, 0.4]
    assert s["promoted"] == [False, True]
    assert s["wall_h"][1] == pytest.approx(200.0 / 3600.0)


def test_summarise_propagation_strings() -> None:
    assert "Spherical" in summarise_propagation(
        {"propagation": {"model": "spherical"}, "source": {"frequency_hz": 100}}
    )
    per_step = summarise_propagation(
        {
            "propagation": {"model": "pyram", "mode": "full"},
            "source": {"frequency_hz": 15},
        }
    )
    assert "Per-step" in per_step and "every step" in per_step
    cached = summarise_propagation(
        {
            "propagation": {"model": "pyram", "mode": "median"},
            "source": {"frequency_hz": 15},
        }
    )
    assert "Cached" in cached and "per episode" in cached
    mismatch = summarise_propagation(
        {
            "propagation": {"model": "pyram", "mode": "median"},
            "ocean": {"type": "mismatch"},
            "source": {"frequency_hz": 15},
        }
    )
    assert "per-episode profile draw" in mismatch


def test_effective_config_read_and_domain(tmp_path: Path) -> None:
    d = _write_stage(
        tmp_path,
        "expA",
        "seed_42",
        "stage_0_S1",
        ["100.0,1e6,1000000,0.5,0.4,100,,,0,False\n"],
        env_config={
            "propagation": {"model": "pyram", "mode": "full"},
            "source": {"frequency_hz": 15},
            "ocean": {"domain": {"x_km": 40, "y_km": 40}},
        },
    )
    run = load_run(d, stale_after_s=10**9)
    assert run is not None
    assert run.has_config
    assert "Per-step" in run.propagation


def test_restart_command_shape(tmp_path: Path) -> None:
    d = _write_stage(
        tmp_path / "results" / "v31",
        "pe_perstep_full",
        "seed_42",
        "stage_0_pe_perstep_full",
        ["100.0,1e6,1000000,0.5,0.4,100,,,0,False\n"],
    )
    run = load_run(d, stale_after_s=10**9)
    assert run is not None
    cmd = restart_command(run)
    assert "-e pe_perstep_full" in cmd
    assert "--seed 42" in cmd
    assert "--results-root v31" in cmd


def test_episode_record_discovery(tmp_path: Path) -> None:
    d = _write_stage(
        tmp_path,
        "expA",
        "seed_42",
        "stage_0_S1",
        ["100.0,1e6,1000000,0.5,0.4,100,,,0,False\n"],
    )
    ep_dir = d / "eval_episodes"
    ep_dir.mkdir()
    (ep_dir / "step_000001000000.json").write_text(
        json.dumps({"episodes": []})
    )
    run = load_run(d, stale_after_s=10**9)
    assert run is not None
    assert run.episode_steps == [1_000_000]


def test_control_pid_matching_is_exact() -> None:
    from marlin.dashboard.control import _match_pids

    ps = (
        " 101 caffeinate -ims /venv/bin/python "
        "/repo/experiments/paper_b/run_experiments.py -e curriculum "
        "--seed 43 --results-root v31\n"
        " 102 /venv/bin/python /repo/experiments/paper_b/run_experiments.py "
        "-e mintime_curriculum --seed 43 --results-root v31\n"
        " 103 /venv/bin/python /repo/experiments/paper_b/run_experiments.py "
        "-e curriculum --seed 44 --results-root v31\n"
        " 104 vim run_experiments.py -e curriculum --seed 43\n"
        " 105 /venv/bin/python other_script.py -e curriculum --seed 43\n"
    )
    # Only the caffeinate/python invocation matches: never the editor
    # (104), another experiment (102), another seed (103), or an
    # unrelated script (105).
    assert _match_pids(ps, "curriculum", "43") == [101]
    assert _match_pids(ps, "mintime_curriculum", "43") == [102]


def test_control_launch_parts_symlink_safe(tmp_path: Path) -> None:
    from marlin.dashboard.control import launch_parts

    d = _write_stage(
        tmp_path / "external" / "v31",
        "curriculum",
        "seed_42",
        "stage_0_S1",
        ["100.0,1e6,1000000,0.5,0.4,100,,,0,False\n"],
    )
    run = load_run(d, stale_after_s=10**9)
    assert run is not None
    harness, rr, exp, seed = launch_parts(
        run,
        root_resolved=tmp_path / "external",
        root_display=Path("/repo/experiments/paper_b/results"),
    )
    assert harness == Path("/repo/experiments/paper_b/run_experiments.py")
    assert rr == "v31"
    assert exp == "curriculum"
    assert seed == "42"


def test_heartbeat_gives_live_progress_and_running_status(
    tmp_path: Path,
) -> None:
    import time as _t

    from marlin.dashboard.core import read_heartbeat

    d = tmp_path / "expA" / "seed_42" / "stage_0_S1"
    d.mkdir(parents=True)
    (d / "stage_state.json").write_text(
        json.dumps({"max_timesteps": 50_000_000, "completed": False})
    )
    (d / "progress.json").write_text(
        json.dumps(
            {
                "global_step": 123_456,
                "stage_step": 123_456,
                "wall_time_s": 2940.0,
                "written_at": _t.time(),
            }
        )
    )
    hb = read_heartbeat(d)
    assert hb is not None and hb["stage_step"] == 123_456
    run = load_run(d, stale_after_s=10**9)
    assert run is not None
    assert run.n_evals == 0
    assert run.live_source == "heartbeat"
    assert run.live_steps == 123_456
    assert run.steps == 123_456  # progress visible before any eval
    assert run.live_rate == pytest.approx(123_456 / 2940.0)
    assert run.status == "running"  # not "start": steps are advancing


def test_parse_log_progress_reads_last_tqdm_line(tmp_path: Path) -> None:
    from marlin.dashboard.core import parse_log_progress

    log = tmp_path / "tr.log"
    log.write_bytes(
        b"wandb: syncing\n"
        b"  0% | 12,288/50,000,000 [ 0:04:52 < 549:12:11 , 42 it/s ]\r"
        b"  0% | 108,544/50,000,000 [ 0:43:04 < 540:00:00 , 43 it/s ]\r"
    )
    p = parse_log_progress(log)
    assert p is not None
    assert p["stage_step"] == 108_544
    assert p["total"] == 50_000_000
    assert p["rate"] == pytest.approx(43.0)
    assert parse_log_progress(tmp_path / "missing.log") is None


def test_rollout_history_in_series(tmp_path: Path) -> None:
    d = _write_stage(
        tmp_path,
        "expA",
        "seed_42",
        "stage_0_S1",
        ["100.0,1000000,1000000,0.5,0.4,100,,,0,False\n"],
    )
    (d / "rollout_history.csv").write_text(
        "wall_time_s,global_step,stage_step,n_episodes,ep_rew_mean,"
        "ep_len_mean,frac_positive\n"
        "60.0,4096,4096,7,-812.4,850.1,0.0\n"
        "120.0,12288,12288,23,-401.2,610.0,0.13\n"
    )
    s = run_series(d)
    r = s["rollout"]
    assert r["stage_step"] == [4096.0, 12288.0]
    assert r["rew"] == [-812.4, -401.2]
    assert r["frac_positive"] == [0.0, 0.13]
    assert r["wall_h"][1] == pytest.approx(120.0 / 3600.0)
    # absent file -> empty arrays, never an error
    d2 = _write_stage(
        tmp_path, "expB", "seed_42", "stage_0_S1",
        ["100.0,1e6,1000000,0.5,0.4,100,,,0,False\n"],
    )
    assert run_series(d2)["rollout"]["stage_step"] == []


def test_rollout_series_survives_missing_eval_history(tmp_path: Path) -> None:
    """Pre-evaluation runs must still serve their rollout curve."""
    d = tmp_path / "expA" / "seed_42" / "stage_0_S1"
    d.mkdir(parents=True)
    (d / "stage_state.json").write_text(
        json.dumps({"max_timesteps": 10_000_000, "completed": False})
    )
    (d / "rollout_history.csv").write_text(
        "wall_time_s,global_step,stage_step,n_episodes,ep_rew_mean,"
        "ep_len_mean,frac_positive\n"
        "993.8,8192,8192,8,-89.75,843.8,0.125\n"
    )
    s = run_series(d)
    assert s["rollout"]["stage_step"] == [8192.0]
    assert s["rollout"]["frac_positive"] == [0.125]
