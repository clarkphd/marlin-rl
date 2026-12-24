"""Conformance tests for the revised programme's trainer (prog-v2, 3 Nov 2026): alternating gate sets, the plateau
stop and the gate checkpoint (openspec/specs/curriculum-training/spec.md). A fake evaluator stands in for the policy
(``evaluate_success_rate`` monkeypatched), except in one tiny spherical runner integration test.
"""

from __future__ import annotations

import csv
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

import marlin  # noqa: F401 — registers Marlin-v3
from marlin.config.loader import load_config
from marlin.config.schema import CurriculumStageConfig
from marlin.training import curriculum as curriculum_mod
from marlin.training.curriculum import CurriculumRunner, CurriculumStage, _PromotionEvalCallback, wilson_lower_bound

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

BASE_SEED = 42 * 100_000 + 20_000


class FakeModel:
    """Stands in for the PPO model: records saves."""

    def __init__(self):
        self.saved: list[str] = []

    def save(self, path):
        self.saved.append(str(path))
        Path(str(path) if str(path).endswith(".zip") else str(path) + ".zip").write_bytes(b"fake")


class FakeEvaluator:
    """Returns scripted (success, mean_reward) pairs and records the seed base of every call."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.seeds: list[int | None] = []

    def __call__(self, model, env, n_episodes, deterministic=True, seed=None, **kw):
        self.seeds.append(seed)
        return self.outcomes.pop(0)


def _stage(**kw) -> CurriculumStage:
    d = dict(name="P", success_threshold=0.70, min_reward=200.0, promotion_rule="lcb95", required_consecutive=2,
             eval_episodes=100, eval_freq=1000, min_timesteps=0, early_stop=True)
    d.update(kw)
    return CurriculumStage(**d)


def _callback(stage, tmp_path=None, **kw):
    cb = _PromotionEvalCallback(eval_env=None, stage=stage, eval_seed=BASE_SEED,
                                gate_model_path=(tmp_path / "gate_model.zip") if tmp_path is not None and stage.save_gate_model else None,
                                gate_state_path=(tmp_path / "gate_state.json") if tmp_path is not None and stage.uses_gate_protocol else None,
                                **kw)
    cb.model = FakeModel()
    cb.num_timesteps = 0
    return cb


def _succ(k: int):
    """A (success, reward) pair of k captures out of 100 with a reward above the 200 floor."""
    return (k / 100, 500.0)


def _run_evals(cb, n, step=1000):
    """Drive the callback through n evaluation boundaries; return the _on_step results at the boundaries."""
    out = []
    for _ in range(n):
        cb.num_timesteps += step
        out.append(cb._on_step())
        if not out[-1]:
            break
    return out


# ── alternating gate sets ──────────────────────────────────────────────


class TestAlternatingGateSets:
    """Requirement: Promotion evaluations may alternate between two disjoint gate sets"""

    def test_sets_alternate_and_two_passes_span_a_and_b(self, monkeypatch):
        # 79/100 passes the 0.70 lower bound (0.7006), 78/100 fails (0.6906)
        assert wilson_lower_bound(79, 100) >= 0.70 > wilson_lower_bound(78, 100)
        fake = FakeEvaluator([_succ(80), _succ(50), _succ(80), _succ(85)])
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_stage(gate_alternate_sets=True, gate_set_b_offset=500))
        results = _run_evals(cb, 4)
        assert fake.seeds == [BASE_SEED, BASE_SEED + 500, BASE_SEED, BASE_SEED + 500]
        assert results == [True, True, True, False] and cb.promoted and cb.stop_reason == "gate"
        assert [cb.gate_set_for(i)[0] for i in range(4)] == ["A", "B", "A", "B"]
        set_a = set(range(BASE_SEED, BASE_SEED + 100))
        set_b = set(range(BASE_SEED + 500, BASE_SEED + 600))
        assert not set_a & set_b

    def test_a_single_pass_never_promotes(self, monkeypatch):
        fake = FakeEvaluator([_succ(90), _succ(10), _succ(90), _succ(10)])
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_stage(gate_alternate_sets=True))
        assert _run_evals(cb, 4) == [True] * 4 and not cb.promoted

    def test_the_return_floor_still_applies(self, monkeypatch):
        fake = FakeEvaluator([(0.9, 150.0), (0.9, 150.0)])
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_stage(gate_alternate_sets=True))
        _run_evals(cb, 2)
        assert not cb.promoted

    def test_legacy_default_uses_one_set(self, monkeypatch):
        fake = FakeEvaluator([_succ(50)] * 3)
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_stage())
        _run_evals(cb, 3)
        assert fake.seeds == [BASE_SEED] * 3

    def test_schema_requires_disjoint_sets(self):
        with pytest.raises(ValueError):
            CurriculumStageConfig(name="x", n_eval_episodes=100, gate_alternate_sets=True, gate_set_b_offset=50)
        CurriculumStageConfig(name="x", n_eval_episodes=100, gate_alternate_sets=True, gate_set_b_offset=100)

    def test_fixed_seed_offset_gives_the_same_sets_at_any_index(self, tmp_path):
        runner = CurriculumRunner(base_config=None, stages=[], seed=42, save_dir=str(tmp_path))
        st = _stage(eval_seed_offset=30_000)
        assert runner._gate_seed(0, st) == runner._gate_seed(3, st) == 42 * 100_000 + 30_000
        assert runner._gate_seed(2, _stage()) == runner._stage_eval_seed(2) == 42 * 100_000 + 3_000


# ── plateau stop ───────────────────────────────────────────────────────


def _plateau_stage(**kw):
    return _stage(early_stop=False, gate_alternate_sets=True, plateau_patience=5, plateau_min_evals=20, **kw)


class TestPlateauStop:
    """Requirement: A convergence stage stops at a plateau of the gate's lower bound"""

    def test_flat_bound_stops_after_the_minimum_not_before(self, monkeypatch):
        fake = FakeEvaluator([_succ(40 + 2 * i) for i in range(12)] + [_succ(62)] * 20)
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_plateau_stage())
        results = _run_evals(cb, 40)
        assert len(results) == 20 and results[-1] is False and all(results[:-1])
        assert cb.stop_reason == "plateau" and cb.n_evals == 20 and cb.evals_since_best == 8
        assert cb.best_lcb == pytest.approx(wilson_lower_bound(62, 100))

    def test_k_evaluations_without_a_new_best_stop_late_in_training(self, monkeypatch):
        seq = [_succ(30 + i) for i in range(25)] + [_succ(54), _succ(40), _succ(54), _succ(30), _succ(53), _succ(99)]
        fake = FakeEvaluator(seq)
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_plateau_stage())
        results = _run_evals(cb, 40)
        # best 54 at eval 25; evals 26-30 bring nothing strictly better (a tie at 26 and 28) -> stop at 30
        assert len(results) == 30 and results[-1] is False and cb.stop_reason == "plateau"

    def test_a_new_best_resets_the_count(self, monkeypatch):
        seq = [_succ(50)] * 20 + [_succ(51)] + [_succ(51)] * 4 + [_succ(52)]
        fake = FakeEvaluator(seq)
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_stage(early_stop=False, plateau_patience=5, plateau_min_evals=1))
        results = _run_evals(cb, 26)
        # stops at eval 6 (evals 2-6 bring nothing new) -- with min 1 the first plateau counts
        assert len(results) == 6 and cb.stop_reason == "plateau"

    def test_training_continues_past_the_gate_until_the_plateau(self, monkeypatch, tmp_path):
        seq = [_succ(60 + i) for i in range(21)] + [_succ(70)] * 10
        fake = FakeEvaluator(seq)
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_plateau_stage(save_gate_model=True), tmp_path)
        results = _run_evals(cb, 40)
        assert cb.promoted and cb.gate_stage_step == 21 * 1000  # 79 at eval 20 and 80 at eval 21: promoted at the second pass
        assert results[-1] is False and cb.stop_reason == "plateau"

    def test_legacy_default_never_stops_on_a_plateau(self, monkeypatch):
        fake = FakeEvaluator([_succ(10)] * 60)
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_stage(early_stop=False))
        assert all(_run_evals(cb, 60)) and not cb.plateau_reached and cb.stop_reason is None
        assert not _stage().uses_gate_protocol


# ── gate checkpoint and persisted state ────────────────────────────────


class TestGateCheckpoint:
    """Requirement: The gate checkpoint is kept when a stage trains past its gate"""

    def test_saved_once_at_the_first_pass(self, monkeypatch, tmp_path):
        fake = FakeEvaluator([_succ(80), _succ(82), _succ(90), _succ(91), _succ(92)])
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_stage(early_stop=False, gate_alternate_sets=True, save_gate_model=True), tmp_path)
        _run_evals(cb, 5)
        assert cb.model.saved == [str(tmp_path / "gate_model.zip")]
        assert cb.gate_stage_step == 2000 and cb.gate_global_step == 2000
        log = json.loads((tmp_path / "gate_state.json").read_text())["evaluations"]
        assert [e["gate_set"] for e in log] == ["A", "B", "A", "B", "A"] and log[1]["snapshot"]["promoted"]

    def test_resume_replays_the_evaluations_before_the_checkpoint(self, monkeypatch, tmp_path):
        """Requirement: A convergence stage stops at a plateau of the gate's lower bound"""
        seq = [_succ(50 + i) for i in range(6)] + [_succ(80), _succ(85), _succ(60), _succ(60)]
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", FakeEvaluator(seq))
        stage = _plateau_stage(save_gate_model=True)
        cb = _callback(stage, tmp_path)
        _run_evals(cb, 10)
        assert cb.promoted and (tmp_path / "gate_model.zip").exists()
        fake = FakeEvaluator([_succ(55)])
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb2 = _callback(stage, tmp_path)
        kept = cb2.restore_gate_state(6000)  # the checkpoint at stage step 6000: six evaluations
        assert kept == 6 and cb2.n_evals == 6 and not cb2.promoted and cb2.consecutive_passes == 0
        assert cb2.best_lcb == pytest.approx(wilson_lower_bound(55, 100)) and cb2.evals_since_best == 0
        # the gate checkpoint came from repeated training: moved aside
        assert not (tmp_path / "gate_model.zip").exists() and (tmp_path / "gate_model.superseded.zip").exists()
        cb2.num_timesteps = 7000
        cb2._on_step()
        assert fake.seeds == [BASE_SEED]  # the seventh evaluation is set A again
        assert len(json.loads((tmp_path / "gate_state.json").read_text())["evaluations"]) == 7


# ── runner integration (tiny spherical stage) ──────────────────────────

TINY_BASE = {
    "ocean": {"type": "idealised", "domain": {"x_km": 20.0, "y_km": 20.0, "z_m": 500.0}},
    "source": {"position_m": [15000.0, 15000.0, 250.0], "frequency_hz": 100.0, "source_level_db": 190.0},
    "platform": {"position_m": [2000.0, 2000.0, 100.0], "velocity_ms": 1.0, "battery_hours": 12.0,
                 "movement": {"type": "discrete", "degrees_of_freedom": 2, "n_directions": 8},
                 "sensor": {"type": "threshold", "threshold_db": 10.0}},
    "propagation": {"model": "spherical", "mode": "full"},
    "noise": {"model": "constant", "level_db": 90.0},
    "observation": {"type": "flat", "components": {"snr": True, "history_steps": 2}},
    "reward": {"type": "detect_with_terminal_bonus", "detection_reward": 1.0, "terminal_bonus": 100.0},
    "termination": {"battery": True, "out_of_bounds": False, "min_range_m": 1500.0},
    "time_step_s": 500.0,
}


@pytest.mark.slow
class TestRunnerIntegration:
    """Requirement: The gate checkpoint is kept when a stage trains past its gate"""

    def test_plateau_stage_records_reason_gate_and_history(self, monkeypatch, tmp_path):
        seq = [_succ(80), _succ(85)] + [_succ(85)] * 30
        fake = FakeEvaluator(seq)
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        st = CurriculumStage(name="T", config_overrides={}, success_threshold=0.70, min_reward=200.0,
                             promotion_rule="lcb95", required_consecutive=2, eval_episodes=100, eval_freq=256,
                             min_timesteps=0, max_timesteps=100_000, n_envs=1, ppo_n_steps=128, checkpoint_freq=0,
                             early_stop=False, gate_alternate_sets=True, eval_seed_offset=30_000,
                             plateau_patience=2, plateau_min_evals=4, save_gate_model=True)
        runner = CurriculumRunner(base_config=load_config(deepcopy(TINY_BASE)), stages=[st], seed=7, save_dir=str(tmp_path))
        res = runner.run()
        d = tmp_path / "stage_0_T"
        state = json.loads((d / "stage_state.json").read_text())
        assert res[0].stop_reason == "plateau" == state["stop_reason"] and res[0].promoted
        assert state["n_evals"] == 5  # four in training (plateau at the fourth), then the final evaluation
        assert state["gate_stage_step"] is not None and state["gate_model"] == "gate_model.zip"
        assert (d / "gate_model.zip").exists() and (d / "model.zip").exists()
        assert state["gate_seed_a"] == 7 * 100_000 + 30_000 and state["gate_seed_b"] == 7 * 100_000 + 30_500
        assert fake.seeds[:5] == [7 * 100_000 + 30_000 + (500 if i % 2 else 0) for i in range(5)]
        with open(d / "eval_history.csv", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert [r["gate_set"] for r in rows] == ["A", "B", "A", "B", "A"] and rows[3]["plateau_reached"] == "True"
        assert state["timesteps_used"] < 100_000  # stopped by the plateau, not the cap

    def test_legacy_stage_artifacts_unchanged(self, monkeypatch, tmp_path):
        fake = FakeEvaluator([(0.0, 0.0)] * 10)
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        st = CurriculumStage(name="L", config_overrides={}, success_threshold=0.7, min_timesteps=0, max_timesteps=512,
                             eval_episodes=2, eval_freq=256, n_envs=1, ppo_n_steps=128, checkpoint_freq=0)
        runner = CurriculumRunner(base_config=load_config(deepcopy(TINY_BASE)), stages=[st], seed=7, save_dir=str(tmp_path))
        res = runner.run()
        d = tmp_path / "stage_0_L"
        with open(d / "eval_history.csv", encoding="utf-8") as fh:
            header = next(csv.reader(fh))
        assert header == _PromotionEvalCallback._HISTORY_FIELDS
        assert not (d / "gate_state.json").exists() and not (d / "gate_model.zip").exists()
        state = json.loads((d / "stage_state.json").read_text())
        assert state["stop_reason"] == "cap" == res[0].stop_reason and "n_evals" not in state
        assert set(fake.seeds) == {7 * 100_000 + 1_000}


# ── the launcher's reuse of gate checkpoints ───────────────────────────


def _rx():
    sys.path.insert(0, str(REPO / "experiments" / "paper_b"))
    import run_experiments  # noqa: E402

    return run_experiments


def _fake_stage(root: Path, name: str, promoted: bool, gate: bool):
    d = root / name
    d.mkdir(parents=True)
    (d / "model.zip").write_bytes(b"final")
    if gate:
        (d / "gate_model.zip").write_bytes(b"gate")
    (d / "stage_state.json").write_text(json.dumps({"completed": True, "promoted": promoted}))


class TestReuse:
    """Requirement: The gate checkpoint is kept when a stage trains past its gate"""

    def test_gate_model_of_the_last_reused_stage_is_copied(self, tmp_path):
        rx = _rx()
        src = tmp_path / "res" / "prog2_e1a" / "seed_42"
        _fake_stage(src, "stage_0_P1_atl3_ri_true", True, True)
        _fake_stage(src, "stage_1_P2_ninesite_ri_true", True, True)
        dst = tmp_path / "res" / "prog2_e2a" / "seed_42"
        exp = {"reuse": {"from": "prog2_e1a", "n_stages": 2, "require_promoted": True, "gate_model": True}}
        rx._reuse_completed_stages(exp, "prog2_e2a", 42, tmp_path / "res", dst)
        assert (dst / "stage_0_P1_atl3_ri_true" / "model.zip").read_bytes() == b"final"
        assert (dst / "stage_1_P2_ninesite_ri_true" / "model.zip").read_bytes() == b"gate"
        rec = json.loads((dst / "stage_1_P2_ninesite_ri_true" / "reused_from.json").read_text())
        assert rec["source"].endswith("gate_model.zip")

    @pytest.mark.parametrize("promoted,gate,present", [(False, True, True), (True, False, True), (True, True, False)])
    def test_refused_unless_promoted_with_a_gate_model(self, tmp_path, promoted, gate, present):
        rx = _rx()
        src = tmp_path / "res" / "prog2_e1b" / "seed_42"
        if present:
            _fake_stage(src, "stage_0_P2_ninesite_ri_true", promoted, gate)
        else:
            src.mkdir(parents=True)
        dst = tmp_path / "res" / "prog2_e2b" / "seed_42"
        exp = {"reuse": {"from": "prog2_e1b", "n_stages": 1, "require_promoted": True, "gate_model": True}}
        with pytest.raises(RuntimeError):
            rx._reuse_completed_stages(exp, "prog2_e2b", 42, tmp_path / "res", dst)
        assert not (dst / "stage_0_P2_ninesite_ri_true" / "model.zip").exists()

    def test_legacy_reuse_unchanged(self, tmp_path):
        rx = _rx()
        src = tmp_path / "res" / "a" / "seed_1"
        _fake_stage(src, "stage_0_S1", False, True)
        dst = tmp_path / "res" / "b" / "seed_1"
        rx._reuse_completed_stages({"reuse": {"from": "a", "n_stages": 2}}, "b", 1, tmp_path / "res", dst)
        assert (dst / "stage_0_S1" / "model.zip").read_bytes() == b"final"  # unpromoted and copied, as before
        assert not (dst / "stage_0_S1" / "reused_from.json").exists() and not (dst / "stage_1_x").exists()


# ── plateau window and after-gate counting (4 Nov 2026) ─────────────────


def _noisy_flat(n: int, first: int = 13) -> list:
    """A stage still learning: an early noisy peak, then a flat 5-10 % (the E1-B runs of 3-4 Nov 2026)."""
    return [_succ(first)] + [_succ(5 + (i * 7) % 6) for i in range(n - 1)]


class TestPlateauWindowAfterGate:
    """Requirement: The plateau rule judges convergence after the gate on a smoothed metric"""

    def test_legacy_rule_stops_a_learning_stage_on_early_noise(self, monkeypatch):
        fake = FakeEvaluator(_noisy_flat(40))
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_plateau_stage())
        results = _run_evals(cb, 40)
        assert results[-1] is False and cb.plateau_reached and len(results) == 20 and not cb.promoted  # the 20th evaluation (min_evals)

    def test_after_gate_rule_lets_a_learning_stage_run_to_its_cap(self, monkeypatch):
        fake = FakeEvaluator(_noisy_flat(60))
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_plateau_stage(plateau_window=5, plateau_after_gate=True))
        results = _run_evals(cb, 60)
        assert all(results) and len(results) == 60 and not cb.plateau_reached and cb.best_lcb is None

    def test_plateau_after_the_gate_on_the_moving_average(self, monkeypatch):
        rising = [_succ(min(60 + i, 86)) for i in range(30)]  # passes the gate (>= 79 twice) at evals 20-21
        flat = [_succ(86 - (i % 3)) for i in range(40)]  # flat 84-86 afterwards
        fake = FakeEvaluator(rising + flat)
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_plateau_stage(plateau_window=5, plateau_after_gate=True))
        results = _run_evals(cb, 70)
        assert cb.promoted and cb.plateau_reached and results[-1] is False
        assert 30 < len(results) < 50  # stopped some evaluations after the moving average stopped rising

    def test_logging_before_the_plateau_counts(self, monkeypatch):
        """The evaluation log line must not fail while the plateau's best is still None (before the gate, 5 Nov 2026)."""
        fake = FakeEvaluator(_noisy_flat(6))
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        cb = _callback(_plateau_stage(plateau_window=5, plateau_after_gate=True), verbose=1)
        results = _run_evals(cb, 6)
        assert all(results) and len(results) == 6 and cb.best_lcb is None

    def test_restore_replays_bookkeeping_under_the_new_rule(self, monkeypatch, tmp_path):
        fake = FakeEvaluator(_noisy_flat(21))
        monkeypatch.setattr(curriculum_mod, "evaluate_success_rate", fake)
        old = _callback(_plateau_stage(save_gate_model=False), tmp_path)
        _run_evals(old, 21)
        assert old.plateau_reached  # stopped under the legacy rule; its gate_state.json is on disk
        new = _callback(_plateau_stage(plateau_window=5, plateau_after_gate=True), tmp_path)
        kept = new.restore_gate_state(10 ** 9)
        assert kept == 20 and not new.plateau_reached and new.n_evals == 20 and new.best_lcb is None


class TestHandOverFold:
    """6 Nov 2026: zero_untrained_env_inputs with a reference observation folds the previous stage's constant
    environmental inputs into the biases, so the carried-over policy is unchanged for those values and invariant to
    whatever the slots hold afterwards."""

    @staticmethod
    def _model_and_cfg():
        import gymnasium as gym
        import numpy as np
        import torch
        from stable_baselines3 import PPO

        from marlin.config.loader import load_config
        from marlin.observation.vector_obs import FlatObservation

        cfg = load_config(Path(__file__).resolve().parents[2] / "experiments" / "paper_b" / "env_config_prog_v2.json")
        width = int(FlatObservation(cfg.observation).build_space().shape[0])
        env = gym.make("CartPole-v1")  # any env: only the policy's input width matters
        env.observation_space = gym.spaces.Box(-1.0, 1.0, (width,), dtype=np.float32)
        env.action_space = gym.spaces.Discrete(112)
        torch.manual_seed(0)
        model = PPO("MlpPolicy", env, n_steps=16, batch_size=8, device="cpu", policy_kwargs={"net_arch": [32, 32]})
        return model, cfg, width

    def test_fold_keeps_the_policy_and_makes_it_invariant_to_the_slots(self):
        import numpy as np
        import torch

        from marlin.observation.vector_obs import FlatObservation
        from marlin.training.curriculum import zero_untrained_env_inputs

        model, cfg, width = self._model_and_cfg()
        obs_b = FlatObservation(cfg.observation)
        slices = obs_b._env_slices() + obs_b._date_time_slices()
        rng = np.random.default_rng(1)
        ref = rng.uniform(-1, 1, width).astype(np.float32)  # the previous stage's constant observation
        with torch.no_grad():
            t = model.policy.obs_to_tensor(ref[None])[0]
            probs0 = model.policy.get_distribution(t).distribution.probs.clone()
            v0 = model.policy.predict_values(t).clone()
        rep = zero_untrained_env_inputs(model, cfg, ref)
        assert rep["folded"] and all(v["after_max"] == 0.0 for v in rep["layers"].values())
        other = ref.copy()
        for a, b in slices:
            other[a:b] = rng.uniform(-1, 1, b - a)  # new slot values, as the next stage gives them
        with torch.no_grad():
            for o in (ref, other):
                t = model.policy.obs_to_tensor(o[None])[0]
                assert torch.allclose(model.policy.get_distribution(t).distribution.probs, probs0, atol=1e-6)
                assert torch.allclose(model.policy.predict_values(t), v0, atol=1e-5)

    def test_zero_reference_is_the_plain_zeroing(self):
        import numpy as np

        from marlin.training.curriculum import zero_untrained_env_inputs

        model, cfg, width = self._model_and_cfg()
        bias_before = model.policy.mlp_extractor.policy_net[0].bias.detach().clone()
        rep = zero_untrained_env_inputs(model, cfg, np.zeros(width, dtype=np.float32))
        assert not rep["folded"]
        assert np.allclose(bias_before.numpy(), model.policy.mlp_extractor.policy_net[0].bias.detach().numpy())
