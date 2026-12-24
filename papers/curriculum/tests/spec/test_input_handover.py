"""Zero-initialised hand-over of untrained environmental inputs (1 Nov 2026).

pcv5 C1, seed 44: after S1-S3 had observed zeros in the 88 bathymetry and sound-speed slots
(ssp_zero_when_idealised; no seabed), the first-layer columns of those slots were still at their
orthogonal initialisation (every column norm exactly sqrt(2)) while the trained columns of the value
net had grown to 7-25. The first real-ocean stage filled the slots and the spherical policy fell from
81 % to 28-51 % for 35M steps. Zeroing the columns at hand-over makes the carried-over policy exact:
its actions and values no longer depend on the slots until training grows the columns from zero.
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from marlin.config.loader import load_config
from marlin.config.schema import CurriculumStageConfig
from marlin.observation.vector_obs import FlatObservation
from marlin.training.curriculum import CurriculumStage, zero_untrained_env_inputs

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]  # MARLIN3
ENV_SLOTS = list(range(11, 99))  # bathymetry 11-26, sound speed 27-98 under env_config_atl3_envobs_v4.json
OTHER = [j for j in range(139) if j not in ENV_SLOTS]


def _find(rel: str) -> Path:
    for root in (REPO, Path.cwd()):
        p = root / rel
        if p.exists():
            return p
    pytest.skip(f"{rel} not found in this checkout or the working directory")


def _v4_config():
    return load_config(_find("experiments/paper_b/env_config_atl3_envobs_v4.json"))


class _BoxEnv(gym.Env):
    """A stand-in with the observation width of the fixed encoding; the policy's structure is what is tested."""

    def __init__(self, width: int):
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (width,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(5)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, False, False, {}


def _model(width: int):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    return PPO("MlpPolicy", DummyVecEnv([lambda: _BoxEnv(width)]), n_steps=8, batch_size=8, seed=0, device="cpu",
               policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}}, verbose=0)


class TestZeroInitialisedHandOver:
    """Requirement: Zero-initialised hand-over of untrained environmental inputs"""

    def test_the_v4_config_has_88_environmental_slots(self):
        obs = FlatObservation(_v4_config().observation)
        assert obs.build_space().shape == (139,)
        assert obs._env_slices() == [(11, 27), (27, 99)]

    def test_columns_zeroed_and_nothing_else_changed(self):
        cfg = _v4_config()
        model = _model(139)
        before = {k: v.clone() for k, v in model.policy.state_dict().items()}
        rep = zero_untrained_env_inputs(model, cfg)
        assert rep["n_columns"] == 88 and rep["slices"] == [(11, 27), (27, 99)]
        assert set(rep["layers"]) == {"mlp_extractor.policy_net.0", "mlp_extractor.value_net.0"}
        for k, v in model.policy.state_dict().items():
            layer = k.rsplit(".", 1)[0]
            if layer in rep["layers"] and k.endswith(".weight"):
                assert torch.all(v[:, ENV_SLOTS] == 0), k
                assert torch.equal(v[:, OTHER], before[k][:, OTHER]), k
                assert rep["layers"][layer]["before_min"] > 0 and rep["layers"][layer]["after_max"] == 0
            else:
                assert torch.equal(v, before[k]), k

    def test_actions_and_values_independent_of_the_slots_after_zeroing(self):
        cfg = _v4_config()
        model = _model(139)
        rng = np.random.default_rng(0)
        a = rng.uniform(-1, 1, (6, 139)).astype(np.float32)
        b = a.copy()
        b[:, ENV_SLOTS] = rng.uniform(-1, 1, (6, len(ENV_SLOTS)))
        ta, tb = torch.as_tensor(a), torch.as_tensor(b)
        with torch.no_grad():
            la0 = model.policy.get_distribution(ta).distribution.logits
            lb0 = model.policy.get_distribution(tb).distribution.logits
        assert not torch.allclose(la0, lb0)  # before: the random columns do perturb the policy
        zero_untrained_env_inputs(model, cfg)
        with torch.no_grad():
            la = model.policy.get_distribution(ta).distribution.logits
            lb = model.policy.get_distribution(tb).distribution.logits
            va, vb = model.policy.predict_values(ta), model.policy.predict_values(tb)
        assert torch.equal(la, lb) and torch.equal(va, vb)

    def test_a_width_mismatch_is_refused(self):
        with pytest.raises(ValueError, match="width"):
            zero_untrained_env_inputs(_model(83), _v4_config())

    def test_the_flag_is_a_stage_setting_off_by_default(self):
        assert CurriculumStageConfig(name="x").zero_untrained_env_inputs is False
        assert CurriculumStageConfig(name="x", zero_untrained_env_inputs=True).zero_untrained_env_inputs is True
        assert CurriculumStage(name="x").zero_untrained_env_inputs is False

    def test_only_the_pcv5_c1_stage_may_carry_the_flag(self):
        """The programme switch (build_pcv4_configs: PCV5_ZERO_HANDOVER, off by default) reaches C1 alone; no other
        pcv5 stage and nothing in the pcv4 (split encoding) chain ever sets it."""
        c1_values = set()
        for p in sorted(_find("experiments/paper_b/configs").glob("pcv5_*.json")):
            stages = json.loads(p.read_text())["curriculum"]["stages"]
            for s in stages:
                if s["name"] == "C1_atl3_median_true":
                    c1_values.add(bool(s.get("zero_untrained_env_inputs", False)))
                else:
                    assert not s.get("zero_untrained_env_inputs"), (p.name, s["name"])
        assert len(c1_values) == 1, f"the pcv5 configs disagree on C1's hand-over setting: {c1_values}"
        for p in sorted(_find("experiments/paper_b/configs").glob("pcv4_*.json")):
            assert all(not s.get("zero_untrained_env_inputs") for s in json.loads(p.read_text())["curriculum"]["stages"]), p.name
