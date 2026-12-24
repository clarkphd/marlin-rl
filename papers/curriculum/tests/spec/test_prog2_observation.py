"""Conformance tests for the date-time observation component of the revised programme (prog-v2, 3 Nov 2026).

Requirement: The date-time component observes the season and the hour of the episode's ocean state
(openspec/specs/reinforcement-learning/spec.md).

Light by construction: the environments use the idealised ocean or a mismatch ocean with spherical propagation,
so no PE is solved; the pool-backed cases skip when the site caches are absent.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import marlin  # noqa: F401 — registers Marlin-v3
from marlin.config.loader import _deep_merge
from marlin.config.schema import DateTimeObsConfig, ObsComponentsConfig, ObservationConfig
from marlin.observation.components import NORM_RANGES, date_time_width, extract_date_time
from marlin.observation.vector_obs import DictObservation, FlatObservation

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]  # MARLIN3
PB = REPO / "experiments" / "paper_b"
ENV_V2 = PB / "env_config_prog_v2.json"


def _sites():
    if str(REPO / "experiments" / "paper_c") not in sys.path:
        sys.path.insert(0, str(REPO / "experiments" / "paper_c"))
    import sites  # noqa: E402

    return sites


def _have_pools(*names: str) -> bool:
    s = _sites()
    return all(Path(s.SITES[n]["pool_train"]).exists() for n in names)


needs_atl3 = pytest.mark.skipif(not _have_pools("atl3"), reason="ATL3 training pool not in this checkout")
needs_two = pytest.mark.skipif(not _have_pools("atl3", "celtic_sea"), reason="site pools not in this checkout")


def _env_cfg(name: str, overrides: dict) -> dict:
    base = json.loads((PB / name).read_text())
    base.pop("_description", None)
    return _deep_merge(copy.deepcopy(base), overrides)


def _spherical(ocean: dict | None = None) -> dict:
    ov = {"propagation": {"model": "spherical"}, "source": {"frequency_hz": 15.0, "position_m": "random"},
          "platform": {"position_m": "random"}}
    if ocean is not None:
        ov["ocean"] = ocean
    return ov


def _make(cfg: dict):
    import gymnasium as gym

    return gym.make("Marlin-v3", config=cfg)


def _builder(env):
    return env.unwrapped.obs_builder


# ── layout ─────────────────────────────────────────────────────────────


class TestLayout:
    """Requirement: The date-time component observes the season and the hour of the episode's ocean state"""

    def test_prog_v2_layout_is_143(self):
        obs_cfg = ObservationConfig(**json.loads(ENV_V2.read_text())["observation"])
        flat = FlatObservation(obs_cfg)
        space = flat.build_space()
        assert space.shape == (143,)
        layout = {name: (a, b) for name, a, b in flat.layout()}
        assert layout == {
            "platform_location": (0, 3), "platform_orientation": (3, 4), "platform_velocity": (4, 5),
            "ocean_bounds": (5, 10), "battery": (10, 11), "bathymetry": (11, 27), "sound_speed_profile": (27, 99),
            "date_time": (99, 103), "history": (103, 143),
        }
        assert flat._date_time_slices() == [(99, 103)]
        assert flat._env_slices() == [(11, 27), (27, 99)]
        assert int((space.low == -1.0).sum()) == 92 and np.all(space.low[99:103] == -1.0)
        assert np.all(space.low[:11] == 0.0) and np.all(space.low[103:] == 0.0) and np.all(space.high == 1.0)

    def test_prog_v2_is_v4_plus_date_time(self):
        v2 = json.loads(ENV_V2.read_text())
        v4 = json.loads((PB / "env_config_atl3_envobs_v4.json").read_text())
        for d in (v2, v4):
            d.pop("_description")
        dt = v2["observation"]["components"].pop("date_time")
        assert dt == {"enabled": True, "day_of_year": True, "hour_of_day": True}
        assert v2 == v4

    @pytest.mark.parametrize("comps", [
        {}, {"snr": True}, {"bathymetry": True, "sound_speed_profile": True, "history_steps": 10},
        {"history_steps": 10, "date_time": {"enabled": True, "hour_of_day": False}},
        {"source_bearing": True, "snr": True, "date_time": {"enabled": True}},
    ])
    def test_layout_widths_sum_to_the_size(self, comps):
        flat = FlatObservation(ObservationConfig(components=comps))
        layout = flat.layout()
        assert layout[-1][0] == "history" and layout[-1][2] == flat._compute_size()
        assert all(a == b0 for (_, _, a), (_, b0, _) in zip(layout[:-1], layout[1:]))
        assert flat.build_space().shape == (sum(b - a for _, a, b in layout),)

    def test_only_selected_features_take_slots(self):
        assert date_time_width(True, True) == 4 and date_time_width(True, False) == 2 and date_time_width(False, True) == 2
        flat = FlatObservation(ObservationConfig(components={"history_steps": 10, "date_time": {"enabled": True, "hour_of_day": False}}))
        assert flat.build_space().shape == (53,)

    def test_config_defaults_and_validation(self):
        assert ObsComponentsConfig().date_time.enabled is False
        assert FlatObservation(ObservationConfig(components={"history_steps": 10})).build_space().shape == (51,)
        with pytest.raises(ValueError):
            DateTimeObsConfig(enabled=True, day_of_year=False, hour_of_day=False)
        DateTimeObsConfig(enabled=False, day_of_year=False, hour_of_day=False)  # off: nothing to check

    def test_dict_observation_refuses_the_component(self):
        with pytest.raises(NotImplementedError):
            DictObservation(ObservationConfig(components={"date_time": {"enabled": True}}))


# ── the encoding ───────────────────────────────────────────────────────


class TestEncoding:
    """Requirement: The date-time component observes the season and the hour of the episode's ocean state"""

    def test_known_dates(self):
        np.testing.assert_allclose(extract_date_time(np.datetime64("2023-01-01")), [0, 1, 0, 1], atol=1e-7)
        # 2 Jul 2023 is day 183 of 365: phase 2 pi 182 / 365
        ph = 2 * np.pi * 182 / 365
        np.testing.assert_allclose(extract_date_time(np.datetime64("2023-07-02"))[:2], [np.sin(ph), np.cos(ph)], atol=1e-6)
        # a leap year has 366 days: 31 Dec 2024 is day 366
        ph = 2 * np.pi * 365 / 366
        np.testing.assert_allclose(extract_date_time(np.datetime64("2024-12-31"))[:2], [np.sin(ph), np.cos(ph)], atol=1e-6)
        # 06:00 is a quarter turn of the day phase and a quarter day of the year phase
        v = extract_date_time(np.datetime64("2023-01-01T06:00"))
        np.testing.assert_allclose(v[2:], [1.0, 0.0], atol=1e-6)
        ph = 2 * np.pi * 0.25 / 365
        np.testing.assert_allclose(v[:2], [np.sin(ph), np.cos(ph)], atol=1e-6)
        # one feature alone
        np.testing.assert_allclose(extract_date_time(np.datetime64("2023-01-01T12:00"), day_of_year=False), [0.0, -1.0], atol=1e-6)

    def test_range_and_unit_circle(self):
        days = np.arange(np.datetime64("2022-06-01"), np.datetime64("2026-01-01"), np.timedelta64(7, "D"))
        out = np.array([extract_date_time(d + np.timedelta64(int(h), "h")) for d, h in zip(days, np.arange(days.size) % 24)])
        assert out.dtype == np.float32 and out.shape == (days.size, 4)
        assert out.min() >= -1.0 and out.max() <= 1.0
        np.testing.assert_allclose(out[:, 0] ** 2 + out[:, 1] ** 2, 1.0, atol=1e-6)
        np.testing.assert_allclose(out[:, 2] ** 2 + out[:, 3] ** 2, 1.0, atol=1e-6)

    def test_no_date_is_zeros(self):
        assert np.all(extract_date_time(None) == 0.0) and extract_date_time(None).shape == (4,)
        assert extract_date_time(None, hour_of_day=False).shape == (2,)


# ── in the environment ─────────────────────────────────────────────────


class TestEnvironment:
    """Requirement: The date-time component observes the season and the hour of the episode's ocean state"""

    def test_idealised_ocean_observes_zeros(self):
        env = _make(_env_cfg("env_config_prog_v2.json", _spherical()))
        obs, _ = env.reset(seed=1)
        assert obs.shape == (143,) and env.observation_space.contains(obs)
        assert np.all(obs[99:103] == 0.0)  # no date in the idealised ocean
        assert np.all(obs[27:99] == 0.0) and np.allclose(obs[11:27], 0.0, atol=1e-6)  # profile zeros, reference seabed
        for a in (3, 50, 77):
            obs, *_ = env.step(a)
            assert np.all(obs[99:103] == 0.0)
        env.close()

    @needs_atl3
    def test_mismatch_ocean_observes_the_truth_date(self):
        s = _sites()
        env = _make(_env_cfg("env_config_prog_v2.json", _spherical(s.ocean_block("atl3", 1.0, observed="true", real_seabed=True))))
        seen = set()
        for seed in range(6):
            obs, info = env.reset(seed=seed)
            assert env.observation_space.contains(obs)
            ocean = env.unwrapped.ocean
            i = info["profile_draw"]["true_index"]
            want = extract_date_time(np.datetime64(ocean.sampler.dates[i]))
            np.testing.assert_array_equal(obs[99:103], want)
            assert ocean.get_episode_datetime() == np.datetime64(ocean.sampler.dates[i])
            assert str(ocean.sampler.dates[i]) <= "2025-04-11"  # the training block
            seen.add(tuple(obs[99:101]))
            obs2, *_ = env.step(10)
            np.testing.assert_array_equal(obs2[99:103], want)  # constant within the episode
        assert len(seen) > 1
        env.close()

    @needs_atl3
    def test_severity_zero_water_has_no_date(self):
        s = _sites()
        env = _make(_env_cfg("env_config_prog_v2.json", _spherical(s.ocean_block("atl3", 0.0, observed="median"))))
        obs, _ = env.reset(seed=4)
        assert np.all(obs[99:103] == 0.0)
        env.close()

    @needs_two
    def test_component_changes_no_draw_and_no_other_slot(self):
        """The 143-value run equals the 139-value (v4) run on every slot but the date-time ones, draw for draw."""
        s = _sites()
        ocean = {"type": "multisite", "site_seed_mode": "independent", "site_selection": "stratified",
                 "sites": [s.ocean_block(n, 1.0, observed="true", real_seabed=True) for n in ("atl3", "celtic_sea")]}
        e143 = _make(_env_cfg("env_config_prog_v2.json", _spherical(ocean)))
        e139 = _make(_env_cfg("env_config_atl3_envobs_v4.json", _spherical(ocean)))
        acts = np.random.default_rng(5).integers(0, e143.action_space.n, 15)
        keep = np.r_[0:99, 103:143]
        for seed in (11, 12, 13, 14):
            o1, i1 = e143.reset(seed=seed)
            o2, i2 = e139.reset(seed=seed)
            assert i1["profile_draw"] == i2["profile_draw"]
            np.testing.assert_array_equal(o1[keep], o2)
            site = e143.unwrapped.ocean.active_site
            want = extract_date_time(np.datetime64(site.sampler.dates[i1["profile_draw"]["true_index"]]))
            np.testing.assert_array_equal(o1[99:103], want)
            assert np.any(o1[99:103] != 0.0)
            for a in acts:
                o1, r1, t1, _, _ = e143.step(int(a))
                o2, r2, t2, _, _ = e139.step(int(a))
                np.testing.assert_array_equal(o1[keep], o2)
                assert r1 == r2 and t1 == t2
                if t1:
                    break
        e143.close()
        e139.close()

    def test_snr_history_index_rule(self):
        """The history stays last: SNR entry j of the history is at size - 4 h + 3 + 4 j (evaluate_tracks.py)."""
        cfg = _env_cfg("env_config_prog_v2.json", _spherical())
        cfg["source"]["position_m"] = [21000.0, 21000.0, 500.0]
        cfg["platform"]["position_m"] = [19000.0, 19000.0, 100.0]  # close enough to detect
        env = _make(cfg)
        h = int(cfg["observation"]["components"]["history_steps"])
        n = env.observation_space.shape[0]
        idx = np.array([n - 4 * h + 3 + 4 * j for j in range(h)])
        lo, hi = NORM_RANGES["snr"]
        snrs: list[float] = []
        obs, info = env.reset(seed=0)
        snrs.append(float(info["snr"]))
        for a in np.random.default_rng(2).integers(0, env.action_space.n, 14):
            obs, _, term, _, info = env.step(int(a))
            snrs.append(float(info["snr"]))
            hist = env.unwrapped.platform.info_history
            want = [np.clip((e.get("snr", 0.0) - lo) / (hi - lo + 1e-12), 0, 1) for e in hist[-h:]]
            want = [0.0] * (h - len(want)) + want
            np.testing.assert_allclose(obs[idx], want, atol=1e-6)
            if term:
                break
        assert any(v > 0 for v in obs[idx])  # the check saw real SNR values
        env.close()


# ── the accessors ──────────────────────────────────────────────────────


class TestAccessors:
    """Requirement: The date-time component observes the season and the hour of the episode's ocean state"""

    def test_chapter6_and_unset_draws(self):
        from marlin.ocean.mismatch import MismatchOcean

        o = object.__new__(MismatchOcean)
        o.last_draw = {"true_index": 3, "estimate_index": 9, "observed": "ch6", "truth_date": "2023-03-01",
                       "candidate_date": "2023-05-01"}
        assert o.get_episode_datetime() == np.datetime64("2023-03-01")  # the truth's date in either role
        o.last_draw = {"true_index": None, "estimate_index": None, "observed": "true"}
        assert o.get_episode_datetime() is None  # before the first reset

    def test_real_ocean_snapshot_time(self):
        from types import SimpleNamespace

        from marlin.ocean.real import RealOcean

        o = object.__new__(RealOcean)
        o.config = SimpleNamespace(time=SimpleNamespace(year=2025, month=6, day=15, hour=6))
        assert o.get_episode_datetime() == np.datetime64("2025-06-15T06:00")


# ── legacy observations, byte for byte ─────────────────────────────────
#: sha256 (first 16 hex) of the float32 observations of a seeded episode (reset seed 3, 12 actions from
#: default_rng(0), a re-seeded reset at seed 4 on termination), recorded on 3 Nov 2026 from the baseline
#: working copies of this branch (the main checkout's plus ch6-ssp's), before the date-time component existed.
#: Recorded on macOS (Apple silicon). On Linux (x86-64) v4_139_spherical_s3 gives another digest, so that case
#: fails there; the other cases with no stored data pass on both.
LEGACY_DIGESTS = {
    "marlin51_spherical_s3": (51, "261ba56ede17401c"),
    "marlin51_atl3_median": (51, "eb59ba66ca7c7b4c"),
    "v4_139_spherical_s3": (139, "02e7606878e8c294"),
    "v4_139_atl3_true_realseabed": (139, "78ad8961c85c8a35"),
    "v1_83_two_sites": (83, "d0282d565c5e15ad"),
}


def _legacy_case(name: str) -> dict:
    s3 = {"propagation": {"model": "spherical"}, "source": {"position_m": "random"}, "platform": {"position_m": "random"}}
    if name == "marlin51_spherical_s3":
        return _env_cfg("env_config_atl3.json", s3)
    if name == "v4_139_spherical_s3":
        return _env_cfg("env_config_atl3_envobs_v4.json", s3)
    s = _sites()
    if name == "marlin51_atl3_median":
        return _env_cfg("env_config_atl3.json", _spherical(s.ocean_block("atl3", 0.0, observed="median")))
    if name == "v4_139_atl3_true_realseabed":
        # Legacy digest: the ocean's stream as it was recorded (seed_mode 'coupled'; the default is 'independent').
        block = s.ocean_block("atl3", 1.0, observed="true", real_seabed=True)
        block["ssp_mismatch"]["seed_mode"] = "coupled"
        return _env_cfg("env_config_atl3_envobs_v4.json", _spherical(block))
    ocean = {"type": "multisite", "site_seed_mode": "independent", "site_selection": "stratified",
             "sites": [s.ocean_block(n, 1.0, observed="true", real_seabed=True) for n in ("atl3", "celtic_sea")]}
    return _env_cfg("env_config_atl3_envobs.json", _spherical(ocean))


@pytest.mark.parametrize("name", sorted(LEGACY_DIGESTS))
def test_legacy_observation_digests_unchanged(name):
    """Requirement: The date-time component observes the season and the hour of the episode's ocean state"""
    if name not in ("marlin51_spherical_s3", "v4_139_spherical_s3") and not _have_pools("atl3", "celtic_sea"):
        pytest.skip("site pools not in this checkout")
    env = _make(_legacy_case(name))
    h = hashlib.sha256()
    obs, _ = env.reset(seed=3)
    h.update(np.ascontiguousarray(obs, dtype=np.float32).tobytes())
    for a in np.random.default_rng(0).integers(0, env.action_space.n, 12):
        obs, _, term, _, _ = env.step(int(a))
        h.update(np.ascontiguousarray(obs, dtype=np.float32).tobytes())
        if term:
            obs, _ = env.reset(seed=4)
            h.update(np.ascontiguousarray(obs, dtype=np.float32).tobytes())
    env.close()
    width, digest = LEGACY_DIGESTS[name]
    assert obs.shape == (width,) and h.hexdigest()[:16] == digest
