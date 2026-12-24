"""The fixed profile encoding (31 Oct 2026): sound speed against a fixed c0 at fixed depths.

A constant c0 column must observe zeros, a Munk column the constants (c_Munk(z) - c0) / 60, samples below the seabed
-1, and nothing may leave [-1, 1].

Later the same day, the single coarse channel is "not high enough resolution": each of the
(now 24) depths carries three channels, the coarse (c - c0) / 60 and a fine sin/cos pair with a
12 m/s period, laid out as all coarse, all fine_sin, all fine_cos (72 slots, a 139-D
observation). With ``ssp_fine_channels`` false the encoding is the original single channel,
byte-identical to the hard-coded references below, recorded from the single-channel
implementation before the change.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from marlin.config.schema import ObservationConfig
from marlin.observation.components import extract_bathymetry, extract_ssp_profile
from marlin.observation.vector_obs import DictObservation, FlatObservation
from marlin.ocean.sound_speed import munk_ssp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]  # MARLIN3
ZF16 = [0.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0]
ZF24 = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0, 125.0, 150.0,
        200.0, 250.0, 300.0, 400.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 4000.0]
ZF = ZF16  # the depths of the single-channel tests
C0, HALF, PERIOD = 1500.0, 60.0, 12.0
Z = np.arange(0.0, 5730.0, 10.0)  # a deep pool grid

# ── the single-channel references (recorded 31 Oct 2026 from the single-channel implementation) ──
# Profile: munk_ssp(Z, c1=1500) + default_rng(7).normal(0, 3, Z.size); water depth 3900 m; c0 1500; half range 60.
REF_PROFILE_SEED = 7
REF16 = [0.8087450861930847, 0.8056706190109253, 0.7353219985961914, 0.672475278377533, 0.7028148770332336,
         0.6673867702484131, 0.6054073572158813, 0.4127018451690674, 0.31391122937202454, 0.2579403817653656,
         0.12374146282672882, 0.007802695967257023, -0.02682805061340332, 0.014606720767915249, 0.3867020606994629, -1.0]
REF24 = [0.8087450861930847, 0.8056706190109253, 0.759393572807312, 0.7112504243850708, 0.7160337567329407,
         0.672475278377533, 0.708653450012207, 0.756539523601532, 0.6490902304649353, 0.6673867702484131,
         0.5853443741798401, 0.6054073572158813, 0.4127018451690674, 0.43551355600357056, 0.31391122937202454,
         0.30192145705223083, 0.2579403817653656, 0.12374146282672882, 0.007802695967257023, -0.02682805061340332,
         0.014606720767915249, 0.022414514794945717, 0.3867020606994629, -1.0]
REF16_HEX = ("eb094f3f6e404e3f103e3c3f57272c3fadeb333fdcd92a3ffafb1a3fa84dd33ef9b8a03ec310843e2a6cfd3dc2adff3b80c6dbbc07516f3c"
             "d0fdc53e000080bf")
REF24_HEX = ("eb094f3f6e404e3f9e67423f8214363ffd4d373f57272c3f506a353f93ac413fc72a263fdcd92a3f21d9153ffafb1a3fa84dd33ea2fbde3e"
             "f9b8a03e73959a3ec310843e2a6cfd3dc2adff3b80c6dbbc07516f3ca59eb73cd0fdc53e000080bf")


def ref_profile() -> np.ndarray:
    return munk_ssp(Z, c1=1500.0) + np.random.default_rng(REF_PROFILE_SEED).normal(0, 3, Z.size)


def fixed(profile, water=None, z=Z, depths=ZF, c0=C0, half=HALF):
    """The single coarse channel (ssp_fine_channels false), the original encoding."""
    return extract_ssp_profile(profile, len(depths), True, depths=z, encoding="fixed", fixed_depths_m=depths,
                               reference_speed_m_s=c0, half_range_m_s=half, water_depth_m=water, fine_channels=False)


def fixed3(profile, water=None, z=Z, depths=ZF24, c0=C0, half=HALF, period=PERIOD):
    """The three-channel encoding (ssp_fine_channels true, the default): coarse, fine_sin, fine_cos by depth."""
    return extract_ssp_profile(profile, 3 * len(depths), True, depths=z, encoding="fixed", fixed_depths_m=depths,
                               reference_speed_m_s=c0, half_range_m_s=half, water_depth_m=water,
                               fine_channels=True, fine_period_m_s=period)


def rows(out, n):
    """The coarse, fine_sin and fine_cos rows of a three-channel output over n depths."""
    assert out.shape == (3 * n,)
    return out[:n], out[n:2 * n], out[2 * n:]


def _shelf_pool() -> Path | None:
    """The Celtic Sea training pool, in this checkout or in the working directory's (the main checkout's)."""
    rel = Path("experiments/paper_c/cache/celtic_sea_train_tb.npz")
    for p in (REPO / rel, Path.cwd() / rel):
        if p.exists():
            return p
    return None


# ── the legacy encodings are untouched ───────────────────────────────────


def test_legacy_profile_encodings_unchanged():
    rng = np.random.default_rng(0)
    c = munk_ssp(Z, c1=1500.0) + rng.normal(0, 3, Z.size)
    idx = np.linspace(0, Z.size - 1, 16).astype(int)
    raw = c[idx] - munk_ssp(Z[idx], c1=1500.0)
    # absolute: min-max over the sound_speed envelope
    got = extract_ssp_profile(c, 16, True, encoding="absolute")
    from marlin.observation.components import NORM_RANGES
    lo, hi = NORM_RANGES["sound_speed"]
    np.testing.assert_array_equal(got, np.clip((c[idx] - lo) / (hi - lo + 1e-12), 0, 1).astype(np.float32))
    # deviation: linear, below the seabed zero
    got = extract_ssp_profile(c, 16, True, depths=Z, encoding="deviation", axis_speed_m_s=1500.0, scale_m_s=50.0,
                              water_depth_m=4000.0)
    want = np.clip(raw / 50.0, -1, 1)
    want[Z[idx] > 4000.0] = 0.0
    np.testing.assert_array_equal(got, want.astype(np.float32))
    # deviation_log: asinh-compressed
    got = extract_ssp_profile(c, 16, True, depths=Z, encoding="deviation_log", axis_speed_m_s=1500.0,
                              scale_m_s=100.0, knee_m_s=5.0, water_depth_m=4000.0)
    want = np.clip(np.arcsinh(raw / 5.0) / np.arcsinh(100.0 / 5.0), -1, 1)
    want[Z[idx] > 4000.0] = 0.0
    np.testing.assert_array_equal(got, want.astype(np.float32))
    # split: label at fixed depths + state against the climatology
    label = [0.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0]
    state = [0.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0]
    clim = munk_ssp(Z, c1=1500.0)
    got = extract_ssp_profile(c, 16, True, depths=Z, encoding="split", climatology=clim, label_depths_m=label,
                              state_depths_m=state, axis_speed_m_s=1500.0, scale_m_s=100.0, knee_m_s=5.0,
                              water_depth_m=4000.0)
    dl = np.interp(label, Z, c - clim)
    wl = np.clip(np.arcsinh(dl / 5.0) / np.arcsinh(100.0 / 5.0), -1, 1)
    ds = np.interp(state, Z, c - clim)
    ws = np.clip(np.arcsinh(ds / 2.0) / np.arcsinh(40.0 / 2.0), -1, 1)
    np.testing.assert_array_equal(got, np.concatenate([wl, ws]).astype(np.float32))
    # the no-profile cases
    assert np.all(extract_ssp_profile(None, 16, True, encoding="deviation") == 0.0)
    assert np.all(extract_ssp_profile(None, 16, True, encoding="absolute") == np.float32((1500.0 - lo) / (hi - lo + 1e-12)))


def test_legacy_seabed_encodings_unchanged_and_fixed_keeps_log_seabed():
    b = np.linspace(30.0, 4500.0, 40)
    idx = np.linspace(0, 39, 16).astype(int)
    lin = extract_bathymetry(b, 16, True, encoding="deviation", reference_depth_m=3900.0, scale_m=4000.0)
    np.testing.assert_array_equal(lin, np.clip((3900.0 - b[idx]) / 4000.0, -1, 1).astype(np.float32))
    log = extract_bathymetry(b, 16, True, encoding="deviation_log", reference_depth_m=3900.0, depth_min_m=10.0)
    d = np.maximum(b[idx], 10.0)
    np.testing.assert_array_equal(log, np.clip(np.log(d / 3900.0) / np.log(10.0 / 3900.0), -1, 1).astype(np.float32))
    fx = extract_bathymetry(b, 16, True, encoding="fixed", reference_depth_m=3900.0, depth_min_m=10.0)
    np.testing.assert_array_equal(fx, log)
    assert np.all(extract_bathymetry(None, 16, True, encoding="fixed") == 0.0)


@pytest.mark.parametrize("encoding", ["absolute", "deviation", "deviation_log", "split"])
def test_legacy_encodings_keep_the_83_slot_flat_space(encoding):
    """The flat observation keeps 16 profile slots (83 values with the Paper C components) under every legacy encoding."""
    comps = {"bathymetry": True, "sound_speed_profile": True, "history_steps": 10}
    cfg = ObservationConfig(components=comps, environment_encoding=encoding)
    flat = FlatObservation(cfg)
    assert flat._ssp_samples() == 16 and flat._SSP_SAMPLES == 16
    space = flat.build_space()
    assert space.shape == (83,)
    (a, b), (c, d) = flat._env_slices()
    assert (a, b) == (11, 27) and (c, d) == (27, 43)
    want_low = 0.0 if encoding == "absolute" else -1.0
    assert np.all(space.low[a:b] == want_low) and np.all(space.low[c:d] == want_low)
    assert np.all(space.low[:a] == 0.0) and np.all(space.low[d:] == 0.0)


# ── the single coarse channel (ssp_fine_channels false): the original encoding ───────────────


def test_single_channel_matches_the_recorded_references_exactly():
    c = ref_profile()
    got16 = fixed(c, water=3900.0, depths=ZF16)
    assert got16.dtype == np.float32 and got16.shape == (16,)
    np.testing.assert_array_equal(got16, np.asarray(REF16, dtype=np.float32))
    assert got16.tobytes().hex() == REF16_HEX
    got24 = fixed(c, water=3900.0, depths=ZF24)
    assert got24.shape == (24,)
    np.testing.assert_array_equal(got24, np.asarray(REF24, dtype=np.float32))
    assert got24.tobytes().hex() == REF24_HEX
    # a FlatObservation configured for the single channel keeps the original 83 slots with the old 16 depths
    comps = {"bathymetry": True, "sound_speed_profile": True, "history_steps": 10}
    cfg = ObservationConfig(components=comps, environment_encoding="fixed", ssp_fine_channels=False, ssp_fixed_depths_m=ZF16)
    flat = FlatObservation(cfg)
    assert flat._ssp_samples() == 16 and flat.build_space().shape == (83,)


def test_constant_c0_column_and_no_profile_give_zeros():
    assert np.all(fixed(np.full(Z.size, C0)) == 0.0)
    assert np.all(fixed(None) == 0.0)
    assert np.all(fixed(np.empty(0)) == 0.0)
    assert fixed(None).dtype == np.float32 and fixed(None).shape == (16,)


def test_munk_column_gives_the_expected_nonzero_constants():
    out = fixed(munk_ssp(Z, c1=1500.0), water=3900.0)
    want = (np.interp(ZF, Z, munk_ssp(Z, c1=1500.0)) - C0) / HALF  # linear on the 10 m grid, as the encoding is
    want[-1] = -1.0  # 4000 m lies below the 3900 m reference seabed
    np.testing.assert_allclose(out, want.astype(np.float32), atol=2e-6)
    exact = (munk_ssp(np.asarray(ZF), c1=1500.0) - C0) / HALF  # the grid interpolation error is below 1e-4
    np.testing.assert_allclose(out[:-1], exact[:-1], atol=1e-4)
    assert out[0] > 0.7 and abs(out[11] - 0.0) < 0.1  # warm surface, zero near the 1300 m axis
    assert np.all(np.abs(out[:-1]) > 0.0) and out.min() >= -1.0 and out.max() <= 1.0
    # a different reference changes every in-water value by the same offset
    out2 = fixed(munk_ssp(Z, c1=1500.0), water=3900.0, c0=1490.0)
    np.testing.assert_allclose(out2[:-1] - out[:-1], 10.0 / HALF, atol=2e-6)


def test_values_interpolated_on_the_profile_grid():
    zs = np.array([0.0, 20.0, 40.0, 100.0])
    c = np.array([1500.0, 1512.0, 1500.0, 1500.0])
    out = fixed(c, z=zs, depths=[0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 95, 100])
    assert out[2] == pytest.approx(6.0 / HALF) and out[4] == pytest.approx(12.0 / HALF) and out[6] == pytest.approx(6.0 / HALF)
    assert np.all(out[8:] == 0.0)


def test_below_seabed_and_below_grid_are_minus_one():
    zs = np.arange(0.0, 610.0, 10.0)  # a shelf pool grid, 0-600 m
    c = 1496.0 + 0.0 * zs  # a constant 4 m/s below c0, so in-water samples are a known non-sentinel value
    out = fixed(c, water=86.0, z=zs)
    zf = np.asarray(ZF)
    assert np.all(out[zf > 86.0] == -1.0)
    np.testing.assert_allclose(out[zf <= 86.0], -4.0 / HALF, atol=1e-6)
    assert int((out == -1.0).sum()) == 11
    out2 = fixed(c, water=None, z=zs)  # no seabed: the grid's deepest level bounds it
    assert np.all(out2[zf > 600.0] == -1.0) and np.all(out2[zf <= 600.0] != -1.0)
    out3 = fixed(c, water=4500.0, z=zs)  # deeper water than the grid: the grid still bounds it
    np.testing.assert_array_equal(out3, out2)


def test_clipping_at_plus_minus_one():
    assert np.all(fixed(np.full(Z.size, C0 - 500.0)) == -1.0)
    assert np.all(fixed(np.full(Z.size, C0 + 500.0)) == 1.0)
    assert np.all(fixed(np.full(Z.size, C0 - HALF)) == -1.0)
    assert np.all(fixed(np.full(Z.size, C0 + HALF)) == 1.0)
    rng = np.random.default_rng(2)
    wild = C0 + rng.normal(0, 300, Z.size)
    out = fixed(wild)
    assert out.min() >= -1.0 and out.max() <= 1.0


# ── the three channels (ssp_fine_channels true): coarse, fine_sin, fine_cos ──────────────────


def test_three_channel_layout_coarse_block_is_the_single_channel_exactly():
    c = ref_profile()
    out = fixed3(c, water=3900.0)
    assert out.dtype == np.float32 and out.shape == (72,)
    coarse, s, co = rows(out, 24)
    np.testing.assert_array_equal(coarse, np.asarray(REF24, dtype=np.float32))  # all coarse values first, by depth
    dc = np.interp(ZF24, Z, c) - C0
    np.testing.assert_allclose(s[:-1], np.sin(2 * np.pi * dc / PERIOD)[:-1], atol=1e-6)  # then all fine_sin
    np.testing.assert_allclose(co[:-1], np.cos(2 * np.pi * dc / PERIOD)[:-1], atol=1e-6)  # then all fine_cos
    assert out.min() >= -1.0 and out.max() <= 1.0


def test_fine_pair_is_a_unit_phasor_in_water_and_minus_one_below_the_seabed():
    zs = np.arange(0.0, 610.0, 10.0)  # a shelf pool grid
    c = munk_ssp(zs, c1=1500.0) - 45.0 + np.random.default_rng(3).normal(0, 2, zs.size)
    water = 124.0
    out = fixed3(c, water=water, z=zs)
    coarse, s, co = rows(out, 24)
    zf = np.asarray(ZF24)
    wet, dry = zf <= water, zf > water
    assert int(dry.sum()) == 14 and int((out == -1.0).sum()) == 14 * 3  # 125 m and deeper
    np.testing.assert_allclose(s[wet] ** 2 + co[wet] ** 2, 1.0, atol=1e-6)
    assert np.all(s[dry] == -1.0) and np.all(co[dry] == -1.0) and np.all(coarse[dry] == -1.0)
    assert np.all(coarse[wet] > -1.0) and np.all(coarse[wet] < 1.0)
    # no seabed: the grid's deepest level (600 m) bounds it in every channel
    out2 = fixed3(c, water=None, z=zs)
    assert np.all(out2[np.tile(zf > 600.0, 3)] == -1.0) and np.all(out2[np.tile(zf <= 600.0, 3)] != -1.0)


def test_constant_c0_column_and_no_profile_under_three_channels():
    out = fixed3(np.full(Z.size, C0), water=3900.0)
    coarse, s, co = rows(out, 24)
    assert np.all(coarse[:-1] == 0.0) and np.all(s[:-1] == 0.0) and np.all(co[:-1] == 1.0)  # phase 0: sin 0, cos 1
    assert coarse[-1] == -1.0 and s[-1] == -1.0 and co[-1] == -1.0  # 4000 m lies below the 3900 m seabed
    assert np.all(fixed3(None) == 0.0) and fixed3(None).shape == (72,)
    assert np.all(fixed3(np.empty(0)) == 0.0)


def test_fine_channel_resolves_a_tenth_of_a_metre_per_second():
    """Near the zero crossing (c = c0) a 0.1 m/s change moves fine_sin by ~0.052 and the coarse channel by ~0.0017."""
    base = fixed3(np.full(Z.size, C0), water=3900.0)
    moved = fixed3(np.full(Z.size, C0 + 0.1), water=3900.0)
    d_coarse = float(moved[0] - base[0])
    d_sin = float(moved[24] - base[24])
    assert d_coarse == pytest.approx(0.1 / HALF, rel=1e-3)  # 0.00167
    assert d_sin == pytest.approx(np.sin(2 * np.pi * 0.1 / PERIOD), rel=1e-3)  # 0.0523
    assert 0.051 < d_sin < 0.053 and 0.0016 < d_coarse < 0.0018
    assert d_sin / d_coarse == pytest.approx(2 * np.pi * HALF / PERIOD, rel=2e-3)  # 31.4 times the resolution


def test_coarse_channel_resolves_the_fine_pair_ambiguity():
    """Two speeds one period (12 m/s) apart give the same fine pair; the coarse channel separates them by 0.2."""
    a = fixed3(np.full(Z.size, C0 + 3.0), water=3900.0)
    b = fixed3(np.full(Z.size, C0 + 3.0 + PERIOD), water=3900.0)
    ca, sa, coa = rows(a, 24)
    cb, sb, cob = rows(b, 24)
    np.testing.assert_allclose(sa[:-1], sb[:-1], atol=1e-6)
    np.testing.assert_allclose(coa[:-1], cob[:-1], atol=1e-6)
    np.testing.assert_allclose(cb[:-1] - ca[:-1], PERIOD / HALF, atol=1e-6)  # 0.2
    assert np.all(cb[:-1] - ca[:-1] > 0.19)
    # and the pair itself is the phase 2 pi 3 / 12 = pi / 2: sin 1, cos 0
    np.testing.assert_allclose(sa[:-1], 1.0, atol=1e-6)
    np.testing.assert_allclose(coa[:-1], 0.0, atol=1e-6)


def test_fine_period_and_sample_count_are_checked():
    c = np.full(Z.size, C0 + 1.0)
    out6 = fixed3(c, water=3900.0, period=6.0)
    out12 = fixed3(c, water=3900.0, period=12.0)
    assert out6[24] == pytest.approx(np.sin(2 * np.pi / 6.0), abs=1e-6) and out12[24] == pytest.approx(np.sin(2 * np.pi / 12.0), abs=1e-6)
    with pytest.raises(ValueError):  # 24 depths x 3 channels is 72 samples, not 24
        extract_ssp_profile(c, 24, True, depths=Z, encoding="fixed", fixed_depths_m=ZF24, fine_channels=True)
    with pytest.raises(ValueError):  # and the single channel is 24, not 72
        extract_ssp_profile(c, 72, True, depths=Z, encoding="fixed", fixed_depths_m=ZF24, fine_channels=False)
    with pytest.raises(ValueError):
        extract_ssp_profile(c, 72, True, depths=Z, encoding="fixed")  # no depths


def test_real_shelf_profile_is_bounded_with_the_expected_in_water_samples():
    pool = _shelf_pool()
    if pool is None:
        pytest.skip("Celtic Sea pool experiments/paper_c/cache/celtic_sea_train_tb.npz not available")
    d = np.load(pool)
    z, profiles, median = d["depths"], d["profiles"], d["median"]
    zf16, zf24 = np.asarray(ZF16), np.asarray(ZF24)
    for water in (95.0, 124.0, 141.0):  # the site's GEBCO depth range (site report: min, median, max)
        for c in (median, profiles[0], profiles[-1]):
            # the single channel at the original 16 depths
            out = fixed(c, water=water, z=z)
            assert out.shape == (16,)
            assert int((out == -1.0).sum()) == int((zf16 > water).sum())
            wet = out[zf16 <= water]
            assert np.all(wet > -1.0) and np.all(wet < 1.0)
            np.testing.assert_allclose(wet, (np.interp(zf16[zf16 <= water], z, c) - C0) / HALF, atol=1e-6)
            # the three channels at the 24 depths: the sentinel depths times 3
            out3 = fixed3(c, water=water, z=z)
            n_dry = int((zf24 > water).sum())
            assert out3.shape == (72,) and int((out3 == -1.0).sum()) == 3 * n_dry
            coarse, s, co = rows(out3, 24)
            wet24 = zf24 <= water
            np.testing.assert_allclose(coarse[wet24], (np.interp(zf24[wet24], z, c) - C0) / HALF, atol=1e-6)
            np.testing.assert_allclose(s[wet24] ** 2 + co[wet24] ** 2, 1.0, atol=1e-6)
            assert np.all(coarse[wet24] > -1.0) and np.all(coarse[wet24] < 1.0)
            assert out3.min() >= -1.0 and out3.max() <= 1.0
    # the whole record stays inside the envelope: no real value clips
    assert profiles.min() > C0 - HALF and profiles.max() < C0 + HALF


# ── config and observation space ─────────────────────────────────────────


def test_config_validator():
    cfg = ObservationConfig(environment_encoding="fixed")
    assert cfg.ssp_fixed_depths_m == ZF24 and len(cfg.ssp_fixed_depths_m) == 24
    assert cfg.ssp_reference_speed_m_s == 1500.0 and cfg.ssp_half_range_m_s == 60.0
    assert cfg.ssp_fine_channels is True and cfg.ssp_fine_period_m_s == 12.0
    # any strictly increasing non-negative list of at least two depths is accepted, 16 and 24 among them
    ObservationConfig(environment_encoding="fixed", ssp_fixed_depths_m=ZF16)
    ObservationConfig(environment_encoding="fixed", ssp_fixed_depths_m=ZF16[:15])
    ObservationConfig(environment_encoding="fixed", ssp_fixed_depths_m=ZF24 + [5000.0])
    ObservationConfig(environment_encoding="fixed", ssp_fixed_depths_m=[0.0, 4000.0])
    with pytest.raises(ValueError):
        ObservationConfig(environment_encoding="fixed", ssp_fixed_depths_m=[0.0])
    with pytest.raises(ValueError):
        ObservationConfig(environment_encoding="fixed", ssp_fixed_depths_m=[])
    with pytest.raises(ValueError):
        ObservationConfig(environment_encoding="fixed", ssp_fixed_depths_m=[-1.0] + ZF24[1:])
    with pytest.raises(ValueError):
        ObservationConfig(environment_encoding="fixed", ssp_fixed_depths_m=ZF24[:22] + [3000.0, 3000.0])
    with pytest.raises(ValueError):
        ObservationConfig(environment_encoding="fixed", ssp_fixed_depths_m=ZF24[:22] + [4000.0, 3000.0])
    with pytest.raises(ValueError):
        ObservationConfig(environment_encoding="fixed", ssp_half_range_m_s=0.0)
    with pytest.raises(ValueError):
        ObservationConfig(environment_encoding="fixed", ssp_fine_period_m_s=0.0)
    with pytest.raises(ValueError):
        ObservationConfig(environment_encoding="fixed", ssp_fine_period_m_s=-12.0)
    ObservationConfig(environment_encoding="deviation_log", ssp_fixed_depths_m=[0.0])  # ignored unless fixed
    # the legacy defaults are untouched
    assert ObservationConfig().environment_encoding == "absolute"


def test_flat_space_sizes_follow_the_depth_list_and_channels():
    comps = {"bathymetry": True, "sound_speed_profile": True, "history_steps": 10}
    for depths, fine, n_ssp in [(ZF24, True, 72), (ZF24, False, 24), (ZF16, True, 48), (ZF16, False, 16), ([0.0, 100.0], True, 6)]:
        cfg = ObservationConfig(components=comps, environment_encoding="fixed", ssp_fixed_depths_m=depths, ssp_fine_channels=fine)
        flat = FlatObservation(cfg)
        assert flat._ssp_samples() == n_ssp and flat._SSP_SAMPLES == 16
        space = flat.build_space()
        assert space.shape == (67 + n_ssp,)
        (a, b), (c, d) = flat._env_slices()
        assert (a, b) == (11, 27) and (c, d) == (27, 27 + n_ssp)
        assert np.all(space.low[a:b] == -1.0) and np.all(space.low[c:d] == -1.0)
        other = np.ones(space.shape[0], dtype=bool)
        other[a:b] = False
        other[c:d] = False
        assert np.all(space.low[other] == 0.0) and np.all(space.high == 1.0)


def test_v4_config_flat_space_is_139_and_dict_not_implemented():
    path = REPO / "experiments" / "paper_b" / "env_config_atl3_envobs_v4.json"
    obs = json.loads(path.read_text())["observation"]
    assert obs["environment_encoding"] == "fixed" and obs["ssp_fine_channels"] is True and obs["ssp_fine_period_m_s"] == 12.0
    assert obs["ssp_fixed_depths_m"] == ZF24
    cfg = ObservationConfig(**obs)
    flat = FlatObservation(cfg)
    space = flat.build_space()
    assert space.shape == (139,)
    (a, b), (c, d) = flat._env_slices()
    assert b - a == 16 and d - c == 72
    assert int((space.low == -1.0).sum()) == 16 + 72
    assert np.all(space.low[a:b] == -1.0) and np.all(space.low[c:d] == -1.0)
    other = np.ones(139, dtype=bool)
    other[a:b] = False
    other[c:d] = False
    assert np.all(space.low[other] == 0.0) and np.all(space.high == 1.0)
    with pytest.raises(NotImplementedError):
        DictObservation(cfg)


def _v4_base_cfg(zero_when_idealised: bool) -> dict:
    path = REPO / "experiments" / "paper_b" / "env_config_atl3_envobs_v4.json"
    cfg = json.loads(path.read_text())
    assert cfg["observation"]["environment_encoding"] == "fixed"
    cfg["observation"]["ssp_zero_when_idealised"] = zero_when_idealised
    cfg["ocean"]["domain"] = {"x_km": 8.0, "y_km": 8.0, "z_m": 4000.0}  # keep the test light; the shape is domain-free
    cfg["source"]["position_m"] = [6000.0, 6000.0, 500.0]
    cfg["platform"]["position_m"] = [1000.0, 1000.0, 100.0]
    return cfg


def test_env_v4_config_zeroes_the_profile_in_the_idealised_ocean():
    """The shipped v4 config sets ssp_zero_when_idealised, so the spherical stages observe zeros in all
    72 profile slots (1 Nov 2026: with the Munk constants observed, S3 stalled at its cap)."""
    import gymnasium as gym

    import marlin  # noqa: F401 — registers Marlin-v3

    path = REPO / "experiments" / "paper_b" / "env_config_atl3_envobs_v4.json"
    assert json.loads(path.read_text())["observation"]["ssp_zero_when_idealised"] is True
    env = gym.make("Marlin-v3", config=_v4_base_cfg(True))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (139,) and env.observation_space.contains(obs)
    builder = next(v for v in vars(env.unwrapped).values() if hasattr(v, "_env_slices"))
    (a, b), (c, d) = builder._env_slices()
    assert np.all(obs[a:b] == 0.0) and np.all(obs[c:d] == 0.0)
    obs2, *_ = env.step(env.action_space.sample())
    assert np.all(obs2[c:d] == 0.0)
    env.close()


def test_env_v4_with_the_flag_off_observes_munk_constants_and_a_zero_reference_seabed():
    """With ssp_zero_when_idealised false the idealised Munk column is observed (the legacy behaviour)."""
    import gymnasium as gym

    import marlin  # noqa: F401 — registers Marlin-v3

    cfg = _v4_base_cfg(False)
    env = gym.make("Marlin-v3", config=cfg)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (139,) and env.observation_space.contains(obs)
    assert obs.min() >= -1.0 and obs.max() <= 1.0
    builder = next(v for v in vars(env.unwrapped).values() if hasattr(v, "_env_slices"))
    (a, b), (c, d) = builder._env_slices()
    assert b - a == 16 and d - c == 72
    assert np.allclose(obs[a:b], 0.0, atol=1e-6)  # the flat 3900 m seabed is the log reference
    zg = env.unwrapped.ocean.z_vals  # the ocean's 10 m grid, on which the encoding interpolates
    dc = np.interp(ZF24, zg, munk_ssp(zg)) - C0
    coarse, s, co = rows(obs[c:d], 24)
    want = dc / HALF
    want[-1] = -1.0  # 4000 m lies below the 3900 m seabed: the only sentinel depth
    np.testing.assert_allclose(coarse, want, atol=1e-5)
    np.testing.assert_allclose(coarse[:-1], ((munk_ssp(np.asarray(ZF24)) - C0) / HALF)[:-1], atol=1e-4)
    np.testing.assert_allclose(s[:-1], np.sin(2 * np.pi * dc / PERIOD)[:-1], atol=1e-4)
    np.testing.assert_allclose(co[:-1], np.cos(2 * np.pi * dc / PERIOD)[:-1], atol=1e-4)
    assert s[-1] == -1.0 and co[-1] == -1.0 and int((obs[c:d] == -1.0).sum()) == 3
    assert np.all(env.observation_space.low[c:d] == -1.0)
    obs2, *_ = env.step(env.action_space.sample())
    np.testing.assert_allclose(obs2[c:d], obs[c:d], atol=1e-5)  # the column does not move with the platform
    env.close()
