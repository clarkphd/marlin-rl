"""The split profile encoding (24 Oct 2026): site label + day state at fixed depths.

The legacy encodings must be unchanged; the split encoding must observe zeros in
the idealised stages, a Munk column as a zero label, a day equal to the site
median as a zero state, and nothing below the seabed.
"""

from __future__ import annotations

import numpy as np
import pytest

from marlin.config.schema import ObservationConfig
from marlin.observation.components import extract_bathymetry, extract_ssp_profile
from marlin.ocean.sound_speed import munk_ssp

LABEL = [0.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0]
STATE = [0.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0]
Z = np.arange(0.0, 5730.0, 10.0)


def split(profile, clim=None, water=None, z=Z, **kw):
    return extract_ssp_profile(profile, 16, True, depths=z, encoding="split", climatology=clim,
                               label_depths_m=LABEL, state_depths_m=STATE, water_depth_m=water,
                               axis_speed_m_s=1500.0, scale_m_s=100.0, knee_m_s=5.0, **kw)


def test_legacy_deviation_log_unchanged():
    rng = np.random.default_rng(0)
    c = munk_ssp(Z, c1=1500.0) + rng.normal(0, 3, Z.size)
    got = extract_ssp_profile(c, 16, True, depths=Z, encoding="deviation_log", axis_speed_m_s=1500.0,
                              scale_m_s=100.0, knee_m_s=5.0, water_depth_m=4000.0)
    idx = np.linspace(0, Z.size - 1, 16).astype(int)
    raw = c[idx] - munk_ssp(Z[idx], c1=1500.0)
    want = np.clip(np.arcsinh(raw / 5.0) / np.arcsinh(100.0 / 5.0), -1, 1)
    want[Z[idx] > 4000.0] = 0.0
    np.testing.assert_allclose(got, want.astype(np.float32), atol=1e-7)


def test_no_profile_is_all_zero():
    assert np.all(split(None) == 0.0)
    assert np.all(split(np.empty(0)) == 0.0)


def test_munk_column_gives_zero_label():
    out = split(munk_ssp(Z, c1=1500.0))
    assert np.allclose(out[:8], 0.0, atol=1e-6)


def test_day_equal_to_median_gives_zero_state_and_known_anomaly():
    rng = np.random.default_rng(1)
    clim = munk_ssp(Z, c1=1500.0) + rng.normal(0, 5, Z.size)
    assert np.allclose(split(clim, clim=clim)[8:], 0.0, atol=1e-7)
    out = split(clim + 2.0, clim=clim)  # a uniform +2 m/s day anomaly
    want = np.arcsinh(2.0 / 2.0) / np.arcsinh(40.0 / 2.0)
    np.testing.assert_allclose(out[8:], want, rtol=1e-5)
    assert want > 0.2  # a 2 m/s day change is legible, unlike ~0.01 under deviation_log at a 40 m/s offset


def test_missing_climatology_zeroes_state_only():
    c = munk_ssp(Z, c1=1500.0) - 30.0
    out = split(c, clim=None)
    assert np.all(out[8:] == 0.0)
    assert np.all(np.abs(out[:8]) > 0.5)


def test_below_seabed_and_below_grid_are_zero():
    zs = np.arange(0.0, 610.0, 10.0)  # a shelf pool grid, 0-600 m
    clim = 1490.0 + 0.0 * zs
    out = split(clim + 3.0, clim=clim, water=86.0, z=zs)
    lab, st = out[:8], out[8:]
    assert np.all(lab[np.array(LABEL) > 86.0] == 0.0) and np.all(lab[np.array(LABEL) <= 86.0] != 0.0)
    assert np.all(st[np.array(STATE) > 86.0] == 0.0) and np.all(st[np.array(STATE) <= 86.0] != 0.0)
    out2 = split(clim + 3.0, clim=clim, water=None, z=zs)  # no seabed: the grid's deepest level bounds it
    assert np.all(out2[:8][np.array(LABEL) > 600.0] == 0.0)


def test_values_bounded():
    c = munk_ssp(Z, c1=1500.0) + 500.0
    out = split(c, clim=c - 500.0)
    assert out.min() >= -1.0 and out.max() <= 1.0


def test_split_seabed_matches_deviation_log():
    b = np.linspace(30.0, 4500.0, 40)
    a = extract_bathymetry(b, 16, True, encoding="deviation_log", reference_depth_m=3900.0, depth_min_m=10.0)
    s = extract_bathymetry(b, 16, True, encoding="split", reference_depth_m=3900.0, depth_min_m=10.0)
    np.testing.assert_array_equal(a, s)
    assert np.all(extract_bathymetry(None, 16, True, encoding="split") == 0.0)


def test_config_requires_sixteen_slots():
    ObservationConfig(environment_encoding="split")
    with pytest.raises(ValueError):
        ObservationConfig(environment_encoding="split", ssp_label_depths_m=[0.0, 10.0])
    ObservationConfig(environment_encoding="deviation_log", ssp_label_depths_m=[0.0, 10.0])  # ignored unless split
