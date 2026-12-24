"""The ASA benchmark wedge (Jensen and Ferla 1990, problem III) expressed as
an ordinary MARLIN configuration and solved through the environment's own
slice extraction and propagation call, against the COUPLE07 coupled-mode
reference built from the OALIB source (tests/data/asa_wedge_couple07_tl.txt).

The configuration (tests/data/asa_wedge.json) is an idealised ocean with a
sloping seabed (200 m at the source to zero at 4 km), a constant profile and
a uniform sediment (1700 m/s, 1.5 g/cc, 0.5 dB per wavelength), solved at a
depth step of lambda/32, a range step of lambda/10 and an 80-wavelength
absorbing layer. experiments/paper_a/verification/pe_wedge.py is the full
comparison, including the environment's default numerics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parent / "data"


@pytest.mark.slow
def test_wedge_matches_couple07_through_the_config_path():
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    cfg = load_config(json.loads((DATA / "asa_wedge.json").read_text()))
    assert (
        cfg.ocean.bathymetry.type.value == "slope" and cfg.ocean.sediment.type.value == "uniform"
    )
    env = MarlinEnv(cfg)
    try:
        src = cfg.source.position_m
        sl = env.ocean.get_slice(
            (src[0], src[1]),
            (src[0] + 3900.0, src[1]),
            resolution=cfg.propagation.slice_resolution_m,
            source_depth=src[2],
            receiver_depth=30.0,
        )
        assert (
            abs(float(sl.bathymetry[0]) - 200.0) < 1e-6
            and abs(float(sl.ssr[0]) * 1500.0 - 1700.0) < 0.1
        )
        res = env.propagation.run(sl, float(cfg.source.frequency_hz), src[2], 30.0)
    finally:
        env.close()
    assert res.model_name == "pyram"
    pl, r, z = np.asarray(res.pl_grid), np.asarray(res.ranges), np.asarray(res.depths)
    ref = np.loadtxt(DATA / "asa_wedge_couple07_tl.txt")
    for col, zr in ((1, 30.0), (2, 150.0)):
        tl = np.interp(ref[:, 0] * 1000.0, r, pl[:, int(np.argmin(np.abs(z - zr)))])
        d = np.abs(tl - ref[:, col])
        assert d.mean() < 0.5, f"receiver {zr:.0f} m: mean |dTL| {d.mean():.2f} dB"
        assert d.max() < 2.5, f"receiver {zr:.0f} m: max |dTL| {d.max():.2f} dB"
