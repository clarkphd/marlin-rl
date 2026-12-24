"""Pin the paper's headline propagation-accuracy claim against RAM.

Abstract / §V claim: against the reference Range-dependent Acoustic
Model (RAM) implementation, mean absolute error is below 1e-3 dB in the
propagation module and below 1e-1 dB under the RL-environment path
(single-layer seabed packing).

This test replicates the exact comparison performed by
``experiments/paper_a/figures/acoustic_validation.py`` (the source
of paper Fig. 12) on the canonical RAM test problem — 50 Hz source,
range-dependent SSP, seabed sloping 200 m → 400 m — using the RAM
reference transmission-loss line shipped in ``tests/data``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pyram = pytest.importorskip("pyram", reason="pyram required for RAM verification")

REF_PATH = Path(__file__).parent / "data" / "tl_ref_correct.line"

# Canonical RAM test scenario (identical to figures/acoustic_validation.py)
FREQ = 50.0
SRC_DEPTH = 50.0
RX_DEPTH = 50.0
RMAX = 50_000.0
ZMAX = 500.0
DR = 500.0
DZ = 2.0

Z_SS = np.array([0.0, 100.0, 400.0])
RP_SS = np.array([0.0, 25000.0])
CW = np.array(
    [
        [1480.0, 1530.0],
        [1520.0, 1530.0],
        [1530.0, 1530.0],
    ]
)
BATHY_RANGES = np.array([0.0, 40000.0])
BATHY_DEPTHS = np.array([200.0, 400.0])
CB = 1368.0
RHOB = 1.5
ATTN = 0.5


def _base_args() -> dict:
    return dict(
        z_ss=Z_SS,
        rp_ss=RP_SS,
        cw=CW,
        z_sb=np.array([0.0]),
        rp_sb=np.array([0.0]),
        cb=np.array([[CB]]),
        rhob=np.array([[RHOB]]),
        attn=np.array([[ATTN]]),
        rbzb=np.column_stack([BATHY_RANGES, BATHY_DEPTHS]),
    )


def _mean_abs_error(ranges: np.ndarray, pl: np.ndarray) -> float:
    ref = np.loadtxt(REF_PATH)
    ref_ranges, ref_pl = ref[:, 0], ref[:, 1]
    return float(np.mean(np.abs(np.interp(ref_ranges, ranges, pl) - ref_pl)))


def test_module_mae_below_1e_minus_3_db():
    """Propagation module vs RAM reference: MAE < 1e-3 dB (abstract claim)."""
    from pyram.PyRAM import PyRAM

    model = PyRAM(
        freq=FREQ,
        zs=SRC_DEPTH,
        zr=RX_DEPTH,
        **_base_args(),
        dr=DR,
        dz=DZ,
        ndr=1,
        ndz=1,
        zmplt=ZMAX,
        rmax=RMAX,
    )
    results = model.run()
    mae = _mean_abs_error(np.asarray(results["Ranges"]), np.asarray(results["TL Line"]))
    assert mae < 1e-3, f"module MAE vs RAM = {mae:.2e} dB (claim: < 1e-3 dB)"


def test_env_path_mae_below_1e_minus_1_db():
    """RL-environment seabed packing vs RAM reference: MAE < 1e-1 dB."""
    from pyram.PyRAM import PyRAM

    args = _base_args()
    # The env path packs a single-layer seabed over the full slice
    # (OceanSlice.prepare_for_pyram) — replicate that packing.
    args["z_sb"] = np.array([0.0, ZMAX])
    args["rp_sb"] = np.array([0.0, RMAX])
    args["cb"] = np.full((2, 2), CB)
    args["rhob"] = np.full((2, 2), RHOB)
    args["attn"] = np.full((2, 2), ATTN)

    model = PyRAM(
        freq=FREQ,
        zs=SRC_DEPTH,
        zr=RX_DEPTH,
        **args,
        dr=DR,
        dz=DZ,
        ndr=1,
        ndz=1,
        zmplt=ZMAX,
        rmax=RMAX,
    )
    results = model.run()
    mae = _mean_abs_error(np.asarray(results["Ranges"]), np.asarray(results["TL Line"]))
    assert mae < 1e-1, f"env-path MAE vs RAM = {mae:.2e} dB (claim: < 1e-1 dB)"
