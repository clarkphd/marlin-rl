"""Verification of the parabolic-equation solver on the RAM reference case.

Three solutions of the standard RAM test case (50 Hz, a 50 km range, a seabed
sloping from 200 m to 400 m) are compared:

  RAM     the reference solution from Collins's Fortran RAM v1.5, stored with
          its input in ``tests/data/ram15_fortran/``
  pyRAM   pyRAM run directly on the case parameters
  MARLIN  the case run through MARLIN's own propagation path: the inputs are
          built into a ``marlin.ocean.base.OceanSlice`` (sound speed on a 2 m
          depth axis with the profile change at 25 km, the sloping seabed, and
          the seabed sound speed as a ratio to the water sound speed at the
          seabed) and solved by ``marlin.acoustics.pyram.PyRAMModel``, with the
          grid set to the case's 500 m range step and 2 m depth step

It feeds the solver-verification figure of the paper. Panels, each saved as
its own file under ``acoustic_validation/`` for the LaTeX subfigure layout:

  pl_comparison   propagation loss against range at the receiver depth, RAM
                  and MARLIN (the direct pyRAM run is not drawn)
  log_error       |error| of MARLIN against RAM, log scale
  sim_error_bars  pyRAM error statistics (not an article panel)
  env_error_bars  MARLIN error statistics (not an article panel)

The two article panels are stacked in a single-column figure, the first above
the second, so each is one column wide and about 2 in tall. Both share the
0-50 km range axis and the same axes margins, so their frames align in the
stack. The curves and error statistics are also written to
``acoustic_validation/data.npz``.

Reads only the reference solution in ``tests/data``. Light: two
parabolic-equation solutions of a small case, a few seconds.

    python -m experiments.paper_a run fig-acoustic-validation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .. import paths
from ..style import COLORS, COLUMN_WIDTH_IN, apply_style, save_panel

GROUP = "acoustic_validation"

# One column wide (3.49 in), two panels stacked in a single-column figure.
PANEL_W = COLUMN_WIDTH_IN
PANEL_H = 2.0

# Curve names as they appear in the legends and in the article caption.
LABEL_RAM = "RAM reference"
LABEL_PYRAM = "pyRAM"
LABEL_MARLIN = "MARLIN"
COLOR_RAM = COLORS["primary"]
COLOR_PYRAM = COLORS["success"]
COLOR_MARLIN = COLORS["danger"]

# Axes margins shared by the two article panels so their frames align in
# the stack. The left margin is set by the widest tick label, 10^-10 on the
# error panel, plus the rotated axis label; the bottom by the range label
# and its tick labels at 8 pt on a 2 in panel.
_MARGINS = dict(left=0.155, right=0.98, bottom=0.19, top=0.95)

# -- Reference data ----------------------------------------------------
# The Fortran RAM solution of the case, kept with the repository's tests.
_REF_PATH = paths.REPO / "tests" / "data" / "ram15_fortran" / "tl.line"

_FREQ = 50.0
_SRC_DEPTH = 50.0
_RX_DEPTH = 50.0
_RMAX = 50_000.0
_ZMAX = 500.0
_DR = 500.0
_DZ = 2.0

_Z_SS = np.array([0.0, 100.0, 400.0])
_RP_SS = np.array([0.0, 25000.0])
_CW = np.array(
    [
        [1480.0, 1530.0],
        [1520.0, 1530.0],
        [1530.0, 1530.0],
    ]
)
_BATHY_RANGES = np.array([0.0, 40000.0])
_BATHY_DEPTHS = np.array([200.0, 400.0])
_CB = 1368.0
_RHOB = 1.5
_ATTN = 0.5


def _load_ram_reference():
    data = np.loadtxt(
        paths.require(
            _REF_PATH,
            "It is the RAM reference solution shipped in the repository's tests/data directory.",
        )
    )
    return data[:, 0], data[:, 1]


def _build_pyram_inputs():
    rbzb = np.column_stack([_BATHY_RANGES, _BATHY_DEPTHS])
    return dict(
        z_ss=_Z_SS,
        rp_ss=_RP_SS,
        cw=_CW,
        z_sb=np.array([0.0]),
        rp_sb=np.array([0.0]),
        cb=np.array([[_CB]]),
        rhob=np.array([[_RHOB]]),
        attn=np.array([[_ATTN]]),
        rbzb=rbzb,
    )


def _run_pyram_direct():
    """pyRAM on the case parameters as given (the pyRAM curve)."""
    from pyram.PyRAM import PyRAM

    args = _build_pyram_inputs()
    model = PyRAM(
        freq=_FREQ,
        zs=_SRC_DEPTH,
        zr=_RX_DEPTH,
        **args,
        dr=_DR,
        dz=_DZ,
        ndr=1,
        ndz=1,
        zmplt=_ZMAX,
        rmax=_RMAX,
    )
    results = model.run()
    return np.asarray(results["Ranges"]), np.asarray(results["TL Line"])


def _run_marlin_env():
    """The case through MARLIN's propagation path (the MARLIN curve).

    MARLIN describes the environment as an ``OceanSlice`` and solves it with
    ``PyRAMModel``. The case's constant seabed sound speed is given as MARLIN
    gives every seabed, a ratio to the water sound speed at the local seabed.
    The grid is set from a nominal speed of 100 m/s, so that 250 and 1
    wavelengths give the case's 500 m and 2 m steps exactly; wavelength
    multiples of 30 m round the range step to 500.00000000000006 m and the
    march then stops one step short of the 50 km end.
    """
    from marlin.acoustics.pyram import PyRAMModel
    from marlin.ocean.base import OceanSlice

    ranges = np.arange(0.0, _RMAX + 1.0, 100.0)
    depths = np.arange(0.0, _ZMAX + 1e-9, _DZ)
    prof = [np.interp(depths, _Z_SS, _CW[:, j]) for j in range(_CW.shape[1])]
    idx = np.searchsorted(_RP_SS, ranges, side="right") - 1
    ss = np.array([prof[i] for i in idx])
    bathy = np.interp(ranges, _BATHY_RANGES, _BATHY_DEPTHS)
    c_bed = np.array([np.interp(z, depths, row) for z, row in zip(bathy, ss)])
    rr, zz = np.meshgrid(ranges, depths, indexing="ij")
    ocean_slice = OceanSlice(
        sound_speeds=ss, ranges=ranges, depths=depths, bathymetry=bathy,
        density=np.full_like(ranges, _RHOB), ssr=_CB / c_bed,
        attenuation=np.full_like(ranges, _ATTN), source_depth=_SRC_DEPTH,
        receiver_depth=_RX_DEPTH, total_range=_RMAX, rr_mesh=rr, zz_mesh=zz,
    )
    model = PyRAMModel(
        dr_coeff=_DR / 2.0, dz_coeff=_DZ / 2.0, np_=8, max_range_m=_RMAX,
        max_depth_m=_ZMAX, grid_reference_speed_ms=_FREQ * 2.0,
    )
    res = model.run(ocean_slice, _FREQ, _SRC_DEPTH, _RX_DEPTH)
    if "fallback" in res.model_name:
        raise RuntimeError("MARLIN's PyRAMModel fell back to spherical spreading")
    zi = int(np.argmin(np.abs(np.asarray(res.depths) - _RX_DEPTH)))
    return np.asarray(res.ranges, dtype=float), np.asarray(res.pl_grid)[:, zi]


def _compute_errors(ref_pl, test_pl, ref_ranges, test_ranges):
    test_interp = np.interp(ref_ranges, test_ranges, test_pl)
    abs_err = np.abs(test_interp - ref_pl)
    return (
        abs_err,
        float(np.max(abs_err)),
        float(np.sqrt(np.mean(abs_err**2))),
        float(np.mean(abs_err)),
    )


def _get_validation_data():
    """Run all three solutions, return dict (sim_* is pyRAM, env_* is MARLIN)."""
    print(f"  Loading {LABEL_RAM} reference ...")
    ref_ranges, ref_pl = _load_ram_reference()
    print(f"  Running {LABEL_PYRAM} directly on the case ...")
    sim_ranges, sim_pl = _run_pyram_direct()
    print(f"  Running {LABEL_MARLIN} (through MARLIN's OceanSlice and PyRAMModel) ...")
    env_ranges, env_pl = _run_marlin_env()

    sim_err, sim_max, sim_rms, sim_mean = _compute_errors(ref_pl, sim_pl, ref_ranges, sim_ranges)
    env_err, env_max, env_rms, env_mean = _compute_errors(ref_pl, env_pl, ref_ranges, env_ranges)

    print(f"  {LABEL_PYRAM:7s} max={sim_max:.2e}  RMS={sim_rms:.2e}  mean={sim_mean:.2e} dB")
    print(f"  {LABEL_MARLIN:7s} max={env_max:.2e}  RMS={env_rms:.2e}  mean={env_mean:.2e} dB")

    return dict(
        ref_ranges=ref_ranges,
        ref_pl=ref_pl,
        sim_ranges=sim_ranges,
        sim_pl=sim_pl,
        env_ranges=env_ranges,
        env_pl=env_pl,
        sim_err=sim_err,
        env_err=env_err,
        sim_max=sim_max,
        sim_rms=sim_rms,
        sim_mean=sim_mean,
        env_max=env_max,
        env_rms=env_rms,
        env_mean=env_mean,
    )


def plot_pl_comparison(v: dict) -> plt.Figure:
    """Panel (a): propagation loss against range at the receiver depth."""
    apply_style()
    fig, ax = plt.subplots(figsize=(PANEL_W, PANEL_H))
    # The article shows the reference and the MARLIN run only: the direct pyRAM
    # run is pyRAM's own check, kept in data.npz and the statistics panels.
    # The curves coincide to within the line width, so the markers are
    # interleaved along the range axis (every 12th point, offset by 4) rather
    # than stacked at the same points. The triangle is reserved for the
    # platform-start marker elsewhere in the paper, so the series markers
    # here are circle, square and diamond.
    ax.plot(
        v["ref_ranges"] / 1000,
        v["ref_pl"],
        "-o",
        color=COLOR_RAM,
        lw=1.2,
        ms=3.2,
        markevery=(0, 12),
        label=LABEL_RAM,
    )
    ax.plot(
        v["env_ranges"] / 1000,
        v["env_pl"],
        "-D",
        color=COLOR_MARLIN,
        lw=0.8,
        ms=2.6,
        markevery=(6, 12),
        label=LABEL_MARLIN,
    )
    ax.set_xlabel("Range (km)")
    ax.set_ylabel("Propagation loss (dB re 1 m)")
    ax.set_xlim(0, 50)
    # A 10 dB tick step: the automatic locator drops to 20 dB on a 2 in panel.
    ax.yaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.invert_yaxis()
    # With the y-axis inverted the curve runs from upper left to lower right;
    # the upper-right corner is the only one it does not pass through.
    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.9,
        borderpad=0.3,
        handlelength=1.6,
        handletextpad=0.4,
    )
    fig.subplots_adjust(**_MARGINS)
    return fig


def plot_log_error(v: dict) -> plt.Figure:
    """Panel (b): |error| of the MARLIN solution against RAM."""
    apply_style()
    fig, ax = plt.subplots(figsize=(PANEL_W, PANEL_H))
    r_km = v["ref_ranges"] / 1000
    ax.semilogy(
        r_km, np.clip(v["env_err"], 1e-15, None), color=COLOR_MARLIN, lw=1.0, label=LABEL_MARLIN
    )
    ax.axhline(1.0, color="grey", ls="--", lw=0.6, label="1 dB")
    ax.axhline(0.1, color="grey", ls=":", lw=0.6, label="0.1 dB")
    ax.set_xlabel("Range (km)")
    ax.set_ylabel("|MARLIN $-$ RAM reference| (dB)")
    ax.set_xlim(0, 50)
    # Headroom above the 1 dB rule for the one-row legend.
    ax.set_ylim(top=1e2)
    ax.legend(
        loc="upper left",
        ncol=3,
        frameon=True,
        framealpha=0.95,
        borderpad=0.3,
        handlelength=1.6,
        handletextpad=0.4,
        columnspacing=1.0,
    )
    fig.subplots_adjust(**_MARGINS)
    return fig


def _shared_error_xlim(v: dict) -> tuple[float, float]:
    """Common x-axis limits for the two error-bar panels.

    Spans the union of nonzero pyRAM and MARLIN error magnitudes so the two
    panels can be compared at a glance on the same log axis.
    """
    nonzero = [
        x
        for x in (
            v["sim_max"],
            v["sim_rms"],
            v["sim_mean"],
            v["env_max"],
            v["env_rms"],
            v["env_mean"],
        )
        if x > 0
    ]
    if not nonzero:
        return (1e-8, 1e-1)
    return (min(nonzero) * 0.3, max(nonzero) * 5)


def plot_sim_error_bars(v: dict) -> plt.Figure:
    """pyRAM error statistics (max, RMS, mean); not an article panel."""
    apply_style()
    fig, ax = plt.subplots(figsize=(PANEL_W, PANEL_H))
    metrics = ["Max |error|", "RMS error", "Mean |error|"]
    vals = [v["sim_max"], v["sim_rms"], v["sim_mean"]]
    ax.barh(metrics, vals, color=COLOR_PYRAM, edgecolor="black", linewidth=0.5, height=0.5)
    ax.set_xscale("log")
    ax.set_xlim(*_shared_error_xlim(v))
    ax.set_xlabel(f"{LABEL_PYRAM} error (dB)")
    fig.subplots_adjust(left=0.24, right=0.985, bottom=0.17, top=0.975)
    return fig


def plot_env_error_bars(v: dict) -> plt.Figure:
    """MARLIN error statistics (max, RMS, mean); not an article panel."""
    apply_style()
    fig, ax = plt.subplots(figsize=(PANEL_W, PANEL_H))
    metrics = ["Max |error|", "RMS error", "Mean |error|"]
    vals = [v["env_max"], v["env_rms"], v["env_mean"]]
    ax.barh(metrics, vals, color=COLOR_MARLIN, edgecolor="black", linewidth=0.5, height=0.5)
    ax.set_xscale("log")
    ax.set_xlim(*_shared_error_xlim(v))
    ax.set_xlabel(f"{LABEL_MARLIN} error (dB)")
    fig.subplots_adjust(left=0.24, right=0.985, bottom=0.17, top=0.975)
    return fig


def cache_data_to_npz(npz_path: Path) -> dict:
    """Run the three solutions and write the curves and error statistics to NPZ.

    The file lets the figure be redrawn elsewhere without pyRAM. Key names:
    ``ref_*`` for RAM, ``sim_*`` for pyRAM and ``env_*`` for MARLIN.
    """
    v = _get_validation_data()
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        npz_path,
        ref_ranges=v["ref_ranges"],
        ref_pl=v["ref_pl"],
        sim_ranges=v["sim_ranges"],
        sim_pl=v["sim_pl"],
        env_ranges=v["env_ranges"],
        env_pl=v["env_pl"],
        sim_err=v["sim_err"],
        env_err=v["env_err"],
        sim_max=v["sim_max"],
        sim_rms=v["sim_rms"],
        sim_mean=v["sim_mean"],
        env_max=v["env_max"],
        env_rms=v["env_rms"],
        env_mean=v["env_mean"],
    )
    print(f"  Cached -> {npz_path}")
    return v


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-acoustic-validation",
        description=__doc__.split("\n\n")[0],
    ).parse_args(argv)
    v = cache_data_to_npz(paths.output_dir(GROUP) / "data.npz")

    panels = [
        ("pl_comparison", plot_pl_comparison),
        ("log_error", plot_log_error),
        ("sim_error_bars", plot_sim_error_bars),
        ("env_error_bars", plot_env_error_bars),
    ]

    for name, fn in panels:
        print(f"  Generating {name} ...")
        fig = fn(v)
        save_panel(fig, GROUP, name)
        plt.close(fig)

    print("Done - 4 panels + cached NPZ.")


if __name__ == "__main__":
    main()
