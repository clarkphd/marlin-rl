"""The ASA benchmark wedge through MARLIN's configuration path, against
coupled-mode reference solutions.

The Acoustical Society of America benchmark wedge (Jensen and Ferla 1990,
problem III): 25 Hz, isovelocity water at 1500 m/s, the seabed sloping from
200 m at the source to zero at 4 km (2.86 deg), sediment 1700 m/s, 1.5 g/cc,
0.5 dB per wavelength, source at 100 m, receivers at 30 and 150 m.

MARLIN side: the wedge is a JSON configuration
(``verification/configs/asa_wedge.json``: an idealised ocean with a sloping
seabed, a constant profile and a uniform sediment) loaded by the ordinary
loader; the environment is built from it and the loss is read from the
environment's own slice extraction and propagation call, the path a training
step takes. Three numerical settings, each its own JSON file written next to
the base configuration, are compared: the environment's defaults (depth step
lambda/8, range step 2 lambda, 20 wavelengths of absorbing layer), the
settings of the nine-site comparison (lambda/32, 2 lambda, 80) and a fine
range step (lambda/32, lambda/10, 80).

References, read from the directory of reference-code builds
(``MARLIN_PAPER_A_REFERENCE_CODES``, default ``experiments/paper_a/tools``;
the codes are distributed by the Ocean Acoustics Library and are not part of
this repository):

  COUPLE07 (Evans)      stepwise coupled modes, single-scatter approximation,
                        45 modes, 200 steps: the benchmark reference (its test
                        case 2), indistinguishable from the two-way solution.
                        Required: ``couple/run_test2/COUPLE.TL``;
  KRAKENC + FIELD       coupled modes of the Acoustics Toolbox (Porter), 51
                        profiles, option 'RC'. Optional:
                        ``at/at/tests/wedge/wedge.shd``;
  RAM (Collins, Fortran) the split-step Pade parabolic equation at dr = 5 m,
                        dz = 1 m from the toolbox's wedge input
                        (tests/wedge/ram.in) with eight Pade terms (the
                        distributed input has one, which is 1.4 dB from COUPLE
                        in the mean and 18 dB at a null). Optional:
                        ``ram_wedge/np8/tl.line``.

Feeds the supplement's figure of the wedge benchmark and the agreement quoted
with it. Writes, in the output group ``verification``, ``wedge.json`` and
``wedge.pdf/.png``.

Light: three parabolic-equation solutions over 4 km, a few seconds.
``--figure-only`` redraws from ``wedge.json`` without the reference codes.

    python -m experiments.paper_a run verify-pe-wedge [--figure-only]
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from ..style import TEXT_WIDTH_IN, apply_style, save_panel

GROUP = "verification"
_CONFIGS = paths.PACKAGE / "verification" / "configs"
_COUPLE_TL = paths.REFERENCE_CODES / "couple" / "run_test2" / "COUPLE.TL"
# The toolbox input with np = 8 (its np = 1 gives 1.4 dB mean).
_RAM_LINE = paths.REFERENCE_CODES / "ram_wedge" / "np8" / "tl.line"
_FIELD_SHD = paths.REFERENCE_CODES / "at" / "at" / "tests" / "wedge" / "wedge.shd"
_COUPLE_HINT = (
    "Build COUPLE07 (R. B. Evans; distributed by the Ocean Acoustics Library, OALIB) and run it on its "
    "test case 2, the ASA benchmark wedge with 45 modes and 200 steps (the input COUPLE.DAT is listed in "
    "COUPLE07.txt of the distribution); put the output COUPLE.TL at "
    "<reference codes>/couple/run_test2/COUPLE.TL, where <reference codes> is experiments/paper_a/tools "
    "or the directory MARLIN_PAPER_A_REFERENCE_CODES names. Two further references are drawn when present: "
    "<reference codes>/at/at/tests/wedge/wedge.shd, written by KRAKENC and FIELD of the Acoustics Toolbox "
    "in its tests/wedge directory (wedge.env, wedge.flp), and <reference codes>/ram_wedge/np8/tl.line, "
    "written by Collins's Fortran RAM on the toolbox's tests/wedge/ram.in with the number of Pade terms "
    "(np) set to 8."
)

F_HZ, Z_SRC, Z_RCV = 25.0, 100.0, (30.0, 150.0)
R_END = 3900.0  # the configured seabed floors at 10 m from 3.8 km
R_CMP = (200.0, 3800.0)  # comparison window (m)
VARIANTS = {
    "environment default": {"dz_coeff": 0.125, "dr_coeff": 2.0, "lyrw": None},
    "comparison settings": {"dz_coeff": 1 / 32, "dr_coeff": 2.0, "lyrw": 80},
    "fine range step": {"dz_coeff": 1 / 32, "dr_coeff": 0.1, "lyrw": 80},
}


# ── references ───────────────────────────────────────────────────────────


def _read_couple_tl(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """COUPLE.TL: title, 'date freq zs nr nd', receiver depths, then range (km) and TL per depth."""
    lines = path.read_text().splitlines()
    hdr = lines[1]
    freq, zs = float(hdr[10:23]), float(hdr[23:36])
    nd = int(hdr[41:46])
    zr = np.array([float(lines[2][13 * i : 13 * (i + 1)]) for i in range(nd)])
    rows = []
    for ln in lines[3:]:
        if not ln.strip():
            continue
        vals = [float(ln[13 * i : 13 * (i + 1)]) for i in range(nd + 1)]
        rows.append(vals)
    a = np.array(rows)
    assert abs(freq - F_HZ) < 1e-6 and abs(zs - Z_SRC) < 1e-6, (freq, zs)
    return a[:, 0] * 1000.0, zr, a[:, 1:]


def _read_ram_line(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Range (m) and loss (dB) of RAM's tl.line."""
    a = np.loadtxt(path)
    return a[:, 0], a[:, 1]


def _read_shd(path: Path) -> dict:
    """Port of the Acoustics Toolbox read_shd_bin.m (rectilinear, one source)."""
    b = path.read_bytes()
    recl = struct.unpack("<i", b[:4])[0]
    rl = 4 * recl
    title = b[4:84].decode("latin-1").strip()
    plottype = b[rl : rl + 10].decode("latin-1")
    nfreq, ntheta, nsx, nsy, nsd, nrd, nrr = struct.unpack("<7i", b[2 * rl : 2 * rl + 28])
    freq = np.frombuffer(b[3 * rl : 3 * rl + 8 * nfreq], dtype="<f8")
    sd = np.frombuffer(b[7 * rl : 7 * rl + 4 * nsd], dtype="<f4")
    rd = np.frombuffer(b[8 * rl : 8 * rl + 4 * nrd], dtype="<f4")
    rr = np.frombuffer(b[9 * rl : 9 * rl + 4 * nrr], dtype="<f4")
    p = np.zeros((nrd, nrr), dtype=complex)
    for ird in range(nrd):
        rec = 10 + ird  # itheta = isd = ifreq = 1
        raw = np.frombuffer(b[rec * rl : rec * rl + 8 * nrr], dtype="<f4")
        p[ird] = raw[0::2] + 1j * raw[1::2]
    return {
        "title": title,
        "plottype": plottype,
        "freq": freq,
        "sd": sd,
        "rd": rd,
        "rr": rr,
        "p": p,
    }


# ── MARLIN through its configuration ─────────────────────────────────────


def _marlin_wedge(cfg_path: Path) -> dict:
    """Build the environment from a JSON configuration and read the loss the
    way a training step does: the ocean's slice from the source to the
    platform line, solved by the configured propagation model."""
    import logging

    logging.disable(logging.WARNING)
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    cfg = load_config(json.loads(cfg_path.read_text()))
    env = MarlinEnv(cfg)
    src = cfg.source.position_m
    f = float(cfg.source.frequency_hz)
    sl = env.ocean.get_slice(
        (src[0], src[1]),
        (src[0] + R_END, src[1]),
        resolution=cfg.propagation.slice_resolution_m,
        source_depth=src[2],
        receiver_depth=Z_RCV[0],
    )
    res = env.propagation.run(sl, f, src[2], Z_RCV[0])
    assert res.model_name == "pyram", res.model_name
    pl = np.asarray(res.pl_grid)  # (Nr, Nz)
    r, z = np.asarray(res.ranges), np.asarray(res.depths)
    out = {
        "config": str(cfg_path.relative_to(paths.REPO)),
        "runtime_s": float(res.runtime_s),
        "ranges_m": r.tolist(),
        "dz_m": float(z[1] - z[0]),
        "dr_m": float(r[1] - r[0]),
        "n_rows": int(z.size),
    }
    for zr in Z_RCV:
        j = int(np.argmin(np.abs(z - zr)))
        out[f"tl_{zr:.0f}"] = pl[:, j].tolist()
    env.close()
    return out


def _write_variants() -> dict[str, Path]:
    """Write one configuration per numerical setting next to the base configuration."""
    base = json.loads((_CONFIGS / "asa_wedge.json").read_text())
    written = {}
    for name, over in VARIANTS.items():
        cfg = json.loads(json.dumps(base))
        py = cfg["propagation"].setdefault("pyram", {})
        for k, v in over.items():
            if v is None:
                py.pop(k, None)
            else:
                py[k] = v
        p = _CONFIGS / f"asa_wedge_{name.replace(' ', '_')}.json"
        p.write_text(json.dumps(cfg, indent=2) + "\n")
        written[name] = p
    return written


# ── comparison ───────────────────────────────────────────────────────────


def _metrics(r_ref: np.ndarray, tl_ref: np.ndarray, r: np.ndarray, tl: np.ndarray) -> dict:
    m = (r_ref >= R_CMP[0]) & (r_ref <= R_CMP[1])
    x = np.interp(r_ref[m], r, tl)
    d = np.abs(x - tl_ref[m])
    return {
        "mean_abs_db": float(d.mean()),
        "p90_abs_db": float(np.percentile(d, 90)),
        "max_abs_db": float(d.max()),
        "n": int(m.sum()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run verify-pe-wedge",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument("--figure-only", action="store_true", help="redraw from wedge.json")
    args = ap.parse_args(argv)
    out_dir = paths.output_dir(GROUP)
    if args.figure_only:
        _figure(json.loads((out_dir / "wedge.json").read_text()))
        return
    r_c, zr_c, tl_c = _read_couple_tl(paths.require(_COUPLE_TL, _COUPLE_HINT))
    res = {
        "reference": "COUPLE07 test case 2 (single scatter approximation, 45 modes, 200 steps)",
        "couple": {"ranges_m": r_c.tolist(), "depths_m": zr_c.tolist(), "tl": tl_c.T.tolist()},
        "others": {},
        "marlin": {},
    }
    if _RAM_LINE.exists():
        r_r, tl_r = _read_ram_line(_RAM_LINE)
        res["others"]["RAM (Collins, Fortran), 8 Pade terms, dr 5 m, dz 1 m"] = {
            "ranges_m": r_r.tolist(),
            "tl_30": tl_r.tolist(),
            "vs_couple_30": _metrics(r_c, tl_c[:, 0], r_r, tl_r),
        }
    if _FIELD_SHD.exists():
        s = _read_shd(_FIELD_SHD)
        rr = np.asarray(s["rr"], dtype=float)
        rec = {"ranges_m": rr.tolist()}
        for k, zr in enumerate(Z_RCV):
            j = int(np.argmin(np.abs(np.asarray(s["rd"]) - zr)))
            tl = -20.0 * np.log10(np.maximum(np.abs(s["p"][j]), 1e-30))
            rec[f"tl_{zr:.0f}"] = tl.tolist()
            rec[f"vs_couple_{zr:.0f}"] = _metrics(r_c, tl_c[:, k], rr, tl)
        res["others"]["KRAKENC + FIELD, coupled modes"] = rec
    for name, path in _write_variants().items():
        rec = _marlin_wedge(path)
        r = np.asarray(rec["ranges_m"])
        for k, zr in enumerate(Z_RCV):
            rec[f"vs_couple_{zr:.0f}"] = _metrics(
                r_c, tl_c[:, k], r, np.asarray(rec[f"tl_{zr:.0f}"])
            )
        res["marlin"][name] = rec
        print(
            f"  MARLIN {name:22s} (dz {rec['dz_m']:.2f} m, dr {rec['dr_m']:.0f} m, {rec['runtime_s']:.1f} s): "
            + "; ".join(
                f"{zr:.0f} m: mean {rec[f'vs_couple_{zr:.0f}']['mean_abs_db']:.2f} p90 {rec[f'vs_couple_{zr:.0f}']['p90_abs_db']:.2f} max {rec[f'vs_couple_{zr:.0f}']['max_abs_db']:.2f} dB"
                for zr in Z_RCV
            ),
            flush=True,
        )
    for name, rec in res["others"].items():
        print(
            f"  {name}: "
            + "; ".join(
                f"{k[10:]} m: mean {v['mean_abs_db']:.2f} p90 {v['p90_abs_db']:.2f} max {v['max_abs_db']:.2f} dB"
                for k, v in rec.items()
                if k.startswith("vs_couple")
            )
        )
    (out_dir / "wedge.json").write_text(json.dumps(res, indent=1))
    _figure(res)


def _figure(res: dict) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.3))
    r_c = np.asarray(res["couple"]["ranges_m"]) / 1000.0
    cols = {
        "environment default": "#1f77b4",
        "comparison settings": "#d62728",
        "fine range step": "#2ca02c",
    }
    for k, (ax, zr) in enumerate(zip(axes, Z_RCV, strict=True)):
        ax.plot(
            r_c,
            res["couple"]["tl"][k],
            color="black",
            lw=1.0,
            label="COUPLE07, coupled modes (reference)",
        )
        for name, rec in res["others"].items():
            key = f"tl_{zr:.0f}"
            if key in rec:
                ax.plot(
                    np.asarray(rec["ranges_m"]) / 1000.0,
                    rec[key],
                    color="0.55",
                    lw=0.7,
                    ls="--" if "KRAKEN" in name else ":",
                    label="KRAKEN, coupled modes"
                    if "KRAKEN" in name
                    else "RAM (Collins), 8 Pad\u00e9 terms",
                )
        for name, rec in res["marlin"].items():
            ax.plot(
                np.asarray(rec["ranges_m"]) / 1000.0,
                rec[f"tl_{zr:.0f}"],
                color=cols[name],
                lw=0.8,
                ls="--" if name == "environment default" else "-",
                label=f"MARLIN, {name}",
            )
        ax.set_xlim(0, 4)
        ax.set_ylim(90, 30)
        ax.set_xlabel("Range (km)", fontsize=8)
        ax.set_ylabel("Propagation loss (dB re 1 m)", fontsize=8)
        ax.set_title(f"Receiver at {zr:.0f} m", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(lw=0.3, alpha=0.4)
    axes[1].legend(fontsize=6, loc="lower left", frameon=False)
    fig.tight_layout()
    save_panel(fig, GROUP, "wedge")
    plt.close(fig)


if __name__ == "__main__":
    main()
