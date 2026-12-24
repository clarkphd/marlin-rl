"""Supplement: what the uniform sediment half space does at the three shallow
sites of the fidelity comparison.

The longest sampled slice of each box at 15 Hz, solved in the Range-dependent
setting over the seabed the comparison uses (the surficial sediment class of
the database as a uniform fluid half space, top row) and over the same classes
with Hamilton's terrigenous sound-speed gradient of 1.3 1/s over the first
kilometre of sediment (bottom row; the environment's
``ocean.sediment.gradient`` option, off in every other result of the paper).
Depth step of 1/32 wavelength and 80-wavelength absorbing layer, as in the
comparison. Prints the contact range on the receiver line for the
Range-dependent and Range-independent solves of both seabeds.

Reads the stored geometries and slices of the fidelity-sites step
(``fidelity_sites/<slug>.npz``, ``<slug>_slices.npz``), the global GEBCO grid
and the CMEMS profiles. Writes ``fidelity/app_fidelity_gradient_test`` (.pdf
and .png) and ``fidelity_sites/gradient_test.json``.

Heavy: four parabolic-equation solutions over a long slice per site, after
building each site's ocean model twice.

    python -m experiments.paper_a run fig-fidelity-gradient-test [--freq 15] [--sites slug ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import json

import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from ..fidelity import site_statistics as fs
from ..sites import DATE, SITES, gebco_global
from ..style import PL_CMAP, PL_VMAX, PL_VMIN, TEXT_WIDTH_IN, apply_style, save_panel

GROUP = "fidelity"
_PRESET = "terrigenous"


def _build(lat: float, lon: float, d_max: float, gradient: str | None):
    """The site's ocean model as the comparison builds it, with the sediment
    sound-speed gradient preset ``gradient`` when one is given."""
    from marlin.config.schema import OceanConfig
    from marlin.ocean.real import RealOcean

    sed = {"type": "database"}
    if gradient:
        sed["gradient"] = {"preset": gradient}
    cfg = {
        "type": "real",
        "region": fs.region(lat, lon),
        "time": dict(DATE),
        "gebco_path": gebco_global(),
        "bathymetry": {"type": "gebco"},
        "sediment": sed,
        "resolution": {"horizontal_m": fs.OCEAN_RES_M, "vertical_m": 10.0},
        "max_depth_m": float(d_max + 500.0) if d_max < fs.DEEP_SITE_M else None,
        "ssp_mismatch": {"enabled": False},
    }
    return RealOcean(OceanConfig.model_validate(cfg))


def _contact_km(r, z, pl, z_rcv: float) -> float:
    """Farthest range (km) at which the loss at depth ``z_rcv`` is within the contact budget."""
    r, z, pl = (np.asarray(x) for x in (r, z, pl))
    line = pl[:, int(np.argmin(np.abs(z - z_rcv)))]
    ok = np.flatnonzero(line <= fs.DETECT_PL_DB)
    return float(r[ok[-1]] / 1e3) if len(ok) else 0.0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-fidelity-gradient-test",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument(
        "--freq", type=float, default=15.0, help="frequency in Hz (default: %(default)s)"
    )
    ap.add_argument(
        "--sites",
        nargs="*",
        default=["north_sea", "yellow_sea", "persian_gulf"],
        help="site slugs, one column each (default: the three shallow sites)",
    )
    args = ap.parse_args(argv)
    from marlin.acoustics.pyram import PyRAMModel
    from marlin.constants import SEDIMENT_GRADIENT_PRESETS

    g_value = float(SEDIMENT_GRADIENT_PRESETS[_PRESET].value)
    apply_style()
    fig, axes = plt.subplots(
        2,
        len(args.sites),
        figsize=(TEXT_WIDTH_IN, 0.42 * TEXT_WIDTH_IN),
        sharex="col",
        sharey="col",
    )
    axes = np.atleast_2d(axes)
    summary = {}
    im = None
    for j, slug in enumerate(args.sites):
        name, lat, lon = next((n, la, lo) for n, s, la, lo, _ in SITES if s == slug)
        d = np.load(fs.OUT / f"{slug}_slices.npz", allow_pickle=True)
        g = np.load(fs.OUT / f"{slug}.npz")
        z_share = float(d["z_share"])
        i0 = int(d["order"][0])
        sx, sy, px, py = (float(g[k][i0]) for k in ("sx", "sy", "px", "py"))
        d_max, _ = fs.box_depths(lat, lon)
        print(
            f"{name}: longest slice {g['r'][i0] / 1e3:.0f} km, source and receiver at {z_share:.0f} m, {args.freq:g} Hz",
            flush=True,
        )
        summary[slug] = {
            "name": name,
            "slice_km": float(g["r"][i0] / 1e3),
            "depth_m": z_share,
            "freq_hz": args.freq,
        }
        for i, (label, preset) in enumerate(
            (("uniform half space", None), (f"with a {g_value:g} 1/s gradient", _PRESET))
        ):
            ocean = _build(lat, lon, d_max, preset)
            fs.set_site(ocean, PyRAMModel(lyrw=fs.LYRW, dz_coeff=fs.DZ_STAT))
            sl = ocean.get_slice(
                (sx, sy),
                (px, py),
                resolution=fs.SLICE_RES_M,
                source_depth=z_share,
                receiver_depth=z_share,
            )
            res_rd = fs.PYRAM.run(sl, args.freq, z_share, z_share)
            sl_ri = fs.REDUCER._range_independent_slice(dataclasses.replace(sl))
            res_ri = fs.PYRAM.run(sl_ri, args.freq, z_share, z_share)
            assert res_rd.model_name == "pyram" and res_ri.model_name == "pyram"
            c_rd = _contact_km(res_rd.ranges, res_rd.depths, res_rd.pl_grid, z_share)
            c_ri = _contact_km(res_ri.ranges, res_ri.depths, res_ri.pl_grid, z_share)
            key = "gradient" if preset else "half_space"
            summary[slug][key] = {"contact_rd_km": c_rd, "contact_ri_km": c_ri}
            print(
                f"  {label:26s} Range-dependent contact {c_rd:6.1f} km, Range-independent {c_ri:6.1f} km",
                flush=True,
            )
            ax = axes[i, j]
            im = ax.pcolormesh(
                np.asarray(res_rd.ranges) / 1e3,
                np.asarray(res_rd.depths),
                np.asarray(res_rd.pl_grid).T,
                cmap=PL_CMAP,
                vmin=PL_VMIN,
                vmax=PL_VMAX,
                shading="nearest",
                rasterized=True,
            )
            ax.plot(np.asarray(sl.ranges) / 1e3, np.asarray(sl.bathymetry), color="k", lw=0.7)
            ax.set_ylim(float(np.max(sl.bathymetry)) * 1.08, 0)
            ax.set_xlim(0, float(sl.ranges[-1]) / 1e3)
            short = "half space" if preset is None else f"gradient {g_value:g} 1/s"
            ax.set_title(
                f"{name}\n{short}, contact to {c_rd:.1f} km"
                if i == 0
                else f"{short}, contact to {c_rd:.1f} km",
                fontsize=8,
                pad=3,
            )
            ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Range (km)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Depth (m)", fontsize=8)
    fig.subplots_adjust(left=0.06, right=0.91, top=0.88, bottom=0.12, wspace=0.18, hspace=0.42)
    cax = fig.add_axes([0.925, 0.14, 0.012, 0.74])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.set_label("Propagation loss (dB re 1 m)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    save_panel(fig, GROUP, "app_fidelity_gradient_test")
    plt.close(fig)
    (paths.output_dir(fs.GROUP) / "gradient_test.json").write_text(json.dumps(summary, indent=1))
    print("  wrote gradient_test.json")


if __name__ == "__main__":
    main()
