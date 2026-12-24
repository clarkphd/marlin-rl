"""Supplement: does a shelf break make the Range-independent setting worse?

The longest sampled slice of the north-west Australia box (seabed from 0 to
1254 m across a shelf break) at 20 Hz, solved in the Range-dependent and
Range-independent settings over (top) the sediment the database assigns the
box and (bottom) medium sand everywhere, beside the Spherical field. Same
40-120 dB scale as the section figures. Prints, for each solve, the contact
range and the loss at 50 and 100 km on the receiver line.

Reads the stored database-sediment solves of the fidelity-sites step
(``fidelity_sites/<slug>.npz``, ``<slug>_slices.npz``), the global GEBCO grid
and the CMEMS profiles, and solves the medium-sand pair here (depth step of
1/32 wavelength, 80-wavelength absorbing layer). Writes
``fidelity/app_fidelity_shelf_test_<site>`` (.pdf and .png).

Heavy: two parabolic-equation solutions over the site's longest slice, after
building the site's ocean model.

    python -m experiments.paper_a run fig-fidelity-shelf-test [--site nw_australia] [--freq 20] [--sediment "Medium Sand"]
"""

from __future__ import annotations

import argparse
import dataclasses

import matplotlib.pyplot as plt
import numpy as np

from ..fidelity import site_statistics as fs
from ..sites import SITES
from ..style import PL_CMAP, PL_VMAX, PL_VMIN, TEXT_WIDTH_IN, apply_style, save_panel

GROUP = "fidelity"


def _mesh(ax, r_m, z_m, pl, zf):
    """One propagation-loss section on the shared scale; ``zf`` is the depth unit in metres."""
    return ax.pcolormesh(
        np.asarray(r_m) / 1000.0,
        np.asarray(z_m) / zf,
        np.asarray(pl).T,
        cmap=PL_CMAP,
        vmin=PL_VMIN,
        vmax=PL_VMAX,
        shading="nearest",
        rasterized=True,
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-fidelity-shelf-test",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument("--site", default="nw_australia", help="site slug (default: %(default)s)")
    ap.add_argument(
        "--freq",
        type=float,
        default=20.0,
        help="frequency in Hz; 10 or 20, the frequencies of the stored slices (default: %(default)s)",
    )
    ap.add_argument(
        "--sediment",
        default="Medium Sand",
        help="sediment class of the second row, by name (default: %(default)s)",
    )
    args = ap.parse_args(argv)
    from marlin.acoustics.pyram import PyRAMModel
    from marlin.ocean.sediment import _SEDIMENT_TABLE

    name, lat, lon = next((n, la, lo) for n, s, la, lo, _ in SITES if s == args.site)
    sand = next(s for s in _SEDIMENT_TABLE if args.sediment.lower() in s.name.lower())
    d = np.load(fs.OUT / f"{args.site}_slices.npz")
    ftag = f"f{args.freq:.0f}"
    z_share = float(d["z_share"])
    g = np.load(fs.OUT / f"{args.site}.npz")
    i0 = int(d["order"][0])
    sx, sy, px, py = (float(g[k][i0]) for k in ("sx", "sy", "px", "py"))
    print(
        f"{name}: longest slice {g['r'][i0] / 1e3:.0f} km, source and receiver at {z_share:.0f} m, {args.freq:g} Hz",
        flush=True,
    )

    # database sediment: stored solves
    db = {
        "rd": (d[f"s0_{ftag}_r_m"], d[f"s0_{ftag}_z_m"], d[f"s0_{ftag}_pl"]),
        "ri": (d[f"ri_{ftag}_r_m"], d[f"ri_{ftag}_z_m"], d[f"ri_{ftag}_pl"]),
    }
    bathy_r, bathy = np.asarray(d["s0_ranges_m"]), np.asarray(d["s0_bathy_m"])
    d_flat = float(d["d_flat"])

    # medium sand everywhere: solve the same slice and its reduced medium
    d_max, _ = fs.box_depths(lat, lon)
    ocean = fs.build_ocean(lat, lon, d_max)
    # the class the database gives most of the box, for the row label
    b0 = np.asarray(ocean._bathy_2d)
    ssr0 = np.asarray(ocean._ssr)[b0 > 0]
    vals, counts = np.unique(np.round(ssr0, 4), return_counts=True)
    ssr_mode = float(vals[np.argmax(counts)])
    modal = min(_SEDIMENT_TABLE, key=lambda t: abs(t.ssr - ssr_mode))
    db_label = f"{modal.name.split(',')[0].lower()} as the database gives most of the box (ssr {modal.ssr:.2f})"
    for k, v in (
        ("_density", sand.density),
        ("_ssr", sand.ssr),
        ("_attenuation", sand.attenuation),
    ):
        setattr(ocean, k, np.full_like(getattr(ocean, k), v))
    ocean._build_interpolators()
    fs.set_site(ocean, PyRAMModel(lyrw=fs.LYRW, dz_coeff=fs.DZ_STAT))
    sl = ocean.get_slice(
        (sx, sy), (px, py), resolution=fs.SLICE_RES_M, source_depth=z_share, receiver_depth=z_share
    )
    res_rd = fs.PYRAM.run(sl, args.freq, z_share, z_share)
    sl_ri = fs.REDUCER._range_independent_slice(dataclasses.replace(sl))
    res_ri = fs.PYRAM.run(sl_ri, args.freq, z_share, z_share)
    assert res_rd.model_name == "pyram" and res_ri.model_name == "pyram"
    print(f"  sand solves done: {res_rd.runtime_s:.0f} s and {res_ri.runtime_s:.0f} s", flush=True)
    sand_f = {
        "rd": (res_rd.ranges, res_rd.depths, res_rd.pl_grid),
        "ri": (res_ri.ranges, res_ri.depths, res_ri.pl_grid),
    }

    # spherical field on the Range-dependent grid of the stored solve
    r_s, z_s = np.asarray(db["rd"][0]), np.asarray(db["rd"][1])
    rr, zz = np.meshgrid(r_s, z_s, indexing="ij")
    sph = 20.0 * np.log10(np.maximum(np.hypot(rr, zz - z_share), 1.0))

    apply_style()
    zf = 1.0
    fig, axes = plt.subplots(
        2, 3, figsize=(TEXT_WIDTH_IN, 0.54 * TEXT_WIDTH_IN), sharex=True, sharey=True
    )
    rows = ((db_label, db), (f"medium sand everywhere (ssr {sand.ssr:.2f})", sand_f))
    cols = ("Spherical", "Range-independent", "Range-dependent")
    im = None
    for i, (row_label, fld) in enumerate(rows):
        for j, col in enumerate(cols):
            ax = axes[i, j]
            if j == 0:
                im = _mesh(ax, r_s, z_s, sph, zf)
                ax.axhline(d_flat / zf, color="k", lw=0.6, ls="--")
            elif j == 1:
                im = _mesh(ax, *fld["ri"], zf)
                ax.axhline(d_flat / zf, color="k", lw=0.6, ls="--")
            else:
                im = _mesh(ax, *fld["rd"], zf)
                ax.plot(bathy_r / 1000.0, bathy / zf, color="k", lw=0.7)
            ax.set_title(f"{col}\n{row_label}" if j == 1 else col, fontsize=8, pad=3)
            ax.set_ylim(max(float(bathy.max()), d_flat) * 1.05 / zf, 0)
            ax.set_xlim(0, float(bathy_r[-1]) / 1000.0)
            ax.tick_params(labelsize=7)
    for ax in axes[1]:
        ax.set_xlabel("Range (km)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Depth (m)", fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.9, top=0.86, bottom=0.1, wspace=0.12, hspace=0.45)
    cax = fig.add_axes([0.915, 0.12, 0.015, 0.78])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.set_label("Propagation loss (dB re 1 m)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.text(
        0.485,
        0.975,
        f"{name}, longest sampled slice ({float(bathy_r[-1]) / 1000:.0f} km), {args.freq:g} Hz, source at {z_share:.0f} m; dashed: the flat seabed of the Range-independent medium",
        ha="center",
        va="top",
        fontsize=8,
    )
    save_panel(fig, GROUP, f"app_fidelity_shelf_test_{args.site}")
    plt.close(fig)
    # receiver-line numbers for the text
    for row_label, fld in rows:
        for key, lab in (("ri", "Range-independent"), ("rd", "Range-dependent")):
            r, z, pl = (np.asarray(x) for x in fld[key])
            jz = int(np.argmin(np.abs(z - z_share)))
            line = pl[:, jz]
            ok = np.where(line <= fs.DETECT_PL_DB)[0]
            print(
                f"  {row_label:45s} {lab:18s}: contact to {r[ok[-1]] / 1e3 if len(ok) else 0:.1f} km, loss at 50 km {np.interp(50e3, r, line):.0f} dB, at 100 km {np.interp(100e3, r, line):.0f} dB"
            )


if __name__ == "__main__":
    main()
