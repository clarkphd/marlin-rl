"""Checks on the nine-site fidelity comparison (Fig. 7 of the paper).

1. Regime: at each site and frequency, the fraction of geometries whose
   Range-dependent loss is below 150 dB (sound reaching the platform at all),
   and the Range-independent and seabed differences over those geometries only.
2. Yellow Sea: the gravel fraction along each slice against the
   Range-independent minus Range-dependent difference.
3. Shallow and shelf sites over sand: the comparison repeated with the sediment replaced
   by medium sand everywhere (a fast bottom that traps modes), so that the
   seabed's range dependence can act on a propagating field.

Checks 1 and 2 are printed; check 3 feeds the supplement's table of the
medium-sand companion.

Reads the stored per-geometry results of the fidelity-sites step
(``fidelity_sites/<slug>.npz``), the global GEBCO grid and the CMEMS profiles.
Writes, in the output group ``fidelity_sites``, ``<slug>_sand.npz`` (the
per-geometry losses over sand), ``sand_companion.json`` and the table rows
``fidelity_sand_rows.tex``.

Heavy: check 3 repeats the 600-geometry run (about nine parabolic-equation
solutions per geometry and frequency) at six sites on a pool of worker
processes. ``--collect-sand`` only rebuilds the table from the stored results
and takes seconds.

    python -m experiments.paper_a run fidelity-checks [--sand-sites slug ...] [--workers 4]
                                                      [--collect-sand]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .. import paths
from ..sites import SITES
from . import site_statistics as fs

# "Propagating" here is a Range-dependent loss below this (dB).
_CAP_DB = 150.0
_F = fs.FREQS


def _regime() -> None:
    print("1. propagating fraction (RD loss < 150 dB) and differences over those geometries")
    for name, slug, *_ in SITES:
        d = np.load(fs.OUT / f"{slug}.npz")
        ok = d["ok"]
        out = []
        for i, f in enumerate(_F):
            rd = d["rd"][ok, i]
            prop = rd < _CAP_DB
            n = int(prop.sum())
            if n >= 20:
                ri = np.median(np.abs(d["ri"][ok, i][prop] - rd[prop]))
                bathy = np.median((d["rd_flat"][ok, i] - rd)[prop])
                sed = np.median((d["rd_flat_sed"][ok, i] - d["rd_flat"][ok, i])[prop])
                out.append(
                    f"{f:g} Hz: {n:3d}/600 propagate (median RD loss {np.median(rd[prop]):.0f} dB), |RI-RD| {ri:.1f}, seabed part {bathy:+.1f}, sediment part {sed:+.1f} dB"
                )
            else:
                out.append(
                    f"{f:g} Hz: {n:3d}/600 propagate (median RD loss {np.median(rd):.0f} dB over all)"
                )
        print(f"  {name}")
        for o in out:
            print("     " + o)


def _yellow_sea_gravel() -> None:
    print("2. Yellow Sea: gravel fraction along the slice against RI - RD at 15 Hz")
    _name, slug, lat, lon, _cls = next(s for s in SITES if s[1] == "yellow_sea")
    d_max, _ = fs.box_depths(lat, lon)
    ocean = fs.build_ocean(lat, lon, d_max)
    g = np.load(fs.OUT / f"{slug}.npz")
    ok = g["ok"]
    frac = np.zeros(len(g["r"]))
    for k in range(len(g["r"])):
        m = max(int(g["r"][k] / fs.SLICE_RES_M), 2)
        pts = np.column_stack(
            [np.linspace(g["sx"][k], g["px"][k], m), np.linspace(g["sy"][k], g["py"][k], m)]
        )
        frac[k] = float(np.mean(ocean._ssr_interp(pts) > 1.5))
    b = np.asarray(ocean._bathy_2d)
    print(
        f"  box: gravel cells {np.mean(np.asarray(ocean._ssr) > 1.5):.0%} of water cells; modal class ssr {np.median(np.asarray(ocean._ssr)[b > 0]):.3f}"
    )
    for i, f in enumerate(_F):
        x = g["ri"][ok, i] - g["rd"][ok, i]
        fr = frac[ok]
        edges = [0.0, 0.05, 0.25, 0.5, 0.75, 1.01]
        parts = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = (fr >= lo) & (fr < hi)
            if m.sum():
                parts.append(
                    f"gravel {lo:.0%}-{min(hi, 1):.0%}: n {m.sum():3d}, median RI-RD {np.median(x[m]):+6.1f} dB, RD loss {np.median(g['rd'][ok, i][m]):.0f} dB"
                )
        print(f"  {f:g} Hz  corr(gravel fraction, RI-RD) = {np.corrcoef(fr, x)[0, 1]:+.2f}")
        for p_ in parts:
            print("     " + p_)


def _sand(slugs: list[str], workers: int) -> None:
    print("3. shelf sites over medium sand everywhere (ssr 1.18)")
    from marlin.acoustics.cached import _Field
    from marlin.acoustics.pyram import PyRAMModel
    from marlin.ocean.sediment import properties_for_code

    sand_p = properties_for_code(9)
    for name, slug, lat, lon, _cls in SITES:
        if slug not in slugs:
            continue
        t0 = time.time()
        d_max, _ = fs.box_depths(lat, lon)
        ocean = fs.build_ocean(lat, lon, d_max)
        ocean._density = np.full_like(ocean._density, sand_p.density)
        ocean._ssr = np.full_like(ocean._ssr, sand_p.ssr)
        ocean._attenuation = np.full_like(ocean._attenuation, sand_p.attenuation)
        ocean._build_interpolators()
        # lambda/32; sand absorbs, so the default absorbing layer is converged
        fs.set_site(ocean, PyRAMModel(dz_coeff=fs.DZ_STAT))
        b = np.asarray(ocean._bathy_2d, dtype=float)
        z_fixed = fs.fixed_source_depth()
        fs.RI_FIELDS = {}
        for f in _F:
            sl = fs.ri_slice(fs.GRID_LENGTH_M, z_fixed, z_fixed)
            fs.RI_FIELDS[f] = _Field(fs.PYRAM.run(sl, f, z_fixed, z_fixed))
        geoms = fs.draw_geometries(ocean, fs.N_GEOM)
        pl = fs.run_site(slug + "_sand", geoms, workers, lambda m: None)
        ok = pl["ok"]
        print(
            f"  {name} over sand (water {b[b > 0].min():.0f}-{b.max():.0f} m, flat {fs.D_FLAT:.0f} m), {time.time() - t0:.0f} s"
        )
        for i, f in enumerate(_F):
            rd = pl["rd"][ok, i]
            prop = rd < _CAP_DB
            ri = np.abs(pl["ri"][ok, i] - rd)
            bathy = pl["rd_flat"][ok, i] - rd
            det = float(np.mean(rd <= fs.DETECT_PL_DB))
            print(
                f"     {f:g} Hz: {int(prop.sum()):3d}/600 propagate, median RD loss {np.median(rd):.0f} dB, contact {det:.2f}; "
                f"|RI-RD| median {np.median(ri):.1f} dB (propagating {np.median(ri[prop]) if prop.sum() else float('nan'):.1f}), "
                f"seabed part median {np.median(bathy):+.1f} dB, |seabed part| median {np.median(np.abs(bathy)):.1f}, "
                f"|RI-RD| > 10 dB in {np.mean(ri > 10):.0%}"
            )
        np.savez_compressed(
            paths.output_dir(fs.GROUP) / f"{slug}_sand.npz",
            **{k: v for k, v in geoms.items() if k != "n_drawn"},
            **{k: v for k, v in pl.items() if k != "wall_s"},
            freqs=np.asarray(_F),
        )


def _collect_sand() -> None:
    """Table rows for the sand companion, from the stored <slug>_sand.npz files."""
    rows, summary = [], {}
    for name, slug, *_ in SITES:
        f_npz = fs.OUT / f"{slug}_sand.npz"
        if not f_npz.exists():
            continue
        d = np.load(f_npz)
        ok = d["ok"]
        cells, rec = [], {}
        for i, f in enumerate(_F):
            rd = d["rd"][ok, i]
            ri = np.abs(d["ri"][ok, i] - rd)
            bathy = np.abs(d["rd_flat"][ok, i] - rd)
            rec[f"{f:g}"] = {
                "median_rd_loss_db": float(np.median(rd)),
                "median_abs_ri": float(np.median(ri)),
                "median_abs_seabed": float(np.median(bathy)),
                "contact_fraction": float(np.mean(rd <= fs.DETECT_PL_DB)),
            }
            med = float(np.median(rd))
            cells += [
                "$>$300" if med > 300.0 else f"{med:.0f}",
                f"{np.median(ri):.1f}",
                f"{np.median(bathy):.1f}",
            ]  # above 300 dB the median sits at the solver's floor
        rows.append(f"    {name} & " + " & ".join(cells) + " \\\\")
        summary[slug] = {"name": name, "by_frequency": rec}
    (fs.OUT / "sand_companion.json").write_text(json.dumps(summary, indent=1))
    paths.write_table_rows(fs.OUT, "fidelity_sand_rows.tex", "\n".join(rows) + "\n    \\hline\n")
    print(f"  wrote sand_companion.json and fidelity_sand_rows.tex ({len(rows)} sites)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fidelity-checks",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument(
        "--sand-sites",
        nargs="*",
        default=[slug for _, slug, _, _, cls in SITES if cls != "deep"],
        help="sites of the medium-sand companion (default: the six shallow and shelf sites)",
    )
    ap.add_argument("--workers", type=int, default=4, help="worker processes")
    ap.add_argument(
        "--collect-sand",
        action="store_true",
        help="only rebuild the sand companion table from the stored .npz files",
    )
    args = ap.parse_args(argv)
    if args.collect_sand:
        _collect_sand()
    else:
        _regime()
        _yellow_sea_gravel()
        _sand(args.sand_sites, args.workers)
        _collect_sand()


if __name__ == "__main__":
    main()
