"""Numerical convergence of the parabolic-equation solves of the nine-site
fidelity comparison.

PyRAM terminates its grid with an artificial absorbing layer whose attenuation
is ramped up from the sediment's own value over ``lyrw`` wavelengths. Where the
sediment is lossy (sand 0.89, rock 0.75 dB per wavelength) the sediment column
absorbs the downgoing energy by itself and the termination is irrelevant. Where
it is not (the clay of most of these sites is 0.081 dB per wavelength) energy
reaches the bottom of the grid and returns, and in shallow water, where every
path meets the seabed, that contaminates the far field.

This step sweeps the absorbing-layer width at each site and reports the
quantities the paper relies on: the contact range (the farthest range at which
the loss is within the task's 90 dB budget) and the loss at short range, next
to the far-field loss that does depend on the termination.

Also swept, for the record: the depth step, the range step and the number of
Pade terms.

Feeds the convergence statement of the paper's fidelity section and the
choice of :data:`~experiments.paper_a.fidelity.site_statistics.LYRW` and
``DZ_STAT``.

Reads the stored geometries of the fidelity-sites step
(``fidelity_sites/<slug>.npz``; the three longest slices of each site), the
global GEBCO grid and the CMEMS profiles. Writes
``fidelity_sites/convergence.json`` and prints a table.

Heavy: nine parabolic-equation solutions per slice at 15 Hz, some of them on
grids sixteen times finer than the environment's, after the site set-up.

    python -m experiments.paper_a run fidelity-convergence [--sites slug ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import json

import numpy as np

from .. import paths
from ..sites import SITES
from . import site_statistics as fs

FREQ = 15.0  # Hz
LYRW = (20, 40, 80, 160, 320)  # absorbing-layer widths swept, in wavelengths
RANGES_KM = (2.0, 5.0, 10.0, 30.0, 100.0)  # ranges at which the loss is tabulated
N_GEOM = 3  # the longest stored slices of each site


def _line(res, pz):
    iz = int(np.argmin(np.abs(res.depths - pz)))
    return res.ranges, res.pl_grid[:, iz]


def _contact_km(r, line):
    hit = np.flatnonzero(line <= fs.DETECT_PL_DB)
    return float(r[hit[-1]] / 1e3) if hit.size else 0.0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fidelity-convergence",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument(
        "--sites",
        nargs="*",
        default=["north_sea", "celtic_sea", "yellow_sea", "nw_australia", "atl3"],
        help="site slugs (default: %(default)s)",
    )
    args = ap.parse_args(argv)
    from marlin.acoustics.pyram import PyRAMModel

    out = {}
    print(
        f"Convergence at {FREQ:g} Hz. Contact range in km; loss in dB at {', '.join(f'{r:g}' for r in RANGES_KM)} km."
    )
    for name, slug, lat, lon, cls in SITES:
        if slug not in args.sites:
            continue
        d_max, _ = fs.box_depths(lat, lon)
        fs.setup_site(lat, lon, d_max)
        g = np.load(fs.OUT / f"{slug}.npz")
        rec = {"name": name, "class": cls, "geometries": []}
        print(f"  {name} ({cls})")
        for i in np.argsort(-g["r"])[:N_GEOM]:
            sz, pz = float(g["sz"][i]), float(g["pz"][i])
            sl = fs.OCEAN.get_slice(
                (g["sx"][i], g["sy"][i]),
                (g["px"][i], g["py"][i]),
                resolution=fs.SLICE_RES_M,
                source_depth=sz,
                receiver_depth=pz,
            )
            geo = {
                "range_km": float(g["r"][i] / 1e3),
                "source_m": sz,
                "receiver_m": pz,
                "sediment_ssr": float(sl.ssr[0]),
                "sediment_attn_db_per_wavelength": float(sl.attenuation[0]),
                "absorbing_layer": {},
                "numerics": {},
            }
            print(
                f"    slice {g['r'][i] / 1e3:.0f} km, source {sz:.0f} m, receiver {pz:.0f} m, "
                f"sediment ratio {sl.ssr[0]:.2f} at {sl.attenuation[0]:.3f} dB/wavelength"
            )
            for lyrw in LYRW:
                res = PyRAMModel(lyrw=lyrw).run(dataclasses.replace(sl), FREQ, sz, pz)
                if res.model_name != "pyram":
                    continue
                r, line = _line(res, pz)
                v = [float(np.interp(R * 1e3, r, line)) for R in RANGES_KM]
                geo["absorbing_layer"][str(lyrw)] = {
                    "contact_km": _contact_km(r, line),
                    "pl_db": v,
                }
                print(
                    f"      layer {lyrw:4d} wavelengths: contact {_contact_km(r, line):6.2f} km   "
                    + " ".join(f"{x:7.1f}" for x in v)
                )
            for label, kw in (
                ("depth step / 4", {"dz_coeff": 1 / 32}),
                ("depth step / 16", {"dz_coeff": 1 / 128}),
                ("range step / 4", {"dr_coeff": 0.5}),
                ("Pade 12", {"np_": 12}),
            ):
                res = PyRAMModel(lyrw=fs.LYRW, **kw).run(dataclasses.replace(sl), FREQ, sz, pz)
                if res.model_name != "pyram":
                    continue
                r, line = _line(res, pz)
                v = [float(np.interp(R * 1e3, r, line)) for R in RANGES_KM]
                geo["numerics"][label] = {"contact_km": _contact_km(r, line), "pl_db": v}
                print(
                    f"      {label:24s}: contact {_contact_km(r, line):6.2f} km   "
                    + " ".join(f"{x:7.1f}" for x in v)
                )
            rec["geometries"].append(geo)
        out[slug] = rec
    (paths.output_dir(fs.GROUP) / "convergence.json").write_text(json.dumps(out, indent=1))
    # the summary the paper quotes
    cr, near, far = [], [], []
    for rec in out.values():
        for geo in rec["geometries"]:
            a = geo["absorbing_layer"]
            if len(a) < len(LYRW):
                continue
            ref = a[str(LYRW[-1])]
            cr.append(abs(a[str(fs.LYRW)]["contact_km"] - ref["contact_km"]))
            near.append(max(abs(a[str(fs.LYRW)]["pl_db"][k] - ref["pl_db"][k]) for k in (0, 1, 2)))
            far.append(max(abs(a["20"]["pl_db"][k] - ref["pl_db"][k]) for k in (3, 4)))
    if cr:
        print(
            f"  Summary over {len(cr)} geometries: with the {fs.LYRW}-wavelength layer the contact range differs from the "
            f"{LYRW[-1]}-wavelength reference by at most {max(cr):.2f} km and the loss to 10 km by at most {max(near):.1f} dB; "
            f"the default 20-wavelength layer differs beyond 30 km by up to {max(far):.0f} dB."
        )
    print("  wrote convergence.json")


if __name__ == "__main__":
    main()
