"""The Range-independent medium with its flat seabed at the deepest water
depth of the box instead of the median.

For every stored geometry of the fidelity-sites step the reduced medium
(box-median profile, most common sediment class) is solved again over a flat
seabed at the box's deepest water cell, from the geometry's own source and
receiver depths, which then always lie inside the column. The difference from
the stored Range-dependent loss is compared with that of the median-depth
medium.

Feeds the supplement's table of the deepest-seabed Range-independent medium.

Reads ``fidelity_sites/<slug>.npz`` (fidelity-sites step), the global GEBCO
grid and the CMEMS profiles. Writes, in the output group ``fidelity_sites``,
``ri_deepest_<slug>.npz``, ``fidelity_ri_deepest.json`` and the table rows
``fidelity_ri_deepest_rows.tex``.

Heavy: one parabolic-equation solution per geometry and frequency (600
geometries at each of nine sites, three frequencies) on a pool of worker
processes. ``--collect`` only rebuilds the summary and the table rows from the
stored results and takes seconds.

    python -m experiments.paper_a run fidelity-ri-deepest [--sites slug ...] [--workers 8] [--collect]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import time

import numpy as np

from .. import paths
from ..sites import SITES
from . import site_statistics as fs

# Deepest water cell of the current site; set in the parent before the pool is forked.
_D_DEEP = None


def _solve(g: tuple) -> np.ndarray:
    sx, sy, px, py, sz, pz = g
    sl = fs.OCEAN.get_slice(
        (sx, sy), (px, py), resolution=fs.SLICE_RES_M, source_depth=sz, receiver_depth=pz
    )
    n = len(sl.ranges)
    sl_ri = fs.REDUCER._range_independent_slice(dataclasses.replace(sl))
    sl_deep = dataclasses.replace(sl_ri, bathymetry=np.full(n, min(_D_DEEP, float(sl.depths[-1]))))
    out = np.full(len(fs.FREQS), np.nan)
    for i, f in enumerate(fs.FREQS):
        res = fs.PYRAM.run(sl_deep, f, sz, pz)
        if res.model_name == "pyram":
            out[i] = res.pl_at_receiver
    return out


def _indexed(it):
    i, g = it
    return i, _solve(g)


def main(argv: list[str] | None = None) -> None:
    global _D_DEEP
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fidelity-ri-deepest",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument(
        "--sites", nargs="*", default=None, help="site slugs to solve (default: all nine)"
    )
    ap.add_argument("--workers", type=int, default=8, help="worker processes")
    ap.add_argument(
        "--collect",
        action="store_true",
        help="only rebuild the summary and the table rows from the stored results",
    )
    args = ap.parse_args(argv)
    summary = {}
    for name, slug, lat, lon, cls in SITES:
        f_out = fs.OUT / f"ri_deepest_{slug}.npz"
        if args.collect or (args.sites and slug not in args.sites):
            if f_out.exists():
                summary[slug] = _stats(name, cls, slug)
            continue
        t0 = time.time()
        d_max, _ = fs.box_depths(lat, lon)
        fs.setup_site(lat, lon, d_max)
        b = np.asarray(fs.OCEAN._bathy_2d, dtype=float)
        _D_DEEP = float(b[b > 0].max())
        g = np.load(fs.OUT / f"{slug}.npz")
        tasks = list(zip(g["sx"], g["sy"], g["px"], g["py"], g["sz"], g["pz"], strict=True))
        out = np.full((len(tasks), len(fs.FREQS)), np.nan)
        print(
            f"  {name}: flat seabed at the deepest cell {_D_DEEP:.0f} m (median {fs.D_FLAT:.0f} m), {len(tasks)} geometries",
            flush=True,
        )
        ctx = mp.get_context("fork")
        with ctx.Pool(args.workers) as pool:
            for k, (i, r) in enumerate(
                pool.imap_unordered(_indexed, enumerate(tasks), chunksize=2)
            ):
                out[i] = r
                if (k + 1) % 100 == 0:
                    print(
                        f"    {slug}: {k + 1}/{len(tasks)}, {time.time() - t0:.0f} s", flush=True
                    )
        np.savez_compressed(
            f_out, ri_deepest=out, d_deep=_D_DEEP, d_flat=fs.D_FLAT, freqs=np.asarray(fs.FREQS)
        )
        summary[slug] = _stats(name, cls, slug)
        print(f"  {name} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    (fs.OUT / "fidelity_ri_deepest.json").write_text(json.dumps(summary, indent=1))
    rows = []
    for s in summary.values():
        cells = []
        for f in ("10", "15", "20"):
            x = s["by_frequency"][f]
            cells += [
                f"{x['median_abs_median_depth']:.1f}",
                f"{x['median_abs_deepest']:.1f}",
                f"{x['median_signed_deepest']:+.1f}",
            ]
        rows.append(
            f"    {s['name']} & {s['flat_median_m']:.0f} & {s['flat_deepest_m']:.0f} & "
            + " & ".join(cells)
            + " \\\\"
        )
    text = "\n".join(rows) + "\n    \\hline\n"
    paths.write_table_rows(fs.OUT, "fidelity_ri_deepest_rows.tex", text)
    print(text)


def _stats(name: str, cls: str, slug: str) -> dict:
    g = np.load(fs.OUT / f"{slug}.npz")
    d = np.load(fs.OUT / f"ri_deepest_{slug}.npz")
    rd, ri, deep = g["rd"], g["ri"], d["ri_deepest"]
    ok = np.all(np.isfinite(deep), axis=1) & g["ok"]
    s = {
        "name": name,
        "class": cls,
        "flat_median_m": float(d["d_flat"]),
        "flat_deepest_m": float(d["d_deep"]),
        "n": int(ok.sum()),
        "by_frequency": {},
    }
    for i, f in enumerate(fs.FREQS):
        x_m = ri[ok, i] - rd[ok, i]
        x_d = deep[ok, i] - rd[ok, i]
        win = rd[ok, i] <= fs.UNRELIABLE_PL_DB
        s["by_frequency"][f"{f:g}"] = {
            "median_abs_median_depth": float(np.median(np.abs(x_m))),
            "median_signed_median_depth": float(np.median(x_m)),
            "median_abs_deepest": float(np.median(np.abs(x_d))),
            "median_signed_deepest": float(np.median(x_d)),
            "median_abs_deepest_below_145": float(np.median(np.abs(x_d[win])))
            if win.sum() >= 20
            else None,
            "median_abs_median_depth_below_145": float(np.median(np.abs(x_m[win])))
            if win.sum() >= 20
            else None,
            "detect_fraction_rd": float(np.mean(rd[ok, i] <= fs.DETECT_PL_DB)),
            "detect_fraction_deepest": float(np.mean(deep[ok, i] <= fs.DETECT_PL_DB)),
            "detect_fraction_median_depth": float(np.mean(ri[ok, i] <= fs.DETECT_PL_DB)),
        }
    return s


if __name__ == "__main__":
    main()
