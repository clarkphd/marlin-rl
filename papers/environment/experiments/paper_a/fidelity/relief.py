"""The seabed term of the nine-site comparison against the relief of each
individual slice: does the real bathymetry matter?

For every sampled geometry the along-slice relief (deepest minus shallowest
seabed on that slice, from the same GEBCO field the solver uses) is paired with
the seabed term of the decomposition, |flat-seabed solve - Range-dependent|.
Reported over the geometries whose Range-dependent loss is below 145 dB, the
window within which the solve is converged against the grid termination (see
the fidelity.convergence step) and the field is within 55 dB of the task's
contact budget. Beyond it the loss is not detectable by any sonar in this
study and its exact value depends on how the grid is terminated.

Feeds the supplement's figure of the seabed term against slice relief (drawn
by the fig-fidelity step) and the correlations quoted with it.

Reads the stored per-geometry results of the fidelity-sites step
(``fidelity_sites/<slug>.npz``) and, where present, of the medium-sand
companion of the fidelity-checks step (``<slug>_sand.npz``), and the global
GEBCO grid and CMEMS profiles to rebuild each site's ocean model. Writes
``fidelity_sites/relief.json``.

No propagation solves: the cost is that of rebuilding the nine ocean models.

    python -m experiments.paper_a run fidelity-relief [--sites slug ...]
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .. import paths
from ..sites import SITES
from . import site_statistics as fs

# Analysis window: where the solve is converged (see the fidelity.convergence step).
_CAP_DB = fs.UNRELIABLE_PL_DB
_BINS = [0.0, 10.0, 25.0, 50.0, 100.0, 250.0, 1e9]


def _relief_of(ocean, g) -> np.ndarray:
    """Deepest minus shallowest seabed along each sampled slice (m)."""
    out = np.zeros(len(g["r"]))
    for k in range(len(g["r"])):
        m = max(int(g["r"][k] / fs.SLICE_RES_M), 2)
        pts = np.column_stack(
            [np.linspace(g["sx"][k], g["px"][k], m), np.linspace(g["sy"][k], g["py"][k], m)]
        )
        b = ocean._bathy_interp(pts)
        out[k] = float(b.max() - b.min())
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fidelity-relief",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument("--sites", nargs="*", default=None, help="site slugs (default: all nine)")
    args = ap.parse_args(argv)
    summary = {}
    for name, slug, lat, lon, cls in SITES:
        if args.sites and slug not in args.sites:
            continue
        d_max, _ = fs.box_depths(lat, lon)
        ocean = fs.build_ocean(lat, lon, d_max)
        rec = {"name": name, "class": cls}
        for tag, suffix in (("database sediment", ""), ("medium sand", "_sand")):
            f = fs.OUT / f"{slug}{suffix}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            ok = d["ok"]
            rel = _relief_of(ocean, {k: d[k] for k in ("sx", "sy", "px", "py", "r")})[ok]
            per_f = {}
            for i, fr in enumerate(fs.FREQS):
                rd = d["rd"][ok, i]
                prop = rd < _CAP_DB
                seabed = np.abs(d["rd_flat"][ok, i] - rd)
                ri = np.abs(d["ri"][ok, i] - rd)
                if prop.sum() >= 10:
                    c = float(np.corrcoef(rel[prop], seabed[prop])[0, 1])
                    bins = {}
                    for lo, hi in zip(_BINS[:-1], _BINS[1:], strict=True):
                        m = prop & (rel >= lo) & (rel < hi)
                        if m.sum() >= 5:
                            bins[f"{lo:.0f}-{min(hi, 9999):.0f} m"] = {
                                "n": int(m.sum()),
                                "median_seabed_db": float(np.median(seabed[m])),
                                "median_ri_db": float(np.median(ri[m])),
                            }
                    per_f[f"{fr:g}"] = {
                        "n_propagating": int(prop.sum()),
                        "corr_relief_seabed": c,
                        "median_relief_m": float(np.median(rel[prop])),
                        "bins": bins,
                    }
                else:
                    per_f[f"{fr:g}"] = {
                        "n_propagating": int(prop.sum()),
                        "corr_relief_seabed": None,
                        "median_relief_m": float(np.median(rel)),
                        "bins": {},
                    }
            rec[tag] = per_f
            rec.setdefault("relief_m", {})[tag] = {
                "median": float(np.median(rel)),
                "p95": float(np.percentile(rel, 95)),
                "max": float(rel.max()),
            }
        summary[slug] = rec
        r = rec.get("relief_m", {}).get("database sediment", {})
        print(
            f"{name} ({cls}): slice relief median {r.get('median', float('nan')):.0f} m, 95th {r.get('p95', float('nan')):.0f} m, max {r.get('max', float('nan')):.0f} m",
            flush=True,
        )
        for tag in ("database sediment", "medium sand"):
            if tag not in rec:
                continue
            for fr, v in rec[tag].items():
                if v["corr_relief_seabed"] is None:
                    print(
                        f"    {tag:18s} {fr:>2s} Hz: only {v['n_propagating']} propagating geometries",
                        flush=True,
                    )
                    continue
                b = "; ".join(
                    f"{k}: n {x['n']}, seabed {x['median_seabed_db']:.1f} dB"
                    for k, x in v["bins"].items()
                )
                print(
                    f"    {tag:18s} {fr:>2s} Hz: n {v['n_propagating']:3d}, corr(relief, |seabed|) {v['corr_relief_seabed']:+.2f} | {b}",
                    flush=True,
                )
    (paths.output_dir(fs.GROUP) / "relief.json").write_text(json.dumps(summary, indent=1))
    print("  wrote relief.json")


if __name__ == "__main__":
    main()
