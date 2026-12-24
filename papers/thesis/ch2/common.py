"""Shared set-up of the Chapter 2 figures: output folder and the store of solved fields."""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REGEN = HERE.parent
if str(REGEN) not in sys.path:
    sys.path.insert(0, str(REGEN))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import thesis_style as ts  # noqa: E402

CACHE_DIR = ts.OUTPUT / "ch2_fields"
OUT_DIR = ts.FIG_ROOT / "introduction" / "thesis"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

RASTER_DPI = 500


def cached_tl(key: str, compute):
    """Return (ranges_m, depths_m, tl_grid), solved with PyRAM once and kept."""
    path = CACHE_DIR / f"{key}.npz"
    if path.exists():
        d = np.load(path)
        return d["ranges_m"], d["depths_m"], d["tl_grid"]
    tl = compute()
    np.savez_compressed(path, ranges_m=tl.ranges_m, depths_m=tl.depths_m,
                        tl_grid=tl.tl_grid, tl_line=tl.tl_line)
    return tl.ranges_m, tl.depths_m, tl.tl_grid


def pl_extend(grids, vmin=ts.PL_VMIN, vmax=ts.PL_VMAX):
    lo = any(np.nanmin(g[np.isfinite(g)]) < vmin for g in grids)
    hi = any(np.nanmax(g[np.isfinite(g)]) > vmax for g in grids)
    return {(False, False): "neither", (True, False): "min",
            (False, True): "max", (True, True): "both"}[(lo, hi)]


def save(fig, name: str) -> Path:
    out = OUT_DIR / name
    fig.savefig(out, dpi=RASTER_DPI)
    print(f"saved {out}")
    return out
