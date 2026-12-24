#!/usr/bin/env python
"""Solver-grid convergence macros for Paper C (10 Nov 2026).

Reads output/grid_convergence_2026-11-10.json (written by grid_convergence.py: the single-site Stage 1 field of five
shelf and shallow sites on several solver grids, root-mean-square difference in dB against the finest grid, 0.39 m by
6.25 m, at five depths and ranges from 0.5 to 49 km) and writes the manuscript's numbers_grid.tex.
"""
import paths  # noqa: E402  (every location; see paths.py)
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "output" / "grid_convergence_2026-11-10.json"
OUT = paths.PAPER / "numbers_grid.tex"
d = json.loads(SRC.read_text())


def rms(site, dz, dr, lyrw=20):
    (row,) = [r for r in d[site]["rows"] if (r["dz_m"], r["dr_m"], r["lyrw"]) == (dz, dr, lyrw)]
    return row["rms_db"]


others = [s for s in d if s != "celtic_sea"]
m = {
    "gridNSites": str(len(d)),
    "gridRmsTrainMin": f"{min(rms(s, 12.5, 200.0) for s in d):.1f}",
    "gridRmsTrainMax": f"{max(rms(s, 12.5, 200.0) for s in d):.1f}",
    "gridRmsShallowOthersMax": f"{max(rms(s, 6.25, 100.0) for s in others):.1f}",
    "gridRmsShallowCeltic": f"{rms('celtic_sea', 6.25, 100.0):.1f}",
    "gridRmsTrainCeltic": f"{rms('celtic_sea', 12.5, 200.0):.1f}",
    "gridRmsFineCeltic": f"{rms('celtic_sea', 1.5625, 100.0):.1f}",
}
OUT.write_text("% Written by experiments/paper_c/grid_macros.py from output/grid_convergence_2026-11-10.json. Do not edit.\n"
               + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
print(OUT.read_text())
