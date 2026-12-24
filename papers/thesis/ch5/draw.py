"""Draw the figures of thesis Chapter 5 (ATL3 sound speed), f01 to f09.

The scripts are those of the Ocean Science version of the paper. They read the products
in the ATL3 repository (MARLIN_ATL3_REPO). ``reproduce.py`` draws the panels; the figures
of several panels are put together with LaTeX, as in the paper.

    python draw.py f05 [f06 ...]
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import reproduce

HERE = Path(__file__).resolve().parent
TARGET = reproduce.OUT.parent / "figures" / "atlantic" / "ocean_science"

#: Figure: the script that draws it, and its drawing (None: LaTeX puts its panels together).
FIGURES = {
    "f01": ("fig_locations.py", "ssp_locations.pdf"),
    "f02": ("fig_atl3_geometry.py", None),
    "f03": ("fig_spatial_stats.py", None),
    "f04": ("fig_atl3_analysis.py", None),
    "f05": ("fig_atl3_analysis.py", "atl3regression.pdf"),
    "f06": ("fig_atl3_analysis.py", "correlation_lag_analysis_all_years.pdf"),
    "f07": ("regime_histograms.py", "regime_variability_histograms.pdf"),
    "f08": ("fig_regime_field_consolidated_db.py", "regime_field_consolidated_f200.pdf"),
    "f09": ("fig_regime_ribbon_db_native.py,regen_fig9ef_native.py", None),
}


def assemble(name: str) -> None:
    """Run LaTeX on ``<name>.tex`` beside the panels."""
    with tempfile.TemporaryDirectory() as folder:
        for file in (HERE / "_pre.tex", HERE / f"{name}.tex"):
            shutil.copy2(file, folder)
        shutil.copytree(reproduce.OUT_FIGS, Path(folder) / "output" / "figures")
        for _ in range(2):  # the second run places the captions of the panels
            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                cwd=folder,
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
            if result.returncode:
                raise SystemExit(result.stdout[-800:])
        shutil.copy2(Path(folder) / f"{name}.pdf", TARGET / f"{name}.pdf")


def main() -> int:
    names = sys.argv[1:] or list(FIGURES)
    scripts = {script for name in names for script in FIGURES[name][0].split(",")}
    reproduce.figures(scripts)
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in names:
        drawing = FIGURES[name][1]
        if drawing is None:
            assemble(name)
        else:
            shutil.copy2(reproduce.OUT_FIGS / drawing, TARGET / f"{name}.pdf")
        print(f"{name}: drawn")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
