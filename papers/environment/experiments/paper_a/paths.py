"""Where the Paper A experiments read their inputs and write their outputs.

Every location is defined here and nowhere else. The defaults keep everything
inside ``experiments/paper_a``; each can be moved with an environment variable:

======================================  ==========================================================
``MARLIN_PAPER_A_RESULTS``              training runs (``<experiment>/seed_<n>/...``);
                                        default ``experiments/paper_a/results``
``MARLIN_PAPER_A_OUTPUT``               figures, tables and intermediate data;
                                        default ``experiments/paper_a/output``
``MARLIN_PAPER_A_CACHE``                downloaded inputs (GEBCO subset);
                                        default ``experiments/paper_a/cache``
``MARLIN_GEBCO``                        the global GEBCO_2024 grid (netCDF), needed by the
                                        nine-site steps and to cut the ATL3 subset
``MARLIN_SEDIMENT_DIR``                 folder with the BST v2.0 sediment classes; default the
                                        library's ``data/assets``
``MARLIN_PAPER_A_REFERENCE_CODES``      builds of the OALIB reference codes for the wedge
                                        check; default ``experiments/paper_a/tools``
``MARLIN_PAPER_A_PAPER_DIR``            optional manuscript directory; when set, figures are
                                        also copied to ``<dir>/figures`` and table rows to
                                        ``<dir>/tables``
``MARLIN_CACHE_DIR``                    the library's own cache (CMEMS downloads);
                                        default ``~/.cache/marlin``
======================================  ==========================================================
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]


def _from_env(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser() if value else default


RESULTS_ROOT = _from_env("MARLIN_PAPER_A_RESULTS", PACKAGE / "results")
OUTPUT = _from_env("MARLIN_PAPER_A_OUTPUT", PACKAGE / "output")
CACHE = _from_env("MARLIN_PAPER_A_CACHE", PACKAGE / "cache")
REFERENCE_CODES = _from_env("MARLIN_PAPER_A_REFERENCE_CODES", PACKAGE / "tools")

# Inputs shipped with the repository.
INPUTS = PACKAGE / "inputs"
PROFILE_POOL = INPUTS / "atl3_train_tb.npz"  # 179 daily CMEMS profiles at ATL3 and their median

# GEBCO_2024: the global grid (downloaded by the user) and the ATL3 subset cut from it.
GEBCO_GLOBAL = _from_env("MARLIN_GEBCO", CACHE / "GEBCO_2024_sub_ice_topo.nc")
# The sediment classes are not redistributed; see "What a step needs" in the README.
SEDIMENT = _from_env("MARLIN_SEDIMENT_DIR", REPO / "src" / "marlin" / "data" / "assets")
GEBCO_ATL3 = CACHE / "gebco_atl3_subset.nc"

# CMEMS temperature and salinity windows about ATL3 (written by the ``fetch-*`` steps).
_MARLIN_CACHE = _from_env("MARLIN_CACHE_DIR", Path.home() / ".cache" / "marlin")
CMEMS_WINDOW = _MARLIN_CACHE / "ssp_data" / "atl3_voxel_win"
CMEMS_WIDE_WINDOW = _MARLIN_CACHE / "ssp_data" / "atl3_wide_win"

_PAPER_DIR = os.environ.get("MARLIN_PAPER_A_PAPER_DIR")
PAPER_FIGURES: Path | None = Path(_PAPER_DIR).expanduser() / "figures" if _PAPER_DIR else None
PAPER_TABLES: Path | None = Path(_PAPER_DIR).expanduser() / "tables" if _PAPER_DIR else None


def output_dir(group: str) -> Path:
    """``OUTPUT/<group>``, created if missing."""
    d = OUTPUT / group
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_table_rows(directory: Path, name: str, text: str) -> None:
    """Write the rows of a LaTeX table to ``directory/name`` and, when
    ``MARLIN_PAPER_A_PAPER_DIR`` is set, to the manuscript's ``tables`` directory."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(text)
    if PAPER_TABLES is not None and PAPER_TABLES.exists():
        (PAPER_TABLES / name).write_text(text)


def require(path: Path, hint: str) -> Path:
    """``path`` if it exists, otherwise an error that says how to make it."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. {hint}")
    return path
