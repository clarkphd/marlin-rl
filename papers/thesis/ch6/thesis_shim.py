"""Thesis layer for the Paper C figure scripts (Chapter 6 of the thesis; December 2026).

Import this module FIRST in every script of this folder. It
  * redirects every output of the Paper C scripts to ``ch6/build/generated`` (through the documented PAPERC_FIG_OUT
    variable, read by style.py at import) so nothing is written into the paper or the code repository;
  * switches off Paper A's ``save_fig(also_thesis=True)`` copy into the paper repository;
  * sets the page widths to the thesis text block (thesis_style.TEXT_WIDTH_IN) and the lettering to the thesis
    convention (9 pt labels, 8 pt ticks and legends, 8 pt floor);
  * applies the thesis site-group markers and colours (gravel shelf: pentagon) to cur5_common.

``publish(names)`` copies the finished panel PDFs to figures/curriculum/thesis/generated/.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True                       # no __pycache__ in the code repository
HERE = Path(__file__).resolve().parent
REGEN = HERE.parent
BUILD = REGEN / "output" / "ch6_work" if "MARLIN_THESIS_OUTPUT" not in os.environ else Path(
    os.environ["MARLIN_THESIS_OUTPUT"]).expanduser().resolve() / "ch6_work"
STAGE = BUILD / "generated"                          # style.OUT; some scripts write macro files to OUT.parents[1]
STAGE.mkdir(parents=True, exist_ok=True)
os.environ["PAPERC_FIG_OUT"] = str(STAGE)
os.environ.setdefault("MPLBACKEND", "Agg")

CODE = REGEN.parent / "curriculum"
FIGS = CODE / "experiments" / "paper_c" / "figures"   # the original scripts (read only)
PAPER = Path(os.environ.get("PAPERC_PAPER", CODE / "experiments" / "paper_c" / "build" / "paper")).expanduser()
for p in (CODE / "experiments" / "paper_b" / "configs", CODE / "experiments" / "paper_c", CODE / "experiments" / "paper_a" / "figures",
          FIGS, REGEN):
    sys.path.insert(0, str(p))

import thesis_style as TS  # noqa: E402

FINAL = TS.FIG_ROOT / "curriculum" / "thesis" / "generated"
W = TS.TEXT_WIDTH_IN

import fig_style  # noqa: E402  (Paper A)

fig_style.TEXT_WIDTH_IN = fig_style.IEEE_DOUBLE_COL = fig_style.JASA_DOUBLE_COL = W
fig_style.FIGURE_DIR = BUILD / "paper_a_output"
fig_style.THESIS_FIGURE_DIR = BUILD / "_does_not_exist_"      # save_fig(also_thesis=True) then writes nothing more

# source and platform-start markers: the thesis colours (dicts changed in place, so every importer sees them)
fig_style.COLORS["source"] = TS.SOURCE_COLOR
fig_style.COLORS["platform"] = TS.INK
for _d in (fig_style.MARKER_SOURCE, fig_style.MARKER_SOURCE_PLOT):
    _d["color"] = TS.SOURCE_COLOR
for _d in (fig_style.MARKER_START, fig_style.MARKER_START_PLOT):
    _d["color"] = TS.INK

import matplotlib as mpl  # noqa: E402
import style  # noqa: E402  (Paper C; reads PAPERC_FIG_OUT)

assert style.OUT == STAGE, style.OUT
style.TEXT_WIDTH_IN = W
_base_apply = style.apply_style


def apply_style() -> None:
    _base_apply()
    mpl.rcParams.update(TS.RC)
    mpl.rcParams.update({"legend.title_fontsize": TS.TICK_PT, "figure.titlesize": TS.FONT_PT, "savefig.bbox": None})


style.apply_style = apply_style

import cur5_common  # noqa: E402

# site groups: thesis colours (the same as the paper's) and markers; the gravel shelf is a pentagon in the thesis
GROUP_KEY = {"deep": "deep", "sand": "sand_shelf", "gravel": "gravel_shelf", "shallow": "shallow"}
for k, t in GROUP_KEY.items():
    cur5_common.GROUP_COLOR[k] = TS.GROUP[t]["color"]
GROUP_MARKER = {k: TS.GROUP[t]["marker"] for k, t in GROUP_KEY.items()}
# reference strategies: the thesis grey and dash patterns (the paper's are the same grey with slightly different dashes)
cur5_common.PATTERN_GREY = TS.REFERENCE_COLOR
for _k in ("lawnmower", "spiral", "expanding_square"):
    cur5_common.PATTERN_STYLE[_k]["ls"] = TS.REFERENCE_DASH[_k]
cur5_common.CRW_COLOR = TS.RANDOM_WALK["color"]


def publish(names) -> None:
    """Copy finished PDFs from the staging folder to the thesis figure folder."""
    FINAL.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copyfile(STAGE / f"{n}.pdf", FINAL / f"{n}.pdf")
        print("published", FINAL / f"{n}.pdf")
