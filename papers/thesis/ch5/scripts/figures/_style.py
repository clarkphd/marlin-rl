"""Shared style module for thesis-revised figure regeneration.

All figure scripts import from this module to enforce the Nature-figure-guide
compliance, the Wong / Crameri colour palette, and cross-figure consistency
specified in `figure-rewrite-prompts.md` Part 1 §1.1-§1.8.

Output paths are local (./output/<chapter>/<file>.pdf). The TikZ helper at the
bottom of this module is used by the flow-diagram figures (4.2, 4.3, 4.11, 5.2)
and compiles standalone .tex documents to vector PDF via `pdflatex`.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from pathlib import Path as pathlib_Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Project-relative output root
ROOT = Path(__file__).resolve().parent
import os as _os_env
# DEPOSIT: ATL3_OUTPUT_DIR relocates the whole output tree (reproduce.py sets it).
OUTPUT_ROOT = pathlib_Path(_os_env.environ["ATL3_OUTPUT_DIR"]) if "ATL3_OUTPUT_DIR" in _os_env.environ else ROOT / "output"
OUTPUT_MARLIN = OUTPUT_ROOT / "marlin"
OUTPUT_CURRICULUM = OUTPUT_ROOT / "curriculum"
OUTPUT_ATLANTIC = OUTPUT_ROOT / "atlantic"
for d in (OUTPUT_MARLIN, OUTPUT_CURRICULUM, OUTPUT_ATLANTIC):
    d.mkdir(parents=True, exist_ok=True)

# ---- ATL3 Monte-Carlo sweep ensemble (append-only run parquets) ----------
# Run 5 (default seed, 48 months, n=96 slices/regime) and Run 6 (seed
# 20260610, 48 NEW disjoint months, +96 slices/regime) are kept as SEPARATE
# files by convention (ATL3_RUN_LOG.md: never rewrite a completed run's
# parquet). Every analysis/figure script must read the ensemble through
# load_mc_runs() so the merged n=192 slices/regime is applied consistently;
# per-grid npz live in run-specific archive dirs and are reached via the
# absolute `grid_archive` column, so concatenation needs no path logic.
MC_RUN_PARQUETS = [
    OUTPUT_ATLANTIC / "mc_sweep_alan" / "results_rangedep_sd450.parquet",
    OUTPUT_ATLANTIC / "mc_sweep_alan" / "results_rangedep_sd450_run6.parquet",
]
# CORRECTED-RERUN OVERRIDE (2026-06-12, T/S-swap correction pipeline):
# ATL3_MC_RUN_PARQUETS — os.pathsep-separated parquet list replacing the
# default ensemble, so every load_mc_runs() consumer reads the corrected
# sd=763 sweep instead. Unset, behaviour is unchanged. Set only by
# figure_scripts/pipeline/corrected_env.sh.
import os as _os
if "ATL3_MC_RUN_PARQUETS" in _os.environ:
    MC_RUN_PARQUETS = [Path(p) for p in
                       _os.environ["ATL3_MC_RUN_PARQUETS"].split(_os.pathsep) if p]
    print(f"[_style] MC_RUN_PARQUETS override: "
          f"{[p.name for p in MC_RUN_PARQUETS]}", flush=True)


def load_mc_runs(parquets=None):
    """Concatenate the ATL3 MC sweep run parquets (Run 5 + Run 6).

    Returns one DataFrame with a `run` column (file stem suffix) added for
    provenance. Raises if any listed parquet is missing — a silent partial
    ensemble must never feed a paper statistic.
    """
    import pandas as pd
    paths = [Path(p) for p in (parquets or MC_RUN_PARQUETS)]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "MC sweep run parquet(s) missing — refusing to analyse a partial "
            "ensemble: " + ", ".join(missing))
    parts = []
    for p in paths:
        d = pd.read_parquet(p)
        d["run"] = p.stem.replace("results_rangedep_", "")
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def _pick_font():
    """Pick Arial if installed, else fall back to a sans-serif that exists."""
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Arial", "Helvetica", "Helvetica Neue", "DejaVu Sans"):
        if cand in fonts:
            return cand
    return "sans-serif"


_FAMILY = _pick_font()

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": _FAMILY,
        "font.size": 7,
        "axes.linewidth": 0.6,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "legend.fontsize": 6,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 450,
        "savefig.bbox": "tight",
        "savefig.transparent": False,
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)

# ---- paper (LaTeX-matched) typography -----------------------------------
# The journal paper (test_latex/main.tex, agujournal2019) has
# \textwidth = 397.5 pt = 5.50 in; half-width panels are included at
# 0.49\textwidth = 2.72 in. Panels must be DESIGNED at that final physical
# size so the 10 pt fonts below render at true 10 pt on the page (no LaTeX
# downscaling — the historic blur/small-text bug came from 6-12 in panels
# being shrunk to 2.7-5.5 in).
PAPER_TEXTWIDTH_IN = 5.50      # 397.5 pt
PAPER_HALF_IN = 2.72           # 0.49 x textwidth

# PAPER FONT FLOOR (E. Clark, 5 Sep 2026): figure text, at the width the
# manuscript includes the panel, must be at least the prose size (12 pt in the
# JASA preprint). ATL3_FIG_FONT_PT floors every paper_style() rc size and,
# through fs(), every explicit fontsize= in the paper generators; unset, the
# 10/9 pt sizes above apply unchanged (thesis renders).
import os as _os_font
FONT_PT = float(_os_font.environ.get("ATL3_FIG_FONT_PT", 0.0))


def fs(size: float) -> float:
    """Explicit fontsize floored at the paper font size."""
    return max(float(size), FONT_PT)


def paper_style(panel: str = "half") -> float:
    """Switch rcParams to LaTeX-matched typography for paper figure panels.

    Call AFTER importing _style (the global rc above serves the thesis-wide
    figure set and must not change); scripts that produce paper panels opt in
    by calling this, then designing every figure at the returned FINAL width:

        from _style import paper_style
        W = paper_style("half")          # 2.72 in (0.49\\textwidth)
        fig, ax = plt.subplots(figsize=(W, 1.9))

    Returns the final physical width in inches: 2.72 for ``panel="half"``,
    5.50 for ``panel="full"`` (the full \\textwidth).
    """
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": fs(10.0),
            "axes.titlesize": fs(10.0),
            "axes.labelsize": fs(10.0),
            "xtick.labelsize": fs(9.0),
            "ytick.labelsize": fs(9.0),
            "legend.fontsize": fs(9.0),
        }
    )
    widths = {"half": PAPER_HALF_IN, "full": PAPER_TEXTWIDTH_IN}
    if panel not in widths:
        raise ValueError(f"panel must be 'half' or 'full', got {panel!r}")
    return widths[panel]


# Wong (2011) 8-colour palette
WONG = {
    "black":          "#000000",
    "orange":         "#E69F00",
    "sky_blue":       "#56B4E9",
    "bluish_green":   "#009E73",
    "yellow":         "#F0E442",
    "blue":           "#0072B2",
    "vermilion":      "#D55E00",
    "reddish_purple": "#CC79A7",
    "grey":           "#999999",
}

# Cross-figure variable -> colour assignments
COLORS = {
    "curriculum":     WONG["blue"],
    "single_stage":   WONG["vermilion"],
    "oracle":         WONG["black"],
    "lawnmower":      WONG["bluish_green"],
    "gradient":       WONG["reddish_purple"],
    "random":         WONG["grey"],
    "lawn_grad":      WONG["orange"],
    "info_greedy":    WONG["sky_blue"],
    "spiral":         WONG["yellow"],
    "nina":           WONG["sky_blue"],
    "normal":         WONG["grey"],
    "nino":           WONG["orange"],
    "ram":            WONG["black"],
    "sim_module":     WONG["blue"],
    "rl_env":         WONG["vermilion"],
    "ref_line":       "#666666",
    "margin_band":    (0.85, 0.85, 0.85, 0.5),
    "seabed":         "#8B6F47",
}

# Cross-figure constants
CONSTANTS = {
    "capture_radius_km":      3.0,
    "detection_threshold_db": 9.5,
    "operational_margin_db":  6.0,
    "regime_threshold_c":     0.4,
    "curriculum_threshold_pct": 70.0,
    "sigma_target_ms":        1.34,
    "tl_min_db":              50.0,
    "tl_max_db":              110.0,
    "n_episodes_eval":        1000,
    "frequencies_hz":         (15, 150, 500, 1500),
    "grid_size_km":           40.0,
    "source_xy_km":           (30.0, 30.0),
    "start_xy_km":            (5.0, 5.0),
}

# Canonical propagation-loss display scale for the ATL3 deep full-column fields
# (deeper/longer-range than the MARLIN chapter's tl_min_db/tl_max_db). Every ATL3
# PL heatmap MUST use CMAPS["tl"] with these limits — see figure_scripts/CLAUDE.md.
CONSTANTS["pl_full_vmin_db"] = 50.0
CONSTANTS["pl_full_vmax_db"] = 130.0

# Crameri colormaps with graceful fallback
try:
    from cmcrameri import cm as _cm
    CMAPS = {
        "ssp":        _cm.batlow,
        "tl":         _cm.batlow_r,
        "temp_anom":  _cm.roma,
        "snr":        _cm.vik,
        "pd":         _cm.acton,
        "div":        _cm.vik,
        "seq":        _cm.batlow,
        "regime_div": _cm.vik,
        "bathy":      _cm.batlow_r,
    }
    _CMAPS_BACKEND = "crameri"
except ImportError:
    import matplotlib.cm as mcm
    CMAPS = {
        "ssp":        mcm.viridis,
        "tl":         mcm.viridis_r,
        "temp_anom":  mcm.RdBu_r,
        "snr":        mcm.RdBu_r,
        "pd":         mcm.magma,
        "div":        mcm.RdBu_r,
        "seq":        mcm.viridis,
        "regime_div": mcm.RdBu_r,
        "bathy":      mcm.viridis_r,
    }
    _CMAPS_BACKEND = "matplotlib"


# ---- standard glyphs / annotations -------------------------------------

def add_source(ax, x, y, size=110, label=None, color=None):
    color = color or WONG["black"]
    ax.scatter([x], [y], s=size, marker="*", c=color, zorder=10,
               edgecolor="white", linewidths=0.5)
    if label:
        ax.annotate(label, (x, y), xytext=(6, 6),
                    textcoords="offset points", fontsize=6, color=color)


def add_platform(ax, x, y, size=55, label=None, color=None):
    color = color or WONG["black"]
    ax.scatter([x], [y], s=size, marker="^", c=color, zorder=10,
               edgecolor="white", linewidths=0.4)
    if label:
        ax.annotate(label, (x, y), xytext=(6, 6),
                    textcoords="offset points", fontsize=6, color=color)


def add_capture_radius(ax, x, y, radius_km=None, label=None):
    import matplotlib.patches as patches
    r = radius_km if radius_km is not None else CONSTANTS["capture_radius_km"]
    circ = patches.Circle((x, y), r, fill=False, linestyle="--",
                          linewidth=0.7, edgecolor=WONG["black"], zorder=9)
    ax.add_patch(circ)
    if label:
        ax.annotate(label, (x + r * 0.7, y + r * 0.7), fontsize=6,
                    color=WONG["black"])


def _capitalise_units(label: str) -> str:
    """Capitalised axis labels: 'range (km)' -> 'Range (km)'."""
    if not label:
        return label
    # Don't touch LaTeX-heavy labels (they start with $ or contain backslash)
    if label.startswith("$") or "\\" in label[:5]:
        return label
    # Capitalise first letter of the first word
    return label[0].upper() + label[1:] if label[0].isalpha() else label


def style_axes(ax, xlabel=None, ylabel=None, depth_y=False, capitalise=True):
    ax.grid(False)
    ax.tick_params(direction="out", length=3, width=0.5)
    if xlabel:
        ax.set_xlabel(_capitalise_units(xlabel) if capitalise else xlabel)
    if ylabel:
        ax.set_ylabel(_capitalise_units(ylabel) if capitalise else ylabel)
    if depth_y:
        ax.invert_yaxis()


def source_receiver_legend(ax, source_label="Source", receiver_label="Receiver",
                            loc="lower right", platform_label=None):
    """Add a consistent legend for source (star) + receiver (triangle).

    Use a legend, not inline labels, for source/receiver.
    """
    import matplotlib.lines as mlines
    handles = [
        mlines.Line2D([], [], marker="*", color="white",
                      markeredgecolor="black", markeredgewidth=0.6,
                      linestyle="", markersize=10, label=source_label),
    ]
    if receiver_label:
        handles.append(
            mlines.Line2D([], [], marker="^", color=WONG["black"],
                          markeredgecolor="white", markeredgewidth=0.4,
                          linestyle="", markersize=7, label=receiver_label),
        )
    if platform_label:
        handles.append(
            mlines.Line2D([], [], marker="^", color=WONG["blue"],
                          markeredgecolor="white", markeredgewidth=0.4,
                          linestyle="", markersize=7, label=platform_label),
        )
    leg = ax.legend(handles=handles, loc=loc, fontsize=6, frameon=False)
    return leg


def save_panel(fig, path, dpi=450, pad_inches=0.04):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight",
                pad_inches=pad_inches, transparent=False)
    plt.close(fig)


def standard_panel(figsize=(3.3, 2.8)):
    return plt.subplots(figsize=figsize)


# ---- TikZ rendering helper ---------------------------------------------

_TIKZ_PREAMBLE = r"""\documentclass[tikz,border=2pt]{standalone}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{tikz}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\usetikzlibrary{shapes,arrows.meta,positioning,calc,fit,backgrounds,decorations.pathreplacing,patterns,shadows.blur}
\definecolor{wongblack}{HTML}{000000}
\definecolor{wongorange}{HTML}{E69F00}
\definecolor{wongsky}{HTML}{56B4E9}
\definecolor{wonggreen}{HTML}{009E73}
\definecolor{wongyellow}{HTML}{F0E442}
\definecolor{wongblue}{HTML}{0072B2}
\definecolor{wongvermilion}{HTML}{D55E00}
\definecolor{wongpurple}{HTML}{CC79A7}
\definecolor{wonggrey}{HTML}{999999}
"""


def render_tikz(tikz_body: str, out_pdf: Path, preamble: str = "") -> Path:
    """Compile a standalone TikZ document to a vector PDF via pdflatex.

    Parameters
    ----------
    tikz_body : str
        The full ``\\begin{tikzpicture}...\\end{tikzpicture}`` block.
    out_pdf : Path
        Output PDF path (will be written next to a .tex source for archive).
    preamble : str, optional
        Extra LaTeX preamble (loaded into the standalone document).

    Returns
    -------
    Path
        The written PDF path.
    """
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    src = (
        _TIKZ_PREAMBLE
        + preamble
        + "\n\\begin{document}\n"
        + tikz_body
        + "\n\\end{document}\n"
    )
    # Persist the .tex next to the output PDF for archival / debugging
    tex_path = out_pdf.with_suffix(".tex")
    tex_path.write_text(src, encoding="utf-8")
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        work_tex = tdp / "fig.tex"
        work_tex.write_text(src, encoding="utf-8")
        try:
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig.tex"],
                cwd=td, check=True, capture_output=True, timeout=60,
            )
        except subprocess.CalledProcessError as e:
            log = (tdp / "fig.log")
            log_tail = log.read_text(errors="replace").splitlines()[-40:] if log.exists() else []
            raise RuntimeError(
                "pdflatex failed for {}\nstderr:\n{}\nlog tail:\n{}".format(
                    out_pdf, e.stderr.decode("utf-8", errors="replace"),
                    "\n".join(log_tail),
                )
            ) from e
        shutil.copy(tdp / "fig.pdf", out_pdf)
    return out_pdf


# ---- PDF -> PNG inspection helper --------------------------------------

def pdf_to_png(pdf_path: Path, png_path: Path | None = None, dpi: int = 200) -> Path | None:
    """Convert PDF to PNG for visual inspection. Returns PNG path or None on failure."""
    pdf_path = Path(pdf_path)
    if png_path is None:
        png_path = pdf_path.with_suffix(".png")
    try:
        subprocess.run(
            ["sips", "-s", "format", "png", "--out", str(png_path),
             "-s", "dpiHeight", str(dpi), "-s", "dpiWidth", str(dpi),
             str(pdf_path)],
            check=True, capture_output=True, timeout=20,
        )
        return png_path
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Fall back to pdftoppm if installed
        try:
            subprocess.run(
                ["pdftoppm", "-png", "-r", str(dpi),
                 str(pdf_path), str(png_path.with_suffix(""))],
                check=True, capture_output=True, timeout=20,
            )
            # pdftoppm writes <stem>-1.png — rename to expected
            cand = png_path.with_name(png_path.stem + "-1.png")
            if cand.exists():
                cand.rename(png_path)
            return png_path
        except Exception:
            return None


if __name__ == "__main__":
    print("Style module loaded.")
    print(f"  font:    {_FAMILY}")
    print(f"  cmaps:   {_CMAPS_BACKEND}")
    print(f"  WONG:    {list(WONG.keys())}")
    print(f"  CMAPS:   {list(CMAPS.keys())}")
    print(f"  OUT:     {OUTPUT_ROOT}")
