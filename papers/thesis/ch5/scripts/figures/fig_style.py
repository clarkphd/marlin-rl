"""Shared figure style for SSP variability investigation figures.

These go in the test_latex/figures/ directory for the thesis chapter.
"""

from __future__ import annotations

from pathlib import Path

import os as _os
import matplotlib as mpl
import matplotlib.pyplot as plt

# DEPOSIT: ATL3_OUTPUT_DIR (set by reproduce.py) collects every figure under one output tree
FIGURE_DIR = (Path(_os.environ["ATL3_OUTPUT_DIR"]) / "marlin2" if "ATL3_OUTPUT_DIR" in _os.environ
              else Path(__file__).resolve().parent.parent / "output")
# ATL3_PAPER_FIG_DIR (5 Sep 2026): where the paper copies go; the historic
# default is the superseded AGU-era directory, so set it to the live paper's
# figures/ when regenerating the JASA figures.
THESIS_FIGURE_DIR = Path(_os.environ.get("ATL3_PAPER_FIG_DIR", "/nonexistent"))   # DEPOSIT: no paper copy unless asked

COLORS = {
    "primary": "#0072B2",
    "secondary": "#A23B72",
    "success": "#009E73",
    "danger": "#D55E00",
    "warning": "#E69F00",
    "neutral": "#323232",
    # Depth band colours
    "surface": "#D55E00",
    "thermocline": "#E69F00",
    "deep": "#0072B2",
    "abyssal": "#323232",
    # ATL3 regime palette: Okabe-Ito, colourblind-safe and high-contrast.
    "atl3_positive": "#D55E00",  # warm anomaly (Niño)
    "atl3_negative": "#0072B2",  # cold anomaly (Niña)
    "atl3_neutral":  "#323232",  # neutral
}

DEPTH_BANDS = {
    "surface": (0, 50),
    "thermocline": (50, 200),
    "intermediate": (200, 1000),
    "deep": (1000, 5000),
}

JASA_SINGLE_COL = 3.37
JASA_DOUBLE_COL = 6.69


REGIME_LABEL_UNICODE = {
    "Nina": "Niña",
    "Normal": "Normal",
    "Nino": "Niño",
}


# PAPER FONT FLOOR (E. Clark, 5 Sep 2026): text in a figure, at the width the
# manuscript includes it, must be at least the prose size (12 pt in the JASA
# preprint). ATL3_FIG_FONT_PT sets one floor for every rc size and, through
# fs(), for every explicit fontsize= in the generators; unset, the historic
# 11/10 pt thesis sizes apply unchanged. The paper regenerates with 13 so the
# ~0.93-0.97 tight-bbox/include scaling still lands above 12 pt.
import os as _os
FONT_PT = float(_os.environ.get("ATL3_FIG_FONT_PT", 0.0))


def fs(size: float) -> float:
    """Explicit fontsize floored at the paper font size."""
    return max(float(size), FONT_PT)


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "text.usetex": False,
            "mathtext.default": "regular",
            "font.size": fs(11),
            "axes.labelsize": fs(11),
            "axes.titlesize": fs(12),
            "xtick.labelsize": fs(10),
            "ytick.labelsize": fs(10),
            "legend.fontsize": fs(10),
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.3,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.4,
        }
    )


def save_fig(fig: plt.Figure, name: str, also_thesis: bool = True) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / f"{name}.{ext}")
    print(f"  Saved → {FIGURE_DIR / name}.pdf/.png")
    if also_thesis and THESIS_FIGURE_DIR.exists():
        for ext in ("pdf", "png"):
            fig.savefig(THESIS_FIGURE_DIR / f"{name}.{ext}")
        print(f"  Copied → {THESIS_FIGURE_DIR / name}.pdf/.png")


def save_subfigures(
    fig: plt.Figure,
    name: str,
    *,
    x_split: float | None = None,
    y_split: float | None = None,
    pad: float = 0.08,
    also_thesis: bool = True,
) -> None:
    """Save *fig* twice, cut in two, as LaTeX subfigures `<name>_a`/`<name>_b`.

    The panels carry (a)/(b) labels, and their shared axes still have to line
    up afterwards. Cutting one drawn canvas
    guarantees that: both crops keep the full extent perpendicular to the cut,
    so the two files carry identical geometry along the shared axis.

    Give the cut position in FIGURE INCHES: *x_split* for a left/right cut
    (a = left, b = right), *y_split* for a top/bottom cut (a = top,
    b = bottom). The printed widths are what the `\\includegraphics` widths
    must be proportional to — equal widths for a top/bottom cut, and the
    printed ratio for a left/right cut — or the two halves scale differently
    in LaTeX and the axes stop aligning.
    """
    from matplotlib.transforms import Bbox

    if (x_split is None) == (y_split is None):
        raise ValueError("give exactly one of x_split / y_split")

    # Figure.get_tightbbox is already in inches (unlike Axes.get_tightbbox).
    tb = fig.get_tightbbox(fig.canvas.get_renderer()).padded(pad)
    assert tb.width < 4 * fig.get_figwidth(), f"tightbbox not in inches: {tb}"
    if x_split is not None:
        boxes = {"a": Bbox.from_extents(tb.x0, tb.y0, x_split, tb.y1),
                 "b": Bbox.from_extents(x_split, tb.y0, tb.x1, tb.y1)}
    else:
        boxes = {"a": Bbox.from_extents(tb.x0, y_split, tb.x1, tb.y1),
                 "b": Bbox.from_extents(tb.x0, tb.y0, tb.x1, y_split)}

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    dirs = [FIGURE_DIR]
    if also_thesis and THESIS_FIGURE_DIR.exists():
        dirs.append(THESIS_FIGURE_DIR)
    for label, box in boxes.items():
        for d in dirs:
            for ext in ("pdf", "png"):
                fig.savefig(d / f"{name}_{label}.{ext}", bbox_inches=box)
        print(f"  Subfigure {label} → {name}_{label}.pdf  "
              f"({box.width:.4f} x {box.height:.4f} in)")
    wa, wb = boxes["a"].width, boxes["b"].width
    if x_split is not None:
        print(f"  LaTeX: include side by side at widths {wa / (wa + wb):.4f} "
              f"and {wb / (wa + wb):.4f} of the pair's total width")
    else:
        print("  LaTeX: include stacked, both at the SAME width")


def save_panels(
    fig: plt.Figure,
    name: str,
    panel_labels: list[str] | None = None,
    also_thesis: bool = True,
) -> None:
    """Save each axes in *fig* as a separate single-panel figure."""
    from matplotlib.transforms import Bbox

    panel_dir = FIGURE_DIR / name
    panel_dir.mkdir(parents=True, exist_ok=True)
    thesis_dir = THESIS_FIGURE_DIR / name if THESIS_FIGURE_DIR.exists() else None
    if thesis_dir:
        thesis_dir.mkdir(parents=True, exist_ok=True)

    axes_list = [ax for ax in fig.get_axes() if not getattr(ax, "_colorbar_info", None)]
    if panel_labels is None:
        panel_labels = [f"panel_{i}" for i in range(len(axes_list))]

    for ax, label in zip(axes_list, panel_labels):
        extent = ax.get_tightbbox(fig.canvas.get_renderer())
        if extent is None:
            continue
        extent = extent.transformed(fig.dpi_scale_trans.inverted())
        extent = extent.expanded(1.08, 1.08)
        for ext in ("pdf", "png"):
            fig.savefig(panel_dir / f"{label}.{ext}", bbox_inches=extent)
        if thesis_dir:
            fig.savefig(thesis_dir / f"{label}.pdf", bbox_inches=extent)
    print(f"  Panels → {panel_dir}/")


def new_figure(width=JASA_DOUBLE_COL, height=None, nrows=1, ncols=1, **kw):
    if height is None:
        height = width * 0.618
    apply_style()
    return plt.subplots(nrows, ncols, figsize=(width, height), **kw)
