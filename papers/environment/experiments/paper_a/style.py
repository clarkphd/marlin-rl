"""Shared figure style: sizes, fonts, colours and the save functions.

Every Paper A figure imports its widths, colour maps, markers and labels from
here and saves through :func:`save_fig` or :func:`save_panel`, so the figures
agree with one another and with the two-column journal layout.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from . import paths

# ── Output directories ────────────────────────────────────────────────

FIGURE_DIR = paths.OUTPUT
# Optional second copy in the manuscript tree (MARLIN_PAPER_A_PAPER_DIR).
PAPER_FIGURE_DIR: Path | None = paths.PAPER_FIGURES

# ── Colours ───────────────────────────────────────────────────────────

COLORS = {
    "primary": "#2E86AB",
    "secondary": "#A23B72",
    "success": "#2CA58D",
    "danger": "#E74C3C",
    "warning": "#F18F01",
    "neutral": "#6C757D",
    # Canonical source and platform markers. The marker shape is always a
    # filled star for the source and a filled triangle for the platform; the
    # source colour is deliberately outside every other palette used in the paper.
    "source": "#D81B60",
    "platform": "#222222",
    "detection": "#DC143C",
    "trajectory": "#2F4F4F",
    # Seed palette for multi-run plots
    "seeds": [
        "#2E86AB",
        "#A23B72",
        "#2CA58D",
        "#F18F01",
        "#E74C3C",
        "#6C757D",
        "#8B4513",
        "#4B0082",
        "#006400",
        "#B22222",
    ],
}

# ── Two-column journal widths ─────────────────────────────────────────
# IEEEtran journal, two-column: \textwidth = 516 pt, \columnwidth = 252 pt
# (measured from the compiled manuscript).
TEXT_WIDTH_IN = 516.0 / 72.27  # 7.14 in — a figure* spans this
COLUMN_WIDTH_IN = (
    252.0 / 72.27
)  # 3.49 in — a figure in one column, or one of two panels across a figure*
SLOT_THIRD = 0.32 * TEXT_WIDTH_IN  # 2.28 in — three-across slot
SLOT_QUAD = 0.38 * TEXT_WIDTH_IN  # 2.71 in — 2x2 quad slot

# ── Shared colourmap and scale constants ─────────────────────────────
# All propagation-loss heatmaps must use these to ensure visual
# consistency. Sequential perceptually uniform colour maps only, per
# Crameri et al. (Nature Comms 2020) and IEEE / NeurIPS review practice.
PL_CMAP = "viridis_r"  # bright = low loss, dark = high loss
# 40 dB floor, not 20: losses below 40 dB occur only within a few hundred
# metres of the source, so a 20 dB floor spends a fifth of the colour range
# on a region that is never in question.  Starting at 40 dB puts the full
# range across the levels the field actually occupies.
PL_VMIN = 40  # dB
PL_VMAX = 120  # dB
PL_TICKS = [40, 60, 80, 100, 120]
PL_LABEL = "Propagation loss (dB re 1 m)"

SNR_CMAP = "cividis"  # perceptually uniform, colour-blind safe
SNR_VMIN = -20  # dB
SNR_VMAX = 40  # dB
SNR_LABEL = "SNR (dB)"

PD_CMAP = "magma"  # perceptually uniform; dark = 0, yellow = 1
PD_VMIN = 0.0
PD_VMAX = 1.0
PD_LABEL = "Detection probability $P_{\\mathrm{d}}$"

# Minimum font size embedded in generated graphics. Several manuscript
# panels are placed as subfigures and therefore down-scaled in LaTeX; keep
# the source graphics comfortably larger than the nominal 8 pt print
# minimum so tick labels remain readable in the compiled PDF.
MIN_PRINT_FONT_SIZE = 8.0  # the caption size (footnotesize in the 10 pt two-column journal build)


# Map axes are UTM offsets from the domain's south-west corner (E_0, N_0),
# which each caption states; the figures never show absolute UTM values.
EASTING_LABEL = "Relative easting (km)"
NORTHING_LABEL = "Relative northing (km)"

# One marker style for the platform start (triangle) and the source (star) in
# every figure: white edge on both, same sizes everywhere.
MARKER_START = dict(
    marker="^", s=45, color=COLORS["platform"], edgecolors="white", linewidths=0.5, zorder=5
)
MARKER_SOURCE = dict(
    marker="*", s=90, color=COLORS["source"], edgecolors="white", linewidths=0.5, zorder=6
)
# The same styles for ax.plot-based markers (3D axes have no scatter edge control worth using).
MARKER_START_PLOT = dict(
    marker="^",
    ms=6,
    color=COLORS["platform"],
    markeredgecolor="white",
    markeredgewidth=0.5,
    linestyle="none",
)
MARKER_SOURCE_PLOT = dict(
    marker="*",
    ms=9,
    color=COLORS["source"],
    markeredgecolor="white",
    markeredgewidth=0.5,
    linestyle="none",
)
# Path colours: the trained policy path is red in every figure.
PATH_RED = "#d62728"


def depth_axis_km(ax, label: str | None = "Depth (km)") -> None:
    """Depth data stay in metres; the axis reads in kilometres.

    Every depth axis in the paper uses this, so ticks read 0, 2, 4 rather
    than 0, 2000, 4000. Pass ``label=None`` to leave the label untouched.
    """
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 1000:g}"))
    if label is not None:
        ax.set_ylabel(label)


def sensible_colorbar_ticks(
    cbar,
    *,
    n_ticks: int = 5,
    decimals: int | None = None,
    ticks: list[float] | np.ndarray | None = None,
    labels: list[str] | None = None,
) -> None:
    """Format colour-bar ticks without spurious decimal precision.

    Matplotlib's automatic formatter can produce distracting labels such
    as ``3420.5`` for depth or ``36.927`` for salinity. This helper keeps
    labels distinct while capping precision at a publication-friendly
    number of decimal places. Explicit *labels* can still be supplied for
    categorical bars such as binary detection.
    """
    if labels is not None:
        if ticks is None:
            ticks = np.linspace(cbar.vmin, cbar.vmax, len(labels))
        cbar.set_ticks(ticks)
        cbar.set_ticklabels(labels)
        return

    if ticks is None:
        ticks = np.linspace(float(cbar.vmin), float(cbar.vmax), n_ticks)
    ticks = np.asarray(ticks, dtype=float)
    cbar.set_ticks(ticks)

    explicit_decimals = decimals is not None
    if decimals is None:
        span = float(np.nanmax(ticks) - np.nanmin(ticks)) if len(ticks) else 0.0
        if span >= 10.0:
            decimals = 0
        elif span >= 1.0:
            decimals = 1
        else:
            decimals = 2

        # Increase precision only if needed to avoid duplicate printed
        # ticks; do not exceed three decimals in manuscript graphics.
        while decimals < 3:
            formatted = [f"{t:.{decimals}f}" for t in ticks]
            if len(set(formatted)) == len(formatted):
                break
            decimals += 1

    formatted = [f"{t:.{decimals}f}" for t in ticks]
    if decimals > 0 and not explicit_decimals:
        formatted = [s.rstrip("0").rstrip(".") for s in formatted]
    cbar.set_ticklabels(formatted)


def apply_style() -> None:
    """Apply publication-quality Matplotlib defaults.

    - fonts at final print size (8 pt labels / 7 pt ticks): panels are
      designed at slot width and included at natural size, never rescaled
    - pdf.fonttype / ps.fonttype = 42 so that IEEE PDF eXpress does not
      reject the paper for embedded Type 3 fonts
    - sparse low-weight gridlines so no chart-junk
    - the Agg backend, so that a panel has the same size in points whichever
      display the script is run on (an interactive backend rounds the figure
      width to whole screen pixels)
    """
    plt.switch_backend("Agg")
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "lines.linewidth": 1.2,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
        }
    )


def enforce_publication_fonts(fig: plt.Figure) -> None:
    """Set every text element of ``fig`` to the caption size before saving.

    Some panels set explicit font sizes while they are laid out. Rather than
    relying on every module to remember the print-size rule, all text objects
    are normalised at save time.
    """
    # Every text element is set to the caption size exactly: figure text
    # should read as caption text, neither smaller nor as large as the body.
    for text in fig.findobj(match=mpl.text.Text):
        if text.get_fontsize() != MIN_PRINT_FONT_SIZE:
            text.set_fontsize(MIN_PRINT_FONT_SIZE)

    for ax in fig.get_axes():
        ax.tick_params(labelsize=MIN_PRINT_FONT_SIZE)
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontsize(MIN_PRINT_FONT_SIZE)
            if legend.get_title() is not None:
                legend.get_title().set_fontsize(MIN_PRINT_FONT_SIZE)

    fig.canvas.draw()


def save_fig(fig: plt.Figure, name: str, also_paper: bool = True) -> None:
    """Save ``fig`` as ``<output>/<name>.pdf/.png`` and, when a manuscript
    directory is configured, to its ``figures`` directory as well."""
    enforce_publication_fonts(fig)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / f"{name}.{ext}")
    print(f"  Saved → {FIGURE_DIR / name}.pdf/.png")

    if also_paper and PAPER_FIGURE_DIR is not None and PAPER_FIGURE_DIR.exists():
        for ext in ("pdf", "png"):
            fig.savefig(PAPER_FIGURE_DIR / f"{name}.{ext}")
        print(f"  Copied → {PAPER_FIGURE_DIR / name}.pdf/.png")


def save_panel(
    fig: plt.Figure,
    group: str,
    name: str,
    also_paper: bool = True,
    tight: bool = False,
) -> None:
    """Save one panel as ``<output>/<group>/<name>.pdf/.png``.

    Each panel of a Paper A figure is its own file; LaTeX subfigures do the
    layout. With a manuscript directory configured the panel is copied to its
    ``figures/<group>`` directory as well.
    """
    enforce_publication_fonts(fig)
    panel_dir = FIGURE_DIR / group
    panel_dir.mkdir(parents=True, exist_ok=True)

    # bbox_inches=None would fall back to rcParams; pass "tight" only on
    # request so the default save is exactly the designed figsize.
    kw = {"bbox_inches": "tight"} if tight else {}
    for ext in ("pdf", "png"):
        fig.savefig(panel_dir / f"{name}.{ext}", **kw)
    print(f"  Saved → {panel_dir / name}.pdf/.png")

    if also_paper and PAPER_FIGURE_DIR is not None and PAPER_FIGURE_DIR.exists():
        paper_dir = PAPER_FIGURE_DIR / group
        paper_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(paper_dir / f"{name}.{ext}", **kw)
