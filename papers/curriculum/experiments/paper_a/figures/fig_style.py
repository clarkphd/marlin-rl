"""Shared figure style for JASA paper figures.

Enforces consistent sizing, fonts, and colour palette across all
Paper A figures.  Import as::

    from fig_style import apply_style, COLORS, save_fig, FIGURE_DIR
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Output directory ──────────────────────────────────────────────────

FIGURE_DIR = Path(__file__).resolve().parent.parent / "output"
# Active submission is PaperA_JOE (IEEE Journal of Oceanic Engineering).
# PaperA_MARLIN is preserved as the previous JASA-EL draft tree but is
# no longer the target. Copy figures only to the JOE tree.
THESIS_FIGURE_DIR = (
    Path.home() / "Documents/university/writing/Jasa_Paper_MARLIN/PaperA_JOE/figures"
)

# ── Colours ───────────────────────────────────────────────────────────

COLORS = {
    "primary": "#2E86AB",
    "secondary": "#A23B72",
    "success": "#2CA58D",
    "danger": "#E74C3C",
    "warning": "#F18F01",
    "neutral": "#6C757D",
    # Canonical source + platform markers. The marker shape is always a filled star for the source and a filled triangle
    # for the platform; the source colour is deliberately outside every other palette used in the paper.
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

# ── IEEE two-column journal widths ────────────────────────────────────
# These are the values reviewers expect from IEEE Author Center graphics
# guidance. The JASA_* aliases are preserved for backwards-compatibility
# with figures originally laid out for JASA-EL, but new figures should
# use the IEEE widths.

# IEEEtran journal, two-column: \textwidth = 516 pt, \columnwidth = 252 pt
# (measured from the compiled manuscript, 11 Sep 2026).
TEXT_WIDTH_IN = 516.0 / 72.27   # 7.14 in — a figure* spans this
COLUMN_WIDTH_IN = 252.0 / 72.27  # 3.49 in — a figure in one column
IEEE_SINGLE_COL = COLUMN_WIDTH_IN        # one column, or one of two panels across a figure*
IEEE_DOUBLE_COL = TEXT_WIDTH_IN          # full-width slot
SLOT_THIRD = 0.32 * TEXT_WIDTH_IN        # 2.28 in — three-across slot
SLOT_QUAD = 0.38 * TEXT_WIDTH_IN         # 2.71 in — 2x2 quad slot
JASA_SINGLE_COL = IEEE_SINGLE_COL   # alias — retained for legacy imports
JASA_DOUBLE_COL = IEEE_DOUBLE_COL   # alias — retained for legacy imports

# ── Shared colourmap and scale constants ─────────────────────────────
# All propagation-loss heatmaps must use these to ensure visual
# consistency. Sequential perceptually uniform colour maps only, per
# Crameri et al. (Nature Comms 2020) and IEEE / NeurIPS review practice.
PL_CMAP = "viridis_r"       # bright = low loss, dark = high loss
# 40 dB floor, not 20: losses below 40 dB occur only within a few hundred
# metres of the source, so a 20 dB floor spends a fifth of the colour range
# on a region that is never in question.  Starting at 40 dB puts the full
# range across the levels the field actually occupies.
PL_VMIN = 40                # dB
PL_VMAX = 120               # dB
PL_TICKS = [40, 60, 80, 100, 120]
PL_LABEL = "Propagation loss (dB re 1 m)"

SNR_CMAP = "cividis"        # perceptually uniform, colour-blind safe
SNR_VMIN = -20              # dB
SNR_VMAX = 40               # dB
SNR_LABEL = "SNR (dB)"

PD_CMAP = "magma"           # perceptually uniform; dark = 0, yellow = 1
PD_VMIN = 0.0
PD_VMAX = 1.0
PD_LABEL = "Detection probability $P_d$"

# Minimum font size embedded in generated graphics. Several manuscript
# panels are placed as subfigures and therefore down-scaled in LaTeX; keep
# the source graphics comfortably larger than the nominal 8 pt print
# minimum so tick labels remain readable in the compiled PDF.
MIN_PRINT_FONT_SIZE = 8.0   # the caption size (footnotesize in the 10 pt two-column journal build), E. Clark 11 Sep 2026


# Map axes are UTM offsets from the domain's south-west corner (E_0, N_0),
# which each caption states; the figures never show absolute UTM values.
EASTING_LABEL = "Relative easting (km)"
NORTHING_LABEL = "Relative northing (km)"

# One marker style for the platform start (triangle) and the source (star) in every figure: white edge on both, same
# sizes everywhere.
MARKER_START = dict(marker="^", s=45, color=COLORS["platform"], edgecolors="white", linewidths=0.5, zorder=5)
MARKER_SOURCE = dict(marker="*", s=90, color=COLORS["source"], edgecolors="white", linewidths=0.5, zorder=6)
# The same styles for ax.plot-based markers (3D axes have no scatter edge control worth using).
MARKER_START_PLOT = dict(marker="^", ms=6, color=COLORS["platform"], markeredgecolor="white", markeredgewidth=0.5, linestyle="none")
MARKER_SOURCE_PLOT = dict(marker="*", ms=9, color=COLORS["source"], markeredgecolor="white", markeredgewidth=0.5, linestyle="none")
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

    Follows the rules in ``FIGURE_RULES.md``:
    - fonts at final print size (8 pt labels / 7 pt ticks): panels are
      designed at slot width and included at natural size, never rescaled
    - pdf.fonttype / ps.fonttype = 42 so that IEEE PDF eXpress does not
      reject the paper for embedded Type 3 fonts
    - sparse low-weight gridlines so no chart-junk
    """
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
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


def _enforce_publication_fonts(fig: plt.Figure) -> None:
    """Raise tiny hard-coded text in legacy panels before saving.

    A few older figure scripts set ``fontsize=6``--``8`` explicitly. Those
    values are too small once the PDF is placed as a manuscript subfigure.
    Rather than relying on every script to remember the print-size rule,
    normalise all text objects at save time.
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


def save_fig(fig: plt.Figure, name: str, also_thesis: bool = True) -> None:
    """Save figure to output/ and optionally to the thesis figure directory."""
    _enforce_publication_fonts(fig)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / f"{name}.{ext}")
    print(f"  Saved → {FIGURE_DIR / name}.pdf/.png")

    if also_thesis and THESIS_FIGURE_DIR.exists():
        for ext in ("pdf", "png"):
            fig.savefig(THESIS_FIGURE_DIR / f"{name}.{ext}")
        print(f"  Copied → {THESIS_FIGURE_DIR / name}.pdf/.png")


def save_panel(
    fig: plt.Figure,
    group: str,
    name: str,
    also_thesis: bool = True,
    tight: bool = False,
) -> None:
    """Save a single standalone figure into ``output/<group>/<name>.pdf/png``.

    This is the preferred method for Paper A: each panel is its own
    independent figure (no multi-panel composites).  LaTeX ``\\subfigure``
    handles the layout.
    """
    _enforce_publication_fonts(fig)
    panel_dir = FIGURE_DIR / group
    panel_dir.mkdir(parents=True, exist_ok=True)

    # bbox_inches=None would fall back to rcParams; pass "tight" only on
    # request so the default save is exactly the designed figsize.
    kw = {"bbox_inches": "tight"} if tight else {}
    for ext in ("pdf", "png"):
        fig.savefig(panel_dir / f"{name}.{ext}", **kw)
    print(f"  Saved → {panel_dir / name}.pdf/.png")

    if also_thesis and THESIS_FIGURE_DIR.exists():
        thesis_dir = THESIS_FIGURE_DIR / group
        thesis_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(thesis_dir / f"{name}.{ext}", **kw)


def save_panels(
    fig: plt.Figure,
    name: str,
    panel_labels: list[str] | None = None,
    also_thesis: bool = True,
) -> None:
    """Save each axes in *fig* as a separate single-panel figure.

    Creates a sub-directory ``output/<name>/`` containing one PDF+PNG per panel.
    If *panel_labels* is given, files are named ``<label>.pdf``; otherwise
    ``panel_0.pdf``, ``panel_1.pdf``, etc.

    .. deprecated:: Use :func:`save_panel` with individual figures instead.
    """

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
        # Pad slightly
        extent = extent.expanded(1.08, 1.08)
        for ext in ("pdf", "png"):
            fig.savefig(panel_dir / f"{label}.{ext}", bbox_inches=extent)
        if thesis_dir:
            fig.savefig(thesis_dir / f"{label}.pdf", bbox_inches=extent)
    print(f"  Panels → {panel_dir}/")


def new_figure(
    width: float = JASA_DOUBLE_COL,
    height: float | None = None,
    nrows: int = 1,
    ncols: int = 1,
    **kwargs,
):
    """Create a new figure with JASA-appropriate sizing."""
    if height is None:
        height = width * 0.618  # golden ratio
    apply_style()
    return plt.subplots(nrows, ncols, figsize=(width, height), **kwargs)
