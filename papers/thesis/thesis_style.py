"""One figure convention for the whole thesis: sizes, fonts, colours and markers.

Sizes. The thesis text block is 426.8 pt wide. Graphics are drawn at their final
size and included with scale=1, so the sizes below are the printed sizes.
"""
import os
from pathlib import Path

THESIS = Path(__file__).resolve().parent
PAPERS = THESIS.parent
#: Figures and working files; move it with MARLIN_THESIS_OUTPUT.
OUTPUT = Path(os.environ.get("MARLIN_THESIS_OUTPUT", THESIS / "output")).expanduser().resolve()
FIG_ROOT = OUTPUT / "figures"

# ---- sizes (inches) -------------------------------------------------------
TEXT_WIDTH_PT = 426.8
TEXT_WIDTH_IN = TEXT_WIDTH_PT / 72.27          # 5.906 in, full-width figure
GAP_IN = 0.08                                  # gap between panels in a row


def panel_width(n):
    """Width of one panel when n panels share a row of the text block."""
    return (TEXT_WIDTH_IN - (n - 1) * GAP_IN) / n   # 2: 2.91, 3: 1.92, 4: 1.42


# ---- lettering ------------------------------------------------------------
FONT_PT = 9.0          # axis labels, legends, annotations, colour-bar labels
TICK_PT = 8.0          # tick labels; nothing printed below this except
MIN_PT = 8.0           # sub/superscripts, which may fall to 6 pt
RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": FONT_PT,
    "axes.labelsize": FONT_PT,
    "axes.titlesize": FONT_PT,
    "legend.fontsize": TICK_PT,
    "xtick.labelsize": TICK_PT,
    "ytick.labelsize": TICK_PT,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 400,
    "savefig.bbox": None,      # keep the declared figure size exactly
}


def apply():
    import matplotlib as mpl
    mpl.rcParams.update(RC)


# ---- colour maps and limits ----------------------------------------------
PL_CMAP = "viridis_r"          # propagation loss, bright = low loss
PL_VMIN, PL_VMAX = 40.0, 120.0  # dB re 1 m; extend the bar if data exceed it
PL_LABEL = "Propagation loss (dB re 1 m)"
DIFF_CMAP = "RdBu_r"           # any signed difference, centred on zero
SNR_CMAP = "cividis"
PD_CMAP = "magma"
SSP_CMAP = "RdYlBu_r"          # absolute sound speed
BATHY_CMAP = "Blues"

# ---- markers --------------------------------------------------------------
INK = "#222222"
SOURCE_COLOR = "#D81B60"
MARKER_SOURCE = dict(marker="*", s=90, color=SOURCE_COLOR, edgecolors="white",
                     linewidths=0.6, zorder=10)        # the source: a star
MARKER_START = dict(marker="^", s=45, color=INK, edgecolors="white",
                    linewidths=0.6, zorder=10)         # platform start: triangle
CAPTURE = dict(edgecolor=INK, facecolor="none", linestyle="--", linewidth=0.9)
POLICY_COLOR = "#d62728"       # path or curve of a trained policy

# reference (non-learned) strategies: neutral, told apart by dash pattern
REFERENCE_COLOR = "#8C8C8C"
REFERENCE_DASH = {
    "lawnmower": (0, (5, 2)),
    "spiral": (0, (1, 1.5)),
    "expanding_square": (0, (4, 1.5, 1, 1.5)),
    "random_search": (0, (3, 1, 1, 1, 1, 1)),
}
RANDOM_WALK = dict(color="#4D4D4D", linestyle="-.")
DIRECT_TRANSIT = dict(color=INK, linestyle="-")
ORACLE = dict(color="black", linestyle="--")

# ---- site groups (Chapter 6 has four; Chapter 4 merges the two shelves) ----
GROUP = {
    "deep":         dict(color="#869AE3", marker="o"),
    "sand_shelf":   dict(color="#E8A03D", marker="s"),
    "gravel_shelf": dict(color="#7F3D1F", marker="p"),
    "shallow":      dict(color="#6C761E", marker="D"),
    "shelf":        dict(color="#E8A03D", marker="s"),   # Chapter 4 class
}
# Triangle-up is reserved for the platform start, so no site group uses it.

# ---- curriculum stages (Chapter 6) ----------------------------------------
STAGE = {"S0": "#8A8A8A", "S1": "#3F3F3F", "S2": "#2CA58D", "S3": "#0072B2",
         "S4A": "#5B21B6", "S4B": "#AA3377", "ablation": "#D55E00"}

# ---- ATL3 regimes (Chapter 5) ---------------------------------------------
REGIME = {"cold": "#2166AC", "neutral": "#6C757D", "warm": "#B2182B"}
