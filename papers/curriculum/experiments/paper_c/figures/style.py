"""Shared style for the Paper C figures: the MARLIN paper's style module plus Paper C colours.

Print-size rule: every figure is designed at the width it is printed at (TEXT_WIDTH_IN for a figure*,
COLUMN_WIDTH_IN for a one-column figure) and included at natural size, never rescaled, so a font size in the script
is the printed size. ``save`` enforces the floor rather than relying on each script to remember it: no text below
MIN_TEXT_PT, tick labels no smaller than MIN_TICK_PT. It saves at the exact designed size (no tight bounding box,
which would change the width) and warns about overlapping text and anything off the page.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (every location; see paths.py)
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.axes._base import _AxesBase  # secondary axes derive from this, not from Axes
from matplotlib.legend import Legend
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "experiments" / "paper_a" / "figures"))
sys.path.insert(0, str(REPO / "experiments" / "paper_c"))
sys.path.insert(0, str(REPO / "experiments" / "paper_b" / "configs"))

from fig_style import (  # noqa: E402,F401
    COLORS, COLUMN_WIDTH_IN, MIN_PRINT_FONT_SIZE, TEXT_WIDTH_IN, PL_CMAP, PL_VMIN, PL_VMAX, PL_LABEL, PL_TICKS,
    MARKER_START, MARKER_SOURCE, MARKER_START_PLOT, MARKER_SOURCE_PLOT, PATH_RED, depth_axis_km,
)
from fig_style import apply_style as _apply_base_style  # noqa: E402

import os as _os
# PAPERC_FIG_OUT redirects all output (paper-revision kit: regenerate into scratch, inspect, then copy in).
OUT = paths.FIG_OUT
PAPER_B = REPO / "experiments" / "paper_b"
PAPER_C = REPO / "experiments" / "paper_c"

#: Printed font floors (pt) at the figure's natural size: 8 pt for every label, title, legend and annotation, 7 pt
#: allowed for tick labels only.
MIN_TEXT_PT = float(MIN_PRINT_FONT_SIZE)
MIN_TICK_PT = 8.0

#: Site classes: one fixed hue each (identity), never cycled.
CLASS_COLORS = {"deep": COLORS["primary"], "shelf": COLORS["warning"], "shallow": COLORS["secondary"]}
CLASS_LABEL = {"deep": "Deep", "shelf": "Shelf", "shallow": "Shallow"}
#: The four curriculum axes.
AXIS_COLORS = {"spatial": COLORS["neutral"], "acoustic": COLORS["primary"], "realism": COLORS["warning"], "site": COLORS["success"]}
STAGE_AXIS = {"S1": "spatial", "S2": "spatial", "S3": "spatial", "S4": "acoustic", "S4b": "realism",
              "R1": "realism", "R2": "realism", "R3": "realism", "M1": "site", "M2": "site"}
DIRECT_COLOR = COLORS["danger"]
INK = "#222222"
MUTED = "#6C757D"


def apply_style() -> None:
    """The paper's style, with the Paper C print floor: legends at 8 pt and Times-like mathematics (one family)."""
    _apply_base_style()
    mpl.rcParams.update({
        "font.size": MIN_TEXT_PT,
        "axes.labelsize": MIN_TEXT_PT,
        "axes.titlesize": MIN_TEXT_PT,
        "legend.fontsize": MIN_TEXT_PT,
        "legend.title_fontsize": MIN_TEXT_PT,
        "figure.titlesize": MIN_TEXT_PT,
        "xtick.labelsize": MIN_TICK_PT,
        "ytick.labelsize": MIN_TICK_PT,
        "mathtext.fontset": "stix",  # Times-like, so the mathematics matches the Times New Roman text
        "savefig.bbox": "standard",  # the page is exactly the designed figure size
    })


def _all_axes(fig) -> list[Axes]:
    """Every Axes in the figure, including inset, secondary and colour-bar axes."""
    return [a for a in fig.findobj(lambda o: isinstance(o, _AxesBase))]


def _axis_objects(ax: Axes) -> list:
    return [getattr(ax, n) for n in ("xaxis", "yaxis", "zaxis") if hasattr(ax, n)]


def _drawn_ticks(axis) -> list:
    """The ticks the axis actually draws (inside the view interval)."""
    try:
        return list(axis._update_ticks())  # noqa: SLF001  (what Axis.draw uses)
    except Exception:  # pragma: no cover - fallback for other Matplotlib versions
        return list(axis.get_major_ticks()) + list(axis.get_minor_ticks())


def _tick_texts(fig) -> set[int]:
    ids: set[int] = set()
    for ax in _all_axes(fig):
        for axis in _axis_objects(ax):
            for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
                ids.add(id(tick.label1))
                ids.add(id(tick.label2))
            ids.add(id(axis.get_offset_text()))
    return ids


def _visible(t: Text) -> bool:
    if not t.get_visible() or not t.get_text().strip():
        return False
    a = t.axes
    return a is None or a.get_visible()


def enforce_font_floor(fig) -> list[str]:
    """Raise every text element below the print floor; return a description of each change.

    Tick labels (and axis offset text) are raised to MIN_TICK_PT through the axis tick parameters, so ticks created
    on a later draw also obey; every other text (axis labels, titles, legends, annotations, colour-bar labels) is
    raised to MIN_TEXT_PT.
    """
    fig.draw_without_rendering()
    changes: list[str] = []
    for ax in _all_axes(fig):
        for axis in _axis_objects(ax):
            for which, ticks in (("major", axis.get_major_ticks()), ("minor", axis.get_minor_ticks())):
                sizes = [t.label1.get_fontsize() for t in ticks] + [t.label2.get_fontsize() for t in ticks]
                if sizes and min(sizes) < MIN_TICK_PT - 1e-9:
                    axis.set_tick_params(which=which, labelsize=MIN_TICK_PT)
                    changes.append(f"{type(axis).__name__} {which} tick labels {min(sizes):g} -> {MIN_TICK_PT:g} pt")
            off = axis.get_offset_text()
            if off.get_fontsize() < MIN_TICK_PT - 1e-9:
                off.set_fontsize(MIN_TICK_PT)
    ticks = _tick_texts(fig)
    for t in fig.findobj(match=Text):
        if id(t) in ticks or not t.get_text().strip():
            continue
        if t.get_fontsize() < MIN_TEXT_PT - 1e-9:
            changes.append(f"text {t.get_text()[:40]!r} {t.get_fontsize():g} -> {MIN_TEXT_PT:g} pt")
            t.set_fontsize(MIN_TEXT_PT)
    fig.draw_without_rendering()
    return changes


def _drawn_texts(fig) -> list[tuple[Text, bool]]:
    """(text, is_tick_label) for every text that is drawn and non-empty."""
    out: list[tuple[Text, bool]] = []
    tick_ids: set[int] = set()
    for ax in _all_axes(fig):
        if not ax.get_visible():
            continue
        for axis in _axis_objects(ax):
            if not axis.get_visible():
                continue
            for tick in _drawn_ticks(axis):
                for lab in (tick.label1, tick.label2):
                    if _visible(lab):
                        out.append((lab, True))
            tick_ids |= {id(t.label1) for t in axis.get_major_ticks() + axis.get_minor_ticks()}
            tick_ids |= {id(t.label2) for t in axis.get_major_ticks() + axis.get_minor_ticks()}
    for t in fig.findobj(match=Text):
        if id(t) in tick_ids or not _visible(t):
            continue
        out.append((t, False))
    return out


def layout_report(fig) -> dict:
    """Smallest font sizes, overlapping text pairs and anything outside the page, at the saved size."""
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    texts = _drawn_texts(fig)
    boxes = []
    for t, is_tick in texts:
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        boxes.append((t, is_tick, bb))
    min_tick = min((t.get_fontsize() for t, k, _ in boxes if k), default=float("nan"))
    min_text = min((t.get_fontsize() for t, k, _ in boxes if not k), default=float("nan"))
    tol = 0.5  # px
    overlaps, rotated = [], []
    if boxes:
        arr = np.array([[b.x0 + tol, b.y0 + tol, b.x1 - tol, b.y1 - tol] for *_, b in boxes])
        for i in range(len(boxes)):
            o = (arr[i + 1:, 0] < arr[i, 2]) & (arr[i + 1:, 2] > arr[i, 0]) & (arr[i + 1:, 1] < arr[i, 3]) & (arr[i + 1:, 3] > arr[i, 1])
            for j in np.nonzero(o)[0] + i + 1:
                pair = (boxes[i][0].get_text(), boxes[j][0].get_text())
                # an oblique text's box is the axis-aligned hull of the rotated glyphs, so a hit there is only a candidate
                oblique = any(t.get_rotation() % 90 for t in (boxes[i][0], boxes[j][0]))
                (rotated if oblique else overlaps).append(pair)
    outside = [t.get_text() for t, _, b in boxes if b.x0 < -tol or b.y0 < -tol or b.x1 > W + tol or b.y1 > H + tol]
    for leg in fig.findobj(match=Legend):
        if leg.get_visible():
            b = leg.get_window_extent(r)
            if b.x0 < -tol or b.y0 < -tol or b.x1 > W + tol or b.y1 > H + tol:
                outside.append("<legend>")
    for ax in fig.axes:
        b = ax.get_tightbbox(r)
        if b is not None and (b.x0 < -tol or b.y0 < -tol or b.x1 > W + tol or b.y1 > H + tol):
            outside.append(f"<axes {ax.get_label() or ax.get_title()[:20] or id(ax)}>")
    return {"min_tick_pt": min_tick, "min_text_pt": min_text, "overlaps": overlaps, "rotated": rotated, "outside": outside}


def save(fig, name: str, exts: tuple[str, ...] = ("pdf",), tight: bool = False) -> Path:
    """Enforce the print floor, then save ``OUT/<name>.<ext>`` at the exact designed size.

    ``tight=True`` restores the old cropped save for legacy scripts; it changes the page size, so it is never used
    for a manuscript figure.
    """
    changes = enforce_font_floor(fig)
    for c in changes:
        print("  font floor:", c)
    rep = layout_report(fig)
    w, h = fig.get_size_inches()
    print(f"  {name}: {w:.3f} x {h:.3f} in; smallest text {rep['min_text_pt']:g} pt, smallest tick label {rep['min_tick_pt']:g} pt")
    for a, b in rep["overlaps"]:
        print(f"  WARNING overlapping text: {a[:50]!r} / {b[:50]!r}")
    for a, b in rep["rotated"]:
        print(f"  note: oblique text boxes touch (verify visually): {a[:40]!r} / {b[:40]!r}")
    for o in rep["outside"]:
        print(f"  WARNING outside the page: {o[:60]!r}")
    OUT.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_inches": "tight", "pad_inches": 0.02} if tight else {"bbox_inches": None}
    first = None
    for ext in exts:
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, **kw)
        print("wrote", path)
        first = first or path
    return first


def panel_label(ax, text: str, x: float = 0.0, y: float = 1.02, **kw) -> None:
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=MIN_TEXT_PT, fontweight="bold", color=INK, **kw)


def _kept_axes(ax) -> list:
    """An Axes with its insets (child axes) and twins, which are separate Axes drawn as part of it."""
    out = [ax] + list(getattr(ax, "child_axes", []))
    try:
        out += [t for t in ax._twinned_axes.get_siblings(ax) if t is not ax]  # noqa: SLF001
    except Exception:  # pragma: no cover
        pass
    return out


def save_panels(fig, panels, name: str, exts: tuple[str, ...] = ("pdf", "png"), pad_pt: float = 2.0) -> dict:
    """Save each panel of a laid-out figure as its own file, ``OUT/<name>_<key>.<ext>``, for a LaTeX subfigure.

    By subcaption in its own sub-caption, so no panel letter is drawn in the image. Call after ``save(fig, name)``,
    which enforces the print floor and checks the layout of the whole figure. ``panels`` is a list of ``(key,
    artists)``: the Axes of the panel (their insets and twins come with them; tick labels, axis labels, titles and
    in-axes legends are part of an Axes), plus any colour-bar Axes, figure legend or figure text that belongs to it.
    A key may also be a strip with no letter of its own, such as a shared colour bar or legend, which the manuscript
    includes outside the subfigures.

    The layout is frozen first, everything outside the panel is hidden while it is saved, and the page is the union of
    the panel's tight boxes plus ``pad_pt``; each panel therefore prints at its size in the full figure (natural size,
    no rescaling, so the print floor still holds) and nothing from a neighbour shows. Returns ``{key: (width_in,
    height_in)}`` and prints each size for the subfigure widths.
    """
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    fig.set_layout_engine("none")  # hiding artists must not re-run constrained layout and move the panel
    r = fig.canvas.get_renderer()
    figs = [fig] + list(fig.findobj(lambda o: type(o).__name__ == "SubFigure"))
    hideable = list(_all_axes(fig))
    for f in figs:
        hideable += list(f.legends) + list(f.texts) + list(f.patches) + list(f.lines) + list(f.images)
    hideable = list({id(a): a for a in hideable}.values())
    sizes = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for key, arts in panels:
        arts = list(arts)
        keep = {id(k) for a in arts for k in (_kept_axes(a) if isinstance(a, _AxesBase) else [a])}
        state = [(a, a.get_visible()) for a in hideable]
        try:
            for a in hideable:
                if id(a) not in keep:
                    a.set_visible(False)
            boxes = []
            for a in arts:
                if not isinstance(a, _AxesBase):
                    boxes.append(a.get_window_extent(r))
                    continue
                for k in _kept_axes(a):  # twins and insets count too
                    boxes.append(k.get_tightbbox(r))
                    # axis labels and titles in full: a label wider (or taller) than its axes is not always counted whole
                    for lab in (k.xaxis.label, k.yaxis.label, k.title, getattr(k, "_left_title", None), getattr(k, "_right_title", None)):
                        if lab is not None and lab.get_visible() and lab.get_text().strip():
                            boxes.append(lab.get_window_extent(r))
            bb = Bbox.union([b for b in boxes if b is not None])
            bb = bb.transformed(fig.dpi_scale_trans.inverted()).padded(pad_pt / 72.0)
            for ext in exts:
                fig.savefig(OUT / f"{name}_{key}.{ext}", bbox_inches=bb, pad_inches=0, dpi=300 if ext == "png" else "figure")
        finally:
            for a, v in state:
                a.set_visible(v)
        sizes[key] = (float(bb.width), float(bb.height))
        print(f"  panel {name}_{key}: {bb.width:.3f} x {bb.height:.3f} in")
    return sizes
