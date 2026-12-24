"""Figures of the nine-site fidelity comparison (Fig. 7 of the paper and the
figures of the supplement's fidelity section).

  app_fidelity_sites      median absolute difference in propagation loss from
                          the Range-dependent setting, per site, frequency and
                          setting, beside the Range-dependent loss itself
                          (Fig. 7)
  app_fidelity_relief     the seabed term against the relief of each slice,
                          for the database sediment and for medium sand
  app_fidelity_hist       the signed difference at every site, the three
                          frequencies together
  app_fidelity_quad       the signed difference against range at ATL3 at 10
                          and 20 Hz
  app_multislice_<slug>   per site: the Range-independent inputs (median
                          profile, flat seabed) and field, and the four
                          longest slices with their sound-speed field and
                          Range-dependent field at 10 and 20 Hz

Reads the stored results of the fidelity-sites step (``fidelity_sites.json``,
``<slug>.npz``, ``<slug>_slices.npz``) and of the fidelity-relief step
(``relief.json``; its figure is skipped when the file is missing) in
``fidelity_sites``. Writes the figures to the output directory and the numbers
the multislice captions quote to ``fidelity_sites/multislice_captions.json``.

Light: redraws from stored results; no propagation solves.

    python -m experiments.paper_a run fig-fidelity [--only sites|hist|quad|multislice|relief] [--sites slug ...]
"""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

from .. import paths
from ..fidelity import site_statistics as fs
from ..sites import SITES
from ..style import (
    PL_CMAP,
    PL_LABEL,
    PL_TICKS,
    PL_VMAX,
    PL_VMIN,
    TEXT_WIDTH_IN,
    COLUMN_WIDTH_IN,
    apply_style,
    enforce_publication_fonts,
    save_fig,
)

_DATA = fs.OUT
_FONT = 8
_FREQS = ["10", "15", "20"]
_CLASSES = [
    ("Shallow", ["north_sea", "yellow_sea", "persian_gulf"]),
    ("Shelf", ["celtic_sea", "grand_banks", "nw_australia"]),
    ("Deep", ["atl3", "ne_pacific", "indian_ocean"]),
]
_NAMES = {slug: name for name, slug, *_ in SITES}
_SPH_LABEL = "Spherical spreading model $-$ range-dependent model"
_RI_LABEL = "Range-independent model $-$ range-dependent model"
_C_SPH, _C_RI = "#e08a3c", "#3b82c4"
_CAP_DB = 30.0
#: Losses above this depend on the absorbing layer and are not relied upon.
_RELIABLE_PL_DB = 145.0


def _load_json() -> dict:
    return json.loads((_DATA / "fidelity_sites.json").read_text())


def _fig_sites(summary: dict, split: bool = False) -> None:
    """Fig. 7: the two settings' median difference from Range-dependent, beside the
    Range-dependent loss itself, which says whether that difference matters.

    With ``split`` every panel has its own colour bar and is also saved as its
    own file, ``app_fidelity_sites_a`` to ``_c`` (the left, centre and right
    thirds of the same figure, so that LaTeX subfigures placed side by side at
    their natural size reproduce it)."""
    sites = [s for _, group in _CLASSES for s in group]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(TEXT_WIDTH_IN, 0.57 * TEXT_WIDTH_IN),
        sharey=True,
        gridspec_kw={"wspace": 0.07, "left": 0.225, "right": 0.988, "top": 0.915, "bottom": 0.185},
    )
    im = imr = None
    # A median at the solver's numerical maximum (the pressure floor of 1e-20,
    # i.e. 400 dB plus cylindrical spreading to the last range step) means the
    # range-dependent field has decayed at more than half of the geometries. The
    # differences in (a) and (b) are then measured against that floor, so the
    # cell is printed n/a and greyed in every panel, not only in (c).
    decayed = np.zeros((len(sites), len(_FREQS)), bool)
    for i, slug in enumerate(sites):
        d = np.load(_DATA / f"{slug}.npz")
        cap = 400.0 + 10.0 * np.log10(d["r_last"])
        decayed[i] = (d["rd"] >= cap - 1.0).mean(axis=0) > 0.5
    for ax, (title, key) in zip(
        axes,
        ((_SPH_LABEL, "sph"), (_RI_LABEL, "ri"), ("Range-dependent model\npropagation loss", None)),
        strict=True,
    ):
        if key is None:
            M = np.array(
                [
                    [summary[s]["by_frequency"][f]["median_rd_loss_db"] for f in _FREQS]
                    for s in sites
                ]
            )
            Mm = np.ma.masked_where(decayed, M)
            cmap_r = plt.get_cmap(PL_CMAP).copy()  # same scale as the other loss plots
            cmap_r.set_bad("0.82")
            imr = ax.imshow(Mm, cmap=cmap_r, vmin=PL_VMIN, vmax=PL_VMAX, aspect="auto")
        else:
            M = np.array(
                [[summary[s]["by_frequency"][f][key]["median_abs"] for f in _FREQS] for s in sites]
            )
            cmap_d = plt.get_cmap("Blues").copy()
            cmap_d.set_bad("0.82")
            im = ax.imshow(
                np.ma.masked_where(decayed, np.minimum(M, _CAP_DB)),
                cmap=cmap_d, vmin=0, vmax=_CAP_DB, aspect="auto",
            )
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                dark = (
                    v > 0.6 * _CAP_DB if key is not None else v > 95.0
                )  # viridis_r is dark above about 95 dB
                txt = f"{v:.1f}" if (key is not None and v < 10.0) else f"{v:.0f}"
                if decayed[i, j]:
                    txt, dark = "n/a", False
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=_FONT,
                    color="white" if dark else "0.15",
                )
        if key is None:
            # Medians above the reliable limit depend on the absorbing layer:
            # hatched, so that a 123 dB and a 333 dB cell no longer read alike.
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if M[i, j] > _RELIABLE_PL_DB and not decayed[i, j]:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, fill=False,
                                                   hatch="///", edgecolor="0.85", lw=0.0))
        ax.set_xticks(range(3), [f"{f} Hz" for f in _FREQS])
        ax.set_yticks(range(len(sites)), [_NAMES[s] for s in sites])
        ax.set_title(title.replace(" $-$ ", "\n$-$ "), fontsize=_FONT, pad=4)
        ax.tick_params(length=0, labelsize=_FONT)
        for k in (3, 6):
            ax.axhline(k - 0.5, color="white", lw=2.5)
            ax.axhline(k - 0.5, color="0.2", lw=0.8)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(sites), 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.6)
    pos = axes[0].get_position()
    lax = fig.add_axes([0.0, pos.y0, 0.05, pos.height])  # class brackets at the left edge
    lax.set_ylim(axes[0].get_ylim())
    lax.set_xlim(0, 1)
    lax.axis("off")
    row = 0
    for name, group in _CLASSES:
        y0, y1 = row - 0.4, row + len(group) - 0.6
        lax.plot([0.70, 0.70], [y0, y1], color="0.2", lw=1.0)
        lax.plot([0.70, 0.85], [y0, y0], color="0.2", lw=1.0)
        lax.plot([0.70, 0.85], [y1, y1], color="0.2", lw=1.0)
        lax.text(
            0.40,
            0.5 * (y0 + y1),
            name,
            rotation=90,
            ha="center",
            va="center",
            fontsize=_FONT,
            fontweight="bold",
        )
        row += len(group)
    p0, p1, p2 = (axes[k].get_position() for k in range(3))
    spans = [(p0, p0), (p1, p1)] if split else [(p0, p1)]
    for pa, pb in spans:
        cax = fig.add_axes([pa.x0, 0.095, pb.x1 - pa.x0, 0.030])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max")
        cb.set_label(
            "Median $|\\Delta$PL$|$ (dB)"
            if split
            else "Median $|\\Delta$PL$|$ from the range-dependent model (dB)",
            fontsize=_FONT,
            labelpad=2,
        )
        cb.set_ticks([0, 10, 20, 30])
        cb.ax.tick_params(labelsize=_FONT)
    cax2 = fig.add_axes([p2.x0, 0.095, p2.x1 - p2.x0, 0.030])
    cb2 = fig.colorbar(imr, cax=cax2, orientation="horizontal", extend="max")
    cb2.set_label(
        "Median " + PL_LABEL.replace("Propagation loss", "propagation loss"),
        fontsize=_FONT,
        labelpad=2,
    )
    cb2.set_ticks(PL_TICKS)
    cb2.ax.tick_params(labelsize=_FONT)
    # The detection limit of the search task on the loss scale.
    cb2.ax.axvline(_DETECT_PL_DB, color="white", lw=1.6)
    cb2.ax.axvline(_DETECT_PL_DB, color="0.1", lw=0.8, ls="--")
    if not split:
        save_fig(fig, "app_fidelity_sites")
        plt.close(fig)
        return
    # The three thirds, cut halfway across the gaps between the panels.
    enforce_publication_fonts(fig)
    w, h = fig.get_size_inches()
    cuts = [0.0, 0.5 * (p0.x1 + p1.x0), 0.5 * (p1.x1 + p2.x0), 1.0]
    for letter, x0, x1 in zip("abc", cuts[:-1], cuts[1:], strict=True):
        box = Bbox.from_extents(x0 * w, 0.0, x1 * w, h)
        for ext in ("pdf", "png"):
            fig.savefig(paths.OUTPUT / f"app_fidelity_sites_{letter}.{ext}", bbox_inches=box)
        print(
            f"  Saved → {paths.OUTPUT / f'app_fidelity_sites_{letter}'}.pdf/.png ({(x1 - x0) * w:.3f} in wide)"
        )
    plt.close(fig)




def _fig_sites_combined(summary: dict) -> None:
    """Main-text figure: the two faster models' median |dPL| (a, b, one shared
    colour scale), the range-dependent loss (c) and the detection agreement of
    both faster models (d), as five heatmaps sharing one column of site names,
    one page wide. Saved as ``app_fidelity_sites_all``."""
    font = 7
    sites = [s for _, group in _CLASSES for s in group]
    n = len(sites)
    decayed = np.zeros((n, len(_FREQS)), bool)
    for i, slug in enumerate(sites):
        d = np.load(_DATA / f"{slug}.npz")
        cap = 400.0 + 10.0 * np.log10(d["r_last"])
        decayed[i] = (d["rd"] >= cap - 1.0).mean(axis=0) > 0.5
    agree = {s: detection_agreement(s) for s in sites}

    W, H = TEXT_WIDTH_IN, 3.50
    fig = plt.figure(figsize=(W, H))
    left, mw, small, big = 1.38, 0.955, 0.06, 0.30  # inches
    xs, x = [], left
    for k in range(5):
        xs.append(x)
        x += mw + (small if k in (0, 3) else big)
    y0, mh = 1.00, 1.80  # bottom and height of the maps, inches

    def axis(k):
        return fig.add_axes([xs[k] / W, y0 / H, mw / W, mh / H])

    def cells(ax, M, txt_of, dark_of, faint=None):
        for i in range(n):
            for j in range(len(_FREQS)):
                t = txt_of(i, j)
                if faint is not None and faint[i, j]:
                    colour = "0.55"  # invalid: greyed, as the cell behind it
                elif dark_of(i, j):
                    colour = "white"
                else:
                    colour = "0.15"
                ax.text(j, i, t, ha="center", va="center", fontsize=font, color=colour)

    def frame(ax, title, ylabels):
        ax.set_xticks(range(3), _FREQS)
        ax.set_xlabel("Frequency (Hz)", fontsize=font, labelpad=1.5)
        ax.set_yticks(range(n), [_NAMES[s] for s in sites] if ylabels else [])
        ax.set_title(title, fontsize=font, pad=3)
        ax.tick_params(length=0, labelsize=font)
        for k in (3, 6):
            ax.axhline(k - 0.5, color="white", lw=2.2)
            ax.axhline(k - 0.5, color="0.2", lw=0.7)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.5)

    axes = []
    # Range-dependent loss, needed first: cells where it has decayed (n/a) or
    # exceeds the reliable limit are invalid in (a)-(c) and drawn as flat grey.
    M_rd = np.array([[summary[s]["by_frequency"][f]["median_rd_loss_db"] for f in _FREQS] for s in sites])
    unreliable = (M_rd > _RELIABLE_PL_DB) & ~decayed
    invalid = decayed | unreliable
    grey = "0.88"
    # (a), (b): median |dPL|, one scale.
    cmap_d = plt.get_cmap("Blues").copy()
    cmap_d.set_bad(grey)
    im_d = None
    for k, (key, title) in enumerate(
        (("sph", "(a) Spherical\nspreading"),
         ("ri", "(b) Range-\nindependent"))
    ):
        ax = axis(k)
        M = np.array([[summary[s]["by_frequency"][f][key]["median_abs"] for f in _FREQS] for s in sites])
        im_d = ax.imshow(np.ma.masked_where(invalid, np.minimum(M, _CAP_DB)), cmap=cmap_d,
                         vmin=0, vmax=_CAP_DB, aspect="auto")
        cells(ax, M,
              lambda i, j, M=M: "n/a" if decayed[i, j] else (f"{M[i, j]:.1f}" if M[i, j] < 10 else f"{M[i, j]:.0f}"),
              lambda i, j, M=M: M[i, j] > 0.6 * _CAP_DB, faint=invalid)
        frame(ax, title, k == 0)
        axes.append(ax)
    # (c): range-dependent loss.
    ax = axis(2)
    M = M_rd
    cmap_r = plt.get_cmap(PL_CMAP).copy()
    cmap_r.set_bad(grey)
    im_r = ax.imshow(np.ma.masked_where(invalid, M), cmap=cmap_r, vmin=PL_VMIN, vmax=PL_VMAX, aspect="auto")
    cells(ax, M,
          lambda i, j: "n/a" if decayed[i, j] else (f">{_RELIABLE_PL_DB:.0f}" if unreliable[i, j] else f"{M[i, j]:.0f}"),
          lambda i, j: M[i, j] > 80.0, faint=invalid)
    frame(ax, "(c) Range-dependent\nloss", False)
    axes.append(ax)
    # (d): detection agreement, both faster models.
    im_a = None
    for k, (key, title) in zip((3, 4), (("sph", "Spherical\nspreading"), ("ri", "Range-\nindependent"))):
        ax = axis(k)
        A = 100.0 * np.array([[agree[s][f][key]["agree"] for f in _FREQS] for s in sites])
        im_a = ax.imshow(A, cmap="Greens", vmin=50.0, vmax=100.0, aspect="auto")
        cells(ax, A, lambda i, j, A=A: f"{A[i, j]:.0f}", lambda i, j, A=A: A[i, j] > 85.0)
        frame(ax, title, False)
        axes.append(ax)
    xd = 0.5 * (xs[3] + xs[4] + mw) / W
    top = (y0 + mh + 0.36) / H
    fig.text(xd, top, "(d) Same detection outcome\nas range-dependent", ha="center", va="bottom", fontsize=font)
    xab = 0.5 * (xs[0] + xs[1] + mw) / W
    fig.text(xab, top, "Median difference $|\\Delta$PL$|$\nfrom range-dependent", ha="center", va="bottom", fontsize=font)

    # Class brackets left of the site names.
    pos = axes[0].get_position()
    lax = fig.add_axes([0.0, pos.y0, 0.035, pos.height])
    lax.set_ylim(axes[0].get_ylim())
    lax.set_xlim(0, 1)
    lax.axis("off")
    row = 0
    for name, group in _CLASSES:
        a0, a1 = row - 0.4, row + len(group) - 0.6
        lax.plot([0.75, 0.75], [a0, a1], color="0.2", lw=0.9)
        lax.plot([0.75, 0.92], [a0, a0], color="0.2", lw=0.9)
        lax.plot([0.75, 0.92], [a1, a1], color="0.2", lw=0.9)
        lax.text(0.35, 0.5 * (a0 + a1), name, rotation=90, ha="center", va="center",
                 fontsize=font, fontweight="bold")
        row += len(group)

    # Colour bars under each group.
    def cbar(k0, k1, im, label, ticks, extend):
        x0, x1 = xs[k0], xs[k1] + mw
        cax = fig.add_axes([x0 / W, 0.42 / H, (x1 - x0) / W, 0.07 / H])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend=extend)
        cb.set_label(label, fontsize=font, labelpad=1.5)
        cb.set_ticks(ticks)
        cb.ax.tick_params(labelsize=font, length=2)
        return cb

    cbar(0, 1, im_d, "Median $|\\Delta$PL$|$ (dB)", [0, 10, 20, 30], "max")
    cb = cbar(2, 2, im_r, "Median reference PL (dB)", [40, 80, 120], "max")
    cb.ax.axvline(_DETECT_PL_DB, color="white", lw=1.4)
    cb.ax.axvline(_DETECT_PL_DB, color="0.1", lw=0.7, ls="--")
    cbar(3, 4, im_a, "Percentage of agreeing pairs", [50, 75, 100], "min")
    enforce_publication_fonts(fig)
    for ext in ("pdf", "png"):
        fig.savefig(paths.OUTPUT / f"app_fidelity_sites_all.{ext}")
    print(f"  Saved → {paths.OUTPUT / 'app_fidelity_sites_all'}.pdf/.png")
    plt.close(fig)

#: Detection limit of the search task: SL 190 - NL 90 - DT 10 dB.
_DETECT_PL_DB = fs.DETECT_PL_DB


def detection_agreement(slug: str) -> dict:
    """Per frequency, the share of valid geometries at which each faster model
    gives the same detection outcome (loss at or below the detection limit) as
    the range-dependent model, with its false detections and misses."""
    d = np.load(_DATA / f"{slug}.npz")
    ok = d["ok"].astype(bool)
    out = {}
    for j, f in enumerate(_FREQS):
        rd = d["rd"][ok, j] <= _DETECT_PL_DB
        out[f] = {"rd_fraction": float(rd.mean())}
        for m in ("sph", "ri"):
            x = d[m][ok, j] <= _DETECT_PL_DB
            out[f][m] = {
                "agree": float((x == rd).mean()),
                "false_detection": float((x & ~rd).mean()),
                "miss": float((~x & rd).mean()),
            }
    return out


def _fig_detect() -> None:
    """Panel (d) of the site figure: detection agreement with the range-dependent
    model, sites against frequency, for spherical spreading and the
    range-independent model side by side. Saved as ``app_fidelity_sites_d``."""
    sites = [s for _, group in _CLASSES for s in group]
    agree = {s: detection_agreement(s) for s in sites}
    (_DATA / "detection_agreement.json").write_text(json.dumps(agree, indent=1))
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(COLUMN_WIDTH_IN, 3.75),
        sharey=True,
        gridspec_kw={"wspace": 0.06, "left": 0.425, "right": 0.955, "top": 0.89, "bottom": 0.27},
    )
    im = None
    for ax, (title, key) in zip(
        axes, (("Spherical\nspreading", "sph"), ("Range-\nindependent", "ri")), strict=True
    ):
        M = 100.0 * np.array([[agree[s][f][key]["agree"] for f in _FREQS] for s in sites])
        im = ax.imshow(M, cmap="Greens", vmin=50.0, vmax=100.0, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=_FONT,
                        color="white" if M[i, j] > 85.0 else "0.15")
        ax.set_xticks(range(3), _FREQS)
        ax.set_xlabel("Frequency (Hz)", fontsize=_FONT, labelpad=2)
        ax.set_yticks(range(len(sites)), [_NAMES[s] for s in sites])
        ax.set_title(title, fontsize=_FONT, pad=4)
        ax.tick_params(length=0, labelsize=_FONT)
        for k in (3, 6):
            ax.axhline(k - 0.5, color="white", lw=2.5)
            ax.axhline(k - 0.5, color="0.2", lw=0.8)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(sites), 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.6)
    pos = axes[0].get_position()
    lax = fig.add_axes([0.0, pos.y0, 0.06, pos.height])
    lax.set_ylim(axes[0].get_ylim())
    lax.set_xlim(0, 1)
    lax.axis("off")
    row = 0
    for name, group in _CLASSES:
        y0, y1 = row - 0.4, row + len(group) - 0.6
        lax.plot([0.70, 0.70], [y0, y1], color="0.2", lw=1.0)
        lax.plot([0.70, 0.85], [y0, y0], color="0.2", lw=1.0)
        lax.plot([0.70, 0.85], [y1, y1], color="0.2", lw=1.0)
        lax.text(0.40, 0.5 * (y0 + y1), name, rotation=90, ha="center", va="center",
                 fontsize=_FONT, fontweight="bold")
        row += len(group)
    p0, p1 = axes[0].get_position(), axes[1].get_position()
    cax = fig.add_axes([p0.x0, 0.135, p1.x1 - p0.x0, 0.024])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="min")
    cb.set_label("Same detection outcome as the\nrange-dependent model (%)",
                 fontsize=_FONT, labelpad=2)
    cb.set_ticks([50, 75, 100])
    cb.ax.tick_params(labelsize=_FONT)
    enforce_publication_fonts(fig)
    for ext in ("pdf", "png"):
        fig.savefig(paths.OUTPUT / f"app_fidelity_sites_d.{ext}")
    print(f"  Saved → {paths.OUTPUT / 'app_fidelity_sites_d'}.pdf/.png")
    plt.close(fig)


_BIN_CENTRE = {
    "0-10 m": 5.0,
    "10-25 m": 17.0,
    "25-50 m": 37.0,
    "50-100 m": 75.0,
    "100-250 m": 175.0,
    "250-9999 m": 450.0,
}
_RELIEF_COLOURS = {
    "north_sea": "#8c6d4f",
    "yellow_sea": "#b8741b",
    "persian_gulf": "#e0a34a",
    "celtic_sea": "#2f6f3e",
    "grand_banks": "#4f9d69",
    "nw_australia": "#7aa24a",
    "atl3": "#2f4e7a",
    "ne_pacific": "#3b82c4",
    "indian_ocean": "#6ea0be",
}
_RELIEF_SHORT = {
    "north_sea": "S. North Sea",
    "yellow_sea": "Yellow Sea",
    "persian_gulf": "Persian Gulf",
    "celtic_sea": "Celtic Sea",
    "grand_banks": "Grand Banks",
    "nw_australia": "NW Australia",
    "atl3": "ATL3",
    "ne_pacific": "NE Pacific",
    "indian_ocean": "C. Indian Ocean",
}
_DEEP = {"atl3", "ne_pacific", "indian_ocean"}


def _fig_relief(freq: str = "15", min_n: int = 10) -> None:
    """Supplement: the seabed term against the relief of each slice, for the two sediment cases."""
    rel = json.loads((_DATA / "relief.json").read_text())
    fig = plt.figure(figsize=(0.92 * TEXT_WIDTH_IN, 0.44 * TEXT_WIDTH_IN))
    axes = [fig.add_axes([0.085, 0.38, 0.435, 0.54]), fig.add_axes([0.545, 0.38, 0.435, 0.54])]
    drawn = {}
    for ax, tag, title in zip(
        axes,
        ("database sediment", "medium sand"),
        ("(a) Sediment from the database", "(b) Medium sand everywhere"),
        strict=True,
    ):
        for slug in _RELIEF_COLOURS:
            rec = rel.get(slug, {}).get(tag, {}).get(freq)
            if not rec or not rec["bins"]:
                continue
            pts = [
                (_BIN_CENTRE[k], v["median_seabed_db"])
                for k, v in rec["bins"].items()
                if v["n"] >= min_n
            ]
            if len(pts) < 2:
                continue
            ls = ":" if slug in _DEEP else "-"
            ax.plot(
                [x for x, _ in pts],
                [max(y, 0.05) for _, y in pts],
                ls,
                color=_RELIEF_COLOURS[slug],
                lw=1.3,
                marker="o",
                ms=3,
                label=_RELIEF_SHORT[slug],
            )
            drawn[slug] = (ls, _RELIEF_COLOURS[slug])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(3, 900)
        ax.set_ylim(0.04, 400)
        ax.set_xlabel("Relief along the slice (m)", fontsize=_FONT, labelpad=2)
        ax.set_title(title, fontsize=_FONT, pad=4)
        ax.tick_params(labelsize=_FONT)
        ax.grid(which="both", alpha=0.25, lw=0.4)
    axes[0].set_ylabel(
        "Median $|\\Delta$PL$|$ from\nflattening the seabed (dB)", fontsize=_FONT, labelpad=2
    )
    axes[1].set_yticklabels([])
    handles = [
        Line2D(
            [],
            [],
            color=_RELIEF_COLOURS[s],
            ls=drawn[s][0],
            lw=1.3,
            marker="o",
            ms=3,
            label=_RELIEF_SHORT[s],
        )
        for s in _RELIEF_COLOURS
        if s in drawn
    ]
    fig.legend(
        handles=handles,
        fontsize=_FONT,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.0),
        ncol=4,
        handlelength=1.8,
        columnspacing=1.2,
    )
    save_fig(fig, "app_fidelity_relief")
    plt.close(fig)


def _fig_hist() -> None:
    """Supplement: the signed difference at every site, the three frequencies together."""
    fig, axes = plt.subplots(
        3,
        3,
        figsize=(TEXT_WIDTH_IN, 0.8 * TEXT_WIDTH_IN),
        gridspec_kw={
            "hspace": 0.55,
            "wspace": 0.3,
            "left": 0.08,
            "right": 0.98,
            "top": 0.91,
            "bottom": 0.08,
        },
    )
    for ax, slug in zip(axes.ravel(), [s for _, g in _CLASSES for s in g], strict=True):
        d = np.load(_DATA / f"{slug}.npz")
        ok = d["ok"]
        rd = d["rd"][ok]
        x_sph = (d["sph"][ok] - rd).ravel()
        x_ri = (d["ri"][ok] - rd).ravel()
        lo = float(np.percentile(np.concatenate([x_sph, x_ri]), 0.5))
        hi = float(np.percentile(np.concatenate([x_sph, x_ri]), 99.5))
        bins = np.linspace(lo, hi, 50)
        ax.hist(x_sph, bins=bins, color=_C_SPH, alpha=0.75, label=_SPH_LABEL)
        ax.hist(x_ri, bins=bins, color=_C_RI, alpha=0.75, label=_RI_LABEL)
        ax.axvline(0.0, color="k", lw=0.8)
        ax.set_title(_NAMES[slug], fontsize=_FONT, pad=3)
        ax.tick_params(labelsize=_FONT)
        ax.grid(alpha=0.25)
    for ax in axes[:, 0]:
        ax.set_ylabel("Geometry–frequency samples", fontsize=_FONT)
    for ax in axes[-1, :]:
        ax.set_xlabel("$\\Delta$PL (dB)", fontsize=_FONT)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=_FONT,
        handlelength=1.2,
        bbox_to_anchor=(0.53, 0.995),
        columnspacing=2.5,
    )
    save_fig(fig, "app_fidelity_hist")
    plt.close(fig)


def _fig_quad() -> None:
    """Supplement: the signed difference against range at ATL3, two settings at 10 and 20 Hz."""
    d = np.load(_DATA / "atl3.npz")
    ok = d["ok"]
    freqs = list(d["freqs"])
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(TEXT_WIDTH_IN, 0.68 * TEXT_WIDTH_IN),
        sharex=True,
        sharey=True,
        gridspec_kw={
            "hspace": 0.3,
            "wspace": 0.08,
            "left": 0.08,
            "right": 0.98,
            "top": 0.94,
            "bottom": 0.09,
        },
    )
    for i, f in enumerate((10.0, 20.0)):
        k = freqs.index(f)
        r_km = d["r_last"][ok, k] / 1000.0
        for j, (key, label, col) in enumerate(
            (("sph", _SPH_LABEL, _C_SPH), ("ri", _RI_LABEL, _C_RI))
        ):
            ax = axes[i, j]
            ax.scatter(
                r_km, d[key][ok, k] - d["rd"][ok, k], s=5, color=col, alpha=0.6, linewidths=0
            )
            ax.axhline(0.0, color="k", lw=0.8)
            ax.set_title(f"{label}, {f:g} Hz", fontsize=_FONT, pad=3)
            ax.tick_params(labelsize=_FONT)
            ax.grid(alpha=0.25)
    for ax in axes[:, 0]:
        ax.set_ylabel("$\\Delta$PL (dB)", fontsize=_FONT)
    for ax in axes[-1, :]:
        ax.set_xlabel("Horizontal range (km)", fontsize=_FONT)
    save_fig(fig, "app_fidelity_quad")
    plt.close(fig)


def _fig_multislice(slug: str) -> dict:
    """Supplement: the Range-independent inputs and field of one site, and its four
    longest slices. Returns the numbers the caption quotes."""
    d = np.load(_DATA / f"{slug}_slices.npz", allow_pickle=True)
    r_km = np.asarray(d["r_km"], dtype=float)
    r_lim = float(r_km.min())  # one shared range axis, clipped at the shortest slice
    z_share = float(d["z_share"])
    d_flat = float(d["d_flat"])
    z_deepest = max(float(np.max(d[f"s{j}_bathy_m"])) for j in range(4))
    z_lim = 1.05 * max(z_deepest, d_flat)
    metres = z_lim < 1000.0
    zf = 1.0 if metres else 1000.0
    zlab = "Depth (m)" if metres else "Depth (km)"
    z_vals = np.asarray(d["z_vals"], dtype=float)
    keep = z_vals <= z_lim
    ss_all = np.concatenate([np.asarray(d[f"s{j}_ss"])[:, keep].ravel() for j in range(4)])
    c_norm = Normalize(vmin=float(np.nanmin(ss_all)), vmax=float(np.nanmax(ss_all)))
    # One loss scale, 40-120 dB, on every section figure of the paper, so the
    # sites can be compared; shallow boxes saturate beyond a few kilometres,
    # which is the result.
    pl_vmax = PL_VMAX
    pl_norm = Normalize(vmin=PL_VMIN, vmax=pl_vmax)

    def _edges(v: np.ndarray, step: float) -> np.ndarray:
        """Cell edges for pcolormesh, also when PyRAM leaves a single row."""
        v = np.asarray(v, dtype=float)
        h = 0.5 * (v[1] - v[0]) if v.size > 1 else 0.5 * step
        return np.concatenate([[v[0] - h], v + h])

    def _pl_mesh(ax, rr_m, zz_m, pl, f):
        lam = 1500.0 / f
        return ax.pcolormesh(
            _edges(rr_m, 2.0 * lam * 4) / 1000.0,
            _edges(zz_m, 0.125 * lam * 2) / zf,
            np.asarray(pl).T,
            cmap=PL_CMAP,
            norm=pl_norm,
            shading="flat",
            rasterized=True,
        )

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 0.66 * TEXT_WIDTH_IN))
    gs = fig.add_gridspec(
        3, 6, left=0.075, right=0.86, top=0.94, bottom=0.09, hspace=0.6, wspace=0.14
    )
    axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(6)] for i in range(3)])
    # Row 1: (empty above the Spherical column) the median profile, then the four slices' sound speed fields.
    axes[0, 0].axis("off")
    ax = axes[0, 1]
    prof = np.asarray(d["profile"], dtype=float)
    ax.plot(prof[keep], z_vals[keep] / zf, color=_C_RI, lw=1.0)
    ax.axhline(d_flat / zf, color="k", ls="--", lw=0.8)
    ax.set_title("Median profile, c (m/s)", fontsize=_FONT, pad=3)
    ax.set_xticks([np.floor(prof[keep].min()), np.ceil(prof[keep].max())])
    ax.set_ylim(z_lim / zf, 0)
    ax.grid(alpha=0.25)
    im_c = None
    for j in range(4):
        ax = axes[0, j + 2]
        rr = np.asarray(d[f"s{j}_ranges_m"]) / 1000.0
        ss = np.asarray(d[f"s{j}_ss"])[:, keep]
        im_c = ax.pcolormesh(
            rr,
            z_vals[keep] / zf,
            ss.T,
            cmap="Purples",
            norm=c_norm,
            shading="auto",
            rasterized=True,
        )
        ax.plot(rr, np.asarray(d[f"s{j}_bathy_m"]) / zf, color="k", lw=0.9)
        ax.set_title(f"Slice {j + 1} ({r_km[j]:.0f} km)", fontsize=_FONT, pad=3)
    # Rows 2-3: the Spherical field, the Range-independent field, then the four Range-dependent fields.
    im_pl = None
    for i, f in enumerate((10, 20)):
        ri_r, ri_z = (
            np.asarray(d[f"ri_f{f}_r_m"], dtype=float),
            np.asarray(d[f"ri_f{f}_z_m"], dtype=float),
        )
        rr_s, zz_s = np.meshgrid(ri_r, ri_z, indexing="ij")
        sph = 20.0 * np.log10(np.maximum(np.hypot(rr_s, zz_s - z_share), 1.0))
        ax = axes[i + 1, 0]
        _pl_mesh(ax, ri_r, ri_z, sph, f)
        ax.axhline(d_flat / zf, color="k", ls="--", lw=0.8)
        ax.set_title(f"{f} Hz", fontsize=_FONT, pad=3)
        ax = axes[i + 1, 1]
        im_pl = _pl_mesh(ax, d[f"ri_f{f}_r_m"], d[f"ri_f{f}_z_m"], d[f"ri_f{f}_pl"], f)
        ax.axhline(d_flat / zf, color="k", ls="--", lw=0.8)
        ax.set_title(f"{f} Hz", fontsize=_FONT, pad=3)
        for j in range(4):
            ax = axes[i + 1, j + 2]
            _pl_mesh(ax, d[f"s{j}_f{f}_r_m"], d[f"s{j}_f{f}_z_m"], d[f"s{j}_f{f}_pl"], f)
            ax.plot(
                np.asarray(d[f"s{j}_ranges_m"]) / 1000.0,
                np.asarray(d[f"s{j}_bathy_m"]) / zf,
                color="k",
                lw=0.9,
            )
            ax.set_title(f"{f} Hz", fontsize=_FONT, pad=3)
    # Group headers over the field rows: one setting per column group.
    p0, p1, p2, p5 = (axes[1, k].get_position() for k in (0, 1, 2, 5))
    y_head = p0.y1 + 0.06
    fig.text(
        0.5 * (p0.x0 + p0.x1),
        y_head,
        "Spherical",
        ha="center",
        va="bottom",
        fontsize=_FONT,
        fontweight="bold",
    )
    fig.text(
        0.5 * (p1.x0 + p1.x1),
        y_head,
        "Range-independent",
        ha="center",
        va="bottom",
        fontsize=_FONT,
        fontweight="bold",
    )
    fig.text(
        0.5 * (p2.x0 + p5.x1),
        y_head,
        "Range-dependent, along slices 1 to 4",
        ha="center",
        va="bottom",
        fontsize=_FONT,
        fontweight="bold",
    )
    for ax in list(axes[0, 2:]) + list(axes[1:, :].ravel()):
        ax.set_xlim(0, r_lim)
    for ax in axes.ravel():
        ax.set_ylim(z_lim / zf, 0)
        ax.tick_params(labelsize=_FONT)
    for ax in list(axes[0, 2:]) + list(axes[1:, 1:].ravel()):
        ax.set_yticklabels([])
    for ax in [axes[0, 1], axes[1, 0], axes[2, 0]]:
        ax.set_ylabel(zlab, fontsize=_FONT, labelpad=1)
    for ax in axes[-1, :]:
        ax.set_xlabel("Range (km)", fontsize=_FONT, labelpad=1)
    for ax in axes[1, :]:
        ax.set_xticklabels([])
    for ax in axes[0, 2:]:
        ax.set_xticklabels([])
    cax_c = fig.add_axes([0.875, 0.70, 0.014, 0.24])
    cb = fig.colorbar(im_c, cax=cax_c)
    cb.set_label("c (m/s)", fontsize=_FONT)
    cb.ax.tick_params(labelsize=_FONT)
    cax_p = fig.add_axes([0.875, 0.09, 0.014, 0.52])
    cb = fig.colorbar(im_pl, cax=cax_p, extend="max")
    cb.set_label(PL_LABEL, fontsize=_FONT)
    cb.ax.tick_params(labelsize=_FONT)
    save_fig(fig, f"app_multislice_{slug}")
    plt.close(fig)
    return {
        "slug": slug,
        "lengths_km": [float(v) for v in r_km],
        "clip_km": r_lim,
        "source_depth_m": z_share,
        "flat_seabed_m": d_flat,
        "pl_vmax_db": pl_vmax,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-fidelity", description=__doc__.split("\n\n")[0]
    )
    ap.add_argument(
        "--only",
        choices=["sites", "hist", "quad", "multislice", "relief"],
        default=None,
        help="draw one figure only (default: all)",
    )
    ap.add_argument(
        "--sites",
        nargs="*",
        default=None,
        help="site slugs of the multislice figures (default: all nine)",
    )
    args = ap.parse_args(argv)
    apply_style()
    plt.rcParams.update(
        {
            "font.size": _FONT,
            "axes.titlesize": _FONT,
            "axes.labelsize": _FONT,
            "xtick.labelsize": _FONT,
            "ytick.labelsize": _FONT,
            "legend.fontsize": _FONT,
        }
    )
    if args.only in (None, "sites"):
        _fig_sites(_load_json())
        _fig_sites(_load_json(), split=True)
        _fig_detect()
        _fig_sites_combined(_load_json())
    if args.only in (None, "hist"):
        _fig_hist()
    if args.only in (None, "quad"):
        _fig_quad()
    if args.only in (None, "relief") and (_DATA / "relief.json").exists():
        _fig_relief()
    if args.only in (None, "multislice"):
        captions = []
        for _, slug, *_ in SITES:
            if args.sites and slug not in args.sites:
                continue
            if (_DATA / f"{slug}_slices.npz").exists():
                captions.append(_fig_multislice(slug))
        (paths.output_dir(fs.GROUP) / "multislice_captions.json").write_text(
            json.dumps(captions, indent=1)
        )
        for c in captions:
            print(
                f"  {c['slug']}: slices {', '.join(f'{v:.0f}' for v in c['lengths_km'])} km, clipped at {c['clip_km']:.0f} km, "
                f"source {c['source_depth_m']:.0f} m, flat seabed {c['flat_seabed_m']:.0f} m"
            )


if __name__ == "__main__":
    main()
