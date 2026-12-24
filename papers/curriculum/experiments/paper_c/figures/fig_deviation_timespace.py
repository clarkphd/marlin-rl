"""How the sound speed deviation grows with time lag and horizontal separation, and how it varies through the year.

Two measurements on one logarithmic sigma_dc axis:
  * the 1 degree North Atlantic box at 31 N, 44 W (CMEMS daily analysis, 6-hourly, 13 x 13 columns at about 9 km),
    written by experiments/paper_c/deviation_na31.py to cache/deviation_na31_curves.npz;
  * the ATL3 patch-mean record (224 dates at a 5.8-day stride) and the other eight sites at matched dates,
    written by experiments/paper_c/deviation_atl3_record.py to cache/deviation_atl3_record_curves.npz.
Writes figures/generated/deviation_timespace.pdf.  Reads the curves files only, never the JSON.
If the ATL3 curves file carries a within-box curve (keys s_full / s_200 / sep_km, written once the ATL3
space-time cube exists), it is drawn in panel (b); otherwise it is simply omitted.
Panel (b) site markers that would overprint on the page (closer than one marker diameter plus DODGE_GAP_PT) are
spread in x until they clear each other (display only, the separations in the JSON are unchanged); the site-name
ladder is assigned so that every leader line clears every other marker by at least CLEAR_MIN_PT where possible,
then with the fewest leader crossings (search over the 9! orderings).

Abbreviations spelled out: the lag ticks read "1 week", "1 month", "1 year" (were "1 wk", "1 mo", "1 yr"; "6 h" and
"1 d" are units) and the ladder names "North-east Pacific", "North-west Australia" and "North Atlantic" (were "NE
Pacific", "NW Australia", "NATL"). Re-saved through style.save for the first time since 13 Oct, so the 6 and 6.5 pt
text is raised to the 8 pt floor. The 13 Oct file was saved with a tight bounding box (6.13 in wide) and printed
scaled up to the text width; the figure is now designed at that printed size: each panel is the old panel times
PRINT_SCALE (1.99 x 1.98 in), the site markers and the dodge and ladder distances are scaled by the same factor (so
the dodge and the ladder come out exactly as on 13 Oct), the margins are set so that the axis labels and the key are
on the page, and the key has three columns instead of five. Subfigures: the panel letters are no longer drawn; each
panel keeps its bold title ("Same column, time apart",...) where the "(a)..." label stood, and is also saved on its
own by style.save_panels (deviation_timespace_a to _c, and the key as deviation_timespace_legend), for LaTeX
subfigures whose sub-captions carry the letters. The layout is unchanged. Run from the repository root: python
experiments/paper_c/figures/fig_deviation_timespace.py
"""

from __future__ import annotations

import sys
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

import style  # noqa: F401  (puts the paper_c modules on the path)
from style import CLASS_COLORS, COLORS, INK, MIN_TEXT_PT, MUTED, TEXT_WIDTH_IN, PAPER_C, apply_style, save, save_panels

NA, AT = COLORS["primary"], COLORS["warning"]          # North Atlantic box, ATL3 record
SIGMA_ENS_FULL, SIGMA_TARGET_FULL = 1.08, 1.44           # ATL3 reference levels, full column (m/s)
MONTHS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
Y_TICKS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
YLIM = (0.06, 14.0)
LAG_TICKS = {0.25: "6 h", 1: "1 d", 7: "1 week", 30: "1 month", 365: "1 year"}
SEP_TICKS = {10: "10", 100: "100", 1000: "1000", 10000: "10 000"}
LW = 1.1
BAND_ALPHA = 0.13
#: short site names and label placement (offset in points, horizontal alignment) for panel (b)
SITE_SHORT = {"natl": "North Atlantic", "north_sea": "North Sea", "yellow_sea": "Yellow Sea", "persian_gulf": "Persian Gulf",
              "celtic_sea": "Celtic Sea", "grand_banks": "Grand Banks", "nw_australia": "North-west Australia",
              "ne_pacific": "North-east Pacific", "indian_ocean": "Indian Ocean"}
LABEL_X_KM = 2800.0                      # right edge of the site-name ladder in panel (b)
LABEL_Y_RANGE = (0.15, 11.5)              # the ladder spans this range, evenly spaced in log y
#: The 13 Oct figure was printed scaled from its 6.13 in tight-cropped page to the text width; the panels and the
#: point distances below are that printed size (the dodge and the ladder depend only on their ratio).
PRINT_SCALE = TEXT_WIDTH_IN / (441.661 / 72.0)
SITE_MS = 3.0 * PRINT_SCALE               # site marker size (points)
DODGE_GAP_PT = 0.6 * PRINT_SCALE          # markers closer than SITE_MS + this are spread apart in x (display only)
LEADER_GAP_PT = 1.2 * PRINT_SCALE         # leader lines stop this far outside the marker edge
CLEAR_MIN_PT = 2.8 * PRINT_SCALE          # leader clearance from other marker centres sought before fewer crossings
AX_W, AX_H, AX_GAP = (v * PRINT_SCALE for v in (1.70784, 1.70429, 0.20494))  # in, the 13 Oct panels at their printed size
MARGIN_L, MARGIN_T, MARGIN_B = 0.47, 0.24, 0.95  # in: y labels; panel titles; x labels and the three-row key
FIG_H = MARGIN_T + AX_H + MARGIN_B


def panel_title(ax, text: str, x: float = -0.02, y: float = 1.02) -> None:
    """The panel's title, bold, where style.panel_label drew "(a)  title" (the letter is now the LaTeX sub-caption's)."""
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=MIN_TEXT_PT, fontweight="bold", color=INK)


def _labelled(*axes) -> list:
    """Axes with their visible axis labels, for save_panels: matplotlib's Axes.get_tightbbox counts an axis label only at
    its centre (a layout-only box), so a label longer than its axes would be cropped from the panel file."""
    out = []
    for a in axes:
        out.append(a)
        out += [lab for lab in (a.xaxis.label, a.yaxis.label) if lab.get_visible() and lab.get_text().strip()]
    return out


def band(ax, x, arr, color, ls, marker=None, with_band=True, z=2):
    """Mean line with an optional 10th to 90th percentile band; arr columns are mean, p10, p90, ..."""
    if with_band:
        ax.fill_between(x, arr[:, 1], arr[:, 2], color=color, alpha=BAND_ALPHA, lw=0, zorder=z - 1)
    kw = dict(marker=marker, ms=2.6, mew=0.6, mfc="white" if ls == "--" else color, mec=color) if marker else {}
    ax.plot(x, arr[:, 0], color=color, ls=ls, lw=LW, zorder=z, **kw)


def log_y(ax):
    ax.set_yscale("log"); ax.set_ylim(*YLIM)
    ticks = [t for t in Y_TICKS if YLIM[0] <= t <= YLIM[1]]
    ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks])


def log_x(ax, lo, hi, ticks: dict):
    ax.set_xscale("log"); ax.set_xlim(lo, hi)
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(list(ticks)); ax.set_xticklabels(list(ticks.values()))


def ref_line(ax, y, text, x_text, above):
    ax.axhline(y, color=MUTED, lw=0.6, ls=":", zorder=1)
    ax.text(x_text, y * (1.04 if above else 0.96), text, fontsize=6, color=MUTED, ha="left",
            va="bottom" if above else "top", zorder=4)


def _marker_pts(ax, fig, km, full, upper):
    """Display positions (points) of the full-column and upper-200 m markers of every site."""
    pts = 72.0 / fig.dpi
    to_pt = lambda x, y: ax.transData.transform(np.column_stack([x, y])) * pts
    return to_pt(km, full), to_pt(km, upper), pts


def dodge(ax, fig, km, full, upper):
    """Spread sites whose markers overprint on the page apart in x (display only).  Overlapping markers are
    chained into groups; each group is centred on its geometric-mean separation and its members spaced one marker
    diameter plus DODGE_GAP_PT apart, in the member order that keeps every marker furthest from all the others."""
    fp, up, _ = _marker_pts(ax, fig, km, full, upper)
    n = len(km); near = SITE_MS + DODGE_GAP_PT
    pair = lambda a, b, i, j: min(np.hypot(*(p - q)) for p in (a[i], b[i]) for q in (a[j], b[j]))
    adj = np.array([[i != j and pair(fp, up, i, j) < near for j in range(n)] for i in range(n)])
    seen, groups = set(), []
    for i in range(n):
        if i in seen: continue
        stack, g = [i], []
        while stack:
            k = stack.pop()
            if k in seen: continue
            seen.add(k); g.append(k); stack += list(np.where(adj[k])[0])
        groups.append(g)
    x0, x1 = ax.transData.transform([[5, 1], [50, 1]])[:, 0] * 72.0 / fig.dpi
    step = 10 ** (near / (x1 - x0))                                             # x factor for one marker spacing
    out = km.copy()
    for g in groups:
        if len(g) < 2: continue
        centre = np.exp(np.mean(np.log(km[g]))); best = None
        for perm in permutations(g):
            trial = out.copy()
            for j, i in enumerate(perm): trial[i] = centre * step ** (j - (len(g) - 1) / 2)
            tfp, tup, _ = _marker_pts(ax, fig, trial, full, upper)
            dmin = min(pair(tfp, tup, i, j) for i in range(n) for j in range(i + 1, n))
            if best is None or dmin > best[0] + 1e-6: best = (dmin, trial)  # first of (near-)ties: scale-independent
        out = best[1]
    moved = [f"{float(km[i]):.0f}->{float(out[i]):.0f} km" for i in range(n) if out[i] != km[i]]
    if moved: print("dodged:", ", ".join(moved))
    return out


def _seg_point_dist(p0, p1, q):
    """Distance from points q (n, 2) to the segment p0 to p1."""
    d = p1 - p0; t = np.clip(((q - p0) @ d) / (d @ d), 0, 1)
    return np.hypot(*(q - (p0 + t[:, None] * d)).T)


def _crosses(a0, a1, b0, b1):
    def orient(p, q, r): return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return orient(a0, a1, b0) != orient(a0, a1, b1) and orient(b0, b1, a0) != orient(b0, b1, a1)


def site_ladder(ax, fig, km, full, upper, y_lab, names):
    """Site-name ladder at the left of the markers.  Each rung is joined to its site's full-column marker by a
    leader that stops at the marker edge; rungs are assigned to sites so that the smallest clearance between any
    leader and any other marker reaches CLEAR_MIN_PT (or as close as possible), then with the fewest leader
    crossings, then with the order closest to the order of the values."""
    full_pt, upper_pt, pts = _marker_pts(ax, fig, km, full, upper)
    to_pt = lambda x, y: ax.transData.transform(np.column_stack([x, y])) * pts
    n = len(km)
    markers = np.vstack([full_pt, upper_pt]); owner = np.r_[np.arange(n), np.arange(n)]
    start = to_pt(np.full(n, LABEL_X_KM * 1.12), y_lab)                        # rung starts (one per rung)
    radius = SITE_MS / 2 + 0.4 * PRINT_SCALE + LEADER_GAP_PT
    # leader endpoints and clearances for every (rung, site) pair
    ends = np.empty((n, n, 2)); clear = np.empty((n, n))
    for r in range(n):
        for i in range(n):
            d = full_pt[i] - start[r]; d /= np.hypot(*d)
            ends[r, i] = full_pt[i] - d * radius
            others = markers[(owner != i)]
            clear[r, i] = _seg_point_dist(start[r], ends[r, i], others).min()
    best, best_key = None, None
    for perm in permutations(range(n)):                                       # perm[r] = site on rung r
        c = min(min(clear[r, perm[r]] for r in range(n)), CLEAR_MIN_PT)
        if best_key is not None and c < best_key[0] - 1e-9: continue
        segs = [(start[r], ends[r, perm[r]]) for r in range(n)]
        crossings = sum(_crosses(*segs[a], *segs[b]) for a in range(n) for b in range(a + 1, n))
        mono = -sum(abs(r - int(np.argsort(np.argsort(full))[perm[r]])) for r in range(n))
        key = (c, -crossings, mono)
        if best_key is None or key > best_key: best, best_key = perm, key
    inv = ax.transData.inverted()
    for r in range(n):
        i = best[r]; p0, p1 = inv.transform(start[r] / pts), inv.transform(ends[r, i] / pts)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=MUTED, lw=0.4, alpha=0.8, zorder=2)
        ax.text(LABEL_X_KM, y_lab[r], names[i], fontsize=6, color=INK, ha="right", va="center", zorder=5)
    print(f"ladder: min clearance {min(clear[r, best[r]] for r in range(n)):.1f} pt, crossings {-best_key[1]}")


def main(test: bool = False) -> None:
    apply_style()
    na = np.load(PAPER_C / "cache" / "deviation_na31_curves.npz")
    at = np.load(PAPER_C / "cache" / "deviation_atl3_record_curves.npz")

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, FIG_H), gridspec_kw=dict(wspace=0.12))
    fig.subplots_adjust(left=MARGIN_L / TEXT_WIDTH_IN, right=(MARGIN_L + 3 * AX_W + 2 * AX_GAP) / TEXT_WIDTH_IN,
                        top=1.0 - MARGIN_T / FIG_H, bottom=MARGIN_B / FIG_H, wspace=AX_GAP / AX_W)
    for ax in axes:
        ax.grid(True, which="major", axis="both", alpha=0.25, lw=0.4)

    # ---- (a) same column, time apart ------------------------------------------------------------------------------
    ax = axes[0]
    band(ax, na["lags"], na["t_full"], NA, "-")
    band(ax, na["lags"], na["t_200"], NA, "--", with_band=False)
    band(ax, at["lag_centres"], at["t_full"], AT, "-", marker="o")
    band(ax, at["lag_centres"], at["t_200"], AT, "--", marker="s", with_band=False)
    log_x(ax, 0.25, 1300, LAG_TICKS); log_y(ax)
    ref_line(ax, SIGMA_TARGET_FULL, f"$\\sigma_{{\\mathrm{{target}}}}$ = {SIGMA_TARGET_FULL:.2f}", 0.27, above=True)
    ref_line(ax, SIGMA_ENS_FULL, f"$\\sigma_{{\\mathrm{{ens}}}}$ = {SIGMA_ENS_FULL:.2f}", 0.27, above=False)
    ax.set_xlabel("Lag between the two profiles")
    ax.set_ylabel("$\\sigma_{\\Delta c}$ (m s$^{-1}$)")
    panel_title(ax, "Same column, time apart")

    # ---- (b) same time, places apart -------------------------------------------------------------------------------
    ax = axes[1]
    band(ax, na["sep_km"], na["s_full"], NA, "-")
    band(ax, na["sep_km"], na["s_200"], NA, "--", with_band=False)
    if "s_full" in at.files and "sep_km" in at.files:                       # ATL3 within-box curve, once the cube exists
        band(ax, at["sep_km"], at["s_full"], AT, "-", marker="o")
        band(ax, at["sep_km"], at["s_200"], AT, "--", marker="s", with_band=False)
    ax.text(np.sqrt(na["sep_km"].min() * na["sep_km"].max()), YLIM[1] * 0.8, "within the\n1\u00b0 box",
            fontsize=6, color=MUTED, ha="center", va="top")
    slugs = [str(x) for x in at["cross_slugs"]]
    full, upper = at["cross_full"][:, 0].astype(float), at["cross_200"][:, 0].astype(float)
    log_x(ax, 5, 20000, SEP_TICKS); log_y(ax)                                 # limits first: dodge and ladder need the transform
    km = dodge(ax, fig, np.asarray(at["cross_km"], float), full, upper)
    for i, slug in enumerate(slugs):
        col = CLASS_COLORS[str(at["cross_class"][i])]
        ax.plot(km[i], full[i], marker="o", ms=SITE_MS, mfc=col, mec=col, mew=0.6, ls="none", zorder=4)
        if abs(upper[i] - full[i]) > 1e-6:                                    # deep sites only: upper 200 m differs
            ax.plot(km[i], upper[i], marker="o", ms=SITE_MS, mfc="white", mec=col, mew=0.8, ls="none", zorder=4)
            ax.plot([km[i], km[i]], [full[i], upper[i]], color=col, lw=0.5, alpha=0.6, zorder=3)
    y_lab = np.logspace(np.log10(LABEL_Y_RANGE[0]), np.log10(LABEL_Y_RANGE[1]), len(slugs))
    site_ladder(ax, fig, km, full, upper, y_lab, [SITE_SHORT[s] for s in slugs])
    ax.tick_params(labelleft=False)
    ax.set_xlabel("Horizontal separation (km)")
    panel_title(ax, "Same time, places apart")

    # ---- (c) through the year ---------------------------------------------------------------------------------------
    ax = axes[2]
    ax.axvspan(5.5, 9.5, color=COLORS["success"], alpha=0.10, lw=0, zorder=0)
    ax.text(7.5, YLIM[1] * 0.8, "ATL3 upwelling\nseason", fontsize=6, color=COLORS["success"], ha="center", va="top")
    band(ax, na["months"], na["m_full"], NA, "-")
    band(ax, na["months"], na["m_200"], NA, "--")
    band(ax, at["months"], at["m_full"], AT, "-", marker="o")
    band(ax, at["months"], at["m_200"], AT, "--", marker="s")
    ax.set_xlim(0.5, 12.5); log_y(ax); ax.tick_params(labelleft=False)
    ax.set_xticks(list(na["months"])); ax.set_xticklabels(MONTHS)
    ax.set_xlabel("Calendar month")
    panel_title(ax, "Through the year")

    # ---- one legend for the figure -------------------------------------------------------------------------------
    handles = [
        Line2D([], [], color=NA, lw=LW, label="North Atlantic box, full column"),
        Line2D([], [], color=NA, lw=LW, ls="--", label="North Atlantic box, upper 200 m"),
        Line2D([], [], color=AT, lw=LW, marker="o", ms=2.6, label="ATL3 record, full column"),
        Line2D([], [], color=AT, lw=LW, ls="--", marker="s", ms=2.6, mfc="white", label="ATL3 record, upper 200 m"),
        Patch(fc=INK, alpha=BAND_ALPHA, lw=0, label="10th to 90th percentile"),
        Line2D([], [], color=CLASS_COLORS["deep"], marker="o", ms=SITE_MS, ls="none", label="other site, deep"),
        Line2D([], [], color=CLASS_COLORS["shelf"], marker="o", ms=SITE_MS, ls="none", label="other site, shelf"),
        Line2D([], [], color=CLASS_COLORS["shallow"], marker="o", ms=SITE_MS, ls="none", label="other site, shallow"),
        Line2D([], [], color=MUTED, marker="o", ms=SITE_MS, mfc="white", mew=0.8, ls="none", label="hollow: upper 200 m"),
    ]
    leg = fig.legend(handles=handles, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=3, handlelength=2.0, columnspacing=1.6, handletextpad=0.5, borderaxespad=0.2)

    if test:
        out = Path("/tmp/devts"); out.mkdir(exist_ok=True)
        fig.savefig(out / "deviation_timespace.pdf", bbox_inches="tight", pad_inches=0.02); print("wrote", out / "deviation_timespace.pdf")
    else:
        save(fig, "deviation_timespace")
        # one file per subfigure; the key serves all three panels and is a strip of its own
        save_panels(fig, [("a", _labelled(axes[0])), ("b", _labelled(axes[1])), ("c", _labelled(axes[2])), ("legend", [leg])],
                    "deviation_timespace")
    plt.close(fig)


if __name__ == "__main__":
    main(test="--test" in sys.argv)
