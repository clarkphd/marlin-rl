"""What the policy sees: the 16 profile slots under the previous deviation_log encoding and under the split encoding.

Rows: ATL3 (deep, 10 m grid to 5720 m, median seabed 4924 m) and the Celtic Sea (shelf, 10 m grid to 600 m, median seabed
124 m, valid CMEMS column 110 m). Columns: (a) the raw profile of six training days of 2024 with the training median and
the Munk reference; (b) the day's anomaly against the training median over the upper 250 m; (c) the 16 values under
``deviation_log`` (samples at 16 evenly spaced grid indices, asinh-compressed deviation from the Munk profile, zero below
the seabed); (d) the 16 values under ``split`` (8 site-label samples, the same deviation at fixed depths 0-2000 m, then
8 day-state samples, the anomaly against the training median at fixed depths 0-200 m). Both encodings are computed by
``marlin.observation.components.extract_ssp_profile`` with the ObservationConfig defaults (scale 50 m/s, knee 5 m/s,
state knee 2 m/s, state scale 40 m/s, axis speed 1500 m/s), the seabed set to the site's median depth. The two marlin
modules are loaded without the package initialiser, so no environment, gymnasium or torch is imported. Run from the
repository root.

Layout: designed at the text width and saved at that exact size by ``style.save`` (no tight crop), to be included at
natural size, with every text at the style floors (8 pt, ticks 7 pt). Panels (c) and (d) share the encoded-value
axis; (c) labels every third sample depth and (d) both ends of each half with two depths between (every tick is
still drawn, and the caption lists the fixed depths).

Subfigures: the column letters (a) to (d) are no longer drawn; each column (ATL3 above the Celtic Sea) is also saved
on its own by style.save_panels (pcv4_encoding_a to _d, and the key as pcv4_encoding_legend), for LaTeX subfigures
whose sub-captions carry the letters, and the caption file now defines the sub-captions and the caption as macros
for those subfigures (write_caption). For the four columns to fit the text width side by side, the title of (b),
which is longer than its axes, is right-aligned with the axes (it ran 0.24 in to the right, into the encoded-value
label of (c)) and set 2 pt higher, clear of the 0 m depth label it now passes over, and the panels are saved with a
1 pt margin. Every column file is as tall as the row, so the columns stand level in LaTeX. The layout is otherwise
unchanged.
"""

from __future__ import annotations

import sys
import types

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
import sites
from style import CLASS_COLORS, COLORS, INK, MUTED, OUT, REPO, TEXT_WIDTH_IN, apply_style, save, save_panels

# marlin/__init__.py imports gymnasium; the two modules needed here are pure numpy, so register the package
# directories without running the initialisers and import the modules directly.
for _name in ("marlin", "marlin.observation", "marlin.ocean"):
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        _m.__path__ = [str(REPO / "src" / _name.replace(".", "/"))]
        sys.modules[_name] = _m
from marlin.observation.components import extract_ssp_profile  # noqa: E402
from marlin.ocean.sound_speed import munk_ssp  # noqa: E402

NAME = "pcv4_encoding"
N_SAMPLES = 16
AXIS_SPEED, SCALE, KNEE = 1500.0, 100.0, 5.0          # ObservationConfig: reference_axis_speed_m_s, sound_speed_deviation_scale_m_s, sound_speed_knee_m_s
STATE_KNEE, STATE_SCALE = 2.0, 40.0                  # sound_speed_state_knee_m_s, sound_speed_state_scale_m_s
LABEL_DEPTHS = [0.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0]  # ssp_label_depths_m
STATE_DEPTHS = [0.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0]      # ssp_state_depths_m
SHOWN = [("atl3", "ATL3 (deep)", "deep"), ("celtic_sea", "Celtic Sea (shelf)", "shelf")]
MONTHS = [1, 3, 5, 7, 9, 11]
YEAR = 2024

# Layout, in inches at the printed size: four columns (a) to (d), two rows (ATL3, Celtic Sea), the legend beneath.
FIG_W = TEXT_WIDTH_IN
LEFT, RIGHT = 0.48, 0.06                     # outer margins (the (a) depth label on the left)
W_A, W_B = 1.40, 0.95                        # widths of (a) and (b); (c) and (d) share the rest equally
GAP_AB, GAP_BC, GAP_CD = 0.27, 0.48, 0.10    # (b) tick labels; the (c) encoded-value label; (c) and (d) share y
W_CD = (FIG_W - LEFT - RIGHT - W_A - W_B - GAP_AB - GAP_BC - GAP_CD) / 2
COL_X = [LEFT, LEFT + W_A + GAP_AB, LEFT + W_A + GAP_AB + W_B + GAP_BC, LEFT + W_A + GAP_AB + W_B + GAP_BC + W_CD + GAP_CD]
COL_W = [W_A, W_B, W_CD, W_CD]
ROW_H = 1.55                                 # axes height
TOP, TITLE, XLAB, ROW_GAP, LEGEND, BOTTOM = 0.16, 0.17, 0.33, 0.06, 0.36, 0.04
FIG_H = TOP + 2 * (TITLE + ROW_H + XLAB) + ROW_GAP + LEGEND + BOTTOM
ROW_Y = [BOTTOM + LEGEND + XLAB + ROW_H + TITLE + ROW_GAP + XLAB, BOTTOM + LEGEND + XLAB]  # axes bottoms, top row first
DEV_LABEL_EVERY = 3                          # (c): label every third of the 16 evenly spaced depths
SPLIT_LABELLED = (0, 2, 4, 7, 8, 10, 12, 15)  # (d): 0, 50, 200, 2000 m of the label half; 0, 25, 75, 200 m of the state half
#: (a): where the seabed note sits (axes x, axes y, vertical alignment), in the free space beside the profiles and the
#: Munk reference of each site
SEABED_NOTE = {"atl3": (0.95, 0.68, "center"), "celtic_sea": (0.95, 0.02, "bottom")}


def pick_days(dates: np.ndarray) -> list[int]:
    """Indices of the training dates nearest the 15th of six alternate months of one year."""
    d = dates.astype("datetime64[D]")
    out = []
    for m in MONTHS:
        target = np.datetime64(f"{YEAR}-{m:02d}-15")
        out.append(int(np.argmin(np.abs((d - target).astype(int)))))
    return out


def encode(profile: np.ndarray, z: np.ndarray, seabed: float, clim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dev = extract_ssp_profile(profile, N_SAMPLES, depths=z, encoding="deviation_log", axis_speed_m_s=AXIS_SPEED, scale_m_s=SCALE,
                              water_depth_m=seabed, knee_m_s=KNEE)
    spl = extract_ssp_profile(profile, N_SAMPLES, depths=z, encoding="split", axis_speed_m_s=AXIS_SPEED, scale_m_s=SCALE, water_depth_m=seabed,
                              knee_m_s=KNEE, climatology=clim, label_depths_m=LABEL_DEPTHS, state_depths_m=STATE_DEPTHS,
                              state_knee_m_s=STATE_KNEE, state_scale_m_s=STATE_SCALE)
    return np.asarray(dev, dtype=float), np.asarray(spl, dtype=float)


def _labelled(*axes) -> list:
    """Axes with their visible axis labels, for save_panels: matplotlib's Axes.get_tightbbox counts an axis label only at
    its centre (a layout-only box), so a label longer than its axes would be cropped from the panel file."""
    out = []
    for a in axes:
        out.append(a)
        out += [lab for lab in (a.xaxis.label, a.yaxis.label) if lab.get_visible() and lab.get_text().strip()]
    return out


def _row_height(fig, panels) -> list:
    """For panels side by side in one row: per panel, a zero-width rectangle at its centre spanning the height of the whole
    row. It is never drawn (not added to the figure); given to save_panels with its panel, it makes every panel file of the
    row as tall as the row, so that in LaTeX, where a [t] subfigure aligns the bottom edge of its image, the panels stand
    exactly as they do in the figure (otherwise a panel whose x label hangs lower would be raised by the difference)."""
    from matplotlib.axes._base import _AxesBase
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [Bbox.union([a.get_tightbbox(r) if isinstance(a, _AxesBase) else a.get_window_extent(r) for a in arts]) for arts in panels]
    to_fig = fig.transFigure.inverted()
    (_, y0), (_, y1) = to_fig.transform([(0.0, min(b.y0 for b in boxes)), (0.0, max(b.y1 for b in boxes))])
    xs = [to_fig.transform([(0.5 * (b.x0 + b.x1), 0.0)])[0][0] for b in boxes]
    return [Rectangle((x, y0), 0.0, y1 - y0, transform=fig.transFigure, fill=False, lw=0) for x in xs]


def main() -> None:
    apply_style()
    plt.rcParams["axes.grid"] = False
    day_colors = plt.cm.viridis(np.linspace(0.0, 0.92, len(MONTHS)))
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    axes = np.empty((2, 4), dtype=object)
    for r in range(2):
        for c in range(4):
            rect = (COL_X[c] / FIG_W, ROW_Y[r] / FIG_H, COL_W[c] / FIG_W, ROW_H / FIG_H)
            axes[r, c] = fig.add_axes(rect, sharey=axes[r, 2] if c == 3 else None)  # (d) shares (c)'s encoded value
    summary = {}
    for r, (site, label, regime) in enumerate(SHOWN):
        s = sites.SITES[site]
        tr = np.load(s["pool_train"])
        rep = sites.site_report(site)
        z = np.asarray(tr["depths"], dtype=float)
        P = np.asarray(tr["profiles"], dtype=float)
        clim = np.asarray(tr["median"], dtype=float)
        dates = np.asarray(tr["dates"])
        seabed = float(rep["seabed"]["median_depth_m"])
        valid = float(rep["cmems_valid_column_m"])
        days = pick_days(dates)
        munk = munk_ssp(z, c1=AXIS_SPEED)
        idx = np.linspace(0, len(z) - 1, N_SAMPLES).astype(int)
        z_dev = z[idx]
        z_split = np.array(LABEL_DEPTHS + STATE_DEPTHS)
        enc = {k: encode(P[k], z, seabed, clim) for k in days}
        in_water_dev = int((z_dev <= seabed).sum())
        in_valid_dev = int((z_dev <= valid).sum())
        n_label = int((np.array(LABEL_DEPTHS) <= seabed).sum())
        n_state = int((np.array(STATE_DEPTHS) <= seabed).sum())
        dev_vals = np.array([enc[k][0] for k in days])
        spl_vals = np.array([enc[k][1] for k in days])
        summary[site] = {"seabed": seabed, "valid": valid, "spacing_dev": float(z_dev[1] - z_dev[0]), "in_water_dev": in_water_dev, "in_valid_dev": in_valid_dev,
                         "n_label": n_label, "n_state": n_state, "dates": [str(dates[k]) for k in days],
                         "dev_in_water_range": (float(dev_vals[:, :in_water_dev].min()), float(dev_vals[:, :in_water_dev].max())),
                         "dev_in_water_spread": float(np.ptp(dev_vals[:, :in_water_dev], axis=0).max()),
                         "label_range": (float(spl_vals[:, :n_label].min()), float(spl_vals[:, :n_label].max())),
                         "state_range": (float(spl_vals[:, 8:8 + n_state].min()), float(spl_vals[:, 8:8 + n_state].max())),
                         "state_spread": float(np.ptp(spl_vals[:, 8:8 + n_state], axis=0).max()),
                         "munk_dev_surface": float(P[days, 0].mean() - munk[0])}
        print(label, {k: v for k, v in summary[site].items() if k != "dates"}, summary[site]["dates"])

        col = CLASS_COLORS[regime]
        # (a) raw profiles, full grid, with the two reference profiles and the sample depths of both encodings
        ax = axes[r, 0]
        zmax = 5000.0 if site == "atl3" else 600.0
        m = z <= zmax
        ax.plot(munk[m], z[m], color=MUTED, lw=0.9, ls="--", zorder=2)
        for j, k in enumerate(days):
            ax.plot(P[k][m], z[m], color=day_colors[j], lw=0.9, zorder=3)
        ax.plot(clim[m], z[m], color=INK, lw=1.2, zorder=4)
        ax.axhline(seabed, color=col, lw=0.8, zorder=5)
        if valid < zmax:
            ax.axhspan(valid, zmax, color="0.9", lw=0, zorder=1)
        for zz in z_dev[z_dev <= zmax]:
            ax.plot([0.0, 0.03], [zz, zz], transform=ax.get_yaxis_transform(), color=INK, lw=0.7, zorder=6)
        for zz in z_split[z_split <= zmax]:
            ax.plot([0.97, 1.0], [zz, zz], transform=ax.get_yaxis_transform(), color=COLORS["secondary"], lw=0.7, zorder=6)
        ax.set_ylim(zmax, 0)
        lo = min(P[days][:, m].min(), munk[m].min(), clim[m].min())
        hi = max(P[days][:, m].max(), munk[m].max(), clim[m].max())
        ax.set_xlim(lo - 4, hi + 4)
        ax.set_xlabel("Sound speed (m s$^{-1}$)", labelpad=1)
        ax.set_ylabel("Depth (m)")
        ax.set_title(label, pad=3)
        nx, ny, nva = SEABED_NOTE.get(site, (0.97, 0.5, "center"))
        ax.text(nx, ny, f"seabed {seabed:.0f} m\nvalid to {valid:.0f} m" + ("\npadded below" if valid < zmax else ""),
                transform=ax.transAxes, ha="right", va=nva, color=MUTED, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.0))
        # (b) the anomaly against the training median, upper 250 m
        ax = axes[r, 1]
        m2 = z <= 250.0
        for j, k in enumerate(days):
            ax.plot((P[k] - clim)[m2], z[m2], color=day_colors[j], lw=0.9, zorder=3)
        ax.axvline(0.0, color=INK, lw=0.8, zorder=2)
        if seabed <= 250.0:
            ax.axhline(seabed, color=col, lw=0.8, zorder=5)
            ax.axhspan(valid, 250.0, color="0.9", lw=0, zorder=1)
        for zz in z_dev[z_dev <= 250.0]:
            ax.plot([0.0, 0.05], [zz, zz], transform=ax.get_yaxis_transform(), color=INK, lw=0.7, zorder=6)
        for zz in np.array(STATE_DEPTHS):
            ax.plot([0.95, 1.0], [zz, zz], transform=ax.get_yaxis_transform(), color=COLORS["secondary"], lw=0.7, zorder=6)
        ax.set_ylim(250, 0)
        a = (P[days] - clim)[:, m2]
        ax.set_xlim(min(a.min(), -1.0) - 1, max(a.max(), 1.0) + 1)
        ax.set_xlabel("Anomaly (m s$^{-1}$)", labelpad=1)
        # wider than the panel: right-aligned with the axes so that (b) ends where its axes do (the subfigures must fit the
        # text width side by side), and 5 pt above them (3 pt elsewhere) so it clears the 0 m depth label it passes over
        ax.set_title("day minus training median", pad=5, color=MUTED, loc="right")
        # (c) deviation_log, 16 samples at even grid indices
        ax = axes[r, 2]
        x = np.arange(1, N_SAMPLES + 1)
        for j, k in enumerate(days):
            v = enc[k][0]
            wet = z_dev <= seabed
            ax.plot(x[wet], v[wet], color=day_colors[j], lw=0.8, marker="o", ms=2.6, zorder=3)
            ax.plot(x[~wet], v[~wet], color=day_colors[j], lw=0, marker="o", ms=2.6, mfc="white", mew=0.6, zorder=3)
        ax.axhline(0.0, color=INK, lw=0.5, zorder=2)
        if (~(z_dev <= seabed)).any():
            first_dry = int(np.argmax(~(z_dev <= seabed))) + 1
            ax.axvspan(first_dry - 0.5, N_SAMPLES + 0.5, color="0.93", lw=0, zorder=1)
            narrow = (N_SAMPLES - first_dry + 1) < 5
            ax.text(0.5 * (first_dry + N_SAMPLES), -0.5, "below the seabed: zero" if not narrow else "below the\nseabed",
                    ha="center", va="center", color=MUTED, rotation=90 if narrow else 0, linespacing=1.0)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlim(0.4, N_SAMPLES + 0.6)
        ax.set_xticks(x)  # a tick at every sample, a label at every third
        ax.set_xticklabels([f"{d:.0f}" if i % DEV_LABEL_EVERY == 0 else "" for i, d in enumerate(z_dev)])
        ax.set_xlabel("Sample depth (m), 16 even grid indices", labelpad=1)
        ax.set_ylabel("Encoded value")
        ax.text(0.02, 0.97, f"{in_water_dev} of 16 in the water, {z_dev[1] - z_dev[0]:.0f} m apart" + ("" if in_valid_dev == in_water_dev else f"\n({in_valid_dev} inside the valid column)"),
                transform=ax.transAxes, ha="left", va="top", color=INK)
        # (d) split: label half then state half
        ax = axes[r, 3]
        for j, k in enumerate(days):
            v = enc[k][1]
            wet = z_split <= seabed
            ax.plot(x[:8][wet[:8]], v[:8][wet[:8]], color=day_colors[j], lw=0.8, marker="o", ms=2.6, zorder=3)
            ax.plot(x[8:][wet[8:]], v[8:][wet[8:]], color=day_colors[j], lw=0.8, marker="s", ms=2.6, zorder=3)
            ax.plot(x[~wet], v[~wet], color=day_colors[j], lw=0, marker="o", ms=2.6, mfc="white", mew=0.6, zorder=3)
        ax.axhline(0.0, color=INK, lw=0.5, zorder=2)
        ax.axvline(8.5, ymin=0.085, color=INK, lw=0.6, ls=":", zorder=2)  # stops above the sample count at the foot
        ax.axvspan(0.4, 8.5, color=COLORS["primary"], alpha=0.06, lw=0, zorder=1)
        ax.axvspan(8.5, N_SAMPLES + 0.6, color=COLORS["secondary"], alpha=0.06, lw=0, zorder=1)
        ax.text(4.5, 0.95, "site label", ha="center", va="top", color=COLORS["primary"])
        ax.text(12.5, 0.95, "day state", ha="center", va="top", color=COLORS["secondary"])
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlim(0.4, N_SAMPLES + 0.6)
        ax.set_xticks(x)  # a tick at every sample, labels at SPLIT_LABELLED
        labels = ax.set_xticklabels([f"{d:.0f}" if i in SPLIT_LABELLED else "" for i, d in enumerate(z_split)])
        labels[7].set_ha("right"); labels[8].set_ha("left")  # the two halves' end labels either side of the divide
        ax.set_xlabel("Sample depth (m), fixed", labelpad=1)
        ax.tick_params(axis="y", labelleft=False)  # the encoded-value axis of (c)
        ax.text(0.02, 0.006, f"{n_label} label + {n_state} state samples in the water", transform=ax.transAxes, ha="left", va="bottom", color=INK)
    handles = [Line2D([], [], color=day_colors[j], lw=0.9, label=np.datetime_as_string(np.datetime64(summary["atl3"]["dates"][j]), unit="D")) for j in range(len(MONTHS))]
    handles += [Line2D([], [], color=INK, lw=1.2, label="training median (climatology)"), Line2D([], [], color=MUTED, lw=0.9, ls="--", label="Munk reference, axis 1500 m s$^{-1}$"),
                Line2D([], [], color=INK, lw=0.7, label="deviation_log sample depths (left ticks)"), Line2D([], [], color=COLORS["secondary"], lw=0.7, label="split sample depths (right ticks)")]
    leg = fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, BOTTOM / FIG_H), borderaxespad=0.0,
               columnspacing=1.2, handlelength=1.8, handletextpad=0.5)

    save(fig, NAME, exts=("pdf", "png"))
    # one file per column (ATL3 above the Celtic Sea), each a subfigure; the key serves all four and is a strip of its own
    # each column as tall as the row, so the four stand level in LaTeX (the x labels of (a) and (b) hang 0.03 in lower)
    cols = [_labelled(*axes[:, c]) for c in range(4)]
    cols = [arts + [span] for arts, span in zip(cols, _row_height(fig, cols))]
    save_panels(fig, list(zip("abcd", cols)) + [("legend", [leg])], NAME, pad_pt=1.0)
    plt.close(fig)
    write_caption(summary)


def _depths(ds) -> str:
    """'0, 25, ... and 2000': the panel (d) axis labels only some of the fixed depths, so the caption lists them all."""
    v = [f"{d:.0f}" for d in ds]
    return ", ".join(v[:-1]) + " and " + v[-1]


def write_caption(s: dict) -> None:
    """The caption file, now for subfigures (5 Nov 2026): the sub-captions of (a) to (d) and the figure's caption, as
    macros, to be input inside the figure environment ahead of the subfigures, which use them. The text is the earlier
    single caption's, sentence for sentence, with each panel's part moved to its sub-caption; every number is still
    computed here, none typed into the manuscript."""
    a, c = s["atl3"], s["celtic_sea"]
    sub_a = rf"""The raw profile of each day with the training median (black) and the Munk reference (dashed, axis speed 1500~m\,s$^{{-1}}$, axis depth 1300~m); the seabed is the site's median depth ({a['seabed']:.0f} and {c['seabed']:.0f}~m), and on the shelf the pool is constant padding below the {c['valid']:.0f}~m valid column of the Copernicus Marine Environment Monitoring Service (CMEMS) record (grey).
    Ticks on the left edge mark the 16 sample depths of the previous encoding, ticks on the right edge those of the split encoding."""
    sub_b = r"""The day's anomaly against the training median over the upper 250~m, which is what the day state encodes."""
    sub_c = rf"""The 16 values under the previous \texttt{{deviation\_log}} encoding: the profile at 16 evenly spaced indices of the simulation grid, so the samples are {a['spacing_dev']:.0f}~m apart at ATL3 and {c['spacing_dev']:.0f}~m apart on the shelf, encoded as $\operatorname{{asinh}}((c - c_{{\mathrm{{Munk}}}})/{KNEE:.0f})/\operatorname{{asinh}}({SCALE / KNEE:.0f})$ and zero below the seabed (open markers).
    At ATL3 {a['in_water_dev']} samples are in the water but only the first lies in the upper 200~m; on the shelf {c['in_water_dev']} are in the water, {c['in_valid_dev']} of them inside the valid column, and because the shelf water is about {-c['munk_dev_surface']:.0f}~m\,s$^{{-1}}$ slower than the Munk surface value they all sit between ${c['dev_in_water_range'][0]:.2f}$ and ${c['dev_in_water_range'][1]:.2f}$, with at most {c['dev_in_water_spread']:.2f} between days."""
    sub_d = rf"""The 16 values under the split encoding: 8 site-label samples, the same Munk deviation interpolated to fixed depths of {_depths(LABEL_DEPTHS)}~m (circles), then 8 day-state samples, $\operatorname{{asinh}}(a/2)/\operatorname{{asinh}}(20)$ with $a$ the anomaly against the site's training median at fixed depths of {_depths(STATE_DEPTHS)}~m (squares); samples below the seabed are zero.
    On the shelf {c['n_label']} label and {c['n_state']} state samples are in the water, and the state half separates the six days by up to {c['state_spread']:.2f} (from ${c['state_range'][0]:.2f}$ to ${c['state_range'][1]:.2f}$) against {c['dev_in_water_spread']:.2f} under the previous encoding; at ATL3 the day state separates them by up to {a['state_spread']:.2f} against {a['dev_in_water_spread']:.2f}, all of the latter at the surface sample."""
    main = rf"""What the policy sees of the profile, at ATL3 (top) and the Celtic Sea (bottom), for six training days of {YEAR}.
    The Munk profile is a fixed reference, not a model of any site: it is the profile of the idealised stages, so those stages observe exact zeros and a trained P1--P3 policy stays reusable, and the label half of a real site is simply its distance from it. The day state is referenced to the site's own climatology instead, so it is zero for the training median and linear below 2~m\,s$^{{-1}}$."""
    head = ("% Generated by experiments/paper_c/figures/fig_pcv4_encoding.py (write_caption). Input inside the figure environment,\n"
            "% ahead of the subfigures pcv4_encoding_a to _d.pdf: \\pcvEncodingCapA to D are their sub-captions and\n"
            "% \\pcvEncodingCap the figure's caption.\n")
    macros = [("pcvEncodingCapA", sub_a), ("pcvEncodingCapB", sub_b), ("pcvEncodingCapC", sub_c), ("pcvEncodingCapD", sub_d),
              ("pcvEncodingCap", main)]
    path = OUT / f"{NAME}_caption.tex"
    path.write_text(head + "".join("\\newcommand{\\" + name + "}{" + body + "}\n" for name, body in macros))
    print("wrote", path)


if __name__ == "__main__":
    main()
