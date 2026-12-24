"""Sound speed mismatch and the change in 15 Hz propagation loss it causes, at two exemplar sites (Paper C).

Two figures, one per site: fig:mismatch_atl (ATL3) and fig:mismatch_cs (Celtic Sea). One row of five panels per site
on one depth axis, range-independent before range-dependent:

  <site>_dcprofile  (a) the sound speed mismatch of the range-independent setting, dc(z) = domain-mean c_obs minus
                    c_true (one profile; the band of the field mismatch over range is no longer drawn)
  <site>_dcfield    (b) the sound speed mismatch of the range-dependent setting, c_obs minus c_true along the section,
                    range against depth
  <site>_loss       (c) 15 Hz propagation loss in c_true, range-dependent; loss above the detection threshold is drawn
                    pale, and the colour bar is drawn the same way, so the bar explains the pale colours
  <site>_ri         (d) propagation loss difference, range-independent (loss in c_obs minus loss in c_true)
  <site>_rd         (e) propagation loss difference, range-dependent

Every colour scale is fixed and identical at the two sites, never set from the data:
  sound speed mismatch   -6 to +6 m/s (DC_LIM), also the x limits of (a); labelled ends
  propagation loss       60 to 120 dB re 1 m (LOSS_LIM), the detection threshold marked on the bar
  loss difference        -3 to +3 dB (DIFF_LIM), saturated beyond
Every bar carries an arrow at both ends (26 Nov 2026: the bars of the two figures are identical; values beyond an end
take the end colour, and cur5_dcloss_numbers.json records under "extend" at which ends a panel holds such values).
Each colour bar belongs to its panel (drawn under it, in the same file), so every subfigure stands
alone and no strip lies under the sub-captions. No legend: the seabed silhouette, the below-threshold entry and the
+-6 dB contours of the old strip legend are not drawn (the contours were thinner than the print could show). The note
"Difference below X dB over 99 % of the section" stays where nearly every cell is drawn white.

Revision of 26 Nov 2026: the sound speed axis of (a) and the bar of (b) are named in words with the symbol ("Sound
speed mismatch dc"), as the other bars are; the ends of the axis of (a), -6 and +6, are labelled (the labels are
aligned inward, clear of the first range label of (b)); the mark on the loss bar is named "Detection limit" above
the bar, so the pale colours are explained in the panel; the profile of (a) is drawn in ink at both sites (the class
colours gave the Celtic Sea the orange of the sand shelf of the site figure). Panel widths are unchanged.

Plotting only: the fields are output/cur5_modes_fields_<site>.npz (fig_cur5_modes.py --compute). No panel letter is
drawn, and no macro file is written (numbers_losschange.tex stays with fig_cur5_losschange.py);
cur5_dcloss_numbers.json holds the panel sizes, limits and the data extremes behind each arrow.
"""
from __future__ import annotations

import thesis_shim  # THESIS: output redirect, thesis widths and lettering; import first

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = (thesis_shim.FIGS / "fig_cur5_dcloss.py").resolve().parent
sys.path.insert(0, str(HERE))
import fig_cur5_modes as M  # noqa: E402  (file names and constants only)
from fig_cur5_losschange import BLANK_SHARE, PALE, p99_up  # noqa: E402

NAME = "cur5_dcloss"
SEABED = M.SEABED
DC_CMAP, DIFF_CMAP = "RdBu_r", "RdBu_r"   # THESIS: every signed difference in RdBu_r (the loss difference was PRGn_r)
DC_LIM = 6.0                       # m/s: one fixed sound speed scale at both sites
DC_TICKS = (-6, -3, 0, 3, 6)
LOSS_LIM = (40.0, 120.0)   # THESIS: the thesis limits 40 to 120 dB (was 60 to 120)
#           # dB re 1 m
LOSS_TICKS = (40, 80, 120)
DIFF_LIM = 3.0                     # dB: one fixed loss-difference scale at both sites; 26 Nov 2026: at 10 dB the Celtic Sea panels were white
DIFF_TICKS = (-3, 0, 3)
DRAW_DETECTION_LIMIT = False
VEIL_ALPHA = 0.6                   # opacity of the white veil over cells beyond the detection limit in (d), (h)
CONTOUR_AVG_KM = 1.0               # km: range window of the intensity average behind the detection-limit contour of (d), (h)


def extend_of(lo: float, hi: float, lim_lo: float, lim_hi: float) -> str:
    """The arrows of a colour bar: only at an end beyond which the panel holds values."""
    below, above = lo < lim_lo, hi > lim_hi
    return {(True, True): "both", (True, False): "min", (False, True): "max", (False, False): "neither"}[(below, above)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--name", default=NAME)
    ap.add_argument("--grid", action="store_true", help="the Paper C figure of 6 Dec 2026: two sites by five panels")
    a = ap.parse_args()
    if a.grid:
        return grid_main(a)
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize

    import style
    # THESIS: tick labels stay at 8 pt.  style.MIN_TICK_PT = 7.0  # 1 Dec 2026 layout pass: at 8 pt the top-row tick labels of neighbouring panels touch; kept at 7 pt
    from style import CLASS_COLORS, INK, TEXT_WIDTH_IN, apply_style, save, save_panels

    if a.out_dir:
        style.OUT = Path(a.out_dir)
    apply_style()
    W = 12.00   # THESIS (5 Dec 2026): a wide working canvas; the four range-dependent panels are cropped from it and set two by two
    F = {s: np.load(M.OUT_NPZ.format(site=s)) for s, _, _ in M.SITES2 if s == 'atl3'}
    if not all("estimate" in f.files and str(f["estimate"]) == "field" for f in F.values()):
        raise SystemExit("the fields are not those of the field estimate (fig_cur5_modes.py --compute SITE)")
    # 26 Nov 2026: two rows of four panels per site, so that each loss difference stands beside the two losses it is
    # taken from. Top row: range-independent; bottom row: range-dependent. Columns: sound speed mismatch, loss in
    # c_true, loss in c_obs, loss difference. One colour bar per column, under the bottom row (the scales are the same
    # in both rows). Every panel carries its own axis labels, since each is its own subfigure.
    x0, right, gap = 0.50, 0.08, 0.62   # THESIS: room for a depth axis on every panel
    w = (W - x0 - right - 3 * gap) / 4
    xs = [x0 + k * (w + gap) for k in range(4)]
    ax_h, xlab_h, xlab_top, row_gap, strip_h, top, bottom = 1.60, 0.34, 0.50, 0.04, 0.66, 0.05, 0.03   # THESIS: axes 1.75 in high (was 1.22)
    BAR_DROP = 0.22                                               # in, bottom of a bar below the foot of the axis labels
    # 1 Dec 2026: "Sound speed error", the term of the text and of Fig. 3 (was "mismatch")
    DC_LABEL = "Sound speed\nerror $\\Delta c$ ($\\mathrm{m\\,s^{-1}}$)"
    H = top + ax_h + xlab_top + row_gap + ax_h + xlab_h + strip_h + bottom
    yb_top = H - top - ax_h                                       # bottom of the axes of the top row
    yb = yb_top - xlab_top - row_gap - ax_h                       # bottom of the axes of the bottom row (the top row
                                                                  # keeps room for the two-line label of the profile)
    base = plt.get_cmap("viridis_r")
    nums = {"date": M.DATE, "sites": {}, "limits": {"dc_m_s": DC_LIM, "loss_db": list(LOSS_LIM), "loss_diff_db": DIFF_LIM}}
    # panel keys in print order (a to h) and their labels in main.tex (the old labels kept where the panel is the same)
    ORDER = [("dcprofile", "prof"), ("ri_true", "ri_true"), ("ri_obs", "ri_obs"), ("ri", "ri"),
             ("dcfield", "field"), ("loss", "loss"), ("rd_obs", "rd_obs"), ("rd", "rd")]
    # sub-captions as short as possible; the caption names the rows 1 Dec 2026: the sub-captions of main_rewrite.tex
    # (each names its model, so that one panel can be cited alone)
    RI_, RD_ = "range-independent model", "range-dependent model"
    CAPS = {"dcprofile": f"Sound speed error, {RI_}.", "ri_true": f"Propagation loss in \\ctrue{{}}, {RI_}.",
            "ri_obs": f"Propagation loss in \\cobs{{}}, {RI_}.", "ri": f"Propagation loss difference, {RI_}.",
            "dcfield": f"Sound speed error, {RD_}.", "loss": f"Propagation loss in \\ctrue{{}}, {RD_}.",
            "rd_obs": f"Propagation loss in \\cobs{{}}, {RD_}.", "rd": f"Propagation loss difference, {RD_}."}

    for s, sname, cls in [t for t in M.SITES2 if t[0] == 'atl3']:   # THESIS: the chapter shows ATL3 only
        f = F[s]
        col = INK                                                 # one colour at both sites (26 Nov 2026)
        star = float(f["pl_star_db"])
        z_sim, dc = f["z_sim"], f["dc"]
        zmax = float(max(f["ri_true_section_h_m"].max(), f["rd_true_section_h_m"].max()))
        fig = plt.figure(figsize=(W, H))

        def rect(x, y, ww, h):
            return [x / W, y / H, ww / W, h / H]

        top_axes = [fig.add_axes(rect(xs[k], yb_top, w, ax_h)) for k in range(4)]
        bot_axes = [fig.add_axes(rect(xs[k], yb, w, ax_h)) for k in range(4)]
        ax_p, ax_rit, ax_rio, ax_ri = top_axes
        ax_f, ax_l, ax_rdo, ax_rd = bot_axes
        axs = top_axes + bot_axes
        m = z_sim <= z_sim[min(np.searchsorted(z_sim, zmax), z_sim.size - 1)]

        def bar(mappable, label, ax, ticks, mark=None, mark_name=None, extend="both"):
            """A horizontal colour bar under ``ax`` (a bottom-row panel), in the panel's own file."""
            x_ax = ax.get_position().x0 * W
            cax = fig.add_axes(rect(x_ax + 0.10, yb - xlab_h - BAR_DROP, w - 0.20, 0.07))
            cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend=extend, ticks=list(ticks))   # THESIS: arrows only where the data leave the limits
            cb.ax.set_xticklabels([f"{t:g}".replace("-", "\N{MINUS SIGN}") for t in ticks])
            cb.ax.tick_params(labelsize=8, pad=1.5)
            cb.outline.set_visible(False)
            cb.set_label(label, fontsize=9, labelpad=1, linespacing=1.0)
            if mark is not None:
                cax.axvline(mark, color=INK, lw=1.2)
            if mark_name:
                cax.annotate(mark_name, xy=(mark, 1.0), xycoords=cax.get_xaxis_transform(), xytext=(0, 1.5), textcoords="offset points",
                             ha="center", va="bottom", fontsize=8, color=INK, annotation_clip=False)
            return cax

        # the field mismatch along the section (range-dependent setting)
        rs, zs, bed_s = f["rd_true_section_r_m"] / 1e3, f["rd_true_section_z_m"], f["rd_true_section_h_m"]
        wet = zs[None, :] <= bed_s[:, None]
        err = np.where(wet, f["rd_obs_section_c"].astype(float) - f["rd_true_section_c"].astype(float), np.nan)
        assert float(np.abs(dc[m]).max()) <= DC_LIM, f"{s}: the domain-mean mismatch leaves the fixed axis of (a)"

        # (a) the mismatch profile of the range-independent setting
        ax_p.axvline(0.0, color=INK, lw=0.6)
        ax_p.plot(dc[m], z_sim[m], color=col, lw=1.4)
        ax_p.set_xlim(-DC_LIM, DC_LIM)
        ax_p.set_xticks(list(DC_TICKS), [f"{t:g}".replace("-", "\N{MINUS SIGN}") for t in DC_TICKS])
        end_labels = ax_p.get_xticklabels()
        end_labels[0].set_horizontalalignment("left")
        end_labels[-1].set_horizontalalignment("right")
        ax_p.set_xlabel(DC_LABEL, labelpad=1, linespacing=1.0)
        ax_p.spines[["top", "right"]].set_visible(False)

        # (e) the mismatch field of the range-dependent setting
        dr, dz = rs[1] - rs[0], zs[1] - zs[0]
        ext_s = (rs[0] - dr / 2, rs[-1] + dr / 2, zs[-1] + dz / 2, zs[0] - dz / 2)
        shown = err.copy()
        for k in range(1, shown.shape[1]):
            gapk = np.isnan(shown[:, k])
            shown[gapk, k] = shown[gapk, k - 1]
        pcm_c = ax_f.imshow(shown.T, cmap=DC_CMAP, vmin=-DC_LIM, vmax=DC_LIM, aspect="auto", rasterized=True, extent=ext_s,
                            interpolation="nearest")
        ax_f.fill_between(rs, bed_s, zmax * 1.05, color=SEABED, lw=0, zorder=3)
        ax_f.set_xlim(0, float(rs[-1]))
        dc_lo, dc_hi = float(np.nanmin(err)), float(np.nanmax(err))

        def grid(key):
            rg, zg = f[f"{key}_true_ranges_m"] / 1e3, f[f"{key}_true_depths_m"]
            bed = np.interp(rg, f[f"{key}_true_section_r_m"] / 1e3, f[f"{key}_true_section_h_m"])
            dr_, dz_ = rg[1] - rg[0], zg[1] - zg[0]
            return rg, zg, bed, zg[None, :] <= bed[:, None], (rg[0] - dr_ / 2, rg[-1] + dr_ / 2, zg[-1] + dz_ / 2, zg[0] - dz_ / 2)

        # the loss panels: one continuous colour scale; until then loss above the detection threshold was drawn pale and
        # the bar carried a mark
        CONTINUOUS_LOSS = True
        loss_cmap = base
        pcm_l = plt.cm.ScalarMappable(norm=Normalize(*LOSS_LIM), cmap=loss_cmap)
        site_nums = {"star_db": star, "dc_profile_max_abs_m_s": float(np.abs(dc[m]).max()), "dc_section_min_m_s": dc_lo,
                     "dc_section_max_m_s": dc_hi, "dc_section_p99_abs_m_s": float(np.nanpercentile(np.abs(err), 99))}
        loss_ext = []
        for ax, key, which in ((ax_rit, "ri", "true"), (ax_rio, "ri", "obs"), (ax_l, "rd", "true"), (ax_rdo, "rd", "obs")):
            rk, zk, bk, wk, ek = grid(key)
            pl = f[f"pl_{key}_{which}"].astype(float)
            ax.imshow(pl.T, cmap=loss_cmap, vmin=LOSS_LIM[0], vmax=LOSS_LIM[1], extent=ek, aspect="auto", interpolation="antialiased",
                      rasterized=True)
            ax.fill_between(rk, bk, zmax * 1.05, color=SEABED, lw=0, zorder=3)
            ax.set_xlim(0, float(rk[-1]))
            lo_l, hi_l = float(np.nanmin(pl[wk])), float(np.nanmax(pl[wk]))
            loss_ext.append((lo_l, hi_l))
            site_nums[f"loss_min_max_db_{key}_{which}"] = [lo_l, hi_l]
        pl_lo, pl_hi = min(v[0] for v in loss_ext), max(v[1] for v in loss_ext)

        diff_pcm, diff_ext = {}, {}
        for ax, key in ((ax_ri, "ri"), (ax_rd, "rd")):
            rk, zk, bk, wk, ek = grid(key)
            diff = f[f"pl_{key}_obs"].astype(float) - f[f"pl_{key}_true"].astype(float)
            diff_pcm[key] = ax.imshow(diff.T, cmap=DIFF_CMAP, vmin=-DIFF_LIM, vmax=DIFF_LIM, aspect="auto", rasterized=True,
                                      extent=ek, interpolation="hanning", interpolation_stage="data")
            # 1 Dec 2026 (review of 29 Nov): the detection limit, a loss of pl_star (90 dB) in c_true, drawn over the
            # difference, so that the reader sees where a difference can change detection
            # The loss is averaged as intensity over CONTOUR_AVG_KM in range first: the interference nulls near the
            # source otherwise draw dozens of thin loops that hide the boundary of the detectable region.
            if DRAW_DETECTION_LIMIT:
                from scipy.ndimage import uniform_filter1d
                n_avg = max(1, int(round(CONTOUR_AVG_KM / (rk[1] - rk[0]))))
                inten = uniform_filter1d(10.0 ** (-f[f"pl_{key}_true"].astype(float) / 10.0), n_avg, axis=0, mode="nearest")
                pl_t = np.where(wk, -10.0 * np.log10(inten), np.nan)
                site_nums[f"contour_avg_samples_{key}"] = n_avg
                ax.contour(rk, zk, pl_t.T, levels=[star], colors=[INK], linewidths=0.7, linestyles=[(0, (3, 1.5))], zorder=2)
                # cells beyond the detection limit are faded, since a difference there cannot change detection
                ax.contourf(rk, zk, pl_t.T, levels=[star, np.inf], colors=["white"], alpha=VEIL_ALPHA, zorder=1.5)
                site_nums[f"beyond_limit_share_{key}"] = float(np.mean(pl_t[wk] > star))
            ax.fill_between(rk, bk, zmax * 1.05, color=SEABED, lw=0, zorder=3)
            ax.set_xlim(0, float(rk[-1]))
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch
            if DRAW_DETECTION_LIMIT:
                ax.legend(handles=[Patch(facecolor="#d8d8d8", edgecolor=INK, lw=0.7, ls=(0, (3, 1.5)), label="Beyond detection limit")], loc="lower right",
                          bbox_to_anchor=(1.0, 0.13 if key == "rd" else 0.075), fontsize=8, handlelength=1.6, borderpad=0.3,
                          framealpha=0.9, facecolor="white", edgecolor="none")
            lo_d, hi_d = float(np.nanmin(diff[wk])), float(np.nanmax(diff[wk]))
            diff_ext[key] = extend_of(lo_d, hi_d, -DIFF_LIM, DIFF_LIM)
            d = {"loss_p99_abs_db": float(np.percentile(np.abs(diff[wk]), 99))}
            site_nums[f"loss_diff_p99_abs_db_{key}"] = d["loss_p99_abs_db"]
            site_nums[f"loss_diff_min_max_db_{key}"] = [lo_d, hi_d]
            NOTE_IN_PANEL = False                   # 27 Nov 2026 (rubric: no sentence drawn in an image): the caption says it
            if NOTE_IN_PANEL and p99_up(d) < BLANK_SHARE * DIFF_LIM:  # nearly all cells are drawn white: say so in the panel
                note = f"Difference below {p99_up(d):.1f} dB\nover 99 % of the section"
                ax.text(0.5, 0.56, note, transform=ax.transAxes, ha="center", va="center", fontsize=8, color=INK, zorder=4, linespacing=1.2)
                site_nums[f"note_{key}"] = note
                print(f"  note in panel {s}_{key}: {note!r} (colour limit {DIFF_LIM:g} dB)")

        for ax in axs:
            ax.set_ylim(zmax, 0)
        for ax in (ax_p, ax_f, ax_l, ax_rdo, ax_rd):   # THESIS: two by two, every panel has its depth axis
            ax.set_ylabel("Depth (m)", labelpad=2)
        for ax in axs:
            if ax not in (ax_p, ax_f, ax_l, ax_rdo, ax_rd):
                ax.tick_params(labelleft=False)
            if ax not in (ax_p, ax_f):
                ax.grid(False)
        ax_f.grid(False)
        for ax in axs:
            if ax is not ax_p:
                ax.set_xlabel("Range (km)", labelpad=1)

        site_nums["extend"] = {"dcfield": extend_of(dc_lo, dc_hi, -DC_LIM, DC_LIM), "loss": extend_of(pl_lo, pl_hi, *LOSS_LIM), **diff_ext}
        caxes = {"dcfield": bar(pcm_c, DC_LABEL, ax_f, DC_TICKS, extend=site_nums["extend"]["dcfield"]),
                 "loss": bar(pcm_l, "Propagation loss\n(dB re 1 m)", ax_l, LOSS_TICKS, extend=site_nums["extend"]["loss"]),
                 "rd_obs": bar(pcm_l, "Propagation loss\n(dB re 1 m)", ax_rdo, LOSS_TICKS, extend=site_nums["extend"]["loss"]),   # THESIS: each panel of the quad has its bar
                 "rd": bar(diff_pcm["rd"], "Propagation loss\nerror (dB)", ax_rd, DIFF_TICKS, extend=diff_ext["rd"])}

        save(fig, f"{a.name}_{s}", exts=("pdf",))
        # invisible marks give the panels of a row one height, so the subfigures and their captions align
        keyed = dict(zip([k for k, _ in ORDER], top_axes + bot_axes))
        row_panels = []
        for k, _ in ORDER:
            ax = keyed[k]
            xc = ax.get_position().x0 + ax.get_position().width / 2
            if ax in top_axes:
                ys = (H - 0.02, yb_top - xlab_top + 0.01)
            else:
                ys = (yb + ax_h + 0.02, 0.01)
            marks = [fig.text(xc, yy / H, ".", alpha=0.0, fontsize=1) for yy in ys]
            row_panels.append((f"{s}_{k}", [ax] + ([caxes[k]] if k in caxes else []) + marks))
            # 1 Dec 2026 (review): one propagation loss colour bar, under (f); (g) uses the same scale and keeps the row height
        sizes = save_panels(fig, row_panels, a.name, exts=("pdf",))
        # THESIS (8 Dec 2026): not published any more; the chapter shows the --grid figure (grid_main publishes its panels)
        site_nums["panels_in"] = {k: [round(v[0], 3), round(v[1], 3)] for k, v in sizes.items()}
        for row in (("dcfield", "loss"), ("rd_obs", "rd")):   # THESIS: the rows of the two-by-two figure
            tot = sum(sizes[f"{s}_{k}"][0] for k in row)
            assert tot <= TEXT_WIDTH_IN, f"{s}: a row of two panels is wider than the text ({tot:.2f} in)"
        nums["sites"][s] = site_nums
        plt.close(fig)
        # the subfigure block of the figure (main.tex \inputs it); the labels of the old figure are kept where the panel is the same
        lab = {"atl3": "atl", "celtic_sea": "cs"}[s]
        tex = [f"% generated by experiments/paper_c/figures/fig_cur5_dcloss.py; do not edit (26 Nov 2026: two rows of four panels)"]
        for n, (k, l_) in enumerate(ORDER):
            tex.append(f"\\begin{{subfigure}}[t]{{{sizes[f'{s}_{k}'][0]:.3f}in}}\\centering\n"
                       f"  \\includegraphics{{figures/generated/{a.name}_{s}_{k}.pdf}}\n"
                       f"  \\caption{{{CAPS[k]}}}\\label{{fig:mismatch_{lab}_{l_}}}\n"
                       f"\\end{{subfigure}}" + ("\\hfill" if n % 4 != 3 else ""))
            if n == 3:
                tex += ["", "\\medskip"]
        (style.OUT / f"{a.name}_{s}_panels.tex").write_text("\n".join(tex) + "\n")
        print("wrote", style.OUT / f"{a.name}_{s}_panels.tex")

    (style.OUT / f"{a.name}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print(json.dumps(nums['sites']['atl3'], indent=1))
    return 0


def grid_main(a) -> int:
    """Two rows, ATL3 (deep water) above the Celtic Sea (gravel shelf), five panels in each row, range-independent before
    range-dependent:
      dcprofile  sound speed error of the range-independent model, the domain-mean c_obs minus c_true (one profile)
      dcfield    sound speed error of the range-dependent model, c_obs minus c_true along the section
      loss       propagation loss in c_true, range-dependent model
      ri         propagation loss difference, range-independent model (loss in c_obs minus loss in c_true)
      rd         propagation loss difference, range-dependent model
    The colour scales are fixed and the same in both rows (DC_LIM, LOSS_LIM, DIFF_LIM); the bars are drawn once, under
    the Celtic Sea row. No legend, no contour, no panel title: the sites are named in the caption.
    Writes cur5_dcloss_grid_<site>_<key>.{pdf,png}, cur5_dcloss_grid.{pdf,png} (preview) and cur5_dcloss_panels.tex.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    import style
    # THESIS: tick labels stay at 8 pt.  style.MIN_TICK_PT = 7.0
    from style import INK, TEXT_WIDTH_IN, apply_style, save, save_panels

    if a.out_dir:
        style.OUT = Path(a.out_dir)
    apply_style()
    name = f"{a.name}_grid"
    W = TEXT_WIDTH_IN
    F = {s: np.load(M.OUT_NPZ.format(site=s)) for s, _, _ in M.SITES2}
    if not all("estimate" in f.files and str(f["estimate"]) == "field" for f in F.values()):
        raise SystemExit("the fields are not those of the field estimate (fig_cur5_modes.py --compute SITE)")
    # 7 Dec 2026: no panel of the loss in c_true; it repeated Fig. "regimes" (same date, same sites), which the text now
    # cites for the loss
    KEYS = ("dcprofile", "dcfield", "ri", "rd")
    x0, right, gap_p, gap = 0.55, 0.13, 0.10, 0.10   # THESIS: left margin for the 9 pt depth label and 8 pt ticks; the right
    # margin leaves room between the four panels of a row on the 5.906 in page
    w_p = 0.90                                        # THESIS: profile frame 0.90 in wide (paper 1.02); the sections follow from W
    n_s = len(KEYS) - 1
    w_s = (W - x0 - right - w_p - gap_p - (n_s - 1) * gap) / n_s
    xs = [x0, x0 + w_p + gap_p] + [x0 + w_p + gap_p + k * (w_s + gap) for k in range(1, n_s)]
    ws = [w_p] + [w_s] * n_s
    ax_h, xlab_h, row_gap, bar_h, top, bottom = 1.10, 0.50, 0.10, 0.72, 0.04, 0.02   # THESIS: label and bar strips taller for 9 pt labels and 8 pt ticks (paper 0.46, 0.62)
    H = top + 2 * (ax_h + xlab_h) + row_gap + bar_h + bottom
    yrow = {"atl3": H - top - ax_h, "celtic_sea": H - top - ax_h - xlab_h - row_gap - ax_h}
    DC_LABEL = "Sound speed\nerror $\\Delta c$ ($\\mathrm{m\\,s^{-1}}$)"
    loss_cmap = plt.get_cmap("viridis_r")
    fig = plt.figure(figsize=(W, H), dpi=400)   # THESIS: 400 dpi, the thesis raster rule (paper 300).  6 Dec 2026: rasters in the PDF at 300 dpi; at the default 100 dpi the
    # 25 m range grid (2353 columns) aliased the real 0.5 km ripple of the Celtic Sea loss into vertical stripes

    def rect(x, y, ww, h):
        return [x / W, y / H, ww / W, h / H]

    def fmt(t):
        return f"{t:g}".replace("-", "\N{MINUS SIGN}")

    nums = {"date": M.DATE, "limits": {"dc_m_s": DC_LIM, "loss_db": list(LOSS_LIM), "loss_diff_db": DIFF_LIM}, "sites": {}}
    axes, mappables = {}, {}
    for s, sname, _ in M.SITES2:
        f = F[s]
        z_sim, dc = f["z_sim"], f["dc"]
        zmax = float(max(f["ri_true_section_h_m"].max(), f["rd_true_section_h_m"].max()))
        m = z_sim <= z_sim[min(np.searchsorted(z_sim, zmax), z_sim.size - 1)]
        ax = {k: fig.add_axes(rect(xs[i], yrow[s], ws[i], ax_h)) for i, k in enumerate(KEYS)}
        axes[s] = ax
        assert float(np.abs(dc[m]).max()) <= DC_LIM, f"{s}: the domain-mean error leaves the fixed axis"
        # (a, f) one profile: the error of the range-independent model
        ap_ = ax["dcprofile"]
        ap_.axvline(0.0, color=INK, lw=0.6)
        ap_.plot(dc[m], z_sim[m], color=INK, lw=1.4)
        ap_.set_xlim(-DC_LIM, DC_LIM)
        ap_.set_xticks(list(DC_TICKS), [fmt(t) for t in DC_TICKS])
        labs = ap_.get_xticklabels()
        labs[0].set_horizontalalignment("left")
        labs[-1].set_horizontalalignment("right")
        ap_.set_xlabel(DC_LABEL, labelpad=1, linespacing=1.0)
        ap_.set_ylabel("Depth (m)", labelpad=2)
        ap_.spines[["top", "right"]].set_visible(False)
        # 6 Dec 2026: the site named in the row, in the free lower right of the profile panel
        ap_.text(0.97, 0.03, {"atl3": "ATL3\ndeep water", "celtic_sea": "Celtic Sea\nshelf"}[s], transform=ap_.transAxes,
                 ha="right", va="bottom", fontsize=8, linespacing=1.1, zorder=5,   # THESIS: 8 pt (paper 7 pt)
                 bbox=dict(fc="white", ec="none", pad=0.8))   # white behind the text, over the zero line
        # (b, g) the error along the section: the range-dependent model
        rs, zs, bed_s = f["rd_true_section_r_m"] / 1e3, f["rd_true_section_z_m"], f["rd_true_section_h_m"]
        wet = zs[None, :] <= bed_s[:, None]
        err = np.where(wet, f["rd_obs_section_c"].astype(float) - f["rd_true_section_c"].astype(float), np.nan)
        shown = err.copy()
        for k in range(1, shown.shape[1]):
            g_ = np.isnan(shown[:, k])
            shown[g_, k] = shown[g_, k - 1]
        dr, dz = rs[1] - rs[0], zs[1] - zs[0]
        mappables["dcfield"] = ax["dcfield"].imshow(shown.T, cmap=DC_CMAP, vmin=-DC_LIM, vmax=DC_LIM, aspect="auto",
                                                    rasterized=True, interpolation="nearest",
                                                    extent=(rs[0] - dr / 2, rs[-1] + dr / 2, zs[-1] + dz / 2, zs[0] - dz / 2))
        ax["dcfield"].fill_between(rs, bed_s, zmax * 1.05, color=SEABED, lw=0, zorder=3)
        ax["dcfield"].set_xlim(0, float(rs[-1]))

        def grid(key):
            rg, zg = f[f"{key}_true_ranges_m"] / 1e3, f[f"{key}_true_depths_m"]
            bed = np.interp(rg, f[f"{key}_true_section_r_m"] / 1e3, f[f"{key}_true_section_h_m"])
            dr_, dz_ = rg[1] - rg[0], zg[1] - zg[0]
            return rg, bed, zg[None, :] <= bed[:, None], (rg[0] - dr_ / 2, rg[-1] + dr_ / 2, zg[-1] + dz_ / 2, zg[0] - dz_ / 2)

        # (c, h) loss in c_true, range-dependent model
        rk, bk, wk, ek = grid("rd")
        pl = f["pl_rd_true"].astype(float)
        if "loss" in KEYS:
            ax["loss"].imshow(pl.T, cmap=loss_cmap, vmin=LOSS_LIM[0], vmax=LOSS_LIM[1], extent=ek, aspect="auto",
                              interpolation="antialiased", interpolation_stage="rgba", rasterized=True)
            ax["loss"].fill_between(rk, bk, zmax * 1.05, color=SEABED, lw=0, zorder=3)
            ax["loss"].set_xlim(0, float(rk[-1]))
        mappables["loss"] = plt.cm.ScalarMappable(norm=Normalize(*LOSS_LIM), cmap=loss_cmap)
        sn = {"star_db": float(f["pl_star_db"]), "dc_profile_max_abs_m_s": float(np.abs(dc[m]).max()),
              "dc_section_min_max_m_s": [float(np.nanmin(err)), float(np.nanmax(err))],
              "loss_rd_true_min_max_db": [float(np.nanmin(pl[wk])), float(np.nanmax(pl[wk]))]}
        # (d, i) and (e, j) the loss differences, range-independent before range-dependent
        for key in ("ri", "rd"):
            rk, bk, wk, ek = grid(key)
            diff = f[f"pl_{key}_obs"].astype(float) - f[f"pl_{key}_true"].astype(float)
            mappables[key] = ax[key].imshow(diff.T, cmap=DIFF_CMAP, vmin=-DIFF_LIM, vmax=DIFF_LIM, aspect="auto", rasterized=True,
                                            extent=ek, interpolation="antialiased", interpolation_stage="rgba")   # 6 Dec 2026: area filter when downsampling
            ax[key].fill_between(rk, bk, zmax * 1.05, color=SEABED, lw=0, zorder=3)
            ax[key].set_xlim(0, float(rk[-1]))
            sn[f"loss_diff_min_max_db_{key}"] = [float(np.nanmin(diff[wk])), float(np.nanmax(diff[wk]))]
            sn[f"loss_diff_p99_abs_db_{key}"] = float(np.percentile(np.abs(diff[wk]), 99))
            sn[f"loss_diff_share_beyond_lim_{key}"] = float(np.mean(np.abs(diff[wk]) > DIFF_LIM))
        for k in KEYS:
            ax[k].set_ylim(zmax, 0)
            ax[k].grid(False)
            if k != "dcprofile":
                ax[k].tick_params(labelleft=False)
                ax[k].set_xlabel("Range (km)", labelpad=1)
        nums["sites"][s] = sn

    # one bar per scale, under the Celtic Sea row; the scales are the same in both rows
    yb = yrow["celtic_sea"]
    caxes = {}
    # THESIS: arrows only where the data leave the limits (as in the one-site mode above); each bar serves both rows, so
    # the extremes are taken over both sites (and over both loss-difference panels)
    _sn = list(nums["sites"].values())
    _rng = {"dcfield": [v["dc_section_min_max_m_s"] for v in _sn], "loss": [v["loss_rd_true_min_max_db"] for v in _sn],
            "rd": [v[f"loss_diff_min_max_db_{k_}"] for v in _sn for k_ in ("ri", "rd")]}
    _lim = {"dcfield": (-DC_LIM, DC_LIM), "loss": LOSS_LIM, "rd": (-DIFF_LIM, DIFF_LIM)}
    bar_ext = {k_: extend_of(min(v[0] for v in _rng[k_]), max(v[1] for v in _rng[k_]), *_lim[k_]) for k_ in _rng}
    nums["extend"] = bar_ext
    for key, label, ticks, mark in [b_ for b_ in (("dcfield", DC_LABEL, DC_TICKS, None),
                                    ("loss", "Propagation loss\n(dB re 1 m)", LOSS_TICKS, float(F["atl3"]["pl_star_db"])),
                                    ("rd", "Propagation loss\nerror (dB)", DIFF_TICKS, None)) if b_[0] in KEYS]:
        axk = axes["celtic_sea"][key]
        x_ax = axk.get_position().x0 * W
        wk_ = axk.get_position().width * W
        cax = fig.add_axes(rect(x_ax + 0.10, yb - xlab_h + 0.02 - 0.22, wk_ - 0.20, 0.07))
        cb = fig.colorbar(mappables[key], cax=cax, orientation="horizontal", extend=bar_ext[key], ticks=list(ticks))   # THESIS (paper: "both")
        cb.ax.set_xticklabels([fmt(t) for t in ticks])
        cb.ax.tick_params(labelsize=8, pad=1.5)   # THESIS: 8 pt (paper 7 pt)
        cb.outline.set_visible(False)
        cb.set_label(label, fontsize=9, labelpad=1, linespacing=1.0)   # THESIS: 9 pt (paper 8 pt)
        if mark is not None:
            cax.axvline(mark, color="white", lw=1.6)
            cax.axvline(mark, color=INK, lw=0.8)
        caxes[key] = cax
    # one depth-label position for both profile panels, so the two rows have one column width
    fig.canvas.draw()
    pa = axes["atl3"]["dcprofile"]
    bb = pa.yaxis.label.get_window_extent(fig.canvas.get_renderer())
    x_lab = float(pa.transAxes.inverted().transform((bb.x1, bb.y0))[0])
    for s, _, _ in M.SITES2:
        axes[s]["dcprofile"].yaxis.set_label_coords(x_lab, 0.5)
    save(fig, name, exts=("pdf",))
    # invisible marks give the panels of a row one height, so that the sub-captions of a row align
    panels = []
    for s, _, _ in M.SITES2:
        for k in KEYS:
            axk = axes[s][k]
            xc = axk.get_position().x0 + axk.get_position().width / 2
            y_lo = 0.005 if s == "celtic_sea" else (yrow[s] - xlab_h + 0.005)
            y_hi = yrow[s] + ax_h + 0.03
            marks = [fig.text(xc, yy / H, ".", alpha=0.0, fontsize=1) for yy in (y_lo, y_hi)]
            arts = [axk] + ([caxes[k]] if (s == "celtic_sea" and k in caxes) else []) + marks
            panels.append((f"{s}_{k}", arts))
    sizes = save_panels(fig, panels, name, exts=("pdf",))
    thesis_shim.publish([f"{name}_{s}_{k}" for s, _, _ in M.SITES2 for k in KEYS])   # THESIS: the eight panels of cur5_dcloss_panels.tex
    for s, _, _ in M.SITES2:
        tot = sum(sizes[f"{s}_{k}"][0] for k in KEYS)
        assert tot <= W, f"{s}: the row is wider than the text ({tot:.2f} in)"
        nums["sites"][s]["panels_in"] = {k: [round(v, 3) for v in sizes[f"{s}_{k}"]] for k in KEYS}
    plt.close(fig)
    # \mbox keeps "range-independent" whole, so a two-line sub-caption breaks after the comma
    CAPS = {"dcprofile": "Sound speed error, \\mbox{range-independent} model.",
            "dcfield": "Sound speed error, \\mbox{range-dependent} model.",
            "loss": "Loss in \\ctrue{}, \\mbox{range-dependent} model.",
            "ri": "Loss difference, \\mbox{range-independent} model.",
            "rd": "Loss difference, \\mbox{range-dependent} model."}
    LAB = {"atl3": "atl", "celtic_sea": "cs"}
    tex = ["% generated by experiments/paper_c/figures/fig_cur5_dcloss.py --grid; do not edit (7 Dec 2026: two sites by four panels)",
           "\\captionsetup[sub]{justification=centering}% local to this figure: centred two-line sub-captions"]
    for r, (s, _, _) in enumerate(M.SITES2):
        if r:
            tex += ["", "\\medskip"]
        for n, k in enumerate(KEYS):
            tex.append(f"\\begin{{subfigure}}[t]{{{sizes[f'{s}_{k}'][0]:.3f}in}}\\centering\n"
                       f"  \\includegraphics{{figures/generated/{name}_{s}_{k}.pdf}}\n"
                       f"  \\caption{{{CAPS[k]}}}\\label{{fig:errsec_{LAB[s]}_{k}}}\n"
                       f"\\end{{subfigure}}" + ("\\hfill" if n < len(KEYS) - 1 else ""))
    (style.OUT / f"{a.name}_panels.tex").write_text("\n".join(tex) + "\n")
    (style.OUT / f"{name}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print("wrote", style.OUT / f"{a.name}_panels.tex")
    print(json.dumps(nums, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
