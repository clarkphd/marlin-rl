"""What one estimate error does to the 15 Hz loss field, at two exemplar sites (Paper C, Section V; 12 Nov 2026).

The figure replaces the stacked sections of fig_cur5_modes.py with one row per site that reads from cause to effect:

  <site>_profile  the true profile c_true(z) and one estimate c_obs(z) = c_true(z) + dc(z)
  <site>_error    the estimate error dc(z), and the minimum-to-maximum band over range of the three-dimensional field
                  about its range mean (the lateral variation that one profile cannot contain)
  <site>_loss     15 Hz propagation loss in the true water, three-dimensional field and charted seabed; cells with a
                  loss above the detection limit of a 190 dB source (source level minus noise level minus threshold,
                  from the environment configuration) are drawn pale
  <site>_ri       change in loss with dc added, range-independent setting (one profile, flat seabed)
  <site>_rd       change in loss with dc added, range-dependent setting (three-dimensional field, charted seabed)
  cbar_loss, cbar_change_<site>, legend   strips of their own

A difference panel whose colours are almost all white is annotated inside the panel, so that it does not read as a
plotting fault (21 Nov 2026): where the 99th percentile of the absolute difference over the water cells, rounded up to
0.1 dB, is below BLANK_SHARE of the colour limit of the row, the panel says "Difference below <x> dB over 99 % of the
section". <x> is p99_up() of the plotted field, the function that also writes the macro cfLossNinetyNine<Ri|Rd><site>
of the sentence citing the panel, so the note and the text cannot differ. Nothing is typed by hand.

Nothing is computed here: the fields are output/cur5_modes_fields_<site>.npz (fig_cur5_modes.py --compute), the
definitions of the loss change are those of fig_cur5_modes.py (rd_def "added"), and dc is the member of the 200
time-only estimates of the date whose root-mean-square standardised error is the median of the set. No panel letter is
drawn. The numbers of the manuscript (numbers_modes.tex) still come from fig_cur5_modes.py; this script writes
cur5_losschange_numbers.json with the detection shares only.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig_cur5_modes as M  # noqa: E402  (file names and constants only)

NAME = "cur5_losschange"
SEABED = M.SEABED
PALE = 0.30  # opacity of the loss colours above the detection limit
#: contour level of the difference panels (dB), the level of the 6 dB shares in the text (loss_share_gt6db_pct, cfLossSix*):
#: solid at +6 dB, broken at -6 dB, so that the sign reads without colour (referee, greyscale print)
CONTOUR_DB, CONTOUR_LW = 6.0, 0.45
CONTOUR_POS, CONTOUR_NEG = "solid", (0, (2.2, 1.3))
#: the contour is drawn on the difference averaged over the cells of one image pixel at this resolution (dpi of the PNG
#: panels and of the rasterised image in the PDF): a 25 m sliver at a shifted interference null is narrower than a
#: pixel, is not visible in the colour image, and a line around it would print far wider than the cells it encloses
CONTOUR_DPI = 300
BLANK_SHARE = 0.10  # a difference panel is annotated when 99 % of the water cells lie within this share of the colour limit


def block_mean(a: np.ndarray, k: int, axis: int = 0) -> np.ndarray:
    """Mean over consecutive blocks of k entries along ``axis`` (the last block may be shorter), ignoring NaN (land)."""
    if k <= 1:
        return a
    n = a.shape[axis]
    idx = np.arange(0, n, k)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a block that is all seabed stays NaN
        return np.stack([np.nanmean(np.take(a, range(i, min(i + k, n)), axis=axis), axis=axis) for i in idx], axis=axis)


def p99_up(d: dict) -> float:
    """99th percentile of the absolute loss difference over the water cells, rounded up to 0.1 dB (macro and panel note)."""
    return float(np.ceil(10 * d["loss_p99_abs_db"]) / 10)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--name", default=NAME)
    a = ap.parse_args()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from matplotlib.patches import Patch

    import style
    from style import CLASS_COLORS, INK, MUTED, TEXT_WIDTH_IN, apply_style, save, save_panels

    if a.out_dir:
        style.OUT = Path(a.out_dir)
    apply_style()
    W = TEXT_WIDTH_IN
    F = {s: np.load(M.OUT_NPZ.format(site=s)) for s, _, _ in M.SITES2}
    if not all("estimate" in f.files for f in F.values()):
        raise SystemExit("the fields are not those of the field estimate (fig_cur5_modes.py --compute SITE)")
    # layout (in): per site one row of five panels on one depth axis; under each row a strip with the colour bars
    x0, right, gap = 0.47, 0.06, 0.10
    w_prof, w_err = 0.74, 0.74
    w_sec = (W - x0 - right - w_prof - w_err - 4 * gap) / 3
    xs = [x0, x0 + w_prof + gap, x0 + w_prof + w_err + 2 * gap]
    xs += [xs[2] + w_sec + gap, xs[2] + 2 * (w_sec + gap)]
    ax_h, xlab_h, strip_h, top, row_gap = 1.55, 0.33, 0.40, 0.05, 0.20
    H = top + 2 * (ax_h + xlab_h + strip_h) + row_gap + 0.66   # three legend rows (22 Nov 2026: the contour entry names the quantity)
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, ww, h):
        return [x / W, y / H, ww / W, h / H]

    panels, rows, nums = [], [], {"date": M.DATE, "sites": {}}
    loss_lim = (60.0, 120.0)
    base = plt.get_cmap("viridis_r")

    def bar(pcm, label, x_left, yb, bar_w, extend="both", ticks=None, mark=None):
        cax = fig.add_axes(rect(x_left, yb + strip_h - 0.13, bar_w, 0.07))
        cb = fig.colorbar(pcm, cax=cax, orientation="horizontal", extend=extend, ticks=ticks)
        cb.ax.tick_params(labelsize=7, pad=1.5)
        cb.outline.set_visible(False)
        cb.set_label(label, fontsize=8, labelpad=1)
        if mark is not None:
            cax.axvline(mark, color=INK, lw=1.2)
        return cax

    y = H - top
    for si, (s, sname, cls) in enumerate(M.SITES2):
        f = F[s]
        col = CLASS_COLORS[cls]
        star = float(f["pl_star_db"])
        z_sim, c_true, c_obs, dc = f["z_sim"], f["c_true"], f["c_obs"], f["dc"]
        field_est = "estimate" in f.files and str(f["estimate"]) == "field"
        zmax = float(max(f["ri_true_section_h_m"].max(), f["rd_true_section_h_m"].max()))
        yb = y - ax_h
        axs = [fig.add_axes(rect(xs[k], yb, (w_prof, w_err, w_sec, w_sec, w_sec)[k], ax_h)) for k in range(5)]
        ax_p, ax_e, ax_l, ax_ri, ax_rd = axs
        m = z_sim <= z_sim[min(np.searchsorted(z_sim, zmax), z_sim.size - 1)]

        # (1) the two profiles
        ax_p.plot(c_true[m], z_sim[m], color=INK, lw=1.5)
        ax_p.plot(c_obs[m], z_sim[m], color=col, lw=1.2)
        ax_p.set_xlabel("Sound speed\n($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
        ax_p.set_ylabel("Depth (m)", labelpad=2)
        ax_p.xaxis.set_major_locator(MaxNLocator(2, prune="upper"))

        # (2) the estimate error and the lateral variation of the three-dimensional field about its range mean
        zs, bed_s = f["rd_true_section_z_m"], f["rd_true_section_h_m"]
        sec = f["rd_true_section_c"].astype(float)
        wet = zs[None, :] <= bed_s[:, None]
        if field_est:  # the error of the field estimate along the section: minimum to maximum over range
            lat = np.where(wet, f["rd_obs_section_c"].astype(float) - sec, np.nan)
        else:
            lat = np.where(wet, sec, np.nan)
            lat = lat - np.nanmean(lat, axis=0)[None, :]
        ok = np.isfinite(lat).any(axis=0) & (zs <= zmax)
        lo, hi = np.nanmin(lat[:, ok], axis=0), np.nanmax(lat[:, ok], axis=0)
        ax_e.fill_betweenx(zs[ok], lo, hi, color=col if field_est else MUTED, alpha=0.30 if field_est else 0.45, lw=0)
        ax_e.axvline(0.0, color=INK, lw=0.6)
        ax_e.plot(dc[m], z_sim[m], color=col, lw=1.4)
        xl = float(np.ceil(max(np.abs(dc[m]).max(), -lo.min(), hi.max())))
        ax_e.set_xlim(-xl, xl)
        ax_e.set_xticks([-xl // 2, 0, xl // 2])
        ax_e.set_xlabel("Error $\\Delta c$\n($\\mathrm{m\\,s^{-1}}$)", labelpad=1)

        # (3) loss in the true water; (4, 5) the change with dc added, in the two settings
        def grid(key):
            rg, zg = f[f"{key}_true_ranges_m"] / 1e3, f[f"{key}_true_depths_m"]
            bed = np.interp(rg, f[f"{key}_true_section_r_m"] / 1e3, f[f"{key}_true_section_h_m"])
            dr, dz = rg[1] - rg[0], zg[1] - zg[0]
            return rg, zg, bed, zg[None, :] <= bed[:, None], (rg[0] - dr / 2, rg[-1] + dr / 2, zg[-1] + dz / 2, zg[0] - dz / 2)

        rg, zg, bed, water, ext = grid("rd")
        pl_t, pl_o = f["pl_rd_true"].astype(float), f["pl_rd_obs"].astype(float)
        det_t, det_o = pl_t < star, pl_o < star
        rgba = base(np.clip((pl_t - loss_lim[0]) / (loss_lim[1] - loss_lim[0]), 0, 1))
        rgba[..., 3] = np.where(det_t, 1.0, PALE)
        ax_l.imshow(np.transpose(rgba, (1, 0, 2)), extent=ext, aspect="auto", interpolation="antialiased", rasterized=True)
        pcm_l = plt.cm.ScalarMappable(norm=plt.Normalize(*loss_lim), cmap=base)
        lm = 10.0 if s == "atl3" else float(np.ceil(np.percentile(np.concatenate(
            [np.abs((f[f"pl_{k}_obs"].astype(float) - f[f"pl_{k}_true"].astype(float))[grid(k)[3]]) for k in ("ri", "rd")]), 99)))
        pcm_d = None
        for ax, key in ((ax_ri, "ri"), (ax_rd, "rd")):
            rk, zk, bk, wk, ek = grid(key)
            diff = f[f"pl_{key}_obs"].astype(float) - f[f"pl_{key}_true"].astype(float)
            pcm_d = ax.imshow(diff.T, cmap="PRGn_r", vmin=-lm, vmax=lm, aspect="auto", rasterized=True, extent=ek,
                              interpolation="hanning", interpolation_stage="data")
            # the sign without colour (22 Nov 2026): one contour at +CONTOUR_DB (solid) and one at -CONTOUR_DB (broken) of the
            # difference over the water cells, averaged over the cells that share one image pixel at CONTOUR_DPI (what the
            # colour image can show); a level that no averaged cell passes draws nothing
            kr = max(1, int(np.ceil(rk.size / (w_sec * CONTOUR_DPI))))
            kz = max(1, int(np.ceil(zk.size / (ax_h * CONTOUR_DPI * (zk[-1] - zk[0]) / zmax))))
            rb, zb, db = block_mean(rk, kr), block_mean(zk, kz), block_mean(block_mean(np.where(wk, diff, np.nan), kr, 0), kz, 1)
            raw_n = {+1: int((diff[wk] > CONTOUR_DB).sum()), -1: int((diff[wk] < -CONTOUR_DB).sum())}
            for lev, ls in ((CONTOUR_DB, CONTOUR_POS), (-CONTOUR_DB, CONTOUR_NEG)):
                hit = np.isfinite(db) & (np.sign(lev) * np.nan_to_num(db) > CONTOUR_DB)
                print(f"  {s}_{key} {lev:+g} dB: {raw_n[int(np.sign(lev))]} cells beyond, {int(hit.sum())} of the averaged cells "
                      f"({kr} x {kz} cells each)" + ("; contour drawn" if hit.any() else "; nothing drawn"))
                if hit.any():
                    ax.contour(rb, zb, db.T, levels=[lev], colors=INK, linewidths=CONTOUR_LW, linestyles=[ls], zorder=2)
            ax.fill_between(rk, bk, zmax * 1.05, color=SEABED, lw=0, zorder=3)
            ax.set_xlim(0, float(rk[-1]))
            ax.set_xlabel("Range (km)", labelpad=1)
            dt, do = f[f"pl_{key}_true"].astype(float) < star, f[f"pl_{key}_obs"].astype(float) < star
            nums["sites"].setdefault(s, {})[key] = {
                "detectable_true_pct": float(100 * dt[wk].mean()), "detectable_with_dc_pct": float(100 * do[wk].mean()),
                "detection_differs_pct": float(100 * (dt ^ do)[wk].mean()), "loss_limit_db": lm,
                "loss_median_abs_db": float(np.median(np.abs(diff[wk]))), "loss_p99_abs_db": float(np.percentile(np.abs(diff[wk]), 99)),
                "loss_share_gt6db_pct": float(100 * np.mean(np.abs(diff[wk]) > 6.0))}
            if p99_up(nums["sites"][s][key]) < BLANK_SHARE * lm:  # nearly all cells are drawn white: say so in the panel
                note = f"Difference below {p99_up(nums['sites'][s][key]):.1f} dB\nover 99 % of the section"
                ax.text(0.5, 0.56, note, transform=ax.transAxes, ha="center", va="center", fontsize=8, color=INK, zorder=4, linespacing=1.2)
                print(f"  note in panel {s}_{key}: {note!r} (colour limit {lm:g} dB)")
        ax_l.fill_between(rg, bed, zmax * 1.05, color=SEABED, lw=0, zorder=3)
        ax_l.set_xlim(0, float(rg[-1]))
        ax_l.set_xlabel("Range (km)", labelpad=1)
        for ax in axs:
            ax.set_ylim(zmax, 0)
            if ax is not ax_p:
                ax.tick_params(labelleft=False)
        for ax in (ax_l, ax_ri, ax_rd):
            ax.grid(False)
        for ax in (ax_p, ax_e):
            ax.spines[["top", "right"]].set_visible(False)
        nums["sites"][s].update({"estimate_date": str(f["estimate_date"]), "member_rms_u_grid": float(f["member_rms_u"]),
                                 "error_rms_section_m_s": float(np.sqrt(np.nanmean(lat[:, ok] ** 2))),
                                 "detection_limit_db": star, "dc_max_abs_m_s": float(np.abs(dc[m]).max()),
                                 "lateral_max_abs_m_s": float(max(-lo.min(), hi.max())), "error_axis_limit_m_s": xl})
        rows.append((s, yb, axs))

        ys = yb - xlab_h - strip_h
        cl = bar(pcm_l, r"Propagation loss, $c_\mathrm{true}$ (dB re 1 m)", xs[2] + 0.15, ys, w_sec - 0.30, ticks=[60, 90, 120], mark=star)
        cd = bar(pcm_d, r"Propagation loss difference (dB)", xs[3] + 0.9, ys, 2 * w_sec + gap - 1.8)
        panels += [(f"cbar_loss_{s}", [cl]), (f"cbar_change_{s}", [cd])]
        y = ys - row_gap

    kw = {"frameon": False, "handlelength": 1.6, "columnspacing": 1.4, "borderaxespad": 0.0, "borderpad": 0.0}
    two = [Line2D([], [], color=CLASS_COLORS[c], lw=1.4) for _, _, c in M.SITES2]
    from matplotlib.legend_handler import HandlerTuple
    band = tuple(Patch(facecolor=CLASS_COLORS[c], alpha=0.30, edgecolor="none") for _, _, c in M.SITES2)
    leg = fig.legend([Line2D([], [], color=INK, lw=1.5), tuple(two), band,
                      Patch(facecolor=base(0.5), alpha=PALE, edgecolor="none"), Patch(facecolor=SEABED, edgecolor="none"),
                      (Line2D([], [], color=INK, lw=0.9, ls=CONTOUR_POS), Line2D([], [], color=INK, lw=0.9, ls=CONTOUR_NEG))],
                     [r"Sound speed $c_\mathrm{true}$, domain mean", r"Estimated sound speed $c_\mathrm{obs}$ and error $\Delta c$, domain mean",
                      r"Range of $\Delta c$ along the section", "Below the detection threshold (190 dB source)", "Seabed",
                      f"Propagation loss difference, \N{PLUS-MINUS SIGN}{CONTOUR_DB:g} dB"],
                     loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, **kw)
    panels.append(("legend", [leg]))

    save(fig, a.name, exts=("pdf", "png"))
    # invisible marks give the five panels of a row one height, so the subfigures align in the manuscript
    row_panels = []
    for s, yb, axs in rows:
        for key, ax in zip(("profile", "error", "loss", "ri", "rd"), axs):
            xc = ax.get_position().x0 + ax.get_position().width / 2
            marks = [fig.text(xc, yy / H, ".", alpha=0.0, fontsize=1) for yy in (yb + ax_h + 0.05, yb - 0.45)]
            row_panels.append((f"{s}_{key}", [ax] + marks))
    panels = row_panels + panels
    sizes = save_panels(fig, panels, a.name)
    nums["panels_in"] = {k: [round(v[0], 3), round(v[1], 3)] for k, v in sizes.items()}
    (style.OUT / f"{a.name}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    paper = style.OUT.parent.parent
    if (paper / "main.tex").exists() or paper.resolve() == paths.PAPER.resolve():  # macros only when the panels go to the manuscript (or the release build)
        tag = {"atl3": "Atl", "celtic_sea": "Celtic"}
        lines = ["% Generated by experiments/paper_c/figures/fig_cur5_losschange.py; do not edit by hand."]
        lines.append(f"\\newcommand{{\\cfLossDate}}{{{nums['date']}}}")  # the reference date of both sites (ISO, for \\longdate)
        for s, d in nums["sites"].items():
            lines.append(f"\\newcommand{{\\cfLossDet{tag[s]}}}{{{d['rd']['detectable_true_pct']:.0f}}}")
            for k, K in (("ri", "Ri"), ("rd", "Rd")):
                v = d[k]["detection_differs_pct"]
                lines.append(f"\\newcommand{{\\cfLossFlip{K}{tag[s]}}}{{{v:.1f}}}" if v >= 0.95 or round(v, 1) >= 0.2 else
                             f"\\newcommand{{\\cfLossFlip{K}{tag[s]}}}{{{v:.2f}}}")
            for k, K in (("ri", "Ri"), ("rd", "Rd")):
                v = d[k]["loss_median_abs_db"]
                lines.append(f"\\newcommand{{\\cfLossMed{K}{tag[s]}}}{{{v:.1f}}}" if round(v, 1) >= 0.2 else
                             f"\\newcommand{{\\cfLossMed{K}{tag[s]}}}{{{v:.2f}}}")
                lines.append(f"\\newcommand{{\\cfLossSix{K}{tag[s]}}}{{{d[k]['loss_share_gt6db_pct']:.1f}}}")
                lines.append(f"\\newcommand{{\\cfLossNinetyNine{K}{tag[s]}}}{{{p99_up(d[k]):.1f}}}")
            lines.append(f"\\newcommand{{\\cfLossErrMean{tag[s]}}}{{{d['dc_max_abs_m_s']:.1f}}}")
            lines.append(f"\\newcommand{{\\cfLossErrSection{tag[s]}}}{{{d['lateral_max_abs_m_s']:.1f}}}")
            lines.append(f"\\newcommand{{\\cfLossErrRms{tag[s]}}}{{{d['error_rms_section_m_s']:.1f}}}")
            y, mth, dd = d["estimate_date"].split("-")
            month = ("January February March April May June July August September October November December").split()[int(mth) - 1]
            lines.append(f"\\newcommand{{\\cfLossEstDate{tag[s]}}}{{{int(dd)}~{month} {y}}}")
        tmp = paper / "numbers_losschange.tex.tmp"
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, paper / "numbers_losschange.tex")
    print(json.dumps(nums))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
