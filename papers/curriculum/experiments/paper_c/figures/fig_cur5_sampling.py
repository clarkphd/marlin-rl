"""One Stage 4 episode and the estimate errors of two exemplar sites (Paper C, Section V; 13 Nov 2026).

Six panels, each saved as a file of its own (no panel letter is drawn), for the held-out reference date 2025-08-24:

  episode          pictogram of one Stage 4 episode, with the ATL3 data of that date: a reference date is drawn; the
                   water c_true of that date gives the propagation loss; candidate columns c_cand minus the reference
                   column c_ref give the errors; 200 are selected; one is drawn and added to c_true, and the sum c_obs is
                   the profile in the policy input (the member is that of fig_cur5_losschange.py)
  <site>_size      root-mean-square of dc at each depth: candidates, the 200 selected, the forecast error sigma_c(z)
  <site>_profiles  c_true(z), c_ref(z), the 200 estimates c_obs = c_true + (c_cand - c_ref), the 5-95 % band of the candidates
  hist             u = dc / sigma_c(z) over every selected set of the held-out block at the nine sites, by regime
  legend           the key, as a strip of its own

Sites: ATL3 (deep, blue) and the Celtic Sea (shelf, orange). Reads cache/<site>_ch6_selected_eval_timeonly_my.npz
(prog-v2 worktree), output/pcv4_ssp_sampling_pool.npz and output/cur5_modes_fields_atl3.npz. The dates of the selected
members and the per-site histograms of the 12 Nov version are no longer drawn; their numbers stay in the JSON.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig_cur5_modes as M  # noqa: E402  (field cache of the two example sites)
import fig_pcv4_ssp_sampling as old  # noqa: E402  (constants and helper functions only)

PAPER_C = HERE.parent
CACHE = paths.CACHE
DATE = old.DATE
SITES2 = old.SITES2
Z_MAX = 1000.0
YEARS = (1993, 2025)
SEABED = old.SEABED
NAME = "cur5_sampling"
DASH = (0, (4, 2))
DOT = (0, (1, 1.6))
GREY = "0.80"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--name", default=NAME)
    a = ap.parse_args()
    sys.path.insert(0, str(PAPER_C))
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

    import sites
    import style
    from style import CLASS_COLORS, CLASS_LABEL, INK, MUTED, TEXT_WIDTH_IN, apply_style, save, save_panels

    if a.out_dir:
        style.OUT = Path(a.out_dir)
    apply_style()
    P = np.load(old.POOL_NPZ)
    W = TEXT_WIDTH_IN
    eh, ax_h, xlab, gap, leg_h = 1.92, 1.40, 0.46, 0.20, 0.42
    H = 0.04 + eh + gap + ax_h + xlab + leg_h
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    y0 = leg_h + xlab
    X = {("atl3", "size"): (0.44, 0.90), ("atl3", "profiles"): (1.84, 0.96), ("celtic_sea", "size"): (3.26, 0.90),
         ("celtic_sea", "profiles"): (4.64, 0.96), "hist": (6.06, 1.02)}
    panels, row, nums, ep = [], [], {"date": DATE, "sites": {}}, {}
    doy = lambda d: (d - d.astype("datetime64[Y]")).astype(int)  # noqa: E731
    for site, sname, cls in SITES2:
        col = CLASS_COLORS[cls]
        ax_d, ax_p = (fig.add_axes(rect(*X[(site, k)][:1], y0, X[(site, k)][1], ax_h)) for k in ("size", "profiles"))

        sel_path = CACHE / f"{site}_ch6_selected_eval_timeonly_my.npz"
        z = np.load(sel_path, allow_pickle=False)
        i = int(np.flatnonzero(z["truth_dates"] == DATE)[0])
        sel = z["sel"][i]
        depth = z["depth_native"]
        dev = z["cand_native"][sel].astype(float) - z["truth_native"][i].astype(float)
        when = z["cand_dates"][sel].astype("datetime64[D]")
        true = np.datetime64(DATE)
        year = when.astype("datetime64[Y]").astype(int) + 1970
        assert year.min() >= YEARS[0] and year.max() <= YEARS[1] and true not in when
        # the same member set as the pool cache of the candidates
        assert np.allclose(dev, P[f"{site}_sel_dev"], equal_nan=True) and int(P[f"{site}_truth_index"]) == i
        z_nat, sc = P[f"{site}_depth_native"], P[f"{site}_sigma_c"]
        pool_dev, sel_dev = P[f"{site}_pool_dev"].astype(float), P[f"{site}_sel_dev"].astype(float)
        u_pool = (pool_dev / sc[None, :]).ravel()
        u_sel = (sel_dev / sc[None, :]).ravel()
        u_pool, u_sel = u_pool[np.isfinite(u_pool)], u_sel[np.isfinite(u_sel)]

        # the spread at each depth against the published forecast error
        z_lim = min(Z_MAX, float(z_nat[-1]))
        keep = z_nat <= z_nat[min(np.searchsorted(z_nat, z_lim), z_nat.size - 1)]
        rms_p = np.sqrt(np.nanmean(pool_dev**2, axis=0))
        rms_s = np.sqrt(np.nanmean(sel_dev**2, axis=0))
        ax_d.fill_betweenx(z_nat[keep], 0, rms_p[keep], color=GREY, lw=0)
        ax_d.plot(rms_s[keep], z_nat[keep], color=col, lw=1.6)
        ax_d.plot(sc[keep], z_nat[keep], color=INK, lw=1.2, ls=DASH)
        ax_d.set_xlim(0, float(np.ceil(np.nanmax(rms_p[keep]))))
        ax_d.set_ylim(z_lim, 0)
        ax_d.locator_params(axis="x", nbins=3)
        ax_d.set_xlabel("Root-mean-square\n" + r"$\Delta c$ ($\mathrm{m\,s^{-1}}$)", labelpad=1)
        ax_d.set_ylabel("Depth (m)", labelpad=2)
        ax_d.spines[["top", "right"]].set_visible(False)

        # the estimates as profiles (fig_pcv4_ssp_sampling.py)
        ax = ax_p
        pool = np.load(sites.SITES[site]["pool_eval"])
        blk_dates = [str(x)[:10] for x in pool["dates"]]
        z_sim = np.asarray(pool["depths"], dtype=np.float64)
        c_true = np.asarray(pool["profiles"][blk_dates.index(DATE)], dtype=np.float64)
        bathy = np.load(old.BATHY_NPZ)[f"{site}_depth"]
        bed_min, zmax = float(np.nanmin(bathy)), float(np.nanmax(bathy))
        m = z_sim <= z_sim[np.searchsorted(z_sim, zmax)]
        devs = np.array([old.dev_on_grid(z_sim, z_nat, dv) for dv in pool_dev])
        if cls == "deep":
            zb, fr = 1000.0, 0.62
            q = lambda zz, zb=zb, fr=fr, zmax=zmax: np.where(np.asarray(zz) <= zb, fr * np.asarray(zz) / zb,  # noqa: E731
                                                             fr + (1 - fr) * (np.asarray(zz) - zb) / (zmax - zb))
            zt = [0, 500, 1000, 3000, 5000]
        else:
            q = lambda zz: np.asarray(zz, dtype=float)  # noqa: E731
            zt = None
        lo, hi = np.percentile(c_true[None, :] + devs, [5, 95], axis=0)
        ax.fill_betweenx(q(z_sim[m]), lo[m], hi[m], color=GREY, lw=0, zorder=1)
        sel_c = c_true[None, :] + np.array([old.dev_on_grid(z_sim, z_nat, dv) for dv in sel_dev])
        for r_ in sel_c:
            ax.plot(r_[m], q(z_sim[m]), color=col, lw=0.35, alpha=0.22, zorder=2)
        ax.plot(c_true[m], q(z_sim[m]), color=INK, lw=1.4, zorder=4)
        # the reference column of the set, over its own depths: the selected errors are differences from this column
        c_ref = np.asarray(z["truth_sim"][i], dtype=np.float64)
        mr = m & (z_sim <= float(depth[np.isfinite(z["truth_native"][i])].max()))
        ax.plot(c_ref[mr], q(z_sim[mr]), color="white", lw=1.0, zorder=5)
        ax.plot(c_ref[mr], q(z_sim[mr]), color=INK, lw=1.0, ls=DOT, zorder=6)
        if site == "atl3":
            ep = {"z": z_sim, "c_true": c_true, "c_ref": np.where(mr, c_ref, np.nan), "dev": sel_c - c_true[None, :], "cand": devs}
        ax.axhspan(float(q(bed_min)), float(q(zmax)), color=SEABED, lw=0, zorder=0)
        if zt:
            ax.set_yticks([float(q(v)) for v in zt], [str(v) for v in zt])
            ax.axhline(float(q(zb)), color=MUTED, lw=0.6, ls=(0, (4, 3)), zorder=3)
        ax.set_ylim(float(q(zmax)), 0)
        ax.set_xlabel("Sound speed\n($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
        ax.set_ylabel("Depth (m)", labelpad=2)
        ax.set_xlim(math.floor(float(min(lo[m].min(), sel_c[:, m].min())) - 1), math.ceil(float(max(hi[m].max(), sel_c[:, m].max())) + 1))
        ax.locator_params(axis="x", nbins=3)

        row += [(f"{site}_size", ax_d), (f"{site}_profiles", ax_p)]
        season = np.abs((doy(when) - doy(true) + 182) % 365 - 182)
        nums["sites"][site] = {
            "members": int(len(sel)), "years": [int(year.min()), int(year.max())],
            "within_60_calendar_days": int((season <= 60).sum()),
            "candidates": int(pool_dev.shape[0]), "rms_u_candidates": float(np.sqrt(np.mean(u_pool**2))),
            "rms_u_selected": float(np.sqrt(np.mean(u_sel**2))), "candidates_beyond_6": float(np.mean(np.abs(u_pool) > 6)),
            "size_panel_depth_max_m": z_lim,
            "c_true_minus_c_ref_rms": float(np.sqrt(np.mean((c_true[mr] - c_ref[mr]) ** 2))),
            "c_true_minus_c_ref_mean": float(np.mean(c_true[mr] - c_ref[mr]))}

    # ---- the nine sites ----
    axh = fig.add_axes(rect(X["hist"][0], y0, X["hist"][1], ax_h))
    e4 = np.linspace(-4, 4, 41)
    x4 = np.linspace(-4, 4, 401)
    axh.plot(x4, np.exp(-0.5 * x4**2) / math.sqrt(2 * math.pi), color=INK, lw=1.0)
    ls = {"deep": "-", "shelf": "--", "shallow": ":"}
    nums["regimes"] = {}
    for cls, sl in old.ALL_SITES.items():
        u = np.concatenate([old.pooled_u(s_) for s_ in sl])
        h, _ = np.histogram(u, bins=e4)
        axh.step(e4[:-1], h / (u.size * np.diff(e4)), where="post", color=CLASS_COLORS[cls], lw=1.0, ls=ls[cls], label=CLASS_LABEL[cls])
        nums["regimes"][cls] = {"n": int(u.size), "rms_u": float(np.sqrt(np.mean(u**2))), "mean_u": float(u.mean())}
    axh.set_xlim(-4, 4)
    axh.set_xticks([-4, 0, 4])
    axh.set_ylim(0, 0.75)
    axh.set_xlabel("Standardised error\n" + r"$u = \Delta c / \sigma_c(z)$", labelpad=1)
    axh.set_ylabel("Density", labelpad=2)
    axh.spines[["top", "right"]].set_visible(False)
    axh.legend(loc="upper left", frameon=False, handlelength=1.3, fontsize=6.5, borderaxespad=0.0, labelspacing=0.15, handletextpad=0.4)
    row.append(("hist", axh))

    # ---- pictogram of one episode, drawn in inches ----
    ex, ew = 0.04, W - 0.08
    ey = y0 + ax_h + gap
    axe = fig.add_axes(rect(ex, ey, ew, eh))
    axe.set_xlim(0, ew)
    axe.set_ylim(0, eh)
    axe.axis("off")
    F = np.load(M.OUT_NPZ.format(site="atl3"))
    blue = CLASS_COLORS["deep"]
    y_up, y_dn, th, tw = 1.42, 0.64, 0.56, 0.58  # centre lines of the two lanes, thumbnail height and width
    FS = 7.5

    def box(xc, yc, w, h, text, fc="white"):
        axe.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.05", fc=fc, ec=INK, lw=0.8))
        axe.text(xc, yc, text, ha="center", va="center", fontsize=FS, linespacing=1.1)

    def arrow(p, q_, color=INK):
        axe.add_patch(FancyArrowPatch(p, q_, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=color, shrinkA=0, shrinkB=0))

    def thumb(xc, yc, w):
        t = fig.add_axes(rect(ex + xc - w / 2, ey + yc - th / 2, w, th))
        t.set_xticks([])
        t.set_yticks([])
        t.grid(False)
        for sp in t.spines.values():
            sp.set_linewidth(0.6)
        return t

    def above(xc, text):
        axe.text(xc, y_up + th / 2 + 0.04, text, ha="center", va="bottom", fontsize=FS)

    def below(xc, text):
        axe.text(xc, y_dn - th / 2 - 0.05, text, ha="center", va="top", fontsize=FS, linespacing=1.2)

    # the ATL3 set of the reference date and the member of the loss panels (Fig. 3), on the simulator grid
    zs, ct, k = ep["z"], ep["c_true"], int(F["member"])
    assert np.allclose(zs, F["z_sim"]) and np.allclose(ep["dev"][k], F["dc"]) and np.allclose(ct + ep["dev"][k], F["c_obs"])
    dcv, co = ep["dev"][k], ct + ep["dev"][k]
    up = zs <= 1500.0
    xa, x1, x2, x3, xd = 0.52, 1.74, 3.20, 4.66, 6.52
    ym = (y_up + y_dn) / 2
    box(xa, ym, 0.90, 0.66, "Reference date\ndrawn for\nthe episode")
    t1 = thumb(x1, y_up, tw)
    t1.plot(ct[up], zs[up], color=INK, lw=1.3)
    t1.set_ylim(1500, 0)
    above(x1, r"Water $c_\mathrm{true}$")
    t2 = thumb(x1, y_dn, tw)
    cref = ep["c_ref"]
    for r_ in ep["cand"][::20]:
        t2.plot((cref + r_)[up], zs[up], color="0.6", lw=0.3, alpha=0.6)
    t2.plot(cref[up], zs[up], color="white", lw=1.2)
    t2.plot(cref[up], zs[up], color=INK, lw=1.1, ls=DOT)
    t2.set_ylim(1500, 0)
    t2.set_xlim(*t1.get_xlim())
    below(x1, "Columns of other dates " + r"$c_\mathrm{cand}$" + ",\n" + r"reference column $c_\mathrm{ref}$")
    t5 = thumb(x2, y_dn, tw)
    t5.axvline(0, color=MUTED, lw=0.5)
    for r_ in ep["dev"]:
        t5.plot(r_[up], zs[up], color=blue, lw=0.3, alpha=0.25)
    t5.plot(dcv[up], zs[up], color=INK, lw=1.2)
    t5.set_ylim(1500, 0)
    xl_ = float(np.percentile(np.abs(ep["dev"][:, up]), 99.5)) * 1.1
    t5.set_xlim(-xl_, xl_)
    below(x2, "200 selected errors\n" + r"$\Delta c = c_\mathrm{cand} - c_\mathrm{ref}$")
    t3 = thumb(x3, y_up, 0.92)
    pl = F["pl_rd_true"].astype(float)
    t3.imshow(pl.T, cmap="viridis_r", vmin=60, vmax=120, aspect="auto", rasterized=True, interpolation="antialiased")
    above(x3, "Propagation loss")
    t4 = thumb(x3, y_dn, tw)
    t4.plot(ct[up], zs[up], color=INK, lw=1.0)
    t4.plot(co[up], zs[up], color=blue, lw=1.3)
    t4.set_ylim(1500, 0)
    t4.set_xlim(*t1.get_xlim())
    below(x3, "Estimate\n" + r"$c_\mathrm{obs} = c_\mathrm{true} + \Delta c$")
    box(xd, ym, 0.70, 0.56, "Policy", fc="0.93")
    g = tw / 2 + 0.05
    arrow((xa + 0.45, ym + 0.12), (x1 - g, y_up))
    arrow((xa + 0.45, ym - 0.12), (x1 - g, y_dn))
    arrow((x1 + g, y_up), (x3 - 0.51, y_up))
    arrow((x1 + g, y_dn), (x2 - g, y_dn))
    axe.text((x1 + x2) / 2, y_dn + 0.04, "select", ha="center", va="bottom", fontsize=FS)
    arrow((x2 + g, y_dn), (x3 - g, y_dn))
    axe.text((x2 + x3) / 2, y_dn + 0.04, "draw one", ha="center", va="bottom", fontsize=FS)
    arrow((x1 + g, y_up - 0.20), (x3 - g, y_dn + 0.22))
    arrow((x3 + 0.51, y_up), (xd - 0.35, ym + 0.16))
    arrow((x3 + g, y_dn), (xd - 0.35, ym - 0.16), color=blue)
    xm = (x3 + 0.51 + xd - 0.35) / 2
    axe.text(xm + 0.05, y_up + 0.06, "Signal-to-noise\nratio", ha="center", va="bottom", fontsize=FS, linespacing=1.1)
    axe.text(xm + 0.05, y_dn - 0.08, "Profile in the\nobservation", ha="center", va="top", fontsize=FS, linespacing=1.1)
    panels.append(("episode", [axe, t1, t2, t3, t4, t5]))

    # ---- key ----
    class StackedLines(HandlerBase):
        """A legend handle of several lines, one above the other over the full handle length."""

        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            n, arts = len(orig_handle), []
            for k_, hh in enumerate(orig_handle):
                yy = -ydescent + height * (0.5 + 0.44 * ((n - 1) / 2 - k_))
                arts.append(Line2D([-xdescent, -xdescent + width], [yy, yy], color=hh.get_color(), lw=hh.get_linewidth(), transform=trans))
            return arts

    two = tuple(Line2D([], [], color=CLASS_COLORS[c], lw=1.4) for _, _, c in SITES2)
    leg = fig.legend(
        [Patch(facecolor=GREY, edgecolor="none"), two, Line2D([], [], color=INK, lw=1.2, ls=DASH), Line2D([], [], color=INK, lw=1.0),
         Line2D([], [], color=INK, lw=1.4), Line2D([], [], color=INK, lw=1.0, ls=DOT), Patch(facecolor=SEABED, edgecolor="none")],
        ["Candidates", "200 selected", r"Forecast error $\sigma_c(z)$", r"$\mathcal{N}(0, 1)$", r"True profile $c_\mathrm{true}$",
         r"Reference column $c_\mathrm{ref}$", "Seabed"],
        loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=7, frameon=False, handlelength=1.5, columnspacing=1.0, borderaxespad=0.0,
        borderpad=0.0, handler_map={tuple: StackedLines()}, labelspacing=0.35, handletextpad=0.5, fontsize=7.5)
    panels.append(("legend", [leg]))

    save(fig, a.name, exts=("pdf", "png"))
    # invisible marks give the five panels of the row one height, so the subfigures align in the manuscript
    row_panels = []
    for key, ax in row:
        xc = ax.get_position().x0 + ax.get_position().width / 2
        marks = [fig.text(xc, yy / H, ".", alpha=0.0, fontsize=1) for yy in (y0 + ax_h + 0.05, y0 - 0.45)]
        row_panels.append((key, [ax] + marks))
    sizes = save_panels(fig, panels[:1] + row_panels + panels[1:], a.name)
    nums["panels_in"] = {k_: [round(v[0], 3), round(v[1], 3)] for k_, v in sizes.items()}
    (style.OUT / f"{a.name}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print(json.dumps(nums["panels_in"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
