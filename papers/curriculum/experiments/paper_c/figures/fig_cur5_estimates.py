"""How a time-only estimate is built, at two exemplar sites (Paper C, Section V; 11 Nov 2026).

ATL3 (deep, blue) and the Celtic Sea (shelf, orange), held-out reference date 2025-08-24, one row per site. The panels
regroup fig_cur5_estimate_origin.py (year, month, size) and fig_pcv4_ssp_sampling.py (profiles, standardised error): the
drawing code and the data are theirs, nothing is computed differently.

  <site>_year      year of each of the 200 selected estimates, the reference date and the training block
  <site>_month     calendar month of each selected estimate, the reference date
  <site>_size      every selected difference dc = c_cand - c_ref against depth (upper 1000 m, or to the deepest model
                   level of the site-centre column), the forecast error sigma_c(z) and the root-mean-square of the 200
                   differences at each depth
  <site>_profiles  the true profile c_true(z), the 200 estimates c_obs = c_true + dc, the 5-95 % band of the candidates
                   and the range of seabed depth of the site
  hist             the standardised error u = dc / sigma_c(z) over every selected set of the held-out block at the nine
                   sites, by regime, against N(0, 1)
  legend_origin, legend_size, legend_profiles   the keys, as strips of their own

Reads cache/<site>_ch6_selected_eval_timeonly_my.npz (prog-v2 worktree; identical to the ch6-ssp copy) and
output/pcv4_ssp_sampling_pool.npz. No panel letter is drawn.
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
import fig_pcv4_ssp_sampling as old  # noqa: E402  (constants and helper functions only)

PAPER_C = HERE.parent
CACHE = paths.CACHE
DATE = old.DATE
SITES2 = old.SITES2
Z_MAX = 1000.0
YEARS = (1993, 2025)
SEABED = old.SEABED
NAME = "cur5_estimates"
DASH = (0, (4, 2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--name", default=NAME)
    a = ap.parse_args()
    sys.path.insert(0, str(PAPER_C))
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import sites
    import style
    from style import CLASS_COLORS, CLASS_LABEL, INK, MUTED, TEXT_WIDTH_IN, apply_style, save, save_panels

    if a.out_dir:
        style.OUT = Path(a.out_dir)
    apply_style()
    P = np.load(old.POOL_NPZ)
    W = TEXT_WIDTH_IN
    ax_h, xlab, gap_row, top = 1.36, 0.34, 0.16, 0.05
    row_h = ax_h + xlab
    hist_h = 1.36
    H = top + 2 * row_h + gap_row * 2 + hist_h + xlab
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    X = {"year": (0.42, 1.70), "month": (2.57, 1.10), "size": (4.12, 1.15), "profiles": (5.72, 1.27)}
    panels, nums = [], {"date": DATE, "sites": {}}
    for r, (site, sname, cls) in enumerate(SITES2):
        col = CLASS_COLORS[cls]
        y0 = H - top - ax_h - r * (row_h + gap_row)
        ax_y, ax_m, ax_d, ax_p = (fig.add_axes(rect(X[k][0], y0, X[k][1], ax_h)) for k in ("year", "month", "size", "profiles"))

        # ---- year, month, size: fig_cur5_estimate_origin.py ----
        sel_path = CACHE / f"{site}_ch6_selected_eval_timeonly_my.npz"
        z = np.load(sel_path, allow_pickle=False)
        attrs = json.loads(str(z["attrs_json"]))
        i = int(np.flatnonzero(z["truth_dates"] == DATE)[0])
        sel = z["sel"][i]
        depth, sigma = z["depth_native"], z["sigma_c_native"]
        dev = z["cand_native"][sel].astype(float) - z["truth_native"][i].astype(float)
        assert float(z["sel_dx_km"][i].max()) == 0.0   # every estimate is the site-centre column
        when = z["cand_dates"][sel].astype("datetime64[D]")
        true = np.datetime64(DATE)
        year = when.astype("datetime64[Y]").astype(int) + 1970
        month = when.astype("datetime64[M]").astype(int) % 12 + 1
        assert year.min() >= YEARS[0] and year.max() <= YEARS[1] and true not in when
        frac = lambda d: (d.astype("datetime64[Y]").astype(int) + 1970  # noqa: E731
                          + (d - d.astype("datetime64[Y]")).astype(float) / 365.25)
        block = [np.datetime64(attrs["window"]["block_first"]), np.datetime64(attrs["window"]["block_last"])]
        pool_train = np.load(sel_path.with_name(sel_path.name.replace("_eval_", "_train_")), allow_pickle=False)["truth_dates"].astype("datetime64[D]")
        assert not np.any((when >= pool_train[0]) & (when < block[0]))
        # the same member set as the pool cache of the profile panel
        assert np.allclose(dev, P[f"{site}_sel_dev"], equal_nan=True) and int(P[f"{site}_truth_index"]) == i

        ny = np.bincount(year - YEARS[0], minlength=YEARS[1] - YEARS[0] + 1)
        ax_y.axvspan(frac(pool_train[0]), frac(block[0]), color=MUTED, alpha=0.22, lw=0)
        ax_y.bar(np.arange(YEARS[0], YEARS[1] + 1) + 0.5, ny, width=1.0, color=col, ec="white", lw=0.6)
        ax_y.axvline(frac(true), color=INK, lw=0.9, ls=DASH)
        ax_y.set_xlim(YEARS[0], YEARS[1] + 1)
        ax_y.set_xticks([1995, 2005, 2015, 2025])
        ax_y.set_xlabel("Year of the estimate", labelpad=1)
        ax_y.set_ylabel("Estimates", labelpad=2)

        nm = np.bincount(month, minlength=13)[1:]
        ax_m.bar(np.arange(1, 13), nm, width=1.0, color=col, ec="white", lw=0.6)
        day = (true - true.astype("datetime64[M]")).astype(int)
        ax_m.axvline(int(DATE[5:7]) - 0.5 + (day + 0.5) / 31.0, color=INK, lw=0.9, ls=DASH)
        ax_m.set_xlim(0.5, 12.5)
        ax_m.set_xticks(np.arange(1, 13))
        ax_m.set_xticklabels(list("JFMAMJJASOND"))
        ax_m.set_xlabel("Month of the estimate", labelpad=1)
        ax_m.set_ylabel("Estimates", labelpad=2)

        z_lim = min(Z_MAX, float(depth[-1]))  # the upper 1000 m, or to the deepest model level of the column
        keep = depth <= depth[min(np.searchsorted(depth, z_lim), depth.size - 1)]
        for d in dev:
            ax_d.plot(d[keep], depth[keep], color=MUTED, lw=0.35, alpha=0.30)
        rms = np.sqrt(np.nanmean(dev ** 2, axis=0))
        ax_d.plot(rms[keep], depth[keep], color=col, lw=1.6)
        ax_d.plot(-rms[keep], depth[keep], color=col, lw=1.6)
        ax_d.plot(sigma[keep], depth[keep], color=INK, lw=1.2, ls=DASH)
        ax_d.plot(-sigma[keep], depth[keep], color=INK, lw=1.2, ls=DASH)
        ax_d.axvline(0, color=MUTED, lw=0.5)
        lim = float(np.ceil(np.nanmax(np.abs(dev[:, keep]))))
        ax_d.set_xlim(-lim, lim)
        ax_d.set_ylim(z_lim, 0)
        ax_d.set_xlabel(r"$\Delta c$ ($\mathrm{m\,s^{-1}}$)", labelpad=1)
        ax_d.set_ylabel("Depth (m)", labelpad=2)
        for ax in (ax_y, ax_m, ax_d):
            ax.spines[["top", "right"]].set_visible(False)

        # ---- profiles: fig_pcv4_ssp_sampling.py, panels (a, b) ----
        ax = ax_p
        z_nat, sc = P[f"{site}_depth_native"], P[f"{site}_sigma_c"]
        pool_dev, sel_dev = P[f"{site}_pool_dev"], P[f"{site}_sel_dev"]
        pool = np.load(sites.SITES[site]["pool_eval"])
        blk_dates = [str(x)[:10] for x in pool["dates"]]
        z_sim = np.asarray(pool["depths"], dtype=np.float64)
        c_true = np.asarray(pool["profiles"][blk_dates.index(DATE)], dtype=np.float64)
        bathy = np.load(old.BATHY_NPZ)[f"{site}_depth"]
        bed_min, zmax = float(np.nanmin(bathy)), float(np.nanmax(bathy))
        m = z_sim <= z_sim[np.searchsorted(z_sim, zmax)]
        devs = np.array([old.dev_on_grid(z_sim, z_nat, dv) for dv in pool_dev])
        lo, hi = np.percentile(c_true[None, :] + devs, [5, 95], axis=0)
        if cls == "deep":
            zb, fr = 1000.0, 0.62
            q = lambda zz, zb=zb, fr=fr, zmax=zmax: np.where(np.asarray(zz) <= zb, fr * np.asarray(zz) / zb,  # noqa: E731
                                                             fr + (1 - fr) * (np.asarray(zz) - zb) / (zmax - zb))
            zt = [0, 250, 500, 750, 1000, 3000, 5000]
        else:
            q = lambda zz: np.asarray(zz, dtype=float)  # noqa: E731
            zt = None
        ax.fill_betweenx(q(z_sim[m]), lo[m], hi[m], color="0.82", lw=0, zorder=1)
        sel_c = c_true[None, :] + np.array([old.dev_on_grid(z_sim, z_nat, dv) for dv in sel_dev])
        for row in sel_c:
            ax.plot(row[m], q(z_sim[m]), color=col, lw=0.35, alpha=0.22, zorder=2)
        ax.plot(c_true[m], q(z_sim[m]), color=INK, lw=1.4, zorder=4)
        ax.axhspan(float(q(bed_min)), float(q(zmax)), color=SEABED, lw=0, zorder=0)
        if zt:
            ax.set_yticks([float(q(v)) for v in zt], [str(v) for v in zt])
            ax.axhline(float(q(zb)), color=MUTED, lw=0.6, ls=(0, (4, 3)), zorder=3)
        ax.set_ylim(float(q(zmax)), 0)
        ax.set_xlabel("Sound speed ($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
        ax.set_ylabel("Depth (m)", labelpad=2)
        cmin, cmax = float(min(lo[m].min(), sel_c[:, m].min())), float(max(hi[m].max(), sel_c[:, m].max()))
        ax.set_xlim(math.floor(cmin - 1), math.ceil(cmax + 1))
        ax.locator_params(axis="x", nbins=4)

        panels += [(f"{site}_year", [ax_y]), (f"{site}_month", [ax_m]), (f"{site}_size", [ax_d]), (f"{site}_profiles", [ax_p])]
        doy = lambda d: (d - d.astype("datetime64[Y]")).astype(int)  # noqa: E731
        season = np.abs((doy(when) - doy(true) + 182) % 365 - 182)
        age = (true - when).astype(float) / 365.25
        nums["sites"][site] = {
            "members": int(len(sel)), "years": [int(year.min()), int(year.max())], "years_used": int((ny > 0).sum()),
            "age_years_median": float(np.median(age)), "after_reference_date": int((when > true).sum()),
            "calendar_days_from_reference_median": float(np.median(season)), "within_60_calendar_days": int((season <= 60).sum()),
            "size_panel_depth_max_m": z_lim, "size_panel_dc_limit_m_s": lim,
            "rms_dev_over_sigma_shown": float(np.sqrt(np.nanmean((dev[:, depth <= z_lim] / sigma[depth <= z_lim]) ** 2))),
            "candidates_after_filter": int(pool_dev.shape[0]), "seabed_min_m": bed_min, "seabed_max_m": zmax,
            "deepest_native_level_m": float(z_nat[-1])}

    # ---- standardised error by regime: fig_pcv4_ssp_sampling.py, panel (c) ----
    yh = xlab
    axh = fig.add_axes(rect(0.42, yh, 2.10, hist_h))
    edges = np.linspace(-4, 4, 41)
    x = np.linspace(-4, 4, 401)
    axh.plot(x, np.exp(-0.5 * x**2) / math.sqrt(2 * math.pi), color=INK, lw=1.2, label="N(0, 1)")
    ls = {"deep": "-", "shelf": "--", "shallow": ":"}
    nums["regimes"] = {}
    for cls, sl in old.ALL_SITES.items():
        u = np.concatenate([old.pooled_u(s_) for s_ in sl])
        h, _ = np.histogram(u, bins=edges)
        dens = h / (u.size * np.diff(edges))
        axh.step(edges[:-1], dens, where="post", color=CLASS_COLORS[cls], lw=1.0, ls=ls[cls], label=CLASS_LABEL[cls])
        nums["regimes"][cls] = {"n": int(u.size), "rms_u": float(np.sqrt(np.mean(u**2))), "mean_u": float(u.mean()),
                                "beyond4": float(np.mean(np.abs(u) > 4))}
    axh.set_xlim(-4, 4)
    axh.set_ylim(0, None)
    axh.set_xlabel(r"$u = \Delta c / \sigma_c(z)$", labelpad=1)
    axh.set_ylabel("Density", labelpad=2)
    axh.legend(loc="upper right", frameon=False, handlelength=1.6, fontsize=8, borderaxespad=0.1)
    panels.append(("hist", [axh]))

    # ---- keys, as strips beside the histogram ----
    class StackedLines(HandlerBase):
        """A legend handle of several lines, one above the other over the full handle length."""

        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            n, arts = len(orig_handle), []
            for i, hh in enumerate(orig_handle):
                yy = -ydescent + height * (0.5 + 0.44 * ((n - 1) / 2 - i))
                arts.append(Line2D([-xdescent, -xdescent + width], [yy, yy], color=hh.get_color(), lw=hh.get_linewidth(),
                                   transform=trans))
            return arts

    two = lambda lw: tuple(Line2D([], [], color=CLASS_COLORS[c], lw=lw) for _, _, c in SITES2)  # noqa: E731
    kw = {"loc": "upper left", "frameon": False, "handlelength": 1.6, "columnspacing": 1.2, "borderaxespad": 0.0,
          "borderpad": 0.0, "handler_map": {tuple: StackedLines()}, "labelspacing": 0.35}
    xl = 3.05
    leg1 = fig.legend([Line2D([], [], color=INK, lw=0.9, ls=DASH), Patch(facecolor=MUTED, alpha=0.22, edgecolor="none")],
                      ["Reference date", "Training block"], bbox_to_anchor=(xl / W, (yh + hist_h) / H), ncol=2, **kw)
    leg2 = fig.legend([Line2D([], [], color=MUTED, lw=0.6), two(1.6), Line2D([], [], color=INK, lw=1.2, ls=DASH)],
                      [r"Each $\Delta c$", "Spread of the 200", r"Forecast error $\pm\sigma_c(z)$"],
                      bbox_to_anchor=(xl / W, (yh + hist_h - 0.34) / H), ncol=3, **kw)
    leg3 = fig.legend([Line2D([], [], color=INK, lw=1.4), two(1.0), Patch(facecolor="0.82", edgecolor="none"),
                       Patch(facecolor=SEABED, edgecolor="none")],
                      ["True profile", "200 selected estimates", "Candidates, 5$-$95 %", "Seabed"],
                      bbox_to_anchor=(xl / W, (yh + hist_h - 0.68) / H), ncol=2, **kw)
    panels += [("legend_origin", [leg1]), ("legend_size", [leg2]), ("legend_profiles", [leg3])]

    save(fig, a.name, exts=("pdf", "png"))
    sizes = save_panels(fig, panels, a.name)
    nums["panels_in"] = {k: [round(v[0], 3), round(v[1], 3)] for k, v in sizes.items()}
    (style.OUT / f"{a.name}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print(json.dumps(nums))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
