"""One range-dependent mismatch episode and the volume estimates of two exemplar sites (Paper C, Section V; 13 Nov 2026).

In a range-dependent mismatch episode (Stage 4a and the benchmark) the water c_true is the three-dimensional CMEMS
analysis field of the reference date and the estimate c_obs is a whole GLORYS12 reanalysis volume of another day,
unmodified. The policy input holds the column of c_obs at the position of the vehicle. Six panels, each saved as a
file of its own (no panel letter is drawn), for the held-out reference date of fig_pcv4_ssp_sampling.py:

  episode          pictogram of one episode with the ATL3 data of that date: a reference date is drawn; the water volume
                   of that date gives the propagation loss; reanalysis volumes of other days are the candidates; 200 are
                   selected; one is drawn and its column at the vehicle is the profile in the policy input
  <site>_size      root-mean-square of dc = c_obs - c_true at each depth, over all columns: candidate days within the
                   pre-filter, the 200 selected, the forecast error sigma_c(z)
  <site>_profiles  centre column: c_true(z), the 200 selected c_obs(z), the 5-95 % band of the candidate days
  hist             u = dc / sigma_c(z) over every column, level and member of the held-out sets that are drawn
                   (root-mean-square of u within TOL of 1) at the nine sites, by regime
  legend           the key, as a strip of its own

Sites: ATL3 (deep, blue) and the Celtic Sea (shelf, orange). Reads cache/<site>_ch6_volume_eval_my.{npz,npy} and
cache/<site>_field3d.npz (prog-v2 worktree), the reanalysis record cache/<site>_ch6_volume_my.npz (ch6-ssp worktree)
and output/cur5_modes_fields_atl3.npz (loss in the water of the reference date).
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
import fig_pcv4_ssp_sampling as old  # noqa: E402  (constants only)

PAPER_C = HERE.parent
CACHE = paths.CACHE
RECORD = paths.CH6_BUILD / "experiments" / "paper_c" / "cache"
DATE = old.DATE
SITES2 = old.SITES2
Z_MAX = 1000.0
ALPHA = 2.5  # pre-filter of build_ch6_selected_volume.py
TOL = 0.03  # volume_rms_tolerance of build_cur5_configs.py
SEABED = old.SEABED
NAME = "cur5_volume"
DASH = (0, (4, 2))
GREY = "0.80"


def load_set(site: str, block: str = "eval") -> dict:
    """The selected set of a block with the water of every reference date on the native levels (as in the builder)."""
    z = np.load(CACHE / f"{site}_ch6_volume_{block}_my.npz", allow_pickle=False)
    rec = np.load(CACHE / f"{site}_ch6_volume_{block}_my.npy", mmap_mode="r")
    f3 = np.load(CACHE / f"{site}_field3d.npz", allow_pickle=False)
    assert np.allclose(z["lat"], f3["lat"], atol=1e-3) and np.allclose(z["lon"], f3["lon"], atol=1e-3)
    depth, zs = z["depth_native"].astype(float), f3["depths"].astype(float)
    index = {str(x)[:10]: k for k, x in enumerate(f3["dates"])}

    def water(date: str) -> np.ndarray:
        fa = f3["c"][index[date]].astype(float)
        return np.apply_along_axis(lambda col: np.interp(depth, zs, col), -1, fa)

    return {"z": z, "rec": rec, "f3": f3, "depth": depth, "zs": zs, "index": index, "water": water,
            "mask": z["water_mask"], "sc": z["sigma_c_native"].astype(float),
            "dates": [str(x)[:10] for x in z["truth_dates"]], "used": [str(x)[:10] for x in z["used_dates"]],
            "usable": np.abs(z["stat_rms_u"] - 1.0) <= TOL}


def candidates(site: str, S: dict, date: str) -> tuple[np.ndarray, np.ndarray]:
    """Reanalysis volumes of the candidate days of a held-out date within the pre-filter, and their days."""
    import sites

    vol = np.load(RECORD / f"{site}_ch6_volume_my.npz", allow_pickle=False)
    times = vol["times"].astype("datetime64[D]")
    assert np.allclose(vol["depth"], S["depth"])
    ia = [int(np.argmin(np.abs(vol["lat"] - v))) for v in S["f3"]["lat"]]
    ja = [int(np.argmin(np.abs(vol["lon"] - v))) for v in S["f3"]["lon"]]
    C = vol["c"][:, ia][:, :, ja].astype(float)
    first_train = np.datetime64(str(np.load(sites.SITES[site]["pool_train"], allow_pickle=False)["dates"][0])[:10])
    blk = [np.datetime64(d) for d in S["dates"]]
    ok = ((times < first_train) | ((times >= blk[0]) & (times <= blk[-1]))) & (times != np.datetime64(date))
    u = (C[ok] - S["water"](date)[None]) / S["sc"]
    stat = np.sqrt(np.mean(u[:, S["mask"]] ** 2, axis=1))
    return C[ok][stat <= ALPHA], times[ok][stat <= ALPHA]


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

        S = load_set(site)
        i = S["dates"].index(DATE)
        assert S["usable"][i], (site, DATE)
        z_nat, sc, mask = S["depth"], S["sc"], S["mask"]
        truth = S["water"](DATE)  # (lat, lon, native level)
        sel_c = np.asarray(S["rec"][np.sort(S["z"]["sel"][i])], dtype=float)  # (200, lat, lon, native level)
        sel_dev = np.where(mask, sel_c - truth[None], np.nan)
        cand_c, cand_t = candidates(site, S, DATE)
        cand_dev = np.where(mask, cand_c - truth[None], np.nan)
        u_sel = (sel_dev / sc)[:, mask]
        assert abs(float(np.sqrt(np.mean(u_sel**2))) - float(S["z"]["stat_rms_u"][i])) < 1e-6

        # the error at each depth, over all columns, against the published forecast error
        wet = mask.any(axis=(0, 1))
        z_lim = min(Z_MAX, float(z_nat[wet][-1]))
        keep = wet & (z_nat <= z_nat[min(np.searchsorted(z_nat, z_lim), z_nat.size - 1)])
        rms_p = np.sqrt(np.nanmean(cand_dev**2, axis=(0, 1, 2)))
        rms_s = np.sqrt(np.nanmean(sel_dev**2, axis=(0, 1, 2)))
        ax_d.fill_betweenx(z_nat[keep], 0, rms_p[keep], color=GREY, lw=0)
        ax_d.plot(rms_s[keep], z_nat[keep], color=col, lw=1.6)
        ax_d.plot(sc[keep], z_nat[keep], color=INK, lw=1.2, ls=DASH)
        ax_d.set_xlim(0, float(np.ceil(np.nanmax(rms_p[keep]))))
        ax_d.set_ylim(z_lim, 0)
        ax_d.locator_params(axis="x", nbins=3)
        ax_d.set_xlabel("Root-mean-square\n" + r"$\Delta c$ ($\mathrm{m\,s^{-1}}$)", labelpad=1)
        ax_d.set_ylabel("Depth (m)", labelpad=2)
        ax_d.spines[["top", "right"]].set_visible(False)

        # the centre column of the water and of the 200 selected volumes
        ax = ax_p
        region = sites.SITES[site]["region"]
        a_ = int(np.argmin(np.abs(S["f3"]["lat"] - 0.5 * (region["lat_min"] + region["lat_max"]))))
        b_ = int(np.argmin(np.abs(S["f3"]["lon"] - 0.5 * (region["lon_min"] + region["lon_max"]))))
        zs = S["zs"]
        c_true = S["f3"]["c"][S["index"][DATE], a_, b_].astype(float)
        bathy = np.load(old.BATHY_NPZ)[f"{site}_depth"]
        bed_min, zmax = float(np.nanmin(bathy)), float(np.nanmax(bathy))
        mc = mask[a_, b_]
        zc = z_nat[mc]
        if cls == "deep":
            zb, fr = 1000.0, 0.62
            q = lambda zz, zb=zb, fr=fr, zmax=zmax: np.where(np.asarray(zz) <= zb, fr * np.asarray(zz) / zb,  # noqa: E731
                                                             fr + (1 - fr) * (np.asarray(zz) - zb) / (zmax - zb))
            zt = [0, 500, 1000, 3000, 5000]
        else:
            q = lambda zz: np.asarray(zz, dtype=float)  # noqa: E731
            zt = None
        lo, hi = np.percentile(cand_c[:, a_, b_][:, mc], [5, 95], axis=0)
        ax.fill_betweenx(q(zc), lo, hi, color=GREY, lw=0, zorder=1)
        for r_ in sel_c[:, a_, b_][:, mc]:
            ax.plot(r_, q(zc), color=col, lw=0.35, alpha=0.22, zorder=2)
        m = zs <= zc[-1]
        ax.plot(c_true[m], q(zs[m]), color=INK, lw=1.4, zorder=4)
        if site == "atl3":
            rms_k = np.sqrt(np.mean(u_sel**2, axis=1))
            k = int(np.argsort(rms_k)[rms_k.size // 2])  # the member of median error is the one drawn in the pictogram
            ep = {"z": z_nat, "truth": truth, "sel": sel_c, "cand": cand_c, "mask": mask, "centre": (a_, b_), "member": k,
                  "member_rms_u": float(rms_k[k])}
        ax.axhspan(float(q(bed_min)), float(q(zmax)), color=SEABED, lw=0, zorder=0)
        if zt:
            ax.set_yticks([float(q(v)) for v in zt], [str(v) for v in zt])
            ax.axhline(float(q(zb)), color=MUTED, lw=0.6, ls=(0, (4, 3)), zorder=3)
        ax.set_ylim(float(q(zmax)), 0)
        ax.set_xlabel("Sound speed\n($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
        ax.set_ylabel("Depth (m)", labelpad=2)
        allc = sel_c[:, a_, b_][:, mc]
        ax.set_xlim(math.floor(float(min(lo.min(), allc.min())) - 1), math.ceil(float(max(hi.max(), allc.max())) + 1))
        ax.locator_params(axis="x", nbins=3)

        row += [(f"{site}_size", ax_d), (f"{site}_profiles", ax_p)]
        when = np.array(S["used"], dtype="datetime64[D]")[S["z"]["sel"][i]]
        true = np.datetime64(DATE)
        year = when.astype("datetime64[Y]").astype(int) + 1970
        assert true not in when
        season = np.abs((doy(when) - doy(true) + 182) % 365 - 182)
        col_rms = np.sqrt(np.nanmean((sel_dev / sc) ** 2, axis=(0, 3)))
        nums["sites"][site] = {
            "members": int(sel_c.shape[0]), "years": [int(year.min()), int(year.max())],
            "within_60_calendar_days": int((season <= 60).sum()),
            "candidates_within_prefilter": int(cand_c.shape[0]),
            "rms_u_candidates": float(np.sqrt(np.mean(((cand_dev / sc)[:, mask]) ** 2))),
            "rms_u_selected": float(np.sqrt(np.mean(u_sel**2))), "mean_u_selected": float(np.mean(u_sel)),
            "column_rms_u": [float(np.nanmin(col_rms)), float(np.nanmax(col_rms))],
            "columns_with_water": int(mask.any(axis=2).sum()), "size_panel_depth_max_m": z_lim}

    # ---- the nine sites ----
    axh = fig.add_axes(rect(X["hist"][0], y0, X["hist"][1], ax_h))
    e4 = np.linspace(-4, 4, 41)
    x4 = np.linspace(-4, 4, 401)
    axh.plot(x4, np.exp(-0.5 * x4**2) / math.sqrt(2 * math.pi), color=INK, lw=1.0)
    ls = {"deep": "-", "shelf": "--", "shallow": ":"}
    nums["regimes"] = {}
    for cls, sl in old.ALL_SITES.items():
        h, n_, s1, s2, nd = np.zeros(e4.size - 1), 0, 0.0, 0.0, 0
        for s_ in sl:
            S = load_set(s_)
            for i in np.flatnonzero(S["usable"]):
                u = ((np.asarray(S["rec"][np.sort(S["z"]["sel"][i])], dtype=float) - S["water"](S["dates"][i])[None]) / S["sc"])[:, S["mask"]]
                h += np.histogram(u, bins=e4)[0]
                n_, s1, s2, nd = n_ + u.size, s1 + float(u.sum()), s2 + float((u**2).sum()), nd + 1
        axh.step(e4[:-1], h / (n_ * np.diff(e4)), where="post", color=CLASS_COLORS[cls], lw=1.0, ls=ls[cls], label=CLASS_LABEL[cls])
        nums["regimes"][cls] = {"n": int(n_), "dates": nd, "rms_u": math.sqrt(s2 / n_), "mean_u": s1 / n_}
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

    # the ATL3 set of the reference date; the member of median error is the volume drawn
    zs, k, (ca, cb) = ep["z"], ep["member"], ep["centre"]
    wetc = np.argwhere(ep["mask"].any(axis=2))
    up = (zs <= 1500.0) & ep["mask"][ca, cb]
    ct = ep["truth"][ca, cb]
    va, vb = (int(v) for v in wetc[0])  # a second column, as the column at the vehicle
    xa, x1, x2, x3, xd = 0.52, 1.74, 3.20, 4.66, 6.52
    ym = (y_up + y_dn) / 2
    box(xa, ym, 0.90, 0.66, "Reference date\ndrawn for\nthe episode")
    t1 = thumb(x1, y_up, tw)
    for a_, b_ in wetc:
        t1.plot(ep["truth"][a_, b_][up], zs[up], color="0.55", lw=0.3)
    t1.plot(ct[up], zs[up], color=INK, lw=1.3)
    t1.set_ylim(1500, 0)
    above(x1, r"Water field $c_\mathrm{true}$")
    t2 = thumb(x1, y_dn, tw)
    for r_ in ep["cand"][:: max(1, ep["cand"].shape[0] // 40)]:
        t2.plot(r_[ca, cb][up], zs[up], color="0.6", lw=0.3, alpha=0.6)
    t2.set_ylim(1500, 0)
    t2.set_xlim(*t1.get_xlim())
    below(x1, "Reanalysis fields\nof other days")
    t5 = thumb(x2, y_dn, tw)
    t5.axvline(0, color=MUTED, lw=0.5)
    dev = ep["sel"][:, ca, cb] - ct[None]
    for r_ in dev:
        t5.plot(r_[up], zs[up], color=blue, lw=0.3, alpha=0.25)
    t5.plot(dev[k][up], zs[up], color=INK, lw=1.2)
    t5.set_ylim(1500, 0)
    xl_ = float(np.percentile(np.abs(dev[:, up]), 99.5)) * 1.1
    t5.set_xlim(-xl_, xl_)
    below(x2, "200 selected fields,\n" + r"$\Delta c = c_\mathrm{obs} - c_\mathrm{true}$")
    t3 = thumb(x3, y_up, 0.92)
    pl = F["pl_rd_true"].astype(float)
    t3.imshow(pl.T, cmap="viridis_r", vmin=60, vmax=120, aspect="auto", rasterized=True, interpolation="antialiased")
    above(x3, "Propagation loss")
    t4 = thumb(x3, y_dn, tw)
    for a_, b_ in wetc:
        t4.plot(ep["sel"][k, a_, b_][up], zs[up], color=blue, lw=0.3, alpha=0.35)
    t4.plot(ep["truth"][va, vb][up], zs[up], color=INK, lw=1.0)
    t4.plot(ep["sel"][k, va, vb][up], zs[up], color=blue, lw=1.3)
    t4.set_ylim(1500, 0)
    t4.set_xlim(*t1.get_xlim())
    below(x3, r"Column of $c_\mathrm{obs}$" + "\nat the vehicle")
    box(xd, ym, 0.70, 0.56, "Policy", fc="0.93")
    g = tw / 2 + 0.05
    arrow((xa + 0.45, ym + 0.12), (x1 - g, y_up))
    arrow((xa + 0.45, ym - 0.12), (x1 - g, y_dn))
    arrow((x1 + g, y_up), (x3 - 0.51, y_up))
    arrow((x1 + g, y_dn), (x2 - g, y_dn))
    axe.text((x1 + x2) / 2, y_dn + 0.04, "select", ha="center", va="bottom", fontsize=FS)
    arrow((x2 + g, y_dn), (x3 - g, y_dn))
    axe.text((x2 + x3) / 2, y_dn + 0.04, "draw one", ha="center", va="bottom", fontsize=FS)
    arrow((x1 + g, y_up - 0.20), (x2 - 0.10, y_dn + th / 2 + 0.03))
    arrow((x3 + 0.51, y_up), (xd - 0.35, ym + 0.16))
    arrow((x3 + g, y_dn), (xd - 0.35, ym - 0.16), color=blue)
    xm = (x3 + 0.51 + xd - 0.35) / 2
    axe.text(xm + 0.05, y_up + 0.06, "Signal-to-noise\nratio", ha="center", va="bottom", fontsize=FS, linespacing=1.1)
    axe.text(xm + 0.05, y_dn - 0.08, "Profile in the\nobservation", ha="center", va="top", fontsize=FS, linespacing=1.1)
    nums["episode"] = {"member": k, "member_rms_u": ep["member_rms_u"], "vehicle_column": [va, vb], "centre_column": [ca, cb]}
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
         Line2D([], [], color=INK, lw=1.4), Patch(facecolor=SEABED, edgecolor="none")],
        ["Candidate days", "200 selected", r"Forecast error $\sigma_c(z)$", r"$\mathcal{N}(0, 1)$", r"Water $c_\mathrm{true}$", "Seabed"],
        loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=6, frameon=False, handlelength=1.5, columnspacing=1.0, borderaxespad=0.0,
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
