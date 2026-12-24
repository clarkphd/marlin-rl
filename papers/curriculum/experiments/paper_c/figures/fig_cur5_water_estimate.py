#!/usr/bin/env python3
"""Paper C: how the water (c_true) and the estimate (c_obs) of one episode are made, in both settings.

Four panels, each its own subfigure (style.save_panels), for one site and one reference date:

* ``ri``        the range-independent water: the domain-mean reanalysis profile of the date at every range, over a flat
                seabed at the median depth of the domain. Colour: sound speed minus that profile, c - c_true(z), which is
                zero at every range and depth by construction (an array of zeros is drawn), so the panel is blank;
* ``rd``        the range-dependent water: the reanalysis field of the same date along a west-east section through the
                site centre, over the charted seabed, on the same colour scale: the field minus the same domain-mean
                profile c_true(z) (the black profile of the fourth panel), positive where the water is faster;
* ``columns``   the site-centre reanalysis column on the reference date (c_ref) and on the date of one estimate (c_cand);
* ``estimate``  the domain-mean profile (c_true) and the estimate c_obs = c_true + Delta c, Delta c = c_cand - c_ref.

The estimate drawn is the member of the selected set of the date whose standardised error is the median of the set.
Reads the caches of the prog-v2 worktree (3-D field, dated profiles) and a selection file (``--selection``).

    python fig_cur5_water_estimate.py [--site grand_banks] [--date 2025-08-24] [--selection PATH] [--out-dir DIR]

Figure audit, 11 Nov 2026: the colour bar is labelled with the manuscript's symbol, c - c_true(z) (it read c - c-bar(z)
while the caption said c_true), and the units are typeset as in the other figures. No value is changed.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (every location; see paths.py)
import argparse
import datetime
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402
from style import INK, MUTED, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "cur5_water_estimate"
PV2 = paths.CODE
BATHY = HERE.parent / "output" / "benchmark_cur5" / "bathymetry.npz"
PAPER = paths.PAPER
SEABED = "#9c8468"
ESTIMATE = "#1f77b4"
KM_PER_DEG = 111.195


def load(site: str, date: str, selection: Path):
    sys.path.insert(0, str(PV2))
    import sites

    info = sites.SITES[site]
    f3 = np.load(PV2 / "cache" / f"{site}_field3d.npz", allow_pickle=False)
    k = [str(d)[:10] for d in f3["dates"]].index(date)
    z = np.asarray(f3["depths"], dtype=float)
    lat, lon = np.asarray(f3["lat"], dtype=float), np.asarray(f3["lon"], dtype=float)
    reg = info["region"]
    lat_c, lon_c = 0.5 * (reg["lat_min"] + reg["lat_max"]), 0.5 * (reg["lon_min"] + reg["lon_max"])

    b = np.load(BATHY, allow_pickle=False)
    bx, by, bd = np.asarray(b[f"{site}_x"], float), np.asarray(b[f"{site}_y"], float), np.abs(np.asarray(b[f"{site}_depth"], float))
    scale = 1e-3 if np.abs(bx).max() > 1000 else 1.0  # metres or kilometres
    x_km = (bx - bx.mean()) * scale
    row = int(np.argmin(np.abs(by - by.mean())))
    # the depth grid is (x, y) or (y, x): take the section along x at the central y
    seabed = bd[:, row] if bd.shape[0] == bx.size else bd[row, :]
    flat = float(np.median(bd))

    # west-east section of the 3-D field through the site centre (bilinear in latitude and longitude)
    lon_s = lon_c + x_km / (KM_PER_DEG * np.cos(np.radians(lat_c)))
    c = np.asarray(f3["c"][k], dtype=float)  # (lat, lon, depth)
    fi = np.interp(lat_c, lat, np.arange(lat.size))
    i0 = int(np.clip(np.floor(fi), 0, lat.size - 2))
    c_lat = (1 - (fi - i0)) * c[i0] + (fi - i0) * c[i0 + 1]  # (lon, depth)
    fj = np.interp(lon_s, lon, np.arange(lon.size))
    j0 = np.clip(np.floor(fj).astype(int), 0, lon.size - 2)
    wj = (fj - j0)[:, None]
    section = (1 - wj) * c_lat[j0] + wj * c_lat[j0 + 1]  # (x, depth)

    for key in ("pool_eval", "pool_train"):
        pool = np.load(info[key], allow_pickle=False)
        dates = [str(d)[:10] for d in pool["dates"]]
        if date in dates:
            mean = np.asarray(pool["profiles"][dates.index(date)], dtype=float)
            break
    else:
        raise SystemExit(f"{date} is in neither dated pool of {site}")

    s = np.load(selection, allow_pickle=False)
    i = [str(d)[:10] for d in s["truth_dates"]].index(date)
    zn = np.asarray(s["depth_native"], float)
    ci = np.asarray(s["truth_native"][i], float)
    cand = np.asarray(s["cand_native"], float)[np.asarray(s["sel"][i])]
    u = (cand - ci[None, :]) / np.asarray(s["sigma_c_native"], float)[None, :]
    rms = np.sqrt(np.nanmean(u * u, axis=1))
    m = int(np.argsort(rms)[rms.size // 2])
    cj = cand[m]
    ok = np.isfinite(cj - ci)
    dev = np.interp(z, zn[ok], (cj - ci)[ok])
    dt = float(np.asarray(s["sel_dt_days"])[i, m])
    dx = float(np.asarray(s["sel_dx_km"])[i, m])
    return {"z": z, "x": x_km, "section": section, "mean": mean, "seabed": seabed, "flat": flat, "zn": zn, "ci": ci, "cj": cj,
            "obs": mean + dev, "dt": dt, "dx": dx, "label": info["label"]}


def lateral_span() -> dict[str, float]:
    """Span of sound speed (maximum minus minimum) over the reanalysis cells inside each site domain at one depth:
    the largest over depth on each date, then the median over dates."""
    sys.path.insert(0, str(PV2))
    import sites

    out = {}
    for site, info in sites.SITES.items():
        path = PV2 / "cache" / f"{site}_field3d.npz"
        if not path.exists():
            continue
        f3 = np.load(path, allow_pickle=False)
        reg = info["region"]
        la = (f3["lat"] >= reg["lat_min"] - 1e-6) & (f3["lat"] <= reg["lat_max"] + 1e-6)
        lo = (f3["lon"] >= reg["lon_min"] - 1e-6) & (f3["lon"] <= reg["lon_max"] + 1e-6)
        c = np.asarray(f3["c"], dtype=float)[:, la][:, :, lo]
        c = c.reshape(c.shape[0], -1, c.shape[-1])  # (date, cell, depth)
        span = np.where(np.isfinite(c).sum(axis=1) >= 4, np.nanmax(c, axis=1) - np.nanmin(c, axis=1), np.nan)
        out[site] = float(np.median(np.nanmax(span, axis=1)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--site", default="grand_banks")
    ap.add_argument("--date", default="2025-08-24")
    ap.add_argument("--selection", default=None, help="selection file (default: the held-out time-only set of the site)")
    ap.add_argument("--paper", type=Path, default=PAPER)
    ap.add_argument("--name", default=NAME, help="output name (another name leaves the manuscript figure untouched)")
    ap.add_argument("--out-dir", type=Path, default=None, help="write the figure files here instead of figures/generated")
    a = ap.parse_args()
    sel = Path(a.selection) if a.selection else PV2 / "cache" / f"{a.site}_ch6_selected_eval_timeonly_my.npz"
    d = load(a.site, a.date, sel)
    print(f"{d['label']} {a.date}: estimate member {d['dt']:+.0f} days, {d['dx']:.0f} km; flat seabed {d['flat']:.0f} m; "
          f"charted {d['seabed'].min():.0f}-{d['seabed'].max():.0f} m")

    if a.out_dir is not None:
        style.OUT = Path(a.out_dir)
    apply_style()
    z, x = d["z"], d["x"]
    z_max = min(float(max(d["seabed"].max(), d["flat"])) * 1.04, 1000.0)
    anom = d["section"] - d["mean"][None, :]
    wet = z[None, :] <= d["seabed"][:, None]
    vmax = float(np.ceil(np.nanpercentile(np.abs(anom[wet & (z[None, :] <= z_max)]), 99)))

    W, H = TEXT_WIDTH_IN, 2.05
    fig = plt.figure(figsize=(W, H))

    def rect(x0, y0, w, h):
        return [x0 / W, y0 / H, w / W, h / H]

    def box(x0, w):
        return fig.add_artist(Rectangle((x0 / W, 0), w / W, 1, transform=fig.transFigure, fill=False, ec="none", lw=0))

    sec_w, prof_w, yb, ph = 1.68, 0.86, 0.42, 1.50
    cells = {"ri": (0.0, 2.25), "rd": (2.25, 2.50), "columns": (4.75, 1.42), "estimate": (6.17, 0.97)}
    ax_ri = fig.add_axes(rect(0.50, yb, sec_w, ph))
    ax_rd = fig.add_axes(rect(2.35, yb, sec_w, ph), sharey=ax_ri)
    cax = fig.add_axes(rect(2.35 + sec_w + 0.07, yb, 0.08, ph))
    ax_c = fig.add_axes(rect(5.25, yb, prof_w, ph), sharey=ax_ri)
    ax_e = fig.add_axes(rect(6.23, yb, prof_w, ph), sharey=ax_ri)

    # drawn on a fine regular grid (linear in depth and range), so the picture is smooth; the data are unchanged
    xf, zf = np.linspace(x[0], x[-1], 440), np.linspace(0.0, z_max, 300)
    fine = np.stack([np.interp(zf, z, col) for col in anom])  # (x, zf)
    fine = np.stack([np.interp(xf, x, fine[:, k]) for k in range(zf.size)])  # (zf, xf)
    kw = {"cmap": "RdBu_r", "vmin": -vmax, "vmax": vmax, "extent": (x[0], x[-1], z_max, 0.0), "aspect": "auto",
          "interpolation": "bilinear", "rasterized": True}
    ax_ri.imshow(np.zeros_like(fine), **kw)
    ax_ri.fill_between(x, d["flat"], z_max * 1.1, color=SEABED, lw=0)
    im = ax_rd.imshow(fine, **kw)
    ax_rd.fill_between(x, d["seabed"], z_max * 1.1, color=SEABED, lw=0)
    ax_rd.axvline(0.0, color=INK, lw=0.8, ls=(0, (3, 2)))  # the site-centre column of the third panel
    for ax in (ax_ri, ax_rd):
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("Range across the domain (km)")
        ax.grid(False)
    ax_ri.set_ylim(z_max, 0)
    ax_ri.set_ylabel("Depth (m)")
    plt.setp(ax_rd.get_yticklabels(), visible=False)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$c - c_{\mathrm{true}}(z)$ ($\mathrm{m\,s^{-1}}$)")
    cb.outline.set_visible(False)

    ax_c.plot(d["ci"], d["zn"], color=INK, lw=1.3)
    ax_c.plot(d["cj"], d["zn"], color=ESTIMATE, lw=1.3)
    ax_c.fill_betweenx(d["zn"], d["ci"], d["cj"], color=ESTIMATE, alpha=0.25, lw=0)
    ax_e.plot(d["mean"], z, color=INK, lw=1.3)
    ax_e.plot(d["obs"], z, color=ESTIMATE, lw=1.3)
    ax_e.fill_betweenx(z, d["mean"], d["obs"], color=ESTIMATE, alpha=0.25, lw=0)
    lo = float(min(np.nanmin(d["ci"]), np.nanmin(d["cj"]), np.nanmin(d["obs"][z <= z_max]), np.nanmin(d["mean"][z <= z_max])))
    hi = float(max(np.nanmax(d["ci"]), np.nanmax(d["cj"]), np.nanmax(d["obs"][z <= z_max]), np.nanmax(d["mean"][z <= z_max])))
    pad = 0.08 * (hi - lo)
    for ax, names in ((ax_c, (r"$c_{\mathrm{ref}}$", r"$c_{\mathrm{cand}}$")), (ax_e, (r"$c_{\mathrm{true}}$", r"$c_{\mathrm{obs}}$"))):
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel(r"$c$ ($\mathrm{m\,s^{-1}}$)")
        ax.text(0.08, 0.90, names[0], transform=ax.transAxes, color=INK, ha="left", va="center")
        ax.text(0.08, 0.77, names[1], transform=ax.transAxes, color=ESTIMATE, ha="left", va="center")
        ax.locator_params(axis="x", nbins=3)
    ax_c.set_ylabel("Depth (m)")
    plt.setp(ax_e.get_yticklabels(), visible=False)

    save(fig, a.name)
    members = {"ri": [ax_ri], "rd": [ax_rd, cax], "columns": [ax_c], "estimate": [ax_e]}
    panels = [(k, members[k] + [box(*cells[k])]) for k in cells]
    sizes = save_panels(fig, panels, a.name, pad_pt=0.0)
    for k, (w, h) in sizes.items():
        print(f"  panel {a.name}_{k}: {w:.3f} x {h:.3f} in")
    plt.close(fig)

    # subfigure block for the manuscript, with the date and the origin of c_j as macros for the caption
    day = datetime.date.fromisoformat(a.date)
    lag = int(round(d["dt"]))
    when = ("the same date" if lag == 0 else f"{abs(lag)}~days {'earlier' if lag < 0 else 'later'}" if abs(lag) < 730
            else f"{abs(lag) / 365.25:.0f}~years {'earlier' if lag < 0 else 'later'}")
    cap = {"ri": "Range-independent water.", "rd": "Range-dependent water.",
           "columns": "Site-centre column on two dates." if d["dx"] < 0.5 else "Two reanalysis columns.",
           "estimate": "True profile and estimate."}
    body = ["% Generated by experiments/paper_c/figures/fig_cur5_water_estimate.py; do not edit by hand.",
            rf"\gdef\cfWaterSite{{{d['label'].split(' (')[0]}}}", rf"\gdef\cfWaterDate{{{day.day} {day.strftime('%B %Y')}}}",
            rf"\gdef\cfWaterLag{{{when}}}", rf"\gdef\cfWaterOffsetKm{{{d['dx']:.0f}}}"]
    keys = list(cells)
    widths = [round(sizes[k][0], 2) for k in keys]
    widths[-1] = min(widths[-1], round(7.14 - sum(widths[:-1]), 2))  # the row must fit the 7.14 in text width
    for n, k in enumerate(keys):
        body += [rf"\begin{{subfigure}}[t]{{{widths[n]:.2f}in}}\centering", rf"  \includegraphics{{figures/generated/{a.name}_{k}.pdf}}",
                 rf"  \caption{{{cap[k]}}}\label{{fig:water_{k}}}", r"\end{subfigure}" + ("%" if n < len(keys) - 1 else "")]
    a.paper.joinpath(f"figbody_{a.name}.tex").write_text("\n".join(body) + "\n")
    print("wrote", a.paper / f"figbody_{a.name}.tex")
    span = lateral_span()
    nums = ["% Generated by experiments/paper_c/figures/fig_cur5_water_estimate.py; do not edit by hand.",
            "% Span of sound speed across a site domain at one depth (largest over depth, median over dates), m/s.",
            rf"\newcommand{{\cfWaterSpanLo}}{{{min(span.values()):.1f}}}", rf"\newcommand{{\cfWaterSpanHi}}{{{max(span.values()):.1f}}}",
            rf"\newcommand{{\cfWaterSpanN}}{{{len(span)}}}"]
    a.paper.joinpath("numbers_water.tex").write_text("\n".join(nums) + "\n")
    print("wrote", a.paper / "numbers_water.tex", {k: round(v, 2) for k, v in span.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
