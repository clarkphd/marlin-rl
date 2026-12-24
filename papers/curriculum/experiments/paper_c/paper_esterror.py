#!/usr/bin/env python3
"""Depth structure of the selected sound speed errors at every site (21 Nov 2026; review 5, item 6; topic "esterror").

The selection matches the distribution of the standardised error u = (c_k - c_true) / sigma_c(z) over ALL depths and
columns of a set. It does not constrain the error at one depth, nor the error of the vertical gradient. This script
measures both in the held-out sets as installed for the runs (the loading of figures/fig_paper_sampling.py):

  (a) level ratio   root-mean-square of c_k - c_true over the 200 selected fields and the water columns of one model
                    level, divided by sigma_c at that level; the range over the levels with water. For the date of the
                    manuscript figure (2025-08-24; must reproduce fspLevelRatioMin/Max at ATL3) and over all 45
                    held-out dates (root-mean-square over dates, fields and columns per level).
  (b) gradient      error of the vertical gradient of sound speed between adjacent model levels of one column,
                    ((c_k[j+1] - c_k[j]) - (c_true[j+1] - c_true[j])) / (z[j+1] - z[j]), in 1/s; root-mean-square over
                    all held-out dates, selected fields, columns and level pairs whose mid-depth is at most 200 m, and
                    below 200 m. For scale: the root-mean-square gradient of c_true over the same level pairs.
                    c_true is the analysis field of the episode (cache/<site>_field3d.npz), interpolated linearly from
                    its own depths to the model levels of the estimates, as the figure script does; the same statistic
                    on the depths of the analysis field (the estimates interpolated to them) is stored in the JSON.

Reads   cache/<site>_ch6_volume_eval_my.{npz,npy} and cache/<site>_field3d.npz of the prog-v2 worktree (read only).
Writes  output/paper_esterror.json and <manuscript>/numbers_paper_esterror.tex (prefix pee). Nothing is run or built.
Usage   python3 paper_esterror.py
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = paths.PAPER
CACHE = paths.CACHE
OUT_JSON = HERE / "output" / "paper_esterror.json"
OUT_TEX = PAPER / "numbers_paper_esterror.tex"
FIG_MACROS = PAPER / "numbers_paper_figsampling.tex"
DATE = "2025-08-24"
SPLIT_M = 200.0
SITES = {"atl3": ("Atl", "ATL3"), "ne_pacific": ("Nep", "NE Pacific"), "indian_ocean": ("Ind", "Indian Ocean"),
         "grand_banks": ("Grb", "Grand Banks"), "celtic_sea": ("Cel", "Celtic Sea"), "nw_australia": ("Nwa", "North-west Australia"),
         "north_sea": ("Nse", "North Sea"), "persian_gulf": ("Pgu", "Persian Gulf"), "yellow_sea": ("Yse", "Yellow Sea")}


def rms(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(a * a))) if a.size else float("nan")


def site_stats(site: str) -> dict:
    d = np.load(CACHE / f"{site}_ch6_volume_eval_my.npz", allow_pickle=False)
    rec = np.load(CACHE / f"{site}_ch6_volume_eval_my.npy", mmap_mode="r")
    f3 = np.load(CACHE / f"{site}_field3d.npz", allow_pickle=False)
    dates = [str(x)[:10] for x in d["truth_dates"]]
    f3_dates = [str(x)[:10] for x in f3["dates"]]
    mask, z, sc = d["water_mask"], d["depth_native"].astype(np.float64), d["sigma_c_native"].astype(np.float64)
    zs = f3["depths"].astype(np.float64)
    K = d["sel"].shape[1]
    nz = z.size
    pair = mask[:, :, :-1] & mask[:, :, 1:]                       # level pairs with water at both levels of a column
    dz = np.diff(z)
    zmid = 0.5 * (z[:-1] + z[1:])
    up = zmid <= SPLIT_M
    sq_level = np.zeros(nz)                                       # sums over dates, fields and columns, per level
    n_level = np.zeros(nz)
    sums = {k: [0.0, 0] for k in ("err_upper", "err_below", "true_upper", "true_below", "coarse_upper", "coarse_below")}
    one_date = None
    # water of the coarse grid: a level of the analysis field is used where it lies above the deepest model level with water
    for i, day in enumerate(dates):
        fa = f3["c"][f3_dates.index(day)].astype(np.float64)
        tr = np.empty(mask.shape)
        for a in range(mask.shape[0]):
            for b in range(mask.shape[1]):
                tr[a, b] = np.interp(z, zs, fa[a, b])
        est = np.asarray(rec[np.sort(d["sel"][i])], dtype=np.float64)          # (K, ny, nx, nz)
        err = np.where(mask[None], est - tr[None], 0.0)
        s = (err**2).sum(axis=(0, 1, 2))
        n = K * mask.sum(axis=(0, 1))
        sq_level += s
        n_level += n
        if day == DATE:
            with np.errstate(invalid="ignore", divide="ignore"):
                one_date = np.sqrt(s / n) / sc
        ge = (np.diff(est, axis=3) - np.diff(tr, axis=2)[None]) / dz                # gradient error (1/s)
        gt = np.diff(tr, axis=2) / dz
        for name, sel in (("upper", up), ("below", ~up)):
            m = pair[:, :, sel]
            v = ge[:, :, :, sel][:, m]
            sums[f"err_{name}"][0] += float((v**2).sum())
            sums[f"err_{name}"][1] += int(v.size)
            t = gt[:, :, sel][m]
            sums[f"true_{name}"][0] += float((t**2).sum())
            sums[f"true_{name}"][1] += int(t.size)
        # the same on the depths of the analysis field: estimates interpolated to them, columns with water to that depth
        zmax = np.where(mask, z[None, None, :], -1.0).max(axis=2)
        dzs, zsm = np.diff(zs), 0.5 * (zs[:-1] + zs[1:])
        for a in range(mask.shape[0]):
            for b in range(mask.shape[1]):
                ok = np.flatnonzero(zs <= zmax[a, b])
                if ok.size < 2:
                    continue
                lev = np.flatnonzero(mask[a, b])
                e = np.stack([np.interp(zs[ok], z[lev], est[k, a, b, lev]) for k in range(K)])
                g = (np.diff(e, axis=1) - np.diff(fa[a, b, ok])[None]) / dzs[ok[:-1]]
                u = zsm[ok[:-1]] <= SPLIT_M
                sums["coarse_upper"][0] += float((g[:, u] ** 2).sum())
                sums["coarse_upper"][1] += int(g[:, u].size)
                sums["coarse_below"][0] += float((g[:, ~u] ** 2).sum())
                sums["coarse_below"][1] += int(g[:, ~u].size)
    with np.errstate(invalid="ignore", divide="ignore"):
        all_dates = np.sqrt(sq_level / n_level) / sc
    have = n_level > 0

    def root(k: str):
        return float(np.sqrt(sums[k][0] / sums[k][1])) if sums[k][1] else None

    out = {"dates": len(dates), "fields_per_date": int(K), "levels_with_water": int(have.sum()), "deepest_level_m": float(z[have].max()),
           "expanded_dates": int(d["expanded"].sum()), "date": DATE,
           "level_ratio_one_date": {"min": float(np.nanmin(one_date)), "max": float(np.nanmax(one_date)),
                                    "min_depth_m": float(z[int(np.nanargmin(one_date))]), "max_depth_m": float(z[int(np.nanargmax(one_date))])},
           "level_ratio_all_dates": {"min": float(np.nanmin(all_dates)), "max": float(np.nanmax(all_dates)),
                                     "min_depth_m": float(z[int(np.nanargmin(all_dates))]), "max_depth_m": float(z[int(np.nanargmax(all_dates))]),
                                     "by_level": [None if not h else float(v) for h, v in zip(have, all_dates)], "depth_m": z.tolist()},
           "gradient_error_rms_per_s": {"upper": root("err_upper"), "below": root("err_below")},
           "gradient_true_rms_per_s": {"upper": root("true_upper"), "below": root("true_below")},
           "gradient_error_rms_per_s_on_analysis_depths": {"upper": root("coarse_upper"), "below": root("coarse_below")},
           "level_pairs": {"upper": int(pair[:, :, up].sum()), "below": int(pair[:, :, ~up].sum())},
           "analysis_depths_m": zs.tolist()}
    return out


def main() -> int:
    res = {"split_m": SPLIT_M, "date": DATE, "sites": {s: site_stats(s) for s in SITES}}
    # the figure's values at ATL3 must be reproduced
    fig = dict(line[len("\\newcommand{\\"):].split("}{", 1) for line in FIG_MACROS.read_text().splitlines() if line.startswith("\\newcommand{\\fspLevelRatio"))
    a = res["sites"]["atl3"]["level_ratio_one_date"]
    got = (f"{a['min']:.2f}", f"{a['max']:.2f}")
    want = (fig["fspLevelRatioMin"].split("\\xspace")[0], fig["fspLevelRatioMax"].split("\\xspace")[0])
    res["atl3_reproduces_figure_macros"] = got == want
    assert got == want, (got, want)
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n")

    def g(v) -> str:
        return "--" if v is None else f"{v:.3f}"

    M, rows = {}, []
    for s, (st, name) in SITES.items():
        r = res["sites"][s]
        one, al = r["level_ratio_one_date"], r["level_ratio_all_dates"]
        M[f"peeLevelRatioMin{st}"], M[f"peeLevelRatioMax{st}"] = f"{al['min']:.2f}", f"{al['max']:.2f}"
        M[f"peeLevelRatioDateMin{st}"], M[f"peeLevelRatioDateMax{st}"] = f"{one['min']:.2f}", f"{one['max']:.2f}"
        ge, gt = r["gradient_error_rms_per_s"], r["gradient_true_rms_per_s"]
        M[f"peeGradUpper{st}"], M[f"peeGradBelow{st}"] = g(ge["upper"]), g(ge["below"])
        M[f"peeGradTrueUpper{st}"], M[f"peeGradTrueBelow{st}"] = g(gt["upper"]), g(gt["below"])
        rows.append(f"{name} & {al['min']:.2f}--{al['max']:.2f} & {g(ge['upper'])} & {g(gt['upper'])} & {g(ge['below'])} & {g(gt['below'])} \\\\")
    S = res["sites"].values()
    M["peeLevelRatioMinAll"] = f"{min(r['level_ratio_all_dates']['min'] for r in S):.2f}"
    M["peeLevelRatioMaxAll"] = f"{max(r['level_ratio_all_dates']['max'] for r in S):.2f}"
    up = [r["gradient_error_rms_per_s"]["upper"] for r in S]
    lo = [r["gradient_error_rms_per_s"]["below"] for r in S if r["gradient_error_rms_per_s"]["below"] is not None]
    M["peeGradUpperRange"] = f"{min(up):.3f} to {max(up):.3f}"
    M["peeGradBelowRange"] = f"{min(lo):.3f} to {max(lo):.3f}"
    M["peeGradBelowSites"] = str(len(lo))
    M["peeGradUpperOverTrueRange"] = "{:.1f} to {:.1f}".format(*(lambda v: (min(v), max(v)))([r["gradient_error_rms_per_s"]["upper"] / r["gradient_true_rms_per_s"]["upper"] for r in S]))
    M["peeSplitM"] = f"{SPLIT_M:.0f}"
    M["peeDates"] = str(next(iter(S))["dates"])
    lines = ["% Generated by experiments/paper_c/paper_esterror.py; do not edit by hand.",
             "% Depth structure of the selected sound speed errors, held-out sets, all held-out dates of a site.",
             "% peeLevelRatioMin/Max<Site>: range over model levels of the root-mean-square selected error over sigma_c(z), all dates;",
             "% peeLevelRatioDateMin/Max<Site>: the same for 24 August 2025 (ATL3: equals fspLevelRatioMin/Max);",
             "% peeGradUpper/Below<Site>: root-mean-square error of the vertical sound speed gradient between adjacent model levels (1/s),",
             "% mid-depth at most 200 m / below 200 m; peeGradTrue...: root-mean-square gradient of the analysis field over the same pairs.",
             "% peeRows: site, level ratio range, gradient error and analysis gradient in the upper 200 m, the same below."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(M.items())]
    lines.append("\\newcommand{\\peeRows}{%\n" + "\n".join(rows) + "%\n}")
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_JSON} and {OUT_TEX} ({len(M)} macros)")
    for s, r in res["sites"].items():
        print(f"  {s:13s} level ratio all dates {r['level_ratio_all_dates']['min']:.2f} ({r['level_ratio_all_dates']['min_depth_m']:.0f} m) to "
              f"{r['level_ratio_all_dates']['max']:.2f} ({r['level_ratio_all_dates']['max_depth_m']:.0f} m); {DATE}: {r['level_ratio_one_date']['min']:.2f} to {r['level_ratio_one_date']['max']:.2f};"
              f" gradient error upper {g(r['gradient_error_rms_per_s']['upper'])} (water {g(r['gradient_true_rms_per_s']['upper'])}), below {g(r['gradient_error_rms_per_s']['below'])}"
              f" (water {g(r['gradient_true_rms_per_s']['below'])}) 1/s; on analysis depths {g(r['gradient_error_rms_per_s_on_analysis_depths']['upper'])}, {g(r['gradient_error_rms_per_s_on_analysis_depths']['below'])}"
              f"; levels {r['levels_with_water']}, deepest {r['deepest_level_m']:.0f} m, expanded dates {r['expanded_dates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
