#!/usr/bin/env python
"""Side views of trained policies on held-out benchmark episodes: depth of the vehicle against horizontal range to the
source, over the propagation-loss field of the episode.

The benchmark environment is range dependent, so one range-depth field does not hold on every bearing. Two constructions
(sideview_benchmark_fields.py), set per episode in EPISODES:
  "range"  the field from the source along the bearing through the start position, the track drawn by range to the source.
           The numbers file gives the difference between that field and the loss computed at each position of the track
           (0.3 dB median at ATL3; 3 to 20 dB at the shelf and shallow sites, where the seabed changes with bearing).
  "track"  the loss over depth computed at every position of the track, drawn against distance along the track with the
           seabed under the vehicle. Exact on every bearing.

Reads output/benchmark_cur5_sideview/<site>_<episode>.npz. Writes cur5_sideview_benchmark.{pdf,png}, each policy and site
as its own panel, cur5_sideview_benchmark_numbers.json and cur5_sideview_benchmark_panels.tex.
  python fig_cur5_sideview_benchmark.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

import style  # noqa: E402
from style import INK, MARKER_SOURCE_PLOT, PL_CMAP, PL_VMAX, PL_VMIN, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "cur5_sideview_benchmark"
DATA = Path(__file__).resolve().parents[1] / "output" / "benchmark_cur5_sideview"
DETECT_DB = 10.0
CAPTURE_KM = 3.0
SEABED = "#C9B99B"
# the episodes of cur5_behaviour
EPISODES = [("atl3", 57, "ATL3", "range"), ("celtic_sea", 84, "Celtic Sea", "track"), ("north_sea", 82, "Southern North Sea", "track")]
POLICIES = [("cur5_s3_seed45", "Stage 3 policy"), ("cur5_s4a_seed45", "Stage 4a policy")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    if a.out_dir is not None:
        style.OUT = a.out_dir
        style.OUT.mkdir(parents=True, exist_ok=True)
    eps = [(s, e, t, m) for s, e, t, m in EPISODES if (DATA / f"{s}_{e}.npz").exists()]
    if not eps:
        print("no field files in", DATA)
        return 0
    apply_style()
    plt.rcParams["axes.grid"] = False
    W = TEXT_WIDTH_IN
    nrow, ncol = len(POLICIES), len(eps)
    left, gap, right, ax_h, row_gap, bottom, top = 0.62, 0.50, 0.75, 1.55, 0.50, 0.48, 0.26
    ax_w = (W - left - right - (ncol - 1) * gap) / ncol
    H = bottom + nrow * ax_h + (nrow - 1) * row_gap + top
    fig = plt.figure(figsize=(W, H))
    panels, nums, pcm, mac = [], {}, None, {}
    for j, (site, ep, title, mode) in enumerate(eps):
        d = np.load(DATA / f"{site}_{ep}.npz")
        src = d["src"]
        deep = float(d["bathy"].max())
        km = deep > 1000.0
        u = 1e3 if km else 1.0
        # the computational grid stops short of the surface: the first row is held to it
        zg = np.concatenate([[0.0], d["z"]])
        pl = np.concatenate([d["pl"][:, :1], d["pl"]], axis=1)
        field = RegularGridInterpolator((d["r"], d["z"]), d["pl"], bounds_error=False, fill_value=np.nan)
        for i, (label, name) in enumerate(POLICIES):
            if f"{label}_pos" not in d.files:
                continue
            ax = fig.add_axes([(left + j * (ax_w + gap)) / W, (H - top - (i + 1) * ax_h - i * row_gap) / H, ax_w / W, ax_h / H])
            p, snr = d[f"{label}_pos"], d[f"{label}_snr"]
            rng = np.hypot(p[:, 0] - src[0], p[:, 1] - src[1]) / 1e3
            det = np.flatnonzero(snr > DETECT_DB) + 1
            if mode == "range":
                x = rng
                pcm = ax.pcolormesh(d["r"] / 1e3, zg / u, pl.T, cmap=PL_CMAP, vmin=PL_VMIN, vmax=PL_VMAX, shading="gouraud", rasterized=True)
                ax.fill_between(d["bathy_r"] / 1e3, d["bathy"] / u, 1.1 * deep / u, color=SEABED, lw=0, zorder=2)
                ax.axvline(CAPTURE_KM, color="white", lw=0.9, ls=(0, (3, 2)), zorder=3)
                ax.plot([0.0], [src[2] / u], **MARKER_SOURCE_PLOT, zorder=8, clip_on=False)
                ax.set_xlim(0, float(d["r"][-1]) / 1e3)
            else:
                x = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))]) / 1e3
                deep = float(np.nanmax(d[f"{label}_seabed"]))
                col = np.ma.masked_invalid(d[f"{label}_col"])
                pcm = ax.pcolormesh(x, d["col_z"] / u, col.T, cmap=PL_CMAP, vmin=PL_VMIN, vmax=PL_VMAX, shading="nearest", rasterized=True)
                ax.fill_between(x, d[f"{label}_seabed"] / u, 1.1 * deep / u, color=SEABED, lw=0, zorder=2)
                ax.set_xlim(0, max(float(x[-1]), 1.0))
            ax.plot(x, p[:, 2] / u, color="white", lw=2.4, solid_joinstyle="round", zorder=4)
            ax.plot(x, p[:, 2] / u, color=INK, lw=1.1, solid_joinstyle="round", zorder=5)
            ax.plot(x[det], p[det, 2] / u, ls="none", marker="o", ms=1.6, mfc="#FFD400", mec="none", zorder=6)
            ax.plot(x[0], p[0, 2] / u, marker="o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=8, clip_on=False)
            ax.set_ylim(1.1 * deep / u, 0)
            ok = bool(d[f"{label}_ok"])
            ax.set_title(f"{len(snr)} steps" if ok else "no arrival", loc="right", fontsize=8, color=INK, pad=3)
            ax.set_title(title, loc="left", fontsize=8, color=INK, pad=3)
            ax.set_ylabel("Depth (km)" if km else "Depth (m)")
            if i == nrow - 1:
                ax.set_xlabel("Range to source (km)" if mode == "range" else "Distance along track (km)")
            key = "abcdefghijkl"[ncol * i + j]
            lv = d[f"{label}_pl"][1:]
            if i == 0:
                mac[site] = {"DepthMax": f"{p[:, 2].max():.0f}", "Det": f"{100 * det.size / len(snr):.0f}",
                             "LossLo": f"{np.percentile(lv, 5):.0f}", "LossHi": f"{np.percentile(lv, 95):.0f}",
                             "LossOver": f"{100 * np.mean(lv > PL_VMAX):.0f}"}
            panels.append((key, [ax], f"{name}, {title}"))
            diff = np.abs(field(np.c_[rng * 1e3, p[:, 2]]) - d[f"{label}_pl"])
            nums[key] = {"construction": mode, "end_range_km": float(rng[-1]), "site": site, "episode": int(ep), "policy": label, "captured": ok, "steps": int(len(snr)),
                         "steps_detecting": int(det.size), "start_range_km": float(rng[0]), "max_range_km": float(rng.max()),
                         "depth_m": [float(p[:, 2].min()), float(p[:, 2].max())],
                         "steps_beyond_field": int(np.isnan(diff).sum()),
                         "field_minus_track_loss_db": {"median_abs": float(np.nanmedian(diff)), "p90_abs": float(np.nanpercentile(diff, 90))}}
    cax = fig.add_axes([(W - right + 0.14) / W, (bottom + (nrow - 1) * (ax_h + row_gap) / 2) / H, 0.11 / W, ax_h / H])
    cb = fig.colorbar(pcm, cax=cax, extend="both")
    cb.set_label("Propagation loss, $c_{\\mathrm{true}}$ (dB re 1 m)")
    save(fig, NAME, exts=("pdf", "png"))
    save_panels(fig, [(k, ax) for k, ax, _ in panels] + [("cbar", [cax])], NAME)
    plt.close(fig)
    (style.OUT / f"{NAME}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    tex = []
    for n, (k, _, label) in enumerate(sorted(panels)):
        last = (n + 1) % ncol == 0
        tex.append(f"\\begin{{subfigure}}[t]{{0.285\\textwidth}}\\centering\\includegraphics[width=\\linewidth]{{figures/generated/{NAME}_{k}.pdf}}"
                   f"\\caption{{{label}}}\\end{{subfigure}}\\hfill"
                   + ("" if not last else f"\\raisebox{{0.9cm}}{{\\includegraphics[width=0.08\\textwidth]{{figures/generated/{NAME}_cbar.pdf}}}}\\\\[2pt]"
                      if n < ncol else "\\hspace*{0.08\\textwidth}"))
    (style.OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    # macros of the Stage 3 row for the text (interim policy, one episode at each site)
    short = {"atl3": "Atl", "celtic_sea": "Cel", "north_sea": "Ns"}
    lines = ["% written by fig_cur5_sideview_benchmark.py: side views of the interim Stage 3 policy, one benchmark episode a site"]
    lines += [f"\\newcommand{{\\sv{short[s_]}{k}}}{{{v}\\xspace}}" for s_, m in mac.items() for k, v in m.items()]
    tmp = style.OUT.parents[1] / "numbers_sideview.tex.tmp"
    if a.out_dir is None:
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, style.OUT.parents[1] / "numbers_sideview.tex")
    else:
        print("\n".join(lines))
    print("wrote", style.OUT / NAME, "with", len(panels), "panels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
