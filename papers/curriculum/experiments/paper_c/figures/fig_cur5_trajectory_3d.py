#!/usr/bin/env python
"""Tracks of trained policies on held-out benchmark episodes in three dimensions, after the figure of the original
MARLIN paper (experiments/paper_a/figures/fig_atl3_trajectory_3d.py).

Each panel: the seabed of the domain (grey, darker is deeper), the propagation loss on the four vertical sections from the
source to the north, south, east and west edges of the domain (each computed on that bearing, cut at the seabed along it),
the track of the FINAL policy (red), the steps with a detection (yellow), the start, the source and the 3 km
capture radius. The label in a panel gives the site and the elapsed time at capture in hours (a step is 500 s).

Tracks (20 Nov 2026): the final Stage 3 and Stage 4a policies of one seed, every step with the signal-to-noise ratio,
from output/benchmark_cur5_sideview/tracks_<label>.json (the record format of output/benchmark_cur5/*__ch6.json). The
sections depend on the episode and not on the policy. Numbers for the text: paper_tracks.py (numbers_paper_tracks.tex).

Reads output/benchmark_cur5_sideview/<site>_<episode>_sections.npz (sideview_benchmark_sections.py),
output/benchmark_cur5_sideview/tracks_<label>.json and output/benchmark_cur5/bathymetry.npz. Writes cur5_trajectory_3d.{pdf,png}, each panel as its own
file, cur5_trajectory_3d_numbers.json and cur5_trajectory_3d_panels.tex.
  python fig_cur5_trajectory_3d.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import cm, colors  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: E402

import style  # noqa: E402
from style import MARKER_SOURCE_PLOT, MARKER_START_PLOT, PATH_RED, PL_CMAP, PL_VMAX, PL_VMIN, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "cur5_trajectory_3d"
PAPER_C = Path(__file__).resolve().parents[1]
DATA = PAPER_C / "output" / "benchmark_cur5"
FIELDS = PAPER_C / "output" / "benchmark_cur5_sideview"
DETECT_DB = 10.0
CAPTURE_KM = 3.0
ELEV, AZIM = 30.0, -62.0        # the camera of the original figure: above the surface, from the south-west
PLANE_ALPHA = 0.7
R_GAP_KM = 1.0                  # the sections start this far from the source: the near field is not drawn
STEP_H = 500.0 / 3600.0         # hours per step
EPISODES = [("atl3", 57, "ATL3"), ("celtic_sea", 84, "Celtic Sea"), ("north_sea", 82, "North Sea")]   # as cur5_behaviour
POLICIES = [("cur5_s3_seed45_final", "Stage 3 policy"), ("cur5_s4a_seed45_final", "Stage 4a policy")]   # final policies


def track_file(label: str) -> Path:
    """Full tracks of the three figure episodes under one final policy."""
    return FIELDS / f"tracks_{label}.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    if a.out_dir is not None:
        style.OUT = a.out_dir
        style.OUT.mkdir(parents=True, exist_ok=True)
    eps = [(s, e, t) for s, e, t in EPISODES if (FIELDS / f"{s}_{e}_sections.npz").exists()]
    if not eps:
        print("no section files in", FIELDS)
        return 0
    recs = {k: {(e["site"], e["episode"]): e for e in json.loads(track_file(k).read_text())["episodes"]}
            for k, _ in POLICIES if track_file(k).exists()}
    eps = [(s, e, t) for s, e, t in eps if all((s, e) in r for r in recs.values())]
    if not recs or not eps:
        print("no final tracks in", FIELDS)
        return 0
    bathy = np.load(DATA / "bathymetry.npz")
    apply_style()
    plt.rcParams["axes.grid"] = False
    norm, cmap = colors.Normalize(PL_VMIN, PL_VMAX), plt.get_cmap(PL_CMAP)
    W = TEXT_WIDTH_IN
    pol = [(k, n) for k, n in POLICIES if k in recs]
    nrow, ncol = len(pol), len(eps)
    cb_h = 0.55
    pw = W / ncol
    ph = 0.92 * pw
    H = nrow * ph + cb_h
    fig = plt.figure(figsize=(W, H))
    panels, nums = [], {}
    for j, (site, ep, title) in enumerate(eps):
        d = np.load(FIELDS / f"{site}_{ep}_sections.npz")
        sx, sy, zs = (float(v) for v in d["src"])
        bx, by, bd = bathy[site + "_x"], bathy[site + "_y"], bathy[site + "_depth"]
        deep = float(bd.max())
        zf = 1e3 if deep > 1000.0 else 1.0
        Lx, Ly = float(d["x_size"]) / 1e3, float(d["y_size"]) / 1e3
        for i, (label, name) in enumerate(pol):
            e = recs[label][(site, ep)]
            assert e["seed"] == int(d["seed"]) and np.allclose(e["source_m"], d["src"], atol=0.2)
            ax = fig.add_axes([j * pw / W, (H - (i + 1) * ph) / H, pw / W, ph / H],
                              projection="3d", computed_zorder=False)
            # the seabed of the domain, darker where deeper
            X, Y = np.meshgrid(bx[::4] / 1e3, by[::4] / 1e3, indexing="ij")
            Z = bd[::4, ::4]
            shade = plt.get_cmap("Greys")(0.2 + 0.45 * (Z - bd.min()) / max(np.ptp(bd), 1e-9))
            shade[..., 3] = 0.6
            ax.plot_surface(X, Y, Z / zf, facecolors=shade, shade=False, rstride=1, cstride=1, linewidth=0, antialiased=False, zorder=0.5)
            # the four sections from the source, each on its own bearing, transparent below the seabed along it
            for k, (ux, uy) in {"n": (0, 1), "s": (0, -1), "e": (1, 0), "w": (-1, 0)}.items():
                r = d[f"{k}_r"] / 1e3
                keep = r >= R_GAP_KM
                if keep.sum() < 2:
                    continue
                r, pl = r[keep], d[f"{k}_pl"][keep]
                R, Zs = np.meshgrid(r, d["z"], indexing="ij")
                sb = np.interp(r, d[f"{k}_bathy_r"] / 1e3, d[f"{k}_bathy"])
                C = cmap(norm(pl))
                C[..., 3] = np.where(Zs > sb[:, None], 0.0, PLANE_ALPHA)
                s = ax.plot_surface(sx / 1e3 + ux * R, sy / 1e3 + uy * R, Zs / zf, facecolors=C, shade=False, rstride=1, cstride=1,
                                    linewidth=0, antialiased=False, zorder=1)
                s.set_rasterized(True)
                ax.plot(sx / 1e3 + ux * r, sy / 1e3 + uy * r, sb / zf, color="k", lw=0.5, zorder=1.5)
            p = np.asarray(e["pos"], dtype=float)
            snr = np.asarray(e["snr"], dtype=float)
            pts = np.column_stack([p[:, 0] / 1e3, p[:, 1] / 1e3, p[:, 2] / zf])
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            # the halo of the track is yellow on the steps with a detection and white on the others
            halo = np.where(snr[: len(segs)] > DETECT_DB, "#FFD400", "white")
            ax.add_collection3d(Line3DCollection(segs, colors=list(halo), linewidths=2.2, zorder=5))
            ax.add_collection3d(Line3DCollection(segs, colors=PATH_RED, linewidths=0.9, zorder=6))
            det = np.flatnonzero(snr > DETECT_DB) + 1
            ax.plot([pts[0, 0]], [pts[0, 1]], [pts[0, 2]], zorder=7, **MARKER_START_PLOT)
            ax.plot([sx / 1e3], [sy / 1e3], [zs / zf], zorder=7, **MARKER_SOURCE_PLOT)
            th = np.linspace(0, 2 * np.pi, 90)
            ax.plot(sx / 1e3 + CAPTURE_KM * np.cos(th), sy / 1e3 + CAPTURE_KM * np.sin(th), np.full_like(th, zs / zf),
                    color="white", lw=0.8, ls="--", zorder=6.5)
            ax.set_xlim(0, Lx); ax.set_ylim(0, Ly); ax.set_zlim(deep / zf, 0)
            ax.set_box_aspect((1.0, 1.0, 0.45), zoom=0.74)
            ax.view_init(elev=ELEV, azim=AZIM)
            ax.set_xticks([0, 20, 40]); ax.set_yticks([0, 20, 40])
            ax.zaxis.set_major_locator(plt.MaxNLocator(4))
            ax.set_xlabel("Easting (km)", labelpad=-6)
            ax.set_ylabel("Northing (km)", labelpad=-6)
            ax.set_zlabel("Depth (km)" if zf > 1 else "Depth (m)", labelpad=-4)
            ax.tick_params(pad=-3)
            ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
            ax.patch.set_alpha(0.0)
            ok = bool(e["success"])
            ax.text2D(0.5, 0.86, f"{title}: " + (f"{e['steps'] * STEP_H:.0f} h" if ok else "no capture"), transform=ax.transAxes, ha="center", fontsize=8)
            key = "abcdefghijkl"[ncol * i + j]
            panels.append((key, [ax], f"{name}, {title}"))
            nums[key] = {"site": site, "episode": int(ep), "policy": label, "captured": ok, "steps": int(e["steps"]),
                         "steps_detecting": int(det.size), "depth_m": [float(p[:, 2].min()), float(p[:, 2].max())]}
    cax = fig.add_axes([0.3, 0.30 / H, 0.4, 0.09 / H])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both", orientation="horizontal")
    cb.set_label("Propagation loss, $c_{\\mathrm{true}}$ (dB re 1 m)", labelpad=2)
    save(fig, NAME, exts=("pdf", "png"))
    save_panels(fig, [(k, ax) for k, ax, _ in panels] + [("cbar", [cax])], NAME)
    plt.close(fig)
    (style.OUT / f"{NAME}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    tex = []
    for n, (k, _, label) in enumerate(sorted(panels)):
        tex.append(f"\\begin{{subfigure}}[t]{{0.325\\textwidth}}\\centering\\includegraphics[width=\\linewidth]{{figures/generated/{NAME}_{k}.pdf}}"
                   f"\\caption{{{label}}}\\end{{subfigure}}" + ("\\hfill" if (n + 1) % ncol else "\\\\[2pt]"))
    tex.append(f"\\includegraphics[width=0.45\\textwidth]{{figures/generated/{NAME}_cbar.pdf}}")
    (style.OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    print("wrote", style.OUT / NAME, "with", len(panels), "panels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
