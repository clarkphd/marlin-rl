#!/usr/bin/env python
"""Side views of trained policies: depth of the vehicle against horizontal range to the source, over the
propagation-loss field of the episode. A Stage 1 environment is range independent with a flat seabed, so the one
range-depth field from the source holds on every bearing and the track is drawn on it without approximation.

Reads <data>/<site>.npz written by the rollout script (per episode: pos, snr, src, pl, r, z, ok) and
<data>/models/<site>.json (seabed depth). Writes cur5_sideview.{pdf,png}, each episode as its own panel
cur5_sideview_<a, b, ...>, and cur5_sideview_panels.tex.
  python fig_cur5_sideview.py --data DIR [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import style  # noqa: E402
from style import INK, MARKER_SOURCE_PLOT, PL_CMAP, PL_VMAX, PL_VMIN, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "cur5_sideview"
DETECT_DB = 10.0
CAPTURE_KM = 3.0
SEABED = "#C9B99B"
#: site, row title, policy, episodes drawn (the last of the two shallow rows is an episode without capture)
ROWS = [("atl3", "ATL3", "Stage 1, seed 42", [5, 0, 4]),
        ("grand_banks", "Grand Banks", "single-site Stage 1, seed 44", [0, 2, 5]),
        ("persian_gulf", "Persian Gulf", "single-site Stage 1, seed 44, still training", [1, 3, 0])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    if a.out_dir is not None:
        style.OUT = a.out_dir
        style.OUT.mkdir(parents=True, exist_ok=True)
    apply_style()
    plt.rcParams["axes.grid"] = False
    W = TEXT_WIDTH_IN
    left, gap, right, ax_h, row_gap, bottom, top = 0.62, 0.22, 0.75, 1.45, 0.62, 0.48, 0.26
    ax_w = (W - left - right - 2 * gap) / 3
    H = bottom + 3 * ax_h + 2 * row_gap + top
    fig = plt.figure(figsize=(W, H))
    panels, nums, pcm = [], {}, None
    for i, (site, title, policy, eps) in enumerate(ROWS):
        d = np.load(a.data / f"{site}.npz")
        seabed = float(json.loads((a.data / "models" / f"{site}.json").read_text())["env_config"]["ocean"]["bathymetry"]["depth_m"])
        km = seabed > 1000.0
        u = 1e3 if km else 1.0
        y0 = H - top - (i + 1) * ax_h - i * row_gap
        for j, ep in enumerate(eps):
            ax = fig.add_axes([(left + j * (ax_w + gap)) / W, y0 / H, ax_w / W, ax_h / H])
            p, src, snr = d[f"e{ep}_pos"], d[f"e{ep}_src"], d[f"e{ep}_snr"]
            rng = np.hypot(p[:, 0] - src[0], p[:, 1] - src[1]) / 1e3
            xmax = max(1.06 * rng.max(), 12.0)
            # the computational grid stops short of the surface and of the seabed: the nearest row is held to each
            zg = np.concatenate([[0.0], d[f"e{ep}_z"], [seabed]])
            pl = d[f"e{ep}_pl"]
            pl = np.concatenate([pl[:, :1], pl, pl[:, -1:]], axis=1)
            pcm = ax.pcolormesh(d[f"e{ep}_r"] / 1e3, zg / u, pl.T, cmap=PL_CMAP, vmin=PL_VMIN, vmax=PL_VMAX,
                                shading="gouraud", rasterized=True)
            ax.axhspan(seabed / u, 1.08 * seabed / u, color=SEABED, lw=0, zorder=2)
            ax.axvline(CAPTURE_KM, color="white", lw=0.9, ls=(0, (3, 2)), zorder=3)
            ax.plot(rng, p[:, 2] / u, color="white", lw=2.4, solid_joinstyle="round", zorder=4)
            ax.plot(rng, p[:, 2] / u, color=INK, lw=1.1, solid_joinstyle="round", zorder=5)
            det = np.flatnonzero(snr > DETECT_DB) + 1
            ax.plot(rng[det], p[det, 2] / u, ls="none", marker="o", ms=1.6, mfc="#FFD400", mec="none", zorder=6)
            ax.plot(rng[0], p[0, 2] / u, marker="o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=8, clip_on=False)
            ax.plot([0.0], [src[2] / u], **MARKER_SOURCE_PLOT, zorder=8, clip_on=False)
            ax.set_xlim(0, xmax)
            ax.set_ylim(1.08 * seabed / u, 0)
            ok = bool(d[f"e{ep}_ok"])
            ax.set_title(f"{len(snr)} steps" if ok else "no arrival", loc="right", fontsize=8, color=INK, pad=3)
            if j == 0:
                ax.set_ylabel("Depth (km)" if km else "Depth (m)")
                ax.set_title(f"{title}: {policy}", loc="left", fontsize=8, color=INK, pad=15)
            else:
                ax.set_yticklabels([])
            if i == 2:
                ax.set_xlabel("Range to source (km)")
            key = "abcdefghi"[3 * i + j]
            panels.append((key, [ax]))
            nums[key] = {"site": site, "policy": policy, "episode": int(ep), "captured": ok, "steps": int(len(snr)),
                         "steps_detecting": int(det.size), "start_range_km": float(rng[0]), "end_range_km": float(rng[-1]),
                         "depth_m": [float(p[:, 2].min()), float(p[:, 2].max())]}
    cax = fig.add_axes([(W - right + 0.14) / W, (bottom + ax_h + row_gap) / H, 0.11 / W, ax_h / H])
    cb = fig.colorbar(pcm, cax=cax, extend="both")
    cb.set_label("Propagation loss (dB re 1 m)")
    panels.append(("cbar", [cax]))
    save(fig, NAME, exts=("pdf", "png"))
    save_panels(fig, panels, NAME)
    plt.close(fig)
    (style.OUT / f"{NAME}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print("wrote", style.OUT / NAME)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
