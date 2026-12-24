#!/usr/bin/env python
"""Behaviour of each method on the same three held-out benchmark episodes: one subfigure per method, each a strip of
three maps (a deep, a shelf and a shallow site) with the track, the steps at which the sonar detected (methods that
read the sonar only), the start, the source and its 3 km capture circle. At each site the episode is the one with
the lawnmower step count nearest the site median, among the episodes captured with every pattern of MAP_TRACKS.

Search patterns are drawn when their 900-episode record is complete. One trained policy is drawn after them (20 Nov
2026): the FINAL nine-site Stage 3 policy of one seed, from the full tracks of the same three episodes in
output/benchmark_cur5_sideview/tracks_cur5_s3_seed45_final.json (the tracks of fig_cur5_trajectory_3d.py). The Stage 0
policies of policy_costs.json are no longer drawn. The label in a map is the elapsed time at capture in hours. It
stands where it lies on no part of the track, the start or the source: a corner where one is free (the corner farthest
from the start and the source), else the middle of an edge, else the freest place on a grid (place_label). A track that
runs along the edge of the domain is clipped there and the frame of the map is drawn over it.

Reads output/benchmark_cur5/*__ch6.json, bathymetry.npz and that track file. Writes cur5_behaviour.{pdf,png}, each method as its own
panel cur5_behaviour_<a, b, ...>.{pdf,png}, cur5_behaviour_numbers.json and cur5_behaviour_panels.tex (the subfigure
block that main.tex inputs, so that a new policy needs no edit of the paper).
  python fig_cur5_behaviour.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

import style  # noqa: E402
from fig_cur5_benchmark import DATA, MAP_TRACKS, MAPS, METHODS, RADIUS_M  # noqa: E402
from style import INK, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "cur5_behaviour"
PATTERNS = ["lawnmower", "spiral", "expanding_square", "contact_investigation", "lawnmower_gradient", "gradient"]
POLICY_COLOR = "#000000"
DETECT_DB = 10.0   # benchmark_cur5.py: a step counts as a detection above this signal-to-noise ratio
STEP_H = 500.0 / 3600.0   # hours per step
#: The trained policy of the figure: (sub-caption, full tracks of the three episodes under the final policy).
POLICY_TRACKS = [("Stage 3 policy", DATA.parent / "benchmark_cur5_sideview" / "tracks_cur5_s3_seed45_final.json")]
#: Names as in the manuscript: the sites of the text and the method rows of the benchmark table.
SITE_TITLE = {"atl3": "ATL3", "celtic_sea": "Celtic Sea", "north_sea": "North Sea"}
METHOD_NAME = {"contact_investigation": "Lawnmower, square at each detection"}


def place_label(ax, text, track, marks, renderer):
    """Put the time label of a map where it covers no part of the track and no marker.

    ``track`` (N x 2) and ``marks`` ((x, y, radius), ...) are in axes fractions. Candidates, in this order: the four
    corners, the middle of the four edges, a grid over the map. Within the first group that has a free place, the one
    farthest from the start and the source is taken (the rule of the figure before 20 Nov 2026, which looked at the
    corners only and not at the track). If no place is free, the place with the least track under the label is taken.
    """
    ax.apply_aspect()
    bb = text.get_window_extent(renderer).transformed(ax.transAxes.inverted())
    w, h = bb.width, bb.height
    px = ax.transAxes.inverted().transform(ax.transAxes.transform((0, 0)) + np.array([1.0, 1.0]) * ax.figure.dpi / 72.0)   # one point
    pad_x, pad_y = 2.5 * px[0], 2.5 * px[1]                    # halo, half the track width and a clear point
    seg = np.diff(track, axis=0)
    n = np.maximum(1, np.ceil(np.hypot(seg[:, 0], seg[:, 1]) / 0.004).astype(int))
    dense = np.concatenate([track[:1]] + [a + d * (np.arange(1, k + 1) / k)[:, None] for a, d, k in zip(track[:-1], seg, n)])
    m = 0.04
    lo_x, hi_x, lo_y, hi_y = m + w / 2, 1 - m - w / 2, m + h / 2, 1 - m - h / 2
    groups = [[(lo_x, lo_y), (hi_x, lo_y), (lo_x, hi_y), (hi_x, hi_y)],
              [(0.5, hi_y), (0.5, lo_y), (lo_x, 0.5), (hi_x, 0.5)],
              [(cx, cy) for cx in np.linspace(lo_x, hi_x, 7) for cy in np.linspace(lo_y, hi_y, 9)]]

    def under(c) -> int:
        x0, x1, y0, y1 = c[0] - w / 2 - pad_x, c[0] + w / 2 + pad_x, c[1] - h / 2 - pad_y, c[1] + h / 2 + pad_y
        k = int(((dense[:, 0] > x0) & (dense[:, 0] < x1) & (dense[:, 1] > y0) & (dense[:, 1] < y1)).sum())
        for mx, my, r in marks:                                 # never on the start or the source
            if np.hypot(max(x0 - mx, 0.0, mx - x1), max(y0 - my, 0.0, my - y1)) < r:
                k += 10 ** 6
        return k

    def apart(c) -> float:
        return min(np.hypot(c[0] - mx, c[1] - my) for mx, my, _ in marks)

    best = None
    for group in groups:
        free = [c for c in group if under(c) == 0]
        if free:
            best = max(free, key=apart)
            break
    if best is None:
        best = min((c for group in groups for c in group), key=lambda c: (under(c), -apart(c)))
    text.set_position(best)
    return best, under(best)


def records(label: str) -> dict | None:
    f = DATA / f"{label}__ch6.json"
    if not f.exists():
        return None
    return {(e["site"], e["episode"]): e for e in json.loads(f.read_text())["episodes"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    if a.out_dir is not None:
        style.OUT = a.out_dir
    bathy = np.load(DATA / "bathymetry.npz")
    runs = {k: r for k in METHODS if (r := records(k)) is not None and len(r) == 900}
    # the episode of each map: lawnmower step count nearest the site median, among episodes captured with all of MAP_TRACKS
    eps = {}
    for site, _, _ in MAPS:
        ref = runs["lawnmower"]
        st = np.array([ref[(site, i)]["steps"] for i in range(100)])
        okay = [i for i in range(100) if all(runs[k][(site, i)]["success"] for k in MAP_TRACKS if k in runs)]
        eps[site] = min(okay, key=lambda i: abs(st[i] - np.median(st)))
    rows = [(METHOD_NAME.get(k, METHODS[k][0]), METHODS[k][1], runs[k]) for k in PATTERNS if k in runs]
    for label, path in POLICY_TRACKS:
        r = {(e["site"], e["episode"]): e for e in json.loads(path.read_text())["episodes"]} if path.exists() else {}
        if all((s, eps[s]) in r for s, _, _ in MAPS):
            rows.append((label, POLICY_COLOR, r))
        else:
            print(f"  {path.name}: the three episodes of the figure {eps} are not all in the file, {label} not drawn")

    apply_style()
    plt.rcParams["axes.grid"] = False
    W = TEXT_WIDTH_IN
    halo = [patheffects.withStroke(linewidth=2.0, foreground="white")]
    ncol, gap_x, m_gap = 2, 0.24, 0.06
    sub_w = (W - gap_x) / ncol
    side = (sub_w - 2 * m_gap) / 3
    row_h = side + 0.24
    nrow = -(-len(rows) // ncol)
    H = nrow * row_h + (nrow - 1) * 0.10
    fig = plt.figure(figsize=(W, H))
    renderer = fig.canvas.get_renderer()
    panels, nums = [], {"episodes": eps, "methods": {}}
    for n, (label, colour, run) in enumerate(rows):
        r, c = divmod(n, ncol)
        y0 = H - (r + 1) * row_h - r * 0.10
        axes = []
        nums["methods"][label] = {}
        for j, (site, _, _) in enumerate(MAPS):
            title = SITE_TITLE[site]
            ax = fig.add_axes([(c * (sub_w + gap_x) + j * (side + m_gap)) / W, y0 / H, side / W, side / H])
            axes.append(ax)
            x, y, d = bathy[site + "_x"] / 1e3, bathy[site + "_y"] / 1e3, bathy[site + "_depth"]
            ax.pcolormesh(x, y, d.T, cmap="Blues", vmin=d.min() - 0.6 * np.ptp(d), vmax=d.max() + 0.2 * np.ptp(d), shading="auto",
                          rasterized=True, alpha=0.75)
            e = run[(site, eps[site])]
            p = np.array(e["pos"]) / 1e3
            qx, qy = e["source_m"][0] / 1e3, e["source_m"][1] / 1e3
            ax.plot(p[:, 0], p[:, 1], color=colour, lw=1.0, solid_joinstyle="round", zorder=3)
            if e["snr"] is not None:
                det = np.flatnonzero(np.asarray(e["snr"]) > DETECT_DB) + 1
                ax.plot(p[det, 0], p[det, 1], ls="none", marker="o", ms=1.7, mfc="#FFD400", mec="none", zorder=4)
            ax.add_patch(Circle((qx, qy), RADIUS_M / 1e3, fc="none", ec=INK, lw=0.8, zorder=6))
            ax.plot(qx, qy, marker="*", ms=6.5, mfc="#D62728", mec=INK, mew=0.4, zorder=7)
            ax.plot(p[0, 0], p[0, 1], marker="o", ms=4.5, mfc="white", mec=INK, mew=1.0, zorder=7)
            ax.set_aspect("equal")
            ax.set_xlim(0, x[-1]); ax.set_ylim(0, y[-1])
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(title, fontsize=8, color=INK, pad=2)
            for sp in ax.spines.values():                      # a track along the domain edge is clipped there, under the frame
                sp.set_zorder(9)
            # the elapsed time at capture, on no part of the track, the start or the source
            t = ax.text(0.5, 0.5, f"{e['steps'] * STEP_H:.0f} h" if e["success"] else "no capture", transform=ax.transAxes, fontsize=8,
                        color=INK, ha="center", va="center", path_effects=halo, zorder=8)
            marks = [(p[0, 0] / x[-1], p[0, 1] / y[-1], 0.045), (qx / x[-1], qy / y[-1], RADIUS_M / 1e3 / x[-1] + 0.012)]
            _, covered = place_label(ax, t, np.column_stack([p[:, 0] / x[-1], p[:, 1] / y[-1]]), marks, renderer)
            if covered:
                print(f"  {label}, {title}: no free place for the time label, {covered} track samples under it")
            nums["methods"][label][site] = {"episode": eps[site], "success": bool(e["success"]), "steps": int(e["steps"]),
                                           "detections": None if e["snr"] is None else int(e["n_detected"])}
        panels.append(("abcdefghijklmnop"[n], axes, label))
    save(fig, NAME, exts=("pdf", "png"))
    save_panels(fig, [(k, ax) for k, ax, _ in panels], NAME)
    plt.close(fig)
    (style.OUT / f"{NAME}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    tex = []
    for n, (k, _, label) in enumerate(panels):
        tex.append(f"\\begin{{subfigure}}[t]{{0.485\\textwidth}}\\centering\\includegraphics[width=\\linewidth]{{figures/generated/{NAME}_{k}.pdf}}"
                   f"\\caption{{{label}}}\\end{{subfigure}}" + ("\\hfill" if n % 2 == 0 else "\\\\[2pt]"))
    (style.OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    print("wrote", style.OUT / f"{NAME}_panels.tex", "with", len(panels), "methods; episodes", eps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
