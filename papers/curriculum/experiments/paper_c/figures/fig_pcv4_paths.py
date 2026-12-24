"""The learned policies' paths on the held-out benchmark: five policies x three sites, the first four benchmark episodes.

Tracks come from experiments/paper_c/evaluate_tracks.py --cell hf_s44_<TAG>_<SITE>_eval_rd_lag90 --mode real --episodes 0-3,
which rebuilds each held-out cell's environment exactly (seed 44, pcv4 programme, split encoding env_config_atl3_envobs_v3,
full-mode PE over the real seabed, 15 Hz, 190 dB, estimate 1-90 d old observed, 2025 held-out block) and runs the policy
deterministically, as scored in the cell. Episodes 0-3 are a fixed rule (the first four benchmark episodes, no selection
by outcome); the same four episodes (start, source, ocean draw) appear in every column. A track is used only when its
seed, outcome and step count match the cell's episode; otherwise the script stops.

Each panel: the site's box with the environment's own water depth (the recorder's 250 m grid) as light shading, one
colour per episode (the same in every panel), start (square), source (star) and the 3 km capture circle (dashed), and the
end of the path: a filled circle for a capture, an X for battery exhaustion (865 steps of 500 m; the battery count rounds 864 up by one).

Writes figures/generated/pcv4_paths.{pdf,png} and pcv4_paths_numbers.json. Run from the repository root, without -I.

Layout (figure-sizing audit, 5 Nov 2026; data unchanged): y tick labels on the first column and x tick labels on the
bottom row only (as before), one shared Northing, Easting and Depth label for the grid instead of one per row, column
and colour bar, gaps of 0.04 (across) and 0.06 (down) of a map's width, and narrower margins, so each map is larger
on about the same page footprint.
"""

from __future__ import annotations

import json
import math

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
from style import CLASS_COLORS, INK, MUTED, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save

NAME = "pcv4_paths"
TRACKS = PAPER_C / "output" / "tracks"
HELDOUT = PAPER_C / "output" / "heldout"
EPISODES = [0, 1, 2, 3]
POLICIES = [("S3", "Spherical Baseline"), ("C2", "Multi-Site Flat"), ("C3", "Multi-Site Bathymetric"),
            ("C4lag", "Delayed-Estimate"), ("D18M", "Single-Stage (18M)")]
SITES = [("atl3", "ATL3", "deep", "training site"), ("celtic_sea", "Celtic Sea", "shelf", "training site"),
         ("north_sea", "Southern North Sea", "shallow", "held out")]
#: Okabe-Ito blue, orange, bluish green, reddish purple: one fixed colour per episode index.
EP_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
DEPTH_CMAP = LinearSegmentedColormap.from_list("depth_light", ["#F4F8FB", "#B9D3E6"])
#: Margin (km) drawn around the box so a path along a wall, or an end marker in a corner, is not hidden under the frame.
PAD_KM = 1.5
EDGE_M = 250.0   # "at the edge": within this horizontal distance of a box wall


def track_path(tag: str, site: str):
    return TRACKS / f"hf_s44_{tag}_{site}_eval_rd_lag90_15hz_real_ep0-3.json"


def cell_path(tag: str, site: str):
    return HELDOUT / f"hf_s44_{tag}_{site}_eval_rd_lag90.json"


def load() -> tuple[dict, list[dict]]:
    """Tracks keyed by (tag, site), and the per-episode numbers with the pairing check against the cell."""
    data, rows, bad = {}, [], []
    for tag, pname in POLICIES:
        for site, sname, cls, role in SITES:
            t = json.loads(track_path(tag, site).read_text())
            c = json.loads(cell_path(tag, site).read_text())
            if t["status"] != "ok" or t["pairing"]["mismatches"] or not t["same_policy_as_cell"]:
                bad.append(f"{tag}/{site}: status {t['status']}, mismatches {t['pairing']['mismatches']}, same policy {t['same_policy_as_cell']}")
            ceps = {e["episode"]: e for e in c["episodes"]}
            eps = {e["episode"]: e for e in t["episodes"]}
            for ep in EPISODES:
                e, r = eps.get(ep), ceps[ep]
                if e is None:
                    bad.append(f"{tag}/{site}: episode {ep} missing")
                    continue
                p = np.asarray(e["pos"], float)
                path_km = float(np.hypot(*np.diff(p[:, :2], axis=0).T).sum()) / 1e3
                Xm, Ym = t["domain_m"]
                edge = np.minimum.reduce([p[:, 0], Xm - p[:, 0], p[:, 1], Ym - p[:, 1]]) < EDGE_M
                closest_km = float(np.hypot(*(p[:, :2] - np.asarray(e["source_m"][:2])).T).min()) / 1e3
                cells = len({(int(a // 1000), int(b // 1000)) for a, b in p[:, :2]})
                matched = (int(e["seed"]) == int(r["seed"]) and bool(e["success"]) == bool(r["success"]) and int(e["steps"]) == int(r["steps"])
                           and e["reason"] == r["reason"] and not e["cut_by_max_steps"]
                           and np.allclose(e["start_m"], r["start_m"], atol=1e-6) and np.allclose(e["source_m"], r["source_m"], atol=1e-6))
                if not matched:
                    bad.append(f"{tag}/{site} episode {ep}: track {e['seed']} {e['reason']} {e['steps']} vs cell {r['seed']} {r['reason']} {r['steps']}")
                rows.append({
                    "policy": tag, "policy_name": pname, "site": site, "site_class": cls, "site_role": role, "episode": ep,
                    "seed": int(e["seed"]), "outcome": "captured" if e["success"] else "battery_exhausted", "reason": e["reason"],
                    "steps": int(e["steps"]), "path_length_km": round(path_km, 2),
                    "start_to_source_km": round(float(e["start_range_m"]) / 1e3, 2),
                    "path_over_straight": round(path_km / (float(e["start_range_m"]) / 1e3), 2),
                    "closest_approach_km": round(closest_km, 2), "frac_positions_within_250m_of_edge": round(float(edge.mean()), 3),
                    "cells_1km_visited": cells, "end_km": [round(v / 1e3, 3) for v in p[-1, :2]],
                    "start_km": [round(v / 1e3, 3) for v in e["start_m"][:2]], "source_km": [round(v / 1e3, 3) for v in e["source_m"][:2]],
                    "matched_cell": bool(matched), "cell_success_rate": c["success_rate"],
                    "track_file": str(track_path(tag, site).relative_to(PAPER_C.parents[1])),
                    "cell_file": str(cell_path(tag, site).relative_to(PAPER_C.parents[1])),
                })
            data[(tag, site)] = t
    if bad:
        raise SystemExit("pairing check failed, not plotting:\n  " + "\n  ".join(bad))
    return data, rows


class HandlerCircle(HandlerPatch):
    """Draws a legend Patch as a circle (the dashed capture circle)."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        r = 0.62 * height
        c = Circle((width / 2 - xdescent, height / 2 - ydescent), r, fill=False, ls=(0, (2.2, 1.4)), lw=0.7, ec=INK, transform=trans)
        return [c]


def main() -> None:
    apply_style()
    plt.rcParams["axes.grid"] = False
    data, rows = load()

    nr, nc = len(SITES), len(POLICIES)
    assert nr % 2 == 1 and nc % 2 == 1, "the shared axis labels sit on the middle row and the middle column"
    W = TEXT_WIDTH_IN
    # inches: row labels + shared y label + y ticks | colour bars + shared depth label | titles | x ticks + x label + legend
    left, right, top, bottom = 0.61, 0.53, 0.36, 0.50     # top: two-line column titles (code, then name)
    wspace, hspace = 0.04, 0.06                            # gaps between the panels, as fractions of a panel's width
    pw = (W - left - right) / (nc + (nc - 1) * wspace)     # panel width (square, equal aspect over a ~44 km box)
    wsp, hsp = wspace * pw, hspace * pw                    # inches between panels
    H = top + bottom + nr * pw + (nr - 1) * hsp
    fig = plt.figure(figsize=(W, H))
    cbars = []

    for i, (site, sname, cls, role) in enumerate(SITES):
        t0 = data[(POLICIES[0][0], site)]
        X, Y = (v / 1e3 for v in t0["domain_m"])
        g = t0["water_depth_grid"]
        depth = np.asarray(g["values_m"], float).reshape(g["nx"], g["ny"])
        dmin, dmax = float(depth.min()), float(depth.max())
        y0 = (H - top - (i + 1) * pw - i * hsp) / H
        im = None
        for j, (tag, pname) in enumerate(POLICIES):
            x0 = (left + j * (pw + wsp)) / W
            ax = fig.add_axes([x0, y0, pw / W, pw / H])
            t = data[(tag, site)]
            assert t["domain_m"] == t0["domain_m"] and t["water_depth_grid"]["values_m"] == g["values_m"]
            im = ax.imshow(depth.T, origin="lower", extent=(0, X, 0, Y), cmap=DEPTH_CMAP, vmin=dmin, vmax=dmax, interpolation="bilinear",
                           zorder=0, rasterized=True)
            eps = {e["episode"]: e for e in t["episodes"]}
            cap_km = float(t["capture_radius_m"]) / 1e3
            for k, ep in enumerate(EPISODES):
                e, col = eps[ep], EP_COLORS[k]
                p = np.asarray(e["pos"], float)[:, :2] / 1e3
                sx, sy = (v / 1e3 for v in e["source_m"][:2])
                ax.add_patch(Circle((sx, sy), cap_km, fill=False, ls=(0, (2.2, 1.4)), lw=0.7, ec=col, zorder=2))
                ax.plot(p[:, 0], p[:, 1], color=col, lw=0.55, alpha=0.9, solid_joinstyle="round", zorder=3)
            for k, ep in enumerate(EPISODES):   # markers above every path
                e, col = eps[ep], EP_COLORS[k]
                p = np.asarray(e["pos"], float)[:, :2] / 1e3
                sx, sy = (v / 1e3 for v in e["source_m"][:2])
                ax.plot(p[0, 0], p[0, 1], ls="none", marker="s", ms=3.6, mfc=col, mec=INK, mew=0.6, zorder=5)
                ax.plot(sx, sy, ls="none", marker="*", ms=7.5, mfc=col, mec=INK, mew=0.5, zorder=6)
                if e["success"]:
                    ax.plot(p[-1, 0], p[-1, 1], ls="none", marker="o", ms=3.6, mfc=col, mec=INK, mew=0.6, zorder=7)
                else:
                    ax.plot(p[-1, 0], p[-1, 1], ls="none", marker="X", ms=5.0, mfc=col, mec=INK, mew=0.5, zorder=7)
            ax.add_patch(Rectangle((0, 0), X, Y, fill=False, ec=MUTED, lw=0.5, zorder=1))
            ax.set_xlim(-PAD_KM, X + PAD_KM)
            ax.set_ylim(-PAD_KM, Y + PAD_KM)
            ax.set_aspect("equal", anchor="C")
            ax.set_xticks([0, 20, 40])
            ax.set_yticks([0, 20, 40])
            ax.tick_params(length=2.0, pad=1.5)
            for s in ax.spines.values():
                s.set_visible(False)
            if j > 0:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0)
            elif i == nr // 2:
                ax.set_ylabel("Northing (km)", labelpad=1.5)   # one y label for the grid, centred on the middle row
            if i < nr - 1:
                ax.set_xticklabels([])
                ax.tick_params(axis="x", length=0)
            elif j == nc // 2:
                ax.set_xlabel("Easting (km)", labelpad=1.0)    # one x label for the grid, centred on the middle column
            if i == 0:
                # the display codes of the preliminary study (P1-P7, Fig. 3 of the main paper); the JSON keeps the tags
                code = {"S3": "P3", "C2": "P5", "C3": "P6", "C4lag": "P7", "D18M": "D18M"}[tag]
                ax.set_title(f"{code}\n{'Single-Stage Baseline' if tag == 'D18M' else pname}", pad=3, linespacing=1.1)
            n_cap = sum(eps[ep]["success"] for ep in EPISODES)
            ax.text(X - 0.8, 0.8, f"{n_cap}/4", ha="right", va="bottom", color=INK, zorder=8,   # the corner no path enters
                    path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
            if j == 0:   # the row label and the class stripe, left of the shared y label
                fig.text((left - 0.47) / W, y0 + 0.5 * pw / H, f"{sname}\n{cls}, {role}", rotation=90, ha="center", va="center",
                         color=INK, linespacing=1.15)
                fig.patches.append(plt.Rectangle(((left - 0.315) / W, y0 + 0.08 * pw / H), 0.022 / W, 0.84 * pw / H,
                                                 transform=fig.transFigure, fc=CLASS_COLORS[cls], ec="none"))
        # one light depth scale per site (row): the box's own relief
        cax = fig.add_axes([(W - right + 0.05) / W, y0 + 0.10 * pw / H, 0.07 / W, 0.80 * pw / H])
        cb = fig.colorbar(im, cax=cax)
        cbars.append(cb)
        span = dmax - dmin
        step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000) if span / s <= 3.5)
        ticks = np.arange(math.ceil(dmin / step) * step, dmax + 1e-9, step)
        cb.set_ticks(ticks)
        cb.set_ticklabels([f"{v:,.0f}".replace(",", " ") for v in ticks])
        cb.ax.tick_params(length=1.5, pad=1.0, width=0.5)
        cb.outline.set_linewidth(0.5)
    # one depth label for the three scales, right of the widest tick labels and centred on the grid
    fig.draw_without_rendering()
    rend = fig.canvas.get_renderer()
    x_ticks = max(t.get_window_extent(rend).x1 for cb in cbars for t in cb.ax.get_yticklabels() if t.get_text().strip())
    fig.text(x_ticks / fig.bbox.width + 2.0 / 72 / W, 1 - (top + 0.5 * (nr * pw + (nr - 1) * hsp)) / H, "Depth (m)",
             rotation=90, ha="left", va="center")

    handles = [
        Line2D([], [], ls="none", marker="s", ms=3.6, mfc="white", mec=INK, mew=0.6, label="Start"),
        Line2D([], [], ls="none", marker="*", ms=7.5, mfc="white", mec=INK, mew=0.6, label="Source"),
        Patch(fill=False, label="3 km capture circle"),
        Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=INK, mew=0.6, label="End: captured"),
        Line2D([], [], ls="none", marker="X", ms=5.0, mfc="white", mec=INK, mew=0.6, label="End: battery exhausted"),
        Line2D([], [], ls="none", label="k/4: episodes captured"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5 * (left + W - right) / W, 0.02 / H), ncol=6, frameon=False,
               handler_map={Patch: HandlerCircle()}, handlelength=1.4, handletextpad=0.4, columnspacing=1.4, borderaxespad=0.0)

    save(fig, NAME, exts=("pdf", "png"))
    nums = {
        "figure": NAME, "script": "experiments/paper_c/figures/fig_pcv4_paths.py",
        "recorder": "experiments/paper_c/evaluate_tracks.py --cell hf_s44_<TAG>_<SITE>_eval_rd_lag90 --mode real --episodes 0-3",
        "episodes": EPISODES, "episode_colors": dict(zip(map(str, EPISODES), EP_COLORS)),
        "path_length": "horizontal length of the recorded track (start + one position per step), km",
        "start_to_source": "horizontal start-to-source distance at reset, km",
        "matched_cell": "seed, outcome, reason, step count, start and source identical to the held-out cell's episode",
        "closest_approach": "smallest horizontal platform-source distance over the recorded positions, km",
        "frac_positions_within_250m_of_edge": "fraction of recorded positions within 250 m of a box wall",
        "cells_1km_visited": "number of distinct 1 km x 1 km cells of the box the recorded positions fall in",
        "all_matched": all(r["matched_cell"] for r in rows), "rows": rows,
    }
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print("wrote", OUT / f"{NAME}_numbers.json")


if __name__ == "__main__":
    main()
