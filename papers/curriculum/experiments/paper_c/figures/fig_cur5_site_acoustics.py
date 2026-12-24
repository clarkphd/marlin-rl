#!/usr/bin/env python
"""The acoustics of each of the nine sites: per site the sound-speed profile of the held-out block's median date beside
the 15 Hz propagation loss along one radial over the GEBCO seabed, with the detection boundary PL* = SL - NL - DT.
The solve is that of fig_pcv4_sites_pl.py (the environment's own full-mode solve, MarlinEnv._run_propagation, on the
fine image grid; source at 5 % of the box, radial to the far corner), here for all nine sites and without the
per-step line solves.

Steps:
  compute  PYTHONPATH=<prog-v2 worktree>/src MallocLargeCache=0 python fig_cur5_site_acoustics.py --compute
           writes experiments/paper_c/output/cur5_site_acoustics_fields.npz
  plot     python fig_cur5_site_acoustics.py [--out-dir DIR]
           writes cur5_sites.{pdf,png}, the world map cur5_sites_map, the key cur5_sites_key, each site as its own
           panel cur5_sites_<site>.{pdf,png} and cur5_site_acoustics_numbers.json

The plot is the manuscript's one site figure: the world map of fig_pcv4_sites_pl.py with every site named, one key,
and the nine sections in rows by regime. fig_pcv4_sites_pl.py still writes the numbers behind the text
(pcv4_sites_pl_numbers.json).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER_C = HERE.parent
REPO = HERE.parents[2]
NAME = "cur5_sites"
NUMBERS = "cur5_site_acoustics_numbers"
FIELDS = PAPER_C / "output" / "cur5_site_acoustics_fields.npz"
#: rows of the figure: deep, shelf, shallow (the order of benchmark_cur5.SITES)
#: seabed classes of the sediment database met at the nine sites: sediment-to-water sound speed ratio, label, colour
SEDIMENTS = [(0.98, "Clay", "#E6DCC6"), (0.9873, "Silt", "#C4AE86"), (1.1782, "Sand", "#E0A93B"), (1.8, "Gravel", "#7B6450")]
#: The vehicle start depth along the transect, min(100 m, a quarter of the water depth): the environment's rule
#: (platform.random_depth_m = 100, marlin_env.PLATFORM_SHALLOW_FRACTION = 0.25) on the cached seabed section. Set True to
#: draw it with a key entry.
VEHICLE_START_DEPTH_LINE = False
VEHICLE_START_DEPTH_M, VEHICLE_SHALLOW_FRACTION = 100.0, 0.25
ORDER = ["atl3", "ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia", "north_sea", "yellow_sea", "persian_gulf"]


def compute(out: Path) -> int:
    sys.path.insert(0, str(PAPER_C))
    sys.path.insert(0, str(REPO / "experiments" / "paper_b" / "configs"))
    import gymnasium as gym

    import fig_pcv4_sites_pl as base
    import sites
    from build_v32_configs import cached_pe
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import PLATFORM_SHALLOW_FRACTION, SOURCE_SHALLOW_FRACTION
    from pl_calibration_rd import edge_point

    names = {slug: name for name, slug, *_ in sites.NINE_SITES}
    names.setdefault("atl3", "ATL3")
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {"env_config": base.ENV_CONFIG, "freq_hz": base.FREQ_HZ, "profile_index": base.PROFILE_INDEX,
                  "field_dz_coeff": base.FIELD_DZ_COEFF, "field_dr_coeff": base.FIELD_DR_COEFF,
                  "created": time.strftime("%Y-%m-%d %H:%M:%S"), "sites": {}}
    for site in ORDER:
        t0 = time.time()
        ocean_cfg = sites.ocean_block(site, 1.0, pool="pool_eval", range_dependent=True, observed="true", real_seabed=True)
        cfg = load_config(str(REPO / "experiments" / "paper_b" / base.ENV_CONFIG), overrides=cached_pe(ocean_cfg, mode="full", freq_hz=base.FREQ_HZ))
        env = gym.make("Marlin-v3", config=cfg, render_mode=None)
        inner = env.unwrapped
        prop, ocean = inner.propagation, inner.ocean
        if cfg.propagation.mode != "full" or inner._cached_prop is not None or type(prop).__name__ != "PyRAMModel":
            raise RuntimeError(f"{site}: not the full PyRAM setting")
        if not hasattr(prop, "shallow_water_depth_m"):
            raise RuntimeError("PyRAMModel has no shallow grid: put the prog-v2 worktree's src on PYTHONPATH")
        blk = np.load(sites.SITES[site]["pool_eval"])
        pool = np.asarray(ocean._sampler.profiles, dtype=np.float64)
        if pool.shape != blk["profiles"].shape or not np.allclose(pool, blk["profiles"], rtol=0.0, atol=1e-9):
            raise RuntimeError(f"{site}: the environment's pool is not the held-out block")
        profile = pool[base.PROFILE_INDEX].copy()
        ocean._set_range_independent_field(profile)
        ocean._build_interpolators()
        ocean.bump_field_version()
        X, Y = float(ocean.x_size), float(ocean.y_size)
        sx, sy = 0.05 * X, 0.05 * Y
        sz = float(inner._random_start_depth(sx, sy, cfg.source.random_depth_m, SOURCE_SHALLOW_FRACTION))
        theta = math.atan2((Y - base.EDGE_MARGIN_M) - sy, (X - base.EDGE_MARGIN_M) - sx)
        _, _, length = edge_point(sx, sy, theta, X, Y, base.EDGE_MARGIN_M)
        inner.source.reset(np.array([sx, sy, sz]))
        px, py = sx + length * math.cos(theta), sy + length * math.sin(theta)
        pz = float(inner._random_start_depth(px, py, cfg.platform.random_depth_m, PLATFORM_SHALLOW_FRACTION))
        inner.platform.reset(np.array([px, py, pz]))
        prop.shallow_water_depth_m = base.SHALLOW_WATER_M
        prop.dz_coeff = prop.shallow_dz_coeff = base.FIELD_DZ_COEFF  # the image's grid
        prop.dr_coeff = prop.shallow_dr_coeff = base.FIELD_DR_COEFF
        res = inner._run_propagation()
        if res.model_name != "pyram":
            raise RuntimeError(f"{site}: field solve returned model {res.model_name!r} (a fallback?)")
        g = np.asarray(res.pl_grid, dtype=np.float64)
        ranges, depths = np.asarray(res.ranges, float), np.asarray(res.depths, float)
        section = np.asarray(res.bathymetry_section, float)
        sl = ocean.get_slice(inner.source.xy, inner.platform.xy, resolution=cfg.propagation.slice_resolution_m,
                             source_depth=inner.source.depth, receiver_depth=inner.platform.depth)
        pl_star = float(inner.source.source_level) - float(cfg.noise.level_db) - float(cfg.platform.sensor.threshold_db)
        p = f"{site}__"
        arrays.update({p + "pl_grid": g.astype(np.float32), p + "ranges_m": ranges, p + "depths_m": depths,
                       p + "section_r_m": np.asarray(sl.ranges, float), p + "section_h_m": section,
                       p + "section_ssr": np.asarray(sl.ssr, float),
                       p + "profile_z_m": np.asarray(ocean.z_vals, float), p + "profile_c_m_s": profile})
        meta["sites"][site] = {"name": names[site], "class": sites.SITES[site]["site_class"], "source_m": [sx, sy, sz],
                               "radial_length_m": length, "profile_date": str(blk["dates"][base.PROFILE_INDEX]),
                               "source_level_db": float(inner.source.source_level), "noise_level_db": float(cfg.noise.level_db),
                               "detection_threshold_db": float(cfg.platform.sensor.threshold_db), "pl_star_db": pl_star,
                               "solve_s": time.time() - t0}
        print(f"{site}: field {g.shape}, source {sz:.1f} m, PL* {pl_star:.1f} dB, {time.time() - t0:.1f} s", flush=True)
        env.close()
        del env, inner, ocean, prop
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, meta=np.array(json.dumps(meta)), **arrays)
    print("wrote", out)
    return 0


def plot(path: Path, name: str = NAME, out_dir: Path | None = None) -> int:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    import style
    import fig_sites
    import sites
    from style import (CLASS_COLORS, CLASS_LABEL, INK, MARKER_SOURCE_PLOT, PL_CMAP, PL_VMAX, PL_VMIN, TEXT_WIDTH_IN, apply_style,
                       depth_axis_km, save, save_panels)

    if out_dir is not None:
        style.OUT = Path(out_dir)
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    pl_stars = {meta["sites"][s]["pl_star_db"] for s in ORDER}
    if len(pl_stars) != 1:
        raise RuntimeError(f"PL* differs between sites: {pl_stars}")
    pl_star = pl_stars.pop()

    apply_style()
    plt.rcParams["axes.grid"] = False
    W = TEXT_WIDTH_IN
    halo_w = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    contour_fx = [patheffects.withStroke(linewidth=1.4, foreground="black")]

    # Layout (in). The page is tiled by cells that LaTeX sets side by side without gaps: the map and the key in the top
    # row, then three rows of three site cells. Every site cell has the same margins, so the columns and rows of axes
    # line up whatever the width of the depth tick labels. `cap` is the room LaTeX gives each row's sub-captions; it
    # only spaces the composite.
    cell_w, ml, mr = W / 3, 0.47, 0.05
    sec_h, mb, mt = 1.20, 0.38, 0.07
    cell_h = mb + sec_h + mt
    map_h, map_pad, cap = 1.50, 0.04, 0.22
    top_h = map_h + 2 * map_pad
    H = top_h + 3 * (cap + cell_h)
    top_y = H - top_h
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    def cell(x, y, w, h):
        """An invisible frame that fixes the saved size of a panel to its cell."""
        return fig.add_artist(Rectangle((x / W, y / H), w / W, h / H, transform=fig.transFigure, fill=False, ec="none", lw=0))

    # the nine sites on a world map, each named and coloured by regime
    map_x = 0.08
    axm = fig.add_axes(rect(map_x, top_y + map_pad, W - map_x, map_h), projection=ccrs.Robinson())
    axm.set_extent([-180, 180, -38, 66], crs=ccrs.PlateCarree())
    (mx0, mx1), (my0, my1) = axm.get_xlim(), axm.get_ylim()
    map_w = map_h * (mx1 - mx0) / (my1 - my0)
    axm.set_position(rect(map_x, top_y + map_pad, map_w, map_h))
    axm.add_feature(cfeature.OCEAN, facecolor="#eef3f6", zorder=0)
    axm.add_feature(cfeature.LAND, facecolor=fig_sites.LAND, edgecolor="none", zorder=1)
    axm.coastlines(lw=0.35, color="0.45", zorder=2)
    # Each name beside its own marker, over open water or unbroken land where the map allows. A name that cannot sit
    # beside its marker without meaning another one (Celtic Sea, between the Grand Banks and southern North Sea markers)
    # stands apart and is tied to its marker by a thin leader (figure audit, 11 Nov 2026).
    # Offsets of 20 Nov 2026, with the names of the manuscript (NE Pacific, Indian Ocean, North Sea): no name lies on a
    # marker, a coastline, another name or the frame. ATL3 and the Grand Banks stand under their markers in open water,
    # the NE Pacific and the Indian Ocean above theirs, the Yellow Sea over China (with a leader), and North-west
    # Australia in two lines west of the Australian coast. The layout check of style.save reports 'Celtic Sea' and
    # 'Grand Banks' as overlapping text: the box of an annotation includes its leader, which passes east of the Grand
    # Banks name; the two names are 5 pt apart.
    lab = {"atl3": ((0, -6), "center", "top", False), "ne_pacific": ((-4, 7), "center", "bottom", False),
           "indian_ocean": ((-9, 7), "center", "bottom", False), "celtic_sea": ((-11.5, -26), "right", "center", True),
           "grand_banks": ((3, -6), "center", "top", False), "nw_australia": ((-7, -5), "right", "center", False),
           "north_sea": ((21, 4), "left", "center", True), "yellow_sea": ((-10, 6), "right", "center", True),
           "persian_gulf": ((7, 4), "left", "center", False)}
    two_lines = {"nw_australia"}                     # a name set in two lines on the map (broken at its first space)
    for slug in ORDER:
        lat, lon = fig_sites.centre(slug)
        col = CLASS_COLORS[sites.SITES[slug]["site_class"]]
        axm.plot(lon, lat, marker="o", ms=5.5, mfc=col, mec=col, mew=1.4, ls="none", transform=ccrs.PlateCarree(), zorder=4)
        off, ha, va, leader = lab[slug]
        arrow = dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=0.0, shrinkB=3.6,
                     relpos=({"left": 0.0, "center": 0.5, "right": 1.0}[ha], 0.5)) if leader else None
        site_name = fig_sites.NAMES[slug].replace(" ", "\n", 1) if slug in two_lines else fig_sites.NAMES[slug]
        axm.annotate(site_name, xy=(lon, lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(axm), xytext=off,
                     textcoords="offset points", ha=ha, va=va, fontsize=8, color=INK, path_effects=halo_w, zorder=5,
                     arrowprops=arrow, linespacing=1.05)
    map_cell_w = map_x + map_w + 0.08
    panels_top = [("map", [axm, cell(0, top_y, map_cell_w, top_h)])]

    # the one key of the figure, beside the map: regimes, source and detection limit; seabed classes; loss colours
    kx = map_cell_w + 0.10
    handles = [Line2D([], [], marker="o", ls="none", mfc=CLASS_COLORS[c], mec=CLASS_COLORS[c], mew=1.4, ms=5.5, label=CLASS_LABEL[c])
               for c in ("deep", "shelf", "shallow")]
    handles += [Line2D([], [], **MARKER_SOURCE_PLOT, label="Source"),
                Line2D([], [], color="white", lw=0.8, path_effects=contour_fx, label="Detection limit")]
    if VEHICLE_START_DEPTH_LINE:
        handles.append(Line2D([], [], color="white", lw=0.7, ls=(0, (3, 2)), path_effects=contour_fx, label="Platform start depth"))
    kw = dict(frameon=False, fontsize=8, handletextpad=0.4, labelspacing=0.35, borderaxespad=0.0, borderpad=0.0, columnspacing=1.0)
    leg1 = fig.legend(handles=handles, ncol=2, loc="upper left", bbox_to_anchor=(kx / W, (top_y + top_h - 0.05) / H), handlelength=1.4, **kw)
    leg2 = fig.legend(handles=[Patch(fc=col, ec="0.35", lw=0.5, label=lab_) for _, lab_, col in SEDIMENTS], title="Seabed", ncol=2,
                      loc="upper left", bbox_to_anchor=(kx / W, (top_y + top_h - 0.66) / H), title_fontsize=8, handlelength=1.4,
                      alignment="left", **kw)
    cax = fig.add_axes(rect(kx + 0.04, top_y + 0.42, W - kx - 0.22, 0.09))

    panels, nums, pcm = [], {}, None
    prof_w, prof_gap = 0.55, 0.08
    sec_w = cell_w - ml - mr - prof_w - prof_gap
    for k, site in enumerate(ORDER):
        r, c = divmod(k, 3)
        m = meta["sites"][site]
        cls = m["class"]
        cx, cy = c * cell_w, top_y - (r + 1) * (cap + cell_h)
        axp = fig.add_axes(rect(cx + ml, cy + mb, prof_w, sec_h))
        axs = fig.add_axes(rect(cx + ml + prof_w + prof_gap, cy + mb, sec_w, sec_h), sharey=axp)
        g = d[f"{site}__pl_grid"].astype(float)
        rg, zg = d[f"{site}__ranges_m"] / 1e3, d[f"{site}__depths_m"]
        re = np.concatenate([[rg[0] - 0.5 * (rg[1] - rg[0])], 0.5 * (rg[1:] + rg[:-1]), [rg[-1] + 0.5 * (rg[-1] - rg[-2])]])
        ze = np.concatenate([[0.0], 0.5 * (zg[1:] + zg[:-1]), [zg[-1] + 0.5 * (zg[1] - zg[0])]])
        pcm = axs.pcolormesh(re, ze, g.T, cmap=PL_CMAP, vmin=PL_VMIN, vmax=PL_VMAX, shading="flat", rasterized=True)
        cs = axs.contour(rg, zg, g.T, levels=[pl_star], colors="white", linewidths=0.6, zorder=3)
        cs.set(path_effects=contour_fx)
        rs, hs = d[f"{site}__section_r_m"] / 1e3, d[f"{site}__section_h_m"]
        zbot = float(hs.max()) * (1.04 if cls == "deep" else 1.15)
        ssr = d[f"{site}__section_ssr"]
        cls_i = np.abs(ssr[:, None] - np.array([q[0] for q in SEDIMENTS])[None, :]).argmin(axis=1)
        if np.abs(ssr - np.array([q[0] for q in SEDIMENTS])[cls_i]).max() > 1e-3:
            raise RuntimeError(f"{site}: a sediment class outside SEDIMENTS on the transect")
        for i, (_, _, col) in enumerate(SEDIMENTS):
            if (cls_i == i).any():
                axs.fill_between(rs, hs, zbot, where=cls_i == i, step="mid", color=col, lw=0, zorder=4)
        axs.plot(rs, hs, color="0.35", lw=0.5, zorder=4)
        sz = m["source_m"][2]
        axs.plot([0.0], [sz], **MARKER_SOURCE_PLOT, zorder=6, clip_on=False)
        if VEHICLE_START_DEPTH_LINE:
            axs.plot(rs, np.minimum(VEHICLE_START_DEPTH_M, VEHICLE_SHALLOW_FRACTION * hs), color="white", lw=0.7, ls=(0, (3, 2)),
                     path_effects=contour_fx, zorder=5)
        axs.set_xlim(0, float(rs[-1]))
        axs.set_ylim(zbot, 0)
        axs.set_xticks([0, 20, 40])
        axs.set_xlabel("Range (km)")
        axs.tick_params(axis="y", left=False, labelleft=False)
        zp, cp = d[f"{site}__profile_z_m"], d[f"{site}__profile_c_m_s"]
        w = zp <= zbot
        axp.plot(cp[w], zp[w], color=INK, lw=1.1)
        axp.set_ylim(zbot, 0)
        lo, hi = math.floor(cp[w].min() / 10) * 10, math.ceil(cp[w].max() / 10) * 10
        if hi - lo < 20:
            lo, hi = lo - 5, hi + 5
        axp.set_xlim(lo, hi)
        axp.set_xticks([lo, hi])
        axp.tick_params(axis="x", labelsize=7)
        for lab_, ha in zip(axp.get_xticklabels(), ("left", "right")):
            lab_.set_horizontalalignment(ha)
        axp.set_xlabel(r"$c$ ($\mathrm{m\,s^{-1}}$)", labelpad=1)
        if cls == "deep":
            depth_axis_km(axp, "Depth (km)")
        else:
            axp.set_ylabel("Depth (m)")
        axp.yaxis.set_label_coords(-0.29 / prof_w, 0.5)  # one position in every cell, whatever the tick labels
        for sp in axp.spines.values():  # the regime colour of the map, on the profile's frame
            sp.set_edgecolor(CLASS_COLORS[cls])
            sp.set_linewidth(1.2)
        panels.append((site, [axp, axs, cell(cx, cy, cell_w, cell_h)]))
        water = zg[None, :] < np.interp(rg, rs, hs)[:, None]
        nums[site] = {"name": m["name"], "class": cls, "profile_date": m["profile_date"], "source_depth_m": sz,
                      "seabed_m": [float(hs.min()), float(hs.max())], "radial_km": float(rs[-1]),
                      "sediment_share_of_transect": {SEDIMENTS[i][1]: float((cls_i == i).mean()) for i in sorted(set(cls_i.tolist()))},
                      "detectable_share_of_water_section": float((g[water] < pl_star).mean())}
    cb = fig.colorbar(pcm, cax=cax, extend="both", orientation="horizontal")
    cb.set_ticks([40, 60, 80, pl_star, 100, 120] if pl_star not in (40, 60, 80, 100, 120) else [40, 60, 80, 100, 120])
    cb.ax.tick_params(labelsize=7)
    cb.ax.axvline(pl_star, color="white", lw=1.0)
    cb.set_label("Propagation loss (dB re 1 m)", fontsize=8, labelpad=2)
    panels_top.append(("key", [leg1, leg2, cax, cell(map_cell_w, top_y, W - map_cell_w, top_h)]))
    save(fig, name, exts=("pdf", "png"))
    sizes = save_panels(fig, panels_top + panels, name, pad_pt=0.0)  # the cells tile the page: no padding
    plt.close(fig)
    (style.OUT / f"{NUMBERS}.json").write_text(json.dumps({"pl_star_db": pl_star, "frequency_hz": meta["freq_hz"],
                                                             "env_config": meta["env_config"], "sites": nums}, indent=1) + "\n")
    print("wrote", style.OUT / f"{NUMBERS}.json")
    print("subfigure widths (in):", {k: round(v[0], 3) for k, v in sizes.items()})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--fields", type=Path, default=FIELDS)
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args()
    if a.compute:
        return compute(a.fields)
    return plot(a.fields, out_dir=a.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
