"""The forecast-error estimate and its acoustic effect (Paper C, main text, Section VI; 4 Nov 2026).

(a, b) ATL3 (deep) and the Celtic Sea (shelf), held-out reference date 2025-08-24 (the median date of the held-out block,
the date of Fig. 2): the ground-truth profile c_true(z) the environment propagates through (the domain-averaged pool
profile of that date), the 5-95 % envelope of the candidate pool after the pre-filter (the site-centre column of the 1993-2025 record on
other dates), and the members of the selected set as the policy would observe them, c_obs = c_true + dc interpolated through the candidate's defined native
levels (MismatchOcean._draw_ch6_pair, ch6_truth = 'pool'). Members drawn with a fixed generator, not chosen.
(c) The standardised mismatch u = dc/sigma_c(z) over every selected set of the held-out block at the nine sites, by
regime, against N(0, 1), on the 40 bins of the selection over +-4 plus the two open tails. (d, e) ATL3 at 15 Hz
along one transect: the change in PL(r, z) when the error dc of the set member whose rms(u) is the median of its set
(a typical member, chosen by rule) is added to the water.
(d) the range-independent setting: one profile in every column, c_obs against c_true, over the medium the cached mode
solves (flat seabed at the domain's median depth, the domain's most common sediment; CachedPropagation._range_independent_slice).
(e) the range-dependent setting: the 3-D field of the date with dc added to every column against the field itself, over
the charted seabed, the field sampled along the transect as in training (field_3d_range_step_m).

Steps (each a separate run, because the pool needs the ch6-ssp construction and the fields the deployed environment):
  --prep     candidate pools of the two reference dates, re-drawn from the build's recorded streams
             (PYTHONPATH = the ch6-ssp worktree's src) -> output/pcv4_ssp_sampling_pool.npz
  --compute  the four PE fields with the prog-v2 environment (PYTHONPATH = the prog-v2 worktree's src)
             -> output/pcv4_ssp_sampling_fields_settings.npz
  (default)  the figure from both caches -> figures/generated/pcv4_ssp_sampling.{pdf,png} and _numbers.json, and each
             panel as its own file for a LaTeX subfigure, pcv4_ssp_sampling_<a-e>.{pdf,png}, plus the strips without a
             letter: _legend (the legend of (a, b)) and _cbar_diff (the colour bar of (d, e))

Subfigures: no panel letter is drawn in the image; LaTeX's subcaption letters the panels (a)-(e) in their own
sub-captions. Each of (d, e) carries its own "Range (km)", so that every subfigure reads on its own.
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
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER_C = HERE.parent
REPO = PAPER_C.parents[1]
CH6SSP = paths.CH6_BUILD
PROGV2 = paths.SIM
CH6_CACHE = CH6SSP / "experiments" / "paper_c" / "cache"
POOL_NPZ = PAPER_C / "output" / "pcv4_ssp_sampling_pool.npz"
FIELDS_NPZ = PAPER_C / "output" / "pcv4_ssp_sampling_fields_settings.npz"
#: the site's daily 3-D fields of the range-dependent setting (build_site_field3d.py), relative to the worktree
FIELD3D = "experiments/paper_c/cache/{site}_field3d.npz"
DATE = "2025-08-24"
SITES2 = [("atl3", "ATL3", "deep"), ("celtic_sea", "Celtic Sea", "shelf")]
ALL_SITES = {"deep": ["atl3", "ne_pacific", "indian_ocean"], "shelf": ["celtic_sea", "grand_banks", "nw_australia"],
             "shallow": ["north_sea", "yellow_sea", "persian_gulf"]}
N_MEMBERS = 8
SEABED = "#C9B99B"
BATHY_NPZ = PAPER_C / "output" / "benchmark_cur5" / "bathymetry.npz"
MEMBER_SEED = 20261104
FREQ_HZ = 15.0
ENV_CONFIG = "env_config_prog_v2.json"
EDGE_MARGIN_M = 200.0
#: Solver grid of the field images, in wavelengths (1.5625 m and 25 m at 15 Hz): finer than the training grid.
FIELD_DZ_COEFF, FIELD_DR_COEFF = 1.0 / 64.0, 0.25


def selected_file(site: str) -> Path:
    return CH6_CACHE / f"{site}_ch6_selected_eval_timeonly_my.npz"


def prep() -> int:
    sys.path.insert(0, str(CH6SSP / "src"))
    sys.path.insert(0, str(CH6SSP / "experiments" / "paper_c"))
    import sites
    from build_ch6_selected import stream, time_candidate_pool

    from marlin.ocean import ch6_selection as ch6

    out = {}
    for site, _, _ in SITES2:
        d = np.load(selected_file(site), allow_pickle=False)
        attrs = json.loads(str(d["attrs_json"]))
        opts = attrs["options"]
        if not attrs.get("standardise") or opts.get("record") != "timeseries":
            raise RuntimeError(f"{site}: {selected_file(site)} is not the time-only corrected construction")
        dates = [str(x) for x in d["truth_dates"]]
        i = dates.index(DATE)
        rec = ch6.SpaceTimeRecord.load(CH6_CACHE / f"{site}_ch6_timeseries.npz")
        iy, ix = (int(v) for v in d["truth_cell"])
        zt = np.asarray(d["depth_native"], dtype=np.float64)
        truth = np.asarray(d["truth_native"][i], dtype=np.float64)
        sc = np.asarray(d["sigma_c_native"], dtype=np.float64)
        t0 = rec.time_index(DATE)
        # the candidate dates of build_ch6_selected.py: before the training block, or in the block of the reference date
        train_first = str(np.load(sites.SITES[site]["pool_train"], allow_pickle=False)["dates"][0])
        t_all = np.arange(rec.times.size)
        t_min, t_max = rec.time_index(attrs["window"]["block_first"]), rec.time_index(attrs["window"]["block_last"])
        allowed = t_all[(t_all < rec.time_index(train_first)) | ((t_all >= t_min) & (t_all <= t_max))]
        cp = time_candidate_pool(rec, t0, (iy, ix), truth, allowed, stream(site, "eval", i, 0),
                                 alpha=float(attrs["alpha"]), n_candidates=int(attrs["n_candidates"]), scale=sc)
        keys = {tuple(int(v) for v in k): j for j, k in enumerate(d["cand_keys"])}
        sel_rows = [keys.get(tuple(int(v) for v in k)) for k in cp.keys]
        in_sel = np.array([r is not None and r in set(d["sel"][i].tolist()) for r in sel_rows])
        if int(in_sel.sum()) != d["sel"].shape[1]:
            raise RuntimeError(f"{site}: the re-drawn pool holds {int(in_sel.sum())} of the {d['sel'].shape[1]} selected members")
        out[f"{site}_pool_dev"] = (cp.profiles.astype(np.float32).astype(np.float64) - truth[None, :])
        out[f"{site}_sel_dev"] = d["cand_native"][d["sel"][i]].astype(np.float64) - truth[None, :]
        out[f"{site}_depth_native"] = zt
        out[f"{site}_sigma_c"] = sc
        out[f"{site}_truth_index"] = np.array(i)
        print(f"{site}: pool {cp.n_filtered} candidates after the pre-filter (raw {cp.n_raw}), selected {d['sel'].shape[1]}")
    POOL_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(POOL_NPZ, **out)
    print("wrote", POOL_NPZ)
    return 0


def dev_on_grid(z_sim: np.ndarray, z_nat: np.ndarray, dev: np.ndarray) -> np.ndarray:
    """A native-level deviation on the simulator grid through its defined levels (held below), as the environment."""
    ok = np.isfinite(dev)
    return np.interp(z_sim, z_nat[ok], dev[ok])


def typical_member(sel_dev: np.ndarray, sc: np.ndarray) -> int:
    """The member whose rms(u) is the median of its set (lower median for an even K)."""
    r = np.sqrt(np.nanmean((sel_dev / sc[None, :]) ** 2, axis=1))
    return int(np.argsort(r)[(r.size - 1) // 2])


def compute() -> int:
    sys.path.insert(0, str(PROGV2 / "src"))
    sys.path.insert(0, str(PROGV2 / "experiments" / "paper_c"))
    sys.path.insert(0, str(PROGV2 / "experiments" / "paper_b" / "configs"))
    import gymnasium as gym

    import marlin  # noqa: F401
    import sites
    from build_v32_configs import cached_pe
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import PLATFORM_SHALLOW_FRACTION, SOURCE_SHALLOW_FRACTION
    from pl_calibration_rd import edge_point

    if not str(Path(marlin.__file__).resolve()).startswith(str(PROGV2)):
        raise RuntimeError(f"marlin imported from {marlin.__file__}, not the prog-v2 worktree")
    from marlin.acoustics.cached import CachedPropagation

    P = np.load(POOL_NPZ)
    site = "atl3"
    ocean_cfg = sites.ocean_block(site, 1.0, pool="pool_eval", range_dependent=True, observed="true", real_seabed=True)
    ocean_cfg["ssp_mismatch"]["field_3d_cache"] = FIELD3D.format(site=site)
    cfg = load_config(str(PROGV2 / "experiments" / "paper_b" / ENV_CONFIG), overrides=cached_pe(ocean_cfg, mode="full", freq_hz=FREQ_HZ))
    env = gym.make("Marlin-v3", config=cfg, render_mode=None)
    inner = env.unwrapped
    if cfg.propagation.mode != "full" or type(inner.propagation).__name__ != "PyRAMModel":
        raise RuntimeError("not the Range-dependent PyRAM setting")
    ocean = inner.ocean
    if getattr(ocean, "_field3d", None) is None:
        raise RuntimeError("the ocean holds no 3-D field")
    blk = np.load(sites.SITES[site]["pool_eval"])
    k = [str(x)[:10] for x in blk["dates"]].index(DATE)
    z_sim = np.asarray(ocean.z_vals, dtype=np.float64)
    if not np.allclose(z_sim, blk["depths"]):
        raise RuntimeError("the ocean's depth grid is not the pool's")
    c_true = np.asarray(blk["profiles"][k], dtype=np.float64)
    sel_dev, sc, z_nat = P[f"{site}_sel_dev"], P[f"{site}_sigma_c"], P[f"{site}_depth_native"]
    m = typical_member(sel_dev, sc)
    dc = dev_on_grid(z_sim, z_nat, sel_dev[m])
    c_obs = c_true + dc
    field = np.asarray(ocean._field3d.field(DATE), dtype=np.float64)  # (Nx, Ny, Nz), the water of the date
    X, Y = float(ocean.x_size), float(ocean.y_size)
    sx, sy = 0.05 * X, 0.05 * Y
    sz = float(inner._random_start_depth(sx, sy, cfg.source.random_depth_m, SOURCE_SHALLOW_FRACTION))
    theta = math.atan2((Y - EDGE_MARGIN_M) - sy, (X - EDGE_MARGIN_M) - sx)
    ex, ey, length = edge_point(sx, sy, theta, X, Y, EDGE_MARGIN_M)
    inner.source.reset(np.array([sx, sy, sz]))
    px, py = sx + length * math.cos(theta), sy + length * math.sin(theta)
    pz = float(inner._random_start_depth(px, py, cfg.platform.random_depth_m, PLATFORM_SHALLOW_FRACTION))
    inner.platform.reset(np.array([px, py, pz]))
    # the images are solved on a finer grid than training (1.5625 m and 25 m at 15 Hz against 12.5 m and 200 m), for the
    # picture only
    inner.propagation.dz_coeff, inner.propagation.dr_coeff = FIELD_DZ_COEFF, FIELD_DR_COEFF
    reduce = CachedPropagation(inner.propagation, ocean, slice_resolution_m=cfg.propagation.slice_resolution_m)
    out = {"z_sim": z_sim, "c_true": c_true, "c_obs": c_obs, "member": np.array(m), "source_depth_m": np.array(sz),
           # the 3-D field is anchored so that its domain mean is the pool profile of the date
           "field_mean_minus_c_true_max": np.array(float(np.abs(field.mean(axis=(0, 1)) - c_true).max())),
           "field_minus_mean_rms": np.array(float(np.sqrt(np.mean((field - field.mean(axis=(0, 1))) ** 2))))}

    def solve(name: str, reduced: bool) -> None:
        ocean._build_interpolators()  # the calls MismatchOcean.resample_ssp makes after a draw
        ocean.bump_field_version()
        t0 = time.time()
        sl = ocean.get_slice(inner.source.xy, inner.platform.xy, resolution=cfg.propagation.slice_resolution_m,
                             source_depth=inner.source.depth, receiver_depth=inner.platform.depth)
        if reduced:
            sl = reduce._range_independent_slice(sl)
        out[f"{name[:2]}_section_h_m"] = np.asarray(sl.bathymetry, float)
        out[f"{name[:2]}_section_r_m"] = np.asarray(sl.ranges, float)
        res = inner.propagation.run(sl, inner.source.frequency, inner.source.depth, inner.platform.depth)
        if res.model_name != "pyram":
            raise RuntimeError(f"field solve returned {res.model_name!r}")
        out[f"pl_{name}"] = np.asarray(res.pl_grid, dtype=np.float64)
        out[f"{name[:2]}_ranges_m"], out[f"{name[:2]}_depths_m"] = np.asarray(res.ranges, float), np.asarray(res.depths, float)
        print(f"{name}: field {out[f'pl_{name}'].shape} in {time.time() - t0:.1f} s")

    for name, prof in (("ri_true", c_true), ("ri_obs", c_obs)):
        ocean._set_range_independent_field(prof)
        solve(name, reduced=True)
    for name, add in (("rd_true", 0.0), ("rd_obs", dc[None, None, :])):
        ocean.sound_speeds = field + add
        ocean._range_independent_profile = None
        solve(name, reduced=False)
    out["pl_star_db"] = np.array(float(cfg.source.source_level_db) - float(cfg.noise.level_db) - float(cfg.platform.sensor.threshold_db))
    np.savez_compressed(FIELDS_NPZ, **out)
    print("wrote", FIELDS_NPZ)
    return 0


def pooled_u(site: str) -> np.ndarray:
    d = np.load(selected_file(site), allow_pickle=False)
    sc = np.asarray(d["sigma_c_native"], dtype=np.float64)
    u = (d["cand_native"][d["sel"]].astype(np.float64) - d["truth_native"].astype(np.float64)[:, None, :]) / sc[None, None, :]
    return u[np.isfinite(u)]


def plot(name: str = "pcv4_ssp_sampling") -> int:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import style
    from style import CLASS_COLORS, CLASS_LABEL, INK, MUTED, TEXT_WIDTH_IN, apply_style, save, save_panels

    apply_style()
    P, F = np.load(POOL_NPZ), np.load(FIELDS_NPZ)
    W = TEXT_WIDTH_IN
    # Layout (in). Rows from the bottom: the horizontal colour bar of (d, e), (d, e) on one shared depth axis (labelled
    # on (d) only), the legend of (a, b), then (a-c) in three columns.
    x0, gap3 = 0.50, 0.12
    w3 = (W - x0 - 2 * gap3 - 0.05) / 3
    xcol = [x0 + k * (w3 + gap3) for k in range(3)]
    w2 = (W - x0 - gap3 - 0.05) / 2
    xcol2 = [x0, x0 + w2 + gap3]
    cb_y, cb_h = 0.23, 0.07
    bot_y, bot_h = 0.74, 1.55
    leg_top = bot_y + bot_h + 0.39
    top_y, top_h, top_w = leg_top + 0.40, 1.40, 1.74
    H = top_y + top_h + 0.19
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    nums = {"date": DATE, "sites": {}}
    rng = np.random.default_rng(MEMBER_SEED)
    panels = []  # (key, artists) of each subfigure and strip, for save_panels
    for k, (site, sname, cls) in enumerate(SITES2):
        ax = fig.add_axes(rect(xcol[k], top_y, top_w, top_h))
        panels.append(("ab"[k], [ax]))
        z_nat, sc = P[f"{site}_depth_native"], P[f"{site}_sigma_c"]
        pool_dev, sel_dev = P[f"{site}_pool_dev"], P[f"{site}_sel_dev"]
        # c_true on the native levels of the truth cell: the environment adds the deviation to the pool profile, so the
        # panel shows c_true from the pool (sim grid) and every estimate as c_true + deviation on that grid
        pool = np.load(sys.modules["sites"].SITES[site]["pool_eval"])
        blk_dates = [str(x)[:10] for x in pool["dates"]]
        z_sim = np.asarray(pool["depths"], dtype=np.float64)
        c_true = np.asarray(pool["profiles"][blk_dates.index(DATE)], dtype=np.float64)
        # full depth: to the deepest seabed of the site's box. ATL3 on a two-part depth axis, the upper 1000 m on the
        # upper 62 % of the panel, the rest compressed below a marked break
        bathy = np.load(BATHY_NPZ)[f"{site}_depth"]
        bed_min, zmax = float(np.nanmin(bathy)), float(np.nanmax(bathy))
        m = z_sim <= z_sim[np.searchsorted(z_sim, zmax)]
        devs = np.array([dev_on_grid(z_sim, z_nat, dv) for dv in pool_dev])
        lo, hi = np.percentile(c_true[None, :] + devs, [5, 95], axis=0)
        # the two-part axis is drawn by mapping depth to a panel coordinate q (a function scale mis-drew the inverted axis)
        if cls == "deep":
            zb, frac = 1000.0, 0.62
            q = lambda z: np.where(np.asarray(z) <= zb, frac * np.asarray(z) / zb, frac + (1 - frac) * (np.asarray(z) - zb) / (zmax - zb))
            zt = [0, 250, 500, 750, 1000, 3000, 5000]
        else:
            q = lambda z: np.asarray(z, dtype=float)
            zt = None
        ax.fill_betweenx(q(z_sim[m]), lo[m], hi[m], color="0.82", lw=0, zorder=1)
        # every selected estimate, so that the selected set is seen against the candidates it was drawn from
        sel_c = c_true[None, :] + np.array([dev_on_grid(z_sim, z_nat, dv) for dv in sel_dev])
        for row in sel_c:
            ax.plot(row[m], q(z_sim[m]), color=CLASS_COLORS[cls], lw=0.35, alpha=0.22, zorder=2)
        ax.plot(c_true[m], q(z_sim[m]), color=INK, lw=1.4, zorder=4)
        ax.axhspan(float(q(bed_min)), float(q(zmax)), color=SEABED, lw=0, zorder=0)
        if zt:
            ax.set_yticks([float(q(z)) for z in zt], [str(z) for z in zt])
            ax.axhline(float(q(zb)), color=MUTED, lw=0.6, ls=(0, (4, 3)), zorder=3)
        ax.set_ylim(float(q(zmax)), 0)
        ax.set_xlabel("Sound speed ($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
        ax.set_ylabel("Depth (m)")
        # no title in the image (figure audit, 11 Nov 2026): the sub-caption names the site, the caption the date
        cmin, cmax = float(min(lo[m].min(), sel_c[:, m].min())), float(max(hi[m].max(), sel_c[:, m].max()))
        ax.set_xlim(math.floor(cmin - 1), math.ceil(cmax + 1))
        outside = (sel_c < lo[None, :]) | (sel_c > hi[None, :])
        mn = z_sim <= float(z_nat[-1])
        nums["sites"][site] = {"pool_n": int(pool_dev.shape[0]), "selected_n": int(sel_dev.shape[0]),
                               "z_shown_max_m": zmax, "seabed_min_m": bed_min, "deepest_native_level_m": float(z_nat[-1]),
                               "selected_outside_candidate_5_95_share": float(outside[:, mn].mean()),
                               "pool_rms_u": float(np.sqrt(np.nanmean((pool_dev / sc[None, :]) ** 2))),
                               "selected_rms_u": float(np.sqrt(np.nanmean((sel_dev / sc[None, :]) ** 2)))}
    handles = [Line2D([], [], color=INK, lw=1.4, label="True profile"),
               # the estimates are drawn in the regime colour of each site (blue at ATL3, orange in the Celtic Sea), so
               # the shared entry shows both colours (figure audit, 11 Nov 2026; it was one grey line)
               tuple(Line2D([], [], color=CLASS_COLORS[cls], lw=1.0) for _, _, cls in SITES2),
               Patch(facecolor="0.82", edgecolor="none", label="Candidates, 5$-$95 %"),
               Patch(facecolor=SEABED, edgecolor="none", label="Seabed")]
    labels = ["True profile", "200 selected estimates", "Candidates, 5$-$95 %", "Seabed"]

    class StackedLines(HandlerBase):
        """A legend handle of several lines, one above the other over the full handle length."""

        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            n, arts = len(orig_handle), []
            for i, h in enumerate(orig_handle):
                y = -ydescent + height * (0.5 + 0.44 * ((n - 1) / 2 - i))
                arts.append(Line2D([-xdescent, -xdescent + width], [y, y], color=h.get_color(), lw=h.get_linewidth(),
                                   transform=trans))
            return arts

    leg_ab = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(x0 / W, leg_top / H), ncol=4, frameon=False,
                        handlelength=1.4, columnspacing=1.2, borderaxespad=0.0, borderpad=0.0,
                        handler_map={tuple: StackedLines()})

    # (c) the standardised mismatch by regime against N(0, 1)
    axh = fig.add_axes(rect(xcol[2], top_y, w3, top_h))
    edges = np.linspace(-4, 4, 41)
    x = np.linspace(-4, 4, 401)
    axh.plot(x, np.exp(-0.5 * x**2) / math.sqrt(2 * math.pi), color=INK, lw=1.2, label="N(0, 1)")
    ls = {"deep": "-", "shelf": "--", "shallow": ":"}
    nums["regimes"] = {}
    for cls, sl in ALL_SITES.items():
        u = np.concatenate([pooled_u(s_) for s_ in sl])
        h, _ = np.histogram(u, bins=edges)
        dens = h / (u.size * np.diff(edges))
        axh.step(edges[:-1], dens, where="post", color=CLASS_COLORS[cls], lw=1.0, ls=ls[cls], label=CLASS_LABEL[cls])
        nums["regimes"][cls] = {"n": int(u.size), "rms_u": float(np.sqrt(np.mean(u**2))), "mean_u": float(u.mean()),
                                "beyond4": float(np.mean(np.abs(u) > 4))}
    axh.set_xlim(-4, 4)
    axh.set_ylim(0, None)
    axh.set_xlabel(r"$u = \Delta c / \sigma_c(z)$", labelpad=1)
    axh.set_ylabel("Density")
    axh.legend(loc="upper right", frameon=False, handlelength=1.6, fontsize=8, borderaxespad=0.1)
    panels += [("c", [axh]), ("legend", [leg_ab])]

    # (d, e) ATL3: the loss change of the typical member in each setting, over the whole water column
    pl_star = float(F["pl_star_db"])
    zmax_de = float(max(F["ri_section_h_m"].max(), F["rd_section_h_m"].max()))
    norm = TwoSlopeNorm(vmin=-10, vcenter=0, vmax=10)
    nums["delta_pl"] = {}
    ax0 = None
    for k, key in enumerate(("ri", "rd")):  # range-independent, range-dependent (named in the sub-captions)
        ax = fig.add_axes(rect(xcol2[k], bot_y, w2, bot_h), sharey=ax0)
        ax0 = ax0 or ax
        panels.append(("de"[k], [ax]))
        rg, zg = F[f"{key}_ranges_m"] / 1e3, F[f"{key}_depths_m"]
        bed = np.interp(rg, F[f"{key}_section_r_m"] / 1e3, F[f"{key}_section_h_m"])
        water = zg[None, :] <= bed[:, None]
        diff = np.where(water, F[f"pl_{key}_obs"] - F[f"pl_{key}_true"], np.nan)
        re = np.concatenate([[rg[0] - 0.5 * (rg[1] - rg[0])], 0.5 * (rg[1:] + rg[:-1]), [rg[-1] + 0.5 * (rg[-1] - rg[-2])]])
        ze = np.concatenate([[0.0], 0.5 * (zg[1:] + zg[:-1]), [zg[-1] + 0.5 * (zg[1] - zg[0])]])
        pcm_d = ax.pcolormesh(re, ze, diff.T, cmap="PRGn_r", norm=norm, shading="flat", rasterized=True)
        ax.fill_between(rg, bed, zmax_de, color=SEABED, lw=0, zorder=3)
        ax.set_ylim(zmax_de, 0)
        ax.set_xlim(0, float(rg[-1]))
        ax.set_xlabel("Range (km)")  # on each of (d, e), which are separate subfigures
        if k == 0:
            ax.set_ylabel("Depth (m)")
        else:
            ax.tick_params(labelleft=False)
        d_w = diff[water]
        nums["delta_pl"][key] = {"median_abs_db": float(np.median(np.abs(d_w))), "share_gt6db": float(np.mean(np.abs(d_w) > 6.0)),
                                 "p95_abs_db": float(np.percentile(np.abs(d_w), 95)),
                                 "seabed_min_m": float(bed.min()), "seabed_max_m": float(bed.max()),
                                 "detectable_true_share": float(np.mean(F[f"pl_{key}_true"][water] <= pl_star)),
                                 "detectable_obs_share": float(np.mean(F[f"pl_{key}_obs"][water] <= pl_star))}
    # the colour bar of (d, e), horizontal under them; a strip of its own in the subfigure layout
    t_d = fig.text(0.0, (cb_y + 0.5 * cb_h) / H, "Loss change (dB)", ha="left", va="center", fontsize=8, color=INK)
    tw = t_d.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    bar_w = 2.50
    xb = x0 + 0.5 * ((W - 0.05 - x0) - (tw + 0.10 + bar_w))
    t_d.set_x(xb / W)
    cb_d = fig.colorbar(pcm_d, cax=fig.add_axes(rect(xb + tw + 0.10, cb_y, bar_w, cb_h)), orientation="horizontal", extend="both")
    cb_d.ax.tick_params(labelsize=7)
    panels += [("cbar_diff", [cb_d.ax, t_d])]
    nums["field_3d"] = {"mean_minus_c_true_max": float(F["field_mean_minus_c_true_max"]),
                        "minus_mean_rms": float(F["field_minus_mean_rms"])}
    nums["member"] = int(F["member"])
    nums["source_depth_m"] = float(F["source_depth_m"])
    nums["pl_star_db"] = pl_star
    save(fig, name, exts=("pdf", "png"))
    save_panels(fig, panels, name)
    (style.OUT / f"{name}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print("wrote", style.OUT / f"{name}_numbers.json")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--compute", action="store_true")
    args = ap.parse_args()
    if args.prep:
        return prep()
    if args.compute:
        return compute()
    sys.path.insert(0, str(PAPER_C))
    import sites  # noqa: F401
    return plot()


if __name__ == "__main__":
    raise SystemExit(main())
