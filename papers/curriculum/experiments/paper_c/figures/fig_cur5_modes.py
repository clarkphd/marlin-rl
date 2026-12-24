"""Water used for propagation against the observed profile, in each mode (Paper C; 11 Nov 2026).

Two exemplar sites, ATL3 (deep) and the Celtic Sea (shelf), reference date 2025-08-24, one transect per site (the
transect of fig_pcv4_ssp_sampling.py: from 5 % of the domain towards the far corner). For each site and each mode two
stacked depth-range sections:

  top     the observed profile c_obs(z) = c_true(z) + dc(z) minus the sound speed used for propagation, m/s (RdBu_r;
          observed minus true, the sign of the loss change)
            range-independent (Stage 4b): the water is c_true(z) at every range over the flat seabed, so the
              difference is dc(z) at every range;
            range-dependent (Stage 4a): the water is the 3-D field of the date along the transect (the slice the
              parabolic-equation solver receives) over the charted seabed, so the difference is dc(z) minus the
              departure of the field from its domain mean.
  bottom  change in 15 Hz propagation loss (PRGn_r), the definition of fig_pcv4_ssp_sampling.py, unchanged:
            range-independent: PL(c_obs at every range, flat seabed) - PL(c_true at every range, flat seabed);
            range-dependent:   PL(field + dc at every column, charted seabed) - PL(field, charted seabed).

dc is the same in all four sections of a site: the member of the 200 time-only selected estimates of the date whose
rms(u) is the median of the set (fig_pcv4_ssp_sampling.typical_member), from output/pcv4_ssp_sampling_pool.npz.

Steps:
  --compute SITE   the parabolic-equation fields of one site with the prog-v2 environment (PYTHONPATH = the prog-v2
                   worktree's src), by the code of fig_pcv4_ssp_sampling.compute, plus the sound speed slice along
                   the transect and a fifth field kept for an alternative definition that is NOT drawn by default
                   (c_obs at every range over the charted seabed) -> output/cur5_modes_fields_<site>.npz
  (default)        the figure -> figures/generated/cur5_modes_<panel>.{pdf,png}

Every site-and-mode pair of stacked sections is its own file (LaTeX subfigure); so is the slim profile panel of each
site (<site>_spread: the minimum-to-maximum band over range of the range-dependent top section about its range mean,
and a line at zero for the range-independent case). The colour bars are separate strips: one speed bar for all
sections, one loss bar per site (10 dB at ATL3; in the Celtic Sea the 99th percentile of the absolute change over both
modes, rounded up to a whole decibel).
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
sys.path.insert(0, str(HERE))
import fig_pcv4_ssp_sampling as old  # noqa: E402  (constants and helper functions only; nothing of it is run)

PAPER_C = HERE.parent
OUT_NPZ = str(PAPER_C / "output" / "cur5_modes_fields_{site}.npz")
DATE = old.DATE
SITES2 = old.SITES2
SEABED = "#33291F"
NAME = "cur5_modes"


def compute(site: str, alt: bool = True, field_estimate: bool = False, out_path: str | None = None) -> int:
    """The fields of one site: fig_pcv4_ssp_sampling.compute with the site as a parameter, and the slice saved."""
    PROGV2 = old.PROGV2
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

    P = None if field_estimate else np.load(old.POOL_NPZ)
    ocean_cfg = sites.ocean_block(site, 1.0, pool="pool_eval", range_dependent=True, observed="true", real_seabed=True)
    ocean_cfg["ssp_mismatch"]["field_3d_cache"] = old.FIELD3D.format(site=site)
    cfg = load_config(str(PROGV2 / "experiments" / "paper_b" / old.ENV_CONFIG),
                      overrides=cached_pe(ocean_cfg, mode="full", freq_hz=old.FREQ_HZ))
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
    field = np.asarray(ocean._field3d.field(DATE), dtype=np.float64)
    est = None
    if field_estimate:
        # 13 Nov 2026: the estimate is a whole reanalysis field. Of the 200 selected fields of the date (held-out
        # block) the one whose root-mean-square standardised error over the domain is the median of the set. The
        # range-independent pair is the domain-mean profile of the water and of that estimate.
        from marlin.ocean.mismatch import VolumeEstimateSet

        stem = PROGV2 / "experiments" / "paper_c" / "cache" / f"{site}_ch6_volume_eval_my"
        v = VolumeEstimateSet(stem.with_suffix(".npz"), stem.with_suffix(".npy"), ocean._field3d, ocean)
        d = np.load(stem.with_suffix(".npz"), allow_pickle=False)
        i = v.truth_dates.index(DATE)
        if abs(float(v.rms_u[i]) - 1.0) > 0.03:
            raise RuntimeError(f"{site}: the set of {DATE} is outside the 3 % margin (rms u {v.rms_u[i]:.3f})")
        dn = np.asarray(d["depth_native"], float)
        zs = z_sim <= dn[np.flatnonzero(np.asarray(d["water_mask"]).any(axis=(0, 1))).max()]
        sig = np.interp(z_sim, dn, np.asarray(d["sigma_c_native"], float))
        r = np.array([np.sqrt(np.mean(((v.field(int(j)) - field)[..., zs] / sig[zs]) ** 2)) for j in v.sel[i]])
        m = int(np.argsort(r)[r.size // 2])
        est = np.asarray(v.field(int(v.sel[i, m])), dtype=np.float64)
        c_obs = est.mean(axis=(0, 1))
        dc = c_obs - c_true
        print(f"{site}: member {m} of {r.size}, estimate date {v.used_dates[int(v.sel[i, m])]}, rms u {r[m]:.3f} "
              f"(set {r.min():.2f} to {r.max():.2f}), set rms u {v.rms_u[i]:.3f}", flush=True)
    else:
        sel_dev, sc, z_nat = P[f"{site}_sel_dev"], P[f"{site}_sigma_c"], P[f"{site}_depth_native"]
        m = old.typical_member(sel_dev, sc)
        dc = old.dev_on_grid(z_sim, z_nat, sel_dev[m])
        c_obs = c_true + dc
    X, Y = float(ocean.x_size), float(ocean.y_size)
    sx, sy = 0.05 * X, 0.05 * Y
    sz = float(inner._random_start_depth(sx, sy, cfg.source.random_depth_m, SOURCE_SHALLOW_FRACTION))
    theta = math.atan2((Y - old.EDGE_MARGIN_M) - sy, (X - old.EDGE_MARGIN_M) - sx)
    ex, ey, length = edge_point(sx, sy, theta, X, Y, old.EDGE_MARGIN_M)
    inner.source.reset(np.array([sx, sy, sz]))
    px, py = sx + length * math.cos(theta), sy + length * math.sin(theta)
    pz = float(inner._random_start_depth(px, py, cfg.platform.random_depth_m, PLATFORM_SHALLOW_FRACTION))
    inner.platform.reset(np.array([px, py, pz]))
    inner.propagation.dz_coeff, inner.propagation.dr_coeff = old.FIELD_DZ_COEFF, old.FIELD_DR_COEFF
    reduce = CachedPropagation(inner.propagation, ocean, slice_resolution_m=cfg.propagation.slice_resolution_m)
    out = {"z_sim": z_sim, "c_true": c_true, "c_obs": c_obs, "dc": dc, "member": np.array(m), "source_depth_m": np.array(sz),
           "source_xy_m": np.array([sx, sy]), "end_xy_m": np.array([px, py]), "domain_m": np.array([X, Y]),
           "field_mean_minus_c_true_max": np.array(float(np.abs(field.mean(axis=(0, 1)) - c_true).max())),
           "field_minus_mean_rms": np.array(float(np.sqrt(np.mean((field - field.mean(axis=(0, 1))) ** 2))))}
    if est is not None:
        out["estimate"] = np.array("field")
        out["estimate_date"] = np.array(v.used_dates[int(v.sel[i, m])])
        out["member_rms_u"], out["set_rms_u"] = np.array(float(r[m])), np.array(float(v.rms_u[i]))
        out["set_member_rms_u"] = r

    def solve(name: str, reduced: bool) -> None:
        ocean._build_interpolators()
        ocean.bump_field_version()
        t0 = time.time()
        sl = ocean.get_slice(inner.source.xy, inner.platform.xy, resolution=cfg.propagation.slice_resolution_m,
                             source_depth=inner.source.depth, receiver_depth=inner.platform.depth)
        if reduced:
            sl = reduce._range_independent_slice(sl)
        out[f"{name}_section_h_m"] = np.asarray(sl.bathymetry, float)
        out[f"{name}_section_r_m"] = np.asarray(sl.ranges, float)
        out[f"{name}_section_c"] = np.asarray(sl.sound_speeds, np.float32)  # the water the solver receives, (range, depth)
        out[f"{name}_section_z_m"] = np.asarray(sl.depths, float)
        res = inner.propagation.run(sl, inner.source.frequency, inner.source.depth, inner.platform.depth)
        if res.model_name != "pyram":
            raise RuntimeError(f"field solve returned {res.model_name!r}")
        out[f"pl_{name}"] = np.asarray(res.pl_grid, dtype=np.float32)
        out[f"{name}_ranges_m"], out[f"{name}_depths_m"] = np.asarray(res.ranges, float), np.asarray(res.depths, float)
        print(f"{site} {name}: field {out[f'pl_{name}'].shape} in {time.time() - t0:.1f} s", flush=True)

    for name, prof in (("ri_true", c_true), ("ri_obs", c_obs)):
        ocean._set_range_independent_field(prof)
        solve(name, reduced=True)
    for name, add in (("rd_true", 0.0), ("rd_obs", dc[None, None, :])):
        ocean.sound_speeds = est if (est is not None and name == "rd_obs") else field + add
        ocean._range_independent_profile = None
        solve(name, reduced=False)
    if alt:
        # not drawn by default: the observed profile at every range over the charted seabed (the field a 1-D profile implies)
        ocean._set_range_independent_field(c_obs)
        ocean._range_independent_profile = None
        solve("rd_obs1d", reduced=False)
    out["pl_star_db"] = np.array(float(cfg.source.source_level_db) - float(cfg.noise.level_db) - float(cfg.platform.sensor.threshold_db))
    path = OUT_NPZ.format(site=site) if out_path is None else out_path
    np.savez_compressed(path + ".tmp.npz", **out)
    Path(path + ".tmp.npz").replace(path)
    print("wrote", path)
    return 0


def edges(v: np.ndarray) -> np.ndarray:
    return np.concatenate([[v[0] - 0.5 * (v[1] - v[0])], 0.5 * (v[1:] + v[:-1]), [v[-1] + 0.5 * (v[-1] - v[-2])]])


def plot(name: str = NAME, out_dir: str | None = None, rd_def: str = "added", shared_speed: bool = True) -> int:
    import matplotlib.pyplot as plt

    import style
    from style import CLASS_COLORS, INK, TEXT_WIDTH_IN, apply_style, save, save_panels

    if out_dir:
        style.OUT = Path(out_dir)
    apply_style()
    W = TEXT_WIDTH_IN
    F = {s: np.load(OUT_NPZ.format(site=s)) for s, _, _ in SITES2}
    # layout (in), rows from the top: per site a speed section over a loss section in two columns (the two modes) and a
    # slim profile panel (the lateral departure); under each site row a strip with the loss colour bar of the site
    # (limits differ between the sites); the speed colour bar is shared and sits in the last strip
    x0, gap, sp_margin, sp_w, right = 0.50, 0.12, 0.52, 1.00, 0.08
    w = (W - x0 - gap - sp_margin - sp_w - right) / 2
    xcol = [x0, x0 + w + gap]
    x_sp = xcol[1] + w + sp_margin
    sec_h, vgap, xlab_h, strip_h, top, row_gap = 1.02, 0.07, 0.34, 0.36, 0.06, 0.14
    site_h = 2 * sec_h + vgap + xlab_h
    H = top + 2 * (site_h + strip_h) + row_gap
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, ww, h):
        return [x / W, y / H, ww / W, h / H]

    panels, nums = [], {"date": DATE, "rd_loss_definition": rd_def, "top_section": "c_obs(z) minus water", "sites": {}}

    def top_section(f, key):
        """c_obs(z) minus the water the solver receives, on the slice grid; the seabed; the water mask."""
        zs, bed = f[f"{key}_true_section_z_m"], f[f"{key}_true_section_h_m"]
        d = np.interp(zs, f["z_sim"], f["c_obs"])[None, :] - f[f"{key}_true_section_c"].astype(float)
        return d, zs, f[f"{key}_true_section_r_m"] / 1e3, bed, zs[None, :] <= bed[:, None]

    def loss_change(f, key):
        obs = {"added": f"pl_{key}_obs", "profile": "pl_rd_obs1d" if key == "rd" else "pl_ri_obs"}[rd_def]
        rg, zg = f[f"{key}_true_ranges_m"] / 1e3, f[f"{key}_true_depths_m"]
        bed = np.interp(rg, f[f"{key}_true_section_r_m"] / 1e3, f[f"{key}_true_section_h_m"])
        return f[obs].astype(float) - f[f"pl_{key}_true"].astype(float), rg, zg, bed, zg[None, :] <= bed[:, None]

    # speed limit: the 99th percentile of |c_obs - water| in the water of the range-dependent section (the rule of
    # fig_cur5_water_estimate.py), the larger of the two sites, rounded up to 0.5 m/s
    vm = {}
    for s, _, _ in SITES2:
        d, _, _, _, wet = top_section(F[s], "rd")
        vm[s] = float(np.nanpercentile(np.abs(d[wet]), 99))
    if shared_speed:
        vm = {s: max(vm.values()) for s in vm}
    vm = {s: float(np.ceil(v * 2) / 2) for s, v in vm.items()}
    # loss limit of a site: 10 dB at ATL3 (as fig_pcv4_ssp_sampling.py); in the Celtic Sea the 99th percentile of the
    # absolute change in the water of both modes, rounded up to a whole decibel
    lm = {}
    for s, _, _ in SITES2:
        a = np.concatenate([np.abs(loss_change(F[s], k)[0][loss_change(F[s], k)[4]]) for k in ("ri", "rd")])
        nums["sites"][s] = {"loss_abs_p99_both_modes_db": float(np.percentile(a, 99))}
        lm[s] = 10.0 if s == "atl3" else float(np.ceil(np.percentile(a, 99)))

    def bar(pcm, label, x_right, yb, key, bar_w=1.45):
        """A horizontal colour bar with its label to the left, right-aligned at x_right; a strip of its own."""
        t = fig.text(0.0, (yb + strip_h - 0.115) / H, label, ha="left", va="center", fontsize=8, color=INK)
        tw = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
        t.set_x((x_right - bar_w - 0.08 - tw) / W)
        cax = fig.add_axes(rect(x_right - bar_w, yb + strip_h - 0.15, bar_w, 0.07))
        cb = fig.colorbar(pcm, cax=cax, orientation="horizontal", extend="both")
        cb.ax.tick_params(labelsize=7, pad=1.5)
        cb.outline.set_visible(False)
        panels.append((key, [cax, t]))

    y = H - top
    pcm_c = None
    for si, (s, sname, cls) in enumerate(SITES2):
        f = F[s]
        z_sim = f["z_sim"]
        zmax = float(max(f["ri_true_section_h_m"].max(), f["rd_true_section_h_m"].max()))
        y_top, y_bot = y - sec_h, y - 2 * sec_h - vgap
        nums["sites"][s].update({"member": int(f["member"]), "source_depth_m": float(f["source_depth_m"]),
                                 "speed_limit_m_s": vm[s], "loss_limit_db": lm[s],
                                 # Delta c on the simulator levels down to the deepest seabed of the transect
                                 "dc_rms_m_s": float(np.sqrt(np.mean(f["dc"][z_sim <= zmax] ** 2))),
                                 "dc_max_abs_m_s": float(np.abs(f["dc"][z_sim <= zmax]).max())})
        ax0, pcm_pl = None, None
        for k, key in enumerate(("ri", "rd")):
            axc = fig.add_axes(rect(xcol[k], y_top, w, sec_h), sharey=ax0)
            axp = fig.add_axes(rect(xcol[k], y_bot, w, sec_h), sharex=axc, sharey=axc)
            ax0 = ax0 or axc
            # top: the observed profile minus the water the solver receives, drawn on a fine grid, linear between the
            # levels (as fig_cur5_water_estimate.py); the data are unchanged
            dcw, zs, r, bed_s, wet = top_section(f, key)
            zf, rf = np.linspace(0.0, zmax, 400), np.linspace(r[0], r[-1], 800)
            fine = np.stack([np.interp(rf, r, dcw[:, j]) for j in range(zs.size)], axis=1)
            fine = np.stack([np.interp(zf, zs, row) for row in fine])
            pcm_c = axc.imshow(fine.T, cmap="RdBu_r", vmin=-vm[s], vmax=vm[s], extent=(r[0], r[-1], zmax, 0.0),
                               aspect="auto", interpolation="bilinear", rasterized=True)
            axc.fill_between(r, bed_s, zmax * 1.05, color=SEABED, lw=0, zorder=3)
            # bottom: the loss change on the solver grid (uniform in range and depth), averaged to the pixels (a Hanning
            # filter on the data), not subsampled; cells below the seabed are covered by the silhouette
            diff, rg, zg, bed, water = loss_change(f, key)
            dr, dz = rg[1] - rg[0], zg[1] - zg[0]
            assert np.allclose(np.diff(rg), dr) and np.allclose(np.diff(zg), dz)
            pcm_pl = axp.imshow(diff.T, cmap="PRGn_r", vmin=-lm[s], vmax=lm[s], aspect="auto", rasterized=True,
                                extent=(rg[0] - dr / 2, rg[-1] + dr / 2, zg[-1] + dz / 2, zg[0] - dz / 2),
                                interpolation="hanning", interpolation_stage="data")
            axp.fill_between(rg, bed, zmax * 1.05, color=SEABED, lw=0, zorder=3)
            axc.set_ylim(zmax, 0)
            axc.set_xlim(0, float(rg[-1]))
            axc.tick_params(labelbottom=False)
            axp.set_xlabel("Range (km)", labelpad=1)
            for ax in (axc, axp):
                ax.grid(False)
                if k == 0:
                    ax.set_ylabel("Depth (m)")
                else:
                    ax.tick_params(labelleft=False)
            panels.append((f"{s}_{key}", [axc, axp]))
            d_w = diff[water]
            # the lateral part: the top section about its mean over range, at each depth, in the water
            lat = np.where(wet, dcw, np.nan)
            lat = lat - np.nanmean(lat, axis=0)[None, :]
            nums["sites"][s][key] = {
                "loss_median_abs_db": float(np.median(np.abs(d_w))), "loss_p95_abs_db": float(np.percentile(np.abs(d_w), 95)),
                "loss_p99_abs_db": float(np.percentile(np.abs(d_w), 99)), "loss_share_gt6db": float(np.mean(np.abs(d_w) > 6.0)),
                "obs_minus_water_min_m_s": float(dcw[wet].min()), "obs_minus_water_max_m_s": float(dcw[wet].max()),
                "lateral_departure_rms_m_s": float(np.sqrt(np.nanmean(lat ** 2))),
                "lateral_departure_max_abs_m_s": float(np.nanmax(np.abs(lat))),
                "seabed_min_m": float(bed_s.min()), "seabed_max_m": float(bed_s.max())}
            if key == "rd":
                lat_rd, zs_rd = lat, zs
        # the slim profile panel: the spread over range of the range-dependent top section about its range mean
        axs = fig.add_axes(rect(x_sp, y_bot, sp_w, 2 * sec_h + vgap))
        ok = np.isfinite(lat_rd).any(axis=0) & (zs_rd <= zmax)
        lo, hi = np.nanmin(lat_rd[:, ok], axis=0), np.nanmax(lat_rd[:, ok], axis=0)
        col = CLASS_COLORS[cls]
        axs.fill_betweenx(zs_rd[ok], lo, hi, color=col, alpha=0.45, lw=0)
        axs.plot(lo, zs_rd[ok], color=col, lw=0.8)
        axs.plot(hi, zs_rd[ok], color=col, lw=0.8)
        axs.axvline(0.0, color=INK, lw=1.2)  # the range-independent case: no lateral departure
        xl = float(np.ceil(max(-lo.min(), hi.max())))
        axs.set_xlim(-xl, xl)
        axs.set_ylim(zmax, 0)
        axs.set_xlabel("Lateral departure\n($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
        axs.set_ylabel("Depth (m)", labelpad=2)
        panels.append((f"{s}_spread", [axs]))
        nums["sites"][s]["spread_panel_limit_m_s"] = xl
        y = y_bot - xlab_h - strip_h
        bar(pcm_pl, "Loss change (dB)", xcol[1] + w, y, f"cbar_loss_{s}")
        if si == len(SITES2) - 1:
            bar(pcm_c, r"Observed profile minus water ($\mathrm{m\,s^{-1}}$)", xcol[0] + w, y, "cbar_speed", bar_w=1.0)
        y -= row_gap

    save(fig, name, exts=("pdf", "png"))
    sizes = save_panels(fig, panels, name)
    nums["panels_in"] = {k: [round(v[0], 3), round(v[1], 3)] for k, v in sizes.items()}
    (style.OUT / f"{name}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print(json.dumps(nums))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compute", default=None, metavar="SITE")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--name", default=NAME)
    ap.add_argument("--rd-def", default="added", choices=("added", "profile"),
                    help="range-dependent loss change: 'added' = field + dc against field (the manuscript's); "
                         "'profile' = c_obs at every range over the charted seabed against the field")
    ap.add_argument("--speed-per-site", action="store_true", help="a speed colour scale and bar for each site (default: one for all eight sections)")
    ap.add_argument("--estimate", default="field", choices=("field", "centre"),
                    help="--compute: 'field' = a whole selected reanalysis field of the date (the range-dependent estimate, "
                         "13 Nov 2026); 'centre' = the former centre-column error added at every column")
    ap.add_argument("--npz", default=None, help="--compute: write the fields here instead of output/cur5_modes_fields_<site>.npz")
    a = ap.parse_args()
    if a.compute:
        return compute(a.compute, field_estimate=a.estimate == "field", out_path=a.npz)
    return plot(a.name, a.out_dir, a.rd_def, not a.speed_per_site)


if __name__ == "__main__":
    raise SystemExit(main())
