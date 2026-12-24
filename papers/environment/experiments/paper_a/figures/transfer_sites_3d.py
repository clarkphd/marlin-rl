"""The median Range-independent policy at the nine comparison sites in three
dimensions, as a reference for the transfer table (paper Fig. 12).

One panel per site. Each shows test episode 7000 of the median policy (the seed
whose success on the ATL3 test episodes is the median of the ten) stepped in the
Range-dependent setting of the site, exactly as in the transfer evaluation
(``evaluation.median_policy_sites``: the site's GEBCO seabed and its CMEMS
sound-speed profile of 15 June 2025, the ATL3 task moved to the site, source
and start depths capped in shallow water). Behind the path are the
Range-dependent propagation loss sections through the source to the north,
south, east and west of it, solved with the parabolic equation along the real
seabed at the numerics of the nine-site comparison (depth step of 1/32 of a
wavelength, 80-wavelength absorbing layer) and cut at the seabed. The seabed
of the whole domain is a grey surface under the sections, sampled on a 1 km
grid through the ocean model. The path is red. The six shallow and shelf
panels share one depth axis of 0-150 m; the deep panels read in kilometres.
Tick marks are on every panel, every 10 km; the easting numbers and label are
printed on the bottom row only and the northing and depth numbers and labels
on the right-hand column only. The panel title, "(a) Southern North Sea,
failed, 865 steps", is one line centred below the panel.

Reads the final model and the stored configuration of the median seed of the
training run ``atl3_cached_direct``, ``atl3_strategies/strategies.json`` (to
choose that seed), the global GEBCO grid and the CMEMS profiles of the sites.
Writes one ``<slug>.npz`` per site (rollout, sections, seabed grid),
``transfer_sites_3d.pdf`` and ``.png`` and ``summary.json`` (the numbers
quoted in the caption) in ``transfer_sites_3d/``.

Three stages; the first is heavy (every step of each rollout is one
parabolic-equation solution, and four sections are solved per site), the
other two take seconds to minutes:

    python -m experiments.paper_a run fig-transfer-sites-3d --sites north_sea yellow_sea   # roll out and solve, one npz per site
    python -m experiments.paper_a run fig-transfer-sites-3d --bathy                         # add the 1 km seabed grid to every site npz (no solve)
    python -m experiments.paper_a run fig-transfer-sites-3d --draw                          # assemble the 3 x 3 figure from the npz files
"""

from __future__ import annotations

import argparse
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .. import paths
from ..evaluation.median_policy_sites import median_policy_seed
from ..runs import MAX_STEPS, RESULTS, STAGE, stored_env_config
from ..sites import SITES, seabed_range, site_cfg
from ..style import (
    EASTING_LABEL,
    MARKER_SOURCE_PLOT,
    MARKER_START_PLOT,
    NORTHING_LABEL,
    PATH_RED,
    PL_CMAP,
    PL_LABEL,
    PL_VMAX,
    PL_VMIN,
    TEXT_WIDTH_IN,
    apply_style,
    save_panel,
)

GROUP = "transfer_sites_3d"
OUT = paths.OUTPUT / GROUP
EPISODE_SEED = 7000
FREQ_HZ = 15.0
SLICE_RES_M = 100.0
LYRW, DZ = (
    80,
    1.0 / 32.0,
)  # absorbing layer (wavelengths) and depth step (wavelengths) of the sections
ELEV, AZIM = 30.0, -62.0
PLANE_ALPHA = 0.62
R_GAP_KM = 1.0
XY_STEP_KM = 0.5
Z_ROWS = 90  # rows drawn per section
BATHY_STEP_M = 1000.0  # seabed sampled on this grid for the grey surface
SHELF_ZMAX_M = 150.0  # one depth axis for the six shallow and shelf panels
SEABED_ALPHA = 0.5  # apparent transparency of the seabed against white
SEABED_GREY = (0.20, 0.60)  # Greys colour-map positions of the shallowest and deepest seabed
# Layout, in inches. Matplotlib draws a 3D axes in the largest square that fits
# its box, so each panel is a PANEL_IN square placed by its centre; the squares
# overlap their neighbours because the 3D content sits well inside the square,
# and the panes are unfilled so nothing hides a neighbour.
# Measured in this view: the section tops are 0.60 in above the row centre,
# the front corner of the box 0.75 in below it and the lowest point of the
# right-hand column's northing label 0.32 in below the corner.
FIG_H_IN = 5.82  # figure height (the width is TEXT_WIDTH_IN)
ZOOM = 1.0  # scale of the 3D content within its square
PANEL_IN = 2.0  # side of the square each panel is drawn in
COL_X_IN = (
    1.085,
    3.185,
    5.285,
)  # column centres: the right column's depth label and the colour bar fit to the right
ROW_Y_IN = (
    5.08,
    3.18,
    1.28,
)  # row centres: a 1.90 in pitch keeps each title clear of the section tops of the row below
CBAR_IN = (6.60, 3.18, 0.08, 1.5)  # colour bar: left edge, vertical centre, width, height
# The separate panels (site_<slug>.pdf): each panel is the same PANEL_IN square,
# centred SEP_CX_IN from the left and SEP_CY_IN from the bottom of its own
# file. The right-hand column is wider, for its depth and northing labels;
# the three widths add up to less than the text width. SEP_CBAR_IN is the
# size of the horizontal colour bar file.
SEP_W_IN = (2.10, 2.10, 2.42)
SEP_CX_IN, SEP_CY_IN, SEP_H_IN = 1.05, 1.15, 1.93
SEP_CBAR_IN = (3.2, 0.55)
# The title is one line centred below the panel: its top this many points
# below the front corner of the box, clear of the northing label of the
# right-hand column and of the easting label of the bottom row.
TITLE_PAD_PT = 28.0
X_LABELPAD, Z_LABELPAD, TICK_PAD = -6, -9, -3
XY_TICKS_KM = [0, 10, 20, 30, 40]
# The northing label is longer than the projected northing edge, so it is placed
# by _label_along_edge: this far along the edge from its "0" end and this many
# points outside it, clear of the tick numbers at both ends.
Y_LABEL_FRAC, Y_LABEL_PAD_PT = 0.40, 19.0


def _axes_xy(ax, p) -> np.ndarray:
    """Axes-fraction coordinates of the data point ``p`` in the current view."""
    M = ax.get_proj()
    return ax.transAxes.inverted().transform(
        ax.transData.transform(proj3d.proj_transform(*p, M)[:2])
    )


def _label_along_edge(ax, text: str, p0, p1, frac: float, pad_pt: float) -> None:
    """Print ``text`` parallel to the box edge from ``p0`` to ``p1`` (data
    coordinates), centred ``frac`` of the way along it and ``pad_pt`` points
    outside the box.

    Matplotlib centres a 3D axis label on its edge, so a label longer than the
    projected edge runs under the tick numbers at both ends of the edge.
    """
    M = ax.get_proj()
    lim = (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())
    centre = tuple(0.5 * (lo + hi) for lo, hi in lim)
    d0, d1, dc = ax.transData.transform(
        [proj3d.proj_transform(*p, M)[:2] for p in (p0, p1, centre)]
    )
    u = (d1 - d0) / np.hypot(*(d1 - d0))
    n = np.array([-u[1], u[0]])
    anchor = d0 + frac * (d1 - d0)
    if np.dot(n, anchor - dc) < 0:
        n = -n
    pos = anchor + pad_pt / 72.0 * ax.figure.dpi * n
    angle = np.degrees(np.arctan2(u[1], u[0]))
    angle = angle - 180.0 if angle > 90.0 else angle + 180.0 if angle < -90.0 else angle
    ax.text2D(
        *ax.transAxes.inverted().transform(pos),
        text,
        rotation=angle,
        rotation_mode="anchor",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )


def _site_env(eff: dict, lat: float, lon: float):
    """The site environment of the transfer evaluation (``evaluation.median_policy_sites``)."""
    from marlin.config.loader import load_config
    from marlin.env.marlin_env import MarlinEnv

    d_min, d_med, d_max = seabed_range(lat, lon)
    z_src = min(500.0, math.floor(0.5 * d_min))
    z_start = min(100.0, math.floor(0.25 * d_min))
    env = MarlinEnv(load_config(site_cfg(eff, lat, lon, z_src, z_start, d_max)))
    return env, d_min, d_max, z_src, z_start


def _solve_sections(env, src_xyz, z_start: float) -> dict:
    """Range-dependent loss along the four axis-parallel slices from the source to the domain edge."""
    from marlin.acoustics.pyram import PyRAMModel

    model = PyRAMModel(lyrw=LYRW, dz_coeff=DZ)
    sx, sy, zs = float(src_xyz[0]), float(src_xyz[1]), float(src_xyz[2])
    Lx, Ly = float(env.ocean.x_size), float(env.ocean.y_size)
    ends = {"north": (sx, Ly), "south": (sx, 0.0), "east": (Lx, sy), "west": (0.0, sy)}
    out = {}
    for name, end in ends.items():
        if math.hypot(end[0] - sx, end[1] - sy) < 2 * SLICE_RES_M:
            continue
        sl = env.ocean.get_slice(
            (sx, sy), end, resolution=SLICE_RES_M, source_depth=zs, receiver_depth=z_start
        )
        t0 = time.time()
        res = model.run(sl, FREQ_HZ, zs, z_start)
        assert res.model_name == "pyram", res.model_name
        out[name] = {
            "r_m": np.asarray(res.ranges),
            "z_m": np.asarray(res.depths),
            "pl": np.asarray(res.pl_grid),
            "bathy_r_m": np.asarray(sl.ranges),
            "bathy_m": np.asarray(sl.bathymetry),
        }
        print(
            f"    section {name}: {len(sl.ranges) * SLICE_RES_M / 1e3:.1f} km, seabed {np.min(sl.bathymetry):.0f}-{np.max(sl.bathymetry):.0f} m, {time.time() - t0:.0f} s",
            flush=True,
        )
    return out


def _compute(slugs: list[str]) -> None:
    """Roll the median policy out at each site and solve its four sections; one npz per site."""
    import logging

    logging.disable(logging.WARNING)
    from stable_baselines3 import PPO

    seed, rate = median_policy_seed()
    seed_dir = RESULTS / seed
    eff = stored_env_config(seed_dir)
    policy = PPO.load(str(seed_dir / STAGE / "model.zip"), device="cpu")
    paths.output_dir(GROUP)
    print(
        f"median policy {seed} (ATL3 test success {rate:.2f}); episode {EPISODE_SEED}", flush=True
    )
    for name, slug, lat, lon, _cls in SITES:
        if slug not in slugs:
            continue
        env, d_min, d_max, z_src, z_start = _site_env(eff, lat, lon)
        obs, _ = env.reset(seed=EPISODE_SEED)
        src = env.source.position.copy()
        print(
            f"  {name}: seabed {d_min:.0f}-{d_max:.0f} m, source {z_src:.0f} m, start {z_start:.0f} m, domain {env.ocean.x_size / 1e3:.1f} x {env.ocean.y_size / 1e3:.1f} km",
            flush=True,
        )
        sections = _solve_sections(env, src, z_start)
        obs, _ = env.reset(seed=EPISODE_SEED)
        xy = [env.platform.position[:2].copy()]
        dep = [float(env.platform.position[2])]
        det, reason = [], "cap"
        t0 = time.time()
        for _ in range(1, MAX_STEPS + 1):
            action, _ = policy.predict(obs, deterministic=True)
            obs, _r, term, trunc, info = env.step(action)
            xy.append(env.platform.position[:2].copy())
            dep.append(float(env.platform.position[2]))
            det.append(bool(info.get("detected", False)))
            if term or trunc:
                reason = str(info.get("reason", "truncated"))
                break
        xy = np.asarray(xy)
        dep = np.asarray(dep)
        det = np.asarray(det, bool)
        print(
            f"    rollout: {len(xy) - 1} steps, {reason}, in contact on {det.mean():.0%} of steps, max depth {dep.max():.0f} m, {time.time() - t0:.0f} s",
            flush=True,
        )
        np.savez(
            OUT / f"{slug}.npz",
            xy_m=xy,
            depth_m=dep,
            detected=det,
            source_m=src,
            z_src=z_src,
            z_start=z_start,
            Lx=float(env.ocean.x_size),
            Ly=float(env.ocean.y_size),
            reason=reason,
            steps=len(xy) - 1,
            arrival_m=float(env.cfg.termination.min_range_m),
            seabed_min=d_min,
            seabed_max=d_max,
            **{f"{nm}_{k2}": v for nm, sec in sections.items() for k2, v in sec.items()},
        )
        env.close()


def _bathy(slugs: list[str]) -> None:
    """Add the seabed of the whole domain, on a 1 km grid, to each site npz.

    The environment is built exactly as in _compute() (same seabed, profile and
    domain) and the seabed is read through the ocean model's accessor; nothing
    is stepped or solved.
    """
    import logging

    logging.disable(logging.WARNING)
    seed, _rate = median_policy_seed()
    eff = stored_env_config(RESULTS / seed)
    for name, slug, lat, lon, _cls in SITES:
        if slug not in slugs:
            continue
        f = OUT / f"{slug}.npz"
        if not f.exists():
            print(f"  {slug}: no npz yet, run --sites {slug} first")
            continue
        t0 = time.time()
        env, d_min, d_max, z_src, z_start = _site_env(eff, lat, lon)
        oc = env.ocean
        xs = np.arange(0.0, float(oc.x_size) + 1e-6, BATHY_STEP_M)
        ys = np.arange(0.0, float(oc.y_size) + 1e-6, BATHY_STEP_M)
        zb = np.array([[oc.get_bathymetry_at(float(x), float(y)) for y in ys] for x in xs])
        d = dict(np.load(f, allow_pickle=True))
        d.update(bathy_x_m=xs, bathy_y_m=ys, bathy_z_m=zb)
        np.savez(f, **d)
        env.close()
        print(
            f"  {name}: seabed grid {len(xs)} x {len(ys)}, {zb.min():.0f}-{zb.max():.0f} m, {time.time() - t0:.0f} s",
            flush=True,
        )


def _section_faces(along_km, centre_km, zz_m, sec, norm, cmap):
    """Face colours of one half-plane; transparent below the seabed."""
    A, Z = np.meshgrid(along_km, zz_m, indexing="ij")
    rr = np.abs(A - centre_km) * 1e3
    r_m, z_m, pl = sec["r_m"], sec["z_m"], sec["pl"]
    jz = np.clip(np.searchsorted(z_m, zz_m), 0, len(z_m) - 1)
    field = pl[:, jz]
    val = np.empty_like(rr)
    for k in range(len(zz_m)):
        val[:, k] = np.interp(rr[:, k], r_m, field[:, k])
    C = cmap(norm(val))
    seabed = np.interp(rr, sec["bathy_r_m"], sec["bathy_m"])
    C[..., 3] = np.where(seabed < Z, 0.0, PLANE_ALPHA)
    return A, Z, C


def _draw() -> None:
    """Assemble the 3 x 3 figure and summary.json from the site npz files."""
    apply_style()
    norm = colors.Normalize(PL_VMIN, PL_VMAX)
    cmap = plt.get_cmap(PL_CMAP)
    summary: dict = {}

    def site(fig: plt.Figure, i: int, centre_in: tuple[float, float], titled: bool) -> None:
        """Draw site ``i`` in a PANEL_IN square centred at ``centre_in`` (inches) of ``fig``.

        ``titled`` writes the letter, the site and the outcome below the panel
        (the composite figure); the separate panels leave them to the subcaption.
        """
        name, slug, _lat, _lon, _cls = SITES[i]
        f = OUT / f"{slug}.npz"
        if not f.exists():
            print(f"  {slug}: no data yet")
            return
        d = np.load(f, allow_pickle=True)
        xy = d["xy_m"] / 1e3
        dep = d["depth_m"]
        det = d["detected"]
        sx, sy, zs = (float(v) for v in d["source_m"])
        sx, sy = sx / 1e3, sy / 1e3
        Lx, Ly = float(d["Lx"]) / 1e3, float(d["Ly"]) / 1e3
        secs = {
            nm: {k: d[f"{nm}_{k}"] for k in ("r_m", "z_m", "pl", "bathy_r_m", "bathy_m")}
            for nm in ("north", "south", "east", "west")
            if f"{nm}_pl" in d
        }
        has_bathy = "bathy_z_m" in d
        if not has_bathy:
            print(f"  {slug}: no seabed grid yet (run --bathy), surface omitted")
        deepest = max(float(np.max(s["bathy_m"])) for s in secs.values())
        deepest = max(
            deepest, float(dep.max()), float(np.max(d["bathy_z_m"])) if has_bathy else 0.0
        )
        # The six shallow and shelf panels share one depth axis; the deep
        # panels read in kilometres to just below their deepest seabed.
        km = deepest > 2000.0
        zmax = 1.04 * deepest if km else SHELF_ZMAX_M
        assert deepest <= zmax, f"{slug}: seabed {deepest:.0f} m exceeds the {zmax:.0f} m axis"
        zf = 1e3 if km else 1.0
        zz = np.linspace(0.0, zmax, Z_ROWS)
        row, col = divmod(i, 3)
        fig_w, fig_h = fig.get_size_inches()
        box = [
            (centre_in[0] - PANEL_IN / 2) / fig_w,
            (centre_in[1] - PANEL_IN / 2) / fig_h,
            PANEL_IN / fig_w,
            PANEL_IN / fig_h,
        ]
        ax = fig.add_axes(box, projection="3d", computed_zorder=False)
        # Columns are drawn right to left: the depth tick marks of a panel fall
        # on the far corner of its right-hand neighbour's seabed, which is opaque.
        ax.set_zorder(3 - col)
        if has_bathy:
            # The seabed of the whole domain, grey darkening with depth, under
            # everything else. It is the first artist drawn, so an opaque grey
            # pre-blended against white reads as a half-transparent surface
            # without the seams that alpha blending leaves between facets.
            BX, BY = np.meshgrid(d["bathy_x_m"] / 1e3, d["bathy_y_m"] / 1e3, indexing="ij")
            BZ = d["bathy_z_m"]
            span = max(float(BZ.max() - BZ.min()), 1.0)
            grey = plt.get_cmap("Greys")(
                SEABED_GREY[0] + (SEABED_GREY[1] - SEABED_GREY[0]) * (BZ - BZ.min()) / span
            )
            grey[..., :3] = 1.0 - SEABED_ALPHA * (1.0 - grey[..., :3])
            sb = ax.plot_surface(
                BX,
                BY,
                BZ / zf,
                facecolors=grey,
                shade=False,
                rstride=1,
                cstride=1,
                linewidth=0,
                antialiased=False,
                zorder=0.5,
            )
            sb.set_rasterized(True)
        for nm, (fixed_axis, lo, hi, centre) in {
            "south": (0, 0.0, sy - R_GAP_KM, sy),
            "north": (0, sy + R_GAP_KM, Ly, sy),
            "west": (1, 0.0, sx - R_GAP_KM, sx),
            "east": (1, sx + R_GAP_KM, Lx, sx),
        }.items():
            if nm not in secs or hi - lo < XY_STEP_KM:
                continue
            along = np.arange(lo, hi + 1e-9, XY_STEP_KM)
            A, Z, C = _section_faces(along, centre, zz, secs[nm], norm, cmap)
            X, Y = (np.full_like(A, sx), A) if fixed_axis == 0 else (A, np.full_like(A, sy))
            s = ax.plot_surface(
                X,
                Y,
                Z / zf,
                facecolors=C,
                shade=False,
                rstride=1,
                cstride=1,
                linewidth=0,
                antialiased=False,
                zorder=1,
            )
            s.set_rasterized(True)
            # the seabed along the section
            br = secs[nm]["bathy_r_m"] / 1e3
            bz = secs[nm]["bathy_m"]
            sgn = 1.0 if nm in ("north", "east") else -1.0
            if fixed_axis == 0:
                ax.plot(
                    np.full_like(br, sx), sy + sgn * br, bz / zf, color="k", lw=0.5, zorder=1.5
                )
            else:
                ax.plot(
                    sx + sgn * br, np.full_like(br, sy), bz / zf, color="k", lw=0.5, zorder=1.5
                )
        pts = np.column_stack([xy[:, 0], xy[:, 1], dep / zf])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        ax.add_collection3d(Line3DCollection(segs, colors="white", linewidths=2.4, zorder=5))
        ax.add_collection3d(Line3DCollection(segs, colors=PATH_RED, linewidths=1.3, zorder=6))
        ax.plot([xy[0, 0]], [xy[0, 1]], [dep[0] / zf], **MARKER_START_PLOT, zorder=7)
        ax.plot([sx], [sy], [zs / zf], **MARKER_SOURCE_PLOT, zorder=7)
        th = np.linspace(0, 2 * np.pi, 90)
        rc = float(d["arrival_m"]) / 1e3
        ax.plot(
            sx + rc * np.cos(th),
            sy + rc * np.sin(th),
            np.full_like(th, zs / zf),
            color=MARKER_SOURCE_PLOT["color"],
            lw=0.6,
            ls="--",
            zorder=6.5,
        )
        ax.set_xlim(0, Lx)
        ax.set_ylim(0, Ly)
        ax.set_zlim(zmax / zf, 0)
        ax.set_box_aspect((1.0, 1.0, 0.42), zoom=ZOOM)
        ax.view_init(elev=ELEV, azim=AZIM)
        # Every panel has the tick marks. The tick numbers and the labels are
        # printed on the outer panels only: the easting axis is the front-left
        # edge of the box in this view, numbered and labelled on the bottom row;
        # the northing axis (front-right edge) and the depth axis (right-hand
        # vertical edge) are numbered and labelled on the right-hand column.
        last_row = row == len(SITES) // 3 - 1
        last_col = col == 2
        ax.set_xlabel(EASTING_LABEL if last_row else "", labelpad=X_LABELPAD)
        ax.set_ylabel("")
        ax.set_zlabel(
            ("Depth (km)" if km else "Depth (m)") if last_col else "", labelpad=Z_LABELPAD
        )
        ax.tick_params(pad=TICK_PAD)
        ax.set_xticks(XY_TICKS_KM)
        ax.set_yticks(XY_TICKS_KM)
        ax.set_zticks([0, 2, 4] if km else [0, 50, 100, 150])
        if not last_row:
            ax.xaxis.set_ticklabels([])
        if not last_col:
            ax.yaxis.set_ticklabels([])
            ax.zaxis.set_ticklabels([])
        if last_col:
            # the northing edge of the box in this view: from the front corner (Lx, 0) to (Lx, Ly), at the bottom of the depth axis
            _label_along_edge(
                ax,
                NORTHING_LABEL,
                (Lx, 0.0, zmax / zf),
                (Lx, Ly, zmax / zf),
                Y_LABEL_FRAC,
                Y_LABEL_PAD_PT,
            )
        ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
        ax.patch.set_alpha(0.0)  # overlapping panels must not hide their neighbours' labels
        ax.grid(False)
        steps = int(d["steps"])
        reason = str(d["reason"])
        # Episodes that do not reach the source run to battery exhaustion with the
        # platform held at the boundary (out-of-bounds termination is off, as in
        # training): the summary states the step from which it is stationary there.
        on_edge = (xy[:, 0] <= 0) | (xy[:, 0] >= Lx) | (xy[:, 1] <= 0) | (xy[:, 1] >= Ly)
        first_edge = int(np.argmax(on_edge)) if on_edge.any() else None
        still = (
            np.hypot(xy[:, 0] - xy[-1, 0], xy[:, 1] - xy[-1, 1]) <= 1e-3
        )  # within 1 m of the final position (km units)
        k = len(xy) - 1
        while k > 0 and still[k - 1]:
            k -= 1
        held_from = k if (reason != "reached_source" and on_edge[-1]) else None
        corner = bool(on_edge[-1] and (xy[-1, 0] in (0.0, Lx)) and (xy[-1, 1] in (0.0, Ly)))
        # The title states the site, the outcome and how many steps are drawn on
        # one line centred below the panel, its top TITLE_PAD_PT below the front
        # corner of the box (the lowest point of the box in this view); the
        # caption gives the step from which a failed platform is held at the
        # boundary.
        # time to arrival in hours (500 s steps); the table gives it as a share of the endurance
        hours = steps * 500.0 / 3600.0
        outcome = f"reached, {hours:.1f} h" if reason == "reached_source" else "failed"
        if titled:
            corner_y = _axes_xy(ax, (Lx, 0.0, zmax / zf))[1]
            title_y = corner_y - TITLE_PAD_PT / 72.0 / PANEL_IN
            ax.text2D(
                0.5,
                title_y,
                f"({'abcdefghi'[i]}) {name}, {outcome}",
                ha="center",
                va="top",
                transform=ax.transAxes,
            )
        first = int(np.argmax(det)) + 1 if det.any() else None
        summary[slug] = {
            "name": name,
            "steps": steps,
            "reason": reason,
            "in_contact": float(det.mean()),
            "max_depth_m": float(dep.max()),
            "depth_after_step1_m": float(dep[1]),
            "first_detection_step": first,
            "source_depth_m": zs,
            "start_depth_m": float(dep[0]),
            "closest_km": float(np.min(np.hypot(xy[:, 0] - sx, xy[:, 1] - sy))),
            "first_boundary_step": first_edge,
            "held_from_step": held_from,
            "final_corner": corner,
            "outcome": outcome,
        }

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, FIG_H_IN))
    for i in range(len(SITES)):
        row, col = divmod(i, 3)
        site(fig, i, (COL_X_IN[col], ROW_Y_IN[row]), titled=True)
    cx, cy, cw, ch = CBAR_IN
    cax = fig.add_axes(
        [cx / TEXT_WIDTH_IN, (cy - ch / 2) / FIG_H_IN, cw / TEXT_WIDTH_IN, ch / FIG_H_IN]
    )
    cb = fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="max", orientation="vertical"
    )
    cb.set_label(PL_LABEL)
    save_panel(fig, GROUP, "transfer_sites_3d")
    plt.close(fig)

    # The same nine panels as separate files, site_<slug>.pdf, with no letter
    # and no title drawn in them, and the colour bar as its own file, for
    # LaTeX subfigures: three panels across the text width, the colour bar below.
    for i, (_name, slug, _lat, _lon, _cls) in enumerate(SITES):
        if slug not in summary:
            continue
        fig = plt.figure(figsize=(SEP_W_IN[i % 3], SEP_H_IN))
        site(fig, i, (SEP_CX_IN, SEP_CY_IN), titled=False)
        save_panel(fig, GROUP, f"site_{slug}")
        plt.close(fig)
    fig = plt.figure(figsize=SEP_CBAR_IN)
    cax = fig.add_axes([0.05, 0.72, 0.9, 0.22])
    cb = fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="max", orientation="horizontal"
    )
    cb.set_label(PL_LABEL, fontsize=8, labelpad=2)
    cb.ax.tick_params(labelsize=7)
    save_panel(fig, GROUP, "pl_colorbar")
    plt.close(fig)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for s in summary.values():
        print(
            f"  {s['name']:22s}: {s['steps']:3d} steps, {s['reason']:17s}, contact {s['in_contact']:.0%}, first detection step {s['first_detection_step']}, max depth {s['max_depth_m']:.0f} m, closest {s['closest_km']:.1f} km, boundary from step {s['first_boundary_step']}, held from step {s['held_from_step']}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper_a run fig-transfer-sites-3d",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--sites",
        nargs="*",
        default=None,
        help="site slugs to roll out and solve (or, with --bathy, to add the seabed grid to); default all nine",
    )
    parser.add_argument(
        "--bathy",
        action="store_true",
        help="add the 1 km seabed grid to the site npz files (no rollout, no parabolic-equation solution)",
    )
    parser.add_argument(
        "--draw", action="store_true", help="assemble the figure from the site npz files"
    )
    args = parser.parse_args(argv)
    if args.draw:
        _draw()
    elif args.bathy:
        _bathy(args.sites or [s[1] for s in SITES])
    else:
        _compute(args.sites or [s[1] for s in SITES])


if __name__ == "__main__":
    main()
