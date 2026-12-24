"""The multi-stage curriculum as a training-flow diagram with a pictogram per stage (Paper C, main text, Fig. 1).

One box per stage of Table tab:arms, tinted by propagation setting, giving the stage code, its name, a pictogram of
what the stage trains in, and a short description. Solid arrows run from the checkpoint a stage continues from,
every one the promotion checkpoint (star): Stage 3 starts from S2 and from S2d, Stage 4a from S3 and Stage 4b from
S2. A bar in a box's header marks an end stage, which trains on to its convergence plateau or its step cap and is
then evaluated on the benchmark (S2, S2d, S3, S3d, S4a, S4b; key label "End stage: plateau or cap" since 9 Nov 2026,
S2 and S2d having ended at their caps). The ablation arms trained from scratch (dashed) sit under the stage each is
compared with (dotted). The diagram states the design of Section IV-D; it contains no result.

Wording: no abbreviation is shown. The stage names spell out "parabolic equation" (Single-Site Flat-Seabed Parabolic
Equation,...), so a main box has three title lines instead of two (H_MAIN one line taller; widths, pictograms and
positions unchanged); RI/RD became range-independent/range-dependent, the key no longer defines them, and the S3d
box reads "Stage 3 from scratch" like the other two ablation boxes.

Key: the key keeps only what the boxes cannot say for themselves, in two rows at the top left: the three setting
colours, the promotion star, the plateau bar and the dashed ablation box. The pictograms' conventions (source,
vehicle start, detection range, c(z) and c_true, c_obs, seabed, regime dots and the propagation-loss colour bar)
moved to the caption: the pictograms are illustrations on the scales of Fig. 2. The one label added inside a
pictogram is c_true / c_obs beside Stage 4a's profiles. With the key that small the top row only had to hold Stage
4b, so Stage 4b now spans the Stage 3 and Stage 4a columns with its pictogram beside its text (text over Stage 4a's,
pictogram over Stage 3's) and the top row is only as tall as that text. Part of the height saved went to the
pictograms (ICON_H 0.60 -> 0.75 in); 7.14 x 4.80 in became 7.14 x 4.30 in.

Pictograms. Every pictogram is drawn from cached model data; nothing is solved here. No ticks or axis labels: they
are cues, not plots. S0 Plan view of the synthetic 40 x 40 km box (S0_SIDE square, so that its label fits beside
it): spherical spreading loss 20 log10(r) on the paper's PL colour scale (PL_CMAP, PL_VMIN-PL_VMAX), the source, and
the detection range at Stage 0's 185 dB, r* = 10^((SL - NL - DT)/20) = 17.8 km (SL 185, NL 90, DT 10 dB; 31.6 km at
190 dB, beyond every corner of the box from this source), with the box outside it veiled (out of contact). Positions
illustrative (Stage 0 draws both): the source at the centre, the vehicle start 24 km from it (start distances 10-45
km, median 20.5 km). S1 ATL3: the training pool's median profile c(z) (paper_b/cache/atl3_train_tb.npz, key
'median', the per-depth median of the 179 training days) beside the 15 Hz range-independent PE field over the flat
4924 m seabed (cache/pl_fields_atl3_train_15hz.npz, pl_calibration.py: source at 30 km, 30 km, 500 m; radial 42.4
km) of the training day whose profile is nearest that median (rms over the water column, reported on stdout). S2 The
nine sites (sites.SITES region centres) on a world map, coloured by regime (style.CLASS_COLORS, as in Fig. 2), and
six training days (evenly spaced through each training pool) of one site per regime (ATL3, the Celtic Sea, the
southern North Sea, the examples of Fig. 2), each down to its flat seabed (the site's median GEBCO depth,
sites.ocean_block) on its own depth and speed scale. S3 ATL3, held-out reference date 2025-08-24 (Figs. 2 and 5):
c(z) beside the 15 Hz range-dependent PE field along the radial of Fig. 2e over the real GEBCO seabed
(output/pcv4_sites_pl_fields.npz, Fig. 2e's solve; Fig. 5d's c_true field in output/pcv4_ssp_sampling_fields.npz is
the same field), first 42.4 km (the S1 radial's length). S4a As S3, with four of the eight forecast-error estimates
c_obs of Fig. 5a (output/pcv4_ssp_sampling_pool.npz, members drawn as in fig_pcv4_ssp_sampling.py) under the true
profile c_true; the profile panel shows the upper 1000 m (Fig. 5a's range), where the estimates depart from c_true
by a few m/s (under 1 m/s below about 1 km). Labelled c_true and c_obs in the panel's empty lower right (the
profiles lie along its left edge there). S4b As S4a over the flat 4924 m seabed: the range-independent field of the
same date (cache/pl_fields_atl3_eval_15hz.npz, held-out block index 22 = 2025-08-24). Writes
figures/generated/pcv4_programme.{pdf,png}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch

import style
from style import (CLASS_COLORS, COLORS, INK, MUTED, PAPER_B, PAPER_C, PL_CMAP, PL_VMAX, PL_VMIN, TEXT_WIDTH_IN,
                   apply_style, save)

SET_COLOR = {"sph": "#6C757D", "ri": COLORS["success"], "rd": "#2F4F4F"}
SET_NAME = {"sph": "Spherical spreading", "ri": "Range-independent", "rd": "Range-dependent"}
STAR = "#E69F00"  # Okabe-Ito orange, ink edge

#: code -> (header, title lines (bold), body lines, setting); lines are wrapped by hand to the box width. The body is
#: shorter than before the pictograms: what a pictogram shows (flat seabed, median profile, GEBCO seabed) is not repeated.
STAGES = {
    "S0": ("Stage 0", ["Spherical spreading"], [], "sph"),
    "S1": ("Stage 1", ["One site, flat seabed"], [], "ri"),
    "S2": ("Stage 2", ["Nine sites"], [], "ri"),
    "S3": ("Stage 3", ["Real bathymetry"], [], "rd"),
    "S4a": ("Stage 4a", ["Forecast error"], [], "rd"),
    "S4b": ("Stage 4b: forecast error, flat seabed", [], [], "ri"),
}
ABLATIONS = {
    "S1d": ("Ablation S1d", [], "ri", "S1"),
    "S2d": ("Ablation S2d", [], "ri", "S2"),
    "S3d": ("Ablation S3d", [], "rd", "S3"),
}

#: Box text is 9 pt (layout audit 5 Nov 2026: the box text was the 8 pt floor; the key stays at the style's 8 pt).
#: Gaps 0.22 in, the narrowest that keeps each star clear of the box behind it and of the arrowhead in front.
FS = 9.0
LINE = 0.152     # in, one 9 pt line
HEAD = 0.235     # in, header strip
PAD = 0.06       # in, text inset
M = 0.05         # in, page margin
G = 0.22         # in, gap between columns
BW = (TEXT_WIDTH_IN - 2 * M - 4 * G) / 5  # in, box width
#: A main box, top to bottom: header strip, three title lines (the spelled-out stage name), the pictogram, two body lines.
N_TITLE = 1
T_TOP = 0.05     # in, header strip to the first title line
I_GAP = 0.045    # in, title block to pictogram and pictogram to body
B_PAD = 0.05     # in, body to the box bottom
ICON_W = BW - 2 * PAD   # in, pictogram frame
ICON_H = 1.00    # in (0.75 while each box carried two body lines; 10 Nov 2026: the picture carries the stage)
ICON_Y = B_PAD + 0.01  # in, pictogram bottom above the box bottom
H_MAIN = HEAD + T_TOP + N_TITLE * LINE + I_GAP + ICON_H + ICON_Y
H_ABL = HEAD
#: Stage 4b spans the Stage 3 and Stage 4a columns: its name in the header strip, its pictogram across the box.
W_4B = 2 * BW + G
ICON_H_4B = 0.62
H_4B = HEAD + I_GAP + ICON_H_4B + ICON_Y
#: Stage 0's plan view is a square narrower than ICON_H, so that the 185 dB label beside it stays inside the box.
S0_SIDE = 1.00
GAP_ROWS = 0.30  # in, main row to ablation row
GAP_TOP = 0.18   # in, main row to the Stage 4b row
STAR_MS = 9.5    # pt, star marker (diagram and key)
HEAD_SCALE = 8   # arrowhead mutation scale
HEAD_LEN = (0.4 * HEAD_SCALE + 1.0) / 72  # in, drawn arrowhead length (head_length 0.4 x scale, plus the 1 pt line)
Y_ABL = M
Y_MAIN = Y_ABL + H_ABL + GAP_ROWS
Y_TOP = Y_MAIN + H_MAIN + GAP_TOP
H = Y_TOP + H_4B + M
COL = {c: M + i * (BW + G) for i, c in enumerate(["S0", "S1", "S2", "S3", "S4a"])}
COL.update({"S4b": COL["S3"], "S1d": COL["S1"], "S2d": COL["S2"], "S3d": COL["S3"]})
ROW = {"S0": Y_MAIN, "S1": Y_MAIN, "S2": Y_MAIN, "S3": Y_MAIN, "S4a": Y_MAIN, "S4b": Y_TOP,
       "S1d": Y_ABL, "S2d": Y_ABL, "S3d": Y_ABL}
#: (x, y, width, height) of every box, and the x of its text
BOX = {c: (COL[c], ROW[c], BW, H_ABL if c.endswith("d") else H_MAIN) for c in COL}
BOX["S4b"] = (COL["S3"], Y_TOP, W_4B, H_4B)
TEXT_X = {c: BOX[c][0] + PAD for c in BOX}
#: lower-left corner of every pictogram frame (ICON_W x ICON_H); Stage 4b's is centred beside its text
ICON_XY = {c: (COL[c] + PAD, ROW[c] + ICON_Y) for c in ("S0", "S1", "S2", "S3", "S4a")}
ICON_XY["S4b"] = (COL["S3"] + PAD, Y_TOP + ICON_Y)

# ── pictogram data and conventions ─────────────────────────────────────────────────────────────────────────
ATL3_TRAIN = PAPER_B / "cache" / "atl3_train_tb.npz"
RI_TRAIN = PAPER_C / "cache" / "pl_fields_atl3_train_15hz.npz"
RI_EVAL = PAPER_C / "cache" / "pl_fields_atl3_eval_15hz.npz"
RD_FIELDS = PAPER_C / "output" / "pcv4_sites_pl_fields.npz"
SSP_POOL = PAPER_C / "output" / "pcv4_ssp_sampling_pool.npz"
DATE = "2025-08-24"          # held-out reference date of Figs. 2 and 5
FLAT_M = 4924.0              # ATL3 flat seabed of the RI setting (sites.SITES['atl3']['flat_depth_m'])
Z_SHOW = 5300.0              # m, depth shown in every section (the RD radial's deepest seabed is 5217 m)
R_SHOW = 42.4                # km, range shown in every section (the RI radial)
MEMBER_SEED, N_MEMBERS, N_SHOWN = 20261104, 8, 4  # Fig. 5a draws eight members with this seed; the first four
S4_Z_M, S4_PROF_W = 1000.0, 0.42  # m and in: the Stage 4 profile panel shows the upper 1000 m, as Fig. 5a
S2_SITES = [("atl3", "deep"), ("celtic_sea", "shelf"), ("north_sea", "shallow")]
S2_DAYS = 6
#: Stage 0 (Section IV-D, numbers_prog3.tex): 40 km box, NL 90 dB, DT 10 dB, SL 185 dB (190 dB in every later stage).
S0_BOX_KM, S0_SL, NL, DT = 40.0, 185.0, 90.0, 10.0
#: Illustrative positions (Stage 0 draws both at random; start distances 10-45 km from the source, median 20.5 km,
#: numbers_prog3.tex pgSzeroDistMin/Max/Median): the start 24 km from the source, clearly outside the 17.8 km range.
S0_SOURCE = (21.5, 21.5)     # km
S0_START_KM, S0_START_DEG = 24.0, 225.0
SEABED = "#C9B99B"           # Fig. 2's seabed fill
OCEAN, LAND = "#eef3f6", "#d9d9d9"  # Fig. 2a
SOURCE_MS = 6.0              # pt, source star in the pictograms (smaller than the 9.5 pt promotion star)
HALO = [patheffects.withStroke(linewidth=1.6, foreground="black")]


def heard_km(sl: float) -> float:
    """Range at which a source of level sl is heard under spherical spreading: PL = 20 log10 r = SL - NL - DT."""
    return 10.0 ** ((sl - NL - DT) / 20.0) / 1e3


def inset(fig, x: float, y: float, w: float, h: float, **kw):
    """An axes at (x, y, w, h) in inches, with no ticks and a thin frame."""
    FH = fig.get_figheight()
    ax = fig.add_axes([x / TEXT_WIDTH_IN, y / FH, w / TEXT_WIDTH_IN, h / FH], **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_edgecolor(MUTED)
    return ax


def edges(v: np.ndarray, first: float | None = None) -> np.ndarray:
    """Cell edges for cell centres v (the first edge at ``first`` when given)."""
    mid = 0.5 * (v[1:] + v[:-1])
    lo = v[0] - 0.5 * (v[1] - v[0]) if first is None else first
    return np.concatenate([[lo], mid, [v[-1] + 0.5 * (v[-1] - v[-2])]])


def section(ax, ranges_m, depths_m, grid, seabed_r_km, seabed_h_m, source_depth_m) -> None:
    """PL(r, z) on the paper's PL scale over the seabed, the source at the left edge (as Fig. 2e-g)."""
    rk = ranges_m / 1e3
    keep = rk <= R_SHOW + 1e-6
    ax.pcolormesh(edges(rk[keep], first=0.0), edges(depths_m, first=0.0), grid[keep].T, cmap=PL_CMAP, vmin=PL_VMIN,
                  vmax=PL_VMAX, shading="flat", rasterized=True)
    ax.fill_between(seabed_r_km, seabed_h_m, Z_SHOW, color=SEABED, lw=0, zorder=3)
    ax.plot(seabed_r_km, seabed_h_m, color="0.35", lw=0.4, zorder=3)
    ax.plot([0.0], [source_depth_m], marker="*", ms=SOURCE_MS, color=COLORS["source"], mec="white", mew=0.4, ls="none",
            clip_on=False, zorder=5)
    ax.set_xlim(0.0, R_SHOW)
    ax.set_ylim(Z_SHOW, 0.0)


def profile(ax, z, c, z_max: float, c_lim, members=(), z_lim: float = Z_SHOW) -> None:
    """c(z) in ink down to z_max, with any estimates (thin, deep-regime colour as Fig. 5a) under it."""
    m = z <= z_max
    for cm in members:
        ax.plot(cm[m], z[m], color=CLASS_COLORS["deep"], lw=0.65, alpha=0.95)
    ax.plot(c[m], z[m], color=INK, lw=0.85)
    ax.set_xlim(*c_lim)
    ax.set_ylim(z_lim, 0.0)


def split(fig, x, y, prof_w=0.25, gap=0.05, w=None, h=None):
    """A profile axes and a section axes side by side in the pictogram frame at (x, y)."""
    w, h = w or ICON_W, h or ICON_H
    return inset(fig, x, y, prof_w, h), inset(fig, x + prof_w + gap, y, w - prof_w - gap, h)


def load_icon_data() -> dict:
    import sites
    tr = np.load(ATL3_TRAIN)
    z_tr, prof_tr, med = np.asarray(tr["depths"], float), np.asarray(tr["profiles"], float), np.asarray(tr["median"], float)
    if not np.allclose(med, np.median(prof_tr, axis=0)):
        raise RuntimeError("atl3_train_tb.npz 'median' is not the per-depth median of its profiles")
    wet = z_tr <= FLAT_M
    rms = np.sqrt(np.mean((prof_tr[:, wet] - med[wet]) ** 2, axis=1))
    k1 = int(np.argmin(rms))
    ri_tr = np.load(RI_TRAIN)
    if ri_tr["fields"].shape[0] != prof_tr.shape[0]:
        raise RuntimeError("the cached RI fields are not one per training day")
    print(f"  S1: median profile; RI field of training day {k1} ({tr['dates'][k1]}), rms {rms[k1]:.2f} m/s from the median "
          f"(median over days {np.median(rms):.2f} m/s)")
    S = np.load(RD_FIELDS)
    meta = json.loads(str(S["meta"]))["sites"]["atl3"]
    ev = np.load(sites.SITES["atl3"]["pool_eval"])
    k4 = [str(d)[:10] for d in ev["dates"]].index(DATE)
    z_sim, c_true = np.asarray(S["atl3__profile_z_m"], float), np.asarray(S["atl3__profile_c_m_s"], float)
    if meta["profile_date"][:10] != DATE or not np.allclose(c_true, ev["profiles"][k4]):
        raise RuntimeError(f"{RD_FIELDS.name}: the ATL3 solve is not the held-out profile of {DATE}")
    ri_ev = np.load(RI_EVAL)
    P = np.load(SSP_POOL)
    z_nat, sel = P["atl3_depth_native"], P["atl3_sel_dev"]
    members = np.random.default_rng(MEMBER_SEED).choice(sel.shape[0], N_MEMBERS, replace=False)[:N_SHOWN]
    obs = [c_true + np.interp(z_sim, z_nat[np.isfinite(sel[j])], sel[j][np.isfinite(sel[j])]) for j in members]
    print(f"  S4: c_obs members {members.tolist()} of the {sel.shape[0]} selected (Fig. 5a's first four); "
          f"RI field: held-out index {k4} ({DATE})")
    s2 = []
    for slug, cls in S2_SITES:
        d = np.load(sites.SITES[slug]["pool_train"])
        days = np.linspace(0, d["profiles"].shape[0] - 1, S2_DAYS).round().astype(int)
        s2.append((cls, np.asarray(d["depths"], float), np.asarray(d["profiles"], float)[days],
                   float(sites.site_report(slug)["seabed"]["median_depth_m"])))
    return {"z_tr": z_tr, "median": med, "ri_s1": ri_tr["fields"][k1].astype(float), "ri_r": ri_tr["ranges"],
            "ri_z": ri_tr["depths"], "ri_src": float(ri_tr["source_depth"]), "ri_s4b": ri_ev["fields"][k4].astype(float),
            "z_sim": z_sim, "c_true": c_true, "obs": obs, "rd": np.asarray(S["atl3__pl_grid"], float),
            "rd_r": S["atl3__ranges_m"], "rd_z": S["atl3__depths_m"], "rd_src": float(meta["source_m"][2]),
            "rd_sr": np.asarray(S["atl3__section_r_m"], float) / 1e3, "rd_h": np.asarray(S["atl3__section_h_m"], float),
            "s2": s2}


def icon_s0(fig, x, y) -> None:
    y += 0.5 * (ICON_H - S0_SIDE)
    x += 0.5 * (ICON_W - S0_SIDE)  # centred in the frame
    ax = inset(fig, x, y, S0_SIDE, S0_SIDE)
    g = np.linspace(0.0, S0_BOX_KM, 241)
    X, Y = np.meshgrid(g, g)
    pl = 20.0 * np.log10(np.maximum(np.hypot(X - S0_SOURCE[0], Y - S0_SOURCE[1]) * 1e3, 1.0))
    ax.imshow(pl, extent=(0, S0_BOX_KM, 0, S0_BOX_KM), origin="lower", cmap=PL_CMAP, vmin=PL_VMIN, vmax=PL_VMAX,
              interpolation="bilinear", rasterized=True)
    # out of contact (beyond the range at which the source is heard): veiled
    veil = np.ones(pl.shape + (4,))
    veil[..., 3] = np.where(np.hypot(X - S0_SOURCE[0], Y - S0_SOURCE[1]) > heard_km(S0_SL), 0.55, 0.0)
    ax.imshow(veil, extent=(0, S0_BOX_KM, 0, S0_BOX_KM), origin="lower", interpolation="nearest", rasterized=True)
    ring = Circle(S0_SOURCE, heard_km(S0_SL), fill=False, ec="white", lw=0.8, ls=(0, (2.5, 1.5)), zorder=3)
    ring.set_path_effects(HALO)
    ax.add_patch(ring)
    ang = np.deg2rad(S0_START_DEG)
    vx, vy = S0_SOURCE[0] + S0_START_KM * np.cos(ang), S0_SOURCE[1] + S0_START_KM * np.sin(ang)
    ax.plot([S0_SOURCE[0]], [S0_SOURCE[1]], marker="*", ms=SOURCE_MS, color=COLORS["source"], mec="white", mew=0.4,
            ls="none", zorder=5)
    ax.plot([vx], [vy], marker="^", ms=4.5, color=COLORS["platform"], mec="white", mew=0.4, ls="none", zorder=5)
    ax.set_xlim(0, S0_BOX_KM)
    ax.set_ylim(0, S0_BOX_KM)


def icon_s1(fig, x, y, D) -> None:
    axp, axs = split(fig, x, y)
    profile(axp, D["z_tr"], D["median"], FLAT_M, (1478, 1545))
    section(axs, D["ri_r"], D["ri_z"], D["ri_s1"], np.array([0.0, R_SHOW]), np.array([FLAT_M, FLAT_M]), D["ri_src"])


def icon_s2(fig, x, y, D, skip=()) -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    import fig_sites
    import sites
    FH = fig.get_figheight()
    axm = fig.add_axes([x / TEXT_WIDTH_IN, y / FH, ICON_W / TEXT_WIDTH_IN, ICON_H / FH], projection=ccrs.Robinson())
    axm.set_extent([-180, 180, -27, 60], crs=ccrs.PlateCarree())  # Fig. 2a's map, cropped to the sites' latitudes
    (mx0, mx1), (my0, my1) = axm.get_xlim(), axm.get_ylim()
    map_h = ICON_W * (my1 - my0) / (mx1 - mx0)
    axm.set_position([x / TEXT_WIDTH_IN, (y + ICON_H - map_h) / FH, ICON_W / TEXT_WIDTH_IN, map_h / FH])
    axm.add_feature(cfeature.OCEAN, facecolor=OCEAN, edgecolor="none", zorder=0)
    axm.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=1)
    axm.spines["geo"].set_linewidth(0.5)
    axm.spines["geo"].set_edgecolor(MUTED)
    for slug in fig_sites.ORDER:
        lat, lon = fig_sites.centre(slug)
        if slug in skip:
            continue
        axm.plot(lon, lat, marker="o", ms=3.8, mfc=CLASS_COLORS[sites.SITES[slug]["site_class"]], mec="white", mew=0.35,
                 ls="none", transform=ccrs.PlateCarree(), zorder=4)
    # one site per regime below the map, six training days each, on its own scales
    gap = 0.05
    pw = (ICON_W - 2 * gap) / 3
    ph = ICON_H - map_h - 0.05
    for i, (cls, z, profs, h) in enumerate(D["s2"]):
        ax = inset(fig, x + i * (pw + gap), y, pw, ph)
        m = z <= h
        for p in profs:
            ax.plot(p[m], z[m], color=CLASS_COLORS[cls], lw=0.6)
        lo, hi = profs[:, m].min(), profs[:, m].max()
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(h, 0)


def icon_s3(fig, x, y, D) -> None:
    axp, axs = split(fig, x, y)
    profile(axp, D["z_sim"], D["c_true"], float(D["rd_h"].max()), (1478, 1545))
    section(axs, D["rd_r"], D["rd_z"], D["rd"], D["rd_sr"], D["rd_h"], D["rd_src"])


def icon_s4(fig, x, y, D, rd: bool, label: bool = False, w=None, h=None) -> None:
    # the estimates differ from c_true by a few m/s, in the upper ocean: that panel shows the upper S4_Z_M (Fig. 5a's range)
    axp, axs = split(fig, x, y, prof_w=S4_PROF_W, w=w, h=h)
    m = D["z_sim"] <= S4_Z_M
    lo = min(D["c_true"][m].min(), min(o[m].min() for o in D["obs"]))
    hi = max(D["c_true"][m].max(), max(o[m].max() for o in D["obs"]))
    profile(axp, D["z_sim"], D["c_true"], S4_Z_M, (lo - 1.0, hi + 1.0), members=D["obs"], z_lim=S4_Z_M)
    if label:  # the one pictogram that names its lines (the key no longer does): lower right, clear of the profiles
        axp.text(0.93, 0.40, r"$c_{\mathrm{true}}$", transform=axp.transAxes, ha="right", va="center", fontsize=8,
                 color=INK)
        axp.text(0.93, 0.17, r"$c_{\mathrm{obs}}$", transform=axp.transAxes, ha="right", va="center", fontsize=8,
                 color=CLASS_COLORS["deep"])
    if rd:
        section(axs, D["rd_r"], D["rd_z"], D["rd"], D["rd_sr"], D["rd_h"], D["rd_src"])
    else:
        section(axs, D["ri_r"], D["ri_z"], D["ri_s4b"], np.array([0.0, R_SHOW]), np.array([FLAT_M, FLAT_M]), D["ri_src"])


#: The end stages: every arm whose final policy is benchmarked trains on past its promotion threshold to its convergence
#: plateau; the next stage still branches at the promotion checkpoint.
END_STAGES = ("S2", "S2d", "S3", "S3d", "S4a", "S4b")
#: Stage 3 from the S2d policy (S3f2d): the text still reports it, the 10 Nov 2026 restart does not queue it. False removes the arrow.
SHOW_S3F2D = True


def box(ax, code, header, title, body, setting, dashed=False):
    """A stage box (BOX[code]): header strip, title lines in bold, body lines. A main box's body sits under its
    pictogram; Stage 4b's sits under its title, its pictogram being beside the text."""
    x, y, w, h = BOX[code]
    tx = TEXT_X[code]
    color = SET_COLOR[setting]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.05", lw=0.9 if dashed else 1.0,
                                ls=(0, (3, 2)) if dashed else "-", ec=color, fc="white", zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + h - HEAD), w, HEAD, boxstyle="round,pad=0.0,rounding_size=0.05", lw=0,
                                fc=color, alpha=0.12 if dashed else 0.22, zorder=2))
    ax.text(tx, y + h - HEAD / 2, header, ha="left", va="center", fontsize=FS, fontweight="bold", color=INK, zorder=3)
    if code in END_STAGES:  # trains on past its promotion threshold to the plateau, then goes to the benchmark
        ax.plot(x + w - 0.14, y + h - HEAD / 2, marker="|", ms=9, mew=2.2, color=INK, zorder=4)
    ty = y + h - HEAD - T_TOP
    if not dashed:
        for t in title:
            ax.text(tx, ty, t, ha="left", va="top", fontsize=FS, fontweight="bold", color=INK, zorder=3)
            ty -= LINE
    for text in body or []:
        ax.text(tx, ty, text, ha="left", va="top", fontsize=FS, color=INK, zorder=3)
        ty -= LINE


def arrow(ax, pts, marker=None, at=None):
    """A polyline through ``pts`` with an arrowhead on the last segment; ``marker`` drawn at point ``at``."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=INK, lw=1.0, solid_capstyle="butt", zorder=1)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=HEAD_SCALE, shrinkA=0, shrinkB=0))
    if marker == "star":
        ax.plot(*at, marker="*", ms=STAR_MS, mfc=STAR, mec=INK, mew=0.6, zorder=4)
    elif marker in ("bar_v", "bar_h"):
        ax.plot(*at, marker="|" if marker == "bar_v" else "_", ms=9, mew=2.2, color=INK, zorder=4)


#: Key label of the bar marker; fig_cur5_design.py, which adds the test, renames it.
END_LABEL = "Trained to plateau or cap"


def draw(fig, ax, D) -> None:
    """Boxes, pictograms, arrows and key of the nine-site curriculum at the module's layout constants."""
    for code, (header, title, body, setting) in STAGES.items():
        box(ax, code, header, title, body, setting)
    for code, (header, body, setting, _) in ABLATIONS.items():
        box(ax, code, header, None, None, setting, dashed=True)

    # pictograms
    icon_s0(fig, *ICON_XY["S0"])
    icon_s1(fig, *ICON_XY["S1"], D)
    icon_s2(fig, *ICON_XY["S2"], D)
    icon_s3(fig, *ICON_XY["S3"], D)
    icon_s4(fig, *ICON_XY["S4a"], D, rd=True, label=True)
    icon_s4(fig, *ICON_XY["S4b"], D, rd=False, w=W_4B - 2 * PAD, h=ICON_H_4B)

    y_mid = Y_MAIN + ICON_Y + 0.5 * ICON_H  # the hand-overs run pictogram to pictogram
    right = {c: COL[c] + BW for c in COL}
    # Every hand-over is at the promotion checkpoint (5 Nov 2026: Stage 4 too). The marker is centred on the shaft between
    # the source box and the arrowhead, so it is clear of both in the narrow gap.
    for a, b, mk in (("S0", "S1", "star"), ("S1", "S2", "star"), ("S2", "S3", "star"), ("S3", "S4a", "star")):
        arrow(ax, [(right[a], y_mid), (COL[b], y_mid)], mk, (right[a] + 0.5 * (G - HEAD_LEN), y_mid))
    # S2d also hands over to Stage 3 at its hand-over checkpoint (its budget, 9 Nov 2026): up through the gap into the lower part of S3.
    x_elb = COL["S3"] - G / 2
    if SHOW_S3F2D:
        y_low = Y_MAIN + 0.22
        y_s2d = Y_ABL + 0.5 * H_ABL
        arrow(ax, [(right["S2d"], y_s2d), (x_elb, y_s2d), (x_elb, y_low), (COL["S3"], y_low)], "star",
              (x_elb, 0.5 * (y_s2d + y_low)))
    # Stage 4b branches from S2 at its promotion checkpoint: up from S2 and across into Stage 4b's pictogram.
    x_s2 = COL["S2"] + 0.75 * BW
    y_4b = ICON_XY["S4b"][1] + 0.5 * ICON_H_4B
    arrow(ax, [(x_s2, Y_MAIN + H_MAIN), (x_s2, y_4b), (BOX["S4b"][0], y_4b)], "star",
          (x_s2, Y_MAIN + H_MAIN + 0.5 * (y_4b - Y_MAIN - H_MAIN)))
    # Each ablation arm is compared with the stage above it.
    for code, (_, _, _, stage) in ABLATIONS.items():
        xc = COL[code] + (0.30 if code == "S2d" else 0.5) * BW
        ax.plot([xc, xc], [Y_ABL + H_ABL, Y_MAIN], color=MUTED, lw=1.0, ls=(0, (1, 1.5)), zorder=1)

    # Key, top left beside Stage 4b: only what the boxes cannot say for themselves (the pictograms' conventions are the
    # caption's). One legend of three columns, so the two rows line up: the setting colours above, the hand-over
    # markers (on a stretch of arrow, as drawn) and the ablation box below. Its first row is level with Stage 4b's header.
    def swatch(k):
        return Patch(fc=to_rgba(SET_COLOR[k], 0.35), ec=SET_COLOR[k], lw=1.0, label=SET_NAME[k])
    key = [swatch("sph"),
           Line2D([], [], color=INK, lw=1.0, marker="*", ms=STAR_MS, mfc=STAR, mec=INK, mew=0.6,
                  label="Promotion threshold"),
           swatch("ri"),
           Line2D([], [], ls="none", marker="|", ms=9, mew=2.2, mec=INK, label=END_LABEL),
           swatch("rd"),
           Patch(fc="white", ec=INK, lw=0.9, ls=(0, (3, 2)), label="Random initialisation")]
    leg = ax.legend(handles=key, loc="upper left", bbox_to_anchor=((M + 0.02) / TEXT_WIDTH_IN, (H - M - 0.06) / H),
                    ncol=3, frameon=False, handlelength=2.2, handleheight=1.0, handletextpad=0.5, columnspacing=1.4,
                    labelspacing=0.55, borderaxespad=0, borderpad=0)

    # Check every box label fits inside its box, and the key clears Stage 4b and the arrow into it.
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    kb = leg.get_window_extent(rend).transformed(inv)
    if kb.x1 > BOX["S4b"][0] - 0.10 or (kb.x1 > x_s2 - 0.10 and kb.y0 < y_4b + 0.10):
        print(f"  WARNING the key reaches Stage 4b or its arrow: right edge {kb.x1:.2f} in, bottom {kb.y0:.2f} in")
    for t in (t for t in ax.texts if t.get_text()):
        bb = t.get_window_extent(rend).transformed(inv)
        x0 = t.get_position()[0]
        col = max((c for c in COL.values() if c <= x0 + 1e-9), default=None)
        if col is not None and not t.get_text().startswith("Stage 4b") and bb.x1 > col + BW - 0.03:
            print(f"  WARNING text exceeds its box: {t.get_text()!r} ({bb.x1 - col - BW:+.3f} in)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=None, help="write here instead of the manuscript's figures/generated (tests)")
    args = ap.parse_args()
    if args.out_dir is not None:
        style.OUT = Path(args.out_dir)
    apply_style()
    D = load_icon_data()
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, TEXT_WIDTH_IN)
    ax.set_ylim(0, H)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")

    draw(fig, ax, D)
    save(fig, "pcv4_programme", exts=("pdf", "png"))


if __name__ == "__main__":
    main()
