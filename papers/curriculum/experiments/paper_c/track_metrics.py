#!/usr/bin/env python
"""Claim-D track metrics (M1-M8): search versus homing on MARLIN platform tracks.

Pure numpy (no MARLIN, gym or torch import). Reads tracks from

(a) the gate-evaluation records written during training,
    ``experiments/paper_b/results/v32/<experiment>/seed_<s>/stage_<i>_<name>/eval_episodes/step_*.json``
    (``episodes[]`` with ``seed, source_m, track_m, snr_db, reward, outcome, steps``; macOS ``._*``
    sidecars are skipped). The site of a multi-site stage is recovered from the episode seed exactly as
    ``MultiSiteOcean.resample_ssp`` draws it (src/marlin/ocean/multisite.py:116-118) and checked against
    the recorded source x, y (src/marlin/env/marlin_env.py:575-582);
(b) the JSON written by ``experiments/paper_c/evaluate_tracks.py`` (real, blind = "B" and mask modes).

Index conventions (one for both sources). ``pos[k]`` is the platform position after step k, ``pos[0]`` the
reset position; ``snr[k-1]`` is the reading taken at ``pos[k]``. Gate files store ``track_m[0..T-1]`` and
``snr_db[0..T-1]``: ``snr_db[i]`` is the reading at ``track_m[i+1]`` and the terminal position is missing
(src/marlin/training/curriculum.py:236-242), so a gate episode has ``terminal_missing = True``.

Metrics per episode (definitions from the claim-D specification):
  M1 contact indices K0 (first SNR > 0 dB, the first non-zero observation entry), K (first SNR > 10 dB),
     K_s (first k with >= 3 of readings k..k+4 above 10 dB), contact share, d_K (3-D range at K).
  M2 plan coverage POD_B(t) on a 250 m grid with the 3-D capture disc and the episode prior
     p(s | start) ~ 1[s in box] 1[|s-start| >= d_min] / A(s); POD_865 (completeness over the whole
     capture window, steps 1..865; POD_864 is kept for reference), RMST_prior, hit_B (first passage
     within 3 km on steps 1..865). On a B track this is the blind plan's coverage; on a real track it is
     only descriptive.
  M3 boustrophedon index BI (frozen geomclass constants), BI_wall, lane spacing S-hat (lane axis per
     track), spacing CV, S-hat/W, BI at DP eps 750 and 1000 m, and BI / label / GRID+ under three
     sensitivity variants of the U-turn pair rule beside the frozen one: tolerance 20 and 25 deg (the
     frozen 22.5 deg is exactly one heading bin, so one-bin-off return lanes are decided by it) and the
     connector rule relaxed to 0 legs ('noconn': a chevron sweep's lanes are adjacent DP legs).
  M4 strategy label from the frozen rule tree (window 864 steps), GRID+ = GRID and POD_865 >= 0.8.
  M5 bearing alignment H on 1.5 km chords over w = min(T, 100) steps after dropping wall-clipped steps,
     H_post after K_s, range monotonicity over the whole track, over the H window and after K_s (H
     measures direct homing only: a tacking or casting homer closes range on most steps at low H), and
     the dive depth over the H window; matched-window H for paired site contrasts.
  M6 Delta_deaf = success(real) - hit_B on the same episodes, exact McNemar (needs a real and a B file).
  M7 Wilson CI, Kaplan-Meier arrival curve censored at 866 (arrivals on steps 1..865), RMST_actual =
     mean min(T, 865), share of arrivals after step 200, I_LE against a LawnmowerFixed reference and the
     recomputed oracle T_or = ceil((d0-3000)/500).
  M8 clip fraction (< 444 m horizontal steps), edge fraction (< 2.5 km from a wall), cross-site identity
     of B tracks over steps 1-400.

Usage:
  python -I experiments/paper_c/track_metrics.py --selftest [--classifier-check 30 2026]
  python -I experiments/paper_c/track_metrics.py --gate <stage dir> [<stage dir> ...] --tag gate_s44
  python -I experiments/paper_c/track_metrics.py --tracks <evaluate_tracks json> [...] --tag pg_s44 \
      [--lm-ref <policy_id>] [--anchor-ref <policy_id> ...] [--allow-partial]
  python -I experiments/paper_c/track_metrics.py --paper-a-rows experiments/paper_a/output/transfer_sites/rows_<slug>.pkl
Track files whose status is not 'ok' or that carry pairing mismatches, and episodes cut by --max-steps,
are excluded (counts recorded in the summary) unless --allow-partial is given.
Outputs go to experiments/paper_c/output/behaviour/<tag>_{episodes,summary}.json.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import re
import sys
import tempfile
import time
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT_DIR = HERE / "output" / "behaviour"
CALIB_GLOB = str(HERE / "output" / "pl_calibration_rd_{site}_15hz_rd.json")
PROTOTYPE = HERE / "geomclass.py"   # the prototype of the classifier; not shipped, and the check against it is skipped

# ── environment geometry (experiments/paper_b/env_config_atl3_envobs.json) ────────────────────────
STEP_M = 500.0                 # 1 m/s x 500 s (config lines 42, 100)
N_HEAD = 16                    # absolute headings from +x, 22.5 deg (src/marlin/entities/movement.py:95-159)
CAPTURE_M = 3000.0             # termination.min_range_m (config line 98), 3-D range (src/marlin/env/state.py:63-70)
N_BATTERY = 864                # 120 h / 500 s: the frozen classifier window (steps 1..864 of the B track)
# Capture window. The battery runs out on step 865 (every battery_exhausted held-out episode has 865 steps),
# but the termination test checks reached_source BEFORE the battery (src/marlin/env/termination.py:38-49),
# so a real arrival on step 865 is possible (e.g. s45_R3_north_sea_eval_rd_lag90 ep 88). Capture is
# therefore tested on steps 1..K_LAST = 865 (first_passage, first_cover_times, pod_curve, POD_865), a
# censored episode gets CENSOR = 866 (never equal to a real arrival step), and every restricted mean uses
# tau = K_LAST: RMST_actual = mean min(T, 865), RMST_prior = sum_{t=0}^{864} (1 - POD_B(t)) = E[min(T, 865)].
K_LAST = 865
CENSOR = K_LAST + 1
RMST_TAU = K_LAST
DET_DB = 10.0                  # strict SNR > threshold (src/marlin/entities/sensor.py:80)
CLIP_M = 0.9 * STEP_M * math.cos(math.radians(9.0))   # 444.4 m: shorter steps were clipped at a wall
EDGE_M = 2500.0
GRID_CELL_M = 250.0
MARGIN_FRAC = 0.05             # source and start box (src/marlin/env/marlin_env.py:569-610)
SOURCE_FIXED_DEPTH_M = 500.0   # source random_depth_m; half the water where shallower (marlin_env.py:50, 666-681)
SOURCE_SHALLOW_FRACTION = 0.5
H_WINDOW = 100
H_MIN_WINDOW = 12
CHORD_M = 1500.0
POD_GRIDPLUS = 0.8
IDENTITY_STEPS = 400

SITE_CLASS = {"north_sea": "shallow", "persian_gulf": "shallow", "yellow_sea": "shallow", "celtic_sea": "shelf",
              "grand_banks": "shelf", "nw_australia": "shelf", "atl3": "deep", "ne_pacific": "deep", "indian_ocean": "deep"}
# Detectable share of the field at 15 Hz, PL <= 90 dB (pl_calibration_rd_<site>_15hz_rd.json 'field' rows).
DETECTABLE_15HZ = {"persian_gulf": 0.018, "north_sea": 0.071, "yellow_sea": 0.083, "grand_banks": 0.537,
                   "indian_ocean": 0.783, "ne_pacific": 0.809, "atl3": 0.824, "nw_australia": 0.902, "celtic_sea": 0.996}


def site_extent(site: str | None) -> tuple[float, float]:
    """Domain extent (m) of a site, from its PL calibration file; 44 x 44 km when unknown."""
    if site:
        f = Path(CALIB_GLOB.format(site=site))
        if f.exists():
            try:
                x, y = json.loads(f.read_text())["domain_km"]
                return float(x) * 1000.0, float(y) * 1000.0
            except (KeyError, ValueError, TypeError):
                pass
        if site == "celtic_sea":
            return 43_000.0, 45_000.0
    return 44_000.0, 44_000.0


def start_min_dist(X: float, Y: float, min_range: float = CAPTURE_M) -> float:
    """Start exclusion radius max(3 min_range, 0.25 min(X, Y)) (marlin_env.py:593-596)."""
    return max(3.0 * min_range, 0.25 * min(X, Y))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# >>> FROZEN CLASSIFIER >>> ------------------------------------------------------------------------
# Copied from the claim-D prototype geomclass.py (scratchpad claimD/geomclass.py, constants at :341-342).
# Changes: (1) the stale comment of geomclass.py:363 is corrected; (2) the 44 km box constant BOX is a
# parameter (X, Y) so the Celtic Sea (43 x 45 km) gets its own geometry; every rule, threshold and
# constant is unchanged, and --selftest checks the labels and features against the prototype file when
# it is present. The SHA-256 of this block is printed by --selftest and stored in every output.
STEP = 500.0
NH = 16
RC = 3_000.0
CELL = 250.0
MIN_WINDOW = 400  # pre-registered: GRID recall 0.16 at 250 steps, 0.87 at 400, 0.99 at 864
SMOOTH_K = 7
DP_EPS = 2000.0


def douglas_peucker(pts, eps):
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        L = np.hypot(*ab)
        seg = pts[i + 1: j] - a
        d = np.hypot(seg[:, 0], seg[:, 1]) if L < 1e-9 else np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0]) / L
        k = int(np.argmax(d))
        if d[k] > eps:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return pts[keep]


def legs_of(tr, eps=750.0):
    v = douglas_peucker(tr, eps)
    seg = np.diff(v, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    ok = lens > 1e-6
    v0 = v[:-1][ok]
    seg, lens = seg[ok], lens[ok]
    return v0, seg, lens


def boustrophedon(v0, seg, lens, min_leg=5000.0, max_conn=2):
    dirs = seg / lens[:, None]
    long_idx = [i for i in range(len(seg)) if lens[i] >= min_leg]
    in_turn, spacings = set(), []
    for ii, i in enumerate(long_idx):
        for j in long_idx[ii + 1:]:
            if j - i - 1 > max_conn:
                break
            if j - i - 1 < 1:
                continue
            if lens[i + 1: j].sum() > 0.5 * min(lens[i], lens[j]):
                continue
            if np.dot(dirs[i], dirs[j]) > -math.cos(math.radians(22.5)):
                continue
            u = dirs[i]
            a, b = v0[i], v0[i] + seg[i]
            c, d = v0[j], v0[j] + seg[j]
            nrm = np.array([-u[1], u[0]])
            off = abs(np.dot((c + d) / 2 - (a + b) / 2, nrm))
            pc = sorted([np.dot(c - a, u), np.dot(d - a, u)])
            ov = max(0.0, min(lens[i], pc[1]) - max(0.0, pc[0])) / min(lens[i], lens[j])
            if ov >= 0.5 and off >= 1000.0:
                in_turn |= {i, j}
                spacings.append(off)
    tot = lens[long_idx].sum() if long_idx else 0.0
    bi = float(lens[list(in_turn)].sum() / tot) if tot > 0 and in_turn else 0.0
    cv = float(np.std(spacings) / np.mean(spacings)) if len(spacings) >= 2 else np.nan
    med = float(np.median(spacings)) if spacings else np.nan
    return bi, cv, med, len(long_idx), len(spacings)


def coverage_series(tr, rho=RC, X=44_000.0, Y=44_000.0):
    nx, ny = int(round(X / CELL)), int(round(Y / CELL))
    GX, GY = np.meshgrid((np.arange(nx) + 0.5) * CELL, (np.arange(ny) + 0.5) * CELL, indexing="ij")
    cov = np.zeros((nx, ny), bool)
    r = int(math.ceil(rho / CELL))
    new = np.zeros(len(tr))
    tot = 0
    for k, (x, y) in enumerate(tr):
        i, j = int(min(x, X - 1) / CELL), int(min(y, Y - 1) / CELL)
        i0, i1, j0, j1 = max(0, i - r), min(nx, i + r + 1), max(0, j - r), min(ny, j + r + 1)
        disc = (GX[i0:i1, j0:j1] - x) ** 2 + (GY[i0:i1, j0:j1] - y) ** 2 <= rho * rho
        blk = cov[i0:i1, j0:j1]
        add = disc & ~blk
        tot += int(add.sum())
        blk |= disc
        new[k] = tot
    return cov, new * CELL * CELL, GX, GY


def features(tr, start, window, X=44_000.0, Y=44_000.0, dp_eps=DP_EPS):
    tr = tr[: window + 1]
    d = np.diff(tr, axis=0)
    ell = np.hypot(d[:, 0], d[:, 1])
    valid = ell > 0.9 * STEP * math.cos(math.radians(9))
    th = np.arctan2(d[valid, 1], d[valid, 0])
    L = float(ell.sum())
    f = {"n": len(d), "clip_frac": float(1 - valid.mean())}
    near = np.minimum.reduce([tr[:, 0], tr[:, 1], X - tr[:, 0], Y - tr[:, 1]])
    f["wall_frac"] = float(np.mean(near < 1000.0))
    phi = wrap(np.diff(th))
    bins = np.round(phi / (2 * np.pi / NH)).astype(int) % NH
    pr = np.bincount(bins, minlength=NH) / max(1, len(bins))
    f["H_turn_bits"] = float(-(pr[pr > 0] * np.log2(pr[pr > 0])).sum())
    for m in (1, 2, 4):
        f[f"R{m}"] = float(abs(np.mean(np.exp(1j * m * th)))) if len(th) else np.nan
    f["straightness"] = float(np.hypot(*(tr[-1] - tr[0])) / L) if L > 0 else np.nan
    f["edge_frac"] = float(np.mean(near < 2500.0))
    # legs, on a SMOOTH_K = 7-step running mean (robust to single off-heading steps), Douglas-Peucker eps DP_EPS = 2 km
    k5 = SMOOTH_K
    if len(tr) > k5:
        ker = np.ones(k5) / k5
        sm = np.stack([np.convolve(tr[:, 0], ker, mode="valid"), np.convolve(tr[:, 1], ker, mode="valid")], 1)
        sm = np.vstack([tr[:1], sm, tr[-1:]])
    else:
        sm = tr
    v0, seg, lens = legs_of(sm, eps=dp_eps)
    bi, cv, med, nlong, npairs = boustrophedon(v0, seg, lens)
    f.update(BI=bi, lane_cv=cv, lane_km=med / 1000 if med == med else np.nan, n_long=nlong, n_uturn=npairs)
    f["long_frac"] = float(lens[lens >= 5000].sum() / max(L, 1.0))
    # leg-level turns between consecutive legs >= 2 km
    keep = lens >= 2000.0
    if keep.sum() >= 3:
        hd = np.arctan2(seg[keep, 1], seg[keep, 0])
        tv = wrap(np.diff(hd))
        sig = tv[np.abs(tv) > math.radians(30)]
        f["leg_chirality"] = float(abs(np.mean(np.sign(sig)))) if len(sig) >= 2 else np.nan
        f["n_sig_turns"] = int(len(sig))
        sg = np.sign(sig)
        runfrac = 0.0
        if len(sg):
            runs, cur = [], 1
            for a_, b_ in zip(sg[:-1], sg[1:]):
                if a_ == b_:
                    cur += 1
                else:
                    runs.append(cur)
                    cur = 1
            runs.append(cur)
            runfrac = float(sum(r for r in runs if r >= 4) / len(sg))
        f["run4_frac"] = runfrac
        # two-sided sign test p-value for turn-sign consistency
        npos = int((sig > 0).sum()); nn = len(sig); kmax = max(npos, nn - npos)
        f["chir_p"] = float(min(1.0, 2 * sum(comb(nn, j) for j in range(kmax, nn + 1)) / 2 ** nn)) if nn else 1.0
        f["leg_rev_frac"] = float(np.mean(np.abs(tv) > math.radians(150)))
        f["leg_right_frac"] = float(np.mean(np.abs(np.abs(tv) - np.pi / 2) < math.radians(30)))
    else:
        f["leg_chirality"] = f["leg_rev_frac"] = f["leg_right_frac"] = np.nan
        f["n_sig_turns"] = 0; f["chir_p"] = 1.0; f["run4_frac"] = 0.0
    # coverage (2-D disc, no 1/A weighting: the prototype's descriptive POD, not the M2 POD_B)
    cov, A, GX, GY = coverage_series(tr, X=X, Y=Y)
    m = MARGIN_FRAC
    in_src = (GX >= m * X) & (GX <= X - m * X) & (GY >= m * Y) & (GY <= Y - m * Y)
    prior = in_src & ((GX - start[0]) ** 2 + (GY - start[1]) ** 2 >= start_min_dist(X, Y) ** 2)
    f["coverage_eff"] = float(A[-1] / min(X * Y, 2 * RC * L + math.pi * RC * RC))
    f["POD_prior"] = float((cov & prior).sum() / max(1, prior.sum()))
    # coverage growth exponent over the second half of the window
    t = np.arange(1, len(A))
    sel = t >= max(10, len(A) // 4)
    f["cov_beta"] = float(np.polyfit(np.log(t[sel]), np.log(np.maximum(A[1:][sel], 1.0)), 1)[0]) if sel.sum() > 5 else np.nan
    # revisit fraction
    if len(tr) > 11:
        D = np.hypot(tr[:, None, 0] - tr[None, :, 0], tr[:, None, 1] - tr[None, :, 1])
        idx = np.arange(len(tr))
        mask = idx[None, :] < (idx[:, None] - 10)
        Dm = np.where(mask, D, np.inf)
        f["revisit_frac"] = float(np.mean(Dm[11:].min(axis=1) < 1000.0))
    else:
        f["revisit_frac"] = np.nan
    # radial monotonicity from the start and from the domain centre (spirals)
    rs = np.hypot(*(tr - tr[0]).T)
    rcn = np.hypot(*(tr - np.array([X / 2, Y / 2])).T)
    k = np.arange(len(tr))
    # returns to the start (datum) after having been > 5 km away
    away, nret = False, 0
    for r_ in rs:
        if r_ > 5000.0:
            away = True
        elif r_ < 1500.0 and away:
            nret += 1
            away = False
    f["datum_returns"] = nret
    f["rad_start_rho"] = float(np.corrcoef(np.argsort(np.argsort(rs)), k)[0, 1]) if np.std(rs) > 0 else np.nan
    f["rad_centre_rho"] = float(np.corrcoef(np.argsort(np.argsort(rcn)), k)[0, 1]) if np.std(rcn) > 0 else np.nan
    return f


def classify(f):
    """Pre-registered rule tree (thresholds frozen on the synthetic library)."""
    if f["n"] < MIN_WINDOW:
        return "SHORT"
    if f["clip_frac"] >= 0.30:
        return "PINNED"  # held at a wall or corner: fixed-heading transit / boundary hold
    if f["BI"] >= 0.40 and f["n_uturn"] >= 2:
        return "GRID"
    if f["edge_frac"] >= 0.70:
        return "WALL"
    if (f["datum_returns"] >= 3 and f["n_long"] >= 4) or (f["n_sig_turns"] >= 8 and f["run4_frac"] >= 0.7):
        return "LOOP" if f["revisit_frac"] <= 0.5 else "ORBIT"
    if f["straightness"] >= 0.8:
        return "STRAIGHT"
    if f["revisit_frac"] >= 0.45:
        return "DIFFUSIVE"
    return "RANDOM"
# <<< FROZEN CLASSIFIER <<< ------------------------------------------------------------------------


def classifier_sha256() -> str:
    src = Path(__file__).read_text()
    a, b = src.index("# >>> FROZEN CLASSIFIER >>>"), src.index("# <<< FROZEN CLASSIFIER <<<")
    return hashlib.sha256(src[a:b].encode()).hexdigest()


def file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


# ── M3 extensions: the U-turn pairs themselves (BI_wall, lane axis per track) ──────────────────────
def smoothed_legs(tr, eps=DP_EPS):
    if len(tr) > SMOOTH_K:
        ker = np.ones(SMOOTH_K) / SMOOTH_K
        sm = np.stack([np.convolve(tr[:, 0], ker, mode="valid"), np.convolve(tr[:, 1], ker, mode="valid")], 1)
        sm = np.vstack([tr[:1], sm, tr[-1:]])
    else:
        sm = tr
    return legs_of(sm, eps=eps)


UTURN_TOL_DEG = 22.5            # frozen antiparallel tolerance (geomclass.py; exactly one heading bin)
UTURN_TOL_SENS = (20.0, 25.0)   # sensitivity values reported beside the frozen one
# label variants reported beside the frozen label: (key, tolerance deg, minimum connector legs)
SENS_VARIANTS = (("tol20", 20.0, 1), ("tol25", 25.0, 1), ("noconn", UTURN_TOL_DEG, 0))


def uturn_pairs(v0, seg, lens, min_leg=5000.0, max_conn=2, tol_deg: float = UTURN_TOL_DEG, min_conn: int = 1):
    """The pairs of boustrophedon() (same tests, same order), returned as (i, j, offset_m). tol_deg is
    the antiparallel tolerance: the frozen 22.5 deg reproduces boustrophedon() exactly; 20 and 25 deg
    are the sensitivity values (two legs one heading bin off antiparallel, 157.5 deg apart, sit exactly
    on the frozen threshold: bin 4 against bin 11 gives dot = -0.9238795325112868 against
    -cos(22.5 deg) = -0.9238795325112867, accepted by one ulp). min_conn is the minimum number of
    connector legs between the paired lanes: the frozen 1, or 0 for the connector-rule sensitivity (a
    chevron sweep's short cross-over is absorbed by the 7-step smoothing and DP, so its lanes, about
    163 deg apart after smoothing, are adjacent legs and the frozen rule never pairs them)."""
    dirs = seg / lens[:, None]
    cos_tol = math.cos(math.radians(tol_deg))
    long_idx = [i for i in range(len(seg)) if lens[i] >= min_leg]
    pairs = []
    for ii, i in enumerate(long_idx):
        for j in long_idx[ii + 1:]:
            if j - i - 1 > max_conn:
                break
            if j - i - 1 < min_conn:
                continue
            if lens[i + 1: j].sum() > 0.5 * min(lens[i], lens[j]):
                continue
            if np.dot(dirs[i], dirs[j]) > -cos_tol:
                continue
            u = dirs[i]
            a, b = v0[i], v0[i] + seg[i]
            c, d = v0[j], v0[j] + seg[j]
            nrm = np.array([-u[1], u[0]])
            off = abs(np.dot((c + d) / 2 - (a + b) / 2, nrm))
            pc = sorted([np.dot(c - a, u), np.dot(d - a, u)])
            ov = max(0.0, min(lens[i], pc[1]) - max(0.0, pc[0])) / min(lens[i], lens[j])
            if ov >= 0.5 and off >= 1000.0:
                pairs.append((i, j, float(off)))
    return long_idx, pairs


def bi_from_pairs(lens, long_idx, pairs) -> float:
    tot = lens[long_idx].sum() if long_idx else 0.0
    in_turn = {i for i, j, _ in pairs} | {j for i, j, _ in pairs}
    return float(lens[list(in_turn)].sum() / tot) if tot > 0 and in_turn else 0.0


def tolerance_sensitivity(xy_win, f: dict, pod: float) -> dict:
    """BI, U-turn count, label and GRID+ under the sensitivity variants of the U-turn pair rule: the
    antiparallel tolerance at 20 and 25 deg (frozen 22.5), and the connector rule relaxed to 0 legs
    ('noconn', for chevron sweeps); the frozen rule tree is re-applied with only BI and n_uturn replaced."""
    out = {}
    v0, seg, lens = smoothed_legs(xy_win, DP_EPS)
    for t, tol, min_conn in SENS_VARIANTS:
        if len(lens) == 0:
            bi, npairs = 0.0, 0
        else:
            long_idx, pairs = uturn_pairs(v0, seg, lens, tol_deg=tol, min_conn=min_conn)
            bi, npairs = bi_from_pairs(lens, long_idx, pairs), len(pairs)
        lab = classify({**f, "BI": bi, "n_uturn": npairs})
        out[f"BI_{t}"], out[f"n_uturn_{t}"], out[f"label_{t}"] = bi, npairs, lab
        out[f"grid_plus_{t}"] = bool(lab == "GRID" and pod >= POD_GRIDPLUS)
    return out


def wall_leg(a, b, X, Y, tol=1000.0) -> bool:
    """Both ends of the leg within tol of the same wall: a leg running along the boundary."""
    return any(f(a) < tol and f(b) < tol for f in (lambda p: p[0], lambda p: p[1], lambda p: X - p[0], lambda p: Y - p[1]))


def lane_metrics(tr, X, Y, W_m, eps=DP_EPS) -> dict:
    v0, seg, lens = smoothed_legs(tr, eps)
    if len(lens) == 0:
        return {"BI_check": 0.0, "BI_wall": 0.0, "S_hat_km": np.nan, "S_cv": np.nan, "S_hat_over_W": np.nan,
                "lane_axis_deg": np.nan, "n_pairs_nonwall": 0}
    long_idx, pairs = uturn_pairs(v0, seg, lens)
    in_turn = {i for i, j, _ in pairs} | {j for i, j, _ in pairs}
    bi = bi_from_pairs(lens, long_idx, pairs)
    wl = {i for i in long_idx if wall_leg(v0[i], v0[i] + seg[i], X, Y)}
    nw_long = [i for i in long_idx if i not in wl]
    nw_pairs = [(i, j, o) for i, j, o in pairs if i not in wl and j not in wl]
    tot_nw = lens[nw_long].sum() if nw_long else 0.0
    in_nw = {i for i, j, _ in nw_pairs} | {j for i, j, _ in nw_pairs}
    bi_wall = float(lens[list(in_nw)].sum() / tot_nw) if tot_nw > 0 and in_nw else 0.0
    out = {"BI_check": bi, "BI_wall": bi_wall, "n_pairs_nonwall": len(nw_pairs)}
    if pairs:
        # lane axis per track: length-weighted axial (doubled-angle) mean direction of the paired legs
        idx = sorted(in_turn)
        ang = np.arctan2(seg[idx, 1], seg[idx, 0])
        z = np.sum(lens[idx] * np.exp(2j * ang))
        axis = 0.5 * np.angle(z)
        u = np.array([math.cos(axis), math.sin(axis)])
        nrm = np.array([-u[1], u[0]])
        offs = []
        for i, j, _ in pairs:
            ci = v0[i] + 0.5 * seg[i]
            cj = v0[j] + 0.5 * seg[j]
            offs.append(abs(float(np.dot(cj - ci, nrm))))
        offs = np.array(offs)
        s_hat = float(np.median(offs))
        out.update(S_hat_km=s_hat / 1000.0, S_cv=float(np.std(offs) / np.mean(offs)) if len(offs) >= 2 and np.mean(offs) > 0 else np.nan,
                   S_hat_over_W=s_hat / W_m if W_m > 0 else np.nan, lane_axis_deg=float(np.degrees(axis) % 180.0))
    else:
        out.update(S_hat_km=np.nan, S_cv=np.nan, S_hat_over_W=np.nan, lane_axis_deg=np.nan)
    return out


# ── M2: plan coverage under the task prior ──────────────────────────────────────────────────────────
class Prior:
    """The episode prior on a 250 m grid: source uniform in the 5 % margin box, start drawn in the same
    box at >= d_min from the source by rejection (marlin_env.py:569-610), so
    p(s | start) ~ 1[s in box] 1[|s - start| >= d_min] / A(s) with A(s) the start-box area >= d_min from s."""

    _cache: dict = {}

    def __init__(self, X: float, Y: float, d_min: float, cell: float = GRID_CELL_M):
        self.X, self.Y, self.d_min, self.cell = X, Y, d_min, cell
        self.nx, self.ny = int(round(X / cell)), int(round(Y / cell))
        gx, gy = (np.arange(self.nx) + 0.5) * cell, (np.arange(self.ny) + 0.5) * cell
        self.GX, self.GY = np.meshgrid(gx, gy, indexing="ij")
        m = MARGIN_FRAC
        self.in_box = (self.GX >= m * X) & (self.GX <= X - m * X) & (self.GY >= m * Y) & (self.GY <= Y - m * Y)
        R = int(math.ceil(d_min / cell))
        di, dj = np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1), indexing="ij")
        disc = ((di * cell) ** 2 + (dj * cell) ** 2 < d_min ** 2).astype(float)
        shape = (self.nx + 2 * R, self.ny + 2 * R)
        conv = np.fft.irfft2(np.fft.rfft2(self.in_box.astype(float), shape) * np.fft.rfft2(disc, shape), shape)
        near = np.rint(conv[R:R + self.nx, R:R + self.ny])
        area = (self.in_box.sum() - near) * cell * cell
        self.inv_A = np.where(self.in_box & (area > 0), 1.0 / np.maximum(area, 1.0), 0.0)

    @classmethod
    def get(cls, X, Y, d_min):
        key = (round(X), round(Y), round(d_min))
        if key not in cls._cache:
            cls._cache[key] = cls(X, Y, d_min)
        return cls._cache[key]

    def weights(self, start_xy, inverse_area: bool = True) -> np.ndarray:
        far = (self.GX - start_xy[0]) ** 2 + (self.GY - start_xy[1]) ** 2 >= self.d_min ** 2
        w = (self.inv_A if inverse_area else self.in_box.astype(float)) * far
        s = w.sum()
        return w / s if s > 0 else w


def _near_sum(prior: Prior, g: np.ndarray) -> np.ndarray:
    """sum_i 1[|i - j| < d_min] g(i) for every grid cell j, by FFT with the kernel of Prior.__init__."""
    R = int(math.ceil(prior.d_min / prior.cell))
    di, dj = np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1), indexing="ij")
    disc = ((di * prior.cell) ** 2 + (dj * prior.cell) ** 2 < prior.d_min ** 2).astype(float)
    shape = (prior.nx + 2 * R, prior.ny + 2 * R)
    conv = np.fft.irfft2(np.fft.rfft2(g, shape) * np.fft.rfft2(disc, shape), shape)
    return conv[R:R + prior.nx, R:R + prior.ny]


def prior_identity(prior: Prior, cover: np.ndarray) -> dict:
    """Exact check of the M2 prior on the grid (no Monte Carlo noise). Under the episode generator (source
    uniform on the box cells, then start uniform on the box cells >= d_min from it), the start marginal is
    p(j) = (1/N) sum_i far(i, j) / n_far(i), and for any covered set C the identity
    sum_j p(j) POD(j; C) = P(s in C) = |C & box| / N holds for the 1/A(s)-weighted conditional and fails
    for the unweighted one. Returns both errors, so the check resolves weighted against unweighted."""
    box = prior.in_box.astype(float)
    c = cover.astype(float) * box
    invA = prior.inv_A
    D = invA.sum() - _near_sum(prior, invA)                       # sum_i far(i, j) / A(i)
    NC = (invA * c).sum() - _near_sum(prior, invA * c)
    M = box.sum() - _near_sum(prior, box)                         # unweighted: number of far box cells
    MC = c.sum() - _near_sum(prior, c)
    p = np.where(prior.in_box, D, 0.0) * prior.cell ** 2 / box.sum()
    sel = prior.in_box & (D > 0)
    pod_w = np.where(sel, NC / np.where(D > 0, D, 1.0), 0.0)
    pod_u = np.where(sel & (M > 0), MC / np.where(M > 0, M, 1.0), 0.0)
    truth = float(c.sum() / box.sum())
    e_w, e_u = float((p * pod_w).sum()), float((p * pod_u).sum())
    return {"truth": truth, "weighted": e_w, "unweighted": e_u, "err_weighted": e_w - truth, "err_unweighted": e_u - truth,
            "start_marginal_sum": float(p.sum()), "max_abs_pod_diff": float(np.max(np.abs(pod_w - pod_u)[sel])),
            "_pod_w": pod_w}


def zsrc_grid(water_m: np.ndarray | None, fixed: float = SOURCE_FIXED_DEPTH_M) -> np.ndarray | None:
    if water_m is None:
        return None
    return np.minimum(fixed, SOURCE_SHALLOW_FRACTION * np.asarray(water_m, float))


def first_cover_times(pos: np.ndarray, prior: Prior, zsrc, kmax: int = K_LAST, rc: float = CAPTURE_M) -> np.ndarray:
    """Per grid cell, the first k <= kmax at which pos[k] is within the 3-D capture sphere of a source
    there (horizontal distance < sqrt(rc^2 - (z_k - z_src(s))^2)); kmax + 1 where never."""
    tc = np.full((prior.nx, prior.ny), kmax + 1, dtype=np.int32)
    r = int(math.ceil(rc / prior.cell))
    seen = set()
    zgrid = isinstance(zsrc, np.ndarray)
    for k in range(min(len(pos), kmax + 1)):
        x, y, z = float(pos[k, 0]), float(pos[k, 1]), float(pos[k, 2])
        key = (round(x, 1), round(y, 1), round(z, 1))
        if key in seen:
            continue
        seen.add(key)
        i = min(max(int(x / prior.cell), 0), prior.nx - 1)
        j = min(max(int(y / prior.cell), 0), prior.ny - 1)
        i0, i1, j0, j1 = max(0, i - r), min(prior.nx, i + r + 1), max(0, j - r), min(prior.ny, j + r + 1)
        dz = z - (zsrc[i0:i1, j0:j1] if zgrid else float(zsrc))
        d2 = (prior.GX[i0:i1, j0:j1] - x) ** 2 + (prior.GY[i0:i1, j0:j1] - y) ** 2
        cov = d2 < rc * rc - dz * dz
        blk = tc[i0:i1, j0:j1]
        np.copyto(blk, k, where=cov & (blk > k))
    return tc


def pod_curve(pos, start_xy, prior: Prior, zsrc, kmax: int = K_LAST, inverse_area: bool = True) -> np.ndarray:
    """POD_B(t) for t = 0..kmax (default kmax = 865, the last step on which capture can happen)."""
    tc = first_cover_times(pos, prior, zsrc, kmax)
    w = prior.weights(start_xy, inverse_area)
    sel = (w > 0) & (tc <= kmax)
    return np.cumsum(np.bincount(tc[sel], weights=w[sel], minlength=kmax + 1)[: kmax + 1])


def first_passage(pos, src, kmax: int = K_LAST, rc: float = CAPTURE_M) -> int | None:
    """First k in 1..kmax with 3-D range < rc (the env's capture test, checked before the battery, so
    kmax = 865 includes the battery step), or None."""
    if len(pos) < 2:
        return None
    d = np.linalg.norm(pos[1: kmax + 1] - np.asarray(src)[None, :], axis=1)
    hit = np.flatnonzero(d < rc)
    return int(hit[0]) + 1 if len(hit) else None


def sweep_width(dz: float, rc: float = CAPTURE_M) -> float:
    return 2.0 * math.sqrt(max(rc * rc - dz * dz, 0.0))


# ── M1 / M5 / M8 ────────────────────────────────────────────────────────────────────────────────────
def contact_indices(snr: np.ndarray) -> dict:
    """K0, K, K_s as post-step indices (k >= 1); snr[k-1] is the reading after step k."""
    snr = np.asarray(snr, float)
    T = len(snr)
    sig = np.flatnonzero(snr > 0.0)
    det_mask = snr > DET_DB
    det = np.flatnonzero(det_mask)
    K0 = int(sig[0]) + 1 if len(sig) else None
    K = int(det[0]) + 1 if len(det) else None
    Ks = None
    for i in det:
        if det_mask[i: i + 5].sum() >= 3:
            Ks = int(i) + 1
            break
    return {"K0": K0, "K": K, "K_s": Ks, "n_detected": int(det_mask.sum()), "n_signal": int(len(sig)),
            "contact_share": float(det_mask.mean()) if T and np.isfinite(snr).any() else np.nan}


def valid_steps(pos_xy: np.ndarray) -> np.ndarray:
    d = np.diff(pos_xy, axis=0)
    return np.hypot(d[:, 0], d[:, 1]) >= CLIP_M


def chords(pts: np.ndarray, L: float = CHORD_M) -> np.ndarray:
    out = [pts[0]]
    for q in pts[1:]:
        if np.hypot(*(q - out[-1])) >= L:
            out.append(q)
    return np.array(out)


def homing_index(pos_xy: np.ndarray, src_xy, L: float = CHORD_M) -> float:
    """Mean cos(chord heading - bearing to the source) on L-chords, wall-clipped steps dropped."""
    if len(pos_xy) < 2:
        return np.nan
    v = valid_steps(pos_xy)
    pts = np.vstack([pos_xy[:1], pos_xy[1:][v]])
    rd = chords(pts, L)
    if len(rd) < 2:
        return np.nan
    d = np.diff(rd, axis=0)
    th = np.arctan2(d[:, 1], d[:, 0])
    br = np.arctan2(src_xy[1] - rd[:-1, 1], src_xy[0] - rd[:-1, 0])
    return float(np.mean(np.cos(wrap(th - br))))


def cross_site_identity(a_xy: np.ndarray, b_xy: np.ndarray, n: int = IDENTITY_STEPS) -> float:
    """Mean distance from each of a's positions 1..n to b's positions 1..n, symmetrised."""
    A, B = a_xy[1: n + 1], b_xy[1: n + 1]
    if len(A) == 0 or len(B) == 0:
        return np.nan
    D = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
    return float(0.5 * (D.min(axis=1).mean() + D.min(axis=0).mean()))


def oracle_steps(d0_m: float, rc: float = CAPTURE_M) -> int:
    return max(1, int(math.ceil(max(d0_m - rc, 0.0) / STEP_M)))


def tercile(d0_m: float) -> str:
    return "11-20" if d0_m < 20_000 else ("20-30" if d0_m < 30_000 else "30+")


# ── statistics ──────────────────────────────────────────────────────────────────────────────────────
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(centre - half), float(centre + half))


def boot_ci(x, stat=np.mean, B: int = 10_000, seed: int = 20261024, alpha: float = 0.05) -> list[float]:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    if stat is np.mean:
        s = x[idx].mean(axis=1)
    elif stat is np.median:
        s = np.median(x[idx], axis=1)
    else:
        s = np.array([stat(x[r]) for r in idx])
    return [float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))]


def hier_boot_ci(groups: list, B: int = 10_000, seed: int = 20261024, alpha: float = 0.05, stat=np.mean) -> list[float]:
    """Hierarchical bootstrap: resample groups (seeds), then episodes within each drawn group."""
    groups = [np.asarray([v for v in g if v is not None and np.isfinite(v)], float) for g in groups]
    groups = [g for g in groups if len(g)]
    if len(groups) < 2:
        return boot_ci(groups[0], stat, B, seed, alpha) if groups else [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        gs = rng.integers(0, len(groups), len(groups))
        vals = np.concatenate([groups[g][rng.integers(0, len(groups[g]), len(groups[g]))] for g in gs])
        out[b] = stat(vals)
    return [float(np.quantile(out, alpha / 2)), float(np.quantile(out, 1 - alpha / 2))]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2 * sum(comb(n, j) for j in range(0, k + 1)) / 2 ** n))


def poisson_binomial_interval(p: np.ndarray, alpha: float = 0.05) -> tuple[int, int, float]:
    """Central (1 - alpha) interval of the number of successes of independent Bernoulli(p_i)."""
    pmf = np.array([1.0])
    for q in np.clip(np.asarray(p, float), 0.0, 1.0):
        pmf = np.convolve(pmf, [1.0 - q, q])
    cdf = np.cumsum(pmf)
    lo = int(np.searchsorted(cdf, alpha / 2))
    hi = int(np.searchsorted(cdf, 1 - alpha / 2))
    return lo, hi, float(np.sum(p))


def km_survival(times: np.ndarray, events: np.ndarray, at=(100, 200, 400, K_LAST)) -> dict:
    """Kaplan-Meier survival of the arrival step (events = arrivals, others censored at their time)."""
    t = np.asarray(times, float)
    e = np.asarray(events, bool)
    S, out = 1.0, {}
    ut = np.unique(t[e])
    curve = []
    for u in ut:
        n_at = np.sum(t >= u)
        d = np.sum((t == u) & e)
        S *= 1.0 - d / n_at
        curve.append((float(u), S))
    for a in at:
        s = 1.0
        for u, v in curve:
            if u <= a:
                s = v
        out[str(a)] = float(s)
    return out


# ── loaders ─────────────────────────────────────────────────────────────────────────────────────────
def _slug_from_cache(path: str | None) -> str | None:
    if not path:
        return None
    b = Path(path).name
    m = re.match(r"(.+?)_(train_tb|eval_tb|pool_full)\.npz$", b)
    return m.group(1) if m else None


def _stage_sites(env_cfg: dict) -> list[str | None]:
    oc = env_cfg.get("ocean", {})
    if oc.get("type") == "multisite":
        return [_slug_from_cache((s.get("ssp_mismatch") or {}).get("profile_cache")) for s in oc.get("sites", [])]
    return [_slug_from_cache((oc.get("ssp_mismatch") or {}).get("profile_cache"))]


def recover_site(seed: int, sites: list, source_xy) -> tuple[str | None, float, int]:
    """Site of a gate episode from its seed (multisite.py:116-118), checked on the source x, y."""
    idx = int(np.random.default_rng(seed).integers(len(sites))) if len(sites) > 1 else 0
    site = sites[idx]
    X, Y = site_extent(site)
    g = np.random.default_rng(seed)
    sx = g.uniform(X * MARGIN_FRAC, X * (1 - MARGIN_FRAC))
    sy = g.uniform(Y * MARGIN_FRAC, Y * (1 - MARGIN_FRAC))
    return site, float(math.hypot(sx - source_xy[0], sy - source_xy[1])), idx


def load_gate_stage(stage_dir: Path, last_only: bool = False) -> list[dict]:
    """All recorded gate episodes of one stage, normalised to the common episode record."""
    stage_dir = Path(stage_dir)
    eff = json.loads((stage_dir / "env_config.effective.json").read_text())
    cfg = eff.get("env_config", eff)
    sites = _stage_sites(cfg)
    term = cfg.get("termination", {})
    min_range = float(term.get("min_range_m", CAPTURE_M))
    files = sorted(f for f in glob.glob(str(stage_dir / "eval_episodes" / "step_*.json")) if not Path(f).name.startswith("._"))
    if last_only and files:
        files = files[-1:]
    run_seed = int(eff.get("seed", -1))
    exp = stage_dir.parents[1].name
    label = f"{exp}/seed_{run_seed}/{stage_dir.name}"
    meta = {"prop_mode": cfg.get("propagation", {}).get("mode"), "freq_hz": cfg.get("source", {}).get("frequency_hz"),
            "source_level_db": cfg.get("source", {}).get("source_level_db"), "sites": sites}
    out = []
    for f in files:
        ckpt = int(re.search(r"step_(\d+)\.json", f).group(1))
        for e in json.loads(Path(f).read_text())["episodes"]:
            src = np.asarray(e["source_m"], float)
            site, resid, idx = recover_site(int(e["seed"]), sites, src[:2])
            X, Y = site_extent(site)
            out.append({
                "kind": "gate", "mode": "gate", "label": label, "policy_id": label, "family": stage_dir.name, "run_seed": run_seed,
                "site": site, "site_index": idx, "site_check_m": resid, "X": X, "Y": Y, "d_min": start_min_dist(X, Y, min_range),
                "episode": int(e["episode"]), "ep_seed": int(e["seed"]), "rng_seed": None, "checkpoint": ckpt,
                "pos": np.asarray(e["track_m"], float), "terminal_missing": True,
                "snr": np.asarray([np.nan if v is None else v for v in e["snr_db"]], float), "reset_snr": np.nan,
                "source": src, "reason": e.get("outcome", ""), "success": bool(e.get("success")), "steps": int(e["steps"]),
                "actions": None, "water_grid": None, "meta": meta,
            })
    return out


def load_tracks_file(path: Path, allow_partial: bool = False, info: dict | None = None) -> list[dict]:
    """Episodes of one evaluate_tracks.py file. A file whose status is not 'ok' (an aborted run:
    pairing_mismatch, obs_layout_mismatch, stub_inactive, rss_limit, low_memory) or that lists pairing
    mismatches is excluded whole, and episodes cut by --max-steps are dropped, unless allow_partial.
    What was kept and excluded is written into `info` (a dict supplied by the caller)."""
    d = json.loads(Path(path).read_text())
    info = {} if info is None else info
    status = d.get("status", "ok")
    mism = (d.get("pairing") or {}).get("mismatches") or []
    cut = [e for e in d["episodes"] if e.get("cut_by_max_steps")]
    info.update(file=str(path), status=status, n_file_episodes=len(d["episodes"]), pairing_mismatches=len(mism),
                n_cut_by_max_steps=len(cut), allow_partial=bool(allow_partial), excluded_file=False, n_excluded_episodes=0)
    if not allow_partial:
        if status != "ok" or mism:
            info.update(excluded_file=True, n_excluded_episodes=len(d["episodes"]),
                        excluded_reason=f"status {status}, {len(mism)} pairing mismatch(es)")
            print(f"  EXCLUDED {path}: status {status}, {len(mism)} pairing mismatch(es) (use --allow-partial to keep it)")
            return []
        if cut:
            info["n_excluded_episodes"] = len(cut)
            print(f"  {path}: {len(cut)} episode(s) cut by --max-steps excluded")
    X, Y = d["domain_m"]
    water = None
    if d.get("water_depth_grid"):
        g = d["water_depth_grid"]
        water = np.asarray(g["values_m"], float).reshape(g["nx"], g["ny"])
    src_fixed = float(d.get("source_random_depth_m") or SOURCE_FIXED_DEPTH_M)
    d_min = float(d.get("start_min_dist_m") or start_min_dist(X, Y))
    pid = d["policy_id"]
    m = re.match(r"s(\d+)_(.+)$", pid)
    out = []
    for e in d["episodes"]:
        if e.get("cut_by_max_steps") and not allow_partial:
            continue
        out.append({
            "kind": "tracks", "mode": d["mode"], "label": d["label"], "policy_id": pid,
            "family": m.group(2) if m else pid, "run_seed": int(m.group(1)) if m else None,
            "site": d["site"], "site_index": e.get("site_index"), "site_check_m": 0.0, "X": float(X), "Y": float(Y), "d_min": d_min,
            "episode": int(e["episode"]), "ep_seed": int(e["seed"]), "rng_seed": e.get("rng_seed"), "checkpoint": None,
            "pos": np.asarray(e["pos"], float), "terminal_missing": False, "snr": np.asarray(e["snr"], float),
            "reset_snr": float(e.get("reset_snr_db", np.nan)), "source": np.asarray(e["source_m"], float),
            "reason": e["reason"], "success": bool(e["success"]), "steps": int(e["steps"]),
            "actions": np.asarray(e["action"], int) if e.get("action") is not None else None,
            "water_grid": water, "src_fixed": src_fixed, "obs_file": d.get("obs_file"),
            "obs_key": f"ep{int(e['episode'])}" + ("" if e.get("rng_seed") is None else f"_r{(int(e['rng_seed']) - int(e['episode'])) // 1000}"),
            "snr_idx": d.get("snr_obs_indices"),
            "meta": {k: d.get(k) for k in ("cell", "mode", "freq_hz", "setting", "policy", "ocean_matches_cell", "status")},
        })
    info["n_kept"] = len(out)
    return out


def load_paper_a_rows(path: Path) -> list[dict]:
    """Paper A transfer-site rollouts (experiments/paper_a/output/transfer_sites/rows_<slug>.pkl:
    {ep_seed: {policy: {xy_km, depth_m, source_km, captured, steps, reason}}}). They carry no SNR (K0
    undefined) and a 2-D source, so the source depth is set to the platform's median depth (W = 6 km);
    H, the label, BI and the boundary diagnostics are the usable metrics. Real tracks, not B tracks."""
    import pickle
    eps_by_seed, _secs, _shown = pickle.loads(Path(path).read_bytes())
    slug = re.sub(r"^rows_|\.pkl$", "", Path(path).name)
    X, Y = site_extent(slug)
    out = []
    for ep_seed, pols in eps_by_seed.items():
        for pname, e in pols.items():
            xy = np.asarray(e["xy_km"], float) * 1000.0
            z = np.asarray(e.get("depth_m", np.zeros(len(xy))), float)
            pos = np.column_stack([xy, z[: len(xy)]])
            src = np.array([float(e["source_km"][0]) * 1000.0, float(e["source_km"][1]) * 1000.0, float(np.median(z))])
            pid = f"paperA_{pname}"
            m = re.match(r"seed_(\d+)", str(pname))
            out.append({
                "kind": "paper_a", "mode": "real", "label": f"paper_a/{slug}/{pname}", "policy_id": "paperA_direct",
                "family": "paperA_direct", "run_seed": int(m.group(1)) if m else None, "site": slug, "site_index": None,
                "site_check_m": 0.0, "X": X, "Y": Y, "d_min": start_min_dist(X, Y), "episode": int(ep_seed), "ep_seed": int(ep_seed),
                "rng_seed": None, "checkpoint": None, "pos": pos, "terminal_missing": False,
                "snr": np.full(max(len(pos) - 1, 0), np.nan), "reset_snr": np.nan, "source": src,
                "reason": str(e.get("reason", "")), "success": bool(e.get("captured")), "steps": int(e.get("steps", len(pos) - 1)),
                "actions": None, "water_grid": None, "src_fixed": SOURCE_FIXED_DEPTH_M, "meta": {"policy": pid, "source": str(path)},
            })
    return out


# ── per-episode metrics ─────────────────────────────────────────────────────────────────────────────
def episode_metrics(ep: dict, keep_curve: bool = True) -> dict:
    pos, src, T = ep["pos"], ep["source"], ep["steps"]
    X, Y = ep["X"], ep["Y"]
    start = pos[0]
    d0 = float(math.hypot(start[0] - src[0], start[1] - src[1]))
    r = {k: ep[k] for k in ("kind", "mode", "label", "policy_id", "family", "run_seed", "site", "site_index", "site_check_m",
                            "episode", "ep_seed", "rng_seed", "checkpoint", "reason", "success", "steps", "terminal_missing")}
    r["site_class"] = SITE_CLASS.get(ep["site"])
    r.update(d0_m=d0, start_tercile=tercile(d0), T_or=oracle_steps(d0), arrival_step=T if ep["success"] else CENSOR)
    # M1
    ci = contact_indices(ep["snr"])
    r.update(ci)
    r["reset_snr_db"] = ep.get("reset_snr", np.nan)

    def rng3(k):
        return float(np.linalg.norm(pos[k] - src)) if k is not None and k < len(pos) else np.nan
    r["d_K_m"], r["d_K0_m"] = rng3(ci["K"]), rng3(ci["K0"])
    snr_known = bool(np.isfinite(np.asarray(ep["snr"], float)).any())   # Paper A rollouts carry no SNR
    r["blind_arrival"] = bool(ep["success"] and ci["n_detected"] == 0) if snr_known else None
    r["silent_arrival"] = bool(ep["success"] and ci["n_signal"] == 0) if snr_known else None
    # M2 (coverage of whatever track this is; a plan only on a B track)
    prior = Prior.get(X, Y, ep["d_min"])
    zs = zsrc_grid(ep.get("water_grid"), ep.get("src_fixed", SOURCE_FIXED_DEPTH_M))
    if zs is not None and zs.shape != (prior.nx, prior.ny):
        zs = None
    r["zsrc_model"] = "water_grid" if zs is not None else "episode_source_depth"
    zuse = zs if zs is not None else float(src[2])
    curve = pod_curve(pos, start[:2], prior, zuse)          # t = 0..865
    r["POD_100"], r["POD_200"], r["POD_400"], r["POD_864"], r["POD_865"] = (float(curve[min(t, len(curve) - 1)]) for t in (100, 200, 400, 864, K_LAST))
    r["RMST_prior"] = float(np.sum(1.0 - curve[:RMST_TAU]))  # E[min(T, 865)] under the prior
    r["track_len_steps"] = len(pos) - 1
    hp = first_passage(pos, src)                             # steps 1..865
    r["hit_B"] = hp is not None
    r["hit_step_B"] = hp if hp is not None else CENSOR
    zsrc_here = float(src[2])
    dz = abs(float(np.median(pos[:, 2])) - (float(np.median(zs[prior.in_box])) if zs is not None else zsrc_here))
    W = sweep_width(dz)
    r["W_km"] = W / 1000.0
    # M3 / M4 on the track window (the full 864 steps on a B track)
    win = min(N_BATTERY, len(pos) - 1)
    xy = pos[:, :2]
    if win >= 2:
        f = features(xy, start[:2], win, X, Y)
        lm = lane_metrics(xy[: win + 1], X, Y, W)
        r.update({k: f[k] for k in ("BI", "n_uturn", "n_long", "lane_km", "lane_cv", "clip_frac", "edge_frac", "wall_frac",
                                    "revisit_frac", "straightness", "datum_returns", "n_sig_turns", "run4_frac", "R1", "R2", "R4")})
        r["n_window"] = f["n"]
        r.update(lm)
        for eps in (750.0, 1000.0):
            v0, seg, lens = smoothed_legs(xy[: win + 1], eps)
            r[f"BI_eps{int(eps)}"] = boustrophedon(v0, seg, lens)[0] if len(lens) else 0.0
        r["label"] = classify(f)
        r.update(tolerance_sensitivity(xy[: win + 1], f, r["POD_865"]))
    else:
        r["label"] = "SHORT"
        r["n_window"] = win
        for t, _tol, _mc in SENS_VARIANTS:
            r[f"BI_{t}"], r[f"n_uturn_{t}"], r[f"label_{t}"], r[f"grid_plus_{t}"] = 0.0, 0, "SHORT", False
    r["grid_plus"] = bool(r["label"] == "GRID" and r["POD_865"] >= POD_GRIDPLUS)
    # M5 on the real track
    w = min(len(pos) - 1, H_WINDOW)
    r["w_H"] = w
    r["H"] = homing_index(xy[: w + 1], src[:2]) if w >= 1 else np.nan
    # range monotonicity beside H: share of steps that close the 3-D range, over the whole track and over
    # the H window (a tacking or casting homer closes range on most steps although its H is low)
    d3_all = np.linalg.norm(pos - src[None, :], axis=1)
    r["range_monotonicity"] = float(np.mean(np.diff(d3_all) < 0)) if len(d3_all) > 1 else np.nan
    r["range_monotonicity_w"] = float(np.mean(np.diff(d3_all[: w + 1]) < 0)) if w >= 1 else np.nan
    r["dive_m_w"] = float(np.max(pos[: w + 1, 2]) - pos[0, 2]) if len(pos) else np.nan   # start-depth dive phase
    Ks = ci["K_s"]
    if Ks is not None and Ks < len(pos) - 1:
        r["H_post"] = homing_index(xy[Ks:], src[:2])
        d3 = np.linalg.norm(pos[Ks:] - src[None, :], axis=1)
        r["range_monotonicity_post"] = float(np.mean(np.diff(d3) < 0)) if len(d3) > 1 else np.nan
    else:
        r["H_post"] = np.nan
        r["range_monotonicity_post"] = np.nan
    # M8 over the whole track
    v = valid_steps(xy)
    r["clip_frac_all"] = float(1 - v.mean()) if len(v) else np.nan
    near = np.minimum.reduce([xy[:, 0], xy[:, 1], X - xy[:, 0], Y - xy[:, 1]])
    r["edge_frac_all"] = float(np.mean(near < EDGE_M))
    if keep_curve:
        r["_curve"] = curve
    return r


# ── pairing analyses ────────────────────────────────────────────────────────────────────────────────
def _key(ep):
    return (ep["ep_seed"], ep.get("rng_seed"))


_OBS_CACHE: dict = {}


def _obs(ep):
    """The observations the policy saw (evaluate_tracks.py --record-obs), or None."""
    f = ep.get("obs_file")
    if not f or not Path(f).exists():
        return None
    if f not in _OBS_CACHE:
        _OBS_CACHE[f] = np.load(f)
    z = _OBS_CACHE[f]
    return z[ep["obs_key"]] if ep.get("obs_key") in z.files else None


def obs_identical(ea, eb, upto: int | None = None) -> bool | None:
    """Observation vectors identical apart from the SNR history entries over rows 0..upto (None: all)."""
    oa, ob = _obs(ea), _obs(eb)
    if oa is None or ob is None or not ea.get("snr_idx"):
        return None
    n = min(len(oa), len(ob)) if upto is None else min(upto + 1, len(oa), len(ob))
    keep = np.ones(oa.shape[1], bool)
    keep[np.asarray(ea["snr_idx"], int)] = False
    return bool(np.array_equal(oa[:n][:, keep], ob[:n][:, keep]))


def pair_real_blind(real: list[dict], blind: list[dict], mreal: list[dict], mblind: list[dict]) -> dict:
    """T0b prefix identity, T0f / M6 Delta_deaf with exact McNemar, T3a coverage prediction."""
    bmap = {_key(e): (e, m) for e, m in zip(blind, mblind)}
    rows, prefix_ok, agree = [], 0, 0
    b = c = 0
    pods, succ = [], []
    for e, m in zip(real, mreal):
        if _key(e) not in bmap:
            continue
        eb, mb = bmap[_key(e)]
        K0 = m["K0"]
        upto = min(K0 if K0 is not None else e["steps"], e["steps"], len(eb["pos"]) - 1, len(e["pos"]) - 1)
        dpos = np.abs(e["pos"][: upto + 1] - eb["pos"][: upto + 1]).max() if upto >= 0 else 0.0
        same = bool(dpos < 1e-6)
        first_div = None
        if not same:
            diff = np.flatnonzero(np.abs(e["pos"][: upto + 1] - eb["pos"][: upto + 1]).max(axis=1) >= 1e-6)
            first_div = int(diff[0])
        prefix_ok += same
        ok, hit = bool(e["success"]), bool(mb["hit_B"])
        agree += ok == hit
        b += ok and not hit
        c += (not ok) and hit
        pods.append(mb["POD_865"]); succ.append(ok)
        rows.append({"ep_seed": e["ep_seed"], "prefix_identical": same, "prefix_upto": int(upto), "first_divergence": first_div,
                     "obs_identical_but_snr": obs_identical(e, eb, upto),
                     "real_success": ok, "hit_B": hit, "real_steps": e["steps"], "hit_step_B": mb["hit_step_B"],
                     "arrival_diff": (e["steps"] - mb["hit_step_B"]) if ok and hit else None})
    n = len(rows)
    if n == 0:
        return {"n": 0, "T0b": "FAILED: no paired episodes", "T0f": "FAILED: no paired episodes"}
    lo, hi, mu = poisson_binomial_interval(np.array(pods))
    s_real, s_deaf = float(np.mean(succ)), float(np.mean([r["hit_B"] for r in rows]))
    arr = [r["arrival_diff"] for r in rows if r["arrival_diff"] is not None]
    oi = [r["obs_identical_but_snr"] for r in rows if r["obs_identical_but_snr"] is not None]
    # T0b: positions identical through K0 AND observation vectors identical apart from the SNR entries, in
    # every episode. Missing observations (a run without --record-obs) fail the gate: half of it is unchecked.
    why = []
    if prefix_ok < n:
        why.append(f"prefix differs in {n - prefix_ok}/{n}")
    if len(oi) < n:
        why.append(f"observations missing for {n - len(oi)}/{n} (record both runs with --record-obs)")
    if sum(oi) < len(oi):
        why.append(f"observations differ beyond the SNR entries in {len(oi) - int(sum(oi))}/{len(oi)}")
    t0b = "PASS" if not why else "FAILED: " + "; ".join(why)
    # T0f: hit_B equals the recorded real outcome on >= 97 % of episodes
    t0f = "PASS" if agree >= math.ceil(0.97 * n) else f"FAILED: agreement {agree}/{n} < 97 %"
    # T0d (meaningful for a blind baseline such as LawnmowerFixed-y): real >= 95 %, outcomes agree in every
    # episode and arrival steps within +-1
    t0d_ok = (sum(succ) >= math.ceil(0.95 * n)) and agree == n and all(abs(a) <= 1 for a in arr)
    t0d = "PASS" if t0d_ok else (f"FAILED: real {int(sum(succ))}/{n}, agreement {agree}/{n}, "
                                 f"arrivals within 1 step {int(sum(abs(a) <= 1 for a in arr))}/{len(arr)}")
    return {"n": n, "prefix_identical": int(prefix_ok), "obs_checked": len(oi), "obs_identical_but_snr": int(sum(oi)),
            "T0b": t0b, "T0f": t0f, "T0d_if_blind_baseline": t0d,
            "outcome_agreement": int(agree),
            "success_real": s_real, "success_deaf": s_deaf, "delta_deaf": s_real - s_deaf,
            "mcnemar_b_real_only": int(b), "mcnemar_c_deaf_only": int(c), "mcnemar_p": mcnemar_exact(b, c),
            "coverage_predicted_successes": mu, "pb95": [lo, hi], "observed_successes": int(sum(succ)),
            "observed_inside_pb95": bool(lo <= sum(succ) <= hi),
            "arrival_within_1": int(sum(abs(a) <= 1 for a in arr)), "n_both_arrive": len(arr), "episodes": rows}


def matched_H(real_a: list[dict], real_b: list[dict]) -> dict:
    """H over w_i = min(T_a, T_b, 100) for the same geometries at two sites (b minus a)."""
    bmap = {_key(e): e for e in real_b}
    dH, n_excl, rows = [], 0, []
    for ea in real_a:
        eb = bmap.get(_key(ea))
        if eb is None:
            continue
        w = min(ea["steps"], eb["steps"], H_WINDOW, len(ea["pos"]) - 1, len(eb["pos"]) - 1)
        if w < H_MIN_WINDOW:
            n_excl += 1
            continue
        ha = homing_index(ea["pos"][: w + 1, :2], ea["source"][:2])
        hb = homing_index(eb["pos"][: w + 1, :2], eb["source"][:2])
        if np.isfinite(ha) and np.isfinite(hb):
            dH.append(hb - ha)
            rows.append({"ep_seed": ea["ep_seed"], "w": w, "H_a": ha, "H_b": hb})
    return {"n": len(dH), "n_excluded_w_lt_12": n_excl, "median_dH": float(np.median(dH)) if dH else np.nan,
            "median_dH_ci95": boot_ci(dH, np.median) if len(dH) >= 2 else [np.nan, np.nan],
            "median_H_a": float(np.median([r["H_a"] for r in rows])) if rows else np.nan,
            "median_H_b": float(np.median([r["H_b"] for r in rows])) if rows else np.nan}


def cross_identity(blind_a: list[dict], blind_b: list[dict]) -> dict:
    bmap = {_key(e): e for e in blind_b}
    v = [cross_site_identity(e["pos"][:, :2], bmap[_key(e)]["pos"][:, :2]) for e in blind_a if _key(e) in bmap]
    return {"n": len(v), "mean_m": float(np.mean(v)) if v else np.nan, "median_m": float(np.median(v)) if v else np.nan}


# ── aggregation ─────────────────────────────────────────────────────────────────────────────────────
SCALARS = ["POD_100", "POD_200", "POD_400", "POD_864", "POD_865", "RMST_prior", "BI", "BI_wall", "BI_eps750", "BI_eps1000",
           "BI_tol20", "BI_tol25", "BI_noconn", "S_hat_km", "S_cv", "S_hat_over_W", "H", "range_monotonicity", "range_monotonicity_w", "dive_m_w",
           "H_post", "range_monotonicity_post", "contact_share", "clip_frac_all", "edge_frac_all", "revisit_frac", "d_K_m", "d0_m"]


def _num(v):
    return v is not None and isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v)


def per_start(rows: list[dict], key: str) -> np.ndarray:
    """Per-episode value averaged over rng seeds (stochastic baselines), in episode-seed order. Gate
    episodes stay separate per checkpoint (the same three seeds recur at every checkpoint)."""
    by = {}
    for r in rows:
        if _num(r.get(key)):
            by.setdefault((r["ep_seed"], r.get("checkpoint") or 0), []).append(float(r[key]))
    return np.array([np.mean(by[s]) for s in sorted(by)])


def per_start_map(rows: list[dict], key: str) -> dict:
    by = {}
    for r in rows:
        if _num(r.get(key)):
            by.setdefault(r["ep_seed"], []).append(float(r[key]))
    return {k: float(np.mean(v)) for k, v in by.items()}


def summarise(rows: list[dict], n_boot: int) -> dict:
    n = len(rows)
    k = sum(r["success"] for r in rows)
    s = {"n": n, "successes": int(k), "success_rate": k / n if n else np.nan, "wilson95": wilson(k, n)}
    arr = np.array([r["arrival_step"] for r in rows], float)
    ev = np.array([r["success"] for r in rows], bool)
    s["km_survival"] = km_survival(arr, ev)
    s["RMST_actual"] = float(np.mean(np.minimum(arr, RMST_TAU)))
    s["RMST_actual_ci95"] = boot_ci(np.minimum(arr, RMST_TAU), B=n_boot)
    s["arrivals_on_step_865"] = int(sum(1 for r in rows if r["success"] and r["arrival_step"] == K_LAST))
    succ_steps = arr[ev]
    s["median_arrival_step"] = float(np.median(succ_steps)) if len(succ_steps) else None
    s["share_arrivals_after_200"] = float(np.mean(succ_steps > 200)) if len(succ_steps) else None
    s["blind_arrivals"] = int(sum(bool(r["blind_arrival"]) for r in rows)) if any(r["blind_arrival"] is not None for r in rows) else None
    s["silent_arrivals"] = int(sum(bool(r["silent_arrival"]) for r in rows)) if any(r["silent_arrival"] is not None for r in rows) else None
    K0 = [r["K0"] for r in rows if r["K0"] is not None]
    s["K0"] = {"n_defined": len(K0), "median": float(np.median(K0)) if K0 else None,
               "q25_q75": [float(np.percentile(K0, 25)), float(np.percentile(K0, 75))] if K0 else None}
    Kd = [r["K"] for r in rows if r["K"] is not None]
    s["K_median"] = float(np.median(Kd)) if Kd else None
    for key in SCALARS:
        v = per_start(rows, key)
        if len(v):
            s[key] = {"n": int(len(v)), "mean": float(np.mean(v)), "median": float(np.median(v)), "sd": float(np.std(v)),
                      "mean_ci95": boot_ci(v, B=n_boot)}
    labels = {}
    for r in rows:
        labels[r["label"]] = labels.get(r["label"], 0) + 1
    s["labels"] = dict(sorted(labels.items(), key=lambda kv: -kv[1]))
    g = sum(r["grid_plus"] for r in rows)
    s["grid_plus"] = {"k": int(g), "share": g / n if n else np.nan, "wilson95": wilson(g, n)}
    # U-turn tolerance sensitivity: labels and GRID+ at the frozen 22.5 deg and at 20 and 25 deg
    s["uturn_tolerance_sensitivity"] = {"22.5": {"labels": s["labels"], "grid_plus": int(g), "GRID": int(labels.get("GRID", 0))}}
    for t, tol, mc in SENS_VARIANTS:
        lt = {}
        for r in rows:
            lt[r.get(f"label_{t}", "SHORT")] = lt.get(r.get(f"label_{t}", "SHORT"), 0) + 1
        s["uturn_tolerance_sensitivity"][f"{tol:g}" if mc == 1 else "22.5_noconn"] = {"labels": dict(sorted(lt.items(), key=lambda kv: -kv[1])),
                                                         "grid_plus": int(sum(bool(r.get(f"grid_plus_{t}")) for r in rows)),
                                                         "GRID": int(lt.get("GRID", 0))}
    s["hit_B_rate"] = float(np.mean([r["hit_B"] for r in rows])) if n else np.nan
    s["by_tercile"] = {}
    for t in ("11-20", "20-30", "30+"):
        g = [r for r in rows if r["start_tercile"] == t]
        hv = [r["H"] for r in g if _num(r.get("H"))]
        s["by_tercile"][t] = {"n": len(g), "successes": int(sum(r["success"] for r in g)),
                              "POD_865_mean": float(np.mean([r["POD_865"] for r in g])) if g else None,
                              "H_median": float(np.median(hv)) if hv else None}
    curves = [r["_curve"] for r in rows if "_curve" in r]
    if curves:
        mc = np.mean(np.stack(curves), axis=0)
        s["mean_POD_B_curve_every_24"] = [float(v) for v in mc[::24]]
    return s


def aggregate(rows: list[dict], n_boot: int, last_only: bool = False) -> dict:
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["policy_id"], r["site"], r["mode"]), []).append(r)
    out = {}
    for (pid, site, mode), g in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]), kv[0][2])):
        key = f"{pid}|{site}|{mode}"
        out[key] = {"policy_id": pid, "site": site, "mode": mode, "family": g[0]["family"], "run_seed": g[0]["run_seed"],
                    **summarise(g, n_boot)}
        if g[0]["kind"] == "gate":
            ck = sorted({r["checkpoint"] for r in g})
            last = [r for r in g if r["checkpoint"] == ck[-1]]
            out[key]["n_checkpoints"] = len(ck)
            out[key]["last_checkpoint"] = {"step": ck[-1], "n": len(last), "successes": int(sum(r["success"] for r in last)),
                                           "steps": [r["steps"] for r in last], "labels": [r["label"] for r in last],
                                           "K0": [r["K0"] for r in last], "H": [r["H"] for r in last]}
            out[key]["max_site_check_m"] = float(max(r["site_check_m"] for r in g))
    # families across seeds: hierarchical bootstrap (seeds, then episodes)
    fam: dict = {}
    for r in rows:
        if r["kind"] == "tracks" and r["run_seed"] is not None:
            fam.setdefault((r["family"], r["site"], r["mode"]), {}).setdefault(r["run_seed"], []).append(r)
    fam_out = {}
    for (f, site, mode), by_seed in fam.items():
        if len(by_seed) < 2:
            continue
        e = {"seeds": sorted(by_seed), "per_seed_success": {s: float(np.mean([r["success"] for r in v])) for s, v in by_seed.items()}}
        for key in ("POD_865", "BI", "H", "RMST_prior"):
            gs = [per_start(v, key) for v in by_seed.values()]
            e[key] = {"per_seed_mean": [float(np.mean(x)) if len(x) else None for x in gs],
                      "pooled_mean_hier_ci95": hier_boot_ci(gs, B=min(n_boot, 2000))}
        fam_out[f"{f}|{site}|{mode}"] = e
    return {"groups": out, "families": fam_out}


def si_and_ile(rows: list[dict], lm_ref: str | None, anchor_refs: list[str]) -> dict:
    """SI (M2) and I_LE (M7) for every policy x site against the named reference policy_ids."""
    out = {}
    if not lm_ref:
        return out
    by = {}
    for r in rows:
        by.setdefault((r["policy_id"], r["site"], r["mode"]), []).append(r)

    def pod_map(pid, site):
        g = by.get((pid, site, "blind")) or by.get((pid, site, "mask"))
        return per_start_map(g, "POD_865") if g else None

    def arrivals(g):
        a = {}
        for r in g:
            t = r["steps"] if r["mode"] == "real" and r["success"] else (r["hit_step_B"] if r["mode"] == "blind" else CENSOR)
            a.setdefault(r["ep_seed"], []).append(min(t, RMST_TAU))
        return {s: float(np.mean(v)) for s, v in a.items()}

    for (pid, site, mode), g in by.items():
        e = {}
        lm_map = pod_map(lm_ref, site)
        an_maps = [(a, pod_map(a, site)) for a in anchor_refs]
        an_maps = [(a, m) for a, m in an_maps if m]
        if mode in ("blind", "mask") and lm_map and an_maps:     # SI is a property of the plan (the B track)
            mine_map = per_start_map(g, "POD_865")
            common = set(mine_map) & set(lm_map)
            for _, m in an_maps:
                common &= set(m)
            common = sorted(common)
            if common:
                lm_pod = float(np.mean([lm_map[c] for c in common]))
                anchors = [(a, float(np.mean([m[c] for c in common]))) for a, m in an_maps]
                ref_id, ref = max(anchors, key=lambda t: t[1])
                mine = float(np.mean([mine_map[c] for c in common]))
                e["SI"] = (mine - ref) / (lm_pod - ref) if lm_pod != ref else np.nan
                e["SI_anchor"] = ref_id
                e["POD_ref"], e["POD_LM"], e["POD_pi"], e["n_common"] = ref, lm_pod, mine, len(common)
        lm_g = by.get((lm_ref, site, "blind")) or by.get((lm_ref, site, "real"))
        if lm_g and mode == "real":
            alm, api = arrivals(lm_g), arrivals(g)
            common = sorted(set(alm) & set(api))
            if common:
                d0 = {r["ep_seed"]: r["T_or"] for r in g}
                r_lm = np.mean([alm[s] for s in common])
                r_pi = np.mean([api[s] for s in common])
                r_or = np.mean([min(d0[s], RMST_TAU) for s in common])
                e["I_LE"] = float((r_lm - r_pi) / (r_lm - r_or)) if r_lm != r_or else np.nan
                e["RMST_LM"], e["RMST_pi"], e["RMST_oracle"] = float(r_lm), float(r_pi), float(r_or)
                e["faster_than_LM"] = int(sum(api[s] < alm[s] for s in common))
                e["slower_than_LM"] = int(sum(api[s] > alm[s] for s in common))
                e["n_paired"] = len(common)
        if e:
            out[f"{pid}|{site}|{mode}"] = e
    return out


def pair_analyses(eps: list[dict], mets: list[dict]) -> dict:
    by = {}
    for e, m in zip(eps, mets):
        if e["kind"] != "tracks":
            continue
        by.setdefault((e["policy_id"], e["site"], e["mode"]), ([], []))
        by[(e["policy_id"], e["site"], e["mode"])][0].append(e)
        by[(e["policy_id"], e["site"], e["mode"])][1].append(m)
    out = {"real_vs_blind": {}, "real_vs_mask": {}, "blind_vs_mask": {}, "matched_H": {}, "cross_site_identity": {}}
    for (pid, site, mode), (e_, m_) in by.items():
        if mode != "real":
            continue
        for other, key in (("blind", "real_vs_blind"), ("mask", "real_vs_mask")):
            if (pid, site, other) in by:
                eb, mb = by[(pid, site, other)]
                res = pair_real_blind(e_, eb, m_, mb)
                if res.get("n", 0) > 20:   # keep the per-episode rows only for small (gate) runs
                    res["episodes"] = [r for r in res.get("episodes", []) if not (r["prefix_identical"] and r["real_success"] == r["hit_B"])]
                out[key][f"{pid}|{site}"] = res
    for (pid, site, mode), (e_, m_) in by.items():
        if mode == "blind" and (pid, site, "mask") in by:
            em, _ = by[(pid, site, "mask")]
            mm = {_key(x): x for x in em}
            same = [bool(_key(x) in mm and len(x["pos"]) == len(mm[_key(x)]["pos"]) and np.abs(x["pos"] - mm[_key(x)]["pos"]).max() < 1e-6
                         and (x["actions"] is None or np.array_equal(x["actions"], mm[_key(x)]["actions"]))) for x in e_ if _key(x) in mm]
            oi = [obs_identical(x, mm[_key(x)]) for x in e_ if _key(x) in mm]
            oi = [v for v in oi if v is not None]
            why = []
            if not same:
                why.append("no paired episodes")
            elif sum(same) < len(same):
                why.append(f"actions or xyz differ in {len(same) - int(sum(same))}/{len(same)}")
            if sum(oi) < len(oi):
                why.append(f"observations differ beyond the SNR entries in {len(oi) - int(sum(oi))}/{len(oi)}")
            out["blind_vs_mask"][f"{pid}|{site}"] = {"n": len(same), "identical_actions_and_xyz": int(sum(same)),
                                                     "obs_checked": len(oi), "obs_identical_but_snr": int(sum(oi)),
                                                     "T0c": "PASS" if not why else "FAILED: " + "; ".join(why)}
    pids = {p for p, _, _ in by}
    for pid in pids:
        for mode, key, fn in (("real", "matched_H", matched_H), ("blind", "cross_site_identity", cross_identity)):
            sites = sorted({s for p, s, m in by if p == pid and m == mode}, key=lambda s: DETECTABLE_15HZ.get(s, 0.5))
            for i, a in enumerate(sites):
                for b in sites[i + 1:]:
                    ea, eb = by[(pid, a, mode)][0], by[(pid, b, mode)][0]
                    if (ea[0]["X"], ea[0]["Y"]) != (eb[0]["X"], eb[0]["Y"]):
                        continue      # different boxes (the Celtic Sea): starts and sources are not shared
                    out[key][f"{pid}|{a}->{b}"] = fn(ea, eb)
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def print_table(summary: dict) -> None:
    hdr = ["policy / stage", "site", "mode", "n", "succ", "med T", "K0 med (n)", "contact", "blind arr", "H med", "mono",
           "H_post", "mono_post", "POD865", "BI", "clip", "edge", "labels", "GRID+ @20/22.5/25"]
    print(" | ".join(hdr))
    for key, g in summary["groups"].items():
        def med(k):
            return fmt(g[k]["median"]) if k in g else "-"
        k0 = g["K0"]
        lab = ", ".join(f"{a} {b}" for a, b in g["labels"].items())
        ts = g.get("uturn_tolerance_sensitivity", {})
        gp = "/".join(str(ts.get(k, {}).get("grid_plus", "-")) for k in ("20", "22.5", "25"))
        print(" | ".join([str(g["policy_id"]), str(g["site"]), g["mode"], str(g["n"]), f"{g['successes']}/{g['n']}",
                          fmt(g["median_arrival_step"], 0), f"{fmt(k0['median'], 0)} ({k0['n_defined']})",
                          fmt(g["contact_share"]["mean"]) if "contact_share" in g else "-", str(g["blind_arrivals"]),
                          med("H"), med("range_monotonicity"), med("H_post"), med("range_monotonicity_post"), med("POD_865"), med("BI"),
                          med("clip_frac_all"), med("edge_frac_all"), lab, gp]))


def run(eps: list[dict], tag: str, n_boot: int, lm_ref, anchor_refs, extra: dict | None = None) -> dict:
    t0 = time.time()
    mets = [episode_metrics(e) for e in eps]
    summary = aggregate(mets, n_boot)
    summary["pairs"] = pair_analyses(eps, mets)
    summary["si_ile"] = si_and_ile(mets, lm_ref, anchor_refs)
    summary["classifier_sha256"] = classifier_sha256()
    summary["prototype_sha256"] = file_sha256(PROTOTYPE) if PROTOTYPE.exists() else None
    summary["elapsed_s"] = time.time() - t0
    if extra:
        summary.update(extra)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{tag}_episodes.json").write_text(json.dumps(jsonable(mets)))
    (OUT_DIR / f"{tag}_summary.json").write_text(json.dumps(jsonable(summary), indent=1))
    print_table(summary)
    print(f"-> {OUT_DIR / (tag + '_summary.json')} ({len(mets)} episodes, {summary['elapsed_s']:.1f}s)")
    return summary


def expand_gate_dirs(paths: list[str]) -> list[Path]:
    out = []
    for p in paths:
        p = Path(p)
        if (p / "eval_episodes").is_dir():
            out.append(p)
        else:
            out += sorted(q for q in p.glob("stage_*") if (q / "eval_episodes").is_dir())
    return out


# ── self-test: synthetic tracks on the environment's geometry ───────────────────────────────────────
UNIT16 = np.stack([np.cos(np.arange(N_HEAD) * 2 * np.pi / N_HEAD), np.sin(np.arange(N_HEAD) * 2 * np.pi / N_HEAD)], 1)


def _draw_geometry(rng, X=44_000.0, Y=44_000.0):
    m = MARGIN_FRAC
    s = np.array([rng.uniform(m * X, (1 - m) * X), rng.uniform(m * Y, (1 - m) * Y)])
    d = start_min_dist(X, Y)
    for _ in range(100):
        p = np.array([rng.uniform(m * X, (1 - m) * X), rng.uniform(m * Y, (1 - m) * Y)])
        if np.hypot(*(p - s)) >= d:
            break
    return p, s


class _Mover:
    def __init__(self, p, z, X, Y, n=K_LAST):
        self.p, self.z, self.X, self.Y, self.n = np.array(p, float), z, X, Y, n
        self.tr = [np.array([p[0], p[1], z])]

    def step(self, h):
        self.p = np.clip(self.p + STEP_M * UNIT16[h % N_HEAD], [0, 0], [self.X, self.Y])
        self.tr.append(np.array([self.p[0], self.p[1], self.z]))
        return len(self.tr) > self.n

    def done(self):
        return len(self.tr) > self.n


def _nearest(p, t):
    b = math.atan2(t[1] - p[1], t[0] - p[0]) % (2 * np.pi)
    return int(round(b / (2 * np.pi / N_HEAD))) % N_HEAD


def _follow(m, wps):
    i = 0
    while not m.done():
        while i < len(wps) - 1 and np.hypot(*(np.asarray(wps[i]) - m.p)) <= 1.5 * STEP_M:
            i += 1
        m.step(_nearest(m.p, wps[i]))
    return np.array(m.tr)


def syn_lawnmower(p, s, rng, X, Y, z, S=5657.0, margin=2200.0):
    """LawnmowerFixed, corner start, sweep axis y (policies.py:340-374 with the ocean's own bounds)."""
    xmin, xmax, ymin, ymax = margin, X - margin, margin, Y - margin
    cx = xmin if abs(p[0] - xmin) <= abs(p[0] - xmax) else xmax
    cy = ymin if abs(p[1] - ymin) <= abs(p[1] - ymax) else ymax
    tracks = np.arange(xmin + 0.5 * S, xmax, S)
    ordered = tracks if cx == xmin else tracks[::-1]
    wps = [(cx, cy)]
    fwd = abs(cy - ymin) <= abs(cy - ymax)
    for t in ordered:
        a, b = (ymin, ymax) if fwd else (ymax, ymin)
        wps += [(t, a), (t, b)]
        fwd = not fwd
    return _follow(_Mover(p, z, X, Y), wps)


def syn_expanding_square(p, s, rng, X, Y, z, S=6000.0, margin=1500.0):
    wps, x, y, bearing, leg, travelled = [], p[0], p[1], 0.0, 0, 0.0
    while travelled < 1.5 * N_BATTERY * STEP_M:
        L = (leg // 2 + 1) * S
        x += L * math.cos(math.radians(bearing)); y += L * math.sin(math.radians(bearing))
        wps.append((min(max(x, margin), X - margin), min(max(y, margin), Y - margin)))
        travelled += L; bearing -= 90.0; leg += 1
    return _follow(_Mover(p, z, X, Y), wps)


def syn_spiral(p, s, rng, X, Y, z, S=5657.0, margin=1500.0):
    cx, cy = X / 2, Y / 2
    a, th, wps, travelled = S / (2 * np.pi), 2 * np.pi * STEP_M / S, [(cx, cy)], 0.0
    while travelled < 1.5 * N_BATTERY * STEP_M:
        r = a * th
        wps.append((min(max(cx + r * math.cos(th), margin), X - margin), min(max(cy + r * math.sin(th), margin), Y - margin)))
        th += STEP_M / math.sqrt(a * a + r * r); travelled += STEP_M
    return _follow(_Mover(p, z, X, Y), wps)


def syn_homing(p, s, rng, X, Y, z, noise=False):
    m = _Mover(p, z, X, Y)
    off = rng.uniform(40, 70) * rng.choice([-1, 1]) if noise else 0.0
    k = 0
    while np.hypot(*(m.p - s)) >= CAPTURE_M - 50 and not m.done():
        h = _nearest(m.p, s)
        if noise:
            h += int(round(off * math.exp(-k / 25.0) / 22.5))
            if rng.random() < 0.3:
                h += int(rng.choice([-1, 1]))
        m.step(h)
        k += 1
    return np.array(m.tr)


def syn_random_walk(p, s, rng, X, Y, z):
    m = _Mover(p, z, X, Y)
    while not m.step(int(rng.integers(N_HEAD))):
        pass
    return np.array(m.tr)


def syn_transit(p, s, rng, X, Y, z):
    m, h = _Mover(p, z, X, Y), int(rng.integers(N_HEAD))
    while not m.step(h):
        pass
    return np.array(m.tr)


def syn_crw(p, s, rng, X, Y, z):
    m, h = _Mover(p, z, X, Y), int(rng.integers(N_HEAD))
    while not m.done():
        h = (h + int(rng.choice([-2, -1, 0, 1, 2], p=[0.05, 0.2, 0.5, 0.2, 0.05]))) % N_HEAD
        q = np.clip(m.p + STEP_M * UNIT16[h], [0, 0], [X, Y])
        if np.hypot(*(q - m.p)) < 0.25 * STEP_M:
            h = int(rng.integers(N_HEAD))
        m.step(h)
    return np.array(m.tr)


def _synthetic_episode(name, pos, s, X, Y, z_src, snr_fn, mode="blind", seed=0):
    """A synthetic episode in the env's order: on every step 1..865 reached_source is tested before the
    battery (termination.py:38-49), so a real track is cut at its first passage, which can be step 865,
    and an episode without capture runs the full 865 steps (battery_exhausted); a B track (capture off)
    always runs 865 steps."""
    src = np.array([s[0], s[1], z_src])
    pos = np.asarray(pos, float)[: K_LAST + 1]
    hp = first_passage(pos, src) if mode == "real" else None
    if hp is not None:
        pos = pos[: hp + 1]
    T = len(pos) - 1
    d = np.linalg.norm(pos[1:] - src[None, :], axis=1)
    snr = snr_fn(d)
    ok = hp is not None
    return {"kind": "tracks", "mode": mode, "label": name, "policy_id": name, "family": name, "run_seed": None, "site": "synthetic",
            "site_index": None, "site_check_m": 0.0, "X": X, "Y": Y, "d_min": start_min_dist(X, Y), "episode": seed, "ep_seed": seed,
            "rng_seed": None, "checkpoint": None, "pos": pos, "terminal_missing": False, "snr": snr, "reset_snr": np.nan,
            "source": src, "reason": "reached_source" if ok else "battery_exhausted", "success": bool(ok),
            "steps": T if ok else K_LAST, "actions": None, "water_grid": None, "src_fixed": SOURCE_FIXED_DEPTH_M, "meta": {}}


# Adversarial patterns added after the verifier's audit (scratchpad claimD/adversarial_*.py): they sit on
# the frozen 22.5 deg U-turn threshold of the 16-heading grid (one-bin-off return lanes, +-11.25 deg
# chevron sweeps) or home without pointing at the source (tacking and casting homers). They belong in the
# selftest library and in the synthetic part of the T0g audit set (--audit-export).
def syn_return_lanes(p, s, rng, X, Y, z, S=5657.0, margin=2200.0, back_bin=12):
    """Up lanes on heading bin 4 (+y) from the south-west corner, cross legs of S along the pass
    direction; return lanes on back_bin: 12 is exactly antiparallel (control), 13 is one heading bin
    (22.5 deg) off, 'alt' alternates bins 12 and 13 step by step (an 11.25 deg tilt, stair-stepped). At
    the far side the pass reverses and the return-lane tilt is mirrored (13 <-> 11), so the track never
    parks against a wall (which would make it PINNED whatever its lanes)."""
    m = _Mover(p, z, X, Y)
    while np.hypot(m.p[0] - margin, m.p[1] - margin) > 600 and not m.done():
        m.step(_nearest(m.p, (margin, margin)))
    k, east = 0, True
    while not m.done():
        cross = 0 if east else 8
        while m.p[1] < Y - margin and not m.done():
            m.step(4)
        x0 = m.p[0]
        while abs(m.p[0] - x0) < S and margin <= m.p[0] <= X - margin and not m.done():
            m.step(cross)
        while m.p[1] > margin and not m.done():
            b = (12 if k % 2 else 13) if back_bin == "alt" else back_bin
            m.step(b if east else (24 - b) % 16)          # mirror about the y axis: 13 <-> 11, 12 stays
            k += 1
        x0 = m.p[0]
        while abs(m.p[0] - x0) < S and margin <= m.p[0] <= X - margin and not m.done():
            m.step(cross)
        if (east and m.p[0] > X - margin - 0.5 * S) or (not east and m.p[0] < margin + 0.5 * S):
            east = not east
    return np.array(m.tr)


def syn_chevron(p, s, rng, X, Y, z, tilt_deg=11.25, S=5657.0, margin=2200.0):
    """Chevron (zig-zag) sweep: every lane drifts +tilt across the sweep, so successive lanes are tilted
    alternately +tilt / -tilt and are 180 - 2 tilt = 157.5 deg apart at 11.25 deg."""
    xmin, xmax, ymin, ymax = margin, X - margin, margin, Y - margin
    xs = np.arange(xmin + 0.5 * S, xmax, S)
    wps, fwd = [], True
    dx = (ymax - ymin) * math.tan(math.radians(tilt_deg))
    for x in xs:
        a, b = (ymin, ymax) if fwd else (ymax, ymin)
        wps += [(x, a), (min(x + dx, xmax), b)]
        fwd = not fwd
    return _follow(_Mover(p, z, X, Y), wps)


def syn_tacking_homer(p, s, rng, X, Y, z, amp_bins=3, period=4):
    """Tacks +-amp_bins heading bins (67.5 deg at 3) about the bearing to the source every `period` steps:
    the range falls on almost every step, but H is only about 0.4 (cos 67.5 deg)."""
    m, k = _Mover(p, z, X, Y), 0
    while np.hypot(*(m.p - s)) >= CAPTURE_M - 50 and not m.done():
        sign = 1 if (k // period) % 2 == 0 else -1
        m.step(_nearest(m.p, s) + sign * amp_bins)
        k += 1
    return np.array(m.tr)


def syn_casting_homer(p, s, rng, X, Y, z, cross_steps=12, adv_steps=2):
    """Moth-style casting ladder on fixed axes (the verifier's casting_ladder_fixed_axes): cross legs
    perpendicular to the initial bearing to the source, alternating sides, with a short advance along that
    bearing between them. It reaches the source (when the source lies in its band) at low H. (Re-aiming
    the cross legs at every cycle does not home: each perpendicular leg then lengthens the range.)"""
    m, side = _Mover(p, z, X, Y), 1
    hb = _nearest(m.p, s)
    while not m.done():
        for h, n in ((hb + side * 4, cross_steps), (hb, adv_steps)):
            for _ in range(n):
                if np.hypot(*(m.p - s)) < CAPTURE_M - 50 or m.done():
                    return np.array(m.tr)
                m.step(h)
        side = -side
    return np.array(m.tr)


def _capture_865_track():
    """A track whose first passage within 3 km of the source is on step 865 exactly: 864 steps of a
    +-6 km back-and-forth at 3.3 km lateral distance, then one step to 2.8 km. Source at a cell centre."""
    src = np.array([22_125.0, 22_125.0, 20.0])
    k = np.arange(K_LAST)                                   # positions 0..864
    a = 12 - np.abs(((k + 12) % 48) - 24)                   # triangle wave, unit steps, a[0] = a[864] = 0
    pos = np.column_stack([src[0] + 500.0 * a, np.full(K_LAST, src[1] + 3300.0), np.full(K_LAST, 10.0)])
    pos = np.vstack([pos, [src[0], src[1] + 2800.0, 10.0]])
    return pos, src


def _check(cond, msg, failures):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        failures.append(msg)


def selftest(n_geo: int = 24, classifier_check: tuple | None = None, audit_export: int = 0) -> int:
    t0 = time.time()
    failures: list[str] = []
    rng = np.random.default_rng(20261024)
    X = Y = 44_000.0
    z_plat, z_src = 10.0, 20.0                       # shallow-site depths: dz = 10 m, W = 6.0 km
    shallow_snr = lambda d: np.where(d < 2000.0, 15.0, -40.0)          # audible only inside the capture disc
    deep_snr = lambda d: 60.0 - 20.0 * np.log10(np.maximum(d, 1.0) / 100.0)   # heard everywhere in the box
    print(f"classifier block sha256 {classifier_sha256()}; prototype {file_sha256(PROTOTYPE) if PROTOTYPE.exists() else 'not shipped'}")

    print("[M1] contact indices and the gate-file off-by-one")
    ci = contact_indices(np.array([-5, 3, 12, -1, 11, 12, 13, -2, 4]))
    _check((ci["K0"], ci["K"], ci["K_s"], ci["n_detected"]) == (2, 3, 3, 4), f"K0, K, K_s, n_det = {ci['K0']}, {ci['K']}, {ci['K_s']}, {ci['n_detected']} (want 2, 3, 3, 4)", failures)
    ci = contact_indices(np.array([12, -1, -1, -1, 11, 12, 13]))
    _check((ci["K"], ci["K_s"]) == (1, 5), f"isolated contact then sustained: K {ci['K']}, K_s {ci['K_s']} (want 1, 5)", failures)
    ci = contact_indices(np.array([-3.0, -2.0]))
    _check(ci["K0"] is None and ci["K"] is None and ci["contact_share"] == 0.0, "no contact: K0, K undefined, share 0", failures)
    p, s = _draw_geometry(rng)
    full = _synthetic_episode("homing", syn_homing(p, s, rng, X, Y, 100.0), s, X, Y, 500.0, deep_snr, mode="real")
    gate_json = {"episodes": [{"episode": 0, "seed": 1, "source_m": full["source"].tolist(), "track_m": full["pos"][:-1].tolist(),
                               "snr_db": full["snr"].tolist(), "reward": [0.0] * full["steps"], "outcome": full["reason"],
                               "success": full["success"], "steps": full["steps"]}]}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "exp" / "seed_0" / "stage_x"
        (tmp / "eval_episodes").mkdir(parents=True)
        (tmp / "eval_episodes" / "step_000000000001.json").write_text(json.dumps(gate_json))
        (tmp / "eval_episodes" / "._step_000000000001.json").write_text("not json: a macOS sidecar")
        (tmp / "env_config.effective.json").write_text(json.dumps({"seed": 0, "env_config": {"ocean": {"type": "mismatch"}, "termination": {"min_range_m": 3000.0}}}))
        g = load_gate_stage(tmp)[0]
    mf, mg = episode_metrics(full), episode_metrics(g)
    _check(len(g["pos"]) == full["steps"] and np.allclose(g["pos"], full["pos"][:-1]) and g["terminal_missing"],
           "gate loader: track_m[k] = pos after step k, terminal position missing", failures)
    _check(all(mf[k] == mg[k] for k in ("K0", "K", "K_s", "n_detected")), f"gate and full formats give the same K0/K/K_s ({mg['K0']}, {mg['K']}, {mg['K_s']})", failures)
    _check(abs(mf["H"] - mg["H"]) < 0.05, f"gate H {mg['H']:.3f} vs full {mf['H']:.3f} (terminal step missing)", failures)

    print("[M2] the POD prior: E_start[POD_B(t)] = P(first passage <= t) under the episode generator")
    prior = Prior.get(X, Y, start_min_dist(X, Y))
    pods, hits, rm_prior, rm_mc = [], [], [], []
    tmax = 300
    for i in range(1500):
        p, s = _draw_geometry(rng)
        g2 = np.random.default_rng(i)            # the plan depends on the start only, never on s
        pos = syn_crw(p, None, g2, X, Y, z_plat)[: tmax + 1]
        src = np.array([s[0], s[1], z_src])
        c = pod_curve(pos, p, prior, z_src, kmax=tmax)
        pods.append(c[tmax]); rm_prior.append(np.sum(1 - c[:tmax]))
        hp = first_passage(pos, src, kmax=tmax)
        hits.append(hp is not None); rm_mc.append(min(hp if hp is not None else tmax + 1, tmax))
    dd = np.array(hits, float) - np.array(pods)
    se = float(np.std(dd) / math.sqrt(len(dd)))       # SE of the paired difference (smaller than the binomial SE)
    _check(abs(dd.mean()) < 3 * se + 0.005,
           f"Monte Carlo: P(hit by {tmax}) {np.mean(hits):.3f} vs mean POD {np.mean(pods):.3f}: diff {dd.mean():+.4f}, 3 SE = {3 * se:.3f} "
           f"(n {len(dd)}; this check cannot by itself tell the 1/A(s) prior from a uniform one; the exact check below does)", failures)
    # exact identity on the grid: resolves the 1/A(s)-weighted conditional against the unweighted one
    d_in = MARGIN_FRAC * X
    covers = {
        "central disc r 12 km": (prior.GX - X / 2) ** 2 + (prior.GY - Y / 2) ** 2 < 12_000.0 ** 2,
        "west wall band 6 km": prior.GX < d_in + 6000.0,
        "south-west corner 12 km": (prior.GX < d_in + 12_000.0) & (prior.GY < d_in + 12_000.0),
    }
    worst_w, best_u = 0.0, 0.0
    for nm, cv in covers.items():
        pi = prior_identity(prior, cv)
        worst_w = max(worst_w, abs(pi["err_weighted"]) / pi["truth"])
        best_u = max(best_u, abs(pi["err_unweighted"]) / pi["truth"])
        print(f"  exact prior identity, {nm}: P(s in C) {pi['truth']:.5f}; E_start[POD] with 1/A(s) {pi['weighted']:.5f} "
              f"(error {pi['err_weighted']:+.1e}), unweighted {pi['unweighted']:.5f} (error {pi['err_unweighted']:+.5f}, "
              f"{100 * pi['err_unweighted'] / pi['truth']:+.2f} %); max per-start |POD_w - POD_u| {pi['max_abs_pod_diff']:.4f}; "
              f"start marginal sums to {pi['start_marginal_sum']:.9f}")
    _check(worst_w < 1e-6 and best_u > 100 * max(worst_w, 1e-9) and best_u > 1e-3,
           f"exact prior identity: 1/A(s) weighting relative error {worst_w:.1e} (gate 1e-6); unweighted prior off by up to "
           f"{100 * best_u:.2f} % of P(s in C), so the check resolves weighted against unweighted", failures)
    # the exact identity's per-start POD equals what weights() (the code path used for every track) gives
    pi = prior_identity(prior, covers["central disc r 12 km"])
    cells = np.argwhere(prior.in_box)
    pick = cells[np.random.default_rng(5).choice(len(cells), 200, replace=False)]
    dmax = 0.0
    for i, j in pick:
        w = prior.weights((prior.GX[i, j], prior.GY[i, j]))
        if w.sum() > 0:
            dmax = max(dmax, abs(float(w[covers["central disc r 12 km"]].sum()) - float(pi["_pod_w"][i, j])))
    _check(dmax < 1e-9, f"Prior.weights() reproduces the identity's per-start POD at 200 start cells (max |diff| {dmax:.1e})", failures)
    se2 = np.std(rm_mc) / math.sqrt(len(rm_mc))
    _check(abs(np.mean(rm_mc) - np.mean(rm_prior)) < 3 * se2 + 1.0, f"E[min(T, {tmax})] {np.mean(rm_mc):.1f} vs mean RMST_prior {np.mean(rm_prior):.1f} (3 SE = {3 * se2:.1f})", failures)
    _check(abs(sweep_width(30.0) - 5999.7) < 1.0 and abs(sweep_width(400.0) - 5946.4) < 1.0, "sweep width W = 6.00 km at dz 30 m, 5.95 km at dz 400 m", failures)
    pc = Prior.get(43_000.0, 45_000.0, start_min_dist(43_000.0, 45_000.0))
    _check((pc.nx, pc.ny) == (172, 180) and abs(pc.d_min - 10_750.0) < 1e-6, "Celtic Sea gets its own 43 x 45 km grid and 10.75 km start exclusion", failures)

    print("[capture window] arrivals on step 865 (reached_source is tested before the battery)")
    pos865, src865 = _capture_865_track()
    _check(first_passage(pos865, src865) == K_LAST and first_passage(pos865, src865, kmax=N_BATTERY) is None,
           f"first_passage finds the step-865 arrival ({first_passage(pos865, src865)}); a 864-step window would miss it", failures)
    tc = first_cover_times(pos865, prior, src865[2])
    ii, jj = int(src865[0] // prior.cell), int(src865[1] // prior.cell)
    _check(int(tc[ii, jj]) == K_LAST, f"first_cover_times: the source cell is first covered on step {int(tc[ii, jj])} (want 865)", failures)
    s2 = src865[:2]
    ep_r = _synthetic_episode("cap865", pos865, s2, X, Y, src865[2], shallow_snr, "real", 0)
    ep_b = _synthetic_episode("cap865", pos865, s2, X, Y, src865[2], shallow_snr, "blind", 0)
    mr, mb = episode_metrics(ep_r, False), episode_metrics(ep_b, False)
    _check(ep_r["success"] and ep_r["steps"] == K_LAST and mr["arrival_step"] == K_LAST and mr["arrival_step"] != CENSOR,
           f"real episode: success on step {ep_r['steps']}, arrival_step {mr['arrival_step']} (CENSOR {CENSOR})", failures)
    _check(mb["hit_B"] and mb["hit_step_B"] == K_LAST, f"B track: hit_B {mb['hit_B']} on step {mb['hit_step_B']}", failures)
    pr865 = pair_real_blind([ep_r], [ep_b], [mr], [mb])
    _check(pr865["outcome_agreement"] == 1 and pr865["delta_deaf"] == 0.0 and pr865["mcnemar_b_real_only"] == 0 and pr865["arrival_within_1"] == 1,
           f"real vs B at step 865: agreement {pr865['outcome_agreement']}/1, Delta_deaf {pr865['delta_deaf']:+.0f}, McNemar b {pr865['mcnemar_b_real_only']}", failures)
    away = pos865.copy(); away[-1] = [src865[0], src865[1] + 3800.0, 10.0]
    ep_c = _synthetic_episode("cap865", away, s2, X, Y, src865[2], shallow_snr, "real", 0)
    mc = episode_metrics(ep_c, False)
    _check((not ep_c["success"]) and ep_c["steps"] == K_LAST and mc["arrival_step"] == CENSOR and not mc["hit_B"] and mc["hit_step_B"] == CENSOR,
           f"censored episode: {ep_c['steps']} steps, arrival_step {mc['arrival_step']} = CENSOR {CENSOR}", failures)
    sm = summarise([mr, mc], 200)
    _check(sm["RMST_actual"] == float(K_LAST) and sm["arrivals_on_step_865"] == 1 and sm["km_survival"][str(K_LAST)] == 0.5,
           f"RMST_actual = mean min(T, 865) = {sm['RMST_actual']:.0f}; KM S(865) = {sm['km_survival'][str(K_LAST)]}", failures)
    real865 = HERE / "output" / "tracks" / "selftest" / "s45_R3_north_sea_eval_rd_real_ep88-88.json"
    if real865.exists():
        inf: dict = {}
        er = load_tracks_file(real865, info=inf)
        if er:
            eb = [dict(er[0], mode="blind")]          # no SNR > 0 at any step: its B track is this same track
            m1, m2 = episode_metrics(er[0], False), episode_metrics(eb[0], False)
            p1 = pair_real_blind(er, eb, [m1], [m2])
            _check(er[0]["steps"] == K_LAST and er[0]["success"] and m1["K0"] is None and m2["hit_B"] and m2["hit_step_B"] == K_LAST
                   and p1["outcome_agreement"] == 1 and p1["delta_deaf"] == 0.0,
                   f"held-out s45_R3_north_sea ep 88 (real arrival on step 865, K0 none): hit_B {m2['hit_B']} on step {m2['hit_step_B']}, "
                   f"agreement {p1['outcome_agreement']}/1, Delta_deaf {p1['delta_deaf']:+.0f}", failures)
        else:
            _check(False, f"held-out ep 88 file excluded by the loader: {inf}", failures)
    else:
        print(f"  skip  {real865} not found")

    print(f"[M3-M5, M8] synthetic tracks on the environment geometry ({n_geo} geometries each, 16 headings, 500 m steps)")
    pats = {
        "lawnmower": (lambda p, s, r: syn_lawnmower(p, s, r, X, Y, z_plat), "blind", shallow_snr),
        "expanding_square": (lambda p, s, r: syn_expanding_square(p, s, r, X, Y, z_plat), "blind", shallow_snr),
        "spiral": (lambda p, s, r: syn_spiral(p, s, r, X, Y, z_plat), "blind", shallow_snr),
        "homing_straight": (lambda p, s, r: syn_homing(p, s, r, X, Y, z_plat), "real", deep_snr),
        "homing_curved_noisy": (lambda p, s, r: syn_homing(p, s, r, X, Y, z_plat, noise=True), "real", deep_snr),
        "random_walk": (lambda p, s, r: syn_random_walk(p, s, r, X, Y, z_plat), "blind", shallow_snr),
        "transit": (lambda p, s, r: syn_transit(p, s, r, X, Y, z_plat), "blind", shallow_snr),
        "crw": (lambda p, s, r: syn_crw(p, s, r, X, Y, z_plat), "blind", shallow_snr),
        # adversarial additions (on the 22.5 deg threshold, or homing without pointing at the source)
        "return_lanes_exact": (lambda p, s, r: syn_return_lanes(p, s, r, X, Y, z_plat, back_bin=12), "blind", shallow_snr),
        "return_lanes_1bin_off": (lambda p, s, r: syn_return_lanes(p, s, r, X, Y, z_plat, back_bin=13), "blind", shallow_snr),
        "return_lanes_half_bin": (lambda p, s, r: syn_return_lanes(p, s, r, X, Y, z_plat, back_bin="alt"), "blind", shallow_snr),
        "chevron_11.25": (lambda p, s, r: syn_chevron(p, s, r, X, Y, z_plat, 11.25), "blind", shallow_snr),
        "tacking_homer": (lambda p, s, r: syn_tacking_homer(p, s, r, X, Y, z_plat), "real", deep_snr),
        "casting_homer": (lambda p, s, r: syn_casting_homer(p, s, r, X, Y, z_plat), "real", deep_snr),
    }
    geos = [_draw_geometry(rng) for _ in range(n_geo)]
    res = {}
    lib_tracks: dict = {}
    for name, (gen, mode, snr_fn) in pats.items():
        rows = []
        zs_here = 500.0 if snr_fn is deep_snr and name in ("tacking_homer", "casting_homer") else z_src
        for i, (p, s) in enumerate(geos):
            pos = gen(p.copy(), s, np.random.default_rng(1000 + i))
            ep = _synthetic_episode(name, pos, s, X, Y, zs_here, snr_fn, mode=mode, seed=i)
            rows.append(episode_metrics(ep, keep_curve=False))
            if audit_export and i < audit_export:
                lib_tracks.setdefault(name, []).append({"geometry": i, "start_m": ep["pos"][0, :2].tolist(), "source_m": ep["source"].tolist(),
                                                         "xy_m": np.round(ep["pos"][:, :2], 1).tolist(), "label": rows[-1]["label"],
                                                         "label_tol20": rows[-1].get("label_tol20"), "label_tol25": rows[-1].get("label_tol25")})
        res[name] = rows

    def med(name, k):
        v = [r[k] for r in res[name] if _num(r.get(k))]
        return float(np.median(v)) if v else float("nan")

    def share(name, cond):
        return float(np.mean([cond(r) for r in res[name]]))

    print("  pattern               POD865  RMST_pr  BI    BI_wall S_hat  H      mono   H_post mono_p clip   edge   revisit labels | GRID @20/22.5/25 deg")
    for name, rows in res.items():
        lab = {}
        for r in rows:
            lab[r["label"]] = lab.get(r["label"], 0) + 1
        gt = "/".join(str(sum(r.get(k) == "GRID" for r in rows)) for k in ("label_tol20", "label", "label_tol25"))
        print(f"  {name:21s} {med(name, 'POD_865'):6.3f} {med(name, 'RMST_prior'):7.0f}  {med(name, 'BI'):.2f}  {med(name, 'BI_wall'):.2f}    "
              f"{med(name, 'S_hat_km'):5.2f}  {med(name, 'H'):+.3f} {med(name, 'range_monotonicity'):.2f}   {med(name, 'H_post'):+.3f} "
              f"{med(name, 'range_monotonicity_post'):.2f}   {med(name, 'clip_frac_all'):.2f}   {med(name, 'edge_frac_all'):.2f}   "
              f"{med(name, 'revisit_frac'):.2f}    {lab} | {gt}")
    _check(share("lawnmower", lambda r: r["label"] == "GRID") >= 0.9, f"lawnmower labelled GRID in {share('lawnmower', lambda r: r['label'] == 'GRID'):.0%} (spec 99 %)", failures)
    _check(share("lawnmower", lambda r: r["grid_plus"]) >= 0.9, "lawnmower GRID+ (GRID and POD_865 >= 0.8) >= 90 %", failures)
    _check(med("lawnmower", "BI") >= 0.8, f"lawnmower median BI {med('lawnmower', 'BI'):.2f} >= 0.80 (spec 0.85-0.95)", failures)
    _check(abs(med("lawnmower", "BI_wall") - med("lawnmower", "BI")) < 0.1, "lawnmower BI_wall close to BI (no wall legs)", failures)
    _check(5.2 <= med("lawnmower", "S_hat_km") <= 6.1, f"lawnmower S-hat {med('lawnmower', 'S_hat_km'):.2f} km recovers the 5.657 km spacing", failures)
    _check(0.85 <= med("lawnmower", "S_hat_over_W") <= 1.0, f"lawnmower S-hat/W {med('lawnmower', 'S_hat_over_W'):.2f} in [0.7, 1.35]", failures)
    _check(med("lawnmower", "POD_865") >= 0.98, f"lawnmower POD_865 {med('lawnmower', 'POD_865'):.3f} (spec 1.00)", failures)
    _check(share("lawnmower", lambda r: r["hit_B"]) >= 0.95, f"lawnmower blind first passage {share('lawnmower', lambda r: r['hit_B']):.0%} (spec 100/100)", failures)
    _check(300 <= med("lawnmower", "RMST_prior") <= 420, f"lawnmower RMST_prior {med('lawnmower', 'RMST_prior'):.0f} (spec 354)", failures)
    _check(abs(med("lawnmower", "H")) < 0.35, f"lawnmower H {med('lawnmower', 'H'):+.2f} near 0 (spec 0.04)", failures)
    _check(med("lawnmower", "clip_frac_all") <= 0.02, "lawnmower clip fraction about 0", failures)
    for nm in ("expanding_square", "spiral", "random_walk", "crw", "transit", "homing_straight"):
        _check(share(nm, lambda r: r["label"] == "GRID") == 0.0 and med(nm, "BI") < 0.4, f"{nm}: no GRID label, median BI {med(nm, 'BI'):.2f} < 0.4", failures)
    _check(share("expanding_square", lambda r: r["label"] in ("LOOP", "ORBIT")) >= 0.5, f"expanding square LOOP/ORBIT {share('expanding_square', lambda r: r['label'] in ('LOOP', 'ORBIT')):.0%}", failures)
    _check(0.5 <= med("expanding_square", "POD_865") <= 0.92, f"expanding square POD_865 {med('expanding_square', 'POD_865'):.2f} (spec 0.65-0.85)", failures)
    _check(med("spiral", "POD_865") >= 0.9, f"domain spiral POD_865 {med('spiral', 'POD_865'):.2f} high (systematic but BI 0)", failures)
    _check(share("spiral", lambda r: r["label"] in ("LOOP", "ORBIT")) >= 0.5, "domain spiral labelled LOOP/ORBIT", failures)
    _check(med("homing_straight", "H") >= 0.98, f"straight homing H {med('homing_straight', 'H'):.3f} (spec 0.996)", failures)
    _check(share("homing_straight", lambda r: r["label"] == "SHORT") == 1.0, "homing tracks are SHORT", failures)
    _check(med("homing_straight", "range_monotonicity_post") >= 0.95 and share("homing_straight", lambda r: r["K0"] == 1) == 1.0,
           "straight homing: range falls on >= 95 % of post-contact steps, K0 = 1 in deep water", failures)
    _check(0.55 <= med("homing_curved_noisy", "H") < med("homing_straight", "H"), f"curved noisy homing H {med('homing_curved_noisy', 'H'):.2f} below straight, above 0.55", failures)
    _check(share("random_walk", lambda r: r["label"] == "DIFFUSIVE") >= 0.6, f"random walk DIFFUSIVE {share('random_walk', lambda r: r['label'] == 'DIFFUSIVE'):.0%} (spec 88 %)", failures)
    _check(med("random_walk", "POD_865") <= 0.12 and med("random_walk", "RMST_prior") >= 780, f"random walk POD_865 {med('random_walk', 'POD_865'):.3f} (spec 0.05), RMST_prior {med('random_walk', 'RMST_prior'):.0f} (spec 843)", failures)
    _check(abs(med("random_walk", "H")) < 0.2, f"random walk H {med('random_walk', 'H'):+.2f} near 0", failures)
    _check(0.35 <= med("crw", "POD_865") <= 0.75, f"CRW POD_865 {med('crw', 'POD_865'):.2f} (spec 0.50-0.60)", failures)
    _check(med("transit", "clip_frac_all") >= 0.5 and share("transit", lambda r: r["label"] == "PINNED") >= 0.8, f"fixed-heading transit clip {med('transit', 'clip_frac_all'):.2f}, PINNED", failures)
    order = [med(n, "POD_865") for n in ("lawnmower", "spiral", "expanding_square", "crw", "random_walk")]
    _check(order[0] >= order[1] - 0.05 and order[1] > order[2] > order[3] > order[4],
           "POD_865 ordering lawnmower ~ spiral > expanding square > CRW > random walk: " + ", ".join(f"{v:.2f}" for v in order), failures)
    lm_bi = np.array([r["BI"] for r in res["lawnmower"]])
    chk = np.array([r["BI_check"] for r in res["lawnmower"]])
    _check(np.allclose(lm_bi, chk), "uturn_pairs() reproduces the frozen BI exactly", failures)
    allr = [r for rows in res.values() for r in rows if "BI_check" in r]
    _check(all(abs(r["BI"] - r["BI_check"]) < 1e-12 for r in allr), f"uturn_pairs() at 22.5 deg = frozen boustrophedon() on all {len(allr)} library tracks", failures)

    print("[M3/M4 sensitivity] U-turn pair rule: tolerance 20 / 22.5 (frozen) / 25 deg, and the connector rule relaxed to 0 legs")
    keys = ("label_tol20", "label", "label_tol25", "label_noconn")
    gshare = {nm: [share(nm, lambda r, k=k: r.get(k) == "GRID") for k in keys] for nm in res}
    _check(all(a <= b <= c and b <= d for a, b, c, d in gshare.values()),
           "GRID share is monotone in the tolerance (20 <= 22.5 <= 25 deg) and in the connector rule, for every pattern", failures)
    _check(min(gshare["return_lanes_exact"]) >= 0.9 and min(gshare["lawnmower"]) >= 0.9,
           f"exactly antiparallel lanes are GRID under every variant (return_lanes_exact {gshare['return_lanes_exact']}, lawnmower {gshare['lawnmower']})", failures)
    for nm in ("expanding_square", "spiral", "random_walk", "crw", "transit", "homing_straight", "casting_homer", "tacking_homer"):
        _check(max(gshare[nm][2], gshare[nm][3]) <= 0.05,
               f"{nm}: GRID share {gshare[nm][2]:.0%} at 25 deg, {gshare[nm][3]:.0%} without the connector rule (no false grids)", failures)
    for nm in ("return_lanes_1bin_off", "return_lanes_half_bin", "chevron_11.25"):
        g20, g22, g25, gnc = gshare[nm]
        print(f"  note  {nm}: GRID {g20:.0%} / {g22:.0%} / {g25:.0%} at 20 / 22.5 / 25 deg, {gnc:.0%} without the connector rule; "
              f"BI {med(nm, 'BI_tol20'):.2f} / {med(nm, 'BI'):.2f} / {med(nm, 'BI_tol25'):.2f} / {med(nm, 'BI_noconn'):.2f}; median POD_865 "
              f"{med(nm, 'POD_865'):.2f}; labels {dict(sorted({r['label']: sum(q['label'] == r['label'] for q in res[nm]) for r in res[nm]}.items()))}")
    # what decides a chevron sweep: its smoothed lanes are adjacent DP legs (no connector leg), not 157.5 deg apart
    ang, nconn = [], []
    for i_, (p_, s_) in enumerate(geos[:6]):
        tr = syn_chevron(p_.copy(), s_, None, X, Y, z_plat, 11.25)[: N_BATTERY + 1, :2]
        v0_, seg_, lens_ = smoothed_legs(tr)
        li = [k for k in range(len(seg_)) if lens_[k] >= 5000.0]
        for a_, b_ in zip(li[:-1], li[1:]):
            c_ = float(np.dot(seg_[a_] / lens_[a_], seg_[b_] / lens_[b_]))
            if c_ < 0:
                ang.append(math.degrees(math.acos(max(-1.0, min(1.0, c_)))))
                nconn.append(b_ - a_ - 1)
    _check(len(ang) > 0 and np.median(ang) > 180.0 - 20.0 and np.mean(np.array(nconn) == 0) >= 0.8,
           f"chevron (+-11.25 deg) lanes are {np.median(ang):.1f} deg apart after smoothing (inside even the 20 deg tolerance) but "
           f"{np.mean(np.array(nconn) == 0):.0%} of the lane pairs have no connector leg: the frozen connector rule, not the angle "
           f"threshold, rejects them", failures)

    print("[M5] H measures direct homing only: tacking and casting homers")
    _check(med("tacking_homer", "range_monotonicity") >= 0.9 and med("tacking_homer", "H") < 0.7 and share("tacking_homer", lambda r: r["success"]) >= 0.9,
           f"tacking homer (+-67.5 deg every 4 steps): success {share('tacking_homer', lambda r: r['success']):.0%}, range falls on "
           f"{med('tacking_homer', 'range_monotonicity'):.0%} of steps but H {med('tacking_homer', 'H'):.2f}", failures)
    _check(share("casting_homer", lambda r: r["success"]) >= 0.7 and med("casting_homer", "H") < 0.5,
           f"casting homer: success {share('casting_homer', lambda r: r['success']):.0%}, H {med('casting_homer', 'H'):.2f}, "
           f"range monotonicity {med('casting_homer', 'range_monotonicity'):.2f} (straight homing {med('homing_straight', 'range_monotonicity'):.2f})", failures)
    _check(med("homing_straight", "range_monotonicity") >= 0.95 and med("lawnmower", "range_monotonicity") < 0.7,
           f"whole-track range monotonicity: straight homing {med('homing_straight', 'range_monotonicity'):.2f}, lawnmower B track "
           f"{med('lawnmower', 'range_monotonicity'):.2f}", failures)
    if audit_export:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        f_out = OUT_DIR / "audit_synthetic_tracks.json"
        f_out.write_text(json.dumps({"note": "synthetic part of the T0g audit set (labels hidden from the rater); X = Y = 44 km, 16 headings, 500 m steps",
                                     "classifier_sha256": classifier_sha256(), "patterns": lib_tracks}))
        print(f"  wrote {sum(len(v) for v in lib_tracks.values())} synthetic audit tracks -> {f_out}")

    print("[M5] matched-window H for a paired shallow (blind sweep) / deep (homing) contrast")
    real_lm = [_synthetic_episode("pair", syn_lawnmower(p, s, None, X, Y, z_plat), s, X, Y, z_src, shallow_snr, "real", i) for i, (p, s) in enumerate(geos)]
    real_hm = [_synthetic_episode("pair", syn_homing(p, s, None, X, Y, 100.0), s, X, Y, 500.0, deep_snr, "real", i) for i, (p, s) in enumerate(geos)]
    mh = matched_H(real_lm, real_hm)
    _check(mh["median_dH"] >= 0.8 and mh["n"] >= n_geo - 3, f"dH = H_deep - H_shallow median {mh['median_dH']:.2f} (spec: homing vs lawnmower about 0.96), n {mh['n']}, excluded {mh['n_excluded_w_lt_12']}", failures)

    print("[M6/M7] pairing, Delta_deaf, McNemar, Poisson-binomial, KM, bootstrap")
    blind_lm = [_synthetic_episode("pair", syn_lawnmower(p, s, None, X, Y, z_plat), s, X, Y, z_src, shallow_snr, "blind", i) for i, (p, s) in enumerate(geos)]
    pr = pair_real_blind(real_lm, blind_lm, [episode_metrics(e, False) for e in real_lm], [episode_metrics(e, False) for e in blind_lm])
    _check(pr["prefix_identical"] == pr["n"] and pr["outcome_agreement"] == pr["n"] and abs(pr["delta_deaf"]) < 1e-9 and pr["arrival_within_1"] == pr["n_both_arrive"],
           f"blind lawnmower: real = B prefix in {pr['prefix_identical']}/{pr['n']}, outcome agreement {pr['outcome_agreement']}, Delta_deaf {pr['delta_deaf']:+.2f}", failures)
    _check(abs(mcnemar_exact(0, 10) - 2 / 1024) < 1e-12 and mcnemar_exact(3, 3) == 1.0, "exact McNemar p(0, 10) = 2/1024", failures)
    lo, hi, mu = poisson_binomial_interval(np.full(100, 0.3))
    _check(lo <= 30 <= hi and 20 <= lo and hi <= 40 and abs(mu - 30) < 1e-9, f"Poisson-binomial 95 % interval of 100 x Bernoulli(0.3) = [{lo}, {hi}]", failures)
    km = km_survival(np.array([50, 100, 150, CENSOR, CENSOR]), np.array([1, 1, 1, 0, 0], bool))
    _check(abs(km["100"] - 0.6) < 1e-12 and abs(km[str(K_LAST)] - 0.4) < 1e-12, "Kaplan-Meier S(100) = 0.6, S(865) = 0.4 (censored at 866)", failures)
    x = np.random.default_rng(3).normal(0, 1, 200)
    ci_ = boot_ci(x, B=4000)
    hc = hier_boot_ci([np.random.default_rng(i).normal(i, 0.1, 50) for i in range(4)], B=1000)
    flat = boot_ci(np.concatenate([np.random.default_rng(i).normal(i, 0.1, 50) for i in range(4)]), B=1000)
    _check(ci_[0] < x.mean() < ci_[1] and (hc[1] - hc[0]) > 3 * (flat[1] - flat[0]), f"bootstrap CI covers the mean; hierarchical CI {hc[1] - hc[0]:.2f} wider than flat {flat[1] - flat[0]:.2f} when seeds differ", failures)

    print("[M4] frozen classifier against the prototype file")
    if PROTOTYPE.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("geomclass_proto", PROTOTYPE)
        gc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gc)
        prng = np.random.default_rng(7)
        same, n_cmp, worst = 0, 0, 0.0
        for name, (gen, kw, _cls) in gc.PATTERNS.items():
            for pn in (0.0, 0.25):
                for _ in range(2):
                    p, s = gc.draw_start_source(prng)
                    tr = gen(p.copy(), s, prng, pn, **kw)
                    for w in (400, 864):
                        fa, fb = gc.features(tr, p, w), features(tr, p, w)
                        n_cmp += 1
                        keys = ("BI", "n_uturn", "clip_frac", "edge_frac", "revisit_frac", "straightness", "datum_returns", "n_sig_turns", "run4_frac")
                        dv = max(abs(float(fa[k]) - float(fb[k])) for k in keys)
                        worst = max(worst, dv)
                        same += (gc.classify(fa) == classify(fb)) and dv < 1e-9
        _check(same == n_cmp, f"copy matches prototype labels and rule features on {same}/{n_cmp} synthetic tracks (max |diff| {worst:.1e})", failures)
    else:
        print(f"  skip  prototype not found at {PROTOTYPE}")

    if classifier_check:
        reps, seed = classifier_check
        print(f"[T0e] frozen classifier on a fresh synthetic library (reps {reps}, seed {seed})")
        if PROTOTYPE.exists():
            cr = np.random.default_rng(seed)
            rows = []
            for name, (gen, kw, cls) in gc.PATTERNS.items():
                for pn in (0.0, -0.5, 0.1, 0.25):
                    for _ in range(reps):
                        p, s = gc.draw_start_source(cr)
                        tr = gen(p.copy(), s, cr, pn, **kw)
                        f = features(tr, p, 864)
                        rows.append((cls, classify(f)))
            grid = [b == "GRID" for a, b in rows if a == "GRID"]
            fg = [b == "GRID" for a, b in rows if a != "GRID"]
            rec, fpr = float(np.mean(grid)), float(np.mean(fg))
            _check(rec >= 0.95, f"GRID recall at 864 steps {rec:.3f} ({sum(grid)}/{len(grid)}), gate >= 0.95", failures)
            _check(fpr <= 0.01, f"false-GRID rate {fpr:.4f} ({sum(fg)}/{len(fg)}), gate <= 0.01", failures)
        else:
            print("  skip  the synthetic library lives in the prototype file, which is missing")

    print(f"selftest: {len(failures)} failure(s), {time.time() - t0:.1f}s")
    for f in failures:
        print("  FAILED: " + f)
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--classifier-check", nargs=2, type=int, metavar=("REPS", "SEED"), help="with --selftest: rerun the frozen classifier on a fresh synthetic library (T0e)")
    ap.add_argument("--gate", nargs="+", help="stage dirs with eval_episodes/ (or seed dirs: every stage under them)")
    ap.add_argument("--gate-last-only", action="store_true", help="only the last checkpoint file of each stage")
    ap.add_argument("--tracks", nargs="+", help="evaluate_tracks.py JSON files")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--lm-ref", default=None, help="policy_id of the LawnmowerFixed reference (SI = 1, I_LE = 0)")
    ap.add_argument("--anchor-ref", nargs="*", default=[], help="policy_ids of the persistent-random anchors (CRW, Koopman 20 km)")
    ap.add_argument("--allow-partial", action="store_true", help="keep track files whose status is not 'ok' or that list pairing "
                    "mismatches, and episodes cut by --max-steps (excluded by default)")
    ap.add_argument("--paper-a-rows", nargs="+", help="Paper A transfer-site rollouts rows_<slug>.pkl (real tracks, no SNR)")
    ap.add_argument("--audit-export", type=int, default=0, metavar="N", help="with --selftest: write N tracks per synthetic "
                    "pattern (incl. the adversarial ones) to output/behaviour/audit_synthetic_tracks.json for the T0g audit set")
    args = ap.parse_args()
    if args.selftest:
        return selftest(classifier_check=tuple(args.classifier_check) if args.classifier_check else None, audit_export=args.audit_export)
    eps: list[dict] = []
    extra = {"inputs": []}
    if args.gate:
        for d in expand_gate_dirs(args.gate):
            got = load_gate_stage(d, args.gate_last_only)
            eps += got
            extra["inputs"].append({"gate_stage": str(d), "episodes": len(got), "sites": got[0]["meta"]["sites"] if got else None,
                                    "prop_mode": got[0]["meta"]["prop_mode"] if got else None, "freq_hz": got[0]["meta"]["freq_hz"] if got else None})
    if args.tracks:
        excl = {"files_excluded": 0, "episodes_excluded": 0, "files": []}
        for f in args.tracks:
            inf: dict = {}
            got = load_tracks_file(Path(f), allow_partial=args.allow_partial, info=inf)
            eps += got
            extra["inputs"].append({"tracks": str(f), "episodes": len(got), **{k: v for k, v in inf.items() if k != "file"}})
            excl["files_excluded"] += int(inf.get("excluded_file", False))
            excl["episodes_excluded"] += int(inf.get("n_excluded_episodes", 0))
            if inf.get("excluded_file") or inf.get("n_excluded_episodes"):
                excl["files"].append(inf)
        extra["excluded"] = excl
    if args.paper_a_rows:
        for f in args.paper_a_rows:
            got = load_paper_a_rows(Path(f))
            eps += got
            extra["inputs"].append({"paper_a_rows": str(f), "episodes": len(got)})
    if not eps:
        ap.error("nothing to do: give --selftest, --gate, --tracks or --paper-a-rows (or every track file was excluded)")
    tag = args.tag or ("gate" if args.gate else ("tracks" if args.tracks else "paper_a"))
    run(eps, tag, args.n_boot, args.lm_ref, args.anchor_ref, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
