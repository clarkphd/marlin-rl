#!/usr/bin/env python3
"""Size and shape of the training estimate error in Stage 4A (fields) and Stage 4B (profiles), per site (1 Dec 2026).

Read-only. Sets as named in the configurations cur5_s4a.json / cur5_s4b.json (prog-v2 worktree):
  4A  experiments/paper_c/cache/<site>_ch6_volume_train_my.{npz,npy}: sel rows of the .npy (whole reanalysis volumes,
      native levels, 7 x 7 columns); truth = <site>_field3d.npz of the reference date interpolated to the native levels
      (as build_ch6_selected_volume.py); u = (c_obs - c_true) / sigma_c(z), sigma_c_native of the file.
  4B  experiments/paper_c/cache/<site>_ch6_selected_train_corrected.npz: cand_native[sel] against truth_native,
      u on the native levels with sigma_c_native; one profile per episode.
Every 4th reference date is used (about 45 of 179), all K = 200 members.
Outputs analysis_4b4a/error_sets.json and a printed table.
Measures (u unitless; dc in m/s):
  rms_u          over all water points (each native level counted once), the acceptance statistic of both builders
  rms_u_band     by depth band (0-50, 50-200, 200-1000, >1000 m)
  dc_rms_top     RMS of c_obs - c_true over the top 50 m (m/s)
  mean_share     share of u^2 in the depth-mean (member-wise mean of u over the column), i.e. a uniform shift
  horiz_share    4A only: share of u^2 that varies between the columns of one member (along-track change)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (every location; see paths.py)
import json
from pathlib import Path

import numpy as np

CACHE = paths.CACHE
SITES = ["atl3", "ne_pacific", "indian_ocean", "grand_banks", "celtic_sea", "nw_australia", "north_sea", "yellow_sea", "persian_gulf"]
BANDS = [(0, 50), (50, 200), (200, 1000), (1000, 1e5)]
STRIDE = 4


def band_rms(u, z, valid):
    out = {}
    for lo, hi in BANDS:
        m = (z >= lo) & (z < hi)
        v = u[..., m][valid[..., m]] if valid is not None else u[..., m]
        v = v[np.isfinite(v)]
        out[f"{lo:g}-{hi:g}"] = float(np.sqrt((v ** 2).mean())) if v.size else None
    return out


def set_4a(site):
    d = np.load(CACHE / f"{site}_ch6_volume_train_my.npz", allow_pickle=False)
    rec = np.load(CACHE / f"{site}_ch6_volume_train_my.npy", mmap_mode="r")
    f3 = np.load(CACHE / f"{site}_field3d.npz", allow_pickle=False)
    z = d["depth_native"].astype(float)
    sig = d["sigma_c_native"].astype(float)
    wm = d["water_mask"]
    f3i = {str(x)[:10]: k for k, x in enumerate(f3["dates"])}
    zs = f3["depths"].astype(float)
    U, DC = [], []
    for i in range(0, len(d["truth_dates"]), STRIDE):
        fa = f3["c"][f3i[str(d["truth_dates"][i])[:10]]].astype(float)
        tr = np.empty(wm.shape)
        for a in range(wm.shape[0]):
            for b in range(wm.shape[1]):
                tr[a, b] = np.interp(z, zs, fa[a, b])
        obs = np.asarray(rec[np.sort(d["sel"][i])], float)           # (K, lat, lon, level)
        dc = obs - tr[None]
        dc[:, ~wm] = np.nan
        U.append(dc / sig)
        DC.append(dc)
    U, DC = np.concatenate(U), np.concatenate(DC)                   # (n, lat, lon, level)
    fin = np.isfinite(U)
    rms = float(np.sqrt(np.nanmean(U ** 2)))
    colmean = np.nanmean(U, axis=3)                                  # depth mean per column
    mean_share = float(np.nanmean(colmean ** 2) / np.nanmean(U ** 2))
    horiz = np.nanmean(np.nanvar(U.reshape(U.shape[0], -1, U.shape[3]), axis=1))  # variance across columns, per member & level
    horiz_share = float(horiz / np.nanmean(U ** 2))
    top = DC[..., z < 50]
    return {"rms_u": rms, "rms_u_band": band_rms(U, z, fin), "dc_rms_top50_m_s": float(np.sqrt(np.nanmean(top ** 2))),
            "dc_mean_top50_m_s": float(np.nanmean(top)), "mean_share": mean_share, "horiz_share": horiz_share,
            "u_mean": float(np.nanmean(U)), "n_members": int(U.shape[0])}


def set_4b(site):
    d = np.load(CACHE / f"{site}_ch6_selected_train_corrected.npz", allow_pickle=False)
    z = d["depth_native"].astype(float)
    sig = d["sigma_c_native"].astype(float)
    U, DC = [], []
    for i in range(0, len(d["truth_dates"]), STRIDE):
        dc = d["cand_native"][d["sel"][i]].astype(float) - d["truth_native"][i][None].astype(float)
        U.append(dc / sig)
        DC.append(dc)
    U, DC = np.concatenate(U), np.concatenate(DC)
    fin = np.isfinite(U)
    rms = float(np.sqrt(np.nanmean(U ** 2)))
    colmean = np.nanmean(U, axis=1)
    top = DC[:, z < 50]
    return {"rms_u": rms, "rms_u_band": band_rms(U, z, fin), "dc_rms_top50_m_s": float(np.sqrt(np.nanmean(top ** 2))),
            "dc_mean_top50_m_s": float(np.nanmean(top)), "mean_share": float(np.nanmean(colmean ** 2) / np.nanmean(U ** 2)),
            "horiz_share": 0.0, "u_mean": float(np.nanmean(U)), "n_members": int(U.shape[0]),
            "dt_days_median": float(np.median(d["sel_dt_days"])), "dx_km_median": float(np.median(d["sel_dx_km"]))}


def main():
    out = {}
    for s in SITES:
        out[s] = {"4A": set_4a(s), "4B": set_4b(s)}
        a, b = out[s]["4A"], out[s]["4B"]
        f = lambda v: "  -  " if v is None else f"{v:5.2f}"
        print(f"{s:13s} rms_u A {a['rms_u']:.2f} B {b['rms_u']:.2f} | bands A {' '.join(f(v) for v in a['rms_u_band'].values())} "
              f"B {' '.join(f(v) for v in b['rms_u_band'].values())} | dc top50 A {a['dc_rms_top50_m_s']:.2f} B {b['dc_rms_top50_m_s']:.2f} "
              f"| mean share A {a['mean_share']:.2f} B {b['mean_share']:.2f} | horiz A {a['horiz_share']:.2f} | u mean A {a['u_mean']:+.2f} B {b['u_mean']:+.2f} "
              f"| B dt {b['dt_days_median']:.0f} d dx {b['dx_km_median']:.0f} km")
    (Path(__file__).resolve().parent / "error_sets.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
