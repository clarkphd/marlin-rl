#!/usr/bin/env python
"""Review 8 (22 Nov 2026): potential against in situ temperature in the Mackenzie sound speed at ATL3.

1. Convention of each sound speed source (asserted from the files, not only from their notes):
   * the archived ATL3 pool (paper_b/cache/atl3_pool_full.npz; train_tb and eval_tb are its blocks): the water of
     Stage 1 (median profile) and Stage 2 (a reference date's profile), and the box-mean of the range-dependent field.
     Tested against Mackenzie of the patch-mean potential temperature fed direct and converted to in situ
     (cache/atl3_ts_profiles.npz, T_pot and S at the CMEMS levels). Same test at the Celtic Sea as a control.
   * the range-dependent field (cache/<site>_field3d.npz): converted per column, then anchored to the pool box-mean
     (build_site_field3d.py); anchor_rms per site.
   * field estimates (cache/atl3_ch6_volume_{train,eval}_my.npz): record notes, and the share of members that are
     expansion rows from the in situ analysis record (used_source == 1).
   * Stage 4b estimate sets (ch6_selected_*_timeonly_my / _corrected): record notes; Delta c = c_cand - c_ref, both
     from the same in situ record.
2. Delta c_T(z) = c(in situ T) - c(potential T), Mackenzie (1981), TEOS-10 conversion (gsw, via
   marlin.ocean.sound_speed.insitu_temperature at the site latitude), per date of the training block on the
   simulator depth grid; its maximum, value at the sound channel axis (depth of minimum sound speed of the training
   median) and at the seabed (4924 m, the flat seabed of Stage 1), against sigma_target of the ATL3 sets.
3. 15 Hz propagation loss on the training grid with the water as run (potential) and with Delta c_T(z) of the
   reference date added (in situ), on four ATL3 transects (two episodes; range-dependent and range-independent to the
   farthest corner). Statistics as review8_grid.py: water cells, range >= 1 km, loss below 110 dB in the field as run.
Output: output/review8_ptemp.json.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROGV2 = paths.SIM
sys.path.insert(0, str(HERE))
import review8_grid as G  # noqa: E402  (sets sys.path and the working directory to the prog-v2 worktree)

from marlin.acoustics.cached import CachedPropagation  # noqa: E402
from marlin.ocean.sound_speed import insitu_temperature, mackenzie_ssp  # noqa: E402

OUT = HERE / "output" / "review8_ptemp.json"
C5 = PROGV2 / "experiments" / "paper_c" / "cache"


def conv_test(site: str, pool_path: Path, ts_path: Path, lat: float) -> dict:
    ts = np.load(ts_path, allow_pickle=True)
    pool = np.load(pool_path, allow_pickle=True)
    assert [str(x)[:10] for x in ts["dates"]] == [str(x)[:10] for x in pool["dates"]]
    z, zc = np.asarray(pool["depths"], float), np.asarray(ts["cmems_depths"], float)
    out = {}
    for name in ("potential", "insitu"):
        rows = []
        for Tp, S in zip(np.asarray(ts["T_pot"], float), np.asarray(ts["S"], float)):
            ok = np.isfinite(Tp) & np.isfinite(S)
            T = Tp[ok] if name == "potential" else insitu_temperature(Tp[ok], S[ok], zc[ok], lat)
            rows.append(np.interp(z, zc[ok], mackenzie_ssp(T, S[ok], zc[ok])))
        out[name] = float(np.sqrt(np.mean((np.asarray(rows) - np.asarray(pool["profiles"], float)) ** 2)))
    return out


def delta_profiles(lat: float):
    ts = np.load(HERE / "cache" / "atl3_ts_profiles.npz", allow_pickle=True)
    z, zc = np.asarray(ts["depths"], float), np.asarray(ts["cmems_depths"], float)
    dates = [str(x)[:10] for x in ts["dates"]]
    D, Cp = [], []
    for Tp, S in zip(np.asarray(ts["T_pot"], float), np.asarray(ts["S"], float)):
        ok = np.isfinite(Tp) & np.isfinite(S)
        cp = mackenzie_ssp(Tp[ok], S[ok], zc[ok])
        ci = mackenzie_ssp(insitu_temperature(Tp[ok], S[ok], zc[ok], lat), S[ok], zc[ok])
        D.append(np.interp(z, zc[ok], ci - cp))
        Cp.append(np.interp(z, zc[ok], cp))
    return dates, z, np.asarray(D), np.asarray(Cp), zc


def main() -> int:
    lat = 0.0  # ATL3 centre (sites.py region -0.2 to 0.2)
    res: dict = {}
    # 1. conventions
    res["pool_convention_rms_m_s"] = {
        "atl3": conv_test("atl3", PROGV2 / "experiments/paper_b/cache/atl3_pool_full.npz", HERE / "cache/atl3_ts_profiles.npz", lat),
        "celtic_sea": conv_test("celtic_sea", C5 / "celtic_sea_pool_full.npz", HERE / "cache/celtic_sea_ts_profiles.npz", 49.5)}
    print("pool convention rms:", res["pool_convention_rms_m_s"])
    res["field3d_anchor_rms_m_s"] = {}
    for f in sorted(C5.glob("*_field3d.npz")):
        a = np.load(f)["anchor_rms"]
        res["field3d_anchor_rms_m_s"][f.name.replace("_field3d.npz", "")] = {"median": float(np.median(a)), "max": float(a.max())}
    vol = {}
    for blk in ("train", "eval"):
        d = np.load(C5 / f"atl3_ch6_volume_{blk}_my.npz", allow_pickle=True)
        a = json.loads(str(d["attrs_json"]))
        sel = np.asarray(d["sel"])
        src = np.asarray(d["used_source"])
        member_src = src[sel]  # (dates, K): 1 = analysis expansion row (in situ record)
        vol[blk] = {"temperature_note": a["record_meta"]["temperature"],
                    "analysis_record_note": None, "sigma_target_m_s": float(a["sigma_target"]),
                    "n_dates": int(sel.shape[0]), "n_dates_expanded": int(np.asarray(d["expanded"]).sum()),
                    "members_from_insitu_analysis_pct": float(100.0 * member_src.mean()),
                    "dates_with_insitu_members": int((member_src.any(axis=1)).sum())}
        if "expansion" in a:
            st = np.load(a["expansion"]["analysis_record"], allow_pickle=True)
            vol[blk]["analysis_record_note"] = json.loads(str(st["meta_json"] if "meta_json" in st.files else st["attrs_json"])).get("temperature")
    res["volume_sets"] = vol
    sets = {}
    for var in ("timeonly_my", "corrected"):
        for blk in ("train", "eval"):
            d = np.load(C5 / f"atl3_ch6_selected_{blk}_{var}.npz", allow_pickle=True)
            a = json.loads(str(d["attrs_json"]))
            sp = PROGV2 / a["spacetime_file"]
            if not sp.exists():  # the records stay in the chapter 6 worktree that built the sets
                sp = paths.CH6_BUILD / a["spacetime_file"]
            st = np.load(sp, allow_pickle=True)
            meta = json.loads(str(st["meta_json"] if "meta_json" in st.files else st["attrs_json"]))
            sets[f"{var}_{blk}"] = {"record": a["spacetime_file"], "temperature_note": meta.get("temperature"),
                                    "sigma_target_m_s": float(a["sigma_target"])}
    res["profile_sets"] = sets
    print(json.dumps({"volume_sets": vol, "profile_sets": sets}, indent=1))

    # 2. sound speed difference profile
    dates, z, D, Cp, zc = delta_profiles(lat)
    pool_tr = np.load(PROGV2 / "experiments/paper_b/cache/atl3_train_tb.npz", allow_pickle=True)
    ntr = len(pool_tr["dates"])
    assert [str(x)[:10] for x in pool_tr["dates"]] == dates[:ntr]
    Dtr = D[:ntr]
    med = np.asarray(pool_tr["median"], float)
    axis_i = int(np.argmin(med))
    wet = zc[np.isfinite(np.load(HERE / "cache" / "atl3_ts_profiles.npz")["T_pot"][0])]
    seabed_flat = 4924.0
    i_sb = int(np.argmin(np.abs(z - seabed_flat)))
    mean_d = Dtr.mean(axis=0)
    sig = [vol["train"]["sigma_target_m_s"], vol["eval"]["sigma_target_m_s"]]
    res["delta_c"] = {
        "max_m_s": float(mean_d.max()), "depth_of_max_m": float(z[int(np.argmax(mean_d))]),
        "max_over_dates_m_s": float(Dtr.max()), "min_m_s": float(mean_d.min()),
        "axis_depth_m": float(z[axis_i]), "at_axis_m_s": float(mean_d[axis_i]),
        "at_seabed_m_s": float(mean_d[i_sb]), "seabed_depth_m": float(z[i_sb]),
        "deepest_cmems_level_m": float(wet.max()), "at_deepest_cmems_level_m_s": float(np.interp(wet.max(), z, mean_d)),
        "at_1000_m_s": float(np.interp(1000.0, z, mean_d)), "at_200_m_s": float(np.interp(200.0, z, mean_d)),
        "rms_over_depth_to_seabed_m_s": float(np.sqrt(np.mean(mean_d[z <= seabed_flat] ** 2))),
        "spread_over_dates_max_m_s": float((Dtr.max(axis=0) - Dtr.min(axis=0)).max()),
        "sigma_target_m_s": sig, "ratio_max_to_sigma": [float(mean_d.max() / s) for s in sig],
        "n_dates": ntr}
    # the same rms over depth as the field anchor (build_site_field3d.py: box-mean vs pool over the 573 levels)
    res["delta_c"]["rms_over_grid_m_s"] = float(np.sqrt(np.mean(Dtr ** 2)))
    # the bias of expansion members: at those 13 training dates the error of the member includes +Delta c_T(z)
    print("delta c:", json.dumps(res["delta_c"], indent=1))

    # 3. propagation loss
    env, cfg = G.setup("atl3")
    inner = env.unwrapped
    f = float(inner.source.frequency)
    limit = float(inner.source.source_level) - float(cfg.noise.level_db) - float(cfg.platform.sensor.threshold_db)
    assert limit == 90.0
    res_m = float(cfg.propagation.slice_resolution_m)
    tr = []
    for seed in (1, 2):
        env.reset(seed=seed)
        oc = inner.ocean
        date = oc.last_draw["field_3d_date"]
        dc = D[dates.index(date)]
        sx, sy = inner.source.xy
        zs = float(inner.source.depth)
        corner = max([(0, 0), (oc.x_size, 0), (0, oc.y_size), (oc.x_size, oc.y_size)], key=lambda c: (c[0] - sx) ** 2 + (c[1] - sy) ** 2)
        base = np.asarray(oc.sound_speeds, float).copy()
        assert base.shape[2] == dc.size
        for ri in (False, True):
            fields = {}
            for name, fld in (("potential", base), ("insitu", base + dc[None, None, :])):
                oc.sound_speeds = fld
                oc._range_independent_profile = None
                oc._build_interpolators()
                oc.bump_field_version()
                sl = oc.get_slice((sx, sy), corner, resolution=res_m, source_depth=zs, receiver_depth=10.0)
                if ri:
                    sl = CachedPropagation(None, oc, res_m)._range_independent_slice(sl)
                dzc, drc, _ = G.training_grid(sl)
                A, rr, zz, _ = G.solve(sl, f, zs, dzc, drc, 8, 0)
                fields[name] = A
            oc.sound_speeds = base
            oc._build_interpolators()
            oc.bump_field_version()
            seabed = np.interp(rr, np.asarray(sl.ranges, float), np.asarray(sl.bathymetry, float))
            water = (zz[None, :] <= seabed[:, None]) & (rr >= G.R_MIN)[:, None]
            P, I = fields["potential"], fields["insitu"]
            mask = water & np.isfinite(P) & np.isfinite(I) & (P < limit + G.MARGIN_DB)
            s = G.stats(I, P, mask, limit)
            s.update({"seed": seed, "date": date, "range_independent": ri, "length_m": float(sl.total_range),
                      "grid_dz_m": dzc * 100.0, "grid_dr_m": drc * 100.0,
                      "sum_sq": float(np.sum((I - P)[mask] ** 2)),
                      "n_flip": int(np.sum((I[mask] < limit) != (P[mask] < limit)))})
            tr.append(s)
            print(f"seed {seed} {date} {'RI' if ri else 'RD'}: rms {s['rms_db']:.2f} dB, median {s['median_abs_db']:.2f}, "
                  f"detect differs {s['detect_differs_pct']:.2f} %", flush=True)
    env.close()
    n = sum(t["n_cells"] for t in tr)
    res["pl"] = {"transects": tr, "rms_all_db": float(np.sqrt(sum(t["sum_sq"] for t in tr) / n)),
                 "detect_differs_all_pct": float(100.0 * sum(t["n_flip"] for t in tr) / n), "n_cells": n,
                 "rms_max_db": max(t["rms_db"] for t in tr), "detect_differs_max_pct": max(t["detect_differs_pct"] for t in tr)}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["pl"], indent=1, default=str)[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
