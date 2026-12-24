"""Build the ATL3 space-time sound speed dataset: every daily 00:00 CMEMS step for all 25 columns.

Writes experiments/paper_c/cache/atl3_spacetime.npz with keys dates (ISO strings), lat, lon,
depth (CMEMS levels), c (time, depth, lat, lon) float32, T (same), S (same), gaps (dates skipped).
Progress and failures are logged to cache/atl3_spacetime.log so a crash is diagnosable.
Partial results are checkpointed to cache/atl3_spacetime_partial.npz after every chunk.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sites  # noqa: E402

CACHE = sites.CACHE
OUT = CACHE / "atl3_spacetime.npz"
PARTIAL = CACHE / "atl3_spacetime_partial.npz"
LOG = CACHE / "atl3_spacetime.log"
START, END = "2022-06-01", "2025-12-31"
CHUNK = 100

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(LOG), logging.StreamHandler(sys.stdout)])
log = logging.getLogger("atl3_spacetime")


def main() -> None:
    import copernicusmarine as cm
    from marlin.ocean.sound_speed import mackenzie_ssp_from_potential as mack

    reg = sites.SITES["atl3"]["region"]
    kw = dict(minimum_latitude=reg["lat_min"], maximum_latitude=reg["lat_max"],
              minimum_longitude=reg["lon_min"], maximum_longitude=reg["lon_max"],
              start_datetime=START, end_datetime=END)
    log.info("opening thetao and so for %s", reg)
    ds_t = cm.open_dataset(dataset_id="cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i", variables=["thetao"], **kw)
    ds_s = cm.open_dataset(dataset_id="cmems_mod_glo_phy-so_anfc_0.083deg_PT6H-i", variables=["so"], **kw)
    daily_t = ds_t.sel(time=ds_t.time.dt.hour == 0)
    daily_s = ds_s.sel(time=ds_s.time.dt.hour == 0)
    times = daily_t.time.values
    assert np.array_equal(times, daily_s.time.values), "thetao and so time axes differ"
    lat, lon, depth = daily_t.latitude.values, daily_t.longitude.values, daily_t.depth.values
    log.info("%d daily steps, %d depths, %d lat x %d lon", len(times), len(depth), len(lat), len(lon))
    n = len(times)
    T = np.full((n, len(depth), len(lat), len(lon)), np.nan, np.float32)
    S = np.full_like(T, np.nan)
    ok = np.zeros(n, bool)
    done = 0
    if PARTIAL.exists():
        p = np.load(PARTIAL)
        if p["T"].shape == T.shape:
            T[:], S[:], ok[:] = p["T"], p["S"], p["ok"]
            done = int(p["done"])
            log.info("resuming from partial checkpoint at step %d", done)
    for i0 in range(done, n, CHUNK):
        i1 = min(n, i0 + CHUNK)
        t0 = time.time()
        for attempt in range(3):
            try:
                T[i0:i1] = daily_t["thetao"].isel(time=slice(i0, i1)).values
                S[i0:i1] = daily_s["so"].isel(time=slice(i0, i1)).values
                ok[i0:i1] = True
                break
            except Exception as exc:  # noqa: BLE001
                log.warning("chunk %d:%d attempt %d failed: %s", i0, i1, attempt + 1, str(exc)[:200])
                time.sleep(10)
        else:
            log.error("chunk %d:%d skipped after 3 attempts", i0, i1)
        log.info("%4d/%d  %s .. %s  %.1fs", i1, n, str(times[i0])[:10], str(times[i1 - 1])[:10], time.time() - t0)
        np.savez(PARTIAL, T=T, S=S, ok=ok, done=i1)
    ds_t.close(); ds_s.close()
    dates = np.array([str(t)[:10] for t in times])
    gaps = dates[~ok]
    # a day whose surface value is NaN everywhere is a missing day, not a seabed
    missing = ok & np.isnan(T[:, 0]).all(axis=(1, 2))
    if missing.any():
        log.warning("%d loaded days have all-NaN surface values; recorded as gaps", int(missing.sum()))
        gaps = np.concatenate([gaps, dates[missing]])
        ok &= ~missing
    lat_c = 0.5 * (reg["lat_min"] + reg["lat_max"])
    c = np.full_like(T, np.nan)
    for j in range(len(lat)):
        for k in range(len(lon)):
            Tj, Sj = T[:, :, j, k].astype(np.float64), S[:, :, j, k].astype(np.float64)
            valid = ~(np.isnan(Tj) | np.isnan(Sj))
            cc = np.full(Tj.shape, np.nan)
            D = np.broadcast_to(depth.astype(np.float64)[None, :], Tj.shape)
            cc[valid] = mack(Tj[valid], Sj[valid], D[valid], float(lat[j]))
            c[:, :, j, k] = cc
    keep = ok
    np.savez_compressed(OUT, dates=dates[keep], lat=lat, lon=lon, depth=depth, c=c[keep], T=T[keep], S=S[keep], gaps=gaps)
    log.info("wrote %s  c shape %s  gaps %d", OUT, c[keep].shape, len(gaps))


if __name__ == "__main__":
    main()
