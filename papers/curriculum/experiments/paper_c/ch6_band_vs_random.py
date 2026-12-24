"""The error of the corrected chapter-6 estimate against the deviation between two random training days, by depth band
(Paper C, Sections VI-D and VI-E; 5 Nov 2026).

At the North-east Pacific the estimate changes the loss field and the detection state over more of the field than two
random training days do (pl_calibration_rd.py --pairs ch6 against the random-day calibration). This records the
sound speed side of that comparison: for each site, the root-mean-square deviation pooled over the native reanalysis
levels of a depth band, (i) between each training reference state and every member of its selected set and (ii)
between two training reference states drawn at random (4000 ordered pairs, i != j, seed 0).

Reads <ch6-dir>/<site>_ch6_selected_train_timeonly_my.npz; writes output/ch6_band_vs_random.json.
Usage: python experiments/paper_c/ch6_band_vs_random.py [--ch6-dir DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import paths  # noqa: E402  (every location; see paths.py)

HERE = Path(__file__).resolve().parent
CH6_DIR = paths.CACHE
SITES = ["atl3", "ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia", "north_sea", "yellow_sea", "persian_gulf"]
BANDS = [(0, 50), (50, 200), (200, 500), (500, 1000), (1000, 7000), (500, 7000)]
N_PAIRS = 4000


def band_rms(dev: np.ndarray, z: np.ndarray, lo: float, hi: float) -> float | None:
    m = (z >= lo) & (z < hi)
    v = dev[:, m]
    v = v[np.isfinite(v)]
    return float(np.sqrt(np.mean(v ** 2))) if v.size else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ch6-dir", type=Path, default=CH6_DIR)
    args = ap.parse_args()
    out = {"method": __doc__.split("\n\n")[1].replace("\n", " "), "bands_m": [list(b) for b in BANDS], "sites": {}}
    for site in SITES:
        d = np.load(args.ch6_dir / f"{site}_ch6_selected_train_timeonly_my.npz", allow_pickle=False)
        z = d["depth_native"].astype(float)
        sel, cand, tru = d["sel"], d["cand_native"].astype(float), d["truth_native"].astype(float)
        est = np.concatenate([cand[sel[i]] - tru[i] for i in range(sel.shape[0])])
        rng = np.random.default_rng(0)
        a, b = rng.integers(0, len(tru), N_PAIRS), rng.integers(0, len(tru), N_PAIRS)
        keep = a != b
        rnd = tru[b[keep]] - tru[a[keep]]
        out["sites"][site] = {f"{lo}-{hi}": {"estimate_rms_m_s": band_rms(est, z, lo, hi), "random_rms_m_s": band_rms(rnd, z, lo, hi)}
                              for lo, hi in BANDS}
        out["sites"][site]["n_reference_dates"] = int(len(tru))
        print(site, " | ".join(f"{k}: {v['estimate_rms_m_s']:.2f} vs {v['random_rms_m_s']:.2f}"
                               for k, v in out["sites"][site].items() if isinstance(v, dict) and v["estimate_rms_m_s"] is not None))
    path = HERE / "output" / "ch6_band_vs_random.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
