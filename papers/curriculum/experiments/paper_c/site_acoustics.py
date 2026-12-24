#!/usr/bin/env python
"""Acoustic character of the nine sites at 15 Hz, for the paper's propagation explanation (4 Nov 2026).

For each site, from the site report (cache/<site>_site_report.json: GEBCO depth range and median over the 44 km box,
modal BST2.0 sediment class and its APL-UW sound-speed ratio) and the held-out profile pool on its median date
(pool_eval index 22, 2025-08-24, the profile of Fig. 2):

* profile features: surface sound speed; the minimum over the column and its depth (the sound-channel axis at the
  deep sites); the depth of the strongest negative gradient (the thermocline); the range of c over the water column;
  the deep gradient below 2000 m (hydrostatic, deep sites);
* the Pekeris first-mode cut-off frequency (Jensen et al., Computational Ocean Acoustics, Sec. 2.4.5)
  f_1 = c_w / (4 H sqrt(1 - (c_w / c_b)^2)), with c_w the depth-mean sound speed of the water column, c_b = ssr * c_w
  the sediment sound speed (the APL-UW ratio is to the sound speed of the water above the seabed) and H the water
  depth: at the box's median, shallowest and deepest points. A sediment slower than the water (ssr <= 1) traps no
  mode at any frequency;
* the seabed critical grazing angle arccos(c_w / c_b) where c_b > c_w;
* the 15 Hz wavelength c_w / 15 Hz.

Writes output/site_acoustics.json (read by prog3_macros.py and figures/fig_pcv4_sites_pl.py).
Run from the repository root with the venv python: python experiments/paper_c/site_acoustics.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sites  # noqa: E402

SITES = ["atl3", "ne_pacific", "indian_ocean", "celtic_sea", "grand_banks", "nw_australia", "north_sea", "yellow_sea", "persian_gulf"]
PROFILE_INDEX = 22
F_HZ = 15.0


def cutoff_hz(c_w: float, ssr: float, h: float) -> float | None:
    if ssr <= 1.0:
        return None
    return c_w / (4.0 * h * math.sqrt(1.0 - 1.0 / ssr ** 2))


def main() -> None:
    out = {}
    for site in SITES:
        rep = sites.site_report(site)
        sb, sed = rep["seabed"], rep["sediment"]
        pool = np.load(sites.SITES[site]["pool_eval"], allow_pickle=True)
        z = np.asarray(pool["depths"], float)
        c = np.asarray(pool["profiles"][PROFILE_INDEX], float)
        date = str(pool["dates"][PROFILE_INDEX])[:10]
        h_med = float(sb["median_depth_m"])
        wet = (z <= h_med) & np.isfinite(c)
        zw, cw = z[wet], c[wet]
        c_mean = float(np.trapezoid(cw, zw) / (zw[-1] - zw[0])) if len(zw) > 1 else float(cw.mean())
        ssr = float(sed["modal_properties"]["ssr"])
        grad = np.gradient(cw, zw) if len(zw) > 2 else np.zeros_like(cw)
        i_min = int(np.argmin(cw))
        upper = zw <= min(400.0, zw[-1])
        i_th = int(np.argmin(np.where(upper, grad, np.inf)))
        deep = zw >= 2000.0
        deep_grad = float(np.polyfit(zw[deep], cw[deep], 1)[0]) if deep.sum() > 3 else None
        # Convergence-zone geometry (deep sites): the depth below the axis where c returns to its surface value
        # (the conjugate or critical depth); a zone forms when the seabed lies deeper (positive depth excess).
        below = zw > zw[i_min]
        conj = None
        if below.any() and cw[below].max() >= cw[0]:
            j = int(np.argmax(below & (cw >= cw[0])))
            conj = float(np.interp(cw[0], [cw[j - 1], cw[j]], [zw[j - 1], zw[j]]))
        h15 = (c_mean / (4.0 * F_HZ * math.sqrt(1.0 - 1.0 / ssr ** 2))) if ssr > 1 else None
        f_med = cutoff_hz(c_mean, ssr, h_med)
        f_shallow = cutoff_hz(c_mean, ssr, float(sb["min_depth_m"]))
        f_deep = cutoff_hz(c_mean, ssr, float(sb["max_depth_m"]))
        out[site] = {
            "date": date, "class": sites.SITES[site].get("site_class"),
            "depth_m": {"min": sb["min_depth_m"], "median": h_med, "max": sb["max_depth_m"]},
            "sediment": {"class": sed["modal_class"], "ssr": ssr, "c_b": ssr * c_mean},
            "profile": {"z_m": zw.round(1).tolist(), "c_m_s": cw.round(2).tolist(),
                        "surface_c": float(cw[0]), "min_c": float(cw[i_min]), "min_depth_m": float(zw[i_min]),
                        "thermocline_depth_m": float(zw[i_th]), "thermocline_grad_s": float(grad[i_th]),
                        "column_range_m_s": float(cw.max() - cw.min()), "bottom_c": float(cw[-1]),
                        "deep_gradient_per_s": deep_grad, "mean_c": c_mean},
            "wavelength_m": c_mean / F_HZ,
            "cutoff_hz": {"median": f_med, "at_shallowest": f_shallow, "at_deepest": f_deep},
            "critical_angle_deg": math.degrees(math.acos(1.0 / ssr)) if ssr > 1 else None,
            "conjugate_depth_m": conj, "depth_excess_m": (h_med - conj) if conj is not None else None,
            "depth_for_cutoff_at_15hz_m": h15,
            "below_cutoff_at_median": (f_med is None) or (F_HZ < f_med),
        }
        o = out[site]
        fc = "no trapped modes (slow seabed)" if f_med is None else f"f1 {f_med:.1f} Hz at median, {f_deep:.1f}-{f_shallow:.1f} Hz over the box"
        print(f"{site:13s} {o['class']:7s} H {sb['min_depth_m']:.0f}-{sb['max_depth_m']:.0f} (med {h_med:.0f}) m, {sed['modal_class']:20s} ssr {ssr:.3f}; "
              f"c surf {o['profile']['surface_c']:.1f} min {o['profile']['min_c']:.1f} at {o['profile']['min_depth_m']:.0f} m, "
              f"thermocline {o['profile']['thermocline_depth_m']:.0f} m, column range {o['profile']['column_range_m_s']:.1f} m/s; {fc}")
    (HERE / "output" / "site_acoustics.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
