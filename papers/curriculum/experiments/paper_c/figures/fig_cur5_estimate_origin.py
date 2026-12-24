"""When one site's sound speed estimates come from (Paper C, Section V; 10 Nov 2026).

ATL3, held-out truth date 2025-08-24 (the date of fig_pcv4_ssp_sampling.py), from the selection file the environment
reads, cache/atl3_ch6_selected_eval_timeonly_my.npz. Every estimate is the site-centre column of the 1993-2025
reanalysis record on another date (no other place). Three subfigures, no letters drawn (subcaption letters them):
  year   the year of each selected profile, with the true date and the training block (not a candidate period
         of a held-out date)
  month  the calendar month of each selected profile, with the true date
  size   every selected deviation Delta c = c_cand - c_ref against depth (upper 1000 m), the forecast error sigma_c(z) and the
         root-mean-square of the 200 deviations at each depth
Nothing is chosen by eye: all 200 members of the selected set are drawn.

Figure audit, 11 Nov 2026: the legends say "reference date" (the term of Section V of the manuscript) where they said
"true date". No value is changed.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER_C = HERE.parent
SEL = (paths.CACHE
       / "atl3_ch6_selected_eval_timeonly_my.npz")
DATE = "2025-08-24"
Z_MAX = 1000.0
YEARS = (1993, 2025)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    import matplotlib.pyplot as plt

    import style
    from style import COLORS, INK, MUTED, TEXT_WIDTH_IN, apply_style, save, save_panels

    if a.out_dir:
        style.OUT = Path(a.out_dir)
    apply_style()
    z = np.load(SEL, allow_pickle=False)
    attrs = json.loads(str(z["attrs_json"]))
    i = int(np.flatnonzero(z["truth_dates"] == DATE)[0])
    sel = z["sel"][i]
    depth, sigma = z["depth_native"], z["sigma_c_native"]
    dev = z["cand_native"][sel].astype(float) - z["truth_native"][i].astype(float)
    assert float(z["sel_dx_km"][i].max()) == 0.0   # every estimate is the site-centre column
    when = z["cand_dates"][sel].astype("datetime64[D]")
    true = np.datetime64(DATE)
    year = when.astype("datetime64[Y]").astype(int) + 1970
    month = when.astype("datetime64[M]").astype(int) % 12 + 1
    assert year.min() >= YEARS[0] and year.max() <= YEARS[1] and true not in when
    frac = lambda d: (d.astype("datetime64[Y]").astype(int) + 1970  # noqa: E731
                      + (d - d.astype("datetime64[Y]")).astype(float) / 365.25)
    # the training block is not a candidate period of a held-out date
    block = [np.datetime64(attrs["window"]["block_first"]), np.datetime64(attrs["window"]["block_last"])]
    pool_train = np.load(SEL.with_name(SEL.name.replace("_eval_", "_train_")), allow_pickle=False)["truth_dates"].astype("datetime64[D]")
    assert not np.any((when >= pool_train[0]) & (when < block[0]))

    blue = COLORS["primary"]
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.55))
    y0, h = 0.19, 0.66
    ax_y = fig.add_axes([0.065, y0, 0.335, h])
    ax_m = fig.add_axes([0.475, y0, 0.185, h])
    ax_d = fig.add_axes([0.735, y0, 0.255, h])

    # year
    ny = np.bincount(year - YEARS[0], minlength=YEARS[1] - YEARS[0] + 1)
    ax_y.axvspan(frac(pool_train[0]), frac(block[0]), color=MUTED, alpha=0.22, lw=0)
    ax_y.bar(np.arange(YEARS[0], YEARS[1] + 1) + 0.5, ny, width=1.0, color=blue, ec="white", lw=0.6)
    ax_y.axvline(frac(true), color=INK, lw=0.9, ls=(0, (4, 2)))
    ax_y.set_xlim(YEARS[0], YEARS[1] + 1)
    ax_y.set_xticks([1995, 2005, 2015, 2025])
    ax_y.set_xlabel("Year of the estimate")
    ax_y.set_ylabel("Estimates", labelpad=2)
    ax_y.spines[["top", "right"]].set_visible(False)

    # month
    nm = np.bincount(month, minlength=13)[1:]
    ax_m.bar(np.arange(1, 13), nm, width=1.0, color=blue, ec="white", lw=0.6)
    day = (true - true.astype("datetime64[M]")).astype(int)
    ax_m.axvline(int(DATE[5:7]) - 0.5 + (day + 0.5) / 31.0, color=INK, lw=0.9, ls=(0, (4, 2)))
    ax_m.set_xlim(0.5, 12.5)
    ax_m.set_xticks(np.arange(1, 13))
    ax_m.set_xticklabels(list("JFMAMJJASOND"))
    ax_m.set_xlabel("Month of the estimate")
    ax_m.set_ylabel("Estimates", labelpad=2)
    ax_m.spines[["top", "right"]].set_visible(False)
    ax_m.plot([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="reference date")
    ax_m.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8, handlelength=1.6, borderaxespad=0.1)
    ax_y.plot([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="reference date")
    ax_y.fill_between([], [], [], color=MUTED, alpha=0.22, lw=0, label="training block")
    ax_y.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8, handlelength=1.6,
                borderaxespad=0.1, columnspacing=1.2)

    # size
    keep = depth <= depth[np.searchsorted(depth, Z_MAX)]   # one level past the axis limit, so the lines reach it
    for d in dev:
        ax_d.plot(d[keep], depth[keep], color=MUTED, lw=0.35, alpha=0.30)
    rms = np.sqrt(np.nanmean(dev ** 2, axis=0))
    ax_d.plot(rms[keep], depth[keep], color=blue, lw=1.6)
    ax_d.plot(-rms[keep], depth[keep], color=blue, lw=1.6)
    ax_d.plot(sigma[keep], depth[keep], color=INK, lw=1.2, ls=(0, (4, 2)))
    ax_d.plot(-sigma[keep], depth[keep], color=INK, lw=1.2, ls=(0, (4, 2)))
    ax_d.axvline(0, color=MUTED, lw=0.5)
    lim = float(np.ceil(np.nanmax(np.abs(dev[:, keep]))))
    ax_d.set_xlim(-lim, lim)
    ax_d.set_ylim(Z_MAX, 0)
    ax_d.set_xlabel(r"$\Delta c$ ($\mathrm{m\,s^{-1}}$)")
    ax_d.set_ylabel("Depth (m)", labelpad=2)
    ax_d.spines[["top", "right"]].set_visible(False)
    ax_d.plot([], [], color=INK, lw=1.2, ls=(0, (4, 2)), label="forecast error")
    ax_d.plot([], [], color=blue, lw=1.6, label="spread of estimates")
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, fontsize=8, handlelength=1.6,
                borderaxespad=0.1, labelspacing=0.2)

    name = "cur5_estimate_origin"
    save(fig, name, exts=("pdf", "png"))
    save_panels(fig, [("year", [ax_y]), ("month", [ax_m]), ("size", [ax_d])], name)
    doy = lambda d: (d - d.astype("datetime64[Y]")).astype(int)  # noqa: E731
    season = np.abs((doy(when) - doy(true) + 182) % 365 - 182)   # days from the calendar day of the true date
    age = (true - when).astype(float) / 365.25
    nums = {"site": "atl3", "date": DATE, "members": int(len(sel)), "years": [int(year.min()), int(year.max())],
            "years_used": int((ny > 0).sum()), "age_years_median": float(np.median(age)), "age_years_max": float(age.max()),
            "after_true_date": int((when > true).sum()),
            "calendar_days_from_true_median": float(np.median(season)), "within_60_calendar_days": int((season <= 60).sum()),
            "dx_km_max": float(z["sel_dx_km"][i].max()), "candidates_before_filter": int(z["n_raw"][i]),
            "candidates_after_filter": int(z["n_filtered"][i]), "rms_u": float(z["rms_u"][i]),
            "sigma_target_m_s": float(attrs["sigma_target"]),
            "rms_dev_over_sigma_upper_1000m": float(np.sqrt(np.nanmean((dev[:, depth <= Z_MAX] / sigma[depth <= Z_MAX]) ** 2)))}
    (style.OUT / f"{name}_numbers.json").write_text(json.dumps(nums, indent=1) + "\n")
    print(json.dumps(nums))
    return 0


if __name__ == "__main__":
    sys.exit(main())
