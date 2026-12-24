"""What the mismatch model is: the estimate-minus-truth sound speed deviation of a stale CMEMS state, by age, at the nine sites.

For each site the full dated record (training block + held-out block, 224 states at a 5-6 day stride) is paired with
itself: the truth is the later state, the estimate is the same site's state L days earlier (the ``lagged`` observed-profile
mode of ``marlin.ocean.mismatch``, which draws L uniformly in a window and takes the pool state nearest to it). Exact
pairwise date differences are binned (1-7, 8-30, 31-90, 91-365 d); the reference lines are the random pair (any age)
and the training median used as the estimate (the C4-clim arm). Everything is computed over the wet column only,
depths <= min(valid CMEMS column, median GEBCO seabed), because the pools are padded with a constant value below the
valid column. Pure numpy; no environment is built. Run from the repository root.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style  # noqa: F401  (puts the paper_c and paper_a figure modules on the path)
import sites
from style import CLASS_COLORS, CLASS_LABEL, COLORS, INK, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels

NAME = "pcv4_mismatch"
#: Site order, grouped by regime (rows of the figure). The four training sites of the C2-C4 stages are tagged.
ROWS = [
    ("deep", [("atl3", "ATL3"), ("ne_pacific", "North-east Pacific"), ("indian_ocean", "Central Indian Ocean")]),
    ("shelf", [("celtic_sea", "Celtic Sea"), ("grand_banks", "Grand Banks"), ("nw_australia", "North-west Australia")]),
    ("shallow", [("north_sea", "Southern North Sea"), ("yellow_sea", "Yellow Sea"), ("persian_gulf", "Persian Gulf")]),
]
TRAINING_SITES = {"atl3", "ne_pacific", "celtic_sea", "nw_australia"}
BINS = [(1, 7), (8, 30), (31, 90), (91, 365)]
BIN_LABELS = ["1-7", "8-30", "31-90", "91-365"]


def load_record(site: str) -> dict:
    s = sites.SITES[site]
    tr = np.load(s["pool_train"])
    ev = np.load(s["pool_eval"])
    rep = sites.site_report(site)
    z = np.asarray(tr["depths"], dtype=float)
    P = np.concatenate([tr["profiles"], ev["profiles"]]).astype(float)
    dates = np.concatenate([tr["dates"], ev["dates"]]).astype("datetime64[D]")
    valid = float(rep["cmems_valid_column_m"])
    seabed = float(rep["seabed"]["median_depth_m"])
    wet_max = min(valid, seabed)
    wet = z <= wet_max
    return {"z": z, "P": P, "dates": dates, "median": np.asarray(tr["median"], dtype=float), "valid": valid,
            "seabed": seabed, "wet": wet, "wet_max": wet_max, "n_train": len(tr["profiles"]), "n_eval": len(ev["profiles"])}


def pair_stats(P: np.ndarray, dates: np.ndarray, wet: np.ndarray) -> dict:
    """Estimate-minus-truth statistics over the wet column for every unordered pair, by age bin.

    The estimate is the earlier state, the truth the later one; each unordered pair is counted once. Returns, per
    bin, the pooled std of the per-depth deviation, the pooled RMS, the per-pair RMS quantiles, the median age and
    the number of pairs. Loops over the estimate so no pair stack is held in memory.
    """
    X = P[:, wet]
    days = dates.astype("datetime64[D]").astype(np.int64)
    age = days[None, :] - days[:, None]  # age[i, j] = date_j - date_i, positive when j is later
    out = {}
    for label, (lo, hi) in list(zip(BIN_LABELS, BINS)) + [("random", (1, None))]:
        s = s2 = 0.0
        cnt = 0
        rms, ages = [], []
        for i in range(len(X)):
            a = age[i]
            m = a >= lo
            if hi is not None:
                m &= a <= hi
            if not m.any():
                continue
            dev = X[i][None, :] - X[m]  # estimate (state i) minus truth (later states)
            s += dev.sum()
            s2 += (dev ** 2).sum()
            cnt += dev.size
            rms.append(np.sqrt((dev ** 2).mean(axis=1)))
            ages.append(a[m])
        rms = np.concatenate(rms)
        ages = np.concatenate(ages)
        mean = s / cnt
        out[label] = {"pooled_std": float(np.sqrt(max(s2 / cnt - mean ** 2, 0.0))), "pooled_rms": float(np.sqrt(s2 / cnt)),
                      "pooled_mean": float(mean), "rms_q16": float(np.percentile(rms, 16)), "rms_q50": float(np.median(rms)),
                      "rms_q84": float(np.percentile(rms, 84)), "age_median_d": float(np.median(ages)), "age_min_d": int(ages.min()),
                      "age_max_d": int(ages.max()), "n_pairs": int(rms.size)}
    return out


def clim_stats(P: np.ndarray, median: np.ndarray, wet: np.ndarray) -> dict:
    dev = median[wet][None, :] - P[:, wet]  # the training median as the estimate, each day as the truth
    rms = np.sqrt((dev ** 2).mean(axis=1))
    return {"pooled_std": float(dev.std()), "pooled_rms": float(np.sqrt((dev ** 2).mean())), "rms_q16": float(np.percentile(rms, 16)),
            "rms_q50": float(np.median(rms)), "rms_q84": float(np.percentile(rms, 84)), "n": int(len(P))}


def row_label(ax, text: str):
    """A bold row label at the figure's left edge, level with the first line of the axes' (two-line) title.

    x is in figure coordinates and y in the title's own bounding box (its top), so the label follows the title wherever
    the layout puts it. It is left out of the constrained layout (anchored to the figure edge, it would otherwise hold
    the left margin open); the y labels set the margin. Returned so that the row's subfigure file includes it.
    """
    t = ax.annotate(text, xy=(0.004, 1.0), xycoords=("figure fraction", ax.title), ha="left", va="top", fontsize=8,
                    fontweight="bold", color=INK, annotation_clip=False)
    t.set_in_layout(False)
    return t


def main() -> None:
    apply_style()
    sig = json.loads((PAPER_C / "output" / "sigma_target.json").read_text())
    sigma_target_atl3 = float(sig["atl3"]["paper_equation"]["forecast_insitu"]["valid_column"])

    results = {}
    for regime, row in ROWS:
        for site, label in row:
            rec = load_record(site)
            st = pair_stats(rec["P"], rec["dates"], rec["wet"])
            cl = clim_stats(rec["P"], rec["median"], rec["wet"])
            results[site] = {"label": label, "regime": regime, "wet_max_m": rec["wet_max"], "n_wet_levels": int(rec["wet"].sum()),
                             "valid_column_m": rec["valid"], "seabed_median_m": rec["seabed"], "n_states": int(len(rec["P"])),
                             "n_train": rec["n_train"], "n_eval": rec["n_eval"], "by_age": st, "training_median_as_estimate": cl}
            print(f"{label:24s} wet 0-{rec['wet_max']:.0f} m ({int(rec['wet'].sum())} levels): " +
                  "  ".join(f"{k} {v['pooled_std']:.2f}" for k, v in st.items()) + f"  clim {cl['pooled_std']:.2f}")

    # Designed at the printed width (figure*, natural size): 8 pt text, 7 pt ticks. Layout (5 Nov 2026 audit): the
    # three sites of a regime share one y axis (numbers and label on the first column only) and all nine share the age
    # axis (ticks on the bottom row only, one axis label); each panel's wet column is the second line of its title, not
    # text inside the data area; the row label sits on the first title line, at the left edge. The age axis ends at
    # 500 d (the longest bin ends at 365 d). The published error at ATL3 is named, with its value, in the legend.
    fig, axes = plt.subplots(3, 3, figsize=(TEXT_WIDTH_IN, 6.45), sharex=True, sharey="row", layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, hspace=0.03, wspace=0.025)
    title_pad = 3.0  # pt
    row_labels = []
    for r, (regime, row) in enumerate(ROWS):
        col = CLASS_COLORS[regime]
        ymax = 0.0
        for c, (site, label) in enumerate(row):
            ax = axes[r, c]
            res = results[site]
            st = res["by_age"]
            x = np.array([st[b]["age_median_d"] for b in BIN_LABELS])
            xlo = np.array([st[b]["age_min_d"] for b in BIN_LABELS])
            xhi = np.array([st[b]["age_max_d"] for b in BIN_LABELS])
            std = np.array([st[b]["pooled_std"] for b in BIN_LABELS])
            q16 = np.array([st[b]["rms_q16"] for b in BIN_LABELS])
            q50 = np.array([st[b]["rms_q50"] for b in BIN_LABELS])
            q84 = np.array([st[b]["rms_q84"] for b in BIN_LABELS])
            # per-pair RMS: median with the 16-84 % band across pairs
            ax.fill_between(x, q16, q84, color=col, alpha=0.18, lw=0, zorder=1)
            ax.plot(x, q50, color=col, lw=1.0, ls="--", marker="s", ms=3.6, mfc="white", mew=0.9, zorder=3)
            # pooled std of the per-depth deviation, with the bin extent
            ax.errorbar(x, std, xerr=[x - xlo, xhi - x], fmt="o", color=col, ms=4.2, lw=1.3, elinewidth=0.8, capsize=0, zorder=4)
            ax.plot(x, std, color=col, lw=1.3, zorder=4)
            # references: any two states, and the training median as the estimate (C4-clim)
            ax.axhline(st["random"]["pooled_std"], color=INK, lw=0.8, ls="--", zorder=2)
            ax.axhline(res["training_median_as_estimate"]["pooled_std"], color=INK, lw=0.8, ls=":", zorder=2)
            if site == "atl3":
                ax.axhline(sigma_target_atl3, color=COLORS["danger"], lw=0.9, ls="-.", zorder=2)
            ymax = max(ymax, st["random"]["rms_q84"], res["training_median_as_estimate"]["pooled_std"], q84.max(),
                       sigma_target_atl3 if site == "atl3" else 0.0)
            tag = " (training site)" if site in TRAINING_SITES else ""
            ax.set_title(f"{label}{tag}\nwet column 0–{res['wet_max_m']:.0f} m, {res['n_wet_levels']} levels", fontsize=8,
                         pad=title_pad, linespacing=1.25)
            ax.set_xscale("log")
            ax.set_xlim(1.0, 500.0)
            ax.set_xticks([1, 7, 30, 90, 365])
            ax.set_xticklabels(["1", "7", "30", "90", "365"])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
        axes[r, 0].set_ylim(0.0, 1.12 * ymax)  # shared by the row: the largest of its three panels
        axes[r, 0].set_ylabel("Deviation (m s$^{-1}$)")
        # the regime name only: each row is a LaTeX subfigure lettered (a)-(c) by subcaption (5 Nov 2026), no letter drawn
        row_labels.append(row_label(axes[r, 0], CLASS_LABEL[regime]))
    axes[2, 1].set_xlabel("Age of the estimate (days)")  # one label for the shared age axis, under the middle column
    band = Patch(facecolor=INK, alpha=0.18, lw=0)
    handles = [
        Line2D([], [], color=INK, lw=1.3, marker="o", ms=4.2, label="Standard deviation over all pairs and depths (bar: bin extent)"),
        (band, Line2D([], [], color=INK, lw=1.0, ls="--", marker="s", ms=3.6, mfc="white", mew=0.9)),
        Line2D([], [], color=INK, lw=0.8, ls="--", label="Any two states of the record (random pair)"),
        Line2D([], [], color=INK, lw=0.8, ls=":", label="Training median as the estimate (Climatological Control)"),
        Line2D([], [], color=COLORS["danger"], lw=0.9, ls="-.",
               label=f"GLO12 published error at ATL3, $\\sigma_{{\\mathrm{{target}}}}$ = {sigma_target_atl3:.2f} m s$^{{-1}}$"),
    ]
    labels = [h.get_label() if not isinstance(h, tuple) else "Per-pair root mean square: median and 16–84 % band" for h in handles]
    fig.legend(handles=handles, labels=labels, loc="outside lower center", ncol=2, fontsize=8, frameon=False, columnspacing=2.0, handlelength=2.8,
               handler_map={tuple: HandlerTuple(ndivide=1)})

    save(fig, NAME, exts=("pdf", "png"))
    # The panels are the regime rows, (a) deep, (b) shelf and (c) shallow, each with its three sites and row label; the
    # legend serves all three and is a strip beneath them. The rows span the whole 7.14 in width, so the pad is 1 pt
    # (the default 2 pt would print them 7.14-7.15 in wide).
    save_panels(fig, [(k, [*axes[r], row_labels[r]]) for r, k in enumerate("abc")] + [("legend", list(fig.legends))], NAME,
                pad_pt=1.0)
    plt.close(fig)
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps({"sigma_target_atl3_m_s": sigma_target_atl3, "sites": results}, indent=1))
    write_caption(results, sigma_target_atl3)


def write_caption(results: dict, sigma_target_atl3: float) -> None:
    a = results["atl3"]["by_age"]
    c = results["celtic_sea"]["by_age"]
    ns = results["north_sea"]["by_age"]
    clim_a = results["atl3"]["training_median_as_estimate"]["pooled_std"]
    cap = rf"""\caption{{What the mismatch model is.
    The estimate-minus-truth sound speed deviation when the estimate is the same site's CMEMS GLO12 state $L$ days before the truth, at the nine sites grouped as (a)~deep, (b)~shelf and (c)~shallow, against the age of the estimate on a logarithmic axis.
    Every unordered pair of the site's 224 dated states (training block and held-out block, 2022-06 to 2025-12, 5 to 6 days apart) is binned by its exact date difference into 1--7, 8--30, 31--90 and 91--365 days; the horizontal bar is the bin's extent and the marker sits at the bin's median age.
    Filled circles: the pooled standard deviation of the per-depth deviation over all pairs and depths of the bin. Open squares: the median over pairs of the per-profile RMS deviation, with the 16--84\,\% band across pairs.
    The dashed line is the same statistic for any two states of the record (a random pair), the dotted line is the training median used as the estimate, which is what the C4-clim arm observes, and at ATL3 the dash-dotted line is the GLO12 published error $\sigma_{{\mathrm{{target}}}} = {sigma_target_atl3:.2f}$~m\,s$^{{-1}}$ of Eq.~\eqref{{eq:sigma_target}}, the only site with one besides the NATL reference patch.
    All statistics use the wet column only, depths down to the smaller of the valid CMEMS column and the median GEBCO seabed, because the pools are padded with a constant value below the valid column; the wet column and its number of 10~m levels are given in each panel's title.
    At ATL3 the pooled deviation is {a['1-7']['pooled_std']:.2f}, {a['8-30']['pooled_std']:.2f}, {a['31-90']['pooled_std']:.2f} and {a['91-365']['pooled_std']:.2f}~m\,s$^{{-1}}$ for the four bins against {a['random']['pooled_std']:.2f} for a random pair and {clim_a:.2f} for the training median; at the Celtic Sea over its 110~m wet column it is {c['1-7']['pooled_std']:.2f}, {c['8-30']['pooled_std']:.2f}, {c['31-90']['pooled_std']:.2f} and {c['91-365']['pooled_std']:.2f} against {c['random']['pooled_std']:.2f}, and in the Southern North Sea over 40~m it is {ns['1-7']['pooled_std']:.2f} to {ns['91-365']['pooled_std']:.2f} against {ns['random']['pooled_std']:.2f}.
    The model contains staleness only: the truth and the estimate are both reanalysis states, so it carries no reanalysis-versus-reality error, no difference between a point and the 44~km box mean, and no tidal or sub-daily variation, and it has not been validated against in~situ profiles. At zero lag its error is exactly zero.}}
  \label{{fig:pcv4_mismatch}}
"""
    path = OUT / f"{NAME}_caption.tex"
    path.write_text(cap)
    print("wrote", path)


if __name__ == "__main__":
    main()
