"""Reset sampling and the matched estimate sets in both forms (Paper C, Fig. "sampling", version 2; 30 Nov 2026).

This script draws five panels:

(a) Reset sampling at ATL3, from stored data. Top: the reference dates of the site's sets as a strip, the 179 training
    dates (grey) and the 45 held-out dates (dark); the date of the profile row (26 August 2024) in purple, the
    held-out date of the field row and of panel (a) itself (24 August 2025, index 22) in orange. Rows (b)-(c) and
    (d)-(e) carry a label above (b) and (d) in the same colours.
    Bottom: at the site centre column, the analysis profile c_true of that date (black), the K = 200 selected
    estimates of its field set (faint blue) and the member drawn at the reset of benchmark episode 27 at ATL3
    (seed 20250027, record output/benchmark_cur5/lawnmower__ch6.json: member 162, the field of 1993-09-03; orange).
    The environment draws the date and then the member uniformly (prog-v2 src/marlin/ocean/mismatch.py:542-544 for
    fields, :704-706 for profiles).
(b) Profile set (range-independent model) of a training date that Stage 4B draws (<site>_ch6_selected_train_corrected.npz;
    rule in profile_date(): the 2024 training date closest to 24 August 2024, i.e. 26 August 2024, index 139): error
    c_k - c_ref against depth on the 46 native levels of the site-centre column; grey band 5th to 95th percentile of
    the candidates, blue band the same over the 200 selected profiles with its median line, dashed +-sigma_c(z).
    The candidates are rebuilt exactly as the builder drew them (ch6-ssp build_ch6_selected.py, variant
    "corrected": ch6.draw_candidate_pool with stream(site, block, i, 0)) and the selection is repeated
    (select_histogram_matched with stream(site, block, i, 1)); the script stops unless it returns the stored set
    (the same candidate keys in the same order) and the stored L1.
(c) Histogram of u = (c_k - c_ref) / sigma_c(z) over all levels of the 200 selected profiles (and of the candidates),
    against N(0, 1): the 42 bins of the selection.
(d) Field set (range-dependent model; <site>_ch6_volume_eval_my.npz): error at the site-centre column against depth,
    as panel (a) of fig_paper_sampling.py.
(e) Histogram of u over all model cells with water of the 200 selected fields, as panel (b) of fig_paper_sampling.py.

The field data and all checks come from fig_paper_sampling.data() (imported, not copied). (b) and (d) share the depth
axis (cube-root scale, 0.49 m to 4000 m) and the difference axis; (c) and (e) share the u axis and the share axis.

Writes only to OUT (style.py; set PAPERC_FIG_OUT to redirect): paper_sampling2.{pdf,png}, the panels
paper_sampling2_{a..e}.{pdf,png}, paper_sampling2_panels.tex and paper_sampling2_numbers.json. No macro file.
Run: PAPERC_FIG_OUT=<dir> python experiments/paper_c/figures/fig_paper_sampling2.py
"""
from __future__ import annotations

import thesis_shim  # THESIS: output redirect, thesis widths and lettering; import first

import importlib.util
import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str((thesis_shim.FIGS / "fig_paper_sampling2.py").resolve().parent))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

import fig_paper_sampling as fps  # noqa: E402  (data loading and checks of the field set)
import paths  # noqa: E402
from style import COLORS, INK, MIN_TEXT_PT, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "paper_sampling2"
SITE, DATE = fps.SITE, fps.DATE                                    # atl3, 2025-08-24 (held-out)
CH6 = paths.CH6_BUILD                            # builder of the profile sets, its record and sigma table
PROFILE_SET = {b: fps.CACHE / f"{SITE}_ch6_selected_{b}_corrected.npz" for b in ("train", "eval")}
FIELD_SET = {b: fps.CACHE / f"{SITE}_ch6_volume_{b}_my.npz" for b in ("train", "eval")}
BENCH = PAPER_C / "output" / "benchmark_cur5"
BENCH_EPISODE = 27                                                 # ATL3 episode whose reset drew this date (first such)
BLUE, ORANGE, PURPLE = COLORS["primary"], COLORS["warning"], COLORS["secondary"]   # field-row date / profile-row date
# 1 Dec 2026: the profile set of Stage 4B is named in the Stage 4B colour of the results figures (cur5_common.ARM_STYLE;
# was COLORS["secondary"] #A23B72, almost the same magenta)
from cur5_common import ARM_STYLE, ESTIMATE_COLOR  # noqa: E402
PURPLE = ARM_STYLE["S4b"]["color"]
# 1 Dec 2026: the estimates take ESTIMATE_COLOR (was #2E86AB, the old deep-water group colour); the 3-D field set of
# Stage 4A and the benchmark (its header, its date mark and the field drawn at reset) takes the Stage 4A colour (was
# #F18F01, the old sand-shelf colour), as the 2-D set of Stage 4B takes the Stage 4B colour
BLUE = ESTIMATE_COLOR
ORANGE = ARM_STYLE["S4a"]["color"]
BAND_GREY, SEL_ALPHA = fps.BAND_GREY, fps.SEL_ALPHA
DASH = fps.DASH
Z_TOP, Z_MAX = 0.49, 4000.0


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def profile_date() -> str:
    """The rule for the profile row: the training date of the last training year (2024) closest to 24 August 2024,
    the calendar day of the held-out date of the field row. A Stage 4B episode draws from these training sets."""
    d = np.load(PROFILE_SET["train"], allow_pickle=False)
    td = np.array([str(x)[:10] for x in d["truth_dates"]], dtype="datetime64[D]")
    year = int(td[-1].astype("datetime64[Y]").astype(int) + 1970) - 1      # training block ends April 2025
    assert year == 2024
    target = np.datetime64(f"{year}{DATE[4:]}")
    cand = td[td.astype("datetime64[Y]") == np.datetime64(str(year), "Y")]
    gap = np.abs((cand - target).astype(int))
    assert np.sort(gap)[0] < np.sort(gap)[1], "two training dates equally close"
    return str(cand[int(np.argmin(gap))])


def profile_data(block: str, date: str) -> dict:
    """The profile set of ``date`` in ``block``, its candidates rebuilt as the builder drew them, and the selection repeated."""
    ch6 = load_module(CH6 / "src/marlin/ocean/ch6_selection.py", "ch6_selection_profiles")
    d = np.load(PROFILE_SET[block], allow_pickle=False)
    at = json.loads(str(d["attrs_json"]))
    assert at["variant"] == "corrected" and at["block"] == block and at["K"] == 200 and at["alpha"] == 2.5, at
    opts = at["options"]
    assert opts == {"overflow": True, "extend_below": False, "prefilter": "rms", "standardise": True, "alpha": 2.5,
                    "polish_iters": 100000, "polish_tol": 1.0}, opts
    K = int(at["K"])
    dates = [str(x)[:10] for x in d["truth_dates"]]
    assert d["sel"].shape == (len(dates), K) == ({"train": 179, "eval": 45}[block], 200)
    i = dates.index(date)
    assert not bool(d["replacement_fallback"][i]) and not bool(d["prefilter_fallback"][i])
    seed = int(at["seeds"]["base"])

    def stream(k: int) -> np.random.Generator:                      # build_ch6_selected.stream: block train 0, eval 1
        return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(SITE.encode()), 0 if block == "train" else 1, i, k]))

    rec = ch6.SpaceTimeRecord.load(CH6 / "experiments/paper_c/cache" / f"{SITE}_ch6_spacetime.npz")
    sig = json.loads((CH6 / "experiments/paper_c/output/sigma_target_ch6.json").read_text())[SITE]
    pool = np.load(at["pool_file"].replace("experiments/", str(CH6 / "experiments") + "/", 1), allow_pickle=False)
    block_dates = [str(x) for x in pool["dates"]]
    assert block_dates == dates
    t_min, t_max = rec.time_index(block_dates[0]), rec.time_index(block_dates[-1])
    iy, ix = rec.nearest_wet_cell(*rec.centre, min_levels=2)
    assert (iy, ix) == tuple(int(v) for v in d["truth_cell"])
    n_lev = int(rec.n_valid[iy, ix])
    zn = rec.depth[:n_lev].astype(np.float64)
    sc = np.interp(zn, np.asarray(sig["sigma_c_profile_m_s"]["depth_m"], float), np.asarray(sig["sigma_c_profile_m_s"]["sigma_c"], float))
    assert np.allclose(zn, d["depth_native"]) and np.allclose(sc, d["sigma_c_native"])
    t0 = rec.time_index(date)
    truth = np.asarray(rec.c[t0, iy, ix, :n_lev], dtype=np.float64).astype(np.float32).astype(np.float64)
    assert np.allclose(truth, d["truth_native"][i])
    cp = ch6.draw_candidate_pool(rec, t0, (iy, ix), truth, zn, float(sig["sigma_target_m_s"]), stream(0), alpha=float(at["alpha"]),
                                 n_candidates=int(at["n_candidates"]), t_min=t_min, t_max=t_max, max_rounds=int(at["max_rounds"]),
                                 extend_below=False, prefilter="rms", scale=sc)
    assert (cp.n_raw, cp.n_filtered) == (int(d["n_raw"][i]), int(d["n_filtered"][i])), (cp.n_raw, cp.n_filtered)
    prof = cp.profiles.astype(np.float32).astype(np.float64)
    u_pool = (prof - truth[None, :]) / sc[None, :]
    res = ch6.select_histogram_matched(u_pool, 1.0, K=K, rng=stream(1), overflow=True, polish_iters=100000, polish_tol=1.0)
    keys = [tuple(int(v) for v in cp.keys[r]) for r in res.indices]
    assert keys == [tuple(int(v) for v in d["cand_keys"][j]) for j in d["sel"][i]], "the repeated selection differs from the stored set"
    assert int(res.l1) == int(d["l1"][i])
    stored = d["cand_native"][d["sel"][i]].astype(np.float64)
    assert np.allclose(stored, prof[res.indices], equal_nan=True)
    u_sel = (stored - truth[None, :]) / sc[None, :]
    rms_sel = float(np.sqrt(np.nanmean(u_sel**2)))
    assert abs(rms_sel - float(d["rms_u"][i])) < 1e-6, (rms_sel, float(d["rms_u"][i]))
    edges = ch6.histogram_edges(1.0, ch6.N_BINS, ch6.HALF_WIDTH_SIGMA)

    def shares(u):
        h = ch6.candidate_histograms_overflow(u.reshape(1, -1), edges)[0]
        return h / h.sum()

    p_sel, p_pool = shares(u_sel), shares(u_pool)
    cdf = ch6.gaussian_cdf(edges, 1.0)
    qb = np.concatenate([[cdf[0]], np.diff(cdf), [1.0 - cdf[-1]]])
    return {"i": i, "date": date, "block": block, "n_dates": len(dates), "set_rms_u": float(d["rms_u"][i]), "K": K, "depth": zn, "sigma": sc, "d_sel": stored - truth[None, :], "d_pool": prof - truth[None, :],
            "p_sel": p_sel, "p_pool": p_pool, "qb": qb, "edges": edges, "n_pool": int(prof.shape[0]),
            "l1_sel": float(np.abs(p_sel - qb).sum()), "l1_pool": float(np.abs(p_pool - qb).sum()),
            "rms_sel": rms_sel, "rms_pool": float(np.sqrt(np.nanmean(u_pool**2))),
            "values_sel": int(np.isfinite(u_sel).sum()), "dt_days": [float(d["sel_dt_days"][i].min()), float(d["sel_dt_days"][i].max())],
            "dx_km": [float(d["sel_dx_km"][i].min()), float(d["sel_dx_km"][i].max())]}


def reset_data(D3: dict) -> dict:
    """Reference dates of both forms and the member drawn at a recorded benchmark reset."""
    dates = {}
    for b in ("train", "eval"):
        p = [str(x)[:10] for x in np.load(PROFILE_SET[b], allow_pickle=False)["truth_dates"]]
        f = [str(x)[:10] for x in np.load(FIELD_SET[b], allow_pickle=False)["truth_dates"]]
        assert p == f, f"{b}: the profile and field sets have different reference dates"
        dates[b] = np.array(p, dtype="datetime64[D]")
    assert dates["train"].size == 179 and dates["eval"].size == 45 and dates["train"][-1] < dates["eval"][0]
    v = np.load(FIELD_SET["eval"], allow_pickle=False)
    i = [str(x)[:10] for x in v["truth_dates"]].index(DATE)
    assert i == D3["i"] and v["sel"].shape == (45, 200) == (D3["n_dates"], D3["K"])
    # every usable date is drawn (volume_rms_tolerance 0.03): all 45 held-out sets of this site are within it
    assert int((np.abs(v["stat_rms_u"] - 1.0) <= 0.03).sum()) == 45
    draws = {}
    for f in ("lawnmower__ch6.json", "cur5_s3_seed42__ch6.json"):                # the draw does not depend on the method
        ep = [e for e in json.loads((BENCH / f).read_text())["episodes"] if e["site"] == SITE and e["episode"] == BENCH_EPISODE][0]
        draws[f] = ep["profile_draw"]
    a, b = draws.values()
    assert all(a[k] == b[k] for k in ("reference_index", "member", "estimate_index", "candidate_date")), draws
    assert a["reference_index"] == i and a["truth_date"] == DATE and a["observed"] == "volume"
    row = int(v["sel"][i, a["member"]])
    assert row == a["estimate_index"] and str(v["used_dates"][row])[:10] == a["candidate_date"]
    r_plot = D3["sel_dates"].index(a["candidate_date"])                 # its row in fps.data()'s c_sel
    return {"dates": dates, "draw": a, "r_plot": r_plot}


#: Colour limits of the error maps: +-6 m/s, the limits of Fig. 4, so the two figures read alike.
ERR_LIM = 6.0
PLAN_MAX_DEPTH = 200.0          # plan-view depth: see field_error() for the rule
SECTION_STEP_KM = 0.5           # sampling step along the domain diagonal
KM_LAT = 110.574                # km per degree of latitude (as ch6_selection)
KM_LON_EQ = 111.32              # km per degree of longitude at the equator


def field_error(D3: dict, R: dict) -> dict:
    """Error c_k - c_true of the field drawn at the benchmark reset, on the native columns and levels of the set."""
    v = np.load(FIELD_SET["eval"], allow_pickle=False)
    mask = v["water_mask"]
    z = v["depth_native"].astype(np.float64)
    f3 = np.load(fps.CACHE / f"{SITE}_field3d.npz", allow_pickle=False)
    assert np.allclose(f3["lat"], v["lat"], atol=1e-3) and np.allclose(f3["lon"], v["lon"], atol=1e-3)
    fa = f3["c"][[str(x)[:10] for x in f3["dates"]].index(DATE)].astype(np.float64)
    truth = np.empty(mask.shape)
    for a in range(mask.shape[0]):
        for b in range(mask.shape[1]):
            truth[a, b] = np.interp(z, f3["depths"].astype(np.float64), fa[a, b])
    row = int(R["draw"]["estimate_index"])
    rec = np.load(FIELD_SET["eval"].with_suffix(".npy"), mmap_mode="r")
    est = np.asarray(rec[row], dtype=np.float64)
    err = np.where(mask, est - truth, np.nan)
    # the centre column agrees with what fps.data() returned for this member
    ci = mask.shape[0] // 2, mask.shape[1] // 2
    lev = np.flatnonzero(mask[ci])
    assert np.allclose(err[ci][lev], D3["c_sel"][R["r_plot"]] - D3["c_true"], atol=1e-3)
    lat, lon = v["lat"].astype(np.float64), v["lon"].astype(np.float64)
    lat0, lon0 = float(lat[ci[0]]), float(lon[ci[1]])
    km_lon = KM_LON_EQ * np.cos(np.radians(lat0))
    xk, yk = (lon - lon0) * km_lon, (lat - lat0) * KM_LAT
    # plan depth, rule: within the top PLAN_MAX_DEPTH, the level whose error varies most across the domain (largest
    # horizontal standard deviation) among the levels where every cell lies within the colour limits, so the map shows
    # the horizontal structure without saturating. (The level of largest RMS error, 92 m, is beyond +-6 m/s nearly
    # everywhere: the error of this field is mostly a depth-dependent offset, horizontal std 0.6 against RMS 2.2 m/s.)
    lv = [j for j in range(z.size) if mask[:, :, j].any()]
    rms_k = np.full(z.size, np.nan)
    hstd_k = np.full(z.size, np.nan)
    for j in lv:
        x = err[:, :, j][mask[:, :, j]]
        rms_k[j], hstd_k[j] = np.sqrt(np.mean(x**2)), x.std()
    top = [j for j in lv if z[j] <= PLAN_MAX_DEPTH and np.nanmax(np.abs(err[:, :, j])) <= ERR_LIM]
    k_plan = int(top[int(np.argmax(hstd_k[top]))])
    # section along the diagonal of the environment's box, south-west to north-east, bilinear between columns
    reg = json.loads((paths.SIM / "experiments/paper_b/configs/cur5_s4a.json").read_text())
    blk = [b for b in reg["curriculum"]["stages"][-1]["env_overrides"]["ocean"]["sites"] if f"/{SITE}_train" in b["ssp_mismatch"]["profile_cache"]][0]
    rg = blk["region"]
    box = ((rg["lon_min"] - lon0) * km_lon, (rg["lon_max"] - lon0) * km_lon, (rg["lat_min"] - lat0) * KM_LAT, (rg["lat_max"] - lat0) * KM_LAT)
    length = float(np.hypot(box[1] - box[0], box[3] - box[2]))
    s_km = np.arange(0.0, length + 1e-9, SECTION_STEP_KM)
    px = box[0] + (box[1] - box[0]) * s_km / length
    py = box[2] + (box[3] - box[2]) * s_km / length
    fi, fj = np.interp(py, yk, np.arange(yk.size)), np.interp(px, xk, np.arange(xk.size))
    i0, j0 = np.clip(np.floor(fi).astype(int), 0, yk.size - 2), np.clip(np.floor(fj).astype(int), 0, xk.size - 2)
    wi, wj = (fi - i0)[:, None], (fj - j0)[:, None]
    sec = ((1 - wi) * (1 - wj) * err[i0, j0] + (1 - wi) * wj * err[i0, j0 + 1]
           + wi * (1 - wj) * err[i0 + 1, j0] + wi * wj * err[i0 + 1, j0 + 1])      # NaN where a neighbour is below its seabed
    deepest = np.array([z[np.flatnonzero(np.isfinite(r))[-1]] for r in sec])
    finite = err[np.isfinite(err)]
    return {"err": err, "z": z, "xk": xk, "yk": yk, "k_plan": k_plan, "z_plan": float(z[k_plan]), "rms_k": rms_k, "box": box,
            "s_km": s_km, "sec": sec, "deepest": deepest, "row": row, "candidate_date": R["draw"]["candidate_date"],
            "hstd_k": hstd_k, "rms_all": float(np.sqrt(np.mean(finite**2))),
            "hstd_all": float(np.sqrt(np.nanmean(hstd_k**2))), "share_beyond_lim": float(np.mean(np.abs(finite) > ERR_LIM)),
            "abs_max": float(np.abs(finite).max())}


def edges_of(c: np.ndarray) -> np.ndarray:
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def depth_axis(ax, label: bool = True, z_max: float = Z_MAX, ticks=(10, 100, 1000, 4000)) -> None:
    ax.set_yscale("function", functions=(np.cbrt, lambda v: np.power(v, 3.0)))
    ax.set_ylim(z_max, Z_TOP)
    ax.set_yticks(list(ticks), [str(t) for t in ticks])
    ax.set_yticks([1, 50, 200, 500, 2000], minor=True)
    ax.tick_params(axis="y", which="minor", length=2.0, labelleft=False)
    if label:
        ax.set_ylabel("Depth (m)", labelpad=2)


def clean(ax) -> None:
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def fmt_date(d: str) -> str:
    t = np.datetime64(d).astype(object)
    return f"{t.day} {t.strftime('%b')} {t.year}"


def main() -> int:
    apply_style()
    D3 = fps.data()                                                    # field set, with every check of fig_paper_sampling.py
    D2 = profile_data("train", profile_date())                          # (b), (c): a set Stage 4B draws
    R = reset_data(D3)
    F = field_error(D3, R)                                             # (d1), (d2): the field drawn at the benchmark reset
    assert np.allclose(D2["edges"], D3["edges"]) and np.allclose(D2["qb"], D3["qb"])
    assert D2["depth"][0] >= Z_TOP and D3["depth"][0] >= Z_TOP and D2["depth"][-1] <= Z_MAX

    W, H = TEXT_WIDTH_IN, 4.60
    fig = plt.figure(figsize=(W, H))

    def ax_at(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    ax_t = ax_at(0.50, 3.98, 1.78, 0.12)                               # (a) time axis
    ax_a = ax_at(0.50, 0.40, 1.78, 2.95)                               # (a) profiles
    ax_b, ax_c = ax_at(2.72, 2.98, 2.52, 1.30), ax_at(5.86, 2.98, 1.22, 1.30)
    ax_d1, ax_d2 = ax_at(2.72, 1.08, 1.08, 1.16), ax_at(4.32, 1.08, 0.94, 1.16)
    ax_e = ax_at(5.86, 1.08, 1.22, 1.16)
    ax_cb = ax_at(2.72, 0.42, 2.54, 0.06)

    # ------------------------------------------------------------------ (a) reset sampling
    tr, ev = R["dates"]["train"], R["dates"]["eval"]
    day = lambda d: np.datetime64(d, "D").astype(float)                # noqa: E731
    spans = ((tr, "0.72", "Training dates\n(Stages 4A, 4B)", "left"), (ev, "0.30", "Held-out dates\n(benchmark)", "right"))
    for ds, col, lab, ha in spans:
        ax_t.axvspan(day(ds[0]) - 3, day(ds[-1]) + 3, color=col, lw=0)
        ax_t.text(day(ds[0]) if ha == "left" else day(ds[-1]) + 3, 1.25, lab, ha=ha, va="bottom", fontsize=MIN_TEXT_PT,
                  color=INK, linespacing=1.05)
    ax_t.set_xlim(day(tr[0]) - 10, day(ev[-1]) + 10)
    ax_t.set_ylim(0, 1)
    ax_t.axis("off")
    ax_t.set_xticks([])
    ax_t.set_yticks([])
    marks = ((D2["date"], PURPLE, "(b), (c)", -0.9), (DATE, ORANGE, "(d)--(f)", -2.75))
    for dt, col, panels, y_lab in marks:
        x = day(dt)
        ax_t.plot([x, x], [1.0, y_lab + 0.55], color=col, lw=1.2, clip_on=False, solid_capstyle="butt")
        ax_t.text(x, y_lab, f"{fmt_date(dt)}: {panels}", ha="right", va="top", fontsize=MIN_TEXT_PT, color=col)

    z3 = D3["depth"]
    for row in D3["c_sel"]:
        ax_a.plot(row, z3, color=BLUE, lw=0.4, alpha=0.10, zorder=1)
    ax_a.plot(D3["c_true"], z3, color=INK, lw=1.1, zorder=3)
    ax_a.plot(D3["c_sel"][R["r_plot"]], z3, color=ORANGE, lw=1.2, zorder=4)
    depth_axis(ax_a)
    ax_a.set_xlabel("Sound speed ($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
    ax_a.xaxis.set_major_locator(mpl.ticker.MultipleLocator(20))
    clean(ax_a)
    ax_a.legend([Line2D([], [], color=INK, lw=1.1), Line2D([], [], color=BLUE, lw=1.0, alpha=0.5),
                 Line2D([], [], color=ORANGE, lw=1.2)],
                ["Analysis (reference ocean)", "Simulated forecasts", "Estimate observed in one episode"],
                loc="center right", frameon=False, handlelength=1.5, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.2)

    # ------------------------------------------------------------------ (b) profile set: error against depth
    PCT = (5.0, 50.0, 95.0)
    pct2 = {k: np.nanpercentile(D2[f"d_{k}"], PCT, axis=0) for k in ("pool", "sel")}
    lo = min(float(np.min(pct2[k][0])) for k in ("pool", "sel"))
    hi = max(float(np.max(pct2[k][2])) for k in ("pool", "sel"))
    deep = D2["depth"] >= 1000.0
    assert all(np.abs(pct2[k][[0, 2]][:, deep]).max() < 2.5 for k in ("pool", "sel")), "a band below 1000 m reaches the legend"
    key_sd = Line2D([], [], color=INK, lw=1.0, ls=DASH)
    z2 = D2["depth"]
    ax_b.fill_betweenx(z2, pct2["pool"][0], pct2["pool"][2], fc=BAND_GREY, ec="none", lw=0, zorder=1)
    ax_b.fill_betweenx(z2, pct2["sel"][0], pct2["sel"][2], fc=BLUE, alpha=SEL_ALPHA, ec="none", lw=0, zorder=2)
    for r in (0, 2):
        ax_b.plot(pct2["sel"][r], z2, color=BLUE, lw=0.5, zorder=3)
    ax_b.axvline(0.0, color=INK, lw=0.5, zorder=3.5)
    ax_b.plot(pct2["sel"][1], z2, color=BLUE, lw=1.5, zorder=6)
    for sg in (-1.0, 1.0):
        ax_b.plot(sg * D2["sigma"], z2, color="white", lw=2.0, zorder=7)
        ax_b.plot(sg * D2["sigma"], z2, color=INK, lw=1.0, ls=DASH, zorder=8)
    depth_axis(ax_b)
    ax_b.xaxis.set_major_locator(mpl.ticker.MultipleLocator(4))
    clean(ax_b)
    ax_b.legend([Patch(fc=BAND_GREY, ec="none"), (Patch(fc=BLUE, alpha=SEL_ALPHA, ec="none"), Line2D([], [], color=BLUE, lw=1.5)), key_sd],
                ["Candidates", "Selected", "Target error"], loc="lower right", frameon=False, handlelength=1.0, handleheight=0.7,
                handletextpad=0.3, labelspacing=0.25, borderpad=0.0, borderaxespad=0.15).set_zorder(10)
    ax_b.set_xlabel("Sound speed error ($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
    # symmetric axis: the smallest half-width at which the legend clears +2.5 m/s and stays below 1000 m
    for half in (16.0, 20.0, 24.0, 28.0):
        assert -half < lo and hi < half, (lo, hi)
        ax_b.set_xlim(-half, half)
        fig.canvas.draw()
        c = ax_b.transData.inverted().transform(ax_b.get_legend().get_window_extent().corners())
        if c[:, 0].min() > 2.5 and c[:, 1].min() > 1000.0:
            break
    else:
        raise AssertionError("the legend of (b) reaches the bands")
    x_half = half

    # ------------------------------------------------------------------ (d1), (d2) field set: maps of the error of one field
    norm = mpl.colors.Normalize(-ERR_LIM, ERR_LIM)
    cmap = mpl.colormaps["RdBu_r"].copy()
    cmap.set_bad("white")
    k = F["k_plan"]
    ax_d1.pcolormesh(edges_of(F["xk"]), edges_of(F["yk"]), np.ma.masked_invalid(F["err"][:, :, k]), cmap=cmap, norm=norm,
                     shading="flat", rasterized=True)
    bx = F["box"]
    ax_d1.plot([bx[0], bx[1], bx[1], bx[0], bx[0]], [bx[2], bx[2], bx[3], bx[3], bx[2]], color=INK, lw=0.8, ls=DASH)
    ax_d1.plot([bx[0], bx[1]], [bx[2], bx[3]], color=INK, lw=1.0)
    ax_d1.set_aspect("equal")
    ax_d1.set_xlabel("Easting (km)", labelpad=1)
    ax_d1.set_ylabel("Northing (km)", labelpad=1)
    ax_d1.set_xticks([-20, 0, 20])
    ax_d1.set_yticks([-20, 0, 20])
    ax_d1.text(0.03, 0.97, f"{F['z_plan']:.0f} m", transform=ax_d1.transAxes, ha="left", va="top", fontsize=MIN_TEXT_PT,
               color=INK, bbox={"fc": "white", "ec": "none", "pad": 1.0})
    z_edges = np.concatenate([[0.0], 0.5 * (F["z"][1:] + F["z"][:-1]), [F["z"][-1]]])
    s_edges = np.concatenate([[0.0], 0.5 * (F["s_km"][1:] + F["s_km"][:-1]), [F["s_km"][-1]]])
    ax_d2.pcolormesh(s_edges, z_edges, np.ma.masked_invalid(F["sec"].T), cmap=cmap, norm=norm, shading="flat", rasterized=True)
    z_floor = 5000.0
    assert F["deepest"].max() < z_floor
    k_deep = np.searchsorted(F["z"], F["deepest"])
    floor = z_edges[k_deep + 1]                                        # lower edge of the deepest level with water
    ax_d2.fill_between(F["s_km"], floor, z_floor, color="0.55", lw=0, step="mid", zorder=3)
    depth_axis(ax_d2, z_max=z_floor, ticks=(10, 100, 1000, 5000))
    for ax in (ax_d1, ax_d2):
        ax.grid(False)
    ax_d2.axhline(F["z_plan"], color=INK, lw=0.6, ls=DASH, zorder=4)
    ax_d2.set_xlabel("Range along diagonal (km)", labelpad=1)
    ax_d2.set_xlim(0, F["s_km"][-1])
    ax_d2.set_xticks([0, 20, 40, 60])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax_cb, orientation="horizontal", extend="both")
    cb.set_ticks([-6, -3, 0, 3, 6])
    cb.ax.set_xticklabels(["\N{MINUS SIGN}6", "\N{MINUS SIGN}3", "0", "3", "6"])
    cb.set_label("Sound speed error ($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
    cb.outline.set_linewidth(0.5)

    for ax, text, col in ((ax_b, "2-D profile set (Stage 4B)", PURPLE), (ax_d1, "3-D field set\n(Stage 4A, benchmark)", ORANGE)):
        ax.text(0.0, 1.03, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=MIN_TEXT_PT, color=col, fontweight="bold")

    # ------------------------------------------------------------------ (c), (e) histogram of u
    e = D3["edges"]
    w = float(e[1] - e[0])
    gap, tail_w = 0.2, 0.4
    left = np.concatenate([[e[0] - gap - tail_w], e[:-1], [e[-1] + gap]])
    width = np.concatenate([[tail_w], np.full(e.size - 1, w), [tail_w]])
    centre = left + width / 2
    peak = 100 * max(float(np.max(D[k])) for D in (D2, D3) for k in ("p_sel", "p_pool", "qb"))
    for ax, D in ((ax_c, D2), (ax_e, D3)):
        ax.bar(left, 100 * D["p_pool"], width=width, align="edge", color=BAND_GREY, lw=0, zorder=1)
        ax.bar(left, 100 * D["p_sel"], width=width, align="edge", color=BLUE, alpha=SEL_ALPHA, lw=0, zorder=2)
        for sl in (slice(0, 1), slice(1, -1), slice(-1, None)):
            xs = np.concatenate([left[sl], [left[sl][-1] + width[sl][-1]]])
            ax.stairs(100 * D["p_sel"][sl], xs, color=BLUE, lw=0.8, zorder=3, baseline=0)
        ax.plot(centre, 100 * D["qb"], ls="none", marker="o", ms=2.3, mfc=INK, mec="none", zorder=5)
        for sg in (-1.0, 1.0):
            ax.plot([sg, sg], [0, 1.02 * peak], color=INK, lw=1.0, ls=DASH, zorder=4)
        ax.set_xlim(left[0] - 0.15, left[-1] + tail_w + 0.15)
        ax.set_xticks([centre[0], 0, centre[-1]], ["< \N{MINUS SIGN}4", "0", "> 4"])
        ax.set_xticks([-2, 2], minor=True)
        ax.set_yticks(np.arange(0, 1.02 * peak, 4))
        ax.set_ylabel("Share of values (%)", labelpad=2)
        ax.set_xlabel("Standardised error $u$", labelpad=1)
        clean(ax)
        ax.legend([(Patch(fc=BLUE, alpha=SEL_ALPHA, ec="none"), Patch(fc="none", ec=BLUE, lw=0.8)), Patch(fc=BAND_GREY, ec="none"),
                   Line2D([], [], ls="none", marker="o", ms=2.6, mfc=INK, mec="none"), key_sd],
                  ["Selected", "Candidates", "Standard normal", "Target error"], loc="upper left", ncol=1, frameon=False,
                  handlelength=1.0, handleheight=0.7, handletextpad=0.3, labelspacing=0.2, borderaxespad=0.0).set_zorder(10)
    # the share axis: tall enough that each legend box ends above every bar and dot under it
    for f_top in (1.6, 1.8, 2.0, 2.2, 2.4, 2.6):
        for ax in (ax_c, ax_e):
            ax.set_ylim(0, f_top * peak)
        fig.canvas.draw()
        ok = True
        for ax, D in ((ax_c, D2), (ax_e, D3)):
            c = ax.transData.inverted().transform(ax.get_legend().get_window_extent().corners())
            under = (left + width > c[:, 0].min()) & (left < c[:, 0].max())
            ok &= c[:, 1].min() > 100 * max(float(D["p_sel"][under].max()), float(D["p_pool"][under].max()), float(D["qb"][under].max()))
        if ok:
            break
    else:
        raise AssertionError("a histogram legend covers bars")

    save(fig, NAME, exts=("pdf", "png"))
    sizes = save_panels(fig, [("a", [ax_t, ax_a]), ("b", [ax_b]), ("c", [ax_c]), ("d1", [ax_d1]), ("d2", [ax_d2]),
                              ("cbar", [ax_cb]), ("e", [ax_e])], NAME)

    # the panels assemble at full size: (a) in a left column, the rows in a right column of the remaining width
    right = TEXT_WIDTH_IN - sizes["a"][0] - 0.05
    wd = {k: v[0] for k, v in sizes.items()}
    assert wd["b"] + wd["c"] <= right, (wd, right)
    assert wd["d1"] + wd["d2"] + wd["e"] <= right, (wd, right)
    assert abs(wd["e"] - wd["c"]) < 0.02 and wd["cbar"] <= wd["d1"] + wd["d2"], wd
    print(f"  right column {right:.3f} in: b+c {wd['b'] + wd['c']:.3f}, d1+d2+e {wd['d1'] + wd['d2'] + wd['e']:.3f}, cbar {wd['cbar']:.3f}")
    caps = {"a": "Sampling an estimate at reset.", "b": "Profile set: error by depth.", "c": "Profile set: standardised error.",
            "d1": f"Field error at {F['z_plan']:.0f} m depth.", "d2": "Field error along the diagonal.",
            "e": "Field set: standardised error."}
    tex = ["% generated by experiments/paper_c/figures/fig_paper_sampling2.py; do not edit",
           "% panel paper_sampling2_cbar (the colour bar of (d1) and (d2)) goes under them, outside the subfigures"]
    for k in ("a", "b", "c", "d1", "d2", "e"):
        tex.append(f"  \\begin{{subfigure}}[t]{{{sizes[k][0]:.3f}in}}\\centering\n"
                   f"    \\includegraphics{{figures/generated/{NAME}_{k}.pdf}}\n"
                   f"    \\caption{{{caps[k]}}}\\label{{fig:sampling2_{k}}}\n"
                   f"  \\end{{subfigure}}")
    tex.append(f"  \\includegraphics{{figures/generated/{NAME}_cbar.pdf}}")
    (OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    rec = {"site": SITE, "K": D2["K"], "error_axis_half_width_m_s": x_half,
           "profile_row": {"set": PROFILE_SET["train"].name, "date": D2["date"], "reference_index": D2["i"], "n_dates": D2["n_dates"],
                           "set_rms_u": D2["set_rms_u"],
                           "rule": "training date of 2024 (last training year) closest to 24 August 2024; drawn by Stage 4B"},
           "field_row": {"set": FIELD_SET["eval"].name, "date": DATE, "reference_index": D3["i"], "n_dates": D3["n_dates"],
                         "drawn_by": "Stage 4A sets hold the training dates; this held-out set is drawn in the benchmark"},
           "field_maps": {"member": "the field drawn at the reset of benchmark episode 27 at ATL3 (seed 20250027)",
                          "member_index": int(R["draw"]["member"]), "record_row": F["row"], "field_date": F["candidate_date"],
                          "plan_depth_rule": f"within the top {PLAN_MAX_DEPTH:.0f} m, the level of largest horizontal standard deviation "
                                             "of the error among levels with every cell within the colour limits",
                          "plan_depth_m": F["z_plan"], "plan_level_rms_m_s": float(F["rms_k"][F["k_plan"]]),
                          "plan_level_horizontal_std_m_s": float(F["hstd_k"][F["k_plan"]]),
                          "level_of_largest_rms_top200_m": float(F["z"][int(np.nanargmax(np.where(F["z"] <= PLAN_MAX_DEPTH, F["rms_k"], np.nan)))]),
                          "horizontal_std_rms_over_levels_m_s": F["hstd_all"],
                          "section": "diagonal of the environment box (region of cur5_s4a.json), south-west to north-east, "
                                     f"bilinear between reanalysis columns every {SECTION_STEP_KM} km; grey below the deepest level with water",
                          "section_length_km": float(F["s_km"][-1]), "box_km": [float(v) for v in F["box"]],
                          "colour_limits_m_s": [-ERR_LIM, ERR_LIM], "colour_limit_rule": "+-6 m/s, the limits of Fig. 4",
                          "rms_error_all_cells_m_s": F["rms_all"], "abs_max_m_s": F["abs_max"], "share_beyond_limits": F["share_beyond_lim"]},
           "reset_draw": R["draw"], "training_dates": [str(tr[0]), str(tr[-1]), int(tr.size)],
           "heldout_dates": [str(ev[0]), str(ev[-1]), int(ev.size)],
           "profile_set": {k: D2[k] for k in ("n_pool", "l1_sel", "l1_pool", "rms_sel", "rms_pool", "values_sel", "dt_days", "dx_km")},
           "field_set": {"n_pool": int(D3["pool"]), "l1_sel": D3["l1_sel"], "l1_pool": D3["l1_pool"], "rms_sel": D3["rms_sel"],
                         "rms_pool": D3["rms_pool"], "values_sel": int(D3["values_per_field"] * D3["K"])},
           "panels_in": {k: [round(v[0], 3), round(v[1], 3)] for k, v in sizes.items()}}
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("wrote", OUT / f"{NAME}_panels.tex", "and", OUT / f"{NAME}_numbers.json")
    print(json.dumps({k: rec[k] for k in ("field_maps", "profile_row")}, indent=1))
    return 0


# The main-text figure (--main): three panels at their printed size with the data and checks above. (a) c_true, the
# generated profiles as a 5th-95th percentile band and c_obs; (b) the difference from c_true, candidates and generated
# profiles as the same band, with the target error as dashed lines; (c) the histogram of u in the colours of (b) with the
# standard normal curve and the fit numbers. The top axis of (c) gives u in m/s: u is the difference from c_true divided by
# sigma_c(z), and the axis multiplies it by the root-mean-square of sigma_c over the water. The frame of (c) is as tall as
# the others, so the three bottom axes stay level.
NAME_MAIN = "paper_sampling_main"
PCT_MAIN = (5.0, 95.0)


def macro_values() -> dict:
    """The fit numbers as the paper prints them (numbers_paper_figsampling.tex), so the figure and the text agree."""
    # THESIS: the rebuilt numbers of the paper when they are here, or else the printed ones (the chapter prints the same)
    rebuilt = thesis_shim.PAPER / "numbers_paper_figsampling.tex"
    tex = (rebuilt if rebuilt.exists() else paths.REFERENCE / rebuilt.name).read_text()
    out = {}
    for name in ("fspLoneSelected", "fspLonePool", "fspRmsSelected", "fspRmsPool", "fspSigmaMax", "fspSigmaMaxDepthM"):
        key = "\\newcommand{\\" + name + "}{"
        k = tex.index(key) + len(key)
        out[name] = tex[k:tex.index("\\xspace", k)]
    return out


def data_from_json() -> tuple[dict, np.ndarray]:
    """Load all arrays needed by main_two() from paper_sampling_numbers.json and the local eval cache (no external archive)."""
    J = json.loads((OUT / "paper_sampling_numbers.json").read_text())
    v = np.load(FIELD_SET["eval"], allow_pickle=False)
    rec = np.load(FIELD_SET["eval"].with_suffix(".npy"), mmap_mode="r")
    ep = [e for e in json.loads((BENCH / "lawnmower__ch6.json").read_text())["episodes"]
          if e["site"] == SITE and e["episode"] == BENCH_EPISODE][0]
    mask = v["water_mask"]
    ci = mask.shape[0] // 2, mask.shape[1] // 2
    lev = np.flatnonzero(mask[ci])
    row = int(ep["profile_draw"]["estimate_index"])
    c_obs = np.asarray(rec[row, ci[0], ci[1], lev], dtype=np.float64)
    i_date = [str(x)[:10] for x in v["truth_dates"]].index(DATE)
    sel_rows = np.asarray(v["sel"][i_date], dtype=int)
    c_sel = np.asarray(rec[sel_rows, ci[0], ci[1], :][:, lev], dtype=np.float64)
    c_true = np.asarray(J["c_true"], dtype=np.float64)
    pb_pool = np.asarray(J["percentiles_difference"]["pool"], dtype=np.float64)
    pb_sel = np.asarray(J["percentiles_difference"]["sel"], dtype=np.float64)
    D3 = {"depth": np.asarray(J["depth"], dtype=np.float64), "depth_all": np.asarray(J["depth_all"], dtype=np.float64),
          "sigma": np.asarray(J["sigma"], dtype=np.float64), "sigma_all": np.asarray(J["sigma_all"], dtype=np.float64),
          "c_true": c_true, "c_sel": c_sel, "edges": np.asarray(J["edges"], dtype=np.float64), "qb": np.asarray(J["qb"], dtype=np.float64),
          "p_sel": np.asarray(J["p_sel"], dtype=np.float64), "p_pool": np.asarray(J["p_pool"], dtype=np.float64),
          "l1_sel": float(J["l1_sel"]), "l1_pool": float(J["l1_pool"]),
          "rms_sel": float(J["rms_sel"]), "rms_pool": float(J["rms_pool"]),
          "sigma_rms_W": float(J["sigma_rms_W"]),
          "rms_dc_sel": float(J["rms_dc_sel"]), "rms_dc_pool": float(J["rms_dc_pool"]),
          "pb": {"pool": np.vstack([pb_pool[0], pb_pool[2]]), "sel": np.vstack([pb_sel[0], pb_sel[2]])}}
    return D3, c_obs


def main_two(from_json: bool = False) -> int:
    apply_style()
    if from_json:
        D3, c_obs_ep = data_from_json()
    else:
        D3 = fps.data()
        R = reset_data(D3)
        c_obs_ep = D3["c_sel"][R["r_plot"]]
    M = macro_values()
    # the fit numbers of the macros are those of this set
    assert f"{D3['l1_sel']:.3f}" == M["fspLoneSelected"] and f"{D3['l1_pool']:.2f}" == M["fspLonePool"], (D3["l1_sel"], D3["l1_pool"], M)
    assert f"{D3['rms_sel']:.2f}" == M["fspRmsSelected"] and f"{D3['rms_pool']:.2f}" == M["fspRmsPool"], (D3["rms_sel"], D3["rms_pool"], M)

    # Shared compact top legend strip across all three panels; identical plot-frame height for (a), (b), (c).
    W, H = TEXT_WIDTH_IN, 3.30   # THESIS: three panels across the 5.906 in text block, 0.25 in taller
    fig = plt.figure(figsize=(W, H))

    def ax_at(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    Y0, AH = 0.46, 2.00          # THESIS: frames 0.16 in taller (they are narrower), room for the 9 pt axis labels
    ax_a = ax_at(0.52, Y0, 1.33, AH)   # THESIS: frame widths 1.33, 1.35, 1.66 in (paper 1.76, 1.80, 2.12)
    ax_b = ax_at(2.22, Y0, 1.35, AH)
    ax_c = ax_at(4.08, Y0, 1.66, AH)
    z3 = D3["depth"]
    pct_txt = "5th\N{EN DASH}95th pct."
    Z90 = 1.6448536269514722   # 5th and 95th percentiles of N(0, 1): like-for-like with the 5th-95th percentile bands
    key_sd = Line2D([], [], color=INK, lw=1.0, ls=DASH)
    key_sel = Patch(fc=BLUE, alpha=SEL_ALPHA, ec=BLUE, lw=0.6)
    key_pool = Patch(fc=BAND_GREY, ec="none")
    GEN, CAND = "Generated profiles", "Candidate profiles"

    # ------------------------------------------------------------------ (a) profiles
    band = D3["c_true"][None, :] + D3["pb"]["sel"] if "pb" in D3 else np.nanpercentile(D3["c_sel"], PCT_MAIN, axis=0)
    ax_a.fill_betweenx(z3, band[0], band[1], fc=BLUE, alpha=SEL_ALPHA, ec="none", lw=0, zorder=1)
    for r in (0, 1):
        ax_a.plot(band[r], z3, color=BLUE, lw=0.6, zorder=2)
    ax_a.plot(D3["c_true"], z3, color=INK, lw=1.2, zorder=3)
    ax_a.plot(c_obs_ep, z3, color=ORANGE, lw=1.25, zorder=4)
    depth_axis(ax_a)
    ax_a.set_xlabel("Sound speed ($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
    ax_a.xaxis.set_major_locator(mpl.ticker.MultipleLocator(20))
    clean(ax_a)

    # ------------------------------------------------------------------ (b) difference from c_true
    if "pb" in D3:
        pb = D3["pb"]
    else:
        d_pool = D3["c_pool"] - D3["c_true"][None, :]
        d_sel = D3["c_sel"] - D3["c_true"][None, :]
        pb = {k: np.nanpercentile(v, PCT_MAIN, axis=0) for k, v in (("pool", d_pool), ("sel", d_sel))}
    ax_b.fill_betweenx(z3, pb["pool"][0], pb["pool"][1], fc=BAND_GREY, ec="none", lw=0, zorder=1)
    ax_b.fill_betweenx(z3, pb["sel"][0], pb["sel"][1], fc=BLUE, alpha=SEL_ALPHA, ec="none", lw=0, zorder=2)
    for r in (0, 1):
        ax_b.plot(pb["sel"][r], z3, color=BLUE, lw=0.6, zorder=3)
    ax_b.axvline(0.0, color=INK, lw=0.5, zorder=3.5)
    for sg in (-Z90, Z90):
        ax_b.plot(sg * D3["sigma"], z3, color="white", lw=2.0, zorder=7)
        ax_b.plot(sg * D3["sigma"], z3, color=INK, lw=1.0, ls=DASH, zorder=8)
    depth_axis(ax_b, label=False)
    half = float(np.ceil(max(np.abs(pb[k]).max() for k in pb) + 0.5))   # symmetric about zero, every band inside
    ax_b.set_xlim(-half, half)
    ax_b.xaxis.set_major_locator(mpl.ticker.MultipleLocator(5))
    ax_b.set_xlabel("Difference from $c_{\\mathrm{true}}$ ($\\mathrm{m\\,s^{-1}}$)", labelpad=1)
    clean(ax_b)

    # ------------------------------------------------------------------ (c) histogram of u
    e = D3["edges"]
    w = float(e[1] - e[0])
    gap, tail_w = 0.2, 0.4
    left = np.concatenate([[e[0] - gap - tail_w], e[:-1], [e[-1] + gap]])
    width = np.concatenate([[tail_w], np.full(e.size - 1, w), [tail_w]])
    centre = left + width / 2
    peak = 100 * max(float(np.max(D3[k])) for k in ("p_sel", "p_pool", "qb"))
    ax = ax_c
    ax.bar(left, 100 * D3["p_pool"], width=width, align="edge", color=BAND_GREY, lw=0, zorder=1)
    ax.bar(left, 100 * D3["p_sel"], width=width, align="edge", color=BLUE, alpha=SEL_ALPHA, lw=0, zorder=2)
    for sl in (slice(0, 1), slice(1, -1), slice(-1, None)):
        xs = np.concatenate([left[sl], [left[sl][-1] + width[sl][-1]]])
        ax.stairs(100 * D3["p_sel"][sl], xs, color=BLUE, lw=0.8, zorder=3, baseline=0)
    u_grid = np.linspace(float(e[0]), float(e[-1]), 300)
    y_norm = 100.0 * w * np.exp(-0.5 * u_grid**2) / np.sqrt(2.0 * np.pi)
    NORM_COL = "0.28"
    ax.fill_between(u_grid, 0.0, y_norm, fc=NORM_COL, alpha=0.14, ec="none", zorder=4)
    ax.plot(u_grid, y_norm, color=NORM_COL, lw=1.25, zorder=5)
    ax.set_xlim(left[0] - 0.15, left[-1] + tail_w + 0.15)
    ax.set_xticks([centre[0], -2, 0, 2, centre[-1]], ["< \N{MINUS SIGN}4", "\N{MINUS SIGN}2", "0", "2", "> 4"])
    ax.set_ylabel("Share of values (%)", labelpad=2)
    ax.set_xlabel("Standardised error $u$", labelpad=3.4)   # bottom level with the bracketed labels of (a), (b)
    clean(ax)
    s_top = float(D3["sigma_rms_W"])
    sec = ax.secondary_xaxis("top", functions=(lambda u, s=s_top: u * s, lambda dc, s=s_top: dc / s))
    top_ticks = [t for t in (-8, -4, 0, 4, 8) if abs(t / s_top) <= float(e[-1])]
    assert len(top_ticks) == 5, (s_top, top_ticks)
    sec.set_xticks(top_ticks, [f"{t:d}".replace("-", "\N{MINUS SIGN}") for t in top_ticks])
    sec.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    sec.set_xlabel("RMS-scaled difference ($\\mathrm{m\\,s^{-1}}$)", labelpad=3.5)   # THESIS: 1.5 pt more, the 9 pt label clear of the tick labels

    fit = (f"Candidates $\\rightarrow$ generated\n"
           f"$L_1$ error: {M['fspLonePool']} $\\rightarrow$ {M['fspLoneSelected']}\n"
           f"RMS($u$): {M['fspRmsPool']} $\\rightarrow$ {M['fspRmsSelected']}\n"
           f"RMS($\\Delta c$): {D3['rms_dc_pool']:.1f} $\\rightarrow$ {D3['rms_dc_sel']:.1f} $\\mathrm{{m\\,s^{{-1}}}}$")
    txt = ax.text(0.04, 0.965, fit, transform=ax.transAxes, ha="left", va="top", fontsize=MIN_TEXT_PT, color=INK,
                  linespacing=1.18, zorder=10, bbox=dict(fc="white", ec="0.65", lw=0.5, pad=2.2))
    # the share axis: tall enough that the text box ends above every bar and normal curve under it
    for f_top in np.arange(1.2, 3.21, 0.05):
        ax.set_ylim(0, f_top * peak)
        fig.canvas.draw()
        c = ax.transData.inverted().transform(txt.get_bbox_patch().get_window_extent().corners())
        under = (left + width > c[:, 0].min()) & (left < c[:, 0].max())
        top_under = 100 * max(float(D3["p_sel"][under].max()), float(D3["p_pool"][under].max()), float(D3["qb"][under].max()))
        if c[:, 1].min() > top_under * 1.03:
            break
    else:
        raise AssertionError("the fit text covers the histogram")
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(2))

    # One shared two-row top legend across all three panels
    handles = [
        Line2D([], [], color=INK, lw=1.2),
        Line2D([], [], color=ORANGE, lw=1.25),
        key_sel,
        key_pool,
        key_sd,
        (Patch(fc=NORM_COL, alpha=0.14, ec="none"), Line2D([], [], color=NORM_COL, lw=1.25)),
    ]
    labels = [
        r"Analysis ($c_{\mathrm{true}}$)",
        r"Episode draw ($c_{\mathrm{obs}}$)",
        f"{GEN} ({pct_txt})",
        f"{CAND} ({pct_txt})",
        f"Target error ({pct_txt})",
        r"Target $\mathcal{N}(0, 1)$",
    ]
    top_leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
                         bbox_transform=fig.transFigure, ncol=3, frameon=False,
                         handlelength=1.5, handleheight=0.75, handletextpad=0.45,
                         columnspacing=1.2, labelspacing=0.30, borderaxespad=0.0)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    leg_bb = top_leg.get_window_extent(rend)
    max_ax_y1 = max(
        ax_a.get_tightbbox(rend).y1,
        ax_b.get_tightbbox(rend).y1,
        ax_c.get_tightbbox(rend).y1,
        sec.get_tightbbox(rend).y1,
        sec.xaxis.label.get_window_extent(rend).y1,
    )
    assert leg_bb.y0 > max_ax_y1 + 2.0, f"shared legend touches panels: {leg_bb.y0} <= {max_ax_y1}"
    y_top_fig = fig.transFigure.inverted().transform((0.0, max_ax_y1))[1]

    def _top_pad(ax_obj):
        pos = ax_obj.get_position()
        pad = Rectangle((pos.x0, pos.y0), pos.width, y_top_fig - pos.y0, transform=fig.transFigure, fc="none", ec="none")
        fig.patches.append(pad)
        return pad

    pad_a = _top_pad(ax_a)
    pad_b = _top_pad(ax_b)

    save(fig, NAME_MAIN, exts=("pdf",))
    sizes = save_panels(fig, [("legend", [top_leg]), ("a", [ax_a, pad_a]), ("b", [ax_b, pad_b]), ("c", [ax_c])], NAME_MAIN, exts=("pdf",))
    thesis_shim.publish([f"{NAME_MAIN}_legend", f"{NAME_MAIN}_a", f"{NAME_MAIN}_b", f"{NAME_MAIN}_c"])   # THESIS
    assert sizes["a"][0] + sizes["b"][0] + sizes["c"][0] <= TEXT_WIDTH_IN, sizes
    caps = {"a": "Profiles at centre of ATL3 area.",
            "b": "Spread versus target error.",
            "c": "Distribution across full 3-D field."}
    tex = ["% generated by experiments/paper_c/figures/fig_paper_sampling2.py --main; do not edit",
           f"  \\includegraphics{{figures/generated/{NAME_MAIN}_legend.pdf}}\\par\\smallskip"]
    for k in ("a", "b", "c"):
        tex.append(f"  \\begin{{subfigure}}[t]{{{sizes[k][0]:.3f}in}}\\centering\n"
                   f"    \\includegraphics{{figures/generated/{NAME_MAIN}_{k}.pdf}}\n"
                   f"    \\caption{{{caps[k]}}}\\label{{fig:sampling2_{k}}}\n"
                   f"  \\end{{subfigure}}" + ("\\hfill" if k != "c" else ""))
    (OUT / f"{NAME_MAIN}_panels.tex").write_text("\n".join(tex) + "\n")
    print("wrote", OUT / f"{NAME_MAIN}_panels.tex", {k: [round(v[0], 3), round(v[1], 3)] for k, v in sizes.items()})
    print("difference axis half-width", half, "share axis top", round(f_top * peak, 2), "peak", round(peak, 2))
    print(f"3-D RMS(dc): candidates {D3['rms_dc_pool']:.2f}, generated {D3['rms_dc_sel']:.2f} m/s; uniform frame height {AH:.3f} in")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_two(from_json="--from-json" in sys.argv) if "--main" in sys.argv else main())
