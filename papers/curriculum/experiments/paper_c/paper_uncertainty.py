#!/usr/bin/env python3
"""Published and measured three-day forecast error on the level scale L, and the levels the sensitivity test observed
(Paper C revision, 22 Nov 2026; prefix pun).

No arguments. Reads
  output/paper_forecastcheck.json        (paper_forecastcheck.py: documented tables, dashboard series, Class 4 errors,
                                          site tables, gradient errors of the selected fields)
  output/benchmark_cur5_mismatch/        (records of the sensitivity test, Stage 3 policies at the end of training,
                                          and levels_<site>.npz)
  the held-out estimate sets of the prog-v2 cache (the stored fields the test observed)
  <paper>/numbers_paper_mismatch.tex     (outcome macros, quoted, never recomputed)
Writes output/paper_uncertainty.json and <paper>/numbers_paper_uncertainty.tex (prefix pun, with flags) and prints every
tested statement with HOLDS or FAILS.

Definitions
  Level of a documented source at a site: sigma_src(z) is equation (4) with the documented temperature and salinity
    root-mean-square differences (paper_forecastcheck.implied_sigma, same site means); the expected u^2 at a pair (i, j)
    of W is (sigma_src(z_j) / sigma_c(z_j))^2, so the equivalent level is the root-mean-square of that ratio over the
    pairs of W, every pair with equal weight (the weighting of equation (6), the pre-filter level). Pairs at depths
    without a documented value are left out; the share of W covered is kept. Layer ratios (min, max) are the ratios of
    paper_forecastcheck.json documents (root-mean-square over the levels with water of each of the six layers).
  Level of a measured error (Class 4): rms u of paper_forecastcheck (comparison.class4.rms_u): root-mean-square of
    (forecast three days after the base day minus observation) / sigma_c(z) over every observed (profile, model level)
    value, each with equal weight, to 2000 m.
  Representative of the site water: a measured error near a site whose profiles lie in the depth regime of the site:
    the deep sites (seabed below 2000 m, profiles to 2000 m), or a shelf site whose profiles have a median deepest
    observation shallower than SHELF_BREAK_M = 200 m, the conventional depth of the shelf break (the 200 m isobath is the
    outer limit of the continental shelf in the usual oceanographic definition; the same 200 m splits the gradient bands
    of paper_forecastcheck.py). Documented values are global or regional averages and are not taken as specific to the
    water of a site.
  Gradient error of a tested field: paper_forecastcheck.paper_fields applied to the fields the test observed: error =
    stored field minus the water of the reference date of the episode on the native levels, interpolated to the 10 m
    grid to min(seabed, 2000 m), first difference over 10 m (and 50 m), mean square per grid interval over all columns
    with water and all episodes of a site and condition, root-mean-square over the intervals of a band (above 200 m;
    200 to 2000 m). Every episode of every Stage 3 record of the condition counts once.
  Coverage of the measured gradient error: the ratio of the tested field to the selected fields of the site (both over
    the whole field) against the ratio of the measured forecast to the selected fields at the depths of the profiles
    (paper_forecastcheck grad_*_real_over_selected). Covered when the first is at least the second. The absolute ratio
    (tested field over the whole field / measured forecast at the profile depths) is kept beside it.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_forecastcheck as F  # noqa: E402  (functions and constants only; its main() is not run)

PAPER = F.PAPER
FC_JSON = HERE / "output" / "paper_forecastcheck.json"
MM_DIR = HERE / "output" / "benchmark_cur5_mismatch"
PMM_TEX = PAPER / "numbers_paper_mismatch.tex"
OUT_JSON = HERE / "output" / "paper_uncertainty.json"
OUT_TEX = PAPER / "numbers_paper_uncertainty.tex"
CACHE = F.CACHE

SITES = F.SITES
GROUPS = {"deep": ["atl3", "ne_pacific", "indian_ocean"], "grand_banks": ["grand_banks"],
          "gravel": ["celtic_sea", "nw_australia"], "shallow": ["north_sea", "yellow_sea", "persian_gulf"]}   # paper_records.GROUPS
GROUP_TAG = {"deep": "Deep", "grand_banks": "Banks", "gravel": "Gravel", "shallow": "Shallow"}
SEEDS = [42, 43, 44, 45, 46]
CONDS = ["truth", "nominal", "sigma1", "sigma2", "sigma3", "farthest"]
GRADED = ["nominal", "sigma1", "sigma2", "sigma3", "farthest"]        # the tested fields, in rising level
COND_TAG = {"truth": "Truth", "nominal": "Nominal", "sigma1": "SigmaOne", "sigma2": "SigmaTwo", "sigma3": "SigmaThree", "farthest": "Far"}
COND_NAME = {"nominal": "simulated forecast", "sigma1": "field near L = 1", "sigma2": "field near L = 2", "sigma3": "field near L = 3",
             "farthest": "farthest field"}
COND_TEX = {"nominal": "the simulated forecast", "sigma1": "the field near $L = 1$", "sigma2": "the field near $L = 2$",
            "sigma3": "the field near $L = 3$", "farthest": "the largest-error field"}
SHELF_BREAK_M = 200.0
BANDS = ["upper", "lower"]          # the 10 m bands of the text; the 50 m bands are kept in the JSON
DASH_ROWS = [("ana", "Analysis"), ("fc01", "One"), ("fc03", "Three"), ("fc05", "Five")]


def f2(x: float) -> str:
    return f"{x:.2f}"


def f1(x: float) -> str:
    return f"{x:.1f}"


# ---------------------------------------------------------------------------------------------------------------------
# 1. documented and measured errors as levels
# ---------------------------------------------------------------------------------------------------------------------
def wet_counts(s: str) -> np.ndarray:
    v = np.load(CACHE / f"{s}_ch6_volume_eval_my.npz", allow_pickle=False)
    return v["water_mask"].sum(axis=(0, 1)).astype(float)


def eq_level(site: dict, n: np.ndarray, layers, sT, sS) -> dict:
    imp = F.implied_sigma(site, layers, sT, sS)
    sc = np.array(site["sigma_c"], float)
    r = imp / sc
    m = (n > 0) & np.isfinite(r)
    if not m.any():
        return {"level": None, "share_of_W": 0.0}
    z = np.array(site["depth_m"], float)
    return {"level": float(np.sqrt(np.sum(n[m] * r[m] ** 2) / np.sum(n[m]))), "share_of_W": float(n[m].sum() / n[n > 0].sum()),
            "depth_m": [float(z[m].min()), float(z[m].max())], "level_ratio_min": float(r[m].min()), "level_ratio_max": float(r[m].max())}


def dash_tables(dash: dict, area: str, h: str):
    A = dash["areas"][area]["layers"]
    sT = [A[lk][h]["temperature"]["rmsd"] if lk in A and h in A[lk] and "temperature" in A[lk][h] else np.nan for lk in F.LAYER_KEYS]
    sS = [A[lk][h]["salinity"]["rmsd"] if lk in A and h in A[lk] and "salinity" in A[lk][h] else np.nan for lk in F.LAYER_KEYS]
    return [np.nan if x is None else x for x in sT], [np.nan if x is None else x for x in sS]


def documented(FC: dict) -> dict:
    sites, dash, docs = FC["sites"], FC["dashboard"], FC["documents"]["sites"]
    out = {}
    for s in SITES:
        site, n = sites[s], wet_counts(s)
        assert np.array_equal(n > 0, np.array(site["wet"], bool)), s
        src = {}

        def put(key, layers, sT, sS, doc_key, kind, cite):
            e = eq_level(site, n, layers, sT, sS)
            lr = [x for x in docs[s]["sources"].get(doc_key, {}).get("ratio_to_sigma_c", []) if x is not None]
            e.update({"layer_ratio_min": min(lr) if lr else None, "layer_ratio_max": max(lr) if lr else None, "kind": kind, "cite": cite})
            src[key] = e

        for key in ("quid024_day3_2019", "quid024_hindcast_2019", "quid024_analysis_2024", "quid030_glorys_1993_2016", "quid030_glorys_2005_2016"):
            d = F.DOCS[key]
            cite = "cmemsGlorysQuid2023" if key.startswith("quid030") else "cmemsGlobalForecastQuid2025"
            put(key, d["layers"], d["rmsd_T"], d["rmsd_S"], key, d["kind"], cite)
        for key in ("quid_ibi_hindcast_2013_2020", "quid_nws_2022_2023"):
            d = F.DOCS[key]
            if s in d["sites"]:
                put(key, d["layers"], d["rmsd_T"], d["rmsd_S"], key, d["kind"],
                    "cmemsIbiForecastQuid2024" if "ibi" in key else "cmemsNwsForecastQuid2025")
        for h, _ in DASH_ROWS:
            sT, sS = dash_tables(dash, "global-full-domain", h)
            put(f"dash_global_{h}", F.LAYERS, sT, sS, f"dash_global_{h}", f"operational, {h}, all regions", "cmemsProductQualityDashboard")
            sT, sS = dash_tables(dash, F.PQD_AREA[s], h)
            put(f"dash_region_{h}", F.LAYERS, sT, sS, f"dash_region_{h}", f"operational, {h}, region {F.PQD_AREA_NAMES[F.PQD_AREA[s]]}",
                "cmemsProductQualityDashboard")
            src[f"dash_region_{h}"]["area"] = F.PQD_AREA_NAMES[F.PQD_AREA[s]]
        for prod, rp in dash.get("regional_products", {}).items():
            if rp["site"] == s:
                for h, v in rp["horizons"].items():
                    k = f"dash_{prod.split('-')[0]}_{h}"
                    put(k, [tuple(x) for x in rp["layers_m"]], v["rmsd_T"], v["rmsd_S"], k, f"regional product {prod}, {h}", "cmemsProductQualityDashboard")
        # check: the day-3 table of the quality document gives sigma_c itself (L = 1 by construction)
        assert abs(src["quid024_day3_2019"]["level"] - 1.0) < 1e-9, (s, src["quid024_day3_2019"])
        out[s] = src
    return out


def measured(FC: dict) -> dict:
    out = {}
    for s in SITES:
        c = FC["comparison"]["sites"][s].get("class4")
        if not c or not c.get("profiles"):
            out[s] = None
            continue
        k4 = FC["class4"]["sites"][s]
        lr = [x for x in c["real_over_sigma_c_by_layer"] if x is not None]
        rep = s in F.DEEP or (k4["median_deepest_obs_m"] is not None and k4["median_deepest_obs_m"] < SHELF_BREAK_M)
        out[s] = {"profiles": int(c["profiles"]), "level": float(c["rms_u"]), "level_ci95": c["rms_u_ci95"],
                  "layer_ratio_min": min(lr), "layer_ratio_max": max(lr), "median_deepest_obs_m": k4["median_deepest_obs_m"],
                  "site_deepest_level_m": k4["site_deepest_level_with_water_m"],
                  "share_observed_below_site_seabed_level": k4["share_observed_below_site_seabed_level"], "representative": bool(rep),
                  "cite": ["ryanClass4Verification2015", "nciClass4Intercomparison"],
                  "grad": {nm: {"real": c.get(f"grad_{nm}_real"), "selected_same_depths": c.get(f"grad_{nm}_selected_same_depths"),
                                "real_over_selected": c.get(f"grad_{nm}_real_over_selected"),
                                "real_over_selected_ci95": c.get(f"grad_{nm}_real_over_selected_ci95")} for nm in F.GRAD_NAMES}}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 2 and 3. levels and gradient errors of the fields the test observed
# ---------------------------------------------------------------------------------------------------------------------
def records() -> dict:
    """{cond: {seed: [episode records]}} for the Stage 3 policies at the end of training, where the record exists."""
    R = {}
    for c in CONDS:
        tag = c.replace(":", "")
        for sd in SEEDS:
            p = MM_DIR / f"cur5_s3_seed{sd}_final__{tag}.json"
            if p.exists():
                eps = json.loads(p.read_text())["episodes"]
                assert len(eps) == 900, (p, len(eps))
                R.setdefault(c, {})[sd] = eps
    return R


def observed_fields(R: dict) -> dict:
    """Per condition, seed and site: (reference index, stored field index, recorded level) of every episode."""
    lv = {s: np.load(MM_DIR / f"levels_{s}.npz", allow_pickle=False)["rms_u"] for s in SITES}
    out = {}
    for c, by in R.items():
        for sd, eps in by.items():
            for e in eps:
                d, s = e["profile_draw"], e["site"]
                i = int(d["reference_index"])
                if c == "truth":
                    row, L = None, 0.0
                else:
                    row = int(d["estimate_index"])
                    L = float(lv[s][i, row]) if c == "nominal" else float(d["level_rms_u"])
                    if c != "nominal":
                        assert abs(float(lv[s][i, row]) - L) < 1e-5, (c, sd, s, e["episode"])
                out.setdefault(c, {}).setdefault(sd, {}).setdefault(s, []).append((i, row, L, d["truth_date"]))
    return out


def gradient_sums(obs: dict) -> dict:
    """Per site and stored-field pair (reference index, field index): per-interval sums of squared gradient error and
    counts (10 m and 50 m), the level recomputed from the field (check against the record)."""
    out = {}
    for s in SITES:
        pairs = sorted({(i, row) for c in GRADED if c in obs for sd in obs[c] for (i, row, _, _) in obs[c][sd].get(s, [])})
        v = np.load(CACHE / f"{s}_ch6_volume_eval_my.npz", allow_pickle=False)
        rec = np.load(CACHE / f"{s}_ch6_volume_eval_my.npy", mmap_mode="r")
        f3 = np.load(CACHE / f"{s}_field3d.npz", allow_pickle=False)
        zs, dn, mask = f3["depths"].astype(float), v["depth_native"].astype(float), v["water_mask"]
        sc = np.broadcast_to(v["sigma_c_native"].astype(float), mask.shape)
        d3 = [str(x)[:10] for x in f3["dates"]]
        tdates = [str(x)[:10] for x in v["truth_dates"]]
        ny, nx, nz = mask.shape
        nwet = mask.sum(axis=2)
        W = {}
        for n in np.unique(nwet[nwet >= 2]):
            g = F.grid_10m(dn[n - 1])
            W[int(n)] = (g, np.stack([np.interp(g, dn[:n], row) for row in np.eye(n)], axis=1)) if g.size >= 2 else (g, None)
        res = {}
        by_ref = {}
        for i, row in pairs:
            by_ref.setdefault(i, []).append(row)
        for i, rows in by_ref.items():
            water = f3["c"][d3.index(tdates[i])].astype(float)
            tr = np.empty(mask.shape)
            for a in range(ny):
                for b in range(nx):
                    tr[a, b] = np.interp(dn, zs, water[a, b])          # as build_ch6_selected_volume.py
            D = np.asarray(rec[np.array(rows)], dtype=float) - tr[None]
            Lr = np.sqrt(np.mean(((D[:, mask]) / sc[mask][None]) ** 2, axis=1))
            acc = {st: [np.zeros((len(rows), F.grad_mid(st).size)), np.zeros((len(rows), F.grad_mid(st).size))] for st in (1, F.COARSE)}
            for a in range(ny):
                for b in range(nx):
                    n = int(nwet[a, b])
                    if n < 2 or W[n][1] is None:
                        continue
                    g, w = W[n]
                    eg = D[:, a, b, :n] @ w.T
                    for st in acc:
                        sq = F.grad_sq(eg, st)
                        acc[st][0] += np.nan_to_num(sq)
                        acc[st][1] += np.isfinite(sq)
            for k, row in enumerate(rows):
                res[(i, row)] = {"L": float(Lr[k]), **{st: (acc[st][0][k], acc[st][1][k]) for st in acc}}
        out[s] = {"pairs": res, "tdates": tdates}
        print(f"gradient sums {s}: {len(pairs)} stored fields against {len(by_ref)} reference dates", flush=True)
    return out


def band_values(sums_list) -> dict:
    """Root-mean-square gradient error per band from a list of per-episode (sum, count) per interval."""
    out = {}
    for nm in F.GRAD_NAMES:
        st = F.STRIDE[nm]
        S = sum(x[st][0] for x in sums_list)
        C = sum(x[st][1] for x in sums_list)
        with np.errstate(invalid="ignore", divide="ignore"):
            ms = np.where(C > 0, S / C, np.nan)
        out[nm] = F.band_rms(ms, nm)
    return out


def tested(obs: dict, G: dict, FC: dict, meas: dict) -> dict:
    out = {"levels": {}, "grad": {}}
    for c in CONDS:
        if c not in obs:
            continue
        for g, sites in GROUPS.items():
            Ls = [L for sd in obs[c] for s in sites for (_, _, L, _) in obs[c][sd][s]]
            out["levels"].setdefault(c, {})[g] = {"min": float(np.min(Ls)), "median": float(np.median(Ls)), "max": float(np.max(Ls)),
                                                   "q05": float(np.percentile(Ls, 5)), "q95": float(np.percentile(Ls, 95)),
                                                   "episodes": len(Ls), "seeds": sorted(obs[c])}
        for s in SITES:
            Ls = [L for sd in obs[c] for (_, _, L, _) in obs[c][sd][s]]
            out["levels"][c][s] = {"min": float(np.min(Ls)), "median": float(np.median(Ls)), "max": float(np.max(Ls)), "episodes": len(Ls)}
    # the stored field of an episode does not depend on the policy: the same fields under every seed of a condition
    same = {}
    for c in GRADED:
        if c in obs and len(obs[c]) > 1:
            ref = obs[c][min(obs[c])]
            same[c] = all([(i, r) for (i, r, _, _) in obs[c][sd][s]] == [(i, r) for (i, r, _, _) in ref[s]] for sd in obs[c] for s in SITES)
    out["same_fields_every_seed"] = same
    worst_L = 0.0
    for s in SITES:
        sel = FC["paper_fields"][s]
        for c in GRADED:
            if c not in obs:
                continue
            lst = [G[s]["pairs"][(i, r)] for sd in obs[c] for (i, r, _, _) in obs[c][sd][s]]
            for sd in obs[c]:
                for (i, r, L, _) in obs[c][sd][s]:
                    worst_L = max(worst_L, abs(G[s]["pairs"][(i, r)]["L"] - L))
            bv = band_values(lst)
            e = {"episodes": len(lst), "seeds": sorted(obs[c])}
            for nm in F.GRAD_NAMES:
                t, sl = bv[nm], sel.get(f"grad_rms_{nm}")
                e[nm] = {"tested": t, "selected": sl, "over_selected": (t / sl) if (t is not None and sl) else None}
                m = meas.get(s)
                if m and m["grad"][nm]["real"] is not None and t is not None:
                    e[nm]["over_measured"] = t / m["grad"][nm]["real"]
                    e[nm]["measured_over_selected"] = m["grad"][nm]["real_over_selected"]
                    e[nm]["covers_measured"] = bool(e[nm]["over_selected"] >= m["grad"][nm]["real_over_selected"])
            out["grad"].setdefault(s, {})[c] = e
    out["level_recomputed_max_abs_diff"] = worst_L
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 4. outcome macros, quoted
# ---------------------------------------------------------------------------------------------------------------------
def read_pmm() -> tuple[dict, dict]:
    txt = PMM_TEX.read_text()
    vals = {m.group(1): m.group(2) for m in re.finditer(r"\\newcommand\{\\(pmm[A-Za-z]+)\}\{(.*?)\\xspace\}", txt)}
    flags = {m.group(1): m.group(2) == "true" for m in re.finditer(r"\\newif\\if(pmm[A-Za-z]+)\\pmm[A-Za-z]+?(true|false)", txt)}
    return vals, flags


def num(x: str) -> float:
    return float(x.replace("\\ensuremath{-}", "-").replace("+", ""))


# ---------------------------------------------------------------------------------------------------------------------
def main() -> int:
    FC = json.loads(FC_JSON.read_text())
    doc = documented(FC)
    meas = measured(FC)
    R = records()
    obs = observed_fields(R)
    G = gradient_sums(obs)
    T = tested(obs, G, FC, meas)
    pmm, pflags = read_pmm()
    checks = []

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append({"statement": name, "holds": bool(ok), "detail": detail})
        print(f"{'HOLDS' if ok else 'FAILS'}  {name}  {detail}")
        return bool(ok)

    # ---------------- table rows (range over the sites each row applies to)
    def rng(vals):
        vals = [v for v in vals if v is not None]
        return (min(vals), max(vals)) if vals else (None, None)

    rows = {}

    def row(key, label, src_key, sites, cite):
        L = rng([doc[s][src_key]["level"] for s in sites if src_key in doc[s]])
        lo = rng([doc[s][src_key]["layer_ratio_min"] for s in sites if src_key in doc[s]])[0]
        hi = rng([doc[s][src_key]["layer_ratio_max"] for s in sites if src_key in doc[s]])[1]
        sh = rng([doc[s][src_key]["share_of_W"] for s in sites if src_key in doc[s]])
        rows[key] = {"label": label, "source_key": src_key, "sites": [s for s in sites if src_key in doc[s]], "level_min": L[0], "level_max": L[1],
                     "layer_ratio_min": lo, "layer_ratio_max": hi, "share_of_W_min": sh[0], "share_of_W_max": sh[1], "cite": cite,
                     "kind": "documented", "representative": False}

    row("DayThree", "Day 3 of the hindcast, 2019 (source of sigma_c)", "quid024_day3_2019", SITES, "cmemsGlobalForecastQuid2025")
    row("Analysis", "Best analysis, Feb 2024 to Feb 2025", "quid024_analysis_2024", SITES, "cmemsGlobalForecastQuid2025")
    for h, tag in DASH_ROWS:
        row(f"Global{tag}", f"Operational, {h}, all regions", f"dash_global_{h}", SITES, "cmemsProductQualityDashboard")
    for g, sites in GROUPS.items():
        row(f"Region{GROUP_TAG[g]}", f"Operational, three days, region of the site, {g}", "dash_region_fc03", sites, "cmemsProductQualityDashboard")
    row("Ibi", "Iberia-Biscay-Ireland regional system, three days (Celtic Sea)", "dash_ibi_fc03", ["celtic_sea"], "cmemsProductQualityDashboard")
    row("Reanalysis", "GLORYS12 reanalysis, 1993 to 2016", "quid030_glorys_1993_2016", SITES, "cmemsGlorysQuid2023")
    for key, sites, rep in (("MeasDeep", F.DEEP, True), ("MeasYel", ["yellow_sea"], True), ("MeasShelf", F.SHELF, False)):
        ms = [meas[s] for s in sites if meas.get(s)]
        rows[key] = {"label": f"Measured three-day error, {', '.join(sites)}", "sites": [s for s in sites if meas.get(s)],
                     "level_min": min(m["level"] for m in ms), "level_max": max(m["level"] for m in ms),
                     "layer_ratio_min": min(m["layer_ratio_min"] for m in ms), "layer_ratio_max": max(m["layer_ratio_max"] for m in ms),
                     "profiles_min": min(m["profiles"] for m in ms), "profiles_max": max(m["profiles"] for m in ms),
                     "profiles_total": sum(m["profiles"] for m in ms),
                     "cite": "ryanClass4Verification2015,nciClass4Intercomparison", "kind": "measured", "representative": rep}
        check(f"measured profiles near {sites} are {'representative' if rep else 'not representative'} of the site water",
              all(m["representative"] == rep for m in ms), str([(m["median_deepest_obs_m"], m["site_deepest_level_m"]) for m in ms]))
    rep_vals = [meas[s]["level"] for s in SITES if meas.get(s) and meas[s]["representative"]]
    all_vals = [v for r in rows.values() for v in (r["level_min"], r["level_max"]) if v is not None]
    ranges = {"representative": [min(rep_vals), max(rep_vals)], "all": [min(all_vals), max(all_vals)]}

    # ---------------- per group: published three-day values and representative measured values (the band of the figure)
    band = {}
    for g, sites in GROUPS.items():
        pub = [doc[s][k]["level"] for s in sites for k in ("quid024_day3_2019", "dash_global_fc03", "dash_region_fc03", "dash_ibi_fc03")
               if k in doc[s] and doc[s][k]["level"] is not None]
        mrep = [meas[s]["level"] for s in sites if meas.get(s) and meas[s]["representative"]]
        mnot = [meas[s]["level"] for s in sites if meas.get(s) and not meas[s]["representative"]]
        v = pub + mrep
        band[g] = {"min": min(v), "max": max(v), "published_min": min(pub), "published_max": max(pub),
                   "measured_representative": mrep, "measured_not_representative": mnot, "has_representative_measurement": bool(mrep),
                   "sites_without_measurement": [s for s in sites if not meas.get(s)]}
        # size coverage: the tested levels span the band, and the first graded condition whose median reaches its top
        lv = T["levels"]
        lo_ok = lv["truth"][g]["max"] <= band[g]["min"]
        first = next((c for c in GRADED if c in lv and lv[c][g]["median"] >= band[g]["max"]), None)
        first_all = next((c for c in GRADED if c in lv and lv[c][g]["min"] >= band[g]["max"]), None)
        band[g].update({"covered": bool(lo_ok and first is not None), "first_condition_median_above": first,
                        "first_condition_every_episode_above": first_all})
        check(f"{g}: tested levels cover the published and representative measured range {f2(band[g]['min'])} to {f2(band[g]['max'])}",
              band[g]["covered"], f"median reaches the top at {first}, every episode above at {first_all}")
        if mnot:
            far_min = lv["farthest"][g]["min"]
            band[g]["farthest_min_over_unrepresentative"] = far_min / max(mnot)
            check(f"{g}: farthest field (min L {f1(far_min)}) lies above the measured error in deeper water ({f2(max(mnot))})",
                  far_min >= max(mnot))

    check("deep: the forecast-sized estimate alone spans the band (min below, max above)",
          T["levels"]["nominal"]["deep"]["min"] <= band["deep"]["min"] and T["levels"]["nominal"]["deep"]["max"] >= band["deep"]["max"])

    # ---------------- gradient coverage
    gcov = {}
    for s in SITES:
        m = meas.get(s)
        for nm in F.GRAD_NAMES:
            if not m or m["grad"][nm]["real"] is None:
                continue
            seq = [(c, T["grad"][s][c][nm]) for c in GRADED if c in T["grad"][s] and T["grad"][s][c][nm]["tested"] is not None]
            first = next((c for c, e in seq if e["covers_measured"]), None)
            first_abs = next((c for c, e in seq if e["over_measured"] >= 1.0), None)
            gcov.setdefault(s, {})[nm] = {"representative": m["representative"], "first_condition": first, "first_condition_absolute": first_abs,
                                          "measured_over_selected": m["grad"][nm]["real_over_selected"],
                                          "by_condition": {c: {"over_selected": e["over_selected"], "over_measured": e["over_measured"]} for c, e in seq}}
    for s in SITES:
        for nm in BANDS:
            if s in gcov and nm in gcov[s] and gcov[s][nm]["representative"]:
                e = gcov[s][nm]
                check(f"gradient {s} {nm}: a tested field reaches the measured forecast gradient error", e["first_condition"] is not None,
                      f"first at {e['first_condition']} (absolute: {e['first_condition_absolute']}); measured/selected {f2(e['measured_over_selected'])}; "
                      + ", ".join(f"{c} {f2(v['over_selected'])}" for c, v in e["by_condition"].items()))
    nom_ratio = [T["grad"][s]["nominal"][nm]["over_selected"] for s in SITES for nm in ("upper", "lower") if T["grad"][s]["nominal"][nm]["over_selected"]]
    check("sanity: gradient error of the forecast-sized estimate is within 15 % of that of the selected fields at every site and band",
          all(0.85 <= x <= 1.15 for x in nom_ratio), f"{min(nom_ratio):.3f} to {max(nom_ratio):.3f}")
    check("the level recomputed from every stored field equals the recorded level", T["level_recomputed_max_abs_diff"] < 2e-3,
          f"max difference {T['level_recomputed_max_abs_diff']:.1e}")
    check("the stored fields are the same under every seed of a condition", all(T["same_fields_every_seed"].values()), str(T["same_fields_every_seed"]))

    # per group gradient summary: per band, the ratio range over the sites of the group, per condition
    ggrp = {}
    for g, sites in GROUPS.items():
        for nm in F.GRAD_NAMES:
            for c in GRADED:
                v = [T["grad"][s][c][nm]["over_selected"] for s in sites if c in T["grad"][s] and T["grad"][s][c][nm]["over_selected"] is not None]
                if v:
                    ggrp.setdefault(g, {}).setdefault(nm, {})[c] = {"over_selected_min": min(v), "over_selected_max": max(v)}

    # ---------------- outcome (quoted from numbers_paper_mismatch.tex)
    outcome = {}
    for g, tag in {**GROUP_TAG, "all": "All"}.items():
        o = {}
        for c in GRADED:
            ct = COND_TAG[c]
            k = f"pmmSThree{tag}{ct}"
            if f"{k}DCapture" in pmm:
                o[c] = {"seed45": {"dcapture": pmm[f"{k}DCapture"], "dcapture_ci": [pmm[f"{k}DCaptureLo"], pmm[f"{k}DCaptureHi"]],
                                   "dtime_pct": pmm[f"{k}DTimePct"], "dtime_ci": [pmm[f"{k}DTimePctLo"], pmm[f"{k}DTimePctHi"]],
                                   "capture_sig": pflags.get(f"{k}CaptureSig"), "time_sig": pflags.get(f"{k}TimeSig"),
                                   "capture_loss": pflags.get(f"{k}CaptureLoss")}}
            k5 = f"pmmSThreeSeeds{tag}{ct}"
            if f"{k5}DCaptureMean" in pmm:
                o.setdefault(c, {})["five_seeds"] = {
                    "dcapture_mean": pmm[f"{k5}DCaptureMean"], "dcapture_mean_ci": [pmm[f"{k5}DCaptureMeanLo"], pmm[f"{k5}DCaptureMeanHi"]],
                    "dcapture_each": pmm.get(f"{k5}DCaptureEach"), "dtime_mean": pmm[f"{k5}DTimePctMean"],
                    "dtime_mean_ci": [pmm[f"{k5}DTimePctMeanLo"], pmm[f"{k5}DTimePctMeanHi"]], "dtime_each": pmm.get(f"{k5}DTimePctEach"),
                    "capture_sig": pflags.get(f"{k5}CaptureSig"), "time_sig": pflags.get(f"{k5}TimeSig")}
        outcome[g] = o
    # statements on the outcome
    graded_seed45 = [(g, c) for g in [*GROUPS, "all"] for c in GRADED if c in outcome[g] and "seed45" in outcome[g][c]]
    no_loss = all(not (outcome[g][c]["seed45"]["capture_sig"] and num(outcome[g][c]["seed45"]["dcapture"]) < 0) for g, c in graded_seed45)
    check("seed 45: no resolved capture loss at any graded condition in any group or over all nine sites", no_loss)
    gain = [(g, c) for g, c in graded_seed45 if outcome[g][c]["seed45"]["capture_sig"] and num(outcome[g][c]["seed45"]["dcapture"]) > 0]
    check("seed 45: no resolved capture change of either sign at any graded condition", not gain, str(gain))
    slower = [(g, c) for g, c in graded_seed45 if outcome[g][c]["seed45"]["time_sig"] and num(outcome[g][c]["seed45"]["dtime_pct"]) > 0]
    check("seed 45: no resolved lengthening of search at any graded condition in any group or over all nine sites", not slower, str(slower))
    within = [(g, c) for g, c in graded_seed45 if c in ("nominal", "sigma1", "sigma2", "sigma3")]
    w_change = [(g, c) for g, c in within if outcome[g][c]["seed45"]["capture_sig"] or outcome[g][c]["seed45"]["time_sig"]]
    check("seed 45: no resolved change of either sign in capture or time from the forecast-sized estimate to the field near L = 3", not w_change, str(w_change))
    five = [(g, c) for g in [*GROUPS, "all"] for c in ("nominal", "farthest") if "five_seeds" in outcome[g].get(c, {})]
    five_cap_loss = [(g, c) for g, c in five if outcome[g][c]["five_seeds"]["capture_sig"] and num(outcome[g][c]["five_seeds"]["dcapture_mean"]) < 0]
    check("five seeds: no resolved mean capture loss under the forecast-sized estimate or the farthest field in any group", not five_cap_loss, str(five_cap_loss))
    five_slow = [(g, c) for g, c in five if outcome[g][c]["five_seeds"]["time_sig"] and num(outcome[g][c]["five_seeds"]["dtime_mean"]) > 0]
    check("five seeds: no resolved mean lengthening of search (Holm) under the forecast-sized estimate or the farthest field", not five_slow, str(five_slow))
    all_far_time = pflags.get("pmmSThreeSeedsAllFarTimeDiff")
    check("five seeds, all nine sites: the farthest field lengthened search (95 % t interval above zero)", bool(all_far_time),
          f"{pmm.get('pmmSThreeSeedsAllFarDTimePctMean')} ({pmm.get('pmmSThreeSeedsAllFarDTimePctMeanLo')} to {pmm.get('pmmSThreeSeedsAllFarDTimePctMeanHi')})")

    # ---------------- macros
    M, FL = {}, {}
    for k, r in rows.items():
        if r["level_min"] is None:
            continue
        M[f"punL{k}Min"], M[f"punL{k}Max"] = f2(r["level_min"]), f2(r["level_max"])
        M[f"punL{k}"] = f2(r["level_min"]) if f2(r["level_min"]) == f2(r["level_max"]) else f"{f2(r['level_min'])}--{f2(r['level_max'])}"
        M[f"punR{k}"] = f"{f2(r['layer_ratio_min'])}--{f2(r['layer_ratio_max'])}"
        M[f"punR{k}Min"], M[f"punR{k}Max"] = f2(r["layer_ratio_min"]), f2(r["layer_ratio_max"])
    for k in ("MeasDeep", "MeasYel", "MeasShelf"):
        M[f"pun{k}ProfilesMin"], M[f"pun{k}ProfilesMax"] = str(rows[k]["profiles_min"]), str(rows[k]["profiles_max"])
        M[f"pun{k}Profiles"] = str(rows[k]["profiles_total"])
    M["punLNorthSeaRegionShare"] = f"{100 * doc['north_sea']['dash_region_fc03']['share_of_W']:.0f}"
    M["punLNorthSeaRegion"] = f2(doc["north_sea"]["dash_region_fc03"]["level"])
    M["punRangeRepMin"], M["punRangeRepMax"] = f2(ranges["representative"][0]), f2(ranges["representative"][1])
    M["punRangeAllMin"], M["punRangeAllMax"] = f2(ranges["all"][0]), f2(ranges["all"][1])
    M["punShelfBreakM"] = f"{SHELF_BREAK_M:.0f}"
    M["punMeasBanks"] = f2(meas["grand_banks"]["level"])
    for g, b in band.items():
        t = GROUP_TAG[g]
        M[f"punBand{t}Min"], M[f"punBand{t}Max"] = f2(b["min"]), f2(b["max"])
        FL[f"punBand{t}Measured"] = b["has_representative_measurement"]
        FL[f"punSize{t}Covered"] = b["covered"]
        if b["first_condition_median_above"]:
            M[f"punSize{t}First"] = COND_TEX[b["first_condition_every_episode_above"]]
    for c in CONDS:
        for g in GROUPS:
            if c in T["levels"]:
                lv = T["levels"][c][g]
                t = f"punLevel{GROUP_TAG[g]}{COND_TAG[c]}"
                M[f"{t}Min"], M[f"{t}Med"], M[f"{t}Max"] = f1(lv["min"]), f1(lv["median"]), f1(lv["max"])
        if c in T["levels"]:
            M[f"punLevelSeeds{COND_TAG[c]}"] = str(len(T["levels"][c]["deep"]["seeds"]))
    for c in GRADED:
        allL = [T["levels"][c][g] for g in GROUPS]
        M[f"punLevelAll{COND_TAG[c]}Min"] = f1(min(x["min"] for x in allL))
        M[f"punLevelAll{COND_TAG[c]}Max"] = f1(max(x["max"] for x in allL))
    for s in SITES:
        code = F.CODE[s]
        for nm in BANDS:
            if s in gcov and nm in gcov[s]:
                e = gcov[s][nm]
                bt = nm.capitalize()
                M[f"punGrad{code}{bt}Meas"] = f2(e["measured_over_selected"])
                for c, v in e["by_condition"].items():
                    M[f"punGrad{code}{bt}{COND_TAG[c]}"] = f2(v["over_selected"])
                if e["first_condition"]:
                    M[f"punGrad{code}{bt}First"] = COND_TEX[e["first_condition"]]
                FL[f"punGrad{code}{bt}Covered"] = e["first_condition"] is not None
                FL[f"punGrad{code}{bt}FarCovered"] = bool(e["by_condition"].get("farthest", {}).get("over_selected", 0) >= e["measured_over_selected"])
    # group summaries of the gradient ratio (deep sites, both bands; Yellow Sea upper band)
    for nm in BANDS:
        for c in GRADED:
            if nm in ggrp["deep"] and c in ggrp["deep"][nm]:
                v = ggrp["deep"][nm][c]
                M[f"punGradDeep{nm.capitalize()}{COND_TAG[c]}Min"], M[f"punGradDeep{nm.capitalize()}{COND_TAG[c]}Max"] = f2(v["over_selected_min"]), f2(v["over_selected_max"])
        meas_deep = [gcov[s][nm]["measured_over_selected"] for s in F.DEEP]
        M[f"punGradDeep{nm.capitalize()}MeasMin"], M[f"punGradDeep{nm.capitalize()}MeasMax"] = f2(min(meas_deep)), f2(max(meas_deep))
        FL[f"punGradDeep{nm.capitalize()}AllCovered"] = all(gcov[s][nm]["first_condition"] is not None for s in F.DEEP)
        firsts = [gcov[s][nm]["first_condition"] for s in F.DEEP]
        if all(firsts):
            M[f"punGradDeep{nm.capitalize()}First"] = COND_TEX[max(firsts, key=GRADED.index)]
    FL["punGradAllRepCovered"] = all(gcov[s][nm]["first_condition"] is not None for s in SITES for nm in BANDS if s in gcov and nm in gcov[s] and gcov[s][nm]["representative"])
    FL["punSizeAllCovered"] = all(b["covered"] for b in band.values())
    FL["punOutcomeNoLoss"] = no_loss
    FL["punOutcomeNoSlower"] = not slower
    FL["punFiveNoLoss"] = not five_cap_loss
    M["punSeedsFive"] = str(len(SEEDS))
    pub3 = [doc[s][k]["level"] for s in SITES for k in ("quid024_day3_2019", "dash_global_fc03", "dash_region_fc03", "dash_ibi_fc03") if k in doc[s]]
    M["punPubThreeMin"], M["punPubThreeMax"] = f2(min(pub3)), f2(max(pub3))
    reg = [doc[s]["dash_region_fc03"]["level"] for s in SITES]
    M["punLRegionAllMin"], M["punLRegionAllMax"] = f2(min(reg)), f2(max(reg))
    # lower band at the two deep sites where no tested field reaches the measured error: range over every graded condition
    for nm in BANDS:
        miss = [s for s in F.DEEP if gcov[s][nm]["first_condition"] is None]
        FL[f"punGradDeep{nm.capitalize()}Missed"] = bool(miss)
        if miss:
            v = [gcov[s][nm]["by_condition"][c]["over_selected"] for s in miss for c in gcov[s][nm]["by_condition"]]
            M[f"punGradMiss{nm.capitalize()}TestedMin"], M[f"punGradMiss{nm.capitalize()}TestedMax"] = f2(min(v)), f2(max(v))
            mv = [gcov[s][nm]["measured_over_selected"] for s in miss]
            M[f"punGradMiss{nm.capitalize()}MeasMin"], M[f"punGradMiss{nm.capitalize()}MeasMax"] = f2(min(mv)), f2(max(mv))
            M[f"punGradMiss{nm.capitalize()}N"] = ["zero", "one", "two", "three"][len(miss)]
            check(f"gradient {nm}: the sites where no tested field reaches the measured error are ATL3 and the North-east Pacific",
                  miss == ["atl3", "ne_pacific"], str(miss))
    yl = T["levels"]["sigma3"]["yellow_sea"]["min"]
    check("Yellow Sea: every field near L = 3 is larger than the measured forecast error", yl > meas["yellow_sea"]["level"], f"{yl:.2f} > {meas['yellow_sea']['level']:.2f}")
    FL["punYelSigmaThreeAbove"] = bool(yl > meas["yellow_sea"]["level"])
    FL["punSizeNonShallowAtTwo"] = all(band[g]["first_condition_every_episode_above"] == "sigma2" for g in ("deep", "grand_banks", "gravel"))
    FL["punSizeShallowAtThree"] = band["shallow"]["first_condition_every_episode_above"] == "sigma3"
    FL["punNominalSpansDeep"] = bool(T["levels"]["nominal"]["deep"]["min"] <= band["deep"]["min"] and T["levels"]["nominal"]["deep"]["max"] >= band["deep"]["max"])
    FL["punBanksFarAboveMeas"] = bool(T["levels"]["farthest"]["grand_banks"]["min"] > meas["grand_banks"]["level"])
    up_to_three = [(g, c) for g, c in graded_seed45 if c in ("nominal", "sigma1", "sigma2", "sigma3")]
    FL["punUpToThreeNoLossNoSlower"] = not [(g, c) for g, c in up_to_three if (outcome[g][c]["seed45"]["capture_sig"] and num(outcome[g][c]["seed45"]["dcapture"]) < 0)
                                            or (outcome[g][c]["seed45"]["time_sig"] and num(outcome[g][c]["seed45"]["dtime_pct"]) > 0)]
    check("seed 45: up to the field near L = 3, no resolved capture loss or longer search in any group or over all nine sites", FL["punUpToThreeNoLossNoSlower"])
    s3min = min(T["levels"]["sigma3"][g]["min"] for g in GROUPS)
    FL["punSigmaThreeAbovePublished"] = bool(s3min > max(pub3))
    check("every field near L = 3 lies above every published three-day level at every site", FL["punSigmaThreeAbovePublished"], f"{s3min:.2f} > {max(pub3):.2f}")
    M["punLevelAllUpToThreeMax"] = f2(max(T["levels"][c][g]["max"] for c in ("nominal", "sigma1", "sigma2", "sigma3") for g in GROUPS))

    lines = ["% Generated by experiments/paper_c/paper_uncertainty.py; do not edit by hand.",
             "% Published and measured three-day forecast error as level L, the levels the sensitivity test observed, and the",
             "% vertical gradient error of the observed fields. Every value with its definition: output/paper_uncertainty.json."]
    for k in sorted(FL):
        lines.append(rf"\newif\if{k}\{k}{'true' if FL[k] else 'false'}")
    for k in sorted(M):
        assert re.fullmatch(r"pun[A-Za-z]+", k), k
        lines.append(rf"\newcommand{{\{k}}}{{{M[k]}\xspace}}")
    OUT_TEX.write_text("\n".join(lines) + "\n")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not math.isfinite(float(o)) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o

    out = {"definitions": __doc__, "shelf_break_m": SHELF_BREAK_M, "documented_by_site": doc, "measured_by_site": meas, "table_rows": rows,
           "ranges": ranges, "band_by_group": band, "tested_levels": T["levels"], "tested_gradient_by_site": T["grad"],
           "tested_gradient_by_group": ggrp, "gradient_coverage": gcov, "same_fields_every_seed": T["same_fields_every_seed"],
           "level_recomputed_max_abs_diff": T["level_recomputed_max_abs_diff"], "outcome_quoted": outcome, "checks": checks,
           "flags": FL, "records": {c: sorted(by) for c, by in R.items()}}
    OUT_JSON.write_text(json.dumps(clean(out), indent=1))
    print(f"wrote {OUT_JSON} and {OUT_TEX} ({len(M)} macros, {len(FL)} flags)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
