#!/usr/bin/env python3
"""reproduce.py — verify the paper's numbers and regenerate its figures from
the products shipped in this repository.

    python reproduce.py --verify        # every published number, gated (~10 s)
    python reproduce.py --figures       # Figures 2-9 from the shipped products
    python reproduce.py --compare       # rasterise output vs reference_figures/
    python reproduce.py --all

Runs without the 58 GB sound-speed store and without the PE field archive:
the per-slice acoustic statistics, the daily input-side band series and the
Figure 8 fields are shipped (see README.md, "What is in products/").
Figure 1 needs the store and pygmt; it is skipped unless ATL3_ZARR_PATH is
set and pygmt imports.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
SCRIPTS = REPO / "scripts" / "figures"
#: The ATL3 repository, which holds the products and the reference figures.
DATA = Path(os.environ.get("MARLIN_ATL3_REPO", REPO)).expanduser()
PRODUCTS = DATA / "products"
OUT = Path(os.environ.get("MARLIN_THESIS_OUTPUT", REPO / "output")).expanduser() / "ch5_work"
OUT_FIGS = OUT / "figures"

INTERVALS = ["0-25", "25-50", "50-100", "100-200", "200-400", "400-1000", "1000-4000"]
FREQS = [10, 20, 50, 100, 200, 500]


def environment() -> dict:
    env = dict(os.environ)
    env.update({
        "MPLBACKEND": "Agg",
        "ATL3_DATA_ROOT": str(PRODUCTS / "input"),
        "ATL3_CSV_DIR": str(PRODUCTS / "input"),
        "ATL3_FIG4_NPZ": str(PRODUCTS / "input" / "fig4_window_product.npz"),
        "ATL3_REF_CELL_NPZ": str(PRODUCTS / "input" / "single_cell_profiles_11W_0N.npz"),
        "ATL3_OUTPUT_DIR": str(OUT),
        "ATL3_FIELD_DIR": str(PRODUCTS / "acoustic" / "fig8"),
        "ATL3_DB_PERSLICE_PARQUET": str(PRODUCTS / "acoustic" / "native_perslice_meanref.parquet"),
        "ATL3_NATIVE_BLOCKS": str(PRODUCTS / "acoustic" / "native_kladder"),
        "ATL3_DB_FIG_DIR": str(OUT_FIGS),
        "ATL3_MEAN_SSP_CACHE": str(PRODUCTS / "input" / "atl3_mean_ssp.npz"),
        "ATL3_FREQ_GRID_JSON": str(PRODUCTS / "pipeline_results" / "freq_grid_corrected.json"),
        "PYTHONPATH": str(SCRIPTS),
        # paper font floor (5 Sep 2026): every figure is designed at its include
        # width with all text >= 12 pt rendered; 13 pt on the canvases that are
        # tight-cropped/scaled by 0.93-0.97, 12 pt on the fixed-width heatmaps
        "ATL3_FIG_FONT_PT": "13",
        "ATL3_FIG_PNEFF": "1",
        "ATL3_FIG5_CBAR_BELOW": "1",
    })
    return env


# --------------------------------------------------------------------------
# 1. Numbers
# --------------------------------------------------------------------------
def verify() -> bool:
    import numpy as np
    import pandas as pd
    from scipy import stats as sps

    failures: list[str] = []

    def gate(name, value, target, tol):
        ok = abs(value - target) <= tol
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {value:+.4g} (paper {target:+g} ± {tol})")
        if not ok:
            failures.append(name)

    inp = PRODUCTS / "input"
    print("\n== Input side: profile shape difference vs the ATL3 index (Sections II.B, III.A) ==")
    atl3 = pd.read_csv(inp / "atl3index.txt", sep=r"\s+")
    atl3 = atl3.rename(columns={"Year": "year", "Month": "month"})[["year", "month", "ATL3"]]

    def monthly(band):
        d = pd.read_csv(inp / f"spatial_diff_stats_{band}_coarsen_10x20.csv", parse_dates=["day"])
        d["year"], d["month"] = d.day.dt.year, d.day.dt.month
        m = d.groupby(["year", "month"], as_index=False)["std"].mean().merge(atl3, on=["year", "month"])
        m = m[(m.year * 100 + m.month >= 199401) & (m.year * 100 + m.month <= 202101)]
        m["regime"] = np.select([m.ATL3 <= -0.4, m.ATL3 >= 0.4], ["Nina", "Nino"], "Normal")
        return m

    m = monthly("0to1000m")
    print(f"  monthly series n = {len(m)} (paper: 325)")
    if len(m) != 325:
        failures.append("n months")
    from revision_stats import corr
    result = corr(m.ATL3, m["std"])
    R = result["R"]
    gate("Pearson R, 0-1000 m, zero lag", R, -0.356, 0.001)
    gate("two-sided P, effective sample size", result["P"], 4.1e-5, 5e-7)
    c = m.regime.value_counts()
    print(f"  regime months cold/neutral/warm = {c.get('Nina')}/{c.get('Normal')}/{c.get('Nino')} (paper 49/216/60)")
    if (c.get("Nina"), c.get("Normal"), c.get("Nino")) != (49, 216, 60):
        failures.append("regime counts")
    med = m.groupby("regime")["std"].median()
    gate("median sigma 0-1000 m, cold", med["Nina"], 3.39, 0.005)
    gate("median sigma 0-1000 m, neutral", med["Normal"], 2.76, 0.005)
    gate("median sigma 0-1000 m, warm", med["Nino"], 2.73, 0.005)
    m25 = monthly("0to25m")
    med25 = m25.groupby("regime")["std"].median()
    gate("median sigma 0-25 m, cold", med25["Nina"], 0.44, 0.005)
    gate("median sigma 0-25 m, neutral", med25["Normal"], 0.27, 0.005)
    gate("median sigma 0-25 m, warm", med25["Nino"], 0.27, 0.005)
    # lag structure (Fig. 6): 0-25 m peaks at -1 month with R = -0.329
    d25 = m25.set_index(pd.PeriodIndex.from_fields(year=m25.year, month=m25.month, freq="M"))
    a = d25["ATL3"]
    lagR = {}
    # paper convention (Eq. for R_k(dm)): a positive lag means the index
    # changes first, i.e. sigma at month t is paired with ATL3 at month t - lag
    for lag in range(-6, 7):
        s = d25["std"]
        aa = a.shift(lag).reindex(s.index)
        ok = aa.notna()
        lagR[lag] = sps.pearsonr(aa[ok], s[ok])[0]
    best = min(lagR, key=lambda k: lagR[k])
    print(f"  0-25 m lag correlation: strongest at lag {best:+d} month, R = {lagR[best]:+.3f} (paper: -1 month, -0.329)")
    if best != -1 or abs(lagR[best] + 0.329) > 0.0005:
        failures.append("0-25 m lag peak")

    print("\n== Acoustic side: per-slice propagation loss statistics (Section III.B, Fig. 9) ==")
    blocks = sorted(glob.glob(str(PRODUCTS / "acoustic" / "native_kladder" / "f*_k*.parquet")))
    df = pd.concat([pd.read_parquet(b) for b in blocks], ignore_index=True)
    ns = df[["freq", "year", "month", "k"]].drop_duplicates().groupby("freq").size()
    print(f"  blocks: {len(blocks)} files; slices per frequency: {ns.to_dict()} (paper: 5,450 = 50 x (49 cold + 60 warm))")
    if not all(v == 5450 for v in ns.values):
        failures.append("slice counts")
    # the consolidated product used by the Fig 9(a)-(d) generator must equal the blocks
    cons = pd.read_parquet(PRODUCTS / "acoustic" / "native_perslice_meanref.parquet")
    key = ["year", "month", "k", "regime", "freq", "interval"]
    j = df[key + ["mean_dB_natmean", "std_dB_natmean"]].merge(cons[key + ["mean_dB", "std_dB"]], on=key)
    dmax = max(abs(j.mean_dB_natmean - j.mean_dB).max(), abs(j.std_dB_natmean - j.std_dB).max())
    print(f"  consolidated parquet vs blocks: {len(j)}/{len(df)} rows matched, max |diff| = {dmax:.2e} dB")
    if len(j) != len(df) or dmax > 1e-6:
        failures.append("consolidated product identity")

    mean_col, std_col = "mean_dB_natmean", "std_dB_natmean"
    mon = df.groupby(["year", "month", "regime", "freq", "interval"], observed=True)[[mean_col, std_col]].mean().reset_index()

    def cell(fr, f, iv, rg, c):
        return fr[(fr.freq == f) & (fr.interval == iv) & (fr.regime == rg)][c].values

    B = np.zeros((7, 6)); S = np.zeros((7, 6)); PB = np.zeros((7, 6)); PS = np.zeros((7, 6))
    for i, iv in enumerate(INTERVALS):
        for jx, f in enumerate(FREQS):
            w, cd = cell(df, f, iv, "Nino", mean_col), cell(df, f, iv, "Nina", mean_col)
            ws, cs = cell(df, f, iv, "Nino", std_col), cell(df, f, iv, "Nina", std_col)
            B[i, jx] = w.mean() - cd.mean()
            S[i, jx] = ws.mean() - cs.mean()
            PB[i, jx] = sps.mannwhitneyu(cell(mon, f, iv, "Nina", mean_col), cell(mon, f, iv, "Nino", mean_col), alternative="two-sided")[1]
            PS[i, jx] = sps.mannwhitneyu(cell(mon, f, iv, "Nina", std_col), cell(mon, f, iv, "Nino", std_col), alternative="two-sided")[1]

    print("  Fig. 9(e) warm-cold bias difference, 0-25 m, by frequency (paper 0.7/0.7/2.7/4.7/8.0/10.2 dB):")
    for jx, f in enumerate(FREQS):
        gate(f"    bias difference 0-25 m @ {f} Hz", B[0, jx], [0.66, 0.74, 2.68, 4.74, 8.03, 10.24][jx], 0.01)
    gate("  max bias difference (25-50 m @ 500 Hz)", B[1, 5], 10.39, 0.01)
    gate("  bias difference 50-100 m @ 500 Hz", B[2, 5], 3.1, 0.05)
    deep = B[5:, :]
    print(f"  bias difference below 400 m within ±0.1 dB: {(np.abs(deep) <= 0.1).all()} (paper: yes); max |.| = {np.abs(deep).max():.3f}")
    if not (np.abs(deep) <= 0.1).all():
        failures.append("deep bias band")
    print(f"  no deep-bias cell reaches P<0.05: {(PB[5:, :] >= 0.05).all()} (paper: none does)")
    if not (PB[5:, :] >= 0.05).all():
        failures.append("deep bias significance")
    print(f"  Fig. 9(f) spread difference negative in all 42 cells: {(S < 0).all()} (paper: yes)")
    if not (S < 0).all():
        failures.append("spread sign")
    gate("  strongest spread difference (0-25 m @ 500 Hz)", S[0, 5], -1.71, 0.01)
    print(f"  10 Hz spread column within ±0.2 dB: {(np.abs(S[:, 0]) <= 0.205).all()} (paper: yes; values {np.round(S[:, 0], 2).tolist()})")
    if not (np.abs(S[:, 0]) <= 0.205).all():
        failures.append("10 Hz spread band")
    cold200 = cell(df, 200, "0-25", "Nina", mean_col).mean(); warm200 = cell(df, 200, "0-25", "Nino", mean_col).mean()
    gate("  cold regime mean bias 0-25 m @ 200 Hz (Fig. 8 caption)", cold200, -8.39, 0.01)
    gate("  warm regime mean bias 0-25 m @ 200 Hz (Fig. 8 caption)", warm200, -0.35, 0.01)
    nm = mon[(mon.freq == 200) & (mon.interval == "0-25")].groupby("regime").size()
    print(f"  months behind the Mann-Whitney tests: cold {nm.get('Nina')} / warm {nm.get('Nino')} (paper 49/60)")

    print("\n== Figure 8 fields vs the per-slice product (200 Hz, 0-25 m) ==")
    fld = np.load(PRODUCTS / "acoustic" / "fig8" / "regime_median_field_db_f200.npz")
    ref = np.load(PRODUCTS / "acoustic" / "fig8" / "reference_grids" / "ref_sd763_f200.npz")
    z = np.asarray(ref["depths"], float); m025 = (z >= 0) & (z < 25)
    fc = float(np.nanmean(np.asarray(fld["cold"])[:, m025])); fw = float(np.nanmean(np.asarray(fld["warm"])[:, m025]))
    print(f"  slices in the fields: cold {int(fld['n_cold'])} / warm {int(fld['n_warm'])} (caption 2,450 / 3,000); reference over {int(ref['n_slices'])} neutral slices (caption 10,800)")
    gate("  cold field mean 0-25 m", fc, -8.39, 0.05)
    gate("  warm field mean 0-25 m", fw, -0.35, 0.05)
    gate("  field-based separation", fw - fc, 8.03, 0.05)

    print("\n" + ("ALL GATES PASS" if not failures else f"GATE FAILURES: {failures}"))
    return not failures


# --------------------------------------------------------------------------
# 2. Figures
# --------------------------------------------------------------------------
PAPER_FIGURES = {
    # paper file name : (search dirs relative to OUT, generator)
    "ssp_locations.pdf": "Fig 1",
    "geometry_side.pdf": "Fig 2a", "geometry_plan.pdf": "Fig 2b",
    "constructions_composite_a.pdf": "Fig 3a", "constructions_composite_b.pdf": "Fig 3b",
    "atl3_temporal_heatmap_a.pdf": "Fig 4a", "atl3_temporal_heatmap_b.pdf": "Fig 4b",
    "atl3regression.pdf": "Fig 5",
    "correlation_lag_analysis_all_years.pdf": "Fig 6",
    "regime_variability_histograms.pdf": "Fig 7",
    "regime_field_consolidated_f200.pdf": "Fig 8",
    "regime_ribbon_bias_0_25.pdf": "Fig 9a", "regime_ribbon_spread_0_25.pdf": "Fig 9b",
    "regime_ribbon_bias_400_1000.pdf": "Fig 9c", "regime_ribbon_spread_400_1000.pdf": "Fig 9d",
    "regime_heatmap_bias_sep.pdf": "Fig 9e", "regime_heatmap_spread_diff.pdf": "Fig 9f",
}


def run(script: str, args=(), env=None, label="", only=None):
    if only and script not in only:
        return True
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    print(f"\n$ {' '.join(Path(c).name if i < 2 else c for i, c in enumerate(cmd))}   [{label}]")
    r = subprocess.run(cmd, cwd=str(SCRIPTS), env=env)
    if r.returncode:
        print(f"  !! {script} exited {r.returncode}")
    return r.returncode == 0


def figures(only: set[str] | None = None) -> bool:
    env = environment()
    (OUT / "atlantic").mkdir(parents=True, exist_ok=True)
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    # Fig 2 reads the monthly box-mean profile cache from the output tree
    shutil.copy2(PRODUCTS / "input" / "monthly_ssp_box.npz", OUT / "atlantic" / "monthly_ssp_box.npz")
    ok = True
    have_store = "ATL3_ZARR_PATH" in os.environ and Path(os.environ["ATL3_ZARR_PATH"]).exists()
    if have_store and subprocess.run([sys.executable, "-c", "import pygmt"], capture_output=True).returncode == 0:
        ok &= run("fig_locations.py", env=env, label="Fig 1 map (store + pygmt)", only=only)
    else:
        print("\nFig 1: using supplied map (regeneration needs ATL3_ZARR_PATH and pygmt)")
        shutil.copy2(DATA / "reference_figures" / "ssp_locations.pdf", OUT_FIGS)
    ok &= run("fig_atl3_geometry.py", env=env, label="Fig 2 geometry", only=only)
    ok &= run("fig_spatial_stats.py", env=env, label="Fig 3 single-cell matrices (shipped extract)", only=only)
    ok &= run("fig_atl3_analysis.py", env=env, label="Figs 4-6", only=only)
    ok &= run("regime_histograms.py", env=env, label="Fig 7 regime histograms", only=only)
    ok &= run("fig_regime_field_consolidated_db.py", env={**env, "ATL3_FIG_FONT_PT": "10", "ATL3_FIG8_FIGSIZE": "8.81,7.2"}, label="Fig 8 fields", only=only)
    ok &= run("fig_regime_ribbon_db_native.py", env=env, label="Fig 9(a)-(d) ribbons (gated)", only=only)
    ok &= run("regen_fig9ef_native.py", ["--freqs", *map(str, FREQS)], env={**env, "ATL3_FIG_FONT_PT": "10"}, label="Fig 9(e)-(f) heatmaps", only=only)
    # collect the paper's file names into output/figures/
    found = {}
    # Fig 5 in the paper is fig_atl3_analysis.py's atl3regression.pdf (the
    # 6.3 x 3.3 in canvas, included at single-column width); the gated
    # fig_atl3regression_paper.py draws the same statistic on a 3.6 in canvas
    # into output/atlantic/ as a cross-check.
    PREFER = {"atl3regression.pdf": OUT / "marlin2"}
    for name in PAPER_FIGURES:
        alt = name.replace("regime_field_consolidated_f200", "regime_field_consolidated_f200_db")
        hits = [p for p in OUT.rglob(name)] + [p for p in OUT.rglob(alt)]
        # never pick up the Fig 9 generator's backup copies of the previous panels
        hits = [h for h in hits if "_prev_common_grid" not in h.parts]
        hits = [h for h in hits if h.parent != OUT_FIGS] or hits
        if name in PREFER and (PREFER[name] / name).exists():
            hits = [PREFER[name] / name]
        if hits:
            src = max(hits, key=lambda p: p.stat().st_mtime)
            if src.resolve() != (OUT_FIGS / name).resolve():
                shutil.copy2(src, OUT_FIGS / name)
            found[name] = src
    print("\n== collected into output/figures/ ==")
    for name, lab in PAPER_FIGURES.items():
        print(f"  {'ok  ' if name in found else 'MISSING'} {lab:<7} {name}")
    return ok and all(n in found for n in PAPER_FIGURES if n != "ssp_locations.pdf")


def compare() -> None:
    import numpy as np
    if not shutil.which("pdftoppm"):
        print("compare: pdftoppm (poppler) not found; skipping the raster comparison")
        return
    from PIL import Image  # pillow ships with matplotlib
    tmp = OUT / "_compare"; tmp.mkdir(parents=True, exist_ok=True)
    print("\n== output/figures vs reference_figures (rasterised at 40 dpi, fraction of pixels differing by > 8/255 in any channel) ==")
    for name in PAPER_FIGURES:
        a, b = OUT_FIGS / name, DATA / "reference_figures" / name
        if not (a.exists() and b.exists()):
            print(f"  {name:<44} {'missing output' if not a.exists() else 'missing reference'}")
            continue
        ims = []
        for tag, p in (("out", a), ("ref", b)):
            subprocess.run(["pdftoppm", "-r", "40", "-png", "-singlefile", str(p), str(tmp / f"{tag}_{name[:-4]}")], check=True)
            ims.append(np.asarray(Image.open(tmp / f"{tag}_{name[:-4]}.png").convert("RGB")).astype(int))
        if ims[0].shape != ims[1].shape:
            print(f"  {name:<44} size differs {ims[0].shape[:2]} vs {ims[1].shape[:2]}")
            continue
        frac = (np.abs(ims[0] - ims[1]).max(axis=2) > 8).mean()
        print(f"  {name:<44} {frac*100:6.2f}% pixels differ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", help="comma-separated generator file names to run (with --figures)")
    a = ap.parse_args()
    if not (a.verify or a.figures or a.compare or a.all):
        ap.print_help(); return
    rc = 0
    if a.verify or a.all:
        rc |= 0 if verify() else 1
    if a.figures or a.all:
        rc |= 0 if figures(set(a.only.split(",")) if a.only else None) else 2
    if a.compare or a.all:
        compare()
    sys.exit(rc)


if __name__ == "__main__":
    main()
