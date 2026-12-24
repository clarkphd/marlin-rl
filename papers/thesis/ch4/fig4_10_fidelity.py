"""Thesis Fig. 4.11: agreement of the propagation models at nine sites (five heat maps).

Redrawn from the stored site statistics (no solve). The five maps are narrower than in
the paper, so that the figure is the thesis text width; all lettering is 8 pt (cell
values, site names, titles) with 9 pt colour-bar labels.
"""
from common import setup_release, publish, stage, load_patched, TS, OUTPUT
import shutil
SITES = ["north_sea", "yellow_sea", "persian_gulf", "celtic_sea", "grand_banks", "nw_australia",
         "atl3", "ne_pacific", "indian_ocean"]
stage("fidelity_sites/fidelity_sites.json", *[f"fidelity_sites/{s}.npz" for s in SITES])
setup_release()
m = load_patched("experiments.paper_a.figures.fidelity", [
    ("    font = 7\n    sites = [s for _, group in _CLASSES for s in group]",
     "    font = 8\n    sites = [s for _, group in _CLASSES for s in group]", 1),
    ("    W, H = TEXT_WIDTH_IN, 3.50\n    fig = plt.figure(figsize=(W, H))",
     "    W, H = TEXT_WIDTH_IN, 3.55\n    fig = plt.figure(figsize=(W, H))\n    fig._thesis_keep_fonts = True", 1),
    ("    left, mw, small, big = 1.38, 0.955, 0.06, 0.30  # inches",
     "    left, mw, small, big = 1.36, 0.775, 0.05, 0.22  # inches", 1),
    ("    y0, mh = 1.00, 1.80  # bottom and height of the maps, inches",
     "    y0, mh = 1.06, 1.80  # bottom and height of the maps, inches", 1),
    ('"(c) Range-dependent\\nloss"', '"(c) Range-\\ndependent"', 1),
    ('"(d) Same detection outcome\\nas range-dependent"', '"(d) Same detection outcome"', 1),
    ('"Median difference $|\\\\Delta$PL$|$\\nfrom range-dependent", ha="center", va="bottom", fontsize=font)',
     '"Median difference $|\\\\Delta$PL$|$", ha="center", va="bottom", fontsize=font)\n'
     '    fig.text((xs[2] + 0.5 * mw) / W, top, "Median PL", ha="center", va="bottom", fontsize=font)', 1),
    ("        cax = fig.add_axes([x0 / W, 0.42 / H, (x1 - x0) / W, 0.07 / H])",
     "        cax = fig.add_axes([x0 / W, 0.60 / H, (x1 - x0) / W, 0.07 / H])", 1),
    ('        ax.set_xlabel("Frequency (Hz)", fontsize=font, labelpad=1.5)',
     '        ax.set_xlabel("Frequency (Hz)", fontsize=8, labelpad=1.5)', 1),
    # the paper's code names this colour bar as the paper does
    ('"Median reference PL (dB)"', '"Median reference\\nPL (dB)"', 1),
    ("        cb.set_label(label, fontsize=font, labelpad=1.5)", "        cb.set_label(label, fontsize=9, labelpad=1.5)", 1),
    # white lines between the cells only: no grid through them, no tick marks, and no mark on the colour bar
    ('        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)\n        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)\n'
     '        ax.grid(which="minor", color="white", lw=0.5)',
     '        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)\n        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)\n'
     '        ax.grid(False)\n        ax.grid(which="minor", color="white", lw=0.6)\n        ax.tick_params(which="both", length=0)', 1),
    ('    cb.ax.axvline(_DETECT_PL_DB, color="white", lw=1.4)\n    cb.ax.axvline(_DETECT_PL_DB, color="0.1", lw=0.7, ls="--")\n', "", 1),
    ("    lax = fig.add_axes([0.0, pos.y0, 0.035, pos.height])", "    lax = fig.add_axes([0.0, pos.y0, 0.042, pos.height])", 1),
])
m.apply_style()
m._fig_sites_combined(m._load_json())
shutil.copy2(OUTPUT / "app_fidelity_sites_all.pdf", TS.FIG_ROOT / "marlin/thesis/app_fidelity_sites_all.pdf")
