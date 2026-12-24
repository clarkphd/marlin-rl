"""Thesis Fig. 4.15: the median policy at the nine sites in three dimensions.

Redrawn from the stored site files (rollouts and sections of 25 Sep 2026; no
rollout and no solve here).  Nine separate panels, three across the 5.906 in
text block, and the colour bar as its own file.  Arrival circle: dashed, dark.
"""
from common import setup_release, publish, stage, load_patched, TS
SITES = ["north_sea", "yellow_sea", "persian_gulf", "celtic_sea", "grand_banks", "nw_australia",
         "atl3", "ne_pacific", "indian_ocean"]
stage(*[f"transfer_sites_3d/{s}.npz" for s in SITES])
setup_release()
m = load_patched("experiments.paper_a.figures.transfer_sites_3d", [
    ("PANEL_IN = 2.0 ", "PANEL_IN = 1.70 ", 1),
    ("SEP_W_IN = (2.10, 2.10, 2.42)", "SEP_W_IN = (1.84, 1.84, 2.20)", 1),
    ("SEP_CX_IN, SEP_CY_IN, SEP_H_IN = 1.05, 1.15, 1.93", "SEP_CX_IN, SEP_CY_IN, SEP_H_IN = 0.96, 1.07, 1.80", 1),
    # at 9 pt the 3-D axis labels are longer than the projected box edges: 8 pt in these panels
    ("        fig = plt.figure(figsize=(SEP_W_IN[i % 3], SEP_H_IN))\n",
     "        fig = plt.figure(figsize=(SEP_W_IN[i % 3], SEP_H_IN))\n        fig._thesis_font_pt = 8.0\n", 1),
    ('''            color=MARKER_SOURCE_PLOT["color"],
            lw=0.6,
            ls="--",''', f'''            color="{TS.INK}",
            lw=0.8,
            ls="--",''', 1),
    # ---- in line with Paper A Fig. 14 ----
    # path thin and half transparent, no white halo, so the sections stay visible
    ('''        ax.add_collection3d(Line3DCollection(segs, colors="white", linewidths=2.4, zorder=5))
        ax.add_collection3d(Line3DCollection(segs, colors=PATH_RED, linewidths=1.3, zorder=6))''',
     '''        ax.add_collection3d(
            Line3DCollection(segs, colors=PATH_RED, linewidths=0.8, alpha=0.55, zorder=6)
        )''', 1),
    # colour bar: the 90 dB detection limit, named in words
    ('''    cb.set_label(PL_LABEL, fontsize=8, labelpad=2)
    cb.ax.tick_params(labelsize=7)
    save_panel(fig, GROUP, "pl_colorbar")''',
     '''    cb.set_label(PL_LABEL, fontsize=8, labelpad=2)
    cb.ax.tick_params(labelsize=7)
    cb.ax.axvline(90.0, color="white", lw=1.4)
    _t = cb.ax.text(91.5, 0.5, "detection limit", transform=cb.ax.get_xaxis_transform(),
                    ha="left", va="center", color="white", fontsize=6.5)
    _t._thesis_small = True
    save_panel(fig, GROUP, "pl_colorbar")''', 1),
])
m.main(["--draw"])
publish(m.GROUP, [f"site_{s}" for s in SITES] + ["pl_colorbar"])
