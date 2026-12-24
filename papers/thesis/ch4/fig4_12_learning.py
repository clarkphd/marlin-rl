"""Thesis Fig. 4.12: learning curve and the ten policies at three checkpoints.

Re-rolls the thirty deterministic rollouts from the stored checkpoints (about a
minute; nothing is trained).  Panel geometry reset for the 5.906 in text block.
The arrival radius is the thesis dashed dark circle (not the source colour).

As in Paper A Fig. 11, the legend says "capture
radius" and the colour bar marks the 90 dB detection limit (FIGFIX below).
fig4_12_legend_colorbar.py redraws only those two panels, without rollouts.
"""
from common import setup_release, publish, load_patched, TS
setup_release()
INK = TS.INK
REPLACEMENTS = [
    # (the release code already draws the other nine paths in grey and the median-time path heavier)
    ("_ROW_PLOT_W = 2.05 ", "_ROW_PLOT_W = 1.62 ", 1),
    ("_ROW_LEFT_PAD = 0.52 ", "_ROW_LEFT_PAD = 0.62 ", 1),
    ("_ROW_BOTTOM_PAD = 0.36 ", "_ROW_BOTTOM_PAD = 0.40 ", 1),
    ("_COLORBAR_W = 0.45 * TEXT_WIDTH_IN", "_COLORBAR_W = 0.40 * TEXT_WIDTH_IN", 1),
    ("_COLORBAR_AXES = [0.05, 0.72, 0.9, 0.22]", "_COLORBAR_AXES = [0.05, 0.74, 0.9, 0.20]", 1),
    # legend strip: two rows of three, centred in its own panel
    ("            bbox_to_anchor=(0.5, _COLORBAR_BAR_Y),\n            ncol=len(handles),",
     "            bbox_to_anchor=(0.5, 0.52),\n            ncol=3,", 1),
    # arrival radius: dashed dark circle and line (thesis convention)
    ('''            fill=False,
            edgecolor=COLORS["source"],
            linestyle="--",
            linewidth=0.8,''', f'''            fill=False,
            edgecolor="{INK}",
            linestyle="--",
            linewidth=0.9,''', 1),
    ('ax.axhline(field["capture_km"], color=COLORS["source"], ls="--", lw=0.8, zorder=3)',
     f'ax.axhline(field["capture_km"], color="{INK}", ls="--", lw=0.9, zorder=3)', 1),
    ("fig = plt.figure(figsize=(TEXT_WIDTH_IN, 1.25))\n    ax = fig.add_axes([0.075, 0.3, 0.9, 0.66])",
     "fig = plt.figure(figsize=(TEXT_WIDTH_IN, 1.45))\n    ax = fig.add_axes([0.085, 0.27, 0.895, 0.69])", 1),
]
# Legend wording and the 90 dB mark.
FIGFIX = [
    # legend: the term of the text and caption
    ('            label="success radius",', '            label="capture radius",', 1),
    # colour bar: the 90 dB detection limit, named in words
    ('    cb.ax.tick_params(labelsize=7)\n    save_panel(fig, GROUP, "pl_colorbar")',
     '    cb.ax.tick_params(labelsize=7)\n'
     '    cb.ax.axvline(90.0, color="white", lw=1.4)\n'
     '    _t = cb.ax.text(91.5, 0.5, "detection limit", transform=cb.ax.get_xaxis_transform(),\n'
     '                    ha="left", va="center", color="white", fontsize=6.5)\n'
     '    _t._thesis_small = True\n'
     '    save_panel(fig, GROUP, "pl_colorbar")', 1),
]

if __name__ == "__main__":
    m = load_patched("experiments.paper_a.figures.atl3_learning", REPLACEMENTS + FIGFIX)
    m.main([])
    publish(m.GROUP, ["curve"] + [f"topdown_{c}" for c in "bcd"] + [f"depth_{c}" for c in "efg"]
            + [f"range_{c}" for c in "hij"] + ["topdown_legend", "pl_colorbar"])
