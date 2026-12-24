"""Thesis Fig. 4.9: detection region around the AUV at four times.

Runs the paper's figure code (one parabolic-equation solve, about a minute) with the
panel geometry reset for the 5.906 in text block: four maps in a row, four
range-depth sections and the timeline, each section and the timeline full width.
"""
from common import setup_release, publish, load_patched
setup_release()
m = load_patched("experiments.paper_a.figures.time_sequenced_pd", [
    ("_MAP_LEFT_IN = 0.40", "_MAP_LEFT_IN = 0.43", 1),
    ("_MAP_GAP_L_IN, _MAP_GAP_R_IN = 0.06, 0.09", "_MAP_GAP_L_IN, _MAP_GAP_R_IN = 0.05, 0.08", 1),
    ("_MAP_CBAR_IN = 0.60", "_MAP_CBAR_IN = 0.56", 1),
    ("_MAP_BOTTOM_IN, _MAP_TOP_IN = 0.38, 0.07", "_MAP_BOTTOM_IN, _MAP_TOP_IN = 0.42, 0.07", 1),
    # the easting label is as long as a map is wide: 8 pt keeps neighbours apart
    ("    ax.set_xlabel(EASTING_LABEL, labelpad=1)", "    ax.set_xlabel(EASTING_LABEL, labelpad=1)._thesis_small = True", 1),
    ("_SECTION_PLOT_IN = (TEXT_WIDTH_IN - 0.62, 0.6)", "_SECTION_PLOT_IN = (TEXT_WIDTH_IN - 0.66, 0.62)", 1),
    ("    bottom = 0.36 if last_row else 0.06", "    bottom = 0.40 if last_row else 0.07", 1),
    ("fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 0.8))", "fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 0.95))", 1),
    ("fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.42)",
     "fig.subplots_adjust(left=0.55 / TEXT_WIDTH_IN, right=(TEXT_WIDTH_IN - 0.11) / TEXT_WIDTH_IN, top=0.93, bottom=0.43)", 1),
])
m.plot_panels()
publish(m.GROUP, [f"birdseye_t{k}" for k in (1, 2, 3, 4)] + [f"rangedepth_t{k}" for k in (1, 2, 3, 4)] + ["timeline"])
