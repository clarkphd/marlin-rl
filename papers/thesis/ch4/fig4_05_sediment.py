"""Thesis Fig. 4.5: global sediment groups with the nine test sites.

Changes from the paper figure:
* the legend lists only sediment groups that have cells in the grid.  The group
  "Sandy gravel / coarse sand" (HFEVA categories 4 to 7) has none (see
  sediment_class_areas.py), so it is dropped from the legend;
* the sites use the thesis site-group markers (thesis_style.GROUP): deep circle,
  shelf square, shallow diamond.  ATL3 is a star in the deep-water colour, so the
  source magenta is not used for a site;
* the rock/gravel brown is darker, so that no sediment colour is close to a marker colour.
"""
from common import setup_release, publish, load_patched, TS, OUTPUT
import shutil
style = setup_release()
G = TS.GROUP
m = load_patched("experiments.paper_a.figures.global_sediment_classes", [
    ('("Rock / gravel", (1, 3), "#8C6D4F")', '("Rock / gravel", (1, 3), "#4A3426")', 1),
    ('("Sand", (8, 13), "#F2E7A3")', '("Sand", (8, 13), "#F6EDB4")', 1),
    ('("Silty sand / silt", (14, 17), "#A7C9A4")', '("Silty sand / silt", (14, 17), "#B5D9B0")', 1),
    ('("Silt / clayey silt", (18, 21), "#6EA0BE")', '("Silt / clayey silt", (18, 21), "#5FA3A8")', 1),
    ('("Clay", (22, 23), "#2F4E7A")', '("Clay", (22, 23), "#2B3F66")', 1),
    ("_LEGEND_IN = 0.42", "_LEGEND_IN = 0.60", 1),
    ('''        "shallow": dict(color="#e69f00", marker="o"),
        "shelf": dict(color="#56b4e9", marker="s"),
        "deep": dict(color="white", marker="^"),''',
     f'''        "shallow": dict(color="{G['shallow']['color']}", marker="{G['shallow']['marker']}"),
        "shelf": dict(color="{G['shelf']['color']}", marker="{G['shelf']['marker']}"),
        "deep": dict(color="{G['deep']['color']}", marker="{G['deep']['marker']}"),''', 1),
    # every site by its group; ATL3 a star in the deep-water colour
    ('''        if slug != "atl3":
            st = class_style[cls]
            ax.scatter(lon, lat, marker=st["marker"], s=30, facecolor=st["color"], edgecolor="black",
                       linewidths=0.6, zorder=6, **marker_transform)''',
     '''        st = class_style[cls]
        ax.scatter(lon, lat, marker="*" if slug == "atl3" else st["marker"], s=95 if slug == "atl3" else 30,
                   facecolor=st["color"], edgecolor="white", linewidths=1.6, zorder=6, **marker_transform)
        ax.scatter(lon, lat, marker="*" if slug == "atl3" else st["marker"], s=95 if slug == "atl3" else 30,
                   facecolor=st["color"], edgecolor="black", linewidths=0.6, zorder=6.1, **marker_transform)''', 1),
    ("    ax.scatter(study_lon, study_lat, **MARKER_SOURCE, **marker_transform)\n", "", 1),
    ('''        for lab, _, col in _GROUPS
    ]''', '''        for lab, (lo, hi), col in _GROUPS
        if ((grid >= lo) & (grid <= hi)).any()   # only groups that occur on the map
    ]''', 1),
    ('''    handles.append(plt.Line2D([0], [0], **MARKER_SOURCE_PLOT, label="ATL3, training site"))
    for lbl, col, mk in (("Shallow-water site", "#e69f00", "o"), ("Shelf site", "#56b4e9", "s"),
                         ("Deep-water site", "white", "^")):
        handles.append(plt.Line2D([0], [0], marker=mk, ms=5, mfc=col, mec="black", ls="none", label=lbl))''',
     f'''    for lbl, col, mk, ms in (("Deep-water site", "{G['deep']['color']}", "{G['deep']['marker']}", 5.5),
                             ("ATL3 (deep, training site)", "{G['deep']['color']}", "*", 9),
                             ("Shelf site", "{G['shelf']['color']}", "{G['shelf']['marker']}", 5.5),
                             ("Shallow-water site", "{G['shallow']['color']}", "{G['shallow']['marker']}", 5.5)):
        handles.append(plt.Line2D([0], [0], marker=mk, ms=ms, mfc=col, mec="black", mew=0.6, ls="none", label=lbl))''', 1),
    ("        ncol=5,\n", "        ncol=4,\n", 1),
    ('''        "north_sea": (5, 5, "left"), "celtic_sea": (-3, -8, "center"), "grand_banks": (-6, 0, "right"),
        "yellow_sea": (6, 2, "left"), "persian_gulf": (6, -3, "left"), "nw_australia": (6, -3, "left"),
        "atl3": (7, -3, "left"), "ne_pacific": (6, 0, "left"), "indian_ocean": (6, -2, "left"),''',
     '''        "north_sea": (7, 7, "left"), "celtic_sea": (-4, -11, "center"), "grand_banks": (-8, 0, "right"),
        "yellow_sea": (8, 2, "left"), "persian_gulf": (8, -3, "left"), "nw_australia": (8, -3, "left"),
        "atl3": (9, -3, "left"), "ne_pacific": (8, 0, "left"), "indian_ocean": (8, -2, "left"),''', 1),
])
_plot = m.plot_global_sediment


def plot(*a, **k):
    import matplotlib as mpl
    fig = _plot(*a, **k)
    fig.canvas.draw()
    for t in fig.findobj(match=mpl.text.Text):   # site names and graticule labels at 8 pt
        t._thesis_small = True
    return fig


m.plot_global_sediment = plot
m.main([])
target = TS.FIG_ROOT / "marlin/thesis/global_sediment_classes.pdf"
target.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(OUTPUT / "global_sediment_classes.pdf", target)
