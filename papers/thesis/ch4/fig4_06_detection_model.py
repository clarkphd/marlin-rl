"""Thesis Fig. 4.6: detection model (2 x 2 panels, two per row).

The two shadow zones are labelled on the propagation loss and threshold panels.
"""
from common import setup_release, publish, TS, TEXT_W
setup_release()
import matplotlib.patheffects as pe
from experiments.paper_a.figures import detection_model as m

# Same map extent in all four panels; the two columns sum to the text width less the gap.
m._MAP_W_IN, m._MAP_H_IN = 1.92, 1.58
m._LEFT_IN = {True: 0.50, False: 0.10}
m._BOTTOM_IN = {True: 0.42, False: 0.07}
m._TOP_IN, m._CBAR_GAP_IN, m._CBAR_W_IN, m._RIGHT_IN = 0.08, 0.07, 0.11, 0.50
# Label text and its centre (range in km, depth in m).
ZONES = [("Upper shadow zone", 30.0, 310.0), ("Lower\nshadow zone", 54.5, 3950.0)]


def _labelled(plot):
    def wrapped(f):
        fig = plot(f)
        for text, x, z in ZONES:
            t = fig.axes[0].text(x, z, text, color="white", ha="center", va="center", zorder=5, linespacing=1.0,
                                 path_effects=[pe.withStroke(linewidth=1.4, foreground="black")])
            t._thesis_small = True
        return fig
    return wrapped


m.plot_pl_field = _labelled(m.plot_pl_field)
m.plot_pd_threshold = _labelled(m.plot_pd_threshold)
m.main([])
publish(m.GROUP, ["pl_field", "snr_field", "pd_sigmoid", "pd_threshold"])
