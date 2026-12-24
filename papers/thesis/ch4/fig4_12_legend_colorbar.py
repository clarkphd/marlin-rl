"""Thesis Fig. 4.12: redraw only the legend strip and the propagation loss colour bar.

Same patched module as fig4_12_learning.py (its
REPLACEMENTS and FIGFIX), but no rollout: the legend strip is drawn by the
module's own _draw_topdown on a throw-away axes with one dummy path (a legend
depends only on the artists' styles), and the colour bar from a ScalarMappable
with the module's colour map, fixed limits, size and axes box (main() draws it
from the depth panels' pcolormesh, which uses the same map and limits).

    python fig4_12_legend_colorbar.py              # legend "capture radius", 90 dB mark
    python fig4_12_legend_colorbar.py --original   # without FIGFIX (reproduction check; not published)
"""
import sys

import numpy as np

from common import publish, load_patched
from fig4_12_learning import REPLACEMENTS, FIGFIX

ORIGINAL = "--original" in sys.argv
m = load_patched("experiments.paper_a.figures.atl3_learning",
                 REPLACEMENTS + ([] if ORIGINAL else FIGFIX[:1]))
plt = m.plt
from matplotlib import cm, colors  # noqa: E402

m.apply_style()
ep = {"xy_km": np.array([[1.0, 1.0], [2.0, 2.0]]), "source_km": np.array([5.0, 5.0]),
      "captured": True, "range_km": np.array([5.0, 4.0])}
fig, ax = plt.subplots()
m._draw_topdown(ax, [ep], {"capture_km": 3.0, "domain_km": (44.0, 44.0)}, show_ylabel=True, legend=True)
plt.close(fig)

fig = plt.figure(figsize=(m._COLORBAR_W, m._COLORBAR_H))
cax = fig.add_axes(m._COLORBAR_AXES)
sm = cm.ScalarMappable(norm=colors.Normalize(m.PL_VMIN, m.PL_VMAX), cmap=plt.get_cmap(m.PL_CMAP))
cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
cb.set_label(m.PL_LABEL, fontsize=8, labelpad=2)
cb.ax.tick_params(labelsize=7)
if not ORIGINAL:  # as FIGFIX[1] does inside main()
    cb.ax.axvline(90.0, color="white", lw=1.4)
    _t = cb.ax.text(91.5, 0.5, "detection limit", transform=cb.ax.get_xaxis_transform(),
                    ha="left", va="center", color="white", fontsize=6.5)
    _t._thesis_small = True
m.save_panel(fig, m.GROUP, "pl_colorbar")
plt.close(fig)

if not ORIGINAL:
    publish(m.GROUP, ["topdown_legend", "pl_colorbar"])
