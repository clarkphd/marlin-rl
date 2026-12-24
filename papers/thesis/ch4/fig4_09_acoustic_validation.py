"""Thesis Fig. 4.9: solver against the Fortran RAM reference (two stacked panels)."""
from common import setup_release, publish
setup_release()
from experiments.paper_a.figures import acoustic_validation as m

m.PANEL_W, m.PANEL_H = 5.906, 1.95     # stacked, full text width
m.main([])
publish(m.GROUP, ["pl_comparison", "log_error"])
