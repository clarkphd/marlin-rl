"""Thesis Fig. 4.4: ocean data at ATL3 (bathymetry map beside the sound-speed volume).

The two panels sit side by side, each 2.90 in wide, and keep the paper's shared
colour-bar geometry.
"""
from common import setup_release, publish, load_patched
setup_release()
m = load_patched("experiments.paper_a.figures.env_inputs", [
    ("PANEL_W = COLUMN_WIDTH_IN", "PANEL_W = 2.90", 1),
    ("VOXEL_H_IN = 3.10", "VOXEL_H_IN = 2.60", 1),
    # smaller box inside the half-width panel, so the three axis labels clear the edges and the bar
    ("VOXEL_AXES_RECT = (-0.02, 0.168, 1.12, 0.98)", "VOXEL_AXES_RECT = (0.03, 0.19, 0.98, 0.88)", 1),
    ("VOXEL_ZOOM = 1.0", "VOXEL_ZOOM = 0.80", 1),
])
m.main(["--no-cache", "--only", "site_bathymetry,voxel_volume"])
publish(m.GROUP, ["site_bathymetry", "voxel_volume"])
