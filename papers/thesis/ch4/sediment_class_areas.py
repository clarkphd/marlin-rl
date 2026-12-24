"""Area of each sediment group of thesis Fig. 4.5 in the full BST v2.0 grid that the figure is drawn from
(read only).  Prints cell counts and cos(latitude)-weighted area shares."""
import sys
sys.dont_write_bytecode = True
from common import RELEASE
sys.path.insert(0, str(RELEASE / "src"))
import numpy as np
sys.path.insert(0, str(RELEASE))
from marlin.ocean.sediment import _SEDIMENT_TABLE
from experiments.paper_a.figures.global_sediment_classes import load_full_grid

# The full BST v2.0 grid that Fig. 4.5 is drawn from (180W-180E), not stitched_data.npy.
g, lats, lons = load_full_grid()
print("grid", g.shape, "lat", lats[0], lats[-1], "lon", lons[0], lons[-1], "table entries", len(_SEDIMENT_TABLE))
w = np.cos(np.radians(lats))[:, None] * np.ones_like(g, dtype=float)
valid = (g >= 1) & (g <= len(_SEDIMENT_TABLE))
tot = w[valid].sum()
GROUPS = [("Rock / gravel", 1, 3), ("Sandy gravel / coarse sand", 4, 7), ("Sand", 8, 13),
          ("Silty sand / silt", 14, 17), ("Silt / clayey silt", 18, 21), ("Clay", 22, 23)]
for lab, lo, hi in GROUPS:
    m = (g >= lo) & (g <= hi)
    print(f"{lab:<28} categories {lo:>2}-{hi:<2} cells {m.sum():>9,d}  share of classified area {100 * w[m].sum() / tot:6.2f} %")
print("values present:", {int(v): int(c) for v, c in zip(*np.unique(g, return_counts=True))})
for i in range(1, len(_SEDIMENT_TABLE) + 1):
    print(i, _SEDIMENT_TABLE[i - 1] if isinstance(_SEDIMENT_TABLE, (list, tuple)) else _SEDIMENT_TABLE.get(i))
