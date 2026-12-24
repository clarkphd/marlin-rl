"""Thesis Fig. 4.7 (also shown in Chapter 6): action set."""
from common import TS, load_patched, publish, setup_release

setup_release()
m = load_patched("experiments.paper_a.figures.action_space", [
    ("figsize=(1.67, 1.45)", "figsize=(2.17, 1.885)", 1),
    ("figsize=(1.75, 1.45)", "figsize=(2.55, 1.885)", 1),
    # room for the 9 pt label
    ("ax_side.set_xlim(-1.45, 3.05)", "ax_side.set_xlim(-1.45, 2.75)", 1),
    ("ax_side.set_ylim(-1.25, 1.25)", "ax_side.set_ylim(-1.5525, 1.5525)", 1),
])
m.main([])
publish(m.GROUP, ["dof_heading", "dof_vertical"])
publish(m.GROUP, ["dof_heading", "dof_vertical"], dest_group="marlin", dest_root=TS.FIG_ROOT / "curriculum" / "thesis")
