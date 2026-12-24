"""Thesis Figs 4.13 (paths of six strategies) and 4.14 (arrival curves, success bars).

Data: the environment paper's stored strategy comparison
(``atl3_strategies/strategies.json``, step ``strategies-ri``).  The paths are
re-rolled from the stored policies (seconds).

Thesis scheme: trained policy #d62728; oracle black dashed; reference strategies
neutral grey told apart by dash pattern; random action dark grey dash-dot;
straight-line transit dark solid; arrival radius a dashed dark circle.
"""
import json
import sys
from common import setup_release, publish, load_patched, TS, OUTPUT, STORED_OUTPUT

setup_release()
STORED = STORED_OUTPUT / "atl3_strategies" / "strategies.json"
(OUTPUT / "atl3_strategies").mkdir(parents=True, exist_ok=True)
data = json.loads(STORED.read_text())
assert all("success_boot95" in s for s in data["summaries"])
(OUTPUT / "atl3_strategies" / "strategies.json").write_text(STORED.read_text())
for s in data["summaries"]:
    print(f"  {s['label']:<40} success {s['success_rate']:.3f}  boot95 {s.get('success_boot95')}")

REF, D = TS.REFERENCE_COLOR, TS.REFERENCE_DASH
CURVES = f'''_CURVE_STYLE = {{
    "Oracle": dict(color="black", lw=1.8, ls="--"),
    "Policy (Range-independent)": dict(color=PATH_RED, lw=1.8),
    "Policy (Range-dependent)": dict(color="#ff7f0e", lw=1.6),
    "SNR-zeroed policy": dict(color=PATH_RED, lw=1.1, ls=(0, (4, 1.5))),
    "Random search": dict(color="{REF}", lw=1.3, ls={D["random_search"]!r}),
    "Random action": dict(color="{TS.RANDOM_WALK["color"]}", lw=1.2, ls="-."),
    "Straight-line transit": dict(color="{TS.INK}", lw=0.9, ls="-"),
    "Lawnmower": dict(color="{REF}", lw=1.3, ls={D["lawnmower"]!r}),
    "Spiral": dict(color="{REF}", lw=1.5, ls={D["spiral"]!r}),
    "Contact investigation": dict(color="{REF}", lw=1.3, ls={D["expanding_square"]!r}),
    "Gradient ascent": dict(color="{REF}", lw=1.0, ls="-"),
}}
_PATH_STYLE = {{
    "Policy (Range-independent)": dict(color=PATH_RED, lw=1.1),
    "Oracle": dict(color="black", lw=1.2, ls="--"),
}}
_UNUSED = {{'''
m = load_patched("experiments.paper_a.figures.atl3_strategies", [
    ("_CURVE_STYLE = {", CURVES, 1),
    # sizes for the thesis text block
    ("PANEL_H = 2.9\nA_W = 0.555 * TEXT_WIDTH_IN\nB_W = 0.435 * TEXT_WIDTH_IN",
     "PANEL_H = 3.30\nA_W = 3.36\nB_W = 2.48", 1),
    ("PATH_PLOT_IN = (PATH_ROW_IN - _PATH_LEFT_LABELLED - 4 * _PATH_LEFT - 5 * _PATH_RIGHT) / 5",
     "PATH_PLOT_IN = (TEXT_WIDTH_IN - 0.05 - _PATH_LEFT_LABELLED - 2 * _PATH_LEFT - 3 * _PATH_RIGHT) / 3", 1),
    ("    0.38,\n    0.07,\n    0.06,\n    0.35,\n    0.05,\n", "    0.50,\n    0.10,\n    0.06,\n    0.40,\n    0.05,\n", 1),
    # arrival panel: legend in two columns (oracle, policies and search patterns | the rest)
    ("_LEGEND_COLUMN = {0: 0, 1: 0, 2: 1, 3: 2}", "_LEGEND_COLUMN = {0: 0, 1: 0, 2: 1, 3: 0}", 1),
    ("    cols = [columns.get(i, []) for i in range(3)]", "    cols = [columns.get(i, []) for i in range(2)]", 1),
    ("        frameon=False,\n        ncol=3,\n        handlelength=1.5,", "        frameon=False,\n        ncol=2,\n        handlelength=2.6,", 1),
    ("    ax = fig.add_axes([0.125, 0.40, 0.845, 0.57])", "    ax = fig.add_axes([0.150, 0.505, 0.825, 0.475])", 1),
    # success panel: neutral bars for the reference strategies, two-line names
    ('color=[_BAR_COLOUR.get(r[0], COLORS["primary"]) for r in rows],', f'color=[_BAR_COLOUR.get(r[0], "{REF}") for r in rows],', 1),
    ('''_BAR_NAME = {
    "Contact investigation": "Expanding square\\nafter detection"
}''', '''_BAR_NAME = {
    "Contact investigation": "Expanding square\\nafter detection",
    "SNR-zeroed policy": "Trained, SNR\\nset to zero",
    "Random search": "Random search\\n(Koopman)",
}''', 1),
    ("    ax = fig.add_axes([0.3, 0.13, 0.67, 0.84])", "    ax = fig.add_axes([0.3, 0.125, 0.67, 0.855])", 1),
    ("    ax.set_position([left, 0.13, 0.97 - left, 0.84])", "    ax.set_position([left, 0.125, 0.965 - left, 0.855])", 1),
    ('pol = create_baseline(reg, env, seed=data["seed_base"], **params[reg])',
     'pol = create_baseline(reg, env, seed=(10 if reg == "random_search" else data["seed_base"]), **params[reg])', 1),
    # path panels: thesis colours, dashed dark arrival circle
    ('ax.plot(a[:, 0], a[:, 1], color=_PATH_COLOUR.get(name, COLORS["primary"]), lw=1.0, zorder=3)',
     f'ax.plot(a[:, 0], a[:, 1], zorder=3, **_PATH_STYLE.get(name, dict(color="{REF}", lw=1.2)))', 1),
    ('''            arrival_km,
            fill=False,
            edgecolor=COLORS["source"],
            linestyle="--",
            linewidth=0.8,
            zorder=5,
        )
    )
    ax.text(
        0.96,''', f'''            arrival_km,
            fill=False,
            edgecolor="{TS.INK}",
            linestyle="--",
            linewidth=0.9,
            zorder=5,
        )
    )
    ax.text(
        0.96,''', 1),
])
# "--panels-only" redraws the arrival and success panels without re-rolling the paths
only = "--panels-only" in sys.argv
m.main(["--panels-only"] if only else [])
publish(m.GROUP, (["arrival", "success"] if only else
                  ["path_trained_policy", "path_lawnmower", "path_spiral", "path_random_search",
                   "path_contact_investigation", "path_oracle", "arrival", "success"]))
