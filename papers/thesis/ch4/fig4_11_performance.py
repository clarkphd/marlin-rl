"""Thesis Fig. 4.11: performance benchmarks (2 x 2), redrawn from the stored timings.

Layout changes for the 2.91 in thesis panel (no number changes): model names on
two upright lines (not rotated 50 degrees), legends of (b) and (c) moved to the
empty upper-left corner inside the axes, x label of (a) on two lines.
"""
from common import setup_release, publish, stage, load_patched
stage("benchmark_cache.json", "performance_benchmarks/geometry_scaling.npz")
setup_release()
NAME = "experiments.paper_a.figures.performance_benchmarks"
UPRIGHT = ('ax.set_yticklabels(labels, rotation=50, ha="right", va="center", rotation_mode="anchor")',
           'ax.set_yticklabels([s.replace(" model", "\\nmodel", 1) for s in labels], ha="right", va="center", linespacing=0.95)', 2)
m = load_patched(NAME, [
    UPRIGHT,
    ('ax.set_xlabel("Step time relative to the range-independent model")',
     'ax.set_xlabel("Step time relative to the\\nrange-independent model")', 1),
    # (b) build time: legend inside, upper left (empty), one column
    ('''        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,''', '''        loc="upper left",
        ncol=1,
        frameon=False,''', 1),
    # (c) solution time: legend in the empty upper-left corner
    ('''        fontsize=6.5,
        loc="lower right",
        frameon=True,''', '''        fontsize=6.5,
        loc="upper left",
        frameon=True,''', 1),
    # ---- in line with Paper A Fig. 10 ----
    # one colour per propagation model in (a) and (d), as in the paper
    ('    "pyram_full": {"label": "Range-dependent model", "steps": 25, "warmup": 2},\n}\n',
     '    "pyram_full": {"label": "Range-dependent model", "steps": 25, "warmup": 2},\n}\n'
     'MODEL_COLOURS = {"spherical": "0.35", "pyram_cached": COLORS["warning"], "pyram_full": COLORS["primary"]}\n', 1),
    ('''    labels, rel, lo, hi = [], [], [], []

    def add(label: str, s: dict, factor: float = 1.0) -> None:
        labels.append(label)''', '''    labels, rel, lo, hi, cols = [], [], [], [], []

    def add(label: str, s: dict, factor: float = 1.0, mode: str = "pyram_full") -> None:
        labels.append(label)
        cols.append(MODEL_COLOURS[mode])''', 1),
    ('        add(f"{lb}, {f_hz:.0f} Hz" if mode == "pyram_full" else lb, mt[mode]["fps"])',
     '        add(f"{lb}, {f_hz:.0f} Hz" if mode == "pyram_full" else lb, mt[mode]["fps"], mode=mode)', 1),
    ('''        height=0.6,
        color=COLORS["primary"],''', '''        height=0.6,
        color=cols,''', 1),
    # (d): model colours, after-build bars lighter, neutral legend in words, values on both bars
    ('    labels = [MODES[m]["label"] for m in MODES if m in pr]  # names as in the paper',
     '    labels = [MODES[m]["label"] for m in MODES if m in pr]  # names as in the paper\n'
     '    cols = [MODEL_COLOURS[m] for m in MODES if m in pr]', 1),
    ('''    ax.barh(y + w / 2, create, w, label="Build", color=COLORS["primary"], alpha=0.55)
    ax.barh(y - w / 2, stepped, w, label="Step", color=COLORS["primary"])''',
     '''    ax.barh(y + w / 2, create, w, color=cols, alpha=0.45)
    ax.barh(y - w / 2, stepped, w, color=cols)
    from matplotlib.patches import Patch

    leg_h = [Patch(color="0.35", alpha=0.45), Patch(color="0.35")]''', 1),
    ('    for yi, v in zip(y - w / 2, stepped, strict=True):',
     '    for yi, v in list(zip(y + w / 2, create, strict=True)) + list(zip(y - w / 2, stepped, strict=True)):', 1),
    ('    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)',
     # above the axes in one column: two columns overrun the 2.91 in thesis panel
     '    ax.legend(leg_h, ["After build", "After 1000 steps"], fontsize=7, loc="lower left",\n'
     '              bbox_to_anchor=(0, 1.01), ncol=1, frameon=False, handlelength=1.2)', 1),
])
m.main(["--skip-new"])
publish(m.GROUP, ["mode_throughput", "reset_cost", "geometry_scaling", "process_rss"])
