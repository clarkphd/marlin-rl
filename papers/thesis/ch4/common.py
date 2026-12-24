"""Shared set-up of the thesis Chapter 4 figures.

The figure code of the environment paper (``papers/environment``) runs unchanged;
this module sends its output to the thesis output folder and swaps the paper's
sizes and fonts for the thesis convention (``thesis_style.py``).

Stored results are read from MARLIN_PAPER_A_OUTPUT (default: the environment
paper's own output folder) and the training runs from MARLIN_PAPER_A_RESULTS.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True          # no __pycache__ in the code repositories

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import thesis_style as TS  # noqa: E402

WORK = TS.OUTPUT / "ch4_work"
OUTPUT = WORK / "output"                 # stands in for experiments/paper_a/output
THESIS_FIG = TS.FIG_ROOT / "marlin" / "thesis"
THESIS_FIG.mkdir(parents=True, exist_ok=True)
RELEASE = TS.PAPERS / "environment"
#: Stored results, read only. Read here, before setup_release() redirects the variable.
STORED_OUTPUT = Path(os.environ.get("MARLIN_PAPER_A_OUTPUT",
                                    RELEASE / "experiments" / "paper_a" / "output")).expanduser()

TEXT_W = TS.TEXT_WIDTH_IN                # 5.906 in
COL_W = TS.panel_width(2)                # 2.913 in
PAPER_TEXT_W = 516.0 / 72.27


def _thesis_fonts(fig):
    """The thesis lettering: 9 pt text, 8 pt tick labels and legends."""
    import matplotlib as mpl
    fig.canvas.draw()
    ticks = set()
    for ax in fig.get_axes():
        for axis in [ax.xaxis, ax.yaxis] + ([ax.zaxis] if hasattr(ax, "zaxis") else []):
            for t in axis.get_ticklabels(which="both"):
                ticks.add(id(t))
            ticks.add(id(axis.get_offset_text()))
    small = set()
    for ax in fig.get_axes():
        leg = ax.get_legend()
        if leg is not None:
            small.update(id(t) for t in leg.get_texts())
    for leg in fig.legends:
        small.update(id(t) for t in leg.get_texts())
    keep = getattr(fig, "_thesis_keep_fonts", False)
    for text in fig.findobj(match=mpl.text.Text):
        if id(text) in ticks or id(text) in small or getattr(text, "_thesis_small", False):
            text.set_fontsize(TS.TICK_PT)
        elif not keep or text.get_fontsize() < TS.MIN_PT:
            text.set_fontsize(getattr(fig, "_thesis_font_pt", TS.FONT_PT))
    for ax in fig.get_axes():
        ax.tick_params(labelsize=TS.TICK_PT)
    fig.canvas.draw()


def _apply_style_factory(original):
    def apply_style():
        import matplotlib as mpl
        original()
        mpl.rcParams.update(TS.RC)
        mpl.rcParams.update({"figure.dpi": 400, "savefig.dpi": 400})
    return apply_style


def setup_release():
    """Import experiments.paper_a.style with thesis sizes."""
    os.environ["MARLIN_PAPER_A_OUTPUT"] = str(OUTPUT)
    os.environ.pop("MARLIN_PAPER_A_PAPER_DIR", None)       # never copy to a manuscript
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(RELEASE / "src"))
    sys.path.insert(0, str(RELEASE))
    import matplotlib
    matplotlib.use("Agg")
    from experiments.paper_a import paths, style
    assert paths.OUTPUT == OUTPUT and paths.PAPER_FIGURES is None
    assert style.FIGURE_DIR == OUTPUT and style.PAPER_FIGURE_DIR is None
    style.TEXT_WIDTH_IN = TEXT_W
    style.COLUMN_WIDTH_IN = COL_W
    style.SLOT_THIRD = TS.panel_width(3)
    style.SLOT_QUAD = COL_W
    style.MIN_PRINT_FONT_SIZE = TS.FONT_PT
    style.enforce_publication_fonts = _thesis_fonts
    style.apply_style = _apply_style_factory(style.apply_style)
    return style


def load_patched(name: str, replacements=(), path: Path | None = None):
    """Import module ``name`` (or the script at ``path``) after text replacements.

    Each replacement is (old, new) or (old, new, count); ``old`` must occur in
    the source, so a change in the upstream code is noticed and not ignored.
    The module keeps its own ``__file__``, so the paths it derives from its
    location still point at the original data.
    """
    if path is None:
        spec = importlib.util.find_spec(name)
    else:
        spec = importlib.util.spec_from_file_location(name, path)
    src = Path(spec.origin).read_text()
    for rep in replacements:
        old, new = rep[0], rep[1]
        n = src.count(old)
        if n == 0:
            raise RuntimeError(f"{name}: text to replace not found:\n{old}")
        if len(rep) > 2 and n != rep[2]:
            raise RuntimeError(f"{name}: expected {rep[2]} occurrences, found {n}:\n{old}")
        src = src.replace(old, new)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    exec(compile(src, spec.origin, "exec"), mod.__dict__)
    return mod


def stage(*relative):
    """Copy stored results (data files, read only) from the code repository's
    output directory into the work directory, where the figure code looks."""
    for rel in relative:
        src, dst = STORED_OUTPUT / rel, OUTPUT / rel
        if not src.exists():
            raise FileNotFoundError(src)
        if src.is_file() and dst.exists():
            old, new = dst.stat(), src.stat()
            if (old.st_size, old.st_mtime) == (new.st_size, new.st_mtime):
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("*.pdf", "*.png", "*.log"))
        else:
            shutil.copy2(src, dst)


def publish(group: str, names, dest_group: str | None = None, dest_root: Path | None = None):
    """Copy finished panels from the work directory into figures/marlin/thesis."""
    root = THESIS_FIG if dest_root is None else dest_root
    out = root / (group if dest_group is None else dest_group)
    out.mkdir(parents=True, exist_ok=True)
    src_dir = OUTPUT / group if group else OUTPUT
    for n in names:
        shutil.copy2(src_dir / f"{n}.pdf", out / f"{n}.pdf")
        print(f"  thesis <- {out / n}.pdf")
