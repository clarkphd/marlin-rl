"""Draw the diagrams of the thesis with LaTeX.

The thesis reads the .tex files here directly. This script draws each of them as a
PDF of its own, and puts the .tex and the PDF where the thesis keeps them.

    python draw.py [name ...]
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get("MARLIN_THESIS_OUTPUT", HERE.parent / "output")).expanduser().resolve()

INTRODUCTION, PAPER = "figures/introduction", "figures/marlin/paper"
#: Diagram, and its folder in the thesis.
DIAGRAMS = {
    "overview": INTRODUCTION,
    "overview_acoustic": INTRODUCTION,
    "overview_environment": INTRODUCTION,
    "overview_traditional": INTRODUCTION,
    "overview_rl": INTRODUCTION,
    "overview_decision": INTRODUCTION,
    "noise_curves": INTRODUCTION,
    "rl_loop": INTRODUCTION,
    "deep_rl_training": INTRODUCTION,
    "policy_value_networks": INTRODUCTION,
    "overview_v2": PAPER,
    "marlin_observation_space_v2": f"{PAPER}/tikz",
    "fig_marlin_data_flow_thesis": "chapters",
    "step_flow": "figures/marlin",
}


def draw(name: str) -> str | None:
    """Draw one diagram. Returns the end of the LaTeX log when it fails."""
    target = OUTPUT / DIAGRAMS[name]
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        for file in HERE.glob("*.tex"):
            shutil.copy2(file, folder)
        page = f"\\input{{preamble}}\n\\begin{{document}}\n\\input{{{name}}}\n\\end{{document}}\n"
        (Path(folder) / "page.tex").write_text(page, encoding="utf-8")
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "page.tex"],
            cwd=folder,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        if result.returncode:
            return result.stdout[-800:]
        shutil.copy2(Path(folder) / "page.pdf", target / f"{name}.pdf")
    shutil.copy2(HERE / f"{name}.tex", target / f"{name}.tex")
    return None


def main() -> int:
    names = sys.argv[1:] or list(DIAGRAMS)
    unknown = [name for name in names if name not in DIAGRAMS]
    if unknown:
        print(f"unknown: {', '.join(unknown)}. The diagrams are {', '.join(DIAGRAMS)}.")
        return 2
    shared = OUTPUT / INTRODUCTION
    shared.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "overview_base.tex", shared)  # the overview diagrams are drawn with it
    with ThreadPoolExecutor(4) as pool:
        failures = dict(zip(names, pool.map(draw, names)))
    for name, log in failures.items():
        print(f"{name}: {'drawn' if log is None else 'FAILED' + chr(10) + log}")
    return 1 if any(failures.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
