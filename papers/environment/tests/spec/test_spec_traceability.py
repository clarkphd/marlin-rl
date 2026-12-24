"""Meta-tests enforcing the OpenSpec ↔ test loop.

Two mechanical guarantees:

1. **Spec lint** — every ``### Requirement:`` in
   ``openspec/specs/*/spec.md`` uses normative SHALL language and
   carries at least one ``#### Scenario:`` block.
2. **Traceability** — every requirement title appears verbatim in at
   least one conformance test under ``tests/spec/`` (as a class/test
   docstring), so a requirement cannot be added or renamed without its
   conformance test moving with it, and vice versa.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SPECS_DIR = REPO / "openspec" / "specs"
SPEC_TESTS_DIR = Path(__file__).resolve().parent

EXPECTED_CAPABILITIES = {
    "entities",
    "propagation-loss",
    "reinforcement-learning",
    "policy-assessment",
    "curriculum-training",
}


def _spec_files() -> list[Path]:
    return sorted(SPECS_DIR.glob("*/spec.md"))


def _requirements(spec_text: str) -> list[tuple[str, str]]:
    """Return (title, block_text) for every requirement in a spec."""
    blocks = re.split(r"^### Requirement: ", spec_text, flags=re.M)[1:]
    out = []
    for block in blocks:
        title, _, body = block.partition("\n")
        out.append((title.strip(), body))
    return out


def test_expected_capabilities_present():
    found = {p.parent.name for p in _spec_files()}
    assert found >= EXPECTED_CAPABILITIES, (
        f"missing capability specs: {EXPECTED_CAPABILITIES - found}"
    )


@pytest.mark.parametrize("spec_path", _spec_files(), ids=lambda p: p.parent.name)
def test_every_requirement_is_normative_with_scenarios(spec_path: Path):
    text = spec_path.read_text()
    requirements = _requirements(text)
    assert requirements, f"{spec_path} declares no requirements"
    for title, body in requirements:
        assert "SHALL" in body, f"{spec_path.parent.name} / {title}: no SHALL"
        assert "#### Scenario:" in body, f"{spec_path.parent.name} / {title}: no scenario"


def test_every_requirement_is_traced_to_a_conformance_test():
    corpus = "\n".join(
        p.read_text() for p in SPEC_TESTS_DIR.glob("test_*.py") if p.name != Path(__file__).name
    )
    untraced = []
    for spec_path in _spec_files():
        for title, _ in _requirements(spec_path.read_text()):
            if f"Requirement: {title}" not in corpus:
                untraced.append(f"{spec_path.parent.name} / {title}")
    assert not untraced, (
        "requirements without a conformance test in tests/spec/:\n  " + "\n  ".join(untraced)
    )
