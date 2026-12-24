# Contributing to MARLIN

Thanks for considering a contribution. MARLIN aims to be a dependable
bridge between underwater acoustics and reinforcement learning, so the
bar is: every behaviour specified, every constant sourced, every claim
tested.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[rl,dev]"
```

## Before you open a PR

```bash
ruff format src tests examples experiments  # format: CI checks the result
ruff check src tests examples experiments   # lint: CI enforces a clean run
mypy src                                    # type check: CI enforces a clean run
pytest -q -m "not slow"                     # unit, option, command-line and specification tests
pytest -q                                   # the same plus the training and curriculum tests
```

`pre-commit install` runs the same checks before each commit
(`.pre-commit-config.yaml`).

Type checking is strict (every function annotated, no untyped returns), but
the modules listed under `ignore_errors` in `pyproject.toml` are exempt
until they are cleaned up. New modules are checked. If you clean up an
exempt module, take it off the list in the same change; never add one.

## Project conventions

**Specifications are normative.** The behavioural contract lives in
`openspec/specs/<capability>/spec.md` (entities, propagation-loss,
reinforcement-learning, policy-assessment, curriculum-training). The
conformance suite in `tests/spec/` enforces requirement↔test
traceability in both directions (`test_spec_traceability.py`), so a new
behaviour needs both a spec requirement (with a Given/When/Then
scenario) and a conformance test — the suite fails otherwise.

**No magic numbers.** Physical and tuning constants are declared once in
`src/marlin/constants.py` with value, unit, symbol, and literature
source. `PARAMETERS.md` is auto-generated from it (`python -m
marlin.constants`) and a test keeps the two in sync. If a value's
provenance is not traceable to a primary source, flag it with
`needs_review=True` rather than citing loosely.

**Every option is demonstrated and tested.** `examples/options_tour.py`
holds one configuration fragment per option value, and
`tests/test_options.py` builds, checks and steps each of them; a new option
value without a case there fails the suite. An option the code cannot
honour is refused when the configuration is validated, never replaced by a
default. `tests/test_docs.py` checks that the commands, paths and
configuration blocks in the documentation exist and validate.

**Extend through registries, not core edits.** New propagation,
detection, or noise models, reward components, and baseline policies
register by name (`@REGISTRY.register("name")` in
`src/marlin/registry.py` conventions) or ship in a separate package via
the `marlin3.plugins` entry-point group. Config selects them by string;
the strict schema rejects unknown keys.

**Reproducibility is tested.** Seeded determinism — including stochastic
sensor, noise, and source-motion draws — is a spec requirement with a
conformance test, not a convention. Don't introduce RNGs outside the
environment's seeded generator.

## Housekeeping

- Add a `CHANGELOG.md` entry for user-visible changes.
- Model checkpoints (`*.zip`) and cached fields (`*.npz`) are never
  committed; they are published out-of-band with SHA-256 manifests
  (see `experiments/paper_a/`).
- Performance claims in README/docs/paper must match the measured
  numbers in `experiments/paper_a/output/benchmark_cache.json`
  (regenerate with `python -m experiments.paper_a run
  fig-performance-benchmarks`, which stores the hardware it ran on under
  the `hardware` key).
