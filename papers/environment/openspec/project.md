# Project Context

## Purpose

MARLIN3 is an open-source ocean-acoustic digital twin for passive-sonar
planning: reference-verified acoustic propagation coupled to real
oceanography (CMEMS), bathymetry (GEBCO), and seabed sediments (HFEVA5),
exposed as a Gymnasium reinforcement-learning environment with in-loop
detection-probability evaluation. It is the system described in the
system paper (IEEE Journal of Oceanic Engineering).

## Tech Stack

- Python ≥3.10, NumPy/SciPy, Pydantic v2 (strict config schema)
- Gymnasium ≥1.0 (env API), Stable-Baselines3 (PPO reference trainer)
- pyram (parabolic-equation solver); optional cupyram, uacpy adapter
- pytest (235+ tests), ruff, mypy

## Project Conventions

- **No magic numbers**: every physical/tuning constant lives in
  `src/marlin/constants.py` with value, unit, symbol, and a real
  citation; unverified provenance is flagged `needs_review` and audited
  in `PARAMETERS.md` (generated, test-enforced sync).
- **Registries over enums** for swappable models: propagation,
  detection, noise, reward functions/components, and baseline policies
  resolve by name through `marlin.registry`; plugins register via the
  `marlin3.plugins` entry-point group.
- **Strict configuration**: unknown config keys are hard errors
  (`extra="forbid"`); `$`/`_`-prefixed keys are documentation and are
  stripped by the loader. Configs double as experiment metadata.
- **Claim traceability**: every numerical claim in the paper maps to a
  test or script (`experiments/paper_a/README.md`).
- Array convention for transmission-loss grids: `(Nr, Nz)` —
  range-major, depth-minor. dB references: SL re 1 µPa @ 1 m,
  NL re 1 µPa²/Hz.

## Spec Conventions (this directory)

Specs follow the OpenSpec format: one capability per directory under
`openspec/specs/<capability>/spec.md`, requirements stated with SHALL,
each requirement carrying at least one `#### Scenario:` in
Given/When/Then form. Conformance is enforced mechanically by
`tests/spec/`:

- every requirement has ≥1 scenario (spec lint), and
- every requirement title appears in at least one test under
  `tests/spec/` (traceability), either asserted directly or delegated
  to a named canonical test elsewhere in the suite.

Changing behaviour means changing the spec and the conformance test in
the same commit.
