# Scenario configuration and parts registry

A scenario is one JSON file. Every swappable part is named by type and built
from a registry, so a scenario can change a model without code.

### Requirement: Parts are built by name

**Status:** Built (`test_envs.py::test_unknown_keys_and_parts_are_refused`)

Each kind of part (ocean, current, wind, layer, propagation model, noise,
detector, dynamics, action set, navigator, behaviour, placement, sensor,
network, estimator, task, observation term, reward term) SHALL have a
registry; a specification `{"type": name, ...}` SHALL build the part, and an
unknown name SHALL be refused with the list of known names.

#### Scenario: Parts are built by name

- **GIVEN** a scenario naming the propagation model `bellhop`
- **WHEN** it is loaded
- **THEN** loading fails and the message lists the available models

### Requirement: Unknown keys are refused

**Status:** Built (`test_envs.py::test_unknown_keys_and_parts_are_refused`)

Scenario files SHALL be validated against a strict schema; a misspelt key
SHALL fail rather than be ignored. Keys beginning with an underscore are
comments.

#### Scenario: Unknown keys are refused

- **GIVEN** a scenario with the key `oceann`
- **WHEN** it is loaded
- **THEN** loading fails naming the key

### Requirement: Third-party parts register as plugins

**Status:** Built, untested

Packages outside MARLIN SHALL be able to add parts through the
`marlin.plugins` entry-point group without changing MARLIN.

#### Scenario: Third-party parts register as plugins

- **GIVEN** an installed package that registers a propagation model
- **WHEN** `marlin parts` is run
- **THEN** the model is listed

### Requirement: Scenarios can be checked from the command line

**Status:** Built, untested

`marlin check SCENARIO` SHALL build a scenario, step it with random actions
and report agents, observation sizes and propagation solves.

#### Scenario: Scenarios can be checked from the command line

- **GIVEN** an example scenario
- **WHEN** `marlin check` is run on it
- **THEN** it exits 0 and prints a summary
