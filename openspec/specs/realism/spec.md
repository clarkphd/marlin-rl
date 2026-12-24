# Realism of what agents know

## Purpose

Keep policies from training on information a vehicle at sea could not
have, and make the knowledge a scenario assumes visible.

## Requirements

### Requirement: Privileged information is warned about

**Status:** Built (`test_realism.py::test_privileged_observations_and_parts_warn`)

Building a scenario SHALL raise `PrivilegedInformationWarning` for each
part that gives a policy information no vehicle could have: a
signal-to-noise ratio at a step without a detection, teammates' positions
without a message, perfect navigation under water, and a network on which
every message arrives. `marlin check` SHALL list them. The scenarios
shipped for localisation SHALL hold none.

#### Scenario: Privileged information is warned about

- **GIVEN** a scenario whose observation has `snr` with `detections_only` false
- **WHEN** it is built
- **THEN** a warning names the term and the reason

### Requirement: Assumed knowledge is listed

**Status:** Built (`test_realism.py::test_assumed_knowledge_is_listed`)

`marlin check` SHALL list knowledge an estimator is given that a vehicle
would hold only roughly: the exact source level, the exact source depth,
the true ocean and propagation model, a source at rest.

#### Scenario: Assumed knowledge is listed

- **GIVEN** a tracker with model `world`
- **WHEN** the scenario is checked
- **THEN** the list says it predicts with the true ocean

### Requirement: Detection before measurement

**Status:** Built (`test_realism.py::test_no_ratio_reaches_the_policy_without_a_detection`)

By default the `snr`, `history` and `reports` observation terms SHALL give
the lowest value of their range at steps without a detection.

#### Scenario: Detection before measurement

- **GIVEN** a sonar reading below the detection threshold
- **WHEN** the observation is built
- **THEN** the signal-to-noise entry is zero
