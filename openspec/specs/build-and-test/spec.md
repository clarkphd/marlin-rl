# Build, test and release

What the pipeline checks on every push and pull request.

### Requirement: Formatting and lint

**Status:** Built (CI job `lint`)

The pipeline SHALL fail unless the code passes black and ruff.

#### Scenario: Formatting and lint

- **GIVEN** a badly formatted file
- **WHEN** the pipeline runs
- **THEN** the lint job fails

### Requirement: Types

**Status:** Built (CI job `lint`)

The pipeline SHALL fail unless strict mypy passes on the package.

#### Scenario: Types

- **GIVEN** a function without annotations
- **WHEN** the pipeline runs
- **THEN** the lint job fails

### Requirement: Licences

**Status:** Built (CI job `licences`)

The pipeline SHALL fail if any installed dependency has a strong copyleft or
unknown licence.

#### Scenario: Licences

- **GIVEN** a dependency under the GPL
- **WHEN** the pipeline runs
- **THEN** the licences job fails naming it

### Requirement: Tests on every supported Python

**Status:** Built (CI job `test`)

The tests and every example scenario SHALL run on Python 3.10 to 3.13 on
Linux and on macOS.

#### Scenario: Tests on every supported Python

- **GIVEN** a push
- **WHEN** the pipeline runs
- **THEN** each matrix entry runs the tests and `marlin check` on each scenario

### Requirement: The package builds and installs

**Status:** Built (CI job `build`)

The pipeline SHALL build a wheel, install it into a clean environment and
run it.

#### Scenario: The package builds and installs

- **GIVEN** a push
- **WHEN** the build job runs
- **THEN** `marlin parts` works from the wheel

### Requirement: Releases

**Status:** Planned

A tagged commit SHALL publish the package and its documentation.

#### Scenario: Releases

- **GIVEN** a version tag
- **WHEN** the release workflow runs
- **THEN** the package is published
