# Policy assessment

Protocols and statistics for comparing policies, as in the thesis.

### Requirement: Baseline search strategies

**Status:** Planned

The system SHALL provide lawnmower, spiral, random and gradient-following
baselines as policies.

#### Scenario: Baseline search strategies

- **GIVEN** the search scenario
- **WHEN** the lawnmower baseline runs
- **THEN** it covers the domain in parallel tracks

### Requirement: Held-out benchmark

**Status:** Planned

The system SHALL evaluate policies on fixed held-out episodes with paired
seeds across policies.

#### Scenario: Held-out benchmark

- **GIVEN** two policies
- **WHEN** the benchmark runs
- **THEN** both see the same episodes

### Requirement: Statistics

**Status:** Planned

The system SHALL report success rate, time to success and their confidence
intervals, with the tests used in the thesis.

#### Scenario: Statistics

- **GIVEN** benchmark results
- **WHEN** the report is built
- **THEN** each rate has an interval
