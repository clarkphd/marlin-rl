# Baselines and evaluation

## Purpose

Hand-written policies to compare trained policies against, and one way of
comparing any policies over the same episodes.

## Requirements

### Requirement: Baseline policies for localisation

**Status:** Built (`test_baselines.py::test_lookahead_baselines_beat_random_actions`)

The system SHALL provide, for localisation scenarios the batched
environment runs: random headings; steering at the mean of the belief;
infotaxis (Vergassola et al. 2007); and space-aware infotaxis (Loisy and
Eloy 2022, Eq. 24), adapted to a particle belief and to readings that are
a detection with a signal-to-noise ratio or no detection. Each agent SHALL
decide from its own tracker and estimated position only.

#### Scenario: Baseline policies for localisation

- **GIVEN** the two-vehicle spherical scenario
- **WHEN** steering at the belief and space-aware infotaxis are evaluated
- **THEN** both succeed more often and sooner than random headings

### Requirement: Infotaxis that keeps the task's distance

**Status:** Built (`test_baselines.py::test_infotaxis_with_the_distance_rule_does_not_move_too_close`)

Where a task takes points off for coming closer to the source than a set
distance (`standoff`), the system SHALL provide space-aware infotaxis that
leaves out each heading whose next position is too close with more than a
set chance under the agent's own belief. A trained policy is taught that
rule, so a comparison with plain infotaxis alone is not like for like.

#### Scenario: Infotaxis that keeps the task's distance

- **GIVEN** a belief gathered just outside the standoff distance
- **WHEN** both forms of space-aware infotaxis choose a heading
- **THEN** only the plain form may move inside that distance

### Requirement: Evaluation over the same episodes

**Status:** Built (`test_baselines.py::test_evaluation_keeps_traces_when_asked`)

`marlin evaluate` SHALL run each named baseline or saved policy over the
same targets and starting positions, one episode per environment copy, and
report success rate, steps, steps when successful, localisation error and
return with standard errors. It SHALL keep tracks for a chosen number of
episodes.

#### Scenario: Evaluation over the same episodes

- **GIVEN** two policies and one seed
- **WHEN** both are evaluated
- **THEN** both meet the same episodes and the results are comparable

### Requirement: Hand-over from a search policy to a rule

**Status:** Built (`test_baselines.py::test_hand_over_switches_each_agent_on_its_own_belief`)

The system SHALL provide a policy that follows a search policy until an
agent's belief is tighter than a set spread and a fixing policy
(steering at the belief by default) from then on, each agent switching
on its own belief. `marlin evaluate` SHALL accept it as
`hand_over:<policy file>[:<spread in metres>]`.

#### Scenario: Hand-over from a search policy to a rule

- **GIVEN** a search policy and a spread
- **WHEN** some agents' beliefs are tighter than the spread and others' are not
- **THEN** the first take the fixing policy's actions and the others the search policy's

### Requirement: Baselines on the scalar environment

**Status:** Planned

The baselines SHALL also run on the scalar environments, for scenarios the
batched environment does not cover.

#### Scenario: Baselines on the scalar environment

- **GIVEN** the Celtic Sea scenario
- **WHEN** space-aware infotaxis is evaluated
- **THEN** it runs through the PettingZoo interface

### Requirement: Search and fix

**Status:** Built (`test_baselines.py::test_phases_split_an_episode_at_the_first_detection`)

`marlin.plot.phases` SHALL split each traced episode at the first
detection by any agent, and `plot_phases` SHALL draw the error against
time from that detection, the time to the first detection and the time
from it to the end, for several evaluations side by side.

#### Scenario: Search and fix

- **GIVEN** a traced episode whose first detection is at step 3
- **WHEN** it is split
- **THEN** the first-detection step is 3 and the final error is the last error
