# Tasks and learning interfaces

A task turns the world into observations, rewards and endings. Environments
translate a task to PettingZoo and Gymnasium.

### Requirement: PettingZoo parallel interface

**Status:** Built (`test_envs.py::test_example_scenarios_pass_the_pettingzoo_api_test`)

Every scenario SHALL be available as a PettingZoo parallel environment with
a global state for centralised critics.

#### Scenario: PettingZoo parallel interface

- **GIVEN** each example scenario
- **WHEN** the PettingZoo API test runs
- **THEN** it passes

### Requirement: Gymnasium interface for one agent

**Status:** Built (`test_envs.py::test_single_agent_environment_passes_the_gymnasium_checker`)

A scenario with one agent SHALL be available as a Gymnasium environment.

#### Scenario: Gymnasium interface for one agent

- **GIVEN** the thesis search scenario
- **WHEN** the Gymnasium checker runs
- **THEN** it passes

### Requirement: Search task

**Status:** Built (`test_envs.py::test_search_ends_on_arrival_with_the_arrival_bonus`)

The search task SHALL end in success when a searcher comes within the
arrival radius, with the thesis reward by default (-1 per step, +1 per
detecting step, +1000 on arrival) and the thesis observation (51 values).

#### Scenario: Search task

- **GIVEN** a vehicle steered at the source
- **WHEN** it comes within 3 km
- **THEN** the episode ends with the 1000 bonus

### Requirement: Localisation task

**Status:** Built (`test_envs.py::test_localisation_reward_is_the_fall_in_error`)

The localisation task SHALL reward the fall in each agent's localisation
error, SHALL end in success when every tracker is accurate and tight for a
number of steps, and SHALL give no reward for approaching the target.

#### Scenario: Localisation task

- **GIVEN** the two-vehicle scenario
- **WHEN** a step is taken
- **THEN** the reward term equals the fall in error over the scale

### Requirement: Composable observations and rewards

**Status:** Built, untested

Observation and reward SHALL be lists of named terms chosen in the scenario.

#### Scenario: Composable observations and rewards

- **GIVEN** a scenario listing four reward terms
- **WHEN** a step is taken
- **THEN** the info reports each term's value

### Requirement: Shared and individual rewards

**Status:** Built, untested

A task SHALL be able to give each agent its own reward or the team mean.

#### Scenario: Shared and individual rewards

- **GIVEN** shared reward
- **WHEN** a step is taken
- **THEN** both agents receive the same value

### Requirement: Thesis Chapter 6 observation

**Status:** Planned

The system SHALL provide the 146-value observation of Chapter 6 (seabed
section, sound speed estimate, action size).

#### Scenario: Thesis Chapter 6 observation

- **GIVEN** the Chapter 6 scenario
- **WHEN** it is reset
- **THEN** the observation has 146 values

### Requirement: Further tasks

**Status:** Planned

The system SHALL provide tracking, barrier, area coverage and evasion tasks.

#### Scenario: Further tasks

- **GIVEN** a barrier scenario
- **WHEN** a target crosses
- **THEN** the team is scored on detecting it
