# World simulation

One step of physics for every platform: move, navigate, sense, receive,
estimate, report. The world holds no task or learning logic.

### Requirement: Any number of platforms share one world

**Status:** Built (`test_envs.py::test_example_scenarios_pass_the_pettingzoo_api_test`)

The world SHALL hold any number of platforms, each of which may radiate,
sense, move, communicate and estimate, with no platform given a special role
by the physics.

#### Scenario: Any number of platforms share one world

- **GIVEN** a scenario with a source, two propelled vehicles and a glider
- **WHEN** the world is stepped
- **THEN** every platform is advanced and every sensor is read in the same step

### Requirement: Truth and belief are separate

**Status:** Built (`test_platforms.py::test_current_carries_a_vehicle_and_dead_reckoning_misses_it`)

Each platform SHALL have a true state and a navigation estimate.
Observations and messages SHALL use the estimate; rewards and diagnostics
MAY use the truth.

#### Scenario: Truth and belief are separate

- **GIVEN** a vehicle in a 0.5 m/s current it cannot measure
- **WHEN** it travels for ten minutes
- **THEN** its true position has moved 300 m with the current and its estimate has not

### Requirement: Episodes are reproducible

**Status:** Built (`test_envs.py::test_same_seed_gives_the_same_episode`)

Every stochastic part SHALL draw from its own named random stream derived
from the episode seed, so that the same seed gives the same episode and
adding a part does not change the numbers other parts draw.

#### Scenario: Episodes are reproducible

- **GIVEN** two environments built from one scenario
- **WHEN** both are reset with seed 7 and given the same actions
- **THEN** their observations are identical at every step

### Requirement: Platforms stay in the domain and in their medium

**Status:** Built (`test_platforms.py::test_vehicle_cannot_leave_the_water_column`)

The world SHALL keep underwater platforms between the surface and the
seabed, surface platforms on the surface and aircraft above it, and MAY
confine platforms to the horizontal domain.

#### Scenario: Platforms stay in the domain and in their medium

- **GIVEN** an underwater vehicle commanded straight down
- **WHEN** it reaches the seabed
- **THEN** its depth equals the water depth and does not exceed it

### Requirement: Time-varying ocean during an episode

**Status:** Planned

The world SHALL allow the ocean, currents, wind and noise to vary with
simulated time within an episode.

#### Scenario: Time-varying ocean during an episode

- **GIVEN** a tidal current of period 12.42 h
- **WHEN** an episode runs for 6.21 h
- **THEN** the current has reversed

### Requirement: Draws between episodes

**Status:** Built (`test_batched.py::test_start_depth_and_source_level_are_drawn_each_episode`)

Each episode SHALL draw afresh every platform's horizontal position and,
where the scenario gives a range, its start depth (`depth_m` as a
`[shallowest, deepest]` pair) and the level of each tone
(`level_spread_db`). Both environments SHALL make the same kinds of draw.

#### Scenario: Draws between episodes

- **GIVEN** a source with `depth_m` of `[50, 400]` and a level spread of 3 dB
- **WHEN** episodes are reset
- **THEN** each has a source depth within the range and a level within 3 dB, and they differ
