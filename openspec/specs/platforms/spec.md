# Platforms and vehicle dynamics

Underwater vehicles, gliders, surface craft, buoys and aircraft, with
dynamics separate from the action set.

### Requirement: Kinematic vehicle

**Status:** Built (`test_platforms.py::test_kinematic_vehicle_turns_at_a_bounded_rate`)

A propelled vehicle SHALL turn, pitch and accelerate at bounded rates and
capture a commanded depth.

#### Scenario: Kinematic vehicle

- **GIVEN** a turn-rate limit of 1 degree per second
- **WHEN** a 90 degree turn is commanded for 30 s
- **THEN** the heading has changed by 30 degrees

### Requirement: Glider

**Status:** Built (`test_platforms.py::test_glider_saws_between_its_depth_limits`)

A glider SHALL move by diving and climbing between depth limits at a fixed
glide angle.

#### Scenario: Glider

- **GIVEN** limits of 10 and 200 m
- **WHEN** it runs for two hours
- **THEN** its depth saws between the limits

### Requirement: Drift from current and wind

**Status:** Built (`test_platforms.py::test_surface_drifter_feels_wind_and_aircraft_feels_shear`)

Underwater platforms SHALL be carried by the current, surface platforms by
current and wind leeway, and aircraft by the wind at their height.

#### Scenario: Drift from current and wind

- **GIVEN** a buoy with 3 % leeway in 10 m/s wind
- **WHEN** 100 s pass
- **THEN** it has drifted 30 m

### Requirement: The thesis step

**Status:** Built (`test_marlin3_parity.py::test_search_with_spherical_spreading_matches_marlin3`)

The system SHALL provide the instantaneous heading-and-pitch step of the
thesis with its 112 actions, in the same order.

#### Scenario: The thesis step

- **GIVEN** a recorded MARLIN3 episode
- **WHEN** the same actions are replayed
- **THEN** positions agree to 1e-6 m

### Requirement: Action sets

**Status:** Built, untested

The system SHALL provide discrete heading, heading-and-dive and turn action
sets and a continuous set-point action.

#### Scenario: Action sets

- **GIVEN** a vehicle with the continuous action set
- **WHEN** an action is given
- **THEN** heading, depth and speed set-points are commanded

### Requirement: Scripted behaviour

**Status:** Built, untested

Platforms that are not agents SHALL be able to hold position, transit or
follow waypoints.

#### Scenario: Scripted behaviour

- **GIVEN** a source with waypoints
- **WHEN** the episode runs
- **THEN** it visits them in order

### Requirement: Placement

**Status:** Built (`test_platforms.py::test_random_placement_respects_separation_and_depth_rule`)

Platforms SHALL be placed at fixed or random positions with a margin, a
minimum separation from named platforms and a shallow-water depth rule.

#### Scenario: Placement

- **GIVEN** a 9 km minimum separation
- **WHEN** twenty episodes are reset
- **THEN** the separation holds in each

### Requirement: Endurance

**Status:** Built (`test_envs.py::test_battery_exhaustion_ends_the_search`)

A platform with a finite endurance SHALL stop when it is spent.

#### Scenario: Endurance

- **GIVEN** a one-hour endurance and 500 s steps
- **WHEN** the vehicle runs
- **THEN** it is exhausted at step 8

### Requirement: Surface ship and aircraft manoeuvring models

**Status:** Planned

The system SHALL provide manoeuvring models specific to surface ships and to
fixed- and rotary-wing aircraft.

#### Scenario: Surface ship and aircraft manoeuvring models

- **GIVEN** a ship at speed
- **WHEN** full rudder is applied
- **THEN** it follows a turning circle of the set diameter

### Requirement: Energy use that depends on speed and depth change

**Status:** Planned

Endurance SHALL be able to fall with propulsion and buoyancy work rather
than with time alone.

#### Scenario: Energy use that depends on speed and depth change

- **GIVEN** a vehicle at two speeds
- **WHEN** each runs for an hour
- **THEN** the faster one has used more energy
