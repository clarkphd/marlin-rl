# Navigation

What a platform believes about its own position, and how that belief goes
wrong.

### Requirement: Dead reckoning with instrument error

**Status:** Built (`test_platforms.py::test_compass_bias_grows_position_error_with_distance`)

A navigator SHALL integrate compass heading and speed through the water,
with compass bias and random walk, speed scale error and noise, and a
pressure depth.

#### Scenario: Dead reckoning with instrument error

- **GIVEN** a 2 degree compass bias
- **WHEN** the vehicle travels five times as far
- **THEN** the position error is five times as large

### Requirement: Unmeasured current

**Status:** Built (`test_platforms.py::test_current_carries_a_vehicle_and_dead_reckoning_misses_it`)

Without a velocity reference over the ground the navigator SHALL not see
drift from the current.

#### Scenario: Unmeasured current

- **GIVEN** a 0.5 m/s cross current
- **WHEN** 600 s pass
- **THEN** the estimate is 300 m from the truth

### Requirement: Bottom lock and satellite fixes

**Status:** Built (`test_platforms.py::test_bottom_lock_removes_the_drift_error_and_gps_resets_it`)

Within range of the seabed a Doppler log SHALL measure velocity over the
ground; at the surface a satellite fix SHALL reset the estimate.

#### Scenario: Bottom lock and satellite fixes

- **GIVEN** a vehicle within bottom-lock range, and one that surfaces
- **WHEN** each runs in a current
- **THEN** the first has no drift error and the second's error falls below 15 m on surfacing

### Requirement: Reported uncertainty

**Status:** Built, untested

A navigator SHALL report its own uncertainty, which grows between fixes.

#### Scenario: Reported uncertainty

- **GIVEN** a vehicle submerged without bottom lock
- **WHEN** time passes
- **THEN** the reported uncertainty grows

### Requirement: Ranges between cooperating vehicles

**Status:** Built (`test_batched.py::test_ranging_lines_up_the_vehicles_charts_and_relative_error_ignores_shared_drift`), batched environment only

With `range_sigma_m` set on the acoustic network, every message that
arrives SHALL give the receiver the distance to the sender. Each vehicle
SHALL estimate, per teammate, the offset between that teammate's
dead-reckoned chart and its own, and move what the teammate reports onto
its own chart before use. A localisation task with `frame: "relative"`
SHALL score the target's position relative to the vehicle.

#### Scenario: Ranges between cooperating vehicles

- **GIVEN** four vehicles whose charts drift apart by hundreds of metres
- **WHEN** they exchange messages with ranging for 200 steps
- **THEN** each knows the offset to the others' charts to within 30 m

### Requirement: Fixes from beacons

**Status:** Planned

The system SHALL provide fixes from long-baseline or ultra-short-baseline
beacons.

#### Scenario: Fixes from beacons

- **GIVEN** a vehicle in range of a beacon
- **WHEN** it receives a fix
- **THEN** its error falls

### Requirement: Inertial navigation error model

**Status:** Planned

The system SHALL provide an inertial navigator with gyro and accelerometer
bias.

#### Scenario: Inertial navigation error model

- **GIVEN** an unaided inertial navigator
- **WHEN** an hour passes
- **THEN** error grows as the model predicts
