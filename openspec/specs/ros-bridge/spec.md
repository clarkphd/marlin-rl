# External platforms (ROS 2)

Planned. An optional package that lets vehicles simulated or run elsewhere
take part in a MARLIN world.

### Requirement: External platform state

**Status:** Planned

A platform SHALL be able to take its true state from a ROS 2 topic instead
of MARLIN's dynamics.

#### Scenario: External platform state

- **GIVEN** a vehicle simulated in another tool
- **WHEN** it publishes its pose
- **THEN** the MARLIN platform follows it

### Requirement: Sensor output

**Status:** Planned

MARLIN sensor readings and messages SHALL be published as ROS 2 topics.

#### Scenario: Sensor output

- **GIVEN** an external autonomy stack
- **WHEN** the world steps
- **THEN** it receives sonar readings

### Requirement: Time

**Status:** Planned

The bridge SHALL run in simulated time, stepped or real-time.

#### Scenario: Time

- **GIVEN** stepped mode
- **WHEN** the external node is slow
- **THEN** the world waits
