# Magnetics

Planned. Magnetic simulation on the same world, platforms, sensors and
layers.

### Requirement: Background field

**Status:** Planned

The system SHALL provide the Earth's field from a reference model and
crustal anomaly layers.

#### Scenario: Background field

- **GIVEN** a site and date
- **WHEN** the field is sampled
- **THEN** it matches the reference model

### Requirement: Dipole targets

**Status:** Planned

A platform's magnetic moment SHALL give a dipole anomaly at a sensor.

#### Scenario: Dipole targets

- **GIVEN** a platform with a known moment
- **WHEN** a magnetometer passes at 100 m
- **THEN** the anomaly follows the inverse cube law

### Requirement: Magnetometers

**Status:** Planned

The system SHALL provide scalar and vector magnetometers with noise and
platform interference.

#### Scenario: Magnetometers

- **GIVEN** a towed magnetometer
- **WHEN** a reading is taken
- **THEN** the total field with noise is reported
