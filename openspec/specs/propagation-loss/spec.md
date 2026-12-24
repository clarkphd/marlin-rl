# Propagation loss

Any propagation model sits behind one interface. The world asks a service
for the loss between two points; the service decides how much solving that
needs.

### Requirement: One interface for every model

**Status:** Built (`test_physics.py::test_spherical_spreading_is_20_log_r`)

A model SHALL implement `solve(section, frequency, source depth)` returning
loss on a range-depth grid, and MAY give a closed-form point loss.

#### Scenario: One interface for every model

- **GIVEN** spherical spreading
- **WHEN** loss is asked at 1 km
- **THEN** it is 60 dB

### Requirement: Parabolic equation through RAM

**Status:** Built (`test_marlin3_parity.py::test_ram_inputs_match_marlin3_packing`)

The system SHALL run the RAM parabolic equation on a section with range-
dependent sound speed, bathymetry and seabed, including a sediment sound
speed gradient.

#### Scenario: Parabolic equation through RAM

- **GIVEN** a range-dependent section with a sediment gradient
- **WHEN** it is packed for RAM
- **THEN** every input array equals the one MARLIN3 passed

### Requirement: One field for a range-independent ocean

**Status:** Built (`test_physics.py::test_range_independent_service_solves_once_for_all_bearings`)

For a range-independent ocean the service SHALL solve once per frequency,
source depth and ocean state and serve every pair from that field.

#### Scenario: One field for a range-independent ocean

- **GIVEN** two source-receiver pairs on different bearings
- **WHEN** both losses are asked
- **THEN** one solve has run and equal geometry gives equal loss

### Requirement: Field reading rules

**Status:** Built (`test_physics.py::test_field_reader_bands`)

Reading a field SHALL interpolate inside the grid, apply the pressure-
release surface above the first row, hold the last row within one step below
it and return the field's maximum loss elsewhere.

#### Scenario: Field reading rules

- **GIVEN** a field on depths 10 to 30 m
- **WHEN** it is read at 5 m
- **THEN** the loss is the 10 m value plus 20 log 2

### Requirement: Absorption

**Status:** Built (`test_physics.py::test_thorp_absorption_matches_published_values`)

The service SHALL add volume absorption (Thorp) along the path when asked.

#### Scenario: Absorption

- **GIVEN** 10 kHz
- **WHEN** absorption is evaluated
- **THEN** it is about 1.1 dB/km

### Requirement: Shelf propagation is physical

**Status:** Built (`test_envs.py::test_shelf_loss_lies_between_cylindrical_and_spherical_spreading`)

On a shelf the parabolic equation loss SHALL lie between cylindrical and
spherical spreading at ranges of many water depths.

#### Scenario: Shelf propagation is physical

- **GIVEN** the Celtic Sea scenario at 100 Hz
- **WHEN** loss is averaged from 3 to 12 km
- **THEN** it lies between the two laws

### Requirement: Exact field of a range-independent ocean

**Status:** Built (`test_wavenumber.py::test_a_source_under_a_free_surface_gives_the_exact_two_path_field`)

The `wavenumber` model SHALL solve the wave equation by wavenumber
integration for water and seabed that do not change with range, as a second
solver that shares no method with the parabolic equation.

#### Scenario: Exact field of a range-independent ocean

- **GIVEN** a uniform half-space with a pressure-release surface
- **WHEN** the field is compared with the sum of the direct and reflected paths
- **THEN** the two agree to a fraction of a decibel

### Requirement: Loss averaged over a modem's band

**Status:** Built (`test_wavenumber.py::test_both_environments_read_the_same_link_from_the_band_field`)

The `band_field` model SHALL average the exact field over frequencies across
a band for every pair of depths, keep the result in the cache directory, and
let the pressure fall to zero at the surface.

#### Scenario: Loss averaged over a modem's band

- **GIVEN** two vehicles in a refracting ocean
- **WHEN** the world and the batched environment work out the link between them
- **THEN** both give the same packet success, and it is not the free-space value

### Requirement: Further models

**Status:** Planned

The system SHALL offer ray or beam tracing (Bellhop) and normal modes
(Kraken) through the same interface, and a per-frequency choice of model.

#### Scenario: Further models

- **GIVEN** a scenario naming `bellhop`
- **WHEN** it is run
- **THEN** loss comes from Bellhop

### Requirement: Stored field sets

**Status:** Planned

The system SHALL precompute, store and reuse sets of fields for training
(thesis Chapter 6 field sets).

#### Scenario: Stored field sets

- **GIVEN** a site and 200 sound speed states
- **WHEN** fields are built once
- **THEN** training reads them without solving
