# Ocean and atmosphere

Sound speed, bathymetry, seabed, currents and wind, idealised or read from
data.

### Requirement: Idealised oceans

**Status:** Built (`test_physics.py::test_munk_profile_has_its_minimum_on_the_axis`)

The system SHALL provide an ocean with one profile (Munk, isovelocity,
linear or tabulated) over a flat or sloping seabed.

#### Scenario: Idealised oceans

- **GIVEN** the Munk profile
- **WHEN** it is evaluated
- **THEN** its minimum is 1500 m/s at 1300 m

### Requirement: Sites from data

**Status:** Built (`test_envs.py::test_gridded_ocean_reads_the_celtic_sea_shelf`)

The system SHALL build an ocean from a bathymetry grid on longitude and
latitude and a set of dated sound speed profiles, and SHALL draw one profile
per episode when asked.

#### Scenario: Sites from data

- **GIVEN** the Celtic Sea example data
- **WHEN** the ocean is built and reset four times
- **THEN** the domain is 29 km wide, depths lie between 95 and 140 m and more than one profile is seen

### Requirement: Sections and the range-independent reduction

**Status:** Built (`test_physics.py::test_sloping_seabed_and_section`)

Every ocean SHALL give the vertical section between two points and a range-
independent reduction (median profile, median depth, most common sediment
over water points).

#### Scenario: Sections and the range-independent reduction

- **GIVEN** a seabed sloping at 2 degrees
- **WHEN** a 10 km section is cut down the slope
- **THEN** the depth change is 10 km times tan 2 degrees, and the reduced section is flat

### Requirement: Currents

**Status:** Built (`test_physics.py::test_sheared_current_decays_with_depth`)

The system SHALL provide uniform, depth-sheared and tidal currents and
currents read from data layers; currents SHALL carry platforms.

#### Scenario: Currents

- **GIVEN** a surface current of 1 m/s with a 100 m scale depth
- **WHEN** it is sampled at 100 m
- **THEN** the speed is 1/e m/s

### Requirement: Wind and wind shear

**Status:** Built (`test_physics.py::test_wind_shear_profiles`)

The system SHALL provide wind with power-law and logarithmic height
profiles; wind SHALL move surface drifters and aircraft and drive wind
noise.

#### Scenario: Wind and wind shear

- **GIVEN** 10 m/s at 10 m and exponent 0.11
- **WHEN** wind is sampled at 100 m
- **THEN** the speed is 10 times 10 to the 0.11

### Requirement: Three-dimensional and time-varying sound speed fields

**Status:** Planned

The system SHALL build an ocean from reanalysis temperature and salinity
fields that vary in range, depth and time (GLORYS12, CMEMS analysis), as
used for the nine thesis sites.

#### Scenario: Three-dimensional and time-varying sound speed fields

- **GIVEN** a GLORYS12 subset for a site and date
- **WHEN** a section is cut
- **THEN** the sound speed varies along the section as in the field

### Requirement: Seabed classes from a sediment database

**Status:** Planned

The system SHALL assign seabed density, speed ratio and attenuation from a
sediment map.

#### Scenario: Seabed classes from a sediment database

- **GIVEN** a site with two sediment classes
- **WHEN** a section crosses the boundary
- **THEN** the seabed properties change at the boundary

### Requirement: Estimated sound speed with controlled error

**Status:** Planned

The system SHALL supply a sound speed estimate that differs from the truth
by a chosen amount, drawn from real fields (thesis Chapter 6).

#### Scenario: Estimated sound speed with controlled error

- **GIVEN** a site and a target error
- **WHEN** an episode is reset
- **THEN** the estimate differs from the truth by the target root-mean-square within tolerance
