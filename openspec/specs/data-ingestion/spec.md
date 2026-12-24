# Data ingestion

Any dataset enters as a layer that can be sampled at a position and time.
Layers can drive physics, be observed by policies and be read by rewards.

### Requirement: Generic layers

**Status:** Built, untested

The system SHALL provide constant, gridded (x, y, optional depth, optional
time) and scattered-point layers with one `sample(position, time)` method.

#### Scenario: Generic layers

- **GIVEN** a grid layer with NaN on land
- **WHEN** it is sampled next to the coast
- **THEN** the nearest valid value is returned

### Requirement: Files

**Status:** Built, untested

The system SHALL read gridded layers from NetCDF and Zarr and point layers
from CSV, converting longitude and latitude to the local frame.

#### Scenario: Files

- **GIVEN** a NetCDF file of chlorophyll
- **WHEN** a layer is built from it
- **THEN** sampling at a local position returns the value at the matching longitude and latitude

### Requirement: Layers feed physics, observations and rewards

**Status:** Built (`test_physics.py::test_noise_from_layers_interpolates_in_log_frequency`)

Layers SHALL be usable as currents, as ambient noise maps, as observation
terms and by reward terms.

#### Scenario: Layers feed physics, observations and rewards

- **GIVEN** noise layers at 100 Hz and 10 kHz
- **WHEN** noise is asked for at 1 kHz
- **THEN** the level is interpolated in log frequency

### Requirement: Catalogue of open sources

**Status:** Built, untested

The repository SHALL hold a machine-readable catalogue of open data sources
with category, variables, coverage, access route and licence
(`src/marlin/data/catalogue.json`, rendered in `docs/data-sources.md`).

#### Scenario: Catalogue of open sources

- **GIVEN** the catalogue
- **WHEN** it is parsed
- **THEN** every entry has an id, a category, an access route and a licence field

### Requirement: Providers that fetch on demand

**Status:** Planned

The system SHALL download and cache named products (Copernicus Marine,
GEBCO, ERA5, EMODnet and others in the catalogue) for a region and period,
and record what was fetched.

#### Scenario: Providers that fetch on demand

- **GIVEN** a region, a period and a catalogue id
- **WHEN** the provider is run twice
- **THEN** the second run reads the cache and the manifest records source, version and checksum
