# Passive sonar, noise and detection

The passive sonar equation, ambient noise and the decision that a signal is
present.

### Requirement: Passive sonar equation

**Status:** Built (`test_marlin3_parity.py::test_search_with_spherical_spreading_matches_marlin3`)

A passive sonar SHALL report SNR = SL - PL - (NL + 10 log B) + AG for every
tone in its band from every other platform, and the strongest.

#### Scenario: Passive sonar equation

- **GIVEN** the thesis search task with spherical spreading
- **WHEN** a recorded MARLIN3 episode is replayed
- **THEN** SNR agrees to 1e-9 dB

### Requirement: Detectors

**Status:** Built (`test_physics.py::test_energy_detector_false_alarm_rate_and_monotonicity`)

The system SHALL provide threshold, sigmoid and energy detectors.

#### Scenario: Detectors

- **GIVEN** an energy detector with false alarm probability 0.001
- **WHEN** the SNR is very low
- **THEN** the detection probability is 0.001

### Requirement: Ambient noise from wind and shipping

**Status:** Built (`test_physics.py::test_wenz_noise_follows_the_wind_and_sums_power`)

The system SHALL model ambient noise from turbulence, shipping, wind and
thermal agitation (Wenz curves), reading the wind at the receiver.

#### Scenario: Ambient noise from wind and shipping

- **GIVEN** 1 kHz and wind rising from calm to 15 m/s
- **WHEN** noise is evaluated
- **THEN** it rises by more than 15 dB to about 73 dB

### Requirement: Ambient noise from predictions

**Status:** Built (`test_physics.py::test_noise_from_layers_interpolates_in_log_frequency`)

The system SHALL take predicted or measured noise maps as layers per
frequency band, and SHALL sum several noise models in power.

#### Scenario: Ambient noise from predictions

- **GIVEN** two equal 60 dB parts
- **WHEN** they are summed
- **THEN** the level is 63 dB

### Requirement: Arrays and bearings

**Status:** Planned

A sonar SHALL be able to report bearing with an error that depends on SNR
and array aperture, and directional array gain.

#### Scenario: Arrays and bearings

- **GIVEN** a line array and a source abeam
- **WHEN** a reading is taken
- **THEN** a bearing is reported with the left-right ambiguity

### Requirement: Broadband sources and radiated noise spectra

**Status:** Planned

Platforms SHALL be able to radiate broadband spectra that depend on speed.

#### Scenario: Broadband sources and radiated noise spectra

- **GIVEN** a ship at two speeds
- **WHEN** its spectrum is evaluated
- **THEN** the faster ship is louder
