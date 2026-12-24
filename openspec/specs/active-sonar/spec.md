# Active sonar

Planned. Monostatic and multistatic active sonar on the same propagation
service.

### Requirement: Active sonar equation

**Status:** Planned

An active sonar SHALL compute echo level from source level, two-way
propagation loss and target strength, against noise and reverberation.

#### Scenario: Active sonar equation

- **GIVEN** a pinging vehicle and a target of known strength
- **WHEN** a ping is made
- **THEN** echo SNR equals SL - PL1 - PL2 + TS - (NL or RL)

### Requirement: Multistatic geometry

**Status:** Planned

A ping from one platform SHALL be receivable by others, with travel time
giving the bistatic range.

#### Scenario: Multistatic geometry

- **GIVEN** one transmitter and two receivers
- **WHEN** a ping is made
- **THEN** each receiver reports an ellipse of possible target positions

### Requirement: Pings are heard

**Status:** Planned

An active transmission SHALL appear on other platforms' passive sonars.

#### Scenario: Pings are heard

- **GIVEN** a pinging vehicle
- **WHEN** a listener is in range
- **THEN** it detects the ping
