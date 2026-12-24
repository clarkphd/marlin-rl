# Communications

Platforms never read each other's state. What one knows of another arrives
as a message through the network.

### Requirement: Acoustic link budget

**Status:** Built (`test_physics.py::test_packet_success_falls_with_snr_and_length`)

The acoustic network SHALL compute SNR in the modem band from source level,
propagation loss with absorption and ambient noise, and the packet success
probability from the bit error rate of noncoherent FSK.

#### Scenario: Acoustic link budget

- **GIVEN** packets at +10 dB and -20 dB
- **WHEN** success is evaluated
- **THEN** the first almost always arrives and the second almost never

### Requirement: Range limits delivery

**Status:** Built (`test_envs.py::test_reports_reach_the_partner_only_within_modem_range`)

Messages SHALL be delivered only when the link budget allows.

#### Scenario: Range limits delivery

- **GIVEN** two vehicles 2 km and then 18 km apart
- **WHEN** they report for ten steps
- **THEN** reports arrive at 2 km and none at 18 km

### Requirement: Delay, half-duplex and collisions

**Status:** Built (`test_comms.py::test_two_messages_that_cross_are_both_lost`, `test_a_message_takes_the_time_that_sound_needs`)

A packet SHALL arrive after the acoustic travel time and its own duration;
packets that overlap at a receiver, or arrive while it transmits, SHALL be
lost.

#### Scenario: Delay, half-duplex and collisions

- **GIVEN** two vehicles that transmit in the same slot
- **WHEN** the packets cross
- **THEN** neither is received

### Requirement: Fading and the size of a report

**Status:** Built (`test_batched.py::test_fading_matches_its_closed_form_and_estimates_cost_bits`)

With `fading` set to `rayleigh`, the received power of each packet SHALL
follow an exponential distribution about its mean. A report that also
carries the sender's estimate of the target SHALL pay for the extra 64 bits.

#### Scenario: Fading and the size of a report

- **GIVEN** a link at a known mean signal-to-noise ratio
- **WHEN** many packets are sent with fading
- **THEN** the share that arrives matches the integral over the fading law

### Requirement: Error correction, keys and one-way modems

**Status:** Built (`test_comms.py`)

A modem SHALL be able to use a block code over orthogonal signals, to only
transmit or only receive, and to share a key that a receiver needs to read
its packets.

#### Scenario: Error correction, keys and one-way modems

- **GIVEN** a vehicle that only transmits, one that only receives and one with another key
- **WHEN** each has had its turn to send
- **THEN** the first hears nothing, the second sends nothing and the third reads nothing

### Requirement: Relaying

**Status:** Built (`test_comms.py::test_news_crosses_a_chain_only_with_relays`)

A platform with `relays` set SHALL pass on the newest report it holds of every
other platform, and a reader SHALL use each report once.

#### Scenario: Relaying

- **GIVEN** four vehicles in a line that each reach only their neighbour
- **WHEN** the first reports
- **THEN** the last learns of it through two relays, and without relays never does

### Requirement: Perfect network

**Status:** Built, untested

A network without loss SHALL be available as a baseline.

#### Scenario: Perfect network

- **GIVEN** the perfect network
- **WHEN** a message is sent
- **THEN** every other platform receives it at the next step

### Requirement: Agents choose what and when to send

**Status:** Planned

The action space SHALL be able to include the decision to transmit and a
learned message.

#### Scenario: Agents choose what and when to send

- **GIVEN** an agent with a communication action
- **WHEN** it chooses silence
- **THEN** no packet is sent

### Requirement: Radio, satellite and other channels; interception

**Status:** Planned

The system SHALL provide radio and satellite links for surfaced and airborne
platforms, and SHALL let a transmission be heard by other platforms' sonars.

#### Scenario: Radio, satellite and other channels; interception

- **GIVEN** a surfaced vehicle
- **WHEN** it sends over the satellite link
- **THEN** the message arrives with the link's latency
