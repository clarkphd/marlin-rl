# Localisation

Estimating where a source is from what platforms hear, on board, from
estimated receiver positions.

### Requirement: Particle tracker from received level

**Status:** Built (`test_envs.py::test_particle_tracker_localises_from_two_receivers`)

A particle filter SHALL weight hypotheses of source position by the measured
SNR on detection and by the probability of silence otherwise, and resample
when the effective sample size is low.

#### Scenario: Particle tracker from received level

- **GIVEN** two receivers on crossing tracks and a source 150 dB
- **WHEN** eighty measurements are taken in
- **THEN** the mean is within 400 m and the spread has fallen tenfold

### Requirement: Shared measurements

**Status:** Built (`test_envs.py::test_reports_reach_the_partner_only_within_modem_range`)

Each tracker SHALL take in its own platform's measurement and those received
over the network, and nothing else.

#### Scenario: Shared measurements

- **GIVEN** two vehicles out of modem range
- **WHEN** they listen
- **THEN** each tracker has only its own measurements

### Requirement: The tracker's model may differ from the world's

**Status:** Built, untested

The tracker SHALL use its own propagation model, so that model error is part
of the problem.

#### Scenario: The tracker's model may differ from the world's

- **GIVEN** a world with a parabolic equation field and a tracker with a spreading law
- **WHEN** an episode runs
- **THEN** the tracker updates without access to the field

### Requirement: A lost belief starts again

**Status:** Built (`test_batched.py::test_a_belief_in_the_wrong_place_starts_again`)

With `restart_evidence` above one, a particle tracker SHALL compare the
probability of each reading under its belief with that under its prior, and
SHALL draw its particles from the prior again when the accumulated evidence
against the belief reaches those odds (Page's cumulative sum test).

#### Scenario: A lost belief starts again

- **GIVEN** a tracker whose particles have all gathered far from the source
- **WHEN** readings arrive that the prior explains better
- **THEN** the tracker starts again and finds the source, and a sound belief is left alone

### Requirement: Bearings, time differences and Doppler

**Status:** Planned

The system SHALL provide trackers that use bearing, time difference of
arrival and Doppler measurements.

#### Scenario: Bearings, time differences and Doppler

- **GIVEN** two vehicles reporting bearings
- **WHEN** the bearings cross
- **THEN** the estimate lies at the crossing

### Requirement: Moving targets

**Status:** Built, untested

The tracker SHALL be able to follow a moving source through process noise; a
motion model with velocity states is planned.

#### Scenario: Moving targets

- **GIVEN** a source moving at 2 m/s
- **WHEN** the tracker runs with process noise
- **THEN** the estimate follows

### Requirement: Kalman-type estimators

**Status:** Planned

The system SHALL provide extended or unscented Kalman estimators behind the
same interface.

#### Scenario: Kalman-type estimators

- **GIVEN** a scenario naming `ekf`
- **WHEN** it runs
- **THEN** the estimate comes from the filter

### Requirement: Localisation without a tracker

**Status:** Built (`test_learned.py::test_the_estimate_and_the_transmit_choice_come_from_the_action`), batched environment only

With a `policy_estimate` in place of a tracker, the policy SHALL give the
target position through its action and, with a report interval of zero,
choose at each step whether to transmit. Reward SHALL be paid on the
policy's own estimate. The recurrent trainer SHALL train heading and
transmit choice by reinforcement and the estimate by regression on the
true position, which is used in training only. The regression SHALL use
only experience whose episodes have all ended, so that the network cannot
memorise the target of an episode it is still acting in
(`test_learned.py::test_the_estimate_is_fitted_only_on_episodes_that_have_ended`).

#### Scenario: Localisation without a tracker

- **GIVEN** agents that name the true position for the hold time
- **WHEN** the episode is stepped
- **THEN** it ends in success, and only agents that chose to transmit sent messages

### Requirement: Teaching a tracker-free policy from a policy with trackers

**Status:** Built (`test_learned.py::test_a_network_is_taught_by_a_policy_that_carries_trackers`), batched environment only

Given a scenario with a `policy_estimate`, a teacher scenario with
trackers and a policy trained on it, the taught trainer SHALL run the
teacher's trackers on the measurements and messages of the tracker-free
scenario and fit the recurrent network to the teacher's most probable
action and to its tracker's mean estimate. The teacher's action SHALL be
flown in a share of the environments that falls linearly from one to zero
over a set number of steps; the network's own action is flown in the
rest. The teacher and its trackers are used in training only. The
trainer SHALL score the network alone on fresh episodes of the
tracker-free scenario.

#### Scenario: Teaching a tracker-free policy

- **GIVEN** a tracker-free scenario and a teacher with the same vehicles and actions
- **WHEN** the network is taught
- **THEN** the teacher's share of the flying falls to zero and the saved policy runs with no tracker

### Requirement: Several sources and their number

**Status:** Built (`test_multisource.py::test_distance_counts_missing_surplus_and_misplaced_tracks`), batched environment only

The `localise_many` task SHALL place sources on monitored lines, each
present with a set probability, raise false detections at a set rate, and
keep one tracker per agent and line that also estimates whether a source
exists. The error SHALL be the optimal sub-pattern assignment distance of
order 1 between declared tracks and sources present.

#### Scenario: Several sources and their number

- **GIVEN** two sources present and one declared track on the first
- **WHEN** the error is computed with a 5 km cutoff
- **THEN** it is 2.5 km

### Requirement: Moving sources

**Status:** Built (`test_realism.py::test_a_transit_source_moves_and_the_tracker_follows`)

A target with the `transit` behaviour SHALL hold a steady course and turn
back at the edge of the domain in both environments, and the particle
tracker SHALL estimate velocity when given a largest speed.

#### Scenario: Moving sources

- **GIVEN** a source at 0.8 m/s
- **WHEN** ten steps of 120 s pass
- **THEN** it has moved 960 m and every particle is inside the domain
