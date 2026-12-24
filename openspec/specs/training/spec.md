# Training

Reference trainers. Any PettingZoo or Gymnasium trainer works; these are
small defaults.

### Requirement: Multi-agent PPO

**Status:** Built (`test_envs.py::test_trainer_runs_and_writes_a_policy`)

The system SHALL train a shared actor with a centralised critic (MAPPO) over
parallel environments, log progress and save the policy.

#### Scenario: Multi-agent PPO

- **GIVEN** the two-vehicle scenario
- **WHEN** `marlin train` runs for 512 steps
- **THEN** a policy file and a progress log are written

### Requirement: Settling

**Status:** Built (`test_mappo.py::test_learning_rate_falls_to_zero_over_the_settling_steps`)

Every trainer SHALL be able to lower the learning rate evenly to zero over
the last steps of a run, so that the saved policy does not depend on which
update came last.

#### Scenario: Settling

- **GIVEN** a run of 100 steps that settles over the last 40
- **WHEN** 80 steps have been used
- **THEN** the learning rate is half its starting value

### Requirement: Learning is demonstrated

**Status:** Planned

A reference run SHALL show the localisation task being learnt, with the
curve stored in the repository.

#### Scenario: Learning is demonstrated

- **GIVEN** the Celtic Sea scenario
- **WHEN** training runs to its budget
- **THEN** final localisation error is lower than under random actions

### Requirement: Single-agent runner

**Status:** Planned

The system SHALL train single-agent scenarios with Stable-Baselines3 PPO
using the thesis hyperparameters.

#### Scenario: Single-agent runner

- **GIVEN** the thesis search scenario
- **WHEN** the runner is started
- **THEN** it trains with the Chapter 4 settings

### Requirement: Curriculum

**Status:** Planned

The system SHALL train through stages with warm starts and promotion rules
(thesis Chapter 6).

#### Scenario: Curriculum

- **GIVEN** a five-stage curriculum
- **WHEN** a stage reaches its threshold
- **THEN** the same weights continue in the next stage

### Requirement: Evaluate and replay a saved policy

**Status:** Planned

The system SHALL load a saved policy, run it and write trajectories.

#### Scenario: Evaluate and replay a saved policy

- **GIVEN** a saved policy
- **WHEN** `marlin evaluate` runs
- **THEN** per-episode results are written
### Requirement: Batched environment for closed-form scenarios

**Status:** Built (`test_batched.py::test_batched_steps_match_the_scalar_world_exactly`)

For localisation scenarios with closed-form propagation the system SHALL
step many environments together as arrays, shared over processes, and
SHALL give the same positions, navigation estimates, sonar readings,
observations and rewards as the per-environment code. It SHALL refuse a
scenario it does not cover and say why.

#### Scenario: Batched environment for closed-form scenarios

- **GIVEN** the two-vehicle scenario with every random error removed
- **WHEN** the batched and per-environment codes are given the same actions for 60 steps
- **THEN** states and observations agree to 2e-6, and trackers in both settle at the same accuracy

### Requirement: Actors apart from the learner

**Status:** Built (`test_distributed.py::test_learner_trains_from_an_actor_over_a_shared_directory`)

The system SHALL let any number of actors gather experience with their own
copy of the policy and send it in short chunks, stamped with the weights'
version, to one learner that updates and publishes new weights. Chunks and
weights SHALL travel through a transport interface with two
implementations: queues between local processes, and a shared directory
for actors on several machines. The learner SHALL discard chunks older
than a set number of versions.

#### Scenario: Actors apart from the learner

- **GIVEN** a learner and an actor that share only a directory
- **WHEN** the learner runs to its step budget
- **THEN** it has made several updates from the actor's chunks, recorded their staleness, and told the actor to stop

### Requirement: Further transports and learners

**Status:** Planned

The transport interface SHALL admit network transports (sockets, Ray) and
a GPU learner without changes to actors or environments.

#### Scenario: Further transports and learners

- **GIVEN** a socket transport
- **WHEN** actors on machines without a common filesystem connect
- **THEN** the learner trains from their chunks

### Requirement: Input normalisation

**Status:** Built, untested

The built-in trainer SHALL scale observations and the global state by
running statistics that are stored with the weights and change only
between updates.

#### Scenario: Input normalisation

- **GIVEN** observations whose values vary by a few per cent of their range
- **WHEN** a policy is trained
- **THEN** the network receives inputs of zero mean and unit variance
