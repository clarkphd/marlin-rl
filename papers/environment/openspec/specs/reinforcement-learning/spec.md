# Reinforcement-Learning Environment Specification

## Purpose

Define the Gymnasium contract of `Marlin-v3` — API shape, seeding,
observation construction and normalisation, structured rewards,
termination, and the per-step information channel — so any RL library
or analysis tool can rely on the environment without reading its
source.

## Requirements

### Requirement: Gymnasium API compliance

The environment SHALL implement the Gymnasium API: `reset(seed,
options) → (obs, info)` and `step(action) → (obs, reward, terminated,
truncated, info)`, with observations members of `observation_space`,
and SHALL pass `gymnasium.utils.env_checker.check_env`.

#### Scenario: The standard checker passes

- **GIVEN** a fast spherical configuration
- **WHEN** `check_env` runs against the unwrapped environment
- **THEN** it raises no error.

### Requirement: Seeded determinism

Resetting two independently constructed environments with the same seed
SHALL produce identical observations and identical subsequent
transitions under identical action sequences, including randomised
start positions; different seeds SHALL produce different starts.

#### Scenario: Same seed, same episode

- **GIVEN** two fresh environments reset with seed 123
- **WHEN** the same five actions are applied to each
- **THEN** every observation, reward, and termination flag matches
  exactly.

### Requirement: Normalised observations stay in bounds

With `observation.normalize = true`, every component of every flat
observation SHALL lie in [0, 1], scaled by the fixed physical envelopes
of `marlin.constants.NORM_BOUNDS` (overridable per run via
`observation.norm_ranges`); out-of-envelope physics SHALL clip rather
than escape the space, and non-finite observations SHALL raise rather
than propagate.
With `observation.environment_encoding = "deviation"`, the bathymetry and
sound-speed components SHALL instead lie in [-1, 1], every other
component in [0, 1], and the observation space's lower bound SHALL say
which is which.

#### Scenario: A full episode never leaves the unit box

- **GIVEN** a normalised flat-observation environment
- **WHEN** an entire random episode is rolled out
- **THEN** every observation satisfies 0 ≤ o ≤ 1 elementwise.

### Requirement: Structured reward breakdown

When the reward is declared as components, the scalar step reward SHALL
equal the sum of the per-component contributions written to
`info["reward_components"]` at every step, so the realised reward
structure is auditable from logs alone.

#### Scenario: Breakdown sums to the reward

- **GIVEN** an environment with a structured reward
- **WHEN** any step executes
- **THEN** `reward == sum(info["reward_components"].values())` to float
  precision.

### Requirement: Step information channel

`reset` info SHALL report `snr`, `detected`, `range_to_source`,
`noise_level_db`, and a per-source `noise_components_db` breakdown.
Every `step` info SHALL additionally report the termination `reason`
(empty string while running) and, on episodes ending by capture,
`oracle_steps`, `agent_steps`, and `oracle_efficiency` ∈ (0, 1].

#### Scenario: Info keys are present from reset onward

- **GIVEN** a freshly reset environment
- **WHEN** the reset info and one step info are inspected
- **THEN** all reset keys above are present, and the step info carries
  `reason` and `snr`.

#### Scenario: Capture reports oracle efficiency

- **GIVEN** an episode driven straight to the source by the oracle
  policy
- **WHEN** it terminates with reason `reached_source`
- **THEN** the final info contains `oracle_efficiency` in (0, 1] and
  integer `oracle_steps ≤ agent_steps + 1`.

### Requirement: Battery bounds episode length

With battery termination enabled, every episode SHALL terminate within
`ceil(battery_hours · 3600 / Δt)` steps, reporting reason
`battery_exhausted` when nothing else ends it first.

#### Scenario: A short battery caps the episode exactly

- **GIVEN** battery 1 h and Δt = 500 s with an unreachable source
- **WHEN** random actions run until termination
- **THEN** the episode ends at step 8 with reason `battery_exhausted`.

### Requirement: Constant-depth start randomisation

When an entity's `position_m` is `"random"`, the environment SHALL draw
its horizontal start position uniformly inside the domain margins on
every reset. If the entity's `random_depth_m` is set, the start depth
SHALL equal that value on every reset, so only x and y vary between
episodes, except where the local water column cannot hold it: there the
source SHALL start at half the local water column and the platform at a
quarter of it, the rule of the system paper's nine-site transfer test, so
that a stage mixing deep and shelf sites starts every episode in the
water. Otherwise the depth SHALL be sampled as before. The platform's
minimum horizontal separation from the source is unaffected.

#### Scenario: Random horizontal start at a pinned depth

- **GIVEN** a source with `position_m = "random"` and
  `random_depth_m = 500` and a platform with `position_m = "random"` and
  `random_depth_m = 100`
- **WHEN** several episodes are reset with different seeds
- **THEN** the source depth is 500 m and the platform depth is 100 m in
  every episode, while the horizontal positions differ between episodes.

#### Scenario: Pinned depths in water too shallow for them

- **GIVEN** the same pinned depths over a flat seabed at 120 m
- **WHEN** episodes are reset
- **THEN** the source starts at 60 m and the platform at 30 m.

#### Scenario: Unpinned depth still varies

- **GIVEN** the same configuration with `random_depth_m` unset
- **WHEN** several episodes are reset with different seeds
- **THEN** the start depths are not all equal.

### Requirement: Non-terminating boundary clamp

With `termination.out_of_bounds = false`, the platform's horizontal
position SHALL be clamped to the domain after every step — episodes
continue, and the position never leaves `[0, x_size] × [0, y_size]`.
The platform depth SHALL likewise never go above the surface (z < 0)
regardless of termination settings: the entity clamps z to 0, so
configs with depth termination still end the episode (the hit_surface
check is `z <= 0`) while configs without it get a non-terminating
surface — a minimum-time reward then offers no cheap early-exit by
breaching.

#### Scenario: Driving at a wall stays in the domain

- **GIVEN** a platform near the western boundary and a policy that
  steers west repeatedly
- **WHEN** many steps execute
- **THEN** the episode does not terminate for boundary reasons and the
  x position remains ≥ 0 throughout.

#### Scenario: Climbing at the surface without depth termination

- **GIVEN** a 3-DOF platform near the surface,
  `termination.out_of_bounds = false`, and a policy that climbs
  repeatedly
- **WHEN** many steps execute
- **THEN** the episode does not terminate for boundary reasons and the
  depth remains ≥ 0 throughout.

### Requirement: Noise model lifecycle

The environment SHALL draw exactly one ambient-noise sample per step,
expose it as `info["noise_level_db"]`, and reset stateful noise models
(temporal correlation history) on episode reset.

#### Scenario: Temporally correlated noise restarts each episode

- **GIVEN** an AR(1)-wrapped noise model with φ close to 1
- **WHEN** the environment is reset twice with the same seed
- **THEN** the first-step noise level is identical across the resets.

### Requirement: Environmental observation components describe the local seabed and the conditioning profile

When the observation enables the `bathymetry` component, the environment
SHALL observe the water depth beneath the platform followed by the seabed
depth at equal intervals along the platform's current heading, out to
half the shorter domain side, clamped to the domain. When the observation
enables the `sound_speed_profile` component, the environment SHALL
observe the ocean's conditioning profile: the ensemble median of a
mismatch or multi-site ocean, the estimate a vehicle would carry, and
never the true profile drawn for the episode; other oceans observe the
column at the platform. Both components SHALL keep their fixed sample
count and normalisation across every curriculum stage, so a policy can
be warm-started between idealised and real sites.

With `observation.environment_encoding = "deviation"`, both components
SHALL be encoded as deviations from the idealised reference ocean of a
curriculum's first stages, a flat seabed at `reference_depth_m` and a
Munk profile with axis speed `reference_axis_speed_m_s`: the shoaling
`(reference depth - depth) / depth_deviation_scale_m`, and
`(c(z) - c_Munk(z)) / sound_speed_deviation_scale_m_s` at the sample
depths, each clipped to [-1, 1], with profile samples deeper than the
water beneath the platform set to zero, since the grid holds padding
there. A third encoding, `deviation_log`, keeps the same references but encodes
the seabed as `log(depth / reference_depth_m)` scaled to +1 at
`depth_min_m`, and the profile as
`asinh(deviation / sound_speed_knee_m_s)` scaled to +-1 at
`+-sound_speed_deviation_scale_m_s`, so that shelf depths and cold shelf
water stay resolved instead of saturating. Under every deviation encoding
both components are then identically
zero in the reference ocean, so a network warm-started from the idealised
stages receives no gradient through them until the environment varies;
with the absolute encoding they are 32 constant non-zero inputs through
those stages, and the first ladder attempts collapsed the policy at the
first stage transition.

#### Scenario: The seabed section starts beneath the platform and follows the heading

- **GIVEN** a real-data ocean with a sloping seabed and the `bathymetry`
  component enabled
- **WHEN** the environment is reset and the platform heads up the slope
- **THEN** the first seabed sample equals the water depth beneath the
  platform and the samples change monotonically along the heading.

#### Scenario: The reference ocean observes zero environmental components

- **GIVEN** an idealised ocean with the reference depth and the Munk
  reference profile, both components enabled and the deviation encoding
- **WHEN** an episode is reset and stepped
- **THEN** both components are zero at every step, and the observation
  space's lower bound is -1 on those components and 0 elsewhere.

#### Scenario: A shelf and a real profile observe as bounded deviations

- **GIVEN** the deviation encoding over a 300 m sloping seabed, or over
  a mismatch ocean's real profiles
- **WHEN** the environment is reset
- **THEN** the seabed samples are the positive shoaling relative to the
  reference depth, and the profile samples are non-zero and within
  [-1, 1].

#### Scenario: The profile observed is the conditioning profile

- **GIVEN** a mismatch ocean at full severity with the `sound_speed_profile`
  component enabled
- **WHEN** several episodes are reset with different seeds
- **THEN** the observed profile equals the ensemble median in every
  episode, while the true profile the solver uses differs between them.

### Requirement: Options are honoured or refused

A configuration option value SHALL either change the environment as
documented or be refused; it SHALL NOT be replaced silently by a default.
A combination of options that contradict one another SHALL be refused when
the configuration is validated, with the conflicting fields named. A model
name that is not registered SHALL be refused when the environment is built,
with the registered names in the message.

#### Scenario: A stationary source with a speed

- **GIVEN** `source.type = "stationary"` and `source.velocity_ms = 2.0`
- **WHEN** the configuration is validated
- **THEN** it is refused, and `source.type = "random_walk"` without a
  positive `source.velocity_ms` is refused as well.

#### Scenario: A continuous action with a pitch

- **GIVEN** `platform.movement.type = "continuous"` with
  `degrees_of_freedom = 3`
- **WHEN** the configuration is validated
- **THEN** it is refused: the continuous action is a turn in the horizontal.

#### Scenario: An idealised ocean with a seabed read from data

- **GIVEN** `ocean.type = "idealised"` and `ocean.bathymetry.type = "gebco"`
- **WHEN** the configuration is validated
- **THEN** it is refused, naming the synthetic seabeds an idealised ocean
  takes.

#### Scenario: A name that is not registered

- **GIVEN** `platform.sensor.type = "matched_filter"`, which no detection
  model registers
- **WHEN** the environment is built
- **THEN** a `ValueError` lists the registered detection models.

### Requirement: The action space follows the movement option

Discrete movement with 2 degrees of freedom SHALL give a `Discrete` action
space of `n_directions` turns, and with 3 degrees of freedom one of
`n_directions × (1 + 2 n_φ)` turn-and-pitch pairs, `n_φ` being the number
of distinct non-zero dive-angle magnitudes. Continuous movement SHALL give
a one-component `Box` action over [0, 2π], a turn applied to the current
heading; each step SHALL then move the platform `velocity_ms × time_step_s`
in the horizontal at constant depth.

#### Scenario: The three action spaces

- **GIVEN** the same environment with discrete 8-turn, discrete 16-turn
  3-degree-of-freedom (dive angles 3°, 6°, 9°) and continuous movement
- **WHEN** each is built
- **THEN** the action spaces are `Discrete(8)`, `Discrete(112)` and a
  `Box` of shape `(1,)` from 0 to 2π.

#### Scenario: A continuous step

- **GIVEN** a continuous-movement environment at 2 m/s with a 500 s step
- **WHEN** it takes one step with any action in the space
- **THEN** the platform has moved 1000 m in the horizontal and its depth
  is unchanged.

### Requirement: Training algorithms match the action space

The training runner SHALL train PPO and A2C on either action space and SAC
and TD3 on the continuous one. Asking for SAC or TD3 on a discrete action
space SHALL be refused before training with a message naming
`platform.movement.type`, and an algorithm that is not one of the four
SHALL be refused with the four listed. A run SHALL save the model every
`checkpoint.save_freq` environment steps, counted once across the
vectorised environments, and the final model at the end.

#### Scenario: An off-policy algorithm on a discrete action space

- **GIVEN** a discrete-movement environment and `algorithm = "SAC"`
- **WHEN** training is started
- **THEN** a `ValueError` says that SAC needs a continuous action space.

#### Scenario: Checkpoint cadence

- **GIVEN** `checkpoint.save_freq = 256` and a 512-step run
- **WHEN** the run finishes
- **THEN** `checkpoint_256.zip`, `checkpoint_512.zip` and
  `final_model.zip` are in the checkpoint directory.
