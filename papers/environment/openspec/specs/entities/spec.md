# Entities Specification

## Purpose

Define the physical actors of a MARLIN episode — the acoustic source,
the platform (AUV), its sensor, and its movement models — precisely
enough that simulation results are reproducible and downstream
components (observation, reward, termination) can rely on their state
conventions.

## Requirements

### Requirement: Platform kinematics

The platform SHALL advance under constant-speed point-mass dynamics:
each `take_step(action, dt)` moves the platform by `velocity × dt`
metres along its unit orientation vector, after the movement model has
updated that orientation. The orientation SHALL remain a unit vector
after every step.

#### Scenario: One step moves exactly velocity·dt

- **GIVEN** a platform with speed 2 m/s facing +x
- **WHEN** it takes one step with dt = 500 s and a zero-rotation action
- **THEN** its position advances 1000 m along +x and its orientation
  norm is 1 within 1e-9.

### Requirement: Battery accounting

The platform SHALL decrement its battery by exactly `dt / 3600` hours
per step, independent of the action taken, and `reset()` SHALL restore
the initial battery.

#### Scenario: Battery drains linearly and resets

- **GIVEN** a platform with 1.0 h battery and dt = 500 s
- **WHEN** it takes 3 steps and is then reset
- **THEN** the battery reads 1 − 3·(500/3600) h after the steps and
  1.0 h after reset.

### Requirement: Seabed depth clamp

When a bathymetry function is attached, the platform depth SHALL be
clamped to the local seafloor depth after every step, so the platform
cannot tunnel through the seabed.

#### Scenario: Diving into the seabed clamps to the floor

- **GIVEN** a 3-D platform above a 200 m seafloor with a movement that
  commands a steep dive past 200 m
- **WHEN** it takes the step
- **THEN** its depth equals the seafloor depth exactly.

### Requirement: Bounded state history

The platform SHALL append one history record per step containing
position, orientation, battery, SNR, and detection flag; the history
length SHALL never exceed `max_history`; and `take_reading` SHALL write
the measured SNR and detection into the most recent record.

#### Scenario: History caps at max_history

- **GIVEN** a platform with `max_history = 5`
- **WHEN** it takes 8 steps
- **THEN** the history holds exactly 5 records, the oldest 3 dropped.

#### Scenario: Reading is recorded on the latest step

- **GIVEN** a platform that has just stepped
- **WHEN** `take_reading` returns SNR s with detection d
- **THEN** the last history record carries snr = s and detected = d.

### Requirement: Discrete planar actions are relative rotations

In 2-DOF discrete mode with `n` directions, action `i` SHALL rotate the
current orientation by `2πi/n` radians (action 0 = continue straight),
giving exactly `n` actions.

#### Scenario: Half-turn action reverses heading

- **GIVEN** a 2-DOF platform with 16 directions facing +x
- **WHEN** it takes action 8 (rotation by π)
- **THEN** its orientation points along −x.

### Requirement: Volumetric actions are canonical and alias-free

In 3-DOF discrete mode, dive-angle inputs SHALL be canonicalised to
their distinct non-zero magnitudes; the action set SHALL contain one
level option plus a symmetric climb/dive pair per magnitude per heading
— `n_d(1 + 2n_φ)` actions in total — with no two actions mapping to
the same motion vector.

#### Scenario: Signed and magnitude specifications coincide

- **GIVEN** dive angles specified as [−9, −6, −3, 0, 3, 6, 9] and as
  [3, 6, 9] with 16 headings
- **WHEN** both action tables are built
- **THEN** both contain 112 actions and the tables are identical.

### Requirement: Source motion and elastic bounds

A source with positive speed SHALL move with a constant random-walk
direction drawn from its seeded RNG, horizontally only by default, and
SHALL reflect elastically at domain bounds (position folded back inside,
direction component negated). A source with no speed SHALL remain
stationary. `reset()` SHALL restore the initial position.

#### Scenario: Elastic reflection at the boundary

- **GIVEN** a source 100 m from the x = 0 boundary moving toward it
  fast enough to cross
- **WHEN** it steps with bounds supplied
- **THEN** its x position is positive (folded back) and its x direction
  component has flipped sign.

#### Scenario: Stationary source does not move

- **GIVEN** a source constructed with `velocity_ms = None`
- **WHEN** it steps
- **THEN** its position is unchanged.

### Requirement: Sensor determinism and probability bounds

With `stochastic = False`, sensor readings SHALL be deterministic
functions of (SL, NL, PL). Every reading SHALL report the exact SNR
`SL − NL − PL` and a detection probability in [0, 1]; the threshold
sensor SHALL report probability 1 when SNR exceeds its threshold and 0
otherwise.

#### Scenario: Identical inputs give identical readings

- **GIVEN** a deterministic sigmoid sensor
- **WHEN** the same (SL, NL, PL) triple is read twice
- **THEN** both readings are identical and the probability lies in
  [0, 1].

#### Scenario: Threshold sensor is a hard cut

- **GIVEN** a deterministic threshold sensor at 10 dB
- **WHEN** SNR evaluates to 10.1 dB and then 9.9 dB
- **THEN** the readings report detected = true then false, with
  probabilities 1 and 0.
