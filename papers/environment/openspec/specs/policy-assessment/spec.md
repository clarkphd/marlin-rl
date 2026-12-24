# Policy-Assessment Specification

## Purpose

Define how policies — learned or doctrine — are benchmarked in MARLIN:
the baseline-policy registry, the geometric guarantees of the
literature search patterns, the privileged references that bound the
task, the evaluation protocol, and the integrity of published
checkpoints.

## Requirements

### Requirement: Baseline policy registry

Baseline policies SHALL be constructible by name via
`create_baseline(name, env, **params)` resolving through
`marlin.registry.BASELINE_POLICIES`; the built-ins `oracle`,
`greedy_pd`, `random`, `lawnmower`, `spiral`, `expanding_square`,
`sector_search`, `barrier_patrol`, `gradient`, and
`lawnmower_gradient` SHALL be registered, and unknown names SHALL fail
with the available list.

#### Scenario: Doctrine patterns resolve by name

- **GIVEN** a live environment
- **WHEN** each built-in name is constructed through the registry
- **THEN** every construction succeeds and an unknown name raises
  ValueError.

### Requirement: Doctrine pattern geometry

The literature patterns SHALL honour their defining geometry
(canonical tests: `tests/test_baseline_policies.py`): expanding-square
legs follow the IAMSAR S, S, 2S, 2S, … progression with perpendicular
turns; sector-search rim points sit at radius R spanning the six 60°
sectors with the pattern re-orienting between passes; the Archimedean
spiral's coils are one track-spacing apart per revolution; the barrier
patrol shuttles between the two ends of its barrier line; and all
pattern policies are deterministic given the episode seed.

#### Scenario: Expanding square follows IAMSAR leg progression

- **GIVEN** an expanding-square policy with spacing S away from
  boundaries
- **WHEN** its waypoint plan is built
- **THEN** the first six legs measure S, S, 2S, 2S, 3S, 3S with 90°
  turns.

### Requirement: Privileged references bound the task

The oracle policy SHALL reach a reachable stationary source on a
straight-line path, and the greedy-P_d planner SHALL coincide with the
oracle whenever detection probability is monotone in range (spherical
spreading), diverging only under non-monotone acoustic fields.

#### Scenario: Greedy-P_d equals the oracle under spherical spreading

- **GIVEN** identical spherical-spreading episodes
- **WHEN** oracle and greedy-P_d each roll out
- **THEN** both capture the source with essentially identical path
  lengths.

### Requirement: Evaluation protocol

`evaluate_policy(policy, n_episodes, seed)` SHALL reset the policy
before every episode, derive episode seeds deterministically from the
base seed, count success strictly by termination reason
`reached_source`, and return `success_rate`, `mean_reward`,
`std_reward`, `mean_length`, `std_length`, and the per-episode
`reasons`.

#### Scenario: Success is counted by termination reason

- **GIVEN** an oracle policy on an easy fixed-start scenario
- **WHEN** it is evaluated for a handful of episodes
- **THEN** the returned keys are all present, `success_rate` is 1.0,
  and every reason reads `reached_source`.

### Requirement: Published checkpoint integrity

The stored training runs behind published results SHALL be listed in a
manifest of SHA-256 digests (`experiments/paper_a/MANIFEST.sha256`); a
check of a results directory against the manifest SHALL report every
missing and every altered file; and the environment built from a
published training configuration SHALL have the observation and action
spaces of the stored policies (canonical tests:
`tests/test_paper_a_experiments.py`).

#### Scenario: Stored runs verify against the manifest

- **GIVEN** the manifest and a results directory
- **WHEN** the directory is checked
- **THEN** a file that is absent is reported as missing, a file whose
  digest differs is reported as altered, and an intact copy reports
  neither.

### Requirement: Large-sample reporting

Headline success-rate claims for trained policies SHALL come from
fresh-episode evaluations of at least 100 episodes per seed under the
scenario's randomised-start protocol (tooling:
`python -m experiments.paper_a run eval-strategies`), never solely from
training-time small-N evaluation at selected checkpoints.

#### Scenario: The evaluation step fixes the protocol

- **GIVEN** the strategy-comparison step and the training configuration
- **WHEN** their defaults are read
- **THEN** each of the ten seeds is evaluated on at least 100 held-out
  episodes (1000 or more in all), and the per-seed rates are reported
  alongside the rate over all seeds.
