# Curriculum Training

Staged reinforcement-learning protocol: a linear sequence of
progressively harder stages with performance-gated promotion,
warm-started policy weights, statistically robust evaluation, and an
experimental SSP-mismatch branch with controllable severity. This is
the capability behind `marlin.training.curriculum` (curriculum RL and
sim-to-real SSP mismatch).

### Requirement: Stage overrides merge into the base configuration

Each curriculum stage SHALL be specified as a partial configuration
that is deep-merged into the base environment configuration, and the
merged result SHALL be validated by the strict config schema (unknown
keys rejected).

#### Scenario: A stage overrides one nested field

- **GIVEN** a base configuration with `platform.position_m` fixed
- **WHEN** a stage override sets `platform.position_m = "random"`
- **THEN** the merged stage configuration randomises the platform
  while all sibling fields (velocity, battery, sensor) keep their
  base values.

### Requirement: Warm-start preserves policy weights across stage promotions

On promotion to the next stage, the runner SHALL transfer the same
policy to the new stage environment without re-initialising network
weights; only the environment (and any per-stage hyperparameter
overrides) may change.

#### Scenario: Weights identical at the stage boundary

- **GIVEN** a model trained to the end of stage *k*
- **WHEN** the runner transitions it to stage *k+1*
- **THEN** the flattened policy parameter vector immediately after the
  transition equals the vector immediately before it.

### Requirement: Promotion requires both success rate and minimum mean reward

A stage SHALL promote only when an evaluation meets the stage success
threshold **and** the evaluation mean reward is at least the stage
`min_reward`. A configured `min_reward` SHALL NOT be silently ignored.

#### Scenario: High success but low reward does not promote

- **GIVEN** a stage with `success_threshold = 0.5` and `min_reward = 200`
- **WHEN** an evaluation returns success 100 % with mean reward 50
- **THEN** the stage does not promote.

#### Scenario: Both criteria met promotes

- **GIVEN** the same stage
- **WHEN** an evaluation returns success 60 % with mean reward 250
- **THEN** the stage promotes.

### Requirement: Optional Wilson lower-bound promotion rule

Stages SHALL support `promotion_rule = "lcb95"`, under which the
promotion metric is the Wilson score lower 95 % confidence bound on
the evaluated success rate (Wilson 1927) instead of the raw sample
proportion, so that promotion decisions are robust to small-sample
evaluation noise. The default rule (`"mean"`) SHALL remain the raw
proportion for backwards compatibility.

#### Scenario: A lucky small-sample evaluation does not promote under lcb95

- **GIVEN** a stage with `success_threshold = 0.7`,
  `promotion_rule = "lcb95"` and 50 evaluation episodes
- **WHEN** an evaluation returns 36/50 successes (72 %, Wilson LCB ≈ 0.58)
- **THEN** the stage does not promote.

#### Scenario: A confidently passing evaluation promotes under lcb95

- **GIVEN** the same stage
- **WHEN** an evaluation returns 45/50 successes (90 %, Wilson LCB ≈ 0.79)
- **THEN** the stage promotes.

### Requirement: Promotion may require consecutive passing evaluations

Stages SHALL support `required_consecutive ≥ 1`: promotion fires only
after that many consecutive evaluations pass the promotion gate, and a
failing evaluation SHALL reset the streak.

#### Scenario: Pass, fail, pass does not promote with two required

- **GIVEN** a stage with `required_consecutive = 2`
- **WHEN** successive evaluations pass, fail, then pass
- **THEN** the stage has not promoted after the third evaluation.

#### Scenario: Two consecutive passes promote

- **GIVEN** the same stage
- **WHEN** two successive evaluations pass
- **THEN** the stage promotes at the second evaluation.

### Requirement: Evaluation cadence is robust to vectorised stepping

The promotion callback SHALL trigger an evaluation at the first
opportunity at or after each `eval_freq` boundary past the stage
burn-in, even when the global timestep counter advances in increments
larger than one (vectorised environments), and SHALL NOT depend on the
counter landing exactly on a multiple of `eval_freq`.

#### Scenario: Counter never lands on the boundary

- **GIVEN** a stage with `eval_freq = 1000` and a counter advancing in
  increments of 7
- **WHEN** the counter first reaches or passes 1000
- **THEN** exactly one evaluation is triggered, and the next is armed
  for the 2000 boundary.

### Requirement: Evaluation episodes are reproducible from the experiment seed

Promotion and final evaluations SHALL seed the evaluation environment
deterministically from the experiment seed and stage index, so that
(a) repeated evaluations within a stage reuse the same episode set
(paired comparisons across training time), and (b) re-running the
experiment with the same seed reproduces the same evaluation episodes.

#### Scenario: Same seed, same episodes

- **GIVEN** a randomised-position stage environment and a fixed policy
- **WHEN** the evaluation routine runs twice with the same evaluation seed
- **THEN** both runs produce identical per-episode rewards and the
  same success rate.

### Requirement: Target-task performance is tracked at every evaluation

When a target task is configured, the runner SHALL evaluate the
current policy on the target-task environment at the configured
target-evaluation cadence (default: every promotion evaluation; a
k-th-evaluation thinning MAY be configured when target resets are
expensive), with the paired evaluation seed, and record it alongside
the stage metrics, yielding the target-task learning curve across the
whole curriculum (time-to-threshold and transfer metrics per
Narvekar et al. 2020).

#### Scenario: Early-stage evaluations include target-task success

- **GIVEN** a curriculum whose target task is the final stage
  configuration
- **WHEN** stage 1 runs its promotion evaluations
- **THEN** each evaluation record contains both the stage success rate
  and the target-task success rate.

### Requirement: Stage evaluation history is persisted as structured artifacts

Every evaluation during a stage SHALL be appended as a row of a
per-stage `eval_history.csv` (global step, stage step, success rate,
Wilson LCB, mean reward, target-task metrics, streak, promotion flag),
and stage completion SHALL write a `stage_state.json` containing at
least the timesteps used, final/best success, and promotion outcome.

#### Scenario: Evaluation rows accumulate

- **GIVEN** a stage that performs three evaluations before promoting
- **WHEN** the stage completes
- **THEN** `eval_history.csv` contains three data rows and
  `stage_state.json` reports `promoted = true`.

### Requirement: Completed stages are skipped on resume

When a stage directory already contains a final stage model, re-running
the curriculum SHALL load that model and skip retraining the stage,
resuming the sequence from the first incomplete stage.

#### Scenario: Second invocation skips a finished stage

- **GIVEN** a curriculum whose stage 0 completed and saved its model
- **WHEN** the runner is invoked again with the same save directory
- **THEN** stage 0 is not retrained and the loaded weights seed the
  next incomplete stage.

### Requirement: Consolidation trains to the cumulative budget without early stopping

When a consolidation budget is configured, the runner SHALL, after the
final stage promotes, continue training on the final stage
configuration until the cumulative timestep budget is reached, with
promotion-style evaluations still recorded but never stopping training
early, enabling equal-compute comparisons against single-stage
baselines.

#### Scenario: Cumulative budget is honoured

- **GIVEN** a curriculum whose stages consumed fewer steps than the
  consolidation budget
- **WHEN** the runner finishes the staged sequence
- **THEN** a consolidation phase runs on the final stage configuration
  until the model's cumulative step counter reaches at least the
  configured budget.

### Requirement: Retention on earlier stages is recorded at stage completion

When retention auditing is enabled, the runner SHALL, at the end of
each stage after the first, evaluate the current policy on every
previously completed stage configuration (seeded evaluations) and
persist the results, so that catastrophic forgetting across the
curriculum is measurable.

#### Scenario: Stage two records retention on stage one

- **GIVEN** a two-stage curriculum with retention enabled
- **WHEN** stage 2 completes
- **THEN** the stage-2 directory contains a retention record with the
  policy's success rate on the stage-1 configuration.

### Requirement: Mismatch severity scales sound-speed deviations linearly

The SSP-mismatch ocean SHALL support a severity scale λ ∈ [0, 1]
applied as c_eff(z) = c_med(z) + λ·(c_sample(z) − c_med(z)), so that
the pooled mismatch standard deviation scales linearly (σ_eff = λ·σ_pool)
while preserving the vertical structure of real profiles; λ = 1 SHALL
reproduce the unscaled sampled profile and λ = 0 the median profile.
This is the control axis for progressively widening environmental
randomisation during mismatch training (cf. domain-randomisation
curricula, Tobin et al. 2017; OpenAI ADR, Akkaya et al. 2019).

#### Scenario: Endpoints reproduce median and sample

- **GIVEN** a median profile and a sampled profile
- **WHEN** the blend is computed at λ = 0 and λ = 1
- **THEN** the results equal the median and the sample respectively.

#### Scenario: Pool spread scales linearly

- **GIVEN** a pool of profiles with pooled deviation σ about the median
- **WHEN** every profile is blended at λ = 0.5
- **THEN** the pooled deviation of the blended pool is σ/2 (to
  numerical precision).

### Requirement: Mismatch field is the blended profile everywhere

The SSP-mismatch ocean's three-dimensional sound-speed field SHALL be
range-independent: after construction every (x, y) column SHALL equal
the ensemble median profile, and after each `resample_ssp` every column
SHALL equal the blended profile c_λ(z) of the drawn sample. The dated
CMEMS snapshot field the underlying real ocean loads SHALL NOT be used
as a baseline (before 2026-09-03 it was scaled by c_sample/c_med, so a
λ = 0 stage ran the snapshot, not the median). Bathymetry and sediment
are unaffected.

#### Scenario: Construction and λ = 0 give the median everywhere

- **GIVEN** a mismatch ocean built on a real-ocean field with
  `mismatch_scale = 0`
- **WHEN** it is constructed and then resampled
- **THEN** every column of the field equals the ensemble median profile.

#### Scenario: Construction needs no hydrography service when a pool is cached

- **GIVEN** a mismatch configuration whose `profile_cache` file exists and
  no reachable Copernicus service
- **WHEN** the ocean is constructed
- **THEN** it builds, its depth grid equals the pool's depth grid, and every
  column equals the pool's median profile.

#### Scenario: λ = 1 gives the drawn sample everywhere

- **GIVEN** the same ocean with `mismatch_scale = 1`
- **WHEN** it is resampled with a seed
- **THEN** every column equals the profile the seeded sampler draws.

### Requirement: Mismatch profile draws are reproducible from the reset seed

Per-episode SSP resampling in the mismatch ocean SHALL be driven by
the episode reset seed: resets with the same seed SHALL select the
same profile, and unseeded resets SHALL continue the ocean's internal
generator rather than re-randomising from entropy.

#### Scenario: Same reset seed, same profile

- **GIVEN** a mismatch ocean with a loaded profile pool
- **WHEN** `resample_ssp(seed=123)` is called twice
- **THEN** both calls produce identical sound-speed fields.

### Requirement: Multi-site stage draws the site per episode

An ocean of type `multisite` SHALL hold a list of mismatch oceans (one
per site, each with its own region, seabed, sediment, ensemble and
severity) and SHALL, on every `resample_ssp`, draw one site uniformly
from the reset seed and then that site's profile, so that a stage
trained on it sees every site at its own full severity. After the
draw every consumer of the ocean interface (slices, bathymetry,
sediment, the cached propagation field) SHALL see the drawn site, and
the field version SHALL change so that cached propagation re-solves.
The sites SHALL share the domain extent; a site whose extent differs
by more than five percent SHALL be rejected at construction (the UTM gridding of one 44 km box varies by up to three percent with latitude).

#### Scenario: Different seeds visit different sites

- **GIVEN** a multisite ocean with two sites of different seabed depth
- **WHEN** it is resampled with a range of seeds
- **THEN** both sites are drawn, and after each draw the ocean's
  bathymetry is the drawn site's.

#### Scenario: Same reset seed, same site and profile

- **GIVEN** a multisite ocean
- **WHEN** `resample_ssp(seed=123)` is called twice
- **THEN** both calls select the same site and produce identical
  sound-speed fields.

#### Scenario: The site is drawn before the start positions

- **GIVEN** a multisite ocean whose sites differ in seabed depth and a
  source with a pinned start depth deeper than the shallower site's water
- **WHEN** episodes are reset
- **THEN** in every episode the source depth follows the seabed of the
  site drawn for that episode, not the previous one's.

#### Scenario: Sites of different ground size are rejected

- **GIVEN** two site configurations whose patches differ in extent by
  more than five percent
- **WHEN** a multisite ocean is constructed from them
- **THEN** construction fails with an error naming the site.

### Requirement: Histogram matching keeps its reference and needs a candidate surplus

A histogram-matched pool SHALL store the profile it was matched against
as its median, so that the deviation scaling of the blend and the
conditioning profile observed by the policy use the same reference as
the calibration. Selection SHALL draw from a candidate pool larger than
the number of profiles selected: when a `sigma_target` is set, the
mismatch ocean SHALL download `n_candidates` candidates (four times
`n_profiles` by default), and the sampler SHALL warn that matching is a
no-op when the pre-filtered candidates do not exceed `n_select`.

#### Scenario: The matched pool's median is the matching reference

- **GIVEN** a reference profile and a candidate pool several times larger
  than the selection size
- **WHEN** a histogram-matched pool is built
- **THEN** the pool's median equals the reference profile and fewer
  profiles than candidates are kept.

#### Scenario: Matching without a surplus is reported as a no-op

- **GIVEN** a candidate pool no larger than the selection size
- **WHEN** a histogram-matched pool is built
- **THEN** every candidate is kept and a warning says the pooled mismatch
  is the candidates' own spread.

### Requirement: The observed profile is the median, the true profile or a dated estimate from the same record

A mismatch ocean SHALL expose a conditioning profile for every episode,
selected by `ssp_mismatch.observed_profile`: `median` gives the pool
median, `true` gives the profile drawn for the episode so that there is
no mismatch, and `lagged` gives a dated estimate drawn from the same pool,
the profile whose date is nearest to a lag drawn uniformly in
`[lag_days_min, lag_days_max]` days before the drawn profile's date,
falling back to the nearest later profile only where the record holds no
earlier one inside the window. The environment SHALL observe that
profile through the `sound_speed_profile` component and SHALL report the
true index, the estimate index and the lag in the reset `info` under
`profile_draw`. A `lagged` configuration on a pool without dates SHALL be
rejected at construction.

#### Scenario: The true profile is observed when there is no mismatch

- **GIVEN** a mismatch ocean with `observed_profile = "true"`
- **WHEN** an episode is reset
- **THEN** the conditioning profile equals the profile in the water.

#### Scenario: A dated estimate comes from the same record at a known lag

- **GIVEN** a dated pool and `observed_profile = "lagged"` with a window of
  5 to 40 days
- **WHEN** many episodes are reset
- **THEN** every estimate is a profile of the same pool whose date lies 5
  to 40 days from the true profile's date, the reported lag matches, and
  the estimate differs from the true profile.

#### Scenario: A lagged configuration needs dates

- **GIVEN** a pool without dates and `observed_profile = "lagged"`
- **WHEN** the ocean is constructed
- **THEN** construction fails with an error that names the pool.


### Requirement: Per-stage entropy coefficient

A curriculum stage MAY set `ent_coef`. The runner SHALL train that stage
with it and SHALL revert to the training-level `hyperparams.ent_coef`
for any later stage without its own value, whether the model is carried
over from the previous stage or resumed from an in-stage checkpoint, so
a stage's coefficient never leaks into the next stage.

#### Scenario: A warm-up coefficient applies to the first stages only

- **GIVEN** a ladder whose S1 and S2 set `ent_coef = 0.01` and whose
  training-level coefficient is 0.00184
- **WHEN** the runner starts each stage
- **THEN** S1 and S2 train with 0.01 and S3 onwards with 0.00184.
