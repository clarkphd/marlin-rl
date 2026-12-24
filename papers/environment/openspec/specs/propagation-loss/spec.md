# Propagation-Loss Specification

## Purpose

Define the contract every propagation backend must honour — selection
by registry name, the `PLResult` conventions all downstream consumers
rely on, fallback semantics, and the accuracy bounds the paper claims
against the reference RAM implementation.

## Requirements

### Requirement: Registry-based model selection

Propagation models SHALL be resolved by lowercase name through
`marlin.registry.PROPAGATION_MODELS`. The built-ins `spherical`,
`pyram`, `cupyram`, and `uacpy` SHALL be registered by importing the
acoustics factory, and selecting an unregistered name SHALL raise a
`ValueError` listing the registered names.

#### Scenario: Unknown model fails with the available list

- **GIVEN** a propagation config naming a model that is not registered
- **WHEN** `create_propagation` is called
- **THEN** a ValueError is raised whose message contains the registered
  model names.

### Requirement: PL result conventions

Every backend's `run(ocean_slice, frequency, source_depth,
receiver_depth)` SHALL return a `PLResult` whose `pl_grid` is indexed
`(range, depth)` and matches the lengths of its `ranges` and `depths`
axes, whose `ranges` are non-decreasing, whose `runtime_s` is
non-negative, and whose `model_name` identifies the model that actually
produced the field.

#### Scenario: Spherical result satisfies the conventions

- **GIVEN** an idealised ocean slice
- **WHEN** the spherical model runs on it
- **THEN** `pl_grid.shape == (len(ranges), len(depths))`, ranges are
  sorted, `runtime_s ≥ 0`, and `model_name == "spherical"`.

### Requirement: Spherical spreading is the exact reference law

The spherical model SHALL compute `PL = 20·log10(max(slant, r_ref) /
r_ref)` with the slant range clamped at the 1 m source-level reference
distance, so PL at 1 km same-depth separation is exactly 60 dB and PL
inside the reference distance is 0 dB.

#### Scenario: Closed-form values at canonical ranges

- **GIVEN** equal source and receiver depths
- **WHEN** PL is evaluated at 1 m, 1 km, and 10 km
- **THEN** the values are 0, 60, and 80 dB respectively, to 1e-8.

### Requirement: Explicit fallback labelling

If the pyram package is unavailable or the PE solve fails, the pyram
backend SHALL fall back to spherical spreading and SHALL label the
result `pyram→spherical_fallback`, so no consumer can mistake fallback
output for PE physics.

#### Scenario: Missing solver is visible in the result

- **GIVEN** an environment where importing `pyram` fails
- **WHEN** the pyram backend runs
- **THEN** a valid PLResult is returned with
  `model_name == "pyram→spherical_fallback"`.

### Requirement: PE grids need water below the seabed

A configuration selecting a PE model (`pyram`/`cupyram`) over an
idealised ocean whose flat bathymetry reaches the bottom of the domain
(`bathymetry.depth_m ≥ domain.z_m`) SHALL be rejected at validation
time with a message naming both fields, because the PE solver requires
sound-speed points strictly below the deepest bathymetry.

#### Scenario: Seabed-filling domain is rejected at config time

- **GIVEN** a config with model "pyram", domain depth 3000 m, and flat
  bathymetry at 3000 m
- **WHEN** the config is loaded
- **THEN** validation fails before any environment is constructed.

### Requirement: Wavelength-based PE grid sizing

PE backends SHALL size their marching grid from the acoustic
wavelength: `dr = dr_coeff · c0/f` and `dz = dz_coeff · c0/f`, with the
reference speed `c0`, both coefficients, and the Padé-term count
configurable per run (`propagation.pyram.*`). The defaults SHALL be
`dr = 2λ`, `dz = λ/8`, and 8 Padé terms — conservative in range step
relative to the split-step Padé method's multi-wavelength tolerance
(Collins 1993; the canonical RAM verification case itself marches at
≈16.7λ) — and SHALL be recorded with provenance in
`marlin.constants` / `PARAMETERS.md`, with the configuration schema
defaults kept equal to the recorded constants. On the canonical RAM
case, the default grid SHALL agree with the reference solution to a
mean absolute difference below 0.2 dB (measured 0.13 dB —
grid-convergence-level agreement, distinct from the < 1e-3 dB identity
on the reference case's own grid).

#### Scenario: Solver receives wavelength-scaled steps

- **GIVEN** a pyram backend configured with default coefficients and a
  25 Hz source (λ = 60 m at c0 = 1500 m/s)
- **WHEN** the solver is invoked
- **THEN** it receives dr = 120 m, dz = 7.5 m, and 8 Padé terms, and a
  non-default `grid_reference_speed_ms` rescales both steps
  proportionally.

#### Scenario: Schema defaults match the recorded constants

- **GIVEN** the configuration schema and `marlin.constants`
- **WHEN** the PyRAM parameter defaults are compared
- **THEN** `dr_coeff`, `dz_coeff`, and `np` equal
  `DEFAULT_PE_RANGE_STEP`, `DEFAULT_PE_DEPTH_STEP`, and
  `DEFAULT_PE_PADE_TERMS`.

#### Scenario: Default grid reproduces the reference solution

- **GIVEN** the canonical RAM test problem and its reference line
- **WHEN** pyram runs with the default wavelength-based grid
- **THEN** the mean absolute difference from the reference is below
  0.2 dB.

### Requirement: RAM reference accuracy

On the canonical RAM test problem (50 Hz, range-dependent SSP, seabed
sloping 200 m → 400 m), the propagation module SHALL agree with the
shipped RAM reference transmission-loss line to a mean absolute error
below 1e-3 dB, and the single-layer environment seabed packing SHALL
agree below 1e-1 dB. These are the abstract's headline claims.

#### Scenario: Abstract thresholds hold in the default suite

- **GIVEN** the RAM reference line in `tests/data/tl_ref_correct.line`
- **WHEN** the canonical comparison runs (canonical test:
  `tests/test_ram_reference_claim.py`)
- **THEN** module MAE < 1e-3 dB and environment-path MAE < 1e-1 dB.

### Requirement: Cached-field reuse and invalidation

The cached (median) propagation mode SHALL memoise pre-computed PL
fields across episodes, keyed on everything that determines the field —
frequency, source position and depth, slice resolution, and the ocean's
`field_version` — so identical episode set-ups trigger no repeated PE
solve, while any change to those inputs (including an ocean sound-speed
resample, which SHALL bump `field_version`) forces a fresh solve.
Per-step lookups SHALL bilinearly interpolate the active field,
matching `scipy` linear interpolation inside the grid and returning the
grid's worst-case PL outside it.

The median mode is the Range-independent setting and SHALL solve a
range-independent medium: the domain's median sound speed profile (or
the ocean's own range-independent profile), a flat seabed at the
domain's median depth, and the domain's most common sediment class, so
the one solved bearing is exact at every bearing. Range-dependent
bathymetry and profiles are solved only by `mode: full`.

#### Scenario: Median mode solves a range-independent medium

- **GIVEN** an ocean with range-dependent bathymetry (a seamount)
- **WHEN** the cached propagation pre-computes its field
- **THEN** the slice handed to the inner model has a flat seabed at the
  domain's median depth, identical sound-speed columns and one sediment
  class.

#### Scenario: Identical episodes solve once

- **GIVEN** a cached propagation over a static ocean
- **WHEN** `precompute` runs twice with identical arguments
- **THEN** the inner model is invoked exactly once and the second call
  is a cache hit.

#### Scenario: A resampled ocean invalidates the cache

- **GIVEN** a cached field for the current ocean state
- **WHEN** the ocean's field version is bumped and `precompute` runs
  with otherwise identical arguments
- **THEN** the inner model is invoked again.

#### Scenario: Lookup matches scipy linear interpolation

- **GIVEN** an active cached field
- **WHEN** PL is queried at random interior (range, depth) points and
  at a point outside the grid
- **THEN** interior values match `RegularGridInterpolator` linear
  results to 1e-9 and the outside value equals the grid maximum.

### Requirement: Volume absorption coefficients

`thorp_absorption` SHALL return coefficients in dB/km that are positive
and strictly increasing with frequency across the 100 Hz – 1 kHz band
of interest, and `apply_volume_absorption` SHALL add `α·range/1000` dB
to a PL grid without modifying its input.

#### Scenario: Thorp grows with frequency

- **GIVEN** frequencies 100, 300, and 1000 Hz
- **WHEN** Thorp coefficients are evaluated
- **THEN** all are positive and each is larger than the previous.

### Requirement: Slice preparation collapses repeated profiles

`OceanSlice.prepare_for_pyram` SHALL pass PyRAM only the ranges at which
the water-column profile differs from the previous range point by more
than 1e-6 m/s at any depth (interpolation rounding is not a change), so a
range-independent slice yields a single profile and a range-dependent
slice keeps every distinct profile at its first range. The PE field
SHALL be unchanged by the collapse to within PyRAM's own matrix-refresh
rounding (measured ≤ 2e-3 dB anywhere on the grid, ~1e-4 dB at the
receiver line; the conformance test allows 5e-3 dB max, 5e-4 dB mean):
PyRAM re-runs its profile setup only when the march crosses a profile
range, and identical consecutive profiles produce identical matrices.

#### Scenario: Range-independent slice yields one profile

- **GIVEN** a slice whose sound-speed columns are all identical
- **WHEN** it is prepared for PyRAM
- **THEN** `rp_ss` has one entry at range 0 and `cw` one column.

#### Scenario: Collapse leaves the PE field unchanged

- **GIVEN** a range-dependent slice with runs of repeated profiles
- **WHEN** PyRAM is run on the collapsed arguments and on the
  uncollapsed arguments
- **THEN** the two PL grids agree to within 5e-3 dB everywhere and
  5e-4 dB on average.

### Requirement: Slice preparation tolerates interpolator depth noise

`OceanSlice.prepare_for_pyram` SHALL snap bathymetry points that
exceed the deepest sound-speed sample by at most 1 mm down onto the
SSP floor, so that floating-point noise from bilinear interpolation on
a seabed that coincides with the deepest SSP level cannot trip pyram's
depth-coverage validation (which would silently degrade the run to the
spherical fallback). Genuine coverage violations greater than 1 mm
SHALL be passed through unchanged so they still fail loudly.

#### Scenario: A 1e-12 m overshoot is snapped onto the SSP floor

- **GIVEN** a slice whose bathymetry equals the deepest SSP sample
  plus a sub-millimetre floating-point error
- **WHEN** the pyram argument dictionary is prepared
- **THEN** the maximum bathymetry depth equals the deepest SSP sample
  exactly and pyram's depth-coverage check passes.

#### Scenario: A genuine coverage violation is preserved

- **GIVEN** a slice whose bathymetry exceeds the deepest SSP sample by
  ten metres
- **WHEN** the pyram argument dictionary is prepared
- **THEN** the bathymetry is unchanged.


### Requirement: Seabed properties follow the slice

`OceanSlice.prepare_for_pyram` SHALL hand PyRAM a seabed property profile
at the first range point, at every range point where the sampled sediment
class (density, sound-speed ratio or attenuation) changes, and, when a
sediment sound-speed gradient is configured, wherever the seabed depth
enters a new `SEDIMENT_PROFILE_DEPTH_TOL_M` quantum. The half-space sound
speed at the seabed SHALL be the sound-speed ratio times the water sound
speed at the local seabed (not at the deepest grid level). With a gradient
`g` (`ocean.sediment.gradient`, presets from Hamilton 1979) the sediment
sound speed SHALL rise by `g` per metre of burial down to `layer_m` below
the seabed and be constant beneath. The last point of the seabed depth
axis SHALL remain at the deepest slice depth so the PE grid bottom is
unchanged by the packing.

#### Scenario: Uniform class without gradient

- **GIVEN** a slice with one sediment class and no gradient
- **WHEN** it is prepared for PyRAM
- **THEN** one seabed profile is emitted at range 0 whose sound speed is
  the ratio times the water speed at the seabed.

#### Scenario: Class boundary along the slice

- **GIVEN** a slice whose sediment class changes at some range
- **WHEN** it is prepared for PyRAM
- **THEN** a second profile is emitted at that range carrying the new
  density, attenuation and sound speed.

#### Scenario: Gradient below the seabed

- **GIVEN** a slice with a 1.3 1/s gradient over a 150 m layer
- **WHEN** it is prepared for PyRAM
- **THEN** the seabed sound speed rises by 1.3 m/s per metre from the
  seabed to 150 m below it and is constant beneath, and the PE field
  differs from the constant half-space field by more than 0.1 dB.
