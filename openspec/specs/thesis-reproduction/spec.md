# Thesis reproduction

Every figure, table and number of thesis Chapters 2, 4, 5 and 6 can be
rebuilt from this repository.

### Requirement: Parity with MARLIN3

**Status:** Built (`test_marlin3_parity.py`)

On the thesis search task the new code SHALL reproduce recorded MARLIN3
episodes: to rounding with spherical spreading and to 0.05 dB with one
parabolic equation field.

#### Scenario: Parity with MARLIN3

- **GIVEN** recorded MARLIN3 episodes
- **WHEN** they are replayed
- **THEN** positions, SNR, rewards and observations agree within those tolerances

### Requirement: One step per artefact

**Status:** Planned

Each figure, table and number SHALL be a registered step with declared
inputs and outputs, runnable alone.

#### Scenario: One step per artefact

- **GIVEN** the name of a Chapter 4 figure
- **WHEN** its step is run
- **THEN** the figure is written

### Requirement: Three depths of rebuild

**Status:** Planned

Each step SHALL rebuild from archived results, from re-evaluated policies,
or from retraining, as asked.

#### Scenario: Three depths of rebuild

- **GIVEN** archived runs
- **WHEN** the pipeline runs in archive mode
- **THEN** every artefact is rebuilt without training

### Requirement: Checked against the archive

**Status:** Planned

Rebuilt numbers SHALL be compared with the published ones and differences
reported.

#### Scenario: Checked against the archive

- **GIVEN** a rebuilt table
- **WHEN** the check runs
- **THEN** each cell matches or is listed

### Requirement: Chapter 5 analysis

**Status:** Planned

The sound speed and propagation analysis of Chapter 5 (ATL3) SHALL live in
this repository as a package with its own reproduction command.

#### Scenario: Chapter 5 analysis

- **GIVEN** the reanalysis inputs
- **WHEN** the Chapter 5 command runs
- **THEN** its figures are rebuilt

### Requirement: The thesis search with what a vehicle could know

**Status:** Built (`test_batched.py::test_search_by_arrival_with_heading_and_dive_actions`)

The scenario `thesis_search_deep_water.json` SHALL pose the search problem
of the thesis (one source, one vehicle, 112 heading-and-dive actions,
success on coming within 3 km) with observations a vehicle could form:
dead-reckoned position, its own heading, a signal-to-noise ratio only with
a detection, and a particle tracker's estimate. It SHALL run in the
batched environment, with straight legs and arrival as success.

#### Scenario: The thesis search with what a vehicle could know

- **GIVEN** a vehicle placed 1 km from the source
- **WHEN** one step passes
- **THEN** the episode ends in success
