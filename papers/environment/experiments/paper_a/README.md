# Experiments of the system paper

Everything behind the figures, tables and trained policies of
*MARLIN: An Ocean Acoustic Environment for Reinforcement Learning*
(IEEE Journal of Oceanic Engineering, submitted): the training runs, the
evaluations made after training, the nine-site comparison of the three
propagation settings, the solver checks and the figure code.

One command line drives all of it:

```bash
python -m experiments.paper_a list       # the steps, what each makes and what it needs
python -m experiments.paper_a status     # where things are read and written; what can run now
```

## Quick start

```bash
cd papers/environment              # in a clone of MARLIN; every command here runs from this folder
pip install -e ".[dev]"            # Python 3.10 to 3.13; the base install is enough to train and evaluate

python -m experiments.paper_a status                   # what is present, what is missing and how to get it
python -m experiments.paper_a run fig-acoustic-validation   # one step that needs nothing downloaded
python -m experiments.paper_a train atl3_cached_direct --seed 42 --dry-run   # show a training run without starting it
```

Run the commands from `papers/environment`. `papers/reproduce.py`, one level up, wraps them for each figure of the paper. Each step is also a plain module
with its own options: `python -m experiments.paper_a run <step> --help`.

## What a step needs

| Input | What it is | How to get it |
|---|---|---|
| `policies` | The ten trained policies (`atl3_cached_direct`, seeds 42 to 51) and the one Range-dependent policy (`atl3_perstep_gebco`, seed 42) | Train them (`train`, below), or unpack the runs archived with the paper and point `MARLIN_PAPER_A_RESULTS` at them |
| `gebco-global` | The global GEBCO_2024 grid, sub-ice topography, netCDF, 7.5 GB (doi:10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f) | Download from <https://www.gebco.net>; point `MARLIN_GEBCO` at the file |
| `gebco-atl3` | The seabed around the ATL3 site, cut from the global grid | `run fetch-gebco-atl3` |
| `sediment-map`, `sediment-map-global` | The BST v2.0 / HFEVA sediment classes of the seabed: `stitched_data.npy` (the sites) and `bst2_5min.npz` (the world map figure) | Not redistributed here. Put the files in a folder and point `MARLIN_SEDIMENT_DIR` at it. Training at ATL3 does not need them |
| `cmems-atl3`, `cmems-atl3-wide` | Copernicus Marine daily temperature and salinity about ATL3, July 2022 to June 2026 | `run fetch-cmems` (free Copernicus Marine account; `copernicusmarine login`) |
| `reference-codes` | The COUPLE07 solution of the benchmark wedge (Ocean Acoustics Library) | Build COUPLE07, run its test case 2 and put `COUPLE.TL` in `<reference codes>/couple/run_test2/` |

Shipped in the repository: `inputs/atl3_train_tb.npz`, the 179 daily
sound-speed profiles at ATL3 that training draws from and their median
(SHA-256 `c904e4e2…6a6605`, checked by the tests), and the configurations of
every run (`training/configs`, `verification/configs`,
`benchmarks/env_config.json`). Training the Range-independent policies needs
nothing else.

The nine-site steps download each site's temperature and salinity field on
first use, so they need the Copernicus Marine account as well.

## Where things go

Everything stays inside `experiments/paper_a` unless an environment variable
moves it (`paths.py` is the only place locations are defined):

| Variable | Holds | Default |
|---|---|---|
| `MARLIN_PAPER_A_RESULTS` | training runs, `<run>/seed_<n>/...` | `experiments/paper_a/results` |
| `MARLIN_PAPER_A_OUTPUT` | figures, table rows and intermediate data | `experiments/paper_a/output` |
| `MARLIN_PAPER_A_CACHE` | the GEBCO subset | `experiments/paper_a/cache` |
| `MARLIN_GEBCO` | the global GEBCO_2024 netCDF file | `<cache>/GEBCO_2024_sub_ice_topo.nc` |
| `MARLIN_SEDIMENT_DIR` | the sediment classes | `src/marlin/data/assets` |
| `MARLIN_PAPER_A_REFERENCE_CODES` | builds of the reference codes | `experiments/paper_a/tools` |
| `MARLIN_CACHE_DIR` | the library's own cache (Copernicus Marine downloads) | `~/.cache/marlin` |
| `MARLIN_PAPER_A_PAPER_DIR` | optional manuscript directory: figures are also copied to `<dir>/figures`, table rows to `<dir>/tables` | unset |

## Training

```bash
python -m experiments.paper_a train atl3_cached_direct --dry-run     # configuration, seeds, and what is already stored
python -m experiments.paper_a train atl3_cached_direct --seed 42     # one seed
python -m experiments.paper_a train atl3_cached_direct               # seeds 42 to 51, one after another
```

| Run | Propagation setting | Seeds | Steps | Training rate in the paper, and the time it implies for 2×10⁸ steps (Table VII) |
|---|---|---|---|---|
| `atl3_cached_direct` | Range-independent: flat 4924 m seabed, median profile, 15 Hz | 42 to 51 | 2×10⁸ each | 3.7 to 4.6×10³ steps/s, 12 to 15 h |
| `atl3_perstep_gebco` | Range-dependent: a solve over the GEBCO seabed at every step | 42 | 10⁸ | 222 steps/s, 10.4 days |
| `atl3_spherical_rate` | Spherical spreading (timing only; no policy from it is used) | 42 | 3×10⁶ | 8.7×10³ steps/s, 6.4 h |

The times in the last column are the paper's projection from the training
rate, not the elapsed time of a run. A run also evaluates 100 episodes every
10⁶ steps, and some of the stored seeds were trained side by side: by their own
records the ten Range-independent seeds took 14.5 to 28.3 h each, and the
Range-dependent run took 8.0 days for its 10⁸ steps
(`python experiments/dashboard.py --root <results>` prints these).

The settings are those of the paper's task table (Table VI): PPO, two hidden
layers of 256 with tanh, eight environments, rollouts of 4096 steps per
environment, batch 256, five epochs, discount 0.95, learning rate 3.29×10⁻⁴,
entropy coefficient 0.00184, and 100 fixed evaluation episodes every 10⁶
steps. `tests/test_paper_a_experiments.py` holds the configuration to those
values. `--dry-run` compares the environment a run would build with the one
recorded beside a stored run and lists any difference.

A run writes `<results>/<run>/seed_<n>/stage_0_<run>/`: the final policy
`model.zip`, `checkpoints/ckpt_<steps>_steps.zip` every 5×10⁶ steps,
`eval_history.csv`, `rollout_history.csv` and `env_config.effective.json`
(the environment exactly as built). A seed that has finished is not trained
again; an interrupted one resumes from its last checkpoint.

### The stored runs

`MANIFEST.sha256` lists the SHA-256 of every file of the two runs behind the
paper (921 files). With the runs in place:

```bash
python -m experiments.paper_a manifest        # 921 of 921 files match ...
```

Three things about how those runs were made that the code alone does not show:

1. **Resumed in legs.** No seed was trained to 2×10⁸ steps in one go. Seed
   42 was trained to 10⁸ steps, resumed to 1.5×10⁸ and resumed again to
   2×10⁸; seeds 43 to 51 were trained to 1.5×10⁸ and resumed to 2×10⁸ (seed 51
   was restarted once more on the way). The
   files `model_150M.zip` (and `model_100M.zip` for seed 42) and their
   `stage_state_*.json` are the ends of the earlier legs. `train` reaches
   2×10⁸ in one leg.
2. **Seabed table.** The ten Range-independent policies were trained (5 to 11
   September 2026) before version 3.1.1 of the library restored the published
   geoacoustic table of the seabed (see `CHANGELOG.md`). The policies
   themselves, and every evaluation made after training, are used with the
   released code, and the released code reproduces those evaluations exactly.
   The periodic evaluations recorded *during* training (`eval_history.csv`,
   the learning curve) were computed with the earlier table: for seed 42 the
   last one records success 0.94 and mean reward 914.67, and the released
   code gives success 0.94 and mean reward 925.71 on the same 100 episodes.
   Training again with the released code therefore gives policies that are
   not bit-identical to the stored ones.
3. **Range-dependent run.** `atl3_perstep_gebco` was trained from 14 to 22
   September 2026, across the restoration of the table (3.1.1) and the
   correction of the sediment map's latitude (3.1.3). The paper takes its
   training rate from this run and reports no policy from it.

## Steps

`list` prints the 39 steps with what each makes, what it needs and whether it
is light (seconds to a few minutes) or heavy. They fall into six kinds:

| Kind | Steps | Subpackage |
|---|---|---|
| Data | `fetch-gebco-atl3`, `fetch-cmems` | `data/` |
| Verification of the parabolic-equation solver | `verify-pe-reference`, `verify-pe-wedge` | `verification/` |
| Fidelity of the three settings at nine sites | `fidelity-sites`, `fidelity-relief`, `fidelity-convergence`, `fidelity-checks`, `fidelity-ri-deepest` | `fidelity/` |
| Benchmarks | `bench-geometry-scaling`, `bench-training-rate`, `bench-memory` | `benchmarks/` |
| Evaluation of the trained policies | `eval-strategies`, `eval-strategies-depth`, `eval-strategies-rd`, `eval-sensitivity`, `eval-environment-differences`, `eval-transfer-sites`, `eval-median-policy-sites` | `evaluation/` |
| Figures | `fig-*` | `figures/` |

```bash
python -m experiments.paper_a run eval-strategies                 # one step in full
python -m experiments.paper_a run eval-strategies --n-episodes 12 --names lawnmower spiral   # a quick subset
python -m experiments.paper_a run-all --light                     # light steps in full; heavy ones redrawn from stored results
python -m experiments.paper_a run-all                             # everything whose inputs are present, in order
```

Heavy steps store their results (JSON and NPZ under the output directory),
and most can rebuild their figures and table rows from them in seconds; `list`
shows the option (`--collect`, `--figures-only`, `--draw`, ...). Run one heavy
step at a time: the timing steps need an idle machine, and a training run
uses every core through its eight environments.

Evaluation episodes are fixed by seed: the 100 test episodes are seeds 7000
to 7099, and the episode of the learning and three-dimensional figures is
seed 60. Timings (`bench-*`, `fig-performance-benchmarks`) depend on the
machine; the paper's are from an Apple M4 (`benchmarks/hardware.py` records
the machine beside each measurement).

## Paper figures and tables

Output paths are relative to the output directory. Figures are written as PDF
and PNG. Figure numbers are those of the December 2026 manuscript.

| In the paper | Step | Output |
|---|---|---|
| Fig. 3, ocean data at the deep-water site | `fig-env-inputs` | `env_inputs/site_bathymetry.pdf`, `voxel_volume.pdf` |
| Fig. 4, seabed sediments | `fig-global-sediment-classes` | `global_sediment_classes.pdf` |
| Fig. 5, detection model | `fig-detection-model` | `detection_model/` |
| Fig. 7, action set | `fig-action-space` | `action_space/dof_heading.pdf`, `dof_vertical.pdf` |
| Fig. 8, detection as the AUV approaches a source | `fig-time-sequenced-pd` | `time_sequenced_pd/` |
| Fig. 9, solver against the RAM reference case | `fig-acoustic-validation` | `acoustic_validation/pl_comparison.pdf`, `log_error.pdf` |
| Fig. 10, fidelity at nine sites | `fidelity-sites`, then `fig-fidelity` | `app_fidelity_sites_all.pdf` |
| Fig. 11, performance | `bench-geometry-scaling`, then `fig-performance-benchmarks` | `performance_benchmarks/` |
| Fig. 12, learning curve and rollouts | `fig-atl3-learning` | `atl3_cached/` |
| Fig. 13, path of each strategy; Fig. 14, arrival and success | `eval-strategies`, then `fig-atl3-strategies` | `atl3_strategies/` |
| Fig. 15, the median policy at nine sites | `fig-transfer-sites-3d` | `transfer_sites_3d/` |
| Table of the task configuration | `train --dry-run` | `training/configs/*.json` |
| Table of the training cost | `bench-training-rate` | `training_rates.json` |
| Table of the median policy at nine sites | `eval-median-policy-sites` | `transfer_sites/transfer_median_rows.tex` |
| Table of the search strategies | `eval-strategies`, `eval-strategies-depth` | `atl3_strategies/strategies.json`, `strategies_rows.tex` |

Figs. 1, 2, 6 and S25 are drawn in the manuscript (TikZ), not by code.

| In the supplement | Step | Output |
|---|---|---|
| Fig. S1, site map | `fig-site-map` | `app_site_map.pdf` |
| Fig. S2, sediment gradient test | `fig-fidelity-gradient-test` | `fidelity/app_fidelity_gradient_test.pdf` |
| Figs. S3 to S5, sediment, profiles and one slice of each site | `fig-fidelity-env` | `fidelity/app_fidelity_env_sediment.pdf`, `app_fidelity_env_profiles.pdf`, `app_fidelity_slice_tl.pdf` |
| Fig. S6, effect of flattening the seabed | `fidelity-relief`, then `fig-fidelity` | `app_fidelity_relief.pdf` |
| Fig. S7, shelf-break test | `fig-fidelity-shelf-test` | `fidelity/app_fidelity_shelf_test_nw_australia.pdf` |
| Fig. S8, solver against reference solutions | `verify-pe-reference` | `verification/pe_reference_canonical.pdf` |
| Fig. S9, benchmark wedge | `verify-pe-wedge` | `verification/wedge.pdf` |
| Figs. S10 and S11, distribution of the difference, and difference against range | `fig-fidelity` | `app_fidelity_hist.pdf`, `app_fidelity_quad.pdf` |
| Figs. S12 to S20, slices of each site | `fig-fidelity` | `app_multislice_<site>.pdf` |
| Fig. S21, return against arrival time | `fig-reward` | `reward/return_vs_arrival.pdf` |
| Fig. S22, strategies over the GEBCO seabed | `eval-strategies-rd`, then `fig-atl3-strategies-rd` | `atl3_strategies_rd/` |
| Figs. S23 and S24, the ten policies over the GEBCO seabed | `fig-atl3-ri-in-rd` | `atl3_ri_in_rd/` |
| Tables of the fidelity medians, parts, medium-sand and deepest-seabed cases | `fidelity-sites`, `fidelity-checks`, `fidelity-ri-deepest` | `fidelity_sites/*_rows.tex` |
| Table of the distance of each site from the training scenario | `eval-environment-differences` | `transfer_sites/site_differences_rows.tex` |
| Table of the ten policies at each site | `eval-transfer-sites` | `transfer_sites/transfer_sites_rows.tex` |
| Table of the frequency and profile sensitivity | `eval-sensitivity` | `atl3_sensitivity/sensitivity_rows.tex` |

The remaining steps (`fig-atl3-trajectory-3d`, `fig-case-propagation` and the
site panels of `eval-transfer-sites` and `eval-median-policy-sites`) draw figures
of earlier versions of the paper. Tables whose layout is typed in the manuscript
take their numbers from the rows above.

## What has been checked

- The configuration: the tests hold the training configuration, the action
  and observation spaces, the reward terms and the shipped profile pool to
  the values the paper states, and (when the stored runs are present) check
  the runs against the manifest, the policies against the environment the
  package builds, and that environment against the one recorded with each
  run.
- The numbers: every light step, and the redraw of every heavy step that has
  one, was run from this package against the stored runs. Every data file
  and every table row it wrote is byte-identical to the one the paper was
  built from (the two solver-check records differ only in their run times
  and file paths). The figures show the same content; some PDF files differ
  in bytes or by one pixel of page size.
- The strategy evaluation: lawnmower, spiral, the ten policies and the ten
  policies with the signal-to-noise observation zeroed were run again on the
  first twelve test episodes; all 264 episode records equal the stored ones.
- Not run again in full for the release, because of their cost: the complete
  100-episode evaluations, the nine-site transfer, the convergence study and
  the training runs themselves.

## Layout

```
experiments/paper_a/
├── cli.py, __main__.py   the command line
├── registry.py           the table of steps and inputs (the only place that names them)
├── paths.py              every location, and the environment variables that move them
├── runs.py               reading the stored training runs
├── manifest.py           MANIFEST.sha256 of the stored runs
├── sites.py              the nine comparison sites
├── style.py, sections.py, stats.py, numerics.py   shared figure style, sections, statistics, helpers
├── training/             run.py and configs/ (one JSON per run, one base environment)
├── data/                 GEBCO subset and Copernicus Marine downloads
├── inputs/               the shipped profile pool
├── verification/         solver against reference solutions
├── fidelity/             the three settings at nine sites
├── benchmarks/           timings and memory
├── evaluation/           the policies after training
└── figures/              figure code
```

## Data sources

- Temperature and salinity: E.U. Copernicus Marine Service Information,
  Global Ocean Physics Analysis and Forecast
  (`GLOBAL_ANALYSISFORECAST_PHY_001_024`; datasets
  `cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m` and
  `cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m`),
  doi:10.48670/moi-00016. The shipped profile pool is derived from this
  product.
- Bathymetry: GEBCO Compilation Group (2024), GEBCO 2024 Grid,
  doi:10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f.
- Reference codes: the Ocean Acoustics Library, <https://oalib-acoustics.org>.
