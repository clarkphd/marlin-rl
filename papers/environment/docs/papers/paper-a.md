# The system paper

*MARLIN: An Ocean Acoustic Environment for Reinforcement Learning*
(IEEE Journal of Oceanic Engineering, submitted).

The code behind the paper's figures, tables and trained policies is the
package `experiments/paper_a`. Its
[README](https://github.com/clarkphd/marlin-rl/blob/main/papers/environment/experiments/paper_a/README.md)
is the reference: what each step needs, which step makes which figure and
table, how the stored training runs were made, and what was checked for the
release. This page is the short version.

## The command line

Run from the repository root:

```bash
python -m experiments.paper_a list       # the steps, what each makes and what it needs
python -m experiments.paper_a status     # where things are read and written; what can run now
python -m experiments.paper_a run <step> [--help]
python -m experiments.paper_a run-all --light
```

## Training

```bash
python -m experiments.paper_a train atl3_cached_direct --dry-run    # show the run without starting it
python -m experiments.paper_a train atl3_cached_direct --seed 42    # one seed, 2e8 steps
```

| Run | Propagation setting | Seeds |
|---|---|---|
| `atl3_cached_direct` | Range-independent (the ten policies of the paper) | 42 to 51 |
| `atl3_perstep_gebco` | Range-dependent, a solve over the GEBCO seabed at every step | 42 |
| `atl3_spherical_rate` | Spherical spreading (timing only) | 42 |

The configurations are `experiments/paper_a/training/configs/*.json`: one base
environment (`env_atl3.json`) and one file for each run, in the curriculum
format described in [Training configuration](../config/training.md).

## Inputs

- Training the Range-independent policies needs only what the repository
  ships (the pool of 179 daily sound-speed profiles at the ATL3 site).
- The steps over real seabeds need the global GEBCO_2024 grid
  (`MARLIN_GEBCO`), and the steps that read ocean fields need a free
  Copernicus Marine account.
- The evaluation steps need the trained policies: train them, or point
  `MARLIN_PAPER_A_RESULTS` at the runs archived with the paper and check
  them with `python -m experiments.paper_a manifest`.

## Tests

`tests/test_paper_a_experiments.py` holds the training configuration, the
action and observation spaces, the reward terms and the shipped profile pool
to the values the paper states. With the stored runs present it also checks
them against the manifest and against the environment the package builds.
