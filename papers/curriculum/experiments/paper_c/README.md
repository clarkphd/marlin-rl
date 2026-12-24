# Paper C: code and data to check the results

This folder holds every script behind the numbers, tables and figures of Paper C (curriculum training for
sim-to-real transfer of an acoustic search policy), and the tools to check them against the submitted paper.
The simulator it uses is in `../../src/marlin`, as it ran for the paper apart from the changes under Provenance.

Three levels of checking are supported:

| Level | What it shows | Needs | Time |
| :--- | :--- | :--- | :--- |
| 1. Rebuild the numbers | every macro, table and figure of the paper follows from the stored records | the data archive | about 5 min |
| 2. Re-run benchmark episodes | the stored records follow from the shared policy weights and the simulator | the data archive | about 1 min per episode |
| 3. Retrain | the policies follow from the configurations | the data archive | days for one stage on one machine; weeks of CPU for all of them |

## Provenance

| Part | Origin |
| :--- | :--- |
| Simulator (`src/marlin`) and training configurations (`experiments/paper_b/configs`) | a snapshot of the code that ran, checked byte for byte against the copy on the cluster |
| These scripts | the versions behind the paper of 20 December 2026, with every location read from `paths.py` |
| Data archive | the benchmark records, policy weights and caches of the paper, packed on 22 December 2026 |

Five things in the simulator were changed for this release, and none changes a result when the inputs are in place:

- the folder of the sediment classes can be set with `MARLIN_SEDIMENT_DIR`;
- a missing sediment file is reported (it used to be replaced by deep-ocean clay without a word);
- a missing Copernicus Marine sign-in is reported in words;
- a missing profile set is reported before anything is downloaded, not after;
- the ideal oceans of Stage 0 find the seabed once for each column of water instead of at every depth. The fields are
  bit for bit the same, and an environment needs less than half the memory.

The training script also ends with an error when a run failed, where it used to report success.

Some docstrings name scripts of the training cluster (`hex/cur5_jobs.py`, `hex/hex_queue.py` and others). Those
scripts placed jobs on particular machines and are not included.

## Set-up

```bash
cd papers/curriculum/experiments/paper_c
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements-paperc.txt      # the exact versions that ran the checks below
uv pip install -e ../.. --no-deps              # the simulator, from this release
```

`requirements-paperc.txt` pins every package of the interpreter that produced the numbers (Python 3.12.11, macOS
arm64); it installs into an empty environment as written.

## Data

The data archive is four parts, about 5.2 GB compressed. `fetch_data.py` downloads them, checks each against
`SHA256SUMS`, unpacks them into place and checks every file against the manifest inside each part:

```bash
python fetch_data.py                   # or: python fetch_data.py --from <folder with the downloaded parts>
python fetch_data.py --check           # later: has anything changed since unpacking?
```

| Part | Unpacks into | Holds |
| :--- | :--- | :--- |
| `paperc_output.tar.gz` | `experiments/paper_c/output/` | benchmark records (every episode, with tracks), policy weights, analysis summaries |
| `paperc_cache.tar.gz` | `experiments/paper_c/cache/`, `experiments/paper_b/cache/` | the sound speed estimate sets and fields as installed for training and the benchmark |
| `paperc_record.tar.gz` | `experiments/paper_c/data/hex_record/` | the training record (evaluation histories, stage states) frozen on 22 Nov 2026 |
| `paperc_ch6build.tar.gz` | `experiments/paper_c/data/ch6_build/` | the record of the profile-set builder (reanalysis series, validation) |

Not in the archive, and not needed for levels 1 and 2:

- raw CMEMS GLORYS12 reanalysis downloads (`PAPERC_SSP_CACHE`): Copernicus Marine Service, product
  `GLOBAL_MULTIYEAR_PHY_001_030`; needed only to rebuild the profile sets from scratch;
- the forecast files of the forecast check (34 GB, `PAPERC_FORECAST`): Copernicus Marine Service, product
  `GLOBAL_ANALYSISFORECAST_PHY_001_024`; `paper_forecastcheck.py` reuses its stored results when they are absent;
- the GEBCO 2024 grid: only the site subsets in `cache/` are used.

Every location is set in `paths.py`; each can be moved with an environment variable listed there.

## Level 1: rebuild the numbers

```bash
python rebuild.py            # writes build/paper/: numbers_*.tex, figures/generated/
python verify.py             # compares build/paper/ with reference/paper/ (the submitted files)
```

`rebuild.py --list` shows each step and what it writes. `reference/paper/USED_BY_PAPER.txt` lists the 49 files the
paper loads; `verify.py` compares every macro by name and value, every generated table line by line, and the numbers
in each `*_numbers.json`. A difference in a
macro that the text never prints, or in the third decimal of a subfigure width (font rendering), is reported but is not a
failure.

A few macro scripts read numbers written by figure scripts of the earlier programme whose figures are not in this
paper; `rebuild.py` takes those from `reference/paper/` (listed as `UPSTREAM` in `rebuild.py`).

## Level 2: re-run benchmark episodes

The policy weights are in `output/benchmark_cur5_mismatch/models/` (each `.zip` with a `.json` naming the training
checkpoint it came from). Re-run some episodes of one policy and compare them with the stored record:

```bash
python benchmark_cur5_mismatch.py --model output/benchmark_cur5_mismatch/models/cur5_s3_seed45_final.zip \
    --label rerun_s3_seed45 --condition nominal --sites celtic_sea --episodes 3 --workers 3 --out build/rerun
python compare_rerun.py output/benchmark_cur5_mismatch/cur5_s3_seed45_final__nominal.json \
    build/rerun/rerun_s3_seed45__nominal.json
```

Episode `i` at a site is reset with a fixed seed, so a re-run meets the same start, source and water and should follow
the same track. Tested on 5 Dec 2026: six episodes re-run (a Stage 3 policy at the Celtic
Sea and ATL3, and space-aware infotaxis in the North Sea) matched the stored records exactly, track included, at 10 to
30 s per episode. The search patterns and the published reference methods re-run the same way
(`benchmark_cur5.py --method ...`, `benchmark_cur5_extra.py`, `benchmark_cur5_nested.py`).

## Level 3: retraining

With the data archive unpacked, one run trains on one machine:

```bash
python hex/run_registered.py -e cur5_s2 --seed 42            # run from this folder; --dry-run prints the configuration
```

- `hex/cur5_extra_experiments.json` names every run: its configuration, and the run it starts from;
- the configurations are `experiments/paper_b/configs/cur5_*.json`, with the environment
  `experiments/paper_b/env_config_prog_v2.json`;
- the training record in the archive (`data/hex_record/`) holds the evaluation history of every stage, to compare with.

The paper's runs took weeks on the Hex cluster of the University of Bath; its section on computing cost gives the hours.

## Layout

| Path | Holds |
| :--- | :--- |
| `paths.py` | every location the scripts read or write |
| `rebuild.py`, `verify.py` | level 1 |
| `compare_rerun.py` | level 2 |
| `fetch_data.py`, `pack_data.py`, `SHA256SUMS` | the data archive |
| `requirements-paperc.txt` | the Python environment |
| `paper_*.py`, `*_macros.py` | the macro files `numbers_*.tex` |
| `figures/` | the figure scripts |
| `benchmark_cur5*.py`, `belief_baselines.py`, `nested_search.py` | the held-out benchmark and the reference methods |
| `hex/` | the training launcher and the list of runs |
| `reference/paper/` | the macro files, tables and numbers of the submitted paper |

Docstrings of the scripts name the development locations: "the prog-v2 worktree" is `SIM` and `CACHE` in this
release, "the ch6-ssp worktree" is `CH6_BUILD`, and "the paper folder" is `PAPER` (see `paths.py`).
