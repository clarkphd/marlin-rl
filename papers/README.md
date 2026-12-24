# Figures and training of the papers

This folder holds the code and configurations behind each paper and the thesis,
and one script, `reproduce.py`, that pulls their data, draws their figures and
starts their training runs. The script needs only Python (3.10 or later) and,
if you have it, [uv](https://docs.astral.sh/uv/).

| Name | What it is | Folder |
|---|---|---|
| `environment` | *MARLIN: An Ocean Acoustic Environment for Reinforcement Learning* (thesis Chapter 4) | `environment/` |
| `curriculum` | *Curriculum Reinforcement Learning for Passive Sonar Search* (thesis Chapter 6) | `curriculum/` |
| `atl3` | *Atlantic Niño–Niña correlates with ocean sound speed variability and propagation loss* (thesis Chapter 5) | [its own repository](https://github.com/clarkphd/atl3-sound-speed-propagation) |
| `thesis` | every figure of the thesis, under the file names that the thesis uses | `thesis/` |

## Before you start

You need Python 3.10 or later and git. In a terminal:

```bash
python3 --version                                    # 3.10 or higher
git clone https://github.com/clarkphd/marlin-rl
cd marlin-rl
```

If `python` is not found, type `python3` in the commands below. Everything here runs from the
folder `marlin-rl`, and nothing needs to be activated.

## Quick start

These figures need nothing downloaded:

```bash
python papers/reproduce.py setup environment
python papers/reproduce.py figures environment action-space acoustic-validation reward
```

They arrive in `papers/output/environment/`. For the rest of a paper:

```bash
python papers/reproduce.py list environment      # every figure, and what each still needs
python papers/reproduce.py pull environment      # the stored results: trained policies, evaluations
python papers/reproduce.py figures environment   # draw all that can be drawn
python papers/reproduce.py check environment     # compare with the stored numbers
```

Use the same four commands with `curriculum`, `atl3` or `thesis`. `figures`
skips a figure whose inputs are missing and says how to get them. Name a figure
to draw only that one. Slow figures, which solve the propagation at every step, are drawn only by name or
with `--slow`.

## The figures of the thesis

```bash
python papers/reproduce.py setup thesis          # the Python environments that its chapters use
python papers/reproduce.py list thesis           # every figure by its number, and what it still needs
python papers/reproduce.py pull thesis           # the stored results
python papers/reproduce.py figures thesis        # draw all that can be drawn
python papers/reproduce.py figures thesis --slow # and the two slow ones
python papers/reproduce.py check thesis          # which of the thesis's files are drawn
```

The folder `papers/output/thesis/figures/` then has the layout and the file names of the
thesis's own `figures/` folder. To redraw the thesis with new results or another style, copy it
over that folder and build the thesis; its text needs no change. The diagrams are LaTeX files in
`thesis/diagrams`, which the thesis reads directly. They and some figures of Chapter 5 need a
LaTeX installation with TikZ.

Each figure is one line of the `thesis` entry in `papers.json`, which names the script and the
inputs. Chapter 2 and most of Chapters 4 and 6 are drawn at the thesis's size by the scripts in
`thesis/ch2`, `ch4` and `ch6`. The appendices of Chapter 4 and several figures of Chapter 6 are those of
the papers. Chapter 5 uses the scripts of the paper in `thesis/ch5` and the products of the ATL3
repository.

## Run the environment of the MARLIN paper

The configuration file printed in the paper is
`environment/examples/configs/atl3_search_task.json`. Once you have a Copernicus Marine account
and the GEBCO grid ([DATA.md](DATA.md), sections 1 to 3), this runs one episode of it:

```bash
python papers/reproduce.py try
```

Two smaller ones need no account:

```bash
python papers/reproduce.py setup environment
python papers/reproduce.py try papers/environment/examples/configs/minimal.json
python papers/reproduce.py try papers/environment/examples/configs/munk_pyram.json
```

## Training

```bash
python papers/reproduce.py train environment                             # the runs, their seeds and times
python papers/reproduce.py train environment atl3_cached_direct --seed 42
python papers/reproduce.py train curriculum stage --stage cur5_s2 --seed 42
```

New runs of the environment paper are written to `output/training/environment/`, apart from
the stored ones. `eval_history.csv` in each run holds the success rate at every
evaluation, to compare with the stored history of the same seed. An interrupted run continues from its last checkpoint
when it is started again. The curriculum took weeks on a cluster; one stage runs on
one machine.

## Data

**[DATA.md](DATA.md) goes through each source step by step**, from making the account to the
finished file.

| Input | Size | Where it comes from |
|---|---|---|
| Stored results of `environment` and `curriculum` | 1.9 GB and 5.2 GB | `pull` |
| ATL3 products | in its repository | `pull atl3` |
| GEBCO_2024 grid, sub-ice topography | 7.5 GB | [DATA.md, section 3](DATA.md#3-gebco-seabed-depth) |
| Copernicus Marine temperature and salinity | small | a free account: [DATA.md, section 1](DATA.md#1-copernicus-marine) |
| Seabed sediment classes (BST v2.0, HFEVA) | 74 MB | not redistributed here: [DATA.md, section 2](DATA.md#2-seabed-classes-of-the-us-navy) |
| Sound speed store, 1994 to 2021 | 58 GB | needed only to redraw the map of Chapter 5, whose stored drawing is used without it: [DATA.md, section 4](DATA.md#4-the-sound-speed-store-1994-to-2021) |

The stored results go in [one Zenodo record](https://zenodo.org/records/25519102). While that
page does not open, the record is not public yet, and `pull` cannot download them. `pull`
goes on from where it stopped when the connection drops. To use files that you
downloaded yourself: `pull <paper> --from FOLDER`.

Without the sediment classes the simulator uses deep-ocean clay and logs a
warning. The ATL3 training site is clay in that database, so its training runs do
not change. The shelf and shallow sites do need the database.

## Why each paper has its own environment

The papers used version 3 of MARLIN, and the current version is 4. Both are
imported as `marlin`, so they cannot share a Python environment. `setup` makes
one for each paper in `papers/.venvs/`. `MARLIN_PAPERS_VENVS` and
`MARLIN_PAPERS_DATA` move the environments and the data to another disk.

Drawn figures differ from the printed ones by a few pixels when the Times fonts
are not installed.

## Adding a paper

Add its folder here and an entry to `papers.json`: how to install it, where its data
is, and one line for each figure with the command that draws it. `reproduce.py`
needs no change.
