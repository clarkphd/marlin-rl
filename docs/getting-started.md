# First steps

From an empty computer to a trained search policy and a figure of the thesis. You type each
command into a terminal; no knowledge of Python is needed. Nothing here needs an account or
downloaded ocean data.

## 1. Open a terminal and get the tools

You need **Python 3.10 to 3.13** and **git**.

- **macOS**: open the app *Terminal*. Install [Homebrew](https://brew.sh), then type
  `brew install python@3.12 git`.
- **Windows**: install [WSL](https://learn.microsoft.com/windows/wsl/install) and open
  *Ubuntu*, then follow the line for Linux. The figures of the papers were made on macOS and
  Linux, and are not tested on Windows itself.
- **Linux (Ubuntu, Debian)**: type `sudo apt install python3 python3-venv git`.

Check them. Both should answer with a version number:

```bash
python3 --version
git --version
```

## 2. Download and install MARLIN

```bash
git clone https://github.com/clarkphd/marlin-rl.git
cd marlin-rl
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[pe,rl,sb3,plot,data]"
```

The third line makes a private folder for MARLIN's packages, and the fourth switches it on: your
prompt then starts with `(.venv)`. **Every time you open a new terminal, type
`cd marlin-rl` and `source .venv/bin/activate` again.** The last line downloads a few minutes' worth of packages.
On Linux it includes about 5 GB for NVIDIA graphics cards. Without such a card, leave them out:

```
pip install -e ".[pe,rl,sb3,plot,data]" --extra-index-url https://download.pytorch.org/whl/cpu
```

## 3. Draw how sound spreads

```bash
marlin field examples/scenarios/search_deep_water.json --model ram --frequency 50 --source-depth 500 --out loss.png
```

It answers `ram: ... s, written to loss.png`. Open the picture: dark and light show how much
quieter a sound from 500 m depth is at each distance and depth.

## 4. Let vehicles act in an ocean

```bash
marlin check examples/scenarios/two_auv_localisation.json --steps 50
```

This builds the scenario in that file, moves its vehicles with random actions for 50 steps and
prints what each one sees, what it is told in advance and what the reward was.

Now watch two vehicles that search with a purpose:

```bash
marlin animate examples/scenarios/two_auv_localisation.json --policy greedy --seed 1 --out search.gif
```

Open `search.gif` in a browser. [Metrics and pictures](metrics-and-pictures.md) explains what it
shows, and how to compare search strategies.

## 5. Train a search policy

```bash
python examples/train_search.py
```

A vehicle learns to find a source of sound that it can hear but whose direction it does not
know. Tables of numbers scroll past while it trains; `ep_rew_mean`, the reward of an episode,
should rise. After about ten minutes two lines compare the trained policy with random movement on
the same new episodes. In two
tests the trained policy found the source in 67 % and 82 % of episodes, and random movement in
12 % and 13 %; yours will differ as well.

The task is small on purpose. The policies of the MARLIN paper search a larger, real ocean and
trained for 200 million steps.

## 6. Change something

A scenario is one text file. Copy it, open the copy in any editor, and change
`"level_db": 190.0`, the loudness of the source, to `180.0`. Then check it and train on it:

```bash
cp examples/scenarios/first_search.json my_search.json
marlin check my_search.json --steps 50
python examples/train_search.py --scenario my_search.json --out runs/my_search
```

The [README](../README.md#change-a-scenario) shows the whole file with other changes to try, and
[settings.md](settings.md) lists every setting. `marlin parts` lists everything that a scenario can name. To add your own ocean, sensor,
propagation model or reward, go on with [extending.md](extending.md).

## 7. Draw figures of the papers

```bash
python papers/reproduce.py setup environment
python papers/reproduce.py figures environment action-space acoustic-validation reward
```

The figures are in `papers/output/environment/`. The [papers page](../papers/README.md) goes on to the
figures of every thesis chapter, the training runs and the configuration file printed in the
MARLIN paper; [papers/DATA.md](../papers/DATA.md) gets the ocean data.

## When something goes wrong

| Message | What to do |
|---|---|
| `command not found: marlin` | Switch the environment on: `source .venv/bin/activate`, in the folder `marlin-rl` |
| `externally-managed-environment` | The same: `pip` ran outside `.venv` |
| `No module named venv` | Linux: `sudo apt install python3-venv` |
| `requires a different Python` | `python3 --version` must be 3.10 to 3.13; make `.venv` again with, for example, `python3.12 -m venv .venv` |
| Strange errors about files that start with `._` | The folder is on a USB disk in exFAT format; move it to the computer's own disk |
| Copernicus Marine does not know this computer | [papers/DATA.md, section 1](../papers/DATA.md#1-copernicus-marine) |
