# Curriculum paper: code, configurations and data

*Curriculum Reinforcement Learning for Passive Sonar Search* and Chapter 6 of
the thesis were produced with this folder. It holds:

| Folder | Holds |
|---|---|
| `experiments/paper_c/` | every script behind the numbers, tables and figures, and the checks against the paper: start with [its README](experiments/paper_c/README.md) |
| `experiments/paper_b/` | the training configurations and the training harness |
| `src/marlin/` | the simulator as it ran for the paper (MARLIN 3.1) |
| `experiments/paper_a/figures/` | figure helpers shared with the environment paper |
| `tests/` | the simulator's tests |

The shortest way in is the script one level up, run from the root of the
repository:

```bash
python papers/reproduce.py setup curriculum
python papers/reproduce.py pull curriculum
python papers/reproduce.py figures curriculum
python papers/reproduce.py check curriculum
```

For new work use the current version of MARLIN in the root of the repository. This
copy is kept so that the published results can be repeated, and is changed only
to keep it running.

The propagation models, rewards and search patterns are chosen by name in a
configuration file; `examples/configs/` has small ones to start from, and
[PARAMETERS.md](PARAMETERS.md) lists every physical constant with its source.

## Licence

MIT
