# Metrics and pictures

Every command here needs the `plot` extra, which the installation in the
[guide](getting-started.md) includes. They work on localisation scenarios with one source,
such as `two_auv_localisation.json`.

## Compare search strategies

```bash
marlin evaluate examples/scenarios/two_auv_localisation.json --policy random --policy greedy --episodes 64 --out results.json --plot phases.png
```

Every policy meets the same sources and starting positions. The command prints:

| Name | Meaning |
|---|---|
| `success` | Share of episodes that met the scenario's success condition, plus or minus one standard error |
| `steps` | Mean length of an episode, with the unsuccessful ones at their full length |
| `steps when successful` | Mean length of the successful episodes only |
| `error` | Mean distance between the estimated and the true position of the source at the end, in metres |
| `return` | Mean sum of the rewards |

Multiply steps by `time_step_s` of the scenario for the time in seconds. Read
`steps when successful` together with `success`: a strategy that only finds near sources looks
fast.

`results.json` holds these means, their standard errors (names that end in `_se`), every single
episode, and more:

| Name | Meaning |
|---|---|
| `belief_spread_m` | How uncertain the vehicles' own trackers are |
| `own_position_error_m` | How far the vehicles are from where they think they are |
| `transmissions_per_step`, `messages_delivered` | Messages sent per vehicle and step, and the share that arrived |

`phases.png` splits the searches at the first detection: the error before and after it, the time
to reach it, and the time from there to the end.

A trained policy is compared in the same way: `--policy runs/demo/policy.pt`.

## Watch one search

```bash
marlin animate examples/scenarios/two_auv_localisation.json --policy greedy --seed 1 --out search.gif
```

![Two vehicles locate a source](images/search.gif)

- **Left:** the map. Red is where a vehicle can detect the source; small dots are where its
  tracker thinks the source could be; black lines are messages.
- **Top right:** the signal-to-noise ratio above the detection threshold, over range and depth.
- **Bottom right:** each vehicle's error in locating the source.

`--seed` chooses the episode, and `--every 4` draws one step in four, which is quicker. Name the
file `search.mp4` for a smaller, sharper video; that needs [ffmpeg](https://ffmpeg.org).

## Draw training curves

```bash
marlin train examples/scenarios/two_auv_localisation.json --out runs/demo --steps 400000 --envs 256 --batched --rollout 64
marlin curves runs/demo --out training.png
```

Success rate, episode length and final error against training steps. Name several run folders to
compare them. This short run only shows the commands at work; the README gives a full one.

## Draw how sound spreads

```bash
marlin field examples/scenarios/search_deep_water.json --model ram --frequency 50 --source-depth 500 --out loss.png
```

## In Python

`marlin.baselines.evaluate` returns the numbers as a dictionary. `marlin.plot` has
`record_episode`, `animate_episode`, `plot_phases` and `plot_training`.
`examples/train_search.py` shows how to score a policy on a scenario of the `search` task, which
`marlin evaluate` does not run.
