"""MARLIN training dashboard.

A read-only view over the artefacts the training harness writes
(``eval_history.csv``, ``stage_state.json``, ``env_config.effective.json``,
``eval_episodes/``): live progress, curriculum stage chains with promotion
gates, training curves with episode playback, and an environment
visualiser that states which acoustic propagation setting a run uses.

Serve it with ``marlin dashboard`` (see :mod:`marlin.dashboard.server`),
or use :mod:`marlin.dashboard.core` programmatically.
"""

from marlin.dashboard.core import Run, TrainingRun, collect_training_runs, discover, load_run

__all__ = ["Run", "TrainingRun", "collect_training_runs", "discover", "load_run"]
