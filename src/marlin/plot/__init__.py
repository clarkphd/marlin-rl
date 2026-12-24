"""Figures and animations (needs the ``plot`` extra)."""

from marlin.plot.episode import animate_episode, plot_training, record_episode
from marlin.plot.phases import phases, plot_phases

__all__ = ["animate_episode", "phases", "plot_phases", "plot_training", "record_episode"]
