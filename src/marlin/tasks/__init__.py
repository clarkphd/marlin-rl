"""Tasks: what the agents are asked to do, observe and are rewarded for."""

from marlin.tasks.base import TASKS, AgentView, StepOutcome, Task
from marlin.tasks.composed import ComposedTask
from marlin.tasks.localise import LocaliseTask
from marlin.tasks.observations import OBSERVATIONS, ObservationTerm
from marlin.tasks.rewards import REWARDS, RewardTerm
from marlin.tasks.search import SearchTask

__all__ = [
    "OBSERVATIONS",
    "REWARDS",
    "TASKS",
    "AgentView",
    "ComposedTask",
    "LocaliseTask",
    "ObservationTerm",
    "RewardTerm",
    "SearchTask",
    "StepOutcome",
    "Task",
]
