"""Platforms: anything with a position, from a moored buoy to an aircraft."""

from marlin.platforms.actions import ACTIONS, ActionMap
from marlin.platforms.behaviour import BEHAVIOURS, Behaviour
from marlin.platforms.dynamics import DYNAMICS, Dynamics
from marlin.platforms.navigation import NAVIGATORS, Navigator
from marlin.platforms.placement import PLACEMENTS, Placement
from marlin.platforms.platform import Platform, Tone
from marlin.platforms.state import Command, VehicleState

__all__ = [
    "ACTIONS",
    "BEHAVIOURS",
    "DYNAMICS",
    "NAVIGATORS",
    "PLACEMENTS",
    "ActionMap",
    "Behaviour",
    "Command",
    "Dynamics",
    "Navigator",
    "Placement",
    "Platform",
    "Tone",
    "VehicleState",
]
