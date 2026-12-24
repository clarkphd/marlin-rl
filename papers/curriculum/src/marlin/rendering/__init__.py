"""Rendering and visualisation.

Public API::

    from marlin.rendering import MarlinRenderer, save_gif
"""

from marlin.rendering.gif import collect_episode_gif, save_gif
from marlin.rendering.renderer import MarlinRenderer

__all__ = ["MarlinRenderer", "save_gif", "collect_episode_gif"]
