"""Entities — platforms, sources, sensors, and movement models.

Public API::

    from marlin.entities import create_source, create_platform
"""

from marlin.entities.factory import create_platform, create_source

__all__ = ["create_platform", "create_source"]
