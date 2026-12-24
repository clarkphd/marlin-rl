"""Ocean layer — gridded 3-D environment models.

Public API::

    from marlin.ocean import create_ocean, OceanSlice
    ocean = create_ocean(cfg.ocean)
    sl = ocean.get_slice(start_xy, end_xy, resolution=10.0)
"""

from marlin.ocean.base import BaseOcean, OceanSlice
from marlin.ocean.factory import create_ocean

__all__ = ["BaseOcean", "OceanSlice", "create_ocean"]
