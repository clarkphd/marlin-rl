"""Acoustics — propagation models and transmission loss.

Public API::

    from marlin.acoustics import create_propagation, PLResult
    model = create_propagation(cfg.propagation)
    result = model.run(ocean_slice, freq=15.0, source_depth=500.0)
"""

from marlin.acoustics.factory import create_propagation
from marlin.acoustics.result import PLResult

__all__ = ["PLResult", "create_propagation"]
