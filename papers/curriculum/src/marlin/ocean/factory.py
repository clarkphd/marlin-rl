"""Ocean factory — create an ocean from config.

Usage::

    from marlin.ocean import create_ocean
    ocean = create_ocean(cfg.ocean)
"""

from __future__ import annotations

from marlin.config.enums import OceanType
from marlin.config.schema import OceanConfig
from marlin.ocean.base import BaseOcean


def create_ocean(config: OceanConfig) -> BaseOcean:
    """Instantiate the appropriate ocean model from configuration.

    Parameters
    ----------
    config
        The ``ocean`` section of a :class:`~marlin.config.schema.MarlinConfig`.

    Returns
    -------
    BaseOcean
        Concrete ocean instance.

    Raises
    ------
    ValueError
        If ``config.type`` is not recognised.
    """
    otype = config.type

    if otype == OceanType.IDEALISED:
        from marlin.ocean.idealised import IdealisedOcean

        return IdealisedOcean(config)

    elif otype == OceanType.REAL:
        from marlin.ocean.real import RealOcean

        return RealOcean(config)

    elif otype == OceanType.MISMATCH:
        from marlin.ocean.mismatch import MismatchOcean

        return MismatchOcean(config)
    elif otype == OceanType.MULTISITE:
        from marlin.ocean.multisite import MultiSiteOcean

        return MultiSiteOcean(config)

    else:
        raise ValueError(f"Unknown ocean type: {otype!r}")
