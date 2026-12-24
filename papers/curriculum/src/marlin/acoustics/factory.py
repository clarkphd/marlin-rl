"""Acoustics factory — create a propagation model from config.

Models are resolved by name through
:data:`marlin.registry.PROPAGATION_MODELS`. Built-ins register here;
external packages can register more via ``marlin.registry`` directly or a
``marlin3.plugins`` entry point, then be selected from config::

    {"propagation": {"model": "uacpy", "params": {"backend": "ram"}}}
"""

from __future__ import annotations

from marlin.acoustics.base import PropagationBase
from marlin.config.schema import PropagationConfig
from marlin.registry import PROPAGATION_MODELS


@PROPAGATION_MODELS.register("spherical")
def _build_spherical(config: PropagationConfig) -> PropagationBase:
    from marlin.acoustics.spherical import SphericalSpreading

    return SphericalSpreading()


@PROPAGATION_MODELS.register("pyram")
def _build_pyram(config: PropagationConfig) -> PropagationBase:
    from marlin.acoustics.pyram import PyRAMModel

    p = config.pyram
    return PyRAMModel(
        dr_coeff=p.dr_coeff,
        dz_coeff=p.dz_coeff,
        ndr=p.ndr,
        ndz=p.ndz,
        np_=p.np_,
        grid_reference_speed_ms=p.grid_reference_speed_ms,
        lyrw=p.lyrw,
        shallow_water_depth_m=p.shallow_water_depth_m,
        shallow_dr_coeff=p.shallow_dr_coeff,
        shallow_dz_coeff=p.shallow_dz_coeff,
    )


@PROPAGATION_MODELS.register("cupyram")
def _build_cupyram(config: PropagationConfig) -> PropagationBase:
    from marlin.acoustics.cupyram import CuPyRAMModel

    p = config.pyram
    return CuPyRAMModel(
        dr_coeff=p.dr_coeff,
        dz_coeff=p.dz_coeff,
        ndr=p.ndr,
        ndz=p.ndz,
        np_=p.np_,
        grid_reference_speed_ms=p.grid_reference_speed_ms,
        lyrw=p.lyrw,
    )


@PROPAGATION_MODELS.register("uacpy")
def _build_uacpy(config: PropagationConfig) -> PropagationBase:
    from marlin.acoustics.adapters import UacpyPropagation

    return UacpyPropagation(**config.params)


def create_propagation(config: PropagationConfig) -> PropagationBase:
    """Instantiate the propagation model named in *config*.

    Parameters
    ----------
    config
        The ``propagation`` section of a :class:`~marlin.config.schema.MarlinConfig`.

    Returns
    -------
    PropagationBase

    Raises
    ------
    ValueError
        If ``config.model`` is not a registered propagation model.
    """
    builder = PROPAGATION_MODELS.get(str(config.model))
    return builder(config)
