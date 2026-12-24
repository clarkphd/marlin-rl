"""Abstract base for propagation models."""

from __future__ import annotations

from abc import ABC, abstractmethod

from marlin.acoustics.result import PLResult
from marlin.ocean.base import OceanSlice


class PropagationBase(ABC):
    """Interface for all propagation models.

    Subclasses must implement :meth:`run`.
    """

    name: str = "base"

    @abstractmethod
    def run(
        self,
        ocean_slice: OceanSlice,
        frequency: float,
        source_depth: float,
        receiver_depth: float,
    ) -> PLResult:
        """Run the propagation model on a vertical slice.

        Parameters
        ----------
        ocean_slice
            2-D vertical cross-section of the ocean.
        frequency
            Source frequency (Hz).
        source_depth
            Source depth (m).
        receiver_depth
            Receiver / platform depth (m).

        Returns
        -------
        PLResult
        """
