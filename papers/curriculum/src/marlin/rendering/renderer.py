"""Main renderer — 3-panel (top-down · section · SSP) visualisation.

Instantiated lazily inside :class:`~marlin.env.marlin_env.MarlinEnv.render`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from marlin.acoustics.result import PLResult
    from marlin.config.schema import RenderConfig
    from marlin.env.state import EnvState

from marlin.rendering.panels import render_section, render_ssp, render_top_down


class MarlinRenderer:
    """Three-panel Matplotlib renderer for MARLIN environments.

    Panels
    ------
    1. **Top-down** – bathymetry background, trajectory, source, detections.
    2. **Section** – range–depth PL field, bathymetry fill, source/receiver.
    3. **SSP** – sound-speed profile at the source location.
    """

    def __init__(
        self, config: RenderConfig, render_mode: str | None = None
    ) -> None:
        self.config = config
        self.render_mode = render_mode
        self._fig = None
        self._axes = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(
        self,
        ocean=None,
        platform=None,
        source=None,
        pl_result: PLResult | None = None,
        state: EnvState | None = None,
        detections: list[tuple[float, float]] | None = None,
    ) -> np.ndarray:
        """Draw the current environment state and return an RGB array.

        Parameters
        ----------
        ocean
            The ocean model (provides domain size, grids).
        platform
            The platform entity (provides trajectory, depth).
        source
            The source entity (provides xy, depth).
        pl_result
            Latest propagation result (``None`` if not yet computed).
        state
            The current environment state snapshot.
        detections
            List of (x, y) positions where positive detections occurred.

        Returns
        -------
        np.ndarray
            HWC uint8 RGB image.
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if detections is None:
            detections = []

        # --- Build figure ---
        n_panels = len(self.config.panels)
        figw, figh = self.config.figsize
        fig, axes = plt.subplots(1, n_panels, figsize=(figw, figh), dpi=self.config.dpi)
        if n_panels == 1:
            axes = [axes]

        # --- Derive values from entities / state ---
        x_size = state.x_size if state is not None else 10_000.0
        y_size = state.y_size if state is not None else 10_000.0
        z_size = state.z_size if state is not None else 4_000.0

        # Trajectory from platform entity
        if platform is not None and hasattr(platform, "trajectory"):
            trajectory = platform.trajectory
        else:
            trajectory = np.empty((0, 2))

        # Source position from source entity
        if source is not None:
            source_xy = source.xy
            source_depth = source.depth
        else:
            source_xy = (0.0, 0.0)
            source_depth = 500.0

        # Platform depth from platform entity
        platform_depth = platform.depth if platform is not None else 100.0

        # Bathymetry grid from state
        bathy_grid = state.bathymetry_grid if state is not None else None
        x_vals = ocean.x_vals if ocean is not None else None
        y_vals = ocean.y_vals if ocean is not None else None

        # --- Panel 1: Top-down ---
        render_top_down(
            ax=axes[0],
            trajectory=trajectory,
            source_xy=source_xy,
            detections=detections,
            x_size=x_size,
            y_size=y_size,
            bathymetry_grid=bathy_grid if self.config.show_bathymetry else None,
            x_vals=x_vals,
            y_vals=y_vals,
        )

        # --- Panel 2: Section ---
        if n_panels >= 2:
            pl_grid = pl_result.pl_grid if pl_result is not None else None
            pl_ranges = pl_result.ranges if pl_result is not None else None
            pl_depths = pl_result.depths if pl_result is not None else None
            bathy_section = (
                pl_result.bathymetry_section
                if (pl_result is not None and hasattr(pl_result, "bathymetry_section"))
                else None
            )

            render_section(
                ax=axes[1],
                pl_grid=pl_grid if self.config.show_pl else None,
                ranges=pl_ranges,
                depths=pl_depths,
                bathymetry=bathy_section,
                source_depth=source_depth,
                receiver_depth=platform_depth,
            )

        # --- Panel 3: SSP ---
        if n_panels >= 3 and state is not None and state.ssp_grid is not None:
            depths_ssp, speeds_ssp = _extract_ssp_column(state, z_size)
            render_ssp(axes[2], depths_ssp, speeds_ssp)

        fig.tight_layout()

        # --- Rasterise ---
        fig.canvas.draw()
        buf = fig.canvas.buffer_rgba()
        rgb = np.asarray(buf)[:, :, :3].copy()
        plt.close(fig)
        return rgb

    def render_pil(
        self,
        ocean=None,
        platform=None,
        source=None,
        pl_result: PLResult | None = None,
        state: EnvState | None = None,
        detections: list[tuple[float, float]] | None = None,
    ) -> Image.Image:
        """Convenience wrapper returning a PIL Image."""
        rgb = self.render(
            ocean=ocean,
            platform=platform,
            source=source,
            pl_result=pl_result,
            state=state,
            detections=detections,
        )
        return Image.fromarray(rgb)

    def close(self) -> None:
        """Clean up any persistent resources."""
        self._fig = None
        self._axes = None


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _extract_ssp_column(state: EnvState, z_size: float = 4000.0):
    """Pull a single SSP profile from state for the SSP panel."""
    ssp = state.ssp_grid  # (Nx, Ny, Nz) or (Nz,) or None
    if ssp is None:
        return np.array([0, 100]), np.array([1500, 1500])

    if ssp.ndim == 1:
        depths = np.linspace(0, z_size, len(ssp))
        return depths, ssp

    if ssp.ndim == 3:
        ix = ssp.shape[0] // 2
        iy = ssp.shape[1] // 2
        col = ssp[ix, iy, :]
        depths = np.linspace(0, z_size, len(col))
        return depths, col

    # 2-D (range, depth) – take centre
    ix = ssp.shape[0] // 2
    col = ssp[ix, :]
    depths = np.linspace(0, z_size, len(col))
    return depths, col
