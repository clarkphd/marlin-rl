"""Termination conditions for MARLIN3 episodes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from marlin.config.schema import TerminationConfig

if TYPE_CHECKING:
    from marlin.env.state import EnvState


class TerminationChecker:
    """Evaluate episode termination conditions.

    Returns a dict with keys explaining *why* the episode ended.

    Parameters
    ----------
    config
        Which endings are enabled.
    depth_limits
        Whether the surface and seabed endings apply. They belong to the
        volumetric (3-DOF) action set: a platform that cannot change depth
        cannot reach either limit by its own action.
    """

    def __init__(self, config: TerminationConfig, depth_limits: bool = True) -> None:
        self.config = config
        self.depth_limits = depth_limits

    def check(self, state: EnvState) -> dict[str, Any]:
        """Check all termination conditions.

        Returns
        -------
        dict
            ``{"terminated": bool, "reason": str, ...}``
        """
        cfg = self.config
        info: dict[str, Any] = {
            "terminated": False,
            "reason": "",
            "reached_source": False,
            "out_of_bounds": False,
        }

        # 1. Reached source
        if cfg.min_range_m > 0 and state.range_to_source < cfg.min_range_m:
            info["terminated"] = True
            info["reason"] = "reached_source"
            info["reached_source"] = True
            return info

        # 2. Battery exhausted
        if cfg.battery and state.battery_hours <= 0:
            info["terminated"] = True
            info["reason"] = "battery_exhausted"
            return info

        # 3. Out of bounds
        if cfg.out_of_bounds:
            pos = state.platform_position
            if pos[0] < 0 or pos[0] > state.x_size or pos[1] < 0 or pos[1] > state.y_size:
                info["terminated"] = True
                info["reason"] = "out_of_bounds"
                info["out_of_bounds"] = True
                return info
            # Surface and seabed (3-DOF). The platform is held at the local
            # seabed by its own depth clamp, so contact is z >= D(x, y).
            if self.depth_limits and len(pos) > 2:
                if pos[2] <= 0:
                    info["terminated"] = True
                    info["reason"] = "hit_surface"
                    return info
                seabed = state.z_size if state.seabed_depth is None else state.seabed_depth
                if pos[2] >= seabed:
                    info["terminated"] = True
                    info["reason"] = "hit_seafloor"
                    return info

        # 4. Max steps
        if cfg.max_steps is not None and state.step_count >= cfg.max_steps:
            info["terminated"] = True
            info["reason"] = "max_steps"
            return info

        return info
