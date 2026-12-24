"""GIF recording utilities for MARLIN environments."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    import numpy as np


def save_gif(
    frames: Sequence[Image.Image | np.ndarray],
    path: str | Path,
    fps: int = 10,
    loop: int = 0,
    optimise: bool = True,
) -> Path:
    """Save a list of frames as an animated GIF.

    Parameters
    ----------
    frames
        PIL Images or HWC uint8 numpy arrays.
    path
        Output file path (will create parent directories).
    fps
        Frames per second.
    loop
        Number of loops (0 = infinite).
    optimise
        Whether to optimise palette per frame.

    Returns
    -------
    Path
        The resolved output path.
    """
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pil_frames: list[Image.Image] = []
    for f in frames:
        if isinstance(f, np.ndarray):
            pil_frames.append(Image.fromarray(f))
        else:
            pil_frames.append(f)

    if not pil_frames:
        raise ValueError("No frames to save")

    duration_ms = int(1000 / fps)
    pil_frames[0].save(
        str(path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=loop,
        optimize=optimise,
    )

    return path


def collect_episode_gif(
    env,
    path: str | Path,
    policy=None,
    max_steps: int = 500,
    fps: int = 10,
    deterministic: bool = True,
) -> Path:
    """Run a full episode with optional policy and save a GIF.

    Parameters
    ----------
    env
        A ``MarlinEnv`` (or any Gymnasium env with ``render_mode="rgb_array"``).
    path
        Output GIF file path.
    policy
        Optional SB3 policy (must have ``predict(obs)``).  If *None* the
        environment's action space is sampled uniformly.
    max_steps
        Maximum episode length.
    fps
        Output GIF frame rate.
    deterministic
        Whether to use deterministic actions from the policy.

    Returns
    -------
    Path
        The saved GIF path.
    """
    import numpy as np

    frames: list[Image.Image] = []
    obs, info = env.reset()

    for _ in range(max_steps):
        frame = env.render()
        if frame is not None:
            if isinstance(frame, np.ndarray):
                frames.append(Image.fromarray(frame))
            else:
                frames.append(frame)

        if policy is not None:
            action, _ = policy.predict(obs, deterministic=deterministic)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            # Capture final frame
            frame = env.render()
            if frame is not None:
                if isinstance(frame, np.ndarray):
                    frames.append(Image.fromarray(frame))
                else:
                    frames.append(frame)
            break

    return save_gif(frames, path, fps=fps)
