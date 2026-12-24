"""Search and fix: error before and after the first detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def phases(result: dict[str, Any]) -> dict[str, Any]:
    """Split each traced episode of an evaluation at its first detection.

    Returns, with one entry per traced episode: the step of the first
    detection by any agent (-1 when there is none), the number of steps,
    the team's mean error at every step, the final error, and the fraction
    of steps after the first detection at which at least one agent held a
    detection.
    """
    first, length, errors, final, held = [], [], [], [], []
    for trace in result["traces"]:
        detected = np.asarray(trace["detected"], dtype=bool).any(axis=1)
        error = np.asarray(trace["error_m"], dtype=float).mean(axis=1)
        step = int(np.argmax(detected)) if detected.any() else -1
        first.append(step)
        length.append(error.size)
        errors.append(error)
        final.append(float(error[-1]))
        held.append(float(detected[step:].mean()) if step >= 0 else 0.0)
    return {
        "first_detection_step": np.array(first),
        "steps": np.array(length),
        "error_m": errors,
        "final_error_m": np.array(final),
        "detection_fraction_after_first": np.array(held),
    }


def plot_phases(
    results: dict[str, dict[str, Any]],
    out: str | Path,
    step_s: float,
    title: str = "",
    window_h: tuple[float, float] = (-6.0, 12.0),
) -> Path:
    """Error against time from the first detection, and how long each phase takes.

    ``results`` maps a label to an evaluation made with traces. An episode
    that has ended keeps its last error in the first panel, so the curves
    do not drop as finished episodes leave.
    """
    import warnings

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hours = step_s / 3600.0
    lags = np.arange(round(window_h[0] / hours), round(window_h[1] / hours) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    search, fix, labels = [], [], []
    for label, result in results.items():
        split = phases(result)
        rows = []
        for step, error in zip(split["first_detection_step"], split["error_m"], strict=True):
            if step < 0:
                continue
            at = np.clip(step + lags, 0, error.size - 1)
            row = error[at]
            row[step + lags < 0] = np.nan
            rows.append(row)
        found = split["first_detection_step"] >= 0
        if rows:
            table = np.array(rows) / 1000.0
            with warnings.catch_warnings():
                # Before the longest search begins there is nothing to average, and nothing to draw.
                warnings.filterwarnings("ignore", "All-NaN slice")
                middle = np.nanmedian(table, axis=0)
                low, high = np.nanpercentile(table, [25, 75], axis=0)
            (line,) = axes[0].plot(lags * hours, middle, lw=1.8, label=label)
            axes[0].fill_between(lags * hours, low, high, color=line.get_color(), alpha=0.2)
        search.append(split["first_detection_step"][found] * hours)
        fix.append((split["steps"][found] - split["first_detection_step"][found]) * hours)
        labels.append(f"{label}\n{int(found.sum())} of {found.size} detected it")
    axes[0].axvline(0.0, color="k", lw=0.8, ls=":")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Time from the first detection (h)")
    axes[0].set_ylabel("Localisation error (km), median and quartiles")
    axes[0].legend(fontsize=8)
    for axis, values, name in (
        (axes[1], search, "Time to the first detection (h)"),
        (axes[2], fix, "Time from first detection to the end (h)"),
    ):
        axis.boxplot(values, tick_labels=labels, showfliers=False)
        axis.set_ylabel(name)
        axis.tick_params(axis="x", labelsize=7)
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return Path(out)
