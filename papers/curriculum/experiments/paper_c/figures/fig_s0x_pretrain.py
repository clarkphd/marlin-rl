#!/usr/bin/env python3
"""Fig. ``fig:pretrain_site``: Stage 1 at each site after Stage 0 in the site water or in the homogeneous domain.

One row per site, three seeds per start. A filled circle is the Stage 1 step count at the promotion threshold of a run
that starts from the Stage 0 trained in the site water; an open circle is the run of the same seed that starts from the
Stage 0 of the homogeneous 3900 m domain. A triangle at the right edge is a run that ended at the 100 million step cap
without the threshold. Source: the s0x.json snapshot written by s0x_macros.py (run that first).

Writes figures/generated/s0x_pretrain.{pdf,png}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from style import CLASS_COLORS, INK, MUTED, apply_style, save  # noqa: E402
from cur5_macros import SITE_NAME, SITE_ORDER, SITE_REGIME  # noqa: E402
import s0x_macros as S  # noqa: E402

CAP_M = 100.0
DY = 0.2  # half the vertical offset between the two starts in a row


def main() -> int:
    apply_style()
    R = S.load(snapshot=False)
    fig = plt.figure(figsize=(3.45, 3.05))
    ax = fig.add_axes([0.365, 0.145, 0.60, 0.72])
    for i, site in enumerate(SITE_ORDER):
        col = CLASS_COLORS[SITE_REGIME[site]]
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#F4F4F4", lw=0, zorder=0)
        for k, (site_start, common_start) in enumerate(S.pairs(R, "s1", site)):
            for (thr, _, _), y, filled in ((site_start, i - DY, True), (common_start, i + DY, False)):
                jit = (k - 1) * 0.11
                ax.plot(thr or CAP_M, y + jit, marker="o" if thr else ">", ms=5.0, ls="none", mfc=col if filled else "white",
                        mec=col, mew=1.0, zorder=3, clip_on=False)
    ax.axvline(CAP_M, color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(2.2, CAP_M)
    ax.set_xticks([3, 10, 30, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(len(SITE_ORDER) - 0.5, -0.5)
    ax.set_yticks(range(len(SITE_ORDER)))
    ax.set_yticklabels([SITE_NAME[s] for s in SITE_ORDER])
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Stage 1 steps at the threshold (millions)")
    handles = [Line2D([], [], ls="none", marker="o", ms=5.0, mfc=INK, mec=INK, label="Stage 0 in the site water"),
               Line2D([], [], ls="none", marker="o", ms=5.0, mfc="white", mec=INK, label="Stage 0 in the homogeneous domain"),
               Line2D([], [], ls="none", marker=">", ms=5.0, mfc="white", mec=INK, label="No threshold in 100 million steps")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1, frameon=False, handletextpad=0.3,
               borderaxespad=0.0, labelspacing=0.25)
    ax.set_position([0.365, 0.145, 0.60, 0.66])
    save(fig, "s0x_pretrain", exts=("pdf", "png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
