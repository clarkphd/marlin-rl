"""The vehicle motion and two observations of the policy, as coded (Paper C, Fig. "actionobs").

A schematic: no result is drawn. Every value is read from the simulator source and the configurations as run (the
prog-v2 worktree) or computed from them with the formulas of the source; the script stops if a value read differs from
the value the drawing assumes.

The shallow-water pitch panel and the seabed observation panel are no longer drawn (the text gives the shallow-water
pitch reduction as a parameter); their values are still computed, so numbers_paper_figactionobs.tex is unchanged.

(a) The heading step, plan view: one arrow per heading, each one step long, the heading step dtheta marked
    (entities/movement.py, Discrete3D: headings = linspace(0, 2 pi, n_directions, endpoint=False)).
(b) The pitch step, side view: the seven pitch actions of one step in water of dive_reference_depth_m or more, the
    pitch step dphi marked; vertical scale exaggerated VERT_EXAG times so that the 3 degree steps can be seen
    (entities/platform.py, take_step: displacement = orientation x speed x dt).
(c) The signal-to-noise ratio observation: observation/components.py, normalise(snr, "snr") in extract_history, with the
    range of constants.NORM_BOUNDS["snr"]; the detection threshold is platform.sensor.threshold_db.
(d) The battery observation against elapsed time: normalise(battery_hours, "battery") in extract_battery, the battery
    falling by dt / 3600 h a step (entities/platform.py). The time axis is generalised: T_max (the battery life, e.g.
    120 h) and the onset of the fall (T_max minus the upper bound of the battery range, e.g. 96 h) as examples.

Revision of 26 Nov 2026: the dotted line of (d) is named "Depletion risk onset" in place of "Onset" alone, which did
not say what begins there. The plotted value is unchanged: the battery observation, one until the onset and zero at
T_max.

Revision of 6 Dec 2026: the movement panels are kept general. The heading step is named Delta psi, as in the text;
the grey fan of the reduced vertical travel in shallow water and its legend are no longer drawn in (b), since that
is one parameter given in the text. In (c) the upper bound is named SNR_max, and in (d) the onset is named T_max -
T_b and the panel is the battery depletion risk observation. Sub-captions name the dive angle step. Values and
macros unchanged.

Writes figures/generated/paper_actionobs.{pdf,png}, the panels paper_actionobs_{a,b,snr,battery}.{pdf,png},
paper_actionobs_panels.tex (the subfigures with their sub-captions; paper_actionobs_panels_motion.tex and
paper_actionobs_panels_obs.tex hold the same subfigures as two groups) and numbers_paper_figactionobs.tex (macros,
prefix fao) in the manuscript folder.
Run: python experiments/paper_c/figures/fig_paper_actionobs.py
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

from style import COLORS, INK, OUT, PAPER_C, TEXT_WIDTH_IN, apply_style, save, save_panels  # noqa: E402

NAME = "paper_actionobs"
SIM = paths.SIM     # the simulator and configurations as run
SRC = SIM / "src" / "marlin"
MACROS = OUT.parents[1] / "numbers_paper_figactionobs.tex"
BLUE = COLORS["primary"]
DASH, DOT = (0, (4, 2)), (0, (1, 1.6))
SHALLOW_EXAMPLE_M = 300.0       # panel (b): example water depth for the reduced vertical travel (half of 600 m)
SHALLOW_GREY = "#9a9a9a"
VERT_EXAG = 3.0                 # panel (b): vertical scale exaggeration, so that a 3 degree pitch step is visible

SHALLOW_SITE = "north_sea"      # macros only (faoShallow*): the shallow-water pitch panel is no longer drawn
SECTION_SITE = "nw_australia"   # macros only (faoSection*): the seabed observation panel is no longer drawn
SECTION_START_M, SECTION_HEADING = (4000.0, 34000.0), 12      # heading index 12 of 16: 270 degrees from east, due south


def grab(path: Path, pattern: str, cast=float):
    m = re.search(pattern, path.read_text(), flags=re.M)
    if not m:
        raise SystemExit(f"{path.name}: pattern not found: {pattern}")
    return cast(m.group(1))


def design() -> dict:
    """Every value of the drawing, read from the source and the configurations as run."""
    env = json.loads((SIM / "experiments/paper_b/env_config_prog_v2.json").read_text())
    stages = json.loads((SIM / "experiments/paper_b/configs/cur5_s4a.json").read_text())["curriculum"]["stages"]
    plat = [s["env_overrides"]["platform"] for s in stages]
    assert all(p == plat[0] for p in plat), "the vehicle limits differ between stages"
    mv = env["platform"]["movement"]
    assert (mv["type"], mv["degrees_of_freedom"]) == ("discrete", 3)
    d = {
        "speed": float(env["platform"]["velocity_ms"]), "dt": float(env["time_step_s"]),
        "battery_h": float(env["platform"]["battery_hours"]), "n_headings": int(mv["n_directions"]),
        "pitch_deg": sorted({abs(float(a)) for a in mv["dive_angles_deg"]} - {0.0}),       # Discrete3D canonical form
        "threshold_db": float(env["platform"]["sensor"]["threshold_db"]),
        "start_depth": float(env["platform"]["random_depth_m"]),
        "margin_top": float(plat[0]["min_depth_m"]), "margin_bottom": float(plat[0]["min_altitude_m"]),
        "pitch_ref": float(plat[0]["movement"]["dive_reference_depth_m"]),
        "h_min": float(env["observation"]["depth_min_m"]),
    }
    assert env["observation"]["environment_encoding"] == "fixed" and "reference_depth_m" not in env["observation"]
    assert not any("norm_ranges" in s["env_overrides"].get("observation", {}) for s in stages)
    d["h_0"] = grab(SRC / "config/schema.py", r"reference_depth_m: float = Field\(([0-9.]+),")
    envpy = SRC / "env/marlin_env.py"
    d["section_n"] = grab(envpy, r"SEABED_SECTION_SAMPLES = (\d+)", int)
    d["section_fraction"] = grab(envpy, r"SEABED_SECTION_FRACTION = ([0-9.]+)")
    d["start_fraction"] = grab(envpy, r"^PLATFORM_SHALLOW_FRACTION = ([0-9.]+)")
    const = (SRC / "constants.py").read_text()
    for key in ("snr", "battery"):
        m = re.search(rf'"{key}": BoundedRange\(\s*([-0-9._]+),\s*([-0-9._]+),', const)
        d[f"{key}_range"] = (float(ast.literal_eval(m.group(1))), float(ast.literal_eval(m.group(2))))
    # the source lines the drawing rests on
    plat_py, comp_py = (SRC / "entities/platform.py").read_text(), (SRC / "observation/components.py").read_text()
    assert "displacement[2] *= self.vertical_scale()" in plat_py
    assert "return min(1.0, max(water, 0.0) / self.dive_reference_depth_m)" in plat_py
    assert "headings = np.linspace(0, 2 * np.pi, n_directions, endpoint=False)" in (SRC / "entities/movement.py").read_text()
    assert "np.clip(np.log(d / reference_depth_m) / np.log(depth_min_m / reference_depth_m), -1.0, 1.0)" in comp_py
    assert "return np.clip((value - lo) / (hi - lo + 1e-12), 0.0, 1.0)" in comp_py
    assert "r = np.linspace(0.0, length, self.SEABED_SECTION_SAMPLES)" in envpy.read_text()
    # the pitch angles are whole multiples of one pitch step (0, +-1, +-2, +-3 steps), as panel (b) labels them
    step = d["pitch_deg"][0]
    assert np.allclose(d["pitch_deg"], step * np.arange(1, len(d["pitch_deg"]) + 1)), d["pitch_deg"]
    assert d["battery_range"][0] == 0.0, "the battery observation is remaining hours over the upper bound of its range"
    return d


def pitch_tips(d: dict, water: float, z0: float) -> list[tuple[float, float, float, float]]:
    """(signed pitch in degrees, horizontal travel, depth after the step, depth change) of the seven pitch actions."""
    travel = d["speed"] * d["dt"]
    scale = min(1.0, max(water, 0.0) / d["pitch_ref"])                    # Platform.vertical_scale
    shallowest, deepest = d["margin_top"], water - d["margin_bottom"]      # Platform.depth_band
    out = []
    for a in [-p for p in reversed(d["pitch_deg"])] + [0.0] + d["pitch_deg"]:
        z = min(max(z0 + travel * np.sin(np.deg2rad(a)) * scale, shallowest), deepest)
        out.append((a, travel * np.cos(np.deg2rad(a)), z, z - z0))
    return out


def seabed_input(h, d: dict):
    return np.clip(np.log(np.maximum(h, d["h_min"]) / d["h_0"]) / np.log(d["h_min"] / d["h_0"]), -1.0, 1.0)


def arrow(ax, p, q, color=INK, lw=0.9, head=6.0):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=head, shrinkA=0, shrinkB=0),
                annotation_clip=False)


def bare(ax):
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main() -> int:
    apply_style()
    d = design()
    sys.path.insert(0, str(PAPER_C))
    import paper_sites

    models = paper_sites.site_models()
    travel = d["speed"] * d["dt"]
    step_h = d["dt"] / 3600.0
    n = d["n_headings"]
    dtheta, dphi = 360.0 / n, d["pitch_deg"][0]

    # ---------------------------------------------------------------- values kept for the macros (no longer drawn)
    deep_water = d["pitch_ref"]                                # any depth of 600 m or more gives the same travel
    z_deep = min(d["start_depth"], d["start_fraction"] * deep_water)
    tips_deep = pitch_tips(d, deep_water, z_deep)
    shallow_water = float(np.rint(np.median(models[SHALLOW_SITE]["depth"])))
    z_shallow = min(d["start_depth"], d["start_fraction"] * shallow_water)
    tips_shallow = pitch_tips(d, shallow_water, z_shallow)
    dz_sh = [abs(t[3]) for t in tips_shallow if t[0] > 0]

    m = models[SECTION_SITE]
    f = RegularGridInterpolator((m["x"], m["y"]), m["depth"], method="linear", bounds_error=False, fill_value=None)
    x_size, y_size = float(m["x"][-1]), float(m["y"][-1])
    heading = 2 * np.pi * SECTION_HEADING / n
    length = d["section_fraction"] * min(x_size, y_size)
    r_s = np.linspace(0.0, length, d["section_n"])
    h_s = np.asarray(f(np.column_stack([np.clip(SECTION_START_M[0] + r_s * np.cos(heading), 0.0, x_size),
                                         np.clip(SECTION_START_M[1] + r_s * np.sin(heading), 0.0, y_size)])), float)
    z_veh = min(d["start_depth"], d["start_fraction"] * h_s[0])

    # the battery observation, step by step as the simulator computes it
    lo_b, hi_b = d["battery_range"]
    b, hours, value, first, end = d["battery_h"], [0.0], [], None, None
    value.append(float(np.clip((b - lo_b) / (hi_b - lo_b + 1e-12), 0.0, 1.0)))
    for i in range(1, int(d["battery_h"] / step_h) + 10):
        b -= step_h                                                        # Platform.take_step
        v = float(np.clip((b - lo_b) / (hi_b - lo_b + 1e-12), 0.0, 1.0))
        hours.append(i * step_h)
        value.append(v)
        if first is None and v < 1.0:
            first = i
        if b <= 0:
            end = i
            break
    t_max = d["battery_h"]
    onset = t_max - hi_b                                                   # the observation is one until hi_b hours remain
    assert onset < first * step_h <= onset + step_h, (onset, first * step_h)

    # ---------------------------------------------------------------- the figure: one row of four panels
    LEG = 0.0                                                  # in, 6 Dec 2026: no legend under (b) (was 0.30, 1 Dec 2026)
    W, H = TEXT_WIDTH_IN, 1.52 + LEG
    fig = plt.figure(figsize=(W, H))

    def rect(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    # (a) the heading step, plan view: the arrows to scale, one step long
    R = 0.50                                                   # in, one step on the page (26 Nov 2026: 0.56 to set (a) and (b) side by side)
    ax_a = fig.add_axes(rect(0.03, 0.18 + LEG, 2 * R + 0.72, 2 * R + 0.10))
    ax_a.axis("off")
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    for k in range(n):
        h = 2 * np.pi * k / n
        arrow(ax_a, (0, 0), (travel * np.cos(h), travel * np.sin(h)), lw=0.9, head=5.5)
    ax_a.plot(0, 0, marker="o", ms=3.4, color=INK, zorder=5)
    s_a = travel / R                                           # metres per inch
    ax_a.set_xlim(-travel - 0.05 * s_a, travel + 0.67 * s_a)
    ax_a.set_ylim(-travel - 0.05 * s_a, travel + 0.05 * s_a)
    ax_a.set_aspect("equal")
    ax_a.add_patch(Arc((0, 0), 1.3 * travel, 1.3 * travel, theta1=0, theta2=dtheta, color=BLUE, lw=1.0))
    ax_a.text(1.10 * travel, 0.20 * travel, f"$\\Delta\\psi$\n(e.g. {dtheta:g}°)", ha="left", va="center", color=BLUE,
              linespacing=1.15)
    # 1 Dec 2026 (review of 29 Nov): north marked; heading index 0 points east and the y axis points north
    arrow(ax_a, (1.30 * travel, 0.55 * travel), (1.30 * travel, 0.98 * travel), lw=0.9, head=5.5)
    ax_a.text(1.38 * travel, 0.76 * travel, "North", ha="left", va="center")

    # (b) the pitch step, side view: the seven pitch actions of one step in deep water, vertical scale exaggerated
    L = 0.98                                                   # in, one step of horizontal travel on the page (was 1.08)
    ax_b = fig.add_axes(rect(2.02, 0.18 + LEG, L + 0.62, 2 * R + 0.10))
    ax_b.axis("off")
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    # 6 Dec 2026: the grey fan for an example shallow depth is no longer drawn (the depth scaling is a parameter in the text)
    for a, dx, _, dz in tips_deep:
        arrow(ax_b, (0, 0), (dx, -VERT_EXAG * dz), lw=0.9, head=5.5)   # depth down the page
    ax_b.plot(0, 0, marker="o", ms=3.4, color=INK, zorder=5)
    s_b = travel / L
    ax_b.set_xlim(-0.05 * s_b, travel + 0.57 * s_b)
    half = (2 * R + 0.10) / 2 * s_b
    ax_b.set_ylim(-half, half)
    ax_b.set_aspect("equal")
    up = next(t for t in tips_deep if np.isclose(t[0], -dphi))  # the first climbing action: depth change < 0
    ang = np.rad2deg(np.arctan2(-VERT_EXAG * up[3], up[1]))     # its drawn angle
    ax_b.add_patch(Arc((0, 0), 1.3 * travel, 1.3 * travel, theta1=0, theta2=ang, color=BLUE, lw=1.0))
    ax_b.text(1.06 * travel, 0.5 * (-VERT_EXAG * up[3]), f"$\\Delta\\phi$\n(e.g. {dphi:g}°)", ha="left", va="center",
              color=BLUE, linespacing=1.15)
    yb_top = -VERT_EXAG * min(t[3] for t in tips_deep)                 # the highest arrow tip
    arrow(ax_b, (-0.02 * s_b, 0.45 * yb_top), (-0.02 * s_b, 1.0 * yb_top), lw=0.9, head=5.5)
    ax_b.text(0.04 * s_b, 0.80 * yb_top, "Up", ha="left", va="center")

    # (c) the signal-to-noise ratio observation
    lo, hi = d["snr_range"]
    ax_c = fig.add_axes(rect(4.24, 0.42, 1.08, 0.98))
    snr = np.linspace(-22, 45, 671)   # 6 Dec 2026: spans the widened axis
    ax_c.plot(snr, np.clip((snr - lo) / (hi - lo + 1e-12), 0.0, 1.0), color=BLUE, lw=1.6, zorder=3)
    ax_c.plot([d["threshold_db"]] * 2, [0, 1.0], color=INK, lw=0.8, ls=DASH, zorder=2)
    ax_c.text(d["threshold_db"] - 0.8, 0.62, "Detection\nthreshold", ha="right", va="bottom", linespacing=1.1, fontsize=7)   # 6 Dec 2026: left of the line, above the curve, small enough to clear the axis
    # 1 Dec 2026 (review of 29 Nov): the observation limit (upper bound of the range) labelled
    ax_c.plot([hi, hi], [0, 1.0], color=INK, lw=0.8, ls=DOT, zorder=2)          # 6 Dec 2026: the cap marked as the onset of (d) is
    ax_c.text(hi, 1.04, f"$\\mathrm{{SNR}}_{{\\max}}$\n(e.g. {hi:g} dB)", ha="center", va="bottom", linespacing=1.1)
    ax_c.set_xlim(-22, 45)   # 6 Dec 2026: room left of the threshold line for its label
    ax_c.set_xticks([-10, 0, 10, 20, 30, 40])
    ax_c.set_ylim(0, 1.42)
    ax_c.set_yticks([0, 0.5, 1])
    ax_c.spines["left"].set_bounds(0, 1)
    ax_c.set_xlabel("Signal-to-noise ratio (dB)", labelpad=1)
    ax_c.set_ylabel("Normalised observation", labelpad=2)
    bare(ax_c)

    # (d) the battery observation against elapsed time, T_max and the onset as examples
    ax_d = fig.add_axes(rect(5.83, 0.42, 1.02, 0.98))
    hh, vv = np.asarray(hours), np.asarray(value)
    keep = hh <= t_max + 1e-9
    ax_d.plot(np.append(hh[keep], t_max), np.append(vv[keep], 0.0), color=BLUE, lw=1.6, zorder=3)
    ax_d.plot([onset, onset], [0, 1.0], color=INK, lw=0.8, ls=DOT, zorder=2)
    ax_d.text(onset - 3, 0.04, f"$T_{{\\max}} - T_{{\\mathrm{{b}}}}$\n(e.g. {onset:g} h)", ha="right", va="bottom", linespacing=1.1)
    ax_d.set_xlim(0, 1.06 * t_max)                               # room to the right of T_max for its dotted line
    ax_d.spines["bottom"].set_bounds(0, t_max)
    # 1 Dec 2026 (review of 29 Nov): the time axis in hours with a tick every 24 h; T_max named above its end
    ax_d.set_xticks(np.arange(0, t_max + 1e-9, 24.0))
    ax_d.plot([t_max, t_max], [0, 1.0], color=INK, lw=0.8, ls=DOT, zorder=2)   # T_max, marked as the onset is
    ax_d.text(t_max + 0.06 * t_max, 1.04, f"$T_{{\\max}}$ (e.g. {t_max:g} h)", ha="right", va="bottom")
    ax_d.set_ylim(0, 1.42)
    ax_d.set_yticks([0, 0.5, 1])
    ax_d.spines["left"].set_bounds(0, 1)
    ax_d.set_xlabel("Elapsed time (h)", labelpad=1)
    ax_d.set_ylabel("Normalised observation", labelpad=2)
    bare(ax_d)

    save(fig, NAME, exts=("pdf", "png"))

    # invisible marks give the panels one height, so that the subfigures align in the manuscript
    def marks(ax, top, bottom):
        xc = ax.get_position().x0 + ax.get_position().width / 2
        return [fig.text(xc, yy / H, ".", alpha=0.0, fontsize=1) for yy in (top, bottom)]

    top, bot = H - 0.02, 0.02
    top_o = H - LEG - 0.02          # (c), (d) form their own figure: one height between them, without the legend room of (b)
    top_m = (0.18 + LEG) + 2 * R + 0.10 + 0.04    # (a), (b): just above the axes, which hold every arrow and label
    sizes = save_panels(fig, [("a", [ax_a] + marks(ax_a, top_m, bot)), ("b", [ax_b] + marks(ax_b, top_m, bot)),
                              ("snr", [ax_c] + marks(ax_c, top_o, bot)), ("battery", [ax_d] + marks(ax_d, top_o, bot))], NAME)

    caps = {"a": "Heading step.",              # 26 Nov 2026: sub-captions as short as possible; views in the caption
            "b": "Dive angle step.",
            "snr": "\\acs{snr} observation.",
            "battery": "Battery depletion risk observation."}
    tex = ["% generated by experiments/paper_c/figures/fig_paper_actionobs.py; do not edit"]
    keys = list(caps)
    for k in keys:
        end_ = "\\hfill" if k != keys[-1] else ""
        tex.append(f"  \\begin{{subfigure}}[t]{{{sizes[k][0]:.3f}in}}\\centering\n"
                   f"    \\includegraphics{{figures/generated/{NAME}_{k}.pdf}}\n"
                   f"    \\caption{{{caps[k]}}}\\label{{fig:actionobs_{k}}}\n"
                   f"  \\end{{subfigure}}{end_}")
    (OUT / f"{NAME}_panels.tex").write_text("\n".join(tex) + "\n")
    print("wrote", OUT / f"{NAME}_panels.tex")
    # 26 Nov 2026: the same subfigures in two files, for the manuscript to set the vehicle motion and the observations
    # as two figures; labels unchanged
    for part, part_keys in (("motion", ("a", "b")), ("obs", ("snr", "battery"))):
        rows = ["% generated by experiments/paper_c/figures/fig_paper_actionobs.py; do not edit"]
        for k in part_keys:
            rows.append(f"  \\begin{{subfigure}}[t]{{{sizes[k][0]:.3f}in}}\\centering\n"
                        f"    \\includegraphics{{figures/generated/{NAME}_{k}.pdf}}\n"
                        f"    \\caption{{{caps[k]}}}\\label{{fig:actionobs_{k}}}\n"
                        f"  \\end{{subfigure}}" + ("" if k == part_keys[-1] else
                                                  # one text column, two panels side by side
                                                  "\\hfill"))
        (OUT / f"{NAME}_panels_{part}.tex").write_text("\n".join(rows) + "\n")
        print("wrote", OUT / f"{NAME}_panels_{part}.tex")

    # ---------------------------------------------------------------- macros and a record of the drawn values
    dz_deep = [abs(t[3]) for t in tips_deep if t[0] > 0]
    M = {
        "faoSectionKm": f"{length / 1e3:g}", "faoSectionSpacingKm": f"{r_s[1] / 1e3:.2f}", "faoSectionAhead": str(d["section_n"] - 1),
        "faoSectionDepthFirstM": f"{h_s[0]:.0f}", "faoSectionDepthMinM": f"{h_s.min():.0f}",
        "faoSectionInputFirst": f"{seabed_input(h_s[0], d):.2f}", "faoSectionInputMax": f"{seabed_input(h_s.min(), d):.2f}",
        "faoShallowDepthM": f"{shallow_water:g}", "faoShallowStepMaxM": f"{max(dz_sh):.1f}", "faoDeepStepMaxM": f"{max(dz_deep):.0f}",
        "faoPitchHorizontalMinM": f"{min(t[1] for t in tips_deep):.0f}",
        "faoThresholdInput": f"{(d['threshold_db'] - lo) / (hi - lo):.2f}",
        "faoBatteryFirstStep": str(first), "faoBatteryEndStep": str(end),
    }
    lines = ["% Generated by experiments/paper_c/figures/fig_paper_actionobs.py; do not edit by hand.",
             "% Values of the schematic of the action set and the policy inputs (fig:actionobs), from the source and configurations as run."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(M.items())]
    MACROS.write_text("\n".join(lines) + "\n")
    print("wrote", MACROS)
    rec = {"design": d, "deep": tips_deep, "shallow": {"water_m": shallow_water, "start_depth_m": z_shallow, "tips": tips_shallow},
           "section": {"site": SECTION_SITE, "start_m": SECTION_START_M, "heading_index": SECTION_HEADING, "length_m": length,
                       "range_m": r_s.tolist(), "depth_m": h_s.tolist(), "input": seabed_input(h_s, d).tolist(), "vehicle_depth_m": z_veh},
           "battery": {"first_step_below_one": first, "end_step": end, "onset_h": onset, "t_max_h": t_max},
           "drawing": {"heading_step_deg": dtheta, "pitch_step_deg": dphi, "vertical_exaggeration_b": VERT_EXAG},
           "macros": M}
    (OUT / f"{NAME}_numbers.json").write_text(json.dumps(rec, indent=1, default=float) + "\n")
    print("wrote", OUT / f"{NAME}_numbers.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
