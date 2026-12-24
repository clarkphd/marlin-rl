"""Autonomous nested search (Branch et al. 2018, PlanRob; Mason et al. 2020, PlanRob, Algorithms 3 and 4) as a
reference strategy for the held-out benchmark: the spiral is centred on the domain, profiles are taken only during the
spiral, and one survey depth is used afterwards.

Branch et al. automate the three-phase nested survey of German et al. (2008) for hydrothermal plumes:
  1. a spiral with vertical profiles until the maximum of one profile reaches the threshold;
  2. one "dynamic lawnmower" in each of four quadrants about the bin corner nearest the detection, at the depth of
     the strongest reading of that profile; a track line ends when its last sections are below the threshold and not
     increasing, and a lawnmower ends when a whole line stays below the threshold;
  3. after each survey, a local maximum of the survey bins (all 8 neighbours lower) and its neighbours are surveyed
     by a lawnmower at one third of the spacing, recursively down to final_spacing; every maximum is investigated
     before the next dynamic lawnmower; with no survey left the spiral resumes, and a detection outside the searched
     area starts a new set.

The signal is the received SNR of a step with a detection and 0 otherwise (as GradientPolicy), not capped. The
threshold is the detection threshold, so any detection triggers phase 2. Choices where the papers are silent or
inconsistent:
  - Algorithm 2 of Branch offsets the start by cos(along) and sin(across), which is zero for its own arguments; the
    start is taken half a spacing into the quadrant (x + cos(across) s/2), as its figures show.
  - "Monotonically decreasing" sections: non-increasing, as SHOULD END TRANSECT of Mason et al. (a run of zero
    readings below the threshold ends the line).
  - A local maximum needs all 8 neighbours surveyed and lower (a bin at the edge of a partial survey is not a maximum).
  - A track line ends at a quadrant edge, at the domain margin or after twice its expected steps.
  - "Not explored": the detection lies outside the bounding box (grown by half a spacing) of every survey so far.
"""
from __future__ import annotations

import math

import numpy as np

from marlin.baselines.policies import BasePolicy, _closest_heading_action, env_platform_xy
from marlin.baselines.patterns import SpiralPolicy

S_DEFAULT = 5657.0     # the paper's track spacing (benchmark_cur5.SPACING_M)


class _Line:
    """One straight track line from (x, y0) along +/-y to y1, cut into sections of length *sec*."""

    def __init__(self, x: float, y0: float, y1: float, sec: float, dynamic: bool):
        self.x, self.y0, self.y1, self.sec, self.dynamic = x, y0, y1, sec, dynamic
        self.sgn = 1.0 if y1 >= y0 else -1.0
        self.length = abs(y1 - y0)
        self.section, self.data, self.cur = 0, [], []      # data: list of section means; cur: readings of the open section
        self.maxval, self.done, self.steps = 0.0, False, 0
        self.started = False
        self.end_y = y0

    def progress(self, y: float) -> float:
        return (y - self.y0) * self.sgn


class _Survey:
    """A lawnmower: dynamic (one quadrant, Branch Algorithm 2) or nested (fixed rows over a 3 x 3 block of bins)."""

    def __init__(self, kind: str, spacing: float, level: int, x0: float, x1: float, y0: float, y1: float, xdir: float = 1.0):
        self.kind, self.spacing, self.level = kind, spacing, level
        self.x0, self.x1, self.y0, self.y1, self.xdir = x0, x1, y0, y1, xdir
        self.k, self.line, self.done, self.readings = 0, None, False, []
        self.bbox = [math.inf, -math.inf, math.inf, -math.inf]

    def add(self, x: float, y: float, s: float) -> None:
        self.readings.append((x, y, s))
        b = self.bbox
        b[0], b[1], b[2], b[3] = min(b[0], x), max(b[1], x), min(b[2], y), max(b[3], y)


class NestedSearchPolicy(BasePolicy):
    def __init__(self, env, track_spacing_m: float = S_DEFAULT, lawn_ratio: float = 0.8, final_spacing_m: float | None = None,
                 min_sections: int = 4, sections_limit: int = 2, margin_m: float = 1500.0,
                 survey_depth: str = "profile") -> None:
        super().__init__(env)
        raw = self.unwrapped_env
        self.S = float(track_spacing_m)
        self.sp0 = lawn_ratio * self.S
        self.step = float(raw.cfg.platform.velocity_ms) * float(raw.cfg.time_step_s)
        self.final = float(final_spacing_m) if final_spacing_m else self.step
        self.min_sections, self.sections_limit, self.margin = int(min_sections), int(sections_limit), float(margin_m)
        self.survey_depth = survey_depth      # 'profile' (Branch: bin of the largest mean SNR) or 'start' (the start depth)
        sensor = raw.cfg.platform.sensor
        self.thr = float(getattr(sensor, "threshold_db", 10.0) or 10.0)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self._spiral = SpiralPolicy(self.env, track_spacing_m=self.S, centre_on_domain=True, margin_m=self.margin)
        self._spiral.reset()
        self._mode = "spiral"
        self._yo_down = True
        self._profile: list[tuple[float, float, float, float]] = []   # (x, y, z, s) of the open profile
        self._plans: list[_Survey] = []
        self._grids: dict[int, dict[tuple[int, int], float]] = {}     # level -> bin -> max signal
        self._visited: set[tuple[int, int, int]] = set()
        self._boxes: list[tuple[float, float, float, float]] = []
        self._depth: float | None = None
        self._n_sets = 0
        self._z0 = float(self.unwrapped_env.platform.position[2])

    def _bounds(self):
        raw = self.unwrapped_env
        m = self.margin
        return m, float(raw.ocean.x_size) - m, m, float(raw.ocean.y_size) - m

    def _reading(self):
        hist = self.unwrapped_env.platform.info_history
        if not hist:
            return None
        h = hist[-1]
        p = h["position"]
        s = float(h.get("snr", 0.0)) if h.get("detected", False) else 0.0
        return float(p[0]), float(p[1]), float(p[2]), s

    # ------------------------------------------------------------------ act
    def act(self, obs) -> int:  # type: ignore[override]
        r = self._reading()
        if r is not None:
            if self._mode == "spiral":
                self._profile.append(r)
            elif self._plans:
                self._record(self._plans[-1], r)
        if self._mode == "spiral":
            return self._act_spiral()
        return self._act_survey()

    # ------------------------------------------------------------------ phase 1: spiral with vertical profiles
    def _act_spiral(self) -> int:
        plat = self.unwrapped_env.platform
        lo, hi = plat.depth_band()
        z = float(plat.position[2])
        target = hi if self._yo_down else lo
        if abs(z - target) <= 25.0 and self._profile:       # end of one profile (descent or ascent)
            started = self._end_profile()
            self._yo_down = not self._yo_down
            if started:
                return self._act_survey()
            target = hi if self._yo_down else lo
        self._spiral.target_depth_m = target
        return self._spiral.act(None)

    def _end_profile(self) -> bool:
        prof, self._profile = self._profile, []
        sig = [p[3] for p in prof]
        if not sig or max(sig) < self.thr:
            return False
        j = int(np.argmax(sig))
        xd, yd = prof[j][0], prof[j][1]
        if self._explored(xd, yd):
            return False
        # survey depth: profile binned by the depth change of one steepest-pitch step, the bin of largest mean
        raw = self.unwrapped_env
        dz = max(float(raw.platform.action_sizes(float(raw.cfg.time_step_s))[0]), 1.0)
        zs = np.array([p[2] for p in prof]); ss = np.array(sig)
        bins = np.floor(zs / dz).astype(int)
        best = max(set(bins.tolist()), key=lambda b: ss[bins == b].mean())
        self._depth = (best + 0.5) * dz if self.survey_depth == "profile" else self._z0
        # four dynamic lawnmowers about the bin corner nearest the detection (Branch Algorithm 1 push order)
        x0, y0 = round(xd / self.sp0) * self.sp0, round(yd / self.sp0) * self.sp0
        xmin, xmax, ymin, ymax = self._bounds()
        x0, y0 = min(max(x0, xmin), xmax), min(max(y0, ymin), ymax)
        for ydir, xdir in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            self._plans.append(_Survey("dynamic", self.sp0, 0, x0, xmax if xdir > 0 else xmin, y0,
                                       ymax if ydir > 0 else ymin, xdir=xdir))
        self._mode, self._n_sets = "survey", self._n_sets + 1
        return True

    def _explored(self, x: float, y: float) -> bool:
        return any(b[0] <= x <= b[1] and b[2] <= y <= b[3] for b in self._boxes)

    # ------------------------------------------------------------------ phases 2 and 3: lawnmowers
    def _record(self, sv: _Survey, r) -> None:
        ln = sv.line
        if ln is None or not ln.started:
            return
        x, y, _, s = r
        ln.cur.append(s)
        ln.maxval = max(ln.maxval, s)
        sv.add(x, y, s)
        g = self._grids.setdefault(sv.level, {})
        size = self.sp0 / 3 ** sv.level
        key = (int(math.floor(x / size)), int(math.floor(y / size)))
        g[key] = max(g.get(key, 0.0), s)

    def _next_line(self, sv: _Survey) -> _Line | None:
        xmin, xmax, ymin, ymax = self._bounds()
        if sv.kind == "dynamic":
            x = sv.x0 + sv.xdir * (sv.spacing / 2 + sv.k * sv.spacing)
            if not (xmin <= x <= xmax) or (x - sv.x1) * sv.xdir > 0:
                return None
            prev = sv.line
            y_start = sv.y0 if prev is None else prev.end_y
            y_end = sv.y1 if sv.k % 2 == 0 else sv.y0
            if abs(y_end - y_start) < self.step:
                return None
            return _Line(x, y_start, y_end, sv.spacing, True)
        n = 9
        if sv.k >= n:
            return None
        x = sv.x0 + (sv.k + 0.5) * sv.spacing
        y_start, y_end = (sv.y0, sv.y1) if sv.k % 2 == 0 else (sv.y1, sv.y0)
        return _Line(min(max(x, xmin), xmax), min(max(y_start, ymin), ymax), min(max(y_end, ymin), ymax), sv.spacing, False)

    def _act_survey(self) -> int:
        for _ in range(64):                       # resolve completed plans until one gives an action
            if not self._plans:
                self._mode = "spiral"
                self._spiral.target_depth_m = None
                return self._act_spiral()
            sv = self._plans[-1]
            if sv.done:
                if not self._push_maximum(sv):
                    self._plans.pop()
                    if sv.bbox[0] < math.inf:
                        h = sv.spacing / 2
                        self._boxes.append((sv.bbox[0] - h, sv.bbox[1] + h, sv.bbox[2] - h, sv.bbox[3] + h))
                continue
            a = self._follow(sv)
            if a is not None:
                return a
        raise RuntimeError("nested search: no action after resolving plans")

    def _follow(self, sv: _Survey) -> int | None:
        plat = self.unwrapped_env.platform
        px, py = env_platform_xy(self.unwrapped_env)
        lo, hi = plat.depth_band()
        zt = min(max(self._depth if self._depth is not None else lo, lo), hi)
        if sv.line is None or sv.line.done:
            if sv.line is not None and sv.kind == "dynamic" and sv.line.maxval < self.thr:
                sv.done = True                    # a whole line below the threshold ends the dynamic lawnmower
                return None
            if sv.line is not None:
                sv.k += 1
            nl = self._next_line(sv)
            if nl is None:
                sv.done = True
                return None
            sv.line = nl
        ln = sv.line
        if not ln.started:                        # transit to the start of the line
            if math.hypot(ln.x - px, ln.y0 - py) > 1.5 * self.step:
                return _closest_heading_action(self.env, math.atan2(ln.y0 - py, ln.x - px), zt)
            ln.started = True
        ln.steps += 1
        prog = ln.progress(py)
        if prog >= (ln.section + 1) * ln.sec - 0.5 * self.step or prog >= ln.length - 0.5 * self.step:
            ln.data.append(float(np.mean(ln.cur)) if ln.cur else 0.0)
            ln.cur, ln.section = [], ln.section + 1
            if prog >= ln.length - 0.5 * self.step:
                ln.done = True
            elif ln.dynamic and ln.section >= self.min_sections:
                last = ln.data[-self.sections_limit:]
                if all(v < self.thr for v in last) and all(b <= a for a, b in zip(last, last[1:])):
                    ln.done = True
        if ln.steps > 2 * ln.length / self.step + 10:
            ln.done = True
        if ln.done:
            ln.end_y = ln.y0 + ln.sgn * min(max(prog, 0.0), ln.length)
            return self._follow(sv)
        ahead = min(prog + 2 * self.step, ln.length)
        tx, ty = ln.x, ln.y0 + ln.sgn * ahead
        return _closest_heading_action(self.env, math.atan2(ty - py, tx - px), zt)

    def _push_maximum(self, sv: _Survey) -> bool:
        """Nested lawnmower on the strongest unvisited local maximum of the bins of this survey's level."""
        child = sv.spacing / 3
        if child < self.final:
            return False
        g = self._grids.get(sv.level, {})
        size = self.sp0 / 3 ** sv.level
        cand = []
        for (i, j), v in g.items():
            if v <= 0.0 or (sv.level, i, j) in self._visited:
                continue
            cx, cy = (i + 0.5) * size, (j + 0.5) * size
            if sv.kind == "nested" and not (sv.x0 <= cx <= sv.x1 and min(sv.y0, sv.y1) <= cy <= max(sv.y0, sv.y1)):
                continue
            nb = [g.get((i + di, j + dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
            if all(u is not None and u < v for u in nb):
                cand.append((v, i, j))
        if not cand:
            return False
        _, i, j = max(cand)
        self._visited.add((sv.level, i, j))
        x0, y0 = (i - 1) * size, (j - 1) * size
        self._plans.append(_Survey("nested", child, sv.level + 1, x0, x0 + 3 * size, y0, y0 + 3 * size))
        return True

