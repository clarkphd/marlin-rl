"""Published search methods as reference strategies for the held-out benchmark (5 Dec 2026).

Three searchers that keep to the benchmark's rules (one omnidirectional hydrophone, the 112 discrete actions,
the forecast sound speed profile the policies observe, no knowledge of the source position):

InfotaxisPolicy
    Infotaxis (Vergassola, Villermaux and Shraiman 2007, Nature 445): a Bayesian belief over the source position on
    a horizontal grid, and at every step the action whose expected posterior entropy is smallest.
SpaceAwareInfotaxisPolicy
    Space-aware infotaxis (Loisy and Eloy 2022, Proc. R. Soc. A 478): the same belief, the action that minimises
    the expected value of log2(D + 2^(H-1) - 1/2), D the mean distance to the source under the belief and H its
    entropy. D and H are expressed in steps of search effort (see _effort_steps).
ExtremumSeekingPolicy
    Extremum-seeking source seeking for a constant-speed vehicle steered by its turn rate from one scalar
    measurement (Cochran and Krstic 2009, IEEE Trans. Autom. Control 54), with the benchmark's random search
    before the first detection, as in the gradient-climb rule.

The searcher's acoustic model (the two belief methods) is what an operator could compute before the mission: one
range-independent parabolic-equation field per episode, solved with the environment's own solver over a flat
seabed at the domain's median depth and modal sediment, with the OBSERVED profile of the episode (the forecast
estimate; the water of the episode is never read). The source frequency, level and depth, the noise level and the
detection threshold are taken as known, as they are fixed task parameters. Model error (range dependence, forecast
error) is carried by a Gaussian error of sigma_db on the predicted SNR. The errors of successive steps are
correlated along the track, so each step's likelihood is raised to the power *temper* (about one independent
reading in 1/temper steps). Both values were measured on episodes outside the benchmark set (see the thesis
notes): sigma_db is the standard deviation of predicted minus received SNR, temper the inverse of its
correlation length in steps.

Observation model. Each step returns the SNR, masked below the detection threshold as in the policy observation:
  detected, SNR s:  likelihood  phi((s - s_pred) / sigma)
  not detected:     likelihood  Phi((thr - s_pred) / sigma)
and a candidate within the capture radius of a visited position is ruled out (the episode would have ended).
The look-ahead of both rules uses the binary outcome (detection or none) at the next position.
"""
from __future__ import annotations

import math

import numpy as np

from marlin.baselines.policies import BasePolicy, _closest_heading_action

_SQRT2 = math.sqrt(2.0)


def _phi_cdf(x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr
    return ndtr(x)


def _entropy_bits(p: np.ndarray) -> float:
    q = p[p > 0.0]
    return float(-(q * np.log2(q)).sum())


class _BeliefSearcher(BasePolicy):
    """Belief over the source position and the forecast field model; subclasses choose the action."""

    def __init__(self, env, grid_m: float = 1000.0, sigma_db: float = 8.0, temper: float = 0.25,
                 level_only: bool = False) -> None:
        super().__init__(env)
        self.grid_m = float(grid_m)
        self.sigma_db = float(sigma_db)
        self.temper = float(temper)
        self.level_only = bool(level_only)
        self._ready = False
        self.field_profile = None          # 'observed' or 'range_independent_median' (diagnostic)

    def reset(self) -> None:
        self._ready = False

    # -- model -------------------------------------------------------------------------------------------
    def _build(self) -> None:
        from marlin.acoustics.cached import CachedPropagation

        raw = self.unwrapped_env
        ocean, src = raw.ocean, raw.source
        self._zs = float(src.depth)
        helper = CachedPropagation(raw.propagation, ocean, slice_resolution_m=raw.cfg.propagation.slice_resolution_m)
        sl = ocean.get_slice((0.0, 0.0), (ocean.x_size, ocean.y_size), resolution=raw.cfg.propagation.slice_resolution_m,
                             source_depth=self._zs, receiver_depth=float(raw.platform.depth))
        sl = helper._range_independent_slice(sl)
        obs_prof = np.asarray(ocean.get_conditioning_ssp(), dtype=float) if hasattr(ocean, "get_conditioning_ssp") else None
        nz = int(np.asarray(sl.depths).size)
        self.field_profile = "range_independent_median"
        if obs_prof is not None:
            if obs_prof.size != nz:
                zo = np.asarray(getattr(ocean, "depths", np.linspace(sl.depths[0], sl.depths[-1], obs_prof.size)), dtype=float)
                obs_prof = np.interp(np.asarray(sl.depths, dtype=float), zo[: obs_prof.size], obs_prof)
            sl.sound_speeds = np.broadcast_to(obs_prof, (len(sl.ranges), nz)).copy()
            self.field_profile = "observed"
        res = raw.propagation.run(sl, float(src.frequency), self._zs, float(raw.platform.depth))
        self._pl = np.asarray(res.pl_grid, dtype=float)
        self._r = np.asarray(res.ranges, dtype=float)
        self._z = np.asarray(res.depths, dtype=float)
        self._fill = float(np.nanmax(self._pl))
        self._pl = np.where(np.isfinite(self._pl), self._pl, self._fill)
        self._sl = float(src.source_level)
        self._nl = float(raw.cfg.noise.level_db)
        self._thr = float(raw.cfg.platform.sensor.threshold_db)
        self._rc = float(raw.cfg.termination.min_range_m) or float(getattr(self, "capture_radius_m", 3000.0))
        self._step = float(raw.cfg.platform.velocity_ms) * float(raw.cfg.time_step_s)
        self._lx, self._ly = float(ocean.x_size), float(ocean.y_size)
        xs = np.arange(0.5 * self.grid_m, self._lx, self.grid_m)
        ys = np.arange(0.5 * self.grid_m, self._ly, self.grid_m)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        self._cand = np.column_stack([gx.ravel(), gy.ravel()])
        self._b = np.full(len(self._cand), 1.0 / len(self._cand))
        self._n_hist = 0
        movement = raw.platform.movement
        mot = np.array([movement.action_to_motion(a) for a in range(movement.n_actions)], dtype=float)
        self._dirs = mot / (np.linalg.norm(mot, axis=1, keepdims=True) + 1e-12)
        self._actions = [a for a in range(len(mot)) if not self.level_only or abs(mot[a, 2]) < 1e-9]
        self._ready = True

    def _snr_pred(self, pos: np.ndarray) -> np.ndarray:
        """Predicted SNR (dB) at platform position *pos* for a source at every candidate."""
        rr = np.hypot(self._cand[:, 0] - pos[0], self._cand[:, 1] - pos[1])
        rg, zg = self._r, self._z
        z, extra = float(pos[2]), 0.0
        if 0.0 < z < zg[0]:
            extra = 20.0 * math.log10(zg[0] / z)
            z = zg[0]
        z = min(max(z, zg[0]), zg[-1])
        j = min(max(int(np.searchsorted(zg, z)), 1), len(zg) - 1)
        tz = (z - zg[j - 1]) / (zg[j] - zg[j - 1])
        rc = np.clip(rr, rg[0], rg[-1])
        i = np.clip(np.searchsorted(rg, rc), 1, len(rg) - 1)
        tr = (rc - rg[i - 1]) / (rg[i] - rg[i - 1])
        g = self._pl
        pl = ((1 - tr) * (1 - tz) * g[i - 1, j - 1] + tr * (1 - tz) * g[i, j - 1]
              + (1 - tr) * tz * g[i - 1, j] + tr * tz * g[i, j]) + extra
        pl = np.where(rr > rg[-1], self._fill, pl)
        return self._sl - pl - self._nl

    def _p_det(self, pos: np.ndarray) -> np.ndarray:
        return _phi_cdf((self._snr_pred(pos) - self._thr) / self.sigma_db)

    def _captured(self, pos: np.ndarray) -> np.ndarray:
        """Candidates within the capture sphere of *pos* (source at the task's source depth)."""
        dz = float(pos[2]) - self._zs
        rh2 = self._rc ** 2 - dz ** 2
        if rh2 <= 0.0:
            return np.zeros(len(self._cand), dtype=bool)
        return (self._cand[:, 0] - pos[0]) ** 2 + (self._cand[:, 1] - pos[1]) ** 2 < rh2

    def _update(self) -> None:
        raw = self.unwrapped_env
        hist = raw.platform.info_history
        if not hist:
            return
        h = hist[-1]
        pos = np.asarray(h["position"], dtype=float)
        pred = self._snr_pred(pos)
        if bool(h.get("detected", False)):
            like = np.exp(-0.5 * ((float(h.get("snr", self._thr)) - pred) / self.sigma_db) ** 2)
        else:
            like = _phi_cdf((self._thr - pred) / self.sigma_db)
        like = np.where(self._captured(pos), 0.0, np.maximum(like, 1e-300) ** self.temper)
        b = self._b * like
        s = float(b.sum())
        if not np.isfinite(s) or s <= 1e-300:          # the model contradicts the data: restart the prior
            b = np.full(len(self._cand), 1.0 / len(self._cand))
        else:
            b = b / s
        self._b = b

    def _next_positions(self) -> list[tuple[int, np.ndarray]]:
        raw = self.unwrapped_env
        plat = raw.platform
        pos = np.asarray(plat.position, dtype=float)
        vs = plat.vertical_scale()
        lo, hi = plat.depth_band()
        out, seen = [], set()
        for a in self._actions:
            d = self._dirs[a] * self._step
            nxt = pos + np.array([d[0], d[1], d[2] * vs])
            nxt[0] = min(max(nxt[0], 0.0), self._lx)
            nxt[1] = min(max(nxt[1], 0.0), self._ly)
            nxt[2] = min(max(nxt[2], lo), hi)
            key = tuple(np.round(nxt, 1))
            if key in seen:
                continue
            seen.add(key)
            out.append((a, nxt))
        return out

    def _outcomes(self, nxt: np.ndarray):
        """(p_capture, [(probability, posterior)] for no detection and detection) at next position *nxt*."""
        cap = self._captured(nxt)
        p_end = float(self._b[cap].sum())
        rest = np.where(cap, 0.0, self._b)
        s = float(rest.sum())
        if s <= 1e-12:
            return p_end, []
        rest = rest / s
        pd = self._p_det(nxt)
        res = []
        for like in (1.0 - pd, pd):
            post = rest * like
            p = float(post.sum())
            if p > 1e-12:
                res.append((p, post / p))
        return p_end, res

    def _score(self, nxt: np.ndarray) -> float:
        raise NotImplementedError

    def act(self, obs) -> int:  # type: ignore[override]
        if not self._ready:
            self._build()
        self._update()
        cands = self._next_positions()
        mean = (self._b[:, None] * self._cand).sum(axis=0)
        if not cands:
            p = self.unwrapped_env.platform.position
            return _closest_heading_action(self.env, math.atan2(mean[1] - p[1], mean[0] - p[0]))
        scores = np.array([self._score(nxt) for _, nxt in cands])
        # Ties (a belief that no action can sharpen further) go to the action that closes on the belief mean.
        tied = np.flatnonzero(scores <= scores.min() + 1e-6)
        k = min(tied, key=lambda i: math.hypot(cands[i][1][0] - mean[0], cands[i][1][1] - mean[1]))
        return int(cands[k][0])


class InfotaxisPolicy(_BeliefSearcher):
    """Infotaxis: smallest expected posterior entropy (capture ends the search with entropy zero)."""

    def _score(self, nxt: np.ndarray) -> float:
        p_end, res = self._outcomes(nxt)
        return (1.0 - p_end) * sum(p * _entropy_bits(post) for p, post in res)


class SpaceAwareInfotaxisPolicy(_BeliefSearcher):
    """Space-aware infotaxis: smallest expected log2(D + 2^(H-1) - 1/2).

    Loisy and Eloy state the rule on a lattice where one step visits one cell. Here one step sweeps a strip of
    width 2 r_c and length one step, so the entropy term is converted to steps of search effort: 2^H belief
    cells of area grid_m^2 take 2^H grid_m^2 / (2 r_c step) steps to sweep. D is the mean horizontal distance to
    the source under the belief, in steps.
    """

    def _effort_steps(self, post: np.ndarray, nxt: np.ndarray) -> float:
        d = float((post * np.hypot(self._cand[:, 0] - nxt[0], self._cand[:, 1] - nxt[1])).sum()) / self._step
        cells_per_step = 2.0 * self._rc * self._step / self.grid_m ** 2
        h_eff = _entropy_bits(post) - math.log2(cells_per_step)
        return d + 2.0 ** (h_eff - 1.0) - 0.5

    def _score(self, nxt: np.ndarray) -> float:
        p_end, res = self._outcomes(nxt)
        tot = 0.0
        for p, post in res:
            v = self._effort_steps(post, nxt)
            tot += (1.0 - p_end) * p * (math.log2(v) if v > 0.0 else v)
        return tot


class ExtremumSeekingPolicy(BasePolicy):
    """Extremum seeking by turn-rate tuning at constant forward speed (Cochran and Krstic 2009).

    The heading is theta_hat + a sin(w k), k the step, and theta_hat is driven by the washed-out (high-pass) SNR
    xi. Cochran and Krstic mount the sensor ahead of the vehicle centre and demodulate with sin(w t). Here the
    hydrophone is at the vehicle centre, so the dither reaches the reading through the lateral displacement,
    which lags the heading by a quarter period, and the demodulation is -cos(w (k - 1/2)). The SNR is masked
    below the detection threshold, as in the policy observation. With no detection in the last *window* steps
    the law has no signal, and the searcher takes random actions, the same search as the gradient-climb rule.
    Dither and gain were set on a spherical-spreading test field (13 of 20 captures in 600 steps from 27 km).
    The platform holds its depth while the loop runs.
    """

    def __init__(self, env, period_steps: float = 8.0, dither_rad: float = 0.8, gain: float = 0.4,
                 washout: float = 0.3, window: int = 50, seed: int | None = None) -> None:
        super().__init__(env)
        self.w = 2.0 * math.pi / float(period_steps)
        self.a, self.c, self.h, self.window = float(dither_rad), float(gain), float(washout), int(window)
        self._rng = np.random.default_rng(seed)
        sensor = self.unwrapped_env.cfg.platform.sensor
        self._thr = float(getattr(sensor, "threshold_db", 0.0) or 0.0)
        self.reset()

    def reset(self) -> None:
        self._k, self._theta, self._low, self._active = 0, None, 0.0, False

    def act(self, obs) -> int:  # type: ignore[override]
        raw = self.unwrapped_env
        hist = list(raw.platform.info_history)[-self.window:]
        snr = np.array([h.get("snr", 0.0) if h.get("detected", False) else 0.0 for h in hist], dtype=float)
        if not len(snr) or float(snr.max()) <= 0.0:
            self._active = False
            return int(self._rng.integers(self.env.action_space.n))
        j = float(snr[-1])
        if not self._active:                       # (re)start the loop on the present heading
            o = raw.platform.orientation
            self._theta, self._low, self._k, self._active = math.atan2(float(o[1]), float(o[0])), j, 0, True
        xi = j - self._low                         # washout filter s / (s + h)
        self._low += self.h * xi
        self._theta -= self.c * xi * math.cos(self.w * (self._k - 0.5))
        cmd = self._theta + self.a * math.sin(self.w * self._k)
        self._k += 1
        return _closest_heading_action(self.env, cmd)


def koopman_random_search(t_s, sweep_width_m: float, speed_ms: float, area_m2: float):
    """Koopman's random-search law: probability of detection by time t, 1 - exp(-W v t / A)."""
    return 1.0 - np.exp(-float(sweep_width_m) * float(speed_ms) * np.asarray(t_s, dtype=float) / float(area_m2))
