"""Several sources, an unknown number of them, and false alarms.

The batched environment for the ``localise_many`` task. Each agent keeps
one particle tracker per monitored line. A tracker also carries the
probability that a source exists on its line (a Bernoulli filter; see
Ristic et al., "A tutorial on Bernoulli filters", IEEE Trans. Signal
Process. 61, 2013): detections that fit the particles raise it, silence
where the particles expect a detection lowers it, and a false-alarm rate
keeps one stray detection from creating a track.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from numpy.typing import NDArray

from marlin.batched.localisation import Array, BatchedLocalisation, Bool, _need, _scale
from marlin.sensors.passive import PassiveSonar
from marlin.tasks.localise import BeliefMap, LocaliseManyTask, LocaliseTask, Tracks

#: Width (dB above the threshold) of the band a false detection's ratio is drawn from.
FALSE_ALARM_SPAN_DB = 10.0


class BatchedMultiSource(BatchedLocalisation):
    def _allocate(self) -> None:
        task = self._task
        assert isinstance(task, LocaliseManyTask)
        _need(not self.learned, "'localise_many' needs particle trackers")
        self.lines = np.array(task.lines_hz)
        self.K = K = self.lines.size
        # Which platform sounds on each line (-1: none), its level and the noise there.
        self.line_source = np.full(K, -1)
        self.line_tone = np.zeros(K, dtype=int)
        self.line_level, self.line_noise = np.zeros(K), np.zeros(K)
        origin = np.zeros(3)
        for k, frequency in enumerate(self.lines):
            self.line_noise[k] = self._world.noise.level_db(
                frequency, origin, self._world, self.rng
            )
            for t, (j, tone_frequency, level, _, _) in enumerate(self._tones):
                if tone_frequency == frequency:
                    self.line_tone[k] = t
                    _need(self.line_source[k] < 0, f"two sources sound on {frequency:g} Hz")
                    self.line_source[k], self.line_level[k] = j, level
        heard = {t[1] for t in self._tones}
        _need(heard <= set(self.lines.tolist()), "a source sounds on a line that is not monitored")
        # One tracker per agent and line, in the order agent * K + line.
        self._trackers = [t for t in self._trackers for _ in range(K)]
        tracker = self._trackers[0]
        pfa = task.false_alarm_probability
        sigma = tracker.snr_sigma_db
        # Chance density of a false detection's ratio relative to the peak of a true one's.
        self._clutter = (
            pfa / FALSE_ALARM_SPAN_DB * sigma * np.sqrt(2 * np.pi) / max(1.0 - pfa, 1e-9)
        )
        super()._allocate()
        n, A = self.n, self.A
        self.present = np.zeros((n, K), dtype=bool)
        self.exist = np.full((n, A, K), 0.5)
        self.line_snr = np.zeros((n, A, K))
        self.line_detected = np.zeros((n, A, K), dtype=bool)
        self.sent_lines = np.zeros((n, A, K, 2))
        self.count_error = np.zeros(n)
        self._count_error_before = np.zeros(n)

    def _setup_observation(self, task: LocaliseTask) -> None:
        self._track_terms = [t for t in task._observation if isinstance(t, Tracks)]
        kept = [t for t in task._observation if not isinstance(t, Tracks)]
        task._observation, everything = kept, task._observation
        super()._setup_observation(task)
        task._observation = everything
        _need(
            not any(isinstance(t, BeliefMap) for t in kept),
            "observation term BeliefMap covers one tracker per agent",
        )
        for term in self._track_terms:
            _need(term.lines == len(task.lines_hz), "a 'tracks' term has the wrong number of lines")  # type: ignore[attr-defined]
        self.obs_size += int(sum(t.size for t in self._track_terms))

    # -- episodes ------------------------------------------------------------------

    def _place(self, rows: Bool) -> None:
        super()._place(rows)
        task = self._task
        assert isinstance(task, LocaliseManyTask)
        count = int(rows.sum())
        drawn = self.rng.random((count, self.K)) < task.presence_probability
        self.present[rows] = drawn & (self.line_source >= 0)[None, :]
        self.exist[rows] = 0.5

    def _sense(self, rows: Bool) -> None:
        task = self._task
        assert isinstance(task, LocaliseManyTask)
        count = int(rows.sum())
        for a, i in enumerate(self.agents):
            sonar = self._platforms[i].sensors[task.sonar]
            assert isinstance(sonar, PassiveSonar)
            threshold = sonar.detector.threshold_db  # type: ignore[attr-defined]
            receiver = self.position[rows, i]
            for k in range(self.K):
                snr = np.full(count, -np.inf)
                j = int(self.line_source[k])
                if j >= 0:
                    source = self.position[rows, j]
                    distance = np.hypot(
                        source[:, 0] - receiver[:, 0], source[:, 1] - receiver[:, 1]
                    )
                    self._using(rows)
                    loss = self._service.loss_many(
                        distance, source[:, 2], receiver[:, 2], float(self.lines[k])
                    )
                    snr = self.line_level[k] - loss - (self.line_noise[k] + sonar.bandwidth_db)
                    snr = snr + sonar.array_gain_db + self.level_offset[rows, self.line_tone[k]]
                    if sonar.snr_noise_db > 0.0:
                        snr = snr + self.rng.normal(0.0, sonar.snr_noise_db, count)
                    snr = np.where(self.present[rows, k], snr, -np.inf)
                detected = snr > threshold
                false = ~detected & (self.rng.random(count) < task.false_alarm_probability)
                stray = threshold + self.rng.uniform(0.0, FALSE_ALARM_SPAN_DB, count)
                self.line_snr[rows, a, k] = np.where(detected, snr, np.where(false, stray, 0.0))
                self.line_detected[rows, a, k] = detected | false
            # What the single-source parts of the observation read: the loudest line.
            loudest = np.argmax(self.line_snr[rows, a], axis=1)
            self.snr[rows, a] = self.line_snr[rows, a].max(axis=1)
            self.detected[rows, a] = self.line_detected[rows, a].any(axis=1)
            self.frequency[rows, a] = self.lines[loudest]
            self.noise[rows, a] = self.line_noise[loudest] + sonar.bandwidth_db

    def _send(self) -> None:
        super()._send()
        self.sent_lines[..., 0] = self.line_snr
        self.sent_lines[..., 1] = self.line_detected

    # -- tracking ------------------------------------------------------------------

    def _measure(self, a: int, k: int, valid: Bool, report: Array) -> None:
        """One line's measurement into agent ``a``'s tracker for it, and its existence."""
        if not valid.any():
            return
        task = self._task
        assert isinstance(task, LocaliseManyTask)
        t = a * self.K + k
        tracker = self._trackers[t]
        self._update(t, valid, report, np.full(self.n, self.lines[k]))
        pfa = task.false_alarm_probability
        detected = report[valid, 4] > 0.5
        evidence = self._evidence
        density = (1.0 - pfa) / (tracker.snr_sigma_db * np.sqrt(2 * np.pi))
        if_present = np.where(detected, density * evidence, (1.0 - pfa) * evidence)
        if_absent = np.where(detected, pfa / FALSE_ALARM_SPAN_DB, 1.0 - pfa)
        q = self.exist[valid, a, k]
        q = q * if_present / np.maximum(q * if_present + (1.0 - q) * if_absent, 1e-300)
        self.exist[valid, a, k] = np.clip(q, 0.01, 0.99)

    def _track(self, rows: Bool, moved: bool) -> None:
        for a, i in enumerate(self.agents):
            for k in range(self.K):
                noise = np.full(self.n, self.line_noise[k] + self._band_db(i))
                own = np.column_stack(
                    [
                        self.nav_position[:, i],
                        self.line_snr[:, a, k],
                        self.line_detected[:, a, k],
                        self.time_s,
                        noise,
                    ]
                )
                self._measure(a, k, rows, own)
                for s in range(self.A):
                    arrived = rows & self.inbox[:, a, s]
                    if not arrived.any():
                        continue
                    told = self.sent_report[:, s, :7].copy()
                    told[:, 3:5] = self.sent_lines[:, s, k]
                    told[:, 6] = self.line_noise[k] + self._band_db(self.agents[s])
                    self._measure(a, k, arrived, told)

    def _band_db(self, platform: int) -> float:
        sonar = self._platforms[platform].sensors[self._task.sonar]
        assert isinstance(sonar, PassiveSonar)
        return float(sonar.bandwidth_db)

    def _reset_trackers(self, rows: Bool) -> None:
        super()._reset_trackers(rows)
        self.exist[rows] = 0.5

    def _tracks(self) -> tuple[Array, Array]:
        """Mean (n, A, K, 3) and spread (n, A, K) of every line's tracker."""
        mean, spread = super()._belief()
        return mean.reshape(self.n, self.A, self.K, 3), spread.reshape(self.n, self.A, self.K)

    def _belief(self) -> tuple[Array, Array]:
        """The most probable track of each agent, for the single-source observation terms."""
        mean, _ = self._tracks()
        best = np.argmax(self.exist, axis=2)
        chosen = np.take_along_axis(mean, best[:, :, None, None], axis=2)[:, :, 0]
        return chosen, np.zeros((self.n, self.A))

    def _error(self, mean: Array) -> Array:
        """Optimal sub-pattern assignment distance between declared tracks and sources present."""
        task = self._task
        assert isinstance(task, LocaliseManyTask)
        cutoff = task.cutoff_m
        tracks, _ = self._tracks()
        declared = self.exist > 0.5  # (n, A, K)
        truth = np.zeros((self.n, self.K, 2))
        for k in range(self.K):
            if self.line_source[k] >= 0:
                truth[:, k] = self.position[:, self.line_source[k], :2]
        present = self.present[:, None, :]  # (n, 1, K)
        best = np.full((self.n, self.A), np.inf)
        for order in itertools.permutations(range(self.K)):
            cost = np.zeros((self.n, self.A))
            for k, m in enumerate(order):
                gap = np.linalg.norm(tracks[:, :, k, :2] - truth[:, None, m], axis=-1)
                both = declared[:, :, k] & present[:, :, m]
                one = declared[:, :, k] ^ present[:, :, m]
                cost += np.where(both, np.minimum(gap, cutoff), np.where(one, cutoff, 0.0))
            best = np.minimum(best, cost)
        n_tracks, n_sources = declared.sum(axis=2), self.present.sum(axis=1)[:, None]
        self._count_error_before = self.count_error
        self.count_error = np.abs(n_tracks - n_sources).mean(axis=1)
        return np.asarray(best / np.maximum(np.maximum(n_tracks, n_sources), 1))

    # -- observation and summaries -------------------------------------------------

    def _observation(self, mean: Array, spread: Array) -> NDArray[np.float32]:
        base = super()._observation(mean, spread)
        if not self._track_terms:
            return base
        tracks, track_spread = self._tracks()
        own = self.nav_position[:, self.agents]
        parts = [base]
        for term in self._track_terms:
            offset = tracks[..., :2] - own[:, :, None, :2]
            block = np.concatenate(
                [
                    self.exist[..., None],
                    _scale(offset, -term.range_m, term.range_m),
                    _scale(track_spread[..., None], 0.0, term.range_m),
                    _scale(self.line_snr[..., None], term.low_db, term.high_db),
                ],
                axis=-1,
            )
            parts.append(block.reshape(self.n, self.A, -1))
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def step(self, actions: Any) -> tuple[Any, ...]:
        out = super().step(actions)
        # The error is worked out once in the step and once more when finished
        # episodes restart, so their own value is the one before the last.
        for b, summary in zip(np.flatnonzero(out[2]), out[5], strict=True):
            summary["track_count_error"] = float(self._count_error_before[b])
        return out
