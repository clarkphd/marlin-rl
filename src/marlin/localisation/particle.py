"""A particle filter that localises a tonal source from received levels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import log_ndtr

from marlin.acoustics.absorption import absorption_db
from marlin.localisation.base import ESTIMATORS, Estimator, Measurement
from marlin.propagation.base import MODELS, PropagationModel

if TYPE_CHECKING:
    from marlin.platforms.platform import Platform
    from marlin.world import World

Array = NDArray[np.float64]


def reflect(particles: Any, bounds: Any) -> None:
    """Fold positions that left ``[0, bounds]`` back in and reverse their velocity (in place).

    ``particles`` has x, y in columns 0 and 1 and their velocities in 4 and 5.
    """
    for axis in (0, 1):
        x, v = particles[..., axis], particles[..., 4 + axis]
        low, high = x < 0.0, x > bounds[axis]
        x[low] = -x[low]
        x[high] = 2.0 * bounds[axis] - x[high]
        v[low | high] *= -1.0
        np.clip(x, 0.0, bounds[axis], out=x)


#: Draws from the prior used to judge how well knowing nothing explains a reading.
PRIOR_DRAWS = 256


@ESTIMATORS.register("particle")
class ParticleTracker(Estimator):
    """Sequential Monte Carlo estimate of a source's position.

    Each particle is a hypothesis ``[x, y, z, source level]``. For a
    measurement taken at an (estimated) receiver position the filter
    predicts the signal-to-noise ratio each particle would give,

        SNR = SL - PL(particle, receiver) - noise,

    using its own propagation ``model`` (which need not be the one the
    world uses) and weights the particles by how well that matches:

    * a detection contributes a Gaussian likelihood of the measured SNR
      with standard deviation ``snr_sigma_db``;
    * a step without a detection contributes the probability that the SNR
      was below ``detection_threshold_db``, so silence also carries
      information: it empties the region where the source would be heard.

    Between measurements the particles diffuse as a random walk
    (``process_noise_m_per_sqrt_s``), which lets the filter follow a moving
    source. When the effective sample size falls below
    ``resample_fraction`` of the particles they are resampled
    systematically and jittered (Arulampalam et al., IEEE Trans. Signal
    Process. 50, 2002).

    With ``max_speed_m_s`` above zero each particle also carries a velocity,
    drawn with a speed up to that value on any course, moves with it between
    measurements and turns back at the edge of the domain; the tracker then
    follows a source on a steady course.

    ``model`` is a closed-form propagation model, or ``"world"`` to predict
    with the world's own propagation (range-independent fields included).
    The noise level is the one the reporting sonar measured, unless
    ``noise_level_db`` fixes it.

    A cloud that has collapsed onto a wrong place cannot leave it: every
    particle then fits badly by about the same amount, and weighting changes
    nothing. With ``restart_evidence`` above one the filter tests for this.
    At each measurement it compares the probability of the reading under
    its belief with the probability under the prior, and accumulates the
    logarithm of their ratio, held at zero or above (Page's cumulative sum
    test, Biometrika 41, 1954). When the evidence that the belief is worse
    than knowing nothing reaches ``restart_evidence`` to one, the particles
    are drawn again from the prior.

    The prior is uniform over the domain and over ``depth_prior_m``, and
    Gaussian in source level about ``source_level_db`` with standard
    deviation ``source_level_sigma_db`` (0 when the level is known).
    """

    def __init__(
        self,
        n_particles: int = 2000,
        source_level_db: float = 190.0,
        source_level_sigma_db: float = 0.0,
        noise_level_db: float | None = None,
        snr_sigma_db: float = 3.0,
        detection_threshold_db: float = 10.0,
        depth_prior_m: Sequence[float] = (0.0, 1000.0),
        process_noise_m_per_sqrt_s: float = 0.0,
        resample_fraction: float = 0.5,
        roughening_m: float = 50.0,
        model: Mapping[str, Any] | str = "spherical",
        absorption: str = "none",
        max_speed_m_s: float = 0.0,
        velocity_roughening_m_s: float = 0.05,
        reciprocal: bool = True,
        roughening_fraction: float = 0.0,
        restart_evidence: float = 0.0,
    ) -> None:
        if restart_evidence and restart_evidence <= 1.0:
            raise ValueError("restart_evidence is odds above one, or zero for no restarts")
        #: Odds against the belief, relative to the prior, at which it starts again.
        self.restart_evidence = float(restart_evidence)
        self.restarts = 0
        self._against = 0.0
        #: Above zero, the jitter added after resampling is this fraction of the
        #: belief's present spread (never more than ``roughening_m``), as in a
        #: regularised particle filter. The belief can then tighten to metres
        #: with few particles; a fixed jitter sets a floor on the error.
        self.roughening_fraction = float(roughening_fraction)
        #: With model 'world': read the loss from the field solved at the receiver's
        #: depth (true) or at each particle's depth (false). The second suits a
        #: source at one known depth and a receiver that changes depth.
        self.reciprocal = bool(reciprocal)
        self.max_speed_m_s = float(max_speed_m_s)
        self.velocity_roughening_m_s = float(velocity_roughening_m_s)
        self.n = int(n_particles)
        self.source_level_db = float(source_level_db)
        self.source_level_sigma_db = float(source_level_sigma_db)
        self.noise_level_db = None if noise_level_db is None else float(noise_level_db)
        self.snr_sigma_db = float(snr_sigma_db)
        self.detection_threshold_db = float(detection_threshold_db)
        self.depth_prior_m = (float(depth_prior_m[0]), float(depth_prior_m[1]))
        self.process_noise = float(process_noise_m_per_sqrt_s)
        self.resample_fraction = float(resample_fraction)
        self.roughening_m = float(roughening_m)
        #: ``None`` when the tracker predicts with the world's own propagation.
        self.model: PropagationModel | None = None if model == "world" else MODELS.create(model)
        if self.model is not None and self.model.point_loss(1.0, 0.0, 0.0, 100.0) is None:
            raise ValueError(
                f"the particle tracker needs a model with a closed-form loss, or 'world'; "
                f"'{self.model.name}' has none"
            )
        self._service: Any = None
        self.absorption = absorption
        self.particles: Array = np.zeros((self.n, 4))
        self.weights: Array = np.full(self.n, 1.0 / self.n)
        self._bounds = np.zeros(2)
        self._deepest = 0.0

    def reset(self, platform: Platform, world: World, rng: np.random.Generator) -> None:
        ocean = world.ocean
        if self.model is None:
            if not world.propagation.by_range_and_depth:
                raise ValueError(
                    "a tracker with model 'world' needs propagation that depends only on "
                    "range and depth (a closed-form model or mode 'range_independent')"
                )
            self._service = world.propagation
        self._bounds = np.array([ocean.x_size, ocean.y_size])
        self._deepest = float(ocean.z_size)
        self.particles = self._prior(self.n, rng)
        self.weights = np.full(self.n, 1.0 / self.n)
        self.restarts = 0
        self._against = 0.0

    def _prior(self, count: int, rng: np.random.Generator) -> Array:
        """Particles drawn before any measurement."""
        low, high = self.depth_prior_m
        drawn = np.column_stack(
            [
                rng.uniform(0.0, self._bounds[0], count),
                rng.uniform(0.0, self._bounds[1], count),
                rng.uniform(low, min(high, self._deepest), count),
                rng.normal(self.source_level_db, self.source_level_sigma_db, count),
            ]
        )
        if self.max_speed_m_s > 0.0:
            speed = rng.uniform(0.0, self.max_speed_m_s, count)
            course = rng.uniform(-np.pi, np.pi, count)
            velocity = np.column_stack([speed * np.cos(course), speed * np.sin(course)])
            drawn = np.column_stack([drawn, velocity])
        return drawn

    def samples(self) -> tuple[Array, Array]:
        return self.particles, self.weights

    def assumptions(self) -> list[str]:
        """Knowledge this tracker is given that a vehicle would hold only roughly."""
        notes = []
        if self.model is None:
            notes.append("predicts with the true ocean and propagation model (model 'world')")
        if self.source_level_sigma_db == 0.0:
            notes.append(f"knows the source level exactly ({self.source_level_db:g} dB)")
        if self.depth_prior_m[0] == self.depth_prior_m[1]:
            notes.append(f"knows the source depth exactly ({self.depth_prior_m[0]:g} m)")
        if self.noise_level_db is not None:
            notes.append(
                f"uses a fixed noise level ({self.noise_level_db:g} dB), not a measured one"
            )
        if self.max_speed_m_s == 0.0:
            notes.append("takes the source to be at rest")
        return notes

    def predict(self, dt: float, rng: np.random.Generator) -> None:
        if self.max_speed_m_s > 0.0:
            self.particles[:, :2] += self.particles[:, 4:6] * dt
            reflect(self.particles, self._bounds)
        if self.process_noise > 0.0:
            self.particles[:, :2] += rng.normal(0.0, self.process_noise * np.sqrt(dt), (self.n, 2))
            self.particles[:, :2] = np.clip(self.particles[:, :2], 0.0, self._bounds)

    def predicted_snr_db(self, measurement: Measurement) -> Array:
        """Signal-to-noise ratio each particle would give at the receiver."""
        return self._predicted(self.particles, measurement)

    def _predicted(self, particles: Array, measurement: Measurement) -> Array:
        rx = measurement.receiver_position
        horizontal = np.hypot(particles[:, 0] - rx[0], particles[:, 1] - rx[1])
        loss = self._loss(horizontal, particles[:, 2], float(rx[2]), measurement.frequency_hz)
        noise = measurement.noise_level_db if self.noise_level_db is None else self.noise_level_db
        return np.asarray(particles[:, 3] - loss - noise)

    def _log_likelihood(self, predicted: Array, measurement: Measurement) -> Array:
        if measurement.detected:
            return np.asarray(-0.5 * ((measurement.snr_db - predicted) / self.snr_sigma_db) ** 2)
        return np.asarray(log_ndtr((self.detection_threshold_db - predicted) / self.snr_sigma_db))

    def _loss(
        self, horizontal: Array, depth: Array, receiver_depth: float, frequency: float
    ) -> Array:
        if self.model is None:
            # By reciprocity the loss from a particle to the receiver equals the
            # loss from the receiver to the particle, which needs one field only.
            if not self.reciprocal:
                return np.asarray(
                    self._service.loss_many(horizontal, depth, receiver_depth, frequency)
                )
            return np.asarray(self._service.loss_many(horizontal, receiver_depth, depth, frequency))
        loss = self.model.point_loss_many(horizontal, depth, receiver_depth, frequency)
        if self.absorption != "none":
            loss = loss + absorption_db(
                self.absorption, frequency, np.hypot(horizontal, depth - receiver_depth)
            )
        return loss

    def update(self, measurement: Measurement, rng: np.random.Generator) -> None:
        log_likelihood = self._log_likelihood(self.predicted_snr_db(measurement), measurement)
        if self.restart_evidence:
            fresh = self._prior(PRIOR_DRAWS, rng)
            prior = np.exp(self._log_likelihood(self._predicted(fresh, measurement), measurement))
            belief = float(self.weights @ np.exp(log_likelihood))
            ratio = np.log(max(float(prior.mean()), 1e-30) / max(belief, 1e-30))
            self._against = max(self._against + ratio, 0.0)
            if self._against > np.log(self.restart_evidence):
                self.particles = self._prior(self.n, rng)
                self.weights = np.full(self.n, 1.0 / self.n)
                self._against = 0.0
                self.restarts += 1
                log_likelihood = self._log_likelihood(
                    self.predicted_snr_db(measurement), measurement
                )
        log_weights = np.log(self.weights + 1e-300) + log_likelihood
        log_weights -= float(np.max(log_weights))
        weights = np.exp(log_weights)
        total = weights.sum()
        if not np.isfinite(total) or total <= 0.0:
            # Every particle contradicts the measurement: keep the belief.
            return
        self.weights = weights / total
        if self.effective_samples < self.resample_fraction * self.n:
            self._resample(rng)

    @property
    def effective_samples(self) -> float:
        return float(1.0 / np.sum(self.weights**2))

    def _resample(self, rng: np.random.Generator) -> None:
        positions = (rng.random() + np.arange(self.n)) / self.n
        index = np.minimum(np.searchsorted(np.cumsum(self.weights), positions), self.n - 1)
        self.particles = self.particles[index]
        if self.roughening_m > 0.0:
            sigma = self.roughening_m
            if self.roughening_fraction > 0.0:
                spread = float(np.sqrt(self.particles[:, :2].var(axis=0).sum()))
                sigma = min(sigma, self.roughening_fraction * spread)
            self.particles[:, :2] += rng.normal(0.0, sigma, (self.n, 2))
            self.particles[:, :2] = np.clip(self.particles[:, :2], 0.0, self._bounds)
        if self.max_speed_m_s > 0.0 and self.velocity_roughening_m_s > 0.0:
            self.particles[:, 4:6] += rng.normal(0.0, self.velocity_roughening_m_s, (self.n, 2))
        self.weights = np.full(self.n, 1.0 / self.n)

    @property
    def mean(self) -> Array:
        return np.asarray(self.weights @ self.particles[:, :3])

    @property
    def spread_m(self) -> float:
        offset = self.particles[:, :2] - self.mean[:2]
        return float(np.sqrt(self.weights @ np.sum(offset**2, axis=1)))
