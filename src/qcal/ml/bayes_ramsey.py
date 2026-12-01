"""Adaptive Bayesian Ramsey: estimate a qubit frequency with as few shots as possible.

A grid sweep spends the same shots on every delay, whether or not that delay is still informative.
This estimator keeps a posterior over the detuning delta = f_q - f_drive and, before each batch of
shots, picks the Ramsey delay t and the phase phi of the second pi/2 pulse that minimise the
*expected posterior variance* after the batch (a one-step Bayes-optimal design).

Measurement model (verified numerically against the simulator; delta in GHz, t in ns):

    P(read 1 | delta; t, phi) = a + b * exp(-t / T2*) * cos(2 pi delta (t + t0) + phi + phi0)

- a and b (offset and contrast) absorb readout assignment errors and pulse imperfections. They are
  measured at the start from two t = 0 points (phi = 0 gives the top of the fringe, phi = pi the
  bottom), and those shots count toward the budget.
- t0 is the pulse duration. Free evolution effectively runs between the centres of the two pulses.
- phi0 is a fixed phase offset added by the pulses themselves (e.g. an AC Stark shift through the
  third transmon level; about 0.07 rad on the default device without DRAG). It does not depend on
  delta, but at long delays an unmodelled phi0 looks like a frequency error of phi0 / (2 pi t), about
  0.5 kHz here. It is measured once, right after a full calibration (`measure_phase_offset`), and
  reused.
- T2* comes from the calibration state.

Using two or more phases makes the sign of delta observable, so no deliberate detuning is needed.

Optionally the prior is a mixture of the Gaussian and a small-weight wide Gaussian ("the frequency
may have jumped"). The expected-variance design then spends a few short-delay shots to rule a jump
in or out before going to long delays, where a jump would otherwise hide behind an alias.

The posterior lives on a grid. When it becomes narrow compared with the grid, the grid is rebuilt
around it and the posterior is recomputed exactly from the prior and all data so far. Resolution
therefore follows the posterior, with no approximation from interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln, logsumexp

N_GRID = 801


@dataclass
class RamseyRecord:
    t: float  # ns
    phase: float  # rad
    k: int  # shots read as 1
    n: int  # shots


@dataclass
class BayesRamsey:
    """Posterior over detuning delta (GHz) given Ramsey data, with a Gaussian prior."""

    prior_mean: float  # GHz
    prior_std: float  # GHz
    t2: float  # ns
    a: float = 0.5
    b: float = 0.5
    t0: float = 20.0  # ns
    phi0: float = 0.0  # rad
    mix_weight: float = 0.0  # optional wide prior component ("the frequency jumped")
    mix_std: float = 0.0  # GHz
    records: list[RamseyRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._n_grid = N_GRID if self.mix_weight == 0 else 4 * N_GRID
        width = self.prior_std if self.mix_weight == 0 else max(self.prior_std, self.mix_std)
        self._make_grid(self.prior_mean, 6 * width)

    def log_prior(self, delta: np.ndarray) -> np.ndarray:
        narrow = -0.5 * ((delta - self.prior_mean) / self.prior_std) ** 2 - np.log(self.prior_std)
        if self.mix_weight == 0:
            return narrow
        wide = -0.5 * ((delta - self.prior_mean) / self.mix_std) ** 2 - np.log(self.mix_std)
        return np.logaddexp(np.log1p(-self.mix_weight) + narrow, np.log(self.mix_weight) + wide)

    # ---------------------------------------------------------------- model
    def p1(self, delta: np.ndarray, t: float, phase: float) -> np.ndarray:
        fringe = np.exp(-t / self.t2) * np.cos(2 * np.pi * delta * (t + self.t0) + phase + self.phi0)
        return np.clip(self.a + self.b * fringe, 1e-6, 1 - 1e-6)

    def _loglik(self, delta: np.ndarray, r: RamseyRecord) -> np.ndarray:
        p = self.p1(delta, r.t, r.phase)
        return r.k * np.log(p) + (r.n - r.k) * np.log1p(-p)

    # ---------------------------------------------------------------- posterior
    def _make_grid(self, centre: float, half_width: float) -> None:
        self.grid = np.linspace(centre - half_width, centre + half_width, self._n_grid)
        logp = self.log_prior(self.grid)
        for r in self.records:
            logp = logp + self._loglik(self.grid, r)
        self._set(logp)

    def _set(self, logp: np.ndarray) -> None:
        w = np.exp(logp - logp.max())
        self.w = w / w.sum()

    @property
    def mean(self) -> float:
        return float(self.w @ self.grid)

    @property
    def std(self) -> float:
        m = self.mean
        return float(np.sqrt(max(self.w @ (self.grid - m) ** 2, 0.0)))

    def update(self, t: float, phase: float, k: int, n: int) -> None:
        r = RamseyRecord(float(t), float(phase), int(k), int(n))
        self.records.append(r)
        logp = np.log(np.maximum(self.w, 1e-300)) + self._loglik(self.grid, r)
        self._set(logp)
        span = self.grid[-1] - self.grid[0]
        step = self.grid[1] - self.grid[0]
        # rebuild when the posterior is narrow relative to the grid (but keep it well resolved)
        if self.std < span / 40 or self.std < 4 * step:
            self._n_grid = N_GRID
            self._make_grid(self.mean, max(12 * self.std, 1e-9))

    # ---------------------------------------------------------------- design
    def expected_variance(self, t: float, phase: float, n: int) -> float:
        """Posterior variance expected after n more shots at (t, phase), averaged over outcomes."""
        keep = self.w > 1e-8 * self.w.max()
        x, w = self.grid[keep], self.w[keep] / self.w[keep].sum()
        p = self.p1(x, t, phase)
        k = np.arange(n + 1)[:, None]
        logc = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
        like = np.exp(logc + k * np.log(p) + (n - k) * np.log1p(-p))  # (n+1, G)
        z = like @ w
        m1 = like @ (w * x)
        m2 = like @ (w * x * x)
        ok = z > 1e-300
        return float(np.sum(m2[ok] - m1[ok] ** 2 / z[ok]))

    def choose(self, delays: np.ndarray, phases: np.ndarray, n: int) -> tuple[float, float]:
        best, best_v = (float(delays[0]), float(phases[0])), np.inf
        for t in delays:
            for ph in phases:
                v = self.expected_variance(float(t), float(ph), n)
                if v < best_v:
                    best, best_v = (float(t), float(ph)), v
        return best


def candidate_delays(t2: float, n: int = 24, t_min: float = 40.0) -> np.ndarray:
    """Geometric grid of Ramsey delays up to about T2*. Longer delays give finer frequency
    resolution but less contrast; the design trades the two off."""
    return np.geomspace(t_min, max(1.2 * t2, 2 * t_min), n)


PHASES = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2])


def log_likelihood(model: BayesRamsey, grid: np.ndarray) -> np.ndarray:
    """Log-likelihood of all of the model's records at each detuning in `grid`."""
    out = np.zeros_like(grid)
    for r in model.records:
        out += model._loglik(grid, r)
    return out


def log_evidence(model: BayesRamsey, mean: float, std: float, half_width: float, n: int = 8001) -> float:
    """log p(data | delta ~ N(mean, std)), integrated on a fine grid of +/- half_width around mean."""
    grid = np.linspace(mean - half_width, mean + half_width, n)
    logprior = -0.5 * ((grid - mean) / std) ** 2 - np.log(std * np.sqrt(2 * np.pi))
    return float(logsumexp(log_likelihood(model, grid) + logprior) + np.log(grid[1] - grid[0]))


def likelihood_moments(model: BayesRamsey, centre: float, half_width: float, n: int = 4001):
    """Mean and variance of the normalised likelihood (flat prior) within centre +/- half_width.
    This is the data-only "measurement" of delta, used to learn the drift rate without the forecast
    prior shrinking the increments."""
    grid = np.linspace(centre - half_width, centre + half_width, n)
    ll = log_likelihood(model, grid)
    w = np.exp(ll - ll.max())
    w /= w.sum()
    m = float(w @ grid)
    return m, float(w @ (grid - m) ** 2)
