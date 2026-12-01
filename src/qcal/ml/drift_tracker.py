"""Forecast-driven frequency tracking: decide *when* to recalibrate, and flag jumps.

A fixed recalibration schedule either wastes device time (checking too often) or lets the
frequency drift too far (checking too rarely). `FrequencyTracker` instead keeps a forecast of how
uncertain the current frequency estimate is and recalibrates only when that uncertainty reaches a
threshold.

- **Forecast.** Between checks the frequency is modelled as a random walk, so the predicted
  variance grows linearly: var(t) = var_post + q * (t - t_last). The diffusion rate q is *learned*
  from the calibration history: each increment d between consecutive estimates, taken dt apart, has
  E[d^2] = q dt + (measurement variances). We use the robust estimate
  q = median(d^2 / dt) / 0.455, where 0.455 is the median of a chi-squared(1) variable. Increments
  flagged as jumps are excluded. Until enough history exists, a conservative prior rate is used.
- **Next check.** The tracker schedules it when the predicted std reaches `sigma_threshold`,
  clipped to [min_interval, max_interval].
- **Check.** An adaptive Bayesian Ramsey whose prior is the forecast: a narrow Gaussian, so few
  shots are needed. The prior is mixed with a small-probability wide component ("the frequency
  jumped", e.g. a TLS switched). The posterior probability of that component is the anomaly score.
  Because the wide component is part of the prior, the experiment design itself spends a few
  short-delay shots to rule a jump in or out. Each check also starts with two fixed short "sentinel"
  delays, because a jump equal to a multiple of 1/t is invisible (an alias) at delay t. Above
  `jump_threshold` the check is flagged as a jump (an anomaly event).

Two safeguards keep the learning loop stable. First, q is a MAP estimate with a log-normal prior
around `q_prior` (width a factor of e), so a few early, quiet checks cannot collapse it. The price:
`q_prior` should be within about an order of magnitude of the truth. Far below it, checks are so
rare that the history fills slowly, and the prior keeps pulling the estimate down. Second, an
interval may be at most `max_growth` times the previous one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from qcal.ml.bayes_ramsey import log_evidence, log_likelihood
from qcal.nodes.adaptive_ramsey import run_adaptive
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState


@dataclass
class TrackerConfig:
    sigma_threshold: float = 3e-6  # GHz: recalibrate when the forecast std reaches this
    target_ratio: float = 0.4  # each check aims for a posterior std of target_ratio * threshold
    min_interval: float = 30.0  # s
    max_interval: float = 3600.0  # s
    q_prior: float = (20e-6) ** 2 / 3600  # GHz^2/s: conservative prior diffusion (20 kHz/sqrt(h))
    q_min_history: int = 20  # checks needed before the learned rate is used
    q_prior_log_std: float = 1.0  # width of the log-normal prior on q
    max_growth: float = 2.0  # an interval may be at most this many times the previous one
    q_window: int = 200  # most recent checks used to learn the rate
    q_refit_every: int = 5  # re-learn the rate every this many checks
    jump_std: float = 150e-6  # GHz: width of the "frequency jumped" prior component
    jump_prior: float = 0.01  # prior probability of a jump at each check
    jump_threshold: float = 0.5  # posterior jump probability above which a check is flagged
    sentinel_delays: tuple[float, ...] = (2000.0, 5000.0)  # ns, measured first in every check
    shots_per_step: int = 50
    max_shots: int = 10_000


@dataclass
class FrequencyTracker:
    """Tracks one qubit's frequency on a (drifting) device with forecast-triggered checks."""

    qubit: str
    config: TrackerConfig = field(default_factory=TrackerConfig)
    events: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._var = None  # posterior variance of the current estimate, GHz^2
        self._t_last = None
        self._q = self.config.q_prior
        self._last_interval = None
        # per past check: (log-likelihood on the fixed evidence grid, v_prev, dt)
        self._history: list[tuple[np.ndarray, float, float]] = []
        half = 6 * self.config.jump_std
        self._egrid = np.linspace(-half, half, 8001)

    # ------------------------------------------------------------------ forecast
    @property
    def q(self) -> float:
        """Diffusion rate (GHz^2 / s), learned from the history once there is enough of it."""
        return self._q

    def _refit_q(self) -> None:
        c = self.config
        hist = self._history[-c.q_window :]
        if len(hist) < c.q_min_history:
            return
        g = self._egrid
        dg = g[1] - g[0]
        qs = c.q_prior * np.logspace(-2.5, 1.5, 41)
        lw = np.log(c.jump_prior) - 0.5 * (g / c.jump_std) ** 2 - np.log(c.jump_std * np.sqrt(2 * np.pi))
        score = np.zeros_like(qs)
        for ll, v, dt in hist:
            var = v + qs[:, None] * dt  # (Q, 1)
            ln = np.log1p(-c.jump_prior) - 0.5 * g**2 / var - 0.5 * np.log(2 * np.pi * var)
            score += logsumexp(ll[None, :] + np.logaddexp(ln, lw[None, :]), axis=1) + np.log(dg)
        score += -0.5 * (np.log(qs / c.q_prior) / c.q_prior_log_std) ** 2
        self._q = float(qs[int(np.argmax(score))])

    def forecast_std(self, now: float) -> float:
        return float(np.sqrt(self._var + self.q * (now - self._t_last)))

    def next_check(self) -> float:
        c = self.config
        dt = (c.sigma_threshold**2 - self._var) / self.q
        hi = (
            c.max_interval
            if self._last_interval is None
            else min(c.max_interval, c.max_growth * self._last_interval)
        )
        return self._t_last + float(np.clip(dt, c.min_interval, max(hi, c.min_interval)))

    def start(self, now: float, std: float) -> None:
        """Begin tracking after a full calibration with frequency uncertainty `std` (GHz)."""
        self._var, self._t_last = std**2, now

    # ------------------------------------------------------------------ check
    def check(self, qpu: VirtualQPU, state: CalibrationState) -> dict:
        c = self.config
        cal = state.qubit(self.qubit)
        t_start = qpu.clock
        sigma = self.forecast_std(t_start)
        target = c.target_ratio * c.sigma_threshold
        post, shots, _ = run_adaptive(
            qpu,
            cal,
            self.qubit,
            0.0,
            sigma,
            target,
            c.shots_per_step,
            c.max_shots,
            contrast_shots=100,
            mix_weight=c.jump_prior,
            mix_std=c.jump_std,
            sentinel_delays=c.sentinel_delays,
        )

        # anomaly score: posterior probability that the frequency jumped (Bayes factor of the wide
        # prior component against the forecast)
        half = 6 * c.jump_std
        log_n = log_evidence(post, 0.0, sigma, half)
        log_w = log_evidence(post, 0.0, c.jump_std, half)
        log_odds = np.log(c.jump_prior) + log_w - np.log1p(-c.jump_prior) - log_n
        p_jump = float(1 / (1 + np.exp(-np.clip(log_odds, -700, 700))))
        jump = p_jump > c.jump_threshold

        f_new = cal.f_q + post.mean
        now = qpu.clock
        self._history.append((log_likelihood(post, self._egrid), self._var, t_start - self._t_last))
        if len(self._history) % c.q_refit_every == 0:
            self._refit_q()

        state.update(self.qubit, "tracker_check", {"f_q": float(f_new)})
        self._last_interval = t_start - self._t_last
        self._var, self._t_last = post.std**2, now
        event = {
            "time_s": now,
            "qubit": self.qubit,
            "forecast_std_khz": sigma * 1e6,
            "posterior_std_khz": post.std * 1e6,
            "shift_khz": post.mean * 1e6,
            "p_jump": p_jump,
            "jump": jump,
            "shots": shots,
            "device_time_s": now - t_start,
            "q_khz2_per_h": self.q * 1e12 * 3600,
        }
        self.events.append(event)
        return event
