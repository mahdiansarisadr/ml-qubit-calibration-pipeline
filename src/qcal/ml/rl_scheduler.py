"""Reinforcement learning for *when* to recalibrate, with a fast surrogate environment.

Running the full simulator for RL training would be far too slow: a single simulated day per
qubit takes minutes. So the agent trains on a surrogate built from pieces measured in stage 3:

- **Truth.** One qubit's frequency drift from `DriftTape`, the same generator the simulator uses.
  Drift parameters are randomised per episode (domain randomisation), so the agent must work out
  how fast its qubit drifts from what it measures: OU std 8-25 kHz, OU time 1-4 h, random walk
  2-8 kHz/sqrt(h), and a TLS defect on half the qubits (40-120 kHz shift, one switch per 1.5-6 h).
- **A check.** It returns the true frequency plus N(0, sigma_m^2) with sigma_m = 1 kHz, the
  posterior std the tracker's adaptive checks reached in stage 3c. Jumps are always caught, as
  in 3c, where the sentinel check detected every switch.
- **Time step and action.** Time advances in fixed 30 s steps, and each step the agent chooses
  "wait" or "check now". A first version let the agent choose a wait length (30 s to 1 h) per
  decision. PPO then collapsed to always checking every 30 s, because discounting per decision
  rather than per unit of time made short waits look cheap. Fixed time steps make the discount
  mean the same thing whatever the agent does.
- **Reward.** Each step: -(sum over its seconds of error^2) / (3600 kHz^2 s), minus lambda if it
  checks. The error is the estimate minus the truth, in kHz. lambda prices device time: a larger
  lambda gives fewer checks.

Observation, all from the agent's own measurements (nothing hidden):
- the time since the last check;
- the forecast variance (sigma_m^2 + q_ewma times the time since the last check), the quantity
  the tracker's rule thresholds;
- the last innovation (new estimate minus old) in kHz;
- an exponentially weighted diffusion estimate;
- whether the last check saw a jump, and the time since the last jump;
- the time of day.

The same observation can be computed from real tracker checks, so a trained agent can schedule
checks on the full simulator (`RLScheduledTracker`).

Baselines on the same surrogate:
- fixed intervals;
- the tracker's threshold rule with a diffusion rate learned from its own innovations;
- the same rule given the true diffusion rate (an oracle).
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from qcal.sim.drift import HOUR, DriftParams, DriftTape

STEP = 30  # s
WAITS = np.array([30, 60, 120, 240, 480, 900, 1800, 3600], dtype=float)  # fixed-interval baselines
SIGMA_M = 1.0  # kHz, measurement noise of one check
OBS_DIM = 8


def random_drift(rng: np.random.Generator) -> DriftParams:
    d = DriftParams(
        freq_ou_std=rng.uniform(8e-6, 25e-6),
        freq_ou_tau=rng.uniform(1, 4) * HOUR,
        freq_rw=rng.uniform(2e-6, 8e-6),
    )
    if rng.random() < 0.5:
        d.tls_shift = float(rng.choice([-1, 1]) * rng.uniform(40e-6, 120e-6))
        d.tls_rate = 1 / (rng.uniform(1.5, 6) * HOUR)
    return d


def effective_diffusion(d: DriftParams) -> float:
    """Short-time frequency diffusion, kHz^2 per second (OU + random walk; jumps excluded)."""
    return (2 * (d.freq_ou_std * 1e6) ** 2 / d.freq_ou_tau) + (d.freq_rw * 1e6) ** 2 / HOUR


@dataclass
class ObsState:
    """Running features computed from check results only."""

    last_wait: float = 60.0
    innovation: float = 0.0
    q_ewma: float = 0.1  # kHz^2/s
    jump: bool = False
    since_jump: float = 24 * HOUR
    t: float = 0.0

    def update(self, wait: float, innovation_khz: float, jump: bool) -> None:
        self.t += wait
        self.last_wait = wait
        self.innovation = innovation_khz
        self.jump = jump
        self.since_jump = 0.0 if jump else self.since_jump + wait
        if not jump:
            inst = max(innovation_khz**2 - 2 * SIGMA_M**2, 0.0) / wait
            self.q_ewma = 0.9 * self.q_ewma + 0.1 * inst

    def vector(self, since_check: float) -> np.ndarray:
        forecast_var = SIGMA_M**2 + self.q_ewma * since_check
        return np.array(
            [
                np.log1p(since_check / 60),
                np.log(forecast_var),
                np.log(self.last_wait / 60),
                np.clip(self.innovation / 10, -10, 10),
                np.log(self.q_ewma + 1e-4),
                float(self.jump),
                np.log1p(self.since_jump / 60),
                (self.t + since_check) / (24 * HOUR),
            ],
            dtype=np.float32,
        )


class RecalibrationEnv(gym.Env):
    """One qubit, one day, in 30 s steps. Action 0 = wait, 1 = check now."""

    metadata = {"render_modes": []}

    def __init__(self, lam: float = 1.0, horizon: float = 24 * HOUR, seed: int | None = None):
        super().__init__()
        self.lam, self.horizon = lam, horizon
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(-30, 30, shape=(OBS_DIM,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.params = (options or {}).get("params") or random_drift(self._rng)
        tape = DriftTape(self.params, np.random.default_rng(self._rng.integers(2**63)))
        self.truth = tape.frequency_shift(self.horizon) * 1e6  # kHz, one value per second
        self.tls = tape.arrays["tls"][: len(self.truth)].copy()
        self.t = 0
        self.t_check = 0
        self.est = self.truth[0] + self._rng.normal(0, SIGMA_M)
        self.obs = ObsState()
        self.err2 = 0.0
        self.checks = 0
        return self._observe(), {}

    @property
    def since_check(self) -> float:
        return float(self.t - self.t_check)

    def _observe(self) -> np.ndarray:
        return self.obs.vector(self.since_check)

    def step(self, action: int):
        reward = 0.0
        if int(action) == 1 and self.t > self.t_check:
            new = self.truth[self.t] + self._rng.normal(0, SIGMA_M)
            jump = bool(self.tls[self.t] != self.tls[self.t_check])
            self.obs.update(self.since_check, new - self.est, jump)
            self.est = new
            self.t_check = self.t
            self.checks += 1
            reward -= self.lam
        t_end = min(self.t + STEP, len(self.truth) - 1)
        e2 = float(np.sum((self.truth[self.t : t_end] - self.est) ** 2))
        self.err2 += e2
        reward -= e2 / 3600.0
        self.t = t_end
        done = t_end >= len(self.truth) - 1
        info = {"rms_khz": np.sqrt(self.err2 / max(self.t, 1)), "checks": self.checks}
        return self._observe(), reward, done, False, info


# ---------------------------------------------------------------------- baseline policies


class FixedPolicy:
    def __init__(self, wait: float):
        self.wait = wait

    def __call__(self, obs, env) -> int:
        return int(env.since_check >= self.wait)


class ThresholdPolicy:
    """The tracker's rule: wait until the forecast std, sqrt(sigma_m^2 + q dt), reaches the
    threshold. q is learned from innovations (q_ewma), or given (oracle)."""

    def __init__(self, threshold_khz: float, oracle: bool = False):
        self.thr, self.oracle = threshold_khz, oracle

    def __call__(self, obs, env) -> int:
        q = effective_diffusion(env.params) if self.oracle else max(env.obs.q_ewma, 1e-4)
        return int(SIGMA_M**2 + q * env.since_check >= self.thr**2)


def evaluate(policy, lam: float, episodes: int, seed: int = 0) -> dict:
    """Mean RMS error (kHz), checks per day and return over `episodes` surrogate days."""
    env = RecalibrationEnv(lam=lam)
    rms, checks, ret = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            obs, r, done, _, info = env.step(policy(obs, env))
            total += r
        rms.append(info["rms_khz"])
        checks.append(info["checks"])
        ret.append(total)
    return {
        "rms_khz": float(np.sqrt(np.mean(np.square(rms)))),
        "checks_per_day": float(np.mean(checks)),
        "return": float(np.mean(ret)),
        "return_se": float(np.std(ret) / np.sqrt(episodes)),
    }


# ---------------------------------------------------------------------- transfer to the simulator


class RLScheduledTracker:
    """Runs the stage-3c tracker's checks on the full simulator, but lets a trained agent decide
    *when*. The agent sees the same features as in the surrogate, computed from the real check
    results (shift relative to the previous estimate, jump flag). Its "check now?" decision is
    evaluated in 30 s steps after each check, up to one hour."""

    def __init__(self, tracker, model, vecnorm=None):
        self.tracker, self.model, self.vecnorm = tracker, model, vecnorm
        self.obs = ObsState()
        self._t_last = None

    def start(self, now: float, std: float) -> None:
        self.tracker.start(now, std)
        self._t_last = now

    def next_check(self) -> float:
        for k in range(1, int(3600 / STEP) + 1):
            o = self.obs.vector(k * STEP)
            if self.vecnorm is not None:
                o = self.vecnorm.normalize_obs(o)
            if int(self.model.predict(o, deterministic=True)[0]) == 1:
                return self._t_last + k * STEP
        return self._t_last + 3600.0

    def check(self, qpu, state) -> dict:
        wait = qpu.clock - self._t_last
        event = self.tracker.check(qpu, state)
        self.obs.update(max(wait, STEP), event["shift_khz"], bool(event["jump"]))
        self._t_last = qpu.clock
        return event
