"""A drifting virtual QPU: hidden parameters change with wall-clock time, and experiments cost time.

Real transmon parameters are not constant. Over minutes to days, the qubit frequency wanders,
T1 fluctuates, and two-level-system (TLS) defects switch on and off. This module adds a simple,
explicit model of that to `VirtualQPU`:

- **Frequency.** f_q(t) = f_q0 + x_ou(t) + x_rw(t) + tls(t) * tls_shift.
  - x_ou is an Ornstein-Uhlenbeck process (stationary std `freq_ou_std`, correlation time
    `freq_ou_tau`).
  - x_rw is a slow random walk (`freq_rw` GHz per sqrt(hour)).
  - tls(t) in {0, 1} is a random telegraph signal: a TLS defect switching on and off at rate
    `tls_rate`.
- **T1.** T1(t) = T1_0 * exp(y(t)) * (tls_t1_factor if tls(t) else 1), with y an OU process in log
  space. Pure dephasing T_phi is held fixed, so T2 follows T1 through 1/T2 = 1/(2 T1) + 1/T_phi.
- **Drive strength.** rabi_rate(t) = rabi_rate_0 * (1 + z(t)), with z a slow random walk (for
  example, amplifier gain drift). This detunes calibrated pi-pulse amplitudes.

Time is wall-clock seconds. The processes are stepped exactly (OU by its exact discretisation, the
telegraph signal by sampling the parity of a Poisson number of switches), so a single large step
has the same statistics as many small ones.

Every averaged experiment advances the clock by shots x points x `rep_time` (the repetition time
per shot, including reset). Single-shot readout does the same. Parameters are frozen *during* one
experiment call, which is a good approximation when an experiment takes seconds and drift takes
minutes to hours. `idle(seconds)` advances the clock with no experiment, as when the device runs
user jobs between calibrations.

The truth stays hidden from calibration code. `truth()` and `history` exist only to score
calibration strategies.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from qcal.sim.qpu import TransmonParams, VirtualQPU

HOUR = 3600.0


@dataclass
class DriftParams:
    """How one qubit drifts. Frequencies in GHz, times in seconds."""

    freq_ou_std: float = 15e-6  # stationary std of the OU frequency wander (15 kHz)
    freq_ou_tau: float = 2 * HOUR  # its correlation time
    freq_rw: float = 4e-6  # random-walk frequency diffusion, GHz per sqrt(hour)
    tls_shift: float = 0.0  # frequency shift while the TLS is "on", GHz (0 = no TLS)
    tls_rate: float = 1 / (3 * HOUR)  # TLS switching rate, per second
    tls_t1_factor: float = 0.6  # T1 multiplier while the TLS is on
    t1_log_std: float = 0.15  # stationary std of log(T1)
    t1_tau: float = 1 * HOUR  # correlation time of log(T1)
    amp_rw: float = 1.5e-3  # relative drive-strength random walk, per sqrt(hour)


@dataclass
class _DriftState:
    x_ou: float = 0.0
    x_rw: float = 0.0
    tls: int = 0
    y_t1: float = 0.0
    z_amp: float = 0.0


def _ou_step(x: float, std: float, tau: float, dt: float, rng: np.random.Generator) -> float:
    if std == 0.0:
        return 0.0
    a = np.exp(-dt / tau)
    return float(a * x + std * np.sqrt(1 - a * a) * rng.normal())


@dataclass
class DriftingQPU(VirtualQPU):
    """`VirtualQPU` whose hidden parameters drift with a wall clock that experiments advance."""

    drift: dict[str, DriftParams] = field(default_factory=dict)
    rep_time: float = 200e-6  # seconds per shot (readout + reset)
    record_every: float = 60.0  # seconds between entries of `history`

    def __post_init__(self) -> None:
        super().__post_init__()
        self.clock = 0.0
        self._base = {q: replace(p) for q, p in self.qubits.items()}
        self._tphi = {}
        for q, p in self._base.items():
            rate_phi = 1.0 / p.t2 - 1.0 / (2.0 * p.t1)
            self._tphi[q] = 1.0 / rate_phi if rate_phi > 0 else np.inf
        for q in self.qubits:
            self.drift.setdefault(q, DriftParams())
        # a separate RNG for drift, so shot noise and drift are independent streams
        self._drift_rng = np.random.default_rng(self.seed + 10_007)
        self._state = {q: _DriftState() for q in self.qubits}
        self.history: list[dict[str, float]] = []
        self._next_record = 0.0
        self._apply()
        self._record()

    @classmethod
    def random(cls, n_qubits: int = 2, seed: int = 0, tls_qubits: tuple[int, ...] = (1,), **kwargs):
        """Random device (same parameters as `VirtualQPU.random`) with default drift; qubits whose
        index is in `tls_qubits` also have a TLS defect with a random 40-120 kHz frequency shift."""
        base = VirtualQPU.random(n_qubits=n_qubits, seed=seed)
        rng = np.random.default_rng(seed + 99)
        drift = {}
        for i, q in enumerate(base.qubits):
            d = DriftParams()
            if i in tls_qubits:
                d.tls_shift = float(rng.choice([-1, 1]) * rng.uniform(40e-6, 120e-6))
            drift[q] = d
        return cls(qubits=base.qubits, seed=base.seed, drift=drift, **kwargs)

    # ------------------------------------------------------------------ clock and drift
    def truth(self, qubit: str) -> TransmonParams:
        """Current hidden parameters (for scoring only)."""
        return replace(self.qubits[qubit])

    def tls_on(self, qubit: str) -> bool:
        return bool(self._state[qubit].tls)

    def idle(self, seconds: float) -> None:
        """Let wall-clock time pass with no calibration experiment (e.g. user jobs run)."""
        self.advance(seconds)

    def advance(self, seconds: float) -> None:
        """Step all drift processes forward, recording truth at least every `record_every` s."""
        if seconds < 0:
            raise ValueError("time only moves forward")
        end = self.clock + seconds
        while True:
            target = min(end, self._next_record)
            if target > self.clock:
                self._step(target - self.clock)
                self.clock = target
            if self.clock >= self._next_record:
                self._apply()
                self._record()  # sets _next_record past the clock, so the loop progresses
            if self.clock >= end:
                break
        self._apply()

    def _step(self, dt: float) -> None:
        rng = self._drift_rng
        for q, s in self._state.items():
            d = self.drift[q]
            s.x_ou = _ou_step(s.x_ou, d.freq_ou_std, d.freq_ou_tau, dt, rng)
            s.x_rw += d.freq_rw * np.sqrt(dt / HOUR) * rng.normal()
            if d.tls_shift != 0.0 and rng.poisson(d.tls_rate * dt) % 2 == 1:
                s.tls = 1 - s.tls
            s.y_t1 = _ou_step(s.y_t1, d.t1_log_std, d.t1_tau, dt, rng)
            s.z_amp += d.amp_rw * np.sqrt(dt / HOUR) * rng.normal()

    def _apply(self) -> None:
        for q, base in self._base.items():
            s, d = self._state[q], self.drift[q]
            t1 = base.t1 * np.exp(s.y_t1) * (d.tls_t1_factor if s.tls else 1.0)
            t2 = 1.0 / (1.0 / (2.0 * t1) + 1.0 / self._tphi[q])
            self.qubits[q] = replace(
                base,
                f_q=base.f_q + s.x_ou + s.x_rw + s.tls * d.tls_shift,
                t1=t1,
                t2=t2,
                rabi_rate=base.rabi_rate * (1.0 + s.z_amp),
            )
        self._cache.clear()  # propagators depend on the parameters

    def _record(self) -> None:
        for q, p in self.qubits.items():
            self.history.append(
                {
                    "time_s": self.clock,
                    "qubit": q,
                    "f_q": p.f_q,
                    "t1": p.t1,
                    "t2": p.t2,
                    "rabi_rate": p.rabi_rate,
                    "tls": float(self._state[q].tls),
                }
            )
        self._next_record = self.clock + self.record_every

    # ------------------------------------------------------------------ experiments cost time
    def _measure(self, p: TransmonParams, p_exc: np.ndarray, shots: int) -> np.ndarray:
        out = super()._measure(p, p_exc, shots)
        self.advance(shots * np.size(p_exc) * self.rep_time)
        return out

    def readout_iq(self, qubit: str, prepare_excited: bool, shots: int, *args, **kwargs) -> np.ndarray:
        out = super().readout_iq(qubit, prepare_excited, shots, *args, **kwargs)
        self.advance(shots * self.rep_time)
        return out
