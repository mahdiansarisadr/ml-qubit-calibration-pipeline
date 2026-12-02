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

Time is wall-clock seconds. The drift is generated on a fixed 1-second grid (a "tape"), in chunks
of one hour, and held constant within each second. OU processes use their exact AR(1)
discretisation, and the telegraph signal switches with probability 1 - exp(-rate * 1 s) per second.
Because the tape does not depend on how the clock is advanced, two calibration policies run on the
same seed see exactly the same hidden trajectory (common random numbers), which makes policy
comparisons paired and fair.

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
from scipy.signal import lfilter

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


TAPE_DT = 1.0  # s, resolution of the drift tape
TAPE_CHUNK = 3600  # samples generated at a time


def _ar1(e: np.ndarray, a: float, x0: float) -> np.ndarray:
    """x_k = a x_{k-1} + e_k for k = 1..n, starting from x0 (vectorised AR(1))."""
    return lfilter([1.0], [1.0, -a], e, zi=[a * x0])[0]


class DriftTape:
    """The drift processes of one qubit on a 1-second grid, generated an hour at a time.

    Usable without the simulator, e.g. as the ground truth of a fast surrogate environment for RL.
    """

    NAMES = ("x_ou", "x_rw", "tls", "y_t1", "z_amp")

    def __init__(self, params: DriftParams, rng: np.random.Generator) -> None:
        self.params, self.rng = params, rng
        self.arrays = {k: np.zeros(1) for k in self.NAMES}

    def __len__(self) -> int:
        return len(self.arrays["x_ou"])

    def extend(self, n_needed: int) -> None:
        tape, d, rng = self.arrays, self.params, self.rng
        while len(tape["x_ou"]) < n_needed:
            n = TAPE_CHUNK
            e = rng.normal(size=(5, n))
            a_f = np.exp(-TAPE_DT / d.freq_ou_tau)
            a_t = np.exp(-TAPE_DT / d.t1_tau)
            flips = (
                rng.random(n) < (1 - np.exp(-d.tls_rate * TAPE_DT))
                if d.tls_shift != 0.0
                else np.zeros(n, bool)
            )
            new = {
                "x_ou": _ar1(d.freq_ou_std * np.sqrt(1 - a_f**2) * e[0], a_f, tape["x_ou"][-1]),
                "x_rw": tape["x_rw"][-1] + np.cumsum(d.freq_rw * np.sqrt(TAPE_DT / HOUR) * e[1]),
                "tls": (tape["tls"][-1] + np.cumsum(flips)) % 2,
                "y_t1": _ar1(d.t1_log_std * np.sqrt(1 - a_t**2) * e[2], a_t, tape["y_t1"][-1]),
                "z_amp": tape["z_amp"][-1] + np.cumsum(d.amp_rw * np.sqrt(TAPE_DT / HOUR) * e[3]),
            }
            for k, v in new.items():
                tape[k] = np.concatenate([tape[k], v])

    def at(self, t: float) -> dict[str, float]:
        i = int(np.floor(t / TAPE_DT + 1e-9))
        self.extend(i + 1)
        return {k: float(v[i]) for k, v in self.arrays.items()}

    def frequency_shift(self, t_end: float) -> np.ndarray:
        """Frequency offset (GHz) at every second from 0 to t_end."""
        n = int(np.floor(t_end / TAPE_DT)) + 1
        self.extend(n)
        a = self.arrays
        return a["x_ou"][:n] + a["x_rw"][:n] + a["tls"][:n] * self.params.tls_shift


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
        # a separate RNG per qubit for drift, so shot noise and drift are independent streams
        self._drift_rng = {
            q: np.random.default_rng([self.seed, 10_007, i]) for i, q in enumerate(self.qubits)
        }
        self._tapes = {q: DriftTape(self.drift[q], self._drift_rng[q]) for q in self.qubits}
        self.history: list[dict[str, float]] = []
        self._n_recorded = 0
        self._apply()
        self._record_until(0.0)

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

    # ------------------------------------------------------------------ the drift tape
    @property
    def _tape(self) -> dict[str, dict[str, np.ndarray]]:
        return {q: t.arrays for q, t in self._tapes.items()}

    def _at(self, q: str, t: float) -> dict[str, float]:
        return self._tapes[q].at(t)

    # ------------------------------------------------------------------ clock and drift
    def truth(self, qubit: str) -> TransmonParams:
        """Current hidden parameters (for scoring only)."""
        return replace(self.qubits[qubit])

    def tls_on(self, qubit: str) -> bool:
        return bool(self._at(qubit, self.clock)["tls"])

    def idle(self, seconds: float) -> None:
        """Let wall-clock time pass with no calibration experiment (e.g. user jobs run)."""
        self.advance(seconds)

    def advance(self, seconds: float) -> None:
        """Move the clock forward, recording truth every `record_every` seconds."""
        if seconds < 0:
            raise ValueError("time only moves forward")
        self.clock += seconds
        self._record_until(self.clock)
        self._apply()

    def _params_at(self, q: str, t: float) -> TransmonParams:
        base, d, s = self._base[q], self.drift[q], self._at(q, t)
        tls = s["tls"]
        t1 = base.t1 * np.exp(s["y_t1"]) * (d.tls_t1_factor if tls else 1.0)
        t2 = 1.0 / (1.0 / (2.0 * t1) + 1.0 / self._tphi[q])
        return replace(
            base,
            f_q=base.f_q + s["x_ou"] + s["x_rw"] + tls * d.tls_shift,
            t1=t1,
            t2=t2,
            rabi_rate=base.rabi_rate * (1.0 + s["z_amp"]),
        )

    def _apply(self) -> None:
        for q in self._base:
            self.qubits[q] = self._params_at(q, self.clock)
        self._cache.clear()  # propagators depend on the parameters

    def _record_until(self, t: float) -> None:
        while self._n_recorded * self.record_every <= t + 1e-9:
            tr = self._n_recorded * self.record_every
            for q in self._base:
                p = self._params_at(q, tr)
                self.history.append(
                    {
                        "time_s": tr,
                        "qubit": q,
                        "f_q": p.f_q,
                        "t1": p.t1,
                        "t2": p.t2,
                        "rabi_rate": p.rabi_rate,
                        "tls": float(self._at(q, tr)["tls"]),
                    }
                )
            self._n_recorded += 1

    # ------------------------------------------------------------------ experiments cost time
    def _measure(self, p: TransmonParams, p_exc: np.ndarray, shots: int) -> np.ndarray:
        out = super()._measure(p, p_exc, shots)
        self.advance(shots * np.size(p_exc) * self.rep_time)
        return out

    def readout_iq(self, qubit: str, prepare_excited: bool, shots: int, *args, **kwargs) -> np.ndarray:
        out = super().readout_iq(qubit, prepare_excited, shots, *args, **kwargs)
        self.advance(shots * self.rep_time)
        return out
