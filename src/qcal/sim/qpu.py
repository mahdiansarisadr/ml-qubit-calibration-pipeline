"""A virtual quantum processor: driven, decohering 3-level transmons simulated with QuTiP.

Units: frequencies in GHz, times in ns. Hamiltonians are in rad/ns, so they carry 2*pi.

Each qubit is modelled in the frame rotating at the drive frequency f_d:

    H = Delta * n + (alpha / 2) * a^dag a^dag a a + (Omega / 2) * (a + a^dag)

with Delta = 2*pi*(f_q - f_d), alpha = 2*pi*anharmonicity and Omega = 2*pi*rabi_rate*amp.
Decoherence: amplitude damping sqrt(1/T1) a and pure dephasing sqrt(2/T_phi) n, where
1/T2 = 1/(2 T1) + 1/T_phi.

Readout returns the fraction of single shots assigned to "excited": population outside |0>
goes through a binary assignment channel (p_0->1, p_1->0), then binomial shot noise.

The true parameters are hidden from calibration code. Nodes only see measurement results,
exactly as on hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import qutip as qt


@dataclass
class TransmonParams:
    """True (hidden) physical parameters of one transmon."""

    f_q: float = 5.100  # qubit frequency, GHz
    anharmonicity: float = -0.250  # GHz
    rabi_rate: float = 0.025  # GHz of Rabi frequency per unit drive amplitude
    t1: float = 40_000.0  # ns
    t2: float = 30_000.0  # ns (must satisfy t2 <= 2*t1)
    p01: float = 0.02  # readout: P(read 1 | state 0)
    p10: float = 0.04  # readout: P(read 0 | state 1)

    def __post_init__(self) -> None:
        if self.t2 > 2 * self.t1:
            raise ValueError("T2 cannot exceed 2*T1")


@dataclass
class VirtualQPU:
    """A small set of independent transmons with hidden parameters and a seeded RNG."""

    qubits: dict[str, TransmonParams]
    levels: int = 3
    seed: int = 0
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        n = self.levels
        self._a = qt.destroy(n)
        self._n = self._a.dag() * self._a
        self._kerr = self._a.dag() * self._a.dag() * self._a * self._a
        self._g = qt.ket2dm(qt.basis(n, 0))

    @classmethod
    def random(cls, n_qubits: int = 2, seed: int = 0) -> VirtualQPU:
        """A device with plausible but randomised parameters (what you'd face on a new chip)."""
        rng = np.random.default_rng(seed)
        qubits = {}
        for i in range(n_qubits):
            t1 = rng.uniform(25_000, 80_000)
            qubits[f"q{i}"] = TransmonParams(
                f_q=rng.uniform(4.8, 5.4),
                anharmonicity=rng.uniform(-0.30, -0.20),
                rabi_rate=0.025 * rng.uniform(0.7, 1.3),
                t1=t1,
                t2=rng.uniform(0.3, 1.5) * t1,
                p01=rng.uniform(0.01, 0.04),
                p10=rng.uniform(0.02, 0.06),
            )
        return cls(qubits=qubits, seed=seed + 1)

    # ------------------------------------------------------------------ physics helpers
    def _c_ops(self, p: TransmonParams) -> list[qt.Qobj]:
        rate_phi = 1.0 / p.t2 - 1.0 / (2.0 * p.t1)
        ops = [np.sqrt(1.0 / p.t1) * self._a]
        if rate_phi > 0:
            ops.append(np.sqrt(2.0 * rate_phi) * self._n)
        return ops

    def _hamiltonian(self, p: TransmonParams, f_drive: float, amp: float) -> qt.Qobj:
        delta = 2 * np.pi * (p.f_q - f_drive)
        alpha = 2 * np.pi * p.anharmonicity
        omega = 2 * np.pi * p.rabi_rate * amp
        return delta * self._n + 0.5 * alpha * self._kerr + 0.5 * omega * (self._a + self._a.dag())

    def _evolve(self, h: qt.Qobj, rho: qt.Qobj, duration: float, p: TransmonParams) -> qt.Qobj:
        """Exact evolution under a time-independent Lindbladian: rho(t) = exp(L t) rho(0)."""
        if duration <= 0:
            return rho
        prop = (qt.liouvillian(h, self._c_ops(p)) * duration).expm()
        return qt.vector_to_operator(prop * qt.operator_to_vector(rho))

    def _pulse(self, rho: qt.Qobj, p: TransmonParams, f_drive: float, amp: float, duration: float) -> qt.Qobj:
        return self._evolve(self._hamiltonian(p, f_drive, amp), rho, duration, p)

    def _excited_population(self, rho: qt.Qobj) -> float:
        return float(np.clip(1.0 - qt.expect(self._g, rho), 0.0, 1.0))

    def _measure(self, p: TransmonParams, p_exc: np.ndarray, shots: int) -> np.ndarray:
        p_read1 = p_exc * (1 - p.p10) + (1 - p_exc) * p.p01
        return self.rng.binomial(shots, np.clip(p_read1, 0, 1)) / shots

    # ------------------------------------------------------------------ experiments
    def spectroscopy(self, qubit: str, freqs: np.ndarray, amp: float, shots: int = 1000) -> np.ndarray:
        """Continuous-wave (saturation) spectroscopy: steady state under a weak tone at each frequency.

        Returns the measured excited fraction per frequency. The line is a power-broadened Lorentzian.
        """
        p = self.qubits[qubit]
        c_ops = self._c_ops(p)
        pops = np.array(
            [self._excited_population(qt.steadystate(self._hamiltonian(p, f, amp), c_ops)) for f in freqs]
        )
        return self._measure(p, pops, shots)

    def rabi(
        self, qubit: str, f_drive: float, amps: np.ndarray, duration: float, shots: int = 1000
    ) -> np.ndarray:
        """Fixed-length square pulse, amplitude swept. Returns the measured excited fraction."""
        p = self.qubits[qubit]
        pops = np.array(
            [self._excited_population(self._pulse(self._g, p, f_drive, a, duration)) for a in amps]
        )
        return self._measure(p, pops, shots)

    def ramsey(
        self,
        qubit: str,
        f_drive: float,
        amp_pi2: float,
        pulse_duration: float,
        delays: np.ndarray,
        shots: int = 1000,
    ) -> np.ndarray:
        """pi/2 - free evolution (delay) - pi/2. Returns the measured excited fraction per delay."""
        p = self.qubits[qubit]
        rho1 = self._pulse(self._g, p, f_drive, amp_pi2, pulse_duration)
        h_idle = self._hamiltonian(p, f_drive, 0.0)
        pops = np.array(
            [
                self._excited_population(
                    self._pulse(self._evolve(h_idle, rho1, float(t), p), p, f_drive, amp_pi2, pulse_duration)
                )
                for t in np.asarray(delays, dtype=float)
            ]
        )
        return self._measure(p, pops, shots)
