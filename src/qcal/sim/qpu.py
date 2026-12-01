"""A virtual quantum processor: driven, decohering 3-level transmons simulated with QuTiP.

Units: frequencies in GHz, times in ns. Hamiltonians are in rad/ns, so they carry 2*pi.

Each qubit is modelled in the frame rotating at the drive frequency f_d:

    H(t) = Delta * n + (alpha / 2) * a^dag a^dag a a + (1/2) * (E(t) a^dag + E(t)^* a)

with Delta = 2*pi*(f_q - f_d) and alpha = 2*pi*anharmonicity. The complex drive envelope is

    E(t) = e^{i phi} * (Omega_x(t) + i * Omega_y(t)),   Omega_x = 2*pi*rabi_rate*amp*g(t),
    Omega_y = -beta * dOmega_x/dt / alpha                (DRAG quadrature)

where g(t) is the pulse shape and phi the drive phase (phi = 0 rotates about X, pi/2 about Y).
Gaussian pulses (sigma = duration/4) are area-normalised, so a pulse of amplitude `amp` has the
same rotation angle as a square pulse of the same amplitude and duration.
Decoherence: amplitude damping sqrt(1/T1) a and pure dephasing sqrt(2/T_phi) n, where
1/T2 = 1/(2 T1) + 1/T_phi. Time dependence is handled by exact piecewise-constant propagators.

Readout: averaged measurements return the fraction of shots read as "excited". Population
outside |0> goes through a binary assignment channel (p_0->1, p_1->0), then binomial shot noise.
Single-shot IQ readout (`readout_iq`) is a separate hidden model (two Gaussian blobs plus T1 decay
during the readout window), used by the readout-discrimination node.

The true parameters are hidden from calibration code. Nodes only see measurement results,
exactly as on hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import qutip as qt
from scipy.linalg import expm

Gate = tuple[float, float]  # (rotation angle in units of pi, drive phase in rad)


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
    iq_separation: float = 4.0  # single-shot readout: blob distance in units of blob sigma
    iq_angle: float = 0.6  # rad, orientation of the |0>-|1> axis in the IQ plane
    readout_duration: float = 1000.0  # ns

    def __post_init__(self) -> None:
        if self.t2 > 2 * self.t1:
            raise ValueError("T2 cannot exceed 2*T1")


@dataclass
class VirtualQPU:
    """A small set of independent transmons with hidden parameters and a seeded RNG."""

    qubits: dict[str, TransmonParams]
    levels: int = 3
    seed: int = 0
    pulse_shape: str = "gaussian"  # "gaussian" or "square"
    n_slices: int = 40  # time slices per shaped pulse
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.pulse_shape not in ("gaussian", "square"):
            raise ValueError("pulse_shape must be 'gaussian' or 'square'")
        self.rng = np.random.default_rng(self.seed)
        n = self.levels
        self._a = qt.destroy(n)
        self._n = self._a.dag() * self._a
        self._kerr = self._a.dag() * self._a.dag() * self._a * self._a
        self._g = qt.ket2dm(qt.basis(n, 0))
        self._cache: dict[tuple, np.ndarray] = {}

    @classmethod
    def random(cls, n_qubits: int = 2, seed: int = 0, **kwargs) -> VirtualQPU:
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
                iq_separation=rng.uniform(3.0, 5.0),
                iq_angle=rng.uniform(0, 2 * np.pi),
            )
        return cls(qubits=qubits, seed=seed + 1, **kwargs)

    # ------------------------------------------------------------------ physics helpers
    def _c_ops(self, p: TransmonParams) -> list[qt.Qobj]:
        rate_phi = 1.0 / p.t2 - 1.0 / (2.0 * p.t1)
        ops = [np.sqrt(1.0 / p.t1) * self._a]
        if rate_phi > 0:
            ops.append(np.sqrt(2.0 * rate_phi) * self._n)
        return ops

    def _static_h(self, p: TransmonParams, f_drive: float) -> qt.Qobj:
        delta = 2 * np.pi * (p.f_q - f_drive)
        alpha = 2 * np.pi * p.anharmonicity
        return delta * self._n + 0.5 * alpha * self._kerr

    def _drive_h(self, envelope: complex) -> qt.Qobj:
        return 0.5 * (envelope * self._a.dag() + np.conj(envelope) * self._a)

    def _hamiltonian(self, p: TransmonParams, f_drive: float, amp: float) -> qt.Qobj:
        """Constant (square) drive along X, used by continuous-wave spectroscopy."""
        return self._static_h(p, f_drive) + self._drive_h(2 * np.pi * p.rabi_rate * amp)

    def _liouvillian(self, h: qt.Qobj, p: TransmonParams) -> np.ndarray:
        """Lindblad superoperator as a dense matrix, in QuTiP's column-stacking convention:
        vec(A rho B) = (B^T kron A) vec(rho). Built with numpy (equal to qutip.liouvillian, checked
        in the tests) because QuTiP's object overhead dominates for these 9x9 matrices."""
        hm = h.full()
        eye = np.eye(hm.shape[0])
        lv = -1j * (np.kron(eye, hm) - np.kron(hm.T, eye))
        for c in self._c_ops(p):
            cm = c.full()
            cdc = cm.conj().T @ cm
            lv += np.kron(cm.conj(), cm) - 0.5 * np.kron(eye, cdc) - 0.5 * np.kron(cdc.T, eye)
        return lv

    def _liouvillian_prop(self, h: qt.Qobj, dt: float, p: TransmonParams) -> np.ndarray:
        return expm(self._liouvillian(h, p) * dt)

    def _envelopes(self, p: TransmonParams, amp: float, duration: float, beta: float, phase: float):
        """Piecewise-constant complex envelope E_k on n_slices slices, plus the slice length."""
        omega0 = 2 * np.pi * p.rabi_rate * amp
        if self.pulse_shape == "square":
            return np.array([omega0 * np.exp(1j * phase)]), duration
        n = self.n_slices
        dt = duration / n
        t = (np.arange(n) + 0.5) * dt
        sigma = duration / 4
        g = np.exp(-((t - duration / 2) ** 2) / (2 * sigma**2))
        norm = g.mean()  # area-normalise: mean(g) = 1
        g, dg = g / norm, (-(t - duration / 2) / sigma**2) * g / norm
        alpha = 2 * np.pi * p.anharmonicity
        omega_x = omega0 * g
        omega_y = -beta * omega0 * dg / alpha
        return np.exp(1j * phase) * (omega_x + 1j * omega_y), dt

    def gate_superop(
        self, qubit: str, f_drive: float, amp: float, duration: float, beta: float = 0.0, phase: float = 0.0
    ) -> np.ndarray:
        """Superoperator (vectorised density matrix -> density matrix) of one pulse. Cached."""
        p = self.qubits[qubit]
        key = (
            qubit,
            tuple(vars(p).values()),
            round(f_drive, 12),
            amp,
            duration,
            beta,
            phase,
            self.pulse_shape,
        )
        if key not in self._cache:
            envs, dt = self._envelopes(p, amp, duration, beta, phase)
            h0 = self._static_h(p, f_drive)
            prop = np.eye(self.levels**2, dtype=complex)
            for e in envs:
                prop = self._liouvillian_prop(h0 + self._drive_h(e), dt, p) @ prop
            self._cache[key] = prop
        return self._cache[key]

    def _idle_superop(self, qubit: str, f_drive: float, duration: float) -> np.ndarray:
        p = self.qubits[qubit]
        return self._liouvillian_prop(self._static_h(p, f_drive), duration, p)

    def _vec(self, rho: qt.Qobj) -> np.ndarray:
        return qt.operator_to_vector(rho).full().ravel()

    def _excited_from_vec(self, v: np.ndarray) -> float:
        d = self.levels
        rho = v.reshape(d, d, order="F")  # QuTiP vectorises column-stacked
        return float(np.clip(1.0 - rho[0, 0].real, 0.0, 1.0))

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
        self,
        qubit: str,
        f_drive: float,
        amps: np.ndarray,
        duration: float,
        shots: int = 1000,
        beta: float = 0.0,
    ) -> np.ndarray:
        """Single pulse of fixed length, amplitude swept. Returns the measured excited fraction."""
        p = self.qubits[qubit]
        g = self._vec(self._g)
        pops = np.array(
            [self._excited_from_vec(self.gate_superop(qubit, f_drive, a, duration, beta) @ g) for a in amps]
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
        beta: float = 0.0,
        phase: float = 0.0,
    ) -> np.ndarray:
        """pi/2 - free evolution (delay) - pi/2. Returns the measured excited fraction per delay.

        `phase` is the drive phase of the second pi/2 pulse (a virtual Z rotation). Measuring at two
        phases gives both quadratures of the fringe, so the sign of the detuning is observable."""
        p = self.qubits[qubit]
        u = self.gate_superop(qubit, f_drive, amp_pi2, pulse_duration, beta)
        u2 = u if phase == 0.0 else self.gate_superop(qubit, f_drive, amp_pi2, pulse_duration, beta, phase)
        v1 = u @ self._vec(self._g)
        pops = np.array(
            [
                self._excited_from_vec(u2 @ (self._idle_superop(qubit, f_drive, float(t)) @ v1))
                for t in np.asarray(delays, dtype=float)
            ]
        )
        return self._measure(p, pops, shots)

    def run_sequences(
        self,
        qubit: str,
        sequences: list[list[Gate]],
        f_drive: float,
        amp_pi: float,
        duration: float,
        beta: float = 0.0,
        shots: int = 1000,
    ) -> np.ndarray:
        """Run gate sequences from |0>. A gate (theta, phi) is a pulse of amplitude amp_pi*theta and
        phase phi. Returns the measured excited fraction for each sequence."""
        p = self.qubits[qubit]
        g = self._vec(self._g)
        pops = []
        for seq in sequences:
            v = g
            for theta, phi in seq:
                v = self.gate_superop(qubit, f_drive, amp_pi * theta, duration, beta, phi) @ v
            pops.append(self._excited_from_vec(v))
        return self._measure(p, np.array(pops), shots)

    def readout_iq(
        self,
        qubit: str,
        prepare_excited: bool,
        shots: int,
        f_drive: float | None = None,
        amp_pi: float | None = None,
        duration: float = 20.0,
    ) -> np.ndarray:
        """Single-shot IQ points (shots x 2) after preparing |0> or (with a pi pulse) |1>.

        Hidden model: blob centres at 0 and iq_separation along iq_angle, unit Gaussian noise.
        An excited shot can decay (T1) during the readout window, so its integrated signal lands
        part-way between the two centres.
        """
        p = self.qubits[qubit]
        if prepare_excited:
            if f_drive is None or amp_pi is None:
                raise ValueError("preparing |1> needs f_drive and amp_pi")
            v = self.gate_superop(qubit, f_drive, amp_pi, duration) @ self._vec(self._g)
            p_exc = self._excited_from_vec(v)
        else:
            p_exc = 0.0
        excited = self.rng.random(shots) < p_exc
        # fraction of the readout window spent in |1>
        t_decay = self.rng.exponential(p.t1, shots)
        frac = np.where(excited, np.minimum(t_decay / p.readout_duration, 1.0), 0.0)
        axis = np.array([np.cos(p.iq_angle), np.sin(p.iq_angle)])
        centres = frac[:, None] * p.iq_separation * axis[None, :]
        return centres + self.rng.normal(size=(shots, 2))
