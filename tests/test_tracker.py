"""Forecast-driven tracker: follows drift, learns the drift rate, flags frequency jumps."""

import numpy as np
import qutip as qt

from qcal.ml.drift_tracker import FrequencyTracker, TrackerConfig
from qcal.sim import DriftingQPU, DriftParams, TransmonParams, VirtualQPU
from qcal.state import CalibrationState


def test_numpy_liouvillian_matches_qutip():
    qpu = VirtualQPU.random(1, seed=2)
    p = qpu.qubits["q0"]
    h = qpu._static_h(p, p.f_q - 0.001) + qpu._drive_h(0.3 + 0.1j)
    assert np.allclose(qpu._liouvillian(h, p), qt.liouvillian(h, qpu._c_ops(p)).full())


def _calibrated(drift: DriftParams, seed: int = 0):
    p = TransmonParams(f_q=5.1, t1=60_000, t2=40_000)
    qpu = DriftingQPU(qubits={"q0": p}, drift={"q0": drift}, seed=seed)
    state = CalibrationState()
    amp_pi = 0.5 / (p.rabi_rate * 20.0)
    state.update(
        "q0", "setup", {"f_q": p.f_q, "amp_pi": amp_pi, "t2_star": p.t2, "ramsey_phase_offset": 0.072}
    )
    return qpu, state


def test_tracker_follows_drift_and_learns_its_rate():
    drift = DriftParams(freq_ou_std=0.0, freq_rw=20e-6, t1_log_std=0.0, amp_rw=0.0)  # 400 kHz^2/h
    qpu, state = _calibrated(drift, seed=1)
    # prior rate 100 kHz^2/h, 4x below the truth: the tracker has to learn the rest
    tr = FrequencyTracker("q0", TrackerConfig(sigma_threshold=3e-6, q_prior=(10e-6) ** 2 / 3600))
    tr.start(qpu.clock, 0.5e-6)
    errs = []
    while qpu.clock < 8 * 3600:
        qpu.idle(max(tr.next_check() - qpu.clock, 0.0))
        tr.check(qpu, state)
        errs.append((state.qubit("q0").f_q - qpu.truth("q0").f_q) * 1e6)
    assert np.sqrt(np.mean(np.square(errs))) < 2.0  # kHz, just after each check
    learned = tr.q * 1e12 * 3600  # kHz^2/h
    assert 200 < learned < 1000  # true 400; the prior was 100
    assert not any(e["jump"] for e in tr.events)


def test_tracker_flags_a_frequency_jump():
    drift = DriftParams(freq_ou_std=0.0, freq_rw=0.0, t1_log_std=0.0, amp_rw=0.0)
    qpu, state = _calibrated(drift, seed=2)
    tr = FrequencyTracker("q0", TrackerConfig(sigma_threshold=3e-6))
    tr.start(qpu.clock, 0.5e-6)
    for _ in range(3):
        qpu.idle(max(tr.next_check() - qpu.clock, 0.0))
        assert not tr.check(qpu, state)["jump"]
    # a TLS-like jump of 34 kHz: close to an alias of the long Ramsey delays (1 / 29 us)
    qpu._base["q0"].f_q += 34e-6
    qpu.idle(max(tr.next_check() - qpu.clock, 0.0))
    event = tr.check(qpu, state)
    assert event["jump"] and event["p_jump"] > 0.9
    assert abs(state.qubit("q0").f_q - qpu.truth("q0").f_q) < 3e-6
