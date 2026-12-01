import numpy as np
import pytest

from qcal.sim import TransmonParams, VirtualQPU


@pytest.fixture
def qpu():
    return VirtualQPU(qubits={"q0": TransmonParams()}, seed=123)


def test_no_drive_reads_ground(qpu):
    y = qpu.rabi("q0", 5.1, np.array([0.0]), duration=20.0, shots=20_000)
    assert y[0] == pytest.approx(qpu.qubits["q0"].p01, abs=0.005)


def test_pi_pulse_at_designed_amplitude(qpu):
    p = qpu.qubits["q0"]
    amp_pi = 1.0 / (40.0 * p.rabi_rate)  # Omega * 20 ns = pi
    amps = np.array([amp_pi / 2, amp_pi, 1.5 * amp_pi])
    y = qpu.rabi("q0", p.f_q, amps, duration=20.0, shots=20_000)
    assert y[1] == pytest.approx(1 - p.p10, abs=0.02)
    assert y[1] > y[0] and y[1] > y[2]


def test_spectroscopy_peaks_at_qubit_frequency(qpu):
    f = np.linspace(5.095, 5.105, 101)
    y = qpu.spectroscopy("q0", f, amp=0.02, shots=20_000)
    assert f[int(np.argmax(y))] == pytest.approx(5.1, abs=2e-4)


def test_ramsey_fringe_matches_detuning(qpu):
    delays = np.linspace(0, 2000, 401)
    y = qpu.ramsey("q0", 5.1 - 0.002, amp_pi2=0.5, pulse_duration=20.0, delays=delays, shots=20_000)
    spec = np.abs(np.fft.rfft(y - y.mean()))
    f = np.fft.rfftfreq(len(delays), d=delays[1] - delays[0])
    assert f[int(np.argmax(spec))] == pytest.approx(0.002, rel=0.15)


def test_t2_cannot_exceed_twice_t1():
    with pytest.raises(ValueError):
        TransmonParams(t1=10_000, t2=30_000)
