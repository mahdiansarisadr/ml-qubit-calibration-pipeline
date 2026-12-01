"""Drifting device: reproducible, physically consistent, and experiments cost wall-clock time."""

import numpy as np
import pandas as pd

from qcal.sim import DriftingQPU, DriftParams, TransmonParams


def test_seeded_drift_is_reproducible():
    a, b = DriftingQPU.random(2, seed=3), DriftingQPU.random(2, seed=3)
    a.idle(6 * 3600)
    b.idle(6 * 3600)
    assert a.truth("q0") == b.truth("q0")
    assert a.truth("q1") == b.truth("q1")


def test_drift_statistics_and_physics():
    d = DriftingQPU.random(2, seed=5, tls_qubits=(1,))
    d.idle(48 * 3600)
    h = pd.DataFrame(d.history)
    assert len(h) == 2 * (48 * 60 + 1)  # one record per minute per qubit, plus t = 0
    assert (h.t2 <= 2 * h.t1 + 1e-9).all()
    q0, q1 = h[h.qubit == "q0"], h[h.qubit == "q1"]
    assert q0.tls.max() == 0  # no TLS on q0
    assert q1.tls.diff().abs().sum() > 0  # the TLS on q1 switches
    dev = (q0.f_q - q0.f_q.iloc[0]) * 1e6  # kHz
    assert 3 < dev.std() < 80  # tens of kHz, not MHz
    # T1 drops while the TLS is on
    assert q1[q1.tls == 1].t1.mean() < q1[q1.tls == 0].t1.mean()


def test_no_drift_when_disabled():
    p = TransmonParams()
    off = DriftParams(freq_ou_std=0, freq_rw=0, t1_log_std=0, amp_rw=0)
    d = DriftingQPU(qubits={"q0": p}, drift={"q0": off})
    d.idle(3600)
    assert d.truth("q0").f_q == p.f_q and d.truth("q0").t1 == p.t1


def test_experiments_advance_the_clock():
    d = DriftingQPU.random(1, seed=1, rep_time=100e-6)
    p = d.truth("q0")
    d.ramsey("q0", p.f_q - 0.002, 0.5, 20.0, np.linspace(0, 2000, 50), shots=200)
    assert np.isclose(d.clock, 50 * 200 * 100e-6)
    d.readout_iq("q0", False, shots=1000)
    assert np.isclose(d.clock, 1.0 + 1000 * 100e-6)


def test_drift_does_not_depend_on_how_the_clock_is_advanced():
    a, b = DriftingQPU.random(2, seed=4), DriftingQPU.random(2, seed=4)
    a.idle(7200.5)
    for _ in range(120):
        b.idle(60.0)
    b.idle(0.5)
    assert a.truth("q1") == b.truth("q1")
    assert pd.DataFrame(a.history).equals(pd.DataFrame(b.history))
