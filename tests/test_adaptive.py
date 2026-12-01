"""Adaptive Bayesian Ramsey: the posterior is consistent and the node recovers a shifted frequency."""

import numpy as np
import pytest

from qcal.ml.bayes_ramsey import PHASES, BayesRamsey, candidate_delays
from qcal.nodes import adaptive_ramsey, ramsey_phase_reference
from qcal.sim import TransmonParams, VirtualQPU
from qcal.state import CalibrationState


def test_posterior_converges_on_its_own_model():
    rng = np.random.default_rng(0)
    true_delta = 23e-6  # GHz
    post = BayesRamsey(0.0, 50e-6, t2=30_000, a=0.5, b=0.45)
    delays = candidate_delays(30_000)
    for _ in range(40):
        t, ph = post.choose(delays, PHASES, 50)
        k = rng.binomial(50, post.p1(np.array([true_delta]), t, ph)[0])
        post.update(t, ph, k, 50)
    assert abs(post.mean - true_delta) < 4 * post.std
    assert post.std < 2e-6  # better than 2 kHz from 2000 shots


def test_design_prefers_longer_delays_as_posterior_narrows():
    wide = BayesRamsey(0.0, 200e-6, t2=30_000)
    narrow = BayesRamsey(0.0, 2e-6, t2=30_000)
    delays = candidate_delays(30_000)
    assert narrow.choose(delays, PHASES, 50)[0] > wide.choose(delays, PHASES, 50)[0]


@pytest.fixture(scope="module")
def device():
    p = TransmonParams(f_q=5.1, t1=50_000, t2=40_000)
    qpu = VirtualQPU({"q0": p}, seed=3)
    state = CalibrationState()
    amp_pi = 0.5 / (p.rabi_rate * 20.0)  # area-normalised pulse: rabi_rate * amp * duration = 1/2
    state.update("q0", "setup", {"f_q": p.f_q, "amp_pi": amp_pi, "t2_star": p.t2})
    ref = ramsey_phase_reference(qpu, state, "q0")
    assert ref.success and 0 < ref.updates["ramsey_phase_offset"] < 0.2  # ~0.07 rad without DRAG
    state.update("q0", "ramsey_phase_reference", ref.updates)
    return qpu, state


def test_adaptive_ramsey_recovers_a_shifted_frequency(device):
    qpu, state = device
    true_f = qpu.qubits["q0"].f_q
    for offset in (-70e-6, 35e-6):
        state.qubit("q0").f_q = true_f + offset
        res = adaptive_ramsey(qpu, state, "q0", target_std=1e-6, max_shots=10_000)
        assert res.success, res.message
        assert abs(res.updates["f_q"] - true_f) < 3e-6  # within 3 kHz
        assert res.shots_used <= 10_000


def test_adaptive_ramsey_needs_a_prior_calibration():
    qpu = VirtualQPU({"q0": TransmonParams()}, seed=0)
    res = adaptive_ramsey(qpu, CalibrationState(), "q0")
    assert not res.success and "needs" in res.message
