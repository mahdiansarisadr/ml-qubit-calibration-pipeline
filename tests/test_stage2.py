import numpy as np
import pytest

from qcal.clifford import clifford_group, gate_unitary, mean_gates_per_clifford, random_rb_sequence
from qcal.graph import CalibrationGraph
from qcal.nodes import drag, randomized_benchmarking, readout_discrimination
from qcal.sim import TransmonParams, VirtualQPU
from qcal.state import CalibrationState

TRUE = TransmonParams(f_q=5.1, rabi_rate=0.025, t1=40_000, t2=30_000)
AMP_PI = 1 / (40 * TRUE.rabi_rate)
RB_FAST = {"lengths": (1, 50, 150, 400), "n_sequences": 10, "shots": 400}


@pytest.fixture
def calibrated():
    qpu = VirtualQPU(qubits={"q0": TRUE}, seed=3)
    state = CalibrationState()
    state.update("q0", "setup", {"f_q": TRUE.f_q, "amp_pi": AMP_PI})
    return qpu, state


def test_clifford_group_has_24_elements_and_inverses_work():
    words, _ = clifford_group()
    assert len(words) == 24
    assert 1.5 < mean_gates_per_clifford() < 2.5
    rng = np.random.default_rng(0)
    for m in (1, 5, 30):
        u = np.eye(2)
        for g in random_rb_sequence(m, rng):
            u = gate_unitary(g) @ u
        assert abs(abs(np.trace(u)) - 2) < 1e-9  # identity up to global phase


def test_drag_finds_phase_error_crossing(calibrated):
    qpu, state = calibrated
    r = drag(qpu, state, "q0", shots=20_000)
    assert r.success
    assert r.updates["drag_beta"] == pytest.approx(0.59, abs=0.15)


def test_readout_discrimination(calibrated):
    qpu, state = calibrated
    r = readout_discrimination(qpu, state, "q0")
    assert r.success
    assert r.fit["fidelity"] > 0.9
    assert r.fit["p10"] > r.fit["p01"]  # T1 decay during readout makes |1> errors larger


def test_rb_improves_with_drag(calibrated):
    qpu, state = calibrated
    no_drag = randomized_benchmarking(qpu, state, "q0", seed=1, **RB_FAST)
    state.update("q0", "drag", {"drag_beta": 0.59})
    with_drag = randomized_benchmarking(qpu, state, "q0", seed=1, **RB_FAST)
    assert with_drag.fit["error_per_gate"] < 0.6 * no_drag.fit["error_per_gate"]


def test_full_graph_runs_all_nodes():
    qpu = VirtualQPU(qubits={"q0": TRUE}, seed=5)
    state = CalibrationState()
    params = {
        "qubit_spectroscopy": {"f_min": 5.0, "f_max": 5.2},
        "randomized_benchmarking": RB_FAST,
    }
    results = CalibrationGraph().run(qpu, state, ["q0"], params=params)
    assert {r.node for r in results} == {
        "qubit_spectroscopy",
        "rabi",
        "ramsey",
        "drag",
        "readout_discrimination",
        "randomized_benchmarking",
    }
    assert all(r.success for r in results), [r.message for r in results if not r.success]
    assert state.qubits["q0"].error_per_gate < 1e-3
