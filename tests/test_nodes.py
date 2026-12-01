import pytest

from qcal.graph import CalibrationGraph
from qcal.nodes import qubit_spectroscopy, rabi, ramsey
from qcal.sim import TransmonParams, VirtualQPU
from qcal.state import CalibrationState

TRUE = TransmonParams(f_q=5.123456, rabi_rate=0.022, t1=50_000, t2=40_000)
SPEC = {"f_min": 5.0, "f_max": 5.25, "coarse_step": 0.002}


@pytest.fixture
def qpu():
    return VirtualQPU(qubits={"q0": TRUE}, seed=7)


def test_spectroscopy_finds_frequency(qpu):
    r = qubit_spectroscopy(qpu, CalibrationState(), "q0", **SPEC)
    assert r.success
    assert r.updates["f_q"] == pytest.approx(TRUE.f_q, abs=50e-6)  # within 50 kHz


def test_rabi_finds_pi_amplitude(qpu):
    state = CalibrationState()
    state.update("q0", "setup", {"f_q": TRUE.f_q})
    r = rabi(qpu, state, "q0")
    assert r.success
    assert r.updates["amp_pi"] == pytest.approx(1 / (40 * TRUE.rabi_rate), rel=0.02)


def test_ramsey_refines_frequency_and_t2(qpu):
    state = CalibrationState()
    state.update("q0", "setup", {"f_q": TRUE.f_q + 0.0003, "amp_pi": 1 / (40 * TRUE.rabi_rate)})
    r = ramsey(qpu, state, "q0")
    assert r.success
    assert r.updates["f_q"] == pytest.approx(TRUE.f_q, abs=10e-6)  # within 10 kHz
    assert r.updates["t2_star"] == pytest.approx(TRUE.t2, rel=0.3)


def test_rabi_requires_frequency(qpu):
    r = rabi(qpu, CalibrationState(), "q0")
    assert not r.success


def test_graph_runs_in_order_and_updates_state(qpu):
    state = CalibrationState()
    graph = CalibrationGraph(edges=[("qubit_spectroscopy", "rabi"), ("rabi", "ramsey")])
    results = graph.run(qpu, state, ["q0"], params={"qubit_spectroscopy": SPEC})
    assert [r.node for r in results] == ["qubit_spectroscopy", "rabi", "ramsey"]
    assert all(r.success for r in results)
    assert state.qubits["q0"].f_q == pytest.approx(TRUE.f_q, abs=10e-6)


def test_graph_skips_descendants_after_failure(qpu):
    state = CalibrationState()
    wrong_band = {"f_min": 4.5, "f_max": 4.7, "coarse_step": 0.002}
    results = CalibrationGraph().run(qpu, state, ["q0"], params={"qubit_spectroscopy": wrong_band})
    assert not results[0].success
    assert all("skipped" in r.message for r in results[1:])
    assert state.qubits.get("q0") is None or state.qubits["q0"].f_q is None


def test_state_roundtrip(tmp_path):
    s = CalibrationState()
    s.update("q0", "rabi", {"amp_pi": 1.1})
    s.save(tmp_path / "state.json")
    s2 = CalibrationState.load(tmp_path / "state.json")
    assert s2.qubits["q0"].amp_pi == 1.1
    assert s2.history[0]["node"] == "rabi"
