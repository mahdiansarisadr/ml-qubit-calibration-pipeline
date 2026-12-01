"""QUAlibrate integration: the library finds our nodes and graph, and the graph calibrates the device.

Uses an isolated QUAlibrate config (QUALIBRATE_CONFIG_FILE) in a temporary folder.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("qualibrate")

REPO = Path(__file__).resolve().parents[1]
NODE_NAMES = {
    "qcal_01_qubit_spectroscopy",
    "qcal_02_rabi",
    "qcal_03_ramsey",
    "qcal_04_drag",
    "qcal_05_readout_discrimination",
    "qcal_06_randomized_benchmarking",
}


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qualibrate")
    cfg = tmp / "config.toml"
    subprocess.run(
        [
            "qualibrate",
            "config",
            "--config-path",
            str(cfg),
            "--auto-accept",
            "--project",
            "qcal_test",
            "--storage-location",
            str(tmp / "storage"),
            "--log-folder",
            str(tmp / "logs"),
            "--calibration-library-folder",
            str(REPO / "qualibrate_nodes"),
        ],
        check=True,
        capture_output=True,
    )
    old_env, old_cwd = os.environ.get("QUALIBRATE_CONFIG_FILE"), os.getcwd()
    os.environ["QUALIBRATE_CONFIG_FILE"] = str(cfg)
    os.chdir(tmp)  # nodes write runs/qualibrate_state.json relative to the working directory
    from qualibrate.core import QualibrationLibrary

    yield QualibrationLibrary.get_active_library(), tmp
    os.chdir(old_cwd)
    if old_env is None:
        os.environ.pop("QUALIBRATE_CONFIG_FILE", None)
    else:
        os.environ["QUALIBRATE_CONFIG_FILE"] = old_env


def test_library_discovers_nodes_and_graph(library):
    lib, _ = library
    assert NODE_NAMES <= set(lib.nodes.keys())
    assert "qcal_full_calibration" in lib.graphs.keys()


def test_node_parameters_mirror_qcal_signature(library):
    lib, _ = library
    params = lib.nodes["qcal_06_randomized_benchmarking"].parameters
    assert params.lengths == [1, 25, 50, 100, 200, 400, 800]
    assert params.max_error_per_gate == pytest.approx(2e-3)
    assert params.qubits == ["q0", "q1"]


def test_full_graph_calibrates_both_qubits(library):
    lib, tmp = library
    lib.graphs["qcal_full_calibration"].run(qubits=["q0", "q1"])
    state = json.loads((tmp / "runs" / "qualibrate_state.json").read_text())
    for q in ("q0", "q1"):
        cal = state["qubits"][q]
        assert cal["f_q"] is not None and cal["amp_pi"] is not None
        assert cal["drag_beta"] is not None
        assert cal["readout_fidelity"] > 0.9
        assert cal["error_per_gate"] < 2e-3
