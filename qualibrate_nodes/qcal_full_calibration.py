"""Full single-qubit calibration graph built from the qcal QUAlibrate nodes.

spectroscopy -> rabi -> ramsey -> drag -> randomized benchmarking, and rabi -> readout.
QUAlibrate tracks outcomes per qubit, so a qubit that fails a node is dropped from its descendants.
"""

from qualibrate.core import GraphParameters, QualibrationGraph, QualibrationLibrary

from qcal.graph import DEFAULT_EDGES

library = QualibrationLibrary.get_active_library()
NAME = {
    "qubit_spectroscopy": "qcal_01_qubit_spectroscopy",
    "rabi": "qcal_02_rabi",
    "ramsey": "qcal_03_ramsey",
    "drag": "qcal_04_drag",
    "readout_discrimination": "qcal_05_readout_discrimination",
    "randomized_benchmarking": "qcal_06_randomized_benchmarking",
}


class Parameters(GraphParameters):
    qubits: list[str] = ["q0", "q1"]


with QualibrationGraph.build("qcal_full_calibration", parameters=Parameters()) as graph:
    nodes = {key: library.nodes[name] for key, name in NAME.items()}
    for n in nodes.values():
        graph.add_node(n)
    for a, b in DEFAULT_EDGES:
        graph.connect(nodes[a], nodes[b])

if __name__ == "__main__":
    print(graph.run())
