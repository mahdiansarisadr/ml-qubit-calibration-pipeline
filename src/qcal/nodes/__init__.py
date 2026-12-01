from qcal.nodes.base import NodeResult
from qcal.nodes.rabi import rabi
from qcal.nodes.ramsey import ramsey
from qcal.nodes.spectroscopy import qubit_spectroscopy

NODES = {
    "qubit_spectroscopy": qubit_spectroscopy,
    "rabi": rabi,
    "ramsey": ramsey,
}

__all__ = ["NODES", "NodeResult", "qubit_spectroscopy", "rabi", "ramsey"]
