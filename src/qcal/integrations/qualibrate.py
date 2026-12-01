"""Expose qcal calibration nodes as QUAlibrate nodes, so they run in Quantum Machines' QUAlibrate
framework (node library, graphs, web UI) against the virtual QPU.

Each QUAlibrate node script in `qualibrate_nodes/` is three lines:

    Parameters = parameters_class("rabi")
    node = QualibrationNode[Parameters, Any](name="qcal_02_rabi", parameters=Parameters())
    attach_calibrate_action(node, "rabi")

`parameters_class` builds a NodeParameters class from the qcal node function's keyword arguments
(so every sweep setting is editable in the QUAlibrate UI), plus common fields: target qubits,
device size/seed and the path of the shared calibration-state file. Nodes run separately under
QUAlibrate, so the calibration state is loaded from and saved to that JSON file around each node.

Requires the optional extra: `pip install -e ".[qualibrate]"`.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from pydantic import create_model
from qualibrate.core import NodeParameters, QualibrationNode

from qcal.nodes import NODES
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState

_SKIP = {"qpu", "state", "qubit"}


class CommonParameters(NodeParameters):
    qubits: list[str] = ["q0", "q1"]
    n_qubits: int = 2
    device_seed: int = 7
    state_path: str = "runs/qualibrate_state.json"


def parameters_class(node_name: str) -> type[NodeParameters]:
    """NodeParameters subclass with one field per keyword argument of the qcal node function."""
    fn = NODES[node_name]
    fields: dict[str, Any] = {}
    for name, p in inspect.signature(fn).parameters.items():
        if name in _SKIP or p.default is inspect.Parameter.empty:
            continue
        default = p.default
        if isinstance(default, tuple | list):
            # QUAlibrate parses parameter types, so lists need an element type (e.g. list[int])
            default = list(default)
            fields[name] = (list[type(default[0])], default)
        else:
            fields[name] = (type(default), default)
    return create_model(
        f"{node_name.title().replace('_', '')}Parameters", __base__=CommonParameters, **fields
    )


def _load_state(path: Path) -> CalibrationState:
    return CalibrationState.load(path) if path.exists() else CalibrationState()


def attach_calibrate_action(node: QualibrationNode, node_name: str) -> QualibrationNode:
    """Register a run action on `node` that runs qcal node `node_name` for each target qubit.

    QUAlibrate's library scanner only registers nodes instantiated in the node script itself, so
    scripts create the QualibrationNode and call this helper to attach the behaviour.
    """
    fn = NODES[node_name]
    own_fields = set(type(node.parameters).model_fields) - set(CommonParameters.model_fields)

    @node.run_action()
    def calibrate(node: QualibrationNode) -> None:
        p = node.parameters
        state_path = Path(p.state_path)
        state = _load_state(state_path)
        qpu = VirtualQPU.random(n_qubits=p.n_qubits, seed=p.device_seed)
        kwargs = {k: getattr(p, k) for k in own_fields}
        kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in kwargs.items()}
        summary, outcomes = {}, {}
        for q in p.qubits:
            res = fn(qpu, state, q, **kwargs)
            if res.success:
                state.update(q, node_name, res.updates)
            summary[q] = res.to_dict()
            outcomes[q] = "successful" if res.success else "failed"
            node.log(f"{q}: {'OK' if res.success else 'FAIL'} {res.message}")
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state.save(state_path)
        node.results["qcal"] = summary
        node.outcomes = outcomes

    return node
