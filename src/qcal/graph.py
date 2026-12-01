"""Calibration graph: nodes run in dependency order per qubit; a failed node skips its descendants."""

from __future__ import annotations

from collections.abc import Callable

import networkx as nx

from qcal.nodes import NODES, NodeResult
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState

DEFAULT_EDGES = [
    ("qubit_spectroscopy", "rabi"),
    ("rabi", "ramsey"),
    ("ramsey", "drag"),
    ("rabi", "readout_discrimination"),
    ("drag", "randomized_benchmarking"),
]


class CalibrationGraph:
    def __init__(self, edges: list[tuple[str, str]] | None = None, nodes: dict[str, Callable] | None = None):
        self.nodes = nodes or NODES
        self.g = nx.DiGraph(edges or DEFAULT_EDGES)
        if not nx.is_directed_acyclic_graph(self.g):
            raise ValueError("calibration graph must be acyclic")
        unknown = set(self.g.nodes) - set(self.nodes)
        if unknown:
            raise ValueError(f"unknown nodes: {sorted(unknown)}")

    def run(
        self,
        qpu: VirtualQPU,
        state: CalibrationState,
        qubits: list[str],
        params: dict[str, dict] | None = None,
    ) -> list[NodeResult]:
        params = params or {}
        results: list[NodeResult] = []
        for q in qubits:
            failed: set[str] = set()
            for name in nx.topological_sort(self.g):
                if any(a in failed for a in nx.ancestors(self.g, name)):
                    res = NodeResult(name, q, False, message="skipped: upstream node failed")
                    failed.add(name)
                else:
                    res = self.nodes[name](qpu, state, q, **params.get(name, {}))
                    if res.success:
                        state.update(q, name, res.updates)
                    else:
                        failed.add(name)
                results.append(res)
        return results
