"""Diagnostic plots, one PNG per node and qubit."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qcal.nodes.base import NodeResult  # noqa: E402

_AXES = {
    "qubit_spectroscopy": ("fine_f", "fine_y", "drive frequency (GHz)"),
    "rabi": ("amps", "y", "drive amplitude"),
    "ramsey": ("delays", "y", "delay (ns)"),
}


def plot_results(results: list[NodeResult], out_dir: Path) -> None:
    for r in results:
        if r.node not in _AXES or not r.data:
            continue
        xk, yk, xlabel = _AXES[r.node]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(r.data[xk], r.data[yk], ".", ms=3)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("excited fraction")
        ax.set_title(f"{r.qubit} · {r.node} · {'OK' if r.success else 'FAIL'}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"{r.qubit}_{r.node}.png", dpi=120)
        plt.close(fig)
