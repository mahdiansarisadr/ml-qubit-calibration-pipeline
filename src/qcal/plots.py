"""Diagnostic plots, one PNG per node and qubit, with the fitted model overlaid."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qcal.nodes.base import NodeResult  # noqa: E402

_XY = {
    "qubit_spectroscopy": ("fine_f", "fine_y", "drive frequency (GHz)", "excited fraction"),
    "rabi": ("amps", "y", "drive amplitude", "excited fraction"),
    "ramsey": ("delays", "y", "delay (ns)", "excited fraction"),
    "randomized_benchmarking": ("lengths", "survival_mean", "sequence length (Cliffords)", "survival"),
}


def _plot_one(r: NodeResult, ax) -> None:
    fc = r.fit_curve
    if r.node in _XY:
        xk, yk, xl, yl = _XY[r.node]
        ax.plot(r.data[xk], r.data[yk], ".", ms=4, label="data")
        if "x" in fc:
            ax.plot(fc["x"], fc["y"], "-", lw=1.2, label="fit")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    elif r.node == "drag":
        b = r.data["betas"]
        ax.plot(b, r.data["y_xy"], "o", ms=3, label="X90-Y180")
        ax.plot(b, r.data["y_yx"], "s", ms=3, label="Y90-X180")
        if "x" in fc:
            ax.plot(fc["x"], fc["y_xy"], "-", lw=1)
            ax.plot(fc["x"], fc["y_yx"], "-", lw=1)
        if "beta" in r.fit:
            ax.axvline(r.fit["beta"], ls="--", lw=0.8, c="k")
        ax.set_xlabel("DRAG beta")
        ax.set_ylabel("excited fraction")
    elif r.node == "readout_discrimination":
        iq0, iq1 = np.array(r.data["iq0"]), np.array(r.data["iq1"])
        ax.plot(iq0[:, 0], iq0[:, 1], ".", ms=2, alpha=0.5, label="|0>")
        ax.plot(iq1[:, 0], iq1[:, 1], ".", ms=2, alpha=0.5, label="|1>")
        if "w" in fc:
            w, b = np.array(fc["w"]), fc["b"]
            xs = np.linspace(*ax.get_xlim(), 50)
            if abs(w[1]) > 1e-9:
                ax.plot(xs, -(w[0] * xs + b) / w[1], "k--", lw=1, label="threshold")
        ax.set_xlabel("I")
        ax.set_ylabel("Q")
        ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=7)


def plot_results(results: list[NodeResult], out_dir: Path) -> None:
    for r in results:
        if not r.data:
            continue
        fig, ax = plt.subplots(figsize=(5, 3.4))
        _plot_one(r, ax)
        ax.set_title(f"{r.qubit} · {r.node} · {'OK' if r.success else 'FAIL'}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"{r.qubit}_{r.node}.png", dpi=120)
        plt.close(fig)
