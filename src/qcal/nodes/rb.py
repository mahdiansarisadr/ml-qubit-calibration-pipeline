"""Randomized benchmarking check: measure the average error per Clifford with the current calibration.

Random Clifford sequences of increasing length, each followed by its inverse, ideally return |0>.
The survival probability decays as A * p^m + B; the error per Clifford is r = (1 - p) / 2 and the
error per physical gate is r / (mean gates per Clifford). This is a check node: it updates no
control parameter, it records gate quality and passes or fails against a threshold.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from qcal.clifford import mean_gates_per_clifford, random_rb_sequence
from qcal.nodes.base import NodeResult
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState


def rb_model(m, a, p, b):
    return a * p**m + b


def randomized_benchmarking(
    qpu: VirtualQPU,
    state: CalibrationState,
    qubit: str,
    lengths: tuple[int, ...] = (1, 25, 50, 100, 200, 400, 800),
    n_sequences: int = 20,
    shots: int = 500,
    max_error_per_gate: float = 2e-3,
    seed: int = 0,
) -> NodeResult:
    cal = state.qubit(qubit)
    if cal.f_q is None or cal.amp_pi is None:
        return NodeResult("randomized_benchmarking", qubit, False, message="needs f_q and amp_pi")
    rng = np.random.default_rng(seed)
    beta = cal.drag_beta or 0.0
    lengths_arr = np.array(lengths, dtype=float)
    survival = np.empty((len(lengths), n_sequences))
    for i, m in enumerate(lengths):
        seqs = [random_rb_sequence(m, rng) for _ in range(n_sequences)]
        p1 = qpu.run_sequences(qubit, seqs, cal.f_q, cal.amp_pi, cal.pi_duration, beta=beta, shots=shots)
        survival[i] = 1 - p1
    mean = survival.mean(axis=1)
    try:
        popt, _ = curve_fit(
            rb_model,
            lengths_arr,
            mean,
            p0=[mean[0] - mean[-1], 0.995, mean[-1]],
            bounds=([0, 0, 0], [1, 1, 1]),
        )
    except RuntimeError:
        return NodeResult("randomized_benchmarking", qubit, False, message="RB fit failed")
    a, p, b = popt
    epc = (1 - p) / 2
    epg = epc / mean_gates_per_clifford()
    ok = epg <= max_error_per_gate
    m_fine = np.linspace(0, lengths_arr.max(), 200)
    return NodeResult(
        "randomized_benchmarking",
        qubit,
        bool(ok),
        updates={"error_per_gate": float(epg)} if ok else {},
        fit={
            "p": float(p),
            "error_per_clifford": float(epc),
            "error_per_gate": float(epg),
            "beta_used": beta,
        },
        data={"lengths": lengths_arr.tolist(), "survival_mean": mean.tolist()},
        fit_curve={"x": m_fine.tolist(), "y": rb_model(m_fine, *popt).tolist()},
        shots_used=shots * n_sequences * len(lengths),
        message=f"error per gate = {epg:.2e} (per Clifford {epc:.2e}, beta = {beta:.3f})",
    )
