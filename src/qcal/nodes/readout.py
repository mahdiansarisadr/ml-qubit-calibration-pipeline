"""Readout discrimination: learn a linear classifier that separates |0> and |1> single shots in IQ space.

Prepare |0> and |1> (pi pulse), collect IQ points, fit linear discriminant analysis on half of the
shots and score assignment errors on the other half. The weights and threshold define the
discriminator; the assignment matrix is what readout-error mitigation needs.
"""

from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from qcal.nodes.base import NodeResult
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState


def readout_discrimination(
    qpu: VirtualQPU,
    state: CalibrationState,
    qubit: str,
    shots: int = 4000,
    min_fidelity: float = 0.8,
) -> NodeResult:
    cal = state.qubit(qubit)
    if cal.f_q is None or cal.amp_pi is None:
        return NodeResult("readout_discrimination", qubit, False, message="needs f_q and amp_pi")
    iq0 = qpu.readout_iq(qubit, False, shots)
    iq1 = qpu.readout_iq(qubit, True, shots, f_drive=cal.f_q, amp_pi=cal.amp_pi, duration=cal.pi_duration)
    x = np.vstack([iq0, iq1])
    y = np.r_[np.zeros(shots), np.ones(shots)]
    train = np.zeros(2 * shots, bool)
    train[::2] = True  # alternate shots: train / test
    lda = LinearDiscriminantAnalysis().fit(x[train], y[train])
    pred = lda.predict(x[~train])
    yt = y[~train]
    p01 = float(np.mean(pred[yt == 0] == 1))
    p10 = float(np.mean(pred[yt == 1] == 0))
    fidelity = 1 - (p01 + p10) / 2
    ok = fidelity >= min_fidelity
    w = lda.coef_[0]
    result = NodeResult(
        "readout_discrimination",
        qubit,
        bool(ok),
        data={"iq0": iq0[:500].tolist(), "iq1": iq1[:500].tolist()},
        fit={"p01": p01, "p10": p10, "fidelity": fidelity},
        fit_curve={"w": w.tolist(), "b": float(lda.intercept_[0])},
        shots_used=2 * shots,
        message=f"assignment fidelity = {fidelity:.4f} (P(1|0) = {p01:.3f}, P(0|1) = {p10:.3f})",
    )
    if ok:
        result.updates = {
            "readout_fidelity": fidelity,
            "readout_p01": p01,
            "readout_p10": p10,
            "disc_w_i": float(w[0]),
            "disc_w_q": float(w[1]),
            "disc_b": float(lda.intercept_[0]),
        }
    return result
