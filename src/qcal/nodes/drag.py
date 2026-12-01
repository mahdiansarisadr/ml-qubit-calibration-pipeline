"""DRAG calibration: choose the derivative-quadrature coefficient beta that cancels phase errors.

Two sequences, X90-Y180 and Y90-X180, both ideally end on the equator (P1 = 0.5). A phase error
pushes them in opposite directions, linearly in beta, so the optimal beta is where the two
straight-line fits cross (Reed, PhD thesis 2013; also the "AllXY"-style DRAG check).
"""

from __future__ import annotations

import numpy as np

from qcal.nodes.base import NodeResult
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState

X, Y = 0.0, np.pi / 2
SEQ_XY = [(0.5, X), (1.0, Y)]
SEQ_YX = [(0.5, Y), (1.0, X)]


def drag(
    qpu: VirtualQPU,
    state: CalibrationState,
    qubit: str,
    beta_min: float = -2.0,
    beta_max: float = 2.0,
    n_points: int = 21,
    shots: int = 2000,
) -> NodeResult:
    cal = state.qubit(qubit)
    if cal.f_q is None or cal.amp_pi is None:
        return NodeResult("drag", qubit, False, message="needs f_q and amp_pi")
    betas = np.linspace(beta_min, beta_max, n_points)
    y_xy, y_yx = np.empty(n_points), np.empty(n_points)
    for i, b in enumerate(betas):
        y_xy[i], y_yx[i] = qpu.run_sequences(
            qubit, [SEQ_XY, SEQ_YX], cal.f_q, cal.amp_pi, cal.pi_duration, beta=b, shots=shots
        )
    k1, c1 = np.polyfit(betas, y_xy, 1)
    k2, c2 = np.polyfit(betas, y_yx, 1)
    result = NodeResult(
        "drag",
        qubit,
        False,
        data={"betas": betas.tolist(), "y_xy": y_xy.tolist(), "y_yx": y_yx.tolist()},
        fit={"slope_xy": float(k1), "slope_yx": float(k2)},
        shots_used=2 * shots * n_points,
    )
    if np.sign(k1) == np.sign(k2) or abs(k1 - k2) < 1e-6:
        result.message = "lines do not cross: no DRAG sensitivity"
        return result
    beta_opt = (c2 - c1) / (k1 - k2)
    result.fit["beta"] = float(beta_opt)
    result.fit_curve = {
        "x": betas.tolist(),
        "y_xy": (k1 * betas + c1).tolist(),
        "y_yx": (k2 * betas + c2).tolist(),
    }
    if beta_min <= beta_opt <= beta_max:
        result.success = True
        result.updates = {"drag_beta": float(beta_opt)}
        result.message = f"beta = {beta_opt:.3f}"
    else:
        result.message = f"crossing at beta = {beta_opt:.2f} is outside the sweep"
    return result
