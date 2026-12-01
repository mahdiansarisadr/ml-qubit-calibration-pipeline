"""Ramsey: refine the qubit frequency and measure T2*.

The drive is deliberately detuned *below* the current frequency estimate by `detuning`. The fringe
frequency then equals (true f_q - drive frequency), as long as the estimate error is smaller than
`detuning`, so the sign is unambiguous.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from qcal.nodes.base import NodeResult, dominant_frequency, r_squared
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState


def ramsey_model(t, freq, t2, amp, phase, offset):
    return offset + amp * np.exp(-t / t2) * np.cos(2 * np.pi * freq * t + phase)


def ramsey(
    qpu: VirtualQPU,
    state: CalibrationState,
    qubit: str,
    detuning: float = 0.002,  # GHz
    t_max: float = 4000.0,  # ns
    n_points: int = 201,
    shots: int = 1000,
) -> NodeResult:
    cal = state.qubit(qubit)
    if cal.f_q is None or cal.amp_pi is None:
        return NodeResult("ramsey", qubit, False, message="needs f_q and amp_pi")
    f_drive = cal.f_q - detuning
    delays = np.linspace(0.0, t_max, n_points)
    y = qpu.ramsey(
        qubit, f_drive, cal.amp_pi / 2, cal.pi_duration, delays, shots=shots, beta=cal.drag_beta or 0.0
    )

    f0 = dominant_frequency(delays, y)
    p0 = [f0, t_max, (np.max(y) - np.min(y)) / 2, 0.0, np.mean(y)]
    bounds = ([0, 10.0, 0, -2 * np.pi, 0], [0.5 / (delays[1] - delays[0]), 1e7, 1, 2 * np.pi, 1])
    try:
        popt, _ = curve_fit(ramsey_model, delays, y, p0=p0, bounds=bounds, maxfev=50_000)
        r2 = r_squared(y, ramsey_model(delays, *popt))
    except RuntimeError:
        popt, r2 = None, 0.0

    ok = popt is not None and r2 > 0.8 and 0 < popt[0] < 2 * detuning
    result = NodeResult(
        "ramsey",
        qubit,
        bool(ok),
        data={"delays": delays.tolist(), "y": y.tolist()},
        shots_used=shots * n_points,
    )
    if popt is not None:
        result.fit = {"fringe_freq": float(popt[0]), "t2_star": float(popt[1]), "r2": r2}
        xf = np.linspace(0, t_max, 2000)
        result.fit_curve = {"x": xf.tolist(), "y": ramsey_model(xf, *popt).tolist()}
    if ok:
        f_new = f_drive + popt[0]
        result.updates = {"f_q": float(f_new), "t2_star": float(popt[1])}
        result.message = f"f_q = {f_new:.6f} GHz, T2* = {popt[1] / 1000:.1f} us (R^2 = {r2:.3f})"
    else:
        result.message = "Ramsey fit failed"
    return result
