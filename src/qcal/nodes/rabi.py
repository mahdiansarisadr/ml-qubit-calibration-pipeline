"""Power Rabi: sweep the amplitude of a fixed-length pulse to find the pi-pulse amplitude."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from qcal.nodes.base import NodeResult, dominant_frequency, r_squared
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState


def rabi_model(amp, amp_pi, contrast, offset):
    return offset + contrast * (1 - np.cos(np.pi * amp / amp_pi)) / 2


def rabi(
    qpu: VirtualQPU,
    state: CalibrationState,
    qubit: str,
    amp_max: float = 2.0,
    n_points: int = 41,
    shots: int = 1000,
) -> NodeResult:
    cal = state.qubit(qubit)
    if cal.f_q is None:
        return NodeResult("rabi", qubit, False, message="needs f_q from spectroscopy")
    amps = np.linspace(0.0, amp_max, n_points)
    y = qpu.rabi(qubit, cal.f_q, amps, duration=cal.pi_duration, shots=shots, beta=cal.drag_beta or 0.0)

    f_osc = dominant_frequency(amps, y)  # oscillations per unit amplitude
    amp_pi0 = 0.5 / f_osc if f_osc > 0 else amp_max / 2
    try:
        popt, _ = curve_fit(rabi_model, amps, y, p0=[amp_pi0, np.ptp(y), np.min(y)], maxfev=20_000)
        r2 = r_squared(y, rabi_model(amps, *popt))
    except RuntimeError:
        popt, r2 = None, 0.0

    ok = popt is not None and r2 > 0.9 and 0 < popt[0] < amp_max and popt[1] > 0.3
    result = NodeResult(
        "rabi", qubit, bool(ok), data={"amps": amps.tolist(), "y": y.tolist()}, shots_used=shots * n_points
    )
    if popt is not None:
        result.fit = {"amp_pi": float(popt[0]), "contrast": float(popt[1]), "r2": r2}
        xf = np.linspace(0, amp_max, 400)
        result.fit_curve = {"x": xf.tolist(), "y": rabi_model(xf, *popt).tolist()}
    if ok:
        result.updates = {"amp_pi": float(popt[0])}
        result.message = f"amp_pi = {popt[0]:.4f} (R^2 = {r2:.3f})"
    else:
        result.message = "Rabi fit failed"
    return result
