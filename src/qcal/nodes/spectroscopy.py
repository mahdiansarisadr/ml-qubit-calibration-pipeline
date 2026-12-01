"""Qubit spectroscopy: find the qubit frequency with a coarse high-power sweep, then a fine low-power one."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from qcal.nodes.base import NodeResult, r_squared
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState


def lorentzian(f, f0, gamma, height, offset):
    return offset + height * gamma**2 / ((f - f0) ** 2 + gamma**2)


def _sweep_and_fit(qpu, qubit, freqs, amp, shots):
    y = qpu.spectroscopy(qubit, freqs, amp=amp, shots=shots)
    i = int(np.argmax(y))
    p0 = [freqs[i], 3 * (freqs[1] - freqs[0]), y[i] - np.median(y), np.median(y)]
    try:
        popt, _ = curve_fit(lorentzian, freqs, y, p0=p0, maxfev=20_000)
    except RuntimeError:
        return y, None, 0.0
    return y, popt, r_squared(y, lorentzian(freqs, *popt))


def qubit_spectroscopy(
    qpu: VirtualQPU,
    state: CalibrationState,
    qubit: str,
    f_min: float = 4.7,
    f_max: float = 5.5,
    coarse_step: float = 0.002,
    coarse_amp: float = 0.2,
    fine_span: float = 0.010,
    fine_step: float = 0.0001,
    fine_amp: float = 0.02,
    shots: int = 1000,
) -> NodeResult:
    coarse_f = np.arange(f_min, f_max + coarse_step / 2, coarse_step)
    coarse_y, coarse_fit, _ = _sweep_and_fit(qpu, qubit, coarse_f, coarse_amp, shots)
    f_coarse = coarse_fit[0] if coarse_fit is not None else coarse_f[int(np.argmax(coarse_y))]

    fine_f = np.arange(f_coarse - fine_span, f_coarse + fine_span + fine_step / 2, fine_step)
    fine_y, fit, r2 = _sweep_and_fit(qpu, qubit, fine_f, fine_amp, shots)
    shots_used = shots * (len(coarse_f) + len(fine_f))

    noise = float(np.std(fine_y[: len(fine_y) // 5]))
    ok = (
        fit is not None
        and r2 > 0.8
        and fine_f[0] < fit[0] < fine_f[-1]
        and fit[2] > 5 * max(noise, 1.0 / np.sqrt(shots))
    )
    result = NodeResult(
        node="qubit_spectroscopy",
        qubit=qubit,
        success=bool(ok),
        data={
            "coarse_f": coarse_f.tolist(),
            "coarse_y": coarse_y.tolist(),
            "fine_f": fine_f.tolist(),
            "fine_y": fine_y.tolist(),
        },
        shots_used=shots_used,
    )
    if fit is not None:
        result.fit = {"f0": float(fit[0]), "hwhm": float(abs(fit[1])), "height": float(fit[2]), "r2": r2}
        xf = np.linspace(fine_f[0], fine_f[-1], 800)
        result.fit_curve = {"x": xf.tolist(), "y": lorentzian(xf, *fit).tolist()}
    if ok:
        result.updates = {"f_q": float(fit[0])}
        result.message = f"f_q = {fit[0]:.6f} GHz (R^2 = {r2:.3f})"
    else:
        result.message = "no clear resonance found"
    return result
