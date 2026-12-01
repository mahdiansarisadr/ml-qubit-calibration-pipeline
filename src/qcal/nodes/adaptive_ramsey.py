"""Adaptive Ramsey: Bayesian frequency estimation with experiment design (see qcal.ml.bayes_ramsey).

An alternative to the `ramsey` node for *re*-calibrating the frequency. It needs an existing f_q,
amp_pi and T2* (from a previous full Ramsey), and a prior width: how far the frequency may have
moved since the last calibration. It stops when the posterior std reaches `target_std` or the shot
budget runs out.

The pulses' own phase offset phi0 is measured once by `ramsey_phase_reference`, which should run
right after a full Ramsey, while the frequency is known to be accurate. Its shots are a one-time
cost. If the offset is missing, `adaptive_ramsey` assumes 0 and says so in its message.
"""

from __future__ import annotations

import numpy as np

from qcal.ml.bayes_ramsey import PHASES, BayesRamsey, candidate_delays
from qcal.nodes.base import NodeResult
from qcal.sim import VirtualQPU
from qcal.state import CalibrationState


def _pulse_kw(cal) -> dict:
    return dict(amp_pi2=cal.amp_pi / 2, pulse_duration=cal.pi_duration, beta=cal.drag_beta or 0.0)


def _fringe_at_zero_delay(qpu, qubit, f_drive, kw, phases, shots) -> np.ndarray:
    return np.array(
        [qpu.ramsey(qubit, f_drive, delays=[0.0], shots=shots, phase=ph, **kw)[0] for ph in phases]
    )


def ramsey_phase_reference(
    qpu: VirtualQPU, state: CalibrationState, qubit: str, shots: int = 20_000
) -> NodeResult:
    """Measure phi0 from the zero-delay fringe y(phi) = a + b cos(phi + phi0) at four phases."""
    cal = state.qubit(qubit)
    if cal.f_q is None or cal.amp_pi is None:
        return NodeResult("ramsey_phase_reference", qubit, False, message="needs f_q and amp_pi")
    y = _fringe_at_zero_delay(qpu, qubit, cal.f_q, _pulse_kw(cal), PHASES, shots)
    # y = a + b cos(phi) cos(phi0) - b sin(phi) sin(phi0) at phi = 0, pi/2, pi, 3pi/2
    c, s = (y[0] - y[2]) / 2, (y[3] - y[1]) / 2
    phi0 = float(np.arctan2(s, c))
    return NodeResult(
        "ramsey_phase_reference",
        qubit,
        True,
        updates={"ramsey_phase_offset": phi0},
        fit={"phi0": phi0, "contrast": float(2 * np.hypot(c, s))},
        shots_used=4 * shots,
        message=f"phi0 = {phi0:.4f} rad",
    )


def run_adaptive(
    qpu: VirtualQPU,
    cal,
    qubit: str,
    prior_mean: float,
    prior_std: float,
    target_std: float,
    shots_per_step: int = 50,
    max_shots: int = 20_000,
    contrast_shots: int = 200,
    mix_weight: float = 0.0,
    mix_std: float = 0.0,
    sentinel_delays: tuple[float, ...] = (),
) -> tuple[BayesRamsey, int, list[tuple]]:
    """Adaptive Ramsey around the drive frequency cal.f_q. Returns (posterior, shots used, trace).
    Detunings are relative to cal.f_q (delta = f_q - cal.f_q).

    `sentinel_delays` (ns) are measured first, regardless of the design. A frequency jump equal to a
    multiple of 1/t is invisible at delay t (it is an alias), and the one-step design, once it has
    gone to long delays, has no reason to look elsewhere. Two short, incommensurate delays cannot
    both alias for any jump up to ~1/(2 * shortest delay)."""
    f_drive = cal.f_q
    kw = _pulse_kw(cal)
    phi0 = cal.ramsey_phase_offset or 0.0

    # offset and contrast from the top and bottom of the zero-delay fringe (phases -phi0, pi - phi0)
    top, bottom = _fringe_at_zero_delay(qpu, qubit, f_drive, kw, [-phi0, np.pi - phi0], contrast_shots)
    a, b = (top + bottom) / 2, max((top - bottom) / 2, 0.05)
    post = BayesRamsey(
        prior_mean,
        prior_std,
        cal.t2_star,
        a=a,
        b=b,
        t0=cal.pi_duration,
        phi0=phi0,
        mix_weight=mix_weight,
        mix_std=mix_std,
    )
    shots = 2 * contrast_shots

    delays = candidate_delays(cal.t2_star)
    trace = []
    plan = [(float(t), None) for t in sentinel_delays]
    while (plan or post.std > target_std) and shots + shots_per_step <= max_shots:
        if plan:
            t = plan.pop(0)[0]
            ph = post.choose(np.array([t]), PHASES, shots_per_step)[1]
        else:
            t, ph = post.choose(delays, PHASES, shots_per_step)
        # measure at phi and phi + pi with half the shots each: errors in the offset `a` then
        # cancel to first order instead of turning into a phase (frequency) error
        half = shots_per_step // 2
        for p in (ph, ph + np.pi):
            y = qpu.ramsey(qubit, f_drive, delays=[t], shots=half, phase=p, **kw)[0]
            post.update(t, p, round(y * half), half)
        shots += 2 * half
        trace.append((shots, t, ph, post.mean, post.std))
    return post, shots, trace


def adaptive_ramsey(
    qpu: VirtualQPU,
    state: CalibrationState,
    qubit: str,
    prior_std: float = 50e-6,  # GHz
    target_std: float = 1e-6,  # GHz
    shots_per_step: int = 50,
    max_shots: int = 20_000,
    contrast_shots: int = 200,
) -> NodeResult:
    cal = state.qubit(qubit)
    if cal.f_q is None or cal.amp_pi is None or cal.t2_star is None:
        return NodeResult("adaptive_ramsey", qubit, False, message="needs f_q, amp_pi and t2_star")
    post, shots, trace = run_adaptive(
        qpu, cal, qubit, 0.0, prior_std, target_std, shots_per_step, max_shots, contrast_shots
    )
    f_new = cal.f_q + post.mean
    ok = post.std <= max(target_std, 0.2 * prior_std)
    res = NodeResult(
        "adaptive_ramsey",
        qubit,
        bool(ok),
        fit={"delta_khz": post.mean * 1e6, "posterior_std_khz": post.std * 1e6, "contrast": 2 * post.b},
        data={
            "shots": [r[0] for r in trace],
            "delay": [r[1] for r in trace],
            "phase": [r[2] for r in trace],
            "mean_khz": [r[3] * 1e6 for r in trace],
            "std_khz": [r[4] * 1e6 for r in trace],
        },
        shots_used=shots,
    )
    note = "" if cal.ramsey_phase_offset is not None else " (no phase reference: phi0 assumed 0)"
    if ok:
        res.updates = {"f_q": float(f_new)}
        res.message = f"f_q = {f_new:.7f} GHz +/- {post.std * 1e6:.2f} kHz after {shots} shots{note}"
    else:
        res.message = f"posterior std {post.std * 1e6:.1f} kHz did not converge within {shots} shots{note}"
    return res
