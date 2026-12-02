"""Memory experiments under phenomenological noise, built as Stim circuits from any CSS code.

The noise model is the same for every code:
- Each round, every data qubit gets a bit flip (X error) with probability p_data[i]; per-qubit
  rates are allowed, which is how calibration-dependent noise enters in stage 4b.
- Then every check is measured as a multi-qubit Pauli product (Stim's MPP), and each outcome is
  flipped with probability p_meas.
- After the last round, the data qubits are read out (also flipped with probability p_meas). The
  final check values and the logical observables come from that readout.

This is "phenomenological" noise: errors on data and measurements, but no modelling of the gates
inside the syndrome-extraction circuit. It makes codes with different check weights and
connectivity comparable without designing a separate syndrome circuit for each. It is
optimistic compared with circuit-level noise; that gap is noted wherever results are reported.

Only one error type is simulated: X errors, detected by Z checks. To study Z errors (dephasing),
pass the X checks and X logicals instead. For a CSS code that is the same problem with the roles
exchanged.
"""

from __future__ import annotations

import numpy as np
import stim


def memory_circuit(
    checks: np.ndarray,
    logicals: np.ndarray,
    rounds: int,
    p_data: float | np.ndarray,
    p_meas: float,
) -> stim.Circuit:
    n = checks.shape[1]
    p_data = np.broadcast_to(np.asarray(p_data, dtype=float), (n,))
    supports = [np.nonzero(row)[0] for row in checks]
    n_c = len(supports)
    c = stim.Circuit()
    c.append("R", range(n))
    for r in range(rounds):
        for q in range(n):
            if p_data[q] > 0:
                c.append("X_ERROR", [q], float(p_data[q]))
        for sup in supports:
            targets = []
            for j, q in enumerate(sup):
                if j:
                    targets.append(stim.target_combiner())
                targets.append(stim.target_z(int(q)))
            c.append("MPP", targets, p_meas)
        for i in range(n_c):
            rec = [stim.target_rec(-n_c + i)]
            if r > 0:
                rec.append(stim.target_rec(-2 * n_c + i))
            c.append("DETECTOR", rec)
    c.append("M", range(n), p_meas)
    for i, sup in enumerate(supports):
        rec = [stim.target_rec(-n + int(q)) for q in sup] + [stim.target_rec(-n - n_c + i)]
        c.append("DETECTOR", rec)
    for j, row in enumerate(logicals):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-n + int(q)) for q in np.nonzero(row)[0]], j)
    return c


def dem_matrices(dem: stim.DetectorErrorModel):
    """Check matrix H (detectors x mechanisms), observable matrix O (observables x mechanisms)
    and prior probabilities, merging mechanisms with identical effects."""
    merged: dict[tuple, float] = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets = tuple(sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id()))
        obs = tuple(sorted(t.val for t in inst.targets_copy() if t.is_logical_observable_id()))
        key = (dets, obs)
        q = merged.get(key, 0.0)
        merged[key] = q * (1 - p) + p * (1 - q)
    from scipy.sparse import csc_matrix

    rows_h, cols_h, rows_o, cols_o, priors = [], [], [], [], []
    for j, ((dets, obs), p) in enumerate(merged.items()):
        rows_h += list(dets)
        cols_h += [j] * len(dets)
        rows_o += list(obs)
        cols_o += [j] * len(obs)
        priors.append(p)
    m = len(priors)
    h = csc_matrix((np.ones(len(rows_h), np.uint8), (rows_h, cols_h)), shape=(dem.num_detectors, m))
    o = csc_matrix((np.ones(len(rows_o), np.uint8), (rows_o, cols_o)), shape=(dem.num_observables, m))
    return h, o, np.array(priors)
