"""The single-qubit Clifford group (24 elements), each compiled into physical X/Y rotations.

Physical gates are (theta, phi): a rotation by theta*pi about the axis at angle phi in the XY plane
(phi = 0 is X, phi = pi/2 is Y), matching `VirtualQPU.run_sequences`.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

Gate = tuple[float, float]

X, Y = 0.0, np.pi / 2
GENERATORS: dict[str, Gate] = {
    "X90": (0.5, X),
    "Xm90": (0.5, X + np.pi),
    "Y90": (0.5, Y),
    "Ym90": (0.5, Y + np.pi),
    "X180": (1.0, X),
    "Y180": (1.0, Y),
}
_PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
_PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)


def gate_unitary(gate: Gate) -> np.ndarray:
    theta, phi = gate
    n = np.cos(phi) * _PAULI_X + np.sin(phi) * _PAULI_Y
    angle = np.pi * theta
    return np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * n


def _key(u: np.ndarray) -> tuple:
    """Canonical form up to global phase."""
    idx = np.argmax(np.abs(u.ravel()) > 1e-9)
    u = u / (u.ravel()[idx] / abs(u.ravel()[idx]))
    return tuple(np.round(u.ravel(), 6))


@lru_cache(maxsize=1)
def clifford_group() -> tuple[list[list[Gate]], list[np.ndarray]]:
    """Breadth-first search over generator words; returns (shortest gate list, unitary) per element."""
    words: list[list[Gate]] = [[]]
    unitaries = [np.eye(2, dtype=complex)]
    seen = {_key(unitaries[0])}
    frontier = [0]
    while frontier:
        nxt = []
        for i in frontier:
            for g in GENERATORS.values():
                u = gate_unitary(g) @ unitaries[i]
                k = _key(u)
                if k not in seen:
                    seen.add(k)
                    words.append(words[i] + [g])
                    unitaries.append(u)
                    nxt.append(len(words) - 1)
        frontier = nxt
    if len(words) != 24:
        raise RuntimeError(f"expected 24 Cliffords, found {len(words)}")
    return words, unitaries


def random_rb_sequence(length: int, rng: np.random.Generator) -> list[Gate]:
    """`length` random Cliffords followed by the Clifford that inverts them (ideal outcome: |0>)."""
    words, unitaries = clifford_group()
    idx = rng.integers(0, 24, length)
    total = np.eye(2, dtype=complex)
    seq: list[Gate] = []
    for i in idx:
        seq += words[i]
        total = unitaries[i] @ total
    inverse_key = _key(total.conj().T)
    for w, u in zip(words, unitaries, strict=True):
        if _key(u) == inverse_key:
            return seq + w
    raise RuntimeError("inverse not found")


def mean_gates_per_clifford() -> float:
    words, _ = clifford_group()
    return float(np.mean([len(w) for w in words]))
