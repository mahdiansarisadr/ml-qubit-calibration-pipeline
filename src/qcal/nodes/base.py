"""Shared types and fitting helpers for calibration nodes.

A node is a plain function ``node(qpu, state, qubit, **params) -> NodeResult``. It runs one
experiment, fits a model, and proposes parameter updates. Keeping nodes framework-agnostic
lets the same code run under our graph runner or be wrapped as QUAlibrate nodes later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class NodeResult:
    node: str
    qubit: str
    success: bool
    updates: dict[str, float] = field(default_factory=dict)
    fit: dict[str, float] = field(default_factory=dict)
    data: dict[str, list[float]] = field(default_factory=dict)
    fit_curve: dict[str, list[float] | float] = field(default_factory=dict)
    message: str = ""
    shots_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": self.node,
            "qubit": self.qubit,
            "success": self.success,
            "updates": self.updates,
            "fit": self.fit,
            "message": self.message,
            "shots_used": self.shots_used,
        }


def r_squared(y: np.ndarray, y_fit: np.ndarray) -> float:
    ss_res = float(np.sum((y - y_fit) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def dominant_frequency(x: np.ndarray, y: np.ndarray) -> float:
    """Frequency (cycles per unit x) of the strongest non-DC FFT component, for uniform x."""
    y = y - np.mean(y)
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(x), d=float(x[1] - x[0]))
    spec[0] = 0.0
    return float(freqs[int(np.argmax(spec))])
