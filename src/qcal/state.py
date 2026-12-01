"""Calibration state: what the control system *believes* about each qubit, with history."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class QubitCalibration(BaseModel):
    f_q: float | None = None  # GHz
    amp_pi: float | None = None  # drive amplitude of a pi pulse
    pi_duration: float = 20.0  # ns
    t2_star: float | None = None  # ns
    drag_beta: float | None = None  # DRAG quadrature coefficient
    ramsey_phase_offset: float | None = None  # rad, phase added by the pi/2 pulses (adaptive Ramsey)
    readout_fidelity: float | None = None
    readout_p01: float | None = None
    readout_p10: float | None = None
    disc_w_i: float | None = None  # linear discriminator: w . (I, Q) + b > 0 -> |1>
    disc_w_q: float | None = None
    disc_b: float | None = None
    error_per_gate: float | None = None  # from randomized benchmarking
    updated_at: dict[str, str] = Field(default_factory=dict)  # parameter -> ISO timestamp


class CalibrationState(BaseModel):
    qubits: dict[str, QubitCalibration] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list)

    def qubit(self, name: str) -> QubitCalibration:
        return self.qubits.setdefault(name, QubitCalibration())

    def update(self, qubit: str, node: str, values: dict[str, float]) -> None:
        q = self.qubit(qubit)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for key, value in values.items():
            setattr(q, key, float(value))
            q.updated_at[key] = now
        self.history.append({"time": now, "qubit": qubit, "node": node, **values})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: str | Path) -> CalibrationState:
        return cls.model_validate(json.loads(Path(path).read_text()))
