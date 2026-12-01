"""Qubit spectroscopy: coarse + fine sweep, Lorentzian fit for the qubit frequency."""

from typing import Any

from qualibrate.core import QualibrationNode

from qcal.integrations.qualibrate import attach_calibrate_action, parameters_class

Parameters = parameters_class("qubit_spectroscopy")
node = QualibrationNode[Parameters, Any](
    name="qcal_01_qubit_spectroscopy",
    description="Qubit spectroscopy: coarse + fine sweep, Lorentzian fit for the qubit frequency.",
    parameters=Parameters(),
)
attach_calibrate_action(node, "qubit_spectroscopy")
