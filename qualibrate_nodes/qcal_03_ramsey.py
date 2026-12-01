"""Ramsey: refined qubit frequency and T2*."""

from typing import Any

from qualibrate.core import QualibrationNode

from qcal.integrations.qualibrate import attach_calibrate_action, parameters_class

Parameters = parameters_class("ramsey")
node = QualibrationNode[Parameters, Any](
    name="qcal_03_ramsey", description="Ramsey: refined qubit frequency and T2*.", parameters=Parameters()
)
attach_calibrate_action(node, "ramsey")
