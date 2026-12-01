"""Power Rabi: amplitude sweep, cosine fit for the pi-pulse amplitude."""

from typing import Any

from qualibrate.core import QualibrationNode

from qcal.integrations.qualibrate import attach_calibrate_action, parameters_class

Parameters = parameters_class("rabi")
node = QualibrationNode[Parameters, Any](
    name="qcal_02_rabi",
    description="Power Rabi: amplitude sweep, cosine fit for the pi-pulse amplitude.",
    parameters=Parameters(),
)
attach_calibrate_action(node, "rabi")
