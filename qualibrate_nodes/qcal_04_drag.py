"""DRAG: X90-Y180 vs Y90-X180 crossing for the DRAG coefficient."""

from typing import Any

from qualibrate.core import QualibrationNode

from qcal.integrations.qualibrate import attach_calibrate_action, parameters_class

Parameters = parameters_class("drag")
node = QualibrationNode[Parameters, Any](
    name="qcal_04_drag",
    description="DRAG: X90-Y180 vs Y90-X180 crossing for the DRAG coefficient.",
    parameters=Parameters(),
)
attach_calibrate_action(node, "drag")
