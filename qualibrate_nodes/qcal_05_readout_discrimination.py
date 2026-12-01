"""Readout: LDA discriminator on single-shot IQ data, assignment matrix."""

from typing import Any

from qualibrate.core import QualibrationNode

from qcal.integrations.qualibrate import attach_calibrate_action, parameters_class

Parameters = parameters_class("readout_discrimination")
node = QualibrationNode[Parameters, Any](
    name="qcal_05_readout_discrimination",
    description="Readout: LDA discriminator on single-shot IQ data, assignment matrix.",
    parameters=Parameters(),
)
attach_calibrate_action(node, "readout_discrimination")
