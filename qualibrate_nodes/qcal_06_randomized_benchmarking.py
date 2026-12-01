"""Randomized benchmarking check: error per gate."""

from typing import Any

from qualibrate.core import QualibrationNode

from qcal.integrations.qualibrate import attach_calibrate_action, parameters_class

Parameters = parameters_class("randomized_benchmarking")
node = QualibrationNode[Parameters, Any](
    name="qcal_06_randomized_benchmarking",
    description="Randomized benchmarking check: error per gate.",
    parameters=Parameters(),
)
attach_calibrate_action(node, "randomized_benchmarking")
