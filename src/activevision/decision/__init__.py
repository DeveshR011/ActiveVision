"""Decision-support primitives for budgeted active inspection.

This package deliberately sits above the detector, restoration stack, and RL
environment.  It turns their measurements into action utilities and selective
decisions without changing any of those established contracts.
"""

from activevision.decision.counterfactual import (
    Outcome,
    action_utility,
    classify_outcome,
)
from activevision.decision.selective import (
    SelectiveThreshold,
    fit_selective_threshold,
    risk_coverage_curve,
)

__all__ = [
    "Outcome",
    "SelectiveThreshold",
    "action_utility",
    "classify_outcome",
    "fit_selective_threshold",
    "risk_coverage_curve",
]
