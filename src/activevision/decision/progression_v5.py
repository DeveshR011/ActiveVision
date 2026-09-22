"""Pre-confirmation screening, not research or deployment authorization."""

from __future__ import annotations

import math


def require_useful_calibration(estimator, summary: dict) -> None:
    """Reject unusable policies using only evidence bound to the loaded model.

    Passing is a necessary screening condition, not independent confirmation.
    Corrective margin reports cannot substitute for the deployed model's evidence.
    """
    evidence = estimator.safety_calibration
    if not isinstance(evidence, dict) or not evidence:
        raise ValueError("confirmation blocked: missing safety calibration")
    if summary.get("metrics", {}).get("safety_calibration") != evidence:
        raise ValueError("confirmation blocked: model/audit calibration mismatch")
    fields = ("threshold", "action_rate", "gain_over_stop", "harmful_rate_upper_bound")
    for name in fields:
        value = evidence.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"confirmation blocked: invalid calibration {name}")
    if evidence["threshold"] != estimator.harm_threshold:
        raise ValueError("confirmation blocked: calibrated threshold mismatch")
    if evidence["threshold"] < 0 or evidence["action_rate"] == 0:
        raise ValueError("confirmation blocked: STOP-only calibration")
    if not 0 < evidence["action_rate"] <= 1 or not 0 <= evidence["threshold"] <= 1:
        raise ValueError("confirmation blocked: invalid action rate or threshold")
    if not 0 <= evidence["harmful_rate_upper_bound"] <= 0.10:
        raise ValueError("confirmation blocked: safety upper bound exceeds the 10% target")
    if evidence["gain_over_stop"] <= 0:
        raise ValueError("confirmation blocked: non-positive net utility over STOP")
