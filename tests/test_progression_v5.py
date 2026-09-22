from copy import deepcopy
from types import SimpleNamespace

import pytest

from activevision.decision.progression_v5 import require_useful_calibration


def fixture():
    evidence = {"threshold": 1.0, "action_rate": .2,
                "gain_over_stop": .01, "harmful_rate_upper_bound": .09}
    return SimpleNamespace(harm_threshold=1.0, safety_calibration=evidence), {
        "metrics": {"safety_calibration": deepcopy(evidence)}}


def test_useful_calibration_passes_screen_only():
    model, summary = fixture()
    assert require_useful_calibration(model, summary) is None


@pytest.mark.parametrize("field,value,reason", [
    ("action_rate", 0., "STOP-only"),
    ("gain_over_stop", -8.481764206955047e-05, "non-positive"),
    ("gain_over_stop", 0., "non-positive"),
    ("harmful_rate_upper_bound", .1577, "10%"),
    ("harmful_rate_upper_bound", -.01, "10%"),
    ("action_rate", 1.1, "invalid"),
    ("gain_over_stop", float("nan"), "invalid"),
    ("gain_over_stop", float("inf"), "invalid"),
    ("gain_over_stop", True, "invalid"),
])
def test_rejects_invalid_or_unhelpful_calibration(field, value, reason):
    model, summary = fixture()
    model.safety_calibration[field] = value
    summary["metrics"]["safety_calibration"] = model.safety_calibration.copy()
    with pytest.raises(ValueError, match=reason):
        require_useful_calibration(model, summary)


def test_rejects_stale_audit_and_threshold():
    model, summary = fixture()
    summary["metrics"]["safety_calibration"]["gain_over_stop"] = .02
    with pytest.raises(ValueError, match="audit calibration mismatch"):
        require_useful_calibration(model, summary)
    model, summary = fixture()
    model.harm_threshold = -1
    with pytest.raises(ValueError, match="threshold mismatch"):
        require_useful_calibration(model, summary)


def test_missing_evidence_fails_closed():
    model, summary = fixture()
    model.safety_calibration = None
    with pytest.raises(ValueError, match="missing safety"):
        require_useful_calibration(model, summary)
