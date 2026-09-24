import json
from pathlib import Path

import pandas as pd
import pytest

from activevision.decision.confirmation import validate_plan_rationale
from activevision.decision.ranking import RankerConfig
from activevision.experiments.voi_active_harm import policy_metrics, screen
from tests.test_voi_ranking import _ledger


def test_stop_cannot_dilute_active_harm():
    selected = pd.DataFrame({"sample_id": ["a"] * 10 + ["b"] * 10,
        "action_kind": ["CROP"] + ["STOP"] * 19,
        "harmful_probability": [1.] + [0.] * 19,
        "expected_utility": [0.] * 20})
    metrics = policy_metrics(selected, pd.Series({"a": 0., "b": 0.}))
    assert metrics["policy_source_mean_harm"] == .05
    assert metrics["active_source_weighted_harm"] == 1.
    assert metrics["active_state_harm"] == 1.


def test_joint_selection_is_development_only_and_grouped():
    design = json.loads(Path("configs/voi_active_harm_v1.json").read_text())
    result = screen(_ledger(groups=12), RankerConfig(3, 1, max_iter=3), design)
    assert result["fold_source_overlaps"] == [0, 0, 0]
    assert len(result["candidates"]) == 24
    if result["chosen"]:
        assert result["chosen"]["gain"] >= .01
        assert result["chosen"]["active_source_weighted_harm"] <= .1
    with pytest.raises(ValueError, match="development only"):
        screen(_ledger("calibration"), RankerConfig(3, 1), design)


def test_confirmation_mapping_requires_declared_non_confirmation_selection():
    plan = {"checkpoint_mapping_rationale": {"external": "fixture"}, "baseline_rationale": "fixture",
        "uses_confirmation_outcomes_for_selection": False}
    validate_plan_rationale(plan, ["external"])
    for field in plan:
        invalid = plan.copy()
        del invalid[field]
        with pytest.raises(ValueError):
            validate_plan_rationale(invalid, ["external"])
    with pytest.raises(ValueError):
        validate_plan_rationale(plan, ["different"])
