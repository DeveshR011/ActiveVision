from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from activevision.decision.model import NUMERIC_FEATURES, TARGET_ONLY_COLUMNS
from activevision.decision.ranking import (
    RankerConfig,
    RankedVOIEstimator,
    TRANSFER_FEATURES,
    calibrate_ranked_harm_threshold,
    engineer_transfer_features,
    nested_group_model_selection,
    state_relative_utility,
)


def _ledger(split: str = "development", groups: int = 12) -> pd.DataFrame:
    rows = []
    for sample in range(groups):
        for action in ("STOP", "RESOLUTION"):
            row = {name: 0.0 for name in NUMERIC_FEATURES}
            row.update(
                {
                    "category": "pill" if sample % 2 else "cable",
                    "sample_id": f"source-{sample}",
                    "split_seed": 0,
                    "sample_index": sample,
                    "protocol_split": split,
                    "hardware_profile": "resident",
                    "action_kind": action,
                    "action_key": "stop" if action == "STOP" else "resolution:96",
                    "evidence_source": "synthetic-test",
                    "severity": 4,
                    "resolution": 128 if action == "STOP" else 96,
                    "view_fraction": 1.0,
                    "before_prob": 0.35 + 0.02 * (sample % 5),
                    "before_confidence": 0.7,
                    "before_entropy": 0.5,
                    "incremental_cost": 0.0 if action == "STOP" else 0.1,
                    "cost_fraction_of_budget": 0.0 if action == "STOP" else 0.1,
                    "remaining_budget_fraction": 1.0,
                    "compute_budget": 1.0,
                    "target_risk": 0.1,
                    "human_review_cost": 0.5,
                    "candidate_count": 2,
                    "affordable": True,
                    "expected_utility": 0.0 if action == "STOP" else 0.05,
                    "harmful_probability": 0.0 if action == "STOP" else 0.02,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_transfer_features_are_category_agnostic_and_target_free() -> None:
    table = _ledger()
    original = engineer_transfer_features(table)
    renamed = table.copy()
    renamed["category"] = "unseen-category"
    pd.testing.assert_frame_equal(original, engineer_transfer_features(renamed))
    assert "category" not in TRANSFER_FEATURES
    assert not (set(TRANSFER_FEATURES) & TARGET_ONLY_COLUMNS)


def test_state_relative_target_and_split_boundaries() -> None:
    development = _ledger()
    relative = state_relative_utility(development)
    np.testing.assert_allclose(relative[::2], 0.0)
    np.testing.assert_allclose(relative[1::2], 0.05)
    model = RankedVOIEstimator(RankerConfig(5, 1.0, max_iter=5)).fit(development)
    with pytest.raises(ValueError, match="development rows only"):
        model.fit(_ledger("calibration"))
    calibration = _ledger("calibration")
    result = calibrate_ranked_harm_threshold(
        calibration, model, max_harmful_action_rate=0.10, grid_size=5
    )
    assert result.harmful_rate_upper_bound <= 0.10
    with pytest.raises(ValueError, match="calibration rows only"):
        calibrate_ranked_harm_threshold(
            development, model, max_harmful_action_rate=0.10
        )


def test_nested_selection_is_grouped_and_development_only() -> None:
    result = nested_group_model_selection(
        _ledger(),
        configs=(
            RankerConfig(5, 1.0, max_iter=5),
            RankerConfig(7, 2.0, max_iter=5),
        ),
        outer_splits=2,
        inner_splits=2,
    )
    assert result["calibration_rows_used"] == 0
    assert result["test_rows_used"] == 0
    assert all(fold["group_overlap"] == 0 for fold in result["outer_results"])
    with pytest.raises(ValueError, match="development rows only"):
        nested_group_model_selection(_ledger("test"))
