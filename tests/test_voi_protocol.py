from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from activevision.decision.protocol import load_voi_protocol
from activevision.decision.model import (
    NUMERIC_FEATURES,
    PERMITTED_FEATURES,
    TARGET_ONLY_COLUMNS,
    build_voi_estimator,
    calibrate_harm_threshold,
    evaluate_predictions,
    heldout_partitions,
)
from activevision.decision.splits import attach_splits, build_split_manifest
from activevision.decision.unified import unify_action_evidence


def test_repository_voi_protocol_is_valid_and_training_stays_disabled() -> None:
    protocol = load_voi_protocol(Path("configs/voi_protocol.yaml"))
    assert not protocol.training_authorized
    assert set(protocol.hardware_profiles) == {"resident", "swapped"}
    assert protocol.gate_hardware_profile == "resident"
    assert sum(protocol.split_ratios.values()) == pytest.approx(1.0)


def split_ledger() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"category": category, "sample_path": f"{category}/{index}.png"}
            for category in ("a", "b")
            for index in range(12)
            for _ in range(3)
        ]
    )


def test_split_manifest_keeps_source_candidates_together() -> None:
    ledger = split_ledger()
    ratios = {"development": 0.5, "calibration": 0.25, "test": 0.25}
    manifest = build_split_manifest(ledger, ratios=ratios, seed=7)
    attached = attach_splits(ledger, manifest)
    assert len(manifest) == 24
    assert attached.groupby(["category", "sample_path"])["protocol_split"].nunique().max() == 1
    assert set(manifest["protocol_split"]) == set(ratios)
    assert set(manifest.groupby("category")["protocol_split"].nunique()) == {3}


def test_split_manifest_is_reproducible() -> None:
    ratios = {"development": 0.5, "calibration": 0.25, "test": 0.25}
    first = build_split_manifest(split_ledger(), ratios=ratios, seed=11)
    second = build_split_manifest(split_ledger(), ratios=ratios, seed=11)
    pd.testing.assert_frame_equal(first, second)


def action_rows() -> pd.DataFrame:
    common = {
        "category": "a",
        "split_seed": 0,
        "severity": 4,
        "sample_index": 0,
        "sample_path": "a/image.png",
        "resolution": 64,
        "preset_id": None,
        "view_left": 0,
        "view_top": 0,
        "view_width": 128,
        "view_height": 128,
        "view_fraction": 1.0,
        "label": 1,
        "before_prob": 0.2,
        "before_confidence": 0.8,
        "before_entropy": 0.5,
        "before_prediction": 0,
        "before_correct": 0,
        "after_prob": 0.2,
        "after_confidence": 0.8,
        "after_entropy": 0.5,
        "after_prediction": 0,
        "after_correct": 0,
        "prob_shift": 0.0,
        "embedding_l2": 0.0,
        "embedding_cosine_distance": 0.0,
        "outcome": "stable_wrong",
        "risk_reduction": 0,
        "incremental_cost": 0.0,
        "utility": 0.0,
        "protocol_hash": "action",
    }
    return pd.DataFrame([{**common, "action_key": "stop", "action_kind": "STOP"}])


def restoration_rows() -> pd.DataFrame:
    rows = []
    for seed, correct, outcome in (
        (0, 1, "helpful"),
        (1, 1, "helpful"),
        (2, 0, "stable_wrong"),
    ):
        rows.append(
            {
                "category": "a",
                "split_seed": 0,
                "severity": 4,
                "index": 0,
                "candidate_seed": seed,
                "label": 1,
                "original_prob": 0.2,
                "original_prediction": 0,
                "original_correct": 0,
                "restored_prob": 0.8 if correct else 0.2,
                "restored_prediction": correct,
                "restored_correct": correct,
                "risk_reduction": correct,
                "outcome": outcome,
                "embedding_l2": 1.0,
                "embedding_cosine_distance": 0.1,
            }
        )
    return pd.DataFrame(rows)


def test_unified_ledger_aggregates_restoration_candidates_by_profile() -> None:
    protocol = load_voi_protocol(Path("configs/voi_protocol.yaml"))
    table = unify_action_evidence(
        action_rows(),
        restoration_rows(),
        tier3_pricings={"resident": 10.0, "swapped": 20.0},
        protocol=protocol,
    )
    assert len(table) == 4
    restoration = table[
        (table["evidence_source"] == "restoration")
        & (table["hardware_profile"] == "resident")
    ].iloc[0]
    assert restoration["candidate_count"] == 3
    assert restoration["expected_after_correct"] == pytest.approx(2 / 3)
    assert restoration["helpful_probability"] == pytest.approx(2 / 3)
    assert restoration["incremental_cost"] == pytest.approx(13.0)
    assert restoration["affordable"]


def test_voi_features_exclude_every_target_only_field() -> None:
    assert not (set(PERMITTED_FEATURES) & TARGET_ONLY_COLUMNS)
    estimator = build_voi_estimator()
    assert not hasattr(estimator, "n_features_in_")


def test_voi_prediction_metrics_measure_action_regret() -> None:
    table = pd.DataFrame(
        {
            "category": ["a", "a"],
            "split_seed": [0, 0],
            "severity": [4, 4],
            "sample_index": [0, 0],
            "hardware_profile": ["resident", "resident"],
            "expected_utility": [0.0, 0.5],
            "action_kind": ["STOP", "CROP"],
            "affordable": [True, True],
            "expected_after_correct": [0.0, 1.0],
            "incremental_cost": [0.0, 0.25],
            "harmful_probability": [0.0, 0.0],
        }
    )
    metrics = evaluate_predictions(table, pd.Series([0.6, 0.1]).to_numpy())
    assert metrics["mean_action_ranking_regret"] == pytest.approx(0.5)
    assert metrics["states"] == 1
    assert metrics["gain_over_stop"] == pytest.approx(0.0)
    assert metrics["restoration_state_coverage"] == pytest.approx(0.0)
    assert metrics["min_restoration_states_per_category_profile"] == pytest.approx(0.0)


def test_voi_prediction_metrics_apply_harm_gate_before_ranking() -> None:
    table = pd.DataFrame(
        {
            "category": ["a", "a"],
            "split_seed": [0, 0],
            "severity": [4, 4],
            "sample_index": [0, 0],
            "hardware_profile": ["resident", "resident"],
            "expected_utility": [0.0, 0.5],
            "action_kind": ["STOP", "CROP"],
            "affordable": [True, True],
            "expected_after_correct": [0.0, 1.0],
            "incremental_cost": [0.0, 0.25],
            "harmful_probability": [0.0, 1.0],
        }
    )
    metrics = evaluate_predictions(
        table,
        pd.Series([0.0, 1.0]).to_numpy(),
        harm_predictions=pd.Series([0.0, 0.8]).to_numpy(),
        harm_threshold=0.2,
    )
    assert metrics["action_rate"] == pytest.approx(0.0)
    assert metrics["harmful_action_rate"] == pytest.approx(0.0)


def test_harm_threshold_is_fitted_on_calibration_rows_and_fails_closed() -> None:
    rows = []
    for sample_index in range(400):
        predicted_harm = 0.05 if sample_index < 200 else 0.8
        for action_kind in ("STOP", "CROP"):
            row = {
                "category": "a",
                "action_kind": action_kind,
                "action_key": action_kind.lower(),
                "hardware_profile": "resident",
                "evidence_source": "inspection",
                "split_seed": 0,
                "sample_index": sample_index,
                "protocol_split": "calibration",
                "affordable": True,
                "expected_after_correct": 0.0 if action_kind == "STOP" else 1.0,
                "expected_utility": 0.0 if action_kind == "STOP" else 0.5,
                "harmful_probability": (
                    0.0
                    if action_kind == "STOP" or sample_index < 200
                    else 0.2
                ),
                "predicted_harm_fixture": (
                    0.0 if action_kind == "STOP" else predicted_harm
                ),
            }
            for feature in NUMERIC_FEATURES:
                row.setdefault(feature, 0.0)
            rows.append(row)
    table = pd.DataFrame(rows)

    class FixtureEstimator:
        harm_threshold = None
        safety_calibration = None

        @staticmethod
        def predict(features):
            return (features["action_kind"] != "STOP").astype(float).to_numpy()

        @staticmethod
        def predict_harm(features):
            return table.loc[features.index, "predicted_harm_fixture"].to_numpy()

    estimator = FixtureEstimator()
    result = calibrate_harm_threshold(
        table, estimator, max_harmful_action_rate=0.10
    )
    assert result.harmful_rate_upper_bound <= 0.10
    assert result.action_rate == pytest.approx(0.5)
    assert 0.05 <= result.threshold < 0.8
    assert estimator.harm_threshold == result.threshold


def test_category_heldout_partitions_exclude_the_fold_from_training() -> None:
    table = pd.DataFrame(
        [
            {"category": category, "protocol_split": split, "value": index}
            for category in ("a", "b", "c")
            for split in ("development", "test")
            for index in range(2)
        ]
    )
    folds = heldout_partitions(table, "category")
    assert {value for value, _, _ in folds} == {"a", "b", "c"}
    for value, training, evaluation in folds:
        assert value not in set(training["category"])
        assert set(evaluation["category"]) == {value}


def test_source_identity_normalizes_windows_and_posix_separators() -> None:
    from activevision.decision.splits import sample_id

    assert sample_id("Pill", r"data\pill\001.png") == sample_id(
        "pill", "data/pill/001.png"
    )
