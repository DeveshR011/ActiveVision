"""Leakage-safe value-of-information estimator contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = (
    "category",
    "action_kind",
    "action_key",
    "hardware_profile",
    "evidence_source",
)
NUMERIC_FEATURES = (
    "severity",
    "resolution",
    "view_fraction",
    "before_prob",
    "before_confidence",
    "before_entropy",
    "incremental_cost",
    "cost_fraction_of_budget",
    "remaining_budget_fraction",
    "compute_budget",
    "target_risk",
    "human_review_cost",
    "candidate_count",
)
PERMITTED_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "expected_utility"
TARGET_ONLY_COLUMNS = frozenset(
    {
        "label",
        "before_correct",
        "after_prob",
        "after_confidence",
        "after_entropy",
        "after_prediction",
        "after_correct",
        "outcome",
        "risk_reduction",
        "expected_after_correct",
        "expected_risk_reduction",
        "helpful_probability",
        "harmful_probability",
        "utility",
        TARGET_COLUMN,
    }
)


def validate_feature_contract(table: pd.DataFrame) -> None:
    """Fail before fitting if a permitted pre-action input is unavailable."""
    missing = set(PERMITTED_FEATURES) - set(table.columns)
    if missing:
        raise ValueError(f"VOI ledger is missing permitted features {sorted(missing)}")
    leaked = set(PERMITTED_FEATURES) & TARGET_ONLY_COLUMNS
    if leaked:
        raise AssertionError(f"target-only columns entered the feature set: {sorted(leaked)}")
    numeric = table[list(NUMERIC_FEATURES)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
        raise ValueError("VOI numeric features contain missing or non-finite values")
    if table[list(CATEGORICAL_FEATURES)].isna().any().any():
        raise ValueError("VOI categorical features contain missing values")


def build_voi_estimator(alpha: float = 1.0) -> Pipeline:
    """Construct the deployable estimator without fitting it."""
    transform = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES)),
            ("numeric", StandardScaler(), list(NUMERIC_FEATURES)),
        ]
    )
    return Pipeline([("features", transform), ("regressor", Ridge(alpha=alpha))])


@dataclass(frozen=True)
class VOIAudit:
    rows: int
    development_rows: int
    calibration_rows: int
    test_rows: int
    categories: tuple[str, ...]


def evaluate_predictions(
    table: pd.DataFrame, predictions: np.ndarray
) -> dict[str, float]:
    """Score value error and state-wise action-ranking regret."""
    actual = table[TARGET_COLUMN].to_numpy(dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.float64)
    if predicted.shape != actual.shape:
        raise ValueError(f"prediction shape {predicted.shape} != target shape {actual.shape}")
    scored = table.copy()
    scored["predicted_utility"] = predicted
    group_columns = [
        "category",
        "split_seed",
        "severity",
        "sample_index",
        "hardware_profile",
    ]
    regrets: list[float] = []
    for _, frame in scored.groupby(group_columns, sort=False):
        best_actual = float(frame[TARGET_COLUMN].max())
        chosen = frame.loc[frame["predicted_utility"].idxmax()]
        regrets.append(best_actual - float(chosen[TARGET_COLUMN]))
    error = predicted - actual
    return {
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(np.mean(np.abs(error))),
        "mean_action_ranking_regret": float(np.mean(regrets)),
        "states": float(len(regrets)),
    }


def audit_voi_table(table: pd.DataFrame) -> VOIAudit:
    """Validate feature and split contracts without learning parameters."""
    validate_feature_contract(table)
    required = {"protocol_split", "sample_id", TARGET_COLUMN}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"VOI ledger is missing audit columns {sorted(missing)}")
    expected = {"development", "calibration", "test"}
    actual = set(table["protocol_split"].unique())
    if actual != expected:
        raise ValueError(f"VOI splits must be {sorted(expected)}, got {sorted(actual)}")
    if table.groupby("sample_id")["protocol_split"].nunique().max() != 1:
        raise ValueError("source-image leakage detected across VOI splits")
    if table.groupby("category")["protocol_split"].nunique().min() != 3:
        raise ValueError("every category must appear in all three VOI splits")
    counts = table["protocol_split"].value_counts()
    return VOIAudit(
        rows=len(table),
        development_rows=int(counts["development"]),
        calibration_rows=int(counts["calibration"]),
        test_rows=int(counts["test"]),
        categories=tuple(sorted(table["category"].unique())),
    )
