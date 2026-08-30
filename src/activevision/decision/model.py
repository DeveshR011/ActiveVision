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
STATE_COLUMNS = (
    "category",
    "split_seed",
    "severity",
    "sample_index",
    "hardware_profile",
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
    required = {
        *STATE_COLUMNS,
        "action_kind",
        "affordable",
        "expected_after_correct",
        "incremental_cost",
        "harmful_probability",
    }
    missing = required - set(scored.columns)
    if missing:
        raise ValueError(f"VOI evaluation is missing columns {sorted(missing)}")
    regrets: list[float] = []
    chosen_rows: list[pd.Series] = []
    stop_rows: list[pd.Series] = []
    stop_utilities: list[float] = []
    for _, frame in scored.groupby(list(STATE_COLUMNS), sort=False):
        affordable = frame[frame["affordable"].astype(bool)]
        if affordable.empty:
            raise ValueError("a VOI state has no affordable action")
        stop = affordable[affordable["action_kind"] == "STOP"]
        if len(stop) != 1:
            raise ValueError(f"each VOI state needs one STOP row, got {len(stop)}")
        best_actual = float(affordable[TARGET_COLUMN].max())
        chosen = affordable.loc[affordable["predicted_utility"].idxmax()]
        regrets.append(best_actual - float(chosen[TARGET_COLUMN]))
        chosen_rows.append(chosen)
        stop_rows.append(stop.iloc[0])
        stop_utilities.append(float(stop.iloc[0][TARGET_COLUMN]))
    error = predicted - actual
    chosen_table = pd.DataFrame(chosen_rows)
    stop_table = pd.DataFrame(stop_rows)
    restoration = chosen_table[chosen_table["action_kind"] == "RESTORE"]
    observed_restoration = scored[scored["action_kind"] == "RESTORE"]
    restoration_states = observed_restoration[list(STATE_COLUMNS)].drop_duplicates()
    restoration_counts = restoration_states.groupby(
        ["category", "hardware_profile"], sort=False
    ).size()
    baseline_restoration_harm = (
        float(observed_restoration["harmful_probability"].mean())
        if not observed_restoration.empty
        else 0.0
    )
    selected_restoration_harm = (
        float(restoration["harmful_probability"].mean())
        if not restoration.empty
        else 0.0
    )
    harm_reduction = (
        1.0 - selected_restoration_harm / baseline_restoration_harm
        if baseline_restoration_harm > 0.0
        else 0.0
    )
    return {
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(np.mean(np.abs(error))),
        "mean_action_ranking_regret": float(np.mean(regrets)),
        "states": float(len(regrets)),
        "mean_expected_utility": float(chosen_table[TARGET_COLUMN].mean()),
        "gain_over_stop": float(
            chosen_table[TARGET_COLUMN].mean() - np.mean(stop_utilities)
        ),
        "mean_expected_after_correct": float(
            chosen_table["expected_after_correct"].mean()
        ),
        "mean_stop_correct": float(stop_table["expected_after_correct"].mean()),
        "mean_incremental_cost": float(chosen_table["incremental_cost"].mean()),
        "harmful_action_rate": float(chosen_table["harmful_probability"].mean()),
        "restoration_call_rate": float(
            (chosen_table["action_kind"] == "RESTORE").mean()
        ),
        "restoration_state_coverage": float(
            len(restoration_states) / len(chosen_table)
        ),
        "restoration_evaluation_states": float(len(restoration_states)),
        "min_restoration_states_per_category_profile": float(
            restoration_counts.min() if not restoration_counts.empty else 0.0
        ),
        "baseline_restoration_harmful_rate": baseline_restoration_harm,
        "selected_restoration_harmful_rate": selected_restoration_harm,
        "restoration_harm_reduction": float(harm_reduction),
    }


def heldout_partitions(
    table: pd.DataFrame, column: str
) -> list[tuple[object, pd.DataFrame, pd.DataFrame]]:
    """Return development/test folds that exclude each held-out value from fit."""
    if column not in table:
        raise ValueError(f"cannot create held-out folds without {column!r}")
    folds: list[tuple[object, pd.DataFrame, pd.DataFrame]] = []
    for value in sorted(table[column].dropna().unique().tolist()):
        training = table[
            (table["protocol_split"] == "development") & (table[column] != value)
        ]
        evaluation = table[
            (table["protocol_split"] == "test") & (table[column] == value)
        ]
        if training.empty or evaluation.empty:
            raise ValueError(f"empty held-out fold {column}={value!r}")
        if value in set(training[column]):
            raise AssertionError(f"held-out value leaked into training: {value!r}")
        folds.append((value, training, evaluation))
    return folds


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
