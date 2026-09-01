"""Leakage-safe value-of-information estimator contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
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


def _build_regressor() -> Pipeline:
    """Build a nonlinear pre-action regressor with explicit state/action interactions."""
    transform = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
            ("numeric", StandardScaler(), list(NUMERIC_FEATURES)),
        ]
    )
    regressor = HistGradientBoostingRegressor(
        learning_rate=0.06,
        max_iter=150,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=20260829,
    )
    return Pipeline([("features", transform), ("regressor", regressor)])


@dataclass
class SafeVOIEstimator:
    """Utility estimator with a separately learned, calibration-gated harm head."""

    utility_estimator: Pipeline
    harm_estimator: Pipeline
    harm_threshold: float | None = None
    safety_calibration: dict[str, float] | None = None

    def fit(
        self,
        features: pd.DataFrame,
        utility: pd.Series,
        harmful_probability: pd.Series,
    ) -> SafeVOIEstimator:
        self.utility_estimator.fit(features, utility)
        self.harm_estimator.fit(features, harmful_probability)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.utility_estimator.predict(features), dtype=np.float64)

    def predict_harm(self, features: pd.DataFrame) -> np.ndarray:
        prediction = self.harm_estimator.predict(features)
        return np.clip(np.asarray(prediction, dtype=np.float64), 0.0, 1.0)


def build_voi_estimator() -> SafeVOIEstimator:
    """Construct the deployable dual-head estimator without fitting it."""
    return SafeVOIEstimator(_build_regressor(), _build_regressor())


@dataclass(frozen=True)
class VOIAudit:
    rows: int
    development_rows: int
    calibration_rows: int
    test_rows: int
    categories: tuple[str, ...]


@dataclass(frozen=True)
class HarmCalibration:
    """Calibration-only safety threshold and its finite-sample evidence."""

    threshold: float
    calibration_states: int
    empirical_harmful_rate: float
    harmful_rate_upper_bound: float
    confidence_delta: float
    action_rate: float
    gain_over_stop: float
    candidate_thresholds: int


def evaluate_predictions(
    table: pd.DataFrame,
    predictions: np.ndarray,
    *,
    harm_predictions: np.ndarray | None = None,
    harm_threshold: float | None = None,
) -> dict[str, float]:
    """Score value error and state-wise action-ranking regret."""
    actual = table[TARGET_COLUMN].to_numpy(dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.float64)
    if predicted.shape != actual.shape:
        raise ValueError(f"prediction shape {predicted.shape} != target shape {actual.shape}")
    scored = table.copy()
    scored["predicted_utility"] = predicted
    if (harm_predictions is None) != (harm_threshold is None):
        raise ValueError("harm predictions and threshold must be provided together")
    if harm_predictions is not None:
        predicted_harm = np.asarray(harm_predictions, dtype=np.float64)
        if predicted_harm.shape != actual.shape:
            raise ValueError(
                f"harm prediction shape {predicted_harm.shape} != target shape {actual.shape}"
            )
        if not np.isfinite(predicted_harm).all():
            raise ValueError("harm predictions contain non-finite values")
        scored["predicted_harm"] = np.clip(predicted_harm, 0.0, 1.0)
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
        if harm_threshold is not None:
            affordable = affordable[
                (affordable["action_kind"] == "STOP")
                | (affordable["predicted_harm"] <= float(harm_threshold))
            ]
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
    selected_restoration_help = (
        float(restoration["helpful_probability"].mean())
        if not restoration.empty and "helpful_probability" in restoration
        else 0.0
    )
    selected_restoration_utility = (
        float(restoration[TARGET_COLUMN].mean()) if not restoration.empty else 0.0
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
        "action_rate": float((chosen_table["action_kind"] != "STOP").mean()),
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
        "selected_restoration_helpful_rate": selected_restoration_help,
        "selected_restoration_net_utility": selected_restoration_utility,
        "restoration_usefulness_demonstrated": bool(
            not restoration.empty
            and selected_restoration_utility > 0.0
            and selected_restoration_help > selected_restoration_harm
        ),
    }


def evaluate_estimator(
    table: pd.DataFrame, estimator: SafeVOIEstimator
) -> dict[str, float]:
    """Evaluate the fitted utility model under its calibration-frozen harm gate."""
    if estimator.harm_threshold is None:
        raise ValueError("VOI harm threshold has not been calibrated")
    features = table[list(PERMITTED_FEATURES)]
    return evaluate_predictions(
        table,
        estimator.predict(features),
        harm_predictions=estimator.predict_harm(features),
        harm_threshold=estimator.harm_threshold,
    )


def calibrate_harm_threshold(
    table: pd.DataFrame,
    estimator: SafeVOIEstimator,
    *,
    max_harmful_action_rate: float,
    confidence_delta: float = 0.05,
    grid_size: int = 101,
) -> HarmCalibration:
    """Choose a harm cutoff on calibration data without consulting test labels.

    The selected policy maximizes calibration utility subject to a one-sided
    Hoeffding upper bound among selected non-STOP actions, scaled to the full
    state population. STOP has structurally zero incremental harm and is always
    retained, so a feasible fail-closed policy exists even when every non-STOP
    action is rejected.
    """
    if not 0.0 < max_harmful_action_rate < 1.0:
        raise ValueError("max_harmful_action_rate must be in (0, 1)")
    if not 0.0 < confidence_delta < 1.0:
        raise ValueError("confidence_delta must be in (0, 1)")
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    if set(table["protocol_split"].unique()) != {"calibration"}:
        raise ValueError("harm threshold must be fitted on calibration rows only")
    features = table[list(PERMITTED_FEATURES)]
    utility_predictions = estimator.predict(features)
    harm_predictions = estimator.predict_harm(features)
    non_stop = table["action_kind"].to_numpy() != "STOP"
    affordable = table["affordable"].astype(bool).to_numpy()
    action_kind = table["action_kind"].astype(str).to_numpy()
    state_codes, _ = pd.factorize(
        pd.MultiIndex.from_frame(table[list(STATE_COLUMNS)]), sort=False
    )
    expected_utility = table[TARGET_COLUMN].to_numpy(dtype=np.float64)
    observed_harm = table["harmful_probability"].to_numpy(dtype=np.float64)
    stop_mask = action_kind == "STOP"
    states = int(table[list(STATE_COLUMNS)].drop_duplicates().shape[0])
    if states < 1:
        raise ValueError("calibration table has no VOI states")
    if int(stop_mask.sum()) != states or not affordable[stop_mask].all():
        raise ValueError("each calibration state needs one affordable STOP action")
    if not non_stop.any():
        raise ValueError("calibration table has no non-STOP candidate actions")
    stop_mean = float(expected_utility[stop_mask].mean())
    candidate_values = harm_predictions[non_stop]
    quantiles = np.quantile(candidate_values, np.linspace(0.0, 1.0, grid_size))
    thresholds = np.unique(np.concatenate(([-1.0], quantiles, [1.0])))
    feasible: list[tuple[float, float, float, float, dict[str, float]]] = []
    for threshold in thresholds:
        allowed = affordable & (stop_mask | (harm_predictions <= threshold))
        scores = np.where(allowed, utility_predictions, -np.inf)
        order = np.lexsort((-scores, state_codes))
        ordered_states = state_codes[order]
        first = np.concatenate(([True], ordered_states[1:] != ordered_states[:-1]))
        selected = order[first]
        if len(selected) != states or not np.isfinite(scores[selected]).all():
            raise AssertionError("harm-gated policy failed to select one action per state")
        action_rate = float(np.mean(action_kind[selected] != "STOP"))
        metrics = {
            "harmful_action_rate": float(observed_harm[selected].mean()),
            "mean_expected_utility": float(expected_utility[selected].mean()),
            "gain_over_stop": float(expected_utility[selected].mean() - stop_mean),
            "action_rate": action_rate,
        }
        selected_actions = int(round(action_rate * states))
        # STOP has structurally zero incremental harm.  Bound uncertainty only
        # among selected non-STOP actions, then scale it back to all states.
        safety_allowance = (
            action_rate
            * float(
                np.sqrt(
                    np.log(1.0 / confidence_delta) / (2.0 * selected_actions)
                )
            )
            if selected_actions
            else 0.0
        )
        upper = float(metrics["harmful_action_rate"] + safety_allowance)
        if upper <= max_harmful_action_rate:
            feasible.append(
                (
                    float(metrics["mean_expected_utility"]),
                    -upper,
                    -float(threshold),
                    float(threshold),
                    metrics,
                )
            )
    if not feasible:
        raise AssertionError("STOP-only policy should always satisfy the harm gate")
    _, upper_score, _, threshold, metrics = max(feasible, key=lambda row: row[:3])
    upper = -upper_score
    result = HarmCalibration(
        threshold=threshold,
        calibration_states=states,
        empirical_harmful_rate=float(metrics["harmful_action_rate"]),
        harmful_rate_upper_bound=upper,
        confidence_delta=confidence_delta,
        action_rate=float(metrics["action_rate"]),
        gain_over_stop=float(metrics["gain_over_stop"]),
        candidate_thresholds=len(thresholds),
    )
    estimator.harm_threshold = result.threshold
    estimator.safety_calibration = result.__dict__.copy()
    return result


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
