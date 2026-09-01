"""V5 category-transfer ranking and cross-fitted harm uncertainty.

This module is deliberately separate from the v4 estimator so already-frozen
artifacts remain loadable. Model selection consumes development rows only;
calibration and future confirmation data are separate lifecycle stages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from activevision.decision.model import (
    HarmCalibration,
    NUMERIC_FEATURES,
    STATE_COLUMNS,
    TARGET_COLUMN,
    TARGET_ONLY_COLUMNS,
)

TRANSFER_CATEGORICAL_FEATURES = (
    "action_kind",
    "action_key",
    "hardware_profile",
    "evidence_source",
)
TRANSFER_NUMERIC_FEATURES = NUMERIC_FEATURES + (
    "probability_margin",
    "uncertainty",
    "entropy_view_interaction",
    "resolution_ratio",
    "log_incremental_cost",
    "budget_slack",
)
TRANSFER_FEATURES = TRANSFER_CATEGORICAL_FEATURES + TRANSFER_NUMERIC_FEATURES


def engineer_transfer_features(table: pd.DataFrame) -> pd.DataFrame:
    """Build label-free features that can transfer to unseen categories."""
    required = {
        *TRANSFER_CATEGORICAL_FEATURES,
        *NUMERIC_FEATURES,
        "before_prob",
        "before_confidence",
        "before_entropy",
        "view_fraction",
        "resolution",
        "incremental_cost",
        "remaining_budget_fraction",
        "cost_fraction_of_budget",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"v5 candidates are missing features {sorted(missing)}")
    leaked = set(TRANSFER_FEATURES) & TARGET_ONLY_COLUMNS
    if leaked or "category" in TRANSFER_FEATURES:
        raise AssertionError("v5 transfer features contain target or category identity")
    result = table[list(TRANSFER_CATEGORICAL_FEATURES + NUMERIC_FEATURES)].copy()
    result["probability_margin"] = (table["before_prob"].astype(float) - 0.5).abs()
    result["uncertainty"] = 1.0 - table["before_confidence"].astype(float)
    result["entropy_view_interaction"] = (
        table["before_entropy"].astype(float) * table["view_fraction"].astype(float)
    )
    result["resolution_ratio"] = table["resolution"].astype(float) / 128.0
    result["log_incremental_cost"] = np.log1p(
        table["incremental_cost"].astype(float).clip(lower=0.0)
    )
    result["budget_slack"] = (
        table["remaining_budget_fraction"].astype(float)
        - table["cost_fraction_of_budget"].astype(float)
    )
    numeric = result[list(TRANSFER_NUMERIC_FEATURES)].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("v5 engineered features contain non-finite values")
    return result[list(TRANSFER_FEATURES)]


def state_relative_utility(table: pd.DataFrame) -> np.ndarray:
    """Return each action's utility advantage over STOP in the same state."""
    required = {*STATE_COLUMNS, "action_kind", TARGET_COLUMN}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"ranking table is missing {sorted(missing)}")
    stops = table[table["action_kind"] == "STOP"]
    counts = stops.groupby(list(STATE_COLUMNS), sort=False).size()
    if len(counts) == 0 or not (counts == 1).all():
        raise ValueError("each ranking state needs exactly one STOP")
    baseline = stops.set_index(list(STATE_COLUMNS))[TARGET_COLUMN]
    state_index = pd.MultiIndex.from_frame(table[list(STATE_COLUMNS)])
    stop_utility = baseline.reindex(state_index).to_numpy(dtype=np.float64)
    if not np.isfinite(stop_utility).all():
        raise ValueError("STOP utility is missing for a ranking state")
    return table[TARGET_COLUMN].to_numpy(dtype=np.float64) - stop_utility


@dataclass(frozen=True)
class RankerConfig:
    max_leaf_nodes: int
    l2_regularization: float
    learning_rate: float = 0.06
    max_iter: int = 120


DEFAULT_RANKER_CONFIGS = (
    RankerConfig(15, 1.0),
    RankerConfig(31, 1.0),
    RankerConfig(31, 3.0),
)


def _regressor(config: RankerConfig, seed: int) -> Pipeline:
    transform = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(TRANSFER_CATEGORICAL_FEATURES),
            ),
            ("numeric", StandardScaler(), list(TRANSFER_NUMERIC_FEATURES)),
        ]
    )
    return Pipeline(
        [
            ("features", transform),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    learning_rate=config.learning_rate,
                    max_iter=config.max_iter,
                    max_leaf_nodes=config.max_leaf_nodes,
                    l2_regularization=config.l2_regularization,
                    random_state=seed,
                ),
            ),
        ]
    )


@dataclass
class CrossFittedHarmBound:
    """Group-cross-fitted ensemble with a one-sided conformal correction."""

    config: RankerConfig
    n_splits: int = 5
    alpha: float = 0.05
    models: list[Pipeline] | None = None
    correction: float | None = None
    oof_coverage: float | None = None

    def fit(
        self, features: pd.DataFrame, target: pd.Series, groups: pd.Series
    ) -> CrossFittedHarmBound:
        unique_groups = int(groups.nunique())
        splits = min(self.n_splits, unique_groups)
        if splits < 2:
            raise ValueError("cross-fitted harm bounds require at least two source groups")
        y = target.to_numpy(dtype=np.float64)
        oof = np.full(len(features), np.nan, dtype=np.float64)
        self.models = []
        for fold, (train_index, validation_index) in enumerate(
            GroupKFold(splits).split(features, y, groups)
        ):
            model = _regressor(self.config, 20260901 + fold)
            model.fit(features.iloc[train_index], y[train_index])
            oof[validation_index] = model.predict(features.iloc[validation_index])
            self.models.append(model)
        if not np.isfinite(oof).all():
            raise AssertionError("cross-fitting did not predict every development row")
        residual = np.maximum(y - np.clip(oof, 0.0, 1.0), 0.0)
        # Candidate rows from one source are dependent. Calibrate on each
        # source's worst residual so the exchangeable unit remains the source.
        group_residual = (
            pd.DataFrame({"group": groups.to_numpy(), "residual": residual})
            .groupby("group", sort=False)["residual"]
            .max()
            .to_numpy()
        )
        self.correction = float(
            np.quantile(group_residual, 1.0 - self.alpha, method="higher")
        )
        self.oof_coverage = float(np.mean(y <= np.clip(oof, 0.0, 1.0) + self.correction))
        return self

    def predict_mean(self, features: pd.DataFrame) -> np.ndarray:
        if not self.models:
            raise ValueError("harm ensemble is not fitted")
        predictions = np.stack([model.predict(features) for model in self.models])
        return np.clip(predictions.mean(axis=0), 0.0, 1.0)

    def predict_upper(self, features: pd.DataFrame) -> np.ndarray:
        if self.correction is None:
            raise ValueError("harm ensemble has no conformal correction")
        return np.clip(self.predict_mean(features) + self.correction, 0.0, 1.0)


@dataclass
class RankedVOIEstimator:
    """STOP-relative action ranker with a cross-fitted harm upper bound."""

    config: RankerConfig
    utility_model: Pipeline | None = None
    harm_bound: CrossFittedHarmBound | None = None
    harm_threshold: float | None = None

    def fit(self, table: pd.DataFrame) -> RankedVOIEstimator:
        if set(table["protocol_split"].unique()) != {"development"}:
            raise ValueError("v5 model fitting accepts development rows only")
        features = engineer_transfer_features(table)
        self.utility_model = _regressor(self.config, 20260901)
        self.utility_model.fit(features, state_relative_utility(table))
        self.harm_bound = CrossFittedHarmBound(self.config).fit(
            features, table["harmful_probability"], table["sample_id"]
        )
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        if self.utility_model is None:
            raise ValueError("v5 ranker is not fitted")
        return np.asarray(
            self.utility_model.predict(engineer_transfer_features(table)),
            dtype=np.float64,
        )

    def predict_harm(self, table: pd.DataFrame) -> np.ndarray:
        if self.harm_bound is None:
            raise ValueError("v5 harm bound is not fitted")
        return self.harm_bound.predict_upper(engineer_transfer_features(table))


def _validation_score(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    config: RankerConfig,
    *,
    max_harmful_rate: float,
    seed: int,
) -> dict[str, float]:
    features = engineer_transfer_features(training)
    utility = _regressor(config, seed).fit(features, state_relative_utility(training))
    harm = _regressor(config, seed + 1000).fit(
        features, training["harmful_probability"]
    )
    validation_features = engineer_transfer_features(validation)
    scored = validation.copy()
    scored["predicted_advantage"] = utility.predict(validation_features)
    scored["predicted_harm"] = np.clip(harm.predict(validation_features), 0.0, 1.0)
    chosen = []
    for _, frame in scored.groupby(list(STATE_COLUMNS), sort=False):
        admissible = frame[
            frame["affordable"].astype(bool)
            & (
                (frame["action_kind"] == "STOP")
                | (frame["predicted_harm"] <= max_harmful_rate)
            )
        ]
        chosen.append(admissible.loc[admissible["predicted_advantage"].idxmax()])
    selected = pd.DataFrame(chosen)
    harmful = float(selected["harmful_probability"].mean())
    stop_mean = float(
        validation.loc[validation["action_kind"] == "STOP", TARGET_COLUMN].mean()
    )
    gain = float(selected[TARGET_COLUMN].mean() - stop_mean)
    return {
        "gain_over_stop": gain,
        "harmful_action_rate": harmful,
        "constrained_score": gain - 4.0 * max(0.0, harmful - max_harmful_rate),
    }


def nested_group_model_selection(
    development: pd.DataFrame,
    *,
    configs: tuple[RankerConfig, ...] = DEFAULT_RANKER_CONFIGS,
    outer_splits: int = 3,
    inner_splits: int = 3,
    max_harmful_rate: float = 0.10,
) -> dict[str, object]:
    """Nested source-grouped selection that never reads calibration or test rows."""
    if set(development["protocol_split"].unique()) != {"development"}:
        raise ValueError("nested selection accepts development rows only")
    groups = development["sample_id"]
    if groups.nunique() < max(outer_splits, inner_splits):
        raise ValueError("not enough source groups for nested selection")
    outer_results: list[dict[str, object]] = []
    config_scores = {str(asdict(config)): [] for config in configs}
    for outer_fold, (outer_train_index, outer_validation_index) in enumerate(
        GroupKFold(outer_splits).split(development, groups=groups)
    ):
        outer_train = development.iloc[outer_train_index]
        outer_validation = development.iloc[outer_validation_index]
        inner_groups = outer_train["sample_id"]
        inner_means: list[tuple[float, RankerConfig]] = []
        for config_index, config in enumerate(configs):
            scores = []
            for inner_fold, (train_index, validation_index) in enumerate(
                GroupKFold(inner_splits).split(outer_train, groups=inner_groups)
            ):
                result = _validation_score(
                    outer_train.iloc[train_index],
                    outer_train.iloc[validation_index],
                    config,
                    max_harmful_rate=max_harmful_rate,
                    seed=20260901 + 100 * outer_fold + 10 * config_index + inner_fold,
                )
                scores.append(result["constrained_score"])
            inner_means.append((float(np.mean(scores)), config))
        _, selected_config = max(inner_means, key=lambda item: item[0])
        outer_result = _validation_score(
            outer_train,
            outer_validation,
            selected_config,
            max_harmful_rate=max_harmful_rate,
            seed=20261901 + outer_fold,
        )
        config_scores[str(asdict(selected_config))].append(
            outer_result["constrained_score"]
        )
        outer_results.append(
            {
                "fold": outer_fold,
                "selected_config": asdict(selected_config),
                **outer_result,
                "train_groups": int(outer_train["sample_id"].nunique()),
                "validation_groups": int(outer_validation["sample_id"].nunique()),
                "group_overlap": int(
                    len(set(outer_train["sample_id"]) & set(outer_validation["sample_id"]))
                ),
            }
        )
    ranked = [
        (float(np.mean(values)), config)
        for config in configs
        if (values := config_scores[str(asdict(config))])
    ]
    _, selected = max(ranked, key=lambda item: item[0])
    return {
        "status": "V5_NESTED_DEVELOPMENT_SELECTION",
        "selected_config": asdict(selected),
        "outer_results": outer_results,
        "calibration_rows_used": 0,
        "test_rows_used": 0,
    }


def calibrate_ranked_harm_threshold(
    table: pd.DataFrame,
    estimator: RankedVOIEstimator,
    *,
    max_harmful_action_rate: float,
    confidence_delta: float = 0.05,
    grid_size: int = 101,
) -> HarmCalibration:
    """Select the final safety cutoff using calibration rows only."""
    if set(table["protocol_split"].unique()) != {"calibration"}:
        raise ValueError("v5 harm calibration accepts calibration rows only")
    if not 0.0 < max_harmful_action_rate < 1.0:
        raise ValueError("max_harmful_action_rate must be in (0, 1)")
    if not 0.0 < confidence_delta < 1.0 or grid_size < 2:
        raise ValueError("invalid confidence_delta or grid_size")
    scored = table.copy()
    scored["predicted_advantage"] = estimator.predict(table)
    scored["predicted_harm_upper"] = estimator.predict_harm(table)
    non_stop = scored["action_kind"] != "STOP"
    thresholds = np.unique(
        np.concatenate(
            (
                [-1.0],
                np.quantile(
                    scored.loc[non_stop, "predicted_harm_upper"],
                    np.linspace(0.0, 1.0, grid_size),
                ),
                [1.0],
            )
        )
    )
    states = int(scored[list(STATE_COLUMNS)].drop_duplicates().shape[0])
    feasible: list[tuple[float, float, float, dict[str, float]]] = []
    for threshold in thresholds:
        selected_rows = []
        for _, frame in scored.groupby(list(STATE_COLUMNS), sort=False):
            allowed = frame[
                frame["affordable"].astype(bool)
                & (
                    (frame["action_kind"] == "STOP")
                    | (frame["predicted_harm_upper"] <= threshold)
                )
            ]
            stop = allowed[allowed["action_kind"] == "STOP"]
            if len(stop) != 1:
                raise ValueError("each calibration state needs one affordable STOP")
            selected_rows.append(
                allowed.loc[allowed["predicted_advantage"].idxmax()]
            )
        selected = pd.DataFrame(selected_rows)
        action_rate = float((selected["action_kind"] != "STOP").mean())
        selected_actions = int((selected["action_kind"] != "STOP").sum())
        empirical = float(selected["harmful_probability"].mean())
        allowance = (
            action_rate
            * float(
                np.sqrt(
                    np.log(1.0 / confidence_delta) / (2.0 * selected_actions)
                )
            )
            if selected_actions
            else 0.0
        )
        upper = empirical + allowance
        stop_mean = float(
            scored.loc[scored["action_kind"] == "STOP", TARGET_COLUMN].mean()
        )
        gain = float(selected[TARGET_COLUMN].mean() - stop_mean)
        if upper <= max_harmful_action_rate:
            feasible.append(
                (
                    gain,
                    -upper,
                    -float(threshold),
                    {
                        "threshold": float(threshold),
                        "empirical": empirical,
                        "upper": upper,
                        "action_rate": action_rate,
                        "gain": gain,
                    },
                )
            )
    if not feasible:
        raise AssertionError("STOP-only policy should always satisfy the v5 harm gate")
    result = max(feasible, key=lambda row: row[:3])[3]
    calibration = HarmCalibration(
        threshold=result["threshold"],
        calibration_states=states,
        empirical_harmful_rate=result["empirical"],
        harmful_rate_upper_bound=result["upper"],
        confidence_delta=confidence_delta,
        action_rate=result["action_rate"],
        gain_over_stop=result["gain"],
        candidate_thresholds=len(thresholds),
    )
    estimator.harm_threshold = calibration.threshold
    return calibration
