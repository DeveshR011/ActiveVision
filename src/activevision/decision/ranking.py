"""V5 regression/pairwise ranking with independent source harm calibration.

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
from activevision.decision.pairwise import PairwiseRanker, stop_relative_scores
from activevision.decision.ranking_safety import SplitHarmBound, source_risk_bound, validate_harm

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
    objective: str = "regression"

    def __post_init__(self):
        if self.objective not in ("regression", "pairwise"):
            raise ValueError("unsupported ranking objective")


DEFAULT_RANKER_CONFIGS = (
    RankerConfig(15, 1.0),
    RankerConfig(31, 1.0),
    RankerConfig(31, 3.0),
    RankerConfig(15, 1.0, objective="pairwise"),
)


def model_contract():
    return {
        "revision": 3,
        "objectives": ["stop_relative_squared_error", "within_state_pairwise_logistic"],
        "harm_control": "fixed_predictor_source_split_conformal",
        "risk_control": "source_mean_fixed_grid_hoeffding_union_bound",
        "nested_selection": "development_only_grouped_by_source",
        "final_selection": "separate_full_development_group_search",
        "categorical_features": list(TRANSFER_CATEGORICAL_FEATURES),
        "numeric_features": list(TRANSFER_NUMERIC_FEATURES),
        "candidate_configs": [asdict(value) for value in DEFAULT_RANKER_CONFIGS],
        "stop_score": 0.0,
        "positive_advantage_required": True,
        "harm_alpha": 0.05,
        "risk_delta": 0.05,
        "threshold_grid_size": 101,
        "calibration_source_split_seed": 20260911,
    }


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
                    early_stopping=False,
                ),
            ),
        ]
    )


@dataclass
class CrossFittedHarmBound:
    """Legacy heuristic retained for deserialization; not used for new fits.

    This heuristic does not establish conformal coverage.
    """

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
    """Regression baseline or pairwise experiment with independent harm calibration."""

    config: RankerConfig
    utility_model: Pipeline | PairwiseRanker | None = None
    harm_bound: SplitHarmBound | None = None
    harm_threshold: float | None = None
    safety_calibration: dict | None = None

    def fit(self, table: pd.DataFrame) -> RankedVOIEstimator:
        if set(table["protocol_split"].unique()) != {"development"}:
            raise ValueError("v5 model fitting accepts development rows only")
        features = engineer_transfer_features(table)
        state_relative_utility(table)
        self.utility_model = fit_utility(table, self.config, 20260901)
        predictor = _regressor(self.config, 20260902).fit(
            features, validate_harm(table["harmful_probability"])
        )
        self.harm_bound = SplitHarmBound(predictor, frozenset(table["sample_id"]))
        self.harm_threshold = None
        self.safety_calibration = None
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        if self.utility_model is None:
            raise ValueError("v5 ranker is not fitted")
        scores = np.asarray(
            self.utility_model.predict(engineer_transfer_features(table)),
            dtype=np.float64,
        )
        if self.config.objective == "pairwise":
            return stop_relative_scores(table, scores)
        scores[table["action_kind"].to_numpy() == "STOP"] = 0.0
        return scores

    def predict_harm(self, table: pd.DataFrame) -> np.ndarray:
        if self.harm_bound is None:
            raise ValueError("v5 harm bound is not fitted")
        return self.harm_bound.predict_upper(engineer_transfer_features(table))


def fit_utility(table, config, seed):
    features = engineer_transfer_features(table)
    pipeline = _regressor(config, seed)
    if config.objective == "pairwise":
        return PairwiseRanker(pipeline.named_steps["features"]).fit(features, table)
    return pipeline.fit(features, state_relative_utility(table))


def choose_actions(table, predictions, harm, threshold):
    """One deterministic policy: STOP=0, strictly positive actions only."""
    from activevision.decision.readiness_v5 import validate_candidates
    validate_candidates(table)
    frame = table.reset_index(drop=True).copy()
    scores = np.asarray(predictions, dtype=float).copy()
    harm = np.asarray(harm, dtype=float)
    if scores.shape != (len(frame),) or harm.shape != scores.shape:
        raise ValueError("prediction shape mismatch")
    if not np.isfinite(scores).all() or not np.isfinite(harm).all():
        raise ValueError("non-finite policy predictions")
    scores[frame.action_kind == "STOP"] = 0.0
    frame["_score"] = scores
    frame["_harm"] = harm
    chosen = []
    for _, state in frame.groupby(list(STATE_COLUMNS), sort=False):
        stop = state[state.action_kind == "STOP"]
        if len(stop) != 1 or not bool(stop.iloc[0].affordable):
            raise ValueError("each state needs one affordable STOP")
        allowed = state[
            state.affordable.astype(bool) & (state.action_kind != "STOP")
            & (state._score > 0) & (state._harm <= threshold)
        ]
        chosen.append(stop.iloc[0] if allowed.empty else allowed.sort_values(
            ["_score", "incremental_cost", "action_key"], ascending=[False, True, True]
        ).iloc[0])
    return pd.DataFrame(chosen)


def _validation_score(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    config: RankerConfig,
    *,
    max_harmful_rate: float,
    seed: int,
) -> dict[str, float]:
    features = engineer_transfer_features(training)
    utility = fit_utility(training, config, seed)
    harm = _regressor(config, seed + 1000).fit(
        features, training["harmful_probability"]
    )
    validation_features = engineer_transfer_features(validation)
    scored = validation.copy()
    scored["predicted_advantage"] = utility.predict(validation_features)
    if config.objective == "pairwise":
        scored["predicted_advantage"] = stop_relative_scores(
            validation, scored["predicted_advantage"].to_numpy()
        )
    scored["predicted_harm"] = np.clip(harm.predict(validation_features), 0.0, 1.0)
    selected = choose_actions(scored, scored.predicted_advantage, scored.predicted_harm, max_harmful_rate)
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
    if not configs or min(outer_splits, inner_splits) < 2:
        raise ValueError("configs and at least two folds are required")
    if (groups.nunique() < outer_splits or
        groups.nunique() - int(np.ceil(groups.nunique() / outer_splits)) < inner_splits):
        raise ValueError("not enough source groups for nested selection")
    for train_index, _ in GroupKFold(outer_splits).split(development, groups=groups):
        if groups.iloc[train_index].nunique() < inner_splits:
            raise ValueError("an outer training fold has insufficient source groups for inner folds")
    outer_results: list[dict[str, object]] = []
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
    # Outer folds estimate the selection procedure; never use them to choose config.
    final_scores = []
    for config in configs:
        scores = []
        for fold, (train_index, validation_index) in enumerate(
            GroupKFold(inner_splits).split(development, groups=groups)
        ):
            result = _validation_score(
                development.iloc[train_index], development.iloc[validation_index],
                config, max_harmful_rate=max_harmful_rate, seed=20262901 + fold,
            )
            scores.append(result["constrained_score"])
        final_scores.append((float(np.mean(scores)), config))
    _, selected = max(final_scores, key=lambda item: item[0])
    return {
        "status": "V5_NESTED_DEVELOPMENT_SELECTION",
        "selected_config": asdict(selected),
        "outer_results": outer_results,
        "final_search": [{"config": asdict(c), "mean_score": s} for s, c in final_scores],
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
    """Independent group conformal calibration, then simultaneous risk selection.

    Risk is the mean within-source harm, averaged equally across source images.
    The fixed threshold grid permits a union bound over all searched policies.
    Coverage assumes exchangeable source groups, not arbitrary external shift.
    """
    if set(table["protocol_split"].unique()) != {"calibration"}:
        raise ValueError("v5 harm calibration accepts calibration rows only")
    if not 0 < max_harmful_action_rate < 1:
        raise ValueError("max_harmful_action_rate must be in (0, 1)")
    if not 0 < confidence_delta < 1 or grid_size < 2:
        raise ValueError("invalid confidence_delta or grid_size")
    if table.sample_id.isna().any():
        raise ValueError("missing source IDs")
    sources = sorted(table.sample_id.unique())
    if len(sources) < 4:
        raise ValueError("safety calibration requires at least four source groups")
    if estimator.harm_bound is None:
        raise ValueError("fit the harm predictor before calibration")
    if set(sources) & estimator.harm_bound.training_groups:
        raise ValueError("calibration sources overlap training")
    validate_harm(table.harmful_probability)
    stops = table.action_kind == "STOP"
    if (table.loc[stops, "harmful_probability"] != 0).any():
        raise ValueError("STOP must have structurally zero harm")
    # Membership is deterministic and independent of labels/outcomes.
    shuffled = np.random.default_rng(20260911).permutation(sources)
    bound_groups = frozenset(shuffled[:len(sources) // 2])
    bound_data = table[table.sample_id.isin(bound_groups)]
    risk_data = table[~table.sample_id.isin(bound_groups)]
    estimator.harm_bound.calibrate(
        engineer_transfer_features(bound_data),
        bound_data.harmful_probability,
        bound_data.sample_id,
    )
    predictions = estimator.predict(risk_data)
    harm = estimator.predict_harm(risk_data)
    thresholds = np.concatenate(([-1.0], np.linspace(0, 1, grid_size)))
    feasible = []
    baseline = risk_data[risk_data.action_kind == "STOP"].groupby("sample_id")[TARGET_COLUMN].mean()
    for threshold in thresholds:
        selected = choose_actions(risk_data, predictions, harm, threshold)
        empirical, upper = source_risk_bound(
            selected, delta=confidence_delta, threshold_count=len(thresholds),
            stop_only=bool(threshold == -1.0),
        )
        utility = selected.groupby("sample_id")[TARGET_COLUMN].mean()
        gain = float((utility - baseline).mean())
        action_rate = float(
            selected.assign(acted=selected.action_kind != "STOP")
            .groupby("sample_id").acted.mean().mean()
        )
        if upper <= max_harmful_action_rate:
            feasible.append((gain, -upper, -float(threshold), empirical, action_rate))
    gain, negative_upper, negative_threshold, empirical, action_rate = max(feasible)
    result = HarmCalibration(
        threshold=-negative_threshold,
        calibration_states=len(risk_data[list(STATE_COLUMNS)].drop_duplicates()),
        empirical_harmful_rate=empirical,
        harmful_rate_upper_bound=-negative_upper,
        confidence_delta=confidence_delta,
        action_rate=action_rate,
        gain_over_stop=gain,
        candidate_thresholds=len(thresholds),
    )
    estimator.harm_threshold = result.threshold
    estimator.safety_calibration = {
        **asdict(result),
        "risk_unit": "source_image_mean",
        "bound_method": "hoeffding_fixed_grid_union_bound",
        "conformal_sources": sorted(bound_groups),
        "risk_sources": sorted(set(risk_data.sample_id)),
        "conformal_alpha": estimator.harm_bound.alpha,
        "conformal_correction": estimator.harm_bound.correction,
    }
    return result
