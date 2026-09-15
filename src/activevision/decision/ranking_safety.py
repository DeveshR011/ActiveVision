"""Source-level split calibration for a fixed harm predictor."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


def calibration_design(*, max_risk=0.1):
    requirement = calibration_feasibility(0, max_risk=max_risk)
    return {"schema_version": 1, "method": "hoeffding_fixed_grid_union_bound",
            "allocation": "seeded_source_split_half_conformal_half_risk",
            "split_seed": 20260911, "max_risk": max_risk, "confidence_delta": 0.05,
            "threshold_count": 102, "minimum_risk_sources": requirement["minimum_risk_sources"],
            "minimum_calibration_sources": requirement["balanced_calibration_sources"],
            "confirmation_reuse_permitted": False, "legacy_test_reuse_permitted": False,
            "additional_sources": "independent_source_images_not_seed_or_severity_copies"}


def calibration_feasibility(source_count, *, max_risk=0.1, delta=0.05, threshold_count=102):
    """Necessary (not sufficient) source count for the current 50/50 calibration."""
    if (not isinstance(source_count, int) or source_count < 0 or
            not 0 < max_risk < 1 or not 0 < delta < 1 or
            not isinstance(threshold_count, int) or threshold_count < 1):
        raise ValueError("invalid calibration feasibility inputs")
    risk_sources = source_count - source_count // 2
    required = math.ceil(math.log(threshold_count / delta) / (2 * max_risk ** 2))
    floor = math.sqrt(math.log(threshold_count / delta) / (2 * risk_sources)) if risk_sources else None
    return {"status": "FEASIBLE_NOT_CERTIFIED" if risk_sources >= required else "INSUFFICIENT_SOURCES",
            "non_stop_feasible": risk_sources >= required,
            "calibration_sources": source_count, "risk_sources": risk_sources,
            "minimum_risk_sources": required,
            "minimum_calibration_sources": 2 * required - 1,
            "balanced_calibration_sources": 2 * required,
            "zero_empirical_harm_bound_floor": floor,
            "max_risk": max_risk, "confidence_delta": delta, "threshold_count": threshold_count,
            "interpretation": "necessary_only; positive empirical harm requires more sources"}


def validate_harm(target):
    values = np.asarray(target, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("harm targets must be finite probabilities")
    return values


@dataclass
class SplitHarmBound:
    predictor: object
    training_groups: frozenset
    alpha: float = 0.05
    correction: float | None = None
    calibration_groups: frozenset = frozenset()

    def calibrate(self, features, target, groups):
        if self.correction is not None:
            raise ValueError("harm bound is already calibrated; refit for a new calibration")
        if not 0 < self.alpha < 1 or groups.isna().any():
            raise ValueError("invalid alpha or source groups")
        sources = frozenset(groups)
        if not sources or sources & self.training_groups:
            raise ValueError("harm calibration sources must be disjoint from training")
        residuals = np.maximum(validate_harm(target) - self.predict_mean(features), 0)
        maxima = pd.DataFrame({"source": np.asarray(groups), "r": residuals}).groupby(
            "source"
        ).r.max().to_numpy()
        rank = math.ceil((len(maxima) + 1) * (1 - self.alpha))
        # Harm is bounded by one; insufficient calibration resolves to a vacuous bound.
        self.correction = (
            float(np.sort(maxima)[rank - 1]) if rank <= len(maxima) else 1.0
        )
        self.calibration_groups = sources
        return self

    def predict_mean(self, features):
        result = np.asarray(self.predictor.predict(features), dtype=float)
        if result.shape != (len(features),) or not np.isfinite(result).all():
            raise ValueError("invalid harm predictions")
        return np.clip(result, 0, 1)

    def predict_upper(self, features):
        if self.correction is None:
            raise ValueError("harm bound requires independent calibration")
        return np.clip(self.predict_mean(features) + self.correction, 0, 1)


def source_risk_bound(selected, *, delta, threshold_count, stop_only=False):
    """Simultaneous Hoeffding bounds for a fixed grid, equally weighted sources."""
    validate_harm(selected.harmful_probability)
    means = selected.groupby("sample_id").harmful_probability.mean()
    if means.empty or not 0 < delta < 1 or threshold_count < 1:
        raise ValueError("invalid source risk inputs")
    empirical = float(means.mean())
    if stop_only:
        if empirical != 0:
            raise ValueError("STOP must have structurally zero harm")
        return empirical, 0.0
    upper = empirical + math.sqrt(math.log(threshold_count / delta) / (2 * len(means)))
    return empirical, min(1.0, upper)
