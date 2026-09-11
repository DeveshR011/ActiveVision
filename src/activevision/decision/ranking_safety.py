"""Source-level split calibration for a fixed harm predictor."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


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
