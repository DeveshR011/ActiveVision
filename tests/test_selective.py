from __future__ import annotations

import numpy as np
import pytest

from activevision.decision.selective import (
    fit_selective_threshold,
    risk_coverage_curve,
)


def test_risk_coverage_accepts_lowest_risk_first() -> None:
    curve = risk_coverage_curve(
        np.array([1, 0, 1, 0]),
        np.array([0.1, 0.9, 0.2, 0.8]),
    )
    assert curve.iloc[1]["coverage"] == pytest.approx(0.5)
    assert curve.iloc[1]["selective_risk"] == pytest.approx(0.0)
    assert curve.iloc[-1]["selective_risk"] == pytest.approx(0.5)


def test_risk_coverage_keeps_tied_scores_together() -> None:
    curve = risk_coverage_curve(
        np.array([1, 0, 1]),
        np.array([0.1, 0.1, 0.9]),
    )
    assert curve["accepted"].tolist() == [2, 3]


def test_selective_threshold_uses_validation_risk_bound() -> None:
    correct = np.ones(1000, dtype=np.int64)
    scores = np.linspace(0.0, 1.0, len(correct))
    threshold = fit_selective_threshold(
        correct,
        scores,
        target_risk=0.05,
        delta=0.05,
    )
    assert threshold is not None
    assert threshold.coverage > 0.5
    assert threshold.risk_upper_bound <= 0.05
    assert threshold.accept(np.array([0.0, 1.1])).tolist() == [True, False]


def test_selective_threshold_returns_none_when_bound_is_unsupported() -> None:
    result = fit_selective_threshold(
        np.zeros(20, dtype=np.int64),
        np.linspace(0.0, 1.0, 20),
        target_risk=0.01,
    )
    assert result is None


@pytest.mark.parametrize("target", [-0.1, 1.1])
def test_selective_threshold_rejects_invalid_target(target) -> None:
    with pytest.raises(ValueError, match="target_risk"):
        fit_selective_threshold(
            np.ones(5), np.arange(5), target_risk=target
        )
