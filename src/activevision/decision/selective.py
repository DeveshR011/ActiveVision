"""Risk--coverage evaluation and validation-only selective calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


def _arrays(
    correct: np.ndarray, risk_score: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    correct = np.asarray(correct).ravel()
    risk_score = np.asarray(risk_score, dtype=np.float64).ravel()
    if correct.shape != risk_score.shape or correct.size == 0:
        raise ValueError(
            "correct and risk_score must be non-empty and have equal shape"
        )
    if not np.all(np.isin(correct, (0, 1))):
        raise ValueError("correct must contain only 0 and 1")
    if not np.all(np.isfinite(risk_score)):
        raise ValueError("risk_score contains NaN or infinity")
    return correct.astype(np.int64), risk_score


def risk_coverage_curve(
    correct: np.ndarray, risk_score: np.ndarray
) -> pd.DataFrame:
    """Return the exact empirical risk at every achievable coverage.

    Lower scores are accepted first. Tied scores are added as one block so a
    threshold never splits indistinguishable samples. The returned risk is
    descriptive; threshold selection must happen on a separate validation set.
    """
    correct, risk_score = _arrays(correct, risk_score)
    order = np.argsort(risk_score, kind="mergesort")
    sorted_scores = risk_score[order]
    sorted_errors = 1 - correct[order]
    cumulative_errors = np.cumsum(sorted_errors)
    rows: list[dict[str, float | int]] = []
    for end in range(1, len(order) + 1):
        if end < len(order) and sorted_scores[end] == sorted_scores[end - 1]:
            continue
        rows.append(
            {
                "threshold": float(sorted_scores[end - 1]),
                "coverage": end / len(order),
                "selective_risk": float(cumulative_errors[end - 1] / end),
                "accepted": end,
                "reviewed": len(order) - end,
                "errors_accepted": int(cumulative_errors[end - 1]),
                "n": len(order),
            }
        )
    return pd.DataFrame.from_records(rows)


def _hoeffding_upper(empirical_risk: float, n: int, delta: float) -> float:
    return min(1.0, empirical_risk + np.sqrt(np.log(1.0 / delta) / (2.0 * n)))


@dataclass(frozen=True)
class SelectiveThreshold:
    """Validation-fitted acceptance threshold with a finite-sample risk bound."""

    threshold: float
    target_risk: float
    empirical_risk: float
    risk_upper_bound: float
    coverage: float
    accepted: int
    calibration_n: int
    delta: float

    def accept(self, risk_score: np.ndarray) -> np.ndarray:
        values = np.asarray(risk_score, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("risk_score contains NaN or infinity")
        return values <= self.threshold

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def fit_selective_threshold(
    correct: np.ndarray,
    risk_score: np.ndarray,
    *,
    target_risk: float,
    delta: float = 0.05,
) -> SelectiveThreshold | None:
    """Choose maximum validation coverage whose Hoeffding bound meets target.

    This is a conservative distribution-free calibration bound, not an exact
    conformal guarantee. Returning ``None`` is intentional when the requested
    risk cannot be supported by the supplied validation sample.
    """
    if not 0.0 <= target_risk <= 1.0:
        raise ValueError(f"target_risk must lie in [0, 1], got {target_risk}")
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must lie in (0, 1), got {delta}")
    correct, risk_score = _arrays(correct, risk_score)
    curve = risk_coverage_curve(correct, risk_score)
    curve["risk_upper_bound"] = [
        _hoeffding_upper(float(risk), int(n), delta)
        for risk, n in zip(curve["selective_risk"], curve["accepted"])
    ]
    eligible = curve[curve["risk_upper_bound"] <= target_risk]
    if eligible.empty:
        return None
    row = eligible.iloc[-1]
    return SelectiveThreshold(
        threshold=float(row["threshold"]),
        target_risk=float(target_risk),
        empirical_risk=float(row["selective_risk"]),
        risk_upper_bound=float(row["risk_upper_bound"]),
        coverage=float(row["coverage"]),
        accepted=int(row["accepted"]),
        calibration_n=len(correct),
        delta=float(delta),
    )
