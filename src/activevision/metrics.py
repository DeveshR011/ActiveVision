"""Classification metrics, implemented directly and asserted against
hand-computed values in the tests rather than cross-checked against another
library.

Expected Calibration Error in particular is easy to get subtly wrong and never
crashes when it is, so its binning convention is stated explicitly: ``n_bins``
equal-width bins over ``[0, 1]``, membership by ``(lo, hi]`` with the first bin
also closed on the left, and empty bins contributing zero weight.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from activevision.calibration import Calibration


def _check_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    if a.shape != b.shape:
        raise ValueError(f"length mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise ValueError("empty input")
    return a, b


def _check_finite(name: str, values: np.ndarray) -> None:
    """Reject non-finite numeric inputs before they become plausible metrics."""
    try:
        finite = np.isfinite(values)
    except TypeError as error:
        raise ValueError(f"{name} must be numeric") from error
    if not np.all(finite):
        raise ValueError(f"{name} contains NaN or infinity")


def _check_binary(name: str, values: np.ndarray) -> None:
    _check_finite(name, values)
    if not np.all(np.isin(values, (0, 1))):
        unique = np.unique(values)
        raise ValueError(f"{name} must contain only 0 and 1, got {unique.tolist()}")


def _check_unit_interval(name: str, values: np.ndarray) -> None:
    _check_finite(name, values)
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError(f"{name} must lie in [0, 1]")


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of exactly correct predictions."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return float((y_true == y_pred).mean())


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, *, n_classes: int = 2) -> float:
    """Unweighted mean of per-class F1.

    A class that is never predicted and never present contributes 0.0 rather
    than NaN, so the mean stays finite.
    """
    y_true, y_pred = _check_pair(y_true, y_pred)
    scores: list[float] = []
    for cls in range(n_classes):
        true_positive = float(((y_pred == cls) & (y_true == cls)).sum())
        false_positive = float(((y_pred == cls) & (y_true != cls)).sum())
        false_negative = float(((y_pred != cls) & (y_true == cls)).sum())
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the ROC curve, via the rank-sum (Mann-Whitney U) identity.

    Returns ``nan`` when only one class is present, which is undefined rather
    than zero -- callers must not silently average it away.
    """
    y_true, y_score = _check_pair(y_true, y_score)
    _check_binary("y_true", y_true)
    _check_finite("y_score", y_score)
    n_positive = int((y_true == 1).sum())
    n_negative = int((y_true == 0).sum())
    if n_positive == 0 or n_negative == 0:
        return float("nan")

    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)

    # Average ranks within tied score groups so ties count as half-wins.
    sorted_scores = y_score[order]
    start = 0
    for end in range(1, len(sorted_scores) + 1):
        if end == len(sorted_scores) or sorted_scores[end] != sorted_scores[start]:
            if end - start > 1:
                ranks[order[start:end]] = ranks[order[start:end]].mean()
            start = end

    rank_sum = ranks[y_true == 1].sum()
    return float(
        (rank_sum - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)
    )


def expected_calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_conf: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Weighted mean gap between per-bin accuracy and per-bin mean confidence."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    _, y_conf = _check_pair(y_true, y_conf)
    _check_binary("y_true", y_true)
    _check_binary("y_pred", y_pred)
    _check_unit_interval("y_conf", y_conf)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    correct = (y_true == y_pred).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for index in range(n_bins):
        low, high = edges[index], edges[index + 1]
        if index == 0:
            in_bin = (y_conf >= low) & (y_conf <= high)
        else:
            in_bin = (y_conf > low) & (y_conf <= high)
        count = int(in_bin.sum())
        if count == 0:
            continue
        gap = abs(correct[in_bin].mean() - y_conf[in_bin].mean())
        total += (count / len(y_conf)) * gap
    return float(total)


@dataclass(frozen=True)
class ClassificationReport:
    """Every headline number for one evaluation, in one object."""

    accuracy: float
    macro_f1: float
    auroc: float
    ece: float
    n: int

    def as_dict(self) -> dict[str, float]:
        """Return a plain dict, suitable for JSON or a pandas row."""
        return asdict(self)


def evaluate(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
    calibration: Calibration | None = None,
) -> ClassificationReport:
    """Score binary predictions given P(label = 1).

    Args:
        y_true: Integer labels in ``{0, 1}``.
        y_prob: Probability that the label is 1, uncalibrated.
        n_bins: Bin count for ECE.
        calibration: Decision rule fitted on the validation split. Defaults to
            the bare ``>= 0.5`` this function has always used, so results
            recorded before calibration existed stay reproducible.

    Note:
        AUROC is computed on the **raw** probabilities. Temperature scaling is
        monotone and so cannot change it; computing it on calibrated values
        would merely invite the reader to think it had.
    """
    from activevision.calibration import IDENTITY

    y_true, y_prob = _check_pair(y_true, y_prob)
    _check_binary("y_true", y_true)
    _check_unit_interval("y_prob", y_prob)
    rule = calibration or IDENTITY
    calibrated = rule.apply(y_prob)
    y_pred = rule.predict(y_prob)
    y_conf = np.maximum(calibrated, 1.0 - calibrated)
    return ClassificationReport(
        accuracy=accuracy(y_true, y_pred),
        macro_f1=macro_f1(y_true, y_pred),
        auroc=auroc(y_true, y_prob),
        ece=expected_calibration_error(y_true, y_pred, y_conf, n_bins=n_bins),
        n=int(len(y_true)),
    )
