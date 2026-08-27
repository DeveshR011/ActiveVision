"""Post-hoc decision calibration, fitted on the validation split.

Spec section 6.2. Every experiment in this project converts a probability into
a class with a threshold, and until now that threshold was the literal constant
``0.5`` at eight separate call sites. On a well calibrated model that is
harmless. This model is not well calibrated: measured ECE runs 0.27-0.46, and
``tile`` at severity 4 returns **AUROC 0.661** alongside **accuracy exactly
0.500** and **macro-F1 0.3333** on all five seeds with zero variance -- the
signature of a predictor that assigns one class to everything.

The consequence was a silent measurement failure. The oracle scores each
candidate view by thresholded accuracy, so for those five cells it reported
0.0 pp of headroom: no view could beat any other when every view produced the
same label. Those were the only five of sixty cells to fail the GO threshold.
The information was there; the decision rule threw it away.

Two knobs, both fitted on data the model never trained on:

    temperature   rescales the logits, fixing ECE. Strictly monotone, so it
                  cannot change AUROC -- only what the threshold means.
    threshold     chosen to maximise macro-F1, the project's balance-robust
                  metric.

:data:`IDENTITY` reproduces the previous behaviour exactly, and is the default
everywhere, so the change is opt-in per call site and old results stay
reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Probabilities are clipped this far from 0 and 1 before the logit transform.
# Without it a confident-and-wrong sample produces an infinite logit and the
# NLL search degenerates -- which is precisely the regime an overconfident
# model (ECE 0.46) puts us in.
_EPS = 1e-6

# Bounds for the temperature search. Above 1 flattens an overconfident model,
# below 1 sharpens an underconfident one; both directions must stay reachable.
# The upper bound was 20.0 and ten of sixty measured cells saturated against it,
# meaning the optimum was never reached -- this model is overconfident enough
# that severity-4 splits want temperatures well past that.
_MIN_TEMPERATURE = 0.02
_MAX_TEMPERATURE = 200.0


def _logit(prob: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(prob, dtype=np.float64), _EPS, 1.0 - _EPS)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for extreme logits in either direction."""
    z = np.asarray(z, dtype=np.float64)
    result = np.empty_like(z)
    positive = z >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    result[~positive] = exp_z / (1.0 + exp_z)
    return result


def _check_inputs(label: np.ndarray, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate held-out labels and probabilities before fitting provenance."""
    raw_label = np.asarray(label)
    prob = np.asarray(prob, dtype=np.float64)
    if prob.shape != raw_label.shape:
        raise ValueError(
            f"shape mismatch: prob {prob.shape} vs label {raw_label.shape}"
        )
    try:
        labels_finite = np.isfinite(raw_label)
    except TypeError as error:
        raise ValueError("label must be numeric") from error
    if not np.all(labels_finite):
        raise ValueError("label contains NaN or infinity")
    if not np.all(np.isin(raw_label, (0, 1))):
        raise ValueError("label must contain only 0 and 1")
    if not np.all(np.isfinite(prob)):
        raise ValueError("prob contains NaN or infinity")
    if np.any((prob < 0.0) | (prob > 1.0)):
        raise ValueError("prob must lie in [0, 1]")
    return raw_label.astype(np.int64, copy=False), prob


@dataclass(frozen=True)
class Calibration:
    """A fitted decision rule: a temperature and a threshold.

    Frozen because it is provenance. A calibration that could be mutated after
    being stored in a checkpoint would let two stages disagree about what
    "correct" means while both claiming the same fit.
    """

    temperature: float = 1.0
    threshold: float = 0.5

    def __post_init__(self) -> None:
        if not np.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError(f"threshold must lie in (0, 1), got {self.threshold}")

    @property
    def is_identity(self) -> bool:
        """Whether this rule is indistinguishable from a bare ``>= 0.5``."""
        return self.temperature == 1.0 and self.threshold == 0.5

    def apply(self, prob: np.ndarray) -> np.ndarray:
        """Temperature-scaled probabilities.

        Monotone in ``prob``, so any ranking metric -- AUROC above all -- is
        unchanged by construction.
        """
        prob = np.asarray(prob, dtype=np.float64)
        if not np.all(np.isfinite(prob)):
            raise ValueError("prob contains NaN or infinity")
        if np.any((prob < 0.0) | (prob > 1.0)):
            raise ValueError("prob must lie in [0, 1]")
        if self.temperature == 1.0:
            return prob
        return _sigmoid(_logit(prob) / self.temperature)

    def predict(self, prob: np.ndarray) -> np.ndarray:
        """Binary labels under the fitted rule.

        Thresholds the *calibrated* probability, which is what makes the
        temperature and the threshold a single decision rule rather than two
        independent corrections.
        """
        return (self.apply(prob) >= self.threshold).astype(np.int64)

    def to_dict(self) -> dict[str, float]:
        return {
            "temperature": float(self.temperature),
            "threshold": float(self.threshold),
        }

    @classmethod
    def from_dict(cls, data: dict[str, float] | None) -> "Calibration":
        """Rebuild from a checkpoint payload, tolerating absence.

        Returns :data:`IDENTITY` for ``None`` so a checkpoint written before
        calibration existed still loads, rather than forcing a retrain.
        """
        if not data:
            return IDENTITY
        return cls(
            temperature=float(data["temperature"]), threshold=float(data["threshold"])
        )


IDENTITY = Calibration(temperature=1.0, threshold=0.5)


def _negative_log_likelihood(
    logits: np.ndarray, label: np.ndarray, temperature: float
) -> float:
    prob = np.clip(_sigmoid(logits / temperature), _EPS, 1.0 - _EPS)
    return float(-np.mean(label * np.log(prob) + (1 - label) * np.log(1.0 - prob)))


def fit_temperature(label: np.ndarray, prob: np.ndarray) -> float:
    """Fit a scalar temperature by minimising NLL on held-out data.

    Uses a golden-section search over a bounded interval rather than gradient
    descent: it is one scalar on at most a few hundred validation points, and a
    bracketed search cannot diverge on the degenerate inputs this model
    produces (a split where every probability sits at one extreme).
    """
    label, prob = _check_inputs(label, prob)
    label = label.astype(np.float64, copy=False)
    logits = _logit(prob)
    if label.size == 0 or len(np.unique(label)) < 2:
        # A single-class split carries no calibration information; pretending
        # otherwise would fit an arbitrary temperature to noise.
        return 1.0

    golden = (np.sqrt(5.0) - 1.0) / 2.0
    low, high = _MIN_TEMPERATURE, _MAX_TEMPERATURE
    c = high - golden * (high - low)
    d = low + golden * (high - low)
    for _ in range(80):
        if _negative_log_likelihood(logits, label, c) < _negative_log_likelihood(
            logits, label, d
        ):
            high = d
        else:
            low = c
        c = high - golden * (high - low)
        d = low + golden * (high - low)
        if abs(high - low) < 1e-6:
            break
    return float((low + high) / 2.0)


def _macro_f1(label: np.ndarray, predicted: np.ndarray) -> float:
    scores = []
    for positive in (0, 1):
        true_positive = float(np.sum((predicted == positive) & (label == positive)))
        false_positive = float(np.sum((predicted == positive) & (label != positive)))
        false_negative = float(np.sum((predicted != positive) & (label == positive)))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(1.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def fit_threshold(label: np.ndarray, prob: np.ndarray) -> float:
    """Choose the threshold maximising macro-F1 on held-out data.

    Candidates are the midpoints between adjacent observed probabilities, which
    is the complete set of thresholds that produce distinct predictions -- a
    fixed grid would miss the separating threshold on a clustered distribution,
    which is exactly what an overconfident model produces.

    Ties break toward 0.5, so on data that carries no preference the rule
    degrades to the previous behaviour instead of drifting somewhere arbitrary.

    The fitted threshold is only accepted when it beats the 0.5 rule on
    validation by more than the standard error of a proportion at that sample
    size, ``0.5 / sqrt(n)``. Selecting the maximum over ~n candidate cut points
    overfits a small split badly, and this was measured rather than
    anticipated: across four categories the change in test accuracy tracked
    validation size monotonically -- ``screw`` (n=50) +0.046, ``zipper``
    (n=46) +0.071, ``tile`` (n=34) +0.042, and ``toothbrush`` (n=12)
    **-0.050**, with toothbrush supplying five of the ten cells calibration
    made worse. The margin scales itself, so no arbitrary minimum split size is
    needed: at n=12 it demands a 0.144 gain, at n=50 only 0.071.
    """
    label, prob = _check_inputs(label, prob)
    if prob.size == 0 or len(np.unique(label)) < 2:
        return 0.5

    unique = np.unique(prob)
    candidates = np.concatenate(
        [[0.5], (unique[:-1] + unique[1:]) / 2.0 if unique.size > 1 else []]
    )
    candidates = candidates[(candidates > 0.0) & (candidates < 1.0)]
    if candidates.size == 0:
        return 0.5

    baseline_score = _macro_f1(label, (prob >= 0.5).astype(np.int64))
    best_threshold, best_score = 0.5, baseline_score
    for threshold in candidates:
        score = _macro_f1(label, (prob >= threshold).astype(np.int64))
        # Strict improvement only, and 0.5 is the incumbent, so a tie leaves it
        # standing.
        if score > best_score + 1e-12:
            best_threshold, best_score = float(threshold), score

    # Reject a move that is within noise for this sample size.
    margin = 0.5 / np.sqrt(len(label))
    if best_score - baseline_score <= margin:
        return 0.5
    return best_threshold


def fit_calibration(label: np.ndarray, prob: np.ndarray) -> Calibration:
    """Fit temperature then threshold on a validation split.

    Order matters: the threshold is chosen on the *calibrated* probabilities,
    so the two form one decision rule. Fitting the threshold first and then
    rescaling would move the probabilities out from under it.

    Args:
        label: Ground-truth 0/1 labels from the **validation** split. Passing
            test labels here would leak.
        prob: Predicted probability of the positive class.

    Note:
        Argument order is ``(label, prob)`` to match ``evaluate(y_true,
        y_prob)`` and every other scorer in the project. Both arguments are
        float arrays of the same shape, so a reversed call would not raise --
        it would silently fit a temperature to nonsense. Matching the house
        convention is the only thing preventing that.

    Returns:
        A fitted :class:`Calibration`, or :data:`IDENTITY` when the split
        carries no usable signal (empty, or single-class).
    """
    label, prob = _check_inputs(label, prob)
    if prob.size == 0 or len(np.unique(label)) < 2:
        return IDENTITY

    temperature = fit_temperature(label, prob)
    calibrated = Calibration(temperature=temperature, threshold=0.5).apply(prob)
    return Calibration(
        temperature=temperature, threshold=fit_threshold(label, calibrated)
    )
