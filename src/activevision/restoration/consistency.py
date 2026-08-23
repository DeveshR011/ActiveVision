"""Restoration consistency -- the reliability signal (spec section 3).

This is the project's actual contribution, so it is a pure function over
probabilities with no model dependency, and every branch is asserted against
hand-computed numbers.

The idea: instead of trusting a single generative restoration, run the
distilled diffusion step at several seeds, classify each candidate, and measure
whether they agree. Low agreement means the generative model is *inventing*
detail rather than recovering it, so the case is flagged for human review
instead of reporting a confident wrong answer.

The original (unrestored) prediction participates in the vote. Spec section 3's
worked example shows 1 original plus 3 candidates giving "3/4 agreement", so
excluding the original would silently change the denominator and every reported
agreement rate with it.

Two disagreement measures are returned, because they fail differently:

``agreement``
    Fraction of votes matching the majority label. Interpretable, and what the
    spec describes -- but blind to votes that all fall the same side of the
    threshold while disagreeing wildly about how far. Four votes of 0.55, 0.60,
    0.85 and 0.99 are unanimous and are not agreement in any useful sense.
    (A 0.51/0.49 split is *not* an example: those vote differently, so
    agreement does catch it.)

``prob_std``
    Standard deviation of the raw probabilities. Catches exactly that case.
    Correlating both against error rate is experiment 4 in spec section 7.

``unreliability``
    A continuous score combining the two, in ``[0, 1]``. The binary flag it
    replaces reported **precision 0.696 at recall 0.207** -- flagged cases were
    1.8x more likely to be wrong, so the signal is real, but 79% of errors were
    never flagged and the claim was recorded as NOT ESTABLISHED. A single
    operating point cannot be moved after the fact; a score can, and lets the
    experiment report a precision-recall curve instead of one arbitrary
    threshold. The flag is retained as one point on that curve so the earlier
    result stays comparable rather than being quietly replaced.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from activevision.calibration import IDENTITY, Calibration


@dataclass(frozen=True)
class ConsistencyResult:
    """Agreement across an original prediction and its restored candidates."""

    probs: np.ndarray
    labels: np.ndarray
    majority_label: int
    agreement: float
    prob_std: float
    prob_range: float
    unreliability: float
    flagged: bool
    n_votes: int

    def as_dict(self) -> dict[str, float | int | bool]:
        """Flat record, suitable for a results table."""
        return {
            "majority_label": int(self.majority_label),
            "agreement": float(self.agreement),
            "prob_std": float(self.prob_std),
            "prob_range": float(self.prob_range),
            "unreliability": float(self.unreliability),
            "flagged": bool(self.flagged),
            "n_votes": int(self.n_votes),
        }


# A binary vote can disagree at most half the time (agreement is in [0.5, 1]),
# and the standard deviation of values in [0, 1] is at most 0.5. Both are
# therefore divided by 0.5 to reach a common [0, 1] scale.
_MAX_DISAGREEMENT = 0.5
_MAX_PROB_STD = 0.5


def unreliability_score(agreement: float, prob_std: float) -> float:
    """Combine vote disagreement and probability spread into one score.

    The two components are weighted equally and deliberately not fitted. The
    measured correlations against error differ in strength -- agreement -0.288,
    prob_std +0.189 -- so weighting by them would score better, but those
    numbers come from the evaluation set and tuning on it would make the
    reported precision-recall curve a fit rather than a measurement. Both
    components are returned separately so a reader can see which carries the
    signal.

    Args:
        agreement: Majority fraction, in ``[0.5, 1]``.
        prob_std: Standard deviation of the votes, in ``[0, 0.5]``.

    Returns:
        Unreliability in ``[0, 1]``. Higher means less trustworthy: 0 is total
        agreement with no spread, 1 an even split at maximum spread.
    """
    disagreement = min(1.0, max(0.0, 1.0 - float(agreement)) / _MAX_DISAGREEMENT)
    spread = min(1.0, max(0.0, float(prob_std)) / _MAX_PROB_STD)
    return float(0.5 * disagreement + 0.5 * spread)


def precision_recall_curve(
    score: np.ndarray, error: np.ndarray
) -> list[dict[str, float]]:
    """Precision and recall for flagging at every distinct score threshold.

    Args:
        score: Unreliability per observation; higher means flag sooner.
        error: 1 where the prediction was wrong, 0 where right.

    Returns:
        One record per threshold, ascending, each with ``threshold``,
        ``precision``, ``recall``, and ``flagged_fraction``. Empty when there
        are no errors to find, since precision and recall are both undefined
        then and returning zeros would read as a failed signal rather than an
        unanswerable question.
    """
    score = np.asarray(score, dtype=np.float64).ravel()
    error = np.asarray(error, dtype=np.int64).ravel()
    if score.shape != error.shape:
        raise ValueError(f"shape mismatch: {score.shape} vs {error.shape}")
    total_errors = int(error.sum())
    if score.size == 0 or total_errors == 0:
        return []

    rows: list[dict[str, float]] = []
    for threshold in np.unique(score):
        flagged = score >= threshold
        n_flagged = int(flagged.sum())
        if n_flagged == 0:
            continue
        caught = int(error[flagged].sum())
        rows.append(
            {
                "threshold": float(threshold),
                "precision": caught / n_flagged,
                "recall": caught / total_errors,
                "flagged_fraction": n_flagged / score.size,
            }
        )
    return rows


def score_consistency(
    original_prob: float,
    candidate_probs: np.ndarray | list[float],
    agreement_threshold: float = 0.75,
    std_threshold: float | None = None,
    calibration: Calibration | None = None,
) -> ConsistencyResult:
    """Measure agreement between the original and its restored candidates.

    Args:
        original_prob: P(defect) for the unrestored image. Included in the vote.
        candidate_probs: P(defect) for each restored candidate, one per seed.
        agreement_threshold: Flag when the majority fraction falls below this.
            At the spec's 1 original + 3 candidates, 0.75 flags a 3/4 split and
            anything worse.
        std_threshold: If given, also flag when the probability spread exceeds
            it, catching near-tie votes that are nominally unanimous.
        calibration: Decision rule used to turn each probability into a vote.
            Defaults to a bare ``>= 0.5``. This matters more here than
            elsewhere: agreement is counted over *labels*, so an uncalibrated
            threshold that collapses every candidate to one class reports
            perfect agreement on an image nobody actually agreed about.

    Returns:
        A :class:`ConsistencyResult`. ``flagged`` true means
        "restoration-dependent prediction -- route to human review".

    Raises:
        ValueError: On an empty candidate list or a probability outside [0, 1].
    """
    candidates = np.asarray(candidate_probs, dtype=np.float64).ravel()
    if candidates.size == 0:
        raise ValueError("need at least one candidate probability")
    if not 0.0 <= agreement_threshold <= 1.0:
        raise ValueError(
            f"agreement_threshold must lie in [0, 1], got {agreement_threshold}"
        )

    probs = np.concatenate([[float(original_prob)], candidates])
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError(f"probabilities must lie in [0, 1], got {probs}")

    labels = (calibration or IDENTITY).predict(probs)
    n_votes = int(labels.size)
    n_positive = int(labels.sum())
    n_negative = n_votes - n_positive

    # Ties resolve to the defect class: in inspection, a missed defect costs
    # more than a false alarm, and a tie is flagged anyway.
    majority_label = 1 if n_positive >= n_negative else 0
    agreement = max(n_positive, n_negative) / n_votes

    prob_std = float(probs.std())
    prob_range = float(probs.max() - probs.min())
    unreliability = unreliability_score(agreement, prob_std)

    flagged = agreement < agreement_threshold
    if std_threshold is not None and prob_std > std_threshold:
        flagged = True

    return ConsistencyResult(
        probs=probs,
        labels=labels,
        majority_label=majority_label,
        agreement=float(agreement),
        prob_std=prob_std,
        prob_range=prob_range,
        unreliability=unreliability,
        flagged=bool(flagged),
        n_votes=n_votes,
    )
