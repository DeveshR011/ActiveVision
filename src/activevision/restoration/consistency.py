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
    spec describes -- but blind to a 0.51/0.49 split, which is nominally
    unanimous and actually meaningless.

``prob_std``
    Standard deviation of the raw probabilities. Catches exactly that case.
    Correlating both against error rate is experiment 4 in spec section 7.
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
    flagged: bool
    n_votes: int

    def as_dict(self) -> dict[str, float | int | bool]:
        """Flat record, suitable for a results table."""
        return {
            "majority_label": int(self.majority_label),
            "agreement": float(self.agreement),
            "prob_std": float(self.prob_std),
            "prob_range": float(self.prob_range),
            "flagged": bool(self.flagged),
            "n_votes": int(self.n_votes),
        }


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
        flagged=bool(flagged),
        n_votes=n_votes,
    )
