"""Counterfactual labels and utilities for inspection actions.

An action is useful only when the reduction in decision risk justifies its
measured cost.  These functions keep that target definition in one place so
the offline ledger, greedy baseline, and future PPO reward cannot silently use
different notions of benefit.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np


class Outcome(StrEnum):
    """How an action changed correctness relative to the preceding view."""

    HELPFUL = "helpful"
    HARMFUL = "harmful"
    STABLE_CORRECT = "stable_correct"
    STABLE_WRONG = "stable_wrong"


def _binary(name: str, value: int | bool) -> int:
    integer = int(value)
    if integer not in (0, 1):
        raise ValueError(f"{name} must be binary, got {value!r}")
    return integer


def classify_outcome(
    label: int, before_prediction: int, after_prediction: int
) -> Outcome:
    """Label an action as helpful, harmful, or correctness-preserving."""
    label = _binary("label", label)
    before = _binary("before_prediction", before_prediction)
    after = _binary("after_prediction", after_prediction)
    before_correct = before == label
    after_correct = after == label
    if not before_correct and after_correct:
        return Outcome.HELPFUL
    if before_correct and not after_correct:
        return Outcome.HARMFUL
    return Outcome.STABLE_CORRECT if before_correct else Outcome.STABLE_WRONG


def action_utility(
    before_correct: int | bool,
    after_correct: int | bool,
    cost: float,
    *,
    cost_weight: float,
) -> float:
    """Return correctness gain minus weighted measured action cost.

    Correctness gain is in ``{-1, 0, 1}``.  A harmful flip is therefore
    penalised even when its computational cost is zero, while an action that
    preserves correctness must justify itself through some later sequential
    benefit rather than receiving free credit here.
    """
    before = _binary("before_correct", before_correct)
    after = _binary("after_correct", after_correct)
    cost = float(cost)
    cost_weight = float(cost_weight)
    if not np.isfinite(cost) or cost < 0.0:
        raise ValueError(f"cost must be finite and non-negative, got {cost}")
    if not np.isfinite(cost_weight) or cost_weight < 0.0:
        raise ValueError(
            "cost_weight must be finite and non-negative, "
            f"got {cost_weight}"
        )
    return float(after - before - cost_weight * cost)


def outcome_counts(outcomes: list[Outcome | str]) -> dict[str, int]:
    """Count every outcome, including zero-count classes."""
    counts = {outcome.value: 0 for outcome in Outcome}
    for raw in outcomes:
        try:
            outcome = raw if isinstance(raw, Outcome) else Outcome(str(raw))
        except ValueError as error:
            raise ValueError(f"unknown counterfactual outcome {raw!r}") from error
        counts[outcome.value] += 1
    return counts
