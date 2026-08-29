from __future__ import annotations

import pytest

from activevision.decision.counterfactual import (
    Outcome,
    action_utility,
    classify_outcome,
    outcome_counts,
)


@pytest.mark.parametrize(
    ("label", "before", "after", "expected"),
    [
        (1, 0, 1, Outcome.HELPFUL),
        (0, 0, 1, Outcome.HARMFUL),
        (1, 1, 1, Outcome.STABLE_CORRECT),
        (0, 1, 1, Outcome.STABLE_WRONG),
    ],
)
def test_classify_outcome(label, before, after, expected) -> None:
    assert classify_outcome(label, before, after) is expected


def test_action_utility_balances_correctness_and_measured_cost() -> None:
    assert action_utility(False, True, 2.0, cost_weight=0.1) == pytest.approx(0.8)
    assert action_utility(True, False, 2.0, cost_weight=0.1) == pytest.approx(-1.2)
    assert action_utility(True, True, 2.0, cost_weight=0.1) == pytest.approx(-0.2)


@pytest.mark.parametrize(
    ("cost", "weight"),
    [(-1.0, 0.1), (float("nan"), 0.1), (1.0, -0.1)],
)
def test_action_utility_rejects_invalid_costs(cost, weight) -> None:
    with pytest.raises(ValueError):
        action_utility(True, True, cost, cost_weight=weight)


def test_outcome_counts_includes_absent_classes() -> None:
    counts = outcome_counts([Outcome.HELPFUL, "helpful", Outcome.HARMFUL])
    assert counts == {
        "helpful": 2,
        "harmful": 1,
        "stable_correct": 0,
        "stable_wrong": 0,
    }
