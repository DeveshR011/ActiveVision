"""Baseline E cascade tests (spec section 5).

Exit logic is asserted against hand-computed cases, because a cascade that
silently never exits early (or always does) still produces plausible-looking
accuracy numbers and would quietly become the strawman the spec warns against.
"""

from __future__ import annotations

import numpy as np
import pytest

from activevision.baselines.cascade import (
    pareto_frontier,
    run_cascade,
    stage_costs,
    tune_thresholds,
)
from activevision.calibration import Calibration

COSTS = (0.25, 0.5, 1.0)


def test_stage_costs_scale_with_pixel_count() -> None:
    """Same convention as the RL action cost, so both land on one axis."""
    assert stage_costs((64, 128), 128) == pytest.approx((0.25, 1.0))


def test_stage_costs_reject_nonsense() -> None:
    with pytest.raises(ValueError):
        stage_costs((64,), 0)
    with pytest.raises(ValueError):
        stage_costs((0,), 128)


def test_confident_sample_exits_at_the_first_stage() -> None:
    # confidence at stage 0 is max(0.97, 0.03) = 0.97 >= 0.9
    result = run_cascade(np.array([[0.97, 0.5, 0.5]]), (0.9, 0.9), COSTS)
    assert result.stage_used[0] == 0
    assert result.mean_cost == pytest.approx(0.25)
    assert result.predictions[0] == 1


def test_uncertain_sample_escalates_to_the_final_stage() -> None:
    # confidence 0.5 at every gated stage, so nothing clears 0.9
    result = run_cascade(np.array([[0.5, 0.5, 0.2]]), (0.9, 0.9), COSTS)
    assert result.stage_used[0] == 2
    # cost accumulates across every stage executed
    assert result.mean_cost == pytest.approx(0.25 + 0.5 + 1.0)
    assert result.predictions[0] == 0


def test_sample_exits_at_the_middle_stage() -> None:
    result = run_cascade(np.array([[0.6, 0.95, 0.1]]), (0.9, 0.9), COSTS)
    assert result.stage_used[0] == 1
    assert result.mean_cost == pytest.approx(0.75)


def test_final_stage_always_exits_so_nothing_escapes() -> None:
    """Every sample must get an answer even if no threshold is ever cleared."""
    probs = np.full((25, 3), 0.5)
    result = run_cascade(probs, (1.0, 1.0), COSTS)
    assert (result.stage_used == 2).all()
    assert result.predictions.shape == (25,)


def test_threshold_zero_exits_everything_immediately() -> None:
    result = run_cascade(np.random.default_rng(0).random((40, 3)), (0.0, 0.0), COSTS)
    assert (result.stage_used == 0).all()
    assert result.mean_cost == pytest.approx(0.25)


def test_prediction_comes_from_the_exit_stage_not_the_last_stage() -> None:
    """The classic cascade bug: exit early, then report the deepest stage anyway."""
    # stage 0 is confident and says class 1; stage 2 would say class 0.
    result = run_cascade(np.array([[0.99, 0.5, 0.01]]), (0.9, 0.9), COSTS)
    assert result.stage_used[0] == 0
    assert result.probs[0] == pytest.approx(0.99)
    assert result.predictions[0] == 1


def test_exit_rates_sum_to_one() -> None:
    result = run_cascade(np.random.default_rng(1).random((60, 3)), (0.8, 0.7), COSTS)
    assert sum(result.exit_rates) == pytest.approx(1.0)


def test_lower_thresholds_never_cost_more() -> None:
    """Exiting earlier cannot be more expensive; a violation means inverted logic."""
    probs = np.random.default_rng(2).random((80, 3))
    cheap = run_cascade(probs, (0.5, 0.5), COSTS).mean_cost
    dear = run_cascade(probs, (0.99, 0.99), COSTS).mean_cost
    assert cheap <= dear


def test_wrong_threshold_count_raises() -> None:
    with pytest.raises(ValueError, match="one threshold per non-final stage"):
        run_cascade(np.zeros((4, 3)), (0.9,), COSTS)


def test_wrong_cost_count_raises() -> None:
    with pytest.raises(ValueError, match="one cost per stage"):
        run_cascade(np.zeros((4, 3)), (0.9, 0.9), (0.5, 1.0))


def test_out_of_range_threshold_raises() -> None:
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        run_cascade(np.zeros((4, 3)), (1.5, 0.9), COSTS)


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="at least one sample"):
        run_cascade(np.zeros((0, 3)), (0.9, 0.9), COSTS)


def test_one_dimensional_input_raises() -> None:
    with pytest.raises(ValueError, match="2-D"):
        run_cascade(np.zeros(3), (), (1.0,))


# --- tuning -------------------------------------------------------------------


def _separable_stages(
    rng: np.random.Generator, n: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Cheap stage is noisy, expensive stage is accurate — the cascade premise."""
    labels = rng.integers(0, 2, n)
    noisy = np.clip(labels * 0.55 + 0.2 + rng.normal(0, 0.22, n), 0.01, 0.99)
    good = np.clip(labels * 0.9 + 0.05 + rng.normal(0, 0.04, n), 0.01, 0.99)
    return np.stack([noisy, good], axis=1), labels


def test_tuning_returns_one_threshold_per_gated_stage() -> None:
    probs, labels = _separable_stages(np.random.default_rng(3))
    assert len(tune_thresholds(probs, labels, (0.25, 1.0))) == 1


def test_free_compute_pushes_thresholds_towards_never_exiting_early() -> None:
    """With cost_weight 0 the accurate deep stage is strictly better."""
    probs, labels = _separable_stages(np.random.default_rng(4))
    thresholds = tune_thresholds(probs, labels, (0.25, 1.0), cost_weight=0.0)
    cheap = tune_thresholds(probs, labels, (0.25, 1.0), cost_weight=2.0)
    assert thresholds[0] >= cheap[0]


def test_expensive_compute_makes_the_cascade_exit_earlier() -> None:
    probs, labels = _separable_stages(np.random.default_rng(5))
    free = run_cascade(
        probs, tune_thresholds(probs, labels, (0.25, 1.0), 0.0), (0.25, 1.0)
    )
    dear = run_cascade(
        probs, tune_thresholds(probs, labels, (0.25, 1.0), 2.0), (0.25, 1.0)
    )
    assert dear.mean_cost <= free.mean_cost


def test_tuning_beats_an_arbitrary_threshold_on_its_own_objective() -> None:
    """If tuning cannot beat a hand-picked value, the cascade is a strawman."""
    probs, labels = _separable_stages(np.random.default_rng(6))
    costs = (0.25, 1.0)
    weight = 0.05

    def score(thresholds: tuple[float, ...]) -> float:
        result = run_cascade(probs, thresholds, costs)
        return float((result.predictions == labels).mean()) - weight * result.mean_cost

    tuned = tune_thresholds(probs, labels, costs, weight)
    assert score(tuned) >= score((0.5,))
    assert score(tuned) >= score((1.0,))


def test_single_stage_cascade_needs_no_thresholds() -> None:
    probs = np.array([[0.9], [0.1]])
    assert tune_thresholds(probs, np.array([1, 0]), (1.0,)) == ()
    result = run_cascade(probs, (), (1.0,))
    assert (result.stage_used == 0).all()


def test_report_uses_the_same_calibration_as_the_cascade() -> None:
    """Stored predictions and reported metrics must share one decision rule."""
    calibration = Calibration(threshold=0.7)
    result = run_cascade(np.array([[0.6], [0.8]]), (), (1.0,), calibration=calibration)
    labels = np.array([0, 1])
    assert result.predictions.tolist() == labels.tolist()
    assert result.report(labels).accuracy == 1.0


# --- pareto frontier ----------------------------------------------------------


def test_pareto_frontier_is_monotone_in_cost() -> None:
    """Charging more for compute must never increase the compute used."""
    probs, labels = _separable_stages(np.random.default_rng(7))
    rows = pareto_frontier(
        probs, labels, (0.25, 1.0), cost_weights=(0.0, 0.05, 0.2, 1.0)
    )
    costs = [row["mean_cost"] for row in rows]
    assert all(b <= a + 1e-9 for a, b in zip(costs, costs[1:])), costs


def test_pareto_frontier_reports_every_headline_metric() -> None:
    probs, labels = _separable_stages(np.random.default_rng(8))
    row = pareto_frontier(probs, labels, (0.25, 1.0), cost_weights=(0.05,))[0]
    assert {
        "cost_weight",
        "thresholds",
        "accuracy",
        "macro_f1",
        "auroc",
        "ece",
        "mean_cost",
        "exit_rates",
    } <= set(row)
