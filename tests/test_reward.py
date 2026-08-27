"""Spec section 11.1: reward bugs do not crash, they quietly teach the wrong thing.

Every value here is asserted against a hand-computed number, and the accounting
identity (return = outcome - cost_weight * total_cost) is asserted directly so
double-counting cannot survive.
"""

from __future__ import annotations

import pytest

from activevision.rl.reward import (
    RewardConfig,
    action_cost,
    episode_return,
    step_reward,
    terminal_reward,
)

CONFIG = RewardConfig(
    correct=1.0, incorrect=-1.0, cost_weight=0.05, timeout_penalty=-0.25
)


def test_correct_stop_pays_exactly_the_correct_coefficient() -> None:
    assert terminal_reward(True, CONFIG) == pytest.approx(1.0)


def test_incorrect_stop_pays_exactly_the_incorrect_coefficient() -> None:
    assert terminal_reward(False, CONFIG) == pytest.approx(-1.0)


def test_being_right_is_strictly_better_than_being_wrong() -> None:
    """The sign error this catches is the single most expensive RL bug."""
    assert terminal_reward(True, CONFIG) > terminal_reward(False, CONFIG)


def test_timeout_adds_the_penalty_on_top_of_the_outcome() -> None:
    assert terminal_reward(True, CONFIG, timed_out=True) == pytest.approx(1.0 - 0.25)
    assert terminal_reward(False, CONFIG, timed_out=True) == pytest.approx(-1.0 - 0.25)


def test_timing_out_is_never_better_than_stopping_with_the_same_answer() -> None:
    """Otherwise stalling becomes a way to dodge a wrong answer."""
    for correct in (True, False):
        assert terminal_reward(correct, CONFIG, timed_out=True) <= terminal_reward(
            correct, CONFIG
        )


def test_terminal_reward_excludes_cost() -> None:
    """Cost is charged per action; charging it again at STOP would double-count."""
    assert terminal_reward(True, RewardConfig(cost_weight=0.0)) == terminal_reward(
        True, RewardConfig(cost_weight=100.0)
    )


def test_step_reward_is_negative_and_scales_with_cost() -> None:
    assert step_reward(1.0, CONFIG) == pytest.approx(-0.05)
    assert step_reward(4.0, CONFIG) == pytest.approx(-0.20)


def test_step_reward_is_zero_at_zero_cost_weight() -> None:
    assert step_reward(3.0, RewardConfig(cost_weight=0.0)) == pytest.approx(0.0)


def test_negative_cost_raises() -> None:
    with pytest.raises(ValueError):
        step_reward(-1.0, CONFIG)


def test_action_cost_is_one_at_base_resolution() -> None:
    assert action_cost(224, 224) == pytest.approx(1.0)


def test_action_cost_scales_with_pixel_count() -> None:
    """Half the side length is a quarter of the pixels, so a quarter of the cost."""
    assert action_cost(112, 224) == pytest.approx(0.25)
    assert action_cost(448, 224) == pytest.approx(4.0)


def test_non_positive_resolution_raises() -> None:
    with pytest.raises(ValueError):
        action_cost(0, 224)
    with pytest.raises(ValueError):
        action_cost(224, -1)


def test_episode_return_accounting_identity() -> None:
    # three base-resolution passes, correct answer:
    # 1.0 - 0.05 * 3 = 0.85
    assert episode_return(True, 3.0, CONFIG) == pytest.approx(0.85)
    # wrong answer, timed out, two passes: -1.0 - 0.25 - 0.05*2 = -1.35
    assert episode_return(False, 2.0, CONFIG, timed_out=True) == pytest.approx(-1.35)


def test_episode_return_matches_summed_step_rewards() -> None:
    """The identity that guarantees no term is counted twice."""
    costs = [1.0, 0.25, 0.25]
    summed = sum(step_reward(c, CONFIG) for c in costs) + terminal_reward(True, CONFIG)
    assert episode_return(True, sum(costs), CONFIG) == pytest.approx(summed)


def test_a_cheap_correct_episode_beats_an_expensive_one() -> None:
    """The whole premise: the agent must be able to profit from economising."""
    assert episode_return(True, 1.0, CONFIG) > episode_return(True, 8.0, CONFIG)


def test_higher_cost_weight_punishes_compute_harder() -> None:
    cheap = RewardConfig(cost_weight=0.01)
    dear = RewardConfig(cost_weight=0.5)
    assert episode_return(True, 5.0, dear) < episode_return(True, 5.0, cheap)


def test_zero_cost_weight_makes_the_agent_indifferent_to_compute() -> None:
    free = RewardConfig(cost_weight=0.0)
    assert episode_return(True, 1.0, free) == pytest.approx(
        episode_return(True, 99.0, free)
    )


def test_inverted_outcome_coefficients_are_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="less than"):
        RewardConfig(correct=-1.0, incorrect=1.0)


def test_negative_cost_weight_is_rejected() -> None:
    with pytest.raises(ValueError, match="cost_weight"):
        RewardConfig(cost_weight=-0.1)


def test_positive_timeout_penalty_is_rejected() -> None:
    """A positive timeout 'penalty' would pay the agent to stall."""
    with pytest.raises(ValueError, match="timeout_penalty"):
        RewardConfig(timeout_penalty=0.5)


@pytest.mark.parametrize(
    "field", ("correct", "incorrect", "cost_weight", "timeout_penalty")
)
def test_non_finite_reward_coefficients_are_rejected(field: str) -> None:
    with pytest.raises(ValueError, match="finite"):
        RewardConfig(**{field: float("nan")})


def test_non_finite_step_cost_is_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        step_reward(float("nan"), CONFIG)
