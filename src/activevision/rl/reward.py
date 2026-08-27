"""The reward function, as pure functions over explicit inputs.

Spec section 11.1 singles this out: a sign error or a miscalibrated cost weight
does not crash. It trains successfully for six hours and produces a policy that
learned the wrong thing. So the reward lives here, depends on nothing, and every
branch is asserted against a hand-computed number in ``tests/test_reward.py``.

Accounting convention, stated once so it cannot be double-counted:

* Every non-STOP action pays ``-cost_weight * cost`` at the moment it is taken.
* STOP pays the outcome term only (``correct`` or ``incorrect``), never cost --
  the costs were already charged as they were incurred.
* A truncated episode (budget exhausted without STOP) pays the outcome term for
  its current prediction plus ``timeout_penalty``, so dithering is never a way
  to dodge a wrong answer.

Episode return therefore equals ``outcome - cost_weight * total_cost``
(``+ timeout_penalty`` when truncated), with no term counted twice.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RewardConfig:
    """Reward coefficients.

    Args:
        correct: Paid when the final prediction is right.
        incorrect: Paid when it is wrong. Must be negative for the agent to
            prefer being right.
        cost_weight: Price per unit of compute. This is the knob that moves the
            agent along the accuracy/compute Pareto curve; sweeping it is what
            produces the headline plot.
        timeout_penalty: Extra penalty for exhausting the step budget without
            deciding.
    """

    correct: float = 1.0
    incorrect: float = -1.0
    cost_weight: float = 0.05
    timeout_penalty: float = -0.25

    def __post_init__(self) -> None:
        for name in ("correct", "incorrect", "cost_weight", "timeout_penalty"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
        if self.incorrect >= self.correct:
            raise ValueError(
                f"incorrect ({self.incorrect}) must be less than correct "
                f"({self.correct}), or the agent has no reason to be right"
            )
        if self.cost_weight < 0:
            raise ValueError(
                f"cost_weight must be non-negative, got {self.cost_weight}"
            )
        if self.timeout_penalty > 0:
            raise ValueError(
                f"timeout_penalty must be non-positive, got {self.timeout_penalty}"
            )


def action_cost(resolution: int, base_resolution: int) -> float:
    """Compute cost of one classifier forward pass, in base-resolution units.

    Cost scales with pixel count, so a pass at half resolution costs a quarter.
    Expressed as a multiple of the base pass so it stays comparable to the
    Step 1 baseline denominator.
    """
    if resolution <= 0 or base_resolution <= 0:
        raise ValueError(
            f"resolutions must be positive, got {resolution} and {base_resolution}"
        )
    return float(resolution * resolution) / float(base_resolution * base_resolution)


def step_reward(cost: float, config: RewardConfig) -> float:
    """Immediate reward for a non-STOP action: the price of its compute."""
    if not math.isfinite(cost) or cost < 0:
        raise ValueError(f"cost must be finite and non-negative, got {cost}")
    return -config.cost_weight * cost


def terminal_reward(
    correct: bool, config: RewardConfig, timed_out: bool = False
) -> float:
    """Reward for ending an episode.

    Does **not** include accumulated cost: that was charged per action.
    """
    outcome = config.correct if correct else config.incorrect
    return outcome + (config.timeout_penalty if timed_out else 0.0)


def episode_return(
    correct: bool, total_cost: float, config: RewardConfig, timed_out: bool = False
) -> float:
    """Total return for a whole episode.

    Provided so tests can assert the accounting identity directly rather than
    re-deriving it, which is how double-counting bugs survive review.
    """
    return terminal_reward(correct, config, timed_out) + (
        -config.cost_weight * total_cost
    )
