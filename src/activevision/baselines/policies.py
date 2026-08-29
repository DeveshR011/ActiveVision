"""Non-learned policies: spec section 5 baselines B, C and D.

All three run **inside** :class:`InspectionEnv`, not alongside it. That is
deliberate: cost, pixel accounting and the stopping rule are then identical to
the RL agent's by construction, so a comparison cannot be flattered by
measuring the two methods differently.

* **B -- fixed resolution.** Pick one resolution, look once, stop. No adaptivity.
* **C -- random policy.** The sanity floor. Without it there is no evidence a
  learned policy beats chance, which is the first question anyone will ask.
* **D -- confidence heuristic.** If confidence is below a threshold, escalate
  (raise resolution, then crop); otherwise stop. The obvious non-learned
  adaptive rule, and the one RL has to actually beat to be worth its complexity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from activevision.metrics import ClassificationReport, evaluate
from activevision.rl.actions import ActionKind
from activevision.rl.env import InspectionEnv

STOP = 0


class Policy(Protocol):
    """A stateful decision rule over one episode."""

    name: str

    def reset(self) -> None:
        """Clear per-episode state."""
        ...

    def act(self, observation: np.ndarray, info: dict, env: InspectionEnv) -> int:
        """Choose an action index."""
        ...


@dataclass
class FixedResolutionPolicy:
    """Baseline B: one look at a fixed resolution, then stop.

    If the environment already starts at the requested resolution this reduces
    to "classify once and stop", which is Baseline A evaluated through the env.
    """

    resolution: int
    name: str = field(default="B (fixed resolution)")
    _done: bool = field(default=False, init=False)

    def reset(self) -> None:
        self._done = False

    def act(self, observation: np.ndarray, info: dict, env: InspectionEnv) -> int:
        if self._done or info.get("resolution") == self.resolution:
            return STOP
        self._done = True
        for action in range(env.actions.n_actions):
            decoded = env.actions.decode(action)
            if (
                decoded.kind is ActionKind.SET_RESOLUTION
                and env.actions.resolution_levels[decoded.resolution_index or 0]
                == self.resolution
            ):
                return action
        return STOP


@dataclass
class RandomPolicy:
    """Baseline C: uniform random actions. The sanity floor.

    Uses a local generator, never global NumPy state, so it stays reproducible
    under the vec envs the rest of the project uses.
    """

    seed: int = 0
    name: str = field(default="C (random)")
    _rng: np.random.Generator | None = field(default=None, init=False)

    def reset(self) -> None:
        if self._rng is None:
            self._rng = np.random.default_rng(self.seed)

    def act(self, observation: np.ndarray, info: dict, env: InspectionEnv) -> int:
        assert self._rng is not None
        valid = np.flatnonzero(env.action_masks())
        return int(self._rng.choice(valid))


@dataclass
class ConfidenceHeuristicPolicy:
    """Baseline D: escalate while unconfident, then stop.

    Escalation order is cheapest-useful-first: raise the resolution if there is
    headroom, otherwise take the next unused crop preset. Stops as soon as
    confidence clears the threshold, or when it runs out of moves.

    This is the heuristic RL must beat. If it wins, the extra machinery of a
    learned policy is not paying for itself -- which spec section 5 treats as a
    legitimate finding rather than a failure.
    """

    threshold: float = 0.9
    name: str = field(default="D (confidence heuristic)")
    _preset: int = field(default=0, init=False)
    _raised: bool = field(default=False, init=False)

    def reset(self) -> None:
        self._preset = 0
        self._raised = False

    def act(self, observation: np.ndarray, info: dict, env: InspectionEnv) -> int:
        if float(info.get("confidence", 1.0)) >= self.threshold:
            return STOP

        highest = max(env.actions.resolution_levels)
        if not self._raised and info.get("resolution", highest) < highest:
            self._raised = True
            for action in range(env.actions.n_actions):
                decoded = env.actions.decode(action)
                if (
                    decoded.kind is ActionKind.SET_RESOLUTION
                    and env.actions.resolution_levels[decoded.resolution_index or 0] == highest
                ):
                    return action

        if self._preset < env.actions.n_crop_actions:
            self._preset += 1
            return self._preset  # crop actions occupy 1 .. n_crop_actions
        return STOP


@dataclass(frozen=True)
class PolicyResult:
    """What one policy achieved over a held-out split."""

    name: str
    report: ClassificationReport
    mean_cost: float
    mean_steps: float
    mean_pixel_fraction: float
    n_episodes: int

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.name,
            **self.report.as_dict(),
            "mean_cost": self.mean_cost,
            "mean_steps": self.mean_steps,
            "mean_pixel_fraction": self.mean_pixel_fraction,
            "n_episodes": self.n_episodes,
        }


def run_policy(env: InspectionEnv, policy: Policy, episodes: int | None = None) -> PolicyResult:
    """Run a policy over the env's samples, one episode each.

    Episodes are pinned by index rather than sampled, so every policy sees
    exactly the same images in the same order.
    """
    total = len(env.samples) if episodes is None else min(episodes, len(env.samples))
    labels: list[int] = []
    probs: list[float] = []
    costs: list[float] = []
    steps: list[float] = []
    pixels: list[float] = []

    for index in range(total):
        policy.reset()
        observation, info = env.reset(seed=index, options={"index": index})
        for _ in range(env.config.max_steps + 1):
            action = policy.act(observation, info, env)
            observation, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        labels.append(int(info["label"]))
        # The env reports a hard prediction; recover a probability for AUROC/ECE
        # from the confidence of that prediction.
        confidence = float(info["confidence"])
        probs.append(confidence if int(info["prediction"]) == 1 else 1.0 - confidence)
        costs.append(float(info["total_cost"]))
        steps.append(float(info["steps"]))
        pixels.append(float(info["pixel_fraction_inspected"]))

    return PolicyResult(
        name=policy.name,
        report=evaluate(np.array(labels), np.array(probs)),
        mean_cost=float(np.mean(costs)),
        mean_steps=float(np.mean(steps)),
        mean_pixel_fraction=float(np.mean(pixels)),
        n_episodes=total,
    )
