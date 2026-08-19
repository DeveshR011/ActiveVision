"""Training callbacks.

Spec section 11.3 item 6 is specific: log **per-action invocation counts** from
step 0. A reward bug that makes the agent always (or never) take an expensive
action is visible on a dashboard within minutes, and completely invisible if
you only inspect final accuracy after the run finishes.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from activevision.rl.actions import ActionSpace


class ActionAuditCallback(BaseCallback):
    """Log action-frequency, episode cost, and accuracy to TensorBoard.

    Args:
        action_space: Used to turn action indices into readable names.
        log_every: Rollout steps between flushes.
    """

    def __init__(self, action_space: ActionSpace, log_every: int = 1000, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.action_space = action_space
        self.log_every = log_every
        self._actions: Counter[int] = Counter()
        self._episode_costs: list[float] = []
        self._episode_correct: list[float] = []
        self._episode_steps: list[float] = []
        self._next_flush = log_every

    def _on_step(self) -> bool:
        for action in np.atleast_1d(self.locals.get("actions", [])):
            self._actions[int(action)] += 1

        # SB3 vec envs auto-reset on done but leave the FINAL step's info in
        # place, adding "terminal_observation" alongside it -- so this dict is
        # the terminal one and needs no unwrapping.
        for info, done in zip(
            self.locals.get("infos", []), np.atleast_1d(self.locals.get("dones", []))
        ):
            if not done or not isinstance(info, dict) or "total_cost" not in info:
                continue
            self._episode_costs.append(float(info["total_cost"]))
            self._episode_correct.append(float(bool(info.get("correct", False))))
            self._episode_steps.append(float(info.get("steps", 0)))

        # num_timesteps advances by n_envs, so an equality test on the modulo
        # can skip zero forever and never flush. Track the next threshold.
        if self.num_timesteps >= self._next_flush:
            self._flush()
            self._next_flush = self.num_timesteps + self.log_every
        return True

    def _flush(self) -> None:
        total = sum(self._actions.values())
        if total:
            for action in range(self.action_space.n_actions):
                self.logger.record(
                    f"actions/{self.action_space.describe(action)}",
                    self._actions[action] / total,
                )
        if self._episode_costs:
            self.logger.record("episode/mean_cost", float(np.mean(self._episode_costs)))
            self.logger.record("episode/accuracy", float(np.mean(self._episode_correct)))
            self.logger.record("episode/mean_steps", float(np.mean(self._episode_steps)))
            self._episode_costs.clear()
            self._episode_correct.clear()
            self._episode_steps.clear()

    def _on_training_end(self) -> None:
        self._flush()

    @property
    def action_fractions(self) -> dict[str, float]:
        """Action frequencies observed so far, for assertions and reporting."""
        total = sum(self._actions.values())
        if not total:
            return {}
        return {
            self.action_space.describe(a): self._actions[a] / total
            for a in range(self.action_space.n_actions)
        }
