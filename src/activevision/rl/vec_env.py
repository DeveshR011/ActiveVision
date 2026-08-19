"""A vectorised environment that batches classifier calls (spec section 10.1).

The spec's warning is that naive ``SubprocVecEnv`` loads one model copy per
worker, so N envs cost N times the VRAM and a 6 GB card OOMs at three or four.
Its recommended fix is to keep the model in one place and have the workers send
observations to a shared, *batched* forward pass.

This is that fix, done in-process. All environments run in lockstep:

1. every env applies its action and reports the view it needs (``begin_step``);
2. **one** batched forward pass answers all of them at once;
3. every env completes its step with its own answer (``finish_step``).

One model, one batch, flat VRAM. Measured 8.19x throughput over sequential
single-view calls at batch 16 on the RTX 4050.

Restoration steps are not batched: they classify their own candidates and are
gated to be rare by design (spec section 3), while Tier 3 already batches its
seeds internally (spec section 10.2).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvStepReturn

from activevision.rl.env import InspectionEnv
from activevision.rl.inference import BatchedPredictor


class BatchedInspectionVecEnv(VecEnv):
    """Run several :class:`InspectionEnv` in lockstep over one shared model.

    Args:
        env_fns: Zero-argument factories, one per environment. Every env must
            share the same predictor instance -- that is the point.
        predictor: The shared batching predictor.
        auto_reset: Reset an env as soon as its episode ends, matching SB3's
            ``DummyVecEnv`` contract.
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], InspectionEnv]],
        predictor: BatchedPredictor,
        auto_reset: bool = True,
    ) -> None:
        if not env_fns:
            raise ValueError("need at least one environment factory")
        self.envs: list[InspectionEnv] = [factory() for factory in env_fns]
        for env in self.envs:
            if env.predictor is not predictor:
                raise ValueError(
                    "every env must share the batching predictor; one model copy "
                    "per env is the VRAM trap spec section 10.1 warns about"
                )
        self.predictor = predictor
        self.auto_reset = auto_reset
        first = self.envs[0]
        super().__init__(len(self.envs), first.observation_space, first.action_space)
        self._actions: np.ndarray | None = None

    # -- VecEnv API ------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """Reset every env, batching their initial observations into one pass."""
        return np.stack(self._batched_reset(self.envs))

    def _batched_reset(self, envs: list[InspectionEnv]) -> list[np.ndarray]:
        """Reset the given envs with a single shared forward pass.

        Auto-reset happens on most steps once episodes get short, so doing this
        one env at a time would issue N unbatched calls per step and undo the
        batching entirely.
        """
        if not envs:
            return []
        requests = [env.reset_begin(seed=None) for env in envs]
        answers = self.predictor.predict_views(
            [r.view for r in requests], [r.resolution for r in requests]
        )
        return [env.reset_finish(answer)[0] for env, answer in zip(envs, answers)]

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions).reshape(-1)

    def step_wait(self) -> VecEnvStepReturn:
        assert self._actions is not None, "step_wait called before step_async"
        actions, self._actions = self._actions, None

        # Phase 1: apply state changes, collect the views that need classifying.
        requests = [env.begin_step(int(action)) for env, action in zip(self.envs, actions)]
        pending = [i for i, request in enumerate(requests) if request is not None]

        # Phase 2: one batched forward pass for all of them.
        predictions: dict[int, Any] = {}
        if pending:
            answers = self.predictor.predict_views(
                [requests[i].view for i in pending],          # type: ignore[union-attr]
                [requests[i].resolution for i in pending],    # type: ignore[union-attr]
            )
            predictions = dict(zip(pending, answers))

        # Phase 3: each env finishes with its own answer.
        observations: list[np.ndarray] = []
        rewards: list[float] = []
        dones: list[bool] = []
        infos: list[dict[str, Any]] = []
        finished: list[int] = []
        for index, env in enumerate(self.envs):
            observation, reward, terminated, truncated, info = env.finish_step(
                predictions.get(index)
            )
            done = bool(terminated or truncated)
            info["TimeLimit.truncated"] = bool(truncated and not terminated)
            if done and self.auto_reset:
                info["terminal_observation"] = observation
                finished.append(index)
            observations.append(observation)
            rewards.append(float(reward))
            dones.append(done)
            infos.append(info)

        # Phase 4: every finished episode restarts in one further batched pass,
        # not one pass each.
        if finished:
            fresh = self._batched_reset([self.envs[i] for i in finished])
            for index, observation in zip(finished, fresh):
                observations[index] = observation

        return np.stack(observations), np.array(rewards, dtype=np.float32), np.array(dones), infos

    def close(self) -> None:
        self.envs.clear()

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        return [getattr(env, attr_name) for env in self._subset(indices)]

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        for env in self._subset(indices):
            setattr(env, attr_name, value)

    def env_method(
        self, method_name: str, *args: Any, indices: Any = None, **kwargs: Any
    ) -> list[Any]:
        return [getattr(env, method_name)(*args, **kwargs) for env in self._subset(indices)]

    def env_is_wrapped(self, wrapper_class: type, indices: Any = None) -> list[bool]:
        return [False for _ in self._subset(indices)]

    def seed(self, seed: int | None = None) -> list[int | None]:
        """Seed each env with a distinct offset.

        Identical seeds would make every env replay one trajectory, so N envs
        would cost N times the wall-clock and add no gradient diversity.
        """
        if seed is None:
            return [None for _ in self.envs]
        for rank, env in enumerate(self.envs):
            env.reset(seed=seed + rank)
        return [seed + rank for rank in range(len(self.envs))]

    def _subset(self, indices: Any) -> list[InspectionEnv]:
        if indices is None:
            return self.envs
        if isinstance(indices, int):
            return [self.envs[indices]]
        return [self.envs[i] for i in indices]
