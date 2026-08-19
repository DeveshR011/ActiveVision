"""The inspection environment (spec section 9 step 2).

One episode is one image. The agent starts with a full-image view, may crop
(which composes into zoom) or change resolution, and must eventually STOP and
be judged on the prediction its current view produced. Every non-STOP action
costs compute, priced in units of one base-resolution forward pass.

Restoration actions are deliberately absent; they extend the action space in
Steps 4-5 without changing this file's structure.

The environment is a stateful wrapper over :class:`ViewPredictor` -- it never
reimplements inference, so the observation the agent sees is exactly the
``(prob, confidence, embedding)`` triple Step 1 measured.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from activevision.crops import CropBox, CropGrid
from activevision.data.degrade import degrade
from activevision.data.mvtec import load_image
from activevision.data.splits import Sample
from activevision.rl.actions import ActionKind, ActionSpace, compose_crop
from activevision.rl.inference import ViewPredictor
from activevision.rl.reward import RewardConfig, action_cost, step_reward, terminal_reward

# Scalar observation features appended after the embedding.
N_SCALAR_FEATURES = 7


@dataclass(frozen=True)
class EnvConfig:
    """Everything the environment needs that is not a model or a dataset."""

    max_steps: int = 8
    base_resolution: int = 224
    resolution_levels: tuple[int, ...] = (112, 224)
    zoom_levels: tuple[float, ...] = (0.5, 0.25)
    min_crop_size: int = 32
    degrade_axis: str | None = None
    degrade_severity: int = 0
    reward: RewardConfig = RewardConfig()

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {self.max_steps}")
        if self.base_resolution not in self.resolution_levels:
            raise ValueError(
                f"base_resolution {self.base_resolution} must appear in "
                f"resolution_levels {self.resolution_levels}"
            )


class InspectionEnv(gym.Env):
    """Cost-aware visual inspection as a Gymnasium environment.

    Args:
        samples: Labelled images, typically one split of a manifest.
        predictor: Anything satisfying :class:`ViewPredictor`.
        config: Episode dynamics, costs, and reward coefficients.

    Observation:
        ``Box(embedding_dim + 7,)`` of float32 --
        ``[embedding, prob, confidence, entropy, steps_fraction,
        cost_fraction, view_area_fraction, resolution_fraction]``.

    Action:
        ``Discrete(1 + n_crop_presets + n_resolution_levels)``. See
        :mod:`activevision.rl.actions`.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        samples: Sequence[Sample],
        predictor: ViewPredictor,
        config: EnvConfig | None = None,
    ) -> None:
        super().__init__()
        if not samples:
            raise ValueError("samples must not be empty")
        self.samples = list(samples)
        self.predictor = predictor
        self.config = config or EnvConfig()

        self.grid = CropGrid(
            zoom_levels=self.config.zoom_levels, min_size=self.config.min_crop_size
        )
        self.actions = ActionSpace(
            grid=self.grid, resolution_levels=self.config.resolution_levels
        )

        self.action_space = spaces.Discrete(self.actions.n_actions)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.predictor.embedding_dim + N_SCALAR_FEATURES,),
            dtype=np.float32,
        )

        # Worst case: every step at the most expensive resolution, plus the
        # initial observation pass. Used only to normalise the cost feature.
        self._max_cost = action_cost(
            max(self.config.resolution_levels), self.config.base_resolution
        ) * (self.config.max_steps + 1)

        self._image: np.ndarray = np.zeros((1, 1, 3), dtype=np.uint8)
        self._label: int = 0
        self._view: CropBox = CropBox(0, 0, 1, 1)
        self._resolution_index: int = 0
        self._steps: int = 0
        self._total_cost: float = 0.0
        self._last = None

    # -- internals ------------------------------------------------------------

    @property
    def _resolution(self) -> int:
        return self.config.resolution_levels[self._resolution_index]

    def _observe(self) -> np.ndarray:
        """Assemble the observation vector from the last prediction and state."""
        assert self._last is not None, "_observe called before a prediction"
        height, width = self._image.shape[:2]
        scalars = np.array(
            [
                self._last.prob,
                self._last.confidence,
                self._last.entropy,
                self._steps / self.config.max_steps,
                min(1.0, self._total_cost / max(1e-9, self._max_cost)),
                (self._view.width * self._view.height) / float(width * height),
                self._resolution / float(max(self.config.resolution_levels)),
            ],
            dtype=np.float32,
        )
        return np.concatenate([self._last.embedding.astype(np.float32), scalars])

    def _classify_current_view(self) -> float:
        """Run the predictor on the current view and charge its compute cost."""
        view = np.ascontiguousarray(self._view.apply(self._image))
        self._last = self.predictor.predict_view(view, self._resolution)
        cost = action_cost(self._resolution, self.config.base_resolution)
        self._total_cost += cost
        return cost

    def _info(self, terminated: bool = False, truncated: bool = False) -> dict[str, object]:
        assert self._last is not None
        return {
            "steps": self._steps,
            "total_cost": self._total_cost,
            "prediction": self._last.label,
            "label": self._label,
            "correct": bool(self._last.label == self._label),
            "confidence": self._last.confidence,
            "view": self._view.as_tuple(),
            "resolution": self._resolution,
            "terminated": terminated,
            "truncated": truncated,
        }

    # -- gymnasium API --------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Start a new episode on one image.

        The initial full-image observation costs one forward pass and is
        charged, so the agent's total cost stays directly comparable to the
        Baseline A denominator measured in Step 1.
        """
        super().reset(seed=seed)
        if options and "index" in options:
            index = int(options["index"])
            if not 0 <= index < len(self.samples):
                raise IndexError(
                    f"reset index {index} out of range [0, {len(self.samples)})"
                )
        else:
            index = int(self.np_random.integers(len(self.samples)))
        sample = self.samples[index]

        image = load_image(Path(sample.path))
        if self.config.degrade_axis is not None and self.config.degrade_severity > 0:
            image = degrade(
                image,
                self.config.degrade_axis,
                self.config.degrade_severity,
                int(self.np_random.integers(2**31 - 1)),
            )
        self._image = image
        self._label = int(sample.label)
        height, width = image.shape[:2]
        self._view = CropBox(left=0, top=0, width=width, height=height)
        self._resolution_index = self.config.resolution_levels.index(
            self.config.base_resolution
        )
        self._steps = 0
        self._total_cost = 0.0

        self._classify_current_view()
        return self._observe(), self._info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        """Apply one action.

        STOP terminates and pays the outcome. Any other action pays its compute
        cost and re-classifies the new view. Exhausting ``max_steps`` truncates
        and pays the outcome plus the timeout penalty, so stalling is never a
        way to avoid being judged.
        """
        decoded = self.actions.decode(action)
        reward_config = self.config.reward

        if decoded.kind is ActionKind.STOP:
            assert self._last is not None
            correct = self._last.label == self._label
            reward = terminal_reward(correct, reward_config)
            return self._observe(), reward, True, False, self._info(terminated=True)

        if decoded.kind is ActionKind.CROP:
            assert decoded.preset_id is not None
            self._view = compose_crop(self._view, self.grid, decoded.preset_id)
        elif decoded.kind is ActionKind.SET_RESOLUTION:
            assert decoded.resolution_index is not None
            self._resolution_index = decoded.resolution_index

        cost = self._classify_current_view()
        self._steps += 1
        reward = step_reward(cost, reward_config)

        truncated = self._steps >= self.config.max_steps
        if truncated:
            assert self._last is not None
            correct = self._last.label == self._label
            reward += terminal_reward(correct, reward_config, timed_out=True)

        return self._observe(), reward, False, truncated, self._info(truncated=truncated)
