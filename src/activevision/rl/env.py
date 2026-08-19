"""The inspection environment (spec section 9 step 2).

One episode is one image. The agent starts with a full-image view, may crop
(which composes into zoom) or change resolution, and must eventually STOP and
be judged on the prediction its current view produced. Every non-STOP action
costs compute, priced in units of one base-resolution forward pass.

Restoration tiers are opt-in: pass restorers in :class:`EnvConfig` and the
matching actions appear, appended after the existing ones so action indices
never shift. An env with no restorers is spec section 5 baseline F
(inspection only); an env with all three is baseline G.

The environment is a stateful wrapper over :class:`ViewPredictor` -- it never
reimplements inference, so the observation the agent sees is exactly the
``(prob, confidence, embedding)`` triple Step 1 measured.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from activevision.crops import CropBox, CropGrid
from activevision.data.degrade import degrade
from activevision.data.mvtec import load_image
from activevision.data.splits import Sample
from activevision.restoration.base import Restorer, Tier
from activevision.restoration.consistency import score_consistency
from activevision.rl.actions import ActionKind, ActionSpace, compose_crop
from activevision.rl.inference import ViewPredictor
from activevision.rl.reward import RewardConfig, action_cost, step_reward, terminal_reward

# Scalar observation features appended after the embedding.
N_SCALAR_FEATURES = 10

# Restoration cost in base-forward-pass units. These are placeholders in the
# same sense the spec's VRAM table is: calibrate them from measured latency on
# the target card with scripts/calibrate_tier_costs.py before reporting any
# Pareto curve, because a wrong price here silently changes what the agent
# learns to economise against.
DEFAULT_TIER_COSTS: dict[Tier, float] = {
    Tier.CLASSICAL: 0.2,
    Tier.SUPER_RESOLUTION: 4.0,
    Tier.GENERATIVE: 30.0,
}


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
    restorers: dict[Tier, Restorer] = field(default_factory=dict)
    tier_costs: dict[Tier, float] = field(default_factory=lambda: dict(DEFAULT_TIER_COSTS))
    consistency_seeds: tuple[int, ...] = (0, 1, 2)
    consistency_threshold: float = 0.75

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {self.max_steps}")
        if self.base_resolution not in self.resolution_levels:
            raise ValueError(
                f"base_resolution {self.base_resolution} must appear in "
                f"resolution_levels {self.resolution_levels}"
            )
        for tier in self.restorers:
            if tier not in self.tier_costs:
                raise ValueError(f"no cost configured for restoration tier {tier.name}")
        if not self.consistency_seeds:
            raise ValueError("consistency_seeds must not be empty")

    @property
    def restoration_tiers(self) -> tuple[Tier, ...]:
        """Tiers exposed as actions, ascending by cost."""
        return tuple(sorted(self.restorers))


class InspectionEnv(gym.Env):
    """Cost-aware visual inspection as a Gymnasium environment.

    Args:
        samples: Labelled images, typically one split of a manifest.
        predictor: Anything satisfying :class:`ViewPredictor`.
        config: Episode dynamics, costs, and reward coefficients.

    Observation:
        ``Box(embedding_dim + 10,)`` of float32 --
        ``[embedding, prob, confidence, entropy, steps_fraction,
        cost_fraction, view_area_fraction, resolution_fraction,
        tier_fraction, agreement, flagged]``. The last two are the spec
        section 3 reliability signal, exposed so the policy can learn to stop
        rather than trust detail the generative tier invented.

    Action:
        ``Discrete(1 + n_crop_presets + n_resolution_levels + n_tiers)``. See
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
            grid=self.grid,
            resolution_levels=self.config.resolution_levels,
            restoration_tiers=self.config.restoration_tiers,
        )

        self.action_space = spaces.Discrete(self.actions.n_actions)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.predictor.embedding_dim + N_SCALAR_FEATURES,),
            dtype=np.float32,
        )

        # Worst case: every step takes the most expensive available action at
        # the most expensive resolution, plus the initial observation pass.
        # Used only to normalise the cost observation feature, so it must
        # include restoration or that feature saturates at 1.0 immediately once
        # Tier 3 is enabled and stops carrying information.
        pass_cost = action_cost(
            max(self.config.resolution_levels), self.config.base_resolution
        )
        worst_restoration = max(
            (
                self.config.tier_costs[tier]
                + pass_cost * (len(self.config.consistency_seeds) if tier is Tier.GENERATIVE else 1)
                for tier in self.config.restoration_tiers
            ),
            default=0.0,
        )
        self._max_cost = pass_cost + self.config.max_steps * max(pass_cost, worst_restoration)

        self._image: np.ndarray = np.zeros((1, 1, 3), dtype=np.uint8)
        self._label: int = 0
        self._index: int = 0
        self._view: CropBox = CropBox(0, 0, 1, 1)
        self._resolution_index: int = 0
        self._steps: int = 0
        self._total_cost: float = 0.0
        self._last = None
        self._tier: Tier = Tier.NONE
        self._agreement: float = 1.0
        self._flagged: bool = False
        self._tier_counts: dict[str, int] = {}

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
                # The agent must know how far up the restoration ladder it has
                # already climbed, or it cannot learn when escalating is futile.
                float(self._tier) / float(Tier.GENERATIVE),
                # The reliability signal (spec section 3), exposed to the policy
                # so it can learn to stop rather than trust an invented detail.
                self._agreement,
                float(self._flagged),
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
            "index": self._index,
            "steps": self._steps,
            "total_cost": self._total_cost,
            "prediction": self._last.label,
            "label": self._label,
            "correct": bool(self._last.label == self._label),
            "confidence": self._last.confidence,
            "view": self._view.as_tuple(),
            "resolution": self._resolution,
            "tier": int(self._tier),
            "agreement": self._agreement,
            "flagged": self._flagged,
            "tier_counts": dict(self._tier_counts),
            "terminated": terminated,
            "truncated": truncated,
        }

    def _apply_restoration(self, tier: Tier) -> float:
        """Restore the current view in place and return the compute cost charged.

        Restoration writes back into the working image at the view's
        coordinates, so a later crop sees the restored pixels and the effect
        persists the way it would in a real pipeline.

        Tier 3 additionally generates one candidate per configured seed,
        classifies each, and scores agreement -- the reliability signal of spec
        section 3. Low agreement means the generative model invented detail
        rather than recovering it.
        """
        restorer = self.config.restorers[tier]
        view_pixels = np.ascontiguousarray(self._view.apply(self._image))
        tier_cost = float(self.config.tier_costs[tier])
        classify_cost = action_cost(self._resolution, self.config.base_resolution)

        if tier is Tier.GENERATIVE and hasattr(restorer, "restore_multi"):
            seeds = self.config.consistency_seeds
            candidates = restorer.restore_multi(view_pixels, seeds=seeds)
            predictions = [
                self.predictor.predict_view(c.image, self._resolution) for c in candidates
            ]
            assert self._last is not None
            consistency = score_consistency(
                self._last.prob,
                [p.prob for p in predictions],
                agreement_threshold=self.config.consistency_threshold,
            )
            self._agreement = consistency.agreement
            self._flagged = consistency.flagged
            chosen_image = candidates[0].image
            self._last = predictions[0]
            # One restoration call plus one classifier pass per candidate.
            cost = tier_cost + classify_cost * len(seeds)
        else:
            result = restorer.restore(view_pixels, seed=self._steps)
            chosen_image = result.image
            self._last = self.predictor.predict_view(chosen_image, self._resolution)
            cost = tier_cost + classify_cost

        self._image[
            self._view.top : self._view.top + self._view.height,
            self._view.left : self._view.left + self._view.width,
        ] = chosen_image
        self._tier = max(self._tier, tier)
        self._tier_counts[tier.name] = self._tier_counts.get(tier.name, 0) + 1
        self._total_cost += cost
        return cost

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
        self._index = index

        image = load_image(Path(sample.path))
        if self.config.degrade_axis is not None and self.config.degrade_severity > 0:
            image = degrade(
                image,
                self.config.degrade_axis,
                self.config.degrade_severity,
                int(self.np_random.integers(2**31 - 1)),
            )
        # Writable: restoration writes restored pixels back into this buffer.
        self._image = np.ascontiguousarray(image)
        self._label = int(sample.label)
        height, width = image.shape[:2]
        self._view = CropBox(left=0, top=0, width=width, height=height)
        self._tier = Tier.NONE
        self._agreement = 1.0
        self._flagged = False
        self._tier_counts = {}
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

        if decoded.kind is ActionKind.RESTORE:
            assert decoded.tier is not None
            cost = self._apply_restoration(decoded.tier)
        else:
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
