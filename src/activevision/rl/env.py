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
from activevision.data.degrade import degrade, resolution_scale
from activevision.data.mvtec import load_image
from activevision.data.splits import Sample
from activevision.restoration.base import Restorer, Tier
from activevision.restoration.consistency import score_consistency
from activevision.rl.actions import ActionKind, ActionSpace, DecodedAction, compose_crop
from activevision.rl.inference import ViewPrediction, ViewPredictor
from activevision.rl.reward import (
    RewardConfig,
    action_cost,
    step_reward,
    terminal_reward,
)

# Scalar observation features appended after the embedding. Keep the names in
# order so tests, exported feature schemas, and policy checkpoints can identify
# a field without relying on a magic negative index.
SCALAR_FEATURE_NAMES = (
    "probability",
    "confidence",
    "entropy",
    "steps_fraction",
    "cost_fraction",
    "view_area_fraction",
    "resolution_fraction",
    "tier_fraction",
    "remaining_budget_fraction",
    "remaining_steps_fraction",
    "target_risk",
    "hardware_profile_fraction",
    "human_review_cost",
    "agreement",
    "flagged",
)
N_SCALAR_FEATURES = len(SCALAR_FEATURE_NAMES)


@dataclass(frozen=True)
class ViewRequest:
    """A view awaiting classification, so callers can batch across envs."""

    view: np.ndarray
    resolution: int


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
    tier_costs: dict[Tier, float] = field(
        default_factory=lambda: dict(DEFAULT_TIER_COSTS)
    )
    consistency_seeds: tuple[int, ...] = (0, 1, 2)
    consistency_threshold: float = 0.75
    initial_resolution: int | None = None
    compute_budget: float | None = None
    target_risk: float = 0.10
    human_review_cost: float = 0.50
    hardware_profile: str = "resident"
    restoration_initial_state_only: bool = False

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {self.max_steps}")
        if self.base_resolution not in self.resolution_levels:
            raise ValueError(
                f"base_resolution {self.base_resolution} must appear in "
                f"resolution_levels {self.resolution_levels}"
            )
        if not self.resolution_levels or any(r < 1 for r in self.resolution_levels):
            raise ValueError(
                f"resolution_levels must contain positive values, got {self.resolution_levels}"
            )
        if tuple(sorted(set(self.resolution_levels))) != self.resolution_levels:
            raise ValueError(
                "resolution_levels must be unique and ascending, got "
                f"{self.resolution_levels}"
            )
        if self.min_crop_size < 1:
            raise ValueError(
                f"min_crop_size must be positive, got {self.min_crop_size}"
            )
        for tier in self.restorers:
            if tier not in self.tier_costs:
                raise ValueError(f"no cost configured for restoration tier {tier.name}")
        if not self.consistency_seeds:
            raise ValueError("consistency_seeds must not be empty")
        if not 0.0 <= self.consistency_threshold <= 1.0:
            raise ValueError(
                "consistency_threshold must lie in [0, 1], got "
                f"{self.consistency_threshold}"
            )
        for tier, cost in self.tier_costs.items():
            if not np.isfinite(cost) or cost < 0.0:
                raise ValueError(
                    f"tier cost for {tier.name} must be finite and non-negative, got {cost}"
                )
        if (
            self.initial_resolution is not None
            and self.initial_resolution not in self.resolution_levels
        ):
            raise ValueError(
                f"initial_resolution {self.initial_resolution} must appear in "
                f"resolution_levels {self.resolution_levels}"
            )
        if self.compute_budget is not None:
            if not np.isfinite(self.compute_budget) or self.compute_budget <= 0.0:
                raise ValueError(
                    "compute_budget must be finite and positive, "
                    f"got {self.compute_budget}"
                )
            initial_cost = action_cost(self.start_resolution, self.base_resolution)
            if self.compute_budget < initial_cost:
                raise ValueError(
                    f"compute_budget {self.compute_budget} cannot pay the initial "
                    f"observation cost {initial_cost}"
                )
        if not 0.0 <= self.target_risk <= 1.0:
            raise ValueError(f"target_risk must lie in [0, 1], got {self.target_risk}")
        if not 0.0 <= self.human_review_cost <= 1.0:
            raise ValueError(
                "human_review_cost must lie in [0, 1], "
                f"got {self.human_review_cost}"
            )
        if self.hardware_profile not in {"resident", "swapped"}:
            raise ValueError(
                "hardware_profile must be 'resident' or 'swapped', "
                f"got {self.hardware_profile!r}"
            )

    @property
    def start_resolution(self) -> int:
        """Resolution of the first, mandatory observation.

        Defaults to the CHEAPEST level, not the base level. Starting at base
        billed the agent a full-resolution pass before it was allowed to choose
        anything, while the cascade baseline starts at its cheapest stage and
        exits there -- measured as the cascade matching the agent's accuracy at
        4.5x less compute purely because of that head start. Set this to
        base_resolution explicitly to reproduce the old, handicapped behaviour
        as an ablation.
        """
        if self.initial_resolution is not None:
            return self.initial_resolution
        return min(self.resolution_levels)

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
        ``Box(embedding_dim + 15,)`` of float32 --
        ``[embedding, prob, confidence, entropy, steps_fraction,
        cost_fraction, view_area_fraction, resolution_fraction,
        tier_fraction, remaining_budget_fraction, remaining_steps_fraction,
        target_risk, hardware_profile_fraction, human_review_cost, agreement,
        flagged]``. The last two are the spec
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
        # Embeddings are unconstrained model activations, but they are emitted
        # as float32 and must be finite. Using the dtype's exact finite limits
        # states that contract without Gym's misleading +/-infinity warning.
        # Every appended state feature is normalised into [0, 1].
        float32 = np.finfo(np.float32)
        self.observation_space = spaces.Box(
            low=np.concatenate(
                [
                    np.full(self.predictor.embedding_dim, float32.min, np.float32),
                    np.zeros(N_SCALAR_FEATURES, np.float32),
                ]
            ),
            high=np.concatenate(
                [
                    np.full(self.predictor.embedding_dim, float32.max, np.float32),
                    np.ones(N_SCALAR_FEATURES, np.float32),
                ]
            ),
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
                + pass_cost
                * (len(self.config.consistency_seeds) if tier is Tier.GENERATIVE else 1)
                for tier in self.config.restoration_tiers
            ),
            default=0.0,
        )
        self._max_cost = pass_cost + self.config.max_steps * max(
            pass_cost, worst_restoration
        )
        self._budget_limit = float(
            self.config.compute_budget
            if self.config.compute_budget is not None
            else self._max_cost
        )

        self._image: np.ndarray = np.zeros((1, 1, 3), dtype=np.uint8)
        self._label: int = 0
        self._index: int = 0
        self._view: CropBox = CropBox(0, 0, 1, 1)
        self._resolution_index: int = 0
        self._steps: int = 0
        self._total_cost: float = 0.0
        self._last: ViewPrediction | None = None
        self._tier: Tier = Tier.NONE
        self._agreement: float = 1.0
        self._flagged: bool = False
        self._tier_counts: dict[str, int] = {}
        self._pixels_processed: int = 0
        self._viewed: np.ndarray | None = None
        self._pending: DecodedAction | None = None
        self._pending_cost: float | None = None
        self._visited_views: set[tuple[tuple[int, int, int, int], int]] = set()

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
                min(1.0, self._total_cost / max(1e-9, self._budget_limit)),
                (self._view.width * self._view.height) / float(width * height),
                self._resolution / float(max(self.config.resolution_levels)),
                # The agent must know how far up the restoration ladder it has
                # already climbed, or it cannot learn when escalating is futile.
                float(self._tier) / float(Tier.GENERATIVE),
                self.remaining_budget / max(1e-9, self._budget_limit),
                max(0.0, (self.config.max_steps - self._steps) / self.config.max_steps),
                self.config.target_risk,
                0.0 if self.config.hardware_profile == "resident" else 1.0,
                self.config.human_review_cost,
                # The reliability signal (spec section 3), exposed to the policy
                # so it can learn to stop rather than trust an invented detail.
                self._agreement,
                float(self._flagged),
            ],
            dtype=np.float32,
        )
        return np.concatenate([self._last.embedding.astype(np.float32), scalars])

    def _mark_viewed(self) -> None:
        """Record which pixels of the original frame this view covers.

        Spec section 6 asks for '% pixels inspected'. It is the union of the
        regions actually looked at, not the sum -- re-examining the same crop
        twice inspects no new pixels, and summing would let a dithering policy
        report better coverage than a decisive one.
        """
        if self._viewed is None:
            return
        self._viewed[
            self._view.top : self._view.top + self._view.height,
            self._view.left : self._view.left + self._view.width,
        ] = True

    def _classify_current_view(self) -> float:
        """Run the predictor on the current view and charge its compute cost."""
        view = np.ascontiguousarray(self._view.apply(self._image))
        self._last = self.predictor.predict_view(view, self._resolution)
        cost = action_cost(self._resolution, self.config.base_resolution)
        self._total_cost += cost
        self._pixels_processed += self._resolution * self._resolution
        self._mark_viewed()
        return cost

    def _info(
        self, terminated: bool = False, truncated: bool = False
    ) -> dict[str, object]:
        assert self._last is not None
        return {
            "index": self._index,
            "steps": self._steps,
            "total_cost": self._total_cost,
            "compute_budget": self._budget_limit,
            "remaining_budget": self.remaining_budget,
            "target_risk": self.config.target_risk,
            "human_review_cost": self.config.human_review_cost,
            "hardware_profile": self.config.hardware_profile,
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
            "pixels_processed": self._pixels_processed,
            "pixel_fraction_inspected": self.pixel_fraction_inspected,
            "action_mask": self.action_masks().tolist(),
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
                self.predictor.predict_view(c.image, self._resolution)
                for c in candidates
            ]
            assert self._last is not None
            consistency = score_consistency(
                self._last.prob,
                [p.prob for p in predictions],
                agreement_threshold=self.config.consistency_threshold,
                calibration=self._last.calibration,
            )
            self._agreement = consistency.agreement
            self._flagged = consistency.flagged
            chosen_image = candidates[0].image
            self._last = predictions[0]
            # The calibrated tier price measures this whole restore_multi call.
            # Only classifier inference is billed once per candidate here.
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
        self._pixels_processed += self._resolution * self._resolution
        self._mark_viewed()
        self._tier = max(self._tier, tier)
        self._tier_counts[tier.name] = self._tier_counts.get(tier.name, 0) + 1
        self._total_cost += cost
        return cost

    @property
    def pixel_fraction_inspected(self) -> float:
        """Union of viewed regions as a fraction of the original frame."""
        if self._viewed is None or self._viewed.size == 0:
            return 0.0
        return float(self._viewed.mean())

    @property
    def remaining_budget(self) -> float:
        """Compute budget still available in base-forward-pass units."""
        return max(0.0, self._budget_limit - self._total_cost)

    def estimated_action_cost(self, action: int) -> float:
        """Cost that an action would charge from the current state."""
        decoded = self.actions.decode(action)
        if decoded.kind is ActionKind.STOP:
            return 0.0
        if decoded.kind is ActionKind.SET_RESOLUTION:
            assert decoded.resolution_index is not None
            resolution = self.actions.resolution_levels[decoded.resolution_index]
            return action_cost(resolution, self.config.base_resolution)
        classify_cost = action_cost(self._resolution, self.config.base_resolution)
        if decoded.kind is ActionKind.CROP:
            return classify_cost
        assert decoded.tier is not None
        count = len(self.config.consistency_seeds) if decoded.tier is Tier.GENERATIVE else 1
        return self.config.tier_costs[decoded.tier] + count * classify_cost

    def action_masks(self) -> np.ndarray:
        """Return actions that add information and fit the remaining budget.

        The method name follows ``sb3-contrib``'s MaskablePPO contract. STOP is
        always available. The mask blocks repeated view/resolution pairs,
        restoration tiers that have already been reached, and actions whose
        measured cost exceeds the remaining budget.
        """
        mask = np.ones(self.actions.n_actions, dtype=bool)
        for action in range(1, self.actions.n_actions):
            decoded = self.actions.decode(action)
            if self.estimated_action_cost(action) > self.remaining_budget + 1e-12:
                mask[action] = False
                continue
            if decoded.kind is ActionKind.CROP:
                assert decoded.preset_id is not None
                candidate = compose_crop(self._view, self.grid, decoded.preset_id)
                key = (candidate.as_tuple(), self._resolution)
                mask[action] = candidate != self._view and key not in self._visited_views
            elif decoded.kind is ActionKind.SET_RESOLUTION:
                assert decoded.resolution_index is not None
                resolution = self.actions.resolution_levels[decoded.resolution_index]
                key = (self._view.as_tuple(), resolution)
                mask[action] = resolution != self._resolution and key not in self._visited_views
            elif decoded.kind is ActionKind.RESTORE:
                assert decoded.tier is not None
                mask[action] = (
                    decoded.tier > self._tier
                    and self._tier_counts.get(decoded.tier.name, 0) == 0
                    and (
                        not self.config.restoration_initial_state_only
                        or self._steps == 0
                    )
                )
        return mask

    # -- gymnasium API --------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Start a new episode on one image.

        The initial full-image observation costs one forward pass and is
        charged, so the agent's total cost stays directly comparable to the
        Baseline A denominator measured in Step 1.
        """
        self._prepare_episode(seed=seed, options=options)
        request = self._reset_request()
        self._last = self.predictor.predict_view(request.view, request.resolution)
        self._charge_view()
        return self._observe(), self._info()

    def _prepare_episode(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> None:
        """Load an image and reset all per-episode state, without classifying."""
        super().reset(seed=seed)
        if options and "index" in options:
            raw_index = options["index"]
            if not isinstance(raw_index, (int, np.integer)):
                raise TypeError(f"reset index must be an integer, got {raw_index!r}")
            index = int(raw_index)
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
            # Scaled against base_resolution, not whatever resolution level the
            # agent currently sits at: the degradation happened at capture
            # time, before any action was taken.
            image = degrade(
                image,
                self.config.degrade_axis,
                self.config.degrade_severity,
                int(self.np_random.integers(2**31 - 1)),
                scale=resolution_scale(
                    min(image.shape[:2]), self.config.base_resolution
                ),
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
            self.config.start_resolution
        )
        self._steps = 0
        self._total_cost = 0.0
        self._pixels_processed = 0
        self._viewed = np.zeros((height, width), dtype=bool)
        self._pending = None
        self._pending_cost = None
        self._visited_views = set()

    def reset_begin(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> ViewRequest:
        """Set up a new episode and return its initial view, unclassified.

        Paired with :meth:`reset_finish` so a vectorised env can batch the
        initial observations of several environments. Without this split an
        auto-reset issues one unbatched forward pass per environment, which
        defeats the batching precisely when episodes end often -- and STOP is a
        legal first action, so they do.
        """
        self._prepare_episode(seed=seed, options=options)
        return self._reset_request()

    def reset_finish(
        self, prediction: ViewPrediction
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Complete the reset begun by :meth:`reset_begin`."""
        self._last = prediction
        self._charge_view()
        return self._observe(), self._info()

    def _reset_request(self) -> ViewRequest:
        return ViewRequest(
            view=np.ascontiguousarray(self._view.apply(self._image)),
            resolution=self._resolution,
        )

    def _charge_view(self) -> None:
        """Bill the compute for the view just classified."""
        self._total_cost += action_cost(self._resolution, self.config.base_resolution)
        self._pixels_processed += self._resolution * self._resolution
        self._mark_viewed()
        self._visited_views.add((self._view.as_tuple(), self._resolution))

    def begin_step(self, action: int) -> ViewRequest | None:
        """Apply an action's state change and return the view needing classification.

        Split out of :meth:`step` so a vectorised env can collect one request
        per environment and satisfy them all in a single batched forward pass
        (spec section 10.1). Returns ``None`` when no batched classification is
        needed: STOP produces no new view, and restoration classifies its own
        candidates internally because it is gated and rare by design.
        """
        decoded = self.actions.decode(action)
        self._pending = decoded

        if decoded.kind is ActionKind.STOP:
            return None

        if decoded.kind is ActionKind.RESTORE:
            assert decoded.tier is not None
            self._pending_cost = self._apply_restoration(decoded.tier)
            return None

        if decoded.kind is ActionKind.CROP:
            assert decoded.preset_id is not None
            self._view = compose_crop(self._view, self.grid, decoded.preset_id)
        elif decoded.kind is ActionKind.SET_RESOLUTION:
            assert decoded.resolution_index is not None
            self._resolution_index = decoded.resolution_index

        self._pending_cost = None
        return ViewRequest(
            view=np.ascontiguousarray(self._view.apply(self._image)),
            resolution=self._resolution,
        )

    def finish_step(
        self, prediction: ViewPrediction | None
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        """Complete the step begun by :meth:`begin_step`.

        Args:
            prediction: The classifier's answer to the :class:`ViewRequest`, or
                ``None`` when ``begin_step`` returned ``None``.
        """
        assert self._pending is not None, "finish_step called before begin_step"
        decoded, self._pending = self._pending, None
        reward_config = self.config.reward

        if decoded.kind is ActionKind.STOP:
            assert self._last is not None
            correct = self._last.label == self._label
            return (
                self._observe(),
                terminal_reward(correct, reward_config),
                True,
                False,
                self._info(terminated=True),
            )

        if prediction is not None:
            self._last = prediction
            cost = action_cost(self._resolution, self.config.base_resolution)
            self._total_cost += cost
            self._pixels_processed += self._resolution * self._resolution
            self._mark_viewed()
            self._visited_views.add((self._view.as_tuple(), self._resolution))
        else:
            assert self._pending_cost is not None, "restoration recorded no cost"
            cost = self._pending_cost
        self._pending_cost = None

        self._steps += 1
        reward = step_reward(cost, reward_config)

        truncated = self._steps >= self.config.max_steps
        if truncated:
            assert self._last is not None
            correct = self._last.label == self._label
            reward += terminal_reward(correct, reward_config, timed_out=True)

        return (
            self._observe(),
            reward,
            False,
            truncated,
            self._info(truncated=truncated),
        )

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        """Apply one action.

        STOP terminates and pays the outcome. Any other action pays its compute
        cost and re-classifies the new view. Exhausting ``max_steps`` truncates
        and pays the outcome plus the timeout penalty, so stalling is never a
        way to avoid being judged.

        This is exactly ``begin_step`` then ``finish_step``; the split exists so
        a vectorised env can batch the middle.
        """
        request = self.begin_step(action)
        prediction = (
            None
            if request is None
            else self.predictor.predict_view(request.view, request.resolution)
        )
        return self.finish_step(prediction)
