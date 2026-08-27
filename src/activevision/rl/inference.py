"""The inference seam between environments and the classifier.

Spec section 10.1 is explicit that the highest-leverage parallelisation decision
in this project is separating environment parallelism from model inference: if
each ``SubprocVecEnv`` worker loads its own copy of the CNN onto the GPU, N envs
means N times the VRAM and you OOM at 3-4 envs on a 6 GB card.

This module is that separation, introduced now while there is one environment,
so adding batched shared inference later is a change *here* and nowhere else.
:class:`LocalPredictor` is the direct implementation used with
``DummyVecEnv``; a batching or cross-process implementation satisfies the same
:class:`ViewPredictor` protocol and the environment code does not change.

Windows makes this sharper than the spec assumes: multiprocessing spawns rather
than forks, so every worker re-imports torch from scratch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np
import torch

from activevision.calibration import IDENTITY, Calibration
from activevision.data.mvtec import to_tensor
from activevision.models.classifier import ClassifierRunner


@dataclass(frozen=True)
class ViewPrediction:
    """The classifier's response for one view: the RL observation, spec section 2."""

    prob: float
    confidence: float
    embedding: np.ndarray
    calibration: "Calibration" = field(default_factory=lambda: IDENTITY)

    def __post_init__(self) -> None:
        if not np.isfinite(self.prob) or not 0.0 <= self.prob <= 1.0:
            raise ValueError(f"prob must be finite and lie in [0, 1], got {self.prob}")
        if not np.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be finite and lie in [0, 1], got {self.confidence}"
            )
        embedding = np.asarray(self.embedding)
        if embedding.ndim != 1:
            raise ValueError(
                f"embedding must be one-dimensional, got {embedding.shape}"
            )
        if not np.all(np.isfinite(embedding)):
            raise ValueError("embedding contains NaN or infinity")

    @property
    def label(self) -> int:
        """The predicted class under the fitted decision rule.

        This feeds the environment's correct/incorrect reward, so it is the
        single most consequential threshold in the project: an uncalibrated one
        teaches the policy the wrong objective, and the Pareto sweep costs
        ~6.6 h per category-seed to discover that.
        """
        return int(self.calibration.predict(np.asarray([self.prob]))[0])

    @property
    def entropy(self) -> float:
        """Binary entropy in nats. High means the classifier is undecided."""
        p = float(np.clip(self.prob, 1e-7, 1 - 1e-7))
        return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


class ViewPredictor(Protocol):
    """What an environment needs from a classifier, and nothing more."""

    @property
    def embedding_dim(self) -> int:
        """Width of the embedding in every :class:`ViewPrediction`."""
        ...

    def predict_view(self, view: np.ndarray, resolution: int) -> ViewPrediction:
        """Classify one ``uint8 (H, W, 3)`` view resized to ``resolution``."""
        ...


def _validate_request(view: np.ndarray, resolution: int) -> None:
    """Validate the shared single/batched inference request contract."""
    if view.dtype != np.uint8 or view.ndim != 3 or view.shape[2] != 3:
        raise ValueError(f"expected uint8 (H, W, 3), got {view.dtype} {view.shape}")
    if view.shape[0] == 0 or view.shape[1] == 0:
        raise ValueError(f"view must have non-zero height and width, got {view.shape}")
    if resolution < 1:
        raise ValueError(f"resolution must be positive, got {resolution}")


class LocalPredictor:
    """Direct, single-view inference against a resident classifier.

    Correct and simple for ``DummyVecEnv``. Replace with a batching
    implementation before scaling to ``SubprocVecEnv``; the environment does not
    need to know which it is talking to.
    """

    def __init__(
        self, runner: ClassifierRunner, calibration: Calibration = IDENTITY
    ) -> None:
        self._runner = runner
        self._embedding_dim = int(runner.model.embedding_dim)
        self.calibration = calibration

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def predict_view(self, view: np.ndarray, resolution: int) -> ViewPrediction:
        """Resize one view to ``resolution`` and classify it."""
        _validate_request(view, resolution)
        resized = cv2.resize(
            view, (resolution, resolution), interpolation=cv2.INTER_AREA
        )
        prediction = self._runner.predict(torch.stack([to_tensor(resized)]))
        return ViewPrediction(
            prob=float(prediction.prob[0]),
            confidence=float(prediction.confidence[0]),
            embedding=prediction.embedding[0].astype(np.float32),
            calibration=self.calibration,
        )


class ConstantPredictor:
    """A deterministic stand-in used by tests and scripted-policy rollouts.

    Spec section 11.2 asks for a scripted-policy rollout that confirms the loop
    connects before any GPU-hours are spent. That check is only meaningful if it
    does not itself depend on a trained model.
    """

    def __init__(self, prob: float = 0.5, embedding_dim: int = 8) -> None:
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"prob must lie in [0, 1], got {prob}")
        if embedding_dim < 1:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        self._prob = float(prob)
        self._embedding_dim = int(embedding_dim)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def predict_view(self, view: np.ndarray, resolution: int) -> ViewPrediction:
        return ViewPrediction(
            prob=self._prob,
            confidence=max(self._prob, 1.0 - self._prob),
            embedding=np.zeros(self._embedding_dim, dtype=np.float32),
        )


class BatchedPredictor:
    """Classifies many views in one forward pass (spec section 10.1).

    Spec section 10.1 calls separating environment parallelism from model
    inference the single highest-leverage decision in the project, and the
    measured numbers back it: MobileNetV3-Small runs at 6.13 ms/img at batch 1
    but 0.68 ms/img at batch 8, a ~9x throughput difference. One resident model
    serving N environments also keeps VRAM flat, instead of the N-copies trap
    that OOMs a 6 GB card at three or four workers.

    Views are grouped by resolution before batching, because a batch has to
    share a tensor shape. Callers get results back in their original order.
    """

    def __init__(
        self,
        runner: ClassifierRunner,
        max_batch: int = 32,
        calibration: Calibration = IDENTITY,
    ) -> None:
        if max_batch < 1:
            raise ValueError(f"max_batch must be at least 1, got {max_batch}")
        self._runner = runner
        self._embedding_dim = int(runner.model.embedding_dim)
        self.max_batch = max_batch
        self.calibration = calibration
        self.batches_run = 0
        self.views_classified = 0

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def predict_view(self, view: np.ndarray, resolution: int) -> ViewPrediction:
        """Single-view path, so this satisfies :class:`ViewPredictor` too."""
        return self.predict_views([view], [resolution])[0]

    def predict_views(
        self, views: list[np.ndarray], resolutions: list[int]
    ) -> list[ViewPrediction]:
        """Classify many views, grouped by resolution, in as few passes as possible.

        Args:
            views: ``uint8 (H, W, 3)`` arrays. Sizes may differ.
            resolutions: One target resolution per view.

        Returns:
            Predictions in the same order as ``views``.
        """
        if len(views) != len(resolutions):
            raise ValueError(
                f"views and resolutions must be the same length, got "
                f"{len(views)} and {len(resolutions)}"
            )
        if not views:
            return []

        by_resolution: dict[int, list[int]] = {}
        for index, (view, resolution) in enumerate(zip(views, resolutions)):
            _validate_request(view, int(resolution))
            by_resolution.setdefault(int(resolution), []).append(index)

        results: list[ViewPrediction | None] = [None] * len(views)
        for resolution, indices in by_resolution.items():
            for start in range(0, len(indices), self.max_batch):
                chunk = indices[start : start + self.max_batch]
                tensor = torch.stack(
                    [
                        to_tensor(
                            cv2.resize(
                                views[i],
                                (resolution, resolution),
                                interpolation=cv2.INTER_AREA,
                            )
                        )
                        for i in chunk
                    ]
                )
                prediction = self._runner.predict(tensor)
                self.batches_run += 1
                self.views_classified += len(chunk)
                for position, index in enumerate(chunk):
                    results[index] = ViewPrediction(
                        prob=float(prediction.prob[position]),
                        confidence=float(prediction.confidence[position]),
                        embedding=prediction.embedding[position].astype(np.float32),
                        calibration=self.calibration,
                    )

        assert all(r is not None for r in results)
        return [r for r in results if r is not None]
