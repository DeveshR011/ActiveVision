"""Tier 1: classical restoration (spec section 3).

CLAHE, unsharp masking, and denoising. Effectively free, CPU-feasible, fully
deterministic. This is the cheap default the agent may use freely, and it is
the bottom rung that gives the cost gradient something to start from.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from activevision.restoration.base import RestorationResult, Tier, validate_image

OPERATIONS: tuple[str, ...] = ("clahe", "unsharp", "denoise")


@dataclass(frozen=True)
class ClassicalRestorer:
    """Deterministic classical enhancement.

    Args:
        operations: Which operations to apply, in order.
        clahe_clip: CLAHE contrast-clipping limit.
        clahe_grid: CLAHE tile grid side.
        unsharp_amount: Strength of the unsharp mask.
        unsharp_sigma: Gaussian sigma for the unsharp mask.
        denoise_strength: Non-local-means filter strength.
    """

    operations: tuple[str, ...] = OPERATIONS
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    unsharp_amount: float = 0.8
    unsharp_sigma: float = 1.2
    denoise_strength: float = 3.0

    def __post_init__(self) -> None:
        unknown = set(self.operations) - set(OPERATIONS)
        if unknown:
            raise ValueError(f"unknown operations {sorted(unknown)}; expected {OPERATIONS}")

    @property
    def tier(self) -> Tier:
        return Tier.CLASSICAL

    def _clahe(self, image: np.ndarray) -> np.ndarray:
        """Contrast-limited adaptive histogram equalisation on luminance only."""
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip, tileGridSize=(self.clahe_grid, self.clahe_grid)
        )
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    def _unsharp(self, image: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(image, ksize=(0, 0), sigmaX=self.unsharp_sigma)
        sharpened = cv2.addWeighted(
            image.astype(np.float32),
            1.0 + self.unsharp_amount,
            blurred.astype(np.float32),
            -self.unsharp_amount,
            0.0,
        )
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoisingColored(
            image, None, float(self.denoise_strength), float(self.denoise_strength), 7, 21
        )

    def restore(self, image: np.ndarray, seed: int = 0) -> RestorationResult:
        """Apply the configured operations in order.

        ``seed`` is accepted for protocol compatibility and ignored: Tier 1 is
        deterministic, which is part of why it is the cheap rung.
        """
        validate_image(image)
        dispatch = {"clahe": self._clahe, "unsharp": self._unsharp, "denoise": self._denoise}
        started = time.perf_counter()
        out = image.copy()
        for operation in self.operations:
            out = dispatch[operation](out)
        return RestorationResult(
            image=out,
            tier=Tier.CLASSICAL,
            seconds=time.perf_counter() - started,
            seed=None,
            metadata={"operations": list(self.operations)},
        )
