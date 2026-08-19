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
from activevision.seeding import new_rng

OPERATIONS: tuple[str, ...] = ("clahe", "unsharp", "bilateral", "denoise")

# Measured on an RTX 4050 at 128x128, in units of one SmallCNN forward pass:
#   clahe      0.12   unsharp   0.07   bilateral  ~0.1   denoise  29.84
# The spec calls Tier 1 "~free, CPU-feasible". That holds for CLAHE, unsharp,
# and bilateral -- but NOT for cv2.fastNlMeansDenoisingColored, which costs ~30
# forward passes and would make the cheap rung more expensive than Tier 2.
# So "denoise" is opt-in and DEFAULT_OPERATIONS excludes it.
DEFAULT_OPERATIONS: tuple[str, ...] = ("clahe", "unsharp", "bilateral")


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

    operations: tuple[str, ...] = DEFAULT_OPERATIONS
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    unsharp_amount: float = 0.8
    unsharp_sigma: float = 1.2
    denoise_strength: float = 3.0
    bilateral_diameter: int = 5
    bilateral_sigma: float = 40.0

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

    def _bilateral(self, image: np.ndarray) -> np.ndarray:
        """Edge-preserving smoothing. The cheap denoiser, ~0.1 forward passes."""
        return cv2.bilateralFilter(
            image, self.bilateral_diameter, self.bilateral_sigma, self.bilateral_sigma
        )

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """Non-local means. High quality but ~30 forward passes -- opt-in only.

        Including this by default would make Tier 1 cost more than Tier 2 and
        invert the escalation ladder the whole cost-aware premise depends on.
        """
        return cv2.fastNlMeansDenoisingColored(
            image, None, float(self.denoise_strength), float(self.denoise_strength), 7, 21
        )

    def restore(self, image: np.ndarray, seed: int = 0) -> RestorationResult:
        """Apply the configured operations in order.

        ``seed`` is accepted for protocol compatibility and ignored: Tier 1 is
        deterministic, which is part of why it is the cheap rung.
        """
        validate_image(image)
        dispatch = {
            "clahe": self._clahe,
            "unsharp": self._unsharp,
            "bilateral": self._bilateral,
            "denoise": self._denoise,
        }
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


@dataclass(frozen=True)
class StochasticClassicalRestorer:
    """Seed-dependent classical restoration, for consistency work without weights.

    The spec section 3 reliability signal needs a restorer whose output varies
    with the seed -- otherwise every candidate is identical, agreement is
    trivially 1.0, and the experiment measures nothing. Tier 3 diffusion
    provides that variation naturally; this provides it from jittered classical
    parameters instead.

    It exists so the section 7.4 correlation (does low agreement predict
    errors?) can be run when diffusion weights are unreachable. It is **not** a
    substitute for Tier 3: a generative prior can invent structure that was
    never in the image, which is the specific failure the signal is meant to
    catch, and parameter jitter cannot. Results from this path must be reported
    as a stochastic-restoration ablation, never as the diffusion result.
    """

    jitter: float = 0.5
    base: ClassicalRestorer = ClassicalRestorer(operations=("clahe", "unsharp"))

    @property
    def tier(self) -> Tier:
        return Tier.GENERATIVE

    def _variant(self, seed: int) -> ClassicalRestorer:
        rng = new_rng(seed)
        scale = 1.0 + self.jitter * float(rng.uniform(-1.0, 1.0))
        return ClassicalRestorer(
            operations=self.base.operations,
            clahe_clip=max(0.5, self.base.clahe_clip * scale),
            clahe_grid=int(np.clip(round(self.base.clahe_grid * scale), 2, 16)),
            unsharp_amount=max(0.05, self.base.unsharp_amount * scale),
            unsharp_sigma=max(0.3, self.base.unsharp_sigma * scale),
            denoise_strength=max(0.5, self.base.denoise_strength * scale),
        )

    def restore(self, image: np.ndarray, seed: int = 0) -> RestorationResult:
        result = self._variant(seed).restore(image)
        return RestorationResult(
            image=result.image,
            tier=Tier.GENERATIVE,
            seconds=result.seconds,
            seed=seed,
            metadata={"stochastic_classical": True, "jitter": self.jitter},
        )

    def restore_multi(
        self, image: np.ndarray, seeds: tuple[int, ...] = (0, 1, 2)
    ) -> list[RestorationResult]:
        """One candidate per seed, matching the Tier 3 interface."""
        if not seeds:
            raise ValueError("need at least one seed")
        return [self.restore(image, seed=seed) for seed in seeds]
