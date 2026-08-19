"""Calibrated image degradation along five independent axes.

Spec section 4.3. Severity is an integer 0-5 where 0 is exactly the identity
function. Parameter ladders are chosen so that PSNR against the clean original
decreases monotonically in severity -- a property the tests enforce, because a
severity scale that is not monotone silently invalidates every quality-regime
experiment downstream.

This module exists in Step 1 because MVTec AD images are clean studio
photographs with nothing to restore; without controlled degradation the entire
Tier 2/3 restoration branch has no input distribution to act on.
"""
from __future__ import annotations

import cv2
import numpy as np

from activevision.seeding import new_rng

AXES: tuple[str, ...] = ("blur", "downsample", "noise", "jpeg", "lowlight")
MAX_SEVERITY: int = 5

# Index 0 of each ladder corresponds to severity 1.
_BLUR_SIGMA: tuple[float, ...] = (0.7, 1.3, 2.1, 3.2, 4.6)
_DOWNSAMPLE_SCALE: tuple[float, ...] = (0.65, 0.45, 0.30, 0.20, 0.12)
_NOISE_SIGMA: tuple[float, ...] = (5.0, 10.0, 17.0, 26.0, 38.0)
_JPEG_QUALITY: tuple[int, ...] = (60, 42, 30, 20, 12)
_LOWLIGHT_GAIN: tuple[float, ...] = (0.62, 0.46, 0.33, 0.22, 0.14)


def _validate(image: np.ndarray, axis: str, severity: int) -> None:
    if image.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {image.shape}")
    if axis not in AXES:
        raise ValueError(f"unknown axis {axis!r}; expected one of {AXES}")
    if not 0 <= severity <= MAX_SEVERITY:
        raise ValueError(f"severity must be in [0, {MAX_SEVERITY}], got {severity}")


def _blur(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    sigma = _BLUR_SIGMA[level]
    return cv2.GaussianBlur(image, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)


def _downsample(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    height, width = image.shape[:2]
    scale = _DOWNSAMPLE_SCALE[level]
    small = cv2.resize(
        image,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


def _noise(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    sigma = _NOISE_SIGMA[level]
    work = image.astype(np.float32)
    # Signal-dependent shot noise, then signal-independent read noise.
    shot_scale = max(1.0, 900.0 / (sigma * sigma))
    work = rng.poisson(np.clip(work, 0, None) * shot_scale).astype(np.float32) / shot_scale
    work = work + rng.normal(0.0, sigma, size=work.shape).astype(np.float32)
    return np.clip(work, 0, 255).astype(np.uint8)


def _jpeg(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    quality = _JPEG_QUALITY[level]
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed to produce a JPEG buffer")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def _lowlight(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    gain = _LOWLIGHT_GAIN[level]
    work = image.astype(np.float32) * gain
    # Darker sensors are noisier: read noise grows as the signal shrinks.
    work = work + rng.normal(0.0, 2.0 + 12.0 * (1.0 - gain), size=work.shape).astype(np.float32)
    return np.clip(work, 0, 255).astype(np.uint8)


_DISPATCH = {
    "blur": _blur,
    "downsample": _downsample,
    "noise": _noise,
    "jpeg": _jpeg,
    "lowlight": _lowlight,
}


def degrade(image: np.ndarray, axis: str, severity: int, seed: int) -> np.ndarray:
    """Degrade one image along one axis.

    Args:
        image: ``uint8`` array of shape ``(H, W, 3)``, RGB.
        axis: One of :data:`AXES`.
        severity: ``0`` (identity) through :data:`MAX_SEVERITY`.
        seed: Seed for the stochastic axes. Ignored by deterministic axes, but
            required so callers cannot forget it when switching axis.

    Returns:
        A new ``uint8`` array of the same shape. The input is never mutated.
    """
    _validate(image, axis, severity)
    if severity == 0:
        return image.copy()
    rng = new_rng(seed)
    return _DISPATCH[axis](image, severity - 1, rng)


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB. Returns ``inf`` for identical images."""
    if reference.shape != test.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {test.shape}")
    mse = float(np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(255.0**2 / mse))
