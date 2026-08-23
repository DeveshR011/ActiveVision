"""Calibrated image degradation along five independent axes.

Spec section 4.3. Severity is an integer 0-5 where 0 is exactly the identity
function. Parameter ladders are chosen so that PSNR against the clean original
decreases monotonically in severity -- a property the tests enforce, because a
severity scale that is not monotone silently invalidates every quality-regime
experiment downstream.

This module exists in Step 1 because MVTec AD images are clean studio
photographs with nothing to restore; without controlled degradation the entire
Tier 2/3 restoration branch has no input distribution to act on.

**Severity is resolution-relative.** The ladders below are calibrated for an
image whose native size is :data:`REFERENCE_NATIVE_SIZE` and which is resized to
:data:`REFERENCE_WORKING_SIZE` before the classifier sees it. Degradation is
applied at native resolution -- it must be, because the agent's whole premise is
that a tight crop recovers detail the full frame has lost, and that only holds
if the damage lives in native pixels. But a sigma fixed in native pixels means
wildly different damage after the resize: sigma 4.6 on a 256px source is sigma
2.3 at 128, while the same sigma on a 1024px MVTec image is sigma 0.58 -- four
times milder. Measured on real MVTec ``screw``, severity 4 blur left AUROC at
1.000; the severity carrying +38.8 pp of headroom on the synthetic stand-in had
silently become a no-op.

:func:`resolution_scale` converts a (native, working) size pair into a
multiplier that each ladder applies according to its own physics: blur and
noise sigmas scale linearly, the downsample ratio scales inversely, JPEG is
encoded on a shrunk grid so its 8x8 blocks stay 8x8 in working pixels, and
lowlight is left alone because a gain is already resolution-invariant. The
reference pair returns exactly ``1.0``, so results measured at 256/128 are
unchanged.
"""
from __future__ import annotations

import cv2
import numpy as np

from activevision.seeding import new_rng

AXES: tuple[str, ...] = ("blur", "downsample", "noise", "jpeg", "lowlight")
MAX_SEVERITY: int = 5

# The geometry the ladders were calibrated against: a 256px source resized to
# 128px for the classifier. Every other geometry is expressed relative to it.
REFERENCE_NATIVE_SIZE: int = 256
REFERENCE_WORKING_SIZE: int = 128

# Index 0 of each ladder corresponds to severity 1.
_BLUR_SIGMA: tuple[float, ...] = (0.7, 1.3, 2.1, 3.2, 4.6)
_DOWNSAMPLE_SCALE: tuple[float, ...] = (0.65, 0.45, 0.30, 0.20, 0.12)
_NOISE_SIGMA: tuple[float, ...] = (5.0, 10.0, 17.0, 26.0, 38.0)
_JPEG_QUALITY: tuple[int, ...] = (60, 42, 30, 20, 12)
_LOWLIGHT_GAIN: tuple[float, ...] = (0.62, 0.46, 0.33, 0.22, 0.14)


def resolution_scale(native_size: int, working_size: int) -> float:
    """How much stronger a degradation must be to survive the resize intact.

    Args:
        native_size: Shorter side of the image as degradation sees it.
        working_size: Side length the classifier finally consumes.

    Returns:
        ``1.0`` for the reference geometry, ``4.0`` for a 1024px image resized
        to 128px. Pass the result to :func:`degrade` as ``scale``.
    """
    if native_size <= 0 or working_size <= 0:
        raise ValueError(
            f"sizes must be positive, got native={native_size} working={working_size}"
        )
    reference_ratio = REFERENCE_NATIVE_SIZE / REFERENCE_WORKING_SIZE
    return (native_size / working_size) / reference_ratio


def _validate(image: np.ndarray, axis: str, severity: int) -> None:
    if image.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {image.shape}")
    if axis not in AXES:
        raise ValueError(f"unknown axis {axis!r}; expected one of {AXES}")
    if not 0 <= severity <= MAX_SEVERITY:
        raise ValueError(f"severity must be in [0, {MAX_SEVERITY}], got {severity}")


def _blur(
    image: np.ndarray, level: int, rng: np.random.Generator, scale: float
) -> np.ndarray:
    # A blur radius is a length, so it scales linearly with resolution.
    sigma = _BLUR_SIGMA[level] * scale
    return cv2.GaussianBlur(image, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)


def _downsample(
    image: np.ndarray, level: int, rng: np.random.Generator, scale: float
) -> np.ndarray:
    height, width = image.shape[:2]
    # What destroys information is the absolute pixel count of the intermediate,
    # not its ratio to the source: 0.12 of a 1024px image is 123px and survives
    # the resize to 128 almost untouched, while 0.12 of a 256px image is 30px
    # and is devastating. Dividing by the scale holds the intermediate at a
    # constant size relative to the working resolution.
    factor = _DOWNSAMPLE_SCALE[level] / scale
    small = cv2.resize(
        image,
        (max(1, int(width * factor)), max(1, int(height * factor))),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


def _noise(
    image: np.ndarray, level: int, rng: np.random.Generator, scale: float
) -> np.ndarray:
    # Averaging k*k native pixels into one working pixel divides noise sigma by
    # k, so the native sigma is multiplied by the same factor to leave a
    # constant amount standing after the resize.
    sigma = _NOISE_SIGMA[level] * scale
    work = image.astype(np.float32)
    # Signal-dependent shot noise, then signal-independent read noise.
    shot_scale = max(1.0, 900.0 / (sigma * sigma))
    work = rng.poisson(np.clip(work, 0, None) * shot_scale).astype(np.float32) / shot_scale
    work = work + rng.normal(0.0, sigma, size=work.shape).astype(np.float32)
    return np.clip(work, 0, 255).astype(np.uint8)


def _jpeg(
    image: np.ndarray, level: int, rng: np.random.Generator, scale: float
) -> np.ndarray:
    # JPEG's block grid is 8x8 pixels by definition; no quality setting makes it
    # coarser. Encoding on a grid shrunk by `scale` and restoring the size
    # afterwards puts the blocks at 8x8 *working* pixels, which is what the
    # reference geometry produced.
    quality = _JPEG_QUALITY[level]
    height, width = image.shape[:2]
    work = image
    if scale > 1.0:
        work = cv2.resize(
            image,
            (max(8, int(width / scale)), max(8, int(height / scale))),
            interpolation=cv2.INTER_AREA,
        )
    bgr = cv2.cvtColor(work, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed to produce a JPEG buffer")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded.shape[:2] != (height, width):
        decoded = cv2.resize(decoded, (width, height), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def _lowlight(
    image: np.ndarray, level: int, rng: np.random.Generator, scale: float
) -> np.ndarray:
    # Deliberately ignores `scale`. Gain is a per-pixel multiplier, so it
    # survives the resize untouched and lowlight is already resolution-
    # invariant: measured at 1024px, severity 4 scores 8.80 dB against a
    # reference target of 8.86. Scaling the read-noise term moved it the wrong
    # way (9.51 dB) because at gain 0.22 the extra noise clips against zero and
    # the asymmetry brightens the image back toward the clean one. The gain
    # term dominates; the noise correction is not worth that distortion.
    del scale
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


def degrade(
    image: np.ndarray, axis: str, severity: int, seed: int, scale: float = 1.0
) -> np.ndarray:
    """Degrade one image along one axis.

    Args:
        image: ``uint8`` array of shape ``(H, W, 3)``, RGB.
        axis: One of :data:`AXES`.
        severity: ``0`` (identity) through :data:`MAX_SEVERITY`.
        seed: Seed for the stochastic axes. Ignored by deterministic axes, but
            required so callers cannot forget it when switching axis.
        scale: Resolution multiplier from :func:`resolution_scale`. The default
            of ``1.0`` reproduces the reference geometry exactly, so existing
            256px-source results are unaffected.

    Returns:
        A new ``uint8`` array of the same shape. The input is never mutated.
    """
    _validate(image, axis, severity)
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}")
    if severity == 0:
        return image.copy()
    rng = new_rng(seed)
    return _DISPATCH[axis](image, severity - 1, rng, scale)


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB. Returns ``inf`` for identical images."""
    if reference.shape != test.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {test.shape}")
    mse = float(np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(255.0**2 / mse))
