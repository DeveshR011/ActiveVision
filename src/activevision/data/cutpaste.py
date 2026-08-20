"""CutPaste/DRAEM-style synthetic defect synthesis.

Spec section 4.2. MVTec AD's ``train/`` split contains only normal images, so a
supervised binary classifier has no positive training examples as the dataset
ships. This module manufactures them by pasting perturbed patches back onto
good images, producing an honest mask: no pixel changes outside it.
"""
from __future__ import annotations

import cv2
import numpy as np

_MIN_AREA_FRACTION = 0.002
_MAX_AREA_FRACTION = 0.05

# One scalar controls how hard the synthetic task is. 1.0 reproduces the
# original generator; lower values shrink the pasted defect and mute its
# contrast, both monotonically.
#
# This exists because a pretrained backbone can saturate the easy version of
# this task -- every method ties near 1.00 and the comparison measures nothing.
# Keeping difficulty on a single monotone axis makes the search for a
# discriminative setting one-dimensional and reproducible.
DEFAULT_DIFFICULTY = 1.0


def _random_patch(
    image: np.ndarray, rng: np.random.Generator, height: int, width: int
) -> np.ndarray:
    """Copy a random same-sized patch from elsewhere in the image."""
    max_top = max(0, image.shape[0] - height)
    max_left = max(0, image.shape[1] - width)
    top = int(rng.integers(0, max_top + 1))
    left = int(rng.integers(0, max_left + 1))
    return image[top : top + height, left : left + width].copy()


def synthesize_defect(
    image: np.ndarray,
    rng: np.random.Generator,
    difficulty: float = DEFAULT_DIFFICULTY,
) -> tuple[np.ndarray, np.ndarray]:
    """Paste a perturbed patch onto a good image and return the mask.

    Args:
        image: Clean ``uint8`` image of shape ``(H, W, 3)``, RGB.
        rng: A local generator from :func:`activevision.seeding.new_rng`.
        difficulty: Scales defect size and contrast together. ``1.0`` is the
            original generator; smaller values make the task harder. Must lie in
            ``(0, 1]``.

    Returns:
        ``(defective_image, mask)``. The mask is ``uint8 (H, W)`` valued in
        ``{0, 255}``, and every changed pixel lies inside it.
    """
    if not 0.0 < difficulty <= 1.0:
        raise ValueError(f"difficulty must lie in (0, 1], got {difficulty}")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected uint8 (H, W, 3), got {image.dtype} {image.shape}")

    height, width = image.shape[:2]
    area = height * width
    # Area scales with difficulty^2 so the defect's *linear* size scales with
    # difficulty -- halving the scalar halves the visible width, which is the
    # intuitive meaning and keeps the axis perceptually smooth.
    scale = difficulty * difficulty
    target_area = (
        float(rng.uniform(_MIN_AREA_FRACTION, _MAX_AREA_FRACTION)) * area * scale
    )
    aspect = float(rng.uniform(0.3, 3.0))
    patch_height = int(np.clip(round((target_area * aspect) ** 0.5), 3, height))
    patch_width = int(np.clip(round((target_area / aspect) ** 0.5), 3, width))

    top = int(rng.integers(0, max(1, height - patch_height + 1)))
    left = int(rng.integers(0, max(1, width - patch_width + 1)))

    patch = _random_patch(image, rng, patch_height, patch_width)
    # Perturb: colour jitter plus a brightness shift, so the paste is visible
    # even when the source region resembles the destination region.
    jitter = rng.normal(0.0, 28.0 * difficulty, size=(1, 1, 3)).astype(np.float32)
    shift = (
        float(rng.choice([-1.0, 1.0]))
        * float(rng.uniform(35.0, 90.0))
        * difficulty
    )
    patch = np.clip(patch.astype(np.float32) + jitter + shift, 0, 255).astype(np.uint8)

    # An irregular blob inside the patch rectangle, so masks are not all boxes.
    blob = np.zeros((patch_height, patch_width), dtype=np.uint8)
    centre = (patch_width // 2, patch_height // 2)
    axes = (max(1, patch_width // 2), max(1, patch_height // 2))
    angle = float(rng.uniform(0, 180))
    cv2.ellipse(blob, centre, axes, angle, 0, 360, color=255, thickness=-1)

    defective = image.copy()
    region = defective[top : top + patch_height, left : left + patch_width]
    region[blob > 0] = patch[blob > 0]

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[top : top + patch_height, left : left + patch_width] = blob

    # Keep the mask honest even where the paste happened to be a no-op.
    changed = (defective != image).any(axis=2)
    mask[~changed] = 0
    if mask.max() == 0:
        # Degenerate case: force a visible defect so the label is never a lie.
        patch_slice = (slice(top, top + 3), slice(left, left + 3))
        mask[patch_slice] = 255
        defective[patch_slice] = 255 - image[patch_slice]
    return defective, mask
