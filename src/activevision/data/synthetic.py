"""A stand-in dataset byte-compatible with the MVTec AD layout.

MVTec AD is registration- and licence-gated and cannot be fetched
automatically. This generator lets every test and the whole preflight path run
today. Switching to the real dataset changes one config path and no code.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from activevision.data.cutpaste import synthesize_defect
from activevision.seeding import new_rng


def _texture(size: int, category: str, rng: np.random.Generator) -> np.ndarray:
    """A category-flavoured texture with real high-frequency content.

    Flat images would make blur a no-op and hide degradation bugs, so the
    texture deliberately mixes a smooth random field with a periodic grid.
    """
    base_hue = (abs(hash(category)) % 160) + 40
    field = rng.normal(0.0, 1.0, size=(size, size)).astype(np.float32)
    field = cv2.GaussianBlur(field, ksize=(0, 0), sigmaX=max(1.0, size / 24.0))
    spread = float(np.ptp(field))
    field = (field - field.min()) / max(1e-6, spread)

    grid_period = max(4, size // 16)
    rows = np.arange(size, dtype=np.float32)[:, None]
    cols = np.arange(size, dtype=np.float32)[None, :]
    grid = 0.5 + 0.5 * np.sin(2 * np.pi * rows / grid_period) * np.sin(
        2 * np.pi * cols / grid_period
    )

    intensity = np.clip(0.55 * field + 0.35 * grid + 0.10, 0, 1)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    for channel, offset in enumerate((0, 30, 60)):
        image[:, :, channel] = np.clip(
            intensity * 150 + ((base_hue + offset) % 255) * 0.35, 0, 255
        ).astype(np.uint8)
    return image


def _save_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def generate_synthetic_mvtec(
    root: Path,
    categories: Sequence[str] = ("widget",),
    defect_types: Sequence[str] = ("scratch", "blob"),
    n_train_good: int = 24,
    n_test_good: int = 12,
    n_test_defect: int = 8,
    image_size: int = 256,
    seed: int = 0,
    difficulty: float = 1.0,
) -> Path:
    """Write an MVTec-shaped dataset to ``root`` and return ``root``.

    Produces, per category::

        <root>/<category>/train/good/NNN.png
        <root>/<category>/test/good/NNN.png
        <root>/<category>/test/<defect>/NNN.png
        <root>/<category>/ground_truth/<defect>/NNN_mask.png

    ``ground_truth/good`` is deliberately absent, matching MVTec.

    ``difficulty`` scales defect size and contrast; 1.0 is the original
    generator and lower values make the task harder. See
    :data:`activevision.data.cutpaste.DEFAULT_DIFFICULTY`.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    for category_index, category in enumerate(categories):
        rng = new_rng(seed * 1000 + category_index)
        category_root = root / category

        for index in range(n_train_good):
            _save_png(
                category_root / "train" / "good" / f"{index:03d}.png",
                _texture(image_size, category, rng),
            )
        for index in range(n_test_good):
            _save_png(
                category_root / "test" / "good" / f"{index:03d}.png",
                _texture(image_size, category, rng),
            )
        for defect in defect_types:
            for index in range(n_test_defect):
                clean = _texture(image_size, category, rng)
                defective, mask = synthesize_defect(clean, rng, difficulty=difficulty)
                _save_png(category_root / "test" / defect / f"{index:03d}.png", defective)
                _save_png(
                    category_root / "ground_truth" / defect / f"{index:03d}_mask.png", mask
                )
    return root
