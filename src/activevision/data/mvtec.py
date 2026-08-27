"""Disk-layout reader and the torch Dataset.

The per-item pipeline is ``load -> degrade -> crop -> resize -> tensor``.
Degradation is applied before cropping deliberately: a real inspection camera
degrades the whole frame, not the region the agent happens to look at.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from activevision.crops import CropBox
from activevision.data.degrade import degrade, resolution_scale
from activevision.data.splits import Sample
from activevision.seeding import new_rng

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def list_categories(root: Path) -> list[str]:
    """Return the sorted category names under a dataset root."""
    root = Path(root)
    return sorted(
        p.name for p in root.iterdir() if p.is_dir() and (p / "test").is_dir()
    )


def load_image(path: Path) -> np.ndarray:
    """Load an RGB image as ``uint8 (H, W, 3)``."""
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_mask(path: Path) -> np.ndarray:
    """Load a ground-truth mask as ``uint8 (H, W)`` valued in ``{0, 255}``."""
    mask = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    return np.where(mask > 127, 255, 0).astype(np.uint8)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert ``uint8 (H, W, 3)`` to a normalised ``float32 (3, H, W)`` tensor."""
    array = image.astype(np.float32) / 255.0
    array = (array - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
        IMAGENET_STD, dtype=np.float32
    )
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))


class MVTecDataset(Dataset):
    """Labelled images with optional degradation and an optional fixed crop.

    Args:
        samples: Sequence of :class:`Sample`, typically one split of a manifest.
        image_size: Side length after resize, in pixels.
        degrade_axis: One of ``activevision.data.degrade.AXES``, or ``None``.
        degrade_severity: ``0``-``5``. Zero is identity regardless of axis.
        seed: Base seed for degradation, combined with the sample index so
            different images get different noise while staying reproducible.
        crop: A fixed :class:`CropBox` applied after degradation, or ``None``.
    """

    def __init__(
        self,
        samples: Sequence[Sample],
        image_size: int = 224,
        degrade_axis: str | None = None,
        degrade_severity: int = 0,
        seed: int = 0,
        crop: CropBox | None = None,
        augment: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.augment = augment
        self.image_size = image_size
        self.degrade_axis = degrade_axis
        self.degrade_severity = degrade_severity
        self.seed = seed
        self.epoch = 0
        self.crop = crop
        # Anchored at construction, and deliberately NOT updated by
        # set_resolution: severity describes the capture, so it must not change
        # because a training epoch happens to run at 64px. Scaling against the
        # live image_size would make severity 4 mean twice the blur on the
        # cheap epochs.
        self.degrade_working_size = image_size

    def set_resolution(self, resolution: int) -> None:
        """Change the output size in place, for multi-resolution training.

        Batch collation requires every item in a batch to share a shape, so
        resolution is varied per epoch rather than per item. Without this the
        classifier only ever sees one input size, and both the cascade's cheap
        stages and the agent's SET_RESOLUTION actions feed it out-of-distribution
        inputs -- measured as the cascade collapsing to 0.55 accuracy while
        exiting 95% of images at the cheapest stage.
        """
        if resolution < 8:
            raise ValueError(f"resolution must be at least 8, got {resolution}")
        self.image_size = resolution
        # degrade_working_size is intentionally left alone -- see __init__.

    def set_epoch(self, epoch: int) -> None:
        """Select a reproducible but different augmentation stream per epoch."""
        if epoch < 0:
            raise ValueError(f"epoch must be non-negative, got {epoch}")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.samples)

    def raw_image(self, index: int) -> np.ndarray:
        """Return the processed ``uint8`` image, before tensor conversion."""
        sample = self.samples[index]
        image = load_image(Path(sample.path))
        if self.degrade_axis is not None and self.degrade_severity > 0:
            image = degrade(
                image,
                self.degrade_axis,
                self.degrade_severity,
                self.seed + index,
                scale=resolution_scale(min(image.shape[:2]), self.degrade_working_size),
            )
        if self.crop is not None:
            image = self.crop.apply(image)
        if self.augment:
            image = self._augment(image, index)
        return cv2.resize(
            image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA
        )

    def _augment(self, image: np.ndarray, index: int) -> np.ndarray:
        """Random-resized-crop plus flips, drawn from a per-item local generator.

        This exists because of a measured failure: a classifier trained only on
        full frames collapses to a single class on every crop the agent can
        take, since a crop resized back up is a zoom level it has never seen.
        Without scale augmentation the crop actions are all out-of-distribution
        and the agent cannot benefit from looking closer -- which shows up as
        the oracle ceiling falling *below* the full-image baseline.
        """
        rng = new_rng(self.seed * 100_003 + self.epoch * 1_000_003 + index)
        height, width = image.shape[:2]
        scale = float(rng.uniform(0.35, 1.0))
        box_h = max(8, int(height * scale))
        box_w = max(8, int(width * scale))
        top = int(rng.integers(0, height - box_h + 1))
        left = int(rng.integers(0, width - box_w + 1))
        out = image[top : top + box_h, left : left + box_w]
        if rng.random() < 0.5:
            out = out[:, ::-1]
        if rng.random() < 0.5:
            out = out[::-1, :]
        return np.ascontiguousarray(out)

    def __getitem__(self, index: int) -> dict[str, object]:
        return {
            "image": to_tensor(self.raw_image(index)),
            "label": int(self.samples[index].label),
            "index": int(index),
        }
