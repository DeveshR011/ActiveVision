"""The discrete crop/zoom action grid.

This module is deliberately shared between the Step 1 oracle experiment and the
Step 2 RL environment. The headroom measured in Step 1 is therefore exactly the
ceiling of the action space the agent is later given -- not the ceiling of some
idealised policy that cannot be implemented.

Preset ordering is region-major, then zoom widest-to-tightest::

    preset_id = region_index * len(zoom_levels) + zoom_index

Regions are the four quadrant centres, in reading order: top-left, top-right,
bottom-left, bottom-right.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Quadrant centres as (row_fraction, col_fraction) of the image.
_QUADRANT_CENTRES: tuple[tuple[float, float], ...] = (
    (0.25, 0.25),
    (0.25, 0.75),
    (0.75, 0.25),
    (0.75, 0.75),
)


@dataclass(frozen=True)
class CropBox:
    """An axis-aligned crop region in pixel coordinates."""

    left: int
    top: int
    width: int
    height: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        """Return ``(left, top, width, height)``."""
        return (self.left, self.top, self.width, self.height)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Slice this box out of an ``(H, W, ...)`` array.

        Returns a view, not a copy. Callers that mutate must copy first.
        """
        return image[self.top : self.top + self.height, self.left : self.left + self.width]


@dataclass(frozen=True)
class CropGrid:
    """A fixed set of crop/zoom presets.

    Args:
        n_regions: Number of spatial anchors. Only 4 (quadrants) is supported;
            the argument exists so the action space is config-visible rather
            than hardcoded at call sites.
        zoom_levels: Crop side length as a fraction of the image side, ordered
            widest first. Each must lie in ``(0, 1]``.
        min_size: Minimum crop side in pixels, clamped down to the image size
            when the image itself is smaller.
    """

    n_regions: int = 4
    zoom_levels: tuple[float, ...] = field(default=(0.5, 0.25))
    min_size: int = 32

    def _validate(self) -> None:
        if self.n_regions != len(_QUADRANT_CENTRES):
            raise ValueError(
                f"n_regions must be {len(_QUADRANT_CENTRES)} (quadrants), got {self.n_regions}"
            )
        if not self.zoom_levels:
            raise ValueError("zoom_levels must not be empty")
        for zoom in self.zoom_levels:
            if not 0.0 < zoom <= 1.0:
                raise ValueError(f"zoom levels must lie in (0, 1], got {zoom}")

    @property
    def n_presets(self) -> int:
        """Total number of discrete crop actions."""
        self._validate()
        return self.n_regions * len(self.zoom_levels)

    def box(self, preset_id: int, image_shape: tuple[int, int]) -> CropBox:
        """Resolve one preset against a concrete image size.

        Args:
            preset_id: Index in ``range(n_presets)``.
            image_shape: ``(height, width)`` in pixels.

        Returns:
            A :class:`CropBox` guaranteed to lie fully inside the image.

        Raises:
            IndexError: If ``preset_id`` is out of range.
            ValueError: If the grid configuration is invalid.
        """
        n_presets = self.n_presets
        if not 0 <= preset_id < n_presets:
            raise IndexError(f"preset_id {preset_id} out of range [0, {n_presets})")

        height, width = image_shape
        region_index, zoom_index = divmod(preset_id, len(self.zoom_levels))
        zoom = self.zoom_levels[zoom_index]
        row_fraction, col_fraction = _QUADRANT_CENTRES[region_index]

        # Size first: scale by zoom, clamp up to min_size, then down to the image.
        box_width = min(max(int(round(width * zoom)), self.min_size), width)
        box_height = min(max(int(round(height * zoom)), self.min_size), height)

        # Position: centre on the quadrant, then shift (never shrink) into bounds.
        left = int(round(width * col_fraction - box_width / 2))
        top = int(round(height * row_fraction - box_height / 2))
        left = max(0, min(left, width - box_width))
        top = max(0, min(top, height - box_height))

        return CropBox(left=left, top=top, width=box_width, height=box_height)

    def all_boxes(self, image_shape: tuple[int, int]) -> list[CropBox]:
        """Resolve every preset against one image size, in preset order."""
        return [self.box(i, image_shape) for i in range(self.n_presets)]
