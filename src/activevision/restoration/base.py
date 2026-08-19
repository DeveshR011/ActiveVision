"""Shared restoration types.

Every tier satisfies the same :class:`Restorer` protocol, so the RL environment
dispatches to a tier without knowing which one it is, and adding a tier in
Steps 4-5 does not change the environment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol

import numpy as np


class Tier(IntEnum):
    """Restoration tiers, ordered by cost."""

    NONE = 0
    CLASSICAL = 1
    SUPER_RESOLUTION = 2
    GENERATIVE = 3


class TierUnavailable(RuntimeError):
    """Raised when a tier's weights or dependencies could not be obtained.

    Deliberately fatal rather than silently returning the input unchanged: a
    restoration action that quietly does nothing would still be charged its
    cost, and would show up in results as "restoration did not help" when the
    truth is that restoration never ran.
    """


@dataclass(frozen=True)
class RestorationResult:
    """One restoration call, with the cost accounting it implies."""

    image: np.ndarray
    tier: Tier
    seconds: float
    load_seconds: float = 0.0
    seed: int | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def total_seconds(self) -> float:
        """Wall-clock including any model load/unload swap.

        Spec section 4 is explicit that load-swap latency is a real number and
        must be reported as part of the cost metric, not treated as rounding.
        """
        return self.seconds + self.load_seconds


class Restorer(Protocol):
    """What every tier provides."""

    @property
    def tier(self) -> Tier:
        """Which tier this restorer implements."""
        ...

    def restore(self, image: np.ndarray, seed: int = 0) -> RestorationResult:
        """Restore one ``uint8 (H, W, 3)`` RGB image."""
        ...


def validate_image(image: np.ndarray) -> None:
    """Enforce the project-wide image contract.

    Raises:
        ValueError: If the array is not ``uint8 (H, W, 3)``.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {image.shape}")
