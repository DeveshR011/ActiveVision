"""The discrete action space (spec section 2).

Deliberately flat and discrete, not the parametrized ``(tool, region,
magnitude)`` form: Stable-Baselines3 PPO does not support Dict or mixed
action spaces, and a stable hybrid discrete+continuous head is a research
project of its own.

Layout::

    0                        STOP
    1 .. P                   CROP to preset p-1 of the shared CropGrid
    P+1 .. P+R               SET_RESOLUTION to level r

``CROP`` composes: the preset is resolved against the *current view*, not the
original image, so repeated crops produce zoom without needing a separate ZOOM
action. That keeps the action count low while preserving the behaviour.

Restoration actions (Tiers 1-3) are deliberately absent. They arrive in Steps
4-5 and will extend this enum at the end, so existing action indices -- and
therefore trained checkpoints -- stay valid.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from activevision.crops import CropBox, CropGrid


class ActionKind(IntEnum):
    """What an action does, independent of its index."""

    STOP = 0
    CROP = 1
    SET_RESOLUTION = 2


@dataclass(frozen=True)
class DecodedAction:
    """One action, resolved into its kind and payload."""

    kind: ActionKind
    preset_id: int | None = None
    resolution_index: int | None = None


@dataclass(frozen=True)
class ActionSpace:
    """Maps flat integer actions to their meaning.

    Args:
        grid: The shared crop grid. This is the *same* grid the Step 1 oracle
            measured the ceiling of, which is what makes that ceiling
            meaningful for this agent.
        resolution_levels: Selectable input resolutions in pixels, ascending.
    """

    grid: CropGrid
    resolution_levels: tuple[int, ...] = (112, 224)

    def __post_init__(self) -> None:
        if not self.resolution_levels:
            raise ValueError("resolution_levels must not be empty")
        if list(self.resolution_levels) != sorted(self.resolution_levels):
            raise ValueError(f"resolution_levels must ascend, got {self.resolution_levels}")
        if any(r < 16 for r in self.resolution_levels):
            raise ValueError(f"resolution levels must be at least 16, got {self.resolution_levels}")

    @property
    def n_crop_actions(self) -> int:
        return self.grid.n_presets

    @property
    def n_resolution_actions(self) -> int:
        return len(self.resolution_levels)

    @property
    def n_actions(self) -> int:
        """Total size of the flat Discrete space."""
        return 1 + self.n_crop_actions + self.n_resolution_actions

    def decode(self, action: int) -> DecodedAction:
        """Resolve a flat action index.

        Raises:
            IndexError: If ``action`` is outside ``range(n_actions)``.
        """
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise IndexError(f"action {action} out of range [0, {self.n_actions})")
        if action == 0:
            return DecodedAction(ActionKind.STOP)
        if action <= self.n_crop_actions:
            return DecodedAction(ActionKind.CROP, preset_id=action - 1)
        return DecodedAction(
            ActionKind.SET_RESOLUTION,
            resolution_index=action - 1 - self.n_crop_actions,
        )

    def describe(self, action: int) -> str:
        """Human-readable label, used in rollout logs and debugging."""
        decoded = self.decode(action)
        if decoded.kind is ActionKind.STOP:
            return "STOP"
        if decoded.kind is ActionKind.CROP:
            zooms = len(self.grid.zoom_levels)
            region, zoom = divmod(decoded.preset_id or 0, zooms)
            return f"CROP(region={region}, zoom={self.grid.zoom_levels[zoom]})"
        level = self.resolution_levels[decoded.resolution_index or 0]
        return f"SET_RESOLUTION({level})"


def compose_crop(current: CropBox, grid: CropGrid, preset_id: int) -> CropBox:
    """Apply a preset *within* the current view and return absolute coordinates.

    This is what makes CROP compose into zoom: the preset is resolved against
    the current view's dimensions, then translated back into the original
    image's coordinate frame.
    """
    inner = grid.box(preset_id, (current.height, current.width))
    return CropBox(
        left=current.left + inner.left,
        top=current.top + inner.top,
        width=inner.width,
        height=inner.height,
    )
