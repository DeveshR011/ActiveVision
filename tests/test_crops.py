from __future__ import annotations

import numpy as np
import pytest

from activevision.crops import CropBox, CropGrid


def test_default_grid_has_eight_presets() -> None:
    """Spec section 2: 4 quadrants x 2 zoom levels."""
    assert CropGrid().n_presets == 8


def test_preset_count_follows_config() -> None:
    assert CropGrid(n_regions=4, zoom_levels=(0.6, 0.4, 0.2)).n_presets == 12


@pytest.mark.parametrize("shape", [(512, 512), (700, 1024), (1024, 700), (64, 97)])
def test_every_box_is_within_bounds(shape: tuple[int, int]) -> None:
    height, width = shape
    for box in CropGrid().all_boxes(shape):
        assert box.left >= 0
        assert box.top >= 0
        assert box.left + box.width <= width
        assert box.top + box.height <= height
        assert box.width > 0
        assert box.height > 0


def test_min_size_is_respected_on_tiny_crops() -> None:
    for box in CropGrid(zoom_levels=(0.05,), min_size=32).all_boxes((100, 100)):
        assert box.width >= 32
        assert box.height >= 32


def test_min_size_clamps_to_image_when_image_is_smaller() -> None:
    for box in CropGrid(zoom_levels=(0.05,), min_size=64).all_boxes((40, 40)):
        assert box.width == 40
        assert box.height == 40


def test_grid_is_deterministic() -> None:
    assert CropGrid().all_boxes((512, 512)) == CropGrid().all_boxes((512, 512))


def test_preset_ordering_is_region_major_then_zoom() -> None:
    boxes = CropGrid(zoom_levels=(0.5, 0.25)).all_boxes((512, 512))
    assert boxes[0].width > boxes[1].width
    assert boxes[0].width == boxes[2].width


def test_the_four_regions_are_distinct_quadrants() -> None:
    boxes = CropGrid(zoom_levels=(0.5,)).all_boxes((512, 512))
    centres = {(b.left + b.width // 2, b.top + b.height // 2) for b in boxes}
    assert len(centres) == 4


def test_out_of_range_preset_raises() -> None:
    grid = CropGrid()
    with pytest.raises(IndexError):
        grid.box(grid.n_presets, (512, 512))
    with pytest.raises(IndexError):
        grid.box(-1, (512, 512))


def test_invalid_zoom_level_raises() -> None:
    with pytest.raises(ValueError):
        CropGrid(zoom_levels=(1.5,)).n_presets
    with pytest.raises(ValueError):
        CropGrid(zoom_levels=()).n_presets


def test_unsupported_region_count_raises() -> None:
    with pytest.raises(ValueError):
        CropGrid(n_regions=5).box(0, (512, 512))


def test_apply_returns_the_expected_subarray() -> None:
    image = np.arange(100 * 120 * 3, dtype=np.uint8).reshape(100, 120, 3)
    out = CropBox(left=10, top=20, width=30, height=40).apply(image)
    assert out.shape == (40, 30, 3)
    assert np.array_equal(out, image[20:60, 10:40])


def test_apply_preserves_dtype() -> None:
    assert CropBox(0, 0, 32, 32).apply(np.zeros((64, 64, 3), np.uint8)).dtype == np.uint8


def test_as_tuple_round_trips() -> None:
    assert CropBox(1, 2, 3, 4).as_tuple() == (1, 2, 3, 4)
