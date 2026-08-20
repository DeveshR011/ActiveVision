"""The difficulty scalar must be monotone, or the bisection that uses it is invalid.

`scripts/calibrate_difficulty.py` bisects on this scalar to find a setting where
methods can be told apart. Bisection is only correct if difficulty moves
accuracy in one direction, which in turn requires it to move defect size and
contrast in one direction. These tests assert that rather than assuming it.
"""
from __future__ import annotations

import numpy as np
import pytest

from activevision.data.cutpaste import DEFAULT_DIFFICULTY, synthesize_defect
from activevision.data.synthetic import generate_synthetic_mvtec
from activevision.seeding import new_rng

LEVELS = (1.0, 0.7, 0.5, 0.3, 0.15)


def _stats(difficulty: float, trials: int = 24) -> tuple[float, float]:
    """Mean defect area fraction and mean absolute contrast at one difficulty."""
    base = np.full((256, 256, 3), 120, np.uint8)
    areas: list[float] = []
    contrasts: list[float] = []
    for seed in range(trials):
        defective, mask = synthesize_defect(base, new_rng(seed), difficulty=difficulty)
        areas.append(float((mask > 0).mean()))
        changed = np.abs(defective.astype(float) - base.astype(float))[mask > 0]
        contrasts.append(float(changed.mean()) if changed.size else 0.0)
    return float(np.mean(areas)), float(np.mean(contrasts))


def test_default_difficulty_reproduces_the_original_generator() -> None:
    assert DEFAULT_DIFFICULTY == 1.0


def test_defect_area_decreases_monotonically() -> None:
    areas = [_stats(d)[0] for d in LEVELS]
    for easier, harder in zip(areas, areas[1:]):
        assert harder < easier, f"area not monotone: {areas}"


def test_defect_contrast_decreases_monotonically() -> None:
    contrasts = [_stats(d)[1] for d in LEVELS]
    for easier, harder in zip(contrasts, contrasts[1:]):
        assert harder < easier, f"contrast not monotone: {contrasts}"


def test_area_scales_with_the_square_of_difficulty() -> None:
    """Linear defect size tracks the scalar, which keeps the axis perceptual."""
    full, _ = _stats(1.0)
    half, _ = _stats(0.5)
    assert half == pytest.approx(full * 0.25, rel=0.35)


def test_difficulty_one_matches_the_default_argument() -> None:
    base = np.full((128, 128, 3), 100, np.uint8)
    explicit, mask_a = synthesize_defect(base, new_rng(5), difficulty=1.0)
    default, mask_b = synthesize_defect(base, new_rng(5))
    assert np.array_equal(explicit, default)
    assert np.array_equal(mask_a, mask_b)


@pytest.mark.parametrize("difficulty", [0.0, -0.5, 1.5])
def test_out_of_range_difficulty_is_rejected(difficulty: float) -> None:
    with pytest.raises(ValueError, match="difficulty"):
        synthesize_defect(np.zeros((64, 64, 3), np.uint8), new_rng(0), difficulty=difficulty)


def test_the_mask_stays_honest_at_every_difficulty() -> None:
    """Shrinking the defect must not break the no-change-outside-the-mask contract."""
    base = np.full((128, 128, 3), 100, np.uint8)
    for difficulty in LEVELS:
        defective, mask = synthesize_defect(base, new_rng(3), difficulty=difficulty)
        changed = (defective != base).any(axis=2)
        assert not (changed & (mask == 0)).any()
        assert mask.max() == 255, "a defect must always remain visible"


def test_generator_threads_difficulty_through(tmp_path) -> None:
    from activevision.data.mvtec import load_mask

    def mean_area(difficulty: float) -> float:
        root = generate_synthetic_mvtec(
            tmp_path / f"d{difficulty}",
            categories=("widget",),
            defect_types=("scratch",),
            n_train_good=2,
            n_test_good=3,
            n_test_defect=8,
            image_size=128,
            seed=0,
            difficulty=difficulty,
        )
        masks = sorted((root / "widget" / "ground_truth" / "scratch").glob("*_mask.png"))
        return float(np.mean([(load_mask(m) > 0).mean() for m in masks]))

    assert mean_area(0.4) < mean_area(1.0)
