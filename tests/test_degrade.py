from __future__ import annotations

import cv2
import numpy as np
import pytest

from activevision.data.degrade import AXES, MAX_SEVERITY, degrade, psnr
from activevision.seeding import new_rng


@pytest.fixture
def image() -> np.ndarray:
    """Structured, non-flat image. Flat images make blur a no-op and hide bugs."""
    rng = new_rng(0)
    base = np.zeros((128, 128, 3), dtype=np.uint8)
    base[:, :, 0] = np.linspace(0, 255, 128, dtype=np.uint8)[None, :]
    base[:, :, 1] = np.linspace(0, 255, 128, dtype=np.uint8)[:, None]
    base[32:96, 32:96, 2] = 220
    noise = rng.integers(0, 40, size=base.shape)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


@pytest.fixture
def natural_image() -> np.ndarray:
    """An image with natural spectral content, used for the monotonicity contract.

    The ``image`` fixture is deliberately near-white-noise, which is useful for
    catching no-op bugs but is pathological for PSNR-based monotonicity:
    downsample-then-upsample approximates a local mean, so PSNR saturates at
    the noise floor and stops ordering severities. Real inspection images have
    smooth structure plus moderate texture, which is what this fixture models.
    """
    rng = new_rng(0)
    size = 128
    field = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), size / 24)
    field = (field - field.min()) / max(1e-6, float(np.ptp(field)))
    rows = np.arange(size, dtype=np.float32)[:, None]
    cols = np.arange(size, dtype=np.float32)[None, :]
    grid = 0.5 + 0.5 * np.sin(2 * np.pi * rows / 8) * np.sin(2 * np.pi * cols / 8)
    intensity = np.clip(0.55 * field + 0.35 * grid + 0.10, 0, 1)
    out = np.zeros((size, size, 3), dtype=np.uint8)
    for channel, offset in enumerate((0, 30, 60)):
        out[:, :, channel] = np.clip(intensity * 150 + offset, 0, 255).astype(np.uint8)
    cv2.circle(out, (size // 3, size // 2), size // 6, (210, 180, 90), -1)
    return out


def test_axes_are_the_five_from_the_spec() -> None:
    assert AXES == ("blur", "downsample", "noise", "jpeg", "lowlight")


@pytest.mark.parametrize("axis", AXES)
def test_severity_zero_is_exact_identity(image: np.ndarray, axis: str) -> None:
    assert np.array_equal(degrade(image, axis, 0, seed=1), image)


@pytest.mark.parametrize("axis", AXES)
def test_output_contract_is_preserved(image: np.ndarray, axis: str) -> None:
    out = degrade(image, axis, 3, seed=1)
    assert out.dtype == np.uint8
    assert out.shape == image.shape


@pytest.mark.parametrize("axis", AXES)
def test_degradation_is_deterministic(image: np.ndarray, axis: str) -> None:
    assert np.array_equal(degrade(image, axis, 4, seed=7), degrade(image, axis, 4, seed=7))


@pytest.mark.parametrize("axis", ["noise", "lowlight"])
def test_stochastic_axes_differ_across_seeds(image: np.ndarray, axis: str) -> None:
    assert not np.array_equal(degrade(image, axis, 4, seed=1), degrade(image, axis, 4, seed=2))


@pytest.mark.parametrize("axis", AXES)
def test_psnr_decreases_monotonically_with_severity(natural_image: np.ndarray, axis: str) -> None:
    """The defining contract: severity must actually mean 'worse'.

    Without this, severity is not a usable independent variable and every
    quality-regime result in spec section 7.5 is meaningless.
    """
    values = [
        psnr(natural_image, degrade(natural_image, axis, s, seed=3))
        for s in range(1, MAX_SEVERITY + 1)
    ]
    for lower, higher in zip(values, values[1:]):
        assert higher < lower, f"{axis}: PSNR did not drop from {lower:.2f} to {higher:.2f}"


@pytest.mark.parametrize("axis", AXES)
def test_max_severity_is_worse_than_min_even_on_noisy_content(
    image: np.ndarray, axis: str
) -> None:
    """Weaker ordering that must hold even where PSNR saturates at a noise floor."""
    worst = psnr(image, degrade(image, axis, MAX_SEVERITY, seed=3))
    mildest = psnr(image, degrade(image, axis, 1, seed=3))
    assert worst < mildest


@pytest.mark.parametrize("axis", AXES)
def test_severity_one_actually_changes_the_image(image: np.ndarray, axis: str) -> None:
    assert not np.array_equal(degrade(image, axis, 1, seed=3), image)


def test_psnr_of_identical_images_is_infinite(image: np.ndarray) -> None:
    assert np.isinf(psnr(image, image))


def test_psnr_is_finite_and_positive_for_a_degraded_image(image: np.ndarray) -> None:
    value = psnr(image, degrade(image, "noise", 3, seed=0))
    assert np.isfinite(value) and value > 0


def test_unknown_axis_raises(image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="unknown axis"):
        degrade(image, "sharpen", 2, seed=0)


def test_out_of_range_severity_raises(image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="severity"):
        degrade(image, "blur", 6, seed=0)
    with pytest.raises(ValueError, match="severity"):
        degrade(image, "blur", -1, seed=0)


def test_wrong_dtype_raises() -> None:
    with pytest.raises(ValueError, match="uint8"):
        degrade(np.zeros((32, 32, 3), dtype=np.float32), "blur", 1, seed=0)


def test_wrong_shape_raises() -> None:
    with pytest.raises(ValueError, match="shape"):
        degrade(np.zeros((32, 32), dtype=np.uint8), "blur", 1, seed=0)


def test_input_image_is_not_mutated(image: np.ndarray) -> None:
    original = image.copy()
    degrade(image, "noise", 5, seed=0)
    assert np.array_equal(image, original)
