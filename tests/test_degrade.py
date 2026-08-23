from __future__ import annotations

import cv2
import numpy as np
import pytest

from activevision.data.degrade import (
    AXES,
    MAX_SEVERITY,
    REFERENCE_NATIVE_SIZE,
    REFERENCE_WORKING_SIZE,
    degrade,
    psnr,
    resolution_scale,
)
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


# --------------------------------------------------------------------------
# Resolution-relative severity.
#
# The ladders are calibrated for a 256px source resized to 128px. Applied
# unscaled to a 1024px MVTec image the same parameters are four times milder
# after the resize, which measured as AUROC 1.000 at severity 4 -- the cell
# that carried +38.8 pp of headroom on the 256px stand-in. These tests pin the
# correction so it cannot silently regress.
# --------------------------------------------------------------------------


def _resized(image: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def _natural(size: int) -> np.ndarray:
    """The `natural_image` fixture rendered at an arbitrary size.

    Built at `size` directly rather than upscaled from 128, so the two
    resolutions carry genuinely different amounts of detail -- upscaling would
    make the equivalence test pass trivially.
    """
    rng = new_rng(0)
    field = cv2.GaussianBlur(
        rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), size / 24
    )
    field = (field - field.min()) / max(1e-6, float(np.ptp(field)))
    rows = np.arange(size, dtype=np.float32)[:, None]
    cols = np.arange(size, dtype=np.float32)[None, :]
    period = 8 * size / 128
    grid = 0.5 + 0.5 * np.sin(2 * np.pi * rows / period) * np.sin(2 * np.pi * cols / period)
    intensity = np.clip(0.55 * field + 0.35 * grid + 0.10, 0, 1)
    out = np.zeros((size, size, 3), dtype=np.uint8)
    for channel, offset in enumerate((0, 30, 60)):
        out[:, :, channel] = np.clip(intensity * 150 + offset, 0, 255).astype(np.uint8)
    cv2.circle(out, (size // 3, size // 2), size // 6, (210, 180, 90), -1)
    return out


def test_reference_geometry_scales_to_exactly_one() -> None:
    """The calibrated geometry must be the fixed point, or Phase 2 shifts."""
    assert resolution_scale(REFERENCE_NATIVE_SIZE, REFERENCE_WORKING_SIZE) == 1.0


def test_scale_grows_linearly_with_native_size() -> None:
    assert resolution_scale(1024, 128) == pytest.approx(4.0)
    assert resolution_scale(512, 128) == pytest.approx(2.0)
    assert resolution_scale(840, 128) == pytest.approx(3.28125)


def test_scale_rejects_nonpositive_sizes() -> None:
    with pytest.raises(ValueError, match="positive"):
        resolution_scale(0, 128)
    with pytest.raises(ValueError, match="positive"):
        resolution_scale(256, -1)


def test_degrade_rejects_nonpositive_scale(image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="scale must be positive"):
        degrade(image, "blur", 3, seed=0, scale=0.0)


def test_default_scale_is_the_reference_behaviour(natural_image: np.ndarray) -> None:
    """Existing callers must be bit-identical, so 256px results still hold."""
    for axis in AXES:
        assert np.array_equal(
            degrade(natural_image, axis, 4, seed=5),
            degrade(natural_image, axis, 4, seed=5, scale=1.0),
        )


SCALE_INVARIANT_AXES = ("lowlight",)


def _damage(source: np.ndarray, axis: str, severity: int, scale: float) -> float:
    """PSNR of the degraded working-size image against its own clean original.

    Measuring damage magnitude rather than pixel agreement with a reference
    image is what makes this valid for the stochastic axes: two independent
    noise realisations disagree with each other no matter how correct both are.
    """
    working = REFERENCE_WORKING_SIZE
    degraded = degrade(source, axis, severity, seed=3, scale=scale)
    return psnr(_resized(source, working), _resized(degraded, working))


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("native", (512, 1024))
def test_scaled_severity_lands_at_the_reference_damage(axis: str, native: int) -> None:
    """Severity 4 must mean the same amount of damage at any source resolution.

    This is the property that was broken. Unscaled, severity 4 blur on a 1024px
    source left 44.6 dB standing where the reference geometry leaves 27.8 -- so
    the cell that carried +38.8 pp of oracle headroom on 256px images measured
    AUROC 1.000 on real MVTec.
    """
    target = _damage(_natural(REFERENCE_NATIVE_SIZE), axis, 4, 1.0)
    scaled = _damage(
        _natural(native), axis, 4, resolution_scale(native, REFERENCE_WORKING_SIZE)
    )
    assert scaled == pytest.approx(target, abs=1.5), (
        f"{axis} at {native}px: {scaled:.2f} dB of damage against a reference "
        f"target of {target:.2f} dB"
    )


@pytest.mark.parametrize("axis", AXES)
def test_scaling_actually_bites_at_mvtec_resolution(axis: str) -> None:
    """The whole point: at 1024px the unscaled ladder barely damages anything."""
    source = _natural(1024)
    unscaled = _damage(source, axis, 4, 1.0)
    scaled = _damage(source, axis, 4, resolution_scale(1024, REFERENCE_WORKING_SIZE))
    if axis in SCALE_INVARIANT_AXES:
        pytest.skip(f"{axis} is resolution-invariant by construction")
    assert scaled < unscaled - 1.0, (
        f"{axis}: scaling left the image no more degraded than before "
        f"(scaled {scaled:.2f} dB vs unscaled {unscaled:.2f} dB)"
    )


@pytest.mark.parametrize("axis", SCALE_INVARIANT_AXES)
def test_scale_invariant_axes_need_no_correction(axis: str) -> None:
    """Lowlight already lands on target unscaled -- so it must not be scaled.

    A gain is a per-pixel multiplier and survives the resize untouched. Scaling
    its read-noise term measured *worse* (9.51 dB against an 8.86 dB target),
    because at low gain the extra noise clips against zero and brightens the
    image back toward the clean one.
    """
    target = _damage(_natural(REFERENCE_NATIVE_SIZE), axis, 4, 1.0)
    unscaled = _damage(_natural(1024), axis, 4, 1.0)
    assert unscaled == pytest.approx(target, abs=1.5)


@pytest.mark.parametrize("axis", AXES)
def test_scaled_severity_is_still_monotone(axis: str) -> None:
    """A scaled ladder that is not monotone invalidates the severity axis."""
    source = _natural(1024)
    scale = resolution_scale(1024, REFERENCE_WORKING_SIZE)
    values = [
        psnr(
            _resized(source, REFERENCE_WORKING_SIZE),
            _resized(
                degrade(source, axis, severity, seed=3, scale=scale),
                REFERENCE_WORKING_SIZE,
            ),
        )
        for severity in range(1, MAX_SEVERITY + 1)
    ]
    assert values == sorted(values, reverse=True), f"{axis}: PSNR not monotone: {values}"

