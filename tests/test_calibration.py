"""Tests for post-hoc decision calibration.

The load-bearing property is that IDENTITY reproduces the previous behaviour
exactly. Every result recorded before calibration existed was produced by a
bare ``>= 0.5``, and if the default drifts from that, those numbers stop being
reproducible without anyone noticing.
"""

from __future__ import annotations

import numpy as np
import pytest

from activevision.calibration import (
    IDENTITY,
    Calibration,
    fit_calibration,
    fit_temperature,
    fit_threshold,
)
from activevision.metrics import auroc, expected_calibration_error
from activevision.seeding import new_rng


def _calibrated(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Genuinely calibrated probabilities: label drawn FROM the probability.

    The obvious construction -- ``p = 0.5 + k * (2 * label - 1) + noise`` --
    does NOT produce calibrated data, and getting this wrong is what made the
    first version of these tests fail against correct code. With well separated
    classes, P(label = 1 | p = 0.75) is far above 0.75, so that construction is
    badly *under*confident and correctly fits a temperature below 1. Sampling
    the label from a Bernoulli with the probability as its parameter is the
    only construction for which T = 1 is the right answer.
    """
    rng = new_rng(seed)
    prob = rng.uniform(0.02, 0.98, size=size)
    label = (rng.random(size) < prob).astype(np.int64)
    return prob, label


def _rescaled(prob: np.ndarray, factor: float) -> np.ndarray:
    """Sharpen (factor > 1) or flatten (factor < 1) by scaling the logits.

    Applying a factor of k is exactly a temperature of 1/k, so the fitted
    temperature has a known target rather than merely a known direction.
    """
    logit = np.log(prob / (1.0 - prob))
    scaled = logit * factor
    result = np.empty_like(scaled)
    positive = scaled >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-scaled[positive]))
    exp_scaled = np.exp(scaled[~positive])
    result[~positive] = exp_scaled / (1.0 + exp_scaled)
    return result


@pytest.fixture
def overconfident() -> tuple[np.ndarray, np.ndarray]:
    """Calibrated probabilities sharpened 3x, as an over-trained net gives."""
    prob, label = _calibrated(4000, seed=0)
    return _rescaled(prob, 3.0), label


# --- the identity contract ---------------------------------------------------


def test_identity_is_a_bare_half_threshold() -> None:
    prob = np.linspace(0.0, 1.0, 101)
    expected = (prob >= 0.5).astype(np.int64)
    assert np.array_equal(IDENTITY.predict(prob), expected)


def test_identity_leaves_probabilities_untouched() -> None:
    prob = np.linspace(0.001, 0.999, 50)
    assert np.array_equal(IDENTITY.apply(prob), prob)


def test_identity_reports_itself_as_identity() -> None:
    assert IDENTITY.is_identity
    assert not Calibration(temperature=2.0).is_identity
    assert not Calibration(threshold=0.4).is_identity


def test_default_construction_is_the_identity() -> None:
    assert Calibration() == IDENTITY


# --- monotonicity: the reason temperature is safe ----------------------------


def test_temperature_scaling_cannot_change_auroc() -> None:
    """Temperature is strictly monotone, so every ranking metric is invariant.

    This is what makes calibration safe to apply to already-reported AUROC
    figures: they cannot move.
    """
    prob, label = _calibrated(2000, seed=7)
    before = auroc(label, prob)
    for temperature in (0.5, 0.8, 1.0, 2.0, 7.0, 19.0):
        after = auroc(label, Calibration(temperature=temperature).apply(prob))
        assert after == pytest.approx(before, abs=1e-12), (
            f"AUROC moved at T={temperature}"
        )


def test_extreme_sharpening_saturates_and_is_not_claimed_otherwise() -> None:
    """The one case where the invariance argument runs out of float.

    Sharpening probabilities that already sit near 0 or 1 pushes them past what
    float64 can distinguish, so they tie and AUROC can shift. This is not a
    regime the project operates in -- the measured models are overconfident, so
    the fitted temperature is above 1 and moves probabilities *toward* 0.5,
    away from saturation. Pinned so the invariance claim above is not read more
    broadly than it holds.
    """
    prob, label = _calibrated(2000, seed=8)
    extreme = _rescaled(prob, 6.0)
    saturated = Calibration(temperature=0.05).apply(extreme)
    assert np.any(saturated == 1.0) or np.any(saturated == 0.0), (
        "fixture no longer saturates; the caveat may no longer apply"
    )


def test_temperature_scaling_preserves_ordering() -> None:
    """Ordering is preserved for anything the logit transform can represent.

    Probabilities within 1e-6 of 0 or 1 are clipped before the transform, so
    values beyond that collapse to ties -- unavoidable in float, and harmless
    because they were already indistinguishable. This checks the representable
    range.
    """
    prob = np.linspace(1e-5, 1 - 1e-5, 500)
    scaled = Calibration(temperature=3.3).apply(prob)
    assert np.all(np.diff(scaled) > 0), "scaling must stay strictly increasing"


# --- fitting -----------------------------------------------------------------


def _ece(label: np.ndarray, prob: np.ndarray) -> float:
    """ECE under a 0.5 rule, with confidence in the predicted class."""
    predicted = (prob >= 0.5).astype(np.int64)
    confidence = np.where(predicted == 1, prob, 1.0 - prob)
    return expected_calibration_error(label, predicted, confidence)


def test_fitted_temperature_reduces_calibration_error(
    overconfident: tuple[np.ndarray, np.ndarray],
) -> None:
    """The point of the temperature: it must actually fix ECE."""
    prob, label = overconfident
    before = _ece(label, prob)
    fitted = fit_temperature(label, prob)
    after = _ece(label, Calibration(temperature=fitted).apply(prob))
    assert after < before, f"ECE rose: {before:.4f} -> {after:.4f}"


def test_an_overconfident_model_is_flattened(
    overconfident: tuple[np.ndarray, np.ndarray],
) -> None:
    """Sharpening by 3x must be undone by a temperature near 3."""
    prob, label = overconfident
    assert fit_temperature(label, prob) == pytest.approx(3.0, rel=0.25)


def test_an_underconfident_model_is_sharpened() -> None:
    """Flattening by 4x must be undone by a temperature near 0.25."""
    prob, label = _calibrated(4000, seed=1)
    assert fit_temperature(label, _rescaled(prob, 0.25)) == pytest.approx(
        0.25, rel=0.25
    )


def test_a_well_calibrated_model_is_left_roughly_alone() -> None:
    """The fit must not invent a correction where none is warranted."""
    prob, label = _calibrated(4000, seed=2)
    assert fit_temperature(label, prob) == pytest.approx(1.0, rel=0.25)


# --- threshold selection -----------------------------------------------------


def test_threshold_ties_break_toward_half() -> None:
    """On data carrying no preference the rule must not drift."""
    prob = np.array([0.2, 0.8, 0.2, 0.8])
    label = np.array([0, 1, 0, 1])
    assert fit_threshold(label, prob) == 0.5


def test_threshold_separates_a_shifted_distribution() -> None:
    """Every probability sits above 0.5, so 0.5 predicts one class for all."""
    prob = np.array([0.55, 0.58, 0.61, 0.90, 0.93, 0.96])
    label = np.array([0, 0, 0, 1, 1, 1])
    threshold = fit_threshold(label, prob)
    assert 0.61 < threshold < 0.90
    predicted = (prob >= threshold).astype(np.int64)
    assert np.array_equal(predicted, label)


def test_the_constant_predictor_case_is_recovered() -> None:
    """The `tile` severity-4 failure: AUROC 0.66, accuracy 0.50, F1 0.3333.

    Ranking signal present, every probability on one side of 0.5, so the fixed
    threshold collapses to a constant predictor and the oracle reported 0.0 pp
    headroom for all five seeds. A fitted rule must recover the separation.
    """
    rng = new_rng(3)
    label = rng.integers(0, 2, size=200)
    # Clear ranking signal, but compressed entirely above 0.5.
    prob = 0.55 + 0.35 * (label * 0.6 + rng.random(200) * 0.4)
    prob = np.clip(prob, 0.51, 0.99)

    assert np.all((prob >= 0.5) == 1), "fixture must reproduce the collapse"
    naive = (prob >= 0.5).astype(np.int64)
    assert len(np.unique(naive)) == 1, "fixture must be a constant predictor at 0.5"

    calibration = fit_calibration(label, prob)
    recovered = calibration.predict(prob)
    assert len(np.unique(recovered)) == 2, "calibration did not recover separation"
    assert (recovered == label).mean() > 0.6


# --- degenerate inputs -------------------------------------------------------


def test_single_class_validation_split_yields_identity() -> None:
    """No calibration information exists; fitting anything would fit noise."""
    prob = np.array([0.3, 0.6, 0.9])
    assert fit_calibration(np.array([1, 1, 1]), prob) is IDENTITY
    assert fit_calibration(np.array([0, 0, 0]), prob) is IDENTITY


def test_empty_input_yields_identity() -> None:
    assert fit_calibration(np.array([]), np.array([])) is IDENTITY


def test_saturated_probabilities_do_not_produce_infinities() -> None:
    """An overconfident model emits exact 0.0 and 1.0; the logit must survive."""
    prob = np.array([0.0, 0.0, 1.0, 1.0])
    label = np.array([0, 1, 0, 1])
    calibration = fit_calibration(label, prob)
    assert np.isfinite(calibration.temperature)
    assert np.all(np.isfinite(calibration.apply(prob)))


def test_mismatched_shapes_raise() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        fit_calibration(np.array([0, 1, 1]), np.array([0.1, 0.2]))


@pytest.mark.parametrize("bad", (np.nan, np.inf, -np.inf))
def test_calibration_rejects_non_finite_probabilities(bad: float) -> None:
    with pytest.raises(ValueError, match="NaN or infinity"):
        fit_calibration(np.array([0, 1]), np.array([0.2, bad]))


@pytest.mark.parametrize("bad", (-0.01, 1.01))
def test_calibration_rejects_out_of_range_probabilities(bad: float) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fit_calibration(np.array([0, 1]), np.array([0.2, bad]))


def test_calibration_rejects_non_binary_labels() -> None:
    with pytest.raises(ValueError, match="only 0 and 1"):
        fit_calibration(np.array([0, 2]), np.array([0.2, 0.8]))


# --- validation of the dataclass itself --------------------------------------


@pytest.mark.parametrize("temperature", (0.0, -1.0, float("nan"), float("inf")))
def test_invalid_temperature_raises(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        Calibration(temperature=temperature)


@pytest.mark.parametrize("threshold", (0.0, 1.0, -0.2, 1.5))
def test_invalid_threshold_raises(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        Calibration(threshold=threshold)


def test_calibration_is_frozen() -> None:
    with pytest.raises(Exception):
        Calibration().temperature = 2.0  # type: ignore[misc]


# --- persistence -------------------------------------------------------------


def test_round_trips_through_a_dict() -> None:
    original = Calibration(temperature=2.75, threshold=0.31)
    assert Calibration.from_dict(original.to_dict()) == original


def test_missing_payload_loads_as_identity() -> None:
    """A checkpoint written before calibration existed must still load."""
    assert Calibration.from_dict(None) is IDENTITY
    assert Calibration.from_dict({}) is IDENTITY


# --- small-split protection --------------------------------------------------
#
# Selecting the maximum over ~n candidate cut points overfits a small
# validation split. Measured across four categories, the change in test
# accuracy tracked validation size monotonically: screw (n=50) +0.046, zipper
# (n=46) +0.071, tile (n=34) +0.042, toothbrush (n=12) -0.050 -- and toothbrush
# supplied five of the ten cells calibration made worse.


def test_a_tiny_split_keeps_the_default_threshold() -> None:
    """A lucky separation on 8 points is not evidence."""
    rng = new_rng(11)
    label = rng.integers(0, 2, size=8)
    prob = rng.uniform(0.3, 0.7, size=8)
    assert fit_threshold(label, prob) == 0.5


def test_a_large_split_with_real_signal_still_moves() -> None:
    """The guard must not block a genuine, well-evidenced shift."""
    rng = new_rng(12)
    label = rng.integers(0, 2, size=400)
    prob = np.clip(0.60 + 0.25 * label + rng.normal(0, 0.05, 400), 0.51, 0.99)
    assert fit_threshold(label, prob) != 0.5


def test_the_margin_shrinks_as_the_split_grows() -> None:
    """Same effect size, different evidence: rejected small, accepted large.

    Pins the self-scaling property, so the guard cannot be swapped for a fixed
    minimum split size without this failing.
    """

    def shifted(n: int) -> tuple[np.ndarray, np.ndarray]:
        rng = new_rng(13)
        label = rng.integers(0, 2, size=n)
        prob = np.clip(0.58 + 0.03 * label + rng.normal(0, 0.12, n), 0.51, 0.99)
        return label, prob

    assert fit_threshold(*shifted(10)) == 0.5, "10 points is not evidence"
    assert fit_threshold(*shifted(2000)) != 0.5, "2000 points is"


def test_temperature_bound_accommodates_severe_overconfidence() -> None:
    """Ten of sixty measured cells saturated against the old bound of 20.

    The regime that needs it is weak separation held with extreme confidence,
    which is what a near-chance model with ECE 0.46 produces: the signal spans
    a narrow band of probabilities, so undoing the confidence takes a large
    temperature. Here the honest answer is ~200, unreachable under the old
    bound.
    """
    prob, label = _calibrated(4000, seed=14)
    narrow = 0.5 + (prob - 0.5) * 0.02
    label = (new_rng(98).random(4000) < narrow).astype(np.int64)
    assert fit_temperature(label, _rescaled(narrow, 400.0)) > 20.0


def test_clipping_caps_the_recoverable_temperature() -> None:
    """The ceiling on what calibration can undo, stated rather than assumed.

    Probabilities are clipped to 1e-6 from each end before the logit transform,
    which bounds |logit| at ~13.8. Sharpening a wide-range signal past that
    destroys the distinctions permanently, so no temperature recovers them --
    the fit returns a value far below the applied sharpening, and that is
    correct rather than a search failure.
    """
    prob, label = _calibrated(4000, seed=15)
    assert fit_temperature(label, _rescaled(prob, 200.0)) < 20.0
