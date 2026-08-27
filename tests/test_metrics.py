from __future__ import annotations

import numpy as np
import pytest

from activevision.metrics import (
    ClassificationReport,
    accuracy,
    auroc,
    evaluate,
    expected_calibration_error,
    macro_f1,
)


def test_accuracy_hand_computed() -> None:
    assert accuracy(
        np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 1, 0])
    ) == pytest.approx(3 / 5)


def test_accuracy_perfect_and_zero() -> None:
    y = np.array([0, 1, 0, 1])
    assert accuracy(y, y) == 1.0
    assert accuracy(y, 1 - y) == 0.0


def test_macro_f1_hand_computed() -> None:
    # y_true 0,0,1,1,1 / y_pred 0,1,1,1,0
    # class 1: tp=2 fp=1 fn=1 -> F1 = 2/3 ; class 0: tp=1 fp=1 fn=1 -> F1 = 1/2
    # macro = (2/3 + 1/2) / 2 = 7/12
    assert macro_f1(
        np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 1, 0])
    ) == pytest.approx(7 / 12)


def test_macro_f1_handles_a_class_never_predicted() -> None:
    """Precision is 0/0 for the unpredicted class; its F1 must be 0, not NaN."""
    result = macro_f1(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0]))
    assert np.isfinite(result)
    assert result == pytest.approx((2 / 3 + 0.0) / 2)


def test_auroc_perfectly_separable() -> None:
    assert auroc(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
    ) == pytest.approx(1.0)


def test_auroc_inverted_is_zero() -> None:
    assert auroc(
        np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])
    ) == pytest.approx(0.0)


def test_auroc_hand_computed_partial() -> None:
    # positives 0.8, 0.3 ; negatives 0.5, 0.1 -> 3 of 4 pairs correctly ordered
    assert auroc(
        np.array([1, 1, 0, 0]), np.array([0.8, 0.3, 0.5, 0.1])
    ) == pytest.approx(0.75)


def test_auroc_counts_ties_as_half() -> None:
    assert auroc(np.array([1, 0]), np.array([0.5, 0.5])) == pytest.approx(0.5)


def test_auroc_is_nan_when_one_class_is_absent() -> None:
    assert np.isnan(auroc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9])))


def test_ece_is_zero_for_perfect_calibration() -> None:
    y = np.array([0, 1, 0, 1])
    assert expected_calibration_error(y, y, np.ones(4), n_bins=10) == pytest.approx(0.0)


def test_ece_is_one_for_maximal_miscalibration() -> None:
    y = np.array([0, 1, 0, 1])
    assert expected_calibration_error(y, 1 - y, np.ones(4), n_bins=10) == pytest.approx(
        1.0
    )


def test_ece_hand_computed_two_bins() -> None:
    # bins [0,0.5] and (0.5,1.0]
    # bin A: confs 0.3,0.5 -> acc 0.5, mean conf 0.4, gap 0.1, weight 0.5
    # bin B: confs 0.9,0.7 -> acc 0.5, mean conf 0.8, gap 0.3, weight 0.5
    # ECE = 0.5*0.1 + 0.5*0.3 = 0.2
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 1, 1, 1])
    y_conf = np.array([0.3, 0.5, 0.9, 0.7])
    assert expected_calibration_error(
        y_true, y_pred, y_conf, n_bins=2
    ) == pytest.approx(0.2)


def test_ece_ignores_empty_bins() -> None:
    """49 of 50 bins are empty; they must contribute nothing rather than diluting.

    The one occupied bin holds two correct predictions at confidence 0.99, so
    the whole ECE is exactly |1.0 - 0.99| = 0.01. A weight-by-all-bins bug would
    give 0.01/50; a NaN-propagation bug would give NaN.
    """
    y = np.array([1, 1])
    result = expected_calibration_error(y, y, np.array([0.99, 0.99]), n_bins=50)
    assert result == pytest.approx(0.01)


def test_evaluate_returns_a_report() -> None:
    report = evaluate(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9]))
    assert isinstance(report, ClassificationReport)
    assert report.n == 4
    assert report.accuracy == pytest.approx(1.0)
    assert report.auroc == pytest.approx(1.0)


def test_evaluate_derives_confidence_as_max_class_probability() -> None:
    """y_prob = 0.1 means predict class 0 with confidence 0.9."""
    report = evaluate(np.array([0]), np.array([0.1]), n_bins=1)
    assert report.ece == pytest.approx(1.0 - 0.9)


def test_evaluate_report_as_dict_round_trips() -> None:
    data = evaluate(np.array([0, 1]), np.array([0.2, 0.8])).as_dict()
    assert set(data) == {"accuracy", "macro_f1", "auroc", "ece", "n"}
    assert data["n"] == 2


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        accuracy(np.array([0, 1]), np.array([0]))
    with pytest.raises(ValueError):
        evaluate(np.array([0, 1]), np.array([0.5]))


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError):
        evaluate(np.array([]), np.array([]))


@pytest.mark.parametrize("bad", (np.nan, np.inf, -np.inf))
def test_evaluate_rejects_non_finite_probabilities(bad: float) -> None:
    with pytest.raises(ValueError, match="NaN or infinity"):
        evaluate(np.array([0, 1]), np.array([0.2, bad]))


@pytest.mark.parametrize("bad", (-0.01, 1.01))
def test_evaluate_rejects_out_of_range_probabilities(bad: float) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        evaluate(np.array([0, 1]), np.array([0.2, bad]))


def test_evaluate_rejects_non_binary_labels() -> None:
    with pytest.raises(ValueError, match="only 0 and 1"):
        evaluate(np.array([0, 2]), np.array([0.2, 0.8]))


def test_auroc_rejects_non_finite_scores() -> None:
    with pytest.raises(ValueError, match="NaN or infinity"):
        auroc(np.array([0, 1]), np.array([0.2, np.nan]))


def test_ece_rejects_invalid_confidence() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        expected_calibration_error(
            np.array([0, 1]), np.array([0, 1]), np.array([0.8, 1.2])
        )
