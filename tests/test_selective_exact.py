"""Exact review thresholds stop at the first failed bound and beat Hoeffding at low risk."""

import numpy as np
import pytest

from activevision.decision import selective_exact as se
from activevision.decision.selective import fit_selective_threshold


def test_clopper_pearson_matches_closed_forms():
    assert se.clopper_pearson_upper(0, 100, .05) == pytest.approx(1 - .05 ** (1 / 100))
    assert se.clopper_pearson_upper(5, 5, .05) == 1.0
    assert se.clopper_pearson_upper(3, 100, .05) > .03
    with pytest.raises(ValueError):
        se.clopper_pearson_upper(3, 0, .05)


def _calibration(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    score = rng.uniform(0, .5, n)
    correct = (rng.uniform(size=n) > score * .5).astype(int)  # error rate rises with the score
    return correct, score


def test_exact_bound_supports_more_coverage_than_hoeffding():
    correct, score = _calibration()
    exact, tested = se.fit_exact_selective_threshold(correct, score, target_risk=.10)
    hoeffding = fit_selective_threshold(correct, score, target_risk=.10)
    assert exact is not None and exact.risk_upper_bound <= .10
    assert hoeffding is None or exact.coverage > hoeffding.coverage
    assert tested[-1]["risk_upper_bound"] > .10 or tested[-1]["threshold"] == se.THRESHOLD_GRID[-1]


def test_scan_stops_at_the_first_failure_even_if_a_later_threshold_passes():
    score = np.repeat([.01, .02, .03], 200)
    correct = np.concatenate([np.ones(200), np.r_[np.zeros(120), np.ones(80)], np.ones(200)]).astype(int)
    chosen, tested = se.fit_exact_selective_threshold(correct, score, target_risk=.10, grid=(.01, .02, .03))
    assert chosen.threshold == .01 and [t["threshold"] for t in tested] == [.01, .02]


def test_too_few_accepted_states_are_skipped_not_tested():
    score = np.r_[np.full(10, .01), np.full(500, .2)]
    correct = np.ones(510, dtype=int)
    chosen, tested = se.fit_exact_selective_threshold(correct, score, target_risk=.10, grid=(.01, .2))
    assert [t["threshold"] for t in tested] == [.2] and chosen.threshold == .2


def test_unsupported_target_returns_none():
    correct = np.zeros(300, dtype=int)
    chosen, _ = se.fit_exact_selective_threshold(correct, np.full(300, .1), target_risk=.10, grid=(.1,))
    assert chosen is None


def test_frozen_threshold_is_measured_on_new_data():
    correct, score = _calibration()
    chosen, _ = se.fit_exact_selective_threshold(correct, score, target_risk=.10)
    fresh_correct, fresh_score = _calibration(seed=1)
    measured = se.evaluate_threshold(chosen, fresh_correct, fresh_score)
    assert 0 < measured["evaluation_coverage"] <= 1 and measured["evaluation_selective_risk"] < .15
