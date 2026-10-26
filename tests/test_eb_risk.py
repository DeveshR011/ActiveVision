import math

import numpy as np
import pytest

from activevision.decision.eb_risk import eb_upper, sample_eb_upper


def test_zero_variance_closed_form_and_monotone_in_n():
    n, delta = 500, .025
    expected = .02 + 7 * 1.1 * math.log(2 / delta) / (3 * (n - 1))
    assert sample_eb_upper(np.full(n, .02), delta=delta, value_range=1.1) == pytest.approx(expected)
    values = np.r_[np.ones(10), np.zeros(490)]
    assert sample_eb_upper(values, delta=delta, value_range=1.) == pytest.approx(
        .02 + math.sqrt(2 * values.var(ddof=1) * math.log(2 / delta) / n) + 7 * math.log(2 / delta) / (3 * (n - 1)))
    uppers = [float(eb_upper(.05, .01, n, delta=delta, value_range=1.)) for n in (100, 500, 1500, 3000)]
    assert uppers == sorted(uppers, reverse=True)


def test_vectorised_matches_scalar():
    rows = np.random.default_rng(0).random((4, 50))
    vector = eb_upper(rows.mean(1), rows.var(1, ddof=1), 50, delta=.05, value_range=1.)
    assert vector == pytest.approx([sample_eb_upper(row, delta=.05, value_range=1.) for row in rows])


def test_simulated_noncoverage_within_delta():
    # Seeded, so deterministic; the bound is conservative well below delta.
    rng = np.random.default_rng(20261026)
    for p in (.02, .1, .3):
        samples = rng.binomial(1, p, (4000, 200)).astype(float)
        upper = eb_upper(samples.mean(1), samples.var(1, ddof=1), 200, delta=.05, value_range=1.)
        assert (upper < p).mean() <= .05


@pytest.mark.parametrize("n,delta,width", [(1, .05, 1.), (True, .05, 1.), (10, 0, 1.), (10, .05, 0)])
def test_invalid_inputs_fail_closed(n, delta, width):
    with pytest.raises(ValueError):
        eb_upper(.1, .01, n, delta=delta, value_range=width)
    with pytest.raises(ValueError):
        sample_eb_upper([.1, float("nan")], delta=.05, value_range=1.)
