import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from activevision.decision.kl_risk import bernoulli_kl, empirical_budget, kl_upper, source_kl_bound


def test_boundary_inverse_and_budget():
    assert kl_upper(0, 393) == pytest.approx(1 - (.05 / 102) ** (1 / 393))
    assert kl_upper(1, 393) == 1
    upper = kl_upper(.02, 393)
    assert 393 * bernoulli_kl(.02, upper) == pytest.approx(math.log(102 / .05))
    budget = empirical_budget(393)
    assert kl_upper(budget, 393) <= .1
    assert kl_upper(budget + 1e-6, 393) > .1


def test_monotonicity_and_hoeffding_dominance():
    uppers = [kl_upper(p, 393) for p in np.linspace(0, 1, 51)]
    assert uppers == sorted(uppers)
    for p in np.linspace(0, 1, 51):
        assert kl_upper(p, 393) <= min(1, p + math.sqrt(math.log(2040) / 786)) + 1e-12
        assert kl_upper(p, 1000) <= kl_upper(p, 393) + 1e-12
        assert kl_upper(p, 393, policy_count=102) >= kl_upper(p, 393, policy_count=1)


def test_exact_binomial_noncoverage_within_declared_allowance():
    # Exact distribution, no random simulation or flaky sampling test.
    n = 100
    upper = np.array([kl_upper(k / n, n, policy_count=1) for k in range(n + 1)])
    for true_risk in np.linspace(.01, .99, 50):
        missed = upper < true_risk
        assert binom.pmf(np.arange(n + 1), n, true_risk)[missed].sum() <= .05 + 1e-12


def test_source_means_not_dependent_rows_are_counted():
    data = pd.DataFrame({"sample_id": ["a", "a", "b"],
        "harmful_probability": [0., 1., 0.], "action_kind": ["CROP"] * 3})
    empirical, upper = source_kl_bound(data)
    assert empirical == .25
    assert upper == kl_upper(.25, 2)
    assert source_kl_bound(pd.concat([data] * 10)) == (empirical, upper)
    with pytest.raises(ValueError, match="STOP"):
        source_kl_bound(data.assign(harmful_probability=0), stop_only=True)


@pytest.mark.parametrize("p,n", [(float("nan"), 4), (-.1, 4), (1.1, 4), (.1, 0), (.1, True)])
def test_invalid_inputs_fail_closed(p, n):
    with pytest.raises(ValueError):
        kl_upper(p, n)
