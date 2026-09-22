import numpy as np
import pytest
import json
from pathlib import Path

from activevision.decision.cost_aware import CostAwareUtility
from activevision.decision.ranking import RankerConfig
from tests.test_voi_ranking import _ledger
from activevision.experiments.voi_utility_margin import select_margin


def test_known_cost_is_subtracted_exactly_and_stop_is_zero():
    table = _ledger(groups=30)
    model = CostAwareUtility(RankerConfig(3, 1, max_iter=3), .05).fit(table)
    initial = model.predict(table)
    altered = table.copy()
    active = altered.action_kind != "STOP"
    altered.loc[active, "incremental_cost"] += 2
    altered.loc[active, "cost_fraction_of_budget"] += 2
    changed = model.predict(altered)
    np.testing.assert_allclose(changed[active], initial[active] - .1)
    np.testing.assert_array_equal(changed[~active], 0.)
    # Outcome columns have no effect on inference.
    altered["expected_utility"] = 9000
    altered["harmful_probability"] = 1
    np.testing.assert_array_equal(model.predict(altered), changed)


def test_fit_rejects_non_development_and_bad_costs():
    model = CostAwareUtility(RankerConfig(3, 1, max_iter=3), .05)
    with pytest.raises(ValueError, match="development only"):
        model.fit(_ledger("calibration"))
    for cost in (-1, float("nan"), float("inf")):
        table = _ledger()
        table.loc[1, "incremental_cost"] = cost
        with pytest.raises(ValueError, match="finite and nonnegative"):
            model.fit(table)
    table = _ledger()
    table.loc[0, "incremental_cost"] = .1
    with pytest.raises(ValueError, match="STOP"):
        model.fit(table)


def test_invalid_configuration_rejected():
    for weight in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            CostAwareUtility(RankerConfig(3, 1), weight)


def test_cost_aware_selection_keeps_source_groups_and_risk_budget():
    design = json.loads(Path("configs/voi_cost_aware_v1.json").read_text())
    result = select_margin(_ledger(groups=12), RankerConfig(3, 1, max_iter=3),
                           design, risk_sources=393, cost_weight=.05)
    assert result["fold_source_overlaps"] == [0, 0, 0]
    chosen = next(r for r in result["candidates"] if r["margin"] == result["selected_margin"])
    assert chosen["empirical_harm"] <= result["selection_harm_budget"]
