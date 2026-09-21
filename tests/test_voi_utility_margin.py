import json
from pathlib import Path

import pytest

from activevision.decision.ranking import RankerConfig
from activevision.experiments.voi_utility_margin import select_margin, selection_harm_budget
from tests.test_voi_ranking import _ledger


def test_margin_selection_is_grouped_and_development_only():
    design = json.loads(Path("configs/voi_utility_margin_v1.json").read_text())
    selection = select_margin(_ledger(groups=12), RankerConfig(3, 1, max_iter=3), design)
    assert selection["fold_source_overlaps"] == [0, 0, 0]
    assert len(selection["candidates"]) == len(design["utility_margins"])
    assert selection["selected_margin"] in design["utility_margins"]
    with pytest.raises(ValueError, match="development only"):
        select_margin(_ledger("calibration"), RankerConfig(3, 1), design)


def test_budget_subtracts_uncertainty_instead_of_spending_full_risk_limit():
    design = json.loads(Path("configs/voi_utility_margin_v2.json").read_text())
    assert selection_harm_budget(design, 393) == pytest.approx(0.001533998021673727)
    for n in (None, 0, 93):
        with pytest.raises(ValueError):
            selection_harm_budget(design, n)
    # Development candidates with 2% harm are not eligible under the 0.1534% budget.
    selection = select_margin(_ledger(groups=12), RankerConfig(3, 1, max_iter=3), design, risk_sources=393)
    candidate = next(r for r in selection["candidates"] if r["margin"] == selection["selected_margin"])
    assert candidate["empirical_harm"] <= selection["selection_harm_budget"]
