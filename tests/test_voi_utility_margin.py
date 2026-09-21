import json
from pathlib import Path

import pytest

from activevision.decision.ranking import RankerConfig
from activevision.experiments.voi_utility_margin import select_margin
from tests.test_voi_ranking import _ledger


def test_margin_selection_is_grouped_and_development_only():
    design = json.loads(Path("configs/voi_utility_margin_v1.json").read_text())
    selection = select_margin(_ledger(groups=12), RankerConfig(3, 1, max_iter=3), design)
    assert selection["fold_source_overlaps"] == [0, 0, 0]
    assert len(selection["candidates"]) == len(design["utility_margins"])
    assert selection["selected_margin"] in design["utility_margins"]
    with pytest.raises(ValueError, match="development only"):
        select_margin(_ledger("calibration"), RankerConfig(3, 1), design)
