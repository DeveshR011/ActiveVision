from __future__ import annotations

import pandas as pd

from activevision.experiments.risk_coverage import grouped_curves


def test_grouped_curves_reports_overall_category_and_severity() -> None:
    table = pd.DataFrame(
        {
            "category": ["a", "a", "b", "b"],
            "severity": [0, 1, 0, 1],
            "correct": [1, 0, 1, 0],
            "risk": [0.1, 0.9, 0.2, 0.8],
        }
    )
    result = grouped_curves(
        table, correct_column="correct", score_column="risk"
    )
    assert set(result["group_type"]) == {"overall", "category", "severity"}
    overall = result[result["group_type"] == "overall"]
    assert overall.iloc[-1]["coverage"] == 1.0
    assert overall.iloc[-1]["selective_risk"] == 0.5
