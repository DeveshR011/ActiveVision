from __future__ import annotations

import pandas as pd
import pytest

from activevision.decision.voi import select_greedy_actions, summarize_greedy


def ledger() -> pd.DataFrame:
    rows = []
    for index, stop_correct in [(0, 0), (1, 1)]:
        common = {
            "category": "a",
            "split_seed": 0,
            "severity": 4,
            "sample_index": index,
        }
        rows.extend(
            [
                {
                    **common,
                    "action_key": "stop",
                    "action_kind": "STOP",
                    "after_correct": stop_correct,
                    "incremental_cost": 0.0,
                    "outcome": "stable_wrong" if index == 0 else "stable_correct",
                    "utility": 0.0,
                    "predicted_utility": 0.0,
                },
                {
                    **common,
                    "action_key": "crop:0",
                    "action_kind": "CROP",
                    "after_correct": 1 - index,
                    "incremental_cost": 0.25,
                    "outcome": "helpful" if index == 0 else "harmful",
                    "utility": 0.975 if index == 0 else -1.025,
                    "predicted_utility": 0.5 if index == 0 else -0.5,
                },
            ]
        )
    return pd.DataFrame(rows)


def test_greedy_selects_positive_predicted_value_and_stops_otherwise() -> None:
    table = ledger()
    selected = select_greedy_actions(table)
    assert selected["action_key"].tolist() == ["crop:0", "stop"]
    summary = summarize_greedy(table, selected)
    assert summary.accuracy == 1.0
    assert summary.stop_accuracy == 0.5
    assert summary.mean_incremental_cost == pytest.approx(0.125)


def test_greedy_rejects_label_derived_utility_by_default() -> None:
    with pytest.raises(ValueError, match="label-derived"):
        select_greedy_actions(ledger(), score_column="utility")


def test_oracle_selection_is_explicit() -> None:
    selected = select_greedy_actions(
        ledger(), score_column="utility", allow_oracle=True
    )
    assert selected["action_key"].tolist() == ["crop:0", "stop"]
