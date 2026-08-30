from __future__ import annotations

import pandas as pd
import pytest

from activevision.experiments.paired_cascade import evaluate_paired_cascade


def ledger() -> pd.DataFrame:
    rows = []
    for split, values in (
        ("development", [(0.95, 0.95, 1), (0.05, 0.05, 0)]),
        ("test", [(0.90, 0.90, 1), (0.10, 0.10, 0)]),
    ):
        for index, (cheap, full, label) in enumerate(values):
            common = {
                "category": "a",
                "split_seed": 0,
                "severity": 4,
                "sample_index": index + (10 if split == "test" else 0),
                "protocol_split": split,
                "hardware_profile": "resident",
                "evidence_source": "inspection",
                "label": label,
                "sample_id": f"{split}-{index}",
            }
            rows.extend(
                [
                    {**common, "action_kind": "STOP", "resolution": 64, "after_prob": cheap},
                    {**common, "action_kind": "SET_RESOLUTION", "resolution": 128, "after_prob": full},
                ]
            )
    return pd.DataFrame(rows)


def test_paired_cascade_uses_development_and_test_from_same_ledger() -> None:
    outcomes, summary = evaluate_paired_cascade(
        ledger(), cost_weight=0.05, base_resolution=128
    )
    assert len(outcomes) == 2
    assert summary["population"] == "frozen_voi_test_sources"
    assert summary["accuracy"] == pytest.approx(1.0)
    assert set(outcomes["sample_id"]) == {"test-0", "test-1"}


def test_paired_cascade_rejects_missing_resolution_stage() -> None:
    table = ledger()
    table = table[~((table["protocol_split"] == "test") & (table["resolution"] == 128))]
    with pytest.raises(ValueError, match="incomplete resolution"):
        evaluate_paired_cascade(table, cost_weight=0.05, base_resolution=128)
