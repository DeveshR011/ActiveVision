"""Seed aggregation (phase 2 item 3).

Error bars only mean something if the spread they report is real. These assert
the aggregation against hand-computed values, and that a single seed reports no
spread rather than a fake zero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from activevision.aggregate import aggregate_seeds, format_mean_std, separates


def frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame.from_records(rows)


def test_mean_and_std_are_hand_computed() -> None:
    # accuracies 0.8, 0.9, 1.0 -> mean 0.9, sample std 0.1
    table = aggregate_seeds(
        frame([
            {"method": "A", "seed": 0, "accuracy": 0.8, "mean_cost": 1.0},
            {"method": "A", "seed": 1, "accuracy": 0.9, "mean_cost": 1.0},
            {"method": "A", "seed": 2, "accuracy": 1.0, "mean_cost": 1.0},
        ]),
        keys=("method",),
    )
    assert len(table) == 1
    assert table.iloc[0]["accuracy_mean"] == pytest.approx(0.9)
    assert table.iloc[0]["accuracy_std"] == pytest.approx(0.1)
    assert table.iloc[0]["n_seeds"] == 3


def test_conditions_are_kept_separate() -> None:
    table = aggregate_seeds(
        frame([
            {"method": "A", "seed": 0, "accuracy": 0.5, "mean_cost": 1.0},
            {"method": "A", "seed": 1, "accuracy": 0.7, "mean_cost": 1.0},
            {"method": "B", "seed": 0, "accuracy": 0.9, "mean_cost": 0.5},
            {"method": "B", "seed": 1, "accuracy": 0.9, "mean_cost": 0.5},
        ]),
        keys=("method",),
    ).set_index("method")
    assert table.loc["A", "accuracy_mean"] == pytest.approx(0.6)
    assert table.loc["B", "accuracy_mean"] == pytest.approx(0.9)
    assert table.loc["B", "accuracy_std"] == pytest.approx(0.0)


def test_a_single_seed_reports_no_spread_rather_than_zero() -> None:
    """Reporting 0.0 would imply a certainty one observation has not earned."""
    table = aggregate_seeds(
        frame([{"method": "A", "seed": 0, "accuracy": 0.9, "mean_cost": 1.0}]),
        keys=("method",),
    )
    assert np.isnan(table.iloc[0]["accuracy_std"])
    assert table.iloc[0]["n_seeds"] == 1


def test_missing_seed_column_is_rejected() -> None:
    with pytest.raises(ValueError, match="no 'seed' column"):
        aggregate_seeds(frame([{"method": "A", "accuracy": 0.9}]), keys=("method",))


def test_absent_keys_and_metrics_are_skipped_not_fatal() -> None:
    """One helper serves experiments with different row shapes."""
    table = aggregate_seeds(
        frame([
            {"method": "A", "seed": 0, "accuracy": 0.9},
            {"method": "A", "seed": 1, "accuracy": 0.7},
        ]),
        keys=("method", "axis", "severity"),
    )
    assert "accuracy_mean" in table.columns
    assert table.iloc[0]["accuracy_mean"] == pytest.approx(0.8)


def test_no_usable_metric_raises() -> None:
    with pytest.raises(ValueError, match="metric columns"):
        aggregate_seeds(frame([{"method": "A", "seed": 0}]), keys=("method",))


def test_format_marks_a_lone_seed() -> None:
    row = pd.Series({"accuracy_mean": 0.9, "accuracy_std": np.nan})
    assert format_mean_std(row, "accuracy") == "0.900 (1 seed)"


def test_format_renders_mean_and_spread() -> None:
    row = pd.Series({"accuracy_mean": 0.9, "accuracy_std": 0.05})
    assert format_mean_std(row, "accuracy") == "0.900 +/- 0.050"


def test_separation_requires_the_gap_to_exceed_the_spread() -> None:
    """Stops a 1-point gap being reported as a finding when the spread is 3."""
    wide = pd.Series({"accuracy_mean": 0.90, "accuracy_std": 0.03})
    near = pd.Series({"accuracy_mean": 0.89, "accuracy_std": 0.03})
    far = pd.Series({"accuracy_mean": 0.50, "accuracy_std": 0.01})
    assert not separates(wide, near)
    assert separates(wide, far)


def test_separation_is_false_without_a_measurable_spread() -> None:
    lone = pd.Series({"accuracy_mean": 0.9, "accuracy_std": np.nan})
    other = pd.Series({"accuracy_mean": 0.1, "accuracy_std": np.nan})
    assert not separates(lone, other)
