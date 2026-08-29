"""Offline evaluation primitives for greedy value-of-information policies."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

SAMPLE_COLUMNS = ("category", "split_seed", "severity", "sample_index")
TARGET_COLUMNS = {
    "label",
    "before_correct",
    "after_correct",
    "risk_reduction",
    "outcome",
    "utility",
}


def validate_action_ledger(table: pd.DataFrame) -> None:
    """Reject incomplete or ambiguous initial-action ledgers."""
    required = {
        *SAMPLE_COLUMNS,
        "action_key",
        "action_kind",
        "after_correct",
        "incremental_cost",
        "utility",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"ledger is missing required columns {sorted(missing)}")
    if table.empty:
        raise ValueError("ledger must not be empty")
    duplicates = table.duplicated([*SAMPLE_COLUMNS, "action_key"])
    if duplicates.any():
        raise ValueError("ledger has duplicate sample/action rows")
    stop_counts = (
        table[table["action_kind"] == "STOP"]
        .groupby(list(SAMPLE_COLUMNS), dropna=False)
        .size()
    )
    sample_count = table[list(SAMPLE_COLUMNS)].drop_duplicates().shape[0]
    if len(stop_counts) != sample_count or not (stop_counts == 1).all():
        raise ValueError("every sample must contain exactly one STOP row")
    costs = pd.to_numeric(table["incremental_cost"], errors="coerce")
    if costs.isna().any() or (costs < 0.0).any():
        raise ValueError("incremental_cost must be finite and non-negative")


def select_greedy_actions(
    table: pd.DataFrame,
    *,
    score_column: str = "predicted_utility",
    allow_oracle: bool = False,
) -> pd.DataFrame:
    """Select the highest-scoring action per sample, breaking ties by cost.

    Label-derived target columns are rejected by default. Set ``allow_oracle``
    only to measure a ceiling, never to report an implementable policy.
    """
    validate_action_ledger(table)
    if score_column not in table:
        raise ValueError(f"ledger has no score column {score_column!r}")
    if score_column in TARGET_COLUMNS and not allow_oracle:
        raise ValueError(
            f"{score_column!r} is label-derived; use a held-out predicted utility"
        )
    scores = pd.to_numeric(table[score_column], errors="coerce")
    if scores.isna().any():
        raise ValueError(f"{score_column} must be finite and numeric")
    ranked = table.assign(_score=scores).sort_values(
        [*SAMPLE_COLUMNS, "_score", "incremental_cost", "action_key"],
        ascending=[True, True, True, True, False, True, True],
        kind="mergesort",
    )
    selected = ranked.groupby(
        list(SAMPLE_COLUMNS), sort=False, as_index=False
    ).head(1)
    return selected.drop(columns="_score").reset_index(drop=True)


@dataclass(frozen=True)
class GreedySummary:
    """Held-out result of a greedy action-value policy."""

    n: int
    accuracy: float
    stop_accuracy: float
    accuracy_gain: float
    mean_incremental_cost: float
    action_rate: float
    helpful_rate: float
    harmful_rate: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "accuracy": self.accuracy,
            "stop_accuracy": self.stop_accuracy,
            "accuracy_gain": self.accuracy_gain,
            "mean_incremental_cost": self.mean_incremental_cost,
            "action_rate": self.action_rate,
            "helpful_rate": self.helpful_rate,
            "harmful_rate": self.harmful_rate,
        }


def summarize_greedy(table: pd.DataFrame, selected: pd.DataFrame) -> GreedySummary:
    """Compare selected outcomes with the mandatory cheap-view STOP decision."""
    validate_action_ledger(table)
    expected = table[list(SAMPLE_COLUMNS)].drop_duplicates().shape[0]
    if len(selected) != expected:
        raise ValueError(f"selected must have one row per sample, got {len(selected)}")
    stops = table[table["action_kind"] == "STOP"]
    outcomes = selected.get("outcome", pd.Series([""] * len(selected)))
    accuracy = float(selected["after_correct"].mean())
    stop_accuracy = float(stops["after_correct"].mean())
    return GreedySummary(
        n=len(selected),
        accuracy=accuracy,
        stop_accuracy=stop_accuracy,
        accuracy_gain=accuracy - stop_accuracy,
        mean_incremental_cost=float(selected["incremental_cost"].mean()),
        action_rate=float((selected["action_kind"] != "STOP").mean()),
        helpful_rate=float((outcomes == "helpful").mean()),
        harmful_rate=float((outcomes == "harmful").mean()),
    )
