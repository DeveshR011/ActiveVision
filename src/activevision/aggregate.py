"""Aggregate per-seed results into mean +/- std.

Every experiment writes one row per seed and aggregates only at reporting time.
Aggregating at write time would throw away the raw observations, making it
impossible to check afterwards whether a difference between methods is larger
than the spread across seeds -- which is the entire reason for running seeds.

Shared here rather than reimplemented in five experiment scripts, so "mean over
seeds" means the same thing everywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Columns that identify a condition rather than measure an outcome.
DEFAULT_KEYS = ("method", "category", "axis", "severity", "cost_weight", "tier3_pricing")


def aggregate_seeds(
    frame: pd.DataFrame,
    keys: tuple[str, ...] = DEFAULT_KEYS,
    metrics: tuple[str, ...] = ("accuracy", "macro_f1", "auroc", "ece", "mean_cost"),
) -> pd.DataFrame:
    """Collapse per-seed rows to mean, std and n for each condition.

    Args:
        frame: Rows carrying a ``seed`` column.
        keys: Condition columns. Any absent from ``frame`` are ignored, so one
            call works for experiments with different shapes.
        metrics: Outcome columns to summarise. Absent ones are skipped.

    Returns:
        One row per condition with ``<metric>_mean``, ``<metric>_std`` and
        ``n_seeds``. ``std`` is the sample standard deviation (ddof=1), which is
        ``NaN`` for a single seed -- deliberately, because a single seed has no
        measurable spread and reporting 0.0 would imply certainty it has not
        earned.

    Raises:
        ValueError: If ``frame`` has no ``seed`` column.
    """
    if "seed" not in frame.columns:
        raise ValueError(
            "no 'seed' column: results were written without seed provenance, so "
            "they cannot be aggregated. Re-run with seeds recorded per row."
        )

    present_keys = [k for k in keys if k in frame.columns]
    present_metrics = [m for m in metrics if m in frame.columns]
    if not present_keys:
        raise ValueError(f"none of the key columns {keys} are present")
    if not present_metrics:
        raise ValueError(f"none of the metric columns {metrics} are present")

    grouped = frame.groupby(list(present_keys), dropna=False)
    out = grouped[present_metrics].agg(["mean", "std"])
    out.columns = [f"{metric}_{stat}" for metric, stat in out.columns]
    out["n_seeds"] = grouped["seed"].nunique()
    return out.reset_index()


def format_mean_std(row: pd.Series, metric: str, decimals: int = 3) -> str:
    """Render one metric as ``mean +/- std``, or ``mean (1 seed)`` when alone."""
    mean = row.get(f"{metric}_mean")
    std = row.get(f"{metric}_std")
    if mean is None or not np.isfinite(mean):
        return "n/a"
    if std is None or not np.isfinite(std):
        return f"{mean:.{decimals}f} (1 seed)"
    return f"{mean:.{decimals}f} +/- {std:.{decimals}f}"


def separates(row: pd.Series, other: pd.Series, metric: str = "accuracy") -> bool:
    """Whether two conditions differ by more than their combined spread.

    A crude but honest guard against reading a difference that seed noise
    already explains. Not a significance test -- with five seeds it cannot be --
    but it stops a 1-point gap being reported as a finding when the spread is 3.
    """
    gap = abs(float(row[f"{metric}_mean"]) - float(other[f"{metric}_mean"]))
    spread = float(row.get(f"{metric}_std", np.nan)) + float(other.get(f"{metric}_std", np.nan))
    if not np.isfinite(spread):
        return False
    return gap > spread
