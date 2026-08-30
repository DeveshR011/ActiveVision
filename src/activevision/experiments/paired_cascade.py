"""Tune and evaluate the cascade on the frozen VOI source partitions.

The historical cascade artifact is scored on the classifier test split.  VOI
is scored on source-grouped partitions of the validation ledger, so averaging
the historical rows is not a paired comparison.  This module reconstructs the
same full-frame resolution stages from the ledger, tunes thresholds on VOI
development sources, and evaluates the untouched VOI test sources.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from activevision.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.baselines.cascade import run_cascade, stage_costs, tune_thresholds
from activevision.calibration import IDENTITY, Calibration
from activevision.config import load_config
from activevision.decision.protocol import load_voi_protocol

STATE_COLUMNS = ("category", "split_seed", "severity", "sample_index")


def _stage_table(table: pd.DataFrame) -> tuple[pd.DataFrame, tuple[int, ...]]:
    required = {
        *STATE_COLUMNS,
        "protocol_split",
        "hardware_profile",
        "evidence_source",
        "action_kind",
        "resolution",
        "after_prob",
        "label",
        "sample_id",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"paired cascade ledger is missing {sorted(missing)}")
    rows = table[
        (table["hardware_profile"] == "resident")
        & (table["evidence_source"] == "inspection")
        & table["action_kind"].isin(["STOP", "SET_RESOLUTION"])
    ].copy()
    resolutions = tuple(sorted(int(value) for value in rows["resolution"].unique()))
    if len(resolutions) < 2:
        raise ValueError("paired cascade requires at least two full-frame resolutions")
    duplicate = rows.duplicated([*STATE_COLUMNS, "resolution"])
    if duplicate.any():
        raise ValueError("paired cascade has duplicate state/resolution rows")
    probabilities = rows.pivot(index=list(STATE_COLUMNS), columns="resolution", values="after_prob")
    if probabilities[list(resolutions)].isna().any().any():
        raise ValueError("paired cascade has incomplete resolution stages")
    metadata = rows.groupby(list(STATE_COLUMNS), sort=False).agg(
        label=("label", "first"),
        protocol_split=("protocol_split", "first"),
        sample_id=("sample_id", "first"),
        label_count=("label", "nunique"),
        split_count=("protocol_split", "nunique"),
    )
    if (metadata[["label_count", "split_count"]] != 1).any().any():
        raise ValueError("paired cascade state metadata is inconsistent")
    return metadata.join(probabilities).reset_index(), resolutions


def evaluate_paired_cascade(
    table: pd.DataFrame,
    *,
    cost_weight: float,
    base_resolution: int,
    calibrations: dict[tuple[str, int, int], Calibration] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return state-level test outcomes and a weighted paired objective."""
    stages, resolutions = _stage_table(table)
    costs = stage_costs(resolutions, base_resolution)
    rows: list[dict[str, object]] = []
    for keys, frame in stages.groupby(
        ["category", "split_seed", "severity"], sort=True
    ):
        development = frame[frame["protocol_split"] == "development"]
        test = frame[frame["protocol_split"] == "test"]
        if development.empty or test.empty:
            raise ValueError(f"paired cascade cell {keys} lacks development or test rows")
        calibration = (calibrations or {}).get(
            (str(keys[0]), int(keys[1]), int(keys[2])), IDENTITY
        )
        dev_probs = development[list(resolutions)].to_numpy(dtype=np.float64)
        test_probs = test[list(resolutions)].to_numpy(dtype=np.float64)
        thresholds = tune_thresholds(
            dev_probs,
            development["label"].to_numpy(dtype=np.int64),
            costs,
            cost_weight=cost_weight,
            calibration=calibration,
        )
        result = run_cascade(test_probs, thresholds, costs, calibration=calibration)
        cumulative_cost = np.cumsum(np.asarray(costs, dtype=np.float64))
        for offset, (_, state) in enumerate(test.iterrows()):
            rows.append(
                {
                    "category": keys[0],
                    "split_seed": int(keys[1]),
                    "severity": int(keys[2]),
                    "sample_index": int(state["sample_index"]),
                    "sample_id": state["sample_id"],
                    "label": int(state["label"]),
                    "prediction": int(result.predictions[offset]),
                    "correct": int(result.predictions[offset] == int(state["label"])),
                    "stage_used": int(result.stage_used[offset]),
                    "total_cost": float(cumulative_cost[result.stage_used[offset]]),
                    "thresholds": json.dumps(list(thresholds)),
                }
            )
    outcomes = pd.DataFrame.from_records(rows)
    outcomes["objective"] = outcomes["correct"] - cost_weight * outcomes["total_cost"]
    summary: dict[str, object] = {
        "status": "PAIRED_CASCADE_EVALUATED",
        "training_performed": False,
        "population": "frozen_voi_test_sources",
        "threshold_fit_population": "frozen_voi_development_sources",
        "resolutions": list(resolutions),
        "n": len(outcomes),
        "accuracy": float(outcomes["correct"].mean()),
        "mean_cost": float(outcomes["total_cost"].mean()),
        "objective": float(outcomes["objective"].mean()),
        "cost_weight": cost_weight,
    }
    return outcomes, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/voi_protocol.yaml"))
    parser.add_argument("--ledger", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mvtec/paired_cascade.csv"))
    args = parser.parse_args(argv)
    protocol = load_voi_protocol(args.protocol)
    config = load_config(args.config)
    table = pd.read_csv(args.ledger)
    calibrations: dict[tuple[str, int, int], Calibration] = {}
    cells = table[["category", "split_seed", "severity"]].drop_duplicates()
    for (category, seed), frame in cells.groupby(["category", "split_seed"]):
        checkpoint = torch.load(
            config.checkpoint_path(str(category), int(seed)),
            map_location="cpu",
            weights_only=True,
        )
        for severity in frame["severity"].unique():
            calibrations[(str(category), int(seed), int(severity))] = (
                Calibration.from_dict(
                    (checkpoint.get("calibration") or {}).get(str(int(severity)))
                )
            )
    outcomes, summary = evaluate_paired_cascade(
        table,
        cost_weight=protocol.cost_weight,
        base_resolution=config.image_size,
        calibrations=calibrations,
    )
    atomic_write_csv(args.output, outcomes)
    summary.update(
        {
            "input_hashes": {
                "ledger": sha256_file(args.ledger),
                "protocol": sha256_file(args.protocol),
            },
            "provenance": experiment_provenance(args.config, experiment="paired_cascade"),
        }
    )
    atomic_write_json(args.output.with_suffix(".json"), summary)
    print(f"paired cascade: n={summary['n']} objective={summary['objective']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
