"""Merge inspection and restoration evidence into one action-value schema."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from activevision.decision.counterfactual import action_utility
from activevision.decision.protocol import VOIProtocol

UNIFIED_LEDGER_SCHEMA_VERSION = 1


def _entropy(probability: float) -> float:
    p = float(np.clip(probability, 1e-7, 1.0 - 1e-7))
    return float(-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)))


def _confidence(probability: float) -> float:
    return max(float(probability), 1.0 - float(probability))


def _inspection_rows(
    actions: pd.DataFrame,
    *,
    profile: str,
    budget: float,
    protocol: VOIProtocol,
) -> pd.DataFrame:
    table = actions.copy()
    table["evidence_source"] = "inspection"
    table["hardware_profile"] = profile
    table["compute_budget"] = budget
    table["target_risk"] = protocol.target_risk
    table["human_review_cost"] = protocol.human_review_cost
    table["candidate_count"] = 1
    table["expected_after_correct"] = table["after_correct"].astype(float)
    table["expected_risk_reduction"] = table["risk_reduction"].astype(float)
    table["helpful_probability"] = (table["outcome"] == "helpful").astype(float)
    table["harmful_probability"] = (table["outcome"] == "harmful").astype(float)
    table["expected_utility"] = (
        table["expected_risk_reduction"]
        - protocol.cost_weight * table["incremental_cost"]
    )
    table["utility"] = table["expected_utility"]
    table["cost_fraction_of_budget"] = table["incremental_cost"] / budget
    table["remaining_budget_fraction"] = 1.0
    table["affordable"] = table["incremental_cost"] <= budget
    table["calibration_exact"] = True
    table["candidate_seed"] = pd.NA
    return table


def _restoration_rows(
    actions: pd.DataFrame,
    restorations: pd.DataFrame,
    *,
    profile: str,
    budget: float,
    generative_cost: float,
    protocol: VOIProtocol,
) -> pd.DataFrame:
    required = {
        "category",
        "split_seed",
        "severity",
        "index",
        "candidate_seed",
        "label",
        "original_prob",
        "original_prediction",
        "original_correct",
        "restored_prob",
        "restored_prediction",
        "restored_correct",
        "risk_reduction",
        "outcome",
    }
    missing = required - set(restorations.columns)
    if missing:
        raise ValueError(
            f"restoration outcomes are missing columns {sorted(missing)}"
        )

    source_map = (
        actions[
            ["category", "split_seed", "severity", "sample_index", "sample_path"]
        ]
        .drop_duplicates()
        .rename(columns={"sample_index": "index"})
    )
    joined = restorations.merge(
        source_map,
        on=["category", "split_seed", "severity", "index"],
        how="left",
        validate="many_to_one",
    )
    if joined["sample_path"].isna().any():
        raise ValueError("restoration outcomes do not map to action-ledger sources")

    rows: list[dict[str, object]] = []
    group_columns = [
        "category",
        "split_seed",
        "severity",
        "index",
        "sample_path",
    ]
    for keys, frame in joined.groupby(group_columns, sort=True, dropna=False):
        frame = frame.sort_values("candidate_seed", kind="mergesort")
        chosen = frame.iloc[0]
        candidate_count = len(frame)
        # Hardware calibration prices one restore_multi invocation across all
        # candidates. Classifier inference remains one pass per candidate.
        total_cost = generative_cost + candidate_count
        before_correct = int(chosen["original_correct"])
        expected_after = float(frame["restored_correct"].mean())
        expected_reduction = expected_after - before_correct
        before_prob = float(chosen["original_prob"])
        after_prob = float(chosen["restored_prob"])
        rows.append(
            {
                "category": keys[0],
                "split_seed": int(keys[1]),
                "severity": int(keys[2]),
                "sample_index": int(keys[3]),
                "sample_path": keys[4],
                "action_key": f"restore:generative:consistency{candidate_count}",
                "action_kind": "RESTORE",
                "evidence_source": "restoration",
                "hardware_profile": profile,
                "compute_budget": budget,
                "target_risk": protocol.target_risk,
                "human_review_cost": protocol.human_review_cost,
                "candidate_count": candidate_count,
                "candidate_seed": int(chosen["candidate_seed"]),
                "resolution": 128,
                "preset_id": pd.NA,
                "view_left": 0,
                "view_top": 0,
                "view_width": pd.NA,
                "view_height": pd.NA,
                "view_fraction": 1.0,
                "label": int(chosen["label"]),
                "before_prob": before_prob,
                "before_confidence": float(
                    chosen.get("original_confidence", _confidence(before_prob))
                ),
                "before_entropy": float(
                    chosen.get("original_entropy", _entropy(before_prob))
                ),
                "before_prediction": int(chosen["original_prediction"]),
                "before_correct": before_correct,
                "after_prob": after_prob,
                "after_confidence": float(
                    chosen.get("restored_confidence", _confidence(after_prob))
                ),
                "after_entropy": float(
                    chosen.get("restored_entropy", _entropy(after_prob))
                ),
                "after_prediction": int(chosen["restored_prediction"]),
                "after_correct": int(chosen["restored_correct"]),
                "expected_after_correct": expected_after,
                "prob_shift": after_prob - before_prob,
                "embedding_l2": float(chosen.get("embedding_l2", math.nan)),
                "embedding_cosine_distance": float(
                    chosen.get("embedding_cosine_distance", math.nan)
                ),
                "outcome": str(chosen["outcome"]),
                "risk_reduction": int(chosen["risk_reduction"]),
                "expected_risk_reduction": expected_reduction,
                "helpful_probability": float((frame["outcome"] == "helpful").mean()),
                "harmful_probability": float((frame["outcome"] == "harmful").mean()),
                "incremental_cost": total_cost,
                "utility": action_utility(
                    before_correct,
                    int(chosen["restored_correct"]),
                    total_cost,
                    cost_weight=protocol.cost_weight,
                ),
                "expected_utility": (
                    expected_reduction - protocol.cost_weight * total_cost
                ),
                "cost_fraction_of_budget": total_cost / budget,
                "remaining_budget_fraction": 1.0,
                "affordable": total_cost <= budget,
                "calibration_exact": all(
                    column in frame.columns
                    for column in (
                        "original_confidence",
                        "original_entropy",
                        "restored_confidence",
                        "restored_entropy",
                    )
                ),
                "protocol_hash": pd.NA,
            }
        )
    return pd.DataFrame.from_records(rows)


def unify_action_evidence(
    actions: pd.DataFrame,
    restorations: pd.DataFrame,
    *,
    tier3_pricings: dict[str, float],
    protocol: VOIProtocol,
) -> pd.DataFrame:
    """Return one schema across inspection and generative-restoration actions."""
    required_actions = {
        "category",
        "split_seed",
        "severity",
        "sample_index",
        "sample_path",
        "action_key",
        "action_kind",
        "incremental_cost",
        "outcome",
    }
    missing = required_actions - set(actions.columns)
    if missing:
        raise ValueError(f"action ledger is missing columns {sorted(missing)}")
    frames: list[pd.DataFrame] = []
    for profile, hardware in protocol.hardware_profiles.items():
        if profile not in tier3_pricings:
            raise ValueError(f"tier3 pricing is missing profile {profile!r}")
        frames.append(
            _inspection_rows(
                actions,
                profile=profile,
                budget=hardware.compute_budget,
                protocol=protocol,
            )
        )
        frames.append(
            _restoration_rows(
                actions,
                restorations,
                profile=profile,
                budget=hardware.compute_budget,
                generative_cost=float(tier3_pricings[profile]),
                protocol=protocol,
            )
        )
    # Drop only per-frame all-NA columns before taking the union. Pandas is
    # deprecating dtype inference from such columns, while the other evidence
    # frame still supplies the column and its real dtype.
    table = pd.concat(
        [frame.dropna(axis=1, how="all") for frame in frames],
        ignore_index=True,
        sort=False,
    )
    table.insert(0, "schema_version", UNIFIED_LEDGER_SCHEMA_VERSION)
    key = [
        "category",
        "split_seed",
        "severity",
        "sample_index",
        "hardware_profile",
        "action_key",
    ]
    if table.duplicated(key).any():
        raise ValueError("unified ledger has duplicate state/action rows")
    numeric = [
        "before_prob",
        "before_confidence",
        "before_entropy",
        "expected_after_correct",
        "expected_risk_reduction",
        "incremental_cost",
        "expected_utility",
        "cost_fraction_of_budget",
    ]
    if not np.isfinite(table[numeric].to_numpy(dtype=np.float64)).all():
        raise ValueError("unified ledger contains non-finite required values")
    return table
