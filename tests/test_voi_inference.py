from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from activevision.decision.attempts import record_evaluation_attempt
from activevision.decision.inference import LoadedVOIPolicy
from activevision.decision.model import NUMERIC_FEATURES, SafeVOIEstimator


class FixtureHead:
    def __init__(self, values: dict[str, float]) -> None:
        self.values = values

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return features["action_key"].map(self.values).to_numpy(dtype=float)


def candidates() -> pd.DataFrame:
    rows = []
    for key, kind, cost in (("stop", "STOP", 0.0), ("safe", "CROP", 1.0), ("unsafe", "CROP", 1.0)):
        row = {
            "category": "pill",
            "action_kind": kind,
            "action_key": key,
            "hardware_profile": "resident",
            "evidence_source": "inspection",
            "affordable": True,
            "incremental_cost": cost,
        }
        for feature in NUMERIC_FEATURES:
            row.setdefault(feature, 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def test_inference_rejects_unsafe_best_action_and_explains_decision() -> None:
    estimator = SafeVOIEstimator(
        FixtureHead({"stop": 0.0, "safe": 0.5, "unsafe": 1.0}),
        FixtureHead({"stop": 0.0, "safe": 0.1, "unsafe": 0.8}),
        harm_threshold=0.2,
    )
    policy = LoadedVOIPolicy(estimator, "model", "protocol", "schema")
    decision = policy.decide(candidates())
    assert decision["action_key"] == "safe"
    assert not decision["fallback_to_stop"]
    assert next(row for row in decision["candidates"] if row["action_key"] == "unsafe")["admissible"] is False


def test_attempt_registry_marks_reused_population_corrective(tmp_path: Path) -> None:
    path = tmp_path / "attempts.json"
    first, _ = record_evaluation_attempt(path, protocol_hash="p", population_hash="x", model_hash="m1", model_summary_hash="s1", gate_status="NO_GO")
    second, registry = record_evaluation_attempt(path, protocol_hash="p", population_hash="x", model_hash="m2", model_summary_hash="s2", gate_status="NO_GO")
    assert first == "confirmatory"
    assert second == "corrective"
    assert len(registry["attempts"]) == 2
