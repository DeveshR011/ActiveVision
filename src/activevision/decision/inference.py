"""Hash-verified, fail-closed inference for the fitted VOI decision layer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from activevision.artifacts import sha256_file
from activevision.decision.model import (
    PERMITTED_FEATURES,
    TARGET_ONLY_COLUMNS,
    SafeVOIEstimator,
    validate_feature_contract,
)
from activevision.decision.ranking import RankedVOIEstimator, choose_actions, model_contract
from activevision.decision.readiness_v5 import validate_candidates


def feature_schema_hash() -> str:
    return hashlib.sha256(json.dumps(PERMITTED_FEATURES).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LoadedVOIPolicy:
    estimator: SafeVOIEstimator | RankedVOIEstimator
    model_hash: str
    protocol_hash: str
    schema_hash: str

    def decide(self, candidates: pd.DataFrame) -> dict[str, object]:
        leaked = set(candidates.columns) & TARGET_ONLY_COLUMNS
        if leaked:
            raise ValueError(f"target-only fields supplied at inference: {sorted(leaked)}")
        if isinstance(self.estimator, RankedVOIEstimator):
            validate_candidates(candidates)
            if self.estimator.harm_threshold is None:
                raise ValueError("v5 policy has no calibrated harm cutoff")
            scores = self.estimator.predict(candidates)
            harm = self.estimator.predict_harm(candidates)
            selected = choose_actions(candidates, scores, harm, self.estimator.harm_threshold)
            if len(selected) != 1:
                raise ValueError("live inference accepts exactly one state")
            chosen = selected.iloc[0]
            explanations = candidates[["action_key", "action_kind"]].copy()
            explanations["score"] = scores
            explanations["harm_upper"] = harm
            explanations["admissible"] = (
                (candidates.action_kind == "STOP") | (
                    candidates.affordable & (scores > 0)
                    & (harm <= self.estimator.harm_threshold)))
            return {"status": "VOI_V5_DECISION", "action_key": str(chosen.action_key),
                    "action_kind": str(chosen.action_kind), "fallback_to_stop": chosen.action_kind == "STOP",
                    "score": float(chosen._score), "harm_upper": float(chosen._harm),
                    "model_sha256": self.model_hash, "protocol_sha256": self.protocol_hash,
                    "feature_schema_sha256": self.schema_hash,
                    "candidates": explanations.to_dict("records")}
        validate_feature_contract(candidates)
        required = {"affordable", "action_kind", "action_key"}
        missing = required - set(candidates.columns)
        if missing:
            raise ValueError(f"VOI candidates are missing {sorted(missing)}")
        if candidates["action_key"].duplicated().any():
            raise ValueError("VOI candidate action keys must be unique")
        stop = candidates[candidates["action_kind"] == "STOP"]
        if len(stop) != 1 or not bool(stop.iloc[0]["affordable"]):
            raise ValueError("VOI inference requires exactly one affordable STOP")
        features = candidates[list(PERMITTED_FEATURES)]
        utility = self.estimator.predict(features)
        harm = self.estimator.predict_harm(features)
        if self.estimator.harm_threshold is None:
            raise ValueError("VOI model has no frozen harm threshold")
        scored = candidates[["action_key", "action_kind", "incremental_cost"]].copy()
        scored["predicted_utility"] = utility
        scored["predicted_harm"] = harm
        scored["affordable"] = candidates["affordable"].astype(bool).to_numpy()
        scored["harm_safe"] = (
            (scored["action_kind"] == "STOP")
            | (scored["predicted_harm"] <= self.estimator.harm_threshold)
        )
        scored["admissible"] = scored["affordable"] & scored["harm_safe"]
        admissible = scored[scored["admissible"]].sort_values(
            ["predicted_utility", "incremental_cost", "action_key"],
            ascending=[False, True, True],
            kind="stable",
        )
        if admissible.empty:
            raise AssertionError("affordable STOP must keep the policy fail-closed")
        chosen = admissible.iloc[0]
        return {
            "status": "VOI_DECISION",
            "action_key": str(chosen["action_key"]),
            "action_kind": str(chosen["action_kind"]),
            "predicted_utility": float(chosen["predicted_utility"]),
            "predicted_harm": float(chosen["predicted_harm"]),
            "harm_threshold": float(self.estimator.harm_threshold),
            "fallback_to_stop": bool(chosen["action_kind"] == "STOP"),
            "model_sha256": self.model_hash,
            "protocol_sha256": self.protocol_hash,
            "feature_schema_sha256": self.schema_hash,
            "candidates": scored.replace({np.nan: None}).to_dict("records"),
        }


def load_voi_policy(
    model_path: Path, summary_path: Path, frozen_protocol_path: Path
) -> LoadedVOIPolicy:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_protocol_path.read_text(encoding="utf-8"))
    model_hash = sha256_file(model_path)
    if frozen.get("schema_version") == 5:
        if summary.get("status") != "VOI_V5_FITTED_CONFIRMATION_PENDING":
            raise ValueError("v5 summary is not fitted")
        if summary.get("model_sha256") != model_hash:
            raise ValueError("v5 model hash mismatch")
        if summary.get("frozen_protocol_sha256") != sha256_file(frozen_protocol_path):
            raise ValueError("v5 frozen protocol hash mismatch")
        if frozen.get("model_contract") != model_contract():
            raise ValueError("v5 model contract mismatch")
        if summary.get("input_sha256") != frozen.get("input_hashes", {}).get("unified_ledger"):
            raise ValueError("v5 ledger hash mismatch")
        estimator = joblib.load(model_path)
        if not isinstance(estimator, RankedVOIEstimator) or estimator.harm_threshold is None:
            raise ValueError("v5 requires a calibrated RankedVOIEstimator")
        return LoadedVOIPolicy(estimator, model_hash, sha256_file(frozen_protocol_path),
            hashlib.sha256(json.dumps(model_contract(), sort_keys=True).encode()).hexdigest())
    if summary.get("status") != "VOI_MODEL_FITTED_AND_EVALUATED":
        raise ValueError("VOI summary is not fitted-and-evaluated")
    if summary.get("model_sha256") != model_hash:
        raise ValueError("VOI model hash does not match its audit summary")
    if tuple(summary.get("categorical_features", ())) + tuple(
        summary.get("numeric_features", ())
    ) != PERMITTED_FEATURES:
        raise ValueError("VOI feature schema does not match this runtime")
    hashes = frozen.get("input_hashes") or {}
    if summary.get("input_sha256") != hashes.get("unified_ledger"):
        raise ValueError("VOI summary is not bound to the frozen ledger")
    estimator = joblib.load(model_path)
    if not isinstance(estimator, SafeVOIEstimator):
        raise TypeError("VOI model artifact has an unsupported type")
    return LoadedVOIPolicy(
        estimator=estimator,
        model_hash=model_hash,
        protocol_hash=str(hashes.get("protocol")),
        schema_hash=feature_schema_hash(),
    )
