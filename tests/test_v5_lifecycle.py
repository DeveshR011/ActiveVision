import json

import joblib
import numpy as np
import pandas as pd
import pytest

from activevision.artifacts import sha256_file
from activevision.decision.confirmation_attempts import reserve_attempt
from activevision.decision.inference import load_voi_policy
from activevision.decision.model import TARGET_ONLY_COLUMNS
from activevision.decision.ranking import (RankedVOIEstimator, RankerConfig,
    calibrate_ranked_harm_threshold, model_contract, nested_group_model_selection)
from activevision.decision.readiness_v5 import audit_v5_table
from activevision.experiments.confirmation_v5 import paired_comparison
from tests.test_voi_ranking import _ledger


def populations():
    dev, cal = _ledger(), _ledger("calibration")
    cal.sample_id = "cal-" + cal.sample_id
    cal.sample_index += 100
    return dev, cal


@pytest.mark.parametrize("corruption", ["feature", "overlap", "target", "duplicate", "stop", "groups", "bool"])
def test_readiness_rejects_invalid_ledgers(corruption):
    dev, cal = populations()
    table = pd.concat([dev, cal], ignore_index=True)
    if corruption == "feature":
        table = table.drop(columns="before_prob")
    elif corruption == "overlap":
        table.loc[table.protocol_split == "calibration", "sample_id"] = "source-0"
    elif corruption == "target":
        table.loc[0, "expected_utility"] = np.inf
    elif corruption == "duplicate":
        table = pd.concat([table, table.iloc[[0]]])
    elif corruption == "stop":
        table = table[table.action_kind != "STOP"]
    elif corruption == "groups":
        table = table[~((table.protocol_split == "development") & (table.sample_index > 1))]
    else:
        table.affordable = "False"
    with pytest.raises(ValueError):
        audit_v5_table(table)


def test_final_search_does_not_select_from_outer_scores(monkeypatch):
    calls = 0
    def score(train, validation, config, **kwargs):
        nonlocal calls
        calls += 1
        assert not set(train.sample_id) & set(validation.sample_id)
        # 3 outer folds x (2 candidates x 2 inner folds + 1 evaluation).
        winner = 5 if calls <= 15 else 7
        return {"constrained_score": float(config.max_leaf_nodes == winner)}
    monkeypatch.setattr("activevision.decision.ranking._validation_score", score)
    result = nested_group_model_selection(_ledger(),
        configs=(RankerConfig(5, 1), RankerConfig(7, 1)), outer_splits=3, inner_splits=2)
    assert all(f["selected_config"]["max_leaf_nodes"] == 5 for f in result["outer_results"])
    assert result["selected_config"]["max_leaf_nodes"] == 7


def test_audit_checks_actual_fold_sizes_for_unequal_source_weights():
    dev = _ledger(groups=6)
    pieces = [dev]
    for index in range(20):
        duplicate_states = dev[dev.sample_id.isin(["source-0", "source-1"])].copy()
        duplicate_states.sample_index += 1000 + index * 10
        pieces.append(duplicate_states)
    _, cal = populations()
    table = pd.concat([*pieces, cal], ignore_index=True)
    with pytest.raises(ValueError, match="actual outer training fold"):
        audit_v5_table(table)


def test_v5_fit_load_live_and_paired_decisions_match(tmp_path):
    dev, cal = populations()
    estimator = RankedVOIEstimator(RankerConfig(5, 1, max_iter=5)).fit(dev)
    calibrate_ranked_harm_threshold(cal, estimator, max_harmful_action_rate=.1, grid_size=3)
    model = tmp_path / "model.joblib"
    joblib.dump(estimator, model)
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"schema_version": 5, "model_contract": model_contract(),
        "input_hashes": {"unified_ledger": "test-ledger"}}))
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"status": "VOI_V5_FITTED_CONFIRMATION_PENDING",
        "model_sha256": sha256_file(model), "frozen_protocol_sha256": sha256_file(frozen),
        "input_sha256": "test-ledger"}))
    policy = load_voi_policy(model, summary, frozen)
    candidates = cal.iloc[:2].drop(columns=list(TARGET_ONLY_COLUMNS & set(cal)))
    decision = policy.decide(candidates)
    assert decision["fallback_to_stop"] is True
    evaluation = cal.copy()
    evaluation["after_confidence"] = .9
    evaluation["expected_risk_reduction"] = evaluation.expected_utility + .05 * evaluation.incremental_cost
    _, metrics = paired_comparison(evaluation, estimator,
        {"fixed_action_keys": ["resolution:96"], "cascade_action_keys": ["stop", "resolution:96"],
         "cascade_confidence": .95}, .05)
    assert metrics["states"] == 12
    assert metrics["voi"] == 0
    candidates["label"] = 1
    with pytest.raises(ValueError, match="target-only"):
        policy.decide(candidates)


def test_registry_detects_overlap_across_protocols_and_reserves_before_failure(tmp_path):
    kwargs = dict(sources={"a", "b"}, model_hash="m", protocol_hash="v5", seal_hash="s")
    reserve_attempt(tmp_path, **kwargs, stage="generation")
    first = reserve_attempt(tmp_path, **kwargs, stage="evaluation")
    assert first["context"] == "first_sealed_evaluation"
    kwargs.update(protocol_hash="v6", sources={"b", "c"})
    assert reserve_attempt(tmp_path, **kwargs, stage="evaluation")["context"] == "corrective"
    assert len(list(tmp_path.glob("attempt-*.json"))) == 3
