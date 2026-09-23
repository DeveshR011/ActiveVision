import json

import pytest

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.corrective_kl import load_corrective_kl_policy
from activevision.decision.inference import LoadedVOIPolicy
from activevision.decision.model import TARGET_ONLY_COLUMNS
from activevision.decision.ranking import RankedVOIEstimator, RankerConfig, calibrate_ranked_harm_threshold, choose_actions
from tests.test_voi_ranking import _ledger


def test_corrective_adapter_matches_shared_selector_without_mutating_base(tmp_path):
    dev = _ledger(groups=30)
    estimator = RankedVOIEstimator(RankerConfig(3, 1, max_iter=3)).fit(dev)
    cal = _ledger("calibration", groups=30)
    cal.sample_id = "cal-" + cal.sample_id
    calibrate_ranked_harm_threshold(cal, estimator, max_harmful_action_rate=.1, grid_size=3)
    base = LoadedVOIPolicy(estimator, "model", "protocol", "schema")
    threshold = base.estimator.harm_threshold
    # Synthetic metadata for adapter contract testing, not a calibration claim.
    chosen = {"action_rate": .1, "gain_over_stop": .01, "harm_upper_bound": .09, "threshold": 1.}
    atomic_write_json(tmp_path / "protocol.json", {"model_sha256": "model", "base_protocol_sha256": "protocol"})
    atomic_write_json(tmp_path / "selection.json", {"selected_margin": .01})
    (tmp_path / "decisions.csv").write_text("fixture")
    result = {"status": "CORRECTIVE_USEFUL_NON_STOP", "fresh_certification": False,
        "deployment_authorized": False, "ppo_authorized": False,
        "chosen": chosen, "thresholds": [chosen], "margin": .01}
    for file, key in (("protocol.json", "protocol_sha256"), ("selection.json", "selection_sha256"),
                      ("decisions.csv", "decisions_sha256")):
        result[key] = sha256_file(tmp_path / file)
    atomic_write_json(tmp_path / "result.json", result)
    policy = load_corrective_kl_policy(base, tmp_path)
    candidates = cal.iloc[:2].drop(columns=list(TARGET_ONLY_COLUMNS), errors="ignore")
    expected = choose_actions(candidates, estimator.predict(candidates) - .01, estimator.predict_harm(candidates), 1.)
    decision = policy.decide(candidates)
    assert decision["action_key"] == expected.iloc[0].action_key
    assert decision["status"] == "CORRECTIVE_KL_DEMO_DECISION"
    assert not decision["deployment_authorized"] and not decision["confirmation_authorized"]
    assert estimator.harm_threshold == threshold
    assert policy.estimator.safety_calibration is None
    with pytest.raises(ValueError, match="target-only"):
        policy.decide(candidates.assign(label=1))
    (tmp_path / "selection.json").write_text(json.dumps({"selected_margin": .02}))
    with pytest.raises(ValueError, match="artifact mismatch"):
        load_corrective_kl_policy(base, tmp_path)
