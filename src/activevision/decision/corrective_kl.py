"""Explicitly opt-in corrective demo adapter, never deployment authorization."""

import copy
import json
import math

from activevision.artifacts import sha256_file
from activevision.decision.inference import LoadedVOIPolicy


class MarginUtility:
    def __init__(self, predictor, margin):
        self.predictor, self.margin = predictor, margin

    def predict(self, features):
        return self.predictor.predict(features) - self.margin


class CorrectiveKLPolicy:
    def __init__(self, policy, experiment_hash):
        self.policy, self.experiment_hash = policy, experiment_hash
        self.estimator = policy.estimator

    def decide(self, candidates):
        result = self.policy.decide(candidates)
        result.update(status="CORRECTIVE_KL_DEMO_DECISION", corrective_experiment_sha256=self.experiment_hash,
            fresh_certification=False, confirmation_authorized=False, deployment_authorized=False,
            ppo_authorized=False, publication_claim_authorized=False)
        return result


def load_corrective_kl_policy(base, experiment):
    result = json.loads((experiment / "result.json").read_text())
    specification = json.loads((experiment / "protocol.json").read_text())
    selection = json.loads((experiment / "selection.json").read_text())
    if (result.get("status") != "CORRECTIVE_USEFUL_NON_STOP" or result.get("fresh_certification") is not False
            or result.get("deployment_authorized") is not False or result.get("ppo_authorized") is not False):
        raise ValueError("only explicitly corrective, non-authorized useful policies can be demonstrated")
    for name, key in (("protocol.json", "protocol_sha256"), ("selection.json", "selection_sha256"),
                      ("decisions.csv", "decisions_sha256")):
        if sha256_file(experiment / name) != result[key]:
            raise ValueError(f"corrective artifact mismatch: {name}")
    if (specification["model_sha256"] != base.model_hash
            or specification["base_protocol_sha256"] != base.protocol_hash):
        raise ValueError("corrective experiment belongs to a different base model/protocol")
    chosen, margin = result["chosen"], result["margin"]
    if (margin != selection["selected_margin"] or chosen not in result["thresholds"]
            or not math.isfinite(margin) or margin < 0
            or not 0 < chosen["action_rate"] <= 1 or not chosen["gain_over_stop"] > 0
            or not 0 <= chosen["harm_upper_bound"] <= .1 or not 0 <= chosen["threshold"] <= 1):
        raise ValueError("invalid corrective policy selection")
    if base.estimator.config.objective != "regression":
        raise ValueError("corrective margin demo supports the regression baseline only")
    estimator = copy.copy(base.estimator)
    estimator.utility_model = MarginUtility(estimator.utility_model, margin)
    estimator.harm_threshold = chosen["threshold"]
    # Do not relabel the original calibration as evidence for a new policy.
    estimator.safety_calibration = None
    policy = LoadedVOIPolicy(estimator, base.model_hash, base.protocol_hash, base.schema_hash)
    return CorrectiveKLPolicy(policy, sha256_file(experiment / "result.json"))
