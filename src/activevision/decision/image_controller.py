"""One-step inspection controller: observe, choose, execute, record.

Candidate features use only the initial observation. Unselected actions are
never evaluated. The deployment budget is incremental after that observation,
matching the training ledger's remaining_budget_fraction=1 convention.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from activevision.decision.ledger import initial_actions
from activevision.rl.reward import action_cost


def inspect_image(image, predictor, policy, env_config, protocol, *, category, seed=0,
                  severity=0, hardware_profile="resident"):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("inspection requires an RGB uint8 image")
    if hardware_profile not in protocol.hardware_profiles:
        raise ValueError("unknown hardware profile")
    started = time.perf_counter()
    before = predictor.predict_view(image, env_config.start_resolution)
    observed = time.perf_counter()
    actions = initial_actions(image.shape[:2], env_config)
    budget = protocol.hardware_profiles[hardware_profile].compute_budget
    rows = []
    for action in actions:
        area = image.shape[0] * image.shape[1]
        fraction = 1.0 if action.view is None else action.view.width * action.view.height / area
        rows.append({"category": category, "split_seed": seed, "severity": severity,
            "sample_index": 0, "hardware_profile": hardware_profile,
            "action_key": action.key, "action_kind": action.kind, "resolution": action.resolution,
            "view_fraction": fraction, "before_prob": before.prob,
            "before_confidence": before.confidence, "before_entropy": before.entropy,
            "incremental_cost": action.cost, "cost_fraction_of_budget": action.cost / budget,
            "remaining_budget_fraction": 1.0, "compute_budget": budget,
            "target_risk": protocol.target_risk, "human_review_cost": protocol.human_review_cost,
            "candidate_count": 1, "evidence_source": "inspection", "affordable": action.cost <= budget})
    candidates = pd.DataFrame(rows)
    decision = policy.decide(candidates)
    matching = [action for action in actions if action.key == decision["action_key"]]
    if len(matching) != 1:
        raise ValueError("policy selected an action outside the current candidate set")
    selected = matching[0]
    if selected.cost > budget:
        raise ValueError("policy selected an unaffordable action")
    chosen_at = time.perf_counter()
    view = image if selected.view is None else np.ascontiguousarray(selected.view.apply(image))
    after = before if selected.kind == "STOP" else predictor.predict_view(view, selected.resolution)
    completed = time.perf_counter()
    initial_cost = action_cost(env_config.start_resolution, env_config.base_resolution)
    result = {
        "status": "V5_IMAGE_INSPECTION_COMPLETED", "scope": "one_initial_inspection_action",
        "decision": decision, "action_key": selected.key, "action_kind": selected.kind,
        "resolution": selected.resolution,
        "crop": None if selected.view is None else {
            "left": selected.view.left, "top": selected.view.top,
            "width": selected.view.width, "height": selected.view.height},
        "before": {"probability": float(before.prob), "prediction": int(before.label),
                   "confidence": float(before.confidence)},
        "after": {"probability": float(after.prob), "prediction": int(after.label),
                  "confidence": float(after.confidence)},
        "cost": {"unit": "normalized_classifier_compute", "budget_scope": "after_initial_observation",
                 "initial_observation": float(initial_cost), "selected_action": float(selected.cost),
                 "total": float(initial_cost + selected.cost), "action_budget": float(budget),
                 "remaining_action_budget": float(budget - selected.cost)},
        "latency_ms": {"observation": (observed - started) * 1000,
                       "decision": (chosen_at - observed) * 1000,
                       "execution": (completed - chosen_at) * 1000,
                       "total": (completed - started) * 1000},
        "classifier_calls": 1 if selected.kind == "STOP" else 2,
        "deployment_authorized": False,
    }
    return result, view
