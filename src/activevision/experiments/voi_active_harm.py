"""Joint utility/harm screening on grouped development folds only."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.inference import load_voi_policy
from activevision.decision.joint_policy import select_joint_actions
from activevision.decision.model import TARGET_COLUMN
from activevision.decision.ranking import (
    _regressor, engineer_transfer_features, fit_utility, stop_relative_scores,
)
from activevision.decision.readiness_v5 import validate_outcomes


def policy_metrics(selected, baseline):
    active = selected.action_kind != "STOP"
    source = selected.assign(acted=active.astype(float)).groupby("sample_id").agg(
        utility=(TARGET_COLUMN, "mean"), harm=("harmful_probability", "mean"), acted=("acted", "mean"))
    rate = float(source.acted.mean())
    return {"gain": float((source.utility - baseline).mean()),
        "policy_source_mean_harm": float(source.harm.mean()), "action_rate": rate,
        "active_source_weighted_harm": float(source.harm.mean() / rate) if rate else None,
        "active_state_harm": float(selected.loc[active, "harmful_probability"].mean()) if active.any() else None,
        "active_states": int(active.sum()), "active_sources": int(selected.loc[active, "sample_id"].nunique())}


def screen(development, config, design):
    if set(development.protocol_split) != {"development"}:
        raise ValueError("joint selection accepts development only")
    validate_outcomes(development)
    scores, harms = np.zeros(len(development)), np.zeros(len(development))
    overlaps = []
    for fold, (train, val) in enumerate(GroupKFold(design["development_folds"]).split(
            development, groups=development.sample_id)):
        training, validation = development.iloc[train], development.iloc[val]
        overlap = set(training.sample_id) & set(validation.sample_id)
        if overlap:
            raise ValueError("source leakage across development folds")
        overlaps.append(len(overlap))
        features = engineer_transfer_features(validation)
        utility = fit_utility(training, config, 20260901 + fold)
        prediction = utility.predict(features)
        if config.objective == "pairwise":
            prediction = stop_relative_scores(validation, prediction)
        scores[val] = prediction
        harm = _regressor(config, 20261901 + fold).fit(
            engineer_transfer_features(training), training.harmful_probability)
        harms[val] = np.clip(harm.predict(features), 0, 1)
    baseline = development[development.action_kind == "STOP"].groupby("sample_id")[TARGET_COLUMN].mean()
    candidates = []
    for margin in design["utility_margins"]:
        for cap in design["predicted_harm_caps"]:
            selected = select_joint_actions(development, scores, harms, margin, cap)
            metrics = policy_metrics(selected, baseline)
            eligible = (metrics["action_rate"] > 0 and metrics["gain"] >= design["minimum_gain"]
                and metrics["policy_source_mean_harm"] <= design["max_policy_source_mean_harm"]
                and metrics["active_source_weighted_harm"] <= design["max_active_source_weighted_harm"])
            candidates.append({"margin": margin, "harm_cap": cap, **metrics, "eligible": eligible})
    eligible = [r for r in candidates if r["eligible"]]
    chosen = max(eligible, key=lambda r: (r["gain"], -r["active_source_weighted_harm"], r["margin"])) if eligible else None
    return {"status": "DEVELOPMENT_CANDIDATE" if chosen else "DEVELOPMENT_NO_GO", "chosen": chosen,
        "candidates": candidates, "fold_source_overlaps": overlaps,
        "interpretation": "model-selection scores only; not independent performance or risk certification",
        "calibration_outcomes_used": 0, "confirmation_rows_used": 0, "test_rows_used": 0,
        "ppo_authorized": False, "deployment_authorized": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "ledger", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new versioned output directory")
    design_path = Path("configs/voi_active_harm_v1.json")
    design = json.loads(design_path.read_text())
    if (design["minimum_gain"] != .01 or design["max_active_source_weighted_harm"] != .1
            or design["max_policy_source_mean_harm"] != .1 or design["confirmation_permitted"] is not False):
        raise ValueError("fixed utility and harm requirements must not be relaxed")
    policy = load_voi_policy(args.run / "model.joblib", args.run / "model_audit.json", args.run / "protocol.json")
    frozen = json.loads((args.run / "protocol.json").read_text())
    if sha256_file(args.ledger) != frozen["input_hashes"]["unified_ledger"]:
        raise ValueError("ledger hash mismatch")
    args.output.mkdir(parents=True)
    atomic_write_json(args.output / "protocol.json", {"design": design, "model_sha256": policy.model_hash,
        "base_protocol_sha256": policy.protocol_hash, "ledger_sha256": sha256_file(args.ledger),
        "implementation_sha256": sha256_file(Path(__file__)), "config": asdict(policy.estimator.config)})
    rows = pd.read_csv(args.ledger, low_memory=False)
    dev = rows[(rows.protocol_split == "development") & (rows.hardware_profile == frozen["gate_hardware_profile"])].copy()
    result = screen(dev, policy.estimator.config, design)
    result["protocol_sha256"] = sha256_file(args.output / "protocol.json")
    atomic_write_json(args.output / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
