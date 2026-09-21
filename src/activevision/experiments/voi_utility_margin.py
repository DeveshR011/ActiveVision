"""Corrective margin experiment: select on grouped development, replay calibration.

This produces an offline experimental policy specification, not a deployable
model bundle. Existing models and protocols are never changed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.inference import load_voi_policy
from activevision.decision.model import TARGET_COLUMN
from activevision.decision.ranking import fit_utility, engineer_transfer_features, choose_actions, stop_relative_scores
from activevision.experiments.diagnose_voi_thresholds import diagnose


def select_margin(development, config, design):
    if set(development.protocol_split) != {"development"}:
        raise ValueError("margin selection requires development only")
    scored = []
    overlaps = []
    for fold, (train, val) in enumerate(GroupKFold(design["development_folds"]).split(
            development, groups=development.sample_id)):
        training, validation = development.iloc[train], development.iloc[val].copy()
        overlap = set(training.sample_id) & set(validation.sample_id)
        if overlap:
            raise ValueError("development fold source overlap")
        overlaps.append(len(overlap))
        predictor = fit_utility(training, config, 20260901 + fold)
        predictions = predictor.predict(engineer_transfer_features(validation))
        if config.objective == "pairwise":
            predictions = stop_relative_scores(validation, predictions)
        validation["oof_score"] = predictions
        scored.append(validation)
    data = pd.concat(scored, ignore_index=True)
    base = data[data.action_kind == "STOP"].groupby("sample_id")[TARGET_COLUMN].mean()
    results = []
    for margin in design["utility_margins"]:
        chosen = choose_actions(data, data.oof_score.to_numpy() - margin, np.zeros(len(data)), 1)
        gain = float((chosen.groupby("sample_id")[TARGET_COLUMN].mean() - base).mean())
        harm = float(chosen.groupby("sample_id").harmful_probability.mean().mean())
        rate = float(chosen.assign(acted=chosen.action_kind != "STOP").groupby("sample_id").acted.mean().mean())
        results.append({"margin": margin, "gain": gain, "empirical_harm": harm, "action_rate": rate})
    eligible = [r for r in results if r["empirical_harm"] <= design["max_source_mean_harm"]]
    if not eligible:
        raise ValueError("no development-supported margin; do not inspect calibration")
    selected = max(eligible, key=lambda r: (r["gain"], -r["empirical_harm"], r["margin"]))
    return {"selected_margin": selected["margin"], "candidates": results, "fold_source_overlaps": overlaps,
            "interpretation": "development_selection_scores_not_independent_performance"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=Path("configs/voi_utility_margin_v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new versioned experiment directory")
    design = json.loads(args.design.read_text())
    if (design["max_source_mean_harm"] != 0.1 or design["risk_delta"] != 0.05 or
            design["harm_threshold_count"] != 102 or design["confirmation_permitted"] is not False):
        raise ValueError("experiment must preserve the frozen risk contract")
    policy = load_voi_policy(args.run / "model.joblib", args.run / "model_audit.json", args.run / "protocol.json")
    summary = json.loads((args.run / "model_audit.json").read_text())
    if sha256_file(args.ledger) != summary["input_sha256"]:
        raise ValueError("ledger hash mismatch")
    table = pd.read_csv(args.ledger, low_memory=False)
    profile = json.loads((args.run / "protocol.json").read_text())["gate_hardware_profile"]
    development = table[(table.protocol_split == "development") & (table.hardware_profile == profile)].copy()
    selection = select_margin(development, policy.estimator.config, design)
    args.output.mkdir(parents=True)
    frozen = {"schema_version": 1, "status": "CORRECTIVE_MARGIN_FROZEN_BEFORE_CALIBRATION_REPLAY",
              "design": design, "selection": selection,
              "input_hashes": {"model": sha256_file(args.run / "model.joblib"),
                               "ledger": sha256_file(args.ledger), "design": sha256_file(args.design),
                               "base_protocol": sha256_file(args.run / "protocol.json"),
                               "implementation": sha256_file(Path(__file__))},
              "confirmation_evaluated": False, "publication_claim_authorized": False}
    atomic_write_json(args.output / "protocol.json", frozen)
    safety = policy.estimator.safety_calibration
    calibration = table[(table.protocol_split == "calibration") & (table.hardware_profile == profile)
                        & table.sample_id.isin(safety["risk_sources"])].reset_index(drop=True)
    if set(calibration.sample_id) != set(safety["risk_sources"]):
        raise ValueError("risk source mismatch")
    result = diagnose(calibration, policy.estimator.predict(calibration) - selection["selected_margin"],
                      policy.estimator.predict_harm(calibration), delta=design["risk_delta"], max_risk=0.1)
    eligible = [r for r in result["thresholds"] if not r["confidence_bound_rejected"]]
    chosen = max(eligible, key=lambda r: (r["gain_over_stop"], -r["harm_upper_bound"], -r["threshold"]))
    result.update({"chosen": chosen, "margin": selection["selected_margin"],
                   "protocol_sha256": sha256_file(args.output / "protocol.json"),
                   "useful_non_stop_on_calibration": chosen["action_rate"] > 0 and chosen["gain_over_stop"] > 0,
                   "confirmation_rows_used": 0, "test_rows_used": 0,
                   "deployment_authorized": False, "ppo_authorized": False})
    atomic_write_json(args.output / "result.json", result)
    print(json.dumps({"selection": selection, "calibration_choice": chosen}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
