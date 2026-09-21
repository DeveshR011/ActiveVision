"""Replay calibration thresholds without fitting or consulting test/confirmation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.inference import load_voi_policy
from activevision.decision.model import TARGET_COLUMN
from activevision.decision.ranking import choose_actions
from activevision.decision.ranking_safety import source_risk_bound


def diagnose(table, scores, harm, *, delta=0.05, max_risk=0.1):
    if set(table.protocol_split) != {"calibration"}:
        raise ValueError("diagnostics accept calibration only")
    thresholds = np.concatenate(([-1.0], np.linspace(0, 1, 101)))
    base = table[table.action_kind == "STOP"].groupby("sample_id")[TARGET_COLUMN].mean()
    active = table.action_kind.to_numpy() != "STOP"
    affordable = table.affordable.to_numpy(bool)
    positive = scores > 0
    rows = []
    selections = {}
    for threshold in thresholds:
        permitted = active & affordable & positive & (harm <= threshold)
        # Many thresholds admit the identical candidate set. Reuse the exact
        # shared selector result rather than validating/grouping it 102 times.
        key = np.packbits(permitted).tobytes()
        if key not in selections:
            selections[key] = choose_actions(table, scores, harm, threshold)
        chosen = selections[key]
        empirical, upper = source_risk_bound(chosen, delta=delta, threshold_count=len(thresholds), stop_only=threshold == -1)
        utility = chosen.groupby("sample_id")[TARGET_COLUMN].mean()
        action_rate = chosen.assign(acted=chosen.action_kind != "STOP").groupby("sample_id").acted.mean().mean()
        rows.append({"threshold": float(threshold), "action_rate": float(action_rate),
            "gain_over_stop": float((utility - base).mean()), "observed_source_mean_harm": empirical,
            "harm_upper_bound": upper, "confidence_bound_rejected": bool(upper > max_risk),
            "harm_rejected_positive_candidates": int(np.sum(active & affordable & positive & (harm > threshold))),
            "admitted_positive_candidates": int(np.sum(active & affordable & positive & (harm <= threshold))),
            "selected_predicted_utility": float(chosen.groupby("sample_id")._score.mean().mean())})
    return {"sources": int(table.sample_id.nunique()), "active_candidates": int(active.sum()),
        "unaffordable_candidates": int(np.sum(active & ~affordable)),
        "nonpositive_utility_candidates": int(np.sum(active & affordable & ~positive)),
        "positive_utility_candidates": int(np.sum(active & affordable & positive)),
        "thresholds": rows, "interpretation": "corrective_calibration_diagnostics_not_confirmation"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new diagnostic artifact")
    summary = json.loads((args.run / "model_audit.json").read_text())
    if sha256_file(args.ledger) != summary["input_sha256"]:
        raise ValueError("ledger is not bound to fitted model")
    policy = load_voi_policy(args.run / "model.joblib", args.run / "model_audit.json", args.run / "protocol.json")
    estimator = policy.estimator
    safety = estimator.safety_calibration
    table = pd.read_csv(args.ledger, low_memory=False)
    profile = json.loads((args.run / "protocol.json").read_text())["gate_hardware_profile"]
    table = table[(table.protocol_split == "calibration") & (table.hardware_profile == profile)
                  & table.sample_id.isin(safety["risk_sources"])].reset_index(drop=True)
    if set(table.sample_id) != set(safety["risk_sources"]):
        raise ValueError("risk-source population mismatch")
    result = diagnose(table, estimator.predict(table), estimator.predict_harm(table),
                      delta=safety["confidence_delta"])
    result.update({"model_sha256": sha256_file(args.run / "model.joblib"),
                   "ledger_sha256": sha256_file(args.ledger), "harm_correction": estimator.harm_bound.correction,
                   "test_rows_used": 0, "confirmation_rows_used": 0})
    atomic_write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "thresholds"}, indent=2))
    for row in result["thresholds"]:
        if row["action_rate"] > 0:
            print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
