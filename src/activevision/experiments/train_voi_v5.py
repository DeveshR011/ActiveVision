"""Fit the v5 ranker without consulting legacy test or confirmation outcomes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd

from activevision.artifacts import atomic_write_json, experiment_provenance, sha256_file
from activevision.decision.protocol import load_voi_protocol
from activevision.decision.readiness_v5 import audit_v5_table
from activevision.decision.ranking_safety import calibration_design, calibration_feasibility
from activevision.decision.ranking import (
    RankerConfig,
    RankedVOIEstimator,
    calibrate_ranked_harm_threshold,
    nested_group_model_selection,
    model_contract,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument(
        "--protocol", type=Path, default=Path("configs/voi_protocol_v5.yaml")
    )
    parser.add_argument(
        "--frozen-protocol",
        type=Path,
        default=Path("outputs/mvtec/voi_protocol_v5.json"),
    )
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv")
    )
    parser.add_argument(
        "--output", type=Path,
    )
    parser.add_argument(
        "--model-output", type=Path, default=Path("outputs/mvtec/voi_model_v5.joblib")
    )
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = Path("outputs/mvtec/voi_model_v5_audit.json" if args.fit
                           else "outputs/mvtec/voi_model_v5_readiness.json")
    if args.fit != args.authorize_training:
        parser.error("v5 fitting requires both --fit and --authorize-training")
    protocol = load_voi_protocol(args.protocol)
    if protocol.schema_version != 5:
        raise ValueError("train_voi_v5 requires the schema-5 protocol")
    if not args.frozen_protocol.is_file():
        raise FileNotFoundError(
            "freeze the v5 protocol with an external confirmation manifest first"
        )
    frozen = json.loads(args.frozen_protocol.read_text(encoding="utf-8"))
    if frozen.get("schema_version") != 5:
        raise ValueError("frozen protocol is not schema 5")
    frozen_hashes = frozen.get("input_hashes") or {}
    if frozen_hashes.get("protocol") != sha256_file(args.protocol):
        raise ValueError("frozen protocol does not bind the current v5 config")
    if frozen_hashes.get("unified_ledger") != sha256_file(args.input):
        raise ValueError("frozen protocol does not bind the current action ledger")
    if frozen.get("model_contract") != model_contract():
        raise ValueError("frozen model contract differs; freeze a new versioned artifact")
    design = frozen.get("calibration_design")
    if design is not None and design != calibration_design(max_risk=protocol.go_no_go.max_harmful_action_rate):
        raise ValueError("frozen calibration design differs from runtime")
    table = pd.read_csv(args.input)
    readiness = audit_v5_table(table, hardware_profile=protocol.gate_hardware_profile)
    development = table[table["protocol_split"] == "development"].copy()
    calibration = table[
        (table["protocol_split"] == "calibration")
        & (table["hardware_profile"] == protocol.gate_hardware_profile)
    ].copy()
    metrics: dict[str, object] = {
        "readiness": readiness,
        "development_rows": len(development),
        "calibration_rows": len(calibration),
        "legacy_test_rows_used": 0,
        "confirmation_rows_used": 0,
    }
    feasibility = calibration_feasibility(
        int(calibration.sample_id.nunique()), max_risk=protocol.go_no_go.max_harmful_action_rate)
    metrics["calibration_feasibility"] = feasibility
    design_satisfied = design is None or feasibility["calibration_sources"] >= design["minimum_calibration_sources"]
    feasibility["frozen_design_satisfied"] = design_satisfied
    if not feasibility["non_stop_feasible"] or not design_satisfied:
        # A rejected refit must not replace an existing fitted model's audit.
        blocked_output = args.output.with_name(args.output.stem + "_blocked.json") if args.fit else args.output
        atomic_write_json(blocked_output, {
            "status": "VOI_V5_BLOCKED_CALIBRATION_INFEASIBLE", "training_performed": False,
            "metrics": metrics, "frozen_protocol_sha256": sha256_file(args.frozen_protocol),
            "input_sha256": sha256_file(args.input), "publication_claim_authorized": False,
            "ppo_authorized": False, "deployment_authorized": False,
        })
        raise ValueError(
            f"non-STOP calibration is statistically infeasible: {feasibility['risk_sources']} risk sources; "
            f"need at least {feasibility['minimum_risk_sources']} even with zero observed harm; "
            "add independent calibration sources under a new frozen ledger/protocol; never reuse confirmation")
    model_hash = None
    if args.fit:
        selection = nested_group_model_selection(
            development,
            max_harmful_rate=protocol.go_no_go.max_harmful_action_rate,
        )
        config = RankerConfig(**selection["selected_config"])
        estimator = RankedVOIEstimator(config).fit(development)
        calibrate_ranked_harm_threshold(
            calibration,
            estimator,
            max_harmful_action_rate=protocol.go_no_go.max_harmful_action_rate,
        )
        args.model_output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.model_output.with_suffix(args.model_output.suffix + ".tmp")
        joblib.dump(estimator, temporary)
        os.replace(temporary, args.model_output)
        model_hash = sha256_file(args.model_output)
        metrics.update(
            {
                "nested_selection": selection,
                "safety_calibration": estimator.safety_calibration,
                "harm_conformal_correction": estimator.harm_bound.correction,
            }
        )
    atomic_write_json(
        args.output,
        {
            "status": (
                "VOI_V5_FITTED_CONFIRMATION_PENDING"
                if args.fit
                else "VOI_V5_CONTRACT_READY_NOT_FITTED"
            ),
            "training_performed": args.fit,
            "publication_claim_authorized": False,
            "confirmation_status": "EXTERNAL_CONFIRMATION_UNEVALUATED",
            "frozen_protocol_sha256": sha256_file(args.frozen_protocol),
            "input_sha256": sha256_file(args.input),
            "model_output": str(args.model_output) if args.fit else None,
            "model_sha256": model_hash,
            "metrics": metrics,
            "provenance": experiment_provenance(
                args.config, experiment="train_voi_v5"
            ),
        },
    )
    print(
        "v5 ranker fitted; external confirmation remains unevaluated"
        if args.fit
        else "v5 contract ready; no parameters fitted"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
