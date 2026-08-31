"""Audit the deployable VOI feature contract without fitting a model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import pandas as pd

from activevision.artifacts import atomic_write_json, experiment_provenance, sha256_file
from activevision.decision.model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PERMITTED_FEATURES,
    TARGET_COLUMN,
    TARGET_ONLY_COLUMNS,
    audit_voi_table,
    build_voi_estimator,
    calibrate_harm_threshold,
    evaluate_estimator,
    heldout_partitions,
)
from activevision.decision.protocol import load_voi_protocol


def _fit_safe_estimator(training, calibration, protocol):
    """Fit on development and freeze the harm gate on calibration only."""
    estimator = build_voi_estimator()
    estimator.fit(
        training[list(PERMITTED_FEATURES)],
        training[TARGET_COLUMN],
        training["harmful_probability"],
    )
    gate_calibration = calibration[
        calibration["hardware_profile"] == protocol.gate_hardware_profile
    ]
    result = calibrate_harm_threshold(
        gate_calibration,
        estimator,
        max_harmful_action_rate=protocol.go_no_go.max_harmful_action_rate,
    )
    return estimator, result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument(
        "--protocol", type=Path, default=Path("configs/voi_protocol.yaml")
    )
    parser.add_argument(
        "--input", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/mvtec/voi_model_audit.json")
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="fit on development and evaluate calibration/test partitions",
    )
    parser.add_argument(
        "--authorize-training",
        action="store_true",
        help="required with --fit; audit mode fits no parameters",
    )
    parser.add_argument(
        "--model-output", type=Path, default=Path("outputs/mvtec/voi_model.joblib")
    )
    args = parser.parse_args(argv)
    if args.fit and not args.authorize_training:
        parser.error("VOI fitting is disabled; pass --authorize-training with --fit")
    if args.authorize_training and not args.fit:
        parser.error("--authorize-training has no effect without --fit")

    table = pd.read_csv(args.input)
    audit = audit_voi_table(table)
    protocol = load_voi_protocol(args.protocol)
    estimator = build_voi_estimator()
    metrics: dict[str, object] = {}
    if args.fit:
        development = table[table["protocol_split"] == "development"]
        calibration = table[table["protocol_split"] == "calibration"]
        estimator, safety_calibration = _fit_safe_estimator(
            development, calibration, protocol
        )
        metrics["safety_calibration"] = safety_calibration.__dict__
        metrics["hardware_profiles"] = {
            profile: {} for profile in sorted(table["hardware_profile"].unique())
        }
        for split in ("calibration", "test"):
            evaluation = table[table["protocol_split"] == split]
            metrics[split] = evaluate_estimator(evaluation, estimator)
            for profile in metrics["hardware_profiles"]:
                profile_evaluation = evaluation[
                    evaluation["hardware_profile"] == profile
                ]
                metrics["hardware_profiles"][profile][split] = evaluate_estimator(
                    profile_evaluation, estimator
                )
        metrics["category_heldout_hardware_profiles"] = {
            profile: {} for profile in metrics["hardware_profiles"]
        }
        metrics["heldout_safety_calibration"] = {}
        for column, label in (
            ("category", "category_heldout"),
            ("split_seed", "seed_heldout"),
        ):
            fold_metrics: dict[str, dict[str, float]] = {}
            metrics["heldout_safety_calibration"][label] = {}
            for value, fold_training, fold_evaluation in heldout_partitions(
                table, column
            ):
                fold_calibration = table[
                    (table["protocol_split"] == "calibration")
                    & (table[column] != value)
                ]
                fold_model, fold_safety = _fit_safe_estimator(
                    fold_training, fold_calibration, protocol
                )
                metrics["heldout_safety_calibration"][label][str(value)] = (
                    fold_safety.__dict__
                )
                fold_metrics[str(value)] = evaluate_estimator(
                    fold_evaluation, fold_model
                )
                if column == "category":
                    for profile in metrics["hardware_profiles"]:
                        profile_evaluation = fold_evaluation[
                            fold_evaluation["hardware_profile"] == profile
                        ]
                        metrics["category_heldout_hardware_profiles"][profile][str(value)] = (
                            evaluate_estimator(profile_evaluation, fold_model)
                        )
            metrics[label] = fold_metrics
        args.model_output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.model_output.with_suffix(args.model_output.suffix + ".tmp")
        joblib.dump(estimator, temporary)
        os.replace(temporary, args.model_output)
    elif any(
        hasattr(model, "n_features_in_")
        for model in (estimator.utility_estimator, estimator.harm_estimator)
    ):
        raise AssertionError("audit unexpectedly fitted the VOI estimator")
    atomic_write_json(
        args.output,
        {
            "status": (
                "VOI_MODEL_FITTED_AND_EVALUATED"
                if args.fit
                else "VOI_CONTRACT_READY_NOT_FITTED"
            ),
            "training_performed": args.fit,
            **audit.__dict__,
            "categorical_features": CATEGORICAL_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "target_column": TARGET_COLUMN,
            "selection_policy": "utility_max_subject_to_calibrated_harm_gate",
            "harm_target_column": "harmful_probability",
            "harm_calibration_split": "calibration",
            "harm_calibration_hardware_profile": protocol.gate_hardware_profile,
            "target_only_columns": sorted(TARGET_ONLY_COLUMNS),
            "input_sha256": sha256_file(args.input),
            "metrics": metrics,
            "model_output": str(args.model_output) if args.fit else None,
            "model_sha256": sha256_file(args.model_output) if args.fit else None,
            "provenance": experiment_provenance(args.config, experiment="audit_voi_model"),
        },
    )
    if args.fit:
        print(f"VOI model fitted on development only; wrote {args.model_output}")
    else:
        print(f"VOI contract PASS: {audit.rows} rows; no model fitted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
