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
    TARGET_COLUMN,
    TARGET_ONLY_COLUMNS,
    audit_voi_table,
    build_voi_estimator,
    evaluate_predictions,
    heldout_partitions,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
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
    estimator = build_voi_estimator()
    metrics: dict[str, object] = {}
    if args.fit:
        development = table[table["protocol_split"] == "development"]
        estimator.fit(
            development[list(CATEGORICAL_FEATURES + NUMERIC_FEATURES)],
            development[TARGET_COLUMN],
        )
        metrics["hardware_profiles"] = {
            profile: {} for profile in sorted(table["hardware_profile"].unique())
        }
        for split in ("calibration", "test"):
            evaluation = table[table["protocol_split"] == split]
            predictions = estimator.predict(
                evaluation[list(CATEGORICAL_FEATURES + NUMERIC_FEATURES)]
            )
            metrics[split] = evaluate_predictions(evaluation, predictions)
            for profile in metrics["hardware_profiles"]:
                profile_evaluation = evaluation[
                    evaluation["hardware_profile"] == profile
                ]
                metrics["hardware_profiles"][profile][split] = evaluate_predictions(
                    profile_evaluation,
                    estimator.predict(
                        profile_evaluation[
                            list(CATEGORICAL_FEATURES + NUMERIC_FEATURES)
                        ]
                    ),
                )
        metrics["category_heldout_hardware_profiles"] = {
            profile: {} for profile in metrics["hardware_profiles"]
        }
        for column, label in (
            ("category", "category_heldout"),
            ("split_seed", "seed_heldout"),
        ):
            fold_metrics: dict[str, dict[str, float]] = {}
            for value, fold_training, fold_evaluation in heldout_partitions(
                table, column
            ):
                fold_model = build_voi_estimator()
                fold_model.fit(
                    fold_training[list(CATEGORICAL_FEATURES + NUMERIC_FEATURES)],
                    fold_training[TARGET_COLUMN],
                )
                fold_metrics[str(value)] = evaluate_predictions(
                    fold_evaluation,
                    fold_model.predict(
                        fold_evaluation[list(CATEGORICAL_FEATURES + NUMERIC_FEATURES)]
                    ),
                )
                if column == "category":
                    for profile in metrics["hardware_profiles"]:
                        profile_evaluation = fold_evaluation[
                            fold_evaluation["hardware_profile"] == profile
                        ]
                        metrics["category_heldout_hardware_profiles"][profile][
                            str(value)
                        ] = evaluate_predictions(
                            profile_evaluation,
                            fold_model.predict(
                                profile_evaluation[
                                    list(CATEGORICAL_FEATURES + NUMERIC_FEATURES)
                                ]
                            ),
                        )
            metrics[label] = fold_metrics
        args.model_output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.model_output.with_suffix(args.model_output.suffix + ".tmp")
        joblib.dump(estimator, temporary)
        os.replace(temporary, args.model_output)
    elif hasattr(estimator, "n_features_in_"):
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
