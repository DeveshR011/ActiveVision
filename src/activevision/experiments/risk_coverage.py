"""Evaluate review prioritisation and optional validation-fitted abstention."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.decision.selective import (
    fit_selective_threshold,
    risk_coverage_curve,
)


def grouped_curves(
    table: pd.DataFrame,
    *,
    correct_column: str,
    score_column: str,
) -> pd.DataFrame:
    """Build pooled and category/severity risk--coverage curves."""
    required = {correct_column, score_column, "category", "severity"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"input is missing required columns {sorted(missing)}")
    frames: list[pd.DataFrame] = []
    groups: list[tuple[str, object, pd.DataFrame]] = [
        ("overall", "all", table)
    ]
    groups.extend(
        ("category", category, frame)
        for category, frame in table.groupby("category", sort=True)
    )
    groups.extend(
        ("severity", severity, frame)
        for severity, frame in table.groupby("severity", sort=True)
    )
    for group_type, group_value, frame in groups:
        curve = risk_coverage_curve(
            frame[correct_column].to_numpy(),
            frame[score_column].to_numpy(),
        )
        curve.insert(0, "group_value", group_value)
        curve.insert(0, "group_type", group_type)
        frames.append(curve)
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/mvtec/consistency_raw_diffusion.csv"),
    )
    parser.add_argument("--calibration-input", type=Path)
    parser.add_argument("--score-column", default="unreliability")
    parser.add_argument("--correct-column", default="original_correct")
    parser.add_argument("--target-risks", nargs="+", type=float, default=[0.05, 0.1])
    parser.add_argument(
        "--output-prefix", type=Path, default=Path("outputs/mvtec/risk_coverage")
    )
    args = parser.parse_args(argv)
    if args.calibration_input and args.calibration_input.resolve() == args.input.resolve():
        parser.error("--calibration-input must be separate from --input")

    table = pd.read_csv(args.input)
    curves = grouped_curves(
        table,
        correct_column=args.correct_column,
        score_column=args.score_column,
    )
    atomic_write_csv(args.output_prefix.with_suffix(".csv"), curves)

    selections: list[dict[str, object]] = []
    if args.calibration_input:
        calibration = pd.read_csv(args.calibration_input)
        for target in args.target_risks:
            fitted = fit_selective_threshold(
                calibration[args.correct_column].to_numpy(),
                calibration[args.score_column].to_numpy(),
                target_risk=target,
            )
            if fitted is None:
                selections.append(
                    {"target_risk": target, "supported": False}
                )
                continue
            accepted = fitted.accept(table[args.score_column].to_numpy())
            correct = table[args.correct_column].to_numpy(dtype=np.int64)
            selections.append(
                {
                    **fitted.as_dict(),
                    "supported": True,
                    "evaluation_coverage": float(accepted.mean()),
                    "evaluation_selective_risk": (
                        float(1.0 - correct[accepted].mean())
                        if accepted.any()
                        else None
                    ),
                    "evaluation_accepted": int(accepted.sum()),
                    "evaluation_n": len(table),
                }
            )

    atomic_write_json(
        args.output_prefix.with_suffix(".json"),
        {
            "status": (
                "validation_fitted_evaluation"
                if args.calibration_input
                else "descriptive_only_no_threshold_fitted"
            ),
            "score_column": args.score_column,
            "correct_column": args.correct_column,
            "input": str(args.input.resolve()),
            "input_sha256": sha256_file(args.input),
            "calibration_input": (
                str(args.calibration_input.resolve())
                if args.calibration_input
                else None
            ),
            "calibration_sha256": (
                sha256_file(args.calibration_input)
                if args.calibration_input
                else None
            ),
            "selections": selections,
            "provenance": experiment_provenance(
                args.config, experiment="risk_coverage"
            ),
        },
    )
    print(f"wrote {args.output_prefix.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
