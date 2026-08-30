"""Audit every non-training prerequisite and write a machine-readable verdict."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import torch

from activevision.artifacts import atomic_write_json, experiment_provenance, sha256_file
from activevision.config import load_config
from activevision.data.degrade import AXES
from activevision.data.splits import load_manifest
from activevision.decision.protocol import load_voi_protocol


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _expected_grid(config) -> set[tuple[str, int, int]]:
    return {
        (category, seed, severity)
        for category in config.categories
        for seed in config.seeds
        for severity in config.severities
    }


def audit(
    config_path: Path,
    protocol_path: Path = Path("configs/voi_protocol.yaml"),
) -> tuple[list[Check], dict[str, object]]:
    config = load_config(config_path)
    voi_protocol = load_voi_protocol(protocol_path)
    output = config.output_dir
    checks: list[Check] = []
    expected_pairs = {
        (category, seed) for category in config.categories for seed in config.seeds
    }

    artifact_rows: list[dict[str, object]] = []
    artifact_error = ""
    for category, seed in sorted(expected_pairs):
        manifest_path = config.manifest_path(category, seed)
        checkpoint_path = config.checkpoint_path(category, seed)
        if not manifest_path.is_file() or not checkpoint_path.is_file():
            artifact_error = f"missing {manifest_path} or {checkpoint_path}"
            break
        manifest = load_manifest(manifest_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        required_calibration = {str(value) for value in config.severities}
        calibration = set((checkpoint.get("calibration") or {}).keys())
        if manifest.category != category or manifest.seed != seed:
            artifact_error = f"identity mismatch in {manifest_path}"
            break
        if checkpoint.get("seed") != seed:
            artifact_error = f"seed mismatch in {checkpoint_path}"
            break
        if not required_calibration.issubset(calibration):
            artifact_error = f"calibration incomplete in {checkpoint_path}"
            break
        artifact_rows.append(
            {
                "category": category,
                "seed": seed,
                "manifest_sha256": sha256_file(manifest_path),
                "checkpoint_sha256": sha256_file(checkpoint_path),
            }
        )
    checks.append(
        Check(
            "artifact_pairs",
            not artifact_error and len(artifact_rows) == len(expected_pairs),
            artifact_error or f"{len(artifact_rows)}/{len(expected_pairs)} valid pairs",
        )
    )

    expected_grid = _expected_grid(config)
    for name, filename, key_columns in (
        ("baseline", "baseline_a.csv", ("category", "seed", "severity")),
        ("oracle", "oracle_crop.csv", ("category", "seed", "severity")),
    ):
        path = output / filename
        if not path.is_file():
            checks.append(Check(name, False, f"missing {path}"))
            continue
        frame = pd.read_csv(path)
        actual = set(frame[list(key_columns)].itertuples(index=False, name=None))
        checks.append(
            Check(name, actual == expected_grid, f"{len(actual)}/{len(expected_grid)} cells")
        )

    cascade_path = output / "cascade_baseline.csv"
    cascade_marker = output / "cascade_calibration_v1.json"
    if cascade_path.is_file() and cascade_marker.is_file():
        cascade = pd.read_csv(cascade_path)
        operating = cascade[cascade["kind"] == "operating_point"]
        actual = set(
            operating[["category", "seed", "severity"]].itertuples(
                index=False, name=None
            )
        )
        hashes = cascade.get("protocol_hash", pd.Series(dtype=str)).dropna().unique()
        marker = _json(cascade_marker)
        passed = (
            actual == expected_grid
            and len(hashes) == 1
            and marker.get("protocol_hash") == hashes[0]
        )
        checks.append(
            Check(
                "cascade",
                passed,
                f"{len(actual)}/{len(expected_grid)} operating cells; {len(hashes)} protocol hash",
            )
        )
    else:
        checks.append(Check("cascade", False, "missing corrected cascade outputs"))

    compare_path = output / "compare_baselines.csv"
    if compare_path.is_file():
        compare = pd.read_csv(compare_path)
        expected_compare = {
            (category, seed, axis, severity, method)
            for category, seed in expected_pairs
            for axis in AXES
            for severity in config.severities
            for method in (
                "A (full image)",
                "B (fixed resolution)",
                "C (random)",
                "D (confidence heuristic)",
                "E (tuned cascade)",
            )
        }
        actual_compare = set(
            compare[["category", "seed", "axis", "severity", "method"]].itertuples(
                index=False, name=None
            )
        )
        hashes = compare.get("protocol_hash", pd.Series(dtype=str)).dropna().unique()
        passed = actual_compare == expected_compare and len(hashes) == 1
        checks.append(
            Check(
                "fixed_baselines",
                passed,
                f"{len(actual_compare)}/{len(expected_compare)} rows; {len(hashes)} protocol hash",
            )
        )
    else:
        checks.append(Check("fixed_baselines", False, f"missing {compare_path}"))

    tier_path = output / "tier_costs.json"
    if tier_path.is_file():
        tier = _json(tier_path)
        pricing = tier.get("tier3_pricings") or {}
        costs = tier.get("tier_costs") or {}
        passed = (
            all(float(costs.get(name, 0)) > 0 for name in ("CLASSICAL", "SUPER_RESOLUTION"))
            and 1.0 < float(pricing.get("resident", 0)) < float(pricing.get("swapped", 0))
            and bool(tier.get("provenance"))
        )
        checks.append(Check("measured_costs", passed, json.dumps({"tier_costs": costs, "tier3_pricings": pricing})))
    else:
        checks.append(Check("measured_costs", False, f"missing {tier_path}"))

    divergence_path = output / "restoration_divergence_diffusion.json"
    if divergence_path.is_file():
        divergence = _json(divergence_path)
        categories = {row["category"] for row in divergence.get("artifact_hashes", [])}
        passed = (
            divergence.get("restorer") == "diffusion"
            and int(divergence.get("n", 0)) >= 100
            and categories == set(config.categories)
            and divergence.get("provenance", {}).get("git_dirty") is False
        )
        checks.append(
            Check(
                "restoration_divergence",
                passed,
                f"n={divergence.get('n', 0)}, categories={sorted(categories)}",
            )
        )
    else:
        checks.append(Check("restoration_divergence", False, f"missing {divergence_path}"))

    restoration_outcomes_path = output / "restoration_outcomes_diffusion.csv"
    if divergence_path.is_file() and restoration_outcomes_path.is_file():
        divergence = _json(divergence_path)
        outcomes = pd.read_csv(restoration_outcomes_path)
        required = {
            "category",
            "split_seed",
            "severity",
            "index",
            "candidate_seed",
            "outcome",
            "risk_reduction",
            "original_confidence",
            "original_entropy",
            "restored_confidence",
            "restored_entropy",
        }
        allowed = {"helpful", "harmful", "stable_correct", "stable_wrong"}
        passed = (
            required.issubset(outcomes.columns)
            and len(outcomes) == int(divergence.get("candidate_rows", -1))
            and len(outcomes) >= 3 * int(divergence.get("n", 0))
            and set(outcomes["outcome"]) <= allowed
        )
        checks.append(
            Check(
                "restoration_outcomes",
                passed,
                f"{len(outcomes)} candidate rows; outcomes={sorted(set(outcomes.get('outcome', [])))}",
            )
        )
    else:
        checks.append(
            Check(
                "restoration_outcomes",
                False,
                f"missing {restoration_outcomes_path} or updated divergence summary",
            )
        )

    for restorer in ("diffusion", "stochastic"):
        marker = output / f"consistency_calibration_v1_{restorer}.json"
        summary = output / f"consistency_summary_{restorer}.json"
        passed = marker.is_file() and summary.is_file()
        detail = "missing corrected marker or summary"
        if passed:
            marker_data = _json(marker)
            summary_data = _json(summary)
            passed = (
                marker_data.get("protocol_hash") == summary_data.get("protocol_hash")
                and bool(marker_data.get("protocol_hash"))
                and int(summary_data.get("n", 0)) > 0
            )
            detail = f"n={summary_data.get('n', 0)}, protocol={str(marker_data.get('protocol_hash', 'missing'))[:12]}"
        checks.append(Check(f"consistency_{restorer}", passed, detail))

    ledger_path = output / "action_ledger.csv"
    ledger_summary_path = output / "action_ledger.json"
    if ledger_path.is_file() and ledger_summary_path.is_file():
        ledger = pd.read_csv(ledger_path)
        summary = _json(ledger_summary_path)
        actual = set(
            ledger[["category", "split_seed", "severity"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        hashes = ledger.get("protocol_hash", pd.Series(dtype=str)).dropna().unique()
        passed = (
            actual == expected_grid
            and len(hashes) == 1
            and summary.get("protocol_hash") == hashes[0]
            and summary.get("status") == "complete_for_requested_scope"
            and summary.get("max_images_per_block") is None
            and summary.get("provenance", {}).get("git_dirty") is False
        )
        checks.append(
            Check(
                "action_ledger",
                passed,
                f"{len(actual)}/{len(expected_grid)} cells; {len(ledger)} action rows",
            )
        )
    else:
        checks.append(Check("action_ledger", False, "missing action ledger outputs"))

    unified_path = output / "unified_action_ledger.csv"
    unified_summary_path = output / "unified_action_ledger.json"
    split_path = output / "voi_split_manifest.csv"
    restoration_evaluation_path = output / "restoration_evaluation_manifest.csv"
    if (
        unified_path.is_file()
        and unified_summary_path.is_file()
        and split_path.is_file()
        and restoration_evaluation_path.is_file()
    ):
        unified = pd.read_csv(unified_path)
        summary = _json(unified_summary_path)
        split_manifest = pd.read_csv(split_path)
        restoration_evaluation = pd.read_csv(restoration_evaluation_path)
        unified_hashes = unified["unified_protocol_hash"].dropna().unique()
        split_hashes = split_manifest["unified_protocol_hash"].dropna().unique()
        splits_per_source = unified.groupby("sample_id")["protocol_split"].nunique()
        passed = (
            summary.get("status") == "PRETRAINING_DATA_FROZEN"
            and summary.get("training_performed") is False
            and set(unified["evidence_source"]) == {"inspection", "restoration"}
            and set(unified["hardware_profile"]) == {"resident", "swapped"}
            and bool(unified["calibration_exact"].all())
            and splits_per_source.max() == 1
            and unified.groupby("category")["protocol_split"].nunique().min() == 3
            and len(unified_hashes) == 1
            and len(split_hashes) == 1
            and unified_hashes[0] == split_hashes[0] == summary.get("protocol_hash")
            and set(restoration_evaluation["category"]) == set(config.categories)
            and set(restoration_evaluation["protocol_split"])
            == {"development", "calibration", "test"}
            and int(
                restoration_evaluation[
                    restoration_evaluation["protocol_split"] == "test"
                ]
                .groupby("category")
                .size()
                .min()
            )
            >= voi_protocol.go_no_go.min_restoration_states_per_category_profile
        )
        checks.append(
            Check(
                "unified_ledger",
                passed,
                f"{len(unified)} rows; {unified['sample_id'].nunique()} sources; "
                f"{len(restoration_evaluation)} restoration-evaluation sources",
            )
        )
    else:
        checks.append(Check("unified_ledger", False, "missing unified ledger or VOI splits"))

    abstention_marker = output / "abstention_split_manifest.json"
    calibration_path = output / "consistency_calibration_diffusion.csv"
    test_path = output / "consistency_test_diffusion.csv"
    if abstention_marker.is_file() and calibration_path.is_file() and test_path.is_file():
        abstention = _json(abstention_marker)
        calibration = pd.read_csv(calibration_path)
        test = pd.read_csv(test_path)
        overlap = set(calibration["sample_id"]) & set(test["sample_id"])
        passed = (
            abstention.get("status") == "ABSTENTION_SPLITS_FROZEN"
            and abstention.get("training_performed") is False
            and not overlap
            and not calibration.empty
            and not test.empty
        )
        checks.append(Check("abstention_splits", passed, f"calibration={len(calibration)}, test={len(test)}, overlap={len(overlap)}"))
    else:
        checks.append(Check("abstention_splits", False, "missing calibration/test split artifacts"))

    risk_path = output / "risk_coverage_diffusion_calibrated.csv"
    risk_summary_path = output / "risk_coverage_diffusion_calibrated.json"
    deployment_status = "BLOCKED_MISSING_ABSTENTION_EVIDENCE"
    if all(
        path.is_file()
        for path in (risk_path, risk_summary_path, calibration_path, test_path)
    ):
        risk = pd.read_csv(risk_path)
        summary = _json(risk_summary_path)
        passed = (
            not risk.empty
            and summary.get("status") == "validation_fitted_evaluation"
            and summary.get("input_sha256")
            == sha256_file(test_path)
            and summary.get("calibration_sha256") == sha256_file(calibration_path)
        )
        supported = (
            [
                row
                for row in summary.get("selections", [])
                if row.get("supported")
                and float(row.get("target_risk", -1.0)) == voi_protocol.target_risk
            ]
            if passed
            else []
        )
        deployment_status = "BLOCKED_NO_SUPPORTED_ABSTENTION_THRESHOLD"
        if supported:
            selected = supported[0]
            selective_risk = selected.get("evaluation_selective_risk")
            coverage = selected.get("evaluation_coverage")
            if (
                selective_risk is not None
                and coverage is not None
                and float(selective_risk)
                <= voi_protocol.go_no_go.max_test_selective_risk
                and float(coverage) >= voi_protocol.go_no_go.min_test_coverage
            ):
                deployment_status = "ABSTENTION_READY"
            else:
                deployment_status = "BLOCKED_ABSTENTION_TARGET_MISSED"
        checks.append(
            Check(
                "risk_coverage",
                passed,
                f"{len(risk)} curve points; status={summary.get('status')}; "
                f"supported_thresholds={sum(bool(row.get('supported')) for row in summary.get('selections', []))}",
            )
        )
    else:
        checks.append(Check("risk_coverage", False, "missing calibrated risk-coverage outputs"))

    voi_audit_path = output / "voi_model_audit.json"
    frozen_protocol_path = output / "voi_protocol_v4.json"
    abstention_manifest_path = output / "abstention_split_manifest.csv"
    restoration_evaluation_path = output / "restoration_evaluation_manifest.csv"
    if all(
        path.is_file()
        for path in (
            voi_audit_path,
            frozen_protocol_path,
            unified_path,
            split_path,
            abstention_manifest_path,
            restoration_evaluation_path,
            output / "paired_cascade.json",
            output / "sequential_oracle.json",
            protocol_path,
        )
    ):
        voi_audit = _json(voi_audit_path)
        frozen = _json(frozen_protocol_path)
        frozen_hashes = frozen.get("input_hashes") or {}
        passed = (
            voi_audit.get("status") == "VOI_CONTRACT_READY_NOT_FITTED"
            and voi_audit.get("training_performed") is False
            and frozen.get("status") == "VOI_PROTOCOL_FROZEN_TRAINING_NOT_STARTED"
            and frozen.get("training_performed") is False
            and frozen.get("training_authorized") is False
            and bool(frozen.get("go_no_go"))
            and voi_audit.get("input_sha256") == sha256_file(unified_path)
            and frozen_hashes.get("protocol")
            == sha256_file(protocol_path)
            and frozen_hashes.get("unified_ledger") == sha256_file(unified_path)
            and frozen_hashes.get("voi_splits") == sha256_file(split_path)
            and frozen_hashes.get("abstention_splits")
            == sha256_file(abstention_manifest_path)
            and frozen_hashes.get("restoration_evaluation")
            == sha256_file(restoration_evaluation_path)
            and frozen_hashes.get("paired_cascade")
            == sha256_file(output / "paired_cascade.json")
            and frozen_hashes.get("sequential_oracle")
            == sha256_file(output / "sequential_oracle.json")
        )
        checks.append(Check("voi_protocol", passed, f"audit rows={voi_audit.get('rows')}; go/no-go frozen"))
    else:
        checks.append(Check("voi_protocol", False, "missing VOI audit or frozen protocol"))

    required_packages = (
        "numpy",
        "pandas",
        "torch",
        "torchvision",
        "stable-baselines3",
        "sb3-contrib",
        "gymnasium",
        "timm",
        "diffusers",
        "transformers",
        "spandrel",
    )
    versions: dict[str, str] = {}
    missing_packages: list[str] = []
    for package in required_packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            missing_packages.append(package)
    checks.append(
        Check(
            "dependencies",
            not missing_packages,
            (
                f"available: {versions}"
                if not missing_packages
                else f"missing: {missing_packages}"
            ),
        )
    )
    return checks, {
        "artifacts": artifact_rows,
        "deployment_status": deployment_status,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument(
        "--protocol", type=Path, default=Path("configs/voi_protocol.yaml")
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    checks, inventory = audit(args.config, args.protocol)
    passed = all(check.passed for check in checks)
    destination = args.output or load_config(args.config).output_dir / "pretraining_readiness.json"
    report = {
        "status": "READY_FOR_TRAINING" if passed else "BLOCKED",
        "research_training_status": (
            "READY_FOR_FIRST_AUTHORIZED_FIT" if passed else "BLOCKED"
        ),
        "training_performed": False,
            "checks": [
                {**asdict(check), "passed": bool(check.passed)} for check in checks
            ],
        **inventory,
        "provenance": experiment_provenance(args.config, experiment="pretraining_readiness"),
    }
    atomic_write_json(destination, report)
    for check in checks:
        print(f"[{'PASS' if check.passed else 'FAIL'}] {check.name:24s} {check.detail}")
    print(f"\nResearch training: {report['research_training_status']}")
    print(f"Autonomous deployment: {report['deployment_status']}")
    print(f"Readiness artifact: {destination}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
