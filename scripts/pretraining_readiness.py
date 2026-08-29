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


def audit(config_path: Path) -> tuple[list[Check], dict[str, object]]:
    config = load_config(config_path)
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

    risk_path = output / "risk_coverage_diffusion.csv"
    risk_summary_path = output / "risk_coverage_diffusion.json"
    if risk_path.is_file() and risk_summary_path.is_file():
        risk = pd.read_csv(risk_path)
        summary = _json(risk_summary_path)
        passed = (
            not risk.empty
            and summary.get("status") == "descriptive_only_no_threshold_fitted"
            and summary.get("provenance", {}).get("git_dirty") is False
            and summary.get("input_sha256")
            == sha256_file(output / "consistency_raw_diffusion.csv")
        )
        checks.append(
            Check(
                "risk_coverage",
                passed,
                f"{len(risk)} curve points; status={summary.get('status')}",
            )
        )
    else:
        checks.append(Check("risk_coverage", False, "missing risk-coverage outputs"))

    required_packages = (
        "numpy",
        "pandas",
        "torch",
        "torchvision",
        "stable-baselines3",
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
    return checks, {"artifacts": artifact_rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    checks, inventory = audit(args.config)
    passed = all(check.passed for check in checks)
    destination = args.output or load_config(args.config).output_dir / "pretraining_readiness.json"
    report = {
        "status": "READY_FOR_TRAINING" if passed else "BLOCKED",
        "training_performed": False,
        "checks": [asdict(check) for check in checks],
        **inventory,
        "provenance": experiment_provenance(args.config, experiment="pretraining_readiness"),
    }
    atomic_write_json(destination, report)
    for check in checks:
        print(f"[{'PASS' if check.passed else 'FAIL'}] {check.name:24s} {check.detail}")
    print(f"\n{report['status']} -- {destination}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
