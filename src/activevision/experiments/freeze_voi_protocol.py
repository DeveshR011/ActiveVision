"""Freeze VOI inputs, feature schema, budgets, and go/no-go rules before fitting."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from activevision.artifacts import atomic_write_json, experiment_provenance, sha256_file
from activevision.decision.model import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN
from activevision.decision.protocol import load_voi_protocol


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/voi_protocol.yaml"))
    parser.add_argument(
        "--ledger", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv")
    )
    parser.add_argument(
        "--voi-splits", type=Path, default=Path("outputs/mvtec/voi_split_manifest.csv")
    )
    parser.add_argument(
        "--abstention-splits",
        type=Path,
        default=Path("outputs/mvtec/abstention_split_manifest.csv"),
    )
    parser.add_argument(
        "--paired-cascade",
        type=Path,
        default=Path("outputs/mvtec/paired_cascade.json"),
    )
    parser.add_argument(
        "--restoration-evaluation",
        type=Path,
        default=Path("outputs/mvtec/restoration_evaluation_manifest.csv"),
    )
    parser.add_argument(
        "--sequential-oracle",
        type=Path,
        default=Path("outputs/mvtec/sequential_oracle.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/mvtec/voi_protocol_v4.json")
    )
    args = parser.parse_args(argv)
    protocol = load_voi_protocol(args.protocol)
    if protocol.training_authorized:
        raise ValueError("the frozen pre-training protocol must not authorize training")
    inputs = {
        "protocol": sha256_file(args.protocol),
        "unified_ledger": sha256_file(args.ledger),
        "voi_splits": sha256_file(args.voi_splits),
        "abstention_splits": sha256_file(args.abstention_splits),
        "restoration_evaluation": sha256_file(args.restoration_evaluation),
        "paired_cascade": sha256_file(args.paired_cascade),
        "sequential_oracle": sha256_file(args.sequential_oracle),
    }
    payload = {
            "status": "VOI_PROTOCOL_FROZEN_TRAINING_NOT_STARTED",
            "schema_version": protocol.schema_version,
            "training_performed": False,
            "training_authorized": False,
            "split_seed": protocol.split_seed,
            "split_ratios": protocol.split_ratios,
            "hardware_profiles": {
                name: asdict(value) for name, value in protocol.hardware_profiles.items()
            },
            "gate_hardware_profile": protocol.gate_hardware_profile,
            "target_risk": protocol.target_risk,
            "human_review_cost": protocol.human_review_cost,
            "cost_weight": protocol.cost_weight,
            "go_no_go": asdict(protocol.go_no_go),
            "feature_schema": {
                "categorical": CATEGORICAL_FEATURES,
                "numeric": NUMERIC_FEATURES,
                "target": TARGET_COLUMN,
            },
            "input_hashes": inputs,
            "provenance": experiment_provenance(args.config, experiment="freeze_voi_protocol"),
        }
    payload = json.loads(json.dumps(payload))
    if args.output.is_file():
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        # Provenance timestamps are intentionally excluded: immutability is
        # about the scientific contract, not the instant it was re-verified.
        comparable_existing = {k: v for k, v in existing.items() if k != "provenance"}
        comparable_payload = {k: v for k, v in payload.items() if k != "provenance"}
        if comparable_existing != comparable_payload:
            raise FileExistsError(
                f"refusing to overwrite changed frozen protocol {args.output}; "
                "write a new versioned artifact instead"
            )
        print(f"verified unchanged frozen pre-training VOI protocol at {args.output}")
        return 0
    atomic_write_json(args.output, payload)
    print(f"frozen pre-training VOI protocol at {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
