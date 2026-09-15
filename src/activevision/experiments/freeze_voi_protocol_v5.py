"""Freeze the v5 transfer-ranking protocol and external confirmation contract."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from activevision.artifacts import atomic_write_json, experiment_provenance, sha256_file
from activevision.decision.confirmation import validate_confirmation_manifest, validate_exposure_record
from activevision.decision.protocol import load_voi_protocol
from activevision.decision.ranking import model_contract
from activevision.decision.ranking_safety import calibration_design


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument(
        "--protocol", type=Path, default=Path("configs/voi_protocol_v5.yaml")
    )
    parser.add_argument(
        "--predecessor", type=Path, default=Path("outputs/mvtec/voi_protocol_v4.json")
    )
    parser.add_argument(
        "--ledger", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv")
    )
    parser.add_argument("--confirmation-manifest", type=Path, required=True)
    parser.add_argument("--exposure-record", type=Path, required=True)
    parser.add_argument("--calibration-design", type=Path,
                        help="versioned source-count design; does not assert current data readiness")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/mvtec/voi_protocol_v5.json")
    )
    args = parser.parse_args(argv)
    exposure = validate_exposure_record(args.exposure_record, args.confirmation_manifest)

    protocol = load_voi_protocol(args.protocol)
    if protocol.schema_version != 5 or protocol.training_authorized:
        raise ValueError("v5 must use schema 5 and keep training_authorized false")
    raw = yaml.safe_load(args.protocol.read_text(encoding="utf-8")) or {}
    cycle = raw.get("research_cycle") or {}
    confirmation = raw.get("confirmation") or {}
    if cycle.get("selection_population") != "development_only":
        raise ValueError("v5 model selection must be development_only")
    if cycle.get("safety_calibration_population") != "calibration_only":
        raise ValueError("v5 safety calibration must be calibration_only")
    if cycle.get("category_identity_permitted") is not False:
        raise ValueError("v5 must prohibit category identity as an input feature")
    if confirmation.get("required") is not True:
        raise ValueError("v5 must require external confirmation")
    predecessor_payload = json.loads(args.predecessor.read_text(encoding="utf-8"))
    if predecessor_payload.get("schema_version") != 4:
        raise ValueError("v5 predecessor must be a frozen schema-4 protocol")

    header = pd.read_csv(args.ledger, nrows=0)
    known_hashes: frozenset[str]
    if "source_sha256" in header.columns:
        known_hashes = frozenset(
            pd.read_csv(args.ledger, usecols=["source_sha256"], dtype=str)[
                "source_sha256"
            ].str.lower()
        )
    elif "sample_path" in header.columns:
        source_paths = pd.read_csv(
            args.ledger, usecols=["sample_path"], dtype=str
        )["sample_path"].dropna().unique()
        missing_sources = [path for path in source_paths if not Path(path).is_file()]
        if missing_sources:
            raise FileNotFoundError(
                "cannot prove confirmation non-overlap because ledger sources are "
                f"missing; first missing source: {missing_sources[0]}"
            )
        known_hashes = frozenset(sha256_file(Path(path)) for path in source_paths)
    else:
        raise ValueError(
            "ledger must contain source_sha256 or sample_path to prove source non-overlap"
        )
    _, audit = validate_confirmation_manifest(
        args.confirmation_manifest,
        forbidden_dataset_ids=tuple(confirmation.get("forbidden_dataset_ids") or ()),
        known_source_hashes=known_hashes,
        min_sources=int(confirmation.get("min_sources", 1)),
        verify_files=True,
    )
    payload = {
        "status": "VOI_V5_PROTOCOL_FROZEN_CONFIRMATION_UNEVALUATED",
        "schema_version": 5,
        "training_performed": False,
        "training_authorized": False,
        "publication_claim_authorized": False,
        "predecessor_status": "CORRECTIVE_TEST_EXPOSED",
        "split_seed": protocol.split_seed,
        "split_ratios": protocol.split_ratios,
        "hardware_profiles": {
            name: asdict(value) for name, value in protocol.hardware_profiles.items()
        },
        "gate_hardware_profile": protocol.gate_hardware_profile,
        "go_no_go": asdict(protocol.go_no_go),
        "research_cycle": cycle,
        "confirmation_contract": {
            "exposure": exposure,
            **confirmation,
            "audit": asdict(audit),
        },
        "model_contract": model_contract(),
        "input_hashes": {
            "protocol": sha256_file(args.protocol),
            "predecessor_protocol": sha256_file(args.predecessor),
            "unified_ledger": sha256_file(args.ledger),
            "external_confirmation_manifest": sha256_file(
                args.confirmation_manifest
            ),
            "exposure_record": sha256_file(args.exposure_record),
        },
        "provenance": experiment_provenance(
            args.config, experiment="freeze_voi_protocol_v5"
        ),
    }
    payload = json.loads(json.dumps(payload))
    if args.calibration_design:
        design = json.loads(args.calibration_design.read_text(encoding="utf-8"))
        if design != calibration_design(max_risk=protocol.go_no_go.max_harmful_action_rate):
            raise ValueError("calibration design does not match runtime safety contract")
        payload["calibration_design"] = design
        payload["input_hashes"]["calibration_design"] = sha256_file(args.calibration_design)
    if args.output.is_file():
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        comparable_existing = {k: v for k, v in existing.items() if k != "provenance"}
        comparable_payload = {k: v for k, v in payload.items() if k != "provenance"}
        if comparable_existing != comparable_payload:
            raise FileExistsError(
                f"refusing to overwrite changed frozen protocol {args.output}; "
                "write a new versioned artifact instead"
            )
        print(f"verified unchanged frozen v5 protocol at {args.output}")
        return 0
    atomic_write_json(args.output, payload)
    print(f"frozen v5 protocol at {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
