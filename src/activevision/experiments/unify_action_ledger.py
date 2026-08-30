"""Merge action and restoration evidence, then assign leakage-safe splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from activevision.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.decision.protocol import load_voi_protocol
from activevision.decision.splits import attach_splits, build_split_manifest
from activevision.decision.unified import unify_action_evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument(
        "--protocol", type=Path, default=Path("configs/voi_protocol.yaml")
    )
    parser.add_argument(
        "--actions", type=Path, default=Path("outputs/mvtec/action_ledger.csv")
    )
    parser.add_argument(
        "--restorations",
        type=Path,
        default=Path("outputs/mvtec/restoration_outcomes_diffusion.csv"),
    )
    parser.add_argument(
        "--tier-costs", type=Path, default=Path("outputs/mvtec/tier_costs.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv")
    )
    parser.add_argument(
        "--split-output",
        type=Path,
        default=Path("outputs/mvtec/voi_split_manifest.csv"),
    )
    parser.add_argument(
        "--restoration-evaluation-output",
        type=Path,
        default=Path("outputs/mvtec/restoration_evaluation_manifest.csv"),
    )
    args = parser.parse_args(argv)

    protocol = load_voi_protocol(args.protocol)
    actions = pd.read_csv(args.actions)
    restorations = pd.read_csv(args.restorations)
    costs = json.loads(args.tier_costs.read_text(encoding="utf-8"))
    table = unify_action_evidence(
        actions,
        restorations,
        tier3_pricings={
            str(name): float(value)
            for name, value in (costs.get("tier3_pricings") or {}).items()
        },
        protocol=protocol,
    )
    manifest = build_split_manifest(
        table,
        ratios=protocol.split_ratios,
        seed=protocol.split_seed,
    )
    table = attach_splits(table, manifest)

    input_hashes = {
        "actions": sha256_file(args.actions),
        "restorations": sha256_file(args.restorations),
        "tier_costs": sha256_file(args.tier_costs),
        "protocol": sha256_file(args.protocol),
    }
    protocol_hash = hashlib.sha256(
        json.dumps(input_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()
    table["unified_protocol_hash"] = protocol_hash
    manifest["unified_protocol_hash"] = protocol_hash
    restoration_manifest = (
        table[
            (table["hardware_profile"] == "resident")
            & (table["action_kind"] == "RESTORE")
        ][
            [
                "category",
                "split_seed",
                "severity",
                "sample_index",
                "sample_id",
                "sample_path",
                "protocol_split",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            ["category", "protocol_split", "sample_id"], kind="mergesort"
        )
        .reset_index(drop=True)
    )
    restoration_manifest["unified_protocol_hash"] = protocol_hash
    atomic_write_csv(args.output, table)
    atomic_write_csv(args.split_output, manifest)
    atomic_write_csv(args.restoration_evaluation_output, restoration_manifest)

    counts = {
        f"{category}:{split_name}": int(len(frame))
        for (category, split_name), frame in manifest.groupby(
            ["category", "protocol_split"], sort=True
        )
    }
    summary = {
        "status": "PRETRAINING_DATA_FROZEN",
        "training_performed": False,
        "protocol_hash": protocol_hash,
        "rows": len(table),
        "source_images": len(manifest),
        "inspection_rows": int((table["evidence_source"] == "inspection").sum()),
        "restoration_rows": int((table["evidence_source"] == "restoration").sum()),
        "restoration_evaluation_sources": len(restoration_manifest),
        "restoration_evaluation_split_counts": {
            f"{category}:{split_name}": int(len(frame))
            for (category, split_name), frame in restoration_manifest.groupby(
                ["category", "protocol_split"], sort=True
            )
        },
        "split_counts": counts,
        "hardware_profiles": sorted(table["hardware_profile"].unique()),
        "input_hashes": input_hashes,
        "provenance": experiment_provenance(
            args.config, experiment="unify_action_ledger"
        ),
    }
    atomic_write_json(args.output.with_suffix(".json"), summary)
    atomic_write_json(
        args.split_output.with_suffix(".json"),
        {
            "status": "LEAKAGE_SAFE_SPLITS_FROZEN",
            "training_performed": False,
            "protocol_hash": protocol_hash,
            "source_images": len(manifest),
            "split_counts": counts,
            "split_seed": protocol.split_seed,
            "split_ratios": protocol.split_ratios,
            "manifest_sha256": sha256_file(args.split_output),
            "provenance": experiment_provenance(
                args.config, experiment="voi_split_manifest"
            ),
        },
    )
    print(f"wrote {args.output} ({len(table)} rows)")
    print(f"wrote {args.split_output} ({len(manifest)} source images)")
    print(
        f"wrote {args.restoration_evaluation_output} "
        f"({len(restoration_manifest)} action-complete sources)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
