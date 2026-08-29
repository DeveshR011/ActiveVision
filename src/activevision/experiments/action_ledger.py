"""Build a resumable validation ledger of immediate inspection-action value."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from activevision.artifacts import (
    atomic_write_csv,
    atomic_write_json,
    experiment_provenance,
    sha256_file,
)
from activevision.calibration import Calibration
from activevision.data.degrade import degrade, resolution_scale
from activevision.data.mvtec import load_image
from activevision.data.splits import load_manifest
from activevision.decision.counterfactual import outcome_counts
from activevision.decision.ledger import build_initial_ledger_rows
from activevision.models.classifier import BinaryClassifier, ClassifierRunner
from activevision.rl.config import load_rl_config
from activevision.rl.inference import BatchedPredictor

LEDGER_SCHEMA_VERSION = 1


def _protocol_hash(config_path: Path, max_images: int | None) -> str:
    payload = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "config_sha256": sha256_file(config_path),
        "max_images": max_images,
        "split": "validation",
        "scope": "initial_state_actions",
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _indices(length: int, maximum: int | None) -> list[int]:
    if maximum is None or maximum >= length:
        return list(range(length))
    stride = length / maximum
    return [int(i * stride) for i in range(maximum)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--severities", nargs="+", type=int)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be positive")

    config, env_config, _ = load_rl_config(args.config)
    categories = args.categories or config.categories_on_disk()
    seeds = args.seeds or config.seeds
    severities = args.severities or config.severities
    protocol_hash = _protocol_hash(args.config, args.max_images)
    block_dir = config.output_dir / "action_ledger_blocks"
    block_dir.mkdir(parents=True, exist_ok=True)
    completed: list[Path] = []
    artifact_hashes: list[dict[str, object]] = []

    for category in categories:
        for seed in seeds:
            manifest_path = config.manifest_path(category, seed)
            checkpoint_path = config.checkpoint_path(category, seed)
            manifest = load_manifest(manifest_path)
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
            model.load_state_dict(checkpoint["state_dict"])
            runner = ClassifierRunner(model, device=config.device)
            artifact_hashes.append(
                {
                    "category": category,
                    "seed": seed,
                    "manifest_sha256": sha256_file(manifest_path),
                    "checkpoint_sha256": sha256_file(checkpoint_path),
                }
            )
            for severity in severities:
                block = block_dir / f"{category}_s{seed}_sev{severity}.csv"
                marker = block.with_suffix(".json")
                if not args.force and block.is_file() and marker.is_file():
                    metadata = json.loads(marker.read_text(encoding="utf-8"))
                    if metadata.get("protocol_hash") == protocol_hash:
                        completed.append(block)
                        print(f"[{category} s{seed} sev{severity}] resume")
                        continue

                calibration = Calibration.from_dict(
                    (checkpoint.get("calibration") or {}).get(str(severity))
                )
                predictor = BatchedPredictor(
                    runner,
                    max_batch=config.batch_size,
                    calibration=calibration,
                )
                rows: list[dict[str, object]] = []
                for index in _indices(len(manifest.val), args.max_images):
                    sample = manifest.val[index]
                    image = load_image(Path(sample.path))
                    if config.degrade_axis is not None and severity > 0:
                        image = degrade(
                            image,
                            config.degrade_axis,
                            severity,
                            seed + index,
                            scale=resolution_scale(
                                min(image.shape[:2]), env_config.base_resolution
                            ),
                        )
                    rows.extend(
                        build_initial_ledger_rows(
                            image,
                            sample.label,
                            predictor,
                            env_config,
                            metadata={
                                "category": category,
                                "split_seed": seed,
                                "severity": severity,
                                "sample_index": index,
                                "sample_path": sample.path,
                                "protocol_hash": protocol_hash,
                            },
                        )
                    )
                table = pd.DataFrame.from_records(rows)
                atomic_write_csv(block, table)
                atomic_write_json(
                    marker,
                    {
                        "protocol_hash": protocol_hash,
                        "rows": len(table),
                        "samples": int(table["sample_index"].nunique()),
                        "category": category,
                        "seed": seed,
                        "severity": severity,
                    },
                )
                completed.append(block)
                print(f"[{category} s{seed} sev{severity}] wrote {len(table)} rows")

    table = pd.concat([pd.read_csv(path) for path in completed], ignore_index=True)
    destination = config.output_dir / "action_ledger.csv"
    atomic_write_csv(destination, table)
    counts = outcome_counts(table["outcome"].tolist())
    atomic_write_json(
        config.output_dir / "action_ledger.json",
        {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "protocol_hash": protocol_hash,
            "scope": "validation_initial_state_actions",
            "status": "complete_for_requested_scope",
            "requested_categories": categories,
            "requested_seeds": seeds,
            "requested_severities": severities,
            "max_images_per_block": args.max_images,
            "rows": len(table),
            "samples": int(
                table[["category", "split_seed", "severity", "sample_index"]]
                .drop_duplicates()
                .shape[0]
            ),
            "outcomes": counts,
            "artifact_hashes": artifact_hashes,
            "provenance": experiment_provenance(
                args.config, experiment="action_ledger"
            ),
        },
    )
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
