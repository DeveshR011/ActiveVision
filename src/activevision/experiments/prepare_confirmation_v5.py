"""Prepare external manifests from supplied images and acquisition declarations.

This command does not acquire a dataset or attest to its history on the user's
behalf. It hashes and validates a supplied inventory and preserves the provided
acquisition record. The existing freezer performs the legacy-source overlap check.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
from activevision.decision.confirmation import validate_confirmation_manifest, validate_exposure_record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True,
        help="CSV with confirmation_id,dataset_id,category,sample_path,label")
    parser.add_argument("--acquisition", type=Path, required=True,
        help="JSON custodian declaration; manifest_sha256 is computed by this command")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-sources", type=int, default=100)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new population output directory")
    if args.min_sources < 1:
        parser.error("--min-sources must be positive")
    inventory = pd.read_csv(args.inventory, dtype=str, keep_default_na=False)
    required = {"confirmation_id", "dataset_id", "category", "sample_path", "label"}
    if required - set(inventory) or len(inventory) < args.min_sources:
        raise ValueError("missing inventory columns or insufficient external sources")
    if not inventory.label.isin(["0", "1"]).all():
        raise ValueError("inventory labels must be 0 or 1")
    acquisition = json.loads(args.acquisition.read_text(encoding="utf-8"))
    if acquisition.get("used_for_development") is not False or acquisition.get("prior_model_evaluations") != 0:
        raise ValueError("external population has prior development/evaluation exposure or unknown history")
    paths, hashes = [], []
    for sample in inventory.itertuples():
        path = Path(sample.sample_path)
        if not path.is_absolute():
            path = args.inventory.parent / path
        with Image.open(path) as source:
            source.verify()
        paths.append(str(path.resolve()))
        hashes.append(sha256_file(path))
    inventory["sample_path"] = paths
    inventory["source_sha256"] = hashes
    args.output.mkdir(parents=True)
    manifest = args.output / "manifest.csv"
    exposure = args.output / "exposure.json"
    labels = args.output / "labels.csv"
    atomic_write_csv(manifest, inventory[["confirmation_id", "dataset_id", "category", "sample_path", "source_sha256"]])
    validate_confirmation_manifest(manifest, min_sources=args.min_sources)
    atomic_write_json(exposure, {**acquisition, "manifest_sha256": sha256_file(manifest)})
    validate_exposure_record(exposure, manifest)
    atomic_write_csv(labels, inventory[["confirmation_id", "label"]])
    atomic_write_json(args.output / "prepared.json", {"status": "EXTERNAL_POPULATION_PREPARED_NOT_FROZEN",
        "source_count": len(inventory), "inventory_sha256": sha256_file(args.inventory),
        "acquisition_sha256": sha256_file(args.acquisition),
        "manifest_sha256": sha256_file(manifest), "labels_sha256": sha256_file(labels),
        "exposure_sha256": sha256_file(exposure), "legacy_overlap_check": "required_by_freezer"})
    print(f"Prepared {len(inventory)} external sources at {args.output}; run freeze_voi_protocol_v5 to check overlap and freeze")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
