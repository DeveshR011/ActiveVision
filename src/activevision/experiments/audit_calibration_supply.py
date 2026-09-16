"""Audit unused local calibration candidates without generating or relabeling outcomes."""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.ranking_safety import calibration_design


def audit_supply(root, categories, manifest_paths, ledger, confirmation):
    """Path and content exclusions are necessary, not proof of independence/history."""
    if not manifest_paths:
        raise ValueError("classifier manifests are required")
    excluded_paths = set()
    excluded_hashes = set()
    unresolved = []
    for manifest in manifest_paths:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        for key in ("train", "val", "test"):
            if not isinstance(payload.get(key), list):
                raise ValueError(f"missing classifier split {key}: {manifest}")
            for row in payload[key]:
                excluded_paths.add(Path(row["path"]).resolve())
    if "sample_path" not in ledger or "protocol_split" not in ledger:
        raise ValueError("ledger requires source paths and frozen splits")
    excluded_paths.update(Path(value).resolve() for value in ledger.sample_path.dropna().unique())
    if "source_sha256" not in confirmation:
        raise ValueError("confirmation hashes are required")
    excluded_hashes.update(confirmation.source_sha256.str.lower())
    for path in sorted(excluded_paths):
        if path.is_file():
            excluded_hashes.add(sha256_file(path))
        else:
            unresolved.append(str(path))
    candidates, duplicates = [], 0
    seen = set()
    for category in categories:
        category_root = root / category
        if not category_root.is_dir():
            raise FileNotFoundError(category_root)
        for split in ("train", "test"):
            for path in sorted((category_root / split).rglob("*")):
                if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                    continue
                if path.resolve() in excluded_paths:
                    continue
                digest = sha256_file(path)
                if digest in excluded_hashes or digest in seen:
                    duplicates += 1
                    continue
                seen.add(digest)
                candidates.append({"sample_path": str(path.resolve()), "category": category,
                                   "source_sha256": digest, "eligibility": "REQUIRES_PROVENANCE_REVIEW"})
    calibration = ledger[(ledger.protocol_split == "calibration") & (ledger.hardware_profile == "resident")]
    current = int(calibration.sample_id.nunique())
    required = calibration_design()["minimum_calibration_sources"]
    return {"status": "BLOCKED_UNRESOLVED_EXCLUSIONS" if unresolved else "SUPPLY_AUDITED_NOT_AUTHORIZED",
            "existing_calibration_sources": current, "required_calibration_sources": required,
            "additional_required": max(0, required - current), "candidate_count": len(candidates),
            "shortfall_even_if_candidates_eligible": max(0, required - current - len(candidates)),
            "duplicate_content_excluded": duplicates, "unresolved_exclusions": unresolved,
            "candidates": candidates, "training_authorized": False,
            "limitations": "Hashes exclude exact copies only; provenance, labels, classifier suitability and independent action outcomes still required."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    parser.add_argument("--ledger", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv"))
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new audit filename")
    config = yaml.safe_load(args.config.read_text())
    manifests = [Path(config["output_dir"]) / f"manifest_{category}_s{seed}.json"
                 for category in config["categories"] for seed in config["seeds"]]
    report = audit_supply(Path(config["dataset_root"]), config["categories"], manifests,
                          pd.read_csv(args.ledger), pd.read_csv(args.confirmation))
    report["input_hashes"] = {str(path): sha256_file(path) for path in
                              [args.config, args.ledger, args.confirmation, *manifests]}
    atomic_write_json(args.output, report)
    print(f"{report['candidate_count']} unreferenced content-unique candidates; "
          f"{report['additional_required']} additional sources required; no outcomes generated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
