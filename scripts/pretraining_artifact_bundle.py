"""Create, verify, or safely restore the versioned pre-training artifact bundle.

MVTec source images are never included.  Model checkpoints are derived
artifacts; review the dataset and model licenses before publishing an archive.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath

from activevision.artifacts import atomic_write_json, sha256_file

BUNDLE_SCHEMA_VERSION = 1
OUTPUT = Path("outputs/mvtec")
REQUIRED_NAMES = (
    "tier_costs.json",
    "baseline_a.csv",
    "oracle_crop.csv",
    "cascade_baseline.csv",
    "cascade_calibration_v1.json",
    "compare_baselines.csv",
    "restoration_divergence_diffusion.json",
    "restoration_outcomes_diffusion.csv",
    "consistency_calibration_diffusion.csv",
    "consistency_test_diffusion.csv",
    "risk_coverage_diffusion_calibrated.json",
    "action_ledger.csv",
    "action_ledger.json",
    "unified_action_ledger.csv",
    "unified_action_ledger.json",
    "voi_split_manifest.csv",
    "abstention_split_manifest.csv",
    "restoration_evaluation_manifest.csv",
    "paired_cascade.csv",
    "paired_cascade.json",
    "sequential_oracle.csv",
    "sequential_oracle.json",
    "voi_model_audit.json",
    "voi_protocol_v4.json",
    "pretraining_readiness.json",
)


def bundle_files(root: Path) -> list[Path]:
    output = root / OUTPUT
    paths = [output / name for name in REQUIRED_NAMES]
    paths.extend(sorted(output.glob("manifest_*_s*.json")))
    paths.extend(sorted(output.glob("baseline_*_s*.pt")))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "pre-training bundle is incomplete: "
            + ", ".join(str(path.relative_to(root)) for path in missing)
        )
    return sorted(set(paths))


def build_manifest(root: Path) -> dict[str, object]:
    entries = []
    for path in bundle_files(root):
        entries.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle": "activevision-pretraining-mvp-v4",
        "training_performed_by_bundle_tool": False,
        "source_dataset_included": False,
        "license_review_required_before_publication": True,
        "files": entries,
        "total_bytes": sum(int(entry["size"]) for entry in entries),
    }


def verify_manifest(root: Path, manifest: dict[str, object]) -> None:
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise ValueError("unsupported artifact bundle schema")
    for entry in manifest.get("files", []):
        relative = PurePosixPath(str(entry["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe artifact path {relative}")
        path = root.joinpath(*relative.parts)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(entry["size"]) or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"artifact hash mismatch: {relative}")


def create_archive(root: Path, archive: Path, manifest_path: Path) -> None:
    manifest = build_manifest(root)
    atomic_write_json(manifest_path, manifest)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise FileExistsError(f"refusing to overwrite {archive}")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(manifest_path, "artifact-manifest.json")
        for entry in manifest["files"]:
            bundle.write(root / str(entry["path"]), str(entry["path"]))


def restore_archive(root: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("artifact-manifest.json"))
        members: list[str] = []
        for entry in manifest.get("files", []):
            relative = PurePosixPath(str(entry["path"]))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"unsafe artifact path {relative}")
            destination = root.joinpath(*relative.parts)
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite {destination}")
            if relative.as_posix() not in bundle.namelist():
                raise FileNotFoundError(f"archive is missing {relative}")
            members.append(relative.as_posix())
        # Extract only files covered by the signed manifest. Extra archive
        # members are ignored, including paths an attacker may have inserted.
        for member in members:
            bundle.extract(member, root)
    verify_manifest(root, manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("manifest", "verify", "archive", "restore"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("artifacts/pretraining_bundle_manifest_v4.json"),
    )
    parser.add_argument(
        "--archive", type=Path, default=Path("dist/activevision-pretraining-mvp-v4.zip")
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.mode == "manifest":
        atomic_write_json(args.manifest, build_manifest(root))
    elif args.mode == "verify":
        verify_manifest(root, json.loads(args.manifest.read_text(encoding="utf-8")))
    elif args.mode == "archive":
        create_archive(root, args.archive, args.manifest)
    else:
        restore_archive(root, args.archive)
    print(f"artifact bundle {args.mode}: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
