"""Explicit VisA routing, preparation-only confirmation seals and portable releases.

Archive integrity is checked before loading trusted-local joblib models. A release
does not include licensed images or classifier weights and does not authorize use.
"""

import argparse
import json
from pathlib import Path
import shutil
import uuid
import zipfile

import pandas as pd

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.experiments import voi_joint_lifecycle as lifecycle


RELEASE_FILES = ("model.joblib", "contract.json", "selection.json", "audit.json",
                 "verdict.json", "selected.csv", "release.json")


def verify_release(directory):
    policy = lifecycle.LoadedJointPolicy(directory)
    return {"calibration": policy.verdict["status"], "confirmation_authorized": False,
            "ppo_authorized": False, "deployment_authorized": False}


def export_release(directory, archive):
    status = verify_release(directory)
    manifest = {"schema": "visa_joint_release_v1", "status": status,
                "files": {name: sha256_file(directory / name) for name in RELEASE_FILES}}
    # Exclusive creation prevents overwriting a previous release.
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as target:
        for name in RELEASE_FILES:
            target.write(directory / name, name)
        target.writestr("bundle_manifest.json", json.dumps(manifest, sort_keys=True))
    return manifest


def restore_release(archive, output):
    if output.exists():
        raise FileExistsError("restore requires a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Not TemporaryDirectory: its owner-only Windows ACL would survive the rename.
    staging = output.with_name(f".{output.name}.{uuid.uuid4().hex}.staging")
    staging.mkdir()
    try:
        with zipfile.ZipFile(archive) as source:
            names = source.namelist()
            expected = {*RELEASE_FILES, "bundle_manifest.json"}
            if len(names) != len(expected) or set(names) != expected:
                raise ValueError("unexpected, duplicate or unsafe release members")
            if any(item.file_size > 256 * 1024 * 1024 for item in source.infolist()):
                raise ValueError("release member exceeds size limit")
            manifest = json.loads(source.read("bundle_manifest.json"))
            if manifest.get("schema") != "visa_joint_release_v1" or set(manifest["files"]) != set(RELEASE_FILES):
                raise ValueError("invalid release manifest")
            for name in RELEASE_FILES:
                (staging / name).write_bytes(source.read(name))
                if sha256_file(staging / name) != manifest["files"][name]:
                    raise ValueError("release member hash mismatch")
        status = verify_release(staging)
        if status != manifest["status"]:
            raise ValueError("release status mismatch")
        staging.rename(output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return status


def prepare_confirmation(plan_path, baseline_path, output):
    """Seal supplied settings and same-category maps; do not read labels or infer."""
    plan = lifecycle.verify_plan(plan_path)
    baselines = json.loads(baseline_path.read_text())
    from activevision.decision.confirmation import validate_plan_rationale
    population = pd.read_csv(plan["confirmation"])
    categories = set(population.category)
    if categories != set(plan["categories"]):
        raise ValueError("confirmation categories must match the VisA classifier population")
    mapping, hashes = {}, {}
    for category in sorted(categories):
        checkpoint = plan_path.parent / f"baseline_{category}_s0.pt"
        receipt = json.loads(checkpoint.with_suffix(".json").read_text())
        digest = sha256_file(checkpoint)
        if receipt["plan_sha256"] != sha256_file(plan_path) or receipt["checkpoint_sha256"] != digest:
            raise ValueError("classifier receipt mismatch")
        mapping[category] = {"0": str(checkpoint.resolve())}
        hashes[category] = digest
    # Baseline choices must be supplied, not optimized on confirmation outcomes.
    settings = {**baselines, "checkpoints": mapping,
                "checkpoint_mapping_rationale": {c: "same-category supervised VisA seed-0 classifier" for c in categories}}
    validate_plan_rationale(settings, categories)
    _, dev, _ = lifecycle.verified_ledger(plan_path, "development")
    keys = set(dev.action_key)
    for name in ("fixed_action_keys", "cascade_action_keys"):
        values = settings.get(name, [])
        if not values or len(values) != len(set(values)) or not set(values) <= keys:
            raise ValueError("baseline actions must be unique and present in development")
    if settings["cascade_action_keys"][0] != "stop" or not 0 <= settings.get("cascade_confidence", -1) <= 1:
        raise ValueError("invalid cascade settings")
    severities = settings.get("severities", [])
    if not severities or len(set(severities)) != len(severities) or any(type(s) is not int for s in severities) or not set(severities) <= set(dev.severity):
        raise ValueError("invalid confirmation severities")
    seal = {"schema": "visa_confirmation_preparation_v1", "scope": "held_out_visa_not_unseen_dataset_transfer",
            "plan_sha256": sha256_file(plan_path), "manifest_sha256": sha256_file(Path(plan["confirmation"])),
            "config_sha256": sha256_file(Path(plan["config"])),
            "protocol_sha256": sha256_file(Path(plan["protocol"])),
            "baseline_sha256": sha256_file(baseline_path), "settings": settings,
            "checkpoint_hashes": hashes, "confirmation_evaluated": False,
            "status": "PREPARATION_ONLY_NOT_EVALUATION_AUTHORIZATION"}
    if output.exists():
        if json.loads(output.read_text()) != seal:
            raise FileExistsError("changed preparation requires a new versioned filename")
    else:
        atomic_write_json(output, seal)
    return seal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--plan", type=Path, required=True)
    p = sub.add_parser("prepare-confirmation")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--baselines", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    for stage in ("export", "verify", "restore"):
        p = sub.add_parser(stage)
        if stage != "restore":
            p.add_argument("--bundle", type=Path, required=True)
        if stage != "verify":
            p.add_argument("--archive", type=Path, required=True)
        if stage == "restore":
            p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.stage == "audit":
        _, rows, _ = lifecycle.verified_ledger(args.plan, "development")
        result = {"status": "DEVELOPMENT_ARTIFACTS_VERIFIED", "sources": rows.sample_id.nunique(),
                  "training_performed": False, "confirmation_authorized": False}
    elif args.stage == "prepare-confirmation":
        result = prepare_confirmation(args.plan, args.baselines, args.output)
    elif args.stage == "export":
        result = export_release(args.bundle, args.archive)
    elif args.stage == "restore":
        result = restore_release(args.archive, args.output)
    else:
        result = verify_release(args.bundle)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
