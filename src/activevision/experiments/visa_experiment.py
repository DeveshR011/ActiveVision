"""Isolated supervised VisA training with sealed, uncomputed calibration sources."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

import pandas as pd

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.config import load_config
from activevision.decision.confirmation import validate_confirmation_manifest
from activevision.experiments.import_visa_confirmation import METADATA_SHA256
from activevision.experiments.run_liveness import run_heartbeat, effective_status


def partition(rows, excluded):
    unique = {}
    for row in rows:
        key = row["source_sha256"]
        if key in excluded:
            continue
        if key in unique and (unique[key]["label"], unique[key]["category"]) != (row["label"], row["category"]):
            raise ValueError("conflicting content labels/categories")
        unique.setdefault(key, row)
    result = {name: [] for name in ("train", "val", "development", "calibration")}
    for label, cal_n, dev_n in ((0, 60, 30), (1, 30, 15)):
        pool = sorted((r for r in unique.values() if r["label"] == label),
            key=lambda r: hashlib.sha256(("visa-experiment-v1:" + r["source_sha256"]).encode()).hexdigest())
        if len(pool) < cal_n + dev_n + 10:
            raise ValueError("insufficient disjoint class sources")
        result["calibration"].extend(pool[:cal_n])
        result["development"].extend(pool[cal_n:cal_n + dev_n])
        rest = pool[cal_n + dev_n:]
        n_val = max(2, len(rest) // 5)
        result["val"].extend(rest[:n_val])
        result["train"].extend(rest[n_val:])
    return result


def safe_member(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError("unsafe archive image path")
    return path


def prepare(args):
    if args.output.exists():
        raise FileExistsError("use a new versioned experiment directory")
    config = load_config(args.config)
    population, _ = validate_confirmation_manifest(args.confirmation, min_sources=120)
    if len(population) != 120:
        raise ValueError("expected exactly the 120 reserved confirmation sources")
    if sha256_file(args.metadata) != METADATA_SHA256:
        raise ValueError("official metadata hash mismatch")
    receipt = json.loads(args.receipt.read_text())
    if sha256_file(args.archive) != receipt["archive_sha256"]:
        raise ValueError("archive acquisition receipt mismatch")
    metadata = pd.read_csv(args.metadata)
    if set(metadata.object) != set(config.categories) or not metadata.label.isin(["normal", "anomaly"]).all():
        raise ValueError("unexpected VisA metadata categories/labels")
    if metadata.image.duplicated().any():
        raise ValueError("duplicate image metadata")
    for name in metadata.image:
        safe_member(name)
    # Identify reserved paths without loading confirmation labels or outcomes.
    reserved_paths = {str(value).removeprefix("visa:") for value in population.confirmation_id}
    wanted = set(metadata.image) - reserved_paths
    args.output.mkdir(parents=True)
    image_root = args.output / "images"
    extracted = {}
    with tarfile.open(args.archive, "r:*") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name not in wanted:
                continue
            if name in extracted or not member.isfile() or not 0 < member.size <= 50_000_000:
                raise ValueError("invalid/duplicate archive image")
            destination = image_root.joinpath(*safe_member(name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)
            extracted[name] = {"path": str(destination.resolve()), "source_sha256": sha256_file(destination)}
    if set(extracted) != wanted:
        raise ValueError("missing requested archive images")
    excluded = set(population.source_sha256)
    categories = {}
    for category in sorted(config.categories):
        rows = [{**extracted[row.image], "category": category, "label": int(row.label == "anomaly"),
                 "defect_type": row.label, "mask_path": None, "synthetic": False}
                for row in metadata[metadata.object == category].itertuples() if row.image in extracted]
        categories[category] = partition(rows, excluded)
        excluded.update(r["source_sha256"] for split in categories[category].values() for r in split)
    inputs = [args.config, args.protocol, args.confirmation, args.metadata, args.receipt]
    plan = {"schema_version": 1, "experiment": "visa_supervised_v1", "seed": 0,
        "frozen_at": datetime.now(timezone.utc).isoformat(), "categories": categories,
        "config": str(args.config.resolve()), "protocol": str(args.protocol.resolve()),
        "confirmation": str(args.confirmation.resolve()), "reserved_confirmation_hashes": sorted(population.source_sha256),
        "archive_sha256": receipt["archive_sha256"],
        "input_hashes": {str(p.resolve()): sha256_file(p) for p in inputs},
        "scope": "separate_supervised_visa_not_official_benchmark", "restoration_evidence": False,
        "calibration_policy": "no_outcomes_until_frozen_policy_lock", "confirmation_evaluated": False,
        "publication_claim_authorized": False}
    atomic_write_json(args.output / "plan.json", plan)
    atomic_write_json(args.output / "status.json", {"status": "VISA_RESERVED_NOT_TRAINED",
        "plan_sha256": sha256_file(args.output / "plan.json"), "counts": counts(plan)})
    print(json.dumps(counts(plan), indent=2), flush=True)


def counts(plan):
    return {split: sum(len(splits[split]) for splits in plan["categories"].values())
            for split in ("train", "val", "development", "calibration")}


def verify_plan(path):
    plan = json.loads(path.read_text())
    if plan.get("experiment") != "visa_supervised_v1" or plan.get("schema_version") != 1:
        raise ValueError("unsupported VisA plan")
    for source, digest in plan["input_hashes"].items():
        if sha256_file(Path(source)) != digest:
            raise ValueError("changed VisA plan input")
    config = load_config(Path(plan["config"]))
    if set(plan["categories"]) != set(config.categories):
        raise ValueError("category/config mismatch")
    confirmation, _ = validate_confirmation_manifest(Path(plan["confirmation"]), min_sources=120)
    if set(confirmation.source_sha256) != set(plan["reserved_confirmation_hashes"]):
        raise ValueError("confirmation reservation mismatch")
    seen = set(confirmation.source_sha256)
    for category, splits in plan["categories"].items():
        if set(splits) != {"train", "val", "development", "calibration"}:
            raise ValueError("missing VisA split")
        for rows in splits.values():
            if not rows or {r["label"] for r in rows} != {0, 1}:
                raise ValueError("each split requires both real classes")
            for row in rows:
                digest = sha256_file(Path(row["path"]))
                if digest != row["source_sha256"] or digest in seen or row["category"] != category:
                    raise ValueError("changed, overlapping or misassigned VisA source")
                seen.add(digest)
    return plan


def run(args):
    if not args.authorize_training:
        raise ValueError("run requires --authorize-training")
    from activevision.experiments.expand_calibration import _run
    from activevision.artifacts import experiment_provenance
    with run_heartbeat(args.plan.parent):
        plan = verify_plan(args.plan)
        contract_path = args.plan.parent / "runner_contract.json"
        contract = {"plan_sha256": sha256_file(args.plan),
            "runner_sha256": sha256_file(Path(__file__)),
            "training_runner_sha256": sha256_file(Path(__file__).with_name("expand_calibration.py"))}
        if contract_path.exists():
            if json.loads(contract_path.read_text()) != contract:
                raise ValueError("runner or plan changed; use a new versioned experiment")
        else:
            atomic_write_json(contract_path, contract)
            atomic_write_json(args.plan.parent / "training_provenance.json",
                experiment_provenance(Path(plan["config"]), manifest_path=args.plan, experiment="visa_supervised_v1"))
        _run(args, plan_verifier=lambda path: plan, outcome_splits=["development"], standalone=True)


def collect_calibration(args):
    if not args.authorize_calibration:
        raise ValueError("collection requires --authorize-calibration")
    with run_heartbeat(args.plan.parent):
        collect_calibration_locked(args)


def collect_calibration_locked(args):
    """Lock an uncalibrated development-only predictor before computing outcomes."""
    if not args.authorize_calibration:
        raise ValueError("collection requires --authorize-calibration")
    import joblib
    from activevision.decision.ranking import RankedVOIEstimator
    from activevision.decision.splits import sample_id
    from activevision.experiments.expand_calibration import _run
    # Caller holds the collection directory's process lock.
    plan = verify_plan(args.plan)
    model = joblib.load(args.frozen_model)
    dev_sources = {sample_id(category, row["path"]) for category, splits in plan["categories"].items()
                   for row in splits["development"]}
    if (not isinstance(model, RankedVOIEstimator) or model.utility_model is None or model.harm_bound is None
            or model.harm_bound.training_groups != frozenset(dev_sources)
            or model.harm_threshold is not None or model.harm_bound.correction is not None):
        raise ValueError("freeze an uncalibrated policy fitted on exactly the reserved development sources")
    checkpoints = {}
    for category in plan["categories"]:
        checkpoint = args.plan.parent / f"baseline_{category}_s0.pt"
        receipt = json.loads(checkpoint.with_suffix(".json").read_text())
        digest = sha256_file(checkpoint)
        if receipt["checkpoint_sha256"] != digest or receipt["plan_sha256"] != sha256_file(args.plan):
            raise ValueError("classifier checkpoint is missing or not bound to this plan")
        checkpoints[category] = digest
    lock_path = args.plan.parent / "calibration_lock.json"
    lock = {"plan_sha256": sha256_file(args.plan), "model_sha256": sha256_file(args.frozen_model),
        "checkpoints": checkpoints, "confirmation_evaluated": False,
        "purpose": "single_frozen_policy_fresh_calibration_outcome_collection"}
    if lock_path.exists():
        if json.loads(lock_path.read_text()) != lock:
            raise ValueError("calibration already bound to another policy; cannot call it fresh again")
    else:
        atomic_write_json(lock_path, lock)
    args.authorize_training = True  # Existing verified checkpoints only; none can be absent above.
    _run(args, plan_verifier=verify_plan, outcome_splits=["calibration"], standalone=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--archive", type=Path, default=Path("data/external/visa_20220922/VisA_20220922.tar"))
    p.add_argument("--metadata", type=Path, default=Path("data/external/visa_20220922/1cls.csv"))
    p.add_argument("--receipt", type=Path, default=Path("data/external/visa_confirmation_v1/receipt.json"))
    p.add_argument("--confirmation", type=Path, default=Path("outputs/voi_v5_visa_run1/population/manifest.csv"))
    p.add_argument("--config", type=Path, default=Path("configs/visa_classifier_v1.yaml"))
    p.add_argument("--protocol", type=Path, default=Path("configs/voi_protocol_v5.yaml"))
    p.add_argument("--output", type=Path, default=Path("outputs/visa_experiment_v1"))
    for stage in ("run", "verify", "status", "collect-calibration"):
        p = sub.add_parser(stage)
        p.add_argument("--plan", type=Path, default=Path("outputs/visa_experiment_v1/plan.json"))
        if stage == "run":
            p.add_argument("--authorize-training", action="store_true")
        if stage == "collect-calibration":
            p.add_argument("--authorize-calibration", action="store_true")
            p.add_argument("--frozen-model", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        prepare(args)
    elif args.stage == "run":
        run(args)
    elif args.stage == "verify":
        print(json.dumps(counts(verify_plan(args.plan)), indent=2))
    elif args.stage == "collect-calibration":
        collect_calibration(args)
    else:
        print(json.dumps(effective_status(args.plan.parent), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
