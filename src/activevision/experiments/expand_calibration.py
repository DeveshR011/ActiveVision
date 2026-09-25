"""Frozen, isolated classifier training and inspection-only calibration expansion.

Prepare reserves sources before training. Run requires explicit authorization;
it never reads confirmation outcomes, retrains VOI, or launches PPO.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file

CATEGORIES = ("bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
              "leather", "metal_nut", "transistor", "wood")


def partition_sources(rows, excluded, *, normal=40, defective=20):
    """Deduplicate by content; reserve calibration, then classifier validation."""
    unique = {}
    for row in rows:
        if row["source_sha256"] not in excluded:
            unique.setdefault(row["source_sha256"], row)
    result = {"train": [], "val": [], "calibration": []}
    for label, quota in ((0, normal), (1, defective)):
        pool = sorted((row for row in unique.values() if row["label"] == label),
                      key=lambda row: hashlib.sha256(("expansion-v1:" + row["source_sha256"]).encode()).hexdigest())
        if len(pool) < quota + 8:
            raise ValueError(f"insufficient independent class-{label} sources")
        result["calibration"].extend(pool[:quota])
        rest = pool[quota:]
        n_val = max(2, len(rest) // 5)
        result["val"].extend(rest[:n_val])
        result["train"].extend(rest[n_val:])
    return result


def prepare(args):
    from activevision.config import load_config
    config = load_config(args.config)
    if args.output.exists():
        raise FileExistsError("use a new expansion directory")
    old = pd.read_csv(args.ledger)
    excluded = set(pd.read_csv(args.confirmation).source_sha256.str.lower())
    # All old classifier train/val/test sources are excluded, including synthetic backgrounds.
    paths = set(old.sample_path.dropna())
    manifests = [config.manifest_path(category, seed) for category in config.categories for seed in config.seeds]
    for manifest in manifests:
        payload = json.loads(manifest.read_text())
        for split in ("train", "val", "test"):
            paths.update(row["path"] for row in payload[split])
    for path in sorted(paths):
        excluded.add(sha256_file(Path(path)))  # Missing exclusions fail closed.
    categories = {}
    for category in CATEGORIES:
        rows = []
        for split in ("train", "test"):
            for path in sorted((config.dataset_root / category / split).glob("*/*.png")):
                rows.append({"path": str(path.resolve()), "source_sha256": sha256_file(path),
                             "category": category, "label": int(path.parent.name != "good"),
                             "defect_type": path.parent.name, "mask_path": None, "synthetic": False})
        categories[category] = partition_sources(rows, excluded)
        excluded.update(row["source_sha256"] for split in categories[category].values() for row in split)
    sources = sum(len(value["calibration"]) for value in categories.values())
    payload = {"schema_version": 1, "status": "EXPANSION_RESERVED_NOT_TRAINED",
        "seed": 0, "categories": categories, "new_calibration_sources": sources,
        "scope": "expanded_category_inspection_calibration_not_original_population_confirmation",
        "config": str(args.config.resolve()), "protocol": str(args.protocol.resolve()),
        "predecessor_ledger": str(args.ledger.resolve()), "confirmation": str(args.confirmation.resolve()),
        "input_hashes": {str(path.resolve()): sha256_file(path)
                         for path in [args.config, args.protocol, args.ledger, args.confirmation, *manifests]},
        "restoration_evidence": False, "publication_claim_authorized": False}
    args.output.mkdir(parents=True)
    atomic_write_json(args.output / "plan.json", payload)
    print(f"Reserved {sources} calibration sources across {len(categories)} categories", flush=True)


def verify_plan(path):
    plan = json.loads(path.read_text())
    if plan.get("schema_version") != 1 or set(plan["categories"]) != set(CATEGORIES):
        raise ValueError("unsupported expansion plan")
    for source, digest in plan["input_hashes"].items():
        if sha256_file(Path(source)) != digest:
            raise ValueError(f"changed plan input: {source}")
    seen = set()
    for splits in plan["categories"].values():
        for rows in splits.values():
            for row in rows:
                digest = sha256_file(Path(row["path"]))
                if digest != row["source_sha256"] or digest in seen:
                    raise ValueError("changed or overlapping expansion source")
                seen.add(digest)
    return plan


def run(args):
    from activevision.experiments.run_liveness import run_heartbeat
    if not args.authorize_training:
        raise ValueError("run requires --authorize-training")
    if not args.plan.is_file():
        raise FileNotFoundError(args.plan)
    with run_heartbeat(args.plan.parent):
        _run(args)


def _run(args, *, plan_verifier=None, outcome_splits=None, standalone=False):
    if not args.authorize_training:
        raise ValueError("run requires --authorize-training")
    import torch
    from activevision.calibration import Calibration, fit_calibration
    from activevision.data.degrade import degrade, resolution_scale
    from activevision.data.mvtec import load_image
    from activevision.data.splits import Sample, SplitManifest
    from activevision.decision.ledger import build_initial_ledger_rows
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.readiness_v5 import audit_v5_table, validate_outcomes
    from activevision.decision.ranking_safety import calibration_feasibility
    from activevision.decision.splits import sample_id
    from activevision.decision.unified import _inspection_rows
    from activevision.experiments.train_baseline import make_loader, class_weights
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner, train_classifier
    from activevision.rl.config import load_rl_config
    from activevision.rl.inference import BatchedPredictor
    from activevision.seeding import set_seed

    plan = (plan_verifier or verify_plan)(args.plan)
    config, env, _ = load_rl_config(Path(plan["config"]))
    protocol = load_voi_protocol(Path(plan["protocol"]))
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA unavailable; refusing silent long CPU training")
    directory = args.plan.parent
    plan_hash = sha256_file(args.plan)
    frames = []
    stage = "initialization"
    try:
        for category, splits in plan["categories"].items():
            stage = category
            atomic_write_json(directory / "status.json", {"status": "RUNNING", "category": category,
                                                         "plan_sha256": plan_hash})
            checkpoint = directory / f"baseline_{category}_s0.pt"
            marker = checkpoint.with_suffix(".json")
            def samples(name):
                return [Sample(**{k: v for k, v in row.items() if k != "source_sha256"}) for row in splits[name]]
            manifest = SplitManifest(category, 0, samples("train"), samples("val"), [])
            model = BinaryClassifier(config.backbone, pretrained=False)
            if checkpoint.exists():
                receipt = json.loads(marker.read_text())
                if receipt["plan_sha256"] != plan_hash or receipt["checkpoint_sha256"] != sha256_file(checkpoint):
                    raise ValueError("checkpoint resume binding mismatch")
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model.load_state_dict(state["state_dict"])
                calibrations = state["calibration"]
            else:
                set_seed(0)
                model = BinaryClassifier(config.backbone, pretrained=config.pretrained,
                                         allow_random_fallback=False)
                print(f"Training {category}: {len(manifest.train)} train, {len(manifest.val)} validation", flush=True)
                history = train_classifier(model,
                    make_loader(manifest.train, config, shuffle=True, augment=True, seed=0),
                    make_loader(manifest.val, config, seed=0), epochs=config.epochs,
                    learning_rate=config.learning_rate, weight_decay=config.weight_decay,
                    device=config.device, class_weights=class_weights(manifest),
                    resolution_choices=(64, 96, 128))
                calibrations = {}
                runner = ClassifierRunner(model, device=config.device)
                for severity in config.severities:
                    labels, predictions, _ = runner.predict_loader(make_loader(manifest.val, config, severity=severity, seed=0))
                    calibrations[str(severity)] = fit_calibration(labels, predictions.prob).to_dict()
                temporary = checkpoint.with_suffix(".tmp")
                torch.save({"state_dict": model.state_dict(), "backbone": config.backbone,
                            "seed": 0, "calibration": calibrations}, temporary)
                os.replace(temporary, checkpoint)
                atomic_write_json(marker, {"plan_sha256": plan_hash, "checkpoint_sha256": sha256_file(checkpoint),
                    "training_history": history, "classifier_manifest": asdict(manifest)})
            runner = ClassifierRunner(model, device=config.device)
            jobs = [(split, severity) for split in (outcome_splits or ["calibration"]) for severity in config.severities]
            for outcome_split, severity in jobs:
                prefix = f"{outcome_split}_" if standalone else ""
                block = directory / f"outcomes_{prefix}{category}_sev{severity}.csv"
                receipt_path = block.with_suffix(".json")
                binding = {"plan_sha256": plan_hash, "checkpoint_sha256": sha256_file(checkpoint)}
                if block.exists() and receipt_path.exists():
                    receipt = json.loads(receipt_path.read_text())
                    if any(receipt.get(k) != v for k, v in binding.items()) or receipt["csv_sha256"] != sha256_file(block):
                        raise ValueError("outcome resume binding mismatch")
                    frames.append(pd.read_csv(block))
                    continue
                predictor = BatchedPredictor(runner, max_batch=config.batch_size,
                    calibration=Calibration.from_dict(calibrations[str(severity)]))
                rows = []
                offset = len(splits.get("development", [])) if outcome_split == "calibration" and standalone else 0
                for index, source in enumerate(splits[outcome_split], start=offset):
                    image = load_image(Path(source["path"]))
                    if config.degrade_axis and severity > 0:
                        image = degrade(image, config.degrade_axis, severity, index,
                            scale=resolution_scale(min(image.shape[:2]), env.base_resolution))
                    rows.extend(build_initial_ledger_rows(image, source["label"], predictor, env,
                        metadata={"category": category, "split_seed": 0, "severity": severity,
                            "sample_index": index, "sample_path": source["path"],
                            "source_sha256": source["source_sha256"], "protocol_hash": plan_hash,
                            "sample_id": sample_id(category, source["path"])}))
                table = pd.concat([_inspection_rows(pd.DataFrame(rows), profile=name,
                    budget=value.compute_budget, protocol=protocol) for name, value in protocol.hardware_profiles.items()], ignore_index=True)
                table["schema_version"] = 1
                table["protocol_split"] = outcome_split
                atomic_write_csv(block, table)
                atomic_write_json(receipt_path, {**binding, "csv_sha256": sha256_file(block)})
                frames.append(table)
                print(f"Completed {category} severity {severity}: {len(table)} outcome rows", flush=True)
            del runner, model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if standalone:
            combined = pd.concat(frames, ignore_index=True)
            validate_outcomes(combined)
            stage_name = "_".join(outcome_splits)
            ledger_path = directory / f"{stage_name}_ledger.csv"
            atomic_write_csv(ledger_path, combined)
            atomic_write_json(directory / "status.json", {"status": f"VISA_{stage_name.upper()}_READY",
                "plan_sha256": plan_hash, "ledger_sha256": sha256_file(ledger_path),
                "sources": int(combined.sample_id.nunique()), "rows": len(combined),
                "calibration_outcomes_generated": "calibration" in outcome_splits,
                "confirmation_evaluated": False, "ppo_authorized": False, "deployment_authorized": False})
            return
        old = pd.read_csv(plan["predecessor_ledger"])
        # Complete digest column also preserves freezer non-overlap verification.
        hashes = {value: sha256_file(Path(value)) for value in old.sample_path.unique()}
        old["source_sha256"] = old.sample_path.map(hashes)
        combined = pd.concat([old, *frames], ignore_index=True)
        audit = audit_v5_table(combined, hardware_profile=protocol.gate_hardware_profile)
        feasibility = calibration_feasibility(int(audit["calibration_sources"]), max_risk=protocol.go_no_go.max_harmful_action_rate)
        if not feasibility["non_stop_feasible"]:
            raise ValueError("expanded population still infeasible")
        atomic_write_csv(directory / "unified_action_ledger.csv", combined)
        atomic_write_json(directory / "status.json", {"status": "EXPANDED_LEDGER_READY_FOR_NEW_PROTOCOL_FREEZE",
            "plan_sha256": plan_hash, "ledger_sha256": sha256_file(directory / "unified_action_ledger.csv"),
            "audit": audit, "feasibility": feasibility, "ppo_authorized": False,
            "confirmation_evaluated": False, "restoration_expansion_complete": False})
    except Exception as error:
        atomic_write_json(directory / "status.json", {"status": "FAILED", "stage": stage,
            "error": str(error), "plan_sha256": plan_hash})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--config", type=Path, default=Path("configs/mvtec.yaml"))
    p.add_argument("--protocol", type=Path, default=Path("configs/voi_protocol_v5.yaml"))
    p.add_argument("--ledger", type=Path, default=Path("outputs/mvtec/unified_action_ledger.csv"))
    p.add_argument("--confirmation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--authorize-training", action="store_true")
    p = sub.add_parser("status")
    p.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "status":
        from activevision.experiments.run_liveness import effective_status
        print(json.dumps(effective_status(args.plan.parent), indent=2))
    elif args.command == "prepare":
        prepare(args)
    else:
        run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
