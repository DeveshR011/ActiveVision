"""VisA v3: a three-seed classifier ensemble on the re-split populations.

Spec: docs/superpowers/specs/2026-11-06-visa-joint-v3-ensemble-design.md. The plan
keeps the v1 schema and the re-split's splits, so ``voi_joint_v2 fit-freeze`` and
the lifecycle ledger checks run unchanged. Seed 0 is the re-split checkpoint, copied
and re-receipted; seeds 1 and 2 train exactly like it. Members are combined by the
mean of their calibrated probabilities, under one validation-fitted rule per severity.
Fresh outcomes are generated only through ``collect_fresh``, under the certify lock.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
from activevision.calibration import Calibration, fit_calibration
from activevision.experiments import visa_resplit
from activevision.experiments.run_liveness import run_heartbeat
from activevision.experiments.visa_experiment import counts, verify_plan
from activevision.rl.inference import ViewPrediction


VARIANT = "visa_supervised_v3_ensemble"
SEEDS = (0, 1, 2)
COMBINATION = "mean_member_calibrated_probability_then_validation_rule"


def member_path(directory, category, seed):
    return Path(directory) / f"baseline_{category}_s{seed}.pt"


def prepare(parent_path, output):
    if output.exists():
        raise FileExistsError("use a new versioned experiment directory")
    parent = visa_resplit.verify_resplit(parent_path)
    plan = {**parent, "experiment_variant": VARIANT, "frozen_at": datetime.now(timezone.utc).isoformat(),
        "input_hashes": {**parent["input_hashes"], str(parent_path.resolve()): sha256_file(parent_path)},
        "ensemble": {"parent_plan": str(parent_path.resolve()), "parent_plan_sha256": sha256_file(parent_path),
                     "seeds": list(SEEDS), "combination": COMBINATION}}
    output.mkdir(parents=True)
    atomic_write_json(output / "plan.json", plan)
    verify_ensemble(output / "plan.json")
    atomic_write_json(output / "status.json", {"status": "VISA_RESERVED_NOT_TRAINED",
        "plan_sha256": sha256_file(output / "plan.json"), "counts": counts(plan)})
    return counts(plan)


def verify_ensemble(path):
    plan = verify_plan(path)
    ensemble = plan.get("ensemble")
    if (plan.get("experiment_variant") != VARIANT or not ensemble or ensemble["seeds"] != list(SEEDS)
            or ensemble["combination"] != COMBINATION):
        raise ValueError("not a VisA ensemble plan")
    parent_path = Path(ensemble["parent_plan"])
    if sha256_file(parent_path) != ensemble["parent_plan_sha256"]:
        raise ValueError("parent plan changed")
    parent = json.loads(parent_path.read_text())
    if parent.get("experiment_variant") != visa_resplit.VARIANT or plan["categories"] != parent["categories"]:
        raise ValueError("ensemble plan must keep the re-split populations")
    return plan


def population_root(plan):
    """The re-split directory that owns the shared fresh population."""
    return Path(plan["ensemble"]["parent_plan"]).parent


def fit_ensemble_rule(labels, member_probs, member_calibrations):
    """One temperature and threshold over the mean of member-calibrated probabilities."""
    combined = np.mean([calibration.apply(prob) for prob, calibration in zip(member_probs, member_calibrations)], 0)
    return fit_calibration(np.asarray(labels), combined)


class EnsemblePredictor:
    """Averages members' calibrated probabilities and embeddings; one shared decision rule."""

    def __init__(self, members, calibration):
        if not members:
            raise ValueError("an ensemble needs members")
        self.members, self.calibration = list(members), calibration

    @property
    def embedding_dim(self):
        return self.members[0].embedding_dim

    def predict_view(self, view, resolution):
        return self.predict_views([view], [resolution])[0]

    def predict_views(self, views, resolutions):
        outputs = [member.predict_views(views, resolutions) for member in self.members]
        results = []
        for predictions in zip(*outputs):
            prob = float(np.mean([p.calibration.apply(np.array([p.prob]))[0] for p in predictions]))
            results.append(ViewPrediction(prob=prob, confidence=max(prob, 1. - prob),
                embedding=np.mean([p.embedding for p in predictions], 0).astype(np.float32),
                calibration=self.calibration))
        return results


def category_member_hashes(directory, category, plan_hash):
    """Verify one category's member receipts and return ``{seed: sha256}``."""
    hashes = {}
    for seed in SEEDS:
        checkpoint = member_path(directory, category, seed)
        if not checkpoint.exists():
            raise ValueError("ensemble member is missing")
        receipt = json.loads(checkpoint.with_suffix(".json").read_text())
        digest = sha256_file(checkpoint)
        if receipt["checkpoint_sha256"] != digest or receipt["plan_sha256"] != plan_hash or receipt["seed"] != seed:
            raise ValueError("ensemble member is not bound to this plan")
        hashes[str(seed)] = digest
    return hashes


def member_hashes(directory, plan):
    """Verify every member receipt and return ``{category: {seed: sha256}}``."""
    plan_hash = sha256_file(Path(directory) / "plan.json")
    return {category: category_member_hashes(directory, category, plan_hash) for category in plan["categories"]}


def _reuse_seed_zero(directory, plan, category, plan_hash):
    parent_dir = population_root(plan)
    source = member_path(parent_dir, category, 0)
    receipt = json.loads(source.with_suffix(".json").read_text())
    if (receipt["checkpoint_sha256"] != sha256_file(source)
            or receipt["plan_sha256"] != plan["ensemble"]["parent_plan_sha256"]):
        raise ValueError("re-split seed-0 checkpoint is not bound to the parent plan")
    target = member_path(directory, category, 0)
    shutil.copyfile(source, target)
    atomic_write_json(target.with_suffix(".json"), {**receipt, "plan_sha256": plan_hash, "seed": 0,
        "checkpoint_sha256": sha256_file(target), "reused_from": str(source),
        "reused_receipt_plan_sha256": receipt["plan_sha256"]})


def _train_member(directory, plan, category, seed, plan_hash, config):
    import torch
    from activevision.calibration import fit_calibration as fit_member
    from activevision.data.splits import Sample, SplitManifest
    from activevision.experiments.train_baseline import class_weights, make_loader
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner, train_classifier
    from activevision.seeding import set_seed

    splits = plan["categories"][category]

    def samples(name):
        return [Sample(**{k: v for k, v in row.items() if k != "source_sha256"}) for row in splits[name]]

    manifest = SplitManifest(category, seed, samples("train"), samples("val"), [])
    set_seed(seed)
    model = BinaryClassifier(config.backbone, pretrained=config.pretrained, allow_random_fallback=False)
    print(f"Training {category} seed {seed}: {len(manifest.train)} train, {len(manifest.val)} validation", flush=True)
    history = train_classifier(model, make_loader(manifest.train, config, shuffle=True, augment=True, seed=seed),
        make_loader(manifest.val, config, seed=seed), epochs=config.epochs, learning_rate=config.learning_rate,
        weight_decay=config.weight_decay, device=config.device, class_weights=class_weights(manifest),
        resolution_choices=(64, 96, 128))
    runner = ClassifierRunner(model, device=config.device)
    calibrations = {}
    for severity in config.severities:
        labels, predictions, _ = runner.predict_loader(make_loader(manifest.val, config, severity=severity, seed=0))
        calibrations[str(severity)] = fit_member(labels, predictions.prob).to_dict()
    checkpoint = member_path(directory, category, seed)
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "backbone": config.backbone, "seed": seed,
                "calibration": calibrations}, temporary)
    os.replace(temporary, checkpoint)
    atomic_write_json(checkpoint.with_suffix(".json"), {"plan_sha256": plan_hash, "seed": seed,
        "checkpoint_sha256": sha256_file(checkpoint), "training_history": history,
        "classifier_manifest": asdict(manifest)})


def _ensure_members(directory, plan, category, plan_hash, config, allow_training):
    for seed in SEEDS:
        checkpoint = member_path(directory, category, seed)
        if checkpoint.exists():
            continue
        if not allow_training:
            raise ValueError("ensemble member is missing; fresh collection never trains")
        if seed == 0:
            _reuse_seed_zero(directory, plan, category, plan_hash)
        else:
            _train_member(directory, plan, category, seed, plan_hash, config)


def _load_members(directory, category, config):
    import torch
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner

    runners, calibrations = [], []
    for seed in SEEDS:
        state = torch.load(member_path(directory, category, seed), map_location="cpu", weights_only=True)
        model = BinaryClassifier(state["backbone"], pretrained=False)
        model.load_state_dict(state["state_dict"])
        runners.append(ClassifierRunner(model, device=config.device))
        calibrations.append({severity: Calibration.from_dict(value) for severity, value in state["calibration"].items()})
    return runners, calibrations


def _ensemble_rule(directory, plan, category, members, plan_hash, config, runners, calibrations):
    """Fit (or verify and reload) the per-severity ensemble rule on classifier validation."""
    from activevision.data.splits import Sample
    from activevision.experiments.train_baseline import make_loader

    path = Path(directory) / f"ensemble_{category}.json"
    binding = {"plan_sha256": plan_hash, "members": members}
    if path.exists():
        rule = json.loads(path.read_text())
        if {key: rule[key] for key in binding} != binding:
            raise ValueError("ensemble rule binding mismatch")
        return {severity: Calibration.from_dict(value) for severity, value in rule["calibration"].items()}
    val = [Sample(**{k: v for k, v in row.items() if k != "source_sha256"}) for row in plan["categories"][category]["val"]]
    rules = {}
    for severity in config.severities:
        probs, labels = [], None
        for runner in runners:
            labels, predictions, _ = runner.predict_loader(make_loader(val, config, severity=severity, seed=0))
            probs.append(predictions.prob)
        rules[str(severity)] = fit_ensemble_rule(labels, probs, [c[str(severity)] for c in calibrations]).to_dict()
    atomic_write_json(path, {**binding, "calibration": rules, "fitted_on": "classifier_validation_only"})
    return {severity: Calibration.from_dict(value) for severity, value in rules.items()}


def _generate(plan_path, plan, splits_to_run, allow_training):
    """Train or reuse members, then write hash-bound outcome blocks and the split ledger."""
    import torch
    from activevision.data.degrade import degrade, resolution_scale
    from activevision.data.mvtec import load_image
    from activevision.decision.ledger import build_initial_ledger_rows
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.readiness_v5 import validate_outcomes
    from activevision.decision.splits import sample_id
    from activevision.decision.unified import _inspection_rows
    from activevision.rl.config import load_rl_config
    from activevision.rl.inference import BatchedPredictor

    directory = plan_path.parent
    config, env, _ = load_rl_config(Path(plan["config"]))
    protocol = load_voi_protocol(Path(plan["protocol"]))
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA unavailable; refusing silent long CPU training")
    plan_hash = sha256_file(plan_path)
    frames = []
    # One category at a time, so an outcome-stage fault surfaces after the first category.
    for category, splits in plan["categories"].items():
        atomic_write_json(directory / "status.json", {"status": "RUNNING", "category": category, "plan_sha256": plan_hash})
        _ensure_members(directory, plan, category, plan_hash, config, allow_training)
        members = category_member_hashes(directory, category, plan_hash)
        runners, calibrations = _load_members(directory, category, config)
        rules = _ensemble_rule(directory, plan, category, members, plan_hash, config, runners, calibrations)
        rule_hash = sha256_file(directory / f"ensemble_{category}.json")
        for split in splits_to_run:
            for severity in config.severities:
                block = directory / f"outcomes_{split}_{category}_sev{severity}.csv"
                receipt_path = block.with_suffix(".json")
                binding = {"plan_sha256": plan_hash, "checkpoint_sha256": members["0"],
                    "ensemble_checkpoints": members, "ensemble_rule_sha256": rule_hash,
                    "runner_sha256": sha256_file(Path(__file__))}
                if block.exists() and receipt_path.exists():
                    receipt = json.loads(receipt_path.read_text())
                    if any(receipt.get(k) != v for k, v in binding.items()) or receipt["csv_sha256"] != sha256_file(block):
                        raise ValueError("outcome resume binding mismatch")
                    frames.append(pd.read_csv(block))
                    continue
                predictor = EnsemblePredictor([BatchedPredictor(runner, max_batch=config.batch_size,
                    calibration=member[str(severity)]) for runner, member in zip(runners, calibrations)],
                    rules[str(severity)])
                rows = []
                # Same image indices, and so the same degradation seeds, as the single-model runner.
                offset = len(splits["development"]) if split == "calibration" else 0
                for index, source in enumerate(splits[split], start=offset):
                    image = load_image(Path(source["path"]))
                    if config.degrade_axis and severity > 0:
                        image = degrade(image, config.degrade_axis, severity, index,
                            scale=resolution_scale(min(image.shape[:2]), env.base_resolution))
                    rows.extend(build_initial_ledger_rows(image, source["label"], predictor, env,
                        metadata={"category": category, "split_seed": 0, "severity": severity,
                            "sample_index": index, "sample_path": source["path"],
                            "source_sha256": source["source_sha256"], "protocol_hash": plan_hash,
                            "sample_id": sample_id(category, source["path"])}))
                table = pd.concat([_inspection_rows(pd.DataFrame(rows), profile=name, budget=value.compute_budget,
                    protocol=protocol) for name, value in protocol.hardware_profiles.items()], ignore_index=True)
                table["schema_version"] = 1
                table["protocol_split"] = split
                atomic_write_csv(block, table)
                atomic_write_json(receipt_path, {**binding, "csv_sha256": sha256_file(block)})
                frames.append(table)
                print(f"Completed {category} {split} severity {severity}: {len(table)} outcome rows", flush=True)
        del runners
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    combined = pd.concat(frames, ignore_index=True)
    validate_outcomes(combined)
    stage = "_".join(splits_to_run)
    ledger = directory / f"{stage}_ledger.csv"
    atomic_write_csv(ledger, combined)
    atomic_write_json(directory / "status.json", {"status": f"VISA_{stage.upper()}_READY", "plan_sha256": plan_hash,
        "ledger_sha256": sha256_file(ledger), "sources": int(combined.sample_id.nunique()), "rows": len(combined),
        "calibration_outcomes_generated": "calibration" in splits_to_run, "confirmation_evaluated": False,
        "ppo_authorized": False, "deployment_authorized": False})


def run(plan_path, authorize_training):
    if not authorize_training:
        raise ValueError("run requires --authorize-training")
    from activevision.artifacts import experiment_provenance
    with run_heartbeat(plan_path.parent):
        plan = verify_ensemble(plan_path)
        contract_path = plan_path.parent / "runner_contract.json"
        contract = {"plan_sha256": sha256_file(plan_path), "runner_sha256": sha256_file(Path(__file__))}
        if contract_path.exists():
            if json.loads(contract_path.read_text()) != contract:
                raise ValueError("runner or plan changed; use a new versioned experiment")
        else:
            atomic_write_json(contract_path, contract)
            atomic_write_json(plan_path.parent / "training_provenance.json",
                experiment_provenance(Path(plan["config"]), manifest_path=plan_path, experiment=VARIANT))
        _generate(plan_path, plan, ["development"], allow_training=True)


def collect_fresh(plan_path, frozen_model):
    """Lock a frozen development-only policy, then generate fresh ensemble outcomes once.

    The caller holds the plan directory's process lock and has reserved the population.
    """
    import joblib
    from activevision.decision.ranking import RankedVOIEstimator
    from activevision.decision.splits import sample_id

    plan = verify_ensemble(plan_path)
    model = joblib.load(frozen_model)
    development = {sample_id(category, row["path"]) for category, splits in plan["categories"].items()
                   for row in splits["development"]}
    if (not isinstance(model, RankedVOIEstimator) or model.utility_model is None or model.harm_bound is None
            or model.harm_bound.training_groups != frozenset(development)
            or model.harm_threshold is not None or model.harm_bound.correction is not None):
        raise ValueError("freeze an uncalibrated policy fitted on exactly the reserved development sources")
    hashes = member_hashes(plan_path.parent, plan)
    lock_path = plan_path.parent / "calibration_lock.json"
    lock = {"plan_sha256": sha256_file(plan_path), "model_sha256": sha256_file(frozen_model),
        "checkpoints": {category: members["0"] for category, members in hashes.items()},
        "ensemble_checkpoints": hashes, "confirmation_evaluated": False,
        "purpose": "single_frozen_policy_fresh_calibration_outcome_collection"}
    if lock_path.exists():
        if json.loads(lock_path.read_text()) != lock:
            raise ValueError("calibration already bound to another policy; cannot call it fresh again")
    else:
        atomic_write_json(lock_path, lock)
    _generate(plan_path, plan, ["calibration"], allow_training=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--parent", type=Path, default=Path("outputs/visa_experiment_v2/plan.json"))
    p.add_argument("--output", type=Path, default=Path("outputs/visa_experiment_v3"))
    p = sub.add_parser("verify")
    p.add_argument("--plan", type=Path, default=Path("outputs/visa_experiment_v3/plan.json"))
    p = sub.add_parser("run")
    p.add_argument("--plan", type=Path, default=Path("outputs/visa_experiment_v3/plan.json"))
    p.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        print(json.dumps(prepare(args.parent, args.output), indent=2))
    elif args.stage == "verify":
        print(json.dumps(counts(verify_ensemble(args.plan)), indent=2))
    else:
        run(args.plan, args.authorize_training)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
