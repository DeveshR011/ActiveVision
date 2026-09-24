"""Seal, generate and evaluate external inspection evidence without fitting models.

Restoration/sequential/deployment gates remain separate: this workflow reports
paired inspection comparisons, never authorizes PPO or publication by itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
from activevision.calibration import Calibration
from activevision.data.degrade import degrade, resolution_scale
from activevision.data.mvtec import load_image
from activevision.decision.confirmation import validate_confirmation_manifest, validate_exposure_record, validate_plan_rationale
from activevision.decision.confirmation_attempts import reserve_attempt
from activevision.decision.inference import load_voi_policy
from activevision.decision.ledger import build_initial_ledger_rows
from activevision.decision.model import STATE_COLUMNS
from activevision.decision.protocol import load_voi_protocol
from activevision.decision.progression_v5 import require_useful_calibration
from activevision.decision.ranking import choose_actions
from activevision.decision.readiness_v5 import validate_outcomes
from activevision.decision.unified import _inspection_rows
from activevision.decision.verdict_v5 import inspection_verdict
from activevision.models.classifier import BinaryClassifier, ClassifierRunner
from activevision.rl.config import load_rl_config
from activevision.rl.inference import BatchedPredictor


def immutable_json(path, payload):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise FileExistsError("changed seal requires a new versioned filename")
        return
    atomic_write_json(path, payload)


def seal(args):
    policy = load_voi_policy(args.model, args.summary, args.frozen_protocol)
    require_useful_calibration(policy.estimator, json.loads(args.summary.read_text(encoding="utf-8")))
    frozen = json.loads(args.frozen_protocol.read_text(encoding="utf-8"))
    hashes = frozen["input_hashes"]
    for key, path in (("external_confirmation_manifest", args.manifest),
                      ("exposure_record", args.exposure_record), ("protocol", args.protocol)):
        if hashes.get(key) != sha256_file(path):
            raise ValueError(f"frozen input mismatch: {key}")
    population, _ = validate_confirmation_manifest(args.manifest,
        min_sources=frozen["confirmation_contract"]["min_sources"])
    validate_exposure_record(args.exposure_record, args.manifest)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    validate_plan_rationale(plan, population.category.unique())
    # Mapping explicit external categories to existing classifiers is part of the seal.
    if set(plan["checkpoints"]) != set(population.category):
        raise ValueError("checkpoint map must cover exactly the external categories")
    if not plan.get("severities") or any(type(s) is not int or not 0 <= s <= 5 for s in plan["severities"]):
        raise ValueError("plan requires explicit valid severities")
    if len(set(plan["severities"])) != len(plan["severities"]):
        raise ValueError("duplicate severities")
    if not plan.get("fixed_action_keys") or not plan.get("cascade_action_keys"):
        raise ValueError("plan requires fixed and cascade baselines")
    for name in ("fixed_action_keys", "cascade_action_keys"):
        if len(set(plan[name])) != len(plan[name]):
            raise ValueError("baseline plans cannot repeat actions")
    if plan["cascade_action_keys"][0] != "stop" or not 0 <= plan.get("cascade_confidence", -1) <= 1:
        raise ValueError("cascade must start with stop and have a frozen confidence threshold")
    checkpoint_hashes = {}
    for category, seeds in plan["checkpoints"].items():
        if not seeds:
            raise ValueError("empty checkpoint mapping")
        if len({int(s) for s in seeds}) != len(seeds):
            raise ValueError("duplicate normalized checkpoint seeds")
        for seed, path in seeds.items():
            int(seed)
            checkpoint_hashes[f"{category}/{seed}"] = sha256_file(Path(path))
    files = {name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
             for name, path in (("config", args.config), ("protocol", args.protocol),
                 ("frozen_protocol", args.frozen_protocol), ("manifest", args.manifest),
                 ("exposure", args.exposure_record), ("model", args.model),
                 ("summary", args.summary), ("labels", args.labels), ("plan", args.plan))}
    immutable_json(args.seal, {"schema_version": 1, "files": files, "plan": plan,
        "checkpoint_hashes": checkpoint_hashes, "source_hashes": sorted(population.source_sha256),
        "scope": "initial_inspection_only", "publication_claim_authorized": False})


def load_seal(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("unsupported confirmation seal")
    for name, value in data["files"].items():
        if sha256_file(Path(value["path"])) != value["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    for category, seeds in data["plan"]["checkpoints"].items():
        for seed, checkpoint in seeds.items():
            if sha256_file(Path(checkpoint)) != data["checkpoint_hashes"][f"{category}/{seed}"]:
                raise ValueError("sealed checkpoint changed")
    validate_confirmation_manifest(Path(data["files"]["manifest"]["path"]))
    return data


def reserve(args, data, stage):
    # Recheck even for legacy seals and direct generation/evaluation calls,
    # before reserving exposure or opening any confirmation labels/outcomes.
    files = data["files"]
    policy = load_voi_policy(*(Path(files[k]["path"]) for k in ("model", "summary", "frozen_protocol")))
    summary = json.loads(Path(files["summary"]["path"]).read_text(encoding="utf-8"))
    require_useful_calibration(policy.estimator, summary)
    return reserve_attempt(args.registry, sources=data["source_hashes"],
        model_hash=data["files"]["model"]["sha256"],
        protocol_hash=data["files"]["frozen_protocol"]["sha256"],
        seal_hash=sha256_file(args.seal), stage=stage)


def generate(args, data):
    reserve(args, data, "generation")  # Recorded before labels/outcomes are read.
    files, plan = data["files"], data["plan"]
    manifest_path = Path(files["manifest"]["path"])
    manifest, _ = validate_confirmation_manifest(manifest_path)
    labels = pd.read_csv(files["labels"]["path"], dtype={"confirmation_id": str})
    if labels.confirmation_id.duplicated().any() or set(labels.confirmation_id) != set(manifest.confirmation_id):
        raise ValueError("labels must cover exactly the sealed source IDs")
    if not labels.label.isin([0, 1]).all():
        raise ValueError("external labels must be binary")
    label_map = labels.set_index("confirmation_id").label
    config, env, _ = load_rl_config(Path(files["config"]["path"]))
    protocol = load_voi_protocol(Path(files["protocol"]["path"]))
    blocks = args.ledger.parent / (args.ledger.stem + "_blocks")
    blocks.mkdir(parents=True, exist_ok=True)
    completed = []
    for category, seeds in plan["checkpoints"].items():
        for seed, checkpoint_path in seeds.items():
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = BinaryClassifier(checkpoint["backbone"], pretrained=False)
            model.load_state_dict(checkpoint["state_dict"])
            runner = ClassifierRunner(model, device=config.device)
            for severity in plan["severities"]:
                if str(severity) not in checkpoint.get("calibration", {}):
                    raise ValueError("checkpoint lacks exact severity calibration")
                predictor = BatchedPredictor(runner, max_batch=config.batch_size,
                    calibration=Calibration.from_dict(checkpoint["calibration"][str(severity)]))
                for index, sample in manifest[manifest.category == category].iterrows():
                    # Hash-based file names avoid path traversal through category names.
                    key = f"{sample.source_sha256}_{int(seed)}_{severity}"
                    block, marker = blocks / f"{key}.csv", blocks / f"{key}.json"
                    if block.exists() and marker.exists():
                        meta = json.loads(marker.read_text())
                        if meta == {"seal": sha256_file(args.seal), "csv": sha256_file(block)}:
                            completed.append(pd.read_csv(block))
                            continue
                        raise ValueError("stale or modified confirmation block")
                    image_path = Path(sample.sample_path)
                    if not image_path.is_absolute():
                        image_path = manifest_path.parent / image_path
                    image = load_image(image_path)
                    if config.degrade_axis is not None and severity > 0:
                        image = degrade(image, config.degrade_axis, severity, int(seed) + index,
                            scale=resolution_scale(min(image.shape[:2]), env.base_resolution))
                    actions = pd.DataFrame(build_initial_ledger_rows(image,
                        int(label_map[sample.confirmation_id]), predictor, env, metadata={
                            "category": category, "split_seed": int(seed), "severity": severity,
                            "sample_index": index, "sample_path": str(image_path),
                            "sample_id": sample.source_sha256, "source_sha256": sample.source_sha256,
                            "confirmation_id": sample.confirmation_id, "protocol_split": "confirmation"}))
                    table = pd.concat([_inspection_rows(actions, profile=name,
                        budget=hardware.compute_budget, protocol=protocol)
                        for name, hardware in protocol.hardware_profiles.items()], ignore_index=True)
                    validate_outcomes(table)
                    atomic_write_csv(block, table)
                    atomic_write_json(marker, {"seal": sha256_file(args.seal), "csv": sha256_file(block)})
                    # Assemble fresh and resumed runs through the same CSV parser.
                    completed.append(pd.read_csv(block))
    result = pd.concat(completed, ignore_index=True)
    validate_outcomes(result)
    atomic_write_csv(args.ledger, result)
    atomic_write_json(args.ledger.with_suffix(".json"),
        {"seal": sha256_file(args.seal), "csv": sha256_file(args.ledger), "scope": data["scope"]})


def paired_comparison(table, estimator, plan, cost_weight):
    """All policies see the same states; cascade thresholds are sealed, never retuned."""
    validate_outcomes(table)
    chosen = choose_actions(table, estimator.predict(table), estimator.predict_harm(table), estimator.harm_threshold)
    selected_by_state = chosen.set_index(list(STATE_COLUMNS))
    records = []
    for keys, state in table.groupby(list(STATE_COLUMNS), sort=False):
        indexed = state.set_index("action_key")
        required = set(plan["fixed_action_keys"]) | set(plan["cascade_action_keys"])
        if required - set(indexed.index):
            raise ValueError("confirmation state lacks a frozen baseline action")
        match = selected_by_state.loc[keys]
        stop = indexed.loc["stop"]
        row = {**dict(zip(STATE_COLUMNS, keys)), "sample_id": stop.sample_id,
               "voi": float(match.expected_utility),
               "harm": float(match.harmful_probability), "stop": float(stop.expected_utility)}
        for action in plan["fixed_action_keys"]:
            candidate = indexed.loc[action]
            row[f"fixed:{action}"] = float(candidate.expected_utility if candidate.affordable else stop.expected_utility)
        spent, last = 0.0, stop
        for action in plan["cascade_action_keys"]:
            candidate = indexed.loc[action]
            if spent + candidate.incremental_cost > candidate.compute_budget * candidate.remaining_budget_fraction:
                break
            spent += float(candidate.incremental_cost)
            last = candidate
            if candidate.after_confidence >= plan["cascade_confidence"]:
                break
        row["cascade"] = float(last.expected_risk_reduction - cost_weight * spent)
        records.append(row)
    outcomes = pd.DataFrame(records)
    metric_columns = ["voi", "harm", "stop", "cascade"] + [f"fixed:{a}" for a in plan["fixed_action_keys"]]
    means = outcomes.groupby("sample_id")[metric_columns].mean().mean().to_dict()
    return outcomes, {**means, "gain_over_stop": means["voi"] - means["stop"],
        "gain_over_cascade": means["voi"] - means["cascade"], "sources": outcomes.sample_id.nunique(),
        "states": len(outcomes), "risk_unit": "source_image_mean"}


def evaluate(args, data):
    event = reserve(args, data, "evaluation")
    meta = json.loads(args.ledger.with_suffix(".json").read_text())
    if meta["seal"] != sha256_file(args.seal) or meta["csv"] != sha256_file(args.ledger):
        raise ValueError("confirmation ledger does not match sealed generation")
    files = data["files"]
    policy = load_voi_policy(*(Path(files[k]["path"]) for k in ("model", "summary", "frozen_protocol")))
    table = pd.read_csv(args.ledger)
    if set(table.source_sha256) != set(data["source_hashes"]):
        raise ValueError("confirmation population is incomplete or mismatched")
    if set(table.protocol_split) != {"confirmation"}:
        raise ValueError("non-confirmation rows in evaluation")
    protocol = load_voi_protocol(Path(files["protocol"]["path"]))
    manifest, _ = validate_confirmation_manifest(Path(files["manifest"]["path"]))
    expected = {(sample.source_sha256, int(seed), severity, profile)
                for sample in manifest.itertuples()
                for seed in data["plan"]["checkpoints"][sample.category]
                for severity in data["plan"]["severities"]
                for profile in protocol.hardware_profiles}
    actual = set(table[["source_sha256", "split_seed", "severity", "hardware_profile"]].itertuples(index=False, name=None))
    if actual != expected or not (table.sample_id == table.source_sha256).all():
        raise ValueError("confirmation states differ from sealed source/seed/severity/profile population")
    table = table[table.hardware_profile == protocol.gate_hardware_profile]
    outcomes, metrics = paired_comparison(table, policy.estimator, data["plan"], protocol.cost_weight)
    output = args.registry / f"result-{event['index']:06d}.json"
    atomic_write_csv(output.with_suffix(".csv"), outcomes)
    frozen = json.loads(Path(files["frozen_protocol"]["path"]).read_text(encoding="utf-8"))
    verdict = inspection_verdict(outcomes, protocol.go_no_go,
        min_sources=int(frozen["confirmation_contract"]["min_sources"]), context=event["context"])
    atomic_write_json(output, {"status": "V5_PAIRED_INSPECTION_EVALUATED", "metrics": metrics,
        "attempt": event, "scope": data["scope"], "ppo_authorized": verdict["ppo_authorized"],
        "deployment_authorized": verdict["deployment_authorized"],
        "publication_claim_authorized": verdict["publication_claim_authorized"],
        "remaining_gates": [c["name"] for c in verdict["research_checks"] + verdict["deployment_checks"] if not c["passed"]],
        "verdict": verdict, "outcomes_sha256": sha256_file(output.with_suffix(".csv")),
        "ledger_sha256": sha256_file(args.ledger)})
    print(f"Confirmation comparison: {output}; inspection {verdict['inspection_status']}; research {verdict['research_status']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["seal", "generate", "evaluate"])
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=Path("artifacts/voi_confirmation_attempts_v5"))
    parser.add_argument("--ledger", type=Path, default=Path("outputs/mvtec/confirmation_ledger_v5.csv"))
    for name in ("manifest", "exposure-record", "labels", "plan", "model", "summary", "frozen-protocol", "protocol", "config"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args(argv)
    if args.stage == "seal":
        for name in ("manifest", "exposure_record", "labels", "plan", "model", "summary", "frozen_protocol", "protocol", "config"):
            if getattr(args, name) is None:
                parser.error(f"seal requires --{name.replace('_', '-')}")
        seal(args)
    else:
        data = load_seal(args.seal)
        (generate if args.stage == "generate" else evaluate)(args, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
