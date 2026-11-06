"""VisA v5: a 252-source never-scored hold-out and a freshly trained ensemble.

Spec: docs/superpowers/specs/2026-11-07-visa-v5-holdout-design.md. ``prepare``
derives the plan from the v3 plan: every never-scored anomaly plus 13 never-scored
normals per category become the hold-out, which no v5 classifier or fit sees.
``run`` trains seeds 0-2 with the v3 member trainer, then generates development and
fitting outcomes with the v3 ensemble generator. The plan keeps the v1 schema, so
the lifecycle ledger checks apply unchanged.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd

from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
from activevision.experiments import visa_ensemble
from activevision.experiments.run_liveness import run_heartbeat
from activevision.experiments.visa_experiment import counts, verify_plan


VARIANT = "visa_supervised_v5_holdout"
HOLDOUT_NORMALS = 13
HOLDOUT_ANOMALIES = 8
MOVED_FRESH_ANOMALIES = 12
OUTCOME_SPLITS = ("development", "calibration")
DATASET_ID = "visa_20220922"


def _rank(row):
    return hashlib.sha256((VARIANT + ":" + row["source_sha256"]).encode()).hexdigest()


def lineage(parent):
    """The v3 plan, its re-split parent and the v1 plan, each with its path."""
    resplit_path = Path(parent["ensemble"]["parent_plan"])
    resplit = json.loads(resplit_path.read_text())
    v1_path = Path(resplit["resplit"]["parent_plan"])
    return {"v2": (resplit_path, resplit), "v1": (v1_path, json.loads(v1_path.read_text()))}


def scored_sources(parent):
    """Every source whose policy outcomes this project computed, plus the spent confirmation."""
    plans = lineage(parent)
    scored = {row["source_sha256"] for _, plan in plans.values() for splits in plan["categories"].values()
              for name in OUTCOME_SPLITS for row in splits[name]}
    return scored | set(plans["v1"][1]["reserved_confirmation_hashes"])


def split_category(splits, scored):
    """Hold out never-scored sources; move fresh anomalies into the classifier pool; re-rank val."""
    pool = splits["train"] + splits["val"]
    holdout = []
    for label, count in ((0, HOLDOUT_NORMALS), (1, HOLDOUT_ANOMALIES)):
        clean = sorted((r for r in pool if r["label"] == label and r["source_sha256"] not in scored), key=_rank)
        if len(clean) < count or (label == 1 and len(clean) != count):
            raise ValueError("unexpected never-scored supply; the design assumes every never-scored anomaly")
        holdout.extend(clean[:count])
    held = {r["source_sha256"] for r in holdout}
    moved = sorted((r for r in splits["calibration"] if r["label"] == 1), key=_rank)[:MOVED_FRESH_ANOMALIES]
    moved_hashes = {r["source_sha256"] for r in moved}
    if len(moved) != MOVED_FRESH_ANOMALIES:
        raise ValueError("too few fresh anomalies to move")
    result = {"train": [], "val": [], "development": list(splits["development"]),
              "calibration": [r for r in splits["calibration"] if r["source_sha256"] not in moved_hashes]}
    classifier = [r for r in pool if r["source_sha256"] not in held] + moved
    for label in (0, 1):
        ranked = sorted((r for r in classifier if r["label"] == label), key=_rank)
        n_val = max(2, len(ranked) // 5)
        result["val"].extend(ranked[:n_val])
        result["train"].extend(ranked[n_val:])
    return result, holdout


def _confirmation_id(path):
    parts = Path(path).parts
    return "visa:" + "/".join(parts[parts.index("images") + 1:])


def _roles(plans):
    """Every split each source held in each earlier plan."""
    roles = {}
    for version, plan in plans.items():
        for splits in plan["categories"].values():
            for name, rows in splits.items():
                for row in rows:
                    roles.setdefault(row["source_sha256"], []).append(f"{version}:{name}")
    return roles


def derive(parent):
    scored = scored_sources(parent)
    categories, holdout = {}, []
    for category, splits in parent["categories"].items():
        categories[category], held = split_category(splits, scored)
        holdout.extend({**row, "category": category} for row in held)
    return categories, holdout, scored


def prepare(parent_path, output):
    if output.exists():
        raise FileExistsError("use a new versioned experiment directory")
    parent = visa_ensemble.verify_ensemble(parent_path)
    categories, holdout, scored = derive(parent)
    output.mkdir(parents=True)
    held = output / "holdout"
    held.mkdir()
    manifest = pd.DataFrame({"confirmation_id": [_confirmation_id(r["path"]) for r in holdout],
        "dataset_id": DATASET_ID, "category": [r["category"] for r in holdout],
        "sample_path": [r["path"] for r in holdout], "source_sha256": [r["source_sha256"] for r in holdout]})
    atomic_write_csv(held / "manifest.csv", manifest)
    atomic_write_csv(held / "labels.csv", pd.DataFrame({"confirmation_id": manifest.confirmation_id,
                                                        "label": [r["label"] for r in holdout]}))
    earlier = lineage(parent)
    roles = _roles({"v1": earlier["v1"][1], "v2": earlier["v2"][1], "v3": parent})
    checked = {str(path): sha256_file(path) for path, _ in earlier.values()} | {
        str(parent_path.resolve()): sha256_file(parent_path)}
    atomic_write_json(held / "record.json", {"schema": "visa_v5_holdout_record_v1",
        "status": "COMPUTED_NEVER_SCORED_NOT_CUSTODIAN_ATTESTATION", "checked_plans": checked,
        "scored_sources": len(scored), "prior_policy_evaluations": 0,
        "sources": [{"source_sha256": r["source_sha256"], "category": r["category"], "label": r["label"],
                     "prior_classifier_roles": sorted(roles.get(r["source_sha256"], []))} for r in holdout]})
    inputs = {path: digest for path, digest in parent["input_hashes"].items() if path != parent["confirmation"]}
    plan = {key: value for key, value in parent.items() if key not in ("ensemble", "resplit")}
    plan.update({"categories": categories, "experiment_variant": VARIANT,
        "frozen_at": datetime.now(timezone.utc).isoformat(), "confirmation": str((held / "manifest.csv").resolve()),
        "reserved_confirmation_hashes": sorted(manifest.source_sha256),
        "input_hashes": {**inputs, str(parent_path.resolve()): sha256_file(parent_path),
                         **{str((held / n).resolve()): sha256_file(held / n) for n in ("manifest.csv", "labels.csv", "record.json")}},
        "v5": {"parent_plan": str(parent_path.resolve()), "parent_plan_sha256": sha256_file(parent_path),
               "holdout_per_category": {"0": HOLDOUT_NORMALS, "1": HOLDOUT_ANOMALIES},
               "moved_fresh_anomalies": MOVED_FRESH_ANOMALIES, "labels": str((held / "labels.csv").resolve()),
               "record": str((held / "record.json").resolve()), "seeds": list(visa_ensemble.SEEDS),
               "combination": visa_ensemble.COMBINATION}})
    atomic_write_json(output / "plan.json", plan)
    verify_v5(output / "plan.json")
    atomic_write_json(output / "status.json", {"status": "VISA_RESERVED_NOT_TRAINED",
        "plan_sha256": sha256_file(output / "plan.json"), "counts": counts(plan), "holdout": len(manifest)})
    return {**counts(plan), "holdout": len(manifest)}


def verify_v5(path):
    plan = verify_plan(path)
    v5 = plan.get("v5")
    if plan.get("experiment_variant") != VARIANT or not v5:
        raise ValueError("not a VisA v5 plan")
    parent_path = Path(v5["parent_plan"])
    if sha256_file(parent_path) != v5["parent_plan_sha256"]:
        raise ValueError("parent plan changed")
    categories, holdout, scored = derive(json.loads(parent_path.read_text()))
    if plan["categories"] != categories:
        raise ValueError("plan does not match the deterministic v5 split")
    if set(plan["reserved_confirmation_hashes"]) != {r["source_sha256"] for r in holdout} or set(
            plan["reserved_confirmation_hashes"]) & scored:
        raise ValueError("hold-out must be exactly the never-scored selection")
    labels = pd.read_csv(v5["labels"]).set_index("confirmation_id").label.to_dict()
    if labels != {_confirmation_id(r["path"]): r["label"] for r in holdout}:
        raise ValueError("hold-out labels mismatch")
    return plan


def train_members(plan_path, plan, config):
    """Train every missing member; a checkpoint without its receipt is retrained."""
    plan_hash = sha256_file(plan_path)
    for category in plan["categories"]:
        for seed in visa_ensemble.SEEDS:
            checkpoint = visa_ensemble.member_path(plan_path.parent, category, seed)
            if checkpoint.exists() and checkpoint.with_suffix(".json").exists():
                continue
            visa_ensemble._train_member(plan_path.parent, plan, category, seed, plan_hash, config)
        visa_ensemble.category_member_hashes(plan_path.parent, category, plan_hash)


def run(plan_path, authorize_training):
    if not authorize_training:
        raise ValueError("run requires --authorize-training")
    import torch
    from activevision.artifacts import experiment_provenance
    from activevision.rl.config import load_rl_config

    with run_heartbeat(plan_path.parent):
        plan = verify_v5(plan_path)
        contract_path = plan_path.parent / "runner_contract.json"
        contract = {"plan_sha256": sha256_file(plan_path), "runner_sha256": sha256_file(Path(__file__)),
                    "member_runner_sha256": sha256_file(Path(visa_ensemble.__file__))}
        if contract_path.exists():
            if json.loads(contract_path.read_text()) != contract:
                raise ValueError("runner or plan changed; use a new versioned experiment")
        else:
            atomic_write_json(contract_path, contract)
            atomic_write_json(plan_path.parent / "training_provenance.json",
                experiment_provenance(Path(plan["config"]), manifest_path=plan_path, experiment=VARIANT))
        config, _, _ = load_rl_config(Path(plan["config"]))
        if config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("configured CUDA unavailable; refusing silent long CPU training")
        train_members(plan_path, plan, config)
        for split in OUTCOME_SPLITS:
            visa_ensemble._generate(plan_path, plan, [split], allow_training=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--parent", type=Path, default=Path("outputs/visa_experiment_v3/plan.json"))
    p.add_argument("--output", type=Path, default=Path("outputs/visa_experiment_v5"))
    p = sub.add_parser("verify")
    p.add_argument("--plan", type=Path, default=Path("outputs/visa_experiment_v5/plan.json"))
    p = sub.add_parser("run")
    p.add_argument("--plan", type=Path, default=Path("outputs/visa_experiment_v5/plan.json"))
    p.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        print(json.dumps(prepare(args.parent, args.output), indent=2))
    elif args.stage == "verify":
        print(json.dumps(counts(verify_v5(args.plan)), indent=2))
    else:
        run(args.plan, args.authorize_training)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
