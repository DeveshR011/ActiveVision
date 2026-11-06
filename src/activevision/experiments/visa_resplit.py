"""Re-split VisA so retrained classifiers leave a fresh certification population.

Spec: docs/superpowers/specs/2026-10-26-visa-joint-v2-design.md, option 2. The
exposed v1 calibration images become classifier training data only: never
validation, development or evidence. The plan keeps the v1 schema so the
hash-bound runner stays byte-identical; ``resplit`` records what differs. Fresh
sources were v1 classifier inputs, but no VOI ledger or outcome ever used them.
"""

import argparse
from argparse import Namespace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.experiments import visa_experiment
from activevision.experiments.visa_experiment import counts, verify_plan


VARIANT = "visa_supervised_v2_resplit"
FRESH_PER_CATEGORY = {0: 84, 1: 42}  # 12 categories: 1,512 sources at the development 2:1 ratio.


def _rank(row):
    return hashlib.sha256((VARIANT + ":" + row["source_sha256"]).encode()).hexdigest()


def resplit_category(splits):
    result = {"train": [], "val": [], "development": list(splits["development"]), "calibration": []}
    for label, fresh in FRESH_PER_CATEGORY.items():
        pool = sorted((r for name in ("train", "val") for r in splits[name] if r["label"] == label), key=_rank)
        exposed = [r for r in splits["calibration"] if r["label"] == label]
        rest = pool[fresh:]
        n_val = max(2, (len(rest) + len(exposed)) // 5)
        if len(rest) < n_val or not exposed:
            raise ValueError("insufficient sources to re-split this category")
        result["calibration"].extend(pool[:fresh])
        result["val"].extend(rest[:n_val])
        result["train"].extend(rest[n_val:] + exposed)
    return result


def prepare(parent_path, output):
    if output.exists():
        raise FileExistsError("use a new versioned experiment directory")
    parent = verify_plan(parent_path)
    if parent.get("experiment_variant"):
        raise ValueError("re-split must start from the original v1 plan")
    categories = {name: resplit_category(splits) for name, splits in parent["categories"].items()}
    plan = {**parent, "categories": categories, "experiment_variant": VARIANT,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "input_hashes": {**parent["input_hashes"], str(parent_path.resolve()): sha256_file(parent_path)},
        "resplit": {"parent_plan": str(parent_path.resolve()), "parent_plan_sha256": sha256_file(parent_path),
            "fresh_per_category": {str(k): v for k, v in FRESH_PER_CATEGORY.items()},
            "exposed_v1_calibration_use": "classifier_training_only_never_evidence",
            "exposed_v1_calibration_hashes": sorted(r["source_sha256"] for splits in parent["categories"].values()
                                                    for r in splits["calibration"])}}
    output.mkdir(parents=True)
    atomic_write_json(output / "plan.json", plan)
    verify_resplit(output / "plan.json")
    atomic_write_json(output / "status.json", {"status": "VISA_RESERVED_NOT_TRAINED",
        "plan_sha256": sha256_file(output / "plan.json"), "counts": counts(plan)})
    return counts(plan)


def verify_resplit(path):
    plan = verify_plan(path)
    resplit = plan.get("resplit")
    if plan.get("experiment_variant") != VARIANT or not resplit:
        raise ValueError("not a VisA re-split plan")
    parent_path = Path(resplit["parent_plan"])
    if sha256_file(parent_path) != resplit["parent_plan_sha256"]:
        raise ValueError("parent plan changed")
    parent = json.loads(parent_path.read_text())
    if plan["categories"] != {name: resplit_category(s) for name, s in parent["categories"].items()}:
        raise ValueError("plan does not match the deterministic re-split")
    exposed = {r["source_sha256"] for s in parent["categories"].values() for r in s["calibration"]}
    if exposed != set(resplit["exposed_v1_calibration_hashes"]):
        raise ValueError("exposed calibration record mismatch")
    earlier_outcomes = exposed | {r["source_sha256"] for s in parent["categories"].values() for r in s["development"]}
    for splits in plan["categories"].values():
        if ({r["source_sha256"] for name in ("val", "development", "calibration") for r in splits[name]} & exposed
                or {r["source_sha256"] for r in splits["calibration"]} & earlier_outcomes):
            raise ValueError("exposed sources must stay out of validation and evidence")
    return plan


def run(plan_path, authorize_training):
    if not authorize_training:
        raise ValueError("run requires --authorize-training")
    verify_resplit(plan_path)
    visa_experiment.run(Namespace(plan=plan_path, authorize_training=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--parent", type=Path, default=Path("outputs/visa_experiment_v1/plan.json"))
    p.add_argument("--output", type=Path, default=Path("outputs/visa_experiment_v2"))
    p = sub.add_parser("verify")
    p.add_argument("--plan", type=Path, default=Path("outputs/visa_experiment_v2/plan.json"))
    p = sub.add_parser("run")
    p.add_argument("--plan", type=Path, default=Path("outputs/visa_experiment_v2/plan.json"))
    p.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        print(json.dumps(prepare(args.parent, args.output), indent=2))
    elif args.stage == "verify":
        print(json.dumps(counts(verify_resplit(args.plan)), indent=2))
    else:
        run(args.plan, args.authorize_training)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
