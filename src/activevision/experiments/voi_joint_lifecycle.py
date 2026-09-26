"""Fit/freeze, collect, certify, and use a single development-selected VisA policy.

Fresh calibration certifies a fixed decision rule; it never selects new thresholds
or refits either prediction head. Models are trusted local joblib artifacts.
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
from importlib.metadata import version

import joblib
import pandas as pd

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.joint_policy import FrozenJointPolicy
from activevision.decision.model import TARGET_COLUMN, TARGET_ONLY_COLUMNS
from activevision.decision.ranking import RankerConfig
from activevision.decision.readiness_v5 import validate_outcomes
from activevision.decision.splits import sample_id
from activevision.experiments.voi_active_harm import screen, policy_metrics
from activevision.experiments.visa_experiment import verify_plan


CALIBRATION_RULE = {"method": "fixed_policy_source_hoeffding_joint_risk_and_action_rate",
    "delta": .05, "max_policy_harm": .1, "max_active_harm": .1, "min_gain": .01,
    "no_refit": True, "no_threshold_search": True}


def implementation_hashes():
    from activevision.decision import joint_policy, ranking, ranking_safety, readiness_v5, model
    from activevision.experiments import voi_active_harm, visa_experiment, expand_calibration
    return {Path(module.__file__).name: sha256_file(Path(module.__file__))
            for module in (joint_policy, ranking, ranking_safety, readiness_v5, model,
                           voi_active_harm, visa_experiment, expand_calibration)} | {
                "lifecycle": sha256_file(Path(__file__))}


def require_new(path):
    if path.exists():
        raise FileExistsError("use a new versioned output directory")


def expected_groups(plan, split):
    return {sample_id(category, row["path"]): row["source_sha256"]
            for category, splits in plan["categories"].items() for row in splits[split]}


def verified_ledger(plan_path, split):
    plan = verify_plan(plan_path)
    expected = expected_groups(plan, split)
    path = plan_path.parent / f"{split}_ledger.csv"
    table = pd.read_csv(path, low_memory=False)
    validate_outcomes(table)
    if set(table.protocol_split) != {split} or set(table.sample_id) != set(expected):
        raise ValueError("ledger does not cover exactly the reserved source population")
    if not (table.source_sha256 == table.sample_id.map(expected)).all():
        raise ValueError("ledger source identity mismatch")
    # Bind the combined ledger to the complete independently receipted blocks.
    blocks = []
    from activevision.config import load_config
    config = load_config(Path(plan["config"]))
    for category in plan["categories"]:
        checkpoint = plan_path.parent / f"baseline_{category}_s0.pt"
        receipt = json.loads(checkpoint.with_suffix(".json").read_text())
        if receipt["checkpoint_sha256"] != sha256_file(checkpoint) or receipt["plan_sha256"] != sha256_file(plan_path):
            raise ValueError("classifier receipt mismatch")
        for severity in config.severities:
            block = plan_path.parent / f"outcomes_{split}_{category}_sev{severity}.csv"
            marker = json.loads(block.with_suffix(".json").read_text())
            if (marker["csv_sha256"] != sha256_file(block) or marker["plan_sha256"] != sha256_file(plan_path)
                    or marker["checkpoint_sha256"] != sha256_file(checkpoint)):
                raise ValueError("outcome receipt mismatch")
            blocks.append(pd.read_csv(block, low_memory=False))
    pd.testing.assert_frame_equal(table, pd.concat(blocks, ignore_index=True), check_dtype=False)
    from activevision.decision.protocol import load_voi_protocol
    profile = load_voi_protocol(Path(plan["protocol"])).gate_hardware_profile
    return plan, table[table.hardware_profile == profile].copy(), path


def freeze(plan_path, output):
    require_new(output)
    plan, development, ledger = verified_ledger(plan_path, "development")
    design = json.loads(Path("configs/voi_active_harm_v1.json").read_text())
    if (design["minimum_gain"] != .01 or design["max_active_source_weighted_harm"] != .1
            or design["max_policy_source_mean_harm"] != .1
            or design["calibration_outcomes_permitted"] or design["confirmation_permitted"]):
        raise ValueError("development gates must retain their frozen targets")
    config = RankerConfig(31, 1.)
    output.mkdir(parents=True)
    contract = {"schema": "visa_joint_v1", "plan_path": str(plan_path.resolve()),
        "plan_sha256": sha256_file(plan_path), "development_sha256": sha256_file(ledger),
        "design": design, "ranker": asdict(config), "calibration_rule": CALIBRATION_RULE,
        "training_groups": sorted(development.sample_id.unique()),
        "hardware_profiles": sorted(development.hardware_profile.unique()),
        "scikit_learn_version": version("scikit-learn"),
        "implementation_hashes": implementation_hashes(), "confirmation_authorized": False}
    atomic_write_json(output / "contract.json", contract)
    selection = screen(development, config, design)
    atomic_write_json(output / "selection.json", selection)
    if selection["chosen"] is None:
        atomic_write_json(output / "audit.json", {"status": "DEVELOPMENT_NO_GO", "model_exported": False})
        return "DEVELOPMENT_NO_GO"
    chosen = selection["chosen"]
    estimator = FrozenJointPolicy(config, chosen["margin"], chosen["harm_cap"]).fit(development)
    joblib.dump(estimator, output / "model.joblib")
    atomic_write_json(output / "audit.json", {"status": "DEVELOPMENT_POLICY_FROZEN",
        "model_sha256": sha256_file(output / "model.joblib"), "contract_sha256": sha256_file(output / "contract.json"),
        "selection_sha256": sha256_file(output / "selection.json"), "calibration_outcomes_used": 0,
        "confirmation_rows_used": 0, "deployment_authorized": False})
    return "DEVELOPMENT_POLICY_FROZEN"


def load_frozen(directory):
    audit = json.loads((directory / "audit.json").read_text())
    if audit.get("status") != "DEVELOPMENT_POLICY_FROZEN":
        raise ValueError("development policy did not pass selection")
    for name in ("model", "contract", "selection"):
        suffix = ".joblib" if name == "model" else ".json"
        if sha256_file(directory / (name + suffix)) != audit[name + "_sha256"]:
            raise ValueError("frozen bundle hash mismatch")
    contract = json.loads((directory / "contract.json").read_text())
    if (contract["calibration_rule"] != CALIBRATION_RULE
            or contract["scikit_learn_version"] != version("scikit-learn")
            or contract["implementation_hashes"] != implementation_hashes()):
        raise ValueError("frozen rule/implementation mismatch")
    model = joblib.load(directory / "model.joblib")
    chosen = json.loads((directory / "selection.json").read_text())["chosen"]
    if (not isinstance(model, FrozenJointPolicy) or chosen is None or not chosen["eligible"]
            or model.margin != chosen["margin"] or model.harm_cap != chosen["harm_cap"]
            or model.utility_model is None or model.harm_bound is None
            or asdict(model.config) != contract["ranker"]
            or model.harm_bound.training_groups != frozenset(contract["training_groups"])
            or model.harm_threshold is not None or model.harm_bound.correction is not None):
        raise ValueError("frozen decision rule mismatch")
    return model, contract, audit


def collection_binding(frozen):
    model, contract, audit = load_frozen(frozen)
    plan_path = Path(contract["plan_path"])
    if sha256_file(plan_path) != contract["plan_sha256"]:
        raise ValueError("plan changed since policy freeze")
    return plan_path, {"model_sha256": audit["model_sha256"], "contract_sha256": audit["contract_sha256"],
        "selection_sha256": audit["selection_sha256"], "plan_sha256": contract["plan_sha256"],
        "implementation_hashes": contract["implementation_hashes"], "calibration_rule": CALIBRATION_RULE}


def collect(frozen):
    from activevision.experiments.run_liveness import run_heartbeat
    plan_path, binding = collection_binding(frozen)
    lock_path = plan_path.parent / "joint_lifecycle_lock.json"
    # Hold the same OS lock through lock creation and collection (no nested lock).
    with run_heartbeat(plan_path.parent):
        if lock_path.exists():
            if json.loads(lock_path.read_text()) != binding:
                raise ValueError("fresh calibration already belongs to another rule")
        else:
            if (plan_path.parent / "calibration_lock.json").exists() or list(plan_path.parent.glob("outcomes_calibration_*.csv")):
                raise ValueError("calibration already exposed outside this lifecycle")
            atomic_write_json(lock_path, binding)
        # Legacy collector performs model/group/checkpoint checks and policy lock.
        from activevision.experiments.visa_experiment import collect_calibration_locked
        args = argparse.Namespace(plan=plan_path, frozen_model=frozen / "model.joblib", authorize_calibration=True)
        collect_calibration_locked(args)


def certify_metrics(selected, baseline):
    if selected.empty or set(selected.sample_id) != set(baseline.index):
        raise ValueError("certification requires paired STOP outcomes for every source")
    for column in (TARGET_COLUMN, "harmful_probability"):
        if not selected[column].map(math.isfinite).all():
            raise ValueError("non-finite certification outcomes")
    if not selected.harmful_probability.between(0, 1).all() or not baseline.map(math.isfinite).all():
        raise ValueError("invalid certification targets")
    metrics = policy_metrics(selected, baseline)
    n = selected.sample_id.nunique()
    radius = math.sqrt(math.log(2 / CALIBRATION_RULE["delta"]) / (2 * n))
    harm_upper = min(1., metrics["policy_source_mean_harm"] + radius)
    action_lower = max(0., metrics["action_rate"] - radius)
    active_upper = min(1., harm_upper / action_lower) if action_lower > 0 else 1.
    passed = (metrics["gain"] >= .01 and metrics["action_rate"] > 0
              and harm_upper <= .1 and active_upper <= .1)
    return {**metrics, "source_count": int(n), "harm_upper_bound": harm_upper,
        "action_rate_lower_bound": action_lower, "active_harm_upper_bound": active_upper,
        "status": "CALIBRATION_PASS" if passed else "CALIBRATION_NO_GO",
        "confidence_delta": .05, "confirmation_authorized": False, "ppo_authorized": False,
        "deployment_authorized": False}


def calibrate(frozen, output):
    require_new(output)
    model, contract, audit = load_frozen(frozen)
    plan_path, binding = collection_binding(frozen)
    if json.loads((plan_path.parent / "joint_lifecycle_lock.json").read_text()) != binding:
        raise ValueError("fresh calibration lifecycle lock mismatch")
    legacy_lock = json.loads((plan_path.parent / "calibration_lock.json").read_text())
    if legacy_lock["model_sha256"] != audit["model_sha256"] or legacy_lock["plan_sha256"] != contract["plan_sha256"]:
        raise ValueError("collector policy lock mismatch")
    plan, rows, ledger = verified_ledger(plan_path, "calibration")
    if legacy_lock["checkpoints"] != {
            category: sha256_file(plan_path.parent / f"baseline_{category}_s0.pt")
            for category in plan["categories"]}:
        raise ValueError("classifier changed after calibration lock")
    if set(rows.sample_id) & model.harm_bound.training_groups:
        raise ValueError("calibration overlaps model training")
    selected = model.select(rows)
    baseline = rows[rows.action_kind == "STOP"].groupby("sample_id")[TARGET_COLUMN].mean()
    verdict = certify_metrics(selected, baseline)
    output.mkdir(parents=True)
    # Byte-identical predictors: no fitting, conformal update, or threshold search.
    for name in ("model.joblib", "contract.json", "selection.json", "audit.json"):
        shutil.copyfile(frozen / name, output / name)
    verdict.update(model_sha256=audit["model_sha256"], calibration_sha256=sha256_file(ledger),
        lifecycle_binding=binding, policy_refitted=False)
    atomic_write_json(output / "verdict.json", verdict)
    selected.to_csv(output / "selected.csv", index=False)
    atomic_write_json(output / "release.json", {
        "verdict_sha256": sha256_file(output / "verdict.json"),
        "selected_sha256": sha256_file(output / "selected.csv")})
    return verdict


class LoadedJointPolicy:
    def __init__(self, bundle):
        self.estimator, self.contract, self.audit = load_frozen(bundle)
        self.verdict = json.loads((bundle / "verdict.json").read_text())
        release = json.loads((bundle / "release.json").read_text())
        if (release["verdict_sha256"] != sha256_file(bundle / "verdict.json")
                or release["selected_sha256"] != sha256_file(bundle / "selected.csv")
                or self.verdict.get("policy_refitted") is not False):
            raise ValueError("calibration evidence mismatch")
        if (self.verdict["model_sha256"] != self.audit["model_sha256"]
                or self.verdict["lifecycle_binding"] != {
                    "model_sha256": self.audit["model_sha256"],
                    "contract_sha256": self.audit["contract_sha256"],
                    "selection_sha256": self.audit["selection_sha256"],
                    "plan_sha256": self.contract["plan_sha256"],
                    "implementation_hashes": self.contract["implementation_hashes"],
                    "calibration_rule": CALIBRATION_RULE}):
            raise ValueError("calibrated bundle mismatch")

    def decide(self, candidates):
        if set(candidates) & TARGET_ONLY_COLUMNS:
            raise ValueError("target-only fields at inference")
        if self.verdict["status"] != "CALIBRATION_PASS":
            raise ValueError("policy failed fresh calibration; inference blocked")
        if set(candidates.hardware_profile) != set(self.contract["hardware_profiles"]):
            raise ValueError("hardware profile outside calibrated policy scope")
        selected = self.estimator.select(candidates)
        if len(selected) != 1:
            raise ValueError("live inference requires exactly one state")
        row = selected.iloc[0]
        return {"status": "JOINT_POLICY_DECISION", "action_key": row.action_key, "action_kind": row.action_kind,
            "fallback_to_stop": row.action_kind == "STOP", "margin": self.estimator.margin,
            "harm_cap": self.estimator.harm_cap, "model_sha256": self.audit["model_sha256"],
            "deployment_authorized": False, "ppo_authorized": False}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("fit-freeze")
    f.add_argument("--plan", type=Path, required=True)
    f.add_argument("--output", type=Path, required=True)
    f.add_argument("--authorize-training", action="store_true")
    for stage in ("collect", "calibrate"):
        f = sub.add_parser(stage)
        f.add_argument("--frozen", type=Path, required=True)
        if stage == "collect":
            f.add_argument("--authorize-calibration", action="store_true")
        else:
            f.add_argument("--output", type=Path, required=True)
    f = sub.add_parser("decide")
    f.add_argument("--bundle", type=Path, required=True)
    f.add_argument("--candidates", type=Path, required=True)
    args = p.parse_args(argv)
    if args.stage == "fit-freeze":
        if not args.authorize_training:
            p.error("fitting requires --authorize-training")
        print(freeze(args.plan, args.output), flush=True)
    elif args.stage == "collect":
        if not args.authorize_calibration:
            p.error("collection requires --authorize-calibration")
        collect(args.frozen)
    elif args.stage == "calibrate":
        print(json.dumps(calibrate(args.frozen, args.output), indent=2), flush=True)
    else:
        print(json.dumps(LoadedJointPolicy(args.bundle).decide(pd.read_csv(args.candidates)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
