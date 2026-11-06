"""Collect and certify a frozen VisA joint policy v2 on a fresh re-split population.

Spec: docs/superpowers/specs/2026-10-26-visa-joint-v2-design.md, certificate A.
Frozen v2 bundles hash-bind ``voi_joint_v2.py``, so these stages live here and
leave every frozen bundle loadable. Collection is one-shot: its lock binds the
fresh population to one policy before any outcome exists. Certification applies
the frozen certificate once; it never refits, searches thresholds or reselects.
"""

import argparse
from argparse import Namespace
from contextlib import nullcontext
import json
from pathlib import Path
import shutil

import pandas as pd

from activevision.artifacts import atomic_write_json, sha256_file
from activevision.decision.model import TARGET_COLUMN, TARGET_ONLY_COLUMNS
from activevision.experiments import visa_ensemble
from activevision.experiments import voi_joint_v2 as v2
from activevision.experiments.run_liveness import run_heartbeat
from activevision.experiments.visa_experiment import collect_calibration_locked
from activevision.experiments.visa_resplit import VARIANT, verify_resplit
from activevision.experiments.voi_active_harm import policy_metrics
from activevision.experiments.voi_joint_lifecycle import require_new, verified_ledger


LOCK = "joint_v2_lifecycle_lock.json"
# Any of these means the population already belongs to another lifecycle.
FOREIGN_LOCKS = ("calibration_lock.json", "joint_lifecycle_lock.json")
# An ensemble plan shares the re-split's fresh population. Its reservation sits in the
# re-split directory under the collector lock's name, so every other collector refuses.
RESERVATION = "calibration_lock.json"
BUNDLE_FILES = ("model.joblib", "contract.json", "selection.json", "audit.json")


def binding(frozen):
    """Load a frozen v2 policy and the identity its fresh collection must keep."""
    model, contract, audit = v2.load_frozen(frozen)
    plan_path = Path(contract["plan_path"])
    # Cheap check first: the v1 plan's calibration images are already exposed.
    variant = json.loads(plan_path.read_text()).get("experiment_variant")
    if variant not in (VARIANT, visa_ensemble.VARIANT):
        raise ValueError("fresh certification needs a re-split plan; v1 calibration is exposed")
    lock = {"model_sha256": audit["model_sha256"], "contract_sha256": audit["contract_sha256"],
        "selection_sha256": audit["selection_sha256"], "plan_sha256": contract["plan_sha256"],
        "implementation_hashes": contract["implementation_hashes"], "certificate": contract["certificate"],
        "n_plan": contract["n_plan"], "certifier_sha256": sha256_file(Path(__file__)), "plan_variant": variant}
    if variant == visa_ensemble.VARIANT:
        lock["ensemble_runner_sha256"] = sha256_file(Path(visa_ensemble.__file__))
    return model, contract, audit, plan_path, lock


def _population_root(plan_path, lock):
    """Directory owning the fresh population: the re-split plan's own directory."""
    if lock["plan_variant"] == visa_ensemble.VARIANT:
        return visa_ensemble.population_root(json.loads(plan_path.read_text()))
    return plan_path.parent


def _reservation(lock):
    return {**lock, "purpose": "fresh_population_reserved_for_ensemble_plan"}


def _exposed(directory):
    return (any((directory / name).exists() for name in FOREIGN_LOCKS)
            or bool(list(directory.glob("outcomes_calibration_*.csv"))))


def collect(frozen):
    _, contract, _, plan_path, lock = binding(frozen)
    root = _population_root(plan_path, lock)
    shared = root != plan_path.parent
    with run_heartbeat(plan_path.parent), (run_heartbeat(root) if shared else nullcontext()):
        verify = visa_ensemble.verify_ensemble if shared else verify_resplit
        plan = verify(plan_path)
        fresh = sum(len(splits["calibration"]) for splits in plan["categories"].values())
        if fresh < contract["n_plan"]:
            raise ValueError("fresh population is smaller than the pre-declared N_plan")
        lock_path = plan_path.parent / LOCK
        if lock_path.exists():
            if json.loads(lock_path.read_text()) != lock:
                raise ValueError("fresh population already belongs to another policy")
            if shared and json.loads((root / RESERVATION).read_text()) != _reservation(lock):
                raise ValueError("fresh population reserved by another plan")
        elif _exposed(plan_path.parent) or (shared and (_exposed(root) or (root / LOCK).exists())):
            raise ValueError("fresh population already exposed outside this lifecycle")
        else:
            if shared:
                atomic_write_json(root / RESERVATION, _reservation(lock))
            atomic_write_json(lock_path, lock)
        # The collector checks the model, groups and checkpoints, then writes its own policy lock.
        if shared:
            visa_ensemble.collect_fresh(plan_path, frozen / "model.joblib")
        else:
            collect_calibration_locked(Namespace(plan=plan_path, frozen_model=frozen / "model.joblib",
                                                 authorize_calibration=True))


def calibrate(frozen, output):
    require_new(output)
    model, contract, audit, plan_path, lock = binding(frozen)
    if json.loads((plan_path.parent / LOCK).read_text()) != lock:
        raise ValueError("fresh calibration lifecycle lock mismatch")
    collector = json.loads((plan_path.parent / "calibration_lock.json").read_text())
    if collector["model_sha256"] != audit["model_sha256"] or collector["plan_sha256"] != contract["plan_sha256"]:
        raise ValueError("collector policy lock mismatch")
    plan, rows, ledger = verified_ledger(plan_path, "calibration")
    if collector["checkpoints"] != {category: sha256_file(plan_path.parent / f"baseline_{category}_s0.pt")
                                    for category in plan["categories"]}:
        raise ValueError("classifier changed after calibration lock")
    root = _population_root(plan_path, lock)
    if root != plan_path.parent:
        if json.loads((root / RESERVATION).read_text()) != _reservation(lock):
            raise ValueError("fresh population reserved by another plan")
        if collector.get("ensemble_checkpoints") != visa_ensemble.member_hashes(plan_path.parent, plan):
            raise ValueError("classifier changed after calibration lock")
    if set(rows.sample_id) & model.harm_bound.training_groups:
        raise ValueError("calibration overlaps model training")
    if rows.sample_id.nunique() < contract["n_plan"]:
        raise ValueError("fresh population is smaller than the pre-declared N_plan")
    selected = model.select(rows)
    baseline = rows[rows.action_kind == "STOP"].groupby("sample_id")[TARGET_COLUMN].mean()
    certificate = v2.certify(v2.source_outcomes(selected, baseline), contract["design"])
    metrics = policy_metrics(selected, baseline)
    passed = certificate["passed"] and metrics["action_rate"] > 0
    output.mkdir(parents=True)
    # Byte-identical predictors: no fitting, threshold search or reselection.
    for name in BUNDLE_FILES:
        shutil.copyfile(frozen / name, output / name)
    verdict = {**metrics, "certificate": certificate, "status": "CALIBRATION_PASS" if passed else "CALIBRATION_NO_GO",
        "model_sha256": audit["model_sha256"], "calibration_sha256": sha256_file(ledger), "lifecycle_binding": lock,
        "policy_refitted": False, "confirmation_authorized": False, "ppo_authorized": False,
        "deployment_authorized": False}
    atomic_write_json(output / "verdict.json", verdict)
    selected.to_csv(output / "selected.csv", index=False)
    atomic_write_json(output / "release.json", {"verdict_sha256": sha256_file(output / "verdict.json"),
        "selected_sha256": sha256_file(output / "selected.csv")})
    return verdict


class CertifiedJointPolicyV2:
    """Offline adapter for a certified bundle; it is not deployment authorization."""

    def __init__(self, bundle):
        self.estimator, self.contract, self.audit = v2.load_frozen(bundle)
        self.verdict = json.loads((bundle / "verdict.json").read_text())
        release = json.loads((bundle / "release.json").read_text())
        if (release["verdict_sha256"] != sha256_file(bundle / "verdict.json")
                or release["selected_sha256"] != sha256_file(bundle / "selected.csv")
                or self.verdict.get("policy_refitted") is not False
                or self.verdict["model_sha256"] != self.audit["model_sha256"]):
            raise ValueError("calibration evidence mismatch")
        binding = self.verdict["lifecycle_binding"]
        if (binding["model_sha256"] != self.audit["model_sha256"]
                or binding["plan_sha256"] != self.contract["plan_sha256"]
                or binding["certificate"] != self.contract["certificate"]):
            raise ValueError("certified bundle mismatch")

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
        return {"status": "JOINT_POLICY_V2_DECISION", "action_key": row.action_key, "action_kind": row.action_kind,
            "fallback_to_stop": row.action_kind == "STOP", "model_sha256": self.audit["model_sha256"],
            "deployment_authorized": False, "ppo_authorized": False}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("collect")
    f.add_argument("--frozen", type=Path, required=True)
    f.add_argument("--authorize-calibration", action="store_true")
    f = sub.add_parser("calibrate")
    f.add_argument("--frozen", type=Path, required=True)
    f.add_argument("--output", type=Path, required=True)
    f = sub.add_parser("decide")
    f.add_argument("--bundle", type=Path, required=True)
    f.add_argument("--candidates", type=Path, required=True)
    args = p.parse_args(argv)
    if args.stage == "collect":
        if not args.authorize_calibration:
            p.error("collection requires --authorize-calibration")
        collect(args.frozen)
    elif args.stage == "calibrate":
        print(json.dumps(calibrate(args.frozen, args.output), indent=2), flush=True)
    else:
        print(json.dumps(CertifiedJointPolicyV2(args.bundle).decide(pd.read_csv(args.candidates)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
