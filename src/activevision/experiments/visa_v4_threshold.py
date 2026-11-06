"""VisA v4: one re-check confidence threshold per category and severity.

Spec: docs/superpowers/specs/2026-11-06-visa-v4-threshold-policy-design.md.
``fit`` reads only the v3 development and former fresh ledgers. ``seal`` binds the
rule, ensemble, population and the v3 baselines before any confirmation outcome
exists. ``confirm`` reserves exposure, then reuses the v3 generator, paired
comparison and v5 verdict once. No fresh population remains, so v4 has no risk
certificate; a pass is a measured comparison. It never authorizes PPO or deployment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
from activevision.decision.confirmation import validate_confirmation_manifest, validate_exposure_record
from activevision.decision.confirmation_attempts import reserve_attempt
from activevision.decision.model import STATE_COLUMNS
from activevision.decision.protocol import load_voi_protocol
from activevision.decision.verdict_v5 import inspection_verdict
from activevision.experiments import visa_ensemble
from activevision.experiments import visa_joint_confirmation as v3
from activevision.experiments.run_liveness import run_heartbeat
from activevision.experiments.voi_joint_lifecycle import require_new, verified_ledger


THRESHOLDS = v3.CASCADE_THRESHOLDS
ACTION = "resolution:128"
FIT_SPLITS = ("development", "calibration")
RULE_SCHEMA = "visa_v4_threshold_rule_v1"
SEAL_SCHEMA = "visa_v4_threshold_confirmation_seal_v1"
MIN_SOURCES = v3.MIN_SOURCES
REGISTRY = v3.REGISTRY


def _group(category, severity):
    return f"{category}/{int(severity)}"


def _decision_rows(table):
    """The STOP and re-check rows of every state, aligned on the state key."""
    keyed = table.set_index([*STATE_COLUMNS, "action_key"])
    if keyed.index.duplicated().any():
        raise ValueError("duplicate state action")
    stop = keyed.xs("stop", level="action_key")
    check = keyed.xs(ACTION, level="action_key").reindex(stop.index)
    if check.expected_utility.isna().any():
        raise ValueError(f"every state needs {ACTION}")
    if not check.affordable.astype(bool).all():
        raise ValueError(f"the rule assumes {ACTION} is always affordable")
    return stop, check


def fit_thresholds(rows):
    """Per group, the threshold with the highest mean decision value; ties take the lower one."""
    stop, check = _decision_rows(rows)
    groups = pd.Series([_group(c, s) for c, s in zip(stop.index.get_level_values("category"),
                                                     stop.index.get_level_values("severity"))], index=stop.index)
    thresholds = {}
    for group, index in groups.groupby(groups).groups.items():
        confidence = stop.loc[index, "before_confidence"].to_numpy(float)
        rest, act = stop.loc[index, "expected_utility"].to_numpy(float), check.loc[index, "expected_utility"].to_numpy(float)
        thresholds[group] = max(THRESHOLDS, key=lambda t: (np.where(confidence < t, act, rest).mean(), -t))
    return dict(sorted(thresholds.items()))


class ThresholdPolicy:
    """Re-check at ``resolution:128`` when STOP confidence is below the state's group threshold."""

    def __init__(self, thresholds):
        if not thresholds or any(t not in THRESHOLDS for t in thresholds.values()):
            raise ValueError("thresholds must come from the pre-registered grid")
        self.thresholds = dict(thresholds)

    def select(self, table):
        stop, _ = _decision_rows(table)
        groups = [_group(c, s) for c, s in zip(stop.index.get_level_values("category"),
                                               stop.index.get_level_values("severity"))]
        if set(groups) - set(self.thresholds):
            raise ValueError("state outside the fitted categories and severities")
        limit = np.array([self.thresholds[g] for g in groups])
        chosen = pd.Series(np.where(stop.before_confidence.to_numpy(float) < limit, ACTION, "stop"),
                           index=stop.index, name="_chosen")
        merged = table.join(chosen, on=list(STATE_COLUMNS))
        return merged[merged.action_key == merged._chosen].drop(columns="_chosen").reset_index(drop=True)


def _plan(plan_path):
    plan = visa_ensemble.verify_ensemble(plan_path)
    return plan, {split: verified_ledger(plan_path, split) for split in FIT_SPLITS}


def fit(plan_path, baselines_path, output):
    require_new(output)
    plan, ledgers = _plan(plan_path)
    rows = pd.concat([ledgers[split][1] for split in FIT_SPLITS], ignore_index=True)
    thresholds = fit_thresholds(rows)
    baselines = json.loads(baselines_path.read_text())
    protocol = load_voi_protocol(Path(plan["protocol"]))
    # Report only: in-sample scores on the fitting rows, not evidence.
    _, in_sample = v3.paired_comparison(rows, ThresholdPolicy(thresholds).select(rows), baselines, protocol.cost_weight)
    output.mkdir(parents=True)
    rule = {"schema": RULE_SCHEMA, "action": ACTION, "thresholds": thresholds, "grid": list(THRESHOLDS),
        "plan_path": str(plan_path.resolve()), "plan_sha256": sha256_file(plan_path),
        "fitting_ledgers": {split: sha256_file(ledgers[split][2]) for split in FIT_SPLITS},
        "fitting_sources": int(rows.sample_id.nunique()), "fitter_sha256": sha256_file(Path(__file__)),
        "report_only_in_sample": in_sample, "confirmation_rows_used": 0, "risk_certificate": None,
        "ppo_authorized": False, "deployment_authorized": False}
    atomic_write_json(output / "rule.json", rule)
    return rule


def load_rule(directory):
    rule = json.loads((directory / "rule.json").read_text())
    if rule.get("schema") != RULE_SCHEMA or rule["action"] != ACTION or rule["grid"] != list(THRESHOLDS):
        raise ValueError("not a v4 threshold rule")
    return rule, ThresholdPolicy(rule["thresholds"])


def _implementation():
    return {"v4": sha256_file(Path(__file__)), "v3_confirmation": sha256_file(Path(v3.__file__))}


def seal(rule_dir, baselines_path, exposure, labels, output):
    """Bind everything the confirmation uses; read neither labels nor outcomes."""
    rule, policy = load_rule(rule_dir)
    plan_path = Path(rule["plan_path"])
    if sha256_file(plan_path) != rule["plan_sha256"]:
        raise ValueError("plan changed after the rule was fitted")
    plan, ledgers = _plan(plan_path)
    if {split: sha256_file(ledgers[split][2]) for split in FIT_SPLITS} != rule["fitting_ledgers"]:
        raise ValueError("fitting ledgers changed after the rule was fitted")
    baselines = json.loads(baselines_path.read_text())
    if set(policy.thresholds) != {_group(c, s) for c in plan["categories"] for s in baselines["severities"]}:
        raise ValueError("rule must cover every category and severity")
    manifest = Path(plan["confirmation"])
    population, _ = validate_confirmation_manifest(manifest, min_sources=MIN_SOURCES)
    if len(population) != MIN_SOURCES or set(population.category) != set(plan["categories"]):
        raise ValueError("expected the 120 reserved sources across the plan's categories")
    if set(population.source_sha256) != set(plan["reserved_confirmation_hashes"]):
        raise ValueError("confirmation reservation mismatch")
    validate_exposure_record(exposure, manifest)
    if (baselines.get("schema") != v3.BASELINE_SCHEMA or baselines["plan_sha256"] != rule["plan_sha256"]
            or baselines["development_ledger_sha256"] != rule["fitting_ledgers"]["development"]
            or baselines.get("uses_confirmation_outcomes_for_selection") is not False):
        raise ValueError("baselines must be the v3 development-tuned baselines for this plan")
    directory = plan_path.parent
    members = visa_ensemble.member_hashes(directory, plan)
    files = {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name, path in (
        ("rule", rule_dir / "rule.json"), ("plan", plan_path), ("manifest", manifest), ("exposure", exposure),
        ("labels", labels), ("baselines", baselines_path), ("config", Path(plan["config"])),
        ("protocol", Path(plan["protocol"])))}
    payload = {"schema": SEAL_SCHEMA, "files": files, "ensemble_checkpoints": members,
        "ensemble_rules": v3._rule_hashes(directory, plan, members),
        "baselines": {k: baselines[k] for k in ("fixed_action_keys", "best_fixed_action_key", "cascade_action_keys",
                                                 "cascade_confidence", "severities", "cost_weight")},
        "source_hashes": sorted(population.source_sha256), "min_sources": MIN_SOURCES,
        "implementation_sha256": _implementation(), "risk_certificate": None,
        "scope": "held_out_visa_not_unseen_dataset_transfer", "confirmation_evaluated": False,
        "publication_claim_authorized": False}
    v3.immutable_json(output, payload)
    return payload


def load_seal(path):
    data = json.loads(path.read_text())
    if data.get("schema") != SEAL_SCHEMA:
        raise ValueError("unsupported confirmation seal")
    for name, value in data["files"].items():
        if sha256_file(Path(value["path"])) != value["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    if data["implementation_sha256"] != _implementation():
        raise ValueError("confirmation runner changed after sealing")
    plan_path = Path(data["files"]["plan"]["path"])
    plan = visa_ensemble.verify_ensemble(plan_path)
    members = visa_ensemble.member_hashes(plan_path.parent, plan)
    if members != data["ensemble_checkpoints"] or v3._rule_hashes(plan_path.parent, plan, members) != data["ensemble_rules"]:
        raise ValueError("sealed ensemble changed")
    population, _ = validate_confirmation_manifest(Path(data["files"]["manifest"]["path"]), min_sources=MIN_SOURCES)
    if sorted(population.source_sha256) != data["source_hashes"]:
        raise ValueError("sealed population changed")
    return data, plan_path, plan, population


def confirm(seal_path, output, registry=REGISTRY):
    """The one sealed v4 confirmation: reserve, generate, select once, compare, verdict."""
    if (output / "result.json").exists():
        raise FileExistsError("confirmation already evaluated; there is no second confirmation")
    output.mkdir(parents=True, exist_ok=True)
    with run_heartbeat(output):
        data, plan_path, plan, population = load_seal(seal_path)
        _, policy = load_rule(Path(data["files"]["rule"]["path"]).parent)
        seal_hash = sha256_file(seal_path)
        attempt = {"sources": data["source_hashes"], "model_hash": data["files"]["rule"]["sha256"],
                   "protocol_hash": data["files"]["protocol"]["sha256"], "seal_hash": seal_hash}
        reserve_attempt(registry, **attempt, stage="generation")  # Before labels or outcomes are read.
        table, protocol = v3._generate(data, plan_path, plan, population, output, seal_hash)
        ledger = output / "confirmation_ledger.csv"
        atomic_write_csv(ledger, table)
        event = reserve_attempt(registry, **attempt, stage="evaluation")
        rows = table[table.hardware_profile == protocol.gate_hardware_profile].copy()
        outcomes, metrics = v3.paired_comparison(rows, policy.select(rows), data["baselines"],
                                                 data["baselines"]["cost_weight"])
        atomic_write_csv(output / "outcomes.csv", outcomes)
        verdict = inspection_verdict(outcomes, protocol.go_no_go, min_sources=data["min_sources"],
                                     context=event["context"])
        result = {"status": f"VISA_V4_CONFIRMATION_{verdict['inspection_status']}", "metrics": metrics,
            "accuracy": {"stop": float(rows[rows.action_key == "stop"].after_correct.mean()),
                         "policy": float(policy.select(rows).after_correct.mean())},
            "bootstrap": v3.bootstrap(outcomes), "verdict": verdict, "attempt": event,
            "seal_sha256": seal_hash, "ledger_sha256": sha256_file(ledger),
            "outcomes_sha256": sha256_file(output / "outcomes.csv"), "scope": data["scope"],
            "risk_certificate": None, "policy_refitted": False, "baselines_retuned": False,
            "ppo_authorized": verdict["ppo_authorized"], "deployment_authorized": verdict["deployment_authorized"],
            "publication_claim_authorized": verdict["publication_claim_authorized"]}
        atomic_write_json(output / "result.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    baselines = Path("configs/visa_confirmation_baselines_v3.json")
    f = sub.add_parser("fit")
    f.add_argument("--plan", type=Path, default=Path("outputs/visa_experiment_v3/plan.json"))
    f.add_argument("--baselines", type=Path, default=baselines)
    f.add_argument("--output", type=Path, default=Path("outputs/visa_policy_v4"))
    f = sub.add_parser("seal")
    f.add_argument("--rule", type=Path, default=Path("outputs/visa_policy_v4"))
    f.add_argument("--baselines", type=Path, default=baselines)
    f.add_argument("--exposure", type=Path, default=Path("outputs/voi_v5_visa_run1/population/exposure.json"))
    f.add_argument("--labels", type=Path, default=Path("outputs/voi_v5_visa_run1/population/labels.csv"))
    f.add_argument("--output", type=Path, default=Path("outputs/visa_confirmation_seal_v4.json"))
    f = sub.add_parser("confirm")
    f.add_argument("--seal", type=Path, default=Path("outputs/visa_confirmation_seal_v4.json"))
    f.add_argument("--output", type=Path, default=Path("outputs/visa_confirmation_v4"))
    f.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    if args.stage == "fit":
        result = fit(args.plan, args.baselines, args.output)
    elif args.stage == "seal":
        result = seal(args.rule, args.baselines, args.exposure, args.labels, args.output)
    else:
        if not args.authorize_confirmation:
            p.error("the one confirmation requires --authorize-confirmation")
        result = confirm(args.seal, args.output)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
