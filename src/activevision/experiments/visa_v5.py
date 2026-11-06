"""VisA v5: tune, choose the harm penalty, fit, seal and confirm on 252 hold-out sources.

Spec: docs/superpowers/specs/2026-11-07-visa-v5-holdout-design.md. ``fit`` reads only
the v5 development and fitting ledgers: it tunes the v3 cascade grid on them, picks
the harm penalty from out-of-fold scores, then fits one threshold per category and
severity. ``seal`` binds everything before any hold-out outcome exists; ``confirm``
reserves exposure, reuses the v3 generator and comparison and applies the v5 verdict
once. Research and deployment gates stay blocked by missing evidence.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
from activevision.decision.confirmation import validate_confirmation_manifest
from activevision.decision.confirmation_attempts import reserve_attempt
from activevision.decision.protocol import load_voi_protocol
from activevision.decision.verdict_v5 import inspection_verdict
from activevision.experiments import visa_ensemble, visa_v5_plan
from activevision.experiments import visa_joint_confirmation as v3
from activevision.experiments import visa_v4_threshold as v4
from activevision.experiments.run_liveness import run_heartbeat
from activevision.experiments.voi_joint_lifecycle import require_new, verified_ledger


LAMBDAS = (0., .5, 1., 2., 3.)
FOLDS = 5
MAX_HARM_AT_HALF_ANOMALOUS = .05
MIN_HOLDOUT_MIX_GAIN = .015
HOLDOUT_ANOMALY_SHARE = visa_v5_plan.HOLDOUT_ANOMALIES / (visa_v5_plan.HOLDOUT_ANOMALIES + visa_v5_plan.HOLDOUT_NORMALS)
MIN_SOURCES = 250
RULE_SCHEMA = "visa_v5_rule_v1"
SEAL_SCHEMA = "visa_v5_confirmation_seal_v1"
BASELINE_KEYS = ("fixed_action_keys", "best_fixed_action_key", "cascade_action_keys", "cascade_confidence", "severities")


def fit_thresholds(rows, penalty):
    """Per group, the threshold maximising mean utility minus ``penalty`` × harm; ties take the lower."""
    stop, check = v4._decision_rows(rows)
    groups = pd.Series([v4._group(c, s) for c, s in zip(stop.index.get_level_values("category"),
                                                        stop.index.get_level_values("severity"))], index=stop.index)
    rest = stop.expected_utility - penalty * stop.harmful_probability
    act = check.expected_utility - penalty * check.harmful_probability
    thresholds = {}
    for group, index in groups.groupby(groups).groups.items():
        confidence = stop.loc[index, "before_confidence"].to_numpy(float)
        a, r = act.loc[index].to_numpy(float), rest.loc[index].to_numpy(float)
        thresholds[group] = max(v4.THRESHOLDS, key=lambda t: (np.where(confidence < t, a, r).mean(), -t))
    return dict(sorted(thresholds.items()))


def reweighted(by_source, column, share):
    """Source mean of ``column`` with anomalous sources reweighted to ``share``."""
    observed = by_source.label.mean()
    weights = np.where(by_source.label == 1, share / observed, (1 - share) / (1 - observed))
    return float(np.average(by_source[column], weights=weights))


def out_of_fold(rows, penalty, baselines, cost_weight):
    """Grouped out-of-fold scores: thresholds are fitted on training folds only."""
    frames = []
    for train, held in GroupKFold(FOLDS).split(rows, groups=rows.sample_id):
        training, validation = rows.iloc[train], rows.iloc[held]
        if set(training.sample_id) & set(validation.sample_id):
            raise ValueError("source leakage across folds")
        policy = v4.ThresholdPolicy(fit_thresholds(training, penalty))
        frames.append(v3.paired_comparison(validation, policy.select(validation), baselines, cost_weight)[0])
    outcomes = pd.concat(frames, ignore_index=True)
    labels = rows.groupby("sample_id").label.first()
    by_source = outcomes.groupby("sample_id")[["voi", "harm", "cascade"]].mean().join(labels)
    by_source["gain"] = by_source.voi - by_source.cascade
    return {"penalty": penalty, "harm_at_half_anomalous": reweighted(by_source, "harm", .5),
            "gain_at_holdout_mix": reweighted(by_source, "gain", HOLDOUT_ANOMALY_SHARE),
            "harm_natural": float(by_source.harm.mean()), "gain_natural": float(by_source.gain.mean()),
            "action_rate": float((outcomes.voi_action != "stop").mean())}


def choose_penalty(rows, baselines, cost_weight):
    scores = [out_of_fold(rows, penalty, baselines, cost_weight) for penalty in LAMBDAS]
    eligible = [s for s in scores if s["harm_at_half_anomalous"] <= MAX_HARM_AT_HALF_ANOMALOUS
                and s["gain_at_holdout_mix"] >= MIN_HOLDOUT_MIX_GAIN]
    chosen = min(eligible, key=lambda s: s["penalty"]) if eligible else None
    return {"status": "DEVELOPMENT_RULE_CHOSEN" if chosen else "DEVELOPMENT_NO_GO", "chosen": chosen,
            "candidates": scores, "max_harm_at_half_anomalous": MAX_HARM_AT_HALF_ANOMALOUS,
            "min_gain_at_holdout_mix": MIN_HOLDOUT_MIX_GAIN, "holdout_anomaly_share": HOLDOUT_ANOMALY_SHARE,
            "folds": FOLDS, "holdout_rows_used": 0}


def fitting_rows(plan_path):
    visa_v5_plan.verify_v5(plan_path)
    ledgers = {split: verified_ledger(plan_path, split) for split in visa_v5_plan.OUTCOME_SPLITS}
    rows = pd.concat([ledgers[split][1] for split in visa_v5_plan.OUTCOME_SPLITS], ignore_index=True)
    return rows, {split: sha256_file(ledgers[split][2]) for split in visa_v5_plan.OUTCOME_SPLITS}


def fit(plan_path, output):
    require_new(output)
    rows, ledger_hashes = fitting_rows(plan_path)
    plan = json.loads(plan_path.read_text())
    cost_weight = load_voi_protocol(Path(plan["protocol"])).cost_weight
    # The fitting rows play development's role in v5: the cascade gets the rule's data too.
    tuned = v3.tune(rows.assign(protocol_split="development"), cost_weight)
    baselines = {**{k: tuned[k] for k in BASELINE_KEYS}, "cost_weight": cost_weight, "tuning": tuned["tuning"],
                 "tuned_on": "v5 development and fitting sources", "uses_holdout_outcomes_for_selection": False}
    selection = choose_penalty(rows, baselines, cost_weight)
    output.mkdir(parents=True)
    atomic_write_json(output / "baselines.json", baselines)
    atomic_write_json(output / "selection.json", selection)
    if selection["chosen"] is None:
        return selection
    penalty = selection["chosen"]["penalty"]
    thresholds = fit_thresholds(rows, penalty)
    _, in_sample = v3.paired_comparison(rows, v4.ThresholdPolicy(thresholds).select(rows), baselines, cost_weight)
    rule = {"schema": RULE_SCHEMA, "action": v4.ACTION, "grid": list(v4.THRESHOLDS), "penalty": penalty,
        "thresholds": thresholds, "plan_path": str(plan_path.resolve()), "plan_sha256": sha256_file(plan_path),
        "fitting_ledgers": ledger_hashes, "fitting_sources": int(rows.sample_id.nunique()),
        "baselines_sha256": sha256_file(output / "baselines.json"),
        "selection_sha256": sha256_file(output / "selection.json"), "fitter_sha256": sha256_file(Path(__file__)),
        "report_only_in_sample": in_sample, "holdout_rows_used": 0, "risk_certificate": None,
        "ppo_authorized": False, "deployment_authorized": False}
    atomic_write_json(output / "rule.json", rule)
    return {**selection, "rule": rule}


def load_rule(directory):
    rule = json.loads((directory / "rule.json").read_text())
    if (rule.get("schema") != RULE_SCHEMA or rule["action"] != v4.ACTION or rule["grid"] != list(v4.THRESHOLDS)
            or rule["penalty"] not in LAMBDAS):
        raise ValueError("not a v5 rule")
    for name in ("baselines", "selection"):
        if sha256_file(directory / f"{name}.json") != rule[f"{name}_sha256"]:
            raise ValueError(f"{name} changed after fitting")
    return rule, v4.ThresholdPolicy(rule["thresholds"]), json.loads((directory / "baselines.json").read_text())


def _implementation():
    modules = {"v5": Path(__file__), "v5_plan": Path(visa_v5_plan.__file__), "v4": Path(v4.__file__),
               "v3_confirmation": Path(v3.__file__), "ensemble": Path(visa_ensemble.__file__)}
    return {name: sha256_file(path) for name, path in modules.items()}


def seal(rule_dir, output):
    """Bind everything the confirmation uses; read neither hold-out labels nor outcomes."""
    rule, policy, baselines = load_rule(rule_dir)
    plan_path = Path(rule["plan_path"])
    if sha256_file(plan_path) != rule["plan_sha256"]:
        raise ValueError("plan changed after the rule was fitted")
    plan = visa_v5_plan.verify_v5(plan_path)
    if {s: sha256_file(plan_path.parent / f"{s}_ledger.csv") for s in visa_v5_plan.OUTCOME_SPLITS} != rule["fitting_ledgers"]:
        raise ValueError("fitting ledgers changed after the rule was fitted")
    if set(policy.thresholds) != {v4._group(c, s) for c in plan["categories"] for s in baselines["severities"]}:
        raise ValueError("rule must cover every category and severity")
    manifest = Path(plan["confirmation"])
    population, _ = validate_confirmation_manifest(manifest, min_sources=MIN_SOURCES)
    record = json.loads(Path(plan["v5"]["record"]).read_text())
    if (record["prior_policy_evaluations"] != 0
            or {s["source_sha256"] for s in record["sources"]} != set(population.source_sha256)
            or set(population.source_sha256) != set(plan["reserved_confirmation_hashes"])):
        raise ValueError("hold-out record does not match the reserved never-scored sources")
    directory = plan_path.parent
    members = visa_ensemble.member_hashes(directory, plan)
    files = {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name, path in (
        ("rule", rule_dir / "rule.json"), ("baselines", rule_dir / "baselines.json"),
        ("selection", rule_dir / "selection.json"), ("plan", plan_path), ("manifest", manifest),
        ("labels", Path(plan["v5"]["labels"])), ("record", Path(plan["v5"]["record"])),
        ("config", Path(plan["config"])), ("protocol", Path(plan["protocol"])))}
    payload = {"schema": SEAL_SCHEMA, "files": files, "ensemble_checkpoints": members,
        "ensemble_rules": v3._rule_hashes(directory, plan, members),
        "baselines": {**{k: baselines[k] for k in BASELINE_KEYS}, "cost_weight": baselines["cost_weight"]},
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
    plan = visa_v5_plan.verify_v5(plan_path)
    members = visa_ensemble.member_hashes(plan_path.parent, plan)
    if members != data["ensemble_checkpoints"] or v3._rule_hashes(plan_path.parent, plan, members) != data["ensemble_rules"]:
        raise ValueError("sealed ensemble changed")
    population, _ = validate_confirmation_manifest(Path(data["files"]["manifest"]["path"]), min_sources=MIN_SOURCES)
    if sorted(population.source_sha256) != data["source_hashes"]:
        raise ValueError("sealed population changed")
    return data, plan_path, plan, population


def confirm(seal_path, output, registry=v3.REGISTRY):
    """The one sealed v5 confirmation: reserve, generate, select once, compare, verdict."""
    if (output / "result.json").exists():
        raise FileExistsError("confirmation already evaluated; there is no second confirmation")
    output.mkdir(parents=True, exist_ok=True)
    with run_heartbeat(output):
        data, plan_path, plan, population = load_seal(seal_path)
        _, policy, _ = load_rule(Path(data["files"]["rule"]["path"]).parent)
        seal_hash = sha256_file(seal_path)
        attempt = {"sources": data["source_hashes"], "model_hash": data["files"]["rule"]["sha256"],
                   "protocol_hash": data["files"]["protocol"]["sha256"], "seal_hash": seal_hash}
        reserve_attempt(registry, **attempt, stage="generation")  # Before labels or outcomes are read.
        table, protocol = v3._generate(data, plan_path, plan, population, output, seal_hash)
        ledger = output / "confirmation_ledger.csv"
        atomic_write_csv(ledger, table)
        event = reserve_attempt(registry, **attempt, stage="evaluation")
        rows = table[table.hardware_profile == protocol.gate_hardware_profile].copy()
        selected = policy.select(rows)
        outcomes, metrics = v3.paired_comparison(rows, selected, data["baselines"], data["baselines"]["cost_weight"])
        atomic_write_csv(output / "outcomes.csv", outcomes)
        verdict = inspection_verdict(outcomes, protocol.go_no_go, min_sources=data["min_sources"],
                                     context=event["context"])
        stop = rows[rows.action_key == "stop"]
        result = {"status": f"VISA_V5_CONFIRMATION_{verdict['inspection_status']}", "metrics": metrics,
            "accuracy": {"stop": float(stop.after_correct.mean()), "policy": float(selected.after_correct.mean())},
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
    f = sub.add_parser("fit")
    f.add_argument("--plan", type=Path, default=Path("outputs/visa_experiment_v5/plan.json"))
    f.add_argument("--output", type=Path, default=Path("outputs/visa_policy_v5"))
    f = sub.add_parser("seal")
    f.add_argument("--rule", type=Path, default=Path("outputs/visa_policy_v5"))
    f.add_argument("--output", type=Path, default=Path("outputs/visa_confirmation_seal_v5.json"))
    f = sub.add_parser("confirm")
    f.add_argument("--seal", type=Path, default=Path("outputs/visa_confirmation_seal_v5.json"))
    f.add_argument("--output", type=Path, default=Path("outputs/visa_confirmation_v5"))
    f.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    if args.stage == "fit":
        result = fit(args.plan, args.output)
    elif args.stage == "seal":
        result = seal(args.rule, args.output)
    else:
        if not args.authorize_confirmation:
            p.error("the one confirmation requires --authorize-confirmation")
        result = confirm(args.seal, args.output)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
