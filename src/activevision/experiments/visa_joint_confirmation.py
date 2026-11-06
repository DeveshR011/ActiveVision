"""Tune VisA v3 baselines on development, seal them, then run the one confirmation.

Spec: docs/superpowers/specs/2026-11-06-visa-joint-v3-confirmation-design.md.
Tuning reads only development rows. The seal binds the certified policy, ensemble,
population and baselines before any confirmation outcome exists. ``confirm``
reserves exposure in the shared registry first, generates ensemble outcomes without
fitting, applies the certified policy once and scores it against the sealed
baselines with the v5 inspection verdict. It never authorizes PPO or deployment.
"""

import argparse
from itertools import permutations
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
from activevision.experiments.run_liveness import run_heartbeat
from activevision.experiments.voi_joint_lifecycle import verified_ledger
from activevision.experiments.voi_joint_v2_certify import CertifiedJointPolicyV2


CASCADE_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
MAX_CASCADE_STAGES = 3
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 2000, 20261106
MIN_SOURCES = 120
REGISTRY = Path("artifacts/voi_confirmation_attempts_v5")
BASELINE_SCHEMA = "visa_confirmation_baselines_v3"
SEAL_SCHEMA = "visa_joint_v3_confirmation_seal_v1"
WIDE_COLUMNS = ("sample_id", "expected_utility", "expected_risk_reduction", "after_confidence",
                "incremental_cost", "affordable", "compute_budget", "remaining_budget_fraction")


def immutable_json(path, payload):
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise FileExistsError("changed record requires a new versioned filename")
        return
    atomic_write_json(path, payload)


def wide(table):
    """One row per state and one column per action, for every per-action field."""
    keyed = table.set_index([*STATE_COLUMNS, "action_key"]).sort_index()
    if keyed.index.duplicated().any():
        raise ValueError("duplicate state action")
    result = {name: keyed[name].unstack("action_key") for name in WIDE_COLUMNS}
    if result["expected_utility"].isna().any().any():
        raise ValueError("every state needs every action")
    return result


def fixed_values(states, action):
    stop = states["expected_utility"]["stop"]
    return states["expected_utility"][action].where(states["affordable"][action].astype(bool), stop)


def cascade_values(states, keys, threshold, cost_weight):
    """The v5 paired-comparison cascade, vectorised over states; returns value and cost."""
    if not keys or keys[0] != "stop" or len(set(keys)) != len(keys) or not 0 <= threshold <= 1:
        raise ValueError("invalid cascade")
    count = len(states["expected_utility"])
    spent, running = np.zeros(count), np.ones(count, bool)
    reduction = states["expected_risk_reduction"]["stop"].to_numpy(float)
    for key in keys:
        cost = states["incremental_cost"][key].to_numpy(float)
        limit = (states["compute_budget"][key] * states["remaining_budget_fraction"][key]).to_numpy(float)
        # Like v5: a stage that does not fit ends the cascade at the previous stage.
        running &= spent + cost <= limit
        spent = np.where(running, spent + cost, spent)
        reduction = np.where(running, states["expected_risk_reduction"][key].to_numpy(float), reduction)
        running &= states["after_confidence"][key].to_numpy(float) < threshold
    index = states["expected_utility"].index
    return pd.Series(reduction - cost_weight * spent, index=index), pd.Series(spent, index=index)


def source_mean(values, states):
    return float(values.groupby(states["sample_id"]["stop"]).mean().mean())


def tune(development, cost_weight):
    """Choose baselines on development only; the cascade grid is fixed in the spec."""
    if set(development.protocol_split) != {"development"}:
        raise ValueError("baselines are tuned on development only")
    states = wide(development)
    actions = sorted(set(development.action_key) - {"stop"})
    fixed = {action: source_mean(fixed_values(states, action), states) for action in actions}
    cascades = []
    for stages in range(1, MAX_CASCADE_STAGES + 1):
        for sequence in permutations(actions, stages):
            keys = ["stop", *sequence]
            for threshold in CASCADE_THRESHOLDS:
                value, cost = cascade_values(states, keys, threshold, cost_weight)
                cascades.append({"cascade_action_keys": keys, "cascade_confidence": threshold,
                    "value": source_mean(value, states), "mean_cost": source_mean(cost, states)})
    cascades.sort(key=lambda c: (-c["value"], c["mean_cost"], len(c["cascade_action_keys"]),
                                 c["cascade_action_keys"], c["cascade_confidence"]))
    best = cascades[0]
    return {"fixed_action_keys": actions, "best_fixed_action_key": sorted(actions, key=lambda a: (-fixed[a], a))[0],
        "cascade_action_keys": best["cascade_action_keys"], "cascade_confidence": best["cascade_confidence"],
        "severities": sorted(int(s) for s in development.severity.unique()),
        "tuning": {"fixed_values": fixed, "stop_value": source_mean(states["expected_utility"]["stop"], states),
                   "cascade_grid_size": len(cascades), "top_cascades": cascades[:10],
                   "sources": int(development.sample_id.nunique())}}


def paired_comparison(table, selected, baselines, cost_weight):
    """Score the policy's chosen rows, STOP, fixed actions and the cascade on the same states."""
    states = wide(table)
    chosen = selected.set_index(list(STATE_COLUMNS))
    if len(chosen) != len(states["expected_utility"]) or chosen.index.duplicated().any():
        raise ValueError("policy must choose exactly one action per state")
    chosen = chosen.reindex(states["expected_utility"].index)
    if chosen.expected_utility.isna().any():
        raise ValueError("policy choices do not cover the paired states")
    cascade, cost = cascade_values(states, baselines["cascade_action_keys"], baselines["cascade_confidence"], cost_weight)
    outcomes = pd.DataFrame({"sample_id": states["sample_id"]["stop"], "voi": chosen.expected_utility,
        "harm": chosen.harmful_probability, "voi_action": chosen.action_key,
        "stop": states["expected_utility"]["stop"], "cascade": cascade, "cascade_cost": cost,
        **{f"fixed:{a}": fixed_values(states, a) for a in baselines["fixed_action_keys"]}}).reset_index()
    columns = ["voi", "harm", "stop", "cascade", "cascade_cost", *(f"fixed:{a}" for a in baselines["fixed_action_keys"])]
    means = outcomes.groupby("sample_id")[columns].mean().mean()
    return outcomes, {**{k: float(v) for k, v in means.items()},
        "gain_over_stop": float(means.voi - means.stop), "gain_over_cascade": float(means.voi - means.cascade),
        "gain_over_best_fixed": float(means.voi - means[f"fixed:{baselines['best_fixed_action_key']}"]),
        "action_rate": float((outcomes.voi_action != "stop").mean()),
        "sources": int(outcomes.sample_id.nunique()), "states": len(outcomes), "risk_unit": "source_image_mean"}


def bootstrap(outcomes):
    """Report-only source-bootstrap 95% intervals for the gated gains."""
    by_source = outcomes.groupby("sample_id")[["voi", "stop", "cascade"]].mean()
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(by_source), (BOOTSTRAP_DRAWS, len(by_source)))
    result = {}
    for name in ("stop", "cascade"):
        gains = (by_source.voi - by_source[name]).to_numpy()[draws].mean(1)
        result[f"gain_over_{name}"] = [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))]
    return {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "interval": 0.95, **result, "gate": False}


def _certified(bundle):
    policy = CertifiedJointPolicyV2(bundle)
    binding = policy.verdict["lifecycle_binding"]
    if policy.verdict["status"] != "CALIBRATION_PASS" or binding.get("plan_variant") != visa_ensemble.VARIANT:
        raise ValueError("confirmation needs a certified v3 ensemble policy")
    plan_path = Path(policy.contract["plan_path"])
    if sha256_file(plan_path) != policy.contract["plan_sha256"]:
        raise ValueError("plan changed after certification")
    return policy, plan_path, visa_ensemble.verify_ensemble(plan_path)


def tune_baselines(bundle, output):
    policy, plan_path, plan = _certified(bundle)
    protocol = load_voi_protocol(Path(plan["protocol"]))
    _, development, ledger = verified_ledger(plan_path, "development")
    settings = tune(development, protocol.cost_weight)
    # Report only: settings are fixed above; these rows cannot change them.
    _, calibration, _ = verified_ledger(plan_path, "calibration")
    references = {}
    for name, rows in (("development_in_sample", development), ("fresh_calibration", calibration)):
        _, metrics = paired_comparison(rows, policy.estimator.select(rows), settings, protocol.cost_weight)
        references[name] = metrics
    record = {"schema": BASELINE_SCHEMA, **settings, "cost_weight": protocol.cost_weight,
        "baseline_rationale": ("Development-tuned: every non-STOP fixed action, and the cascade with the highest "
            "development source-mean value over the pre-registered grid of STOP then 1-3 distinct actions and "
            "eight confidence thresholds. Tuned on the 540 v3 development sources only."),
        "uses_confirmation_outcomes_for_selection": False, "plan_sha256": sha256_file(plan_path),
        "development_ledger_sha256": sha256_file(ledger), "tuner_sha256": sha256_file(Path(__file__)),
        "report_only_references": references}
    immutable_json(output, record)
    return record


def _rule_hashes(directory, plan, members):
    hashes = {}
    for category in plan["categories"]:
        path = directory / f"ensemble_{category}.json"
        rule = json.loads(path.read_text())
        if rule["plan_sha256"] != sha256_file(directory / "plan.json") or rule["members"] != members[category]:
            raise ValueError("ensemble rule binding mismatch")
        hashes[category] = sha256_file(path)
    return hashes


def seal(bundle, baselines_path, exposure, labels, output):
    """Bind everything the confirmation uses; read neither labels nor outcomes."""
    _, plan_path, plan = _certified(bundle)
    manifest = Path(plan["confirmation"])
    population, _ = validate_confirmation_manifest(manifest, min_sources=MIN_SOURCES)
    if len(population) != MIN_SOURCES or set(population.category) != set(plan["categories"]):
        raise ValueError("expected the 120 reserved sources across the plan's categories")
    if set(population.source_sha256) != set(plan["reserved_confirmation_hashes"]):
        raise ValueError("confirmation reservation mismatch")
    validate_exposure_record(exposure, manifest)
    baselines = json.loads(baselines_path.read_text())
    _, _, ledger = verified_ledger(plan_path, "development")
    if (baselines.get("schema") != BASELINE_SCHEMA or baselines["plan_sha256"] != sha256_file(plan_path)
            or baselines["development_ledger_sha256"] != sha256_file(ledger)
            or baselines.get("uses_confirmation_outcomes_for_selection") is not False
            or not baselines.get("baseline_rationale", "").strip()):
        raise ValueError("baselines must be development-tuned for this plan")
    directory = plan_path.parent
    members = visa_ensemble.member_hashes(directory, plan)
    files = {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name, path in (
        *((f"certified/{n}", bundle / n) for n in ("model.joblib", "contract.json", "audit.json", "verdict.json",
                                                   "selected.csv", "release.json")),
        ("plan", plan_path), ("manifest", manifest), ("exposure", exposure), ("labels", labels),
        ("baselines", baselines_path), ("config", Path(plan["config"])), ("protocol", Path(plan["protocol"])))}
    payload = {"schema": SEAL_SCHEMA, "files": files, "ensemble_checkpoints": members,
        "ensemble_rules": _rule_hashes(directory, plan, members),
        "baselines": {k: baselines[k] for k in ("fixed_action_keys", "best_fixed_action_key", "cascade_action_keys",
                                                 "cascade_confidence", "severities", "cost_weight")},
        "source_hashes": sorted(population.source_sha256), "min_sources": MIN_SOURCES,
        "implementation_sha256": sha256_file(Path(__file__)),
        "scope": "held_out_visa_not_unseen_dataset_transfer", "confirmation_evaluated": False,
        "publication_claim_authorized": False}
    immutable_json(output, payload)
    return payload


def load_seal(path):
    data = json.loads(path.read_text())
    if data.get("schema") != SEAL_SCHEMA:
        raise ValueError("unsupported confirmation seal")
    for name, value in data["files"].items():
        if sha256_file(Path(value["path"])) != value["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    if data["implementation_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("confirmation runner changed after sealing")
    plan_path = Path(data["files"]["plan"]["path"])
    plan = visa_ensemble.verify_ensemble(plan_path)
    members = visa_ensemble.member_hashes(plan_path.parent, plan)
    if members != data["ensemble_checkpoints"] or _rule_hashes(plan_path.parent, plan, members) != data["ensemble_rules"]:
        raise ValueError("sealed ensemble changed")
    population, _ = validate_confirmation_manifest(Path(data["files"]["manifest"]["path"]), min_sources=MIN_SOURCES)
    if sorted(population.source_sha256) != data["source_hashes"]:
        raise ValueError("sealed population changed")
    return data, plan_path, plan, population


def _generate(data, plan_path, plan, population, output, seal_hash):
    """Frozen ensemble outcomes for the sealed sources, in resumable seal-bound blocks."""
    import torch
    from activevision.calibration import Calibration
    from activevision.data.degrade import degrade, resolution_scale
    from activevision.data.mvtec import load_image
    from activevision.decision.ledger import build_initial_ledger_rows
    from activevision.decision.readiness_v5 import validate_outcomes
    from activevision.decision.splits import sample_id
    from activevision.decision.unified import _inspection_rows
    from activevision.rl.config import load_rl_config
    from activevision.rl.inference import BatchedPredictor

    config, env, _ = load_rl_config(Path(plan["config"]))
    protocol = load_voi_protocol(Path(plan["protocol"]))
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA unavailable")
    if sorted(config.severities) != data["baselines"]["severities"]:
        raise ValueError("sealed severities differ from the classifier config")
    labels = pd.read_csv(data["files"]["labels"]["path"]).set_index("confirmation_id").label
    if set(labels.index) != set(population.confirmation_id) or not labels.isin([0, 1]).all():
        raise ValueError("labels do not cover exactly the sealed sources")
    manifest_dir = Path(data["files"]["manifest"]["path"]).parent
    plan_hash, frames = sha256_file(plan_path), []
    for category, splits in plan["categories"].items():
        runners, members = visa_ensemble._load_members(plan_path.parent, category, config)
        rule = json.loads((plan_path.parent / f"ensemble_{category}.json").read_text())["calibration"]
        sources = population[population.category == category].sort_values("confirmation_id")
        # Degradation seeds continue after the category's development and fresh indices.
        offset = len(splits["development"]) + len(splits["calibration"])
        for severity in config.severities:
            block = output / f"outcomes_confirmation_{category}_sev{severity}.csv"
            receipt = block.with_suffix(".json")
            if block.exists() and receipt.exists():
                marker = json.loads(receipt.read_text())
                if marker["seal_sha256"] != seal_hash or marker["csv_sha256"] != sha256_file(block):
                    raise ValueError("confirmation block binding mismatch")
                frames.append(pd.read_csv(block))
                continue
            predictor = visa_ensemble.EnsemblePredictor([BatchedPredictor(runner, max_batch=config.batch_size,
                calibration=member[str(severity)]) for runner, member in zip(runners, members)],
                Calibration.from_dict(rule[str(severity)]))
            rows = []
            for index, source in enumerate(sources.itertuples(), start=offset):
                path = Path(source.sample_path)
                path = path if path.is_absolute() else manifest_dir / path
                image = load_image(path)
                if config.degrade_axis and severity > 0:
                    image = degrade(image, config.degrade_axis, severity, index,
                        scale=resolution_scale(min(image.shape[:2]), env.base_resolution))
                rows.extend(build_initial_ledger_rows(image, int(labels[source.confirmation_id]), predictor, env,
                    metadata={"category": category, "split_seed": 0, "severity": severity, "sample_index": index,
                        "sample_path": str(path), "source_sha256": source.source_sha256, "protocol_hash": plan_hash,
                        "sample_id": sample_id(category, str(path))}))
            table = pd.concat([_inspection_rows(pd.DataFrame(rows), profile=name, budget=value.compute_budget,
                protocol=protocol) for name, value in protocol.hardware_profiles.items()], ignore_index=True)
            table["schema_version"] = 1
            table["protocol_split"] = "confirmation"
            atomic_write_csv(block, table)
            atomic_write_json(receipt, {"seal_sha256": seal_hash, "csv_sha256": sha256_file(block)})
            frames.append(table)
            print(f"Completed {category} confirmation severity {severity}: {len(table)} outcome rows", flush=True)
        del runners
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    combined = pd.concat(frames, ignore_index=True)
    validate_outcomes(combined)
    if set(combined.source_sha256) != set(data["source_hashes"]):
        raise ValueError("confirmation outcomes do not cover the sealed sources")
    return combined, protocol


def confirm(seal_path, output, registry=REGISTRY):
    """The one sealed confirmation: reserve, generate, select once, compare, verdict."""
    if (output / "result.json").exists():
        raise FileExistsError("confirmation already evaluated; there is no second confirmation")
    output.mkdir(parents=True, exist_ok=True)
    with run_heartbeat(output):
        data, plan_path, plan, population = load_seal(seal_path)
        policy, _, _ = _certified(Path(data["files"]["certified/verdict.json"]["path"]).parent)
        seal_hash = sha256_file(seal_path)
        attempt = {"sources": data["source_hashes"], "model_hash": data["files"]["certified/model.joblib"]["sha256"],
                   "protocol_hash": data["files"]["protocol"]["sha256"], "seal_hash": seal_hash}
        reserve_attempt(registry, **attempt, stage="generation")  # Before labels or outcomes are read.
        table, protocol = _generate(data, plan_path, plan, population, output, seal_hash)
        ledger = output / "confirmation_ledger.csv"
        atomic_write_csv(ledger, table)
        event = reserve_attempt(registry, **attempt, stage="evaluation")
        rows = table[table.hardware_profile == protocol.gate_hardware_profile].copy()
        outcomes, metrics = paired_comparison(rows, policy.estimator.select(rows), data["baselines"],
                                              data["baselines"]["cost_weight"])
        atomic_write_csv(output / "outcomes.csv", outcomes)
        verdict = inspection_verdict(outcomes, protocol.go_no_go, min_sources=data["min_sources"],
                                     context=event["context"])
        result = {"status": f"VISA_V3_CONFIRMATION_{verdict['inspection_status']}", "metrics": metrics,
            "bootstrap": bootstrap(outcomes), "verdict": verdict, "attempt": event,
            "seal_sha256": seal_hash, "ledger_sha256": sha256_file(ledger),
            "outcomes_sha256": sha256_file(output / "outcomes.csv"), "scope": data["scope"],
            "policy_refitted": False, "baselines_retuned": False,
            "ppo_authorized": verdict["ppo_authorized"], "deployment_authorized": verdict["deployment_authorized"],
            "publication_claim_authorized": verdict["publication_claim_authorized"]}
        atomic_write_json(output / "result.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("tune")
    f.add_argument("--certified", type=Path, default=Path("outputs/visa_joint_v3_certified"))
    f.add_argument("--output", type=Path, default=Path("configs/visa_confirmation_baselines_v3.json"))
    f = sub.add_parser("seal")
    f.add_argument("--certified", type=Path, default=Path("outputs/visa_joint_v3_certified"))
    f.add_argument("--baselines", type=Path, default=Path("configs/visa_confirmation_baselines_v3.json"))
    f.add_argument("--exposure", type=Path, default=Path("outputs/voi_v5_visa_run1/population/exposure.json"))
    f.add_argument("--labels", type=Path, default=Path("outputs/voi_v5_visa_run1/population/labels.csv"))
    f.add_argument("--output", type=Path, default=Path("outputs/visa_confirmation_seal_v3.json"))
    f = sub.add_parser("confirm")
    f.add_argument("--seal", type=Path, default=Path("outputs/visa_confirmation_seal_v3.json"))
    f.add_argument("--output", type=Path, default=Path("outputs/visa_confirmation_v3"))
    f.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    if args.stage == "tune":
        result = tune_baselines(args.certified, args.output)
    elif args.stage == "seal":
        result = seal(args.certified, args.baselines, args.exposure, args.labels, args.output)
    else:
        if not args.authorize_confirmation:
            p.error("the one confirmation requires --authorize-confirmation")
        result = confirm(args.seal, args.output)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
