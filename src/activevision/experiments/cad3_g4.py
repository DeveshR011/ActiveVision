"""3CAD g4: g3's design on a fault-balanced population (clean, low light, blur).

Spec: docs/superpowers/specs/2026-11-09-cad3-g4-design.md (pre-registered 2026-11-09). Every source appears clean,
under low light and under blur, each fault at a severity in {3, 4, 5} drawn from a hash of the source. g3's looks,
restorations, scorer, gate statistics, recalibration procedure, table policy, metrics and verdict are reused as they
are: g3's modules are imported, never edited, because g3's seal binds their hashes. Stages:

- ``plan``: bind g1's pools and restoration costs, g2's second-look price, g3's frozen prices, the 14 looks, the
  restorer and the g4 recogniser table, by hash;
- ``costs``: train the three-class recogniser and price the gate, the only new price;
- ``run``: score the validation pools (for recalibration) and development, three states per source;
- ``fit``: recalibration maps on validation, then g1's development rules; on a pass, the policy, the cascade and the
  seven category-fold policies;
- ``calibrate``: calibration outcomes and the review threshold (target 0.085);
- ``screen``: the frozen v5 inspection and research checks on calibration; it refits nothing and can only stop g4;
- ``seal``: bind everything before any hold-out outcome exists;
- ``confirm``: the one-shot hold-out evaluation through the frozen v5 gate.

The policy never sees category or severity. Each category's looks and their recalibration are part of the looks.
"""

import argparse
import contextlib
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g2 as g2
from activevision.experiments import cad3_g3 as g3
from activevision.experiments import cad3_g3_gate as gate

ROOT = g1.ROOT
VARIANT = "cad3_g4"
G1, G2, G3 = g3.G1, g3.G2, g3.OUTPUT
OUTPUT = Path("outputs/cad3_g4")
POLICY = Path("outputs/cad3_g4_policy")
SEAL = Path("outputs/cad3_g4_seal.json")
CONFIRMATION = Path("outputs/cad3_g4_confirmation")
REGISTRY = Path("artifacts/cad3_attempts_g4")
EARLIER_REGISTRIES = (g1.REGISTRY, g2.REGISTRY, g3.REGISTRY)
SPEC = Path("docs/superpowers/specs/2026-11-09-cad3-g4-design.md")
PRE_REGISTRATION_COMMIT = "f39e065"
PROVENANCE = Path("scripts/exploration/cad3_g4")
RECOGNISER_TABLE = Path("outputs/exploration/g4/recogniser_train_narrow.csv")
EXPLORATION_LEDGERS = Path("outputs/exploration/g4/balanced")  # report-only comparison in ``fit``
CATEGORIES = g3.CATEGORIES
FAULTS = ("lowlight", "blur")
AXES = ("clean", *FAULTS)
SEVERITIES = (3, 4, 5)
TABLE_CONDITIONS = (("clean", 0), *((a, v) for a in FAULTS for v in SEVERITIES))  # the recogniser's training states
TABLE_SOURCES = 500  # per category, g3's sample
LOOK, SECOND, SIZES = g3.LOOK, g3.SECOND, g3.SIZES
RESTORATIONS = g3.RESTORATIONS
COST_WEIGHT, TARGET_RISK, DELTA = g3.COST_WEIGHT, g3.TARGET_RISK, g3.DELTA
REVIEW_TARGET = g3.REVIEW_TARGET
PLAN_SCHEMA, POLICY_SCHEMA, SEAL_SCHEMA = "cad3_g4_plan_v1", "cad3_g4_policy_v1", "cad3_g4_seal_v1"
SCREEN_PASS, SCREEN_NO_GO = "CALIBRATION_SCREEN_PASS", "CALIBRATION_SCREEN_NO_GO"


# --- population ------------------------------------------------------------------------

def severity(axis, source_sha256):
    """A fault's severity for one source, fixed by the source's hash: the same rule on every pool."""
    if axis not in FAULTS:
        raise ValueError(f"no drawn severity for {axis}")
    digest = hashlib.sha256(f"g4:severity:{axis}:{source_sha256}".encode()).hexdigest()
    return SEVERITIES[int(digest, 16) % len(SEVERITIES)]


def conditions(source_sha256):
    """The source's three states: clean, then each fault at its drawn severity."""
    return (("clean", 0), *((a, severity(a, source_sha256)) for a in FAULTS))


def state_ids(source_sha256):
    return [g1.state_id(source_sha256, a, v) for a, v in conditions(source_sha256)]


ledger_columns = g3.ledger_columns


def validate_ledger(w, split=None):
    missing = set(ledger_columns()) - set(w)
    if missing:
        raise ValueError(f"ledger misses {sorted(missing)[:4]}")
    if w.state_id.duplicated().any() or w[ledger_columns()].isna().any().any():
        raise ValueError("duplicate states or missing values")
    if set(w.state_id) != {i for sha in w.source_sha256.unique() for i in state_ids(sha)}:
        raise ValueError("every source needs its three states: clean, and each fault at its drawn severity")
    if split is not None and set(w.split) != {split}:
        raise ValueError(f"ledger rows are not all {split}")
    if not np.isfinite(gate.matrix(w)).all():
        raise ValueError("non-finite gate statistics")


def recalibration_maps(validation, mix):
    """g3's recalibration: one logit shift per category, look size and restoration, pooled over the category's
    validation states (here g4's three per source) and weighted to the hold-out mix."""
    validate_ledger(validation, "validation")
    maps = {}
    for category in CATEGORIES:
        part = validation[validation.category == category]
        y = part.label.to_numpy(int)
        maps[category] = {f"{r}@{s}": g3.fit_shift(part[f"{r}@{s}|clean"].to_numpy(float), y, mix)
                          for r in RESTORATIONS for s in SIZES}
    return maps


# --- scoring ---------------------------------------------------------------------------

@contextlib.contextmanager
def _g3_conditions(values):
    """g3's frozen scorer reads its module's condition list; set it to one source's states for one call."""
    saved = g3.CONDITIONS
    g3.CONDITIONS = tuple(values)
    try:
        yield
    finally:
        g3.CONDITIONS = saved


def score(looks, net, restorers, sources, category, split, device):
    """g3's frozen scorer, one source at a time, under that source's three states."""
    frames = []
    for s in sources:
        with _g3_conditions(conditions(s["source_sha256"])):
            frames.append(g3.score(looks, net, restorers, [s], category, split, device))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=ledger_columns())


def _score_split(plan_path, config, split, sources_for, blocks):
    """One block per category, resumable; returns the validated ledger of the split."""
    import torch
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.experiments import cad3_g3_restorer as restorer
    plan_hash = sha256_file(plan_path)
    net, restorers = None, g1.Restorers()
    for category in CATEGORIES:
        block = blocks / f"{split}_{category}.csv"
        if block.exists() and block.with_suffix(".json").exists():
            meta = json.loads(block.with_suffix(".json").read_text())
            if meta.get("plan_sha256") != plan_hash or meta.get("csv_sha256") != sha256_file(block):
                raise ValueError(f"{block.name} belongs to another plan or changed")
            continue
        if net is None:
            net, _ = restorer.load(g3.RESTORER, config.device)
        looks = {size: g3.load_look(g3.look_path(category, size), config) for size in SIZES}
        started = time.time()
        table = score(looks, net, restorers, sources_for(category), category, split, config.device)
        atomic_write_csv(block, table)
        atomic_write_json(block.with_suffix(".json"), {"plan_sha256": plan_hash, "csv_sha256": sha256_file(block),
                                                       "states": int(len(table))})
        print(f"Scored {category} {split}: {len(table)} states in {(time.time() - started) / 60:.1f} min", flush=True)
        del looks
        torch.cuda.empty_cache()
    w = pd.concat([pd.read_csv(blocks / f"{split}_{c}.csv") for c in CATEGORIES], ignore_index=True)
    validate_ledger(w, split)
    return w


# --- plan and costs --------------------------------------------------------------------

def artifact_paths():
    paths = {f"look_{c}_{s}": g3.look_path(c, s) for c in CATEGORIES for s in SIZES}
    paths.update({"restorer": g3.RESTORER, "recogniser_table": RECOGNISER_TABLE})
    return paths


def _bindings():
    from activevision.artifacts import sha256_file
    files = {"g1_plan": G1 / "plan.json", "g1_costs": G1 / "costs.json", "g2_costs": G2 / "costs.json",
             "g3_costs": G3 / "costs.json", "spec": SPEC, **artifact_paths()}
    missing = [name for name, path in files.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing {missing[:4]}")
    return {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name, path in files.items()}


def _provenance():
    from activevision.artifacts import sha256_file
    return {p.name: sha256_file(p) for p in sorted((ROOT / PROVENANCE).glob("*.py"))}


def write_plan(output=None):
    from activevision.artifacts import atomic_write_json
    output = output or OUTPUT
    if (output / "plan.json").exists():
        raise FileExistsError("the g4 plan is frozen once")
    g3.verify(G3 / "plan.json")  # g3's frozen prices are the ones its costs stage measured
    g1_plan = g1.verify(G1 / "plan.json")
    output.mkdir(parents=True, exist_ok=True)
    plan = {"schema": PLAN_SCHEMA, "experiment_variant": VARIANT, "frozen_at": datetime.now(timezone.utc).isoformat(),
            "pre_registration_commit": PRE_REGISTRATION_COMMIT, "bindings": _bindings(), "provenance": _provenance(),
            "config": g1_plan["config"], "protocol": g1_plan["protocol"], "categories": list(CATEGORIES),
            "restorations": list(RESTORATIONS), "statistics": list(gate.STATISTICS), "recogniser": gate.RECOGNISER,
            "axes": list(AXES), "severities": list(SEVERITIES),
            "population": "per source: clean, and lowlight and blur each at (3, 4, 5)[int(sha256('g4:severity:' + "
                          "axis + ':' + source_sha256), 16) % 3], with g1's degradation seeds",
            "review_target": REVIEW_TARGET, "tau_grid": list(g3.TAU_GRID), "modes": list(g3.MODES),
            "recalibration": "g3's logit shift per category, look size and restoration; validation under the g4 "
                             "population, weighted to the hold-out mix",
            "table_rule": "g3's: per recognised axis, best trimmed mean over training categories (highest dropped)",
            "screen": "frozen v5 inspection and research checks and restoration usefulness on calibration; stops only",
            "deployment_split": "first hex digit of sha256('cad3_g2:half:' + source_sha256) below 8",
            "holdout_mix": g1_plan["holdout_mix"], "holdout_sources": len(g1_plan["reserved_confirmation_hashes"])}
    atomic_write_json(output / "plan.json", plan)
    atomic_write_json(output / "status.json", {"status": "G4_PLANNED", "confirmation_evaluated": False})
    return plan


def verify(plan_path):
    from activevision.artifacts import sha256_file
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != PLAN_SCHEMA or tuple(plan["categories"]) != CATEGORIES:
        raise ValueError("not a g4 plan")
    for name, entry in plan["bindings"].items():
        if name == "spec":
            continue  # later dated notes may be added; the pre-registration commit is recorded
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"bound {name} changed")
    if _provenance() != plan["provenance"]:
        raise ValueError("exploration provenance scripts changed")
    if (plan_path.parent / "costs.json").exists():
        status = json.loads((plan_path.parent / "status.json").read_text())
        if sha256_file(plan_path.parent / "costs.json") != status.get("costs_sha256"):
            raise ValueError("costs changed after they were measured")
    return plan, g1.verify(Path(plan["bindings"]["g1_plan"]["path"]))


def recogniser(path=None):
    """The three-class recogniser, trained from the bound training-pool table (deterministic)."""
    table = pd.read_csv(path or RECOGNISER_TABLE)
    if len(table) != len(CATEGORIES) * TABLE_SOURCES * len(TABLE_CONDITIONS) \
            or set(zip(table.axis, table.severity.astype(int))) != set(TABLE_CONDITIONS):
        raise ValueError("unexpected recogniser table")
    return gate.train_recogniser(table)


def costs(plan_path=None):
    """The gate's price, by g3's interleaved method; every other price is bound from g1, g2 and g3."""
    import torch
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner
    plan_path = plan_path or OUTPUT / "plan.json"
    directory = plan_path.parent
    if (directory / "costs.json").exists():
        raise FileExistsError("g4 costs are measured once")
    verify(plan_path)
    if not torch.cuda.is_available():
        raise RuntimeError("prices are measured on the GPU")
    model = recogniser()
    call = gate.gate_call(gate.FastRecogniser(model))
    view = np.random.default_rng(0).integers(0, 255, (LOOK, LOOK, 3), dtype=np.uint8)  # g3's first draw
    runner = ClassifierRunner(BinaryClassifier("resnet18", pretrained=False), device="cuda")
    runner.warmup(LOOK)
    batch = torch.zeros(1, 3, LOOK, LOOK)

    def unit_round():
        start = time.perf_counter()
        for _ in range(g3.PRICE_ITERATIONS):
            runner.predict(batch)
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / g3.PRICE_ITERATIONS

    def gate_round():
        start = time.perf_counter()
        for _ in range(g3.PRICE_ITERATIONS):
            call(view)
        return (time.perf_counter() - start) / g3.PRICE_ITERATIONS

    for _ in range(20):
        call(view)
    gate_price, gate_rounds, gate_unit = g3._interleaved(unit_round, gate_round)
    data = {"unit": f"resnet18 forward pass at {LOOK} px, batch 1", "gate": gate_price, "gate_rounds": gate_rounds,
            "gate_unit_seconds": gate_unit, "recogniser_classes": [str(c) for c in model.classes_],
            "interleaving": f"{g3.PRICE_ROUNDS} rounds of {g3.PRICE_ITERATIONS} iterations, median of per-round ratios",
            "gate_step": "statistics of a uint8 128 px view, then the vectorised recogniser",
            "bound_prices": "classical at 128 px: g1; classical at 512 px and task2: g3; second look: g2",
            "inputs": "random uint8, seed 0", "device": torch.cuda.get_device_name(),
            "measured_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(directory / "costs.json", data)
    atomic_write_json(directory / "status.json", {"status": "G4_COSTS_MEASURED", "plan_sha256": sha256_file(plan_path),
                                                  "costs_sha256": sha256_file(directory / "costs.json"),
                                                  "confirmation_evaluated": False})
    return data


def prices(directory=None):
    """g3's frozen prices (g1's classical at 128 px, g3's at 512 px and task2, g2's second look) with g4's gate."""
    own = json.loads(((directory or OUTPUT) / "costs.json").read_text())
    return {**g3.prices(G3), "gate": float(own["gate"])}


# --- run, fit --------------------------------------------------------------------------

def _runtime(plan_path):
    import torch
    from activevision.rl.config import load_rl_config
    plan, g1_plan = verify(plan_path)
    config, _, _ = load_rl_config(Path(plan["config"]))
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA unavailable; refusing silent long CPU work")
    return plan, g1_plan, config


def _implementation():
    from activevision.artifacts import sha256_file
    return {**g3._implementation(), "g4": sha256_file(Path(__file__))}


def _contract(plan_path):
    from activevision.artifacts import sha256_file
    return {"plan_sha256": sha256_file(plan_path), "costs_sha256": sha256_file(plan_path.parent / "costs.json"),
            "config_sha256": sha256_file(ROOT / g1.CONFIG), "implementation_sha256": _implementation()}


def run(plan_path=None):
    """Validation and development outcomes; never touches calibration or the hold-out."""
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.experiments.run_liveness import run_heartbeat
    plan_path = plan_path or OUTPUT / "plan.json"
    directory = plan_path.parent
    if not (directory / "costs.json").exists():
        raise ValueError("measure costs first")
    with run_heartbeat(directory):
        _, g1_plan, config = _runtime(plan_path)
        contract = _contract(plan_path)
        contract_path = directory / "runner_contract.json"
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError("runner or plan changed; use a new versioned experiment")
        atomic_write_json(contract_path, contract)
        ledgers = {}
        for split, pool in (("validation", "val"), ("development", "development")):
            w = _score_split(plan_path, config, split, lambda c, pool=pool: g1_plan["categories"][c][pool], directory)
            atomic_write_csv(directory / f"{split}_ledger.csv", w)
            ledgers[split] = sha256_file(directory / f"{split}_ledger.csv")
        status = {"status": "G4_DEVELOPMENT_READY", "plan_sha256": contract["plan_sha256"],
                  "costs_sha256": contract["costs_sha256"], "validation_ledger_sha256": ledgers["validation"],
                  "ledger_sha256": ledgers["development"], "confirmation_evaluated": False}
        atomic_write_json(directory / "status.json", status)
        return status


def _ready(plan_path, split):
    from activevision.artifacts import sha256_file
    plan, g1_plan = verify(plan_path)
    path = plan_path.parent / f"{split}_ledger.csv"
    if split in ("validation", "development"):
        status = json.loads((plan_path.parent / "status.json").read_text())
        key = "validation_ledger_sha256" if split == "validation" else "ledger_sha256"
        if status.get("status") != "G4_DEVELOPMENT_READY" or sha256_file(path) != status[key]:
            raise ValueError(f"{split} ledger is not ready or changed")
    w = pd.read_csv(path)
    validate_ledger(w, split)
    if set(w.source_sha256) & set(g1_plan["reserved_confirmation_hashes"]):
        raise ValueError(f"hold-out source found in {split} rows")
    return plan, g1_plan, w


def exploration_match(w, path):
    """Report-only: how closely the frozen runner reproduced the exploration's ledger of the same states."""
    if not Path(path).exists():
        return None
    old = pd.read_csv(path)
    if set(old.state_id) != set(w.state_id) or len(old) != len(w):
        return {"same_states": False}
    old = old.set_index("state_id").loc[w.state_id.to_numpy()]
    looks = [f"{r}@{s}|clean" for r in RESTORATIONS for s in SIZES]
    gap = np.abs(old[looks].to_numpy(float) - w[looks].to_numpy(float))
    statistics_gap = np.abs(old[list(gate.STATISTICS)].to_numpy(float) - gate.matrix(w))
    return {"same_states": True, "max_probability_gap": float(gap.max()), "mean_probability_gap": float(gap.mean()),
            "states_with_a_probability_gap": int((gap > 0).any(axis=1).sum()),
            "max_statistic_gap": float(statistics_gap.max())}


def fit(plan_path=None, output=None):
    import joblib
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    plan_path, output = plan_path or OUTPUT / "plan.json", output or POLICY
    if output.exists():
        raise FileExistsError("the g4 policy is fitted once")
    plan, _, validation = _ready(plan_path, "validation")
    _, _, development = _ready(plan_path, "development")
    protocol = load_voi_protocol(Path(plan["protocol"]))
    if protocol.cost_weight != COST_WEIGHT or protocol.target_risk != TARGET_RISK:
        raise ValueError("protocol cost weight or target risk differs from the pre-registered values")
    mix, costs_now = float(plan["holdout_mix"]), prices(plan_path.parent)
    maps = recalibration_maps(validation, mix)
    w = g3.recalibrated(development, maps)
    model = recogniser()
    g3.check_recogniser(model, w)
    record = g3.development_record(w, model, costs_now, mix)
    print(f"development: qualifies {record['qualifies']}, failed {record['failed']}", flush=True)
    output.mkdir(parents=True)
    atomic_write_json(output / "recalibration.json", {"maps": maps, "mix": mix})
    report_only = {"axis_accuracy": float((model.predict(gate.matrix(w)) == w.axis.to_numpy()).mean()),
                   "exploration_match": {split: exploration_match(frame, ROOT / EXPLORATION_LEDGERS / f"{split}_ledger.csv")
                                         for split, frame in (("validation", validation), ("development", development))}}
    atomic_write_json(output / "selection.json", {"record": record, "rules": g1._rules(), "review_target": REVIEW_TARGET,
                                                  "costs": costs_now, "holdout_mix": mix, "report_only": report_only})
    base = {"schema": POLICY_SCHEMA, "plan_sha256": sha256_file(plan_path),
            "validation_ledger_sha256": sha256_file(plan_path.parent / "validation_ledger.csv"),
            "ledger_sha256": sha256_file(plan_path.parent / "development_ledger.csv"),
            "costs_sha256": sha256_file(plan_path.parent / "costs.json"),
            "recalibration_sha256": sha256_file(output / "recalibration.json"),
            "selection_sha256": sha256_file(output / "selection.json"), "holdout_rows_used": 0}
    if not record["qualifies"]:
        atomic_write_json(output / "policy.json", {**base, "status": "DEVELOPMENT_NO_GO", "failed": record["failed"]})
        return {"status": "DEVELOPMENT_NO_GO", "failed": record["failed"], "record": record}
    final = g3.TablePolicy.fit(w, model, costs_now)
    cascade = g3.Fixed.fit(w, costs_now)
    folds = {c: g3.TablePolicy.fit(w[w.category != c], model, costs_now) for c in CATEGORIES}
    joblib.dump({"policy": final, "cascade": cascade, "folds": folds}, output / "policy.joblib")
    policy = {**base, "status": "DEVELOPMENT_POLICY_CHOSEN", "table": final.table, "cascade": list(cascade.choice),
              "fold_tables": {c: f.table for c, f in folds.items()}, "costs": costs_now, "cost_weight": COST_WEIGHT,
              "policy_joblib_sha256": sha256_file(output / "policy.joblib"),
              "report_only_in_sample": g3.evaluate(w, final.apply(w, costs_now), cascade.apply(w, costs_now),
                                                   costs_now, mix),
              "calibration_evaluated": False, "confirmation_evaluated": False}
    atomic_write_json(output / "policy.json", policy)
    return {"status": policy["status"], "table": final.table, "record": record}


def load_policy(directory=None):
    import joblib
    from activevision.artifacts import sha256_file
    directory = directory or POLICY
    policy = json.loads((directory / "policy.json").read_text())
    if policy.get("schema") != POLICY_SCHEMA or policy.get("status") != "DEVELOPMENT_POLICY_CHOSEN":
        raise ValueError("no chosen g4 policy")
    for name, key in (("selection.json", "selection_sha256"), ("policy.joblib", "policy_joblib_sha256"),
                      ("recalibration.json", "recalibration_sha256")):
        if sha256_file(directory / name) != policy[key]:
            raise ValueError(f"{name} changed after fitting")
    maps = json.loads((directory / "recalibration.json").read_text())["maps"]
    return policy, joblib.load(directory / "policy.joblib"), maps


# --- calibration, screen, seal, confirmation ---------------------------------------------

def calibrate(plan_path=None, policy_dir=None):
    """Calibration outcomes and the review threshold; never touches the hold-out."""
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.decision.selective_exact import fit_exact_selective_threshold
    from activevision.experiments.run_liveness import run_heartbeat
    plan_path, policy_dir = plan_path or OUTPUT / "plan.json", policy_dir or POLICY
    policy, bundle, maps = load_policy(policy_dir)
    directory = plan_path.parent
    if (policy_dir / "review.json").exists():
        raise FileExistsError("the review threshold is fitted once")
    with run_heartbeat(directory):
        plan, g1_plan, config = _runtime(plan_path)
        if json.loads((directory / "runner_contract.json").read_text()) != _contract(plan_path):
            raise ValueError("runner changed since development outcomes")
        w = _score_split(plan_path, config, "calibration", lambda c: g1_plan["categories"][c]["calibration"], directory)
        atomic_write_csv(directory / "calibration_ledger.csv", w)
    _, _, w = _ready(plan_path, "calibration")
    w = g3.recalibrated(w, maps)
    g3.check_recogniser(bundle["policy"].model, w)
    costs_now = policy["costs"]
    applied = bundle["policy"].apply(w, costs_now)
    threshold, tested = fit_exact_selective_threshold(applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy(),
                                                      target_risk=REVIEW_TARGET, delta=DELTA)
    review = {"status": g1.review_status(threshold), "target_risk": REVIEW_TARGET, "protocol_target_risk": TARGET_RISK,
              "delta": DELTA, "supported": threshold is not None, "min_calibration_coverage": g1.MIN_CALIBRATION_COVERAGE,
              "threshold": threshold.as_dict() if threshold else None, "tested": tested,
              "calibration_ledger_sha256": sha256_file(directory / "calibration_ledger.csv"),
              "calibration_states": int(len(w))}
    atomic_write_json(policy_dir / "review.json", review)
    return review


def verdict(metrics, folds, risk, rules, min_sources=None):
    result = g1.verdict(metrics, folds, risk, rules, min_sources)
    return {**result, "status": result["status"].replace("CAD3_G1_", "CAD3_G4_")}


def screen_decision(metrics, folds, risk, rules, min_sources=None):
    """The frozen v5 gate's inspection and research checks, and restoration usefulness; deployment is not screened
    (the review threshold was fitted on these states)."""
    from activevision.decision.gates import DEPLOYMENT_CHECKS
    result = verdict(metrics, folds, risk, rules, min_sources)
    checks = [c for c in result["checks"] if c["name"] not in DEPLOYMENT_CHECKS]
    useful = bool(metrics["restoration_useful"])
    failed = [c["name"] for c in checks if not c["passed"]] + ([] if useful else ["restoration_useful"])
    return {"status": SCREEN_NO_GO if failed else SCREEN_PASS, "failed": failed, "checks": checks,
            "restoration_useful": useful, "not_screened": sorted(DEPLOYMENT_CHECKS)}


def screen(plan_path=None, policy_dir=None):
    """The calibration screen: the fitted objects as they are, on calibration; it can only stop g4."""
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.selective import SelectiveThreshold
    from activevision.decision.selective_exact import evaluate_threshold
    plan_path, policy_dir = plan_path or OUTPUT / "plan.json", policy_dir or POLICY
    if (policy_dir / "screen.json").exists():
        raise FileExistsError("the calibration screen runs once")
    review = json.loads((policy_dir / "review.json").read_text())
    if review.get("status") != "CALIBRATION_PASS":
        raise ValueError("calibration did not pass; the hold-out stays unread")
    policy, bundle, maps = load_policy(policy_dir)
    plan, _, w = _ready(plan_path, "calibration")
    if sha256_file(plan_path.parent / "calibration_ledger.csv") != review["calibration_ledger_sha256"]:
        raise ValueError("calibration ledger changed after the review threshold")
    protocol = load_voi_protocol(Path(plan["protocol"]))
    w = g3.recalibrated(w, maps)
    g3.check_recogniser(bundle["policy"].model, w)
    costs_now, mix = policy["costs"], float(plan["holdout_mix"])
    applied, cascade = bundle["policy"].apply(w, costs_now), bundle["cascade"].apply(w, costs_now)
    metrics = g3.evaluate(w, applied, cascade, costs_now, mix)
    folds = {c: float(bundle["folds"][c].apply(w[w.category == c], costs_now).utility.mean()) for c in CATEGORIES}
    risk = {"supported": True, **evaluate_threshold(SelectiveThreshold(**review["threshold"]),
                                                    applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy())}
    data = {**screen_decision(metrics, folds, risk, protocol.go_no_go, g1.MIN_SOURCES),
            "thresholds": "the frozen v5 gate's (protocol go_no_go), not the development margins",
            "category_folds": folds, "metrics": metrics, "calibration_risk_in_sample": risk,
            "calibration_ledger_sha256": review["calibration_ledger_sha256"],
            "review_sha256": sha256_file(policy_dir / "review.json"),
            "policy_refitted": False, "thresholds_retuned": False, "holdout_rows_used": 0}
    atomic_write_json(policy_dir / "screen.json", data)
    return data


def seal(plan_path=None, policy_dir=None, output=None):
    """Bind everything the confirmation uses; reads neither hold-out labels nor outcomes."""
    from activevision.artifacts import atomic_write_json, sha256_file
    plan_path, policy_dir, output = plan_path or OUTPUT / "plan.json", policy_dir or POLICY, output or SEAL
    if output.exists():
        raise FileExistsError("the g4 seal is written once")
    review = json.loads((policy_dir / "review.json").read_text())
    if review.get("status") != "CALIBRATION_PASS":
        raise ValueError("calibration did not pass; the hold-out stays unread")
    screened = json.loads((policy_dir / "screen.json").read_text()) if (policy_dir / "screen.json").exists() else {}
    if screened.get("status") != SCREEN_PASS:
        raise ValueError("the calibration screen did not pass; the hold-out stays unread")
    policy, _, _ = load_policy(policy_dir)
    plan, g1_plan = verify(plan_path)
    directory = plan_path.parent
    files = {"plan": plan_path, "manifest": Path(g1_plan["holdout"]["manifest"]["path"]),
             "labels": Path(g1_plan["holdout"]["labels"]["path"]), "record": G1 / "holdout" / "record.json",
             "costs": directory / "costs.json", "validation_ledger": directory / "validation_ledger.csv",
             "development_ledger": directory / "development_ledger.csv",
             "calibration_ledger": directory / "calibration_ledger.csv", "runner_contract": directory / "runner_contract.json",
             "policy": policy_dir / "policy.json", "policy_bundle": policy_dir / "policy.joblib",
             "recalibration": policy_dir / "recalibration.json", "selection": policy_dir / "selection.json",
             "review": policy_dir / "review.json", "screen": policy_dir / "screen.json",
             "protocol": Path(plan["protocol"]), "config": Path(plan["config"]),
             **{name: Path(entry["path"]) for name, entry in plan["bindings"].items() if name != "spec"}}
    if sha256_file(files["calibration_ledger"]) != review["calibration_ledger_sha256"] \
            or sha256_file(files["review"]) != screened["review_sha256"]:
        raise ValueError("calibration ledger or review changed after the screen")
    data = {"schema": SEAL_SCHEMA, "files": {k: {"path": str(Path(p).resolve()), "sha256": sha256_file(Path(p))}
                                             for k, p in files.items()},
            "implementation_sha256": _implementation(), "provenance": _provenance(),
            "source_hashes": g1_plan["reserved_confirmation_hashes"], "holdout_mix": float(plan["holdout_mix"]),
            "min_sources": g1.MIN_SOURCES, "table": policy["table"], "cascade": policy["cascade"],
            "review_threshold": review["threshold"], "scope": "cad3_holdout_not_other_datasets",
            "confirmation_evaluated": False, "ppo_authorized": False, "deployment_authorized": False}
    atomic_write_json(output, data)
    return data


def load_seal(path=None):
    from activevision.artifacts import sha256_file
    data = json.loads((path or SEAL).read_text())
    if data.get("schema") != SEAL_SCHEMA:
        raise ValueError("not a g4 seal")
    for name, entry in data["files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    if _implementation() != data["implementation_sha256"] or _provenance() != data["provenance"]:
        raise ValueError("implementation changed after sealing")
    return data


def earlier_attempts(registries=None):
    """Hold-out attempts recorded by g1, g2 or g3; g4 is the first and only read of the 3CAD hold-out."""
    return [str(p) for r in (registries or EARLIER_REGISTRIES) for p in sorted((ROOT / r).glob("attempt-*.json"))]


def confirm(seal_path=None, output=None, registry=None, authorize=False):
    if not authorize:
        raise ValueError("the one confirmation requires --authorize-confirmation")
    if earlier_attempts():
        raise ValueError("an earlier 3CAD design recorded a hold-out attempt; g4 cannot be its first read")
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.decision.confirmation_attempts import reserve_attempt
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.selective import SelectiveThreshold
    from activevision.decision.selective_exact import evaluate_threshold
    from activevision.experiments.run_liveness import run_heartbeat

    seal_path, output, registry = seal_path or SEAL, output or CONFIRMATION, registry or REGISTRY
    data = load_seal(seal_path)
    if output.exists():
        raise FileExistsError("the g4 confirmation runs once")
    plan_path = Path(data["files"]["plan"]["path"])
    policy_dir = Path(data["files"]["policy"]["path"]).parent
    policy, bundle, maps = load_policy(policy_dir)
    review = json.loads((policy_dir / "review.json").read_text())
    protocol = load_voi_protocol(Path(data["files"]["protocol"]["path"]))
    attempt = {"sources": data["source_hashes"], "model_hash": data["files"]["policy_bundle"]["sha256"],
               "protocol_hash": data["files"]["protocol"]["sha256"], "seal_hash": sha256_file(seal_path)}
    output.mkdir(parents=True)
    with run_heartbeat(output):
        reserve_attempt(registry, **attempt, stage="generation")  # before any hold-out image is opened
        _, _, config = _runtime(plan_path)
        manifest = pd.read_csv(data["files"]["manifest"]["path"])
        labels = pd.read_csv(data["files"]["labels"]["path"]).set_index("source_sha256")
        if set(manifest.source_sha256) != set(data["source_hashes"]):
            raise ValueError("manifest does not match the sealed hold-out")

        def sources_for(category):
            part = manifest[manifest.category == category]
            return [{"path": r.path, "source_sha256": r.source_sha256, "label": int(labels.loc[r.source_sha256, "label"])}
                    for r in part.itertuples()]
        w = _score_split(plan_path, config, "holdout", sources_for, output)
        atomic_write_csv(output / "holdout_ledger.csv", w)
        event = reserve_attempt(registry, **attempt, stage="evaluation")
        w = g3.recalibrated(w, maps)
        g3.check_recogniser(bundle["policy"].model, w)
        costs_now, mix = policy["costs"], data["holdout_mix"]
        applied, cascade = bundle["policy"].apply(w, costs_now), bundle["cascade"].apply(w, costs_now)
        metrics = g3.evaluate(w, applied, cascade, costs_now, mix)
        folds = {c: float(bundle["folds"][c].apply(w[w.category == c], costs_now).utility.mean()) for c in CATEGORIES}
        risk = {"supported": True, **evaluate_threshold(SelectiveThreshold(**review["threshold"]),
                                                        applied.final_correct.to_numpy(),
                                                        1 - applied.final_conf.to_numpy())}
        result = {"schema": "cad3_g4_result_v1", "seal_sha256": attempt["seal_hash"],
                  **verdict(metrics, folds, risk, protocol.go_no_go, data["min_sources"]),
                  "metrics": metrics, "category_folds": folds, "risk": risk,
                  "bootstrap": g1.bootstrap(applied, cascade), "attempt": event, "evaluation_context": event["context"],
                  "ledger_sha256": sha256_file(output / "holdout_ledger.csv"),
                  "policy_refitted": False, "thresholds_retuned": False}
        atomic_write_csv(output / "applied.csv", applied)
        atomic_write_json(output / "result.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("plan", "costs", "run", "fit", "calibrate", "screen", "seal"):
        sub.add_parser(name)
    s = sub.add_parser("confirm")
    s.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    stages = {"plan": write_plan, "costs": costs, "run": run, "fit": fit, "calibrate": calibrate, "screen": screen}
    if args.stage in stages:
        result = stages[args.stage]()
    elif args.stage == "seal":
        result = {k: v for k, v in seal().items() if k != "source_hashes"}
    else:
        result = confirm(authorize=args.authorize_confirmation)
    print(json.dumps(result, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
