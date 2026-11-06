"""Restoration r1: gated classical and GAN restoration on 10 unused MVTec categories.

Spec: docs/superpowers/specs/2026-11-06-mvtec-restoration-r1-design.md.

- ``prepare`` derives the plan from expanded calibration v1. It holds out 22 normal
  and 8 anomalous never-scored sources per category.
- ``run`` retrains each classifier without the hold-out and generates development
  outcomes.
- ``fit`` chooses the harm penalty out of fold and fits the gate.
- ``seal`` binds everything before any hold-out outcome exists.
- ``confirm`` reserves exposure, generates hold-out outcomes and applies the gate once.
- ``describe-diffusion`` measures SD-Turbo after the seal. It is descriptive only.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
VARIANT = "mvtec_restoration_r1"
PARENT = Path("outputs/expanded_calibration_v1/plan.json")
OUTPUT = Path("outputs/restoration_r1")
GATE = Path("outputs/restoration_r1_gate")
SEAL = Path("outputs/restoration_r1_seal.json")
CONFIRMATION = Path("outputs/restoration_r1_confirmation")
REGISTRY = Path("artifacts/restoration_attempts_r1")
TIER_COSTS = Path("outputs/mvtec/tier_costs.json")
ESRGAN_WEIGHTS = Path("weights/RealESRGAN_x4.pth")
CATEGORIES = ("bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
              "metal_nut", "transistor", "wood")
HOLDOUT_NORMALS = 22
HOLDOUT_ANOMALIES = 8
AXES = ("blur", "downsample", "noise", "jpeg", "lowlight")
CONDITIONS = (("clean", 0),) + tuple((axis, severity) for axis in AXES for severity in (2, 4))
VIEW = 128
COST_WEIGHT = 0.05
CLASSICAL = {"classical:clahe": ("clahe",), "classical:unsharp": ("unsharp",),
             "classical:bilateral": ("bilateral",), "classical:default": ("clahe", "unsharp", "bilateral")}
ACTIONS = ("stop", *CLASSICAL, "esrgan")
RESTORE_ACTIONS = ACTIONS[1:]
FEATURES = ("before_prob", "before_confidence", "before_entropy", "luma_mean", "luma_std",
            "log_laplacian_var", "noise_mad", "blockiness")
LAMBDAS = (0., .5, 1., 2., 3.)
FOLDS = 5
MAX_HARM_AT_HALF_ANOMALOUS = .05
MIN_OOF_GAIN = .015
MIN_OOF_RESTORE_RATE = .05
HOLDOUT_ANOMALY_SHARE = HOLDOUT_ANOMALIES / (HOLDOUT_NORMALS + HOLDOUT_ANOMALIES)
MIN_SOURCES = len(CATEGORIES) * (HOLDOUT_NORMALS + HOLDOUT_ANOMALIES)
GATE_CHECKS = {"gain_over_stop": .01, "harmful_action_rate": .10, "restoration_harm_reduction": .25,
               "restoration_rate": .03, "min_restorations_per_category": 3}
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261106
GATE_SCHEMA = "restoration_r1_gate_v1"
SEAL_SCHEMA = "restoration_r1_seal_v1"


def _rank(source_sha256):
    return hashlib.sha256(f"{VARIANT}:{source_sha256}".encode()).hexdigest()


def degradation_seed(source_sha256, axis, severity):
    return int(hashlib.sha256(f"r1:{source_sha256}:{axis}:{severity}".encode()).hexdigest()[:8], 16)


def state_id(source_sha256, axis, severity):
    return f"{source_sha256}:{axis}:{severity}"


# --- plan ---------------------------------------------------------------------------

def split_category(splits):
    """Hold out never-scored sources; re-split the rest for the classifier; keep development."""
    pool = splits["train"] + splits["val"]
    holdout = []
    for label, count in ((0, HOLDOUT_NORMALS), (1, HOLDOUT_ANOMALIES)):
        ranked = sorted((r for r in pool if r["label"] == label and not r.get("synthetic")),
                        key=lambda r: _rank(r["source_sha256"]))
        if len(ranked) < count:
            raise ValueError("too few never-scored sources for the hold-out")
        holdout.extend(ranked[:count])
    held = {r["source_sha256"] for r in holdout}
    rest = [r for r in pool if r["source_sha256"] not in held]
    result = {"train": [], "val": [], "development": list(splits["calibration"])}
    for label in (0, 1):
        ranked = sorted((r for r in rest if r["label"] == label), key=lambda r: _rank(r["source_sha256"]))
        n_val = max(2, len(ranked) // 5)
        result["val"].extend(ranked[:n_val])
        result["train"].extend(ranked[n_val:])
    return result, holdout


def _scored_tables():
    tables = sorted((ROOT / "outputs/expanded_calibration_v1").glob("outcomes_*.csv"))
    tables += [ROOT / "outputs/expanded_calibration_v1/unified_action_ledger.csv",
               ROOT / "outputs/mvtec/unified_action_ledger.csv"]
    tables += sorted((ROOT / "outputs/mvtec").glob("restoration_outcomes_*.csv"))
    return [path for path in tables if path.is_file()]


def _normal_path(value):
    return os.path.normcase(os.path.abspath(str(value)))


def scored_sources(tables):
    """Hashes and paths of every source with an outcome row in ``tables``."""
    hashes, paths = set(), set()
    for path in tables:
        columns = pd.read_csv(path, nrows=0).columns
        use = [c for c in ("source_sha256", "sample_path") if c in columns]
        if not use:
            continue
        frame = pd.read_csv(path, usecols=use)
        if "source_sha256" in frame:
            hashes |= set(frame.source_sha256.dropna())
        if "sample_path" in frame:
            paths |= {_normal_path(p) for p in frame.sample_path.dropna().unique()}
    return hashes, paths


def derive(parent):
    categories, holdout = {}, []
    if set(parent["categories"]) != set(CATEGORIES):
        raise ValueError("parent plan does not hold the 10 expanded categories")
    for category in CATEGORIES:
        categories[category], held = split_category(parent["categories"][category])
        holdout.extend({**row, "category": category} for row in held)
    return categories, holdout


def confirmation_id(path):
    parts = Path(path).parts
    return "mvtec:" + "/".join(parts[parts.index("mvtec_raw") + 1:])


def prepare(parent_path=PARENT, output=OUTPUT):
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    if output.exists():
        raise FileExistsError("use a new versioned experiment directory")
    parent = json.loads(parent_path.read_text())
    categories, holdout = derive(parent)
    tables = _scored_tables()
    hashes, paths = scored_sources(tables)
    if any(r["source_sha256"] in hashes or _normal_path(r["path"]) in paths for r in holdout):
        raise ValueError("a hold-out source already has an outcome row")
    development = {r["source_sha256"] for splits in categories.values() for r in splits["development"]}
    if development & {r["source_sha256"] for r in holdout}:
        raise ValueError("hold-out overlaps development")
    output.mkdir(parents=True)
    held = output / "holdout"
    held.mkdir()
    manifest = pd.DataFrame({"confirmation_id": [confirmation_id(r["path"]) for r in holdout],
        "dataset_id": "mvtec_ad", "category": [r["category"] for r in holdout],
        "sample_path": [r["path"] for r in holdout], "source_sha256": [r["source_sha256"] for r in holdout]})
    atomic_write_csv(held / "manifest.csv", manifest)
    atomic_write_csv(held / "labels.csv", pd.DataFrame({"confirmation_id": manifest.confirmation_id,
                                                        "label": [r["label"] for r in holdout]}))
    atomic_write_json(held / "record.json", {"schema": "restoration_r1_holdout_record_v1",
        "status": "COMPUTED_NEVER_SCORED_NOT_CUSTODIAN_ATTESTATION", "prior_outcome_rows": 0,
        "checked_tables": {str(p): sha256_file(p) for p in tables},
        "sources": [{"source_sha256": r["source_sha256"], "category": r["category"], "label": r["label"],
                     "prior_role": "expanded_v1_classifier_train_or_val"} for r in holdout]})
    plan = {"schema": "restoration_r1_plan_v1", "experiment_variant": VARIANT,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "parent_plan": str(parent_path.resolve()), "parent_plan_sha256": sha256_file(parent_path),
        "config": parent["config"], "categories": categories,
        "conditions": [list(c) for c in CONDITIONS], "actions": list(ACTIONS),
        "holdout": {name: str((held / f"{name}.{ext}").resolve()) for name, ext in
                    (("manifest", "csv"), ("labels", "csv"), ("record", "json"))},
        "reserved_confirmation_hashes": sorted(manifest.source_sha256)}
    atomic_write_json(output / "plan.json", plan)
    verify(output / "plan.json")
    atomic_write_json(output / "status.json", {"status": "R1_RESERVED_NOT_TRAINED",
        "plan_sha256": sha256_file(output / "plan.json"), "holdout": len(manifest),
        "development": len(development)})
    return {"holdout": len(manifest), "development": len(development),
            "classifier": {c: {n: len(s[n]) for n in ("train", "val")} for c, s in categories.items()}}


def verify(path):
    from activevision.artifacts import sha256_file
    plan = json.loads(path.read_text())
    if plan.get("experiment_variant") != VARIANT:
        raise ValueError("not a restoration r1 plan")
    parent_path = Path(plan["parent_plan"])
    if sha256_file(parent_path) != plan["parent_plan_sha256"]:
        raise ValueError("parent plan changed")
    categories, holdout = derive(json.loads(parent_path.read_text()))
    if plan["categories"] != categories:
        raise ValueError("plan does not match the deterministic r1 split")
    if plan["reserved_confirmation_hashes"] != sorted(r["source_sha256"] for r in holdout):
        raise ValueError("hold-out changed")
    labels = pd.read_csv(plan["holdout"]["labels"]).set_index("confirmation_id").label.to_dict()
    if labels != {confirmation_id(r["path"]): r["label"] for r in holdout}:
        raise ValueError("hold-out labels mismatch")
    return plan


# --- images, features and outcomes -------------------------------------------------

def degraded_view(image, source_sha256, axis, severity):
    import cv2
    from activevision.data.degrade import degrade, resolution_scale
    if severity:
        image = degrade(image, axis, severity, degradation_seed(source_sha256, axis, severity),
                        scale=resolution_scale(min(image.shape[:2]), VIEW))
    return cv2.resize(image, (VIEW, VIEW), interpolation=cv2.INTER_AREA)


def view_features(view):
    """Pre-action image statistics; nothing here knows the axis or severity."""
    import cv2
    gray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY).astype(np.float32)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    across = np.abs(np.diff(gray, axis=1))
    down = np.abs(np.diff(gray, axis=0))
    boundary = np.concatenate([across[:, 7::8].ravel(), down[7::8, :].ravel()]).mean()
    inside = np.concatenate([np.delete(across, np.s_[7::8], axis=1).ravel(),
                             np.delete(down, np.s_[7::8], axis=0).ravel()]).mean()
    return {"luma_mean": float(gray.mean() / 255), "luma_std": float(gray.std() / 255),
            "log_laplacian_var": float(np.log(laplacian.var() + 1e-6)),
            "noise_mad": float(np.median(np.abs(laplacian)) / 255),
            "blockiness": float(boundary / (inside + 1e-6))}


def costs(path=TIER_COSTS):
    tiers = json.loads(path.read_text())["tier_costs"]
    return {"stop": 0.0, **{key: tiers["CLASSICAL"] + 1.0 for key in CLASSICAL},
            "esrgan": tiers["SUPER_RESOLUTION"] + 1.0}


def outcome_rows(state, label, probs, calibration, prices):
    """One row per action from the calibrated classifier outputs on each view."""
    calibrated = calibration.apply(np.asarray([probs[a] for a in ACTIONS], dtype=float))
    predicted = calibration.predict(np.asarray([probs[a] for a in ACTIONS], dtype=float))
    before_correct = int(predicted[0] == label)
    p = float(np.clip(calibrated[0], 1e-7, 1 - 1e-7))
    shared = {**state, "label": int(label), "before_prob": float(calibrated[0]),
              "before_confidence": float(max(calibrated[0], 1 - calibrated[0])),
              "before_entropy": float(-(p * np.log(p) + (1 - p) * np.log(1 - p))),
              "before_correct": before_correct}
    rows = []
    for index, action in enumerate(ACTIONS):
        after_correct = int(predicted[index] == label)
        reduction = after_correct - before_correct
        rows.append({**shared, "action_key": action, "after_prob": float(calibrated[index]),
            "after_correct": after_correct, "risk_reduction": reduction,
            "helpful": int(reduction > 0), "harmful": int(reduction < 0),
            "incremental_cost": prices[action],
            "expected_utility": reduction - COST_WEIGHT * prices[action]})
    return rows


class Restorers:
    def __init__(self, device):
        from activevision.restoration.classical import ClassicalRestorer
        from activevision.restoration.superres import SuperResolutionRestorer
        self.classical = {key: ClassicalRestorer(operations=ops) for key, ops in CLASSICAL.items()}
        self.esrgan = SuperResolutionRestorer(ROOT / ESRGAN_WEIGHTS, device=device)

    def views(self, view):
        result = {"stop": view}
        for key, restorer in self.classical.items():
            result[key] = restorer.restore(view).image
        result["esrgan"] = self.esrgan.restore(view).image
        return result


def _classify(runner, views):
    import cv2
    import torch
    from activevision.data.mvtec import to_tensor
    batch = torch.stack([to_tensor(cv2.resize(v, (VIEW, VIEW), interpolation=cv2.INTER_AREA)) for v in views])
    return runner.predict(batch).prob


def generate(runner, calibration, restorers, sources, category, split, prices):
    from activevision.data.mvtec import load_image
    rows = []
    for source in sources:
        image = load_image(Path(source["path"]))
        for axis, severity in CONDITIONS:
            view = degraded_view(image, source["source_sha256"], axis, severity)
            views = restorers.views(view)
            probs = dict(zip(ACTIONS, _classify(runner, [views[a] for a in ACTIONS])))
            state = {"category": category, "protocol_split": split, "source_sha256": source["source_sha256"],
                     "sample_path": source["path"], "axis": axis, "severity": severity,
                     "state_id": state_id(source["source_sha256"], axis, severity), **view_features(view)}
            rows.extend(outcome_rows(state, source["label"], probs, calibration, prices))
    return pd.DataFrame(rows)


# --- classifiers -------------------------------------------------------------------

def checkpoint_path(directory, category):
    return directory / f"classifier_{category}.pt"


def _samples(rows):
    from activevision.data.splits import Sample
    return [Sample(**{k: v for k, v in row.items() if k != "source_sha256"}) for row in rows]


def train_category(directory, plan, category, config, plan_hash):
    import torch
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.calibration import fit_calibration
    from activevision.data.mvtec import load_image
    from activevision.data.splits import SplitManifest
    from activevision.experiments.train_baseline import class_weights, make_loader
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner, train_classifier
    from activevision.seeding import set_seed

    splits = plan["categories"][category]
    manifest = SplitManifest(category, 0, _samples(splits["train"]), _samples(splits["val"]), [])
    set_seed(0)
    model = BinaryClassifier(config.backbone, pretrained=config.pretrained, allow_random_fallback=False)
    print(f"Training {category}: {len(manifest.train)} train, {len(manifest.val)} validation", flush=True)
    history = train_classifier(model, make_loader(manifest.train, config, shuffle=True, augment=True, seed=0),
        make_loader(manifest.val, config, seed=0), epochs=config.epochs, learning_rate=config.learning_rate,
        weight_decay=config.weight_decay, device=config.device, class_weights=class_weights(manifest),
        resolution_choices=(64, 96, 128))
    runner = ClassifierRunner(model, device=config.device)
    labels, probs = [], []
    for row in splits["val"]:
        image = load_image(Path(row["path"]))
        views = [degraded_view(image, row["source_sha256"], a, s) for a, s in CONDITIONS]
        probs.extend(_classify(runner, views))
        labels.extend([row["label"]] * len(views))
    calibration = fit_calibration(np.asarray(labels), np.asarray(probs)).to_dict()
    path = checkpoint_path(directory, category)
    temporary = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "backbone": config.backbone, "seed": 0,
                "calibration": calibration, "calibration_scope": "pooled_over_r1_conditions"}, temporary)
    os.replace(temporary, path)
    atomic_write_json(path.with_suffix(".json"), {"plan_sha256": plan_hash, "checkpoint_sha256": sha256_file(path),
                                                  "training_history": history})


def load_classifier(directory, category, plan_hash, device):
    import torch
    from activevision.artifacts import sha256_file
    from activevision.calibration import Calibration
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner
    path = checkpoint_path(directory, category)
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt["plan_sha256"] != plan_hash or receipt["checkpoint_sha256"] != sha256_file(path):
        raise ValueError(f"classifier binding mismatch: {category}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = BinaryClassifier(state["backbone"], pretrained=False)
    model.load_state_dict(state["state_dict"])
    return ClassifierRunner(model, device=device), Calibration.from_dict(state["calibration"])


def classifier_hashes(directory):
    from activevision.artifacts import sha256_file
    return {c: sha256_file(checkpoint_path(directory, c)) for c in CATEGORIES}


def run(plan_path=OUTPUT / "plan.json", authorize_training=False):
    if not authorize_training:
        raise ValueError("run requires --authorize-training")
    import torch
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.experiments.run_liveness import run_heartbeat
    from activevision.rl.config import load_rl_config

    directory = plan_path.parent
    with run_heartbeat(directory):
        plan = verify(plan_path)
        plan_hash = sha256_file(plan_path)
        contract = {"plan_sha256": plan_hash, "runner_sha256": sha256_file(Path(__file__)),
                    "tier_costs_sha256": sha256_file(ROOT / TIER_COSTS), "esrgan_sha256": sha256_file(ROOT / ESRGAN_WEIGHTS)}
        contract_path = directory / "runner_contract.json"
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError("runner or plan changed; use a new versioned experiment")
        atomic_write_json(contract_path, contract)
        config, _, _ = load_rl_config(Path(plan["config"]))
        if config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("configured CUDA unavailable; refusing silent long CPU training")
        prices = costs(ROOT / TIER_COSTS)
        restorers = Restorers(config.device)
        for category in CATEGORIES:
            block = directory / f"development_{category}.csv"
            if block.exists() and block.with_suffix(".json").exists():
                continue
            if not checkpoint_path(directory, category).with_suffix(".json").exists():
                train_category(directory, plan, category, config, plan_hash)
            runner, calibration = load_classifier(directory, category, plan_hash, config.device)
            table = generate(runner, calibration, restorers, plan["categories"][category]["development"],
                             category, "development", prices)
            atomic_write_csv(block, table)
            atomic_write_json(block.with_suffix(".json"), {"plan_sha256": plan_hash, "csv_sha256": sha256_file(block),
                "checkpoint_sha256": sha256_file(checkpoint_path(directory, category))})
            print(f"Completed {category}: {len(table)} development rows", flush=True)
            del runner
            torch.cuda.empty_cache()
        ledger = pd.concat([pd.read_csv(directory / f"development_{c}.csv") for c in CATEGORIES], ignore_index=True)
        validate_rows(ledger)
        atomic_write_csv(directory / "development_ledger.csv", ledger)
        atomic_write_json(directory / "status.json", {"status": "R1_DEVELOPMENT_READY", "plan_sha256": plan_hash,
            "ledger_sha256": sha256_file(directory / "development_ledger.csv"),
            "classifiers": classifier_hashes(directory), "states": int(ledger.state_id.nunique()),
            "confirmation_evaluated": False})


def validate_rows(table):
    counts = table.groupby("state_id").action_key.agg(["size", "nunique"])
    if (counts["size"] != len(ACTIONS)).any() or (counts["nunique"] != len(ACTIONS)).any():
        raise ValueError("every state needs exactly one row per action")
    if table[list(FEATURES) + ["expected_utility"]].isna().any().any():
        raise ValueError("missing features or utilities")


# --- gate --------------------------------------------------------------------------

class ConstantHarm:
    """Harm model for an action whose training rows contain one class only."""

    def __init__(self, value):
        self.value = float(value)

    def predict_proba(self, features):
        return np.column_stack([np.full(len(features), 1 - self.value), np.full(len(features), self.value)])


def _boosting(kind, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor if kind == "regressor" else HistGradientBoostingClassifier
    return model(learning_rate=.06, max_iter=120, max_leaf_nodes=31, l2_regularization=1.0,
                 random_state=seed, early_stopping=False)


def fit_models(rows, seed=0):
    models = {}
    for action in RESTORE_ACTIONS:
        part = rows[rows.action_key == action]
        features = part[list(FEATURES)].to_numpy(dtype=float)
        utility = _boosting("regressor", seed).fit(features, part.expected_utility.to_numpy(dtype=float))
        harm = part.harmful.to_numpy(dtype=int)
        harm_model = (_boosting("classifier", seed).fit(features, harm) if len(np.unique(harm)) == 2
                      else ConstantHarm(harm.mean() if len(harm) else 0.0))
        models[action] = (utility, harm_model)
    return models


def select(models, rows, penalty):
    """The gate: per state, the best restoration score if above zero, else STOP."""
    stop = rows[rows.action_key == "stop"].set_index("state_id")
    features = stop[list(FEATURES)].to_numpy(dtype=float)
    scores = pd.DataFrame({action: utility.predict(features) - penalty * harm.predict_proba(features)[:, 1]
                           for action, (utility, harm) in models.items()}, index=stop.index)
    choice = scores.idxmax(axis=1).where(scores.max(axis=1) > 0, "stop")
    indexed = rows.set_index(["state_id", "action_key"])
    return indexed.loc[list(zip(choice.index, choice))].reset_index()


def evaluate(rows, selected):
    """Gate metrics on one population; every state counts once."""
    if len(selected) != rows.state_id.nunique():
        raise ValueError("selection must hold one action per state")
    restored = selected[selected.action_key != "stop"]
    candidates = rows[rows.action_key != "stop"]
    baseline_harm = float(candidates.harmful.mean())
    selected_harm = float(restored.harmful.mean()) if len(restored) else 0.0
    per_category = restored.groupby("category").size().reindex(sorted(rows.category.unique()), fill_value=0)
    stop_accuracy = float(rows[rows.action_key == "stop"].after_correct.mean())
    return {"states": int(len(selected)), "sources": int(selected.source_sha256.nunique()),
            "gain_over_stop": float(selected.expected_utility.mean()),
            "harmful_action_rate": float(selected.harmful.mean()),
            "restoration_rate": float(len(restored) / len(selected)),
            "min_restorations_per_category": int(per_category.min()),
            "baseline_restoration_harmful_rate": baseline_harm,
            "selected_restoration_harmful_rate": selected_harm,
            "selected_restoration_helpful_rate": float(restored.helpful.mean()) if len(restored) else 0.0,
            "selected_restoration_net_utility": float(restored.expected_utility.mean()) if len(restored) else 0.0,
            "restoration_harm_reduction": (1 - selected_harm / baseline_harm) if len(restored) and baseline_harm > 0 else 0.0,
            "accuracy": {"stop": stop_accuracy, "gate": float(selected.after_correct.mean())},
            "actions": {k: int(v) for k, v in selected.action_key.value_counts().items()}}


def usefulness(metrics):
    return (metrics["restoration_rate"] > 0 and metrics["selected_restoration_net_utility"] > 0
            and metrics["selected_restoration_helpful_rate"] > metrics["selected_restoration_harmful_rate"])


def reweighted(selected, column, share):
    per_source = selected.groupby("source_sha256").agg(value=(column, "mean"), label=("label", "first"))
    return float(share * per_source[per_source.label == 1].value.mean()
                 + (1 - share) * per_source[per_source.label == 0].value.mean())


def out_of_fold(rows):
    """Selections at every λ, from models fitted on the other source folds."""
    from sklearn.model_selection import GroupKFold
    stop = rows[rows.action_key == "stop"]
    picks = {penalty: [] for penalty in LAMBDAS}
    for fold, (train, _) in enumerate(GroupKFold(FOLDS).split(stop, groups=stop.source_sha256)):
        sources = set(stop.iloc[train].source_sha256)
        models = fit_models(rows[rows.source_sha256.isin(sources)], seed=fold)
        held = rows[~rows.source_sha256.isin(sources)]
        for penalty in LAMBDAS:
            picks[penalty].append(select(models, held, penalty))
    return {penalty: pd.concat(frames, ignore_index=True) for penalty, frames in picks.items()}


def choose_penalty(rows):
    records, chosen = [], None
    for penalty, selected in out_of_fold(rows).items():
        metrics = evaluate(rows, selected)
        record = {"lambda": penalty, **metrics,
                  "harm_at_half_anomalous": reweighted(selected, "harmful", .5),
                  "gain_at_holdout_mix": reweighted(selected, "expected_utility", HOLDOUT_ANOMALY_SHARE),
                  "useful": usefulness(metrics)}
        record["qualifies"] = bool(record["harm_at_half_anomalous"] <= MAX_HARM_AT_HALF_ANOMALOUS
            and record["gain_at_holdout_mix"] >= MIN_OOF_GAIN
            and record["restoration_rate"] >= MIN_OOF_RESTORE_RATE and record["useful"])
        records.append(record)
        if chosen is None and record["qualifies"]:
            chosen = penalty
    return chosen, records


def fit(plan_path=OUTPUT / "plan.json", output=GATE):
    import joblib
    from activevision.artifacts import atomic_write_json, sha256_file
    if output.exists():
        raise FileExistsError("the gate is fitted once")
    plan = verify(plan_path)
    status = json.loads((plan_path.parent / "status.json").read_text())
    ledger = plan_path.parent / "development_ledger.csv"
    if status.get("status") != "R1_DEVELOPMENT_READY" or sha256_file(ledger) != status["ledger_sha256"]:
        raise ValueError("development ledger is not ready or changed")
    rows = pd.read_csv(ledger)
    validate_rows(rows)
    if set(rows.source_sha256) & set(plan["reserved_confirmation_hashes"]):
        raise ValueError("hold-out source found in development rows")
    chosen, records = choose_penalty(rows)
    output.mkdir(parents=True)
    selection = {"lambdas": list(LAMBDAS), "folds": FOLDS, "chosen": chosen, "records": records,
                 "rules": {"max_harm_at_half_anomalous": MAX_HARM_AT_HALF_ANOMALOUS,
                           "min_gain_at_holdout_mix": MIN_OOF_GAIN, "min_restoration_rate": MIN_OOF_RESTORE_RATE,
                           "holdout_anomaly_share": HOLDOUT_ANOMALY_SHARE}}
    atomic_write_json(output / "selection.json", selection)
    if chosen is None:
        atomic_write_json(output / "gate.json", {"schema": GATE_SCHEMA, "status": "DEVELOPMENT_NO_GO",
            "plan_sha256": sha256_file(plan_path), "ledger_sha256": sha256_file(ledger)})
        return {"status": "DEVELOPMENT_NO_GO", "records": records}
    models = fit_models(rows, seed=0)
    joblib.dump(models, output / "models.joblib")
    development = evaluate(rows, select(models, rows, chosen))
    gate = {"schema": GATE_SCHEMA, "status": "DEVELOPMENT_GATE_CHOSEN", "lambda": chosen,
            "features": list(FEATURES), "actions": list(ACTIONS), "cost_weight": COST_WEIGHT,
            "plan_path": str(plan_path.resolve()), "plan_sha256": sha256_file(plan_path),
            "ledger_sha256": sha256_file(ledger), "models_sha256": sha256_file(output / "models.joblib"),
            "selection_sha256": sha256_file(output / "selection.json"),
            "in_sample_development": development, "confirmation_evaluated": False}
    atomic_write_json(output / "gate.json", gate)
    return {"status": gate["status"], "lambda": chosen, "records": records}


def load_gate(directory):
    import joblib
    from activevision.artifacts import sha256_file
    gate = json.loads((directory / "gate.json").read_text())
    if gate.get("schema") != GATE_SCHEMA or gate.get("status") != "DEVELOPMENT_GATE_CHOSEN":
        raise ValueError("no chosen r1 gate")
    if (sha256_file(directory / "models.joblib") != gate["models_sha256"]
            or sha256_file(directory / "selection.json") != gate["selection_sha256"]):
        raise ValueError("gate files changed")
    return gate, joblib.load(directory / "models.joblib")


# --- seal and confirmation ------------------------------------------------------------

def _implementation():
    from activevision.artifacts import sha256_file
    from activevision.data import degrade
    from activevision.restoration import classical, superres
    return {name: sha256_file(Path(module.__file__)) for name, module in
            (("degrade", degrade), ("classical", classical), ("superres", superres))} | {
            "r1": sha256_file(Path(__file__))}


def seal(gate_dir=GATE, output=SEAL):
    from activevision.artifacts import sha256_file
    from activevision.experiments.visa_joint_confirmation import immutable_json
    gate, _ = load_gate(gate_dir)
    plan_path = Path(gate["plan_path"])
    if sha256_file(plan_path) != gate["plan_sha256"]:
        raise ValueError("plan changed after the gate was fitted")
    plan = verify(plan_path)
    record = json.loads(Path(plan["holdout"]["record"]).read_text())
    if record["prior_outcome_rows"] != 0 or sorted(s["source_sha256"] for s in record["sources"]) != plan["reserved_confirmation_hashes"]:
        raise ValueError("hold-out record does not match the reserved sources")
    files = {name: {"path": str(Path(path).resolve()), "sha256": sha256_file(Path(path))} for name, path in (
        ("gate", gate_dir / "gate.json"), ("models", gate_dir / "models.joblib"),
        ("selection", gate_dir / "selection.json"), ("plan", plan_path),
        ("manifest", plan["holdout"]["manifest"]), ("labels", plan["holdout"]["labels"]),
        ("record", plan["holdout"]["record"]), ("config", plan["config"]),
        ("tier_costs", ROOT / TIER_COSTS), ("esrgan", ROOT / ESRGAN_WEIGHTS))}
    payload = {"schema": SEAL_SCHEMA, "files": files, "classifiers": classifier_hashes(plan_path.parent),
        "source_hashes": plan["reserved_confirmation_hashes"], "min_sources": MIN_SOURCES,
        "checks": GATE_CHECKS, "implementation_sha256": _implementation(),
        "scope": "held_out_mvtec_expanded_categories_restoration_only", "confirmation_evaluated": False,
        "publication_claim_authorized": False}
    immutable_json(output, payload)
    return payload


def load_seal(path):
    from activevision.artifacts import sha256_file
    data = json.loads(path.read_text())
    if data.get("schema") != SEAL_SCHEMA:
        raise ValueError("unsupported r1 seal")
    for name, value in data["files"].items():
        if sha256_file(Path(value["path"])) != value["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    if data["implementation_sha256"] != _implementation():
        raise ValueError("r1 runner changed after sealing")
    plan_path = Path(data["files"]["plan"]["path"])
    plan = verify(plan_path)
    if classifier_hashes(plan_path.parent) != data["classifiers"]:
        raise ValueError("sealed classifiers changed")
    return data, plan_path, plan


def verdict(metrics):
    checks = [
        {"name": "gain_over_stop", "actual": metrics["gain_over_stop"], "required": GATE_CHECKS["gain_over_stop"],
         "passed": metrics["gain_over_stop"] >= GATE_CHECKS["gain_over_stop"]},
        {"name": "harmful_action_rate", "actual": metrics["harmful_action_rate"],
         "required": GATE_CHECKS["harmful_action_rate"],
         "passed": metrics["harmful_action_rate"] <= GATE_CHECKS["harmful_action_rate"]},
        {"name": "restoration_harm_reduction", "actual": metrics["restoration_harm_reduction"],
         "required": GATE_CHECKS["restoration_harm_reduction"],
         "passed": metrics["restoration_rate"] > 0
         and metrics["restoration_harm_reduction"] >= GATE_CHECKS["restoration_harm_reduction"]},
        {"name": "restoration_rate", "actual": metrics["restoration_rate"], "required": GATE_CHECKS["restoration_rate"],
         "passed": metrics["restoration_rate"] >= GATE_CHECKS["restoration_rate"]},
        {"name": "min_restorations_per_category", "actual": metrics["min_restorations_per_category"],
         "required": GATE_CHECKS["min_restorations_per_category"],
         "passed": metrics["min_restorations_per_category"] >= GATE_CHECKS["min_restorations_per_category"]},
        {"name": "restoration_usefulness", "actual": usefulness(metrics), "required": True,
         "passed": usefulness(metrics)},
        {"name": "sources", "actual": metrics["sources"], "required": MIN_SOURCES,
         "passed": metrics["sources"] >= MIN_SOURCES},
    ]
    passed = all(check["passed"] for check in checks)
    return {"status": "RESTORATION_GO" if passed else "RESTORATION_NO_GO", "checks": checks,
            "restoration_claim_authorized": passed, "research_verdict_changed": False,
            "ppo_authorized": False, "deployment_authorized": False}


def bootstrap(rows, selected, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    per_source = selected.groupby("source_sha256").agg(gain=("expected_utility", "mean"), harm=("harmful", "mean"))
    rng = np.random.default_rng(seed)
    values = per_source.to_numpy()
    samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return {name: {"low": float(np.quantile(samples[:, i], .025)), "high": float(np.quantile(samples[:, i], .975))}
            for i, name in enumerate(per_source.columns)}


def confirm(seal_path=SEAL, output=CONFIRMATION, registry=REGISTRY, authorize=False):
    """The one sealed r1 confirmation: reserve, generate, select once, verdict."""
    if not authorize:
        raise ValueError("confirm requires --authorize-confirmation")
    import torch
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.decision.confirmation_attempts import reserve_attempt
    from activevision.experiments.run_liveness import run_heartbeat
    from activevision.rl.config import load_rl_config
    if (output / "result.json").exists():
        raise FileExistsError("r1 confirmation already evaluated; there is no second confirmation")
    output.mkdir(parents=True, exist_ok=True)
    with run_heartbeat(output):
        data, plan_path, plan = load_seal(seal_path)
        gate, models = load_gate(Path(data["files"]["gate"]["path"]).parent)
        seal_hash = sha256_file(seal_path)
        attempt = {"sources": data["source_hashes"], "model_hash": data["files"]["models"]["sha256"],
                   "protocol_hash": data["files"]["config"]["sha256"], "seal_hash": seal_hash}
        reserve_attempt(registry, **attempt, stage="generation")  # Before labels or outcomes are read.
        config, _, _ = load_rl_config(Path(plan["config"]))
        prices = costs(Path(data["files"]["tier_costs"]["path"]))
        restorers = Restorers(config.device)
        labels = pd.read_csv(data["files"]["labels"]["path"]).set_index("confirmation_id").label
        manifest = pd.read_csv(data["files"]["manifest"]["path"])
        frames = []
        for category in CATEGORIES:
            part = manifest[manifest.category == category]
            sources = [{"path": r.sample_path, "source_sha256": r.source_sha256,
                        "label": int(labels[r.confirmation_id])} for r in part.itertuples()]
            runner, calibration = load_classifier(plan_path.parent, category, data["files"]["plan"]["sha256"], config.device)
            frames.append(generate(runner, calibration, restorers, sources, category, "confirmation", prices))
            del runner
            torch.cuda.empty_cache()
        table = pd.concat(frames, ignore_index=True)
        validate_rows(table)
        ledger = output / "confirmation_ledger.csv"
        atomic_write_csv(ledger, table)
        event = reserve_attempt(registry, **attempt, stage="evaluation")
        selected = select(models, table, gate["lambda"])
        atomic_write_csv(output / "selected.csv", selected)
        metrics = evaluate(table, selected)
        result = {"status": f"R1_CONFIRMATION_{verdict(metrics)['status']}", "metrics": metrics,
                  "verdict": verdict(metrics), "bootstrap": bootstrap(table, selected), "attempt": event,
                  "seal_sha256": seal_hash, "ledger_sha256": sha256_file(ledger),
                  "selected_sha256": sha256_file(output / "selected.csv"), "lambda": gate["lambda"],
                  "gate_refitted": False, "scope": data["scope"]}
        atomic_write_json(output / "result.json", result)
    return result


def describe_diffusion(plan_path=OUTPUT / "plan.json", seal_path=SEAL, output=OUTPUT / "diffusion_descriptive.csv",
                       authorize=False):
    """SD-Turbo on development severity-4 states. Descriptive; runs only after the seal."""
    if not authorize:
        raise ValueError("describe-diffusion requires --authorize-diffusion")
    import torch
    from activevision.artifacts import atomic_write_csv, sha256_file
    from activevision.data.mvtec import load_image
    from activevision.restoration.diffusion import DEFAULT_REVISION, DiffusionConfig, DiffusionRestorer
    from activevision.rl.config import load_rl_config
    if not seal_path.exists():
        raise ValueError("the diffusion arm runs only after the gate is sealed")
    plan = verify(plan_path)
    plan_hash = sha256_file(plan_path)
    config, _, _ = load_rl_config(Path(plan["config"]))
    restorer = DiffusionRestorer(DiffusionConfig(device=config.device, keep_resident=True, revision=DEFAULT_REVISION))
    rows = []
    try:
        for category in CATEGORIES:
            runner, calibration = load_classifier(plan_path.parent, category, plan_hash, config.device)
            for source in plan["categories"][category]["development"]:
                image = load_image(Path(source["path"]))
                for axis in AXES:
                    view = degraded_view(image, source["source_sha256"], axis, 4)
                    restored = restorer.restore(view, seed=0)
                    raw = _classify(runner, [view, restored.image])
                    predicted = calibration.predict(np.asarray(raw, dtype=float))
                    before, after = int(predicted[0] == source["label"]), int(predicted[1] == source["label"])
                    rows.append({"category": category, "source_sha256": source["source_sha256"], "axis": axis,
                                 "severity": 4, "label": source["label"], "before_correct": before,
                                 "after_correct": after, "helpful": int(after > before), "harmful": int(after < before),
                                 "seconds": restored.seconds})
            del runner
            torch.cuda.empty_cache()
    finally:
        restorer.unload()
    table = pd.DataFrame(rows)
    atomic_write_csv(output, table)
    summary = table.groupby("axis")[["before_correct", "after_correct", "helpful", "harmful"]].mean()
    return {"states": len(table), "by_axis": summary.round(4).to_dict(orient="index")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare")
    sub.add_parser("verify")
    p = sub.add_parser("run")
    p.add_argument("--authorize-training", action="store_true")
    sub.add_parser("fit")
    sub.add_parser("seal")
    p = sub.add_parser("confirm")
    p.add_argument("--authorize-confirmation", action="store_true")
    p = sub.add_parser("describe-diffusion")
    p.add_argument("--authorize-diffusion", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        result = prepare()
    elif args.stage == "verify":
        result = {"holdout": len(verify(OUTPUT / "plan.json")["reserved_confirmation_hashes"])}
    elif args.stage == "run":
        result = run(authorize_training=args.authorize_training)
    elif args.stage == "fit":
        result = fit()
    elif args.stage == "seal":
        result = {"status": "SEALED", "sources": len(seal()["source_hashes"])}
    elif args.stage == "confirm":
        result = confirm(authorize=args.authorize_confirmation)
    else:
        result = describe_diffusion(authorize=args.authorize_diffusion)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
