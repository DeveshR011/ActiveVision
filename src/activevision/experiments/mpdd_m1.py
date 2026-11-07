"""MPDD m1: every research and deployment check on an untouched dataset.

Spec: docs/superpowers/specs/2026-11-07-mpdd-m1-design.md. Stages:

- ``prepare``: hash every image and freeze the hold-out, calibration, development and
  classifier pools by m1 rank;
- ``run``: train one classifier per category and generate development outcomes;
- ``fit``: choose λ out of fold on development;
- ``calibrate``: generate calibration outcomes and fit the review threshold;
- ``seal``: bind everything before any hold-out outcome exists;
- ``confirm``: the one-shot hold-out evaluation through the frozen v5 gate.

The policy never sees the category or the degradation. It decides whether to
restore from image statistics alone, then whether to re-inspect at 128 px from one
global confidence threshold.
"""

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.decision import restore_first as rf
from activevision.experiments import restoration_r1 as r1

ROOT = Path(__file__).resolve().parents[3]
VARIANT = "mpdd_m1"
DATA = Path("data/external/mpdd/MPDD")
OUTPUT = Path("outputs/mpdd_m1")
POLICY = Path("outputs/mpdd_m1_policy")
SEAL = Path("outputs/mpdd_m1_seal.json")
CONFIRMATION = Path("outputs/mpdd_m1_confirmation")
REGISTRY = Path("artifacts/mpdd_attempts_m1")
CONFIG = Path("configs/mvtec.yaml")
PROTOCOL = Path("configs/voi_protocol_v5.yaml")
TIER_COSTS = Path("outputs/mvtec/tier_costs.json")
CATEGORIES = ("bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes")
POOLS = ("holdout", "calibration", "development")
SHARES = {"holdout": (.20, .30), "calibration": (.10, .15), "development": (.20, .25)}  # (normal, anomalous)
CONDITIONS = r1.CONDITIONS
WORKING, LOOK, REINSPECT = 256, 64, 128
RESTORATIONS = ("none", *r1.CLASSICAL)
OUTCOME_KEYS = tuple(f"{r}@{s}" for r in RESTORATIONS for s in (LOOK, REINSPECT))
FIELDS = ("prob", "pred", "correct", "conf")
FEATURES = rf.IMAGE_FEATURES
COST_WEIGHT = .05
REINSPECT_COST = 1.0
TAU_GRID = (.5, .6, .7, .8, .9, .95, .99, 1.0)
LAMBDAS = (0., .5, 1., 2., 3.)
FOLDS = 5
MAX_HARM_AT_HALF = .05
MIN_GAIN_OVER_CASCADE_AT_MIX = .015
MIN_RESTORE_RATE = .05
MIN_HARM_REDUCTION = .25
MIN_LOCO_GAIN = .01
SYNTHETIC_POSITIVES = 60
DELTA = .05
MIN_SOURCES = 250
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 2000, 20261107
PLAN_SCHEMA, POLICY_SCHEMA, SEAL_SCHEMA = "mpdd_m1_plan_v1", "mpdd_m1_policy_v1", "mpdd_m1_seal_v1"


# --- population -------------------------------------------------------------------

def rank(source_sha256):
    return hashlib.sha256(f"{VARIANT}:{source_sha256}".encode()).hexdigest()


def share_count(share, n):
    return math.floor(share * n + .5)


def degradation_seed(source_sha256, axis, severity):
    return int(hashlib.sha256(f"m1:{source_sha256}:{axis}:{severity}".encode()).hexdigest()[:8], 16)


def state_id(source_sha256, axis, severity):
    return f"{source_sha256}:{axis}:{severity}"


def list_sources(root, category):
    """Every image of one category: normals from train/good and test/good, anomalies from test/<defect>."""
    from activevision.artifacts import sha256_file
    rows, base = [], root / category
    for path in sorted((base / "train" / "good").glob("*.png")) + sorted((base / "test" / "good").glob("*.png")):
        rows.append({"path": str(path.resolve()), "mask_path": None, "label": 0, "defect_type": "good"})
    for folder in sorted(p for p in (base / "test").iterdir() if p.is_dir() and p.name != "good"):
        for path in sorted(folder.glob("*.png")):
            mask = base / "ground_truth" / folder.name / f"{path.stem}_mask.png"
            rows.append({"path": str(path.resolve()), "mask_path": str(mask.resolve()) if mask.exists() else None,
                         "label": 1, "defect_type": folder.name})
    for row in rows:
        row.update(category=category, synthetic=False, source_sha256=sha256_file(Path(row["path"])))
    return rows


def split_category(rows):
    """Lowest m1 ranks to the hold-out, then calibration, then development; the rest train."""
    result = {pool: [] for pool in (*POOLS, "train", "val")}
    for label in (0, 1):
        ordered = sorted((r for r in rows if r["label"] == label and not r["synthetic"]),
                         key=lambda r: rank(r["source_sha256"]))
        start = 0
        for pool in POOLS:
            count = share_count(SHARES[pool][label], len(ordered))
            result[pool].extend(ordered[start:start + count])
            start += count
        rest = ordered[start:]
        n_val = max(2, len(rest) // 5)
        if len(rest) - n_val < 2:
            raise ValueError(f"too few classifier sources for label {label}")
        result["val"].extend(rest[:n_val])
        result["train"].extend(rest[n_val:])
    return result


def prepare(data=DATA, output=OUTPUT):
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    if (output / "plan.json").exists():
        raise FileExistsError("the m1 plan is frozen once")
    found = sorted(p.name for p in data.iterdir() if p.is_dir())
    if tuple(found) != CATEGORIES:
        raise ValueError(f"unexpected MPDD categories {found}")
    categories, holdout, seen = {}, [], {}
    for category in CATEGORIES:
        rows = list_sources(data, category)
        for row in rows:
            if row["source_sha256"] in seen:
                raise ValueError(f"duplicate image {row['path']} and {seen[row['source_sha256']]}")
            seen[row["source_sha256"]] = row["path"]
        split = split_category(rows)
        holdout.extend(split.pop("holdout"))
        categories[category] = split
    (output / "holdout").mkdir(parents=True)
    manifest = pd.DataFrame([{k: r[k] for k in ("source_sha256", "category", "path")} for r in holdout])
    labels = pd.DataFrame([{k: r[k] for k in ("source_sha256", "label", "defect_type")} for r in holdout])
    atomic_write_csv(output / "holdout" / "manifest.csv", manifest)
    atomic_write_csv(output / "holdout" / "labels.csv", labels)
    counts = {c: {p: {"normal": sum(r["label"] == 0 for r in v), "anomalous": sum(r["label"] == 1 for r in v)}
                  for p, v in s.items()} for c, s in categories.items()}
    atomic_write_json(output / "holdout" / "record.json", {
        "sources": len(holdout), "anomalous": int(labels.label.sum()),
        "per_category": labels.join(manifest.category).groupby("category").label.agg(["size", "sum"]).to_dict("index"),
        "note": ("MPDD was downloaded on 2026-11-07 and never read by this project before. Pools are fixed by m1 "
                 "rank from file hashes and folder labels only; no image was scored to choose them.")})
    plan = {"schema": PLAN_SCHEMA, "experiment_variant": VARIANT,
            "frozen_at": datetime.now(timezone.utc).isoformat(), "data_root": str(data.resolve()),
            "config": str((ROOT / CONFIG).resolve()), "protocol": str((ROOT / PROTOCOL).resolve()),
            "conditions": [list(c) for c in CONDITIONS], "restorations": list(RESTORATIONS),
            "shares": SHARES, "categories": categories, "counts": counts,
            "holdout": {name: {"path": str((output / "holdout" / f"{name}.csv").resolve()),
                               "sha256": sha256_file(output / "holdout" / f"{name}.csv")}
                        for name in ("manifest", "labels")},
            "holdout_record_sha256": sha256_file(output / "holdout" / "record.json"),
            "holdout_counts": {"normal": int((labels.label == 0).sum()), "anomalous": int(labels.label.sum())},
            "holdout_mix": float(labels.label.mean()),
            "reserved_confirmation_hashes": sorted(r["source_sha256"] for r in holdout)}
    atomic_write_json(output / "plan.json", plan)
    atomic_write_json(output / "status.json", {"status": "M1_RESERVED_NOT_TRAINED", "confirmation_evaluated": False})
    return plan


def verify(plan_path):
    from activevision.artifacts import sha256_file
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != PLAN_SCHEMA or tuple(plan["categories"]) != CATEGORIES:
        raise ValueError("not an m1 plan")
    for name, entry in plan["holdout"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"hold-out {name} changed")
    reserved = set(plan["reserved_confirmation_hashes"])
    for category, split in plan["categories"].items():
        for pool, rows in split.items():
            if reserved & {r["source_sha256"] for r in rows}:
                raise ValueError(f"hold-out source in {category}/{pool}")
    return plan


# --- outcomes ---------------------------------------------------------------------

def working_image(image, source_sha256, axis, severity):
    import cv2
    from activevision.data.degrade import degrade, resolution_scale
    if severity:
        image = degrade(image, axis, severity, degradation_seed(source_sha256, axis, severity),
                        scale=resolution_scale(min(image.shape[:2]), REINSPECT))
    return cv2.resize(image, (WORKING, WORKING), interpolation=cv2.INTER_AREA)


def view(image, size):
    import cv2
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def classify(runner, views):
    import torch
    from activevision.data.mvtec import to_tensor
    return runner.predict(torch.stack([to_tensor(v) for v in views])).prob


def outcome_columns(label, raw, calibration):
    """Calibrated probability, prediction, correctness and confidence for each outcome key."""
    raw = np.asarray([raw[k] for k in OUTCOME_KEYS], dtype=float)
    prob, pred = calibration.apply(raw), calibration.predict(raw)
    row = {}
    for key, p, y in zip(OUTCOME_KEYS, prob, pred):
        row.update({f"{key}|prob": float(p), f"{key}|pred": int(y), f"{key}|correct": int(y == label),
                    f"{key}|conf": float(max(p, 1 - p))})
    return row


class Restorers:
    def __init__(self):
        from activevision.restoration.classical import ClassicalRestorer
        self.classical = {key: ClassicalRestorer(operations=ops) for key, ops in r1.CLASSICAL.items()}

    def variants(self, image):
        return {"none": image, **{key: restorer.restore(image).image for key, restorer in self.classical.items()}}


def generate(runner, calibration, restorers, sources, category, split):
    from activevision.data.mvtec import load_image
    rows = []
    for source in sources:
        image = load_image(Path(source["path"]))
        for axis, severity in CONDITIONS:
            base = working_image(image, source["source_sha256"], axis, severity)
            variants = restorers.variants(base)
            raw = {}
            for size in (LOOK, REINSPECT):
                probs = classify(runner, [view(variants[r], size) for r in RESTORATIONS])
                raw.update({f"{r}@{size}": p for r, p in zip(RESTORATIONS, probs)})
            rows.append({"state_id": state_id(source["source_sha256"], axis, severity),
                         "source_sha256": source["source_sha256"], "category": category, "split": split,
                         "axis": axis, "severity": severity, "label": int(source["label"]),
                         **r1.view_features(view(base, REINSPECT)),
                         **outcome_columns(int(source["label"]), raw, calibration)})
    return pd.DataFrame(rows)


def validate_ledger(w):
    required = ["state_id", "source_sha256", "category", "label", *FEATURES,
                *(f"{k}|{f}" for k in OUTCOME_KEYS for f in FIELDS)]
    missing = set(required) - set(w)
    if missing:
        raise ValueError(f"ledger misses {sorted(missing)[:4]}")
    if w.state_id.duplicated().any() or w[required].isna().any().any():
        raise ValueError("duplicate states or missing values")
    if (w.groupby("source_sha256").size() != len(CONDITIONS)).any():
        raise ValueError(f"every source needs {len(CONDITIONS)} states")


# --- classifiers ------------------------------------------------------------------

def checkpoint_path(directory, category):
    return directory / f"classifier_{category}.pt"


def train_category(directory, plan, category, config, plan_hash):
    import torch
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.calibration import fit_calibration
    from activevision.data.mvtec import load_image
    from activevision.data.splits import SplitManifest, _make_synthetic_positives
    from activevision.experiments.train_baseline import class_weights, make_loader
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner, train_classifier
    from activevision.seeding import set_seed

    split = plan["categories"][category]
    train, val = r1._samples(split["train"]), r1._samples(split["val"])
    real_positives = sum(s.label for s in train)
    synthetic = []
    if real_positives < SYNTHETIC_POSITIVES:
        synthetic = _make_synthetic_positives(Path(plan["data_root"]), category, 0, SYNTHETIC_POSITIVES - real_positives,
                                              directory / "synthetic",
                                              sources=[Path(s.path) for s in train if s.label == 0])
    manifest = SplitManifest(category, 0, train + synthetic, val, [])
    set_seed(0)
    model = BinaryClassifier(config.backbone, pretrained=config.pretrained, allow_random_fallback=False)
    print(f"Training {category}: {len(train)} real + {len(synthetic)} synthetic train, {len(val)} validation", flush=True)
    history = train_classifier(model, make_loader(manifest.train, config, shuffle=True, augment=True, seed=0),
        make_loader(manifest.val, config, seed=0), epochs=config.epochs, learning_rate=config.learning_rate,
        weight_decay=config.weight_decay, device=config.device, class_weights=class_weights(manifest),
        resolution_choices=(64, 96, 128))
    runner = ClassifierRunner(model, device=config.device)
    labels, probs = [], []
    for row in split["val"]:
        image = load_image(Path(row["path"]))
        bases = [working_image(image, row["source_sha256"], a, s) for a, s in CONDITIONS]
        for size in (LOOK, REINSPECT):
            probs.extend(classify(runner, [view(b, size) for b in bases]))
            labels.extend([row["label"]] * len(bases))
    calibration = fit_calibration(np.asarray(labels), np.asarray(probs)).to_dict()
    path = checkpoint_path(directory, category)
    temporary = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "backbone": config.backbone, "seed": 0, "calibration": calibration,
                "calibration_scope": "pooled_over_m1_conditions_and_both_view_sizes"}, temporary)
    os.replace(temporary, path)
    atomic_write_json(path.with_suffix(".json"), {
        "plan_sha256": plan_hash, "checkpoint_sha256": sha256_file(path), "training_history": history,
        "real_train": len(train), "real_train_positives": real_positives,
        "synthetic_positives": {s.path: sha256_file(Path(s.path)) for s in synthetic}})


def load_classifier(directory, category, plan_hash, device):
    return r1.load_classifier(directory, category, plan_hash, device)


def classifier_hashes(directory):
    from activevision.artifacts import sha256_file
    return {c: sha256_file(checkpoint_path(directory, c)) for c in CATEGORIES}


def _runtime(plan_path):
    import torch
    from activevision.rl.config import load_rl_config
    plan = verify(plan_path)
    config, _, _ = load_rl_config(Path(plan["config"]))
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA unavailable; refusing silent long CPU work")
    return plan, config


def _generate_split(directory, plan, plan_hash, config, split, sources_for, allow_training):
    import torch
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    restorers = Restorers()
    for category in CATEGORIES:
        block = directory / f"{split}_{category}.csv"
        if block.exists() and block.with_suffix(".json").exists():
            continue
        if not checkpoint_path(directory, category).with_suffix(".json").exists():
            if not allow_training:
                raise ValueError(f"no classifier for {category}")
            train_category(directory, plan, category, config, plan_hash)
        runner, calibration = load_classifier(directory, category, plan_hash, config.device)
        table = generate(runner, calibration, restorers, sources_for(category), category, split)
        atomic_write_csv(block, table)
        atomic_write_json(block.with_suffix(".json"), {"plan_sha256": plan_hash, "csv_sha256": sha256_file(block),
                                                       "checkpoint_sha256": sha256_file(checkpoint_path(directory, category))})
        print(f"Completed {category} {split}: {len(table)} states", flush=True)
        del runner
        torch.cuda.empty_cache()
    ledger = pd.concat([pd.read_csv(directory / f"{split}_{c}.csv") for c in CATEGORIES], ignore_index=True)
    validate_ledger(ledger)
    atomic_write_csv(directory / f"{split}_ledger.csv", ledger)
    return ledger


def _contract(plan_path):
    from activevision.artifacts import sha256_file
    return {"plan_sha256": sha256_file(plan_path), "runner_sha256": sha256_file(Path(__file__)),
            "restore_first_sha256": sha256_file(Path(rf.__file__)), "r1_sha256": sha256_file(Path(r1.__file__)),
            "tier_costs_sha256": sha256_file(ROOT / TIER_COSTS), "config_sha256": sha256_file(ROOT / CONFIG)}


def run(plan_path=OUTPUT / "plan.json", authorize_training=False):
    if not authorize_training:
        raise ValueError("run requires --authorize-training")
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.experiments.run_liveness import run_heartbeat
    directory = plan_path.parent
    with run_heartbeat(directory):
        plan, config = _runtime(plan_path)
        contract = _contract(plan_path)
        contract_path = directory / "runner_contract.json"
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError("runner or plan changed; use a new versioned experiment")
        atomic_write_json(contract_path, contract)
        plan_hash = contract["plan_sha256"]
        ledger = _generate_split(directory, plan, plan_hash, config, "development",
                                 lambda c: plan["categories"][c]["development"], allow_training=True)
        status = {"status": "M1_DEVELOPMENT_READY", "plan_sha256": plan_hash,
                  "ledger_sha256": sha256_file(directory / "development_ledger.csv"),
                  "classifiers": classifier_hashes(directory), "states": int(len(ledger)),
                  "confirmation_evaluated": False}
        atomic_write_json(directory / "status.json", status)
        return status


# --- policy -----------------------------------------------------------------------

def tier_price(path=TIER_COSTS):
    return float(json.loads((ROOT / path).read_text())["tier_costs"]["CLASSICAL"])


def _pick(w, restoration, size, field):
    restoration = np.asarray(restoration)
    if not set(np.unique(restoration)) <= set(RESTORATIONS):
        raise ValueError("unknown restoration")
    out = np.empty(len(w), dtype=float)
    for r in RESTORATIONS:
        mask = restoration == r
        if mask.any():
            out[mask] = w[f"{r}@{size}|{field}"].to_numpy(float)[mask]
    return out


def restoration_rows(w, tier, cost_weight=COST_WEIGHT):
    """Long rows for the restore-first gate: 64 px correctness change of each restoration."""
    before = w[f"none@{LOOK}|correct"].astype(int)
    frames = []
    for r in RESTORATIONS:
        after = w[f"{r}@{LOOK}|correct"].astype(int)
        cost = 0. if r == "none" else tier
        frames.append(w[["state_id", "source_sha256", "category", "label", *FEATURES]].assign(
            action_key="stop" if r == "none" else r, before_correct=before, after_correct=after,
            risk_reduction=after - before, helpful=(after > before).astype(int), harmful=(after < before).astype(int),
            incremental_cost=cost, expected_utility=after - before - cost_weight * cost))
    return pd.concat(frames, ignore_index=True)


def fit_gate(w, tier, seed=0):
    return rf.fit_models(restoration_rows(w, tier), FEATURES, seed=seed)


def choose_restoration(models, w, penalty):
    if models is None:
        return np.full(len(w), "none", dtype=object)
    x = w[list(FEATURES)].to_numpy(dtype=float)
    scores = pd.DataFrame({a: u.predict(x) - penalty * h.predict_proba(x)[:, 1] for a, (u, h) in models.items()})
    return np.where(scores.max(axis=1) > 0, scores.idxmax(axis=1), "none").astype(object)


def _reinspection(w, restoration, cost_weight=COST_WEIGHT):
    first = _pick(w, restoration, LOOK, "correct")
    second = _pick(w, restoration, REINSPECT, "correct")
    return (_pick(w, restoration, LOOK, "conf"), second - first - cost_weight * REINSPECT_COST,
            ((first == 1) & (second == 0)).astype(float))


def fit_tau(w, restoration, penalty):
    """One global threshold: re-inspect when the first look's confidence is below it."""
    confidence, utility, harm = _reinspection(w, restoration)
    return max(TAU_GRID, key=lambda t: (float(np.where(confidence < t, utility - penalty * harm, 0).mean()), -t))


class Policy:
    """Restore-first gate (``models``; None means never restore) and re-inspection threshold ``tau``."""

    def __init__(self, models, tau, penalty):
        self.models, self.tau, self.penalty = models, float(tau), float(penalty)

    @classmethod
    def fit(cls, w, tier, penalty, seed=0, restore=True):
        models = fit_gate(w, tier, seed) if restore else None
        return cls(models, fit_tau(w, choose_restoration(models, w, penalty), penalty if restore else 0.), penalty)

    def apply(self, w, tier, cost_weight=COST_WEIGHT):
        restoration = choose_restoration(self.models, w, self.penalty)
        confidence = _pick(w, restoration, LOOK, "conf")
        reinspect = confidence < self.tau
        final_correct = np.where(reinspect, _pick(w, restoration, REINSPECT, "correct"),
                                 _pick(w, restoration, LOOK, "correct"))
        final_conf = np.where(reinspect, _pick(w, restoration, REINSPECT, "conf"), confidence)
        stop = w[f"none@{LOOK}|correct"].to_numpy(int)
        cost = np.where(restoration != "none", tier, 0.) + np.where(reinspect, REINSPECT_COST, 0.)
        return pd.DataFrame({"state_id": w.state_id.to_numpy(), "source_sha256": w.source_sha256.to_numpy(),
                             "category": w.category.to_numpy(), "label": w.label.to_numpy(),
                             "restoration": restoration, "reinspect": reinspect, "stop_correct": stop,
                             "final_correct": final_correct.astype(int), "final_conf": final_conf, "cost": cost,
                             "utility": final_correct - stop - cost_weight * cost,
                             "harm": ((stop == 1) & (final_correct == 0)).astype(int)})


def oracle_utility(w, tier, cost_weight=COST_WEIGHT):
    """Hindsight best over STOP and all ten outcomes, per state."""
    stop = w[f"none@{LOOK}|correct"].to_numpy(int)
    best = np.zeros(len(w))
    for r in RESTORATIONS:
        for size in (LOOK, REINSPECT):
            cost = (0. if r == "none" else tier) + (REINSPECT_COST if size == REINSPECT else 0.)
            best = np.maximum(best, w[f"{r}@{size}|correct"].to_numpy(int) - stop - cost_weight * cost)
    return best


def reweighted(frame, column, share):
    per_source = frame.groupby("source_sha256").agg(value=(column, "mean"), label=("label", "first"))
    return float(share * per_source[per_source.label == 1].value.mean()
                 + (1 - share) * per_source[per_source.label == 0].value.mean())


def restoration_metrics(w, applied, tier, cost_weight=COST_WEIGHT):
    stop = w[f"none@{LOOK}|correct"].to_numpy(int)
    candidates = np.concatenate([(stop == 1) & (w[f"{r}@{LOOK}|correct"].to_numpy(int) == 0) for r in RESTORATIONS[1:]])
    restored = applied.restoration.to_numpy() != "none"
    first = _pick(w, applied.restoration.to_numpy(), LOOK, "correct")
    harmed, helped = (stop == 1) & (first == 0), (stop == 0) & (first == 1)
    per_category = pd.Series(restored, index=applied.category).groupby(level=0).sum().reindex(
        sorted(set(applied.category)), fill_value=0)
    baseline = float(candidates.mean())
    selected = float(harmed[restored].mean()) if restored.any() else 0.
    metrics = {"restoration_rate": float(restored.mean()), "min_restorations_per_category": int(per_category.min()),
               "baseline_restoration_harmful_rate": baseline, "selected_restoration_harmful_rate": selected,
               "selected_restoration_helpful_rate": float(helped[restored].mean()) if restored.any() else 0.,
               "selected_restoration_net_utility": float((first - stop - cost_weight * tier)[restored].mean())
               if restored.any() else 0.,
               "restoration_harm_reduction": (1 - selected / baseline) if restored.any() and baseline > 0 else 0.}
    metrics["restoration_useful"] = bool(metrics["restoration_rate"] > 0 and metrics["selected_restoration_net_utility"] > 0
                                         and metrics["selected_restoration_helpful_rate"] > metrics["selected_restoration_harmful_rate"])
    return metrics


def evaluate(w, applied, cascade, tier, mix):
    return {"states": int(len(applied)), "sources": int(applied.source_sha256.nunique()),
            "mean_stop_correct": float(applied.stop_correct.mean()),
            "gain_over_stop": float(applied.utility.mean()), "cascade_gain_over_stop": float(cascade.utility.mean()),
            "gain_over_cascade": float(applied.utility.mean() - cascade.utility.mean()),
            "harmful_action_rate": float(applied.harm.mean()), "reinspect_rate": float(applied.reinspect.mean()),
            "harm_at_half_anomalous": reweighted(applied, "harm", .5),
            "gain_over_cascade_at_mix": reweighted(applied.assign(gap=applied.utility - cascade.utility.to_numpy()), "gap", mix),
            "accuracy": {"stop": float(applied.stop_correct.mean()), "policy": float(applied.final_correct.mean()),
                         "cascade": float(cascade.final_correct.mean())},
            "sequential_oracle_gain": float(oracle_utility(w, tier).mean() - applied.utility.mean()),
            **restoration_metrics(w, applied, tier)}


def holdout_mix(plan):
    """Anomalous share of the hold-out, fixed by ``prepare`` from folder labels."""
    return float(plan["holdout_mix"])


def out_of_fold(w, tier, lambdas=LAMBDAS, folds=FOLDS):
    from sklearn.model_selection import GroupKFold
    applied = {penalty: [] for penalty in lambdas}
    cascades = []
    for fold, (train, held) in enumerate(GroupKFold(folds).split(w, groups=w.source_sha256)):
        training, validation = w.iloc[train], w.iloc[held]
        if set(training.source_sha256) & set(validation.source_sha256):
            raise ValueError("source leakage across folds")
        models = fit_gate(training, tier, seed=fold)
        for penalty in lambdas:
            restoration = choose_restoration(models, training, penalty)
            applied[penalty].append(Policy(models, fit_tau(training, restoration, penalty), penalty).apply(validation, tier))
        cascades.append(Policy.fit(training, tier, 0., restore=False).apply(validation, tier))
    cascade = pd.concat(cascades).set_index("state_id")
    return {p: pd.concat(f, ignore_index=True) for p, f in applied.items()}, cascade


def leave_one_category_out(w, tier, penalty):
    gains = {}
    for category in sorted(set(w.category)):
        training, held = w[w.category != category], w[w.category == category]
        gains[category] = float(Policy.fit(training, tier, penalty).apply(held, tier).utility.mean())
    return gains


def choose_penalty(w, tier, mix, lambdas=LAMBDAS):
    oof, cascade = out_of_fold(w, tier, lambdas)
    indexed = w.set_index("state_id")
    records, chosen = [], None
    for penalty in lambdas:
        applied = oof[penalty]
        rows = indexed.loc[applied.state_id].reset_index()
        metrics = evaluate(rows, applied, cascade.loc[applied.state_id].reset_index(), tier, mix)
        loco = leave_one_category_out(w, tier, penalty)
        record = {"lambda": penalty, **metrics, "loco_gain_over_stop": loco}
        record["qualifies"] = bool(
            metrics["harm_at_half_anomalous"] <= MAX_HARM_AT_HALF
            and metrics["gain_over_cascade_at_mix"] >= MIN_GAIN_OVER_CASCADE_AT_MIX
            and metrics["restoration_rate"] >= MIN_RESTORE_RATE and metrics["restoration_useful"]
            and metrics["restoration_harm_reduction"] >= MIN_HARM_REDUCTION
            and len(loco) == len(set(w.category)) and min(loco.values()) >= MIN_LOCO_GAIN)
        records.append(record)
        if chosen is None and record["qualifies"]:
            chosen = penalty
    return chosen, records


# --- fit, review threshold, seal ---------------------------------------------------

def _ready_ledger(plan_path, split):
    from activevision.artifacts import sha256_file
    plan = verify(plan_path)
    ledger = plan_path.parent / f"{split}_ledger.csv"
    if split == "development":
        status = json.loads((plan_path.parent / "status.json").read_text())
        if status.get("status") != "M1_DEVELOPMENT_READY" or sha256_file(ledger) != status["ledger_sha256"]:
            raise ValueError("development ledger is not ready or changed")
    w = pd.read_csv(ledger)
    validate_ledger(w)
    if set(w.source_sha256) & set(plan["reserved_confirmation_hashes"]):
        raise ValueError(f"hold-out source found in {split} rows")
    return plan, w


def fit(plan_path=OUTPUT / "plan.json", output=POLICY):
    import joblib
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    if output.exists():
        raise FileExistsError("the m1 policy is fitted once")
    plan, w = _ready_ledger(plan_path, "development")
    if load_voi_protocol(Path(plan["protocol"])).cost_weight != COST_WEIGHT:
        raise ValueError("protocol cost weight differs from the pre-registered 0.05")
    tier, mix = tier_price(), holdout_mix(plan)
    chosen, records = choose_penalty(w, tier, mix)
    output.mkdir(parents=True)
    atomic_write_json(output / "selection.json", {
        "lambdas": list(LAMBDAS), "folds": FOLDS, "chosen": chosen, "records": records, "holdout_mix": mix,
        "rules": {"max_harm_at_half_anomalous": MAX_HARM_AT_HALF, "min_gain_over_cascade_at_mix": MIN_GAIN_OVER_CASCADE_AT_MIX,
                  "min_restoration_rate": MIN_RESTORE_RATE, "min_restoration_harm_reduction": MIN_HARM_REDUCTION,
                  "min_leave_one_category_out_gain": MIN_LOCO_GAIN}})
    base = {"schema": POLICY_SCHEMA, "plan_sha256": sha256_file(plan_path),
            "ledger_sha256": sha256_file(plan_path.parent / "development_ledger.csv"),
            "selection_sha256": sha256_file(output / "selection.json"), "holdout_rows_used": 0}
    if chosen is None:
        atomic_write_json(output / "policy.json", {**base, "status": "DEVELOPMENT_NO_GO"})
        return {"status": "DEVELOPMENT_NO_GO", "records": records}
    final = Policy.fit(w, tier, chosen)
    cascade = Policy.fit(w, tier, 0., restore=False)
    folds = {c: Policy.fit(w[w.category != c], tier, chosen) for c in CATEGORIES}
    joblib.dump({"policy": final, "cascade": cascade, "folds": folds}, output / "policy.joblib")
    in_sample = evaluate(w, final.apply(w, tier), cascade.apply(w, tier), tier, mix)
    policy = {**base, "status": "DEVELOPMENT_POLICY_CHOSEN", "lambda": chosen, "tau": final.tau,
              "cascade_tau": cascade.tau, "fold_taus": {c: p.tau for c, p in folds.items()},
              "features": list(FEATURES), "restorations": list(RESTORATIONS), "tier_price": tier,
              "cost_weight": COST_WEIGHT, "reinspect_cost": REINSPECT_COST,
              "policy_joblib_sha256": sha256_file(output / "policy.joblib"),
              "report_only_in_sample": in_sample, "calibration_evaluated": False, "confirmation_evaluated": False}
    atomic_write_json(output / "policy.json", policy)
    return {"status": policy["status"], "lambda": chosen, "records": records}


def load_policy(directory=POLICY):
    import joblib
    from activevision.artifacts import sha256_file
    policy = json.loads((directory / "policy.json").read_text())
    if policy.get("schema") != POLICY_SCHEMA or policy.get("status") != "DEVELOPMENT_POLICY_CHOSEN":
        raise ValueError("no chosen m1 policy")
    for name, key in (("selection.json", "selection_sha256"), ("policy.joblib", "policy_joblib_sha256")):
        if sha256_file(directory / name) != policy[key]:
            raise ValueError(f"{name} changed after fitting")
    return policy, joblib.load(directory / "policy.joblib")


def calibrate(plan_path=OUTPUT / "plan.json", policy_dir=POLICY):
    """Generate calibration outcomes and fit the review threshold; never touches the hold-out."""
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.selective_exact import fit_exact_selective_threshold
    from activevision.experiments.run_liveness import run_heartbeat
    policy, bundle = load_policy(policy_dir)
    directory = plan_path.parent
    if (policy_dir / "review.json").exists():
        raise FileExistsError("the review threshold is fitted once")
    with run_heartbeat(directory):
        plan, config = _runtime(plan_path)
        if json.loads((directory / "runner_contract.json").read_text()) != _contract(plan_path):
            raise ValueError("runner changed since development outcomes")
        _generate_split(directory, plan, policy["plan_sha256"], config, "calibration",
                        lambda c: plan["categories"][c]["calibration"], allow_training=False)
    _, w = _ready_ledger(plan_path, "calibration")
    tier = policy["tier_price"]
    applied = bundle["policy"].apply(w, tier)
    target = load_voi_protocol(Path(plan["protocol"])).target_risk
    threshold, tested = fit_exact_selective_threshold(applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy(),
                                                      target_risk=target, delta=DELTA)
    review = {"target_risk": target, "delta": DELTA, "supported": threshold is not None,
              "threshold": threshold.as_dict() if threshold else None, "tested": tested,
              "calibration_ledger_sha256": sha256_file(directory / "calibration_ledger.csv"),
              "calibration_states": int(len(w)), "report_only_calibration_metrics":
                  evaluate(w, applied, bundle["cascade"].apply(w, tier), tier, holdout_mix(plan))}
    atomic_write_json(policy_dir / "review.json", review)
    return review


def _implementation():
    from activevision.artifacts import sha256_file
    from activevision.data import degrade
    from activevision.decision import gates, selective, selective_exact
    from activevision.restoration import classical
    modules = {"m1": Path(__file__), "restore_first": Path(rf.__file__), "r1": Path(r1.__file__),
               "selective_exact": Path(selective_exact.__file__), "selective": Path(selective.__file__),
               "gates": Path(gates.__file__), "degrade": Path(degrade.__file__), "classical": Path(classical.__file__)}
    return {name: sha256_file(path) for name, path in modules.items()}


def seal(plan_path=OUTPUT / "plan.json", policy_dir=POLICY, output=SEAL):
    """Bind everything the confirmation uses; reads neither hold-out labels nor outcomes."""
    from activevision.artifacts import atomic_write_json, sha256_file
    if output.exists():
        raise FileExistsError("the m1 seal is written once")
    policy, _ = load_policy(policy_dir)
    plan = verify(plan_path)
    review = json.loads((policy_dir / "review.json").read_text())
    directory = plan_path.parent
    files = {"plan": plan_path, "manifest": Path(plan["holdout"]["manifest"]["path"]),
             "labels": Path(plan["holdout"]["labels"]["path"]), "record": directory / "holdout" / "record.json",
             "development_ledger": directory / "development_ledger.csv",
             "calibration_ledger": directory / "calibration_ledger.csv", "runner_contract": directory / "runner_contract.json",
             "policy": policy_dir / "policy.json", "policy_bundle": policy_dir / "policy.joblib",
             "selection": policy_dir / "selection.json", "review": policy_dir / "review.json",
             "protocol": Path(plan["protocol"]), "config": Path(plan["config"]), "tier_costs": ROOT / TIER_COSTS}
    if sha256_file(files["calibration_ledger"]) != review["calibration_ledger_sha256"]:
        raise ValueError("calibration ledger changed after the review threshold")
    data = {"schema": SEAL_SCHEMA, "files": {k: {"path": str(Path(p).resolve()), "sha256": sha256_file(Path(p))}
                                             for k, p in files.items()},
            "classifiers": classifier_hashes(directory), "implementation_sha256": _implementation(),
            "source_hashes": plan["reserved_confirmation_hashes"], "holdout_mix": holdout_mix(plan),
            "min_sources": MIN_SOURCES, "lambda": policy["lambda"], "tau": policy["tau"],
            "cascade_tau": policy["cascade_tau"], "review_supported": review["supported"],
            "scope": "mpdd_holdout_not_other_datasets", "confirmation_evaluated": False,
            "ppo_authorized": False, "deployment_authorized": False}
    atomic_write_json(output, data)
    return data


def load_seal(path=SEAL):
    from activevision.artifacts import sha256_file
    data = json.loads(path.read_text())
    if data.get("schema") != SEAL_SCHEMA:
        raise ValueError("not an m1 seal")
    for name, entry in data["files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    if _implementation() != data["implementation_sha256"]:
        raise ValueError("implementation changed after sealing")
    if classifier_hashes(Path(data["files"]["plan"]["path"]).parent) != data["classifiers"]:
        raise ValueError("classifiers changed after sealing")
    return data


# --- confirmation -----------------------------------------------------------------

def verdict(metrics, folds, risk, rules, min_sources=None, cost_weight=COST_WEIGHT):
    """The frozen v5 gate on measured MPDD evidence, plus source count and usefulness."""
    from activevision.decision.gates import authorization_verdicts, evaluate_go_no_go
    min_sources = MIN_SOURCES if min_sources is None else min_sources
    test_metrics = {"mean_stop_correct": metrics["mean_stop_correct"], "gain_over_stop": metrics["gain_over_stop"],
                    "harmful_action_rate": metrics["harmful_action_rate"],
                    "restoration_harm_reduction": metrics["restoration_harm_reduction"],
                    "restoration_state_coverage": metrics["restoration_rate"],
                    "min_restoration_states_per_category_profile": metrics["min_restorations_per_category"]}
    _, checks = evaluate_go_no_go(
        rules=rules, test_metrics=test_metrics, category_folds={c: {"gain_over_stop": g} for c, g in folds.items()},
        cascade_objective=metrics["mean_stop_correct"] + metrics["cascade_gain_over_stop"],
        initial_observation_cost=0., cost_weight=cost_weight, risk_selection=risk,
        sequential_oracle_gain=metrics["sequential_oracle_gain"])
    checks.append({"name": "confirmation_sources", "passed": bool(metrics["sources"] >= min_sources),
                   "actual": metrics["sources"], "required": min_sources, "detail": "hold-out sources"})
    research, deployment = authorization_verdicts(checks)
    by_name = {c["name"]: c for c in checks}
    inspection = all(by_name[n]["passed"] for n in ("gain_over_stop", "gain_over_cascade", "harmful_action_rate",
                                                    "confirmation_sources"))
    restoration = all(by_name[n]["passed"] for n in ("restoration_harm_reduction", "restoration_state_coverage",
                                                     "restoration_states_per_category_profile"))
    status = ("MPDD_M1_RESEARCH_AND_DEPLOYMENT_GO" if deployment else
              "MPDD_M1_RESEARCH_GO_DEPLOYMENT_BLOCKED" if research else "MPDD_M1_RESEARCH_NO_GO")
    return {"status": status, "checks": checks, "inspection_passed": bool(inspection),
            "research_authorized": research, "deployment_authorized": deployment,
            "restoration_claim_authorized": bool(restoration and metrics["restoration_useful"]),
            "ppo_started": False, "risk_interpretation": "measured_on_mpdd_holdout_not_other_datasets"}


def bootstrap(applied, cascade, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    frame = applied.assign(gap=applied.utility.to_numpy() - cascade.utility.to_numpy())
    per_source = frame.groupby("source_sha256")[["utility", "gap", "harm"]].mean()
    picks = np.random.default_rng(seed).integers(0, len(per_source), (draws, len(per_source)))
    values = per_source.to_numpy()[picks].mean(axis=1)
    names = ("gain_over_stop", "gain_over_cascade", "harmful_action_rate")
    return {"draws": draws, "seed": seed, "interval": .95, "gate": False,
            **{n: [float(np.quantile(values[:, i], .025)), float(np.quantile(values[:, i], .975))]
               for i, n in enumerate(names)}}


def confirm(seal_path=SEAL, output=CONFIRMATION, registry=REGISTRY, authorize=False):
    if not authorize:
        raise ValueError("the one confirmation requires --authorize-confirmation")
    import torch
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.decision.confirmation_attempts import reserve_attempt
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.selective import SelectiveThreshold
    from activevision.decision.selective_exact import evaluate_threshold
    from activevision.experiments.run_liveness import run_heartbeat

    data = load_seal(seal_path)
    if output.exists():
        raise FileExistsError("the m1 confirmation runs once")
    plan_path = Path(data["files"]["plan"]["path"])
    policy_dir = Path(data["files"]["policy"]["path"]).parent
    policy, bundle = load_policy(policy_dir)
    review = json.loads((policy_dir / "review.json").read_text())
    protocol = load_voi_protocol(Path(data["files"]["protocol"]["path"]))
    attempt = {"sources": data["source_hashes"], "model_hash": data["files"]["policy_bundle"]["sha256"],
               "protocol_hash": data["files"]["protocol"]["sha256"], "seal_hash": sha256_file(seal_path)}
    output.mkdir(parents=True)
    with run_heartbeat(output):
        reserve_attempt(registry, **attempt, stage="generation")  # before any hold-out image is opened
        _, config = _runtime(plan_path)
        manifest = pd.read_csv(data["files"]["manifest"]["path"])
        labels = pd.read_csv(data["files"]["labels"]["path"]).set_index("source_sha256")
        if set(manifest.source_sha256) != set(data["source_hashes"]):
            raise ValueError("manifest does not match the sealed hold-out")
        restorers, frames = Restorers(), []
        for category in CATEGORIES:
            part = manifest[manifest.category == category]
            sources = [{"path": r.path, "source_sha256": r.source_sha256,
                        "label": int(labels.loc[r.source_sha256, "label"])} for r in part.itertuples()]
            runner, calibration = load_classifier(plan_path.parent, category, policy["plan_sha256"], config.device)
            frames.append(generate(runner, calibration, restorers, sources, category, "holdout"))
            print(f"Completed {category} hold-out: {len(frames[-1])} states", flush=True)
            del runner
            torch.cuda.empty_cache()
        w = pd.concat(frames, ignore_index=True)
        validate_ledger(w)
        atomic_write_csv(output / "holdout_ledger.csv", w)
        event = reserve_attempt(registry, **attempt, stage="evaluation")
        tier, mix = policy["tier_price"], data["holdout_mix"]
        applied, cascade = bundle["policy"].apply(w, tier), bundle["cascade"].apply(w, tier)
        metrics = evaluate(w, applied, cascade, tier, mix)
        folds = {c: float(bundle["folds"][c].apply(w[w.category == c], tier).utility.mean()) for c in CATEGORIES}
        risk = {"supported": bool(review["supported"])}
        if review["supported"]:
            risk.update(evaluate_threshold(SelectiveThreshold(**review["threshold"]),
                                           applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy()))
        result = {"schema": "mpdd_m1_result_v1", "seal_sha256": attempt["seal_hash"],
                  **verdict(metrics, folds, risk, protocol.go_no_go, data["min_sources"]),
                  "metrics": metrics, "category_folds": folds, "risk": risk,
                  "bootstrap": bootstrap(applied, cascade), "attempt": event, "evaluation_context": event["context"],
                  "ledger_sha256": sha256_file(output / "holdout_ledger.csv"),
                  "policy_refitted": False, "thresholds_retuned": False}
        atomic_write_csv(output / "applied.csv", applied)
        atomic_write_json(output / "result.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare")
    s = sub.add_parser("run")
    s.add_argument("--authorize-training", action="store_true")
    sub.add_parser("fit")
    sub.add_parser("calibrate")
    sub.add_parser("seal")
    s = sub.add_parser("confirm")
    s.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    if args.stage == "prepare":
        result = {k: v for k, v in prepare().items() if k not in ("categories", "reserved_confirmation_hashes")}
    elif args.stage == "run":
        result = run(authorize_training=args.authorize_training)
    elif args.stage == "fit":
        result = fit()
    elif args.stage == "calibrate":
        result = calibrate()
    elif args.stage == "seal":
        result = {k: v for k, v in seal().items() if k != "source_hashes"}
    else:
        result = confirm(authorize=args.authorize_confirmation)
    print(json.dumps(result, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
