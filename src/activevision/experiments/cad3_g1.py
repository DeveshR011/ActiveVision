"""3CAD g1: every research and deployment check on one sealed population.

Spec: docs/superpowers/specs/2026-11-07-cad3-g1-design.md. Stages:

- ``costs``: price the 256 px pass and every restoration before any 3CAD image is scored;
- ``prepare``: hash every image, drop duplicated content and freeze the pools by g1 rank;
- ``run``: train one restoration-aware classifier per category and generate development outcomes;
- ``fit``: choose λ out of fold on development, with a margin on every check;
- ``calibrate``: generate calibration outcomes and fit the review threshold;
- ``seal``: bind everything before any hold-out outcome exists;
- ``confirm``: the one-shot hold-out evaluation through the frozen v5 gate.

The policy never sees the category or the degradation. It decides whether to restore
from statistics of the unrestored 128 px view, then whether to re-inspect at 256 px from
one global confidence threshold. Each view is restored at the size the classifier sees.
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.decision import restore_first as rf
from activevision.experiments import restoration_r1 as r1

ROOT = Path(__file__).resolve().parents[3]
VARIANT = "cad3_g1"
DATA = Path("data/external/3cad/3CAD")
OUTPUT = Path("outputs/cad3_g1")
POLICY = Path("outputs/cad3_g1_policy")
SEAL = Path("outputs/cad3_g1_seal.json")
CONFIRMATION = Path("outputs/cad3_g1_confirmation")
REGISTRY = Path("artifacts/cad3_attempts_g1")
CONFIG = Path("configs/mvtec.yaml")
PROTOCOL = Path("configs/voi_protocol_v5.yaml")
DATASET_CATEGORIES = ("Aluminum_Camera_Cover", "Aluminum_Ipad", "Aluminum_Middle_Frame", "Aluminum_New_Ipad",
                      "Aluminum_New_Middle_Frame", "Aluminum_Pc", "Copper_Stator", "Iron_Stator")
# One image size per category, its most common one (data audit of 2026-11-07, before any image was scored).
# Image size carries label information in several categories, so every source of a category has the same
# size. Aluminum_New_Middle_Frame has 72 sizes; its most common, 500 x 1024 (243 normal, 152 anomalous),
# cannot fill the pools, so it is not used.
SIZES = {"Aluminum_Camera_Cover": (1024, 1024), "Aluminum_Ipad": (1024, 1024), "Aluminum_Middle_Frame": (800, 1024),
         "Aluminum_New_Ipad": (1024, 1024), "Aluminum_Pc": (1024, 1024), "Copper_Stator": (1024, 1024),
         "Iron_Stator": (1024, 1024)}  # (width, height)
CATEGORIES = tuple(SIZES)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")
POOLS = ("holdout", "calibration", "development")
COUNTS = {"holdout": (100, 50), "calibration": (80, 40), "development": (120, 60)}  # (normal, anomalous)
VAL_CAP = 150
CONDITIONS = r1.CONDITIONS
SOURCE, LOOK, REINSPECT = 512, 128, 256
CLASSICAL = tuple(r1.CLASSICAL)
RESTORATIONS = ("none", *CLASSICAL)
OUTCOME_KEYS = tuple(f"{r}@{s}" for r in RESTORATIONS for s in (LOOK, REINSPECT))
FIELDS = ("prob", "pred", "correct", "conf")
FEATURES = rf.IMAGE_FEATURES
COST_WEIGHT = .05
TARGET_RISK = .10
TAU_GRID = (.5, .6, .7, .8, .9, .95, .99, 1.0)
LAMBDAS = (0., .5, 1., 2., 3.)
FOLDS = 5
# Development rules: each protects a frozen v5 gate threshold with a margin (spec section G).
MAX_HARM_AT_HALF = .05
MIN_GAIN_OVER_CASCADE_AT_MIX = .015
MIN_RESTORE_RATE = .05
MIN_HARM_REDUCTION = .25
MIN_RESTORED_PER_CATEGORY = 10
MIN_HEADROOM = .03
MIN_LOCO_GAIN = .015
MIN_DEV_COVERAGE = .55
MAX_DEV_RISK = .09
MIN_CALIBRATION_COVERAGE = .55
DELTA = .05
MIN_SOURCES = 250
RESTORE_PROBABILITY = .5  # a training view stays unrestored with this probability
TRAIN_SEED = 20261107
COST_REPEATS, COST_ITERATIONS = 5, 50
CACHE_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))  # CPU-only process pools: hashing and the cache
# Each DataLoader worker loads torch's CUDA libraries; 16 of them exhausted the Windows paging file.
LOADER_WORKERS = 4
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 2000, 20261107
GATE_THREADS = 2  # boosting on 24 OpenMP threads made each gate fit four to six times slower
PLAN_SCHEMA, POLICY_SCHEMA, SEAL_SCHEMA = "cad3_g1_plan_v1", "cad3_g1_policy_v1", "cad3_g1_seal_v1"


# --- costs ------------------------------------------------------------------------

def _pass_seconds(size, iterations, device):
    import torch
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner
    runner = ClassifierRunner(BinaryClassifier("resnet18", pretrained=False), device=device)
    runner.warmup(size)
    batch = torch.zeros(1, 3, size, size)
    started = time.perf_counter()
    for _ in range(iterations):
        runner.predict(batch)
    if runner.device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - started) / iterations


def _restore_seconds(restorer, image, iterations):
    restorer.restore(image)
    started = time.perf_counter()
    for _ in range(iterations):
        restorer.restore(image)
    return (time.perf_counter() - started) / iterations


def measure_costs(repeats=COST_REPEATS, iterations=COST_ITERATIONS, device="cuda"):
    """Prices in units of one 128 px ResNet-18 pass at batch 1 (the tier-cost method)."""
    import torch
    unit = statistics.median(_pass_seconds(LOOK, iterations, device) for _ in range(repeats))
    second = statistics.median(_pass_seconds(REINSPECT, iterations, device) for _ in range(repeats))
    restorers = Restorers()
    rng = np.random.default_rng(0)
    prices = {}
    for size in (LOOK, REINSPECT):
        image = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        for key in CLASSICAL:
            seconds = statistics.median(_restore_seconds(restorers.classical[key], image, iterations)
                                        for _ in range(repeats))
            prices[f"{key}@{size}"] = seconds / unit
    return {"unit": f"resnet18 forward pass at {LOOK} px, batch 1", "unit_seconds": unit,
            "reinspect_pass": second / unit, "restoration": prices, "repeats": repeats, "iterations": iterations,
            "device": torch.cuda.get_device_name() if device == "cuda" and torch.cuda.is_available() else device,
            "measured_at": datetime.now(timezone.utc).isoformat(), "images": "random uint8, seed 0"}


def costs(output=OUTPUT):
    from activevision.artifacts import atomic_write_json
    if (output / "plan.json").exists():
        raise ValueError("costs are measured before prepare, never after")
    if (output / "costs.json").exists():
        raise FileExistsError("g1 costs are measured once")
    output.mkdir(parents=True, exist_ok=True)
    measured = measure_costs()
    atomic_write_json(output / "costs.json", measured)
    return measured


def load_costs(directory=OUTPUT):
    return json.loads((directory / "costs.json").read_text())


# --- population -------------------------------------------------------------------

def rank(source_sha256):
    return hashlib.sha256(f"{VARIANT}:{source_sha256}".encode()).hexdigest()


def degradation_seed(source_sha256, axis, severity):
    return int(hashlib.sha256(f"g1:{source_sha256}:{axis}:{severity}".encode()).hexdigest()[:8], 16)


def state_id(source_sha256, axis, severity):
    return f"{source_sha256}:{axis}:{severity}"


def _images(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if folder.is_dir() else []


def list_sources(root, category):
    """Normals from train/good and test/good, anomalies from every other test folder."""
    base = root / category
    rows = [{"path": str(p.resolve()), "label": 0, "defect_type": "good"}
            for p in _images(base / "train" / "good") + _images(base / "test" / "good")]
    for folder in sorted(p for p in (base / "test").iterdir() if p.is_dir() and p.name != "good"):
        rows += [{"path": str(p.resolve()), "label": 1, "defect_type": folder.name} for p in _images(folder)]
    return [{**row, "category": category} for row in rows]


def difference_hash(image):
    """256-bit difference hash: horizontal gradient signs of a 17 x 16 bilinear grey thumbnail."""
    from PIL import Image
    grey = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = "".join("1" if b else "0" for b in (grey[:, 1:] > grey[:, :-1]).flatten())
    return f"{int(bits, 2):064x}"


def image_facts(path):
    """File hash, size and difference hash; reads pixels but scores nothing."""
    from PIL import Image
    from activevision.artifacts import sha256_file
    with Image.open(path) as image:
        width, height = image.size
        dhash = difference_hash(image)
    return {"source_sha256": sha256_file(Path(path)), "width": width, "height": height, "dhash": dhash}


def exclusions(rows):
    """Reason each excluded source is left out; duplicates are checked across the whole dataset."""
    from collections import Counter
    contents, hashes = Counter(r["source_sha256"] for r in rows), Counter(r["dhash"] for r in rows)
    reasons = {}
    for r in rows:
        if contents[r["source_sha256"]] > 1:
            reasons[r["path"]] = "duplicate_content"
        elif hashes[r["dhash"]] > 1:
            reasons[r["path"]] = "near_duplicate"
        elif r["category"] not in SIZES:
            reasons[r["path"]] = "category_not_used"
        elif (r["width"], r["height"]) != SIZES[r["category"]]:
            reasons[r["path"]] = "other_size"
    return reasons


def catalogue(data, workers=None):
    from concurrent.futures import ProcessPoolExecutor
    rows = [r for category in DATASET_CATEGORIES for r in list_sources(data, category)]
    with ProcessPoolExecutor(workers or CACHE_WORKERS) as pool:
        facts = list(pool.map(image_facts, [r["path"] for r in rows], chunksize=64))
    return [{**r, **f} for r, f in zip(rows, facts)]


def split_category(rows):
    """Lowest g1 ranks to the hold-out, then calibration, then development; the rest train."""
    result = {pool: [] for pool in (*POOLS, "train", "val")}
    for label in (0, 1):
        ordered = sorted((r for r in rows if r["label"] == label), key=lambda r: rank(r["source_sha256"]))
        start = 0
        for pool in POOLS:
            count = COUNTS[pool][label]
            if start + count > len(ordered):
                raise ValueError(f"too few sources for {pool}, label {label}")
            result[pool].extend(ordered[start:start + count])
            start += count
        rest = ordered[start:]
        n_val = min(VAL_CAP, max(2, len(rest) // 5))
        if len(rest) - n_val < 2:
            raise ValueError(f"too few classifier sources for label {label}")
        result["val"].extend(rest[:n_val])
        result["train"].extend(rest[n_val:])
    return result


def prepare(data=DATA, output=OUTPUT):
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    if (output / "plan.json").exists():
        raise FileExistsError("the g1 plan is frozen once")
    if not (output / "costs.json").exists():
        raise ValueError("measure costs first: they are frozen before any 3CAD image is read")
    found = sorted(p.name for p in data.iterdir() if p.is_dir())
    if tuple(found) != tuple(sorted(DATASET_CATEGORIES)):
        raise ValueError(f"unexpected 3CAD categories {found}")
    rows = catalogue(data)
    reasons = exclusions(rows)
    columns = ["path", "source_sha256", "category", "label", "width", "height"]
    excluded = pd.DataFrame([{**{k: r[k] for k in columns}, "reason": reasons[r["path"]]}
                             for r in rows if r["path"] in reasons], columns=[*columns, "reason"])
    categories, holdout = {}, []
    for category in CATEGORIES:
        split = split_category([r for r in rows if r["category"] == category and r["path"] not in reasons])
        holdout.extend(split.pop("holdout"))
        categories[category] = split
    (output / "holdout").mkdir(parents=True)
    atomic_write_csv(output / "excluded.csv", excluded)
    manifest = pd.DataFrame([{k: r[k] for k in ("source_sha256", "category", "path")} for r in holdout])
    labels = pd.DataFrame([{k: r[k] for k in ("source_sha256", "label", "defect_type")} for r in holdout])
    atomic_write_csv(output / "holdout" / "manifest.csv", manifest)
    atomic_write_csv(output / "holdout" / "labels.csv", labels)
    atomic_write_json(output / "holdout" / "record.json", {
        "sources": len(holdout), "anomalous": int(labels.label.sum()),
        "per_category": labels.join(manifest.category).groupby("category").label.agg(["size", "sum"]).to_dict("index"),
        "excluded": {k: int(v) for k, v in excluded.groupby("reason").size().items()},
        "note": ("3CAD was downloaded on 2026-11-07 and never read by this project before. Pools are fixed by g1 "
                 "rank from file hashes, sizes, difference hashes and folder labels; no image was scored.")})
    pool_counts = {c: {p: {"normal": sum(r["label"] == 0 for r in v), "anomalous": sum(r["label"] == 1 for r in v)}
                       for p, v in s.items()} for c, s in categories.items()}
    plan = {"schema": PLAN_SCHEMA, "experiment_variant": VARIANT,
            "frozen_at": datetime.now(timezone.utc).isoformat(), "data_root": str(data.resolve()),
            "config": str((ROOT / CONFIG).resolve()), "protocol": str((ROOT / PROTOCOL).resolve()),
            "costs_sha256": sha256_file(output / "costs.json"), "source_size": SOURCE, "views": [LOOK, REINSPECT],
            "conditions": [list(c) for c in CONDITIONS], "restorations": list(RESTORATIONS),
            "counts_rule": {k: list(v) for k, v in COUNTS.items()}, "sizes": {c: list(s) for c, s in SIZES.items()},
            "categories": categories, "counts": pool_counts,
            "excluded": {"path": str((output / "excluded.csv").resolve()), "sha256": sha256_file(output / "excluded.csv"),
                         "by_reason": {k: int(v) for k, v in excluded.groupby("reason").size().items()}},
            "holdout": {name: {"path": str((output / "holdout" / f"{name}.csv").resolve()),
                               "sha256": sha256_file(output / "holdout" / f"{name}.csv")}
                        for name in ("manifest", "labels")},
            "holdout_record_sha256": sha256_file(output / "holdout" / "record.json"),
            "holdout_counts": {"normal": int((labels.label == 0).sum()), "anomalous": int(labels.label.sum())},
            "holdout_mix": float(labels.label.mean()),
            "reserved_confirmation_hashes": sorted(r["source_sha256"] for r in holdout)}
    atomic_write_json(output / "plan.json", plan)
    atomic_write_json(output / "status.json", {"status": "G1_RESERVED_NOT_TRAINED", "confirmation_evaluated": False})
    return plan


def verify(plan_path):
    from activevision.artifacts import sha256_file
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != PLAN_SCHEMA or tuple(plan["categories"]) != CATEGORIES:
        raise ValueError("not a g1 plan")
    for name, entry in plan["holdout"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"hold-out {name} changed")
    if sha256_file(plan_path.parent / "costs.json") != plan["costs_sha256"]:
        raise ValueError("costs changed after the plan was frozen")
    reserved = set(plan["reserved_confirmation_hashes"])
    for category, split in plan["categories"].items():
        for pool, rows in split.items():
            if reserved & {r["source_sha256"] for r in rows}:
                raise ValueError(f"hold-out source in {category}/{pool}")
    return plan


# --- images and outcomes ------------------------------------------------------------

def source_image(path):
    """The 512 px source, by area interpolation; every g1 source is at least 512 px on each side."""
    import cv2
    from activevision.data.mvtec import load_image
    image = load_image(Path(path))
    if min(image.shape[:2]) < SOURCE:
        raise ValueError("g1 sources are never enlarged")
    return cv2.resize(image, (SOURCE, SOURCE), interpolation=cv2.INTER_AREA)


def degraded(source, source_sha256, axis, severity, seed=None):
    from activevision.data.degrade import degrade, resolution_scale
    if not severity:
        return source
    return degrade(source, axis, severity, degradation_seed(source_sha256, axis, severity) if seed is None else seed,
                   scale=resolution_scale(SOURCE, REINSPECT))


def view(image, size):
    import cv2
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


class Restorers:
    def __init__(self):
        from activevision.restoration.classical import ClassicalRestorer
        self.classical = {key: ClassicalRestorer(operations=ops) for key, ops in r1.CLASSICAL.items()}

    def restore(self, image, restoration):
        return image if restoration == "none" else self.classical[restoration].restore(image).image

    def variants(self, image):
        return {r: self.restore(image, r) for r in RESTORATIONS}


def state_views(source, source_sha256, restorers):
    """Per condition: the five restorations of each view, and the gate features of the unrestored look."""
    states = []
    for axis, severity in CONDITIONS:
        base = degraded(source, source_sha256, axis, severity)
        views = {size: restorers.variants(view(base, size)) for size in (LOOK, REINSPECT)}
        states.append((axis, severity, views, r1.view_features(views[LOOK]["none"])))
    return states


def classify(runner, views):
    import torch
    from activevision.data.mvtec import to_tensor
    return runner.predict(torch.stack([to_tensor(v) for v in views])).prob


def state_probabilities(runner, states):
    """Raw probabilities for every state and outcome key of one source, one batch per view size."""
    probs = {size: classify(runner, [s[2][size][r] for s in states for r in RESTORATIONS]) for size in (LOOK, REINSPECT)}
    n = len(RESTORATIONS)
    return [{f"{r}@{size}": float(probs[size][i * n + j]) for size in (LOOK, REINSPECT) for j, r in enumerate(RESTORATIONS)}
            for i in range(len(states))]


def outcome_columns(label, raw, calibration):
    raw = np.asarray([raw[k] for k in OUTCOME_KEYS], dtype=float)
    prob, pred = calibration.apply(raw), calibration.predict(raw)
    row = {}
    for key, p, y in zip(OUTCOME_KEYS, prob, pred):
        row.update({f"{key}|prob": float(p), f"{key}|pred": int(y), f"{key}|correct": int(y == label),
                    f"{key}|conf": float(max(p, 1 - p))})
    return row


def generate(runner, calibration, restorers, sources, category, split):
    rows = []
    for source in sources:
        states = state_views(source_image(source["path"]), source["source_sha256"], restorers)
        for (axis, severity, _, features), raw in zip(states, state_probabilities(runner, states)):
            rows.append({"state_id": state_id(source["source_sha256"], axis, severity),
                         "source_sha256": source["source_sha256"], "category": category, "split": split,
                         "axis": axis, "severity": severity, "label": int(source["label"]), **features,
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


# --- restoration-aware classifiers -----------------------------------------------------

def checkpoint_path(directory, category):
    return directory / f"classifier_{category}.pt"


def cache_path(directory, row):
    return directory / "cache" / row["category"] / f"{row['source_sha256']}.png"


def _cache_one(job):
    path, target = job
    if Path(target).exists():
        return
    from PIL import Image
    temporary = Path(target).with_suffix(".tmp.png")
    Image.fromarray(source_image(path)).save(temporary)
    os.replace(temporary, target)


def cache_sources(directory, rows, workers=None):
    """Exact 512 px sources of classifier-pool images, stored losslessly to speed training."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(r["path"], str(cache_path(directory, r))) for r in rows]
    for _, target in jobs:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers or CACHE_WORKERS) as pool:
        list(pool.map(_cache_one, jobs, chunksize=16))


class RobustViews:
    """Training views over every condition and restoration; epoch and size are shared with workers."""

    def __init__(self, rows, directory, train):
        import torch
        self.items = [(str(cache_path(directory, r)), int(r["label"]), r["source_sha256"]) for r in rows]
        self.train = bool(train)
        self.image_size = LOOK
        self.state = torch.tensor([0, LOOK], dtype=torch.int64).share_memory_()
        self._restorers = None

    def set_epoch(self, epoch):
        self.state[0] = int(epoch)

    def set_resolution(self, size):
        self.state[1] = int(size)

    def __len__(self):
        return len(self.items)

    def sample(self, index):
        """The condition, restoration and flips one item gets in the current epoch."""
        if not self.train:
            axis, severity = CONDITIONS[index % len(CONDITIONS)]
            return axis, severity, "none", None, False, False
        rng = np.random.default_rng([TRAIN_SEED, int(self.state[0]), index])
        axis, severity = CONDITIONS[int(rng.integers(len(CONDITIONS)))]
        restoration = "none" if rng.random() < RESTORE_PROBABILITY else CLASSICAL[int(rng.integers(len(CLASSICAL)))]
        return axis, severity, restoration, int(rng.integers(2**31 - 1)), bool(rng.random() < .5), bool(rng.random() < .5)

    def __getitem__(self, index):
        from activevision.data.mvtec import load_image, to_tensor
        if self._restorers is None:
            self._restorers = Restorers()
        path, label, sha = self.items[index]
        axis, severity, restoration, seed, flip_x, flip_y = self.sample(index)
        image = degraded(load_image(Path(path)), sha, axis, severity, seed=seed)
        out = self._restorers.restore(view(image, int(self.state[1])), restoration)
        if flip_x:
            out = out[:, ::-1]
        if flip_y:
            out = out[::-1]
        return {"image": to_tensor(np.ascontiguousarray(out)), "label": label}


def validation_probabilities(runner, rows, directory):
    """Calibration views: every condition, restoration and size of each validation source."""
    from activevision.data.mvtec import load_image
    restorers, labels, probs = Restorers(), [], []
    for row in rows:
        states = state_views(load_image(cache_path(directory, row)), row["source_sha256"], restorers)
        for raw in state_probabilities(runner, states):
            probs.extend(raw[k] for k in OUTCOME_KEYS)
            labels.extend([int(row["label"])] * len(OUTCOME_KEYS))
    return np.asarray(labels), np.asarray(probs)


def train_category(directory, plan, category, config, plan_hash):
    import torch
    from torch.utils.data import DataLoader
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.calibration import fit_calibration
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner, train_classifier
    from activevision.seeding import set_seed

    split = plan["categories"][category]
    cache_sources(directory, split["train"] + split["val"])
    train_set, val_set = RobustViews(split["train"], directory, True), RobustViews(split["val"], directory, False)
    labels = [int(r["label"]) for r in split["train"]]
    counts = [max(1, labels.count(0)), max(1, labels.count(1))]
    weights = torch.tensor([len(labels) / (2 * c) for c in counts], dtype=torch.float32)
    pin = config.device == "cuda"
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True, num_workers=LOADER_WORKERS,
                              persistent_workers=True, pin_memory=pin, generator=torch.Generator().manual_seed(0))
    val_loader = DataLoader(val_set, batch_size=config.batch_size, num_workers=0, pin_memory=pin)
    set_seed(0)
    model = BinaryClassifier(config.backbone, pretrained=config.pretrained, allow_random_fallback=False)
    print(f"Training {category}: {len(labels)} train ({sum(labels)} anomalous), {len(split['val'])} validation",
          flush=True)
    history = train_classifier(model, train_loader, val_loader, epochs=config.epochs,
                               learning_rate=config.learning_rate, weight_decay=config.weight_decay,
                               device=config.device, class_weights=weights, verbose=True,
                               resolution_choices=(LOOK, REINSPECT))
    runner = ClassifierRunner(model, device=config.device)
    calibration = fit_calibration(*validation_probabilities(runner, split["val"], directory)).to_dict()
    path = checkpoint_path(directory, category)
    temporary = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "backbone": config.backbone, "seed": 0, "calibration": calibration,
                "calibration_scope": "pooled_over_g1_conditions_restorations_and_both_view_sizes"}, temporary)
    os.replace(temporary, path)
    atomic_write_json(path.with_suffix(".json"), {
        "plan_sha256": plan_hash, "checkpoint_sha256": sha256_file(path), "training_history": history,
        "training": "restoration_aware", "restore_probability": RESTORE_PROBABILITY,
        "train_sources": len(labels), "train_anomalous": sum(labels), "val_sources": len(split["val"])})


def load_classifier(directory, category, plan_hash, device):
    return r1.load_classifier(directory, category, plan_hash, device)


def classifier_hashes(directory):
    from activevision.artifacts import sha256_file
    return {c: sha256_file(checkpoint_path(directory, c)) for c in CATEGORIES}


# --- run --------------------------------------------------------------------------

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


def _implementation():
    from activevision import calibration
    from activevision.artifacts import sha256_file
    from activevision.data import degrade, mvtec
    from activevision.decision import gates, selective, selective_exact
    from activevision.models import classifier
    from activevision.restoration import classical
    modules = {"g1": Path(__file__), "restore_first": Path(rf.__file__), "r1": Path(r1.__file__),
               "selective_exact": Path(selective_exact.__file__), "selective": Path(selective.__file__),
               "gates": Path(gates.__file__), "degrade": Path(degrade.__file__), "classical": Path(classical.__file__),
               "classifier": Path(classifier.__file__), "calibration": Path(calibration.__file__),
               "mvtec": Path(mvtec.__file__)}
    return {name: sha256_file(path) for name, path in modules.items()}


def _contract(plan_path):
    from activevision.artifacts import sha256_file
    return {"plan_sha256": sha256_file(plan_path), "costs_sha256": sha256_file(plan_path.parent / "costs.json"),
            "config_sha256": sha256_file(ROOT / CONFIG), "implementation_sha256": _implementation()}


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
        status = {"status": "G1_DEVELOPMENT_READY", "plan_sha256": plan_hash,
                  "ledger_sha256": sha256_file(directory / "development_ledger.csv"),
                  "classifiers": classifier_hashes(directory), "states": int(len(ledger)),
                  "confirmation_evaluated": False}
        atomic_write_json(directory / "status.json", status)
        return status


# --- policy -----------------------------------------------------------------------

def restore_price(costs, restoration, size):
    return 0. if restoration == "none" else float(costs["restoration"][f"{restoration}@{size}"])


def _prices(costs, restoration, size):
    return np.array([restore_price(costs, r, size) for r in np.asarray(restoration)], dtype=float)


def first_cost(costs, restoration):
    return _prices(costs, restoration, LOOK)


def reinspect_cost(costs, restoration):
    return float(costs["reinspect_pass"]) + _prices(costs, restoration, REINSPECT)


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


def restoration_rows(w, costs, cost_weight=COST_WEIGHT):
    """Long rows for the restore-first gate: 128 px correctness change of each restoration."""
    before = w[f"none@{LOOK}|correct"].astype(int)
    frames = []
    for r in RESTORATIONS:
        after = w[f"{r}@{LOOK}|correct"].astype(int)
        cost = restore_price(costs, r, LOOK)
        frames.append(w[["state_id", "source_sha256", "category", "label", *FEATURES]].assign(
            action_key="stop" if r == "none" else r, before_correct=before, after_correct=after,
            risk_reduction=after - before, helpful=(after > before).astype(int), harmful=(after < before).astype(int),
            incremental_cost=cost, expected_utility=after - before - cost_weight * cost))
    return pd.concat(frames, ignore_index=True)


def fit_gate(w, costs, seed=0):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(GATE_THREADS):
        return rf.fit_models(restoration_rows(w, costs), FEATURES, seed=seed)


def choose_restoration(models, w, penalty):
    if models is None:
        return np.full(len(w), "none", dtype=object)
    x = w[list(FEATURES)].to_numpy(dtype=float)
    scores = pd.DataFrame({a: u.predict(x) - penalty * h.predict_proba(x)[:, 1] for a, (u, h) in models.items()})
    return np.where(scores.max(axis=1) > 0, scores.idxmax(axis=1), "none").astype(object)


def _reinspection(w, restoration, costs, cost_weight=COST_WEIGHT):
    first = _pick(w, restoration, LOOK, "correct")
    second = _pick(w, restoration, REINSPECT, "correct")
    return (_pick(w, restoration, LOOK, "conf"), second - first - cost_weight * reinspect_cost(costs, restoration),
            ((first == 1) & (second == 0)).astype(float))


def fit_tau(w, restoration, penalty, costs):
    """One global threshold: re-inspect when the first look's confidence is below it."""
    confidence, utility, harm = _reinspection(w, restoration, costs)
    return max(TAU_GRID, key=lambda t: (float(np.where(confidence < t, utility - penalty * harm, 0).mean()), -t))


class Policy:
    """Restore-first gate (``models``; None means never restore) and re-inspection threshold ``tau``."""

    def __init__(self, models, tau, penalty):
        self.models, self.tau, self.penalty = models, float(tau), float(penalty)

    @classmethod
    def fit(cls, w, costs, penalty, seed=0, restore=True):
        models = fit_gate(w, costs, seed) if restore else None
        return cls(models, fit_tau(w, choose_restoration(models, w, penalty), penalty if restore else 0., costs), penalty)

    def apply(self, w, costs, cost_weight=COST_WEIGHT):
        restoration = choose_restoration(self.models, w, self.penalty)
        confidence = _pick(w, restoration, LOOK, "conf")
        reinspect = confidence < self.tau
        final_correct = np.where(reinspect, _pick(w, restoration, REINSPECT, "correct"),
                                 _pick(w, restoration, LOOK, "correct"))
        final_conf = np.where(reinspect, _pick(w, restoration, REINSPECT, "conf"), confidence)
        stop = w[f"none@{LOOK}|correct"].to_numpy(int)
        cost = first_cost(costs, restoration) + np.where(reinspect, reinspect_cost(costs, restoration), 0.)
        return pd.DataFrame({"state_id": w.state_id.to_numpy(), "source_sha256": w.source_sha256.to_numpy(),
                             "category": w.category.to_numpy(), "label": w.label.to_numpy(),
                             "restoration": restoration, "reinspect": reinspect, "stop_correct": stop,
                             "final_correct": final_correct.astype(int), "final_conf": final_conf, "cost": cost,
                             "utility": final_correct - stop - cost_weight * cost,
                             "harm": ((stop == 1) & (final_correct == 0)).astype(int)})


# --- metrics ----------------------------------------------------------------------

def oracle_utility(w, costs, cost_weight=COST_WEIGHT):
    """Hindsight best over STOP and all ten outcomes, each priced as the policy would pay."""
    stop = w[f"none@{LOOK}|correct"].to_numpy(int)
    best = np.zeros(len(w))
    for r in RESTORATIONS:
        look = restore_price(costs, r, LOOK)
        second = look + float(costs["reinspect_pass"]) + restore_price(costs, r, REINSPECT)
        for size, cost in ((LOOK, look), (REINSPECT, second)):
            best = np.maximum(best, w[f"{r}@{size}|correct"].to_numpy(int) - stop - cost_weight * cost)
    return best


def reweighted(frame, column, share):
    per_source = frame.groupby("source_sha256").agg(value=(column, "mean"), label=("label", "first"))
    return float(share * per_source[per_source.label == 1].value.mean()
                 + (1 - share) * per_source[per_source.label == 0].value.mean())


def restoration_metrics(w, applied, costs, cost_weight=COST_WEIGHT):
    stop = w[f"none@{LOOK}|correct"].to_numpy(int)
    candidates = np.concatenate([(stop == 1) & (w[f"{r}@{LOOK}|correct"].to_numpy(int) == 0) for r in CLASSICAL])
    restoration = applied.restoration.to_numpy()
    restored = restoration != "none"
    first = _pick(w, restoration, LOOK, "correct")
    harmed, helped = (stop == 1) & (first == 0), (stop == 0) & (first == 1)
    per_category = pd.Series(restored, index=applied.category).groupby(level=0).sum().reindex(
        sorted(set(applied.category)), fill_value=0)
    baseline = float(candidates.mean())
    selected = float(harmed[restored].mean()) if restored.any() else 0.
    net = first - stop - cost_weight * first_cost(costs, restoration)
    metrics = {"restoration_rate": float(restored.mean()), "min_restorations_per_category": int(per_category.min()),
               "baseline_restoration_harmful_rate": baseline, "selected_restoration_harmful_rate": selected,
               "selected_restoration_helpful_rate": float(helped[restored].mean()) if restored.any() else 0.,
               "selected_restoration_net_utility": float(net[restored].mean()) if restored.any() else 0.,
               "restoration_harm_reduction": (1 - selected / baseline) if restored.any() and baseline > 0 else 0.}
    metrics["restoration_useful"] = bool(metrics["restoration_rate"] > 0 and metrics["selected_restoration_net_utility"] > 0
                                         and metrics["selected_restoration_helpful_rate"] > metrics["selected_restoration_harmful_rate"])
    return metrics


def evaluate(w, applied, cascade, costs, mix):
    return {"states": int(len(applied)), "sources": int(applied.source_sha256.nunique()),
            "mean_stop_correct": float(applied.stop_correct.mean()),
            "gain_over_stop": float(applied.utility.mean()), "cascade_gain_over_stop": float(cascade.utility.mean()),
            "gain_over_cascade": float(applied.utility.mean() - cascade.utility.mean()),
            "harmful_action_rate": float(applied.harm.mean()), "reinspect_rate": float(applied.reinspect.mean()),
            "harm_at_half_anomalous": reweighted(applied, "harm", .5),
            "gain_over_cascade_at_mix": reweighted(applied.assign(gap=applied.utility - cascade.utility.to_numpy()), "gap", mix),
            "accuracy": {"stop": float(applied.stop_correct.mean()), "policy": float(applied.final_correct.mean()),
                         "cascade": float(cascade.final_correct.mean())},
            "sequential_oracle_gain": float(oracle_utility(w, costs).mean() - applied.utility.mean()),
            **restoration_metrics(w, applied, costs)}


def deployment_feasibility(applied, target_risk=TARGET_RISK):
    """Fit the review threshold on one half of the sources by g1 rank, score it on the other, both ways."""
    from activevision.decision.selective_exact import evaluate_threshold, fit_exact_selective_threshold
    first_half = applied.source_sha256.map(lambda s: int(rank(s)[0], 16) < 8).to_numpy()
    correct, risk = applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy()
    halves = []
    for fitted in (first_half, ~first_half):
        threshold, _ = fit_exact_selective_threshold(correct[fitted], risk[fitted], target_risk=target_risk, delta=DELTA)
        if threshold is None:
            halves.append({"supported": False})
            continue
        halves.append({"supported": True, "threshold": threshold.threshold,
                       **evaluate_threshold(threshold, correct[~fitted], risk[~fitted])})
    passed = all(h["supported"] and h["evaluation_coverage"] >= MIN_DEV_COVERAGE
                 and h["evaluation_selective_risk"] is not None and h["evaluation_selective_risk"] <= MAX_DEV_RISK
                 for h in halves)
    return {"halves": halves, "passed": bool(passed)}


def holdout_mix(plan):
    return float(plan["holdout_mix"])


def out_of_fold(w, costs, lambdas=LAMBDAS, folds=FOLDS):
    from sklearn.model_selection import GroupKFold
    applied = {penalty: [] for penalty in lambdas}
    cascades = []
    for fold, (train, held) in enumerate(GroupKFold(folds).split(w, groups=w.source_sha256)):
        training, validation = w.iloc[train], w.iloc[held]
        if set(training.source_sha256) & set(validation.source_sha256):
            raise ValueError("source leakage across folds")
        models = fit_gate(training, costs, seed=fold)
        for penalty in lambdas:
            restoration = choose_restoration(models, training, penalty)
            applied[penalty].append(Policy(models, fit_tau(training, restoration, penalty, costs), penalty)
                                    .apply(validation, costs))
        cascades.append(Policy.fit(training, costs, 0., restore=False).apply(validation, costs))
    cascade = pd.concat(cascades).set_index("state_id")
    return {p: pd.concat(f, ignore_index=True) for p, f in applied.items()}, cascade


def leave_one_category_out(w, costs, penalty):
    return {category: float(Policy.fit(w[w.category != category], costs, penalty)
                            .apply(w[w.category == category], costs).utility.mean())
            for category in sorted(set(w.category))}


def qualifies(metrics, loco, deployment, n_categories):
    rules = {"harm_at_half_anomalous": metrics["harm_at_half_anomalous"] <= MAX_HARM_AT_HALF,
             "gain_over_cascade_at_mix": metrics["gain_over_cascade_at_mix"] >= MIN_GAIN_OVER_CASCADE_AT_MIX,
             "restoration_rate": metrics["restoration_rate"] >= MIN_RESTORE_RATE,
             "restoration_useful": metrics["restoration_useful"],
             "restoration_harm_reduction": metrics["restoration_harm_reduction"] >= MIN_HARM_REDUCTION,
             "restored_per_category": metrics["min_restorations_per_category"] >= MIN_RESTORED_PER_CATEGORY,
             "sequential_headroom": metrics["sequential_oracle_gain"] >= MIN_HEADROOM,
             "leave_one_category_out": len(loco) == n_categories and min(loco.values()) >= MIN_LOCO_GAIN,
             "deployment_feasibility": deployment["passed"]}
    return {k: bool(v) for k, v in rules.items()}


def choose_penalty(w, costs, mix, lambdas=LAMBDAS):
    oof, cascade = out_of_fold(w, costs, lambdas)
    indexed = w.set_index("state_id")
    records, chosen = [], None
    for penalty in lambdas:
        applied = oof[penalty]
        rows = indexed.loc[applied.state_id].reset_index()
        metrics = evaluate(rows, applied, cascade.loc[applied.state_id].reset_index(), costs, mix)
        loco = leave_one_category_out(w, costs, penalty)
        deployment = deployment_feasibility(applied)
        rules = qualifies(metrics, loco, deployment, len(set(w.category)))
        record = {"lambda": penalty, **metrics, "loco_gain_over_stop": loco, "deployment_feasibility": deployment,
                  "rules": rules, "qualifies": all(rules.values())}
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
        if status.get("status") != "G1_DEVELOPMENT_READY" or sha256_file(ledger) != status["ledger_sha256"]:
            raise ValueError("development ledger is not ready or changed")
    w = pd.read_csv(ledger)
    validate_ledger(w)
    if set(w.source_sha256) & set(plan["reserved_confirmation_hashes"]):
        raise ValueError(f"hold-out source found in {split} rows")
    return plan, w


def _rules():
    return {"max_harm_at_half_anomalous": MAX_HARM_AT_HALF, "min_gain_over_cascade_at_mix": MIN_GAIN_OVER_CASCADE_AT_MIX,
            "min_restoration_rate": MIN_RESTORE_RATE, "min_restoration_harm_reduction": MIN_HARM_REDUCTION,
            "min_restored_per_category": MIN_RESTORED_PER_CATEGORY, "min_sequential_headroom": MIN_HEADROOM,
            "min_leave_one_category_out_gain": MIN_LOCO_GAIN, "min_development_coverage": MIN_DEV_COVERAGE,
            "max_development_selective_risk": MAX_DEV_RISK}


def fit(plan_path=OUTPUT / "plan.json", output=POLICY):
    import joblib
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    if output.exists():
        raise FileExistsError("the g1 policy is fitted once")
    plan, w = _ready_ledger(plan_path, "development")
    protocol = load_voi_protocol(Path(plan["protocol"]))
    if protocol.cost_weight != COST_WEIGHT or protocol.target_risk != TARGET_RISK:
        raise ValueError("protocol cost weight or target risk differs from the pre-registered values")
    prices, mix = load_costs(plan_path.parent), holdout_mix(plan)
    chosen, records = choose_penalty(w, prices, mix)
    output.mkdir(parents=True)
    atomic_write_json(output / "selection.json", {"lambdas": list(LAMBDAS), "folds": FOLDS, "chosen": chosen,
                                                  "records": records, "holdout_mix": mix, "rules": _rules()})
    base = {"schema": POLICY_SCHEMA, "plan_sha256": sha256_file(plan_path),
            "ledger_sha256": sha256_file(plan_path.parent / "development_ledger.csv"),
            "costs_sha256": sha256_file(plan_path.parent / "costs.json"),
            "selection_sha256": sha256_file(output / "selection.json"), "holdout_rows_used": 0}
    if chosen is None:
        atomic_write_json(output / "policy.json", {**base, "status": "DEVELOPMENT_NO_GO"})
        return {"status": "DEVELOPMENT_NO_GO", "records": records}
    final = Policy.fit(w, prices, chosen)
    cascade = Policy.fit(w, prices, 0., restore=False)
    folds = {c: Policy.fit(w[w.category != c], prices, chosen) for c in CATEGORIES}
    joblib.dump({"policy": final, "cascade": cascade, "folds": folds}, output / "policy.joblib")
    in_sample = evaluate(w, final.apply(w, prices), cascade.apply(w, prices), prices, mix)
    policy = {**base, "status": "DEVELOPMENT_POLICY_CHOSEN", "lambda": chosen, "tau": final.tau,
              "cascade_tau": cascade.tau, "fold_taus": {c: p.tau for c, p in folds.items()},
              "features": list(FEATURES), "restorations": list(RESTORATIONS), "costs": prices,
              "cost_weight": COST_WEIGHT, "policy_joblib_sha256": sha256_file(output / "policy.joblib"),
              "report_only_in_sample": in_sample, "calibration_evaluated": False, "confirmation_evaluated": False}
    atomic_write_json(output / "policy.json", policy)
    return {"status": policy["status"], "lambda": chosen, "records": records}


def load_policy(directory=POLICY):
    import joblib
    from activevision.artifacts import sha256_file
    policy = json.loads((directory / "policy.json").read_text())
    if policy.get("schema") != POLICY_SCHEMA or policy.get("status") != "DEVELOPMENT_POLICY_CHOSEN":
        raise ValueError("no chosen g1 policy")
    for name, key in (("selection.json", "selection_sha256"), ("policy.joblib", "policy_joblib_sha256")):
        if sha256_file(directory / name) != policy[key]:
            raise ValueError(f"{name} changed after fitting")
    return policy, joblib.load(directory / "policy.joblib")


def review_status(threshold):
    """``CALIBRATION_PASS`` only when the threshold exists and accepts enough calibration states."""
    if threshold is None:
        return "CALIBRATION_NO_GO"
    return "CALIBRATION_PASS" if threshold.coverage >= MIN_CALIBRATION_COVERAGE else "CALIBRATION_NO_GO"


def calibrate(plan_path=OUTPUT / "plan.json", policy_dir=POLICY):
    """Generate calibration outcomes and fit the review threshold; never touches the hold-out."""
    from activevision.artifacts import atomic_write_json, sha256_file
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
    prices = policy["costs"]
    applied = bundle["policy"].apply(w, prices)
    threshold, tested = fit_exact_selective_threshold(applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy(),
                                                      target_risk=TARGET_RISK, delta=DELTA)
    review = {"status": review_status(threshold), "target_risk": TARGET_RISK, "delta": DELTA,
              "supported": threshold is not None, "min_calibration_coverage": MIN_CALIBRATION_COVERAGE,
              "threshold": threshold.as_dict() if threshold else None, "tested": tested,
              "calibration_ledger_sha256": sha256_file(directory / "calibration_ledger.csv"),
              "calibration_states": int(len(w)), "report_only_calibration_metrics":
                  evaluate(w, applied, bundle["cascade"].apply(w, prices), prices, holdout_mix(plan))}
    atomic_write_json(policy_dir / "review.json", review)
    return review


def seal(plan_path=OUTPUT / "plan.json", policy_dir=POLICY, output=SEAL):
    """Bind everything the confirmation uses; reads neither hold-out labels nor outcomes."""
    from activevision.artifacts import atomic_write_json, sha256_file
    if output.exists():
        raise FileExistsError("the g1 seal is written once")
    policy, _ = load_policy(policy_dir)
    plan = verify(plan_path)
    review = json.loads((policy_dir / "review.json").read_text())
    if review.get("status") != "CALIBRATION_PASS":
        raise ValueError("calibration did not pass; the hold-out stays unread")
    directory = plan_path.parent
    files = {"plan": plan_path, "manifest": Path(plan["holdout"]["manifest"]["path"]),
             "labels": Path(plan["holdout"]["labels"]["path"]), "record": directory / "holdout" / "record.json",
             "costs": directory / "costs.json", "development_ledger": directory / "development_ledger.csv",
             "calibration_ledger": directory / "calibration_ledger.csv", "runner_contract": directory / "runner_contract.json",
             "policy": policy_dir / "policy.json", "policy_bundle": policy_dir / "policy.joblib",
             "selection": policy_dir / "selection.json", "review": policy_dir / "review.json",
             "protocol": Path(plan["protocol"]), "config": Path(plan["config"])}
    if sha256_file(files["calibration_ledger"]) != review["calibration_ledger_sha256"]:
        raise ValueError("calibration ledger changed after the review threshold")
    data = {"schema": SEAL_SCHEMA, "files": {k: {"path": str(Path(p).resolve()), "sha256": sha256_file(Path(p))}
                                             for k, p in files.items()},
            "classifiers": classifier_hashes(directory), "implementation_sha256": _implementation(),
            "source_hashes": plan["reserved_confirmation_hashes"], "holdout_mix": holdout_mix(plan),
            "min_sources": MIN_SOURCES, "lambda": policy["lambda"], "tau": policy["tau"],
            "cascade_tau": policy["cascade_tau"], "review_threshold": review["threshold"],
            "scope": "cad3_holdout_not_other_datasets", "confirmation_evaluated": False,
            "ppo_authorized": False, "deployment_authorized": False}
    atomic_write_json(output, data)
    return data


def load_seal(path=SEAL):
    from activevision.artifacts import sha256_file
    data = json.loads(path.read_text())
    if data.get("schema") != SEAL_SCHEMA:
        raise ValueError("not a g1 seal")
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
    """The frozen v5 gate on measured 3CAD evidence, plus source count and usefulness."""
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
    status = ("CAD3_G1_RESEARCH_AND_DEPLOYMENT_GO" if deployment else
              "CAD3_G1_RESEARCH_GO_DEPLOYMENT_BLOCKED" if research else "CAD3_G1_RESEARCH_NO_GO")
    return {"status": status, "checks": checks, "inspection_passed": bool(inspection),
            "research_authorized": research, "deployment_authorized": deployment,
            "restoration_claim_authorized": bool(restoration and metrics["restoration_useful"]),
            "ppo_started": False, "risk_interpretation": "measured_on_cad3_holdout_not_other_datasets"}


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
        raise FileExistsError("the g1 confirmation runs once")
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
        prices, mix = policy["costs"], data["holdout_mix"]
        applied, cascade = bundle["policy"].apply(w, prices), bundle["cascade"].apply(w, prices)
        metrics = evaluate(w, applied, cascade, prices, mix)
        folds = {c: float(bundle["folds"][c].apply(w[w.category == c], prices).utility.mean()) for c in CATEGORIES}
        risk = {"supported": True, **evaluate_threshold(SelectiveThreshold(**review["threshold"]),
                                                        applied.final_correct.to_numpy(),
                                                        1 - applied.final_conf.to_numpy())}
        result = {"schema": "cad3_g1_result_v1", "seal_sha256": attempt["seal_hash"],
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
    sub.add_parser("costs")
    sub.add_parser("prepare")
    s = sub.add_parser("run")
    s.add_argument("--authorize-training", action="store_true")
    sub.add_parser("fit")
    sub.add_parser("calibrate")
    sub.add_parser("seal")
    s = sub.add_parser("confirm")
    s.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    if args.stage == "costs":
        result = costs()
    elif args.stage == "prepare":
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
