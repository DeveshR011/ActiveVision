"""3CAD g2: a full-resolution second look and a learned re-inspection gate.

Spec: docs/superpowers/specs/2026-11-07-cad3-g2-design.md. Stages:

- ``costs``: price the 512 px pass and pick the training batch before any g2 outcome exists;
- ``plan``: bind g1's frozen pools, first-look classifiers, costs and development ledger;
- ``run``: train one 512 px second-look classifier per category and add its development outcomes;
- ``fit``: choose λ out of fold on development, with g1's margins;
- ``calibrate``: generate calibration outcomes and fit the review threshold;
- ``seal``: bind everything before any hold-out outcome exists;
- ``confirm``: the one-shot hold-out evaluation through the frozen v5 gate.

The first look is g1's, unchanged. The second look is a ResNet-18 on the degraded 512 px
source itself. Confidence is centred on each category's decision threshold.
"""

import argparse
import hashlib
import json
import math
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.decision import restore_first as rf
from activevision.experiments import cad3_g1 as g1
from activevision.experiments import restoration_r1 as r1

ROOT = g1.ROOT
VARIANT = "cad3_g2"
G1 = Path("outputs/cad3_g1")
OUTPUT = Path("outputs/cad3_g2")
POLICY = Path("outputs/cad3_g2_policy")
SEAL = Path("outputs/cad3_g2_seal.json")
CONFIRMATION = Path("outputs/cad3_g2_confirmation")
REGISTRY = Path("artifacts/cad3_attempts_g2")
CATEGORIES, CONDITIONS = g1.CATEGORIES, g1.CONDITIONS
LOOK, SECOND = g1.LOOK, g1.SOURCE  # 128 px first look, 512 px second look
RESTORATIONS, CLASSICAL, FEATURES, FIELDS = g1.RESTORATIONS, g1.CLASSICAL, g1.FEATURES, g1.FIELDS
FIRST_KEYS = tuple(f"{r}@{LOOK}" for r in RESTORATIONS)
SECOND_KEY = f"second@{SECOND}"
COST_WEIGHT, TARGET_RISK, DELTA = g1.COST_WEIGHT, g1.TARGET_RISK, g1.DELTA
TAU_GRID, LAMBDAS, FOLDS = g1.TAU_GRID, g1.LAMBDAS, g1.FOLDS
CONFIDENCES = ("raw", "centred")
BACKBONE = "resnet18"  # timm resnet18.a1_in1k, already cached
BATCH_CHOICES = (64, 32, 16)
MEMORY_SHARE = .8  # a batch fits when two training steps peak below this share of GPU memory
BASE_LEARNING_RATE, BASE_BATCH = 1e-3, 64
TRAIN_SEED = 20261108
PLAN_SCHEMA, POLICY_SCHEMA, SEAL_SCHEMA = "cad3_g2_plan_v1", "cad3_g2_policy_v1", "cad3_g2_seal_v1"


# --- confidence and ledgers ----------------------------------------------------------

def centred(p, t):
    """Confidence measured from the decision threshold ``t``, which maps to 0.5."""
    p, t = np.asarray(p, dtype=float), np.asarray(t, dtype=float)
    q = np.where(p < t, p / (2 * t), .5 + (p - t) / (2 * (1 - t)))
    return np.maximum(q, 1 - q)


def _threshold(path):
    import torch
    return float(torch.load(path, map_location="cpu", weights_only=True)["calibration"]["threshold"])


def first_thresholds():
    return {c: _threshold(g1.checkpoint_path(G1, c)) for c in CATEGORIES}


def second_thresholds(directory=None):
    return {c: _threshold(g1.checkpoint_path(directory or OUTPUT, c)) for c in CATEGORIES}


def compose(first, second, first_t, second_t):
    """g2 ledger: g1's 128 px first looks with centred confidence, plus the 512 px second look."""
    ids = [c for c in ("state_id", "source_sha256", "category", "split", "axis", "severity", "label") if c in first]
    w = first[ids + list(FEATURES) + [f"{k}|{f}" for k in FIRST_KEYS for f in ("prob", "pred", "correct")]].copy()
    w["first_threshold"] = w.category.map(first_t).to_numpy(float)
    for key in FIRST_KEYS:
        w[f"{key}|conf"] = centred(w[f"{key}|prob"], w.first_threshold)
    w[f"none@{LOOK}|rawconf"] = np.maximum(w[f"none@{LOOK}|prob"], 1 - w[f"none@{LOOK}|prob"])
    if second.state_id.duplicated().any() or set(second.state_id) != set(w.state_id):
        raise ValueError("second looks do not match the first looks state for state")
    look = second.set_index("state_id").loc[w.state_id]
    w["second_threshold"] = w.category.map(second_t).to_numpy(float)
    w[f"{SECOND_KEY}|prob"] = look.prob.to_numpy(float)
    w[f"{SECOND_KEY}|pred"] = look.pred.to_numpy(int)
    w[f"{SECOND_KEY}|correct"] = (w[f"{SECOND_KEY}|pred"] == w.label).astype(int)
    w[f"{SECOND_KEY}|conf"] = centred(w[f"{SECOND_KEY}|prob"], w.second_threshold)
    return w


def validate_ledger(w):
    required = ["state_id", "source_sha256", "category", "label", *FEATURES, "first_threshold", "second_threshold",
                f"none@{LOOK}|rawconf", *(f"{k}|{f}" for k in (*FIRST_KEYS, SECOND_KEY) for f in FIELDS)]
    missing = set(required) - set(w)
    if missing:
        raise ValueError(f"ledger misses {sorted(missing)[:4]}")
    if w.state_id.duplicated().any() or w[required].isna().any().any():
        raise ValueError("duplicate states or missing values")
    if (w.groupby("source_sha256").size() != len(CONDITIONS)).any():
        raise ValueError(f"every source needs {len(CONDITIONS)} states")


# --- second look ----------------------------------------------------------------------

class SecondViews:
    """Degraded 512 px sources from g1's lossless cache; the epoch is shared with workers."""

    def __init__(self, rows, cache, train):
        import torch
        self.items = [(str(g1.cache_path(cache, r)), int(r["label"]), r["source_sha256"]) for r in rows]
        self.train = bool(train)
        self.image_size = SECOND
        self.state = torch.tensor([0], dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch):
        self.state[0] = int(epoch)

    def __len__(self):
        return len(self.items)

    def sample(self, index):
        """Condition, degradation seed and flips; validation uses g1's fixed state seeds."""
        if not self.train:
            axis, severity = CONDITIONS[index % len(CONDITIONS)]
            return axis, severity, None, False, False
        rng = np.random.default_rng([TRAIN_SEED, int(self.state[0]), index])
        axis, severity = CONDITIONS[int(rng.integers(len(CONDITIONS)))]
        return axis, severity, int(rng.integers(2**31 - 1)), bool(rng.random() < .5), bool(rng.random() < .5)

    def __getitem__(self, index):
        from activevision.data.mvtec import load_image, to_tensor
        path, label, sha = self.items[index]
        axis, severity, seed, flip_x, flip_y = self.sample(index)
        out = g1.degraded(load_image(Path(path)), sha, axis, severity, seed=seed)
        if flip_x:
            out = out[:, ::-1]
        if flip_y:
            out = out[::-1]
        return {"image": to_tensor(np.ascontiguousarray(out)), "label": label}


def _second_probabilities(runner, source, source_sha256):
    import torch
    from activevision.data.mvtec import to_tensor
    images = [g1.degraded(source, source_sha256, axis, severity) for axis, severity in CONDITIONS]
    return runner.predict(torch.stack([to_tensor(i) for i in images])).prob


def second_outcomes(runner, calibration, sources):
    """The 512 px look at every state of each source: the same degraded capture as the first look."""
    rows = []
    for s in sources:
        raw = _second_probabilities(runner, g1.source_image(s["path"]), s["source_sha256"])
        prob, pred = calibration.apply(raw), calibration.predict(raw)
        rows += [{"state_id": g1.state_id(s["source_sha256"], axis, severity), "prob": float(p), "pred": int(y)}
                 for (axis, severity), p, y in zip(CONDITIONS, prob, pred)]
    return pd.DataFrame(rows, columns=["state_id", "prob", "pred"])


def _validation_probabilities(runner, rows):
    from activevision.data.mvtec import load_image
    labels, probs = [], []
    for row in rows:
        probs.extend(_second_probabilities(runner, load_image(g1.cache_path(G1, row)), row["source_sha256"]))
        labels.extend([int(row["label"])] * len(CONDITIONS))
    return np.asarray(labels), np.asarray(probs)


def train_second(directory, g1_plan, category, config, plan_hash, batch, learning_rate):
    import torch
    from torch.utils.data import DataLoader
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.calibration import fit_calibration
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner, train_classifier
    from activevision.seeding import set_seed

    split = g1_plan["categories"][category]
    if not all(g1.cache_path(G1, r).exists() for r in split["train"] + split["val"]):
        raise ValueError(f"g1's 512 px cache misses {category} classifier sources")
    train_set, val_set = SecondViews(split["train"], G1, True), SecondViews(split["val"], G1, False)
    labels = [int(r["label"]) for r in split["train"]]
    counts = [max(1, labels.count(0)), max(1, labels.count(1))]
    weights = torch.tensor([len(labels) / (2 * c) for c in counts], dtype=torch.float32)
    pin = config.device == "cuda"
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, num_workers=g1.LOADER_WORKERS,
                              persistent_workers=True, pin_memory=pin, generator=torch.Generator().manual_seed(0))
    val_loader = DataLoader(val_set, batch_size=batch, num_workers=0, pin_memory=pin)
    set_seed(0)
    model = BinaryClassifier(BACKBONE, pretrained=config.pretrained, allow_random_fallback=False)
    print(f"Training second look {category}: {len(labels)} train ({sum(labels)} anomalous), "
          f"{len(split['val'])} validation, batch {batch}", flush=True)
    history = train_classifier(model, train_loader, val_loader, epochs=config.epochs, learning_rate=learning_rate,
                               weight_decay=config.weight_decay, device=config.device, class_weights=weights,
                               verbose=True)
    runner = ClassifierRunner(model, device=config.device)
    calibration = fit_calibration(*_validation_probabilities(runner, split["val"])).to_dict()
    path = g1.checkpoint_path(directory, category)
    temporary = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "backbone": BACKBONE, "seed": 0, "calibration": calibration,
                "calibration_scope": "pooled_over_g1_conditions_at_512_px_unrestored"}, temporary)
    os.replace(temporary, path)
    atomic_write_json(path.with_suffix(".json"), {
        "plan_sha256": plan_hash, "checkpoint_sha256": sha256_file(path), "training_history": history,
        "look": f"second, {SECOND} px, unrestored", "batch": batch, "learning_rate": learning_rate,
        "train_sources": len(labels), "train_anomalous": sum(labels), "val_sources": len(split["val"])})


# --- costs and plan -------------------------------------------------------------------

def _peak_bytes(batch, device):
    """Peak allocated memory of two AMP training steps at 512 px; None on an out-of-memory error.

    Everything the trial allocates is local, so it is freed when the function returns.
    """
    import torch
    from activevision.models.classifier import BinaryClassifier
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        model = BinaryClassifier(BACKBONE, pretrained=False).to(device).train()
        optimiser = torch.optim.AdamW(model.parameters(), lr=BASE_LEARNING_RATE)
        scaler = torch.amp.GradScaler("cuda")
        x = torch.randn(batch, 3, SECOND, SECOND, device=device)
        y = torch.zeros(batch, dtype=torch.long, device=device)
        for _ in range(2):
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
        torch.cuda.synchronize()
        return int(torch.cuda.max_memory_allocated(device))
    except torch.OutOfMemoryError:
        return None


def largest_batch(device="cuda"):
    """Largest batch whose two AMP training steps at 512 px peak below MEMORY_SHARE of GPU memory."""
    import gc
    import torch
    total = torch.cuda.get_device_properties(device).total_memory
    trials = []
    for batch in BATCH_CHOICES:
        peak = _peak_bytes(batch, device)
        gc.collect()
        torch.cuda.empty_cache()
        trials.append({"batch": batch, "peak_bytes": peak, "fits": peak is not None and peak <= MEMORY_SHARE * total})
        if trials[-1]["fits"]:
            return batch, {"total_bytes": total, "memory_share": MEMORY_SHARE, "trials": trials}
    raise RuntimeError(f"no batch size fits: {trials}")


def costs(output=None):
    import torch
    from activevision.artifacts import atomic_write_json
    output = output or OUTPUT
    if (output / "plan.json").exists():
        raise ValueError("costs are measured before the plan, never after")
    if (output / "costs.json").exists():
        raise FileExistsError("g2 costs are measured once")
    output.mkdir(parents=True, exist_ok=True)
    unit = statistics.median(g1._pass_seconds(LOOK, g1.COST_ITERATIONS, "cuda") for _ in range(g1.COST_REPEATS))
    second = statistics.median(g1._pass_seconds(SECOND, g1.COST_ITERATIONS, "cuda") for _ in range(g1.COST_REPEATS))
    batch, search = largest_batch()
    data = {"unit": f"resnet18 forward pass at {LOOK} px, batch 1", "unit_seconds": unit, "second_pass": second / unit,
            "repeats": g1.COST_REPEATS, "iterations": g1.COST_ITERATIONS, "device": torch.cuda.get_device_name(),
            "measured_at": datetime.now(timezone.utc).isoformat(), "restoration_prices": "g1 costs.json, bound by hash",
            "training_batch": batch, "learning_rate": BASE_LEARNING_RATE * math.sqrt(batch / BASE_BATCH),
            "batch_rule": f"largest of {list(BATCH_CHOICES)} whose two AMP steps peak below {MEMORY_SHARE} of GPU memory",
            "batch_search": search}
    atomic_write_json(output / "costs.json", data)
    return data


def prices(directory=None):
    """Restoration prices from g1 and the second-look price from g2, in one dictionary."""
    own = json.loads(((directory or OUTPUT) / "costs.json").read_text())
    return {"restoration": g1.load_costs(G1)["restoration"], "second_pass": float(own["second_pass"])}


def _g1_bindings():
    from activevision.artifacts import sha256_file
    status = json.loads((G1 / "status.json").read_text())
    if status.get("status") != "G1_DEVELOPMENT_READY":
        raise ValueError("g1 development ledger is not ready")
    files = {name: G1 / name for name in ("plan.json", "costs.json", "development_ledger.csv", "runner_contract.json")}
    bound = {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name, path in files.items()}
    if bound["development_ledger.csv"]["sha256"] != status["ledger_sha256"]:
        raise ValueError("g1 development ledger changed")
    return bound, g1.classifier_hashes(G1)


def write_plan(output=None):
    from activevision.artifacts import atomic_write_json, sha256_file
    output = output or OUTPUT
    if (output / "plan.json").exists():
        raise FileExistsError("the g2 plan is frozen once")
    if not (output / "costs.json").exists():
        raise ValueError("measure costs first")
    g1_plan = g1.verify(G1 / "plan.json")
    bound, first_classifiers = _g1_bindings()
    plan = {"schema": PLAN_SCHEMA, "experiment_variant": VARIANT, "frozen_at": datetime.now(timezone.utc).isoformat(),
            "g1": bound, "g1_classifiers": first_classifiers, "costs_sha256": sha256_file(output / "costs.json"),
            "config": g1_plan["config"], "protocol": g1_plan["protocol"], "categories": list(CATEGORIES),
            "second_look": {"backbone": BACKBONE, "size": SECOND, "restored": False},
            "confidence": "centred on each category's decision threshold",
            "deployment_split": "first hex digit of sha256('cad3_g2:half:' + source_sha256) below 8",
            "holdout_mix": g1_plan["holdout_mix"], "holdout_sources": len(g1_plan["reserved_confirmation_hashes"])}
    atomic_write_json(output / "plan.json", plan)
    atomic_write_json(output / "status.json", {"status": "G2_PLANNED_NOT_TRAINED", "confirmation_evaluated": False})
    return plan


def verify(plan_path):
    from activevision.artifacts import sha256_file
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != PLAN_SCHEMA or tuple(plan["categories"]) != CATEGORIES:
        raise ValueError("not a g2 plan")
    for name, entry in plan["g1"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"g1 {name} changed")
    if g1.classifier_hashes(G1) != plan["g1_classifiers"]:
        raise ValueError("g1 classifiers changed")
    if sha256_file(plan_path.parent / "costs.json") != plan["costs_sha256"]:
        raise ValueError("costs changed after the plan was frozen")
    return plan, g1.verify(Path(plan["g1"]["plan.json"]["path"]))


# --- run --------------------------------------------------------------------------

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
    from activevision.models import backbone
    return {**g1._implementation(), "g2": sha256_file(Path(__file__)), "backbone": sha256_file(Path(backbone.__file__))}


def _contract(plan_path):
    from activevision.artifacts import sha256_file
    return {"plan_sha256": sha256_file(plan_path), "costs_sha256": sha256_file(plan_path.parent / "costs.json"),
            "config_sha256": sha256_file(ROOT / g1.CONFIG), "implementation_sha256": _implementation()}


def _second_split(directory, g1_plan, plan_hash, config, split, allow_training):
    """Second-look outcomes per category for one split, training any missing classifier first."""
    import torch
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    costs_data = json.loads((directory / "costs.json").read_text())
    for category in CATEGORIES:
        block = directory / f"{split}_second_{category}.csv"
        if block.exists() and block.with_suffix(".json").exists():
            continue
        if not g1.checkpoint_path(directory, category).with_suffix(".json").exists():
            if not allow_training:
                raise ValueError(f"no second-look classifier for {category}")
            train_second(directory, g1_plan, category, config, plan_hash, costs_data["training_batch"],
                         costs_data["learning_rate"])
        runner, calibration = r1.load_classifier(directory, category, plan_hash, config.device)
        table = second_outcomes(runner, calibration, g1_plan["categories"][category][split])
        atomic_write_csv(block, table)
        atomic_write_json(block.with_suffix(".json"), {"plan_sha256": plan_hash, "csv_sha256": sha256_file(block),
                                                       "checkpoint_sha256": sha256_file(g1.checkpoint_path(directory, category))})
        print(f"Completed second look {category} {split}: {len(table)} states", flush=True)
        del runner
        torch.cuda.empty_cache()
    return pd.concat([pd.read_csv(directory / f"{split}_second_{c}.csv") for c in CATEGORIES], ignore_index=True)


def run(plan_path=None, authorize_training=False):
    if not authorize_training:
        raise ValueError("run requires --authorize-training")
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.experiments.run_liveness import run_heartbeat
    plan_path = plan_path or OUTPUT / "plan.json"
    directory = plan_path.parent
    with run_heartbeat(directory):
        plan, g1_plan, config = _runtime(plan_path)
        contract = _contract(plan_path)
        contract_path = directory / "runner_contract.json"
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError("runner or plan changed; use a new versioned experiment")
        atomic_write_json(contract_path, contract)
        plan_hash = contract["plan_sha256"]
        second = _second_split(directory, g1_plan, plan_hash, config, "development", allow_training=True)
        first = pd.read_csv(plan["g1"]["development_ledger.csv"]["path"])
        ledger = compose(first, second, first_thresholds(), second_thresholds(directory))
        validate_ledger(ledger)
        atomic_write_csv(directory / "development_ledger.csv", ledger)
        status = {"status": "G2_DEVELOPMENT_READY", "plan_sha256": plan_hash,
                  "ledger_sha256": sha256_file(directory / "development_ledger.csv"),
                  "classifiers": g1.classifier_hashes(directory), "states": int(len(ledger)), "confirmation_evaluated": False}
        atomic_write_json(directory / "status.json", status)
        return status


# --- policy -----------------------------------------------------------------------

def reinspect_features(w, restoration):
    """Image statistics plus the chosen first look's probability, centred confidence and margin."""
    p1 = g1._pick(w, restoration, LOOK, "prob")
    return np.column_stack([w[list(FEATURES)].to_numpy(float), p1, g1._pick(w, restoration, LOOK, "conf"),
                            np.abs(p1 - w.first_threshold.to_numpy(float))])


def reinspect_targets(w, restoration, costs, cost_weight=COST_WEIGHT):
    first = g1._pick(w, restoration, LOOK, "correct")
    second = w[f"{SECOND_KEY}|correct"].to_numpy(int)
    return second - first - cost_weight * costs["second_pass"], ((first == 1) & (second == 0)).astype(int)


def fit_reinspect(w, restoration, costs, seed=0):
    from threadpoolctl import threadpool_limits
    x = reinspect_features(w, restoration)
    utility, harm = reinspect_targets(w, restoration, costs)
    with threadpool_limits(g1.GATE_THREADS):
        u = rf._boosting("regressor", seed).fit(x, utility)
        h = rf._boosting("classifier", seed).fit(x, harm) if len(np.unique(harm)) == 2 else rf.ConstantHarm(harm.mean())
    return u, h


def outcomes(w, restoration, reinspect, costs, cost_weight=COST_WEIGHT):
    restoration, reinspect = np.asarray(restoration, dtype=object), np.asarray(reinspect, dtype=bool)
    first = g1._pick(w, restoration, LOOK, "correct")
    final_correct = np.where(reinspect, w[f"{SECOND_KEY}|correct"].to_numpy(int), first).astype(int)
    final_conf = np.where(reinspect, w[f"{SECOND_KEY}|conf"].to_numpy(float), g1._pick(w, restoration, LOOK, "conf"))
    stop = w[f"none@{LOOK}|correct"].to_numpy(int)
    cost = g1.first_cost(costs, restoration) + np.where(reinspect, costs["second_pass"], 0.)
    return pd.DataFrame({"state_id": w.state_id.to_numpy(), "source_sha256": w.source_sha256.to_numpy(),
                         "category": w.category.to_numpy(), "label": w.label.to_numpy(), "restoration": restoration,
                         "reinspect": reinspect, "stop_correct": stop, "final_correct": final_correct,
                         "final_conf": final_conf, "cost": cost, "utility": final_correct - stop - cost_weight * cost,
                         "harm": ((stop == 1) & (final_correct == 0)).astype(int)})


class Policy:
    """g1's restore-first gate, then a learned gate for the 512 px second look."""

    def __init__(self, gate, reinspect, penalty):
        self.gate, self.reinspect, self.penalty = gate, reinspect, float(penalty)

    @classmethod
    def fit(cls, w, costs, penalty, seed=0):
        gate = g1.fit_gate(w, costs, seed)
        return cls(gate, fit_reinspect(w, g1.choose_restoration(gate, w, penalty), costs, seed), penalty)

    def decide(self, w):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(g1.GATE_THREADS):
            restoration = g1.choose_restoration(self.gate, w, self.penalty)
            utility, harm = self.reinspect
            x = reinspect_features(w, restoration)
            score = utility.predict(x) - self.penalty * harm.predict_proba(x)[:, 1]
        return restoration, score > 0

    def apply(self, w, costs):
        return outcomes(w, *self.decide(w), costs)


class Cascade:
    """The strongest simple cascade: no restoration; second look below a confidence threshold."""

    def __init__(self, confidence, tau):
        self.confidence, self.tau = confidence, float(tau)

    @staticmethod
    def confidence_of(w, kind):
        return w[f"none@{LOOK}|rawconf" if kind == "raw" else f"none@{LOOK}|conf"].to_numpy(float)

    @classmethod
    def fit(cls, w, costs):
        none = np.full(len(w), "none", dtype=object)
        utility, _ = reinspect_targets(w, none, costs)
        def value(choice):
            kind, tau = choice
            return float(np.where(cls.confidence_of(w, kind) < tau, utility, 0.).mean()), -tau, -CONFIDENCES.index(kind)
        return cls(*max(((kind, tau) for kind in CONFIDENCES for tau in TAU_GRID), key=value))

    def apply(self, w, costs):
        none = np.full(len(w), "none", dtype=object)
        return outcomes(w, none, self.confidence_of(w, self.confidence) < self.tau, costs)


# --- metrics ----------------------------------------------------------------------

def oracle_utility(w, costs, cost_weight=COST_WEIGHT):
    """Hindsight best of STOP, each restoration's first look, and the second look, priced as paid."""
    stop = w[f"none@{LOOK}|correct"].to_numpy(int)
    best = np.zeros(len(w))
    for r in RESTORATIONS:
        best = np.maximum(best, w[f"{r}@{LOOK}|correct"].to_numpy(int) - stop - cost_weight * g1.restore_price(costs, r, LOOK))
    # The second look is unrestored, so reaching it without a restoration is never dearer.
    return np.maximum(best, w[f"{SECOND_KEY}|correct"].to_numpy(int) - stop - cost_weight * costs["second_pass"])


def evaluate(w, applied, cascade, costs, mix):
    return {"states": int(len(applied)), "sources": int(applied.source_sha256.nunique()),
            "mean_stop_correct": float(applied.stop_correct.mean()),
            "gain_over_stop": float(applied.utility.mean()), "cascade_gain_over_stop": float(cascade.utility.mean()),
            "gain_over_cascade": float(applied.utility.mean() - cascade.utility.mean()),
            "harmful_action_rate": float(applied.harm.mean()), "reinspect_rate": float(applied.reinspect.mean()),
            "cascade_reinspect_rate": float(cascade.reinspect.mean()),
            "harm_at_half_anomalous": g1.reweighted(applied, "harm", .5),
            "gain_over_cascade_at_mix": g1.reweighted(applied.assign(gap=applied.utility - cascade.utility.to_numpy()),
                                                      "gap", mix),
            "accuracy": {"stop": float(applied.stop_correct.mean()), "policy": float(applied.final_correct.mean()),
                         "cascade": float(cascade.final_correct.mean())},
            "sequential_oracle_gain": float(oracle_utility(w, costs).mean() - applied.utility.mean()),
            **g1.restoration_metrics(w, applied, costs)}


def half(source_sha256):
    return int(hashlib.sha256(f"{VARIANT}:half:{source_sha256}".encode()).hexdigest()[0], 16) < 8


def deployment_feasibility(applied, target_risk=TARGET_RISK):
    """Fit the review threshold on one half of the sources, score it on the other, both ways."""
    from activevision.decision.selective_exact import evaluate_threshold, fit_exact_selective_threshold
    first = applied.source_sha256.map(half).to_numpy()
    correct, risk = applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy()
    halves = []
    for fitted in (first, ~first):
        threshold, _ = fit_exact_selective_threshold(correct[fitted], risk[fitted], target_risk=target_risk, delta=DELTA)
        if threshold is None:
            halves.append({"supported": False, "fit_states": int(fitted.sum())})
            continue
        halves.append({"supported": True, "threshold": threshold.threshold, "fit_states": int(fitted.sum()),
                       **evaluate_threshold(threshold, correct[~fitted], risk[~fitted])})
    passed = all(h["supported"] and h["evaluation_coverage"] >= g1.MIN_DEV_COVERAGE
                 and h["evaluation_selective_risk"] is not None and h["evaluation_selective_risk"] <= g1.MAX_DEV_RISK
                 for h in halves)
    return {"halves": halves, "passed": bool(passed)}


def out_of_fold(w, costs, lambdas=LAMBDAS, folds=FOLDS):
    from sklearn.model_selection import GroupKFold
    applied = {penalty: [] for penalty in lambdas}
    cascades = []
    for fold, (train, held) in enumerate(GroupKFold(folds).split(w, groups=w.source_sha256)):
        training, validation = w.iloc[train], w.iloc[held]
        if set(training.source_sha256) & set(validation.source_sha256):
            raise ValueError("source leakage across folds")
        gate = g1.fit_gate(training, costs, seed=fold)
        for penalty in lambdas:
            restoration = g1.choose_restoration(gate, training, penalty)
            policy = Policy(gate, fit_reinspect(training, restoration, costs, fold), penalty)
            applied[penalty].append(policy.apply(validation, costs))
        cascades.append(Cascade.fit(training, costs).apply(validation, costs))
    return {p: pd.concat(f, ignore_index=True) for p, f in applied.items()}, pd.concat(cascades).set_index("state_id")


def leave_one_category_out(w, costs, penalty):
    return {category: float(Policy.fit(w[w.category != category], costs, penalty)
                            .apply(w[w.category == category], costs).utility.mean())
            for category in sorted(set(w.category))}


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
        rules = g1.qualifies(metrics, loco, deployment, len(set(w.category)))
        record = {"lambda": penalty, **metrics, "loco_gain_over_stop": loco, "deployment_feasibility": deployment,
                  "rules": rules, "qualifies": all(rules.values())}
        records.append(record)
        print(f"lambda {penalty}: qualifies {record['qualifies']}, failed {[k for k, v in rules.items() if not v]}",
              flush=True)
        if chosen is None and record["qualifies"]:
            chosen = penalty
    return chosen, records


# --- fit, review threshold, seal ---------------------------------------------------

def _ready_ledger(plan_path, split):
    from activevision.artifacts import sha256_file
    plan, g1_plan = verify(plan_path)
    ledger = plan_path.parent / f"{split}_ledger.csv"
    if split == "development":
        status = json.loads((plan_path.parent / "status.json").read_text())
        if status.get("status") != "G2_DEVELOPMENT_READY" or sha256_file(ledger) != status["ledger_sha256"]:
            raise ValueError("development ledger is not ready or changed")
    w = pd.read_csv(ledger)
    validate_ledger(w)
    if set(w.source_sha256) & set(g1_plan["reserved_confirmation_hashes"]):
        raise ValueError(f"hold-out source found in {split} rows")
    return plan, g1_plan, w


def fit(plan_path=None, output=None):
    import joblib
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    plan_path, output = plan_path or OUTPUT / "plan.json", output or POLICY
    if output.exists():
        raise FileExistsError("the g2 policy is fitted once")
    plan, _, w = _ready_ledger(plan_path, "development")
    protocol = load_voi_protocol(Path(plan["protocol"]))
    if protocol.cost_weight != COST_WEIGHT or protocol.target_risk != TARGET_RISK:
        raise ValueError("protocol cost weight or target risk differs from the pre-registered values")
    costs_now, mix = prices(plan_path.parent), float(plan["holdout_mix"])
    chosen, records = choose_penalty(w, costs_now, mix)
    output.mkdir(parents=True)
    atomic_write_json(output / "selection.json", {"lambdas": list(LAMBDAS), "folds": FOLDS, "chosen": chosen,
                                                  "records": records, "holdout_mix": mix, "rules": g1._rules()})
    base = {"schema": POLICY_SCHEMA, "plan_sha256": sha256_file(plan_path),
            "ledger_sha256": sha256_file(plan_path.parent / "development_ledger.csv"),
            "costs_sha256": sha256_file(plan_path.parent / "costs.json"),
            "selection_sha256": sha256_file(output / "selection.json"), "holdout_rows_used": 0}
    if chosen is None:
        atomic_write_json(output / "policy.json", {**base, "status": "DEVELOPMENT_NO_GO"})
        return {"status": "DEVELOPMENT_NO_GO", "records": records}
    final = Policy.fit(w, costs_now, chosen)
    cascade = Cascade.fit(w, costs_now)
    folds = {c: Policy.fit(w[w.category != c], costs_now, chosen) for c in CATEGORIES}
    joblib.dump({"policy": final, "cascade": cascade, "folds": folds}, output / "policy.joblib")
    in_sample = evaluate(w, final.apply(w, costs_now), cascade.apply(w, costs_now), costs_now, mix)
    policy = {**base, "status": "DEVELOPMENT_POLICY_CHOSEN", "lambda": chosen,
              "cascade": {"confidence": cascade.confidence, "tau": cascade.tau}, "features": list(FEATURES),
              "restorations": list(RESTORATIONS), "costs": costs_now, "cost_weight": COST_WEIGHT,
              "policy_joblib_sha256": sha256_file(output / "policy.joblib"), "report_only_in_sample": in_sample,
              "calibration_evaluated": False, "confirmation_evaluated": False}
    atomic_write_json(output / "policy.json", policy)
    return {"status": policy["status"], "lambda": chosen, "records": records}


def load_policy(directory=None):
    import joblib
    from activevision.artifacts import sha256_file
    directory = directory or POLICY
    policy = json.loads((directory / "policy.json").read_text())
    if policy.get("schema") != POLICY_SCHEMA or policy.get("status") != "DEVELOPMENT_POLICY_CHOSEN":
        raise ValueError("no chosen g2 policy")
    for name, key in (("selection.json", "selection_sha256"), ("policy.joblib", "policy_joblib_sha256")):
        if sha256_file(directory / name) != policy[key]:
            raise ValueError(f"{name} changed after fitting")
    return policy, joblib.load(directory / "policy.joblib")


def _outcomes_for(plan_path, config, split, sources_for, blocks):
    """First looks with g1's own generator and g1's classifiers, then the second look; one block per category."""
    import torch
    from activevision.artifacts import atomic_write_csv, sha256_file
    directory = plan_path.parent
    g1_hash, plan_hash = sha256_file(G1 / "plan.json"), sha256_file(plan_path)
    restorers, firsts, seconds = g1.Restorers(), [], []
    for category in CATEGORIES:
        block = blocks / f"{split}_first_{category}.csv"
        sources = sources_for(category)
        if not block.exists():
            runner, calibration = g1.load_classifier(G1, category, g1_hash, config.device)
            atomic_write_csv(block, g1.generate(runner, calibration, restorers, sources, category, split))
            del runner
            torch.cuda.empty_cache()
        firsts.append(pd.read_csv(block))
        second_block = blocks / f"{split}_second_{category}.csv"
        if not second_block.exists():
            runner, calibration = r1.load_classifier(directory, category, plan_hash, config.device)
            atomic_write_csv(second_block, second_outcomes(runner, calibration, sources))
            del runner
            torch.cuda.empty_cache()
        seconds.append(pd.read_csv(second_block))
        print(f"Completed {category} {split}: {len(firsts[-1])} states", flush=True)
    w = compose(pd.concat(firsts, ignore_index=True), pd.concat(seconds, ignore_index=True), first_thresholds(),
                second_thresholds(directory))
    validate_ledger(w)
    return w


def calibrate(plan_path=None, policy_dir=None):
    """Generate calibration outcomes and fit the review threshold; never touches the hold-out."""
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.decision.selective_exact import fit_exact_selective_threshold
    from activevision.experiments.run_liveness import run_heartbeat
    plan_path, policy_dir = plan_path or OUTPUT / "plan.json", policy_dir or POLICY
    policy, bundle = load_policy(policy_dir)
    directory = plan_path.parent
    if (policy_dir / "review.json").exists():
        raise FileExistsError("the review threshold is fitted once")
    with run_heartbeat(directory):
        plan, g1_plan, config = _runtime(plan_path)
        if json.loads((directory / "runner_contract.json").read_text()) != _contract(plan_path):
            raise ValueError("runner changed since development outcomes")
        w = _outcomes_for(plan_path, config, "calibration", lambda c: g1_plan["categories"][c]["calibration"],
                          directory)
        atomic_write_csv(directory / "calibration_ledger.csv", w)
    _, _, w = _ready_ledger(plan_path, "calibration")
    costs_now = policy["costs"]
    applied = bundle["policy"].apply(w, costs_now)
    threshold, tested = fit_exact_selective_threshold(applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy(),
                                                      target_risk=TARGET_RISK, delta=DELTA)
    review = {"status": g1.review_status(threshold), "target_risk": TARGET_RISK, "delta": DELTA,
              "supported": threshold is not None, "min_calibration_coverage": g1.MIN_CALIBRATION_COVERAGE,
              "threshold": threshold.as_dict() if threshold else None, "tested": tested,
              "calibration_ledger_sha256": sha256_file(directory / "calibration_ledger.csv"),
              "calibration_states": int(len(w)), "report_only_calibration_metrics":
                  evaluate(w, applied, bundle["cascade"].apply(w, costs_now), costs_now, float(plan["holdout_mix"]))}
    atomic_write_json(policy_dir / "review.json", review)
    return review


def seal(plan_path=None, policy_dir=None, output=None):
    """Bind everything the confirmation uses; reads neither hold-out labels nor outcomes."""
    from activevision.artifacts import atomic_write_json, sha256_file
    plan_path, policy_dir, output = plan_path or OUTPUT / "plan.json", policy_dir or POLICY, output or SEAL
    if output.exists():
        raise FileExistsError("the g2 seal is written once")
    policy, _ = load_policy(policy_dir)
    plan, g1_plan = verify(plan_path)
    review = json.loads((policy_dir / "review.json").read_text())
    if review.get("status") != "CALIBRATION_PASS":
        raise ValueError("calibration did not pass; the hold-out stays unread")
    directory = plan_path.parent
    files = {"plan": plan_path, "g1_plan": Path(plan["g1"]["plan.json"]["path"]),
             "manifest": Path(g1_plan["holdout"]["manifest"]["path"]), "labels": Path(g1_plan["holdout"]["labels"]["path"]),
             "record": G1 / "holdout" / "record.json", "g1_costs": Path(plan["g1"]["costs.json"]["path"]),
             "g1_development_ledger": Path(plan["g1"]["development_ledger.csv"]["path"]),
             "g1_runner_contract": Path(plan["g1"]["runner_contract.json"]["path"]),
             "costs": directory / "costs.json", "development_ledger": directory / "development_ledger.csv",
             "calibration_ledger": directory / "calibration_ledger.csv", "runner_contract": directory / "runner_contract.json",
             "policy": policy_dir / "policy.json", "policy_bundle": policy_dir / "policy.joblib",
             "selection": policy_dir / "selection.json", "review": policy_dir / "review.json",
             "protocol": Path(plan["protocol"]), "config": Path(plan["config"])}
    if sha256_file(files["calibration_ledger"]) != review["calibration_ledger_sha256"]:
        raise ValueError("calibration ledger changed after the review threshold")
    data = {"schema": SEAL_SCHEMA, "files": {k: {"path": str(Path(p).resolve()), "sha256": sha256_file(Path(p))}
                                             for k, p in files.items()},
            "first_classifiers": g1.classifier_hashes(G1), "second_classifiers": g1.classifier_hashes(directory),
            "implementation_sha256": _implementation(), "source_hashes": g1_plan["reserved_confirmation_hashes"],
            "holdout_mix": float(plan["holdout_mix"]), "min_sources": g1.MIN_SOURCES, "lambda": policy["lambda"],
            "cascade": policy["cascade"], "review_threshold": review["threshold"],
            "scope": "cad3_holdout_not_other_datasets", "confirmation_evaluated": False,
            "ppo_authorized": False, "deployment_authorized": False}
    atomic_write_json(output, data)
    return data


def load_seal(path=None):
    from activevision.artifacts import sha256_file
    data = json.loads((path or SEAL).read_text())
    if data.get("schema") != SEAL_SCHEMA:
        raise ValueError("not a g2 seal")
    for name, entry in data["files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    if _implementation() != data["implementation_sha256"]:
        raise ValueError("implementation changed after sealing")
    directory = Path(data["files"]["plan"]["path"]).parent
    if g1.classifier_hashes(G1) != data["first_classifiers"] or g1.classifier_hashes(directory) != data["second_classifiers"]:
        raise ValueError("classifiers changed after sealing")
    return data


# --- confirmation -----------------------------------------------------------------

def verdict(metrics, folds, risk, rules, min_sources=None):
    result = g1.verdict(metrics, folds, risk, rules, min_sources)
    return {**result, "status": result["status"].replace("CAD3_G1_", "CAD3_G2_")}


def confirm(seal_path=None, output=None, registry=None, authorize=False):
    if not authorize:
        raise ValueError("the one confirmation requires --authorize-confirmation")
    from activevision.artifacts import atomic_write_csv, atomic_write_json, sha256_file
    from activevision.decision.confirmation_attempts import reserve_attempt
    from activevision.decision.protocol import load_voi_protocol
    from activevision.decision.selective import SelectiveThreshold
    from activevision.decision.selective_exact import evaluate_threshold
    from activevision.experiments.run_liveness import run_heartbeat

    seal_path, output, registry = seal_path or SEAL, output or CONFIRMATION, registry or REGISTRY
    data = load_seal(seal_path)
    if output.exists():
        raise FileExistsError("the g2 confirmation runs once")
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
        _, g1_plan, config = _runtime(plan_path)
        manifest = pd.read_csv(data["files"]["manifest"]["path"])
        labels = pd.read_csv(data["files"]["labels"]["path"]).set_index("source_sha256")
        if set(manifest.source_sha256) != set(data["source_hashes"]):
            raise ValueError("manifest does not match the sealed hold-out")
        def sources_for(category):
            part = manifest[manifest.category == category]
            return [{"path": r.path, "source_sha256": r.source_sha256, "label": int(labels.loc[r.source_sha256, "label"])}
                    for r in part.itertuples()]
        w = _outcomes_for(plan_path, config, "holdout", sources_for, output)
        atomic_write_csv(output / "holdout_ledger.csv", w)
        event = reserve_attempt(registry, **attempt, stage="evaluation")
        costs_now, mix = policy["costs"], data["holdout_mix"]
        applied, cascade = bundle["policy"].apply(w, costs_now), bundle["cascade"].apply(w, costs_now)
        metrics = evaluate(w, applied, cascade, costs_now, mix)
        folds = {c: float(bundle["folds"][c].apply(w[w.category == c], costs_now).utility.mean()) for c in CATEGORIES}
        risk = {"supported": True, **evaluate_threshold(SelectiveThreshold(**review["threshold"]),
                                                        applied.final_correct.to_numpy(),
                                                        1 - applied.final_conf.to_numpy())}
        result = {"schema": "cad3_g2_result_v1", "seal_sha256": attempt["seal_hash"],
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
    for name in ("costs", "plan", "fit", "calibrate", "seal"):
        sub.add_parser(name)
    s = sub.add_parser("run")
    s.add_argument("--authorize-training", action="store_true")
    s = sub.add_parser("confirm")
    s.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    if args.stage == "costs":
        result = costs()
    elif args.stage == "plan":
        result = write_plan()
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
