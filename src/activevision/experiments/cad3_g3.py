"""3CAD g3: clean-trained looks, a task-trained restorer, recalibrated looks and a robust per-condition gate.

Spec: docs/superpowers/specs/2026-11-08-cad3-g3-design.md (pre-registered 2026-11-08). Stages:

- ``plan``: bind g1's pools and restoration costs, g2's second-look price, the 14 looks, the restorer and the
  recogniser's training table, by hash;
- ``costs``: train the recogniser and price the gate, the restorer and the classical restorations at 512 px;
- ``run``: score the validation pools (for recalibration) and development with the code that later scores calibration
  and the hold-out;
- ``fit``: recalibration maps on validation, then the development rules; on a pass, the policy, the cascade and the
  seven category-fold policies;
- ``calibrate``: calibration outcomes and the review threshold (target 0.085);
- ``seal``: bind everything before any hold-out outcome exists;
- ``confirm``: the one-shot hold-out evaluation through the frozen v5 gate.

The policy never sees category or severity. Each category's looks and their recalibration are part of the looks.
"""

import argparse
import json
import statistics as stats_module
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from activevision.experiments import cad3_g1 as g1
from activevision.experiments import cad3_g2 as g2
from activevision.experiments import cad3_g3_gate as gate

ROOT = g1.ROOT
VARIANT = "cad3_g3"
G1, G2 = Path("outputs/cad3_g1"), Path("outputs/cad3_g2")
OUTPUT = Path("outputs/cad3_g3")
POLICY = Path("outputs/cad3_g3_policy")
SEAL = Path("outputs/cad3_g3_seal.json")
CONFIRMATION = Path("outputs/cad3_g3_confirmation")
REGISTRY = Path("artifacts/cad3_attempts_g3")
EXPLORATION = Path("outputs/exploration/clean_pilot")
SPEC = Path("docs/superpowers/specs/2026-11-08-cad3-g3-design.md")
PRE_REGISTRATION_COMMIT = "4a44968"
PROVENANCE = Path("scripts/exploration/cad3_g3")
CATEGORIES, CONDITIONS = g1.CATEGORIES, g1.CONDITIONS
LOOK, SECOND = g1.LOOK, g1.SOURCE  # 128 px first look; 512 px capture and second look
SIZES = (LOOK, SECOND)
CLASSICAL = g1.CLASSICAL
LEARNED = "task2"
RESTORATIONS = ("none", *CLASSICAL, LEARNED)
MODES = ("none", "same")
TAU_GRID, FOLDS = g1.TAU_GRID, g1.FOLDS
COST_WEIGHT, TARGET_RISK, DELTA = g1.COST_WEIGHT, g1.TARGET_RISK, g1.DELTA
REVIEW_TARGET = .085  # stricter than the protocol's 0.10 (owner decision 5)
UNSEEN = ("none", "none", .5)  # an axis no training state is assigned to: no restoration, no second look
EPS = 1e-6
PRICE_ROUNDS, PRICE_ITERATIONS = 10, 50
SCORE_CHUNK = 32
PLAN_SCHEMA, POLICY_SCHEMA, SEAL_SCHEMA = "cad3_g3_plan_v1", "cad3_g3_policy_v1", "cad3_g3_seal_v1"
SPLITS = ("validation", "development", "calibration", "holdout")


def look_path(category, size):
    return EXPLORATION / f"clean_{category}_{size}.pt"


RESTORER = EXPLORATION / "restorer_task2_512.pt"
RECOGNISER_TABLE = EXPLORATION / "recogniser_train_features_v3.csv"


def artifact_paths():
    paths = {f"look_{c}_{s}": look_path(c, s) for c in CATEGORIES for s in SIZES}
    paths.update({"restorer": RESTORER, "recogniser_table": RECOGNISER_TABLE})
    return paths


# --- recalibration ------------------------------------------------------------------

def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def mix_weights(y, mix):
    y = np.asarray(y, dtype=int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if not n1 or not n0:
        raise ValueError("recalibration needs both labels")
    return np.where(y == 1, mix / n1, (1 - mix) / n0)


def fit_shift(p, y, mix):
    """The logit-space threshold maximising accuracy weighted to ``mix`` anomalous; midway between neighbours."""
    z, y = logit(p), np.asarray(y, dtype=int)
    order = np.argsort(z, kind="stable")
    zs, ys, ws = z[order], y[order], mix_weights(y, mix)[order]
    called_normal = np.concatenate([[0.], np.cumsum(ws * (ys == 0))])
    called_anomalous = np.concatenate([np.cumsum((ws * (ys == 1))[::-1])[::-1], [0.]])
    i = int(np.argmax(called_normal + called_anomalous))
    if i == 0:
        return float(zs[0] - 1.)
    if i == len(zs):
        return float(zs[-1] + 1.)
    return float((zs[i - 1] + zs[i]) / 2)


def recalibration_maps(validation, mix):
    """One logit shift per category, look size and restoration, pooled over every validation condition."""
    validate_ledger(validation, "validation")
    maps = {}
    for category in CATEGORIES:
        part = validation[validation.category == category]
        y = part.label.to_numpy(int)
        maps[category] = {f"{r}@{s}": fit_shift(part[f"{r}@{s}|clean"].to_numpy(float), y, mix)
                          for r in RESTORATIONS for s in SIZES}
    return maps


def recalibrated(w, maps):
    """Add each look's recalibrated probability, decision, correctness and centred confidence."""
    w = w.copy()
    y = w.label.to_numpy(int)
    for r in RESTORATIONS:
        for s in SIZES:
            key = f"{r}@{s}"
            shift = w.category.map({c: maps[c][key] for c in maps}).to_numpy(float)
            if np.isnan(shift).any():
                raise ValueError(f"no recalibration for some category at {key}")
            q = 1 / (1 + np.exp(-(logit(w[f"{key}|clean"].to_numpy(float)) - shift)))
            pred = (q >= .5).astype(int)
            w[f"{key}|prob"], w[f"{key}|pred"] = q, pred
            w[f"{key}|correct"], w[f"{key}|conf"] = (pred == y).astype(int), np.maximum(q, 1 - q)
    return w


# --- ledgers ------------------------------------------------------------------------

def ledger_columns():
    ids = ["state_id", "source_sha256", "category", "split", "axis", "severity", "label"]
    return ids + list(gate.STATISTICS) + [f"{r}@{s}|clean" for r in RESTORATIONS for s in SIZES]


def validate_ledger(w, split=None):
    missing = set(ledger_columns()) - set(w)
    if missing:
        raise ValueError(f"ledger misses {sorted(missing)[:4]}")
    if w.state_id.duplicated().any() or w[ledger_columns()].isna().any().any():
        raise ValueError("duplicate states or missing values")
    if (w.groupby("source_sha256").size() != len(CONDITIONS)).any():
        raise ValueError(f"every source needs {len(CONDITIONS)} states")
    if split is not None and set(w.split) != {split}:
        raise ValueError(f"ledger rows are not all {split}")
    if not np.isfinite(gate.matrix(w)).all():
        raise ValueError("non-finite gate statistics")


def pick(w, restoration, size, field):
    restoration = np.asarray(restoration, dtype=object)
    if not set(np.unique(restoration)) <= set(RESTORATIONS):
        raise ValueError("unknown restoration")
    out = np.empty(len(w), dtype=float)
    for r in RESTORATIONS:
        mask = restoration == r
        if mask.any():
            out[mask] = w[f"{r}@{size}|{field}"].to_numpy(float)[mask]
    return out


# --- scoring ------------------------------------------------------------------------

def load_look(path, config):
    import torch
    from activevision.calibration import Calibration
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = BinaryClassifier(config.backbone, pretrained=False)
    model.load_state_dict(saved["state_dict"])
    return ClassifierRunner(model, device=config.device), Calibration.from_dict(saved["calibration"])


def _predict(runner, images):
    import torch
    from activevision.data.mvtec import to_tensor
    out = []
    for i in range(0, len(images), SCORE_CHUNK):
        batch = torch.stack([to_tensor(np.ascontiguousarray(v)) for v in images[i:i + SCORE_CHUNK]])
        out.extend(np.asarray(runner.predict(batch).prob).tolist())
    return np.asarray(out)


def score(looks, net, restorers, sources, category, split, device):
    """Every state of each source: the gate statistics of the unrestored 128 px view, and each look's clean-calibrated
    probability under every restoration. Classical restorations act on the 128 px view for the first look and on the
    512 px capture for the second; the learned restorer acts once on the 512 px capture, which both looks then see."""
    from activevision.experiments import cad3_g3_restorer as restorer
    classical = ("none", *CLASSICAL)
    rows = []
    for s in sources:
        source = g1.source_image(s["path"])
        bases = [g1.degraded(source, s["source_sha256"], a, v) for a, v in CONDITIONS]
        views, statistics = {LOOK: [], SECOND: []}, []
        for base in bases:
            small = g1.view(base, LOOK)
            statistics.append(gate.statistics(small))
            for r in classical:
                views[LOOK].append(restorers.restore(small, r))
                views[SECOND].append(restorers.restore(base, r))
        for image in restorer.restore(net, bases, device):
            views[LOOK].append(g1.view(image, LOOK))
            views[SECOND].append(image)
        probs = {size: looks[size][1].apply(_predict(looks[size][0], views[size])) for size in SIZES}
        n = len(classical)
        for i, (axis, severity) in enumerate(CONDITIONS):
            row = {"state_id": g1.state_id(s["source_sha256"], axis, severity), "source_sha256": s["source_sha256"],
                   "category": category, "split": split, "axis": axis, "severity": severity, "label": int(s["label"]),
                   **statistics[i]}
            for j, r in enumerate(classical):
                for size in SIZES:
                    row[f"{r}@{size}|clean"] = float(probs[size][i * n + j])
            for size in SIZES:
                row[f"{LEARNED}@{size}|clean"] = float(probs[size][len(CONDITIONS) * n + i])
            rows.append(row)
    return pd.DataFrame(rows, columns=ledger_columns())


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
            net, _ = restorer.load(RESTORER, config.device)
        looks = {size: load_look(look_path(category, size), config) for size in SIZES}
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


# --- plan and costs -----------------------------------------------------------------

def _bindings():
    from activevision.artifacts import sha256_file
    files = {"g1_plan": G1 / "plan.json", "g1_costs": G1 / "costs.json", "g2_costs": G2 / "costs.json", "spec": SPEC,
             **artifact_paths()}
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
        raise FileExistsError("the g3 plan is frozen once")
    g1_plan = g1.verify(G1 / "plan.json")
    output.mkdir(parents=True, exist_ok=True)
    plan = {"schema": PLAN_SCHEMA, "experiment_variant": VARIANT, "frozen_at": datetime.now(timezone.utc).isoformat(),
            "pre_registration_commit": PRE_REGISTRATION_COMMIT, "bindings": _bindings(), "provenance": _provenance(),
            "config": g1_plan["config"], "protocol": g1_plan["protocol"], "categories": list(CATEGORIES),
            "restorations": list(RESTORATIONS), "statistics": list(gate.STATISTICS), "recogniser": gate.RECOGNISER,
            "review_target": REVIEW_TARGET, "tau_grid": list(TAU_GRID), "modes": list(MODES),
            "recalibration": "logit shift per category, look size and restoration; validation, 11 conditions, "
                             "weighted to the hold-out mix",
            "table_rule": "per recognised axis, best trimmed mean over training categories (highest dropped)",
            "deployment_split": "first hex digit of sha256('cad3_g2:half:' + source_sha256) below 8",
            "holdout_mix": g1_plan["holdout_mix"], "holdout_sources": len(g1_plan["reserved_confirmation_hashes"])}
    atomic_write_json(output / "plan.json", plan)
    atomic_write_json(output / "status.json", {"status": "G3_PLANNED", "confirmation_evaluated": False})
    return plan


def verify(plan_path):
    from activevision.artifacts import sha256_file
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != PLAN_SCHEMA or tuple(plan["categories"]) != CATEGORIES:
        raise ValueError("not a g3 plan")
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


def recogniser():
    """The recogniser, trained from the bound training-pool table (deterministic)."""
    table = pd.read_csv(RECOGNISER_TABLE)
    if len(table) != 7 * 500 * len(CONDITIONS):
        raise ValueError("unexpected recogniser table size")
    return gate.train_recogniser(table)


def _interleaved(unit_round, step_round, rounds=PRICE_ROUNDS):
    """Median over rounds of (step seconds / unit seconds measured next to it)."""
    ratios, units = [], []
    for _ in range(rounds):
        u = unit_round()
        units.append(u)
        ratios.append(step_round() / u)
    return float(np.median(ratios)), [float(r) for r in ratios], float(np.median(units))


def costs(plan_path=None):
    import torch
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.experiments import cad3_g3_restorer as restorer
    from activevision.models.classifier import BinaryClassifier, ClassifierRunner
    plan_path = plan_path or OUTPUT / "plan.json"
    directory = plan_path.parent
    if (directory / "costs.json").exists():
        raise FileExistsError("g3 costs are measured once")
    verify(plan_path)
    if not torch.cuda.is_available():
        raise RuntimeError("prices are measured on the GPU")
    fast = gate.FastRecogniser(recogniser())
    call = gate.gate_call(fast)
    net, _ = restorer.load(RESTORER, "cuda")
    rng = np.random.default_rng(0)
    view, capture = (rng.integers(0, 255, (LOOK, LOOK, 3), dtype=np.uint8),
                     rng.integers(0, 255, (SECOND, SECOND, 3), dtype=np.uint8))
    runner = ClassifierRunner(BinaryClassifier("resnet18", pretrained=False), device="cuda")
    runner.warmup(LOOK)
    batch = torch.zeros(1, 3, LOOK, LOOK)

    def unit_round():
        start = time.perf_counter()
        for _ in range(PRICE_ITERATIONS):
            runner.predict(batch)
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / PRICE_ITERATIONS

    def timed(fn, x):
        def round_():
            start = time.perf_counter()
            for _ in range(PRICE_ITERATIONS):
                fn(x)
            return (time.perf_counter() - start) / PRICE_ITERATIONS
        return round_

    learned = lambda image: restorer.restore_one(net, image, "cuda")  # noqa: E731
    for _ in range(20):
        call(view)
        learned(capture)
    gate_price, gate_rounds, gate_unit = _interleaved(unit_round, timed(call, view))
    learned_price, learned_rounds, learned_unit = _interleaved(unit_round, timed(learned, capture))
    unit = stats_module.median(g1._pass_seconds(LOOK, g1.COST_ITERATIONS, "cuda") for _ in range(g1.COST_REPEATS))
    restorers = g1.Restorers()
    classical_512 = {r: stats_module.median(g1._restore_seconds(restorers.classical[r], capture, g1.COST_ITERATIONS)
                                            for _ in range(g1.COST_REPEATS)) / unit for r in CLASSICAL}
    data = {"unit": f"resnet18 forward pass at {LOOK} px, batch 1", "gate": gate_price, "gate_rounds": gate_rounds,
            "gate_unit_seconds": gate_unit, LEARNED: learned_price, f"{LEARNED}_rounds": learned_rounds,
            f"{LEARNED}_unit_seconds": learned_unit, "classical_512": classical_512, "classical_512_unit_seconds": unit,
            "interleaving": f"{PRICE_ROUNDS} rounds of {PRICE_ITERATIONS} iterations, median of per-round ratios",
            "gate_step": "statistics of a uint8 128 px view, then the vectorised recogniser",
            "learned_step": "host uint8 512 px capture to host uint8 result",
            "classical_512_method": f"g1: median of {g1.COST_REPEATS} repeats of {g1.COST_ITERATIONS}",
            "inputs": "random uint8, seed 0", "device": torch.cuda.get_device_name(),
            "measured_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(directory / "costs.json", data)
    atomic_write_json(directory / "status.json", {"status": "G3_COSTS_MEASURED", "plan_sha256": sha256_file(plan_path),
                                                  "costs_sha256": sha256_file(directory / "costs.json"),
                                                  "confirmation_evaluated": False})
    return data


def prices(directory=None):
    """Every price in units: g1's classical prices at 128 px, g3's at 512 px, the learned restorer (one restoration of
    the capture serves both looks), g2's second look and the gate."""
    directory = directory or OUTPUT
    own = json.loads((directory / "costs.json").read_text())
    g1_costs, g2_costs = g1.load_costs(G1), json.loads((G2 / "costs.json").read_text())
    restoration = {f"{r}@{LOOK}": float(g1_costs["restoration"][f"{r}@{LOOK}"]) for r in CLASSICAL}
    restoration.update({f"{r}@{SECOND}": float(own["classical_512"][r]) for r in CLASSICAL})
    restoration.update({f"{LEARNED}@{LOOK}": float(own[LEARNED]), f"{LEARNED}@{SECOND}": float(own[LEARNED])})
    return {"restoration": restoration, "second_pass": float(g2_costs["second_pass"]), "gate": float(own["gate"])}


def price(costs_now, restoration, size):
    restoration = np.asarray(restoration, dtype=object)
    out = np.zeros(len(restoration))
    for r in RESTORATIONS[1:]:
        mask = restoration == r
        if mask.any():
            out[mask] = float(costs_now["restoration"][f"{r}@{size}"])
    return out


# --- policy -------------------------------------------------------------------------

def _broadcast(value, n, dtype=object):
    return np.full(n, value, dtype=dtype) if np.isscalar(value) or isinstance(value, str) else np.asarray(value, dtype=dtype)


def outcomes(w, restoration, mode, tau, costs_now, gate_price=0., cost_weight=COST_WEIGHT):
    """Restore, look at 128 px, re-inspect at 512 px below confidence ``tau``; priced as paid.

    Mode ``same`` restores the second look as the first; the learned restorer's capture is reused, so it is paid
    once. Mode ``none`` takes the unrestored 512 px look. The gate price is paid on every state."""
    n = len(w)
    rf = _broadcast(restoration, n)
    mode = _broadcast(mode, n)
    tau = _broadcast(tau, n, float)
    rs = np.where(mode == "same", rf, "none").astype(object)
    first_correct, first_conf = pick(w, rf, LOOK, "correct").astype(int), pick(w, rf, LOOK, "conf")
    reinspect = first_conf < tau
    second_correct, second_conf = pick(w, rs, SECOND, "correct").astype(int), pick(w, rs, SECOND, "conf")
    final = np.where(reinspect, second_correct, first_correct).astype(int)
    second_restoration = np.where((rs == "none") | (rs == LEARNED), 0., price(costs_now, rs, SECOND))
    cost = gate_price + price(costs_now, rf, LOOK) + np.where(reinspect, costs_now["second_pass"] + second_restoration, 0.)
    stop = w[f"none@{LOOK}|correct"].to_numpy(int)
    return pd.DataFrame({"state_id": w.state_id.to_numpy(), "source_sha256": w.source_sha256.to_numpy(),
                         "category": w.category.to_numpy(), "label": w.label.to_numpy(), "restoration": rf,
                         "mode": mode, "tau": tau, "reinspect": reinspect, "stop_correct": stop,
                         "first_correct": first_correct, "final_correct": final,
                         "final_conf": np.where(reinspect, second_conf, first_conf), "cost": cost,
                         "utility": final - stop - cost_weight * cost, "harm": ((stop == 1) & (final == 0)).astype(int)})


def trimmed_mean(values):
    """Mean after dropping the single highest value; the value itself when there is only one."""
    v = np.sort(np.asarray(values, dtype=float))
    return float(v[:-1].mean()) if len(v) > 1 else float(v.mean())


def candidates():
    return [(r, mode, tau) for r in RESTORATIONS for mode in MODES for tau in TAU_GRID]


class TablePolicy:
    """Recognise the axis; restore, choose the second-look mode and τ by a per-axis table."""

    def __init__(self, model, table, gate_price):
        self.model, self.table, self.gate_price = model, dict(table), float(gate_price)

    def keys(self, w):
        return self.model.predict(gate.matrix(w))

    @classmethod
    def fit(cls, w, model, costs_now):
        keys = model.predict(gate.matrix(w))
        table = {}
        for key in sorted(set(keys)):
            part = w[keys == key]
            groups = part.category.to_numpy()
            best = None
            for r, mode, tau in candidates():
                u = outcomes(part, r, mode, tau, costs_now).utility.to_numpy()
                value = trimmed_mean(pd.Series(u).groupby(groups).mean().to_numpy())
                if best is None or value > best[0] + 1e-12:
                    best = (value, (r, mode, tau))
            table[str(key)] = best[1]
        return cls(model, table, costs_now["gate"])

    def decide(self, w):
        chosen = [self.table.get(str(k), UNSEEN) for k in self.keys(w)]
        return (np.array([c[0] for c in chosen], dtype=object), np.array([c[1] for c in chosen], dtype=object),
                np.array([c[2] for c in chosen], dtype=float))

    def apply(self, w, costs_now):
        return outcomes(w, *self.decide(w), costs_now, gate_price=self.gate_price)


class Fixed:
    """One (restoration, mode, τ) for every state, without the gate: ``restorations=("none",)`` is the cascade."""

    def __init__(self, choice):
        self.choice = tuple(choice)

    @classmethod
    def fit(cls, w, costs_now, restorations=("none",)):
        best = None
        for r in restorations:
            for mode in (MODES if r != "none" else ("none",)):
                for tau in TAU_GRID:
                    value = float(outcomes(w, r, mode, tau, costs_now).utility.mean())
                    if best is None or value > best[0] + 1e-12:  # ties keep the earlier, smaller τ
                        best = (value, (r, mode, tau))
        return cls(best[1])

    def apply(self, w, costs_now):
        return outcomes(w, *self.choice, costs_now)


# --- metrics and rules ----------------------------------------------------------------

def oracle_utility(w, costs_now, cost_weight=COST_WEIGHT):
    """Hindsight best of STOP, each restoration's first look, the same restoration's second look after it, and the
    second look under each restoration alone; priced as paid, without the gate."""
    stop = w[f"none@{LOOK}|correct"].to_numpy(int)
    best = np.zeros(len(w))
    for r in RESTORATIONS:
        first, second = price(costs_now, [r], LOOK)[0], price(costs_now, [r], SECOND)[0]
        best = np.maximum(best, w[f"{r}@{LOOK}|correct"].to_numpy(int) - stop - cost_weight * first)
        after = first + costs_now["second_pass"] + (0. if r == LEARNED else second)
        best = np.maximum(best, w[f"{r}@{SECOND}|correct"].to_numpy(int) - stop - cost_weight * after)
        best = np.maximum(best, w[f"{r}@{SECOND}|correct"].to_numpy(int) - stop
                          - cost_weight * (costs_now["second_pass"] + second))
    return best


def restoration_metrics(w, applied, costs_now, cost_weight=COST_WEIGHT):
    stop = applied.stop_correct.to_numpy(int)
    candidates_harm = np.concatenate([(stop == 1) & (w[f"{r}@{LOOK}|correct"].to_numpy(int) == 0)
                                      for r in RESTORATIONS[1:]])
    restoration = applied.restoration.to_numpy()
    restored = restoration != "none"
    first = applied.first_correct.to_numpy(int)
    harmed, helped = (stop == 1) & (first == 0), (stop == 0) & (first == 1)
    per_category = pd.Series(restored, index=applied.category).groupby(level=0).sum().reindex(
        sorted(set(applied.category)), fill_value=0)
    baseline = float(candidates_harm.mean())
    selected = float(harmed[restored].mean()) if restored.any() else 0.
    net = first - stop - cost_weight * price(costs_now, restoration, LOOK)
    metrics = {"restoration_rate": float(restored.mean()), "min_restorations_per_category": int(per_category.min()),
               "baseline_restoration_harmful_rate": baseline, "selected_restoration_harmful_rate": selected,
               "selected_restoration_helpful_rate": float(helped[restored].mean()) if restored.any() else 0.,
               "selected_restoration_net_utility": float(net[restored].mean()) if restored.any() else 0.,
               "restoration_harm_reduction": (1 - selected / baseline) if restored.any() and baseline > 0 else 0.}
    metrics["restoration_useful"] = bool(metrics["restoration_rate"] > 0
                                         and metrics["selected_restoration_net_utility"] > 0
                                         and metrics["selected_restoration_helpful_rate"]
                                         > metrics["selected_restoration_harmful_rate"])
    return metrics


def evaluate(w, applied, cascade, costs_now, mix, fixed=None):
    if not (applied.state_id.to_numpy() == w.state_id.to_numpy()).all() or \
            not (cascade.state_id.to_numpy() == w.state_id.to_numpy()).all():
        raise ValueError("outcomes are not aligned with the ledger")
    metrics = {"states": int(len(applied)), "sources": int(applied.source_sha256.nunique()),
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
               "sequential_oracle_gain": float(oracle_utility(w, costs_now).mean() - applied.utility.mean()),
               "restorations_used": {str(k): int(v) for k, v in applied.restoration.value_counts().items()},
               **restoration_metrics(w, applied, costs_now)}
    if fixed is not None:
        metrics["report_only_gain_over_best_fixed"] = float(applied.utility.mean() - fixed.utility.mean())
    return metrics


def out_of_fold(w, model, costs_now, folds=FOLDS):
    from sklearn.model_selection import GroupKFold
    parts = {"policy": [], "cascade": [], "fixed": []}
    for train, held in GroupKFold(folds).split(w, groups=w.source_sha256):
        training, validation = w.iloc[train], w.iloc[held]
        if set(training.source_sha256) & set(validation.source_sha256):
            raise ValueError("source leakage across folds")
        parts["policy"].append(TablePolicy.fit(training, model, costs_now).apply(validation, costs_now))
        parts["cascade"].append(Fixed.fit(training, costs_now).apply(validation, costs_now))
        parts["fixed"].append(Fixed.fit(training, costs_now, RESTORATIONS).apply(validation, costs_now))
    order = w.state_id.to_numpy()
    return {k: pd.concat(v).set_index("state_id").loc[order].reset_index() for k, v in parts.items()}


def leave_one_category_out(w, model, costs_now):
    return {c: float(TablePolicy.fit(w[w.category != c], model, costs_now).apply(w[w.category == c], costs_now)
                     .utility.mean()) for c in sorted(set(w.category))}


def development_record(w, model, costs_now, mix):
    oof = out_of_fold(w, model, costs_now)
    metrics = evaluate(w, oof["policy"], oof["cascade"], costs_now, mix, oof["fixed"])
    loco = leave_one_category_out(w, model, costs_now)
    deployment = g2.deployment_feasibility(oof["policy"], target_risk=REVIEW_TARGET)
    rules = g1.qualifies(metrics, loco, deployment, len(CATEGORIES))
    return {**metrics, "loco_gain_over_stop": loco, "deployment_feasibility": deployment, "rules": rules,
            "failed": [k for k, v in rules.items() if not v], "qualifies": all(rules.values())}


def check_recogniser(model, w):
    """The priced vectorised recogniser must decide every state exactly as sklearn does."""
    fast = gate.FastRecogniser(model)
    x = gate.matrix(w)
    if not all(fast.predict_one(row) == k for row, k in zip(x, model.predict(x))):
        raise ValueError("the vectorised recogniser disagrees with sklearn")


# --- run, fit ------------------------------------------------------------------------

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
    from activevision.experiments import cad3_g3_restorer as restorer
    return {**g2._implementation(), "g3": sha256_file(Path(__file__)), "g3_gate": sha256_file(Path(gate.__file__)),
            "g3_restorer": sha256_file(Path(restorer.__file__))}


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
        status = {"status": "G3_DEVELOPMENT_READY", "plan_sha256": contract["plan_sha256"],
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
        if status.get("status") != "G3_DEVELOPMENT_READY" or sha256_file(path) != status[key]:
            raise ValueError(f"{split} ledger is not ready or changed")
    w = pd.read_csv(path)
    validate_ledger(w, split)
    if set(w.source_sha256) & set(g1_plan["reserved_confirmation_hashes"]):
        raise ValueError(f"hold-out source found in {split} rows")
    return plan, g1_plan, w


def fit(plan_path=None, output=None):
    import joblib
    from activevision.artifacts import atomic_write_json, sha256_file
    from activevision.decision.protocol import load_voi_protocol
    plan_path, output = plan_path or OUTPUT / "plan.json", output or POLICY
    if output.exists():
        raise FileExistsError("the g3 policy is fitted once")
    plan, _, validation = _ready(plan_path, "validation")
    _, _, development = _ready(plan_path, "development")
    protocol = load_voi_protocol(Path(plan["protocol"]))
    if protocol.cost_weight != COST_WEIGHT or protocol.target_risk != TARGET_RISK:
        raise ValueError("protocol cost weight or target risk differs from the pre-registered values")
    mix, costs_now = float(plan["holdout_mix"]), prices(plan_path.parent)
    maps = recalibration_maps(validation, mix)
    w = recalibrated(development, maps)
    model = recogniser()
    check_recogniser(model, w)
    record = development_record(w, model, costs_now, mix)
    print(f"development: qualifies {record['qualifies']}, failed {record['failed']}", flush=True)
    output.mkdir(parents=True)
    atomic_write_json(output / "recalibration.json", {"maps": maps, "mix": mix})
    atomic_write_json(output / "selection.json", {"record": record, "rules": g1._rules(), "review_target": REVIEW_TARGET,
                                                  "costs": costs_now, "holdout_mix": mix})
    base = {"schema": POLICY_SCHEMA, "plan_sha256": sha256_file(plan_path),
            "validation_ledger_sha256": sha256_file(plan_path.parent / "validation_ledger.csv"),
            "ledger_sha256": sha256_file(plan_path.parent / "development_ledger.csv"),
            "costs_sha256": sha256_file(plan_path.parent / "costs.json"),
            "recalibration_sha256": sha256_file(output / "recalibration.json"),
            "selection_sha256": sha256_file(output / "selection.json"), "holdout_rows_used": 0}
    if not record["qualifies"]:
        atomic_write_json(output / "policy.json", {**base, "status": "DEVELOPMENT_NO_GO", "failed": record["failed"]})
        return {"status": "DEVELOPMENT_NO_GO", "failed": record["failed"], "record": record}
    final = TablePolicy.fit(w, model, costs_now)
    cascade = Fixed.fit(w, costs_now)
    folds = {c: TablePolicy.fit(w[w.category != c], model, costs_now) for c in CATEGORIES}
    joblib.dump({"policy": final, "cascade": cascade, "folds": folds}, output / "policy.joblib")
    policy = {**base, "status": "DEVELOPMENT_POLICY_CHOSEN", "table": final.table, "cascade": list(cascade.choice),
              "fold_tables": {c: f.table for c, f in folds.items()}, "costs": costs_now, "cost_weight": COST_WEIGHT,
              "policy_joblib_sha256": sha256_file(output / "policy.joblib"),
              "report_only_in_sample": evaluate(w, final.apply(w, costs_now), cascade.apply(w, costs_now), costs_now, mix),
              "calibration_evaluated": False, "confirmation_evaluated": False}
    atomic_write_json(output / "policy.json", policy)
    return {"status": policy["status"], "table": final.table, "record": record}


def load_policy(directory=None):
    import joblib
    from activevision.artifacts import sha256_file
    directory = directory or POLICY
    policy = json.loads((directory / "policy.json").read_text())
    if policy.get("schema") != POLICY_SCHEMA or policy.get("status") != "DEVELOPMENT_POLICY_CHOSEN":
        raise ValueError("no chosen g3 policy")
    for name, key in (("selection.json", "selection_sha256"), ("policy.joblib", "policy_joblib_sha256"),
                      ("recalibration.json", "recalibration_sha256")):
        if sha256_file(directory / name) != policy[key]:
            raise ValueError(f"{name} changed after fitting")
    maps = json.loads((directory / "recalibration.json").read_text())["maps"]
    return policy, joblib.load(directory / "policy.joblib"), maps


# --- calibration, seal, confirmation --------------------------------------------------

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
    w = recalibrated(w, maps)
    check_recogniser(bundle["policy"].model, w)
    costs_now = policy["costs"]
    applied = bundle["policy"].apply(w, costs_now)
    threshold, tested = fit_exact_selective_threshold(applied.final_correct.to_numpy(), 1 - applied.final_conf.to_numpy(),
                                                      target_risk=REVIEW_TARGET, delta=DELTA)
    review = {"status": g1.review_status(threshold), "target_risk": REVIEW_TARGET, "protocol_target_risk": TARGET_RISK,
              "delta": DELTA, "supported": threshold is not None, "min_calibration_coverage": g1.MIN_CALIBRATION_COVERAGE,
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
        raise FileExistsError("the g3 seal is written once")
    policy, _, _ = load_policy(policy_dir)
    plan, g1_plan = verify(plan_path)
    review = json.loads((policy_dir / "review.json").read_text())
    if review.get("status") != "CALIBRATION_PASS":
        raise ValueError("calibration did not pass; the hold-out stays unread")
    directory = plan_path.parent
    files = {"plan": plan_path, "manifest": Path(g1_plan["holdout"]["manifest"]["path"]),
             "labels": Path(g1_plan["holdout"]["labels"]["path"]), "record": G1 / "holdout" / "record.json",
             "costs": directory / "costs.json", "validation_ledger": directory / "validation_ledger.csv",
             "development_ledger": directory / "development_ledger.csv",
             "calibration_ledger": directory / "calibration_ledger.csv", "runner_contract": directory / "runner_contract.json",
             "policy": policy_dir / "policy.json", "policy_bundle": policy_dir / "policy.joblib",
             "recalibration": policy_dir / "recalibration.json", "selection": policy_dir / "selection.json",
             "review": policy_dir / "review.json", "protocol": Path(plan["protocol"]), "config": Path(plan["config"]),
             **{name: Path(entry["path"]) for name, entry in plan["bindings"].items() if name != "spec"}}
    if sha256_file(files["calibration_ledger"]) != review["calibration_ledger_sha256"]:
        raise ValueError("calibration ledger changed after the review threshold")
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
        raise ValueError("not a g3 seal")
    for name, entry in data["files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"sealed file changed: {name}")
    if _implementation() != data["implementation_sha256"] or _provenance() != data["provenance"]:
        raise ValueError("implementation changed after sealing")
    return data


def verdict(metrics, folds, risk, rules, min_sources=None):
    result = g1.verdict(metrics, folds, risk, rules, min_sources)
    return {**result, "status": result["status"].replace("CAD3_G1_", "CAD3_G3_")}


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
        raise FileExistsError("the g3 confirmation runs once")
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
        w = recalibrated(w, maps)
        check_recogniser(bundle["policy"].model, w)
        costs_now, mix = policy["costs"], data["holdout_mix"]
        applied, cascade = bundle["policy"].apply(w, costs_now), bundle["cascade"].apply(w, costs_now)
        metrics = evaluate(w, applied, cascade, costs_now, mix)
        folds = {c: float(bundle["folds"][c].apply(w[w.category == c], costs_now).utility.mean()) for c in CATEGORIES}
        risk = {"supported": True, **evaluate_threshold(SelectiveThreshold(**review["threshold"]),
                                                        applied.final_correct.to_numpy(),
                                                        1 - applied.final_conf.to_numpy())}
        result = {"schema": "cad3_g3_result_v1", "seal_sha256": attempt["seal_hash"],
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
    for name in ("plan", "costs", "run", "fit", "calibrate", "seal"):
        sub.add_parser(name)
    s = sub.add_parser("confirm")
    s.add_argument("--authorize-confirmation", action="store_true")
    args = p.parse_args(argv)
    if args.stage == "plan":
        result = write_plan()
    elif args.stage == "costs":
        result = costs()
    elif args.stage == "run":
        result = run()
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
